// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Writes snapshots of a running query's operator metrics to a JSON Lines file.
//!
//! [`ExecutionPlan::metrics`] returns live values while a plan runs, so sampling
//! it on an interval gives each operator's rows, time, spills and memory over the
//! course of the query. Each statement writes a `statement_start` record, one
//! `snapshot` record per interval, a final snapshot after the last batch, and a
//! `statement_end` record.
//!
//! A snapshot reads each counter separately, so values from different operators
//! may be a few microseconds apart.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use datafusion::common::instant::Instant;
use datafusion::common::runtime::SpawnedTask;
use datafusion::error::Result;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricValue;
use parking_lot::Mutex;
use serde_json::{Map, Value, json};

/// Samples the metrics of each statement's physical plan while it runs.
pub struct MetricsSampler {
    out: Arc<Mutex<BufWriter<File>>>,
    interval: Duration,
    statements: AtomicU64,
}

impl std::fmt::Debug for MetricsSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetricsSampler")
            .field("interval", &self.interval)
            .finish()
    }
}

impl MetricsSampler {
    /// Creates (or replaces) the file at `path` and samples every `interval`.
    pub fn try_new(path: impl AsRef<Path>, interval: Duration) -> Result<Self> {
        let file = File::create(path)?;
        Ok(Self {
            out: Arc::new(Mutex::new(BufWriter::new(file))),
            interval: interval.max(Duration::from_millis(1)),
            statements: AtomicU64::new(0),
        })
    }

    /// Starts sampling `plan`, which is about to run `sql`. Call
    /// [`SamplingGuard::finish`] once the statement has completed.
    pub fn start(&self, sql: &str, plan: Arc<dyn ExecutionPlan>) -> SamplingGuard {
        let statement = self.statements.fetch_add(1, Ordering::Relaxed) + 1;
        let started = Instant::now();
        write_record(
            &self.out,
            &json!({
                "type": "statement_start",
                "statement": statement,
                "ts_ms": now_ms(),
                "sql": sql,
            }),
        );
        let out = Arc::clone(&self.out);
        let sampled = Arc::clone(&plan);
        let interval = self.interval;
        let task = SpawnedTask::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await; // the first tick completes immediately
            loop {
                ticker.tick().await;
                write_snapshot(&out, statement, started, sampled.as_ref());
            }
        });
        SamplingGuard {
            out: Arc::clone(&self.out),
            statement,
            started,
            plan,
            task: Some(task),
        }
    }
}

/// Stops sampling a statement and writes its final records.
pub struct SamplingGuard {
    out: Arc<Mutex<BufWriter<File>>>,
    statement: u64,
    started: Instant,
    plan: Arc<dyn ExecutionPlan>,
    task: Option<SpawnedTask<()>>,
}

impl SamplingGuard {
    /// Writes a final snapshot and the statement's outcome.
    pub fn finish<T>(mut self, result: &Result<T>) {
        self.stop();
        write_snapshot(&self.out, self.statement, self.started, self.plan.as_ref());
        let mut end = json!({
            "type": "statement_end",
            "statement": self.statement,
            "ts_ms": now_ms(),
            "elapsed_ms": self.started.elapsed().as_secs_f64() * 1000.0,
            "status": if result.is_ok() { "ok" } else { "error" },
        });
        if let Err(e) = result {
            end["error"] = Value::String(e.to_string());
        }
        write_record(&self.out, &end);
        let _ = self.out.lock().flush();
    }

    /// Dropping the task aborts it.
    fn stop(&mut self) {
        self.task.take();
    }
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or_default()
}

fn write_record(out: &Mutex<BufWriter<File>>, record: &Value) {
    let mut out = out.lock();
    // A full disk must not fail the query; the file is diagnostic output.
    let _ = serde_json::to_writer(&mut *out, record);
    let _ = out.write_all(b"\n");
}

fn write_snapshot(
    out: &Mutex<BufWriter<File>>,
    statement: u64,
    started: Instant,
    plan: &dyn ExecutionPlan,
) {
    let mut nodes = Vec::new();
    collect_nodes(plan, None, &mut nodes);
    write_record(
        out,
        &json!({
            "type": "snapshot",
            "statement": statement,
            "ts_ms": now_ms(),
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
            "nodes": nodes,
        }),
    );
    let _ = out.lock().flush();
}

/// Depth-first, so a node's id is its position in the plan's display order.
fn collect_nodes(
    plan: &dyn ExecutionPlan,
    parent: Option<usize>,
    nodes: &mut Vec<Value>,
) {
    let id = nodes.len();
    nodes.push(node_record(plan, id, parent));
    for child in plan.children() {
        collect_nodes(child.as_ref(), Some(id), nodes);
    }
}

fn node_record(plan: &dyn ExecutionPlan, id: usize, parent: Option<usize>) -> Value {
    let mut metrics = Map::new();
    let mut started_partitions = 0;
    let mut finished_partitions = 0;
    if let Some(set) = plan.metrics() {
        for metric in set.iter() {
            match metric.value() {
                MetricValue::StartTimestamp(ts) if ts.value().is_some() => {
                    started_partitions += 1
                }
                MetricValue::EndTimestamp(ts) if ts.value().is_some() => {
                    finished_partitions += 1
                }
                _ => {}
            }
        }
        for metric in set.aggregate_by_name().iter() {
            let value = metric.value();
            if value.is_timestamp() {
                continue;
            }
            let entry = match value {
                // Ratios and pruning counts read better as their display form.
                MetricValue::Ratio { .. } | MetricValue::PruningMetrics { .. } => {
                    Value::String(value.to_string())
                }
                _ => json!(value.as_usize()),
            };
            metrics.insert(value.name().to_string(), entry);
        }
    }
    json!({
        "id": id,
        "parent": parent,
        "name": plan.name(),
        "partitions_started": started_partitions,
        "partitions_finished": finished_partitions,
        "metrics": metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::prelude::SessionContext;
    use futures::StreamExt;

    #[tokio::test]
    async fn writes_start_snapshots_and_end() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("dfcli-metrics-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("metrics.jsonl");
        let sampler = MetricsSampler::try_new(&path, Duration::from_millis(1))?;

        let ctx = SessionContext::new();
        let sql = "SELECT v % 7 AS k, count(*) FROM generate_series(1, 200000) AS t(v) GROUP BY k";
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let guard = sampler.start(sql, Arc::clone(&plan));
        let mut stream = datafusion::physical_plan::execute_stream(plan, ctx.task_ctx())?;
        let mut rows = 0;
        while let Some(batch) = stream.next().await {
            rows += batch?.num_rows();
        }
        assert_eq!(rows, 7);
        guard.finish(&Ok::<(), datafusion::error::DataFusionError>(()));

        let records: Vec<Value> = std::fs::read_to_string(&path)?
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(records.first().unwrap()["type"], "statement_start");
        assert_eq!(records.first().unwrap()["sql"], sql);
        let last = records.last().unwrap();
        assert_eq!(last["type"], "statement_end");
        assert_eq!(last["status"], "ok");

        // The final snapshot has every operator, and the root reports the rows it produced.
        let snapshots: Vec<&Value> =
            records.iter().filter(|r| r["type"] == "snapshot").collect();
        assert!(!snapshots.is_empty());
        let final_nodes = snapshots.last().unwrap()["nodes"].as_array().unwrap();
        assert!(final_nodes.len() > 1);
        assert_eq!(final_nodes[0]["parent"], Value::Null);
        assert_eq!(final_nodes[0]["metrics"]["output_rows"], 7);
        assert!(final_nodes[1..].iter().all(|n| n["parent"].is_u64()));

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[tokio::test]
    async fn records_errors() -> Result<()> {
        let dir = std::env::temp_dir()
            .join(format!("dfcli-metrics-err-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("metrics.jsonl");
        let sampler = MetricsSampler::try_new(&path, Duration::from_millis(50))?;
        let ctx = SessionContext::new();
        let plan = ctx.sql("SELECT 1").await?.create_physical_plan().await?;
        let guard = sampler.start("SELECT 1", plan);
        guard.finish(&Err::<(), _>(
            datafusion::error::DataFusionError::Execution("boom".to_string()),
        ));
        let text = std::fs::read_to_string(&path)?;
        let end: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert_eq!(end["status"], "error");
        assert!(end["error"].as_str().unwrap().contains("boom"));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
