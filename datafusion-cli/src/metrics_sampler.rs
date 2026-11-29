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
//! may be a few microseconds apart. Times are in nanoseconds and only grow when a
//! timer stops: joins add their build and probe time to `elapsed_compute` only
//! when they finish. Partitions are counted from the start and end timestamps
//! that [`BaselineMetrics`] records, so operators without them report 0. The
//! recursive term of a recursive query is rebuilt on every iteration, so its
//! sampled nodes stay at zero.
//!
//! A statement that fails to parse writes nothing. If the process is killed
//! while a statement runs with `-c` or `-f`, its start record has no matching
//! end record, so readers must tolerate a missing `statement_end`.
//!
//! [`BaselineMetrics`]: datafusion::physical_plan::metrics::BaselineMetrics

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use datafusion::common::instant::Instant;
use datafusion::common::runtime::SpawnedTask;
use datafusion::error::{DataFusionError, Result};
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
    pub(crate) fn start(&self, sql: &str, plan: Arc<dyn ExecutionPlan>) -> SamplingGuard {
        let statement = self.write_start(sql);
        let started = Instant::now();
        let closed = Arc::new(AtomicBool::new(false));
        let out = Arc::clone(&self.out);
        let sampled = Arc::clone(&plan);
        let task_closed = Arc::clone(&closed);
        let interval = self.interval;
        let task = SpawnedTask::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await; // the first tick completes immediately
            loop {
                ticker.tick().await;
                write_snapshot(
                    &out,
                    statement,
                    started,
                    sampled.as_ref(),
                    Some(&task_closed),
                );
            }
        });
        SamplingGuard {
            out: Arc::clone(&self.out),
            statement,
            started,
            plan,
            closed,
            task: Some(task),
        }
    }

    /// Records a statement that failed before it had a physical plan to sample.
    pub(crate) fn record_failed(
        &self,
        sql: &str,
        started: Instant,
        error: &DataFusionError,
    ) {
        let statement = self.write_start(sql);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        write_end(
            &self.out,
            statement,
            elapsed_ms,
            "error",
            Some(&error.to_string()),
        );
    }

    fn write_start(&self, sql: &str) -> u64 {
        let statement = self.statements.fetch_add(1, Ordering::Relaxed) + 1;
        write_record(
            &self.out,
            &json!({
                "type": "statement_start",
                "statement": statement,
                "ts_ms": now_ms(),
                "sql": sql,
            }),
        );
        statement
    }
}

/// Stops sampling a statement and writes its final records. Dropping it
/// without calling [`Self::finish`], as when the statement is cancelled,
/// records the statement as cancelled.
pub(crate) struct SamplingGuard {
    out: Arc<Mutex<BufWriter<File>>>,
    statement: u64,
    started: Instant,
    plan: Arc<dyn ExecutionPlan>,
    /// Set under the output lock, so the sampling task can't write a snapshot
    /// after the statement's end record even if its abort hasn't landed yet.
    closed: Arc<AtomicBool>,
    task: Option<SpawnedTask<()>>,
}

impl SamplingGuard {
    /// Writes a final snapshot and the statement's outcome.
    pub(crate) fn finish<T>(mut self, result: &Result<T>) {
        self.close();
        write_snapshot(
            &self.out,
            self.statement,
            self.started,
            self.plan.as_ref(),
            None,
        );
        let error = result.as_ref().err().map(|e| e.to_string());
        let status = if result.is_ok() { "ok" } else { "error" };
        write_end(
            &self.out,
            self.statement,
            self.elapsed_ms(),
            status,
            error.as_deref(),
        );
    }

    fn close(&mut self) {
        {
            let _out = self.out.lock();
            self.closed.store(true, Ordering::Relaxed);
        }
        self.task.take();
    }

    fn elapsed_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1000.0
    }
}

impl Drop for SamplingGuard {
    fn drop(&mut self) {
        if self.task.is_some() {
            self.close();
            write_end(
                &self.out,
                self.statement,
                self.elapsed_ms(),
                "cancelled",
                None,
            );
        }
    }
}

fn write_end(
    out: &Mutex<BufWriter<File>>,
    statement: u64,
    elapsed_ms: f64,
    status: &str,
    error: Option<&str>,
) {
    let mut end = json!({
        "type": "statement_end",
        "statement": statement,
        "ts_ms": now_ms(),
        "elapsed_ms": elapsed_ms,
        "status": status,
    });
    if let Some(error) = error {
        end["error"] = Value::String(error.to_string());
    }
    write_record(out, &end);
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or_default()
}

fn write_record(out: &Mutex<BufWriter<File>>, record: &Value) {
    write_locked(&mut out.lock(), record);
}

/// Serializes first so a failed write can't leave half a record in the file.
/// A full disk must not fail the query; the file is diagnostic output.
fn write_locked(out: &mut BufWriter<File>, record: &Value) {
    if let Ok(mut line) = serde_json::to_vec(record) {
        line.push(b'\n');
        let _ = out.write_all(&line);
        let _ = out.flush();
    }
}

fn write_snapshot(
    out: &Mutex<BufWriter<File>>,
    statement: u64,
    started: Instant,
    plan: &dyn ExecutionPlan,
    closed: Option<&AtomicBool>,
) {
    let mut nodes = Vec::new();
    collect_nodes(plan, None, &mut nodes);
    let record = json!({
        "type": "snapshot",
        "statement": statement,
        "ts_ms": now_ms(),
        "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        "nodes": nodes,
    });
    let mut out = out.lock();
    if closed.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return;
    }
    write_locked(&mut out, &record);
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
        guard.finish(&Ok::<(), DataFusionError>(()));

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

    /// No snapshot may follow its statement's end record, even when the
    /// sampling task is mid-write on another worker as the statement ends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn no_snapshot_after_statement_end() -> Result<()> {
        let dir = std::env::temp_dir()
            .join(format!("dfcli-metrics-race-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("metrics.jsonl");
        let sampler = MetricsSampler::try_new(&path, Duration::from_millis(1))?;
        let ctx = SessionContext::new();
        // Long enough for ticks to land while each statement runs, so the race is hit.
        let sql = "SELECT v % 100003, count(*) FROM generate_series(1, 2000000) AS t(v) GROUP BY 1";
        for _ in 0..40 {
            let plan = ctx.sql(sql).await?.create_physical_plan().await?;
            let guard = sampler.start(sql, Arc::clone(&plan));
            let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await;
            guard.finish(&batches);
        }
        let mut ended = std::collections::HashSet::new();
        let mut snapshots = 0;
        for line in std::fs::read_to_string(&path)?.lines() {
            let r: Value = serde_json::from_str(line).unwrap();
            let statement = r["statement"].as_u64().unwrap();
            if r["type"] == "snapshot" {
                snapshots += 1;
                assert!(!ended.contains(&statement), "snapshot after end: {line}");
            }
            if r["type"] == "statement_end" {
                ended.insert(statement);
            }
        }
        assert_eq!(ended.len(), 40);
        assert!(
            snapshots > 4 * 40,
            "only {snapshots} snapshots; the race isn't exercised"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[tokio::test]
    async fn dropped_guard_records_cancelled() -> Result<()> {
        let dir = std::env::temp_dir()
            .join(format!("dfcli-metrics-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("metrics.jsonl");
        let sampler = MetricsSampler::try_new(&path, Duration::from_millis(50))?;
        let ctx = SessionContext::new();
        let plan = ctx.sql("SELECT 1").await?.create_physical_plan().await?;
        drop(sampler.start("SELECT 1", plan));
        sampler.record_failed(
            "SELECT * FROM nosuch",
            Instant::now(),
            &DataFusionError::Plan("table not found".to_string()),
        );
        let records: Vec<Value> = std::fs::read_to_string(&path)?
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let ends: Vec<&Value> = records
            .iter()
            .filter(|r| r["type"] == "statement_end")
            .collect();
        assert_eq!(ends[0]["status"], "cancelled");
        assert_eq!(ends[1]["status"], "error");
        assert!(
            ends[1]["error"]
                .as_str()
                .unwrap()
                .contains("table not found")
        );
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
        guard.finish(&Err::<(), _>(DataFusionError::Execution(
            "boom".to_string(),
        )));
        let text = std::fs::read_to_string(&path)?;
        let end: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert_eq!(end["status"], "error");
        assert!(end["error"].as_str().unwrap().contains("boom"));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
