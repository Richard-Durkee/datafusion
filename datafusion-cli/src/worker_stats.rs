// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Measures how busy the tokio worker threads were while a statement ran.
//!
//! The busy time of each worker comes from tokio's stable runtime metrics
//! ([`RuntimeMetrics::worker_total_busy_duration`]). The CLI polls a query's
//! output stream on the thread that called `block_on`, which is not a worker,
//! so the time spent in that stream's `poll_next` is measured and reported
//! separately as the main thread's busy share. Without it, a plan that never
//! spawns a task (for example with `target_partitions = 1`) would show as idle.
//!
//! Threads outside the runtime's workers are not counted, such as tokio's
//! blocking pool (used by the local object store for file reads).
//!
//! Tokio publishes a worker's busy time when the worker parks, or every few
//! dozen scheduler ticks while it stays busy. Time not yet published when the
//! statement ends is missed: it is counted in the next statement if that one
//! starts before the worker parks, and lost otherwise (for example in the REPL).
//! Short statements are affected the most.
//!
//! [`RuntimeMetrics::worker_total_busy_duration`]: tokio::runtime::RuntimeMetrics::worker_total_busy_duration

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion::common::instant::Instant;
use datafusion::error::Result;
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream};
use futures::Stream;
use tokio::runtime::{Handle, RuntimeFlavor, RuntimeMetrics};

/// Worker busy time over one statement, started when the statement starts.
#[derive(Debug)]
pub(crate) struct WorkerBusy {
    metrics: RuntimeMetrics,
    busy_at_start: Duration,
    /// Time spent polling the output stream on the calling thread, in
    /// nanoseconds, or `None` when the calling thread is itself a worker.
    caller_busy_nanos: Option<Arc<AtomicU64>>,
}

impl WorkerBusy {
    /// Starts measuring, or returns `None` if there is no multi-threaded
    /// tokio runtime.
    pub(crate) fn start() -> Option<Self> {
        let handle = Handle::try_current().ok()?;
        if handle.runtime_flavor() != RuntimeFlavor::MultiThread {
            return None;
        }
        let metrics = handle.metrics();
        let busy_at_start = total_busy(&metrics);
        // Inside a task we are already on a worker, whose busy time covers
        // the stream polls. Outside of one (the `block_on` thread) we are not.
        let caller_busy_nanos = tokio::task::try_id()
            .is_none()
            .then(|| Arc::new(AtomicU64::new(0)));
        Some(Self {
            metrics,
            busy_at_start,
            caller_busy_nanos,
        })
    }

    /// Wraps the statement's output stream so the time spent polling it on
    /// the calling thread is counted.
    pub(crate) fn wrap_stream(
        &self,
        stream: SendableRecordBatchStream,
    ) -> SendableRecordBatchStream {
        match &self.caller_busy_nanos {
            Some(nanos) => Box::pin(TimedStream {
                inner: stream,
                busy_nanos: Arc::clone(nanos),
            }),
            None => stream,
        }
    }

    /// Returns the share of worker capacity used over `elapsed` in percent,
    /// the number of workers, and the share of `elapsed` the calling thread
    /// spent polling the output stream (`None` when it is a worker).
    pub(crate) fn busy_percent(&self, elapsed: Duration) -> (f64, usize, Option<f64>) {
        let workers = self.metrics.num_workers();
        let workers_busy = total_busy(&self.metrics).saturating_sub(self.busy_at_start);
        let share = |busy: Duration, threads: usize| {
            let capacity = elapsed.as_secs_f64() * threads as f64;
            if capacity > 0.0 {
                busy.as_secs_f64() / capacity * 100.0
            } else {
                0.0
            }
        };
        let caller = self
            .caller_busy_nanos
            .as_ref()
            .map(|nanos| share(Duration::from_nanos(nanos.load(Ordering::Relaxed)), 1));
        (share(workers_busy, workers), workers, caller)
    }

    /// Formats the busy shares over `elapsed`, e.g.
    /// `Workers busy 58% of 12. Main thread busy 3%.`
    pub(crate) fn format(&self, elapsed: Duration) -> String {
        let (percent, workers, caller) = self.busy_percent(elapsed);
        match caller {
            Some(caller) => format!(
                "Workers busy {percent:.0}% of {workers}. Main thread busy {caller:.0}%."
            ),
            None => format!("Workers busy {percent:.0}% of {workers}."),
        }
    }
}

/// Sums the busy time of all workers.
fn total_busy(metrics: &RuntimeMetrics) -> Duration {
    (0..metrics.num_workers())
        .map(|worker| metrics.worker_total_busy_duration(worker))
        .sum()
}

/// Adds the time spent in each `poll_next` of the inner stream to a counter.
struct TimedStream {
    inner: SendableRecordBatchStream,
    busy_nanos: Arc<AtomicU64>,
}

impl Stream for TimedStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let start = Instant::now();
        let poll = self.inner.as_mut().poll_next(cx);
        let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.busy_nanos.fetch_add(nanos, Ordering::Relaxed);
        poll
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl RecordBatchStream for TimedStream {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::common::runtime::SpawnedTask;
    use datafusion::prelude::SessionContext;
    use futures::StreamExt;

    #[tokio::test(flavor = "current_thread")]
    async fn not_reported_on_current_thread_runtime() {
        assert!(WorkerBusy::start().is_none());
    }

    #[test]
    fn not_reported_outside_a_runtime() {
        assert!(WorkerBusy::start().is_none());
    }

    #[test]
    fn counts_polls_on_the_block_on_thread() -> Result<()> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()?;
        runtime.block_on(async {
            let busy = WorkerBusy::start().expect("multi-threaded runtime");
            assert!(busy.caller_busy_nanos.is_some());

            // The output stream is polled on this thread, which is not a worker.
            let ctx = SessionContext::new();
            let df = ctx
                .sql("SELECT sum(value) FROM generate_series(1, 1000000)")
                .await?;
            let mut stream = busy.wrap_stream(df.execute_stream().await?);
            while let Some(batch) = stream.next().await {
                batch?;
            }

            let polled = busy.caller_busy_nanos.as_ref().unwrap();
            assert!(polled.load(Ordering::Relaxed) > 0);
            let (_, workers, caller) = busy.busy_percent(Duration::from_secs(1));
            assert_eq!(workers, 2);
            assert!(caller.unwrap() > 0.0);
            Ok(())
        })
    }

    #[test]
    fn caller_polls_not_counted_inside_a_task() -> Result<()> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()?;
        runtime.block_on(async {
            let busy = SpawnedTask::spawn(async { WorkerBusy::start() })
                .join()
                .await
                .unwrap()
                .expect("multi-threaded runtime");
            assert!(busy.caller_busy_nanos.is_none());
            Ok(())
        })
    }

    #[test]
    fn zero_elapsed_is_zero_percent() -> Result<()> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()?;
        runtime.block_on(async {
            let busy = WorkerBusy::start().expect("multi-threaded runtime");
            assert_eq!(busy.busy_percent(Duration::ZERO), (0.0, 1, Some(0.0)));
            Ok(())
        })
    }
}
