// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Defines the recursive query plan

use std::any::Any;
use std::sync::Arc;
use std::task::{Context, Poll};

use super::work_table::{ReservedBatches, WorkTable, WorkTableExec};
use crate::aggregates::group_values::{GroupValues, new_group_values};
use crate::aggregates::order::GroupClustering;
use crate::coalesce_partitions::CoalescePartitionsExec;
use crate::common::project_plan_to_schema;
use crate::execution_plan::{Boundedness, EmissionType, reset_plan_states};
use crate::filter::FilterExec;
use crate::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
    RecordOutput,
};
use crate::projection::ProjectionExec;
use crate::repartition::RepartitionExec;
use crate::sorts::sort_preserving_merge::SortPreservingMergeExec;
use crate::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    RecordBatchStream, ReplaceChildrenOptions, SendableRecordBatchStream,
};
use arrow::array::{BooleanArray, BooleanBuilder};
use arrow::compute::{concat_batches, filter_record_batch};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{
    Result, exec_datafusion_err, internal_datafusion_err, not_impl_err,
};
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::{EquivalenceProperties, Partitioning};

use futures::{Stream, StreamExt, ready};
use log::debug;

/// Recursive query execution plan.
///
/// This plan has two components: a base part (the static term) and
/// a dynamic part (the recursive term). The execution will start from
/// the base, and as long as the previous iteration produced at least
/// a single new row (taking care of the distinction) the recursive
/// part will be continuously executed.
///
/// Before each execution of the dynamic part, the rows from the previous
/// iteration will be available in a "working table" (not a real table,
/// can be only accessed using a continuance operation).
///
/// Note that there won't be any limit or checks applied to detect
/// an infinite recursion, so it is up to the planner to ensure that
/// it won't happen.
#[derive(Debug, Clone)]
pub struct RecursiveQueryExec {
    /// Name of the query handler
    name: String,
    /// The working table of cte
    work_table: Arc<WorkTable>,
    /// The base part (static term)
    static_term: Arc<dyn ExecutionPlan>,
    /// The dynamic part (recursive term)
    recursive_term: Arc<dyn ExecutionPlan>,
    /// Distinction
    is_distinct: bool,
    /// Execution metrics
    metrics: ExecutionPlanMetricsSet,
    /// Cache holding plan properties like equivalences, output partitioning etc.
    cache: Arc<PlanProperties>,
}

impl RecursiveQueryExec {
    /// Create a new RecursiveQueryExec
    pub fn try_new(
        name: String,
        output_schema: SchemaRef,
        static_term: Arc<dyn ExecutionPlan>,
        recursive_term: Arc<dyn ExecutionPlan>,
        is_distinct: bool,
    ) -> Result<Self> {
        // Each recursive query needs its own work table
        let work_table = Arc::new(WorkTable::new(name.clone()));
        // Use the same work table for both the WorkTableExec and the recursive term
        let static_term = project_plan_to_schema(static_term, &output_schema)?;
        let recursive_term = assign_work_table(recursive_term, &work_table)?;
        let recursive_term = project_plan_to_schema(recursive_term, &output_schema)?;
        let cache = Self::compute_properties(output_schema);
        Ok(RecursiveQueryExec {
            name,
            static_term,
            recursive_term,
            is_distinct,
            work_table,
            metrics: ExecutionPlanMetricsSet::new(),
            cache: Arc::new(cache),
        })
    }

    /// Ref to name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Ref to static term
    pub fn static_term(&self) -> &Arc<dyn ExecutionPlan> {
        &self.static_term
    }

    /// Ref to recursive term
    pub fn recursive_term(&self) -> &Arc<dyn ExecutionPlan> {
        &self.recursive_term
    }

    /// is distinct
    pub fn is_distinct(&self) -> bool {
        self.is_distinct
    }

    /// This function creates the cache object that stores the plan properties such as schema, equivalence properties, ordering, partitioning, etc.
    fn compute_properties(schema: SchemaRef) -> PlanProperties {
        let eq_properties = EquivalenceProperties::new(schema);

        PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        )
    }
}

impl ExecutionPlan for RecursiveQueryExec {
    fn name(&self) -> &'static str {
        "RecursiveQueryExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.static_term, &self.recursive_term]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    // TODO: control these hints and see whether we can
    // infer some from the child plans (static/recursive terms).
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn required_input_distribution(&self) -> Vec<crate::Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> crate::InputDistributionRequirements {
        crate::InputDistributionRequirements::new(vec![
            crate::Distribution::SinglePartition,
            crate::Distribution::SinglePartition,
        ])
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        RecursiveQueryExec::try_new(
            self.name.clone(),
            self.schema(),
            Arc::clone(&children[0]),
            Arc::clone(&children[1]),
            self.is_distinct,
        )
        .map(|e| Arc::new(e) as _)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // TODO: we might be able to handle multiple partitions in the future.
        if partition != 0 {
            return Err(internal_datafusion_err!(
                "RecursiveQueryExec got an invalid partition {partition} (expected 0)"
            ));
        }

        let static_stream = self.static_term.execute(partition, Arc::clone(&context))?;
        let single_batch_recursive_term =
            remove_work_table_round_robin(&self.recursive_term, &self.work_table);
        Ok(Box::pin(RecursiveQueryStream::new(
            context,
            Arc::clone(&self.work_table),
            Arc::clone(&self.recursive_term),
            single_batch_recursive_term,
            static_stream,
            self.is_distinct,
            &self.metrics,
        )?))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

impl DisplayAs for RecursiveQueryExec {
    fn fmt_as(
        &self,
        t: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "RecursiveQueryExec: name={}, is_distinct={}",
                    self.name, self.is_distinct
                )
            }
            DisplayFormatType::TreeRender => {
                // TODO: collect info
                write!(f, "")
            }
        }
    }
}

/// The actual logic of the recursive queries happens during the streaming
/// process. A simplified version of the algorithm is the following:
///
/// buffer = []
///
/// while batch := static_stream.next():
///    buffer.push(batch)
///    yield buffer
///
/// while buffer.len() > 0:
///    sender, receiver = Channel()
///    register_continuation(handle_name, receiver)
///    sender.send(buffer.drain())
///    recursive_stream = recursive_term.execute()
///    while batch := recursive_stream.next():
///        buffer.append(batch)
///        yield buffer
struct RecursiveQueryStream {
    /// The context to be used for managing handlers & executing new tasks
    task_context: Arc<TaskContext>,
    /// The working table state, representing the self referencing cte table
    work_table: Arc<WorkTable>,
    /// The dynamic part (recursive term) as is (without being executed)
    recursive_term: Arc<dyn ExecutionPlan>,
    /// The recursive term without the round-robin repartitioning of the work
    /// table, used for iterations whose work table fits in one batch. `None`
    /// if the recursive term does not repartition the work table that way.
    single_batch_recursive_term: Option<Arc<dyn ExecutionPlan>>,
    /// The static part (static term) as a stream. If the processing of this
    /// part is completed, then it will be None.
    static_stream: Option<SendableRecordBatchStream>,
    /// The dynamic part (recursive term) as a stream. If the processing of this
    /// part has not started yet, or has been completed, then it will be None.
    recursive_stream: Option<SendableRecordBatchStream>,
    /// The schema of the output.
    schema: SchemaRef,
    /// In-memory buffer for storing a copy of the current results. Will be
    /// cleared after each iteration.
    buffer: Vec<RecordBatch>,
    /// Tracks the memory used by the buffer
    reservation: MemoryReservation,
    /// If the distinct flag is set, then we use this hash table to remove duplicates from result and work tables
    distinct_deduplicator: Option<DistinctDeduplicator>,
    /// Metrics.
    baseline_metrics: BaselineMetrics,
    /// Number of iterations that ran `single_batch_recursive_term`.
    single_partition_iterations: Count,
}

impl RecursiveQueryStream {
    /// Create a new recursive query stream
    fn new(
        task_context: Arc<TaskContext>,
        work_table: Arc<WorkTable>,
        recursive_term: Arc<dyn ExecutionPlan>,
        single_batch_recursive_term: Option<Arc<dyn ExecutionPlan>>,
        static_stream: SendableRecordBatchStream,
        is_distinct: bool,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Result<Self> {
        // The stream is always for partition 0
        let baseline_metrics = BaselineMetrics::new(metrics, 0);
        let single_partition_iterations =
            MetricBuilder::new(metrics).counter("single_partition_iterations", 0);
        let schema = static_stream.schema();
        let reservation =
            MemoryConsumer::new("RecursiveQuery").register(task_context.memory_pool());
        let distinct_deduplicator = is_distinct
            .then(|| DistinctDeduplicator::new(Arc::clone(&schema), &task_context))
            .transpose()?;
        Ok(Self {
            task_context,
            work_table,
            recursive_term,
            single_batch_recursive_term,
            static_stream: Some(static_stream),
            recursive_stream: None,
            schema,
            buffer: vec![],
            reservation,
            distinct_deduplicator,
            baseline_metrics,
            single_partition_iterations,
        })
    }

    /// Push a clone of the given batch to the in memory buffer, and then return
    /// a poll with it.
    fn push_batch(
        mut self: std::pin::Pin<&mut Self>,
        mut batch: RecordBatch,
    ) -> Poll<Option<Result<RecordBatch>>> {
        let baseline_metrics = self.baseline_metrics.clone();

        if let Some(deduplicator) = &mut self.distinct_deduplicator {
            let _timer_guard = baseline_metrics.elapsed_compute().timer();
            batch = deduplicator.deduplicate(&batch)?;
        }

        if let Err(e) = self.reservation.try_grow(batch.get_array_memory_size()) {
            return Poll::Ready(Some(Err(e)));
        }
        self.buffer.push(batch.clone());
        (&batch).record_output(&baseline_metrics);
        Poll::Ready(Some(Ok(batch)))
    }

    /// Start polling for the next iteration, will be called either after the static term
    /// is completed or another term is completed. It will follow the algorithm above on
    /// to check whether the recursion has ended.
    fn poll_next_iteration(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        let total_length = self
            .buffer
            .iter()
            .fold(0, |acc, batch| acc + batch.num_rows());

        if total_length == 0 {
            return Poll::Ready(None);
        }

        // Round-robin repartitioning distributes whole batches, so it cannot
        // spread a work table of one batch over several partitions. When the
        // work table fits in one batch, merge it into one and run the
        // recursive term without that repartition, rather than spawn a task
        // per partition only to hand a few rows across threads.
        let single_batch = self.single_batch_recursive_term.is_some()
            && total_length <= self.task_context.session_config().batch_size();
        if single_batch && self.buffer.len() > 1 {
            let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
            let _timer = elapsed_compute.timer();
            let batch = concat_batches(&self.schema, &self.buffer)?;
            // The merged batch replaces the buffered ones, so track it without
            // failing even if rounding makes it slightly larger.
            self.reservation.resize(batch.get_array_memory_size());
            self.buffer = vec![batch];
        }

        // Update the work table with the current buffer
        let reserved_batches = ReservedBatches::new(
            std::mem::take(&mut self.buffer),
            self.reservation.take(),
        );
        self.work_table.update(reserved_batches);

        // We always execute (and re-execute iteratively) the first partition.
        // Downstream plans should not expect any partitioning.
        let partition = 0;

        let recursive_term = match &self.single_batch_recursive_term {
            Some(plan) if single_batch => {
                self.single_partition_iterations.add(1);
                plan
            }
            _ => &self.recursive_term,
        };
        let recursive_plan = reset_plan_states(Arc::clone(recursive_term))?;
        self.recursive_stream =
            Some(recursive_plan.execute(partition, Arc::clone(&self.task_context))?);
        self.poll_next(cx)
    }
}

/// Returns `plan` without the round-robin [`RepartitionExec`] that reads
/// `work_table` directly, or `None` if it has none or keeps it.
///
/// `EnforceDistribution` adds such a repartition to parallelize the operators
/// above the work table, since its size is unknown at planning time. It is
/// only removed when every operator between it and the next exchange above is
/// a filter or a projection: those cannot produce more rows than the work
/// table holds, so a work table that fits in one batch leaves them little
/// work. Any other operator, such as a join whose probe side is the work
/// table, may produce far more rows and keeps its parallelism. Work tables of
/// nested recursive queries are left alone, since their size is not the one
/// checked before each iteration.
fn remove_work_table_round_robin(
    plan: &Arc<dyn ExecutionPlan>,
    work_table: &Arc<WorkTable>,
) -> Option<Arc<dyn ExecutionPlan>> {
    match strip_work_table_round_robin(plan, work_table) {
        Ok(Some((plan, _))) => Some(plan),
        Ok(None) => None,
        // The removal is only an optimization: if an operator rejects its new
        // child, keep executing the recursive term as planned.
        Err(e) => {
            debug!(
                "Running every iteration of recursive query '{}' with the planned \
                 recursive term: {e}",
                work_table.name()
            );
            None
        }
    }
}

/// Returns `plan` with the work table round robin removed, if it is removed
/// in this subtree, and whether no exchange sits above the removal yet.
fn strip_work_table_round_robin(
    plan: &Arc<dyn ExecutionPlan>,
    work_table: &Arc<WorkTable>,
) -> Result<Option<(Arc<dyn ExecutionPlan>, bool)>> {
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>()
        && matches!(repartition.partitioning(), Partitioning::RoundRobinBatch(_))
        && repartition
            .input()
            .downcast_ref::<WorkTableExec>()
            .is_some_and(|exec| Arc::ptr_eq(exec.work_table(), work_table))
    {
        return Ok(Some((Arc::clone(repartition.input()), true)));
    }

    let is_exchange = plan.is::<RepartitionExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<SortPreservingMergeExec>();
    let passes_rows_through = plan.is::<FilterExec>() || plan.is::<ProjectionExec>();

    let children = plan.children().into_iter().cloned().collect::<Vec<_>>();
    for (i, child) in children.iter().enumerate() {
        let Some((new_child, unexchanged)) =
            strip_work_table_round_robin(child, work_table)?
        else {
            continue;
        };
        if unexchanged && !is_exchange && !passes_rows_through {
            return Ok(None);
        }
        // A recursive term references its work table once, so no other
        // child can change.
        let mut new_children = children.clone();
        new_children[i] = new_child;
        let new_plan = Arc::clone(plan).replace_children(
            new_children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        return Ok(Some((new_plan, unexchanged && !is_exchange)));
    }
    Ok(None)
}

fn assign_work_table(
    plan: Arc<dyn ExecutionPlan>,
    work_table: &Arc<WorkTable>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut work_table_refs = 0;
    plan.transform_down(|plan| {
        if let Some(new_plan) =
            plan.with_new_state(Arc::clone(work_table) as Arc<dyn Any + Send + Sync>)
        {
            if work_table_refs > 0 {
                not_impl_err!(
                    "Multiple recursive references to the same CTE are not supported"
                )
            } else {
                work_table_refs += 1;
                Ok(Transformed::yes(new_plan))
            }
        } else {
            Ok(Transformed::no(plan))
        }
    })
    .data()
}

impl Stream for RecursiveQueryStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        if let Some(static_stream) = &mut self.static_stream {
            // While the static term's stream is available, we'll be forwarding the batches from it (also
            // saving them for the initial iteration of the recursive term).
            let batch_result = ready!(static_stream.poll_next_unpin(cx));
            match &batch_result {
                None => {
                    // Once this is done, we can start running the setup for the recursive term.
                    self.static_stream = None;
                    self.poll_next_iteration(cx)
                }
                Some(Ok(batch)) => self.push_batch(batch.clone()),
                _ => Poll::Ready(batch_result),
            }
        } else if let Some(recursive_stream) = &mut self.recursive_stream {
            let batch_result = ready!(recursive_stream.poll_next_unpin(cx));
            match batch_result {
                None => {
                    self.recursive_stream = None;
                    self.poll_next_iteration(cx)
                }
                Some(Ok(batch)) => self.push_batch(batch),
                _ => Poll::Ready(batch_result),
            }
        } else {
            Poll::Ready(None)
        }
    }
}

impl RecordBatchStream for RecursiveQueryStream {
    /// Get the schema
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

/// Deduplicator based on a hash table.
struct DistinctDeduplicator {
    /// Grouped rows used for distinct
    group_values: Box<dyn GroupValues>,
    reservation: MemoryReservation,
    intern_output_buffer: Vec<usize>,
}

impl DistinctDeduplicator {
    fn new(schema: SchemaRef, task_context: &TaskContext) -> Result<Self> {
        let group_values = new_group_values(schema, &GroupClustering::None)?;
        let reservation = MemoryConsumer::new("RecursiveQueryHashTable")
            .register(task_context.memory_pool());
        Ok(Self {
            group_values,
            reservation,
            intern_output_buffer: Vec::new(),
        })
    }

    /// Remove duplicated rows from the given batch, keeping a state between batches.
    ///
    /// We use a hash table to allocate new group ids for the new rows.
    /// [`GroupValues`] allocate increasing group ids.
    /// Hence, if groups (i.e., rows) are new, then they have ids >= length before interning, we keep them.
    /// We also detect duplicates by enforcing that group ids are increasing.
    fn deduplicate(&mut self, batch: &RecordBatch) -> Result<RecordBatch> {
        let size_before = self.group_values.len();
        let additional = batch.num_rows();
        self.intern_output_buffer
            .try_reserve(additional)
            .map_err(|e| {
                exec_datafusion_err!(
                    "failed to reserve {additional} recursive query group ids: {e}"
                )
            })?;
        self.group_values
            .intern(batch.columns(), &mut self.intern_output_buffer)?;
        let mask = new_groups_mask(&self.intern_output_buffer, size_before);
        self.intern_output_buffer.clear();
        // We update the reservation to reflect the new size of the hash table.
        self.reservation.try_resize(self.group_values.size())?;
        Ok(filter_record_batch(batch, &mask)?)
    }
}

/// Return a mask, each element being true if, and only if, the element is greater than all previous elements and greater or equal than the provided max_already_seen_group_id
fn new_groups_mask(
    values: &[usize],
    mut max_already_seen_group_id: usize,
) -> BooleanArray {
    let mut output = BooleanBuilder::with_capacity(values.len());
    for value in values {
        if *value >= max_already_seen_group_id {
            output.append_value(true);
            max_already_seen_group_id = *value + 1; // We want to be increasing
        } else {
            output.append_value(false);
        }
    }
    output.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::empty::EmptyExec;
    use crate::joins::CrossJoinExec;
    use crate::test::TestMemoryExec;
    use crate::{ExecutionPlanProperties, collect, displayable};

    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{binary, col, lit};

    fn empty_exec(fields: Vec<Field>) -> Arc<dyn ExecutionPlan> {
        Arc::new(EmptyExec::new(Arc::new(Schema::new(fields))))
    }

    #[test]
    fn recursive_query_exec_projects_recursive_term_to_reconciled_schema() -> Result<()> {
        let static_term = empty_exec(vec![Field::new("value", DataType::Int32, false)]);
        let recursive_term =
            empty_exec(vec![Field::new("value + Int32(1)", DataType::Int32, false)]);

        let exec = RecursiveQueryExec::try_new(
            "numbers".to_string(),
            static_term.schema(),
            Arc::clone(&static_term),
            Arc::clone(&recursive_term),
            false,
        )?;

        assert_eq!(exec.schema(), static_term.schema());
        let projection = exec
            .recursive_term()
            .downcast_ref::<ProjectionExec>()
            .expect("recursive term should be aligned with ProjectionExec");
        assert!(Arc::ptr_eq(projection.input(), &recursive_term));
        assert!(!projection.schema().field(0).is_nullable());
        assert_eq!(projection.expr()[0].alias, "value");
        Ok(())
    }

    #[test]
    fn recursive_query_exec_reconciles_nullability() -> Result<()> {
        let static_term = empty_exec(vec![Field::new("value", DataType::Int32, false)]);
        let recursive_term =
            empty_exec(vec![Field::new("value + Int32(1)", DataType::Int32, true)]);
        let output_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            true,
        )]));

        let exec = RecursiveQueryExec::try_new(
            "numbers".to_string(),
            Arc::clone(&output_schema),
            static_term,
            recursive_term,
            false,
        )?;

        assert!(exec.schema().field(0).is_nullable());
        assert!(exec.static_term().schema().field(0).is_nullable());
        assert!(exec.recursive_term().schema().field(0).is_nullable());
        Ok(())
    }

    /// Builds `WITH RECURSIVE t(n) AS (<starts> UNION ALL SELECT n + <step>
    /// FROM t WHERE n < <limit>)` as `EnforceDistribution` plans it, with a
    /// round-robin repartition over the work table. The static term emits one
    /// batch per start value.
    fn counter_plan(
        starts: &[i64],
        step: i64,
        limit: i64,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let batches = starts
            .iter()
            .map(|n| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int64Array::from(vec![*n]))],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let static_term: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;

        let work_table = Arc::new(WorkTableExec::new(
            "t".to_string(),
            Arc::clone(&schema),
            None,
        )?);
        let repartition = Arc::new(RepartitionExec::try_new(
            work_table,
            Partitioning::RoundRobinBatch(4),
        )?);
        let n = col("n", &schema)?;
        let predicate = binary(Arc::clone(&n), Operator::Lt, lit(limit), &schema)?;
        let filter = Arc::new(FilterExec::try_new(predicate, repartition)?);
        let next = binary(n, Operator::Plus, lit(step), &schema)?;
        let projection = Arc::new(ProjectionExec::try_new(
            vec![(next, "n".to_string())],
            filter,
        )?);
        let recursive_term = Arc::new(CoalescePartitionsExec::new(projection));

        Ok(Arc::new(RecursiveQueryExec::try_new(
            "t".to_string(),
            schema,
            static_term,
            recursive_term,
            false,
        )?))
    }

    #[test]
    fn single_batch_recursive_term_skips_work_table_round_robin() -> Result<()> {
        let plan = counter_plan(&[1, 2, 3, 4, 5], 1, 20)?;
        let exec = plan.downcast_ref::<RecursiveQueryExec>().unwrap();
        let single_batch =
            remove_work_table_round_robin(exec.recursive_term(), &exec.work_table)
                .expect("the work table round robin should be removed");

        let display = displayable(single_batch.as_ref()).indent(true).to_string();
        assert!(!display.contains("RepartitionExec"), "{display}");
        assert!(display.contains("WorkTableExec"), "{display}");
        // The operators below the coalesce now run on a single partition.
        let coalesce_input = single_batch.children()[0];
        assert_eq!(coalesce_input.output_partitioning().partition_count(), 1);

        // Without a round robin over the work table there is nothing to remove.
        assert!(remove_work_table_round_robin(&single_batch, &exec.work_table).is_none());

        // A round robin over another work table, e.g. of a nested recursive
        // query, is kept.
        let other_work_table = Arc::new(WorkTable::new("t".to_string()));
        assert!(
            remove_work_table_round_robin(exec.recursive_term(), &other_work_table)
                .is_none()
        );
        Ok(())
    }

    /// Returns the round robin over a work table named `t`, the work table,
    /// and a filter on it.
    fn filtered_work_table() -> Result<(Arc<dyn ExecutionPlan>, Arc<WorkTable>)> {
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let work_table = Arc::new(WorkTable::new("t".to_string()));
        let exec = WorkTableExec::new("t".to_string(), Arc::clone(&schema), None)?
            .with_new_state(Arc::clone(&work_table) as Arc<dyn Any + Send + Sync>)
            .unwrap();
        let repartition = Arc::new(RepartitionExec::try_new(
            exec,
            Partitioning::RoundRobinBatch(4),
        )?);
        let predicate = binary(col("n", &schema)?, Operator::Lt, lit(20i64), &schema)?;
        let filter = Arc::new(FilterExec::try_new(predicate, repartition)?);
        Ok((filter, work_table))
    }

    #[test]
    fn work_table_round_robin_is_removed_below_an_exchange() -> Result<()> {
        let (filter, work_table) = filtered_work_table()?;
        let hash = Arc::new(RepartitionExec::try_new(
            Arc::clone(&filter),
            Partitioning::Hash(vec![col("n", &filter.schema())?], 4),
        )?);
        let stripped = remove_work_table_round_robin(&(hash as _), &work_table)
            .expect("the work table round robin should be removed");
        let display = displayable(stripped.as_ref()).indent(true).to_string();
        assert!(!display.contains("RoundRobinBatch"), "{display}");
        assert!(display.contains("Hash"), "{display}");
        Ok(())
    }

    #[test]
    fn work_table_round_robin_is_kept_below_a_join() -> Result<()> {
        // The work table is the partitioned probe side of a join, which may
        // produce many rows for each row of the work table.
        let (filter, work_table) = filtered_work_table()?;
        let build = empty_exec(vec![Field::new("m", DataType::Int64, false)]);
        let join = Arc::new(CrossJoinExec::new(build, filter));
        let coalesce = Arc::new(CoalescePartitionsExec::new(join));
        assert!(remove_work_table_round_robin(&(coalesce as _), &work_table).is_none());
        Ok(())
    }

    /// Runs `plan` and returns its sorted output, the number of non-empty
    /// output batches, and the number of iterations that ran without the work
    /// table round robin.
    async fn run_counter(
        plan: Arc<dyn ExecutionPlan>,
        batch_size: usize,
    ) -> Result<(Vec<i64>, usize, usize)> {
        let config = datafusion_execution::config::SessionConfig::new()
            .with_batch_size(batch_size);
        let context = Arc::new(TaskContext::default().with_session_config(config));
        let batches = collect(Arc::clone(&plan), context).await?;
        let mut values = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        values.sort_unstable();
        let single_partition_iterations = plan
            .metrics()
            .unwrap()
            .sum_by_name("single_partition_iterations")
            .unwrap()
            .as_usize();
        let output_batches = batches.iter().filter(|b| b.num_rows() > 0).count();
        Ok((values, output_batches, single_partition_iterations))
    }

    fn expected_counter(starts: &[i64], step: i64, limit: i64) -> Vec<i64> {
        let mut expected = starts
            .iter()
            .flat_map(|start| {
                (0..)
                    .map(move |i| start + i * step)
                    .take_while(move |n| *n < limit + step)
            })
            .collect::<Vec<_>>();
        expected.sort_unstable();
        expected
    }

    #[tokio::test]
    async fn recursive_query_runs_small_iterations_without_round_robin() -> Result<()> {
        // The work table holds 5 rows in 5 batches, then shrinks by one row per
        // iteration once the counters reach 20. There are 20 iterations.
        let starts = [1, 2, 3, 4, 5];
        let expected = expected_counter(&starts, 1, 20);

        // Every work table fits in one batch of 8192 rows.
        let (values, _, fast) = run_counter(counter_plan(&starts, 1, 20)?, 8192).await?;
        assert_eq!(values, expected);
        assert_eq!(fast, 20);

        // With a batch size of 2, only the last two iterations, with 2 rows and
        // 1 row left, skip the round robin.
        let (values, _, fast) = run_counter(counter_plan(&starts, 1, 20)?, 2).await?;
        assert_eq!(values, expected);
        assert_eq!(fast, 2);
        Ok(())
    }

    #[tokio::test]
    async fn recursive_query_merges_small_work_table_of_several_batches() -> Result<()> {
        // The static term emits two batches, and the round robin would keep
        // them apart in every iteration. Merging them lets every iteration
        // skip the round robin: 30 iterations with 2 rows and a last one with
        // the single row 61.
        let starts = [1, 2];
        let (values, batches, fast) =
            run_counter(counter_plan(&starts, 2, 60)?, 8192).await?;
        assert_eq!(values, expected_counter(&starts, 2, 60));
        assert_eq!(fast, 31);
        // The two static batches, then one batch per iteration that produced
        // rows. Without the merge each of the 30 would produce two batches.
        assert_eq!(batches, 2 + 30);
        Ok(())
    }
}
