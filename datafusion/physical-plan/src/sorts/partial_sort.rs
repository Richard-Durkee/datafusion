// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Partial Sort deals with input data that partially
//! satisfies the required sort order. Such an input data can be
//! partitioned into segments where each segment already has the
//! required information for lexicographic sorting so sorting
//! can be done without loading the entire dataset.
//!
//! Consider a sort plan having an input with ordering `a ASC, b ASC`
//!
//! ```text
//! +---+---+---+
//! | a | b | d |
//! +---+---+---+
//! | 0 | 0 | 3 |
//! | 0 | 0 | 2 |
//! | 0 | 1 | 1 |
//! | 0 | 2 | 0 |
//! +---+---+---+
//! ```
//!
//! and required ordering for the plan is `a ASC, b ASC, d ASC`.
//! The first 3 rows(segment) can be sorted as the segment already
//! has the required information for the sort, but the last row
//! requires further information as the input can continue with a
//! batch with a starting row where a and b does not change as below
//!
//! ```text
//! +---+---+---+
//! | a | b | d |
//! +---+---+---+
//! | 0 | 2 | 4 |
//! +---+---+---+
//! ```
//!
//! The plan buffers the trailing prefix group across incoming batches and
//! continues partial sorting once that group is complete.

use std::fmt::Debug;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;

use parking_lot::RwLock;
use std::task::{Context, Poll};

use crate::execution_plan::Boundedness;
use crate::filter_pushdown::{FilterDescription, FilterPushdownPhase};
use crate::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use crate::projection::{ProjectionExec, make_with_child, update_ordering};
use crate::sorts::sort::{ExternalSorter, ExternalSorterMetrics, sort_batch};
use crate::statistics::{ChildStats, StatisticsArgs};
use crate::stream::EmptyRecordBatchStream;
use crate::stream::RecordBatchStreamAdapter;
use crate::topk::{TopK, TopKDynamicFilters};
use crate::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
    ExecutionPlanProperties, Partitioning, PlanProperties, ReplaceChildrenOptions,
    SendableRecordBatchStream, Statistics, validate_child_count,
};

use arrow::array::{Array, ArrayData};
use arrow::compute::{SortColumn, concat, interleave_record_batch, lexsort_to_indices};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow_ord::ord::make_comparator;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::evaluate_partition_ranges;
use datafusion_common::utils::memory::{
    RecordBatchMemoryCounter, RecordBatchMemoryTracker,
};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::{RecordBatchStream, TaskContext};
use datafusion_physical_expr::expressions::{DynamicFilterPhysicalExpr, lit};
use datafusion_physical_expr::{LexOrdering, PhysicalExpr};
use datafusion_physical_expr_common::sort_expr::OrderingRequirements;

use futures::{Stream, StreamExt, TryStreamExt, ready};
use log::trace;

/// Sort execution plan for inputs that are already partially sorted.
///
/// This operator takes input ordered by a prefix of the required ordering, and
/// produces output ordered by the required ordering, emitting rows sooner
/// (streaming) and using less peak memory than [`SortExec`] which must buffer
/// all rows before producing any output.
///
/// [`PartialSortExec`] relies on the property that rows with the same sort
/// prefix are contiguous, so it can sort one prefix group at a time, emitting
/// completed groups without reading (and buffering) the entire input.
///
/// For example, if the required output is `(a, b, c)`, but the input is only
/// ordered by `(a, b)`, `PartialSortExec` sorts only within each `(a, b)`
/// group to produce output ordered by `(a, b, c)`.
///
/// ```text
/// input ordered by a, b              output ordered by a, b, c
///
/// +---+---+---+                      +---+---+---+
/// | a | b | c |                      | a | b | c |
/// +---+---+---+                      +---+---+---+
/// | 0 | 0 | 3 |  --  new group  -->  | 0 | 0 | 1 |
/// | 0 | 0 | 2 |                      | 0 | 0 | 2 |
/// | 0 | 0 | 1 |                      | 0 | 0 | 3 |
/// | 0 | 1 | 1 |  --  new group  -->  | 0 | 1 | 1 |
/// | 0 | 2 | 4 |  --  new group  -->  | 0 | 2 | 0 |
/// | 0 | 2 | 0 |                      | 0 | 2 | 4 |
/// | 1 | 0 | 5 |  --  new group  -->  | 1 | 0 | 5 |
/// +---+---+---+                      +---+---+---+
/// ```
///
/// # Buffering and Emitting Rows
///
/// [`PartialSortExec`] buffers rows only until it can *prove* a prefix group
/// will never be seen again, then sorts and emits buffered rows. A group is
/// guaranteed to never be seen again once a row with a *different* prefix
/// value arrives. This relies on the input's existing ordering guarantees.
///
/// Using the example from above, rows accumulate in the in-memory buffer in
/// batches. As long as the `(a, b)` prefix keeps repeating, more rows are
/// buffered.
///
/// ```text
///            Buffer
///        +---+---+---+
///        | a | b | c |
///        +---+---+---+
///        | 0 | 0 | 3 |
///        | 0 | 0 | 2 |
///        | 0 | 0 | 1 |
///        +---+---+---+
/// ```
///
/// Once a batch arrives that contains a new `(a, b)` prefix, e.g. `(0, 2)`:
/// every buffered row for previous prefixes may be emitted:
///
/// ```text
///            Buffer
///        +---+---+---+
///        | a | b | c |
///        +---+---+---+
///        | 0 | 0 | 3 |
///        | 0 | 0 | 2 |
///        | 0 | 0 | 1 |
///        | 0 | 1 | 1 |  <-- first row of new batch, new prefix
///        | 0 | 2 | 4 |  <-- new prefix
///        | 0 | 2 | 0 |
///        | 1 | 0 | 5 |  <-- last row of new batch, new prefix
///        +---+---+---+
/// ```
///
/// Once known complete, each prefix group is sorted by the remaining suffix
/// ordering and emitted as a [`RecordBatch`]. Any rows from the most recently
/// seen prefix remain buffered, as more rows with the same prefix may arrive in
/// future batches.
///
/// ```text
///          Emitted      <-- fully sorted on (a, b, c)
///        +---+---+---+
///        | a | b | c |
///        +---+---+---+
///        | 0 | 0 | 1 |   <-- completed group
///        | 0 | 0 | 2 |
///        | 0 | 0 | 3 |
///        | 0 | 1 | 1 |   <-- completed group
///        | 0 | 2 | 0 |   <-- completed group
///        | 0 | 2 | 4 |
///        +---+---+---+
///
///            Buffer
///        +---+---+---+
///        | a | b | c |
///        +---+---+---+
///        | 1 | 0 | 5 |   <-- (possibly) in progress group
///        +---+---+---+
/// ```
///
/// # Memory
///
/// For bounded inputs, the buffered rows are tracked in the memory pool. If a
/// prefix group grows so large that the reservation fails (for example, when
/// the prefix has very few distinct values), the stream falls back to the same
/// spilling sort that [`SortExec`] uses for the rest of its input. All rows
/// emitted before the fallback belong to completed prefix groups, so they sort
/// before every row that the fallback sorts and the output stays ordered.
///
/// Unbounded inputs never fall back, since a full sort of an unbounded input
/// would never produce output. Their buffered rows are not tracked.
///
/// [`SortExec`]: crate::sorts::sort::SortExec
#[derive(Debug, Clone)]
pub struct PartialSortExec {
    /// Input schema
    pub(crate) input: Arc<dyn ExecutionPlan>,
    /// Sort expressions
    expr: LexOrdering,
    /// Length of continuous matching columns of input that satisfy
    /// the required ordering for the sort
    common_prefix_length: usize,
    /// Containing all metrics set created during sort
    metrics_set: ExecutionPlanMetricsSet,
    /// Preserve partitions of input plan. If false, the input partitions
    /// will be sorted and merged into a single output partition.
    preserve_partitioning: bool,
    /// Fetch highest/lowest n results
    fetch: Option<usize>,
    /// Cache holding plan properties like equivalences, output partitioning etc.
    cache: Arc<PlanProperties>,
}

impl PartialSortExec {
    /// Create a new partial sort execution plan
    pub fn new(
        expr: LexOrdering,
        input: Arc<dyn ExecutionPlan>,
        common_prefix_length: usize,
    ) -> Self {
        debug_assert!(common_prefix_length > 0);
        let preserve_partitioning = false;
        let cache = Self::compute_properties(&input, expr.clone(), preserve_partitioning)
            .unwrap();
        Self {
            input,
            expr,
            common_prefix_length,
            metrics_set: ExecutionPlanMetricsSet::new(),
            preserve_partitioning,
            fetch: None,
            cache: Arc::new(cache),
        }
    }

    /// Whether this `PartialSortExec` preserves partitioning of the children
    pub fn preserve_partitioning(&self) -> bool {
        self.preserve_partitioning
    }

    /// Specify the partitioning behavior of this partial sort exec
    ///
    /// If `preserve_partitioning` is true, sorts each partition
    /// individually, producing one sorted stream for each input partition.
    ///
    /// If `preserve_partitioning` is false, sorts and merges all
    /// input partitions producing a single, sorted partition.
    pub fn with_preserve_partitioning(mut self, preserve_partitioning: bool) -> Self {
        self.preserve_partitioning = preserve_partitioning;
        Arc::make_mut(&mut self.cache).partitioning =
            Self::output_partitioning_helper(&self.input, self.preserve_partitioning);
        self
    }

    /// Modify how many rows to include in the result
    ///
    /// If None, then all rows will be returned, in sorted order.
    /// If Some, then only the top `fetch` rows will be returned.
    /// This can reduce the memory pressure required by the sort
    /// operation since rows that are not going to be included
    /// can be dropped.
    pub fn with_fetch(mut self, fetch: Option<usize>) -> Self {
        self.fetch = fetch;
        self
    }

    /// Input schema
    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// Sort expressions
    pub fn expr(&self) -> &LexOrdering {
        &self.expr
    }

    /// If `Some(fetch)`, limits output to only the first "fetch" items
    pub fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    /// Common prefix length
    pub fn common_prefix_length(&self) -> usize {
        self.common_prefix_length
    }

    fn output_partitioning_helper(
        input: &Arc<dyn ExecutionPlan>,
        preserve_partitioning: bool,
    ) -> Partitioning {
        // Get output partitioning:
        if preserve_partitioning {
            input.output_partitioning().clone()
        } else {
            Partitioning::UnknownPartitioning(1)
        }
    }

    /// This function creates the cache object that stores the plan properties such as schema, equivalence properties, ordering, partitioning, etc.
    fn compute_properties(
        input: &Arc<dyn ExecutionPlan>,
        sort_exprs: LexOrdering,
        preserve_partitioning: bool,
    ) -> Result<PlanProperties> {
        // Calculate equivalence properties; i.e. reset the ordering equivalence
        // class with the new ordering:
        let mut eq_properties = input.equivalence_properties().clone();
        eq_properties.reorder(sort_exprs)?;

        // Get output partitioning:
        let output_partitioning =
            Self::output_partitioning_helper(input, preserve_partitioning);

        Ok(PlanProperties::new(
            eq_properties,
            output_partitioning,
            input.pipeline_behavior(),
            input.boundedness(),
        ))
    }
}

impl DisplayAs for PartialSortExec {
    fn fmt_as(
        &self,
        t: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                let common_prefix_length = self.common_prefix_length;
                match self.fetch {
                    Some(fetch) => {
                        write!(
                            f,
                            "PartialSortExec: TopK(fetch={fetch}), expr=[{}], common_prefix_length=[{common_prefix_length}]",
                            self.expr
                        )
                    }
                    None => write!(
                        f,
                        "PartialSortExec: expr=[{}], common_prefix_length=[{common_prefix_length}]",
                        self.expr
                    ),
                }
            }
            DisplayFormatType::TreeRender => match self.fetch {
                Some(fetch) => {
                    writeln!(f, "{}", self.expr)?;
                    writeln!(f, "limit={fetch}")
                }
                None => {
                    writeln!(f, "{}", self.expr)
                }
            },
        }
    }
}

impl ExecutionPlan for PartialSortExec {
    fn name(&self) -> &'static str {
        "PartialSortExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        Some(Arc::new(self.clone().with_fetch(limit)))
    }

    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // Only push down projections that narrow the schema.
        if projection.expr().len() >= projection.input().schema().fields().len() {
            return Ok(None);
        }
        let Some(updated_exprs) = update_ordering(self.expr.clone(), projection.expr())?
        else {
            return Ok(None);
        };
        Ok(Some(Arc::new(
            PartialSortExec::new(
                updated_exprs,
                make_with_child(projection, &self.input)?,
                self.common_prefix_length,
            )
            .with_fetch(self.fetch)
            .with_preserve_partitioning(self.preserve_partitioning),
        )))
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        // A sort keeps every row, so filters can move below it. With a fetch
        // they cannot, because that would change which rows are kept.
        if self.fetch.is_some() {
            return Ok(FilterDescription::all_unsupported(
                &parent_filters,
                &self.children(),
            ));
        }
        FilterDescription::from_children(parent_filters, &self.children())
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> crate::InputDistributionRequirements {
        crate::InputDistributionRequirements::new(if self.preserve_partitioning {
            vec![Distribution::UnspecifiedDistribution]
        } else {
            vec![Distribution::SinglePartition]
        })
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        let prefix = self.expr[..self.common_prefix_length].to_vec();
        vec![LexOrdering::new(prefix).map(OrderingRequirements::from)]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        crate::apply_expression_roots(
            self.expr.iter().map(|sort_expr| &sort_expr.expr),
            f,
        )
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        validate_child_count!(self, children);
        match options.children_properties {
            ChildrenPropertiesMode::Keep => Ok(Arc::new(Self {
                input: children.swap_remove(0),
                metrics_set: ExecutionPlanMetricsSet::new(),
                ..Self::clone(&*self)
            })),
            ChildrenPropertiesMode::Recompute => {
                let new_partial_sort = PartialSortExec::new(
                    self.expr.clone(),
                    Arc::clone(&children[0]),
                    self.common_prefix_length,
                )
                .with_fetch(self.fetch)
                .with_preserve_partitioning(self.preserve_partitioning);

                Ok(Arc::new(new_partial_sort))
            }
        }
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

    fn with_new_children_and_same_properties(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        trace!(
            "Start PartialSortExec::execute for partition {} of context session_id {} and task_id {:?}",
            partition,
            context.session_id(),
            context.task_id()
        );

        let input = self.input.execute(partition, Arc::clone(&context))?;

        trace!("End PartialSortExec's input.execute for partition: {partition}");

        // Make sure common prefix length is larger than 0
        // Otherwise, we should use SortExec.
        debug_assert!(self.common_prefix_length > 0);

        let baseline_metrics = BaselineMetrics::new(&self.metrics_set, partition);
        let spill_fallback = match self.input.boundedness() {
            Boundedness::Bounded => {
                let reservation =
                    MemoryConsumer::new(format!("PartialSortExec[{partition}]"))
                        .with_can_spill(true)
                        .register(&context.runtime_env().memory_pool);
                Some(SpillFallback {
                    partition,
                    context: Arc::clone(&context),
                    metrics_set: self.metrics_set.clone(),
                    reservation,
                    buffered_memory: RecordBatchMemoryTracker::new(),
                    fallback_count: MetricBuilder::new(&self.metrics_set)
                        .counter("full_sort_fallbacks", partition),
                })
            }
            Boundedness::Unbounded { .. } => None,
        };

        Ok(Box::pin(PartialSortStream {
            input,
            expr: self.expr.clone(),
            common_prefix_length: self.common_prefix_length,
            suffix_ordering: LexOrdering::new(
                self.expr.iter().skip(self.common_prefix_length).cloned(),
            ),
            pending_prefix_batches: vec![],
            fetch: self.fetch,
            is_closed: false,
            batch_size: context.session_config().batch_size().max(1),
            sorted_output: None,
            spill_fallback,
            fallback_stream: None,
            baseline_metrics,
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics_set.clone_inner())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(Arc::clone(&input_stats[0]))
    }
}

struct PartialSortStream {
    /// The input plan
    input: SendableRecordBatchStream,
    /// Sort expressions
    expr: LexOrdering,
    /// Length of prefix common to input ordering and required ordering of plan
    /// should be more than 0 otherwise PartialSort is not applicable
    common_prefix_length: usize,
    /// Sort expressions not already satisfied by the input ordering
    suffix_ordering: Option<LexOrdering>,
    /// Fragments of the trailing prefix group that is not ready for sort
    pending_prefix_batches: Vec<RecordBatch>,
    /// Fetch top N results
    fetch: Option<usize>,
    /// Whether the stream has finished returning all of its data or not
    is_closed: bool,
    /// Target number of rows per output batch
    batch_size: usize,
    /// Sorted prefix groups that have not been returned completely
    sorted_output: Option<SortedOutput>,
    /// Set for bounded inputs: tracks buffered memory and holds what is needed
    /// to fall back to a spilling full sort when the reservation fails.
    spill_fallback: Option<SpillFallback>,
    /// Output of the spilling full sort, once the stream has fallen back
    fallback_stream: Option<SendableRecordBatchStream>,
    /// Execution metrics
    baseline_metrics: BaselineMetrics,
}

/// State needed to track buffered memory and, if a prefix group does not fit,
/// to sort the rest of the input with [`ExternalSorter`].
struct SpillFallback {
    partition: usize,
    context: Arc<TaskContext>,
    metrics_set: ExecutionPlanMetricsSet,
    /// Covers the buffered batches and the sort of completed prefix groups
    reservation: MemoryReservation,
    /// Memory of every batch the stream holds: the pending and completed prefix
    /// groups and the queued output. These batches can share buffers (the input
    /// may be slices of one large batch, and each input batch is itself split at
    /// the last prefix boundary), and a shared buffer is counted once.
    buffered_memory: RecordBatchMemoryTracker,
    /// Number of times this partition fell back to a full sort (0 or 1)
    fallback_count: Count,
}

/// Describes completed prefix groups without concatenating their backing batches.
///
/// The batches are treated as one logical batch. For example, batches with 3 and
/// 5 rows have `batch_ends = [3, 8]`. With `prefix_ends = [5, 8]`, the first
/// prefix consists of rows `0..3` from the first batch and rows `0..2` from the
/// second batch, while the second prefix consists of rows `2..5` from the second
/// batch.
///
/// This mapping lets the multi-prefix path concatenate only suffix sort columns
/// for prefixes spanning batches. Payload columns remain in their original
/// batches until the final interleave materializes the output.
#[derive(Debug)]
struct CompletedPrefixes {
    /// Backing batches containing only completed prefix groups.
    batches: Vec<RecordBatch>,
    /// Exclusive logical row offset for each backing batch.
    batch_ends: Vec<usize>,
    /// Exclusive logical row offset for each completed prefix group.
    prefix_ends: Vec<usize>,
}

impl CompletedPrefixes {
    fn new(batches: Vec<RecordBatch>, prefix_ends: Vec<usize>) -> Self {
        debug_assert!(!batches.is_empty());
        debug_assert!(batches.iter().all(|batch| batch.num_rows() > 0));
        debug_assert!(prefix_ends.windows(2).all(|ends| ends[0] < ends[1]));

        let mut total_rows = 0;
        let batch_ends = batches
            .iter()
            .map(|batch| {
                total_rows += batch.num_rows();
                total_rows
            })
            .collect::<Vec<_>>();
        debug_assert_eq!(prefix_ends.last().copied(), Some(total_rows));

        Self {
            batches,
            batch_ends,
            prefix_ends,
        }
    }

    fn single(batches: Vec<RecordBatch>) -> Self {
        let total_rows = batches.iter().map(RecordBatch::num_rows).sum();
        Self::new(batches, vec![total_rows])
    }

    fn num_prefixes(&self) -> usize {
        self.prefix_ends.len()
    }

    fn into_batches(self) -> Vec<RecordBatch> {
        self.batches
    }

    /// Estimates the memory needed to sort the completed groups, in addition to
    /// the batches themselves: the row indices, and one copy of the rows for the
    /// concatenated sort columns and the output batch being built.
    fn sort_memory_size(&self) -> usize {
        // Rows of the interleave, and of the sort of one group
        const INDEX_BYTES_PER_ROW: usize =
            size_of::<(usize, usize)>() + size_of::<usize>() + size_of::<u32>();

        let num_rows = self.batch_ends.last().copied().unwrap_or(0);
        let mut total = num_rows * INDEX_BYTES_PER_ROW;
        for column in 0..self.batches[0].num_columns() {
            let mut counter = RecordBatchMemoryCounter::new();
            let mut sliced_bytes = 0_usize;
            let mut dictionary_bytes = 0_usize;
            for batch in &self.batches {
                let array = batch.column(column);
                let unique_bytes = counter.count_array(array.as_ref());
                let data = array.to_data();
                let values_bytes = dictionary_values_size(&data);
                dictionary_bytes = dictionary_bytes.saturating_add(values_bytes);
                // The slice size includes the dictionaries, which are added below
                sliced_bytes = sliced_bytes.saturating_add(
                    data.get_slice_memory_size()
                        .unwrap_or(unique_bytes)
                        .saturating_sub(values_bytes),
                );
            }
            // Slices of nested and view arrays report data outside of the slice,
            // so do not count more than the buffers hold. An output batch can
            // contain the dictionary of every input batch, even if they are all
            // the same.
            total = total
                .saturating_add(sliced_bytes.min(counter.memory_usage()))
                .saturating_add(dictionary_bytes);
        }
        total
    }

    /// Returns each prefix range in the logical concatenation of `batches`.
    fn prefix_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.prefix_ends.iter().copied().scan(0, |start, end| {
            let range = *start..end;
            *start = end;
            Some(range)
        })
    }

    /// Splits a logical row range into its physical batch-local ranges.
    fn fragments(
        &self,
        logical_range: Range<usize>,
    ) -> impl Iterator<Item = (usize, Range<usize>)> + '_ {
        debug_assert!(logical_range.start < logical_range.end);
        debug_assert!(logical_range.end <= self.batch_ends.last().copied().unwrap());
        let first_batch = self
            .batch_ends
            .partition_point(|batch_end| *batch_end <= logical_range.start);
        let end_batch = self
            .batch_ends
            .partition_point(|batch_end| *batch_end < logical_range.end)
            + 1;
        (first_batch..end_batch).map(move |batch_index| {
            let batch_end = self.batch_ends[batch_index];
            let batch_start = if batch_index == 0 {
                0
            } else {
                self.batch_ends[batch_index - 1]
            };
            let fragment_start = logical_range.start.max(batch_start);
            let fragment_end = logical_range.end.min(batch_end);
            (
                batch_index,
                (fragment_start - batch_start)..(fragment_end - batch_start),
            )
        })
    }

    /// Maps a logical row offset to the `(batch index, row index)` required by
    /// the final interleave.
    fn source_row(&self, logical_row: usize) -> (usize, usize) {
        debug_assert!(logical_row < self.batch_ends.last().copied().unwrap());
        let last_batch_index = self.batches.len() - 1;
        let last_batch_start = if last_batch_index == 0 {
            0
        } else {
            self.batch_ends[last_batch_index - 1]
        };
        if logical_row >= last_batch_start {
            return (last_batch_index, logical_row - last_batch_start);
        }

        let batch_index = self
            .batch_ends
            .partition_point(|batch_end| *batch_end <= logical_row);
        let batch_start = if batch_index == 0 {
            0
        } else {
            self.batch_ends[batch_index - 1]
        };
        (batch_index, logical_row - batch_start)
    }

    /// Builds the suffix sort columns for one prefix, concatenating only when
    /// that prefix spans more than one backing batch.
    fn gather_sort_columns(
        &self,
        prefix_range: Range<usize>,
        sort_columns_by_batch: &[Vec<SortColumn>],
        suffix_ordering: &LexOrdering,
    ) -> Result<Vec<SortColumn>> {
        let fragments = self.fragments(prefix_range).collect::<Vec<_>>();
        suffix_ordering
            .iter()
            .enumerate()
            .map(|(sort_index, expr)| {
                let values = fragments
                    .iter()
                    .map(|(batch_index, row_range)| {
                        let values =
                            &sort_columns_by_batch[*batch_index][sort_index].values;
                        if row_range == &(0..self.batches[*batch_index].num_rows()) {
                            Arc::clone(values)
                        } else {
                            values.slice(row_range.start, row_range.len())
                        }
                    })
                    .collect::<Vec<_>>();
                let values = if values.len() == 1 {
                    Arc::clone(&values[0])
                } else {
                    let values = values
                        .iter()
                        .map(|values| values.as_ref())
                        .collect::<Vec<_>>();
                    concat(&values)?
                };
                Ok(SortColumn {
                    values,
                    options: Some(expr.options),
                })
            })
            .collect()
    }
}

impl Stream for PartialSortStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = self.poll_next_inner(cx);
        self.baseline_metrics.record_poll(poll)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // we can't predict the size of incoming batches so re-use the size hint from the input
        self.input.size_hint()
    }
}

impl RecordBatchStream for PartialSortStream {
    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }
}

impl PartialSortStream {
    fn poll_next_inner(
        self: &mut Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        loop {
            if let Some(batch) = self.next_sorted_batch() {
                return Poll::Ready(Some(batch));
            }
            if self.is_closed {
                return Poll::Ready(None);
            }
            // Check if we've already reached the fetch limit
            if self.fetch == Some(0) {
                self.close();
                return Poll::Ready(None);
            }

            if let Some(fallback_stream) = self.fallback_stream.as_mut() {
                return match ready!(fallback_stream.poll_next_unpin(cx)) {
                    Some(Ok(batch)) => {
                        let batch = match self.fetch {
                            Some(fetch) => {
                                let rows = fetch.min(batch.num_rows());
                                self.fetch = Some(fetch - rows);
                                batch.slice(0, rows)
                            }
                            None => batch,
                        };
                        Poll::Ready(Some(Ok(batch)))
                    }
                    Some(Err(e)) => Poll::Ready(Some(Err(e))),
                    None => {
                        self.close();
                        Poll::Ready(None)
                    }
                };
            }

            match ready!(self.input.poll_next_unpin(cx)) {
                Some(Ok(batch)) => {
                    if batch.num_rows() == 0 {
                        continue;
                    }

                    let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                    let _timer = elapsed_compute.timer();
                    let prefix_ranges = self.get_prefix_ranges(&batch)?;
                    let boundary_changed = self
                        .pending_prefix_batches
                        .last()
                        .map(|previous| {
                            self.prefix_changed_at_batch_boundary(previous, &batch)
                        })
                        .transpose()?
                        .unwrap_or(false);

                    let completed = if prefix_ranges.len() >= 2 {
                        let trailing_range = prefix_ranges.last().unwrap();
                        let trailing_batch =
                            batch.slice(trailing_range.start, trailing_range.len());
                        let completed_batch = batch.slice(0, trailing_range.start);

                        let mut completed_batches =
                            std::mem::take(&mut self.pending_prefix_batches);
                        let pending_rows = completed_batches
                            .iter()
                            .map(RecordBatch::num_rows)
                            .sum::<usize>();
                        let mut completed_prefix_ends = Vec::with_capacity(
                            prefix_ranges.len() + usize::from(boundary_changed),
                        );
                        if pending_rows > 0 && boundary_changed {
                            completed_prefix_ends.push(pending_rows);
                        }
                        completed_prefix_ends.extend(
                            prefix_ranges[..prefix_ranges.len() - 1]
                                .iter()
                                .map(|range| pending_rows + range.end),
                        );

                        self.retain(&completed_batch);
                        self.retain(&trailing_batch);
                        completed_batches.push(completed_batch);
                        self.pending_prefix_batches.push(trailing_batch);
                        Some(CompletedPrefixes::new(
                            completed_batches,
                            completed_prefix_ends,
                        ))
                    } else if boundary_changed {
                        let completed_batches =
                            std::mem::take(&mut self.pending_prefix_batches);
                        self.retain(&batch);
                        self.pending_prefix_batches.push(batch);
                        Some(CompletedPrefixes::single(completed_batches))
                    } else {
                        self.retain(&batch);
                        self.pending_prefix_batches.push(batch);
                        None
                    };

                    if !self.try_reserve_buffered(completed.as_ref()) {
                        let mut batches = completed
                            .map(CompletedPrefixes::into_batches)
                            .unwrap_or_default();
                        batches.append(&mut self.pending_prefix_batches);
                        self.start_fallback(batches)?;
                        continue;
                    }

                    if let Some(completed) = completed {
                        self.sort_completed_prefixes(completed)?;
                        self.shrink_reservation_to_buffered();
                    }
                }
                Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                None => {
                    let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
                    let _timer = elapsed_compute.timer();
                    // Once input is consumed, the trailing prefix is complete.
                    let completed_batches =
                        std::mem::take(&mut self.pending_prefix_batches);
                    if completed_batches.is_empty() {
                        self.close();
                        continue;
                    }
                    let completed = CompletedPrefixes::single(completed_batches);
                    if !self.try_reserve_buffered(Some(&completed)) {
                        // The input is exhausted, so the fallback must not poll it again.
                        let input_schema = self.input.schema();
                        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
                        self.start_fallback(completed.into_batches())?;
                        continue;
                    }
                    // Release the input pipeline's resources before sorting.
                    let input_schema = self.input.schema();
                    self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
                    self.sort_completed_prefixes(completed)?;
                    self.close();
                }
            }
        }
    }

    /// Marks the stream finished and releases the input and any reservation.
    /// Queued output is still returned.
    fn close(&mut self) {
        self.is_closed = true;
        let input_schema = self.input.schema();
        self.input = Box::pin(EmptyRecordBatchStream::new(input_schema));
        self.fallback_stream = None;
        let pending_batches = std::mem::take(&mut self.pending_prefix_batches);
        self.release_all(&pending_batches);
        self.shrink_reservation_to_buffered();
    }

    /// Returns the next batch of `sorted_output`, if there is any left.
    fn next_sorted_batch(&mut self) -> Option<Result<RecordBatch>> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let _timer = elapsed_compute.timer();
        match self.sorted_output.take()? {
            SortedOutput::Batch(batch) => {
                self.release(&batch);
                self.shrink_reservation_to_buffered();
                (batch.num_rows() > 0).then_some(Ok(batch))
            }
            SortedOutput::Interleave {
                batches,
                indices,
                emitted,
            } => {
                let end = indices.len().min(emitted + self.batch_size);
                let result = (emitted < end)
                    .then(|| interleave_batches(&batches, &indices[emitted..end]));
                if end < indices.len() && matches!(result, Some(Ok(_))) {
                    self.sorted_output = Some(SortedOutput::Interleave {
                        batches,
                        indices,
                        emitted: end,
                    });
                } else {
                    self.release_all(&batches);
                    self.shrink_reservation_to_buffered();
                }
                result
            }
        }
    }

    /// Counts the memory of a batch the stream starts to hold.
    fn retain(&mut self, batch: &RecordBatch) {
        if let Some(spill_fallback) = &mut self.spill_fallback {
            spill_fallback.buffered_memory.count_batch(batch);
        }
    }

    /// Releases the memory of a batch the stream no longer holds.
    fn release(&mut self, batch: &RecordBatch) {
        if let Some(spill_fallback) = &mut self.spill_fallback {
            spill_fallback.buffered_memory.uncount_batch(batch);
        }
    }

    fn release_all(&mut self, batches: &[RecordBatch]) {
        for batch in batches {
            self.release(batch);
        }
    }

    /// Resizes the reservation to cover all buffered batches, plus what is
    /// needed to sort the completed ones. Returns `false` if the memory pool
    /// refuses, in which case the caller should fall back to a full sort.
    /// Always returns `true` for unbounded inputs, which are not tracked.
    fn try_reserve_buffered(&self, completed: Option<&CompletedPrefixes>) -> bool {
        let Some(spill_fallback) = &self.spill_fallback else {
            return true;
        };
        let sort_bytes = completed
            .map(CompletedPrefixes::sort_memory_size)
            .unwrap_or(0);
        spill_fallback
            .reservation
            .try_resize(
                spill_fallback
                    .buffered_memory
                    .memory_usage()
                    .saturating_add(sort_bytes),
            )
            .is_ok()
    }

    /// Resizes the reservation to the batches that are still buffered. Keeps
    /// the memory reserved for sorting until the sorted output is complete.
    fn shrink_reservation_to_buffered(&self) {
        if matches!(self.sorted_output, Some(SortedOutput::Interleave { .. })) {
            return;
        }
        if let Some(spill_fallback) = &self.spill_fallback {
            spill_fallback
                .reservation
                .resize(spill_fallback.buffered_memory.memory_usage());
        }
    }

    /// Sorts `buffered` and the rest of the input with a spilling
    /// [`ExternalSorter`], and returns its output from now on.
    ///
    /// Every row already emitted belongs to a completed prefix group, and the
    /// input is ordered by the prefix, so all rows still to come sort after
    /// them. Sorting the remainder by the full ordering keeps output ordered.
    fn start_fallback(&mut self, buffered: Vec<RecordBatch>) -> Result<()> {
        let spill_fallback = self
            .spill_fallback
            .as_ref()
            .expect("fallback is only started for bounded inputs");
        let context = Arc::clone(&spill_fallback.context);
        let partition = spill_fallback.partition;
        let schema = self.input.schema();
        let batch_size = context.session_config().batch_size();

        let sorter = match self.fetch {
            // With a fetch, keep only the top rows like `SortExec` does. The
            // input is ordered by the prefix, so `TopK` can also stop early.
            Some(fetch) => {
                let filter = Arc::new(DynamicFilterPhysicalExpr::new(
                    self.expr.iter().map(|e| Arc::clone(&e.expr)).collect(),
                    lit(true),
                ));
                FallbackSorter::TopK(Box::new(TopK::try_new(
                    partition,
                    Arc::clone(&schema),
                    self.expr[..self.common_prefix_length].to_vec(),
                    self.expr.clone(),
                    fetch,
                    batch_size,
                    context.runtime_env(),
                    // `TopK` records its own output rows, which this stream
                    // already counts.
                    &ExecutionPlanMetricsSet::new(),
                    Arc::new(RwLock::new(TopKDynamicFilters::new(filter))),
                )?))
            }
            None => {
                let execution_options = &context.session_config().options().execution;
                let metrics = ExternalSorterMetrics::new_with_baseline(
                    &spill_fallback.metrics_set,
                    partition,
                    self.baseline_metrics.intermediate(),
                );
                FallbackSorter::External(Box::new(ExternalSorter::new_with_metrics(
                    partition,
                    Arc::clone(&schema),
                    self.expr.clone(),
                    batch_size,
                    execution_options.sort_spill_reservation_bytes,
                    execution_options.sort_in_place_threshold_bytes,
                    context.session_config().spill_compression(),
                    metrics,
                    context.runtime_env(),
                )?))
            }
        };
        let spill_fallback = self.spill_fallback.take().unwrap();
        spill_fallback.reservation.free();
        spill_fallback.fallback_count.add(1);

        let input = std::mem::replace(
            &mut self.input,
            Box::pin(EmptyRecordBatchStream::new(Arc::clone(&schema))),
        );
        let batches = futures::stream::iter(buffered.into_iter().map(Ok)).chain(input);
        let stream = match sorter {
            FallbackSorter::External(mut sorter) => futures::stream::once(async move {
                let mut batches = batches;
                while let Some(batch) = batches.next().await {
                    let batch = match batch {
                        Ok(batch) => batch,
                        Err(error) => {
                            sorter.abort_in_progress_spill().await;
                            return Err(error);
                        }
                    };
                    if let Err(error) = sorter.insert_batch(batch).await {
                        sorter.abort_in_progress_spill().await;
                        return Err(error);
                    }
                }
                drop(batches);
                sorter.sort().await
            })
            .try_flatten()
            .boxed(),
            FallbackSorter::TopK(mut topk) => futures::stream::once(async move {
                let mut batches = batches;
                while let Some(batch) = batches.next().await {
                    topk.insert_batch(batch?)?;
                    if topk.finished {
                        break;
                    }
                }
                drop(batches);
                topk.emit()
            })
            .try_flatten()
            .boxed(),
        };
        self.fallback_stream =
            Some(Box::pin(RecordBatchStreamAdapter::new(schema, stream)));
        Ok(())
    }

    /// Sorts the completed prefix groups and stores them in `sorted_output`.
    fn sort_completed_prefixes(&mut self, completed: CompletedPrefixes) -> Result<()> {
        // A single prefix in a single batch is at most one input batch. Larger
        // groups go through the interleave path, which never concatenates the
        // payload and produces output in `batch_size` chunks.
        let (sorted_output, rows) = match completed.batches.as_slice() {
            [batch] if completed.num_prefixes() == 1 => {
                let sorted = self.sort_single_prefix(batch)?;
                self.retain(&sorted);
                self.release(batch);
                let rows = sorted.num_rows();
                (SortedOutput::Batch(sorted), rows)
            }
            _ => {
                let indices = self.sort_multiple_prefixes(&completed)?;
                let rows = indices.len();
                let output = SortedOutput::Interleave {
                    batches: completed.into_batches(),
                    indices,
                    emitted: 0,
                };
                (output, rows)
            }
        };
        self.sorted_output = Some(sorted_output);

        if let Some(remaining_fetch) = self.fetch {
            self.fetch = Some(remaining_fetch - rows);
        }
        Ok(())
    }

    fn sort_single_prefix(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        if let Some(suffix_ordering) = &self.suffix_ordering {
            sort_batch(batch, suffix_ordering, self.fetch)
        } else {
            let row_count = self
                .fetch
                .unwrap_or_else(|| batch.num_rows())
                .min(batch.num_rows());
            Ok(batch.slice(0, row_count))
        }
    }

    /// Returns the sorted rows as `(batch index, row index)` pairs.
    fn sort_multiple_prefixes(
        &self,
        completed: &CompletedPrefixes,
    ) -> Result<Vec<(usize, usize)>> {
        // Evaluate suffix expressions once per source batch, then sort each
        // prefix independently.
        let sort_columns_by_batch = completed
            .batches
            .iter()
            .map(|batch| {
                self.suffix_ordering
                    .iter()
                    .flat_map(|exprs| exprs.iter())
                    .map(|expr| expr.evaluate_to_sort_column(batch))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut remaining_fetch = self.fetch.unwrap_or(usize::MAX);
        let total_rows = completed.batch_ends.last().copied().unwrap_or(0);
        let mut interleave_indices = Vec::with_capacity(remaining_fetch.min(total_rows));
        let mut sorted_indices: Vec<usize> = Vec::new();

        for prefix_range in completed.prefix_ranges() {
            if remaining_fetch == 0 {
                break;
            }

            let row_count = prefix_range.len();
            // A single row needs no sort. Sorting each one is what dominates
            // when the prefix is close to unique.
            if row_count == 1 {
                interleave_indices.push(completed.source_row(prefix_range.start));
                remaining_fetch -= 1;
                continue;
            }
            let prefix_fetch = remaining_fetch.min(row_count);
            sorted_indices.clear();
            if let Some(suffix_ordering) = &self.suffix_ordering {
                let sort_columns = completed.gather_sort_columns(
                    prefix_range.clone(),
                    &sort_columns_by_batch,
                    suffix_ordering,
                )?;
                let fetch = (prefix_fetch < row_count).then_some(prefix_fetch);
                sorted_indices.extend(
                    lexsort_to_indices(&sort_columns, fetch)?
                        .values()
                        .iter()
                        .map(|idx| *idx as usize),
                );
            } else {
                sorted_indices.extend(0..prefix_fetch);
            }

            interleave_indices.extend(
                sorted_indices
                    .iter()
                    .map(|&index| completed.source_row(prefix_range.start + index)),
            );
            remaining_fetch -= prefix_fetch;
        }

        Ok(interleave_indices)
    }

    fn get_prefix_ranges(&self, batch: &RecordBatch) -> Result<Vec<Range<usize>>> {
        let common_prefix_sort_keys = (0..self.common_prefix_length)
            .map(|idx| self.expr[idx].evaluate_to_sort_column(batch))
            .collect::<Result<Vec<_>>>()?;
        evaluate_partition_ranges(batch.num_rows(), &common_prefix_sort_keys)
    }

    fn prefix_changed_at_batch_boundary(
        &self,
        previous_batch: &RecordBatch,
        batch: &RecordBatch,
    ) -> Result<bool> {
        debug_assert!(previous_batch.num_rows() > 0);
        debug_assert!(batch.num_rows() > 0);
        let previous_row = previous_batch.slice(previous_batch.num_rows() - 1, 1);
        let current_row = batch.slice(0, 1);

        for sort_expr in self.expr.iter().take(self.common_prefix_length) {
            let previous_key = sort_expr.evaluate_to_sort_column(&previous_row)?;
            let current_key = sort_expr.evaluate_to_sort_column(&current_row)?;
            let comparator = make_comparator(
                previous_key.values.as_ref(),
                current_key.values.as_ref(),
                sort_expr.options,
            )?;
            if !comparator(0, 0).is_eq() {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

enum FallbackSorter {
    External(Box<ExternalSorter>),
    TopK(Box<TopK>),
}

/// Sorted prefix groups, returned one output batch at a time.
enum SortedOutput {
    /// A single sorted batch
    Batch(RecordBatch),
    /// The rows of `batches` in sorted order. Each output batch is only built
    /// when it is polled, because it can be much larger than its rows: for
    /// dictionary columns it can contain the dictionary of every input batch.
    Interleave {
        batches: Vec<RecordBatch>,
        /// `(batch index, row index)` of each output row
        indices: Vec<(usize, usize)>,
        /// Number of `indices` already returned
        emitted: usize,
    },
}

fn interleave_batches(
    batches: &[RecordBatch],
    indices: &[(usize, usize)],
) -> Result<RecordBatch> {
    if batches[0].num_columns() == 0 {
        let options = RecordBatchOptions::new().with_row_count(Some(indices.len()));
        return Ok(RecordBatch::try_new_with_options(
            batches[0].schema(),
            vec![],
            &options,
        )?);
    }
    let batches = batches.iter().collect::<Vec<_>>();
    Ok(interleave_record_batch(&batches, indices)?)
}

/// Size of the values of all dictionaries in `data`, including nested ones.
fn dictionary_values_size(data: &ArrayData) -> usize {
    if matches!(data.data_type(), DataType::Dictionary(_, _)) {
        return data.child_data()[0].get_slice_memory_size().unwrap_or(0);
    }
    data.child_data().iter().map(dictionary_values_size).sum()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow::array::*;
    use arrow::compute::{SortOptions, concat_batches};
    use arrow::datatypes::*;
    use datafusion_common::test_util::batches_to_string;
    use datafusion_common::utils::memory::get_record_batch_memory_size;
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use futures::FutureExt;
    use insta::allow_duplicates;
    use insta::assert_snapshot;
    use itertools::Itertools;

    use crate::collect;
    use crate::expressions::PhysicalSortExpr;
    use crate::expressions::col;
    use crate::sorts::sort::SortExec;
    use crate::test;
    use crate::test::TestMemoryExec;
    use crate::test::assert_is_pending;
    use crate::test::exec::{BlockingExec, assert_strong_count_converges_to_zero};

    use super::*;

    #[tokio::test]
    async fn test_partial_sort() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let source = test::build_table_scan_i32(
            ("a", &vec![0, 0, 0, 1, 1, 1]),
            ("b", &vec![1, 1, 2, 2, 3, 3]),
            ("c", &vec![1, 0, 5, 4, 3, 2]),
        );
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
        ]);
        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };

        let partial_sort_exec = Arc::new(PartialSortExec::new(
            [
                PhysicalSortExpr {
                    expr: col("a", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("b", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("c", &schema)?,
                    options: option_asc,
                },
            ]
            .into(),
            Arc::clone(&source),
            2,
        ));

        let result = collect(partial_sort_exec, Arc::clone(&task_ctx)).await?;

        assert_eq!(2, result.len());
        allow_duplicates! {
            assert_snapshot!(batches_to_string(&result), @r"
            +---+---+---+
            | a | b | c |
            +---+---+---+
            | 0 | 1 | 0 |
            | 0 | 1 | 1 |
            | 0 | 2 | 5 |
            | 1 | 2 | 4 |
            | 1 | 3 | 2 |
            | 1 | 3 | 3 |
            +---+---+---+
            ");
        }
        assert_eq!(
            task_ctx.runtime_env().memory_pool.reserved(),
            0,
            "The sort should have returned all memory used back to the memory manager"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_with_fetch() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let source = test::build_table_scan_i32(
            ("a", &vec![0, 0, 1, 1, 1]),
            ("b", &vec![1, 2, 2, 3, 3]),
            ("c", &vec![4, 3, 2, 1, 0]),
        );
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
        ]);
        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };

        for common_prefix_length in [1, 2] {
            let partial_sort_exec = Arc::new(
                PartialSortExec::new(
                    [
                        PhysicalSortExpr {
                            expr: col("a", &schema)?,
                            options: option_asc,
                        },
                        PhysicalSortExpr {
                            expr: col("b", &schema)?,
                            options: option_asc,
                        },
                        PhysicalSortExpr {
                            expr: col("c", &schema)?,
                            options: option_asc,
                        },
                    ]
                    .into(),
                    Arc::clone(&source),
                    common_prefix_length,
                )
                .with_fetch(Some(4)),
            );

            let result = collect(partial_sort_exec, Arc::clone(&task_ctx)).await?;

            assert_eq!(2, result.len());
            allow_duplicates! {
                assert_snapshot!(batches_to_string(&result), @r"
                +---+---+---+
                | a | b | c |
                +---+---+---+
                | 0 | 1 | 4 |
                | 0 | 2 | 3 |
                | 1 | 2 | 2 |
                | 1 | 3 | 0 |
                +---+---+---+
                ");
            }
            assert_eq!(
                task_ctx.runtime_env().memory_pool.reserved(),
                0,
                "The sort should have returned all memory used back to the memory manager"
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort2() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let source_tables = [
            test::build_table_scan_i32(
                ("a", &vec![0, 0, 0, 0, 1, 1, 1, 1]),
                ("b", &vec![1, 1, 3, 3, 4, 4, 2, 2]),
                ("c", &vec![7, 6, 5, 4, 3, 2, 1, 0]),
            ),
            test::build_table_scan_i32(
                ("a", &vec![0, 0, 0, 0, 1, 1, 1, 1]),
                ("b", &vec![1, 1, 3, 3, 2, 2, 4, 4]),
                ("c", &vec![7, 6, 5, 4, 1, 0, 3, 2]),
            ),
        ];
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
        ]);
        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };
        for (common_prefix_length, source) in
            [(1, &source_tables[0]), (2, &source_tables[1])]
        {
            let partial_sort_exec = Arc::new(PartialSortExec::new(
                [
                    PhysicalSortExpr {
                        expr: col("a", &schema)?,
                        options: option_asc,
                    },
                    PhysicalSortExpr {
                        expr: col("b", &schema)?,
                        options: option_asc,
                    },
                    PhysicalSortExpr {
                        expr: col("c", &schema)?,
                        options: option_asc,
                    },
                ]
                .into(),
                Arc::clone(source),
                common_prefix_length,
            ));

            let result = collect(partial_sort_exec, Arc::clone(&task_ctx)).await?;
            assert_eq!(2, result.len());
            assert_eq!(
                task_ctx.runtime_env().memory_pool.reserved(),
                0,
                "The sort should have returned all memory used back to the memory manager"
            );
            allow_duplicates! {
                assert_snapshot!(batches_to_string(&result), @r"
                +---+---+---+
                | a | b | c |
                +---+---+---+
                | 0 | 1 | 6 |
                | 0 | 1 | 7 |
                | 0 | 3 | 4 |
                | 0 | 3 | 5 |
                | 1 | 2 | 0 |
                | 1 | 2 | 1 |
                | 1 | 4 | 2 |
                | 1 | 4 | 3 |
                +---+---+---+
                ");
            }
        }
        Ok(())
    }

    fn prepare_partitioned_input() -> Arc<dyn ExecutionPlan> {
        let batch1 = test::build_table_i32(
            ("a", &vec![1; 100]),
            ("b", &(0..100).rev().collect()),
            ("c", &(0..100).rev().collect()),
        );
        let batch2 = test::build_table_i32(
            ("a", &[&vec![1; 25][..], &vec![2; 75][..]].concat()),
            ("b", &(100..200).rev().collect()),
            ("c", &(0..100).collect()),
        );
        let batch3 = test::build_table_i32(
            ("a", &[&vec![3; 50][..], &vec![4; 50][..]].concat()),
            ("b", &(150..250).rev().collect()),
            ("c", &(0..100).rev().collect()),
        );
        let batch4 = test::build_table_i32(
            ("a", &vec![4; 100]),
            ("b", &(50..150).rev().collect()),
            ("c", &(0..100).rev().collect()),
        );
        let schema = batch1.schema();

        TestMemoryExec::try_new_exec(
            &[vec![batch1, batch2, batch3, batch4]],
            Arc::clone(&schema),
            None,
        )
        .unwrap() as Arc<dyn ExecutionPlan>
    }

    #[test]
    fn requires_common_prefix_ordering() {
        let expr = [("a", 0), ("b", 1)].map(|(name, i)| {
            PhysicalSortExpr::new_default(Arc::new(crate::expressions::Column::new(
                name, i,
            )) as _)
        });
        let first = LexOrdering::from([expr[0].clone()]);
        let plan = PartialSortExec::new(expr.into(), prepare_partitioned_input(), 1);
        assert_eq!(
            plan.required_input_ordering(),
            vec![Some(OrderingRequirements::from(first))]
        );
    }

    #[tokio::test]
    async fn test_partitioned_input_partial_sort() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let mem_exec = prepare_partitioned_input();
        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };
        let option_desc = SortOptions {
            descending: false,
            nulls_first: false,
        };
        let schema = mem_exec.schema();
        let partial_sort_exec = PartialSortExec::new(
            [
                PhysicalSortExpr {
                    expr: col("a", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("b", &schema)?,
                    options: option_desc,
                },
                PhysicalSortExpr {
                    expr: col("c", &schema)?,
                    options: option_asc,
                },
            ]
            .into(),
            Arc::clone(&mem_exec),
            1,
        );
        let sort_exec = Arc::new(SortExec::new(
            partial_sort_exec.expr.clone(),
            Arc::clone(&partial_sort_exec.input),
        ));
        let result = collect(Arc::new(partial_sort_exec), Arc::clone(&task_ctx)).await?;
        assert_eq!(
            result.iter().map(|r| r.num_rows()).collect_vec(),
            [125, 125, 150]
        );

        assert_eq!(
            task_ctx.runtime_env().memory_pool.reserved(),
            0,
            "The sort should have returned all memory used back to the memory manager"
        );
        let partial_sort_result = concat_batches(&schema, &result).unwrap();
        let sort_result = collect(sort_exec, Arc::clone(&task_ctx)).await?;
        assert_eq!(sort_result[0], partial_sort_result);

        Ok(())
    }

    #[tokio::test]
    async fn test_partitioned_input_partial_sort_with_fetch() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let mem_exec = prepare_partitioned_input();
        let schema = mem_exec.schema();
        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };
        let option_desc = SortOptions {
            descending: false,
            nulls_first: false,
        };
        for (fetch_size, expected_batch_num_rows) in [
            (Some(50), vec![50]),
            (Some(120), vec![120]),
            (Some(150), vec![125, 25]),
            (Some(250), vec![125, 125]),
        ] {
            let partial_sort_exec = PartialSortExec::new(
                [
                    PhysicalSortExpr {
                        expr: col("a", &schema)?,
                        options: option_asc,
                    },
                    PhysicalSortExpr {
                        expr: col("b", &schema)?,
                        options: option_desc,
                    },
                    PhysicalSortExpr {
                        expr: col("c", &schema)?,
                        options: option_asc,
                    },
                ]
                .into(),
                Arc::clone(&mem_exec),
                1,
            )
            .with_fetch(fetch_size);

            let sort_exec = Arc::new(
                SortExec::new(
                    partial_sort_exec.expr.clone(),
                    Arc::clone(&partial_sort_exec.input),
                )
                .with_fetch(fetch_size),
            );
            let result =
                collect(Arc::new(partial_sort_exec), Arc::clone(&task_ctx)).await?;
            assert_eq!(
                result.iter().map(|r| r.num_rows()).collect_vec(),
                expected_batch_num_rows
            );

            assert_eq!(
                task_ctx.runtime_env().memory_pool.reserved(),
                0,
                "The sort should have returned all memory used back to the memory manager"
            );
            let partial_sort_result = concat_batches(&schema, &result)?;
            let sort_result = collect(sort_exec, Arc::clone(&task_ctx)).await?;
            assert_eq!(sort_result[0], partial_sort_result);
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_no_empty_batches() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let mem_exec = prepare_partitioned_input();
        let schema = mem_exec.schema();
        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };
        let fetch_size = Some(250);
        let partial_sort_exec = PartialSortExec::new(
            [
                PhysicalSortExpr {
                    expr: col("a", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("c", &schema)?,
                    options: option_asc,
                },
            ]
            .into(),
            Arc::clone(&mem_exec),
            1,
        )
        .with_fetch(fetch_size);

        let result = collect(Arc::new(partial_sort_exec), Arc::clone(&task_ctx)).await?;
        for rb in result {
            assert!(rb.num_rows() > 0);
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_sort_metadata() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let field_metadata: HashMap<String, String> =
            vec![("foo".to_string(), "bar".to_string())]
                .into_iter()
                .collect();
        let schema_metadata: HashMap<String, String> =
            vec![("baz".to_string(), "barf".to_string())]
                .into_iter()
                .collect();

        let mut field = Field::new("field_name", DataType::UInt64, true);
        field.set_metadata(field_metadata.clone());
        let schema = Schema::new_with_metadata(vec![field], schema_metadata.clone());
        let schema = Arc::new(schema);

        let data: ArrayRef =
            Arc::new(vec![1, 1, 2].into_iter().map(Some).collect::<UInt64Array>());

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![data])?;
        let input =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;

        let partial_sort_exec = Arc::new(PartialSortExec::new(
            [PhysicalSortExpr {
                expr: col("field_name", &schema)?,
                options: SortOptions::default(),
            }]
            .into(),
            input,
            1,
        ));

        let result: Vec<RecordBatch> = collect(partial_sort_exec, task_ctx).await?;
        let expected_batch = vec![
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(
                    vec![1, 1].into_iter().map(Some).collect::<UInt64Array>(),
                )],
            )?,
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(
                    vec![2].into_iter().map(Some).collect::<UInt64Array>(),
                )],
            )?,
        ];

        // Data is correct
        assert_eq!(&expected_batch, &result);

        // explicitly ensure the metadata is present
        assert_eq!(result[0].schema().fields()[0].metadata(), &field_metadata);
        assert_eq!(result[0].schema().metadata(), &schema_metadata);

        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_single_row_prefixes() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("prefix", DataType::Int32, false),
            Field::new("suffix", DataType::Int32, false),
        ]));
        let ordering: LexOrdering = [
            PhysicalSortExpr::new_default(col("prefix", &schema)?),
            PhysicalSortExpr::new_default(col("suffix", &schema)?),
        ]
        .into();
        let unique = (0..20).collect::<Vec<_>>();
        // Groups of 1, 3, 1, 1, 2, ... rows
        let mixed = vec![
            0, 1, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 7, 7, 8, 9, 9, 10, 11, 12,
        ];

        for prefixes in [unique, mixed] {
            let suffixes = (0..20).rev().collect::<Vec<_>>();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(prefixes)),
                    Arc::new(Int32Array::from(suffixes)),
                ],
            )?;
            for (input_rows, batch_size, fetch) in [1, 3, 7, 20]
                .into_iter()
                .cartesian_product([1, 4, 8192])
                .cartesian_product([None, Some(1), Some(6), Some(100)])
                .map(|((input_rows, batch_size), fetch)| (input_rows, batch_size, fetch))
            {
                let batches = (0..batch.num_rows())
                    .step_by(input_rows)
                    .map(|offset| {
                        batch.slice(offset, input_rows.min(batch.num_rows() - offset))
                    })
                    .collect::<Vec<_>>();
                let input: Arc<dyn ExecutionPlan> =
                    TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
                let task_ctx = Arc::new(TaskContext::default().with_session_config(
                    SessionConfig::new().with_batch_size(batch_size),
                ));
                let partial_sort = Arc::new(
                    PartialSortExec::new(ordering.clone(), Arc::clone(&input), 1)
                        .with_fetch(fetch),
                );
                let full_sort =
                    Arc::new(SortExec::new(ordering.clone(), input).with_fetch(fetch));
                let actual = collect(partial_sort, Arc::clone(&task_ctx)).await?;
                let expected = collect(full_sort, Arc::clone(&task_ctx)).await?;
                assert_eq!(
                    batches_to_string(&actual),
                    batches_to_string(&expected),
                    "input_rows={input_rows} batch_size={batch_size} fetch={fetch:?}",
                );
                assert!(
                    actual
                        .iter()
                        .all(|batch| batch.num_rows() <= batch_size.max(input_rows))
                );
                assert_eq!(task_ctx.runtime_env().memory_pool.reserved(), 0);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_cross_batch_null_nan_prefixes() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("prefix", DataType::Float64, true),
            Field::new("suffix", DataType::Int32, false),
        ]));
        let task_ctx = Arc::new(TaskContext::default());

        for (descending, nulls_first) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let options = SortOptions {
                descending,
                nulls_first,
            };
            let mut prefixes = vec![Some(1.0), Some(2.0), Some(f64::NAN)];
            if descending {
                prefixes.reverse();
            }
            if nulls_first {
                prefixes.insert(0, None);
            } else {
                prefixes.push(None);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Float64Array::from(
                        prefixes
                            .into_iter()
                            .flat_map(|prefix| [prefix; 4])
                            .collect::<Vec<_>>(),
                    )),
                    Arc::new(Int32Array::from([4, 3, 2, 1].repeat(4))),
                ],
            )?;
            // Each prefix occurs both within and across batches, with suffix
            // values requiring reordering across the batch boundaries.
            let batches = (0..batch.num_rows())
                .step_by(3)
                .map(|offset| batch.slice(offset, 3.min(batch.num_rows() - offset)))
                .collect::<Vec<_>>();
            let input: Arc<dyn ExecutionPlan> =
                TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
            let ordering: LexOrdering = [
                PhysicalSortExpr {
                    expr: col("prefix", &schema)?,
                    options,
                },
                PhysicalSortExpr {
                    expr: col("suffix", &schema)?,
                    options: SortOptions::default(),
                },
            ]
            .into();
            let partial_sort = Arc::new(PartialSortExec::new(
                ordering.clone(),
                Arc::clone(&input),
                1,
            ));
            let full_sort = Arc::new(SortExec::new(ordering, input));
            let actual = collect(partial_sort, Arc::clone(&task_ctx)).await?;
            let expected = collect(full_sort, Arc::clone(&task_ctx)).await?;
            assert_eq!(
                batches_to_string(&actual),
                batches_to_string(&expected),
                "prefix sort options: {options:?}",
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_lex_sort_by_float() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float32, true),
            Field::new("b", DataType::Float64, true),
            Field::new("c", DataType::Float64, true),
        ]));
        let option_asc = SortOptions {
            descending: false,
            nulls_first: true,
        };
        let option_desc = SortOptions {
            descending: true,
            nulls_first: true,
        };

        // define data.
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float32Array::from(vec![
                    Some(1.0_f32),
                    Some(1.0_f32),
                    Some(1.0_f32),
                    Some(2.0_f32),
                    Some(2.0_f32),
                    Some(3.0_f32),
                    Some(3.0_f32),
                    Some(3.0_f32),
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(20.0_f64),
                    Some(20.0_f64),
                    Some(40.0_f64),
                    Some(40.0_f64),
                    Some(f64::NAN),
                    None,
                    None,
                    Some(f64::NAN),
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(10.0_f64),
                    Some(20.0_f64),
                    Some(10.0_f64),
                    Some(100.0_f64),
                    Some(f64::NAN),
                    Some(100.0_f64),
                    None,
                    Some(f64::NAN),
                ])),
            ],
        )?;

        let partial_sort_exec = Arc::new(PartialSortExec::new(
            [
                PhysicalSortExpr {
                    expr: col("a", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("b", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("c", &schema)?,
                    options: option_desc,
                },
            ]
            .into(),
            TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)?,
            2,
        ));

        assert_eq!(
            DataType::Float32,
            *partial_sort_exec.schema().field(0).data_type()
        );
        assert_eq!(
            DataType::Float64,
            *partial_sort_exec.schema().field(1).data_type()
        );
        assert_eq!(
            DataType::Float64,
            *partial_sort_exec.schema().field(2).data_type()
        );

        let result: Vec<RecordBatch> = collect(
            Arc::clone(&partial_sort_exec) as Arc<dyn ExecutionPlan>,
            task_ctx,
        )
        .await?;
        assert_snapshot!(batches_to_string(&result), @r"
        +-----+------+-------+
        | a   | b    | c     |
        +-----+------+-------+
        | 1.0 | 20.0 | 20.0  |
        | 1.0 | 20.0 | 10.0  |
        | 1.0 | 40.0 | 10.0  |
        | 2.0 | 40.0 | 100.0 |
        | 2.0 | NaN  | NaN   |
        | 3.0 |      |       |
        | 3.0 |      | 100.0 |
        | 3.0 | NaN  | NaN   |
        +-----+------+-------+
        ");
        assert_eq!(result.len(), 2);
        let metrics = partial_sort_exec.metrics().unwrap();
        assert!(metrics.elapsed_compute().unwrap() > 0);
        assert_eq!(metrics.output_rows().unwrap(), 8);

        let columns = result[0].columns();

        assert_eq!(DataType::Float32, *columns[0].data_type());
        assert_eq!(DataType::Float64, *columns[1].data_type());
        assert_eq!(DataType::Float64, *columns[2].data_type());

        Ok(())
    }

    #[tokio::test]
    async fn test_drop_cancel() -> Result<()> {
        let task_ctx = Arc::new(TaskContext::default());
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float32, true),
            Field::new("b", DataType::Float32, true),
        ]));

        let blocking_exec = Arc::new(BlockingExec::new(Arc::clone(&schema), 1));
        let refs = blocking_exec.refs();
        let sort_exec = Arc::new(PartialSortExec::new(
            [PhysicalSortExpr {
                expr: col("a", &schema)?,
                options: SortOptions::default(),
            }]
            .into(),
            blocking_exec,
            1,
        ));

        let fut = collect(sort_exec, Arc::clone(&task_ctx));
        let mut fut = fut.boxed();

        assert_is_pending(&mut fut);
        drop(fut);
        assert_strong_count_converges_to_zero(refs).await;

        assert_eq!(
            task_ctx.runtime_env().memory_pool.reserved(),
            0,
            "The sort should have returned all memory used back to the memory manager"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_with_homogeneous_batches() -> Result<()> {
        // Test case for the bug where batches with homogeneous sort keys
        // (e.g., [1,1,1], [2,2,2]) would not be properly detected as having
        // slice points between batches.
        let task_ctx = Arc::new(TaskContext::default());

        // Create batches where each batch has homogeneous values for sort keys
        let batch1 = test::build_table_i32(
            ("a", &vec![1; 3]),
            ("b", &vec![1; 3]),
            ("c", &vec![3, 2, 1]),
        );
        let batch2 = test::build_table_i32(
            ("a", &vec![2; 3]),
            ("b", &vec![2; 3]),
            ("c", &vec![4, 6, 4]),
        );
        let batch3 = test::build_table_i32(
            ("a", &vec![3; 3]),
            ("b", &vec![3; 3]),
            ("c", &vec![9, 7, 8]),
        );

        let schema = batch1.schema();
        let mem_exec = TestMemoryExec::try_new_exec(
            &[vec![batch1, batch2, batch3]],
            Arc::clone(&schema),
            None,
        )?;

        let option_asc = SortOptions {
            descending: false,
            nulls_first: false,
        };

        // Partial sort with common prefix of 2 (sorting by a, b, c)
        let partial_sort_exec = Arc::new(PartialSortExec::new(
            [
                PhysicalSortExpr {
                    expr: col("a", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("b", &schema)?,
                    options: option_asc,
                },
                PhysicalSortExpr {
                    expr: col("c", &schema)?,
                    options: option_asc,
                },
            ]
            .into(),
            mem_exec,
            2,
        ));

        let result = collect(partial_sort_exec, Arc::clone(&task_ctx)).await?;

        assert_eq!(result.len(), 3,);

        allow_duplicates! {
            assert_snapshot!(batches_to_string(&result), @r"
            +---+---+---+
            | a | b | c |
            +---+---+---+
            | 1 | 1 | 1 |
            | 1 | 1 | 2 |
            | 1 | 1 | 3 |
            | 2 | 2 | 4 |
            | 2 | 2 | 4 |
            | 2 | 2 | 6 |
            | 3 | 3 | 7 |
            | 3 | 3 | 8 |
            | 3 | 3 | 9 |
            +---+---+---+
            ");
        }

        assert_eq!(task_ctx.runtime_env().memory_pool.reserved(), 0,);
        Ok(())
    }

    /// Builds `num_batches` batches of `rows_per_batch` rows ordered by `a`,
    /// with `rows_per_prefix` rows per value of `a` and unordered `b`.
    fn prefix_sorted_batches(
        num_batches: usize,
        rows_per_batch: usize,
        rows_per_prefix: usize,
    ) -> Vec<RecordBatch> {
        (0..num_batches)
            .map(|batch_index| {
                let rows =
                    (batch_index * rows_per_batch)..((batch_index + 1) * rows_per_batch);
                let a = rows
                    .clone()
                    .map(|row| (row / rows_per_prefix) as i32)
                    .collect::<Vec<_>>();
                let b = rows
                    .map(|row| ((row * 7919) % 1009) as i32)
                    .collect::<Vec<_>>();
                test::build_table_i32(("a", &a), ("b", &b), ("c", &vec![0; a.len()]))
            })
            .collect()
    }

    fn ordering_a_b(schema: &SchemaRef) -> Result<LexOrdering> {
        Ok([
            PhysicalSortExpr {
                expr: col("a", schema)?,
                options: SortOptions::default(),
            },
            PhysicalSortExpr {
                expr: col("b", schema)?,
                options: SortOptions::default(),
            },
        ]
        .into())
    }

    /// A task context whose memory pool fits a few input batches, but not a
    /// large prefix group.
    fn memory_limited_task_ctx(batch_size: usize) -> Result<Arc<TaskContext>> {
        let session_config = SessionConfig::new()
            .with_batch_size(batch_size)
            .with_sort_spill_reservation_bytes(1024);
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(16 * 1024, 1.0)
            .build_arc()?;
        Ok(Arc::new(
            TaskContext::default()
                .with_session_config(session_config)
                .with_runtime(runtime),
        ))
    }

    async fn check_against_full_sort(
        batches: Vec<RecordBatch>,
        fetch: Option<usize>,
        task_ctx: Arc<TaskContext>,
    ) -> Result<MetricsSet> {
        let schema = batches[0].schema();
        let input: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let ordering = ordering_a_b(&schema)?;
        let partial_sort = Arc::new(
            PartialSortExec::new(ordering.clone(), Arc::clone(&input), 1)
                .with_fetch(fetch),
        );
        let full_sort = Arc::new(SortExec::new(ordering, input).with_fetch(fetch));
        let actual = collect(
            Arc::clone(&partial_sort) as Arc<dyn ExecutionPlan>,
            Arc::clone(&task_ctx),
        )
        .await?;
        let expected = collect(full_sort, Arc::new(TaskContext::default())).await?;
        assert_eq!(batches_to_string(&actual), batches_to_string(&expected));
        let batch_size = task_ctx.session_config().batch_size();
        assert!(actual.iter().all(|batch| batch.num_rows() <= batch_size));
        assert_eq!(task_ctx.runtime_env().memory_pool.reserved(), 0);
        Ok(partial_sort.metrics().unwrap())
    }

    fn fallback_count(metrics: &MetricsSet) -> usize {
        metrics
            .sum_by_name("full_sort_fallbacks")
            .map(|value| value.as_usize())
            .unwrap_or(0)
    }

    #[tokio::test]
    async fn test_partial_sort_skewed_prefix_falls_back_to_spilling_sort() -> Result<()> {
        // Two prefix groups of 5000 rows each, far larger than the pool.
        let batches = prefix_sorted_batches(100, 100, 5000);
        let metrics =
            check_against_full_sort(batches, None, memory_limited_task_ctx(256)?).await?;
        assert_eq!(fallback_count(&metrics), 1);
        assert!(metrics.spill_count().unwrap() > 0);
        assert_eq!(metrics.output_rows().unwrap(), 10_000);
        Ok(())
    }

    /// Small prefix groups (1000 rows) followed by one 10000-row group that
    /// does not fit in the memory-limited pool.
    fn small_groups_then_large_group() -> Vec<RecordBatch> {
        let mut batches = prefix_sorted_batches(10, 100, 7);
        let large = prefix_sorted_batches(100, 100, 100_000)
            .into_iter()
            .map(|batch| {
                let a = Int32Array::from(vec![1_000_000; batch.num_rows()]);
                RecordBatch::try_new(
                    batch.schema(),
                    vec![
                        Arc::new(a),
                        Arc::clone(batch.column(1)),
                        Arc::clone(batch.column(2)),
                    ],
                )
                .unwrap()
            });
        batches.extend(large);
        batches
    }

    #[tokio::test]
    async fn test_partial_sort_fallback_with_fetch_after_emitting_groups() -> Result<()> {
        let metrics = check_against_full_sort(
            small_groups_then_large_group(),
            Some(1010),
            memory_limited_task_ctx(256)?,
        )
        .await?;
        assert_eq!(fallback_count(&metrics), 1);
        assert_eq!(metrics.output_rows().unwrap(), 1010);

        let metrics = check_against_full_sort(
            small_groups_then_large_group(),
            Some(500),
            memory_limited_task_ctx(256)?,
        )
        .await?;
        assert_eq!(metrics.output_rows().unwrap(), 500);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_falls_back_after_emitting_small_groups() -> Result<()> {
        let metrics = check_against_full_sort(
            small_groups_then_large_group(),
            None,
            memory_limited_task_ctx(256)?,
        )
        .await?;
        assert_eq!(fallback_count(&metrics), 1);
        assert_eq!(metrics.output_rows().unwrap(), 11_000);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_skewed_prefix_fallback_with_fetch() -> Result<()> {
        let batches = prefix_sorted_batches(100, 100, 5000);
        let metrics =
            check_against_full_sort(batches, Some(30), memory_limited_task_ctx(256)?)
                .await?;
        assert_eq!(fallback_count(&metrics), 1);
        assert_eq!(metrics.output_rows().unwrap(), 30);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_sliced_input_does_not_fall_back() -> Result<()> {
        // The input is slices of one large batch, like the output of an
        // aggregate. The batch must not be charged once per slice.
        let num_rows = 5000;
        for rows_per_prefix in [1, 70, num_rows] {
            let batch = prefix_sorted_batches(1, num_rows, rows_per_prefix).remove(0);
            // Derived from the sort key, so that the order of ties does not matter.
            let strings = batch
                .column(1)
                .as_primitive::<Int32Type>()
                .iter()
                .map(|b| b.map(|b| format!("a string that is not inlined {b}")))
                .collect::<StringViewArray>();
            let with_views = RecordBatch::try_from_iter([
                ("a", Arc::clone(batch.column(0))),
                ("b", Arc::clone(batch.column(1))),
                ("c", Arc::new(strings) as ArrayRef),
            ])?;
            for batch in [batch, with_views] {
                let batch_bytes = get_record_batch_memory_size(&batch);
                let memory_limit = 3 * batch_bytes + 32 * num_rows;
                let runtime = RuntimeEnvBuilder::new()
                    .with_memory_limit(memory_limit, 1.0)
                    .build_arc()?;
                let task_ctx = Arc::new(
                    TaskContext::default()
                        .with_session_config(SessionConfig::new().with_batch_size(100))
                        .with_runtime(runtime),
                );
                let slices = (0..num_rows)
                    .step_by(100)
                    .map(|offset| batch.slice(offset, 100))
                    .collect::<Vec<_>>();
                let metrics = check_against_full_sort(slices, None, task_ctx).await?;
                assert_eq!(
                    fallback_count(&metrics),
                    0,
                    "rows_per_prefix={rows_per_prefix} schema={:?}",
                    batch.schema()
                );
            }
        }
        Ok(())
    }

    /// Slices of one batch with columns `a`, `b` and a dictionary column `c`,
    /// where `a` has a single value.
    fn sliced_dictionary_batches(
        num_rows: usize,
        rows_per_batch: usize,
        num_values: usize,
    ) -> Result<Vec<RecordBatch>> {
        let batch = prefix_sorted_batches(1, num_rows, num_rows).remove(0);
        let values = (0..num_values)
            .map(|i| Some(format!("dictionary value {i}")))
            .collect::<StringArray>();
        // Derived from the sort key, so that the order of ties does not matter.
        let keys = batch
            .column(1)
            .as_primitive::<Int32Type>()
            .unary::<_, Int32Type>(|b| b % num_values as i32);
        let dictionary = DictionaryArray::try_new(keys, Arc::new(values))?;
        let batch = RecordBatch::try_from_iter([
            ("a", Arc::clone(batch.column(0))),
            ("b", Arc::clone(batch.column(1))),
            ("c", Arc::new(dictionary) as ArrayRef),
        ])?;
        Ok((0..num_rows)
            .step_by(rows_per_batch)
            .map(|offset| batch.slice(offset, rows_per_batch))
            .collect())
    }

    #[tokio::test]
    async fn test_partial_sort_large_group_with_shared_dictionary() -> Result<()> {
        // Each output batch contains the dictionary of every input batch, even
        // though they are all the same. That must be reserved for the one output
        // batch being built, but the group still fits in the pool.
        let batches = sliced_dictionary_batches(1000, 100, 1000)?;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(600 * 1024, 1.0)
            .build_arc()?;
        let task_ctx = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_batch_size(100))
                .with_runtime(runtime),
        );
        let metrics =
            check_against_full_sort(batches.clone(), None, Arc::clone(&task_ctx)).await?;
        assert_eq!(fallback_count(&metrics), 0);

        // What is reserved after a batch is returned covers the next batch.
        let schema = batches[0].schema();
        let input = TestMemoryExec::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        let partial_sort = PartialSortExec::new(ordering_a_b(&schema)?, input, 1);
        let mut stream = partial_sort.execute(0, Arc::clone(&task_ctx))?;
        let mut num_batches = 0;
        let mut reserved = usize::MAX;
        while let Some(batch) = stream.next().await {
            let batch_bytes = get_record_batch_memory_size(&batch?);
            assert!(batch_bytes <= reserved, "{batch_bytes} > {reserved}");
            reserved = task_ctx.runtime_env().memory_pool.reserved();
            num_batches += 1;
        }
        assert_eq!(num_batches, 10);
        assert_eq!(task_ctx.runtime_env().memory_pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_unique_prefix_does_not_fall_back() -> Result<()> {
        for rows_per_prefix in [1, 3, 10] {
            let batches = prefix_sorted_batches(100, 100, rows_per_prefix);
            let metrics =
                check_against_full_sort(batches, None, memory_limited_task_ctx(256)?)
                    .await?;
            assert_eq!(fallback_count(&metrics), 0);
            assert_eq!(metrics.spill_count().unwrap_or(0), 0);
            assert_eq!(metrics.output_rows().unwrap(), 10_000);
            // More than the 1ns minimum that is reported without any timing.
            assert!(metrics.elapsed_compute().unwrap() > 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_falls_back_at_end_of_input() -> Result<()> {
        // One prefix group that fits while it is read, but not together with
        // its sorted copy once the input ends.
        let batches = prefix_sorted_batches(10, 100, 1000);
        let total = batches
            .iter()
            .map(get_record_batch_memory_size)
            .sum::<usize>();
        let session_config = SessionConfig::new()
            .with_batch_size(256)
            .with_sort_spill_reservation_bytes(1024);
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(total * 3 / 2, 1.0)
            .build_arc()?;
        let task_ctx = Arc::new(
            TaskContext::default()
                .with_session_config(session_config)
                .with_runtime(runtime),
        );
        let metrics = check_against_full_sort(batches, None, task_ctx).await?;
        assert_eq!(fallback_count(&metrics), 1);
        assert_eq!(metrics.output_rows().unwrap(), 1000);
        Ok(())
    }

    #[tokio::test]
    async fn test_partial_sort_splits_large_groups_into_batch_size() -> Result<()> {
        let batches = prefix_sorted_batches(10, 100, 500);
        let session_config = SessionConfig::new().with_batch_size(64);
        let task_ctx =
            Arc::new(TaskContext::default().with_session_config(session_config));
        let metrics = check_against_full_sort(batches, None, task_ctx).await?;
        assert_eq!(fallback_count(&metrics), 0);
        assert_eq!(metrics.output_rows().unwrap(), 1000);
        Ok(())
    }
}
