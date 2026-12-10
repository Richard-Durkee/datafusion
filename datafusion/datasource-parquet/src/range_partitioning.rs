// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Range partitioning inferred from Parquet row group statistics.
//!
//! [`InferRangePartitioning`] finds partitioned hash joins whose inputs both
//! scan Parquet files that are clustered on the join key. From the row group
//! min/max bounds it picks split points shared by both inputs, gives every
//! partition only the row groups that overlap its key range, and wraps each scan
//! in a [`RangeSliceExec`] that keeps exactly the partition's key range. Both
//! inputs then declare the same [`Partitioning::Range`], so `EnsureRequirements`
//! joins partition pairs without hash repartitioning either input.

use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, Int64Array};
use arrow::compute::SortOptions;
use arrow::compute::kernels::cmp::{gt_eq, lt};
use arrow::compute::{
    and, cast, filter_record_batch, is_null, or, prep_null_mask_filter,
};
use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::JoinType;
use datafusion_common::config::ConfigOptions;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Result, ScalarValue, SplitPoint, Statistics, internal_err};
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::row_group_statistics::RowGroupStatistics;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{
    LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr, RangePartitioning,
};
use datafusion_physical_plan::execution_plan::{
    ChildrenPropertiesMode, ReplaceChildrenOptions,
};
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterDescription, FilterPushdownPhase,
    FilterPushdownPropagation,
};
use datafusion_physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion_physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{ChildStats, StatisticsArgs};
use datafusion_physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion_session::PhysicalOptimizerRule;
use futures::StreamExt;

use crate::source::ParquetSource;
use crate::{ParquetAccessPlan, ParquetRowSelection};

/// Physical optimizer rule that plans partitioned hash joins on key ranges
/// inferred from Parquet row group statistics. See the [module docs](self).
#[derive(Debug, Default)]
pub struct InferRangePartitioning {}

impl InferRangePartitioning {
    /// Create the rule.
    pub fn new() -> Self {
        Self {}
    }
}

impl PhysicalOptimizerRule for InferRangePartitioning {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !config.optimizer.infer_range_partitioning
            || config.execution.target_partitions < 2
        {
            return Ok(plan);
        }
        let partitions = config
            .optimizer
            .infer_range_partitioning_partitions
            .max(config.execution.target_partitions);
        let max_overlap = config.optimizer.infer_range_partitioning_max_overlap;
        plan.transform_up(|node| {
            let Some(join) = node.downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            if *join.partition_mode() != PartitionMode::Partitioned {
                return Ok(Transformed::no(node));
            }
            match rewrite_join(&node, join, partitions, max_overlap)? {
                Some(new_join) => Ok(Transformed::yes(new_join)),
                None => Ok(Transformed::no(node)),
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "InferRangePartitioning"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// One row group of one side: bounds of the join key and its row count.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Zone {
    file: usize,
    row_group: usize,
    rows: u64,
    /// `None` when every row has a null key.
    bounds: Option<(i64, i64)>,
    may_have_nulls: bool,
}

/// A join input traced down to its Parquet scan.
struct ScanSide<'a> {
    config: &'a FileScanConfig,
    /// Key column index in the scan output.
    scan_column: usize,
    key_type: DataType,
    /// Every file of the scan, in file group order.
    files: Vec<&'a PartitionedFile>,
    zones: Vec<Zone>,
}

fn rewrite_join(
    node: &Arc<dyn ExecutionPlan>,
    join: &HashJoinExec,
    partitions: usize,
    max_overlap: f64,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    // Rows that match on every key match on any one of them, so slicing both
    // sides on one key pair co-partitions a join on several keys.
    for (i, (left_key, right_key)) in join.on().iter().enumerate() {
        // Co-partitioning matches each range key to the first join key equal
        // to it, so a key repeated from an earlier pair would not line up.
        let earlier = &join.on()[..i];
        if earlier
            .iter()
            .any(|(l, r)| l.eq(left_key) || r.eq(right_key))
        {
            continue;
        }
        if let Some(new_join) =
            rewrite_join_on(node, join, left_key, right_key, partitions, max_overlap)?
        {
            return Ok(Some(new_join));
        }
    }
    Ok(None)
}

fn rewrite_join_on(
    node: &Arc<dyn ExecutionPlan>,
    join: &HashJoinExec,
    left_key: &Arc<dyn PhysicalExpr>,
    right_key: &Arc<dyn PhysicalExpr>,
    partitions: usize,
    max_overlap: f64,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let (Some(left_col), Some(right_col)) = (
        left_key.downcast_ref::<Column>(),
        right_key.downcast_ref::<Column>(),
    ) else {
        return Ok(None);
    };
    let Some(left) = find_scan_side(join.left(), left_col.index()) else {
        return Ok(None);
    };
    let Some(right) = find_scan_side(join.right(), right_col.index()) else {
        return Ok(None);
    };
    if left.key_type != right.key_type {
        return Ok(None);
    }
    let all_zones = left.zones.iter().chain(&right.zones).collect::<Vec<_>>();
    // Fewer ranges than `partitions` would be repartitioned again by
    // `EnsureRequirements` to reach `target_partitions`.
    let Some(splits) = choose_split_points(&all_zones, partitions, max_overlap)
        .filter(|splits| splits.len() + 1 >= partitions)
    else {
        return Ok(None);
    };
    // A split point outside the key type's range (e.g. `max + 1` of an
    // `Int8` key) cannot be represented; keep the hash repartition.
    let Ok(split_values) = splits
        .iter()
        .map(|s| ScalarValue::Int64(Some(*s)).cast_to(&left.key_type))
        .collect::<Result<Vec<_>>>()
    else {
        return Ok(None);
    };
    let new_left = replace_scan(join.left(), left_col.index(), &|_| {
        slice_scan(&left, &splits, &split_values)
    })?;
    let new_right = replace_scan(join.right(), right_col.index(), &|_| {
        slice_scan(&right, &splits, &split_values)
    })?;
    let new_join = Arc::clone(node).replace_children(
        vec![new_left, new_right],
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )?;
    Ok(Some(new_join))
}

/// Maps output column `column` of `plan` to the child and child column it
/// passes through unchanged, for nodes that keep every row of that child in
/// its partition: projections, filters, and the probe side of a
/// `CollectLeft` hash join that outputs probe rows.
fn input_column(plan: &dyn ExecutionPlan, column: usize) -> Option<(usize, usize)> {
    // A per-partition fetch would change results once partitions are regrouped.
    if plan.fetch().is_some() {
        return None;
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let expr = &projection.expr().get(column)?.expr;
        return expr.downcast_ref::<Column>().map(|c| (0, c.index()));
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        return match filter.projection() {
            Some(projection) => projection.get(column).map(|c| (0, *c)),
            None => Some((0, column)),
        };
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        if *join.partition_mode() != PartitionMode::CollectLeft {
            return None;
        }
        let column = match &join.projection {
            Some(projection) => *projection.get(column)?,
            None => column,
        };
        return match join.join_type() {
            JoinType::Inner => {
                let left_len = join.left().schema().fields().len();
                column.checked_sub(left_len).map(|c| (1, c))
            }
            JoinType::RightSemi | JoinType::RightAnti => Some((1, column)),
            _ => None,
        };
    }
    None
}

fn find_scan_side(plan: &Arc<dyn ExecutionPlan>, column: usize) -> Option<ScanSide<'_>> {
    if let Some(exec) = plan.downcast_ref::<DataSourceExec>() {
        let (config, _) = exec.downcast_to_file_source::<ParquetSource>()?;
        return scan_side(config, column, &plan.schema());
    }
    let (child, input_column) = input_column(plan.as_ref(), column)?;
    find_scan_side(plan.children()[child], input_column)
}

fn scan_side<'a>(
    config: &'a FileScanConfig,
    scan_column: usize,
    output_schema: &SchemaRef,
) -> Option<ScanSide<'a>> {
    // A declared partitioning or a limit is a contract we must not change.
    if config.output_partitioning.is_some() || config.limit.is_some() {
        return None;
    }
    let table_column = match config.file_source().projection() {
        Some(projection) => projection
            .iter()
            .nth(scan_column)?
            .expr
            .downcast_ref::<Column>()?
            .index(),
        None => scan_column,
    };
    let key_type = output_schema.field(scan_column).data_type().clone();
    let files = config
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .collect::<Vec<_>>();
    let mut zones = Vec::new();
    for (file_idx, file) in files.iter().enumerate() {
        // Byte ranges and caller-provided access plans already pick rows.
        if file.range.is_some()
            || file.extensions.contains::<ParquetAccessPlan>()
            || file.extensions.contains::<ParquetRowSelection>()
        {
            return None;
        }
        let stats = file.extensions.get::<RowGroupStatistics>()?;
        zones.extend(file_zones(stats, table_column, file_idx)?);
    }
    Some(ScanSide {
        config,
        scan_column,
        key_type,
        files,
        zones,
    })
}

fn file_zones(
    stats: &RowGroupStatistics,
    table_column: usize,
    file: usize,
) -> Option<Vec<Zone>> {
    let column = stats.columns.get(table_column)?.as_ref()?;
    let mins = as_i64(&column.mins)?;
    let maxes = as_i64(&column.maxes)?;
    let mut zones = Vec::with_capacity(stats.num_rows.len());
    for (row_group, &rows) in stats.num_rows.iter().enumerate() {
        if rows == 0 {
            continue;
        }
        let null_count = column.null_counts.get(row_group).copied().flatten();
        let bounds = if mins.is_valid(row_group) && maxes.is_valid(row_group) {
            Some((mins.value(row_group), maxes.value(row_group)))
        } else if null_count == Some(rows) {
            None
        } else {
            // Unknown bounds: the row group could hold any key.
            return None;
        };
        zones.push(Zone {
            file,
            row_group,
            rows,
            bounds,
            may_have_nulls: null_count != Some(0),
        });
    }
    Some(zones)
}

fn as_i64(array: &ArrayRef) -> Option<Int64Array> {
    let array = cast(array, &DataType::Int64).ok()?;
    array.as_any().downcast_ref::<Int64Array>().cloned()
}

/// Chooses up to `partitions - 1` increasing split points for `zones`.
///
/// Each split aims at an equal share of rows, and within a tolerance of that
/// target it prefers the value that the fewest rows' row groups span, since
/// those row groups are read by both neighboring partitions. Returns `None`
/// when no split is possible or the spanning row groups add more than
/// `max_overlap` of the rows.
fn choose_split_points(
    zones: &[&Zone],
    partitions: usize,
    max_overlap: f64,
) -> Option<Vec<i64>> {
    let bounded = zones
        .iter()
        .filter_map(|z| z.bounds.map(|(lo, hi)| (lo, hi, z.rows)))
        .collect::<Vec<_>>();
    let total: u64 = bounded.iter().map(|z| z.2).sum();
    // More ranges than row groups cannot all be clustered ranges.
    if total == 0
        || partitions < 2
        || partitions > bounded.len()
        || bounded.len() > 20_000
    {
        return None;
    }
    // Row groups are clustered only if a typical one spans well under one
    // partition's share of the key domain. Checking this first keeps the
    // quadratic scoring below off unclustered keys.
    let domain_lo = bounded.iter().map(|z| z.0).min()?;
    let domain_hi = bounded.iter().map(|z| z.1).max()?;
    let domain = (domain_hi as f64) - (domain_lo as f64) + 1.0;
    let mut widths = bounded
        .iter()
        .map(|&(lo, hi, _)| (hi as f64) - (lo as f64) + 1.0)
        .collect::<Vec<_>>();
    widths.sort_unstable_by(f64::total_cmp);
    if widths[widths.len() / 2] * partitions as f64 > domain {
        return None;
    }
    let mut candidates = bounded
        .iter()
        .flat_map(|&(lo, hi, _)| [lo, hi.saturating_add(1)])
        .collect::<Vec<_>>();
    candidates.sort_unstable();
    candidates.dedup();
    // Rows below each candidate (row groups spanning it count pro rata) and
    // rows of the row groups spanning it.
    let scored = candidates
        .iter()
        .map(|&s| {
            let mut below = 0f64;
            let mut spanning = 0u64;
            for &(lo, hi, rows) in &bounded {
                if hi < s {
                    below += rows as f64;
                } else if lo < s {
                    let width = (hi as f64) - (lo as f64) + 1.0;
                    below += rows as f64 * ((s as f64) - (lo as f64)) / width;
                    spanning += rows;
                }
            }
            (s, below, spanning)
        })
        .collect::<Vec<_>>();

    let share = total as f64 / partitions as f64;
    let tolerance = share / 4.0;
    let mut splits: Vec<i64> = Vec::with_capacity(partitions - 1);
    let mut overlap = 0u64;
    for k in 1..partitions {
        let target = share * k as f64;
        let eligible = scored.iter().filter(|(s, below, _)| {
            splits.last().is_none_or(|last| s > last)
                && *below > 0.0
                && *below < total as f64
        });
        let best = eligible
            .clone()
            .filter(|(_, below, _)| (below - target).abs() <= tolerance)
            .min_by(|a, b| {
                a.2.cmp(&b.2)
                    .then((a.1 - target).abs().total_cmp(&(b.1 - target).abs()))
            })
            .or_else(|| {
                eligible
                    .min_by(|a, b| (a.1 - target).abs().total_cmp(&(b.1 - target).abs()))
            });
        if let Some(&(s, _, spanning)) = best {
            splits.push(s);
            overlap += spanning;
        }
    }
    if splits.is_empty() {
        return None;
    }
    // Row groups that may hold null keys are also read by partition 0.
    overlap += zones
        .iter()
        .filter(|z| z.may_have_nulls)
        .filter_map(|z| z.bounds.map(|(lo, _)| (lo, z.rows)))
        .filter(|&(lo, _)| lo >= splits[0])
        .map(|(_, rows)| rows)
        .sum::<u64>();
    if overlap as f64 > max_overlap * total as f64 {
        return None;
    }
    Some(splits)
}

/// Whether a zone overlaps partition `p` of the ranges cut at `splits`.
fn zone_in_partition(zone: &Zone, splits: &[i64], p: usize) -> bool {
    let in_range = zone.bounds.is_some_and(|(lo, hi)| {
        let above_lower = p == 0 || hi >= splits[p - 1];
        let below_upper = p == splits.len() || lo < splits[p];
        above_lower && below_upper
    });
    // Range partitioning places null keys in the first partition.
    in_range || (p == 0 && zone.may_have_nulls)
}

fn slice_scan(
    side: &ScanSide<'_>,
    splits: &[i64],
    split_values: &[ScalarValue],
) -> Result<Arc<dyn ExecutionPlan>> {
    let partitions = splits.len() + 1;
    let mut groups = Vec::with_capacity(partitions);
    for p in 0..partitions {
        let mut files = Vec::new();
        for (file_idx, file) in side.files.iter().enumerate() {
            let zones = side.zones.iter().filter(|z| z.file == file_idx);
            let Some(stats) = file.extensions.get::<RowGroupStatistics>() else {
                return internal_err!("row group statistics disappeared");
            };
            let mut plan = ParquetAccessPlan::new_none(stats.num_rows.len());
            let mut any = false;
            for zone in zones {
                if zone_in_partition(zone, splits, p) {
                    plan.scan(zone.row_group);
                    any = true;
                }
            }
            if any {
                let selected: u64 = side
                    .zones
                    .iter()
                    .filter(|z| z.file == file_idx && zone_in_partition(z, splits, p))
                    .map(|z| z.rows)
                    .sum();
                let mut file = (*file).clone();
                file.extensions.insert(plan);
                file.statistics = file
                    .statistics
                    .as_ref()
                    .map(|s| Arc::new(scale_statistics(s, selected)));
                files.push(file);
            }
        }
        groups.push(FileGroup::new(files));
    }
    // Row groups that span a split point are read twice, so the scan can
    // return more rows than the table holds.
    let statistics = side.config.statistics().to_inexact();
    let config = FileScanConfigBuilder::from(side.config.clone())
        .with_statistics(statistics)
        .with_file_groups(groups)
        .with_output_partitioning(Some(Partitioning::UnknownPartitioning(partitions)))
        .build();
    let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
    Ok(Arc::new(RangeSliceExec::try_new(
        scan,
        side.scan_column,
        split_values.to_vec(),
    )?))
}

/// Statistics of a file of which only `rows` rows are read. Bounds stay valid;
/// counts and sums become estimates.
fn scale_statistics(stats: &Statistics, rows: u64) -> Statistics {
    let ratio = match stats.num_rows.get_value() {
        Some(&n) if n > 0 => rows as f64 / n as f64,
        _ => 1.0,
    };
    let mut scaled = stats.clone().to_inexact();
    scaled.num_rows = Precision::Inexact(rows as usize);
    scaled.total_byte_size = match stats.total_byte_size.get_value() {
        Some(&b) => Precision::Inexact((b as f64 * ratio) as usize),
        None => Precision::Absent,
    };
    for column in &mut scaled.column_statistics {
        column.sum_value = Precision::Absent;
        column.byte_size = Precision::Absent;
    }
    scaled
}

type PlanRewrite<'a> =
    dyn Fn(&Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> + 'a;

/// Rebuilds `plan` with its scan (reached through `column`) replaced by `f`.
fn replace_scan(
    plan: &Arc<dyn ExecutionPlan>,
    column: usize,
    f: &PlanRewrite<'_>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if plan.downcast_ref::<DataSourceExec>().is_some() {
        return f(plan);
    }
    let Some((child_idx, input_column)) = input_column(plan.as_ref(), column) else {
        return internal_err!("cannot trace column {column} through {}", plan.name());
    };
    let mut children = plan.children().into_iter().cloned().collect::<Vec<_>>();
    children[child_idx] = replace_scan(&children[child_idx], input_column, f)?;
    Arc::clone(plan).replace_children(
        children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
}

/// Keeps, in each partition, only the rows whose key falls in that partition's
/// range: below the first split point (and null keys) in partition 0,
/// `[split[p - 1], split[p])` in partition `p`, and at or above the last split
/// point in the last partition. Its input partitions must already hold every
/// row of their range; this only removes the rows of row groups that span a
/// split point.
#[derive(Debug, Clone)]
pub struct RangeSliceExec {
    input: Arc<dyn ExecutionPlan>,
    key: Arc<dyn PhysicalExpr>,
    key_index: usize,
    split_points: Vec<ScalarValue>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl RangeSliceExec {
    /// Slice `input`, whose partition count must be `split_points.len() + 1`,
    /// on column `key_index`.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        key_index: usize,
        split_points: Vec<ScalarValue>,
    ) -> Result<Self> {
        if input.output_partitioning().partition_count() != split_points.len() + 1 {
            return internal_err!(
                "RangeSliceExec needs {} input partitions, got {}",
                split_points.len() + 1,
                input.output_partitioning().partition_count()
            );
        }
        let schema = input.schema();
        let key: Arc<dyn PhysicalExpr> =
            Arc::new(Column::new(schema.field(key_index).name(), key_index));
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new(
            Arc::clone(&key),
            SortOptions {
                descending: false,
                nulls_first: true,
            },
        )]);
        let Some(ordering) = ordering else {
            return internal_err!("empty range ordering");
        };
        let range = RangePartitioning::try_new(
            ordering,
            split_points
                .iter()
                .map(|v| SplitPoint::new(vec![v.clone()]))
                .collect(),
        )?;
        let properties = PlanProperties::clone(input.properties())
            .with_partitioning(Partitioning::Range(range))
            .into();
        Ok(Self {
            input,
            key,
            key_index,
            split_points,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for RangeSliceExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let splits = self
            .split_points
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "RangeSliceExec: key={}, split_points=[{splits}]",
            self.key
        )
    }
}

impl ExecutionPlan for RangeSliceExec {
    fn name(&self) -> &str {
        "RangeSliceExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    // Slicing keeps each partition's order, but `EnsureRequirements` probes
    // order-maintaining parents over a coalesced child, which has the wrong
    // partition count for this node.
    // Partition `i` of the input must stay partition `i`; a round-robin
    // repartition below this node would scatter key ranges.
    // Spanning row groups are read by two partitions, so the input's counts
    // are upper bounds.
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(Arc::new(input_stats[0].as_ref().clone().to_inexact()))
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        f(&self.key)
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("RangeSliceExec takes one child");
        }
        let key_name = self.key.downcast_ref::<Column>().map(Column::name);
        let child_schema = children[0].schema();
        if child_schema
            .fields()
            .get(self.key_index)
            .map(|f| f.name().as_str())
            != key_name
        {
            return internal_err!(
                "RangeSliceExec key column {} moved in its new input",
                self.key
            );
        }
        Ok(Arc::new(Self::try_new(
            children.swap_remove(0),
            self.key_index,
            self.split_points.clone(),
        )?))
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
        if partition > self.split_points.len() {
            return internal_err!(
                "RangeSliceExec has {} partitions, got partition {partition}",
                self.split_points.len() + 1
            );
        }
        let input = self.input.execute(partition, context)?;
        let lower = match partition {
            0 => None,
            p => Some(self.split_points[p - 1].to_scalar()?),
        };
        let upper = match self.split_points.get(partition) {
            Some(v) => Some(v.to_scalar()?),
            None => None,
        };
        let keep_nulls = partition == 0;
        let key_index = self.key_index;
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let removed: Count =
            MetricBuilder::new(&self.metrics).counter("rows_outside_range", partition);
        let schema = self.schema();
        let stream = input.filter_map(move |batch| {
            let result = batch.and_then(|batch| {
                let _timer = baseline.elapsed_compute().timer();
                let key = batch.column(key_index);
                let mut mask: Option<BooleanArray> = None;
                if let Some(lower) = &lower {
                    mask = Some(gt_eq(key, lower)?);
                }
                if let Some(upper) = &upper {
                    let below = lt(key, upper)?;
                    mask = Some(match mask {
                        Some(m) => and(&m, &below)?,
                        None => below,
                    });
                }
                let Some(mask) = mask else {
                    return Ok(Some(batch));
                };
                let mut mask = if mask.null_count() > 0 {
                    prep_null_mask_filter(&mask)
                } else {
                    mask
                };
                if keep_nulls && key.null_count() > 0 {
                    mask = or(&mask, &is_null(key)?)?;
                }
                let kept = mask.true_count();
                removed.add(batch.num_rows() - kept);
                if kept == batch.num_rows() {
                    return Ok(Some(batch));
                }
                if kept == 0 {
                    return Ok(None);
                }
                Ok(Some(filter_record_batch(&batch, &mask)?))
            });
            let out = match result {
                Ok(Some(batch)) => {
                    baseline.record_output(batch.num_rows());
                    Some(Ok(batch))
                }
                Ok(None) => None,
                Err(e) => Some(Err(e)),
            };
            futures::future::ready(out)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        FilterDescription::from_children(parent_filters, &self.children())
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        Ok(FilterPushdownPropagation::if_all(child_pushdown_result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zone(lo: i64, hi: i64, rows: u64) -> Zone {
        Zone {
            file: 0,
            row_group: 0,
            rows,
            bounds: Some((lo, hi)),
            may_have_nulls: false,
        }
    }

    #[test]
    fn splits_clustered_zones_at_boundaries() {
        // Ten disjoint row groups of 100 rows: [0, 9], [10, 19], ...
        let zones = (0..10)
            .map(|i| zone(i * 10, i * 10 + 9, 100))
            .collect::<Vec<_>>();
        let refs = zones.iter().collect::<Vec<_>>();
        let splits = choose_split_points(&refs, 4, 0.1).unwrap();
        assert_eq!(splits.len(), 3);
        // Every split falls on a row group boundary, so nothing is read twice.
        for s in &splits {
            assert_eq!(s % 10, 0, "{splits:?}");
        }
    }

    #[test]
    fn rejects_unclustered_zones() {
        // Every row group spans the whole key domain.
        let zones = (0..10).map(|_| zone(0, 1_000, 100)).collect::<Vec<_>>();
        let refs = zones.iter().collect::<Vec<_>>();
        assert_eq!(choose_split_points(&refs, 4, 0.1), None);
    }

    #[test]
    fn zones_sharing_a_boundary_key_go_to_both_partitions() {
        let z = zone(10, 20, 100);
        assert!(zone_in_partition(&z, &[20], 0));
        assert!(zone_in_partition(&z, &[20], 1));
        assert!(zone_in_partition(&z, &[21], 0));
        assert!(!zone_in_partition(&z, &[21], 1));
        assert!(!zone_in_partition(&z, &[10], 0));
    }

    #[test]
    fn null_zones_go_to_first_partition() {
        let z = Zone {
            bounds: None,
            may_have_nulls: true,
            ..zone(0, 0, 10)
        };
        assert!(zone_in_partition(&z, &[5], 0));
        assert!(!zone_in_partition(&z, &[5], 1));
    }
}
