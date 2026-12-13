// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Zone maps for in-memory record batches.
//!
//! A zone is a run of at most [`ZONE_ROWS`] consecutive rows of one
//! [`RecordBatch`]. For each zone we keep the minimum, maximum and null count
//! of a column, so a [`PruningPredicate`] can skip zones that cannot hold a
//! matching row, the same way Parquet row groups are pruned.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Weak};

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, PrimitiveArray,
    RecordBatch, UInt32Array, UInt64Array, downcast_primitive_array, make_comparator,
};
use arrow::compute::{SortOptions, max, min, take};
use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::pruning::PruningStatistics;
use datafusion_common::{Column, ScalarValue};
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_plan::metrics::{Count, PruningMetrics};
use datafusion_pruning::{PruningPredicate, build_pruning_predicate};
use log::debug;
use parking_lot::Mutex;

/// Number of rows in a zone.
pub const ZONE_ROWS: usize = 8192;

/// Min, max and null count of one column, one entry per zone of one batch.
#[derive(Debug)]
struct ColumnZones {
    min: ArrayRef,
    max: ArrayRef,
    null_counts: UInt64Array,
}

#[derive(Debug)]
struct CacheEntry {
    /// The column array the zones describe. Arrays are immutable, so the
    /// entry is valid as long as this still points at a live array.
    array: Weak<dyn Array>,
    zones: Option<Arc<ColumnZones>>,
}

/// Cache of zone maps keyed by column array identity.
///
/// Entries are looked up by the address of the column's [`ArrayRef`] and
/// checked against a weak reference to it, so writes that replace a table's
/// batches simply stop hitting the old entries. A table (such as `MemTable`)
/// can hold one cache for its lifetime to build each zone map only once.
#[derive(Default)]
pub struct ZoneMapCache {
    entries: Mutex<HashMap<usize, CacheEntry>>,
    /// Clustering scores keyed by the lowest address among a column's arrays.
    scores: Mutex<HashMap<usize, ScoreEntry>>,
}

#[derive(Debug)]
struct ScoreEntry {
    /// Every array of the column that the score covers, in address order.
    arrays: Vec<Weak<dyn Array>>,
    score: Option<f64>,
}

impl fmt::Debug for ZoneMapCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZoneMapCache")
            .field("entries", &self.entries.lock().len())
            .finish()
    }
}

impl ZoneMapCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    fn get_or_compute(&self, array: &ArrayRef) -> Option<Arc<ColumnZones>> {
        let key = Arc::as_ptr(array).cast::<()>() as usize;
        if let Some(entry) = self.entries.lock().get(&key)
            && let Some(live) = entry.array.upgrade()
            && Arc::ptr_eq(&live, array)
        {
            return entry.zones.clone();
        }
        let zones = compute_column_zones(array).map(Arc::new);
        let mut entries = self.entries.lock();
        if entries.len() >= 64 && entries.len().is_power_of_two() {
            entries.retain(|_, e| e.array.strong_count() > 0);
        }
        entries.insert(
            key,
            CacheEntry {
                array: Arc::downgrade(array),
                zones: zones.clone(),
            },
        );
        zones
    }
}

/// Whether zone maps support columns of this type.
fn supported_type(data_type: &DataType) -> bool {
    data_type.is_primitive()
        || matches!(
            data_type,
            DataType::Boolean
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::FixedSizeBinary(_)
        )
}

fn compute_column_zones(array: &ArrayRef) -> Option<ColumnZones> {
    if !supported_type(array.data_type()) {
        return None;
    }
    downcast_primitive_array!(
        array => return Some(primitive_zones(array)),
        _ => {}
    );
    let cmp = make_comparator(array, array, SortOptions::default()).ok()?;
    let num_zones = array.len().div_ceil(ZONE_ROWS);
    let mut min_idx = Vec::with_capacity(num_zones);
    let mut max_idx = Vec::with_capacity(num_zones);
    let mut null_counts = Vec::with_capacity(num_zones);
    for zone in 0..num_zones {
        let start = zone * ZONE_ROWS;
        let end = (start + ZONE_ROWS).min(array.len());
        let mut nulls = 0u64;
        let mut lo: Option<usize> = None;
        let mut hi: Option<usize> = None;
        for row in start..end {
            if array.is_null(row) {
                nulls += 1;
                continue;
            }
            match lo {
                Some(l) if cmp(row, l).is_ge() => {}
                _ => lo = Some(row),
            }
            match hi {
                Some(h) if cmp(row, h).is_le() => {}
                _ => hi = Some(row),
            }
        }
        // An all-null zone gets null min/max: `take` with a null index
        // yields null, which pruning treats as unknown.
        min_idx.push(lo.map(|i| i as u32));
        max_idx.push(hi.map(|i| i as u32));
        null_counts.push(nulls);
    }
    let min = compact(take(array.as_ref(), &UInt32Array::from(min_idx), None).ok()?);
    let max = compact(take(array.as_ref(), &UInt32Array::from(max_idx), None).ok()?);
    Some(ColumnZones {
        min,
        max,
        null_counts: UInt64Array::from(null_counts),
    })
}

fn primitive_zones<T: ArrowPrimitiveType>(array: &PrimitiveArray<T>) -> ColumnZones {
    let num_zones = array.len().div_ceil(ZONE_ROWS);
    let mut mins = Vec::with_capacity(num_zones);
    let mut maxs = Vec::with_capacity(num_zones);
    let mut null_counts = Vec::with_capacity(num_zones);
    for zone in 0..num_zones {
        let start = zone * ZONE_ROWS;
        let len = ZONE_ROWS.min(array.len() - start);
        let slice = array.slice(start, len);
        mins.push(min(&slice));
        maxs.push(max(&slice));
        null_counts.push(slice.null_count() as u64);
    }
    let data_type = array.data_type().clone();
    ColumnZones {
        min: Arc::new(
            PrimitiveArray::<T>::from_iter(mins).with_data_type(data_type.clone()),
        ),
        max: Arc::new(PrimitiveArray::<T>::from_iter(maxs).with_data_type(data_type)),
        null_counts: UInt64Array::from(null_counts),
    }
}

/// `take` on a view array shares the source's data buffers; copy the few
/// values out so a cached zone map does not keep a whole column alive.
fn compact(array: ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::Utf8View => Arc::new(array.as_string_view().gc()),
        DataType::BinaryView => Arc::new(array.as_binary_view().gc()),
        _ => array,
    }
}

/// One zone of a partition: rows `offset..offset + len` of batch `batch`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Zone {
    pub(crate) batch: usize,
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

pub(crate) fn partition_zones(batches: &[RecordBatch]) -> Vec<Zone> {
    let mut zones = vec![];
    for (batch, b) in batches.iter().enumerate() {
        let mut offset = 0;
        while offset < b.num_rows() {
            let len = ZONE_ROWS.min(b.num_rows() - offset);
            zones.push(Zone { batch, offset, len });
            offset += len;
        }
    }
    zones
}

/// Whether zone maps can help: some partition holds more than one zone's
/// worth of rows. Many tiny batches do not count, since skipping a tiny
/// batch saves little.
pub(crate) fn worth_zone_maps(partitions: &[Vec<RecordBatch>]) -> bool {
    partitions
        .iter()
        .any(|p| p.iter().map(RecordBatch::num_rows).sum::<usize>() > ZONE_ROWS)
}

/// Zone statistics of the columns a predicate reads, concatenated over all
/// zones of a partition in scan order.
struct PartitionZoneStats {
    schema: SchemaRef,
    num_zones: usize,
    row_counts: UInt64Array,
    columns: HashMap<usize, Arc<ConcatZones>>,
}

struct ConcatZones {
    min: ArrayRef,
    max: ArrayRef,
    null_counts: ArrayRef,
}

impl PartitionZoneStats {
    fn try_new(
        schema: &SchemaRef,
        batches: &[RecordBatch],
        zones: &[Zone],
        column_indices: &HashSet<usize>,
        cache: &ZoneMapCache,
    ) -> Self {
        let row_counts =
            UInt64Array::from_iter_values(zones.iter().map(|z| z.len as u64));
        let mut columns = HashMap::new();
        for &col in column_indices {
            if let Some(c) = concat_column_zones(batches, col, cache) {
                debug_assert_eq!(c.min.len(), zones.len());
                columns.insert(col, Arc::new(c));
            }
        }
        Self {
            schema: Arc::clone(schema),
            num_zones: zones.len(),
            row_counts,
            columns,
        }
    }

    fn column(&self, column: &Column) -> Option<&ConcatZones> {
        // Pruning asks for statistics by name only, so with duplicate field
        // names we cannot tell which column is meant.
        let mut matches = self
            .schema
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, f)| f.name() == column.name());
        let (idx, _) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        self.columns.get(&idx).map(|c| c.as_ref())
    }
}

fn concat_column_zones(
    batches: &[RecordBatch],
    col: usize,
    cache: &ZoneMapCache,
) -> Option<ConcatZones> {
    let mut mins = Vec::with_capacity(batches.len());
    let mut maxs = Vec::with_capacity(batches.len());
    let mut nulls = Vec::with_capacity(batches.len());
    for batch in batches.iter().filter(|b| b.num_rows() > 0) {
        let zones = cache.get_or_compute(batch.column(col))?;
        mins.push(Arc::clone(&zones.min));
        maxs.push(Arc::clone(&zones.max));
        nulls.push(Arc::new(zones.null_counts.clone()) as ArrayRef);
    }
    let concat = |arrays: &[ArrayRef]| -> Option<ArrayRef> {
        if arrays.len() == 1 {
            return Some(Arc::clone(&arrays[0]));
        }
        let refs: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
        arrow::compute::concat(&refs).ok()
    };
    if mins.is_empty() {
        return None;
    }
    Some(ConcatZones {
        min: concat(&mins)?,
        max: concat(&maxs)?,
        null_counts: concat(&nulls)?,
    })
}

/// Dynamic filters are kept for pruning only by sources with at least this
/// many zones' worth of rows. Using a hash join's filter makes the join compute it over its
/// whole build side, which a small probe side cannot pay back.
pub(crate) const MIN_ZONES_FOR_DYNAMIC_FILTERS: usize = 32;

/// A filter is kept for pruning only when one of its columns has a
/// clustering score at or below this. The score estimates the fraction of
/// zones an equality predicate on a value from the column would read.
const MAX_CLUSTERING_SCORE: f64 = 0.5;

/// Whether zone maps of table column `col` are narrow enough relative to each
/// other that a predicate on it can be expected to skip zones. Data with no
/// order on `col` gives every zone nearly the full value range, and pruning
/// then only costs time.
pub(crate) fn column_is_clustered(
    partitions: &[Vec<RecordBatch>],
    col: usize,
    cache: &ZoneMapCache,
) -> bool {
    let address = |a: &ArrayRef| Arc::as_ptr(a).cast::<()>() as usize;
    // Repartitioning reorders batches but does not change the score, so the
    // entry is for the set of arrays, in address order.
    let mut arrays: Vec<&ArrayRef> = partitions
        .iter()
        .flatten()
        .filter(|b| b.num_rows() > 0)
        .map(|b| b.column(col))
        .collect();
    arrays.sort_unstable_by_key(|a| address(a));
    let Some(first) = arrays.first() else {
        return false;
    };
    let key = address(first);
    let cached = cache.scores.lock().get(&key).and_then(|entry| {
        let same = entry.arrays.len() == arrays.len()
            && entry
                .arrays
                .iter()
                .zip(&arrays)
                .all(|(w, a)| w.upgrade().is_some_and(|w| Arc::ptr_eq(&w, a)));
        same.then_some(entry.score)
    });
    let score = match cached {
        Some(score) => score,
        None => {
            let score = clustering_score(partitions, col);
            let mut scores = cache.scores.lock();
            if scores.len() >= 64 && scores.len().is_power_of_two() {
                scores.retain(|_, e| e.arrays.iter().all(|w| w.strong_count() > 0));
            }
            scores.insert(
                key,
                ScoreEntry {
                    arrays: arrays.iter().map(|a| Arc::downgrade(a)).collect(),
                    score,
                },
            );
            score
        }
    };
    score.is_some_and(|score| score <= MAX_CLUSTERING_SCORE)
}

/// Zones sampled for the clustering score, so that planning reads a bounded
/// number of values however large the table is.
const CLUSTERING_SAMPLE_ZONES: usize = 64;

/// Estimate, from up to [`CLUSTERING_SAMPLE_ZONES`] zones, the fraction of
/// zones whose range holds a value of the column: for each sampled zone, the
/// share of sampled zones holding the value of its middle row. All-null
/// zones hold no value, and count as skipped.
///
/// Zones are sampled at evenly spaced row positions, each moved by a
/// scrambled offset within its stride, so that many tiny batches do not
/// dominate the sample and periodic layouts do not alias with the stride.
/// Their statistics are computed from slices and not cached: building every
/// zone map of a column at plan time would cost a full pass over it even
/// when the filter then goes unused.
fn clustering_score(partitions: &[Vec<RecordBatch>], col: usize) -> Option<f64> {
    let all: Vec<(&RecordBatch, Zone)> = partitions
        .iter()
        .flat_map(|batches| {
            partition_zones(batches)
                .into_iter()
                .map(move |z| (&batches[z.batch], z))
        })
        .collect();
    let sample: Vec<usize> = if all.len() <= CLUSTERING_SAMPLE_ZONES {
        (0..all.len()).collect()
    } else {
        let mut ends = Vec::with_capacity(all.len());
        let mut rows = 0usize;
        for (_, z) in &all {
            rows += z.len;
            ends.push(rows);
        }
        let stride = rows / CLUSTERING_SAMPLE_ZONES;
        let mut picked: Vec<usize> = (0..CLUSTERING_SAMPLE_ZONES)
            .map(|k| {
                let jitter = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                let row = k * stride + (jitter as usize) % stride.max(1);
                ends.partition_point(|&end| end <= row)
            })
            .collect();
        picked.dedup();
        picked
    };
    let mut mins = vec![];
    let mut maxs = vec![];
    let mut probes = vec![];
    for &i in &sample {
        let (batch, zone) = &all[i];
        let slice = batch.column(col).slice(zone.offset, zone.len);
        let zones = compute_column_zones(&slice)?;
        mins.push(zones.min);
        maxs.push(zones.max);
        probes.push(slice.slice(zone.len / 2, 1));
    }
    let concat = |arrays: &[ArrayRef]| -> Option<ArrayRef> {
        let refs: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
        arrow::compute::concat(&refs).ok()
    };
    let (min, max, probe) = (concat(&mins)?, concat(&maxs)?, concat(&probes)?);
    let live: Vec<usize> = (0..min.len())
        .filter(|&i| min.is_valid(i) && max.is_valid(i))
        .collect();
    let probes: Vec<usize> = (0..probe.len()).filter(|&i| probe.is_valid(i)).collect();
    if min.len() < 2 || probes.is_empty() {
        return None;
    }
    let options = SortOptions::default();
    let min_vs_min = make_comparator(&min, &min, options).ok()?;
    let max_vs_max = make_comparator(&max, &max, options).ok()?;
    let min_vs_probe = make_comparator(&min, &probe, options).ok()?;
    let max_vs_probe = make_comparator(&max, &probe, options).ok()?;
    let mut by_min = live.clone();
    by_min.sort_unstable_by(|&a, &b| min_vs_min(a, b));
    let mut by_max = live;
    by_max.sort_unstable_by(|&a, &b| max_vs_max(a, b));
    // Zone j holds v when min[j] <= v <= max[j]. The zones with min[j] <= v
    // are those holding it plus those ending below it.
    let mut hits = 0usize;
    for &p in &probes {
        let start_at_or_below = by_min.partition_point(|&j| min_vs_probe(j, p).is_le());
        let end_below = by_max.partition_point(|&j| max_vs_probe(j, p).is_lt());
        hits += start_at_or_below - end_below;
    }
    Some(hits as f64 / (probes.len() * min.len()) as f64)
}

/// Order in which to scan the zones of a partition so that a `TopK` on
/// column `col` sees its best candidates first: by maximum for a descending
/// sort, by minimum for an ascending one. Returns `None` when the column has
/// no zone maps.
pub(crate) fn zone_scan_order(
    batches: &[RecordBatch],
    num_zones: usize,
    col: usize,
    options: SortOptions,
    cache: &ZoneMapCache,
) -> Option<Vec<usize>> {
    let zones = concat_column_zones(batches, col, cache)?;
    let key = if options.descending {
        &zones.max
    } else {
        &zones.min
    };
    if key.len() != num_zones {
        return None;
    }
    // A stable sort keeps zones with equal bounds in scan order, so a TopK
    // over keys with many ties sees rows in their original order.
    let cmp = make_comparator(key, key, options).ok()?;
    let mut order: Vec<usize> = (0..num_zones).collect();
    order.sort_by(|&a, &b| cmp(a, b));
    Some(order)
}

/// The statistics of a single zone of a [`PartitionZoneStats`].
struct OneZone<'a> {
    stats: &'a PartitionZoneStats,
    idx: usize,
}

impl PruningStatistics for OneZone<'_> {
    fn min_values(&self, column: &Column) -> Option<ArrayRef> {
        self.stats.min_values(column).map(|a| a.slice(self.idx, 1))
    }

    fn max_values(&self, column: &Column) -> Option<ArrayRef> {
        self.stats.max_values(column).map(|a| a.slice(self.idx, 1))
    }

    fn num_containers(&self) -> usize {
        1
    }

    fn null_counts(&self, column: &Column) -> Option<ArrayRef> {
        self.stats.null_counts(column).map(|a| a.slice(self.idx, 1))
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        Some(Arc::new(self.stats.row_counts.slice(self.idx, 1)))
    }

    fn contained(
        &self,
        _column: &Column,
        _values: &HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        None
    }
}

impl PruningStatistics for PartitionZoneStats {
    fn min_values(&self, column: &Column) -> Option<ArrayRef> {
        self.column(column).map(|c| Arc::clone(&c.min))
    }

    fn max_values(&self, column: &Column) -> Option<ArrayRef> {
        self.column(column).map(|c| Arc::clone(&c.max))
    }

    fn num_containers(&self) -> usize {
        self.num_zones
    }

    fn null_counts(&self, column: &Column) -> Option<ArrayRef> {
        self.column(column).map(|c| Arc::clone(&c.null_counts))
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        Some(Arc::new(self.row_counts.clone()))
    }

    fn contained(
        &self,
        _column: &Column,
        _values: &HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        None
    }
}

/// Decides which zones of one partition a scan reads.
///
/// The predicate is in terms of the source's unprojected schema. It is turned
/// into a [`PruningPredicate`] once, and again whenever a dynamic filter in it
/// moves (for example a `TopK` threshold or hash join bounds).
pub(crate) struct ZonePruner {
    predicate: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    tracking: DynamicFilterTracking,
    /// Built on first use, so opening a partition stays cheap.
    stats: Option<PartitionZoneStats>,
    cache: Arc<ZoneMapCache>,
    /// The pruning predicate for the current value of the predicate's
    /// dynamic filters; `None` when it cannot prune.
    pruning_predicate: Option<Arc<PruningPredicate>>,
    /// Per zone: may it hold a matching row? Valid for `pruning_predicate`
    /// only while `keep_is_current` is set.
    keep: Vec<bool>,
    keep_is_current: bool,
    built: bool,
    /// Zones asked about since `keep` was last computed for all zones, and
    /// how many times that has happened. A dynamic filter can change after
    /// every batch; re-evaluating every zone each time would cost
    /// O(zones²), so between full passes zones are checked one at a time.
    zones_since_full_pass: usize,
    full_passes: usize,
    zones_pruned: PruningMetrics,
    predicate_errors: Count,
}

impl ZonePruner {
    pub(crate) fn new(
        predicate: Arc<dyn PhysicalExpr>,
        schema: SchemaRef,
        num_zones: usize,
        cache: Arc<ZoneMapCache>,
        zones_pruned: PruningMetrics,
        predicate_errors: Count,
    ) -> Self {
        let tracking = DynamicFilterTracking::classify(&predicate);
        Self {
            predicate,
            schema,
            tracking,
            stats: None,
            pruning_predicate: None,
            keep: vec![true; num_zones],
            keep_is_current: false,
            zones_since_full_pass: 0,
            full_passes: 0,
            cache,
            built: false,
            zones_pruned,
            predicate_errors,
        }
    }

    fn stats(&mut self, batches: &[RecordBatch], zones: &[Zone]) -> &PartitionZoneStats {
        self.stats.get_or_insert_with(|| {
            let column_indices = collect_columns(&self.predicate)
                .into_iter()
                .filter(|c| {
                    self.schema
                        .fields()
                        .get(c.index())
                        .is_some_and(|f| supported_type(f.data_type()))
                })
                .map(|c| c.index())
                .collect::<HashSet<_>>();
            PartitionZoneStats::try_new(
                &self.schema,
                batches,
                zones,
                &column_indices,
                &self.cache,
            )
        })
    }

    /// Rebuild the pruning predicate on first use and whenever a dynamic
    /// filter in the predicate has changed.
    fn refresh_predicate(&mut self) {
        let changed = self.tracking.watcher().is_some_and(|w| w.changed());
        if self.built && !changed {
            return;
        }
        self.built = true;
        self.keep_is_current = false;
        self.pruning_predicate = build_pruning_predicate(
            Arc::clone(&self.predicate),
            &self.schema,
            &self.predicate_errors,
        );
    }

    /// Evaluate the pruning predicate on `stats`, keeping everything on error.
    fn evaluate(
        pp: &PruningPredicate,
        stats: &dyn PruningStatistics,
        len: usize,
        errors: &Count,
    ) -> Vec<bool> {
        match pp.prune(stats) {
            Ok(keep) if keep.len() == len => keep,
            Ok(_) => vec![true; len],
            Err(e) => {
                debug!("Ignoring error pruning in-memory zones: {e}");
                errors.add(1);
                vec![true; len]
            }
        }
    }

    fn may_match(&mut self, idx: usize, batches: &[RecordBatch], zones: &[Zone]) -> bool {
        self.refresh_predicate();
        let Some(pp) = self.pruning_predicate.clone() else {
            return true;
        };
        if self.keep_is_current {
            return self.keep[idx];
        }
        let num_zones = self.keep.len();
        let errors = self.predicate_errors.clone();
        // A full pass costs one zone check per zone. Allowing one only after
        // as many zones as there have been full passes bounds the total work
        // at about zones^1.5 however often the filter changes.
        if self.full_passes == 0 || self.zones_since_full_pass >= self.full_passes {
            let keep =
                Self::evaluate(&pp, self.stats(batches, zones), num_zones, &errors);
            self.keep = keep;
            self.keep_is_current = true;
            self.full_passes += 1;
            self.zones_since_full_pass = 0;
            return self.keep[idx];
        }
        let one = OneZone {
            stats: self.stats(batches, zones),
            idx,
        };
        Self::evaluate(&pp, &one, 1, &errors)[0]
    }

    /// Whether the scan should read zone `idx`.
    /// `batches` and `zones` must be the ones the pruner was created for.
    pub(crate) fn should_read(
        &mut self,
        idx: usize,
        batches: &[RecordBatch],
        zones: &[Zone],
    ) -> bool {
        let keep = self.may_match(idx, batches, zones);
        self.zones_since_full_pass += 1;
        if keep {
            self.zones_pruned.add_matched(1);
        } else {
            self.zones_pruned.add_pruned(1);
        }
        keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column, lit};

    fn batch(values: Vec<Option<i64>>) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))]).unwrap()
    }

    #[test]
    fn clustering_score_separates_sorted_from_scattered() {
        let n = 8 * ZONE_ROWS as i64;
        let sorted = batch((0..n).map(Some).collect());
        // Every zone holds values from the whole range.
        let scattered = batch((0..n).map(|i| Some((i * 7919) % n)).collect());
        let strings = |b: &RecordBatch| {
            let a = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
            let s: StringArray = a.iter().map(|v| v.map(|v| format!("{v:08}"))).collect();
            let schema =
                Arc::new(Schema::new(vec![Field::new("a", DataType::Utf8, true)]));
            RecordBatch::try_new(schema, vec![Arc::new(s)]).unwrap()
        };
        let cache = ZoneMapCache::new();
        let score = |b: &RecordBatch| {
            // Split across two partitions to cover the concatenation.
            let parts = vec![
                vec![b.slice(0, 3 * ZONE_ROWS)],
                vec![b.slice(3 * ZONE_ROWS, 5 * ZONE_ROWS)],
            ];
            clustering_score(&parts, 0).unwrap()
        };
        // Each of 8 sorted zones overlaps only itself.
        assert_eq!(score(&sorted), 1.0 / 8.0);
        assert!(score(&scattered) > 0.9);
        assert_eq!(score(&strings(&sorted)), 1.0 / 8.0);
        assert!(score(&strings(&scattered)) > 0.9);
        let parts = vec![vec![sorted.clone()]];
        assert!(column_is_clustered(&parts, 0, &cache));
        assert!(!column_is_clustered(&[vec![scattered.clone()]], 0, &cache));
        // Large tables are scored from a sample of zones.
        let many: Vec<RecordBatch> = (0..200)
            .map(|z| {
                let start = z * ZONE_ROWS as i64;
                batch((start..start + ZONE_ROWS as i64).map(Some).collect())
            })
            .collect();
        let sampled = clustering_score(std::slice::from_ref(&many), 0).unwrap();
        assert!(sampled < 0.05, "{sampled}");
        // The score is cached for the set of arrays, whatever their order:
        // a planted score is what the reversed order sees.
        let cache = ZoneMapCache::new();
        let mut reversed = many.clone();
        reversed.reverse();
        assert!(column_is_clustered(std::slice::from_ref(&many), 0, &cache));
        for entry in cache.scores.lock().values_mut() {
            entry.score = Some(0.99);
        }
        assert!(!column_is_clustered(&[reversed], 0, &cache));
        // Appending scattered zones (as an INSERT would) must not reuse the
        // score of the original arrays.
        assert!(column_is_clustered(&[vec![sorted.clone()]], 0, &cache));
        let grown = vec![sorted.clone(), scattered.clone()];
        assert!(!column_is_clustered(&[grown], 0, &cache));
        // 7 sorted zones and 3 that span the whole range: a point predicate
        // reads about 40% of the zones.
        let n7 = 7 * ZONE_ROWS as i64;
        let wide = batch(
            (0..3 * ZONE_ROWS as i64)
                .map(|i| Some((i * 7919) % n7))
                .collect(),
        );
        let mixed = vec![batch((0..n7).map(Some).collect()), wide.clone()];
        let s = clustering_score(&[mixed], 0).unwrap();
        assert!((0.35..0.5).contains(&s), "{s}");
        // Zones holding only NULLs are skipped by any value predicate.
        let sparse = vec![batch(vec![None; 8 * ZONE_ROWS]), wide];
        let s = clustering_score(&[sparse], 0).unwrap();
        assert!(s < 0.35, "{s}");
        // A single zone gives no evidence either way.
        assert!(!column_is_clustered(
            &[vec![sorted.slice(0, 10)]],
            0,
            &cache
        ));
    }

    #[test]
    fn zones_track_min_max_and_nulls() {
        let mut values: Vec<Option<i64>> =
            (0..ZONE_ROWS as i64).rev().map(Some).collect();
        values[7] = None;
        values.extend(std::iter::repeat_n(None, 10));
        let array: ArrayRef = Arc::new(Int64Array::from(values));
        let zones = compute_column_zones(&array).unwrap();
        let min = zones.min.as_any().downcast_ref::<Int64Array>().unwrap();
        let max = zones.max.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(min.len(), 2);
        assert_eq!((min.value(0), max.value(0)), (0, ZONE_ROWS as i64 - 1));
        // The second zone holds only NULLs: unknown bounds.
        assert!(min.is_null(1) && max.is_null(1));
        assert_eq!(zones.null_counts.values(), &[1, 10]);
    }

    #[test]
    fn string_zones() {
        let array: ArrayRef = Arc::new(StringArray::from(vec!["m", "b", "z", "a"]));
        let zones = compute_column_zones(&array).unwrap();
        let min = zones.min.as_any().downcast_ref::<StringArray>().unwrap();
        let max = zones.max.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!((min.value(0), max.value(0)), ("a", "z"));
    }

    #[test]
    fn cache_reuses_and_misses_by_identity() {
        let cache = ZoneMapCache::new();
        let array: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let first = cache.get_or_compute(&array).unwrap();
        let again = cache.get_or_compute(&array).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        // Equal contents in another array are a different entry.
        let other: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let third = cache.get_or_compute(&other).unwrap();
        assert!(!Arc::ptr_eq(&first, &third));
    }

    #[test]
    fn pruner_skips_zones() {
        // Three zones: [0, 8191], [8192, 16383], [16384, 16393]
        let b = batch((0..(2 * ZONE_ROWS as i64 + 10)).map(Some).collect());
        let schema = b.schema();
        let zones = partition_zones(std::slice::from_ref(&b));
        assert_eq!(zones.len(), 3);
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("a", 0)),
            Operator::Gt,
            lit(ZONE_ROWS as i64 * 2),
        ));
        let pruned = PruningMetrics::new();
        let mut pruner = ZonePruner::new(
            predicate,
            schema,
            zones.len(),
            Arc::new(ZoneMapCache::new()),
            pruned.clone(),
            Count::new(),
        );
        let batches = vec![b];
        let read: Vec<bool> = (0..3)
            .map(|i| pruner.should_read(i, &batches, &zones))
            .collect();
        assert_eq!(read, vec![false, false, true]);
        assert_eq!((pruned.pruned(), pruned.matched()), (2, 1));
    }
}
