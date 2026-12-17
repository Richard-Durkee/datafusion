// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ColumnBoundsCache`], minimum and maximum values of in-memory columns.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, PrimitiveArray,
    downcast_primitive_array,
};
use arrow::compute::{max, max_boolean, min, min_boolean};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, ScalarValue, internal_err};
use parking_lot::Mutex;

type Bounds = (ScalarValue, ScalarValue);

#[derive(Debug)]
struct Entry {
    /// Keeps the address that is this entry's key from being reused. The data of
    /// a dropped array is freed regardless.
    array: Weak<dyn Array>,
    /// `None` if every value is null
    bounds: Option<Bounds>,
}

#[derive(Debug, Default)]
struct Entries {
    by_address: HashMap<usize, Entry>,
    /// Number of entries at which to look for dropped arrays again
    evict_at: usize,
}

impl Entries {
    fn insert(&mut self, key: usize, entry: Entry) {
        if self.by_address.len() >= self.evict_at {
            self.by_address
                .retain(|_, entry| entry.array.strong_count() > 0);
            self.evict_at = (self.by_address.len() * 2).max(64);
            self.by_address.shrink_to(self.evict_at);
        }
        self.by_address.insert(key, entry);
    }
}

/// Minimum and maximum of each array of an in-memory table, computed the first
/// time a query asks for them.
///
/// Entries are keyed by array identity and arrays are immutable, so a table
/// that adds, replaces or removes batches does not have to invalidate them.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Default)]
pub struct ColumnBoundsCache {
    entries: Mutex<Entries>,
}

/// Prints only the number of entries, whose keys are addresses.
impl std::fmt::Debug for ColumnBoundsCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnBoundsCache")
            .field("entries", &self.entries.lock().by_address.len())
            .finish()
    }
}

impl ColumnBoundsCache {
    /// Exact minimum and maximum of column `col` of `partitions`, or `None` if
    /// they are not available: every value is null, or its type is not
    /// supported.
    ///
    /// Batches written without a cast can hold arrays of a type other than
    /// `data_type`, the column's. Their values do not compare, so there are no
    /// bounds then.
    pub(crate) fn column_bounds(
        &self,
        partitions: &[Vec<RecordBatch>],
        col: usize,
        data_type: &DataType,
    ) -> Option<Bounds> {
        let arrays = || partitions.iter().flatten().map(|batch| batch.column(col));
        if !supports_bounds(data_type)
            || arrays().any(|array| array.data_type() != data_type)
        {
            return None;
        }
        let mut result = None;
        let mut missing = vec![];
        {
            let entries = self.entries.lock();
            for array in arrays() {
                match entries.by_address.get(&address(array)) {
                    Some(entry) => widen(&mut result, entry.bounds.as_ref()),
                    None => missing.push(array),
                }
            }
        }
        // Not under the lock, for other queries that are being planned.
        let computed = missing
            .iter()
            .map(|array| compute_bounds(array))
            .collect::<Result<Vec<_>>>()
            .ok()?;
        if !missing.is_empty() {
            let mut entries = self.entries.lock();
            for (array, bounds) in missing.into_iter().zip(computed) {
                widen(&mut result, bounds.as_ref());
                let entry = Entry {
                    array: Arc::downgrade(array),
                    bounds,
                };
                entries.insert(address(array), entry);
            }
        }
        result
    }
}

/// Keyed by partition (`None` for all of them) and column
type KnownBounds = HashMap<(Option<usize>, usize), Option<Bounds>>;

/// The bounds of one scan's columns. Planning asks for statistics many times, so
/// each column is looked up in the [`ColumnBoundsCache`] of its table once.
///
/// Clones share what they have looked up, so they must scan the same partitions.
#[derive(Debug, Clone)]
pub(crate) struct ScanColumnBounds {
    cache: Arc<ColumnBoundsCache>,
    known: Arc<Mutex<KnownBounds>>,
}

impl ScanColumnBounds {
    pub(crate) fn new(cache: Arc<ColumnBoundsCache>) -> Self {
        Self {
            cache,
            known: Arc::default(),
        }
    }

    /// For a scan of the same batches in other partitions.
    pub(crate) fn repartitioned(&self) -> Self {
        let mut known = self.known.lock().clone();
        known.retain(|(partition, _), _| partition.is_none());
        Self {
            cache: Arc::clone(&self.cache),
            known: Arc::new(Mutex::new(known)),
        }
    }

    /// See [`ColumnBoundsCache::column_bounds`]. `batches` are those of
    /// `partition`, or of all partitions if it is `None`.
    pub(crate) fn column_bounds(
        &self,
        partition: Option<usize>,
        batches: &[Vec<RecordBatch>],
        col: usize,
        data_type: &DataType,
    ) -> Option<Bounds> {
        self.known
            .lock()
            .entry((partition, col))
            .or_insert_with(|| self.cache.column_bounds(batches, col, data_type))
            .clone()
    }
}

fn address(array: &ArrayRef) -> usize {
    Arc::as_ptr(array).cast::<()>() as usize
}

fn widen(result: &mut Option<Bounds>, bounds: Option<&Bounds>) {
    let Some((min, max)) = bounds else {
        return;
    };
    match result {
        None => *result = Some((min.clone(), max.clone())),
        Some((lo, hi)) => {
            if min < lo {
                *lo = min.clone();
            }
            if max > hi {
                *hi = max.clone();
            }
        }
    }
}

/// Types with one order for sorting, comparing and interval arithmetic, whose
/// bounds take one fast pass to compute.
///
/// Floats are left out because the planner misreads their ranges: `-0.0` sorts
/// before `0.0` but compares equal to it, and NaN sorts after every number.
/// Strings and binary would slow down the first query.
fn supports_bounds(data_type: &DataType) -> bool {
    data_type == &DataType::Boolean
        || (data_type.is_primitive()
            && !data_type.is_floating()
            && !matches!(data_type, DataType::Interval(_)))
}

/// `None` if every value is null
fn compute_bounds(array: &ArrayRef) -> Result<Option<Bounds>> {
    let bounds: Option<ArrayRef> = downcast_primitive_array!(
        array => primitive_bounds(array),
        DataType::Boolean => {
            let array = array.as_boolean();
            min_boolean(array).zip(max_boolean(array)).map(|(min, max)| {
                Arc::new(BooleanArray::from(vec![min, max])) as ArrayRef
            })
        }
        other => return internal_err!("no bounds for {other}")
    );
    bounds
        .map(|bounds| {
            Ok((
                ScalarValue::try_from_array(&bounds, 0)?,
                ScalarValue::try_from_array(&bounds, 1)?,
            ))
        })
        .transpose()
}

fn primitive_bounds<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
) -> Option<ArrayRef> {
    let bounds = PrimitiveArray::<T>::from_iter_values([min(array)?, max(array)?]);
    Some(Arc::new(bounds.with_data_type(array.data_type().clone())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Date32Array, Float64Array, Int32Array, Int64Array, StringArray};

    fn batch(array: ArrayRef) -> RecordBatch {
        RecordBatch::try_from_iter_with_nullable([("a", array, true)]).unwrap()
    }

    fn bounds(arrays: Vec<ArrayRef>) -> Option<Bounds> {
        let data_type = arrays
            .first()
            .map_or(DataType::Int64, |a| a.data_type().clone());
        let partitions: Vec<_> = arrays.into_iter().map(|a| vec![batch(a)]).collect();
        let cache = ColumnBoundsCache::default();
        let first = cache.column_bounds(&partitions, 0, &data_type);
        assert_eq!(first, cache.column_bounds(&partitions, 0, &data_type));
        first
    }

    #[test]
    fn bounds_cover_all_partitions_and_skip_nulls() {
        let result = bounds(vec![
            Arc::new(Int64Array::from(vec![Some(5), None])),
            Arc::new(Int64Array::from(vec![None::<i64>])),
            Arc::new(Int64Array::from(Vec::<i64>::new())),
            Arc::new(Int64Array::from(vec![-3, 7])),
        ]);
        assert_eq!(
            result,
            Some((ScalarValue::from(-3i64), ScalarValue::from(7i64)))
        );

        let dates = bounds(vec![Arc::new(Date32Array::from(vec![3, 1]))]);
        assert_eq!(
            dates,
            Some((ScalarValue::Date32(Some(1)), ScalarValue::Date32(Some(3))))
        );
        let booleans = bounds(vec![Arc::new(BooleanArray::from(vec![true, false]))]);
        assert_eq!(
            booleans,
            Some((ScalarValue::from(false), ScalarValue::from(true)))
        );
    }

    #[test]
    fn no_bounds_for_all_null_mixed_or_unsupported_columns() {
        assert_eq!(bounds(vec![Arc::new(Int64Array::from(vec![None]))]), None);
        assert_eq!(bounds(vec![Arc::new(StringArray::from(vec!["a"]))]), None);
        assert_eq!(bounds(vec![Arc::new(Float64Array::from(vec![1.0]))]), None);
        assert_eq!(bounds(vec![]), None);
        let mixed: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![1000])),
        ];
        assert_eq!(bounds(mixed), None);
    }

    #[test]
    fn dropped_arrays_are_evicted() {
        let cache = ColumnBoundsCache::default();
        for i in 0..1000 {
            let partitions = vec![vec![batch(Arc::new(Int64Array::from(vec![i])))]];
            let expected = ScalarValue::from(i);
            assert_eq!(
                cache.column_bounds(&partitions, 0, &DataType::Int64),
                Some((expected.clone(), expected))
            );
        }
        assert!(cache.entries.lock().by_address.len() <= 64);
    }
}
