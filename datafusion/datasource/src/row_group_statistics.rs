// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`RowGroupStatistics`]: per row group bounds of a file, carried in the plan.

use arrow::array::ArrayRef;

/// Min/max bounds and null counts of every row group (or other independently
/// readable unit) of one file, attached to a [`PartitionedFile`] as an extension
/// by [`FileFormat::infer_row_group_statistics`].
///
/// Physical optimizer rules cannot do I/O, so this lets them reason about how
/// a file's rows are laid out, for example to derive range partitioning.
///
/// [`PartitionedFile`]: crate::PartitionedFile
/// [`FileFormat::infer_row_group_statistics`]: crate::file_format::FileFormat::infer_row_group_statistics
#[derive(Debug, Clone)]
pub struct RowGroupStatistics {
    /// Number of rows in each row group, in file order.
    pub num_rows: Vec<u64>,
    /// Bounds per column of the table schema, `None` when unknown for the
    /// whole column.
    pub columns: Vec<Option<RowGroupColumnStatistics>>,
}

/// Bounds of one column in every row group of a file.
#[derive(Debug, Clone)]
pub struct RowGroupColumnStatistics {
    /// Lower bound of each row group. A null entry means unknown.
    pub mins: ArrayRef,
    /// Upper bound of each row group. A null entry means unknown.
    pub maxes: ArrayRef,
    /// Null count of each row group, `None` when unknown.
    pub null_counts: Vec<Option<u64>>,
}
