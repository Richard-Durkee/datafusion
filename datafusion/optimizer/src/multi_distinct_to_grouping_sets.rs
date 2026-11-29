// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Rewrites an aggregate without `GROUP BY` whose `DISTINCT` aggregates take
//! more than one set of arguments into an aggregate over grouping sets.
//!
//! ```text
//!   Before:
//!   SELECT count(DISTINCT a), sum(DISTINCT b)
//!   FROM t
//!
//!   After:
//!   SELECT count(distinct_arg_0) FILTER (WHERE __grouping_id = 1),
//!          sum(distinct_arg_1) FILTER (WHERE __grouping_id = 2)
//!   FROM (
//!     SELECT a AS distinct_arg_0, b AS distinct_arg_1, __grouping_id
//!     FROM t
//!     GROUP BY GROUPING SETS ((a), (b))
//!   )
//! ```
//!
//! Without the rewrite each `DISTINCT` aggregate keeps a set of every distinct
//! value in the one ungrouped accumulator, which cannot spill. After it, the
//! deduplication happens in a grouped aggregate, which can. Each grouping set
//! yields one row per distinct value of its arguments, and the outer aggregate
//! runs the original function, without `DISTINCT`, over the rows of its own
//! set.
//!
//! An aggregate with a single set of distinct arguments is left to
//! [`SingleDistinctToGroupBy`](crate::single_distinct_to_groupby::SingleDistinctToGroupBy).

use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::{Column, Result, ScalarValue};
use datafusion_expr::builder::project;
use datafusion_expr::expr::{
    AggregateFunction, AggregateFunctionParams, GroupingSet, NullTreatment,
};
use datafusion_expr::utils::grouping_set_to_exprlist;
use datafusion_expr::{
    AggregateUDF, Expr, cast, lit, logical_plan::Aggregate, logical_plan::LogicalPlan,
};

/// The DISTINCT aggregates of an aggregate the rewrite accepts.
pub(crate) struct MultiDistinct {
    /// Each distinct argument expression once, in order of first appearance
    arguments: Vec<Expr>,
    /// One set of positions in `arguments` per grouping set
    argument_sets: Vec<Vec<usize>>,
    calls: Vec<Call>,
}

struct Call {
    func: Arc<AggregateUDF>,
    null_treatment: Option<NullTreatment>,
    args: Vec<CallArgument>,
    /// Position of the call's grouping set in `argument_sets`
    set: usize,
}

/// An argument of a rewritten call: a position in the distinct arguments, or a
/// literal passed through unchanged.
enum CallArgument {
    Distinct(usize),
    Literal(Expr),
}

/// Returns the DISTINCT aggregates of `aggregate` if it has no `GROUP BY`,
/// only `DISTINCT` aggregates without `FILTER` or `ORDER BY`, and more than one
/// set of distinct arguments.
pub(crate) fn ungrouped_multi_distinct(aggregate: &Aggregate) -> Option<MultiDistinct> {
    if !aggregate.group_expr.is_empty() {
        return None;
    }
    let mut arguments: Vec<Expr> = vec![];
    let mut argument_sets: Vec<Vec<usize>> = vec![];
    let mut calls = Vec::with_capacity(aggregate.aggr_expr.len());
    for expr in &aggregate.aggr_expr {
        let Expr::AggregateFunction(AggregateFunction {
            func,
            params:
                AggregateFunctionParams {
                    distinct: true,
                    args,
                    filter: None,
                    order_by,
                    null_treatment,
                },
        }) = unalias(expr)
        else {
            return None;
        };
        if !order_by.is_empty() {
            return None;
        }
        let args = args
            .iter()
            .map(|arg| {
                let arg = unalias(arg);
                if is_literal(arg) {
                    return CallArgument::Literal(arg.clone());
                }
                CallArgument::Distinct(
                    arguments.iter().position(|a| a == arg).unwrap_or_else(|| {
                        arguments.push(arg.clone());
                        arguments.len() - 1
                    }),
                )
            })
            .collect::<Vec<_>>();
        let mut positions = args
            .iter()
            .filter_map(|arg| match arg {
                CallArgument::Distinct(position) => Some(*position),
                CallArgument::Literal(_) => None,
            })
            .collect::<Vec<_>>();
        // With only literal arguments the grouping set would be `()`, which
        // yields a row even for an empty input
        if positions.is_empty() {
            return None;
        }
        // Order and repeats don't change which argument tuples are distinct
        positions.sort_unstable();
        positions.dedup();
        let set = argument_sets
            .iter()
            .position(|s| *s == positions)
            .unwrap_or_else(|| {
                argument_sets.push(positions);
                argument_sets.len() - 1
            });
        calls.push(Call {
            func: Arc::clone(func),
            null_treatment: *null_treatment,
            args,
            set,
        });
    }
    // The grouping id needs a bit per argument
    (argument_sets.len() > 1 && arguments.len() < 64).then_some(MultiDistinct {
        arguments,
        argument_sets,
        calls,
    })
}

/// Rewrites `aggregate`, whose DISTINCT aggregates [`ungrouped_multi_distinct`]
/// returned as `multi_distinct`.
pub(crate) fn rewrite_ungrouped_multi_distinct(
    aggregate: Aggregate,
    multi_distinct: MultiDistinct,
) -> Result<LogicalPlan> {
    let Aggregate { input, schema, .. } = aggregate;
    let MultiDistinct {
        arguments,
        argument_sets,
        calls,
    } = multi_distinct;

    let alias = |position: usize| format!("distinct_arg_{position}");
    let grouping_sets = argument_sets
        .iter()
        .map(|set| {
            set.iter()
                .map(|&position| arguments[position].clone().alias(alias(position)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let inner = Aggregate::try_new(
        input,
        vec![Expr::GroupingSet(GroupingSet::GroupingSets(
            grouping_sets.clone(),
        ))],
        vec![],
    )?;

    // The grouping id has a bit per grouping expression, set when the
    // expression is not in the row's grouping set. The rightmost expression
    // is the lowest bit.
    let grouping_exprs = grouping_set_to_exprlist(&inner.group_expr)?;
    let grouping_id_type = inner
        .schema
        .field_with_unqualified_name(Aggregate::INTERNAL_GROUPING_ID)?
        .data_type()
        .clone();
    let grouping_ids = grouping_sets
        .iter()
        .map(|set| {
            let mask = grouping_exprs
                .iter()
                .rev()
                .enumerate()
                .filter(|(_, expr)| !set.contains(expr))
                .fold(0_u64, |mask, (bit, _)| mask | (1 << bit));
            grouping_id_literal(mask, &grouping_id_type)
        })
        .collect::<Result<Vec<_>>>()?;

    let grouping_id = Expr::Column(Column::from_name(Aggregate::INTERNAL_GROUPING_ID));
    // Calls that differed only by an alias are now the same call, and the
    // outer aggregate computes each once
    let mut outer_aggr_expr: Vec<Expr> = vec![];
    let outer_positions = calls
        .into_iter()
        .map(|call| {
            let args = call
                .args
                .into_iter()
                .map(|arg| match arg {
                    CallArgument::Distinct(position) => {
                        Expr::Column(Column::from_name(alias(position)))
                    }
                    CallArgument::Literal(literal) => literal,
                })
                .collect();
            let expr = Expr::AggregateFunction(AggregateFunction::new_udf(
                call.func,
                args,
                false,
                Some(Box::new(
                    grouping_id.clone().eq(grouping_ids[call.set].clone()),
                )),
                vec![],
                call.null_treatment,
            ));
            outer_aggr_expr
                .iter()
                .position(|e| *e == expr)
                .unwrap_or_else(|| {
                    outer_aggr_expr.push(expr);
                    outer_aggr_expr.len() - 1
                })
        })
        .collect::<Vec<_>>();
    let outer = LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::new(LogicalPlan::Aggregate(inner)),
        vec![],
        outer_aggr_expr,
    )?);

    // Keep the original names and types, so the plan above is unaffected.
    let projection = outer_positions
        .into_iter()
        .enumerate()
        .map(|(idx, position)| {
            let (qualifier, field) = schema.qualified_field(idx);
            let expr =
                Expr::Column(Column::from(outer.schema().qualified_field(position)));
            let current_type = outer.schema().field(position).data_type();
            let expr = if current_type != field.data_type() {
                cast(expr, field.data_type().clone())
            } else {
                expr
            };
            expr.alias_qualified(qualifier.cloned(), field.name())
        })
        .collect::<Vec<_>>();
    project(outer, projection)
}

/// A placeholder is a literal once a prepared statement is executed.
fn is_literal(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(..) | Expr::Placeholder(_))
}

fn unalias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => unalias(&alias.expr),
        expr => expr,
    }
}

fn grouping_id_literal(mask: u64, data_type: &DataType) -> Result<Expr> {
    Ok(lit(ScalarValue::UInt64(Some(mask)).cast_to(data_type)?))
}

#[cfg(test)]
mod tests {
    use crate::single_distinct_to_groupby::SingleDistinctToGroupBy;
    use crate::test::*;
    use crate::{Optimizer, OptimizerContext, OptimizerRule};
    use datafusion_common::Result;
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::expr::AggregateFunction;
    use datafusion_expr::logical_plan::builder::LogicalPlanBuilder;
    use datafusion_expr::{Expr, ExprFunctionExt, col, lit};
    use datafusion_functions_aggregate::correlation::corr_udaf;
    use datafusion_functions_aggregate::expr_fn::{count, count_distinct, sum};
    use datafusion_functions_aggregate::sum::sum_udaf;
    use std::sync::Arc;

    macro_rules! assert_optimized_plan_equal {
        (
            $plan:expr,
            $enabled:expr,
            @ $expected:literal $(,)?
        ) => {{
            let rule: Arc<dyn OptimizerRule + Send + Sync> =
                Arc::new(SingleDistinctToGroupBy::new());
            let mut options = ConfigOptions::default();
            options.optimizer.multi_distinct_to_grouping_sets = $enabled;
            let optimizer = Optimizer::with_rules(vec![rule]);
            let optimized_plan = optimizer
                .optimize(
                    $plan,
                    &OptimizerContext::new_with_config_options(Arc::new(options)),
                    |_, _| {},
                )
                .expect("failed to optimize plan");
            insta::assert_snapshot!(optimized_plan.display_indent_schema(), @ $expected);
            Ok(())
        }};
    }

    fn sum_distinct(expr: Expr) -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![expr],
            true,
            None,
            vec![],
            None,
        ))
    }

    fn corr_distinct(y: Expr, x: Expr) -> Expr {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            corr_udaf(),
            vec![y, x],
            true,
            None,
            vec![],
            None,
        ))
    }

    #[test]
    fn two_distinct_arguments() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![count_distinct(col("a")), sum_distinct(col("b"))],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Projection: count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)) AS count(DISTINCT test.a), sum(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)) AS sum(DISTINCT test.b) [count(DISTINCT test.a):Int64, sum(DISTINCT test.b):UInt64;N]
              Aggregate: groupBy=[[]], aggr=[[count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)), sum(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2))]] [count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)):Int64, sum(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)):UInt64;N]
                Aggregate: groupBy=[[GROUPING SETS ((test.a AS distinct_arg_0), (test.b AS distinct_arg_1))]], aggr=[[]] [distinct_arg_0:UInt32;N, distinct_arg_1:UInt32;N, __grouping_id:UInt8]
                  TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn shared_and_overlapping_arguments() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    count_distinct(col("a")),
                    corr_distinct(col("a"), col("b")),
                    sum_distinct(col("a")),
                    count_distinct(col("c") + lit(1u32)),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Projection: count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(3)) AS count(DISTINCT test.a), corr(distinct_arg_0,distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(1)) AS corr(DISTINCT test.a,test.b), sum(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(3)) AS sum(DISTINCT test.a), count(distinct_arg_2) FILTER (WHERE __grouping_id = UInt8(6)) AS count(DISTINCT test.c + UInt32(1)) [count(DISTINCT test.a):Int64, corr(DISTINCT test.a,test.b):Float64;N, sum(DISTINCT test.a):UInt64;N, count(DISTINCT test.c + UInt32(1)):Int64]
              Aggregate: groupBy=[[]], aggr=[[count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(3)), corr(distinct_arg_0, distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(1)), sum(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(3)), count(distinct_arg_2) FILTER (WHERE __grouping_id = UInt8(6))]] [count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(3)):Int64, corr(distinct_arg_0,distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(1)):Float64;N, sum(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(3)):UInt64;N, count(distinct_arg_2) FILTER (WHERE __grouping_id = UInt8(6)):Int64]
                Aggregate: groupBy=[[GROUPING SETS ((test.a AS distinct_arg_0), (test.a AS distinct_arg_0, test.b AS distinct_arg_1), (test.c + UInt32(1) AS distinct_arg_2))]], aggr=[[]] [distinct_arg_0:UInt32;N, distinct_arg_1:UInt32;N, distinct_arg_2:UInt32;N, __grouping_id:UInt8]
                  TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn group_by_is_unchanged() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                vec![col("c")],
                vec![count_distinct(col("a")), count_distinct(col("b"))],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Aggregate: groupBy=[[test.c]], aggr=[[count(DISTINCT test.a), count(DISTINCT test.b)]] [c:UInt32, count(DISTINCT test.a):Int64, count(DISTINCT test.b):Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn non_distinct_aggregate_is_unchanged() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    count_distinct(col("a")),
                    count_distinct(col("b")),
                    sum(col("c")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Aggregate: groupBy=[[]], aggr=[[count(DISTINCT test.a), count(DISTINCT test.b), sum(test.c)]] [count(DISTINCT test.a):Int64, count(DISTINCT test.b):Int64, sum(test.c):UInt64;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn filter_is_unchanged() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    count(col("a"))
                        .distinct()
                        .filter(col("c").gt(lit(1u32)))
                        .build()?,
                    count_distinct(col("b")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Aggregate: groupBy=[[]], aggr=[[count(DISTINCT test.a) FILTER (WHERE test.c > UInt32(1)), count(DISTINCT test.b)]] [count(DISTINCT test.a) FILTER (WHERE test.c > UInt32(1)):Int64, count(DISTINCT test.b):Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn single_argument_set_is_left_to_single_distinct() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    count_distinct(col("a")),
                    sum_distinct(col("a")),
                    count(col("b")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Aggregate: groupBy=[[]], aggr=[[count(DISTINCT test.a), sum(DISTINCT test.a), count(test.b)]] [count(DISTINCT test.a):Int64, sum(DISTINCT test.a):UInt64;N, count(test.b):Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn disabled_is_unchanged() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![count_distinct(col("a")), sum_distinct(col("b"))],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, false, @r"
            Aggregate: groupBy=[[]], aggr=[[count(DISTINCT test.a), sum(DISTINCT test.b)]] [count(DISTINCT test.a):Int64, sum(DISTINCT test.b):UInt64;N]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn literal_arguments_are_passed_through() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    Expr::AggregateFunction(AggregateFunction::new_udf(
                        corr_udaf(),
                        vec![col("a"), lit(1u32)],
                        true,
                        None,
                        vec![],
                        None,
                    )),
                    count_distinct(col("b")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Projection: corr(distinct_arg_0,UInt32(1)) FILTER (WHERE __grouping_id = UInt8(1)) AS corr(DISTINCT test.a,UInt32(1)), count(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)) AS count(DISTINCT test.b) [corr(DISTINCT test.a,UInt32(1)):Float64;N, count(DISTINCT test.b):Int64]
              Aggregate: groupBy=[[]], aggr=[[corr(distinct_arg_0, UInt32(1)) FILTER (WHERE __grouping_id = UInt8(1)), count(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2))]] [corr(distinct_arg_0,UInt32(1)) FILTER (WHERE __grouping_id = UInt8(1)):Float64;N, count(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)):Int64]
                Aggregate: groupBy=[[GROUPING SETS ((test.a AS distinct_arg_0), (test.b AS distinct_arg_1))]], aggr=[[]] [distinct_arg_0:UInt32;N, distinct_arg_1:UInt32;N, __grouping_id:UInt8]
                  TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn only_literal_arguments_is_unchanged() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![count_distinct(lit(1u32)), count_distinct(col("b"))],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Aggregate: groupBy=[[]], aggr=[[count(DISTINCT UInt32(1)), count(DISTINCT test.b)]] [count(DISTINCT UInt32(1)):Int64, count(DISTINCT test.b):Int64]
              TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn argument_order_and_repeats_share_a_set() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    corr_distinct(col("a"), col("b")),
                    corr_distinct(col("b"), col("a")),
                    count_distinct(col("c")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Projection: corr(distinct_arg_0,distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(1)) AS corr(DISTINCT test.a,test.b), corr(distinct_arg_1,distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)) AS corr(DISTINCT test.b,test.a), count(distinct_arg_2) FILTER (WHERE __grouping_id = UInt8(6)) AS count(DISTINCT test.c) [corr(DISTINCT test.a,test.b):Float64;N, corr(DISTINCT test.b,test.a):Float64;N, count(DISTINCT test.c):Int64]
              Aggregate: groupBy=[[]], aggr=[[corr(distinct_arg_0, distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(1)), corr(distinct_arg_1, distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)), count(distinct_arg_2) FILTER (WHERE __grouping_id = UInt8(6))]] [corr(distinct_arg_0,distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(1)):Float64;N, corr(distinct_arg_1,distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)):Float64;N, count(distinct_arg_2) FILTER (WHERE __grouping_id = UInt8(6)):Int64]
                Aggregate: groupBy=[[GROUPING SETS ((test.a AS distinct_arg_0, test.b AS distinct_arg_1), (test.c AS distinct_arg_2))]], aggr=[[]] [distinct_arg_0:UInt32;N, distinct_arg_1:UInt32;N, distinct_arg_2:UInt32;N, __grouping_id:UInt8]
                  TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn aliased_aggregate() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    count_distinct(col("a")).alias("x"),
                    sum_distinct(col("b").alias("y")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Projection: count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)) AS x, sum(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)) AS sum(DISTINCT y) [x:Int64, sum(DISTINCT y):UInt64;N]
              Aggregate: groupBy=[[]], aggr=[[count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)), sum(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2))]] [count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)):Int64, sum(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)):UInt64;N]
                Aggregate: groupBy=[[GROUPING SETS ((test.a AS distinct_arg_0), (test.b AS distinct_arg_1))]], aggr=[[]] [distinct_arg_0:UInt32;N, distinct_arg_1:UInt32;N, __grouping_id:UInt8]
                  TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }

    #[test]
    fn calls_that_differ_only_by_an_alias() -> Result<()> {
        let plan = LogicalPlanBuilder::from(test_table_scan()?)
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    count_distinct(col("a").alias("y")),
                    count_distinct(col("a")),
                    count_distinct(col("b")),
                ],
            )?
            .build()?;
        assert_optimized_plan_equal!(plan, true, @r"
            Projection: count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)) AS count(DISTINCT y), count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)) AS count(DISTINCT test.a), count(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)) AS count(DISTINCT test.b) [count(DISTINCT y):Int64, count(DISTINCT test.a):Int64, count(DISTINCT test.b):Int64]
              Aggregate: groupBy=[[]], aggr=[[count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)), count(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2))]] [count(distinct_arg_0) FILTER (WHERE __grouping_id = UInt8(1)):Int64, count(distinct_arg_1) FILTER (WHERE __grouping_id = UInt8(2)):Int64]
                Aggregate: groupBy=[[GROUPING SETS ((test.a AS distinct_arg_0), (test.b AS distinct_arg_1))]], aggr=[[]] [distinct_arg_0:UInt32;N, distinct_arg_1:UInt32;N, __grouping_id:UInt8]
                  TableScan: test [a:UInt32, b:UInt32, c:UInt32]
            ")
    }
}
