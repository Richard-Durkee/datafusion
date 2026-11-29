// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sending an operator's [`MetricsSet`] between processes.
//!
//! Distributed engines run each task of a plan in a worker and collect the
//! metrics on a coordinator, which aggregates them for `EXPLAIN ANALYZE`.
//! [`serialize_metrics_set`] and [`parse_metrics_set`] keep every field of a
//! [`Metric`]: its value, labels, partition, type and category.
//!
//! Metrics are best effort, so neither side fails. Workers and coordinators
//! can run different versions: a metric the receiver can't read is skipped,
//! and an unknown type, category or merge strategy takes its default. This
//! holds for the binary encoding; the JSON decoder rejects unknown enum values.

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use chrono::DateTime;
use datafusion_physical_plan::metrics::{
    Count, CustomMetricValue, EncodedCustomMetric, Gauge, Label, Metric, MetricValue,
    MetricsSet, PruningMetrics, RatioMergeStrategy, RatioMetrics, Time, Timestamp,
    decode_custom_metric,
};
use datafusion_proto_models::ProtoDecoderRegistry;

use crate::logical_plan::{
    metric_category_from_proto, metric_category_to_proto, metric_type_from_proto,
    metric_type_to_proto,
};
use crate::protobuf::{self, metric_value_node::Value};

/// Converts `metrics` to its protobuf form.
///
/// A [`MetricValue::Custom`] whose type implements
/// [`CustomMetricValue::try_to_proto`] is sent as its own type. Any other
/// custom value is sent as its `Display` text and `as_usize`, so it still
/// shows up on the receiving side. So does a value whose `try_to_proto` fails.
pub fn serialize_metrics_set(metrics: &MetricsSet) -> protobuf::MetricsSetNode {
    protobuf::MetricsSetNode {
        metrics: metrics.iter().map(|m| serialize_metric(m)).collect(),
    }
}

/// Rebuilds a [`MetricsSet`] from [`serialize_metrics_set`]'s output.
///
/// Custom values are decoded through `registry` by the type name they were
/// sent with. A custom value with no registered decoder, or none sent, is
/// rebuilt as a value that keeps its `Display` text and `as_usize`, as is one
/// whose decoder fails.
pub fn parse_metrics_set(
    proto: &protobuf::MetricsSetNode,
    registry: Option<&ProtoDecoderRegistry>,
) -> MetricsSet {
    let mut set = MetricsSet::new();
    for metric in &proto.metrics {
        if let Some(metric) = parse_metric(metric, registry) {
            set.push(Arc::new(metric));
        }
    }
    set
}

fn serialize_metric(metric: &Metric) -> protobuf::MetricNode {
    protobuf::MetricNode {
        value: Some(protobuf::MetricValueNode {
            value: Some(serialize_value(metric.value())),
        }),
        labels: metric
            .labels()
            .iter()
            .map(|l| protobuf::MetricLabelNode {
                name: l.name().to_string(),
                value: l.value().to_string(),
            })
            .collect(),
        partition: metric.partition().map(|p| p as u64),
        metric_type: metric_type_to_proto(metric.metric_type()).into(),
        metric_category: metric
            .metric_category()
            .map(|c| metric_category_to_proto(c).into()),
    }
}

fn named(name: &str, value: usize) -> protobuf::NamedMetricValue {
    protobuf::NamedMetricValue {
        name: name.to_string(),
        value: value as u64,
    }
}

fn timestamp(ts: &Timestamp) -> protobuf::TimestampMetricValue {
    protobuf::TimestampMetricValue {
        nanos: ts.value().and_then(|t| t.timestamp_nanos_opt()),
    }
}

fn serialize_value(value: &MetricValue) -> Value {
    match value {
        MetricValue::OutputRows(c) => Value::OutputRows(c.value() as u64),
        MetricValue::ElapsedCompute(t) => Value::ElapsedCompute(t.value() as u64),
        MetricValue::SpillCount(c) => Value::SpillCount(c.value() as u64),
        MetricValue::SpilledBytes(c) => Value::SpilledBytes(c.value() as u64),
        MetricValue::OutputBytes(c) => Value::OutputBytes(c.value() as u64),
        MetricValue::OutputBatches(c) => Value::OutputBatches(c.value() as u64),
        MetricValue::SpilledRows(c) => Value::SpilledRows(c.value() as u64),
        MetricValue::CurrentMemoryUsage(g) => Value::CurrentMemoryUsage(g.value() as u64),
        MetricValue::Count { name, count } => Value::Count(named(name, count.value())),
        MetricValue::Gauge { name, gauge } => Value::Gauge(named(name, gauge.value())),
        MetricValue::PeakMemoryUsage { name, gauge } => {
            Value::PeakMemoryUsage(named(name, gauge.value()))
        }
        MetricValue::Time { name, time } => Value::Time(named(name, time.value())),
        MetricValue::StartTimestamp(ts) => Value::StartTimestamp(timestamp(ts)),
        MetricValue::EndTimestamp(ts) => Value::EndTimestamp(timestamp(ts)),
        MetricValue::PruningMetrics {
            name,
            pruning_metrics,
        } => Value::PruningMetrics(protobuf::PruningMetricValue {
            name: name.to_string(),
            pruned: pruning_metrics.pruned() as u64,
            matched: pruning_metrics.matched() as u64,
            fully_matched: pruning_metrics.fully_matched() as u64,
        }),
        MetricValue::Ratio {
            name,
            ratio_metrics,
        } => Value::Ratio(protobuf::RatioMetricValue {
            name: name.to_string(),
            part: ratio_metrics.part() as u64,
            total: ratio_metrics.total() as u64,
            merge_strategy: match ratio_metrics.merge_strategy() {
                RatioMergeStrategy::AddPartAddTotal => {
                    protobuf::RatioMergeStrategy::AddPartAddTotal
                }
                RatioMergeStrategy::AddPartSetTotal => {
                    protobuf::RatioMergeStrategy::AddPartSetTotal
                }
                RatioMergeStrategy::SetPartAddTotal => {
                    protobuf::RatioMergeStrategy::SetPartAddTotal
                }
            }
            .into(),
            display_raw_values: ratio_metrics.display_raw_values(),
        }),
        MetricValue::Custom { name, value } => {
            let (type_name, payload) = value
                .try_to_proto()
                .ok()
                .flatten()
                .map(|e| (e.type_name, e.payload))
                .unwrap_or_default();
            Value::Custom(protobuf::CustomMetricValueNode {
                name: name.to_string(),
                type_name,
                payload,
                display: value.to_string(),
                as_usize: value.as_usize() as u64,
            })
        }
    }
}

/// Returns `None` for a metric this version can't read, such as a value kind
/// added by a newer sender.
fn parse_metric(
    proto: &protobuf::MetricNode,
    registry: Option<&ProtoDecoderRegistry>,
) -> Option<Metric> {
    let value = proto.value.as_ref()?.value.as_ref()?;
    let partition = match proto.partition {
        Some(p) => Some(usize::try_from(p).ok()?),
        None => None,
    };
    let labels = proto
        .labels
        .iter()
        .map(|l| Label::new(l.name.clone(), l.value.clone()))
        .collect();
    let mut metric =
        Metric::new_with_labels(parse_value(value, registry), partition, labels);
    if let Ok(metric_type) = metric_type_from_proto(proto.metric_type) {
        metric = metric.with_type(metric_type);
    }
    if let Some(Ok(category)) = proto.metric_category.map(metric_category_from_proto) {
        metric = metric.with_category(category);
    }
    Some(metric)
}

fn count(n: u64) -> Count {
    let c = Count::new();
    c.add(n as usize);
    c
}

fn gauge(n: u64) -> Gauge {
    let g = Gauge::new();
    g.set(n as usize);
    g
}

fn time(nanos: u64) -> Time {
    let t = Time::new();
    t.add_duration_exact(Duration::from_nanos(nanos));
    t
}

fn parse_timestamp(proto: &protobuf::TimestampMetricValue) -> Timestamp {
    let ts = Timestamp::new();
    if let Some(nanos) = proto.nanos {
        ts.set(DateTime::from_timestamp_nanos(nanos));
    }
    ts
}

fn parse_value(value: &Value, registry: Option<&ProtoDecoderRegistry>) -> MetricValue {
    match value {
        Value::OutputRows(n) => MetricValue::OutputRows(count(*n)),
        Value::ElapsedCompute(n) => MetricValue::ElapsedCompute(time(*n)),
        Value::SpillCount(n) => MetricValue::SpillCount(count(*n)),
        Value::SpilledBytes(n) => MetricValue::SpilledBytes(count(*n)),
        Value::OutputBytes(n) => MetricValue::OutputBytes(count(*n)),
        Value::OutputBatches(n) => MetricValue::OutputBatches(count(*n)),
        Value::SpilledRows(n) => MetricValue::SpilledRows(count(*n)),
        Value::CurrentMemoryUsage(n) => MetricValue::CurrentMemoryUsage(gauge(*n)),
        Value::Count(v) => MetricValue::Count {
            name: v.name.clone().into(),
            count: count(v.value),
        },
        Value::Gauge(v) => MetricValue::Gauge {
            name: v.name.clone().into(),
            gauge: gauge(v.value),
        },
        Value::PeakMemoryUsage(v) => MetricValue::PeakMemoryUsage {
            name: v.name.clone().into(),
            gauge: gauge(v.value),
        },
        Value::Time(v) => MetricValue::Time {
            name: v.name.clone().into(),
            time: time(v.value),
        },
        Value::StartTimestamp(ts) => MetricValue::StartTimestamp(parse_timestamp(ts)),
        Value::EndTimestamp(ts) => MetricValue::EndTimestamp(parse_timestamp(ts)),
        Value::PruningMetrics(v) => {
            let pruning_metrics = PruningMetrics::new();
            pruning_metrics.add_pruned(v.pruned as usize);
            pruning_metrics.add_matched(v.matched as usize);
            pruning_metrics.add_fully_matched(v.fully_matched as usize);
            MetricValue::PruningMetrics {
                name: v.name.clone().into(),
                pruning_metrics,
            }
        }
        Value::Ratio(v) => {
            let strategy = protobuf::RatioMergeStrategy::try_from(v.merge_strategy)
                .unwrap_or_default();
            let ratio_metrics = RatioMetrics::new()
                .with_merge_strategy(match strategy {
                    protobuf::RatioMergeStrategy::AddPartAddTotal => {
                        RatioMergeStrategy::AddPartAddTotal
                    }
                    protobuf::RatioMergeStrategy::AddPartSetTotal => {
                        RatioMergeStrategy::AddPartSetTotal
                    }
                    protobuf::RatioMergeStrategy::SetPartAddTotal => {
                        RatioMergeStrategy::SetPartAddTotal
                    }
                })
                .with_display_raw_values(v.display_raw_values);
            ratio_metrics.set_part(v.part as usize);
            ratio_metrics.set_total(v.total as usize);
            MetricValue::Ratio {
                name: v.name.clone().into(),
                ratio_metrics,
            }
        }
        Value::Custom(v) => MetricValue::Custom {
            name: v.name.clone().into(),
            value: parse_custom(v, registry),
        },
    }
}

fn parse_custom(
    proto: &protobuf::CustomMetricValueNode,
    registry: Option<&ProtoDecoderRegistry>,
) -> Arc<dyn CustomMetricValue> {
    if !proto.type_name.is_empty()
        && let Some(registry) = registry
    {
        let encoded = EncodedCustomMetric {
            type_name: proto.type_name.clone(),
            payload: proto.payload.clone(),
        };
        if let Some(Ok(decoded)) = decode_custom_metric(registry, &encoded) {
            return decoded;
        }
    }
    Arc::new(OpaqueCustomMetric {
        display: Mutex::new(Some(proto.display.clone())),
        value: AtomicUsize::new(proto.as_usize as usize),
        parts: AtomicUsize::new(1),
    })
}

/// A custom metric value received without a working decoder for its type.
///
/// It shows the sender's `Display` text. Aggregating more than one value can
/// only show the summed `as_usize`, since texts can't be combined.
///
/// A coordinator can receive values of one name both decoded and opaque, for
/// example when one worker runs an older version. If a decoded value comes
/// first, its own [`CustomMetricValue::aggregate`] receives this type, so it
/// must not assume every value it aggregates is its own type.
#[derive(Debug)]
struct OpaqueCustomMetric {
    display: Mutex<Option<String>>,
    value: AtomicUsize,
    /// How many values this one combines.
    parts: AtomicUsize,
}

impl fmt::Display for OpaqueCustomMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self
            .display
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_deref()
        {
            Some(display) => f.write_str(display),
            None => write!(f, "{}", self.value.load(Ordering::Relaxed)),
        }
    }
}

impl CustomMetricValue for OpaqueCustomMetric {
    fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
        Arc::new(OpaqueCustomMetric {
            display: Mutex::new(None),
            value: AtomicUsize::new(0),
            parts: AtomicUsize::new(0),
        })
    }

    fn aggregate(&self, other: Arc<dyn CustomMetricValue>) {
        // Format `other` before locking: it may be `self`.
        let text = other.to_string();
        self.value.fetch_add(other.as_usize(), Ordering::Relaxed);
        let mut display = self.display.lock().unwrap_or_else(PoisonError::into_inner);
        *display = (self.parts.fetch_add(1, Ordering::Relaxed) == 0).then_some(text);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_usize(&self) -> usize {
        self.value.load(Ordering::Relaxed)
    }

    fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
        self.as_usize() == other.as_usize() && self.to_string() == other.to_string()
    }
}
