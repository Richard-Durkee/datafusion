// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sending a [`MetricsSet`] between processes.
//!
//! Distributed engines run a plan's tasks on workers and show the metrics on
//! a coordinator, so each task's metrics cross the network. [`MetricsSet::to_proto`]
//! and [`MetricsSet::from_proto`] carry every [`MetricValue`] variant as
//! itself, together with the metric's labels, partition, type and category.

use std::any::Any;
use std::borrow::Cow;
use std::fmt::{self, Display};
use std::sync::Arc;

use chrono::DateTime;
use datafusion_common::format::{MetricCategory, MetricType};
use datafusion_common::{Result, internal_datafusion_err};
use datafusion_proto_models::ProtoDecoderRegistry;
use datafusion_proto_models::protobuf::{
    CustomMetricValueNode, MetricCategoryNode, MetricLabel, MetricNode, MetricTimestamp,
    MetricTypeNode, MetricValueNode, MetricsSetNode, NamedMetricValue,
    PruningMetricValue, RatioMergeStrategyNode, RatioMetricValue,
    metric_value_node::Value,
};
use parking_lot::Mutex;

use super::{
    Count, CustomMetricValue, EncodedCustomMetric, Gauge, Label, Metric, MetricValue,
    MetricsSet, PruningMetrics, RatioMergeStrategy, RatioMetrics, Time, Timestamp,
    decode_custom_metric,
};

impl MetricsSet {
    /// Encodes every metric of this set.
    ///
    /// A [`MetricValue::Custom`] value is encoded through
    /// [`CustomMetricValue::try_to_proto`]. Its `Display` text and
    /// [`CustomMetricValue::as_usize`] are always sent too, so one value that
    /// can't encode itself doesn't stop the rest of the set from being sent.
    pub fn to_proto(&self) -> Result<MetricsSetNode> {
        let metrics = self
            .iter()
            .map(|metric| metric.to_proto())
            .collect::<Result<_>>()?;
        Ok(MetricsSetNode { metrics })
    }

    /// Rebuilds a set that [`Self::to_proto`] encoded.
    ///
    /// Custom values are rebuilt as their own type with the decoder
    /// registered in `registry` under their type name. A custom value whose
    /// type has no decoder there is rebuilt as an [`UndecodedCustomMetric`],
    /// which shows the sender's text.
    ///
    /// A sender may run a newer DataFusion than the receiver. Decoded from the
    /// binary encoding, a metric whose kind of value this version doesn't
    /// know is left out, and a type, category or merge strategy it doesn't
    /// know reads as the default. A payload that a registered decoder rejects
    /// is rebuilt as an [`UndecodedCustomMetric`] too.
    pub fn from_proto(
        node: &MetricsSetNode,
        registry: &ProtoDecoderRegistry,
    ) -> Result<Self> {
        let mut set = MetricsSet::new();
        for metric in &node.metrics {
            if let Some(metric) = Metric::from_proto(metric, registry)? {
                set.push(Arc::new(metric));
            }
        }
        Ok(set)
    }
}

impl Metric {
    /// Encodes this metric. See [`MetricsSet::to_proto`].
    pub fn to_proto(&self) -> Result<MetricNode> {
        Ok(MetricNode {
            value: Some(value_to_proto(self.value())),
            partition: self.partition().map(|p| p as u64),
            labels: self
                .labels()
                .iter()
                .map(|label| MetricLabel {
                    name: label.name().to_string(),
                    value: label.value().to_string(),
                })
                .collect(),
            metric_type: metric_type_to_proto(self.metric_type()) as i32,
            metric_category: self
                .metric_category()
                .map(|category| category_to_proto(category) as i32),
        })
    }

    /// Rebuilds a metric that [`Self::to_proto`] encoded, or returns `None`
    /// if this version doesn't know its kind of value. See
    /// [`MetricsSet::from_proto`].
    pub fn from_proto(
        node: &MetricNode,
        registry: &ProtoDecoderRegistry,
    ) -> Result<Option<Self>> {
        let Some(value) = node.value.as_ref().and_then(|value| value.value.as_ref())
        else {
            return Ok(None);
        };
        let partition = node.partition.map(to_usize).transpose()?;
        let labels = node
            .labels
            .iter()
            .map(|label| Label::new(label.name.clone(), label.value.clone()))
            .collect();
        let mut metric = Metric::new_with_labels(
            value_from_proto(value, registry)?,
            partition,
            labels,
        )
        .with_type(metric_type_from_proto(node.metric_type));
        if let Some(category) = node.metric_category.and_then(category_from_proto) {
            metric = metric.with_category(category);
        }
        Ok(Some(metric))
    }
}

fn value_to_proto(value: &MetricValue) -> MetricValueNode {
    let named = |name: &str, value: usize| NamedMetricValue {
        name: name.to_string(),
        value: value as u64,
    };
    let value = match value {
        MetricValue::OutputRows(count) => Value::OutputRows(count.value() as u64),
        MetricValue::ElapsedCompute(time) => Value::ElapsedCompute(time.value() as u64),
        MetricValue::SpillCount(count) => Value::SpillCount(count.value() as u64),
        MetricValue::SpilledBytes(count) => Value::SpilledBytes(count.value() as u64),
        MetricValue::OutputBytes(count) => Value::OutputBytes(count.value() as u64),
        MetricValue::OutputBatches(count) => Value::OutputBatches(count.value() as u64),
        MetricValue::SpilledRows(count) => Value::SpilledRows(count.value() as u64),
        MetricValue::CurrentMemoryUsage(gauge) => {
            Value::CurrentMemoryUsage(gauge.value() as u64)
        }
        MetricValue::Count { name, count } => Value::Count(named(name, count.value())),
        MetricValue::Gauge { name, gauge } => Value::Gauge(named(name, gauge.value())),
        MetricValue::PeakMemoryUsage { name, gauge } => {
            Value::PeakMemoryUsage(named(name, gauge.value()))
        }
        MetricValue::Time { name, time } => Value::Time(named(name, time.value())),
        MetricValue::StartTimestamp(timestamp) => {
            Value::StartTimestamp(timestamp_to_proto(timestamp))
        }
        MetricValue::EndTimestamp(timestamp) => {
            Value::EndTimestamp(timestamp_to_proto(timestamp))
        }
        MetricValue::PruningMetrics {
            name,
            pruning_metrics,
        } => Value::Pruning(PruningMetricValue {
            name: name.to_string(),
            pruned: pruning_metrics.pruned() as u64,
            matched: pruning_metrics.matched() as u64,
            fully_matched: pruning_metrics.fully_matched() as u64,
        }),
        MetricValue::Ratio {
            name,
            ratio_metrics,
        } => Value::Ratio(RatioMetricValue {
            name: name.to_string(),
            part: ratio_metrics.part() as u64,
            total: ratio_metrics.total() as u64,
            merge_strategy: merge_strategy_to_proto(ratio_metrics.merge_strategy())
                as i32,
            display_raw_values: ratio_metrics.display_raw_values(),
        }),
        MetricValue::Custom { name, value } => {
            Value::Custom(custom_to_proto(name, value))
        }
    };
    MetricValueNode { value: Some(value) }
}

fn custom_to_proto(
    name: &str,
    value: &Arc<dyn CustomMetricValue>,
) -> CustomMetricValueNode {
    // A value that fails to encode is sent as its text, like one that
    // doesn't encode itself, rather than failing the whole set.
    let encoded = value.try_to_proto().unwrap_or_else(|e| {
        log::warn!("sending custom metric {name} as text, it failed to encode: {e}");
        None
    });
    let (type_name, payload) = match encoded {
        Some(EncodedCustomMetric { type_name, payload }) => (Some(type_name), payload),
        None => (None, vec![]),
    };
    CustomMetricValueNode {
        name: name.to_string(),
        type_name,
        payload,
        display: value.to_string(),
        as_usize: value.as_usize() as u64,
    }
}

fn value_from_proto(
    value: &Value,
    registry: &ProtoDecoderRegistry,
) -> Result<MetricValue> {
    let name = |named: &NamedMetricValue| Cow::Owned(named.name.clone());
    Ok(match value {
        Value::OutputRows(n) => MetricValue::OutputRows(count(*n)?),
        Value::ElapsedCompute(n) => MetricValue::ElapsedCompute(time(*n)?),
        Value::SpillCount(n) => MetricValue::SpillCount(count(*n)?),
        Value::SpilledBytes(n) => MetricValue::SpilledBytes(count(*n)?),
        Value::OutputBytes(n) => MetricValue::OutputBytes(count(*n)?),
        Value::OutputBatches(n) => MetricValue::OutputBatches(count(*n)?),
        Value::SpilledRows(n) => MetricValue::SpilledRows(count(*n)?),
        Value::CurrentMemoryUsage(n) => MetricValue::CurrentMemoryUsage(gauge(*n)?),
        Value::Count(named) => MetricValue::Count {
            name: name(named),
            count: count(named.value)?,
        },
        Value::Gauge(named) => MetricValue::Gauge {
            name: name(named),
            gauge: gauge(named.value)?,
        },
        Value::PeakMemoryUsage(named) => MetricValue::PeakMemoryUsage {
            name: name(named),
            gauge: gauge(named.value)?,
        },
        Value::Time(named) => MetricValue::Time {
            name: name(named),
            time: time(named.value)?,
        },
        Value::StartTimestamp(ts) => MetricValue::StartTimestamp(timestamp(ts)),
        Value::EndTimestamp(ts) => MetricValue::EndTimestamp(timestamp(ts)),
        Value::Pruning(pruning) => {
            let pruning_metrics = PruningMetrics::new();
            pruning_metrics.add_pruned(to_usize(pruning.pruned)?);
            pruning_metrics.add_matched(to_usize(pruning.matched)?);
            pruning_metrics.add_fully_matched(to_usize(pruning.fully_matched)?);
            MetricValue::PruningMetrics {
                name: Cow::Owned(pruning.name.clone()),
                pruning_metrics,
            }
        }
        Value::Ratio(ratio) => {
            let ratio_metrics = RatioMetrics::new()
                .with_merge_strategy(merge_strategy_from_proto(ratio.merge_strategy))
                .with_display_raw_values(ratio.display_raw_values);
            ratio_metrics.add_part(to_usize(ratio.part)?);
            ratio_metrics.add_total(to_usize(ratio.total)?);
            MetricValue::Ratio {
                name: Cow::Owned(ratio.name.clone()),
                ratio_metrics,
            }
        }
        Value::Custom(custom) => MetricValue::Custom {
            name: Cow::Owned(custom.name.clone()),
            value: custom_from_proto(custom, registry)?,
        },
    })
}

fn custom_from_proto(
    custom: &CustomMetricValueNode,
    registry: &ProtoDecoderRegistry,
) -> Result<Arc<dyn CustomMetricValue>> {
    let encoded = custom
        .type_name
        .as_ref()
        .map(|type_name| EncodedCustomMetric {
            type_name: type_name.clone(),
            payload: custom.payload.clone(),
        });
    if let Some(encoded) = &encoded {
        match decode_custom_metric(registry, encoded) {
            Some(Ok(value)) => return Ok(value),
            Some(Err(e)) => log::warn!(
                "showing custom metric {} as text, its {} payload failed to decode: {e}",
                custom.name,
                encoded.type_name
            ),
            None => {}
        }
    }
    Ok(Arc::new(UndecodedCustomMetric::new(
        custom.display.clone(),
        to_usize(custom.as_usize)?,
        encoded,
    )))
}

pub(super) fn is_undecoded(value: &Arc<dyn CustomMetricValue>) -> bool {
    value.as_any().is::<UndecodedCustomMetric>()
}

/// An [`UndecodedCustomMetric`] holding `value`, so that it can be aggregated
/// with undecoded values.
pub(super) fn to_undecoded(
    value: &Arc<dyn CustomMetricValue>,
) -> Arc<dyn CustomMetricValue> {
    let undecoded =
        Arc::new(UndecodedCustomMetric(Mutex::new(UndecodedState::default())));
    undecoded.aggregate(Arc::clone(value));
    undecoded
}

/// A [`CustomMetricValue`] rebuilt by [`MetricsSet::from_proto`] without its
/// own type, because the type doesn't encode itself or the receiver has no
/// decoder for it.
///
/// It shows the text the sender's value displayed. Its type's own
/// aggregation is lost, so aggregating several of them adds up their
/// [`CustomMetricValue::as_usize`] values, and the result shows that sum.
///
/// If the same metric arrives as its own type from some workers and as this
/// from others, the values of its own type are aggregated as this too, so
/// that the type's own [`CustomMetricValue::aggregate`] only ever sees its
/// own type.
///
/// While it holds one value, it keeps the sender's encoding and sends it on,
/// so a hop without the decoder doesn't keep a later receiver from rebuilding
/// the value.
#[derive(Debug)]
pub struct UndecodedCustomMetric(Mutex<UndecodedState>);

#[derive(Debug, Clone, Default)]
struct UndecodedState {
    /// The sender's text and encoding. Only used while `values` is 1.
    display: Option<String>,
    encoded: Option<EncodedCustomMetric>,
    as_usize: usize,
    /// How many sent values this holds.
    values: usize,
}

impl UndecodedCustomMetric {
    fn new(
        display: String,
        as_usize: usize,
        encoded: Option<EncodedCustomMetric>,
    ) -> Self {
        Self(Mutex::new(UndecodedState {
            display: Some(display),
            encoded,
            as_usize,
            values: 1,
        }))
    }

    /// The text the sender's value displayed, if this holds exactly one value.
    pub fn sent_display(&self) -> Option<String> {
        let state = self.0.lock();
        if state.values == 1 {
            state.display.clone()
        } else {
            None
        }
    }
}

impl Display for UndecodedCustomMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.0.lock().clone();
        match state.display {
            Some(display) if state.values == 1 => f.write_str(&display),
            _ => write!(f, "{}", state.as_usize),
        }
    }
}

impl CustomMetricValue for UndecodedCustomMetric {
    fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
        Arc::new(Self(Mutex::new(UndecodedState::default())))
    }

    fn aggregate(&self, other: Arc<dyn CustomMetricValue>) {
        // Read `other` before locking `self`, which may be the same value.
        let other = match other.as_any().downcast_ref::<UndecodedCustomMetric>() {
            Some(other) => other.0.lock().clone(),
            None => UndecodedState {
                display: Some(other.to_string()),
                encoded: other.try_to_proto().ok().flatten(),
                as_usize: other.as_usize(),
                values: 1,
            },
        };
        let mut state = self.0.lock();
        if state.values == 0 {
            state.display = other.display;
            state.encoded = other.encoded;
        }
        state.as_usize += other.as_usize;
        state.values += other.values;
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_usize(&self) -> usize {
        self.0.lock().as_usize
    }

    fn try_to_proto(&self) -> Result<Option<EncodedCustomMetric>> {
        let state = self.0.lock();
        Ok(if state.values == 1 {
            state.encoded.clone()
        } else {
            None
        })
    }

    fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
        other
            .as_any()
            .downcast_ref::<UndecodedCustomMetric>()
            .is_some_and(|other| {
                other.sent_display() == self.sent_display()
                    && other.as_usize() == self.as_usize()
            })
    }
}

fn to_usize(n: u64) -> Result<usize> {
    usize::try_from(n)
        .map_err(|_| internal_datafusion_err!("metric value {n} doesn't fit in usize"))
}

fn count(n: u64) -> Result<Count> {
    let count = Count::new();
    count.add(to_usize(n)?);
    Ok(count)
}

fn gauge(n: u64) -> Result<Gauge> {
    let gauge = Gauge::new();
    gauge.set(to_usize(n)?);
    Ok(gauge)
}

fn time(nanos: u64) -> Result<Time> {
    let time = Time::new();
    // `add_duration` would turn 0 into 1 ns.
    time.add_duration_exact(std::time::Duration::from_nanos(nanos));
    Ok(time)
}

fn timestamp_to_proto(timestamp: &Timestamp) -> MetricTimestamp {
    MetricTimestamp {
        nanos: timestamp.value().and_then(|ts| ts.timestamp_nanos_opt()),
    }
}

fn timestamp(ts: &MetricTimestamp) -> Timestamp {
    let timestamp = Timestamp::new();
    if let Some(nanos) = ts.nanos {
        timestamp.set(DateTime::from_timestamp_nanos(nanos));
    }
    timestamp
}

fn metric_type_to_proto(metric_type: MetricType) -> MetricTypeNode {
    match metric_type {
        MetricType::Dev => MetricTypeNode::MetricTypeDev,
        MetricType::Summary => MetricTypeNode::MetricTypeSummary,
    }
}

fn metric_type_from_proto(metric_type: i32) -> MetricType {
    match MetricTypeNode::try_from(metric_type) {
        Ok(MetricTypeNode::MetricTypeSummary) => MetricType::Summary,
        _ => MetricType::Dev,
    }
}

fn category_to_proto(category: MetricCategory) -> MetricCategoryNode {
    match category {
        MetricCategory::Rows => MetricCategoryNode::MetricCategoryRows,
        MetricCategory::Bytes => MetricCategoryNode::MetricCategoryBytes,
        MetricCategory::Timing => MetricCategoryNode::MetricCategoryTiming,
        MetricCategory::Uncategorized => MetricCategoryNode::MetricCategoryUncategorized,
    }
}

fn category_from_proto(category: i32) -> Option<MetricCategory> {
    match MetricCategoryNode::try_from(category).ok()? {
        MetricCategoryNode::MetricCategoryRows => Some(MetricCategory::Rows),
        MetricCategoryNode::MetricCategoryBytes => Some(MetricCategory::Bytes),
        MetricCategoryNode::MetricCategoryTiming => Some(MetricCategory::Timing),
        MetricCategoryNode::MetricCategoryUncategorized => {
            Some(MetricCategory::Uncategorized)
        }
        MetricCategoryNode::MetricCategoryUnspecified => None,
    }
}

fn merge_strategy_to_proto(strategy: &RatioMergeStrategy) -> RatioMergeStrategyNode {
    match strategy {
        RatioMergeStrategy::AddPartAddTotal => {
            RatioMergeStrategyNode::RatioMergeStrategyAddPartAddTotal
        }
        RatioMergeStrategy::AddPartSetTotal => {
            RatioMergeStrategyNode::RatioMergeStrategyAddPartSetTotal
        }
        RatioMergeStrategy::SetPartAddTotal => {
            RatioMergeStrategyNode::RatioMergeStrategySetPartAddTotal
        }
    }
}

fn merge_strategy_from_proto(strategy: i32) -> RatioMergeStrategy {
    match RatioMergeStrategyNode::try_from(strategy) {
        Ok(RatioMergeStrategyNode::RatioMergeStrategyAddPartSetTotal) => {
            RatioMergeStrategy::AddPartSetTotal
        }
        Ok(RatioMergeStrategyNode::RatioMergeStrategySetPartAddTotal) => {
            RatioMergeStrategy::SetPartAddTotal
        }
        _ => RatioMergeStrategy::AddPartAddTotal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{ExtensionMetricFromProto, extension_metric};
    use chrono::Utc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Keeps the largest value it is aggregated with.
    #[derive(Debug, Default)]
    struct MaxValue(AtomicUsize);

    impl Display for MaxValue {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "max {}", self.as_usize())
        }
    }

    impl CustomMetricValue for MaxValue {
        fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
            Arc::new(Self::default())
        }

        fn aggregate(&self, other: Arc<dyn CustomMetricValue>) {
            // The idiom the `CustomMetricValue` docs show.
            let other = other.as_any().downcast_ref::<Self>().unwrap();
            self.0.fetch_max(other.as_usize(), Ordering::Relaxed);
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_usize(&self) -> usize {
            self.0.load(Ordering::Relaxed)
        }

        fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
            other
                .as_any()
                .downcast_ref::<Self>()
                .is_some_and(|other| other.as_usize() == self.as_usize())
        }

        fn try_to_proto(&self) -> Result<Option<EncodedCustomMetric>> {
            Ok(Some(extension_metric::<Self>(
                (self.as_usize() as u64).to_le_bytes().to_vec(),
            )))
        }
    }

    impl ExtensionMetricFromProto for MaxValue {
        const NAME: &'static str = "test.MaxValue";

        fn try_from_proto(
            payload: &[u8],
            _ctx: &crate::metrics::CustomMetricDecodeCtx,
        ) -> Result<Arc<dyn CustomMetricValue>> {
            let bytes: [u8; 8] = payload
                .try_into()
                .map_err(|_| internal_datafusion_err!("MaxValue takes 8 bytes"))?;
            Ok(Arc::new(MaxValue(AtomicUsize::new(
                u64::from_le_bytes(bytes) as usize,
            ))))
        }
    }

    /// Doesn't encode itself.
    #[derive(Debug)]
    struct Opaque(usize);

    impl Display for Opaque {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "opaque {}", self.0)
        }
    }

    impl CustomMetricValue for Opaque {
        fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
            Arc::new(Opaque(0))
        }

        fn aggregate(&self, _other: Arc<dyn CustomMetricValue>) {}

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_usize(&self) -> usize {
            self.0
        }

        fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
            other.as_usize() == self.0
        }
    }

    fn max_value(n: usize) -> MetricValue {
        MetricValue::Custom {
            name: "max_value".into(),
            value: Arc::new(MaxValue(AtomicUsize::new(n))),
        }
    }

    fn registry() -> ProtoDecoderRegistry {
        let mut registry = ProtoDecoderRegistry::new();
        MaxValue::register_proto(&mut registry).unwrap();
        registry
    }

    fn roundtrip(set: &MetricsSet, registry: &ProtoDecoderRegistry) -> MetricsSet {
        MetricsSet::from_proto(&set.to_proto().unwrap(), registry).unwrap()
    }

    fn every_value() -> Vec<MetricValue> {
        let pruning_metrics = PruningMetrics::new();
        pruning_metrics.add_pruned(3);
        pruning_metrics.add_matched(5);
        pruning_metrics.add_fully_matched(2);
        let ratio_metrics = RatioMetrics::new()
            .with_merge_strategy(RatioMergeStrategy::AddPartSetTotal)
            .with_display_raw_values(false);
        ratio_metrics.add_part(1);
        ratio_metrics.add_total(4);
        let start = Timestamp::new();
        start.set(DateTime::from_timestamp_nanos(1_700_000_000_123_456_789));
        vec![
            MetricValue::OutputRows(count(1).unwrap()),
            MetricValue::ElapsedCompute(time(0).unwrap()),
            MetricValue::SpillCount(count(2).unwrap()),
            MetricValue::SpilledBytes(count(3).unwrap()),
            MetricValue::OutputBytes(count(4).unwrap()),
            MetricValue::OutputBatches(count(5).unwrap()),
            MetricValue::SpilledRows(count(6).unwrap()),
            MetricValue::CurrentMemoryUsage(gauge(7).unwrap()),
            MetricValue::Count {
                name: "named".into(),
                count: count(8).unwrap(),
            },
            MetricValue::Gauge {
                name: "named".into(),
                gauge: gauge(9).unwrap(),
            },
            MetricValue::PeakMemoryUsage {
                name: "peak_mem_used".into(),
                gauge: gauge(10).unwrap(),
            },
            MetricValue::Time {
                name: "named".into(),
                time: time(11).unwrap(),
            },
            MetricValue::StartTimestamp(start),
            MetricValue::EndTimestamp(Timestamp::new()),
            MetricValue::PruningMetrics {
                name: "row_groups_pruned_statistics".into(),
                pruning_metrics,
            },
            MetricValue::Ratio {
                name: "selectivity".into(),
                ratio_metrics,
            },
            max_value(12),
        ]
    }

    #[test]
    fn every_value_keeps_its_variant_and_numbers() {
        let mut set = MetricsSet::new();
        for (i, value) in every_value().into_iter().enumerate() {
            set.push(Arc::new(
                Metric::new_with_labels(
                    value,
                    Some(i),
                    vec![Label::new("filename", format!("file_{i}.parquet"))],
                )
                .with_type(MetricType::Summary)
                .with_category(MetricCategory::Bytes),
            ));
        }

        let decoded = roundtrip(&set, &registry());
        let pairs: Vec<_> = set.iter().zip(decoded.iter()).collect();
        assert_eq!(pairs.len(), set.iter().count());
        for (sent, got) in pairs {
            assert_eq!(sent.value(), got.value(), "{sent}");
            assert_eq!(sent.value().to_string(), got.value().to_string());
            assert_eq!(sent.partition(), got.partition());
            assert_eq!(sent.labels(), got.labels());
            assert_eq!(sent.metric_type(), got.metric_type());
            assert_eq!(sent.metric_category(), got.metric_category());
        }
    }

    #[test]
    fn fields_that_value_equality_ignores_survive() {
        let decoded = roundtrip(
            &every_value()
                .into_iter()
                .map(|v| Arc::new(Metric::new(v, None)))
                .fold(MetricsSet::new(), |mut set, m| {
                    set.push(m);
                    set
                }),
            &registry(),
        );
        for metric in decoded.iter() {
            match metric.value() {
                MetricValue::PruningMetrics {
                    pruning_metrics, ..
                } => assert_eq!(pruning_metrics.fully_matched(), 2),
                MetricValue::Ratio { ratio_metrics, .. } => {
                    assert!(matches!(
                        ratio_metrics.merge_strategy(),
                        RatioMergeStrategy::AddPartSetTotal
                    ));
                    assert!(!ratio_metrics.display_raw_values());
                }
                MetricValue::Custom { value, .. } => {
                    assert!(value.as_any().downcast_ref::<MaxValue>().is_some());
                }
                _ => {}
            }
        }
    }

    #[test]
    fn defaults_survive() {
        let mut set = MetricsSet::new();
        set.push(Arc::new(Metric::new(
            MetricValue::OutputRows(count(1).unwrap()),
            None,
        )));
        let decoded = roundtrip(&set, &registry());
        let metric = decoded.iter().next().unwrap();
        assert_eq!(metric.partition(), None);
        assert_eq!(metric.metric_type(), MetricType::Dev);
        assert_eq!(metric.metric_category(), None);
    }

    #[test]
    fn decoded_custom_values_aggregate_as_their_own_type() {
        let registry = registry();
        let mut set = MetricsSet::new();
        for (partition, n) in [(0, 30), (1, 12)] {
            set.push(Arc::new(Metric::new(max_value(n), Some(partition))));
        }
        let aggregated = roundtrip(&set, &registry).aggregate_by_name();
        let metric = aggregated.iter().next().unwrap();
        assert_eq!(metric.value().to_string(), "max 30");
    }

    #[test]
    fn custom_values_without_a_decoder_show_the_senders_text() {
        let mut set = MetricsSet::new();
        set.push(Arc::new(Metric::new(max_value(30), Some(0))));
        set.push(Arc::new(Metric::new(
            MetricValue::Custom {
                name: "opaque".into(),
                value: Arc::new(Opaque(7)),
            },
            Some(0),
        )));
        set.push(Arc::new(Metric::new(
            MetricValue::OutputRows(count(1).unwrap()),
            Some(0),
        )));

        let decoded = roundtrip(&set, &ProtoDecoderRegistry::new());
        let shown: Vec<_> = decoded.iter().map(|m| m.to_string()).collect();
        assert_eq!(
            shown,
            vec![
                "max_value{partition=0}=max 30",
                "opaque{partition=0}=opaque 7",
                "output_rows{partition=0}=1",
            ]
        );
    }

    #[test]
    fn undecoded_values_aggregate_to_their_sum() {
        let mut set = MetricsSet::new();
        for (partition, n) in [(0, 30), (1, 12)] {
            set.push(Arc::new(Metric::new(
                MetricValue::Custom {
                    name: "opaque".into(),
                    value: Arc::new(Opaque(n)),
                },
                Some(partition),
            )));
        }
        let decoded = roundtrip(&set, &ProtoDecoderRegistry::new());

        // One value keeps its text, even after aggregating into an empty one.
        let single = MetricsSet::from_proto(
            &decoded.for_partition(0).to_proto().unwrap(),
            &ProtoDecoderRegistry::new(),
        )
        .unwrap()
        .aggregate_by_name();
        assert_eq!(
            single.iter().next().unwrap().value().to_string(),
            "opaque 30"
        );

        let aggregated = decoded.aggregate_by_name();
        assert_eq!(aggregated.iter().next().unwrap().value().to_string(), "42");
    }

    fn corrupt_payload(set: &MetricsSet) -> MetricsSetNode {
        let mut node = set.to_proto().unwrap();
        let Some(Value::Custom(custom)) = node.metrics[0]
            .value
            .as_mut()
            .and_then(|v| v.value.as_mut())
        else {
            unreachable!()
        };
        custom.payload = vec![1, 2, 3];
        node
    }

    #[test]
    fn a_payload_that_fails_to_decode_shows_the_senders_text() {
        let mut set = MetricsSet::new();
        set.push(Arc::new(Metric::new(max_value(30), None)));
        set.push(Arc::new(Metric::new(
            MetricValue::OutputRows(count(1).unwrap()),
            None,
        )));
        let decoded =
            MetricsSet::from_proto(&corrupt_payload(&set), &registry()).unwrap();
        let shown: Vec<_> = decoded.iter().map(|m| m.to_string()).collect();
        assert_eq!(shown, vec!["max_value=max 30", "output_rows=1"]);
    }

    /// Fails to encode on some workers.
    #[derive(Debug)]
    struct Flaky(MaxValue, bool);

    fn flaky(n: usize, encodes: bool) -> MetricValue {
        MetricValue::Custom {
            name: "max_value".into(),
            value: Arc::new(Flaky(MaxValue(AtomicUsize::new(n)), encodes)),
        }
    }

    impl Display for Flaky {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.0.fmt(f)
        }
    }

    impl CustomMetricValue for Flaky {
        fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
            unreachable!("only sent, never aggregated")
        }

        fn aggregate(&self, _other: Arc<dyn CustomMetricValue>) {
            unreachable!("only sent, never aggregated")
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_usize(&self) -> usize {
            self.0.as_usize()
        }

        fn is_eq(&self, _other: &Arc<dyn CustomMetricValue>) -> bool {
            unreachable!("only sent, never compared")
        }

        fn try_to_proto(&self) -> Result<Option<EncodedCustomMetric>> {
            if self.1 {
                self.0.try_to_proto()
            } else {
                Err(internal_datafusion_err!("can't encode"))
            }
        }
    }

    #[test]
    fn a_value_that_fails_to_encode_doesnt_stop_the_set() {
        let mut set = MetricsSet::new();
        set.push(Arc::new(Metric::new(flaky(30, false), Some(0))));
        set.push(Arc::new(Metric::new(
            MetricValue::OutputRows(count(1).unwrap()),
            Some(0),
        )));
        let decoded = roundtrip(&set, &registry());
        let shown: Vec<_> = decoded.iter().map(|m| m.to_string()).collect();
        assert_eq!(
            shown,
            vec![
                "max_value{partition=0}=max 30",
                "output_rows{partition=0}=1"
            ]
        );
    }

    #[test]
    fn values_with_and_without_their_type_aggregate_without_panicking() {
        // Partitions in both orders, so that either kind comes first.
        for encodes in [[true, false, true], [false, true, true]] {
            let mut set = MetricsSet::new();
            for (partition, (n, encodes)) in
                [30, 12, 5].into_iter().zip(encodes).enumerate()
            {
                set.push(Arc::new(Metric::new(flaky(n, encodes), Some(partition))));
            }
            let aggregated = roundtrip(&set, &registry()).aggregate_by_name();
            let metric = aggregated.iter().next().unwrap();
            // The type's own max is lost, so the values add up.
            assert_eq!(metric.value().to_string(), "47", "{encodes:?}");
        }
    }

    #[test]
    fn a_hop_without_the_decoder_passes_the_encoding_on() {
        let mut set = MetricsSet::new();
        set.push(Arc::new(Metric::new(max_value(30), None)));
        let hop = roundtrip(&set, &ProtoDecoderRegistry::new());
        let last = roundtrip(&hop, &registry());
        let MetricValue::Custom { value, .. } = last.iter().next().unwrap().value()
        else {
            unreachable!()
        };
        assert!(value.as_any().downcast_ref::<MaxValue>().is_some());
    }

    #[test]
    fn an_unknown_kind_of_value_on_the_wire_is_left_out() {
        use prost::Message;
        // A `MetricValueNode` whose oneof member has tag 99, which this
        // version doesn't know: key (99 << 3 | varint) = 792, then the value 1.
        let unknown = MetricValueNode::decode([0x98, 0x06, 0x01].as_slice()).unwrap();
        let node = MetricsSetNode {
            metrics: vec![MetricNode {
                value: Some(unknown),
                ..Default::default()
            }],
        };
        let node = MetricsSetNode::decode(node.encode_to_vec().as_slice()).unwrap();
        let decoded = MetricsSet::from_proto(&node, &registry()).unwrap();
        assert_eq!(decoded.iter().count(), 0);
    }

    #[test]
    fn timestamps_keep_nanoseconds() {
        let now = Utc::now();
        let ts = Timestamp::new();
        ts.set(now);
        assert_eq!(timestamp(&timestamp_to_proto(&ts)).value(), Some(now));
        assert_eq!(
            timestamp(&timestamp_to_proto(&Timestamp::new())).value(),
            None
        );
    }

    #[test]
    fn an_undecoded_value_keeps_its_text_when_merged_with_an_empty_one() {
        let value: Arc<dyn CustomMetricValue> = Arc::new(UndecodedCustomMetric::new(
            "opaque 30".to_string(),
            30,
            None,
        ));
        let total = value.new_empty();
        total.aggregate(Arc::clone(&value));
        total.aggregate(value.new_empty());
        assert_eq!(total.to_string(), "opaque 30");
        total.aggregate(Arc::clone(&value));
        assert_eq!(total.to_string(), "60");
    }

    #[test]
    fn metrics_of_an_unknown_kind_are_left_out() {
        let mut set = MetricsSet::new();
        set.push(Arc::new(Metric::new(
            MetricValue::OutputRows(count(1).unwrap()),
            None,
        )));
        let mut node = set.to_proto().unwrap();
        // What a receiver sees for a oneof member it doesn't know.
        node.metrics.push(MetricNode {
            value: Some(MetricValueNode { value: None }),
            ..Default::default()
        });
        let decoded = MetricsSet::from_proto(&node, &registry()).unwrap();
        assert_eq!(decoded.iter().count(), 1);
    }

    #[test]
    fn unknown_enum_values_read_as_the_defaults() {
        assert_eq!(metric_type_from_proto(99), MetricType::Dev);
        assert_eq!(category_from_proto(99), None);
        assert!(matches!(
            merge_strategy_from_proto(99),
            RatioMergeStrategy::AddPartAddTotal
        ));
    }

    #[test]
    fn every_enum_value_roundtrips() {
        for metric_type in [MetricType::Summary, MetricType::Dev] {
            assert_eq!(
                metric_type_from_proto(metric_type_to_proto(metric_type) as i32),
                metric_type
            );
        }
        for category in [
            MetricCategory::Rows,
            MetricCategory::Bytes,
            MetricCategory::Timing,
            MetricCategory::Uncategorized,
        ] {
            assert_eq!(
                category_from_proto(category_to_proto(category) as i32),
                Some(category)
            );
        }
        for strategy in [
            RatioMergeStrategy::AddPartAddTotal,
            RatioMergeStrategy::AddPartSetTotal,
            RatioMergeStrategy::SetPartAddTotal,
        ] {
            let back =
                merge_strategy_from_proto(merge_strategy_to_proto(&strategy) as i32);
            assert_eq!(format!("{back:?}"), format!("{strategy:?}"));
        }
    }
}
