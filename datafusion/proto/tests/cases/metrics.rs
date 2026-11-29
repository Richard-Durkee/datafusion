// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Round trips of [`MetricsSet`] through protobuf.

use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use chrono::DateTime;
use datafusion::physical_plan::metrics::{
    Count, CustomMetricDecodeCtx, CustomMetricValue, EncodedCustomMetric,
    ExtensionMetricFromProto, Gauge, Label, Metric, MetricCategory, MetricType,
    MetricValue, MetricsSet, PruningMetrics, RatioMergeStrategy, RatioMetrics, Time,
    Timestamp, extension_metric,
};
use datafusion_common::{Result, internal_datafusion_err};
use datafusion_proto::physical_plan::metrics::{
    parse_metrics_set, serialize_metrics_set,
};
use datafusion_proto::protobuf;
use datafusion_proto_models::ProtoDecoderRegistry;
use prost::Message;

fn roundtrip(set: &MetricsSet, registry: Option<&ProtoDecoderRegistry>) -> MetricsSet {
    let bytes = serialize_metrics_set(set).encode_to_vec();
    let proto = protobuf::MetricsSetNode::decode(bytes.as_slice()).unwrap();
    parse_metrics_set(&proto, registry)
}

fn assert_same(before: &MetricsSet, after: &MetricsSet) {
    let before: Vec<_> = before.iter().collect();
    let after: Vec<_> = after.iter().collect();
    assert_eq!(before.len(), after.len());
    for (b, a) in before.iter().zip(&after) {
        assert_eq!(b.to_string(), a.to_string());
        assert_eq!(b.value().name(), a.value().name());
        assert_eq!(b.value().as_usize(), a.value().as_usize());
        assert_eq!(b.partition(), a.partition());
        assert_eq!(b.labels(), a.labels());
        assert_eq!(b.metric_type(), a.metric_type());
        assert_eq!(b.metric_category(), a.metric_category());
    }
}

fn count(n: usize) -> Count {
    let c = Count::new();
    c.add(n);
    c
}

fn gauge(n: usize) -> Gauge {
    let g = Gauge::new();
    g.set(n);
    g
}

fn time(nanos: u64) -> Time {
    let t = Time::new();
    t.add_duration_exact(Duration::from_nanos(nanos));
    t
}

#[test]
fn roundtrip_every_builtin_metric_value() {
    let start = Timestamp::new();
    start.set(DateTime::from_timestamp_nanos(1_700_000_000_123_456_789));
    let pruning = PruningMetrics::new();
    pruning.add_pruned(3);
    pruning.add_matched(7);
    pruning.add_fully_matched(2);
    let ratio = RatioMetrics::new()
        .with_merge_strategy(RatioMergeStrategy::AddPartSetTotal)
        .with_display_raw_values(false);
    ratio.add_part(5);
    ratio.add_total(20);

    let values = vec![
        MetricValue::OutputRows(count(10)),
        MetricValue::ElapsedCompute(time(1_234_567)),
        MetricValue::SpillCount(count(1)),
        MetricValue::SpilledBytes(count(4096)),
        MetricValue::OutputBytes(count(8192)),
        MetricValue::OutputBatches(count(3)),
        MetricValue::SpilledRows(count(99)),
        MetricValue::CurrentMemoryUsage(gauge(512)),
        MetricValue::Count {
            name: "rows_seen".into(),
            count: count(42),
        },
        MetricValue::Gauge {
            name: "queue_depth".into(),
            gauge: gauge(6),
        },
        MetricValue::PeakMemoryUsage {
            name: "peak_mem_used".into(),
            gauge: gauge(1 << 20),
        },
        MetricValue::Time {
            name: "fetch_time".into(),
            time: time(77),
        },
        MetricValue::Time {
            name: "idle_time".into(),
            time: time(0),
        },
        MetricValue::StartTimestamp(start),
        MetricValue::EndTimestamp(Timestamp::new()),
        MetricValue::PruningMetrics {
            name: "row_groups_pruned".into(),
            pruning_metrics: pruning,
        },
        MetricValue::Ratio {
            name: "selectivity".into(),
            ratio_metrics: ratio,
        },
    ];

    let mut set = MetricsSet::new();
    for (i, value) in values.into_iter().enumerate() {
        let mut metric = Metric::new_with_labels(
            value,
            (i % 2 == 0).then_some(i),
            vec![Label::new("filename", format!("part-{i}.parquet"))],
        );
        if i % 3 == 0 {
            metric = metric.with_type(MetricType::Summary);
        }
        if i % 4 == 0 {
            metric = metric.with_category(MetricCategory::Bytes);
        }
        set.push(Arc::new(metric));
    }

    let after = roundtrip(&set, None);
    assert_same(&set, &after);

    let MetricValue::Ratio { ratio_metrics, .. } = after
        .iter()
        .find(|m| m.value().name() == "selectivity")
        .unwrap()
        .value()
    else {
        panic!("expected a ratio")
    };
    assert!(matches!(
        ratio_metrics.merge_strategy(),
        RatioMergeStrategy::AddPartSetTotal
    ));
    assert!(!ratio_metrics.display_raw_values());
    let MetricValue::PruningMetrics {
        pruning_metrics, ..
    } = after
        .iter()
        .find(|m| m.value().name() == "row_groups_pruned")
        .unwrap()
        .value()
    else {
        panic!("expected pruning metrics")
    };
    assert_eq!(
        (
            pruning_metrics.pruned(),
            pruning_metrics.matched(),
            pruning_metrics.fully_matched()
        ),
        (3, 7, 2)
    );
}

/// A custom value that encodes itself and is decoded by type.
#[derive(Debug, Default)]
struct MaxMillis(AtomicUsize);

impl fmt::Display for MaxMillis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "max {} ms", self.0.load(Ordering::Relaxed))
    }
}

impl CustomMetricValue for MaxMillis {
    fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
        Arc::new(Self::default())
    }

    fn aggregate(&self, other: Arc<dyn CustomMetricValue>) {
        self.0.fetch_max(other.as_usize(), Ordering::Relaxed);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_usize(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
        other.as_usize() == self.as_usize()
    }

    fn try_to_proto(&self) -> Result<Option<EncodedCustomMetric>> {
        Ok(Some(extension_metric::<Self>(
            (self.as_usize() as u64).to_le_bytes().to_vec(),
        )))
    }
}

impl ExtensionMetricFromProto for MaxMillis {
    const NAME: &'static str = "test.MaxMillis";

    fn try_from_proto(
        payload: &[u8],
        _ctx: &CustomMetricDecodeCtx,
    ) -> Result<Arc<dyn CustomMetricValue>> {
        let bytes: [u8; 8] = payload
            .try_into()
            .map_err(|_| internal_datafusion_err!("MaxMillis takes 8 bytes"))?;
        Ok(Arc::new(MaxMillis(AtomicUsize::new(
            u64::from_le_bytes(bytes) as usize,
        ))))
    }
}

/// A custom value that does not encode itself.
#[derive(Debug, Default)]
struct Hits(AtomicUsize);

impl fmt::Display for Hits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} hits", self.0.load(Ordering::Relaxed))
    }
}

impl CustomMetricValue for Hits {
    fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
        Arc::new(Self::default())
    }

    fn aggregate(&self, other: Arc<dyn CustomMetricValue>) {
        self.0.fetch_add(other.as_usize(), Ordering::Relaxed);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_usize(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
        other.as_usize() == self.as_usize()
    }
}

fn custom_set() -> MetricsSet {
    let mut set = MetricsSet::new();
    for (partition, millis, hits) in [(0, 30, 2), (1, 50, 5)] {
        set.push(Arc::new(Metric::new(
            MetricValue::Custom {
                name: "max_wait".into(),
                value: Arc::new(MaxMillis(AtomicUsize::new(millis))),
            },
            Some(partition),
        )));
        set.push(Arc::new(Metric::new(
            MetricValue::Custom {
                name: "cache".into(),
                value: Arc::new(Hits(AtomicUsize::new(hits))),
            },
            Some(partition),
        )));
    }
    set
}

#[test]
fn roundtrip_custom_metric_values() {
    let mut registry = ProtoDecoderRegistry::new();
    MaxMillis::register_proto(&mut registry).unwrap();

    let set = custom_set();
    let after = roundtrip(&set, Some(&registry));
    assert_same(&set, &after);

    // A registered type comes back as itself, so it aggregates as itself.
    let decoded = after.iter().next().unwrap();
    let MetricValue::Custom { value, .. } = decoded.value() else {
        panic!("expected a custom value")
    };
    assert!(value.as_any().downcast_ref::<MaxMillis>().is_some());

    let aggregated = after.aggregate_by_name();
    let mut shown: Vec<_> = aggregated.iter().map(|m| m.to_string()).collect();
    shown.sort();
    // `cache` has no decoder, so its aggregate shows only the summed number.
    assert_eq!(shown, vec!["cache=7", "max_wait=max 50 ms"]);
}

#[test]
fn roundtrip_custom_metric_values_without_registry() {
    // With no decoders, every custom value keeps its text and number.
    let set = custom_set();
    let after = roundtrip(&set, None);
    assert_same(&set, &after);
}

#[test]
fn opaque_custom_value_keeps_its_text_when_aggregated_alone() {
    let mut set = MetricsSet::new();
    set.push(Arc::new(Metric::new(
        MetricValue::Custom {
            name: "cache".into(),
            value: Arc::new(Hits(AtomicUsize::new(3))),
        },
        Some(0),
    )));
    let aggregated = roundtrip(&set, None).aggregate_by_name();
    let shown: Vec<_> = aggregated.iter().map(|m| m.to_string()).collect();
    assert_eq!(shown, vec!["cache=3 hits"]);
}

#[test]
fn undecodable_custom_payload_falls_back_to_its_text() {
    let mut registry = ProtoDecoderRegistry::new();
    MaxMillis::register_proto(&mut registry).unwrap();
    let mut proto = serialize_metrics_set(&custom_set());
    for metric in &mut proto.metrics {
        if let Some(protobuf::metric_value_node::Value::Custom(custom)) =
            metric.value.as_mut().and_then(|v| v.value.as_mut())
        {
            custom.payload.truncate(3);
        }
    }
    let after = parse_metrics_set(&proto, Some(&registry));
    assert_same(&custom_set(), &after);
}

#[test]
fn metrics_from_a_newer_sender_are_skipped_or_defaulted() {
    let mut set = MetricsSet::new();
    for rows in [1, 2] {
        set.push(Arc::new(
            Metric::new(MetricValue::OutputRows(count(rows)), Some(0))
                .with_type(MetricType::Summary)
                .with_category(MetricCategory::Rows),
        ));
    }
    let mut proto = serialize_metrics_set(&set);
    // A value kind this version doesn't know decodes as no value.
    proto.metrics[0].value = Some(protobuf::MetricValueNode { value: None });
    // An unknown category or type takes its default.
    proto.metrics[1].metric_category = Some(99);
    proto.metrics[1].metric_type = 99;

    let after = parse_metrics_set(&proto, None);
    let after: Vec<_> = after.iter().collect();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].value().as_usize(), 2);
    assert_eq!(after[0].metric_category(), None);
    assert_eq!(after[0].metric_type(), MetricType::Dev);
}

#[test]
fn decoded_and_opaque_values_of_one_name_aggregate_in_either_order() {
    let mut registry = ProtoDecoderRegistry::new();
    MaxMillis::register_proto(&mut registry).unwrap();
    let max_wait = |millis| {
        Arc::new(Metric::new(
            MetricValue::Custom {
                name: "max_wait".into(),
                value: Arc::new(MaxMillis(AtomicUsize::new(millis))),
            },
            None,
        ))
    };
    let mut set = MetricsSet::new();
    set.push(max_wait(30));
    set.push(max_wait(50));
    let proto = serialize_metrics_set(&set);

    for corrupt in [0, 1] {
        let mut proto = proto.clone();
        if let Some(protobuf::metric_value_node::Value::Custom(custom)) = proto.metrics
            [corrupt]
            .value
            .as_mut()
            .and_then(|v| v.value.as_mut())
        {
            custom.payload.clear();
        }
        let after = parse_metrics_set(&proto, Some(&registry)).aggregate_by_name();
        let shown: Vec<_> = after.iter().map(|m| m.to_string()).collect();
        // Decoded first: MaxMillis takes the max. Opaque first: the sum.
        let expected = if corrupt == 0 {
            "max_wait=80"
        } else {
            "max_wait=max 50 ms"
        };
        assert_eq!(shown, vec![expected]);
    }
}
