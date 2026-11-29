// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Encoding shared by the composed logical and physical extension codecs.

use std::sync::Arc;

use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use prost::Message;

/// The position of the codec that encoded `blob` in the composed codec's
/// list, and the bytes it wrote.
#[derive(Clone, PartialEq, prost::Message)]
struct DataEncoderTuple {
    #[prost(uint32, tag = 1)]
    pub encoder_position: u32,

    #[prost(bytes, tag = 2)]
    pub blob: Vec<u8>,
}

fn empty_list() -> DataFusionError {
    DataFusionError::NotImplemented("Empty list of composed codecs".to_owned())
}

fn write_tuple(buf: &mut Vec<u8>, position: usize, blob: Vec<u8>) -> Result<()> {
    let encoder_position =
        u32::try_from(position).map_err(|e| internal_datafusion_err!("{e}"))?;
    DataEncoderTuple {
        encoder_position,
        blob,
    }
    .encode(buf)
    .map_err(|e| internal_datafusion_err!("{e}"))
}

/// Encodes with the first codec that succeeds.
pub(crate) fn encode_first<C: ?Sized>(
    codecs: &[Arc<C>],
    buf: &mut Vec<u8>,
    mut encode: impl FnMut(&C, &mut Vec<u8>) -> Result<()>,
) -> Result<()> {
    let mut last_err = None;
    for (position, codec) in codecs.iter().enumerate() {
        let mut data = vec![];
        match encode(codec.as_ref(), &mut data) {
            Ok(()) => return write_tuple(buf, position, data),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(empty_list))
}

/// Decodes with the codec whose position `buf` records.
pub(crate) fn decode_at<C: ?Sized, R>(
    codecs: &[Arc<C>],
    buf: &[u8],
    decode: impl FnOnce(&C, &[u8]) -> Result<R>,
) -> Result<R> {
    let proto =
        DataEncoderTuple::decode(buf).map_err(|e| internal_datafusion_err!("{e}"))?;
    let codec = codecs.get(proto.encoder_position as usize).ok_or_else(|| {
        internal_datafusion_err!(
            "The payload was encoded by codec {} of a composed codec, but this one \
             composes {}",
            proto.encoder_position,
            codecs.len()
        )
    })?;
    decode(codec.as_ref(), &proto.blob)
}

/// Encodes a function or file format with the first codec that writes a
/// payload for it.
///
/// Codecs report `Ok` with an empty payload for values they don't serialize,
/// so the first `Ok` is not necessarily the owning codec. If no codec writes
/// bytes, `buf` stays empty and the value is decoded by name.
pub(crate) fn encode_payload<C: ?Sized>(
    codecs: &[Arc<C>],
    buf: &mut Vec<u8>,
    mut encode: impl FnMut(&C, &mut Vec<u8>) -> Result<()>,
) -> Result<()> {
    let mut last_err = None;
    let mut any_ok = false;
    for (position, codec) in codecs.iter().enumerate() {
        let mut data = vec![];
        match encode(codec.as_ref(), &mut data) {
            Ok(()) if data.is_empty() => any_ok = true,
            Ok(()) => return write_tuple(buf, position, data),
            Err(err) => last_err = Some(err),
        }
    }
    match last_err {
        Some(err) if !any_ok => Err(err),
        _ => Ok(()),
    }
}

/// What a codec's empty file format payload decodes to.
pub(crate) enum EmptyDecode {
    /// The same format that was encoded.
    Same,
    /// A different format, so the codec doesn't own this one.
    Other,
    /// `NotImplemented`, as from the trait default: the codec reads no formats.
    NotImplemented,
    /// Another error, perhaps only because the check runs without the session.
    Error,
}

/// Encodes a file format with the first codec that writes a payload for it.
///
/// Unlike a function, a file format has no name to fall back on, and an empty
/// payload is a valid encoding (the Arrow codec writes none). So if no codec
/// writes bytes, the format goes to the first codec that returned `Ok` and
/// whose empty payload decodes to the same format, else to the first whose
/// empty payload fails with an error other than `NotImplemented`. If neither
/// exists, no codec can be shown to read the format back, and this fails
/// rather than guess. The position is recorded, and decoding uses only that
/// codec: see [`decode_at`].
pub(crate) fn encode_file_format<C: ?Sized>(
    codecs: &[Arc<C>],
    buf: &mut Vec<u8>,
    mut encode: impl FnMut(&C, &mut Vec<u8>) -> Result<()>,
    decode_empty: impl Fn(&C) -> EmptyDecode,
) -> Result<()> {
    let mut last_err = None;
    let mut empty_ok = vec![];
    for (position, codec) in codecs.iter().enumerate() {
        let mut data = vec![];
        match encode(codec.as_ref(), &mut data) {
            Ok(()) if data.is_empty() => empty_ok.push(position),
            Ok(()) => return write_tuple(buf, position, data),
            Err(err) => last_err = Some(err),
        }
    }
    if empty_ok.is_empty() {
        return Err(last_err.unwrap_or_else(empty_list));
    }
    let mut first_error = None;
    for position in empty_ok {
        match decode_empty(codecs[position].as_ref()) {
            EmptyDecode::Same => return write_tuple(buf, position, vec![]),
            EmptyDecode::Error => {
                first_error.get_or_insert(position);
            }
            EmptyDecode::Other | EmptyDecode::NotImplemented => {}
        }
    }
    match first_error {
        Some(position) => write_tuple(buf, position, vec![]),
        None => Err(DataFusionError::NotImplemented(
            "No composed codec can encode this file format so that it decodes back"
                .to_owned(),
        )),
    }
}

/// Decodes a value encoded by [`encode_payload`]. An empty `buf` means no
/// codec wrote a payload, so every codec gets a chance to resolve it.
pub(crate) fn decode_payload<C: ?Sized, R>(
    codecs: &[Arc<C>],
    buf: &[u8],
    mut decode: impl FnMut(&C, &[u8]) -> Result<R>,
) -> Result<R> {
    if !buf.is_empty() {
        return decode_at(codecs, buf, decode);
    }
    let mut last_err = None;
    for codec in codecs {
        match decode(codec.as_ref(), buf) {
            Ok(r) => return Ok(r),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(empty_list))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The position `encode_file_format` records when no codec writes bytes
    /// and each codec's empty payload decodes as given.
    fn chosen(decodes: &[EmptyDecode]) -> Option<u32> {
        let codecs: Vec<Arc<usize>> = (0..decodes.len()).map(Arc::new).collect();
        let mut buf = vec![];
        encode_file_format(
            &codecs,
            &mut buf,
            |_, _| Ok(()),
            |i| match decodes[*i] {
                EmptyDecode::Same => EmptyDecode::Same,
                EmptyDecode::Other => EmptyDecode::Other,
                EmptyDecode::NotImplemented => EmptyDecode::NotImplemented,
                EmptyDecode::Error => EmptyDecode::Error,
            },
        )
        .ok()?;
        Some(
            DataEncoderTuple::decode(buf.as_slice())
                .unwrap()
                .encoder_position,
        )
    }

    #[test]
    fn empty_file_format_payload_goes_to_the_likeliest_owner() {
        use EmptyDecode::*;
        assert_eq!(chosen(&[Other, Same]), Some(1));
        assert_eq!(chosen(&[Error, Same]), Some(1));
        assert_eq!(chosen(&[Other, Error]), Some(1));
        assert_eq!(chosen(&[NotImplemented, Error]), Some(1));
        assert_eq!(chosen(&[Error, Other, Error]), Some(0));
        assert_eq!(chosen(&[Other, Other]), None);
        assert_eq!(chosen(&[NotImplemented]), None);
    }
}
