use anyhow::{bail, Result};
use std::collections::BTreeMap;

const MAX_BENCODE_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BValue {
    Int(i64),
    Bytes(Vec<u8>),
    List(Vec<BValue>),
    Dict(BTreeMap<Vec<u8>, BValue>),
}

impl BValue {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            BValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            BValue::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        self.as_bytes().and_then(|b| std::str::from_utf8(b).ok())
    }

    pub fn as_list(&self) -> Option<&[BValue]> {
        match self {
            BValue::List(l) => Some(l.as_slice()),
            _ => None,
        }
    }

    pub fn as_dict(&self) -> Option<&BTreeMap<Vec<u8>, BValue>> {
        match self {
            BValue::Dict(d) => Some(d),
            _ => None,
        }
    }

    pub fn dict_get(&self, key: &[u8]) -> Option<&BValue> {
        self.as_dict()?.get(key)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        match self {
            BValue::Int(i) => {
                out.push(b'i');
                out.extend_from_slice(i.to_string().as_bytes());
                out.push(b'e');
            }
            BValue::Bytes(b) => {
                out.extend_from_slice(b.len().to_string().as_bytes());
                out.push(b':');
                out.extend_from_slice(b);
            }
            BValue::List(items) => {
                out.push(b'l');
                for item in items {
                    item.encode_into(out);
                }
                out.push(b'e');
            }
            BValue::Dict(map) => {
                // BTreeMap guarantees canonical lexicographic byte-order keys per BEP-3/BEP-52.
                out.push(b'd');
                for (k, v) in map {
                    out.extend_from_slice(k.len().to_string().as_bytes());
                    out.push(b':');
                    out.extend_from_slice(k);
                    v.encode_into(out);
                }
                out.push(b'e');
            }
        }
    }
}

/// Decode a bencoded buffer and also return the exact raw byte span of the top-level `"info"`
/// dictionary value (if present), so infohashes match exact wire bytes.
pub fn decode_with_info_span(input: &[u8]) -> Result<(BValue, Option<(usize, usize)>)> {
    let mut pos = 0;
    let mut info_span = None;
    let val = parse_value(input, &mut pos, 0, true, &mut info_span)?;
    if pos != input.len() {
        bail!("trailing bytes after bencode value at offset {pos}");
    }
    Ok((val, info_span))
}

pub fn decode(input: &[u8]) -> Result<BValue> {
    let (v, _) = decode_with_info_span(input)?;
    Ok(v)
}

fn parse_value(
    input: &[u8],
    pos: &mut usize,
    depth: usize,
    capture_top_info: bool,
    info_span: &mut Option<(usize, usize)>,
) -> Result<BValue> {
    if depth > MAX_BENCODE_DEPTH {
        bail!("bencode nesting depth exceeded");
    }
    if *pos >= input.len() {
        bail!("unexpected EOF in bencode");
    }
    match input[*pos] {
        b'i' => {
            *pos += 1;
            let start = *pos;
            while *pos < input.len() && input[*pos] != b'e' {
                *pos += 1;
            }
            if *pos >= input.len() {
                bail!("unterminated bencode integer");
            }
            let s = std::str::from_utf8(&input[start..*pos])?;
            if s.is_empty() || (s.len() > 1 && s.starts_with('0')) || s == "-0" {
                bail!("non-canonical bencode integer '{s}'");
            }
            let n: i64 = s.parse()?;
            *pos += 1;
            Ok(BValue::Int(n))
        }
        b'l' => {
            *pos += 1;
            let mut list = Vec::new();
            while *pos < input.len() && input[*pos] != b'e' {
                list.push(parse_value(input, pos, depth + 1, false, info_span)?);
            }
            if *pos >= input.len() {
                bail!("unterminated bencode list");
            }
            *pos += 1;
            Ok(BValue::List(list))
        }
        b'd' => {
            *pos += 1;
            let mut map = BTreeMap::new();
            while *pos < input.len() && input[*pos] != b'e' {
                let key = parse_bytes(input, pos)?;
                let val_start = *pos;
                let val = parse_value(input, pos, depth + 1, false, info_span)?;
                let val_end = *pos;
                if capture_top_info && depth == 0 && key.as_slice() == b"info" {
                    *info_span = Some((val_start, val_end));
                }
                map.insert(key, val);
            }
            if *pos >= input.len() {
                bail!("unterminated bencode dict");
            }
            *pos += 1;
            Ok(BValue::Dict(map))
        }
        b'0'..=b'9' => Ok(BValue::Bytes(parse_bytes(input, pos)?)),
        other => bail!("invalid bencode prefix byte 0x{other:02x} at offset {}", *pos),
    }
}

fn parse_bytes(input: &[u8], pos: &mut usize) -> Result<Vec<u8>> {
    let start = *pos;
    while *pos < input.len() && input[*pos] != b':' {
        if !input[*pos].is_ascii_digit() {
            bail!("invalid length digit in bencode string at offset {}", *pos);
        }
        *pos += 1;
    }
    if *pos >= input.len() {
        bail!("unterminated bencode byte string length");
    }
    let len_str = std::str::from_utf8(&input[start..*pos])?;
    let len: usize = len_str.parse()?;
    *pos += 1; // skip ':'
    if input.len().saturating_sub(*pos) < len {
        bail!("truncated bencode byte string (need {len} bytes)");
    }
    let bytes = input[*pos..*pos + len].to_vec();
    *pos += len;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bencode_and_info_span() {
        let mut info = BTreeMap::new();
        info.insert(b"name".to_vec(), BValue::Bytes(b"qwen2.5".to_vec()));
        info.insert(b"meta version".to_vec(), BValue::Int(2));
        let mut root = BTreeMap::new();
        root.insert(b"announce".to_vec(), BValue::Bytes(b"udp://tracker.pirateface.co:6969/announce".to_vec()));
        root.insert(b"info".to_vec(), BValue::Dict(info.clone()));
        let encoded = BValue::Dict(root).encode();

        let (decoded, span) = decode_with_info_span(&encoded).unwrap();
        let (s, e) = span.expect("info span must be captured");
        assert_eq!(&encoded[s..e], BValue::Dict(info).encode().as_slice());
        assert_eq!(
            decoded.dict_get(b"announce").and_then(BValue::as_str),
            Some("udp://tracker.pirateface.co:6969/announce")
        );
    }
}
