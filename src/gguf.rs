//! Zero-copy memory-mapped GGUF v3 reader tailored for Ternary-Bonsai-2.5-27B (PQ2_0 + MTP)
//! and Ternary-Bonsai-2.5-27B-mmproj-BF16.

#![allow(dead_code)]

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_PQ2_0: u32 = 142;
pub const GGML_TYPE_PTQ1_0: u32 = 143;

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayI32(Vec<i32>),
    ArrayU32(Vec<u32>),
    ArrayF32(Vec<f32>),
    ArrayBool(Vec<bool>),
    ArrayStr(Vec<String>),
}

impl MetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            MetaValue::U32(v) => Some(v),
            MetaValue::I32(v) if v >= 0 => Some(v as u32),
            MetaValue::U64(v) => Some(v as u32),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetaValue::Bool(b) => Some(b),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // ggml order: ne[0] = fastest/inner dim (K for matmul), ne[1] = rows (N)
    pub ggml_type: u32,
    pub offset: u64,
    pub byte_size: usize,
}

pub struct GgufFile {
    mmap: Mmap,
    pub meta: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "GGUF EOF at {} (need {} bytes, len {})",
                self.pos,
                n,
                self.data.len()
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    #[inline]
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    #[inline]
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.read_bytes(1)?[0] as i8)
    }
    #[inline]
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    #[inline]
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    #[inline]
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    #[inline]
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    #[inline]
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    #[inline]
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    #[inline]
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    #[inline]
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    #[inline]
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, vtype: u32) -> Result<MetaValue, String> {
        match vtype {
            0 => Ok(MetaValue::U8(self.u8()?)),
            1 => Ok(MetaValue::I8(self.i8()?)),
            2 => Ok(MetaValue::U16(self.u16()?)),
            3 => Ok(MetaValue::I16(self.i16()?)),
            4 => Ok(MetaValue::U32(self.u32()?)),
            5 => Ok(MetaValue::I32(self.i32()?)),
            6 => Ok(MetaValue::F32(self.f32()?)),
            7 => Ok(MetaValue::Bool(self.u8()? != 0)),
            8 => Ok(MetaValue::Str(self.string()?)),
            10 => Ok(MetaValue::U64(self.u64()?)),
            11 => Ok(MetaValue::I64(self.i64()?)),
            12 => Ok(MetaValue::F64(self.f64()?)),
            9 => {
                let etype = self.u32()?;
                let cnt = self.u64()? as usize;
                match etype {
                    4 => {
                        let raw = self.read_bytes(cnt * 4)?;
                        let mut v = Vec::with_capacity(cnt);
                        for ch in raw.chunks_exact(4) {
                            v.push(u32::from_le_bytes(ch.try_into().unwrap()));
                        }
                        Ok(MetaValue::ArrayU32(v))
                    }
                    5 => {
                        let raw = self.read_bytes(cnt * 4)?;
                        let mut v = Vec::with_capacity(cnt);
                        for ch in raw.chunks_exact(4) {
                            v.push(i32::from_le_bytes(ch.try_into().unwrap()));
                        }
                        Ok(MetaValue::ArrayI32(v))
                    }
                    6 => {
                        let raw = self.read_bytes(cnt * 4)?;
                        let mut v = Vec::with_capacity(cnt);
                        for ch in raw.chunks_exact(4) {
                            v.push(f32::from_le_bytes(ch.try_into().unwrap()));
                        }
                        Ok(MetaValue::ArrayF32(v))
                    }
                    7 => {
                        let raw = self.read_bytes(cnt)?;
                        Ok(MetaValue::ArrayBool(raw.iter().map(|&b| b != 0).collect()))
                    }
                    8 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            v.push(self.string()?);
                        }
                        Ok(MetaValue::ArrayStr(v))
                    }
                    other => Err(format!("Unsupported GGUF array element type {other}")),
                }
            }
            other => Err(format!("Unsupported GGUF value type {other}")),
        }
    }
}

pub fn tensor_byte_size(dims: &[u64], ggml_type: u32) -> Result<usize, String> {
    let nelem: u64 = dims.iter().copied().product();
    match ggml_type {
        GGML_TYPE_F32 => Ok((nelem * 4) as usize),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok((nelem * 2) as usize),
        GGML_TYPE_Q4_0 => {
            // 32 elements per block, 18 bytes per block (fp16 d + 16 bytes qs)
            assert!(dims[0] % 32 == 0);
            Ok(((nelem / 32) * 18) as usize)
        }
        GGML_TYPE_PQ2_0 => {
            // 128 elements per block, 34 bytes per block (fp16 d + 32 bytes qs)
            assert!(dims[0] % 128 == 0);
            Ok(((nelem / 128) * 34) as usize)
        }
        GGML_TYPE_PTQ1_0 => {
            // 128 elements per block, 28 bytes per block (24 B qs + 2 B qh + fp16 d)
            assert!(dims[0] % 128 == 0);
            Ok(((nelem / 128) * 28) as usize)
        }
        other => Err(format!("Unsupported GGML tensor type {other}")),
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open {}: {e}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("Failed to mmap {}: {e}", path.as_ref().display()))?;

        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err("Not a GGUF file".to_string());
        }
        let version = cur.u32()?;
        if version != 3 {
            return Err(format!("Expected GGUF v3, got v{version}"));
        }
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        let mut meta = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype)?;
            meta.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let nd = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(cur.u64()?);
            }
            let ggml_type = cur.u32()?;
            let offset = cur.u64()?;
            let byte_size = tensor_byte_size(&dims, ggml_type)?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    byte_size,
                },
            );
        }

        let alignment = meta
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as usize;
        let data_offset = (cur.pos + alignment - 1) / alignment * alignment;

        Ok(Self {
            mmap,
            meta,
            tensors,
            data_offset,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{name}'"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let t = self.tensor_info(name)?;
        let start = self.data_offset + t.offset as usize;
        let end = start + t.byte_size;
        if end > self.mmap.len() {
            return Err(format!(
                "Tensor '{name}' out of bounds: {end} > {}",
                self.mmap.len()
            ));
        }
        Ok(&self.mmap[start..end])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor_info(name)?;
        if t.ggml_type != GGML_TYPE_F32 {
            return Err(format!("Expected F32 for '{name}', got {}", t.ggml_type));
        }
        let b = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(b.len() / 4);
        for ch in b.chunks_exact(4) {
            out.push(f32::from_le_bytes(ch.try_into().unwrap()));
        }
        Ok(out)
    }
}
