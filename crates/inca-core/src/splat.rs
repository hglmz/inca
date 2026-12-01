//! 3D Gaussian splats: the `gaussianSplat` shape and its PLY reader.
//!
//! A splat node references its source file; the scene (and every undo snapshot) stores only the
//! path and the display attributes, never the splat arrays. Loaded data is shared through a
//! process-wide cache keyed by path and modification time, so undo, redo and duplicates don't
//! parse the file again.
//!
//! The PLY layout is the one written by the 3DGS reference trainer and most tools since:
//! `x y z`, optional `nx ny nz`, `f_dc_0..2`, `f_rest_0..N`, `opacity`, `scale_0..2`,
//! `rot_0..3` (w, x, y, z). Opacity is stored as a logit and scale as a log, so they are
//! activated on load (sigmoid and exp); rotations are normalized.

use crate::math::{Aabb, DVec3};
use crate::params::Params;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

/// SH band 0 constant, so a DC coefficient `c` gives the colour `0.5 + SH_C0 * c`.
pub const SH_C0: f32 = 0.282_094_8;

/// Splat arrays (structure of arrays), already activated.
#[derive(Default)]
pub struct SplatData {
    pub pos: Vec<[f32; 3]>,
    /// unit quaternion, w first
    pub rot: Vec<[f32; 4]>,
    /// standard deviations along the local axes (exp of the stored log scale)
    pub scale: Vec<[f32; 3]>,
    /// 0..1 (sigmoid of the stored logit)
    pub opacity: Vec<f32>,
    /// SH degree-0 coefficients (RGB), as stored
    pub dc: Vec<[f32; 3]>,
    /// higher SH coefficients per splat, `coeffs_per_channel` entries of RGB, basis-major:
    /// splat i, basis k, channel c is at `(i * coeffs + k) * 3 + c`
    pub sh_rest: Vec<f32>,
    /// 0..=3
    pub sh_degree: u8,
    /// bounds of the splats' 3-sigma extents
    pub bbox: Aabb,
}

impl SplatData {
    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
    /// Higher SH coefficients per channel for the stored degree (0, 3, 8 or 15).
    pub fn coeffs_per_channel(&self) -> usize {
        coeffs_for_degree(self.sh_degree)
    }
    /// Base colour of splat `i` (degree 0 only), before any sRGB handling.
    pub fn base_color(&self, i: usize) -> [f32; 3] {
        let d = self.dc[i];
        [0.5 + SH_C0 * d[0], 0.5 + SH_C0 * d[1], 0.5 + SH_C0 * d[2]]
    }
}

impl std::fmt::Debug for SplatData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SplatData({} splats, SH degree {})", self.len(), self.sh_degree)
    }
}

/// Splat indices ordered back to front for drawing: `row` is the node-to-view matrix's z row,
/// so `row . (p, 1)` is the view-space depth (the camera looks down -z). Depths are quantized
/// to 16 bits over the node's own depth range and counting-sorted in one pass (as most web
/// 3DGS viewers do); splats in the same bucket keep their file order.
pub fn sort_back_to_front(pos: &[[f32; 3]], row: [f32; 4]) -> Vec<u32> {
    use rayon::prelude::*;
    let z: Vec<f32> = pos.par_iter().map(|p| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3]).collect();
    let (lo, hi) = z
        .par_iter()
        .filter(|v| v.is_finite())
        .fold(|| (f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |(a, b), (c, d)| (a.min(c), b.max(d)));
    let scale = if hi > lo { 65535.0 / (hi - lo) } else { 0.0 };
    // farthest (most negative z) first; NaN depths land in bucket 0
    let keys: Vec<u16> = z.par_iter().map(|&v| ((v - lo) * scale).clamp(0.0, 65535.0) as u16).collect();
    let mut start = vec![0u32; 65536];
    for &k in &keys {
        start[k as usize] += 1;
    }
    let mut sum = 0;
    for c in start.iter_mut() {
        let k = *c;
        *c = sum;
        sum += k;
    }
    let mut out = vec![0u32; keys.len()];
    for (i, &k) in keys.iter().enumerate() {
        out[start[k as usize] as usize] = i as u32;
        start[k as usize] += 1;
    }
    out
}

fn coeffs_for_degree(d: u8) -> usize {
    ((d as usize + 1) * (d as usize + 1)).saturating_sub(1)
}

/// Shared, read-only splat data. Equality is identity, so comparing shapes stays cheap.
#[derive(Clone, Default)]
pub struct SplatHandle(pub Option<Arc<SplatData>>);

impl PartialEq for SplatHandle {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl std::fmt::Debug for SplatHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(d) => d.fmt(f),
            None => write!(f, "SplatData(not loaded)"),
        }
    }
}

/// The `gaussianSplat` shape: a reference to its PLY file plus display attributes.
#[derive(Clone, Debug, PartialEq)]
pub struct SplatShape {
    pub file: String,
    pub attrs: Params,
    pub data: SplatHandle,
}

impl SplatShape {
    /// Load `file` (through the cache) with default attributes. A file that can't be read
    /// still makes a shape (with no data), so a scene whose splat file moved still opens.
    pub fn new(file: &str) -> (SplatShape, Option<String>) {
        if let Some(d) = REUSE.with(|r| r.borrow().get(file).cloned()) {
            return (SplatShape { file: file.into(), attrs: default_attrs(), data: SplatHandle(Some(d)) }, None);
        }
        let (data, err) = match load_cached(Path::new(file)) {
            Ok(d) => (SplatHandle(Some(d)), None),
            Err(e) => (SplatHandle(None), Some(e)),
        };
        (SplatShape { file: file.into(), attrs: default_attrs(), data }, err)
    }
    pub fn bbox(&self) -> Aabb {
        match &self.data.0 {
            Some(d) if !d.is_empty() => d.bbox,
            _ => Aabb { min: DVec3::splat(-0.5), max: DVec3::splat(0.5) },
        }
    }
}

/// Display attributes of a splat shape (Attribute Editor / Channel Box).
pub fn default_attrs() -> Params {
    match json!({
        "splatScale": 1.0,
        "opacityScale": 1.0,
        "shDegree": 3,
    }) {
        Value::Object(m) => m,
        _ => unreachable!(),
    }
}

// ------------------------------------------------------------------ cache

thread_local! {
    static REUSE: std::cell::RefCell<HashMap<String, Arc<SplatData>>> = std::cell::RefCell::new(HashMap::new());
}

/// Run `f` (a scene rebuild such as undo/redo) with these loaded splat arrays offered by file
/// name: splat shapes created meanwhile take them instead of reading their files again.
pub fn reusing<R>(loaded: Vec<(String, Arc<SplatData>)>, f: impl FnOnce() -> R) -> R {
    let prev = REUSE.with(|r| std::mem::replace(&mut *r.borrow_mut(), loaded.into_iter().collect()));
    let out = f();
    REUSE.with(|r| *r.borrow_mut() = prev);
    out
}

type CacheKey = (PathBuf, Option<std::time::SystemTime>);

fn cache() -> &'static Mutex<HashMap<CacheKey, Weak<SplatData>>> {
    static C: std::sync::OnceLock<Mutex<HashMap<CacheKey, Weak<SplatData>>>> = std::sync::OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Read a splat PLY, reusing the data of a live shape that already loaded the same file
/// (same path and modification time).
pub fn load_cached(path: &Path) -> Result<Arc<SplatData>, String> {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mtime = std::fs::metadata(&canon).and_then(|m| m.modified()).ok();
    let key = (canon.clone(), mtime);
    if let Some(d) = cache().lock().unwrap().get(&key).and_then(Weak::upgrade) {
        return Ok(d);
    }
    let bytes = std::fs::read(&canon).map_err(|e| format!("{}: {e}", path.display()))?;
    let d = Arc::new(parse_ply(&bytes).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut c = cache().lock().unwrap();
    c.retain(|_, w| w.strong_count() > 0);
    c.insert(key, Arc::downgrade(&d));
    Ok(d)
}

// ------------------------------------------------------------------ PLY

#[derive(Clone, Copy, PartialEq, Debug)]
enum Fmt {
    Ascii,
    BinLe,
    BinBe,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ty {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Ty {
    fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "char" | "int8" => Ty::I8,
            "uchar" | "uint8" => Ty::U8,
            "short" | "int16" => Ty::I16,
            "ushort" | "uint16" => Ty::U16,
            "int" | "int32" => Ty::I32,
            "uint" | "uint32" => Ty::U32,
            "float" | "float32" => Ty::F32,
            "double" | "float64" => Ty::F64,
            _ => return None,
        })
    }
    fn size(self) -> usize {
        match self {
            Ty::I8 | Ty::U8 => 1,
            Ty::I16 | Ty::U16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::F64 => 8,
        }
    }
    fn read(self, b: &[u8], be: bool) -> f32 {
        macro_rules! rd {
            ($t:ty, $n:expr) => {{
                let a: [u8; $n] = b[..$n].try_into().unwrap();
                (if be { <$t>::from_be_bytes(a) } else { <$t>::from_le_bytes(a) }) as f32
            }};
        }
        match self {
            Ty::I8 => b[0] as i8 as f32,
            Ty::U8 => b[0] as f32,
            Ty::I16 => rd!(i16, 2),
            Ty::U16 => rd!(u16, 2),
            Ty::I32 => rd!(i32, 4),
            Ty::U32 => rd!(u32, 4),
            Ty::F32 => rd!(f32, 4),
            Ty::F64 => rd!(f64, 8),
        }
    }
}

struct Element {
    name: String,
    count: usize,
    /// (name, type); list properties are kept with `list: Some(count type)`
    props: Vec<(String, Ty, Option<Ty>)>,
}

/// True when the header of `bytes` looks like a Gaussian splat PLY (and not, say, a mesh).
pub fn is_splat_ply(bytes: &[u8]) -> bool {
    parse_header(bytes).ok().is_some_and(|(_, els, _)| els.first().is_some_and(|v| v.name == "vertex" && has_splat_props(v)))
}

fn has_splat_props(v: &Element) -> bool {
    let has = |n: &str| v.props.iter().any(|p| p.0 == n && p.2.is_none());
    ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].iter().all(|n| has(n))
}

fn parse_header(bytes: &[u8]) -> Result<(Fmt, Vec<Element>, usize), String> {
    const END: &[u8] = b"end_header";
    if !bytes.starts_with(b"ply") {
        return Err("not a PLY file".into());
    }
    let end = bytes.windows(END.len()).position(|w| w == END).ok_or("PLY header has no end_header")?;
    // the body starts after the newline that ends the end_header line
    let nl = bytes[end..].iter().position(|&c| c == b'\n').ok_or("PLY header is cut off")?;
    let body = end + nl + 1;
    let text = std::str::from_utf8(&bytes[..end]).map_err(|_| "PLY header is not text")?;
    let mut fmt = None;
    let mut els: Vec<Element> = vec![];
    for line in text.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", f, ..] => {
                fmt = Some(match *f {
                    "ascii" => Fmt::Ascii,
                    "binary_little_endian" => Fmt::BinLe,
                    "binary_big_endian" => Fmt::BinBe,
                    other => return Err(format!("unknown PLY format {other}")),
                })
            }
            ["element", name, count] => els.push(Element { name: name.to_string(), count: count.parse().map_err(|_| format!("bad element count {count}"))?, props: vec![] }),
            ["property", "list", ct, it, name] => {
                let el = els.last_mut().ok_or("property before any element")?;
                let ct = Ty::parse(ct).ok_or(format!("unknown PLY type {ct}"))?;
                let it = Ty::parse(it).ok_or(format!("unknown PLY type {it}"))?;
                el.props.push((name.to_string(), it, Some(ct)));
            }
            ["property", ty, name] => {
                let el = els.last_mut().ok_or("property before any element")?;
                let t = Ty::parse(ty).ok_or(format!("unknown PLY type {ty}"))?;
                el.props.push((name.to_string(), t, None));
            }
            _ => {}
        }
    }
    Ok((fmt.ok_or("PLY header has no format line")?, els, body))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Parse a Gaussian splat PLY (ascii or binary) into activated splat arrays.
pub fn parse_ply(bytes: &[u8]) -> Result<SplatData, String> {
    let (fmt, els, body) = parse_header(bytes)?;
    let v = els.first().filter(|e| e.name == "vertex").ok_or("PLY has no vertex element first")?;
    if !has_splat_props(v) {
        return Err("not a Gaussian splat PLY (it needs f_dc, opacity, scale and rot properties)".into());
    }
    if v.props.iter().any(|p| p.2.is_some()) {
        return Err("list properties on splat vertices are not supported".into());
    }
    let n = v.count;
    let idx = |name: &str| v.props.iter().position(|p| p.0 == name);
    let col = |name: &str| idx(name).unwrap();
    let mut rest: Vec<(usize, usize)> = v.props.iter().enumerate().filter_map(|(i, p)| p.0.strip_prefix("f_rest_").and_then(|k| k.parse().ok()).map(|k: usize| (k, i))).collect();
    rest.sort();
    if rest.iter().enumerate().any(|(j, &(k, _))| j != k) {
        return Err("f_rest_ properties are not numbered 0..N".into());
    }
    // f_rest holds 3 channels of (deg+1)^2-1 coefficients each
    let sh_degree = match rest.len() {
        0 => 0,
        9 => 1,
        24 => 2,
        45 => 3,
        m => return Err(format!("{m} f_rest_ properties don't match an SH degree (0, 9, 24 or 45)")),
    };
    let coeffs = coeffs_for_degree(sh_degree);
    let rest_cols: Vec<usize> = rest.iter().map(|r| r.1).collect();

    // read every vertex row into one f32 row buffer
    let np = v.props.len();
    let mut row = vec![0f32; np];
    // the vertex count comes from the file: check it against the bytes that are really there
    // before reserving anything (every value takes at least 2 bytes in ascii, "0 ")
    let rest_len = bytes.len() - body.min(bytes.len());
    let min_row = match fmt {
        Fmt::Ascii => 2 * np,
        _ => v.props.iter().map(|p| p.1.size()).sum(),
    };
    if n.checked_mul(min_row).is_none_or(|need| need > rest_len) {
        return Err(format!("PLY is cut off: it declares {n} splats but holds {rest_len} bytes of data"));
    }
    let mut rows: Vec<f32> = Vec::with_capacity(n * np);
    match fmt {
        Fmt::Ascii => {
            let text = std::str::from_utf8(&bytes[body..]).map_err(|_| "PLY body is not text")?;
            let mut it = text.split_ascii_whitespace();
            for i in 0..n {
                for r in row.iter_mut() {
                    *r = it.next().ok_or(format!("PLY ends at vertex {i} of {n}"))?.parse().map_err(|_| format!("bad number at vertex {i}"))?;
                }
                rows.extend_from_slice(&row);
            }
        }
        Fmt::BinLe | Fmt::BinBe => {
            let be = fmt == Fmt::BinBe;
            let stride: usize = v.props.iter().map(|p| p.1.size()).sum();
            let need = n.checked_mul(stride).ok_or("PLY vertex count is too large")?;
            let data = bytes.get(body..body + need).ok_or(format!("PLY is cut off: {n} splats need {need} bytes"))?;
            let offs: Vec<usize> = v.props.iter().scan(0, |o, p| {
                let at = *o;
                *o += p.1.size();
                Some(at)
            }).collect();
            for rec in data.chunks_exact(stride) {
                for (k, p) in v.props.iter().enumerate() {
                    rows.push(p.1.read(&rec[offs[k]..], be));
                }
            }
        }
    }

    let (cx, cy, cz) = (col("x"), col("y"), col("z"));
    let cdc = [col("f_dc_0"), col("f_dc_1"), col("f_dc_2")];
    let cop = col("opacity");
    let csc = [col("scale_0"), col("scale_1"), col("scale_2")];
    let crot = [col("rot_0"), col("rot_1"), col("rot_2"), col("rot_3")];
    let mut d = SplatData { sh_degree, ..Default::default() };
    d.pos.reserve(n);
    d.rot.reserve(n);
    d.scale.reserve(n);
    d.opacity.reserve(n);
    d.dc.reserve(n);
    d.sh_rest.reserve(n * coeffs * 3);
    let mut bb = Aabb::EMPTY;
    for r in rows.chunks_exact(np) {
        let p = [r[cx], r[cy], r[cz]];
        let s = [r[csc[0]].exp(), r[csc[1]].exp(), r[csc[2]].exp()];
        let mut q = [r[crot[0]], r[crot[1]], r[crot[2]], r[crot[3]]];
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        q = if len > 0.0 && len.is_finite() { q.map(|c| c / len) } else { [1.0, 0.0, 0.0, 0.0] };
        if p.iter().chain(s.iter()).any(|c| !c.is_finite()) {
            continue; // a splat with a NaN or infinite position/scale can't be drawn or bounded
        }
        let ext = 3.0 * s[0].max(s[1]).max(s[2]) as f64;
        let c = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        bb.add(c - DVec3::splat(ext));
        bb.add(c + DVec3::splat(ext));
        d.pos.push(p);
        d.scale.push(s);
        d.rot.push(q);
        d.opacity.push(sigmoid(r[cop]));
        d.dc.push([r[cdc[0]], r[cdc[1]], r[cdc[2]]]);
        // the file stores f_rest channel-major (all R, then all G, then all B); re-interleave
        for k in 0..coeffs {
            for c in 0..3 {
                d.sh_rest.push(r[rest_cols[c * coeffs + k]]);
            }
        }
    }
    d.bbox = bb;
    Ok(d)
}

#[cfg(test)]
mod sort_tests {
    use super::sort_back_to_front;

    #[test]
    fn splats_sort_farthest_first_and_ties_keep_file_order() {
        // camera at the origin looking down -z: view depth is z itself
        let row = [0.0, 0.0, 1.0, 0.0];
        let pos = [[0.0, 0.0, -1.0], [5.0, 0.0, -10.0], [0.0, 0.0, -3.0], [0.0, 9.0, -10.0], [0.0, 0.0, 2.0]];
        assert_eq!(sort_back_to_front(&pos, row), vec![1, 3, 2, 0, 4]);
        // turned around (z row negated) the order reverses, ties still in file order
        assert_eq!(sort_back_to_front(&pos, [0.0, 0.0, -1.0, 0.0]), vec![4, 0, 2, 1, 3]);
        // the translation part shifts every depth equally
        assert_eq!(sort_back_to_front(&pos, [0.0, 0.0, 1.0, -100.0]), vec![1, 3, 2, 0, 4]);
    }

    #[test]
    fn splat_sort_handles_degenerate_input() {
        assert!(sort_back_to_front(&[], [0.0, 0.0, 1.0, 0.0]).is_empty());
        assert_eq!(sort_back_to_front(&[[1.0, 2.0, 3.0]], [0.0, 0.0, 1.0, 0.0]), vec![0]);
        // all at one depth: file order
        assert_eq!(sort_back_to_front(&[[0.0; 3]; 4], [0.0, 0.0, 1.0, 0.0]), vec![0, 1, 2, 3]);
        // a non-finite depth must not poison the range of the others
        let pos = [[0.0, 0.0, -1.0], [0.0, 0.0, f32::INFINITY], [0.0, 0.0, -2.0]];
        let o = sort_back_to_front(&pos, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(o.len(), 3);
        let a = o.iter().position(|&i| i == 2).unwrap();
        let b = o.iter().position(|&i| i == 0).unwrap();
        assert!(a < b, "{o:?}");
    }

    #[test]
    fn close_splats_far_from_the_origin_still_sort() {
        // a scene 1000 units out with splats 1 mm apart in depth: 16-bit buckets over the
        // node's own depth range, not over a fixed world range
        let pos: Vec<[f32; 3]> = (0..100).map(|i| [0.0, 0.0, -1000.0 - i as f32 * 0.001]).collect();
        let o = sort_back_to_front(&pos, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(o, (0..100).rev().collect::<Vec<u32>>());
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A binary little-endian splat PLY with `n` splats and `rest` f_rest properties. Splat i
    /// sits at (i, 2i, -i), has log scale ln(0.1 * (i + 1)), logit opacity i - 1 and the
    /// rotation (2, 0, 0, 0) (normalized to identity); f_rest_j = 100 * i + j.
    pub(crate) fn test_ply(n: usize, rest: usize, extra_normals: bool) -> Vec<u8> {
        let mut props: Vec<String> = ["x", "y", "z"].iter().map(|s| s.to_string()).collect();
        if extra_normals {
            props.extend(["nx", "ny", "nz"].iter().map(|s| s.to_string()));
        }
        props.extend(["f_dc_0", "f_dc_1", "f_dc_2"].iter().map(|s| s.to_string()));
        props.extend((0..rest).map(|j| format!("f_rest_{j}")));
        props.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].iter().map(|s| s.to_string()));
        let mut out = format!("ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex {n}\n").into_bytes();
        for p in &props {
            out.extend(format!("property float {p}\n").bytes());
        }
        out.extend(b"end_header\n");
        for i in 0..n {
            let f = i as f32;
            for p in &props {
                let v = match p.as_str() {
                    "x" => f,
                    "y" => 2.0 * f,
                    "z" => -f,
                    "f_dc_0" => 1.0,
                    "f_dc_1" => 0.0,
                    "f_dc_2" => -1.0,
                    "opacity" => f - 1.0,
                    "scale_0" | "scale_1" | "scale_2" => (0.1 * (f + 1.0)).ln(),
                    "rot_0" => 2.0,
                    p if p.starts_with("f_rest_") => 100.0 * f + p[7..].parse::<f32>().unwrap(),
                    _ => 0.0,
                };
                out.extend(v.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn reads_and_activates_a_binary_splat_ply() {
        let d = parse_ply(&test_ply(3, 45, true)).unwrap();
        assert_eq!(d.len(), 3);
        assert_eq!(d.sh_degree, 3);
        assert_eq!(d.coeffs_per_channel(), 15);
        assert_eq!(d.pos[2], [2.0, 4.0, -2.0]);
        assert_eq!(d.rot[1], [1.0, 0.0, 0.0, 0.0]);
        assert!((d.scale[1][0] - 0.2).abs() < 1e-6);
        assert!((d.opacity[1] - 0.5).abs() < 1e-6);
        assert!((d.opacity[2] - sigmoid(1.0)).abs() < 1e-6);
        let c = d.base_color(0);
        assert!((c[0] - (0.5 + SH_C0)).abs() < 1e-6 && (c[1] - 0.5).abs() < 1e-6 && (c[2] - (0.5 - SH_C0)).abs() < 1e-6);
        // f_rest is channel-major in the file (R: 0..15, G: 15..30, B: 30..45), interleaved here
        let at = |i: usize, k: usize, c: usize| d.sh_rest[(i * 15 + k) * 3 + c];
        assert_eq!((at(0, 0, 0), at(0, 0, 1), at(0, 0, 2)), (0.0, 15.0, 30.0));
        assert_eq!((at(2, 14, 0), at(2, 14, 1), at(2, 14, 2)), (214.0, 229.0, 244.0));
        // bbox covers the 3-sigma extent of every splat
        assert!((d.bbox.min.x - (0.0 - 0.3)).abs() < 1e-5);
        assert!((d.bbox.max.y - (4.0 + 0.9)).abs() < 1e-5);
    }

    #[test]
    fn sh_degree_comes_from_the_f_rest_count() {
        for (rest, deg) in [(0, 0), (9, 1), (24, 2), (45, 3)] {
            assert_eq!(parse_ply(&test_ply(2, rest, false)).unwrap().sh_degree, deg, "{rest} f_rest");
        }
        assert!(parse_ply(&test_ply(2, 10, false)).unwrap_err().contains("SH degree"));
    }

    #[test]
    fn reads_ascii_and_rejects_non_splat_or_short_files() {
        let ascii = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n1 2 3 0 0 0 0 0 0 0 0 0 0 1 0\n";
        let d = parse_ply(ascii).unwrap();
        assert_eq!(d.pos[0], [1.0, 2.0, 3.0]);
        // a 180-degree turn about z, normalized
        assert_eq!(d.rot[0], [0.0, 0.0, 0.0, 1.0]);
        assert!(is_splat_ply(ascii));
        let mesh = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        assert!(!is_splat_ply(mesh));
        assert!(parse_ply(mesh).unwrap_err().contains("not a Gaussian splat"));
        let full = test_ply(4, 0, false);
        assert!(parse_ply(&full[..full.len() - 10]).unwrap_err().contains("cut off"));
        // a huge declared count is refused before anything is reserved for it
        let huge = String::from_utf8_lossy(&full).replacen("element vertex 4", "element vertex 4000000000000", 1);
        let mut hb = huge.as_bytes().to_vec();
        hb.truncate(full.len() + 8);
        assert!(parse_ply(&hb).unwrap_err().contains("cut off"));
        let ascii_huge = String::from_utf8_lossy(ascii).replacen("element vertex 1", "element vertex 99999999999", 1);
        assert!(parse_ply(ascii_huge.as_bytes()).unwrap_err().contains("cut off"));
        assert!(parse_ply(b"solid stl").is_err());
    }

    #[test]
    fn non_finite_splats_are_dropped() {
        let mut b = test_ply(2, 0, false);
        // overwrite x of the first splat (right after the header) with NaN
        let at = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        b[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let d = parse_ply(&b).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d.pos[0], [1.0, 2.0, -1.0]);
    }

    fn temp_ply(tag: &str, n: usize, rest: usize) -> (PathBuf, String) {
        let dir = std::env::temp_dir().join(format!("inca-splat-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("cloud.ply");
        std::fs::write(&p, test_ply(n, rest, false)).unwrap();
        let f = p.to_string_lossy().replace('\\', "/");
        (dir, f)
    }

    fn mel(s: &mut crate::scene::Scene, src: &str) -> Result<crate::mel::Val, String> {
        crate::mel::Interp::new().run(s, &mut crate::commands::NoHost, src)
    }

    #[test]
    fn mel_creates_a_splat_node_that_saves_only_its_file() {
        use crate::scene::{NodeRef, Scene, Shape};
        let (dir, f) = temp_ply("mel", 500, 45);
        let mut s = Scene::new();
        let name = mel(&mut s, &format!("gaussianSplat -file \"{f}\" -n garden;")).unwrap();
        assert_eq!(format!("{name:?}").contains("garden"), true, "{name:?}");
        let id = s.find("garden").unwrap();
        let n = s.node(&id).unwrap();
        assert_eq!(n.kind, "gaussianSplat");
        assert!(matches!(&n.shape, Shape::Splat(sp) if sp.data.0.as_ref().unwrap().len() == 500));
        assert_eq!(s.sel, vec![id.clone()]);
        // bbox from the data (3-sigma extents), not the unit box of other shapes
        let b = s.local_bbox(&id);
        assert!(b.max.y > 997.0 && b.min.z < -498.0, "{b:?}");
        assert_eq!(s.get_attr(&NodeRef::Dag(id.clone()), "splatCount"), Some(json!(500)));
        assert!(s.shape_channels(&id).contains(&"splatScale".to_string()));
        // the scene (and every undo snapshot) holds the path and attributes, not the splats
        let saved = s.serialize_node(&id);
        assert_eq!(saved["splat"]["file"], json!(f));
        assert_eq!(saved["splat"]["splatScale"], json!(1.0));
        assert!(serde_json::to_string(&saved).unwrap().len() < 4096);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn splat_nodes_survive_save_load_undo_and_attr_edits() {
        use crate::scene::{NodeRef, Scene, Shape};
        let (dir, f) = temp_ply("roundtrip", 20, 0);
        let mut s = Scene::new();
        mel(&mut s, &format!("gaussianSplat -file \"{f}\" -n cloud;")).unwrap();
        let id = s.find("cloud").unwrap();
        s.checkpoint("edit");
        assert!(s.set_attr(&NodeRef::Dag(id.clone()), "splatScale", json!(0.5)));
        assert!(!s.set_attr(&NodeRef::Dag(id.clone()), "noSuchAttr", json!(1)));
        assert!(!s.set_attr(&NodeRef::Dag(id.clone()), "file", json!("C:/missing/nothing.ply")));
        let before = match &s.node(&id).unwrap().shape {
            Shape::Splat(sp) => sp.data.0.as_ref().map(|d| Arc::as_ptr(d) as usize),
            _ => unreachable!(),
        };
        // undo and redo keep the loaded arrays and don't read the file: they work with it gone
        let bytes = std::fs::read(&f).unwrap();
        std::fs::remove_file(&f).unwrap();
        s.undo();
        let sp = match &s.node(&id).unwrap().shape {
            Shape::Splat(sp) => sp.clone(),
            _ => panic!("undo lost the splat shape"),
        };
        assert_eq!(sp.attrs["splatScale"], json!(1.0));
        assert_eq!(sp.data.0.as_ref().map(|d| Arc::as_ptr(d) as usize), before);
        s.redo();
        assert!(matches!(&s.node(&id).unwrap().shape, Shape::Splat(sp) if sp.attrs["splatScale"] == json!(0.5) && sp.data.0.is_some()));
        s.undo();
        std::fs::write(&f, bytes).unwrap();
        // save and load the whole scene
        let path = dir.join("scene.inca");
        crate::io::save_scene(&mut s, &path).unwrap();
        let mut t = Scene::new();
        crate::io::open_scene(&mut t, &path).unwrap();
        let id2 = t.find("cloud").unwrap();
        assert!(matches!(&t.node(&id2).unwrap().shape, Shape::Splat(sp) if sp.file == f && sp.data.0.as_ref().unwrap().len() == 20));
        // a scene whose splat file is gone still opens, with a warning and an empty shape
        std::fs::remove_file(&f).unwrap();
        let mut u = Scene::new();
        crate::io::open_scene(&mut u, &path).unwrap();
        let id3 = u.find("cloud").unwrap();
        assert!(matches!(&u.node(&id3).unwrap().shape, Shape::Splat(sp) if sp.data.0.is_none()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn freeze_keeps_a_splat_transform_and_names_follow_the_file() {
        let dir = std::env::temp_dir().join(format!("inca-splat-freeze-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("point_cloud_30000.ply");
        std::fs::write(&p, test_ply(2, 0, false)).unwrap();
        let f = p.to_string_lossy().replace('\\', "/");
        let mut s = crate::scene::Scene::new();
        let a = s.create_splat(&f, None).unwrap();
        let b = s.create_splat(&f, None).unwrap();
        assert_eq!(s.node(&a).unwrap().name, "point_cloud_30000");
        assert_ne!(s.node(&b).unwrap().name, "point_cloud_30000");
        mel(&mut s, "select point_cloud_30000; move 10 0 0; scale 2 2 2; makeIdentity -apply true -t 1 -r 1 -s 1;").unwrap();
        let n = s.node(&a).unwrap();
        assert_eq!(n.xf.t, [10.0, 0.0, 0.0]);
        assert_eq!(n.xf.s, [2.0, 2.0, 2.0]);
        assert!(s.msgs.iter().any(|(_, m)| m.contains("Freeze Transformations skipped point_cloud_30000")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ply_import_makes_a_splat_node_and_refuses_mesh_plys() {
        let (dir, f) = temp_ply("import", 3, 9);
        let mut s = crate::scene::Scene::new();
        let ids = crate::io::import(&mut s, Path::new(&f)).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(s.node(&ids[0]).unwrap().kind, "gaussianSplat");
        assert_eq!(s.node(&ids[0]).unwrap().name, "cloud");
        let mesh = dir.join("mesh.ply");
        std::fs::write(&mesh, b"ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
end_header
0 0 0
").unwrap();
        let e = crate::io::import(&mut s, &mesh).unwrap_err();
        assert!(e.contains("not a Gaussian splat"), "{e}");
        assert!(mel(&mut s, "createNode gaussianSplat;").unwrap_err().contains("-file"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_cache_shares_data_between_loads() {
        let dir = std::env::temp_dir().join(format!("inca-splat-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.ply");
        std::fs::write(&p, test_ply(2, 0, false)).unwrap();
        let a = load_cached(&p).unwrap();
        let b = load_cached(&p).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(SplatHandle(Some(a.clone())), SplatHandle(Some(b)));
        drop(a);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
