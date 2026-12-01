//! Pure orderbook (`market_data`) single-pass AVX2 streaming extraction (Level 1 optimized):
//! - Uses `with_market_csv_bytes` (zero-copy TLS raw buffer + `POSIX_FADV_DONTNEED`)
//! - AVX2 line & comma scanning (`find_byte` / `skip_n_commas`), zero-division `FastDayTimeClock`,
//!   single-pass `parse_f64_onepass`, column pruning (skips unused cols 1,3,5..14,16..18)
//! - 1-slot streaming dedup (`pending` snapshot) eliminates `Vec<MarketRecord>` + `snaps` + `dedup`
//!   allocations (~28 GB memory churn eliminated per full market day!) with exact out-of-order fallback
//! - Reuses thread-local `ObScratch` via `rayon::map_init` (zero per-stock heap allocs).

use super::signals::normalize_l1_arr;
use crate::fast_csv_reader::with_market_csv_bytes;
use std::time::Instant;

pub const N_SEGS: usize = 13;
pub const N_DRIFTS: usize = 4;
pub const N_NAT_METRICS: usize = 30;
pub const N_MICRO_STREAMS: usize = 7;
pub const N_MACRO_STREAMS: usize = 8;
pub const N_SUB_MACRO_SEGS: usize = 8;

pub const SEG_NAMES: [&str; N_SEGS] = [
    "full", "am", "pm", "o15", "o30", "amm", "aml", "pmo", "pmm", "c42", "c15", "core", "edge",
];

pub const DRIFT_NAMES: [&str; N_DRIFTS] = ["dpm", "dc42", "dcor", "dc15"];
/// Drift pairs (a - b) indexed into SEG_NAMES:
/// pm - am, close42 - open30, mid_core - edge_oc, close15 - open15
pub const DRIFT_PAIRS: [(usize, usize); N_DRIFTS] = [(2, 1), (9, 4), (11, 12), (10, 3)];

pub const MICRO_STREAM_NAMES: [&str; N_MICRO_STREAMS] = [
    "midall", "midup", "middn", "bid1", "ask1", "spw", "spn",
];

pub const MACRO_STREAM_NAMES: [&str; N_MACRO_STREAMS] = [
    "spenv", "ofi1", "ofi3", "ofi5", "ofi10", "br5", "brtot", "bslope",
];

/// 8 sub-segments for 32-beat macro breathing curves
pub const SUB_MACRO_SEG_NAMES: [&str; N_SUB_MACRO_SEGS] = [
    "am", "pm", "o30", "c42", "core", "edge", "o15", "c15",
];

/// Drift pairs over SUB_MACRO_SEG_NAMES: dpm (pm-am), dc42 (c42-o30), dcor (core-edge), dc15 (c15-o15)
pub const SUB_MACRO_DRIFT_PAIRS: [(usize, usize); 4] = [(1, 0), (3, 2), (4, 5), (7, 6)];

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

const MORNING_START_US: i64 = 34_200_000_000; // 09:30:00
const DAY_US: i64 = 86_400_000_000;
const MIN_US: i64 = 60_000_000;
const SPAN_US: i64 = 237 * MIN_US;

const MIN_MACRO_SNAPS_FULL: usize = 64;
const MIN_MACRO_SNAPS_SUB: usize = 16;

const POW10: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

pub const NAT_METRIC_NAMES: [&str; N_NAT_METRICS] = [
    "mid_rate",
    "midup_rate",
    "middn_rate",
    "mid_dir_imb",
    "bid1_rate",
    "ask1_rate",
    "ba1_chg_imb",
    "sp_mean",
    "sp_std",
    "sp_cv",
    "sp_p90_p10",
    "spw_rate",
    "spn_rate",
    "sp_asym_rate",
    "sp_abs_mean",
    "ofi1_mean",
    "ofi1_abs_mean",
    "ofi3_mean",
    "ofi5_mean",
    "ofi10_mean",
    "imb_l1_mean",
    "imb_l5_mean",
    "imb_l10_mean",
    "imb_tot_mean",
    "imb_l1_std",
    "br5_rel_mean",
    "brtot_rel_mean",
    "bslope_steep",
    "bslope_imb_mean",
    "bslope_pulse_mean",
];

// ============================================================================
// AVX2 Fast CSV Primitives (100% Exact Match with fast_csv_reader::read_market_fast)
// ============================================================================

#[inline(always)]
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let mut i = 0usize;
        let vneedle = _mm256_set1_epi8(needle as i8);
        while i + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, vneedle)) as u32;
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 32;
        }
        while i < len {
            if *ptr.add(i) == needle {
                return Some(i);
            }
            i += 1;
        }
        None
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        haystack.iter().position(|&b| b == needle)
    }
}

#[inline(always)]
fn skip_n_commas(slice: &[u8], mut n: u32) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let len = slice.len();
        let ptr = slice.as_ptr();
        let mut i = 0usize;
        let vcomma = _mm256_set1_epi8(b',' as i8);
        while i + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let mut mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, vcomma)) as u32;
            let c = mask.count_ones();
            if c < n {
                n -= c;
                i += 32;
            } else {
                while n > 1 {
                    mask &= mask - 1;
                    n -= 1;
                }
                return Some(i + mask.trailing_zeros() as usize + 1);
            }
        }
        while i < len {
            if *ptr.add(i) == b',' {
                n -= 1;
                if n == 0 {
                    return Some(i + 1);
                }
            }
            i += 1;
        }
        None
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (i, &b) in slice.iter().enumerate() {
            if b == b',' {
                n -= 1;
                if n == 0 {
                    return Some(i + 1);
                }
            }
        }
        None
    }
}

#[inline(always)]
fn next_field<'a>(line: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let p = *pos;
    let len = line.len();
    if p > len {
        return None;
    }
    let rest = &line[p..];
    if let Some(rel) = find_byte(rest, b',') {
        *pos = p + rel + 1;
        Some(&rest[..rel])
    } else {
        *pos = len + 1;
        Some(rest)
    }
}

#[inline]
fn normalize_symbol_digits(bytes: &[u8]) -> Option<&[u8]> {
    let mut s = bytes;
    while let [b' ', rest @ ..] = s {
        s = rest;
    }
    while let [rest @ .., b' '] = s {
        s = rest;
    }
    if let Some(dot) = s.iter().position(|&b| b == b'.') {
        if !s[dot + 1..].iter().all(|&b| b == b'0') {
            return None;
        }
        s = &s[..dot];
    }
    if s.is_empty() || !s.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let first_nonzero = s.iter().position(|&b| b != b'0').unwrap_or(s.len() - 1);
    Some(&s[first_nonzero..])
}

#[inline(always)]
fn symbol_field_matches(field: &[u8], code_bytes: &[u8], code_norm: Option<&[u8]>) -> bool {
    if field == code_bytes {
        return true;
    }
    match (normalize_symbol_digits(field), code_norm) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

#[inline(always)]
fn parse_i64_fast(bytes: &[u8]) -> i64 {
    let len = bytes.len();
    let mut i = 0usize;
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    let mut neg = false;
    if i < len && (bytes[i] == b'-' || bytes[i] == b'+') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let mut val: i64 = 0;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        val = val * 10 + d as i64;
        i += 1;
    }
    if neg {
        -val
    } else {
        val
    }
}

#[cold]
fn parse_f64_fallback(bytes: &[u8]) -> f64 {
    let mut has_dot = false;
    let mut has_exp = false;
    let mut all_digits = true;
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'.' {
            has_dot = true;
            continue;
        }
        if c == b'e' || c == b'E' {
            has_exp = true;
            continue;
        }
        if c == b'-' || c == b'+' {
            if i != 0 && bytes[i - 1] != b'e' && bytes[i - 1] != b'E' {
                all_digits = false;
                break;
            }
            continue;
        }
        if c < b'0' || c > b'9' {
            all_digits = false;
            break;
        }
    }
    if all_digits && !has_exp {
        if !has_dot {
            return parse_i64_fast(bytes) as f64;
        }
        let mut i = 0;
        let mut neg = false;
        if i < bytes.len() && bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if i < bytes.len() && bytes[i] == b'+' {
            i += 1;
        }
        let mut int_part = 0.0f64;
        while i < bytes.len() && bytes[i] >= b'0' && bytes[i] <= b'9' {
            int_part = int_part * 10.0 + (bytes[i] - b'0') as f64;
            i += 1;
        }
        let mut frac = 0.0f64;
        let mut scale = 1.0f64;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i] >= b'0' && bytes[i] <= b'9' {
                frac = frac * 10.0 + (bytes[i] - b'0') as f64;
                scale *= 10.0;
                i += 1;
            }
        }
        let mut r = int_part + frac / scale;
        if neg {
            r = -r;
        }
        return r;
    }
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

/// Fused single-pass CSV field parser: reads bytes up to next `,` or EOL ONCE and parses `f64`.
/// Returns `None` iff `*lp > line.len()` (exact match with `next_field`).
#[inline(always)]
fn parse_f64_until_comma_opt(line: &[u8], lp: &mut usize) -> Option<f64> {
    let start = *lp;
    let len = line.len();
    if start > len {
        return None;
    }
    if start == len {
        *lp = len + 1;
        return Some(0.0);
    }
    let ptr = line.as_ptr();
    let mut i = start;
    let b0 = unsafe { *ptr.add(i) };
    if b0 == b',' {
        *lp = i + 1;
        return Some(0.0);
    }
    let neg = if b0 == b'-' {
        i += 1;
        true
    } else if b0 == b'+' {
        i += 1;
        false
    } else {
        false
    };
    let int_start = i;
    let mut int_val: u64 = 0;
    while i < len {
        let b = unsafe { *ptr.add(i) };
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            int_val = int_val * 10 + d as u64;
            i += 1;
        } else {
            break;
        }
    }
    let int_digits = i - int_start;
    if i == len {
        *lp = len + 1;
        if int_digits > 0 && int_digits <= 15 {
            return Some(if neg {
                (-(int_val as i64)) as f64
            } else {
                int_val as f64
            });
        }
        return Some(parse_f64_fallback(&line[start..len]));
    }
    let cur_b = unsafe { *ptr.add(i) };
    if cur_b == b',' {
        *lp = i + 1;
        if int_digits > 0 && int_digits <= 15 {
            return Some(if neg {
                (-(int_val as i64)) as f64
            } else {
                int_val as f64
            });
        }
        return Some(parse_f64_fallback(&line[start..i]));
    }
    if cur_b == b'.' && int_digits <= 15 {
        i += 1;
        let frac_start = i;
        let mut frac_val: u64 = 0;
        while i < len {
            let b = unsafe { *ptr.add(i) };
            let d = b.wrapping_sub(b'0');
            if d <= 9 {
                frac_val = frac_val * 10 + d as u64;
                i += 1;
            } else {
                break;
            }
        }
        let frac_digits = i - frac_start;
        if (i == len || unsafe { *ptr.add(i) } == b',') && frac_digits <= 15 && (int_digits + frac_digits) > 0 {
            *lp = if i < len { i + 1 } else { len + 1 };
            let mut r = int_val as f64 + (frac_val as f64) / POW10[frac_digits];
            if neg {
                r = -r;
            }
            return Some(r);
        }
    }
    // Cold fallback: advance to next comma or end-of-line
    while i < len && unsafe { *ptr.add(i) } != b',' {
        i += 1;
    }
    *lp = if i < len { i + 1 } else { len + 1 };
    Some(parse_f64_fallback(&line[start..i]))
}

#[inline(always)]
fn parse_f64_until_comma(line: &[u8], lp: &mut usize) -> f64 {
    parse_f64_until_comma_opt(line, lp).unwrap_or(0.0)
}

/// Zero-division intraday clock classifier (exact microsecond match with `read_market_fast`).
struct FastDayTimeClock {
    inited: bool,
    day_lo: i64,
    day_hi: i64,
    morn_lo: i64,
    morn_hi: i64,
    aft_lo: i64,
    aft_hi: i64,
}

impl FastDayTimeClock {
    #[inline]
    fn new() -> Self {
        Self {
            inited: false,
            day_lo: 0,
            day_hi: 0,
            morn_lo: 0,
            morn_hi: 0,
            aft_lo: 0,
            aft_hi: 0,
        }
    }

    /// Returns `Some((final_us, rel_us, is_pm))` or `None` if outside continuous auction.
    #[inline(always)]
    fn classify(&mut self, exchtime_us: i64) -> Option<(i64, i64, bool)> {
        if exchtime_us == 0 {
            return None;
        }
        if !self.inited && exchtime_us > 0 {
            let day_bj_sec = ((exchtime_us / 1_000_000) + 8 * 3600).div_euclid(86_400) * 86_400;
            let day_utc_sec = day_bj_sec - 8 * 3600;
            self.day_lo = day_utc_sec * 1_000_000;
            self.day_hi = (day_utc_sec + 86_400) * 1_000_000;
            self.morn_lo = (day_utc_sec + MORNING_START_SEC) * 1_000_000;
            self.morn_hi = (day_utc_sec + MORNING_END_SEC + 1) * 1_000_000;
            self.aft_lo = (day_utc_sec + AFTERNOON_START_SEC) * 1_000_000;
            self.aft_hi = (day_utc_sec + AFTERNOON_END_SEC + 1) * 1_000_000;
            self.inited = true;
        }
        if self.inited && exchtime_us >= self.day_lo && exchtime_us < self.day_hi {
            if exchtime_us >= self.morn_lo && exchtime_us < self.morn_hi {
                let final_us = exchtime_us + OFFSET_US;
                let rel_us = (exchtime_us - self.morn_lo).clamp(0, SPAN_US);
                return Some((final_us, rel_us, false));
            } else if exchtime_us >= self.aft_lo && exchtime_us < self.aft_hi {
                let final_us = exchtime_us + OFFSET_US - SHIFT_US;
                let rel_us = (exchtime_us - self.aft_lo + 120 * MIN_US).clamp(0, SPAN_US);
                return Some((final_us, rel_us, true));
            } else {
                return None;
            }
        }
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86_400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            let final_us = total_us - SHIFT_US;
            let rel_us = (final_us.rem_euclid(DAY_US) - MORNING_START_US).clamp(0, SPAN_US);
            Some((final_us, rel_us, true))
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            let rel_us = (total_us.rem_euclid(DAY_US) - MORNING_START_US).clamp(0, SPAN_US);
            Some((total_us, rel_us, false))
        } else {
            None
        }
    }
}

// ============================================================================
// Segment Mask & Helpers
// ============================================================================

#[inline]
fn seg_mask_of(rel_us: i64, is_pm: bool) -> u16 {
    let mut m: u16 = 1 << 0; // full
    if !is_pm {
        m |= 1 << 1; // am
        if rel_us < 15 * MIN_US {
            m |= 1 << 3; // o15
        }
        if rel_us < 30 * MIN_US {
            m |= (1 << 4) | (1 << 12); // o30, edge
        } else if rel_us < 90 * MIN_US {
            m |= (1 << 5) | (1 << 11); // amm, core
        } else {
            m |= (1 << 6) | (1 << 11); // aml, core
        }
    } else {
        m |= 1 << 2; // pm
        if rel_us < 150 * MIN_US {
            m |= (1 << 7) | (1 << 11); // pmo, core
        } else if rel_us < 195 * MIN_US {
            m |= (1 << 8) | (1 << 11); // pmm, core
        } else {
            m |= (1 << 9) | (1 << 12); // c42, edge
            if rel_us >= 222 * MIN_US {
                m |= 1 << 10; // c15
            }
        }
    }
    m
}

#[inline]
pub fn in_seg(rel_us: i64, is_pm: bool, seg_id: usize) -> bool {
    (seg_mask_of(rel_us, is_pm) & (1u16 << seg_id)) != 0
}

/// Extract strictly positive `dt` (in seconds) for segment `seg_id` from a stream's events.
pub fn extract_seg_dt(events: &[(i64, u8)], seg_id: usize, out_dt: &mut Vec<f64>) {
    out_dt.clear();
    if events.len() < 2 {
        return;
    }
    if seg_id == 12 {
        let mut prev: Option<i64> = None;
        for &(t, pm) in events {
            if in_seg(t, pm != 0, 4) {
                if let Some(pt) = prev {
                    let d = t - pt;
                    if d > 0 {
                        out_dt.push((d as f64) * 1e-6);
                    }
                }
                prev = Some(t);
            }
        }
        prev = None;
        for &(t, pm) in events {
            if in_seg(t, pm != 0, 9) {
                if let Some(pt) = prev {
                    let d = t - pt;
                    if d > 0 {
                        out_dt.push((d as f64) * 1e-6);
                    }
                }
                prev = Some(t);
            }
        }
        return;
    }

    let mut prev: Option<i64> = None;
    for &(t, pm) in events {
        if in_seg(t, pm != 0, seg_id) {
            if let Some(pt) = prev {
                let d = t - pt;
                if d > 0 {
                    out_dt.push((d as f64) * 1e-6);
                }
            }
            prev = Some(t);
        }
    }
}

#[derive(Clone, Default)]
struct SegNatAcc {
    n_snaps: u32,
    n_trans: u32,
    mid_cnt: u32,
    midup_cnt: u32,
    middn_cnt: u32,
    bid1_cnt: u32,
    ask1_cnt: u32,
    spw_cnt: u32,
    spn_cnt: u32,
    sp_sum: f64,
    sp_sq_sum: f64,
    sp_abs_sum: f64,
    ofi1_sum: f64,
    ofi1_abs_sum: f64,
    ofi3_sum: f64,
    ofi5_sum: f64,
    ofi10_sum: f64,
    depth1_sum: f64,
    depth3_sum: f64,
    depth5_sum: f64,
    depth10_sum: f64,
    imb_l1_sum: f64,
    imb_l1_sq_sum: f64,
    imb_l1_cnt: u32,
    imb_l5_sum: f64,
    imb_l5_cnt: u32,
    imb_l10_sum: f64,
    imb_l10_cnt: u32,
    imb_tot_sum: f64,
    imb_tot_cnt: u32,
    br5_sum: f64,
    brtot_sum: f64,
    tot_depth_sum: f64,
    bslope_steep_sum: f64,
    bslope_imb_sum: f64,
    bslope_cnt: u32,
    bslope_pulse_sum: f64,
    bslope_pulse_cnt: u32,
}

fn fill_mean_bins<const N: usize>(sum: &[f64; N], cnt: &[u32; N], fallback: f64) -> [f64; N] {
    let mut out = [0.0f64; N];
    let mut last = fallback;
    for i in 0..N {
        if cnt[i] > 0 {
            let v = sum[i] / (cnt[i] as f64);
            out[i] = v;
            last = v;
        } else {
            out[i] = last;
        }
    }
    out
}

fn quantile_p90_m_p10(buf: &mut Vec<f64>) -> f64 {
    let n = buf.len();
    if n < 2 {
        return f64::NAN;
    }
    let idx90 = ((n - 1) * 90) / 100;
    let idx10 = ((n - 1) * 10) / 100;
    let (_, p90_ref, _) = buf.select_nth_unstable_by(idx90, |a, b| a.total_cmp(b));
    let p90 = *p90_ref;
    let (_, p10_ref, _) = buf[0..idx90 + 1].select_nth_unstable_by(idx10, |a, b| a.total_cmp(b));
    let p10 = *p10_ref;
    p90 - p10
}

#[inline(always)]
fn sub_macro_bin(rel_us: i64, is_pm: bool, sub_idx: usize) -> Option<usize> {
    match sub_idx {
        0 if !is_pm => Some((((rel_us * 32) / (120 * MIN_US)).clamp(0, 31)) as usize),
        1 if is_pm => Some(((((rel_us - 120 * MIN_US).max(0) * 32) / (117 * MIN_US)).clamp(0, 31)) as usize),
        2 if !is_pm && rel_us < 30 * MIN_US => Some((((rel_us * 32) / (30 * MIN_US)).clamp(0, 31)) as usize),
        3 if is_pm && rel_us >= 195 * MIN_US => {
            Some(((((rel_us - 195 * MIN_US).max(0) * 32) / (42 * MIN_US)).clamp(0, 31)) as usize)
        }
        4 if (rel_us >= 30 * MIN_US && !is_pm) || (is_pm && rel_us < 195 * MIN_US) => {
            Some(((((rel_us - 30 * MIN_US).max(0) * 32) / (165 * MIN_US)).clamp(0, 31)) as usize)
        }
        5 => {
            if !is_pm && rel_us < 30 * MIN_US {
                Some((((rel_us * 13) / (30 * MIN_US)).clamp(0, 12)) as usize)
            } else if is_pm && rel_us >= 195 * MIN_US {
                Some((13 + (((rel_us - 195 * MIN_US).max(0) * 19) / (42 * MIN_US)).clamp(0, 18)) as usize)
            } else {
                None
            }
        }
        6 if !is_pm && rel_us < 15 * MIN_US => Some((((rel_us * 32) / (15 * MIN_US)).clamp(0, 31)) as usize),
        7 if is_pm && rel_us >= 222 * MIN_US => {
            Some(((((rel_us - 222 * MIN_US).max(0) * 32) / (15 * MIN_US)).clamp(0, 31)) as usize)
        }
        _ => None,
    }
}

/// Compact snapshot parsed from a single CSV line (only fields actually used by branch4).
#[derive(Clone, Copy)]
pub struct CompactSnap {
    time_us: i64,
    rel_us: i64,
    is_pm: bool,
    turnover: f64,
    total_ask_vol: f64,
    total_bid_vol: f64,
    ask_prcs: [f64; 10],
    ask_vols: [f64; 10],
    bid_prcs: [f64; 10],
    bid_vols: [f64; 10],
}

/// Thread-local reusable buffers for Stage 1 (zero per-stock Vec/Box reallocs).
pub struct ObScratch {
    pub sp_vals_all: Vec<(f64, u16)>,
    pub sp_tmp: Vec<f64>,
    pub events: [Vec<(i64, u8)>; N_MICRO_STREAMS],
    pub fallback_snaps: Vec<CompactSnap>,
    pub dt_buf: Vec<f64>,
    pub csum_buf: Vec<f64>,
    pub u_buf: Vec<f64>,
    acc: Box<StreamAcc>,
}

impl ObScratch {
    pub fn new() -> Self {
        Self {
            sp_vals_all: Vec::with_capacity(6_144),
            sp_tmp: Vec::with_capacity(6_144),
            events: std::array::from_fn(|_| Vec::with_capacity(4_096)),
            fallback_snaps: Vec::new(),
            dt_buf: Vec::with_capacity(4_096),
            csum_buf: Vec::with_capacity(4_096),
            u_buf: Vec::with_capacity(4_096),
            acc: StreamAcc::new_boxed(),
        }
    }

    pub fn clear_for_stock(&mut self) {
        self.sp_vals_all.clear();
        self.sp_tmp.clear();
        for ev in &mut self.events {
            ev.clear();
        }
        self.fallback_snaps.clear();
        self.acc.reset();
    }
}

/// Parse one CSV line into a `CompactSnap` with AVX2 column pruning + fused float parsing.
#[inline(always)]
fn parse_compact_market_line(
    line: &[u8],
    code_bytes: &[u8],
    code_norm: Option<&[u8]>,
    date: i64,
    date_bytes: &[u8],
    clock: &mut FastDayTimeClock,
) -> Option<CompactSnap> {
    if line.is_empty() {
        return None;
    }
    let mut lp = 0usize;
    // col 0: symbol
    let f0 = next_field(line, &mut lp)?;
    if !symbol_field_matches(f0, code_bytes, code_norm) {
        return None;
    }
    // skip col 1 (datetime)
    next_field(line, &mut lp)?;
    // col 2: date
    let f2 = next_field(line, &mut lp)?;
    if f2 != date_bytes && parse_i64_fast(f2) != date {
        return None;
    }
    // skip col 3 (time)
    next_field(line, &mut lp)?;
    // col 4: exchtime
    let f4 = next_field(line, &mut lp)?;
    let exchtime_us = parse_i64_fast(f4);
    let (final_us, rel_us, is_pm) = clock.classify(exchtime_us)?;

    // skip cols 5..=14 (10 commas: localtime, last_prc, open..high_limited, volume)
    if lp >= line.len() {
        return None;
    }
    lp += skip_n_commas(&line[lp..], 10)?;

    // col 15: turnover
    let turnover = parse_f64_until_comma_opt(line, &mut lp)?;
    // skip cols 16..=18 (3 commas: num_trades, weighted_ask_prc, weighted_bid_prc)
    if lp >= line.len() {
        return None;
    }
    lp += skip_n_commas(&line[lp..], 3)?;

    // col 19: total_ask_vol, col 20: total_bid_vol
    let total_ask_vol = parse_f64_until_comma_opt(line, &mut lp)?;
    let total_bid_vol = parse_f64_until_comma_opt(line, &mut lp)?;

    // col 21..24: L1 ask_prc1, ask_vol1, bid_prc1, bid_vol1 — filter early before parsing L2..L10!
    let ap1 = parse_f64_until_comma_opt(line, &mut lp)?;
    if !(ap1 > 0.0 && ap1.is_finite()) {
        return None;
    }
    let av1 = parse_f64_until_comma_opt(line, &mut lp)?;
    let bp1 = parse_f64_until_comma_opt(line, &mut lp)?;
    if !(bp1 > 0.0 && bp1.is_finite() && ap1 >= bp1) {
        return None;
    }
    let bv1 = parse_f64_until_comma(line, &mut lp);

    let mut ask_prcs = [0.0f64; 10];
    let mut ask_vols = [0.0f64; 10];
    let mut bid_prcs = [0.0f64; 10];
    let mut bid_vols = [0.0f64; 10];
    ask_prcs[0] = ap1;
    ask_vols[0] = av1;
    bid_prcs[0] = bp1;
    bid_vols[0] = bv1;

    for k in 1..10 {
        ask_prcs[k] = parse_f64_until_comma(line, &mut lp);
        ask_vols[k] = parse_f64_until_comma(line, &mut lp);
        bid_prcs[k] = parse_f64_until_comma(line, &mut lp);
        bid_vols[k] = parse_f64_until_comma(line, &mut lp);
    }

    Some(CompactSnap {
        time_us: final_us,
        rel_us,
        is_pm,
        turnover,
        total_ask_vol,
        total_bid_vol,
        ask_prcs,
        ask_vols,
        bid_prcs,
        bid_vols,
    })
}

/// Stateful single-pass orderbook accumulator fed strictly ordered, deduplicated snapshots.
struct StreamAcc {
    n_snaps: usize,
    tov_min: f64,
    tov_max: f64,
    seg_acc: [SegNatAcc; N_SEGS],
    mac32: [[f64; 32]; N_MACRO_STREAMS],
    mac64: [[f64; 64]; N_MACRO_STREAMS],
    mac237: [[f64; 237]; N_MACRO_STREAMS],
    sp_cnt32: [u32; 32],
    sp_cnt64: [u32; 64],
    sp_cnt237: [u32; 237],
    sub32_acc: [[[f64; 32]; N_SUB_MACRO_SEGS]; N_MACRO_STREAMS],
    sub_sp_cnt: [[u32; 32]; N_SUB_MACRO_SEGS],
    sub_snap_cnt: [usize; N_SUB_MACRO_SEGS],
    prev_mid: f64,
    prev_bp1: f64,
    prev_ap1: f64,
    prev_rel_sp: f64,
    prev_bslope_imb: f64,
    prev_mask: u16,
    prev_is_pm: bool,
    has_prev: bool,
    prev_snap: CompactSnap,
}

impl StreamAcc {
    /// Heap-allocate zeroed `StreamAcc` directly (0 bytes stack frame on 2 MiB Rayon worker stacks).
    fn new_boxed() -> Box<Self> {
        // SAFETY: All fields of `StreamAcc` (ints, floats, bools, fixed arrays of POD) are valid at all-zero bits.
        let mut acc: Box<Self> = unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        };
        acc.reset();
        acc
    }

    fn reset(&mut self) {
        self.n_snaps = 0;
        self.tov_min = f64::INFINITY;
        self.tov_max = f64::NEG_INFINITY;
        for s in 0..N_SEGS {
            self.seg_acc[s] = SegNatAcc::default();
        }
        self.mac32 = [[0.0; 32]; N_MACRO_STREAMS];
        self.mac64 = [[0.0; 64]; N_MACRO_STREAMS];
        self.mac237 = [[0.0; 237]; N_MACRO_STREAMS];
        self.sp_cnt32 = [0; 32];
        self.sp_cnt64 = [0; 64];
        self.sp_cnt237 = [0; 237];
        self.sub32_acc = [[[0.0; 32]; N_SUB_MACRO_SEGS]; N_MACRO_STREAMS];
        self.sub_sp_cnt = [[0; 32]; N_SUB_MACRO_SEGS];
        self.sub_snap_cnt = [0; N_SUB_MACRO_SEGS];
        self.prev_mid = 0.0;
        self.prev_bp1 = 0.0;
        self.prev_ap1 = 0.0;
        self.prev_rel_sp = 0.0;
        self.prev_bslope_imb = f64::NAN;
        self.prev_mask = 0;
        self.prev_is_pm = false;
        self.has_prev = false;
    }

    #[inline(always)]
    fn push_snap(
        &mut self,
        r: &CompactSnap,
        sp_vals_all: &mut Vec<(f64, u16)>,
        events: &mut [Vec<(i64, u8)>; N_MICRO_STREAMS],
    ) {
        self.n_snaps += 1;
        if r.turnover.is_finite() && r.turnover > 0.0 {
            if r.turnover < self.tov_min {
                self.tov_min = r.turnover;
            }
            if r.turnover > self.tov_max {
                self.tov_max = r.turnover;
            }
        }

        let ap1 = r.ask_prcs[0];
        let bp1 = r.bid_prcs[0];
        let mid = 0.5 * (ap1 + bp1);
        let abs_sp = ap1 - bp1;
        let rel_sp = abs_sp / mid;
        let is_pm = r.is_pm;
        let rel_us = r.rel_us;
        let mask = seg_mask_of(rel_us, is_pm);

        sp_vals_all.push((rel_sp, mask));

        let bv1 = r.bid_vols[0].max(0.0);
        let av1 = r.ask_vols[0].max(0.0);
        let d1 = bv1 + av1;

        let mut bv3 = 0.0;
        let mut av3 = 0.0;
        let mut bv5 = 0.0;
        let mut av5 = 0.0;
        let mut bv10 = 0.0;
        let mut av10 = 0.0;
        let mut bid_press5 = 0.0;
        let mut ask_press5 = 0.0;
        let mut bid_wdist5 = 0.0;
        let mut ask_wdist5 = 0.0;

        for k in 0..10 {
            let bvk = if r.bid_vols[k].is_finite() && r.bid_vols[k] > 0.0 {
                r.bid_vols[k]
            } else {
                0.0
            };
            let avk = if r.ask_vols[k].is_finite() && r.ask_vols[k] > 0.0 {
                r.ask_vols[k]
            } else {
                0.0
            };
            bv10 += bvk;
            av10 += avk;
            if k < 5 {
                bv5 += bvk;
                av5 += avk;
                if r.bid_prcs[k] > 0.0 && r.bid_prcs[k].is_finite() && bvk > 0.0 {
                    let db = ((mid - r.bid_prcs[k]) / mid).max(0.0);
                    bid_press5 += bvk / (db + 1e-4);
                    bid_wdist5 += bvk * db;
                }
                if r.ask_prcs[k] > 0.0 && r.ask_prcs[k].is_finite() && avk > 0.0 {
                    let da = ((r.ask_prcs[k] - mid) / mid).max(0.0);
                    ask_press5 += avk / (da + 1e-4);
                    ask_wdist5 += avk * da;
                }
            }
            if k < 3 {
                bv3 += bvk;
                av3 += avk;
            }
        }
        let d3 = bv3 + av3;
        let d5 = bv5 + av5;
        let d10 = bv10 + av10;
        let tot_bv = if r.total_bid_vol.is_finite() && r.total_bid_vol > 0.0 {
            r.total_bid_vol
        } else {
            0.0
        };
        let tot_av = if r.total_ask_vol.is_finite() && r.total_ask_vol > 0.0 {
            r.total_ask_vol
        } else {
            0.0
        };
        let tot_vol = tot_bv + tot_av;

        let press_tot = bid_press5 + ask_press5;
        let bslope_imb = if press_tot > 0.0 {
            (bid_press5 - ask_press5) / press_tot
        } else {
            f64::NAN
        };
        let bslope_steep = if bv5 > 0.0 && av5 > 0.0 {
            ((bid_wdist5 / bv5) + (ask_wdist5 / av5)) / (rel_sp + 1e-6)
        } else {
            f64::NAN
        };

        let b32 = (((rel_us * 32) / SPAN_US).clamp(0, 31)) as usize;
        let b64 = (((rel_us * 64) / SPAN_US).clamp(0, 63)) as usize;
        let b237 = (((rel_us * 237) / SPAN_US).clamp(0, 236)) as usize;

        self.mac32[0][b32] += rel_sp;
        self.sp_cnt32[b32] += 1;
        self.mac64[0][b64] += rel_sp;
        self.sp_cnt64[b64] += 1;
        self.mac237[0][b237] += rel_sp;
        self.sp_cnt237[b237] += 1;

        let mut sub_bins = [usize::MAX; N_SUB_MACRO_SEGS];
        for s in 0..N_SUB_MACRO_SEGS {
            if let Some(sb) = sub_macro_bin(rel_us, is_pm, s) {
                sub_bins[s] = sb;
                self.sub_snap_cnt[s] += 1;
                self.sub32_acc[0][s][sb] += rel_sp;
                self.sub_sp_cnt[s][sb] += 1;
            }
        }

        let mut rem = mask;
        while rem != 0 {
            let s = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let acc = &mut self.seg_acc[s];
            acc.n_snaps += 1;
            acc.sp_sum += rel_sp;
            acc.sp_sq_sum += rel_sp * rel_sp;
            acc.sp_abs_sum += abs_sp;
            acc.depth1_sum += d1;
            acc.depth3_sum += d3;
            acc.depth5_sum += d5;
            acc.depth10_sum += d10;
            acc.tot_depth_sum += if tot_vol > 0.0 { tot_vol } else { d10 };
            if d1 > 0.0 {
                let il1 = (bv1 - av1) / d1;
                acc.imb_l1_sum += il1;
                acc.imb_l1_sq_sum += il1 * il1;
                acc.imb_l1_cnt += 1;
            }
            if d5 > 0.0 {
                acc.imb_l5_sum += (bv5 - av5) / d5;
                acc.imb_l5_cnt += 1;
            }
            if d10 > 0.0 {
                acc.imb_l10_sum += (bv10 - av10) / d10;
                acc.imb_l10_cnt += 1;
            }
            if tot_vol > 0.0 {
                acc.imb_tot_sum += (tot_bv - tot_av) / tot_vol;
                acc.imb_tot_cnt += 1;
            }
            if bslope_imb.is_finite() {
                acc.bslope_imb_sum += bslope_imb;
                if bslope_steep.is_finite() {
                    acc.bslope_steep_sum += bslope_steep;
                }
                acc.bslope_cnt += 1;
            }
        }

        if !self.has_prev {
            self.prev_mid = mid;
            self.prev_bp1 = bp1;
            self.prev_ap1 = ap1;
            self.prev_rel_sp = rel_sp;
            self.prev_bslope_imb = bslope_imb;
            self.prev_mask = mask;
            self.prev_is_pm = is_pm;
            self.prev_snap = *r;
            self.has_prev = true;
            return;
        }

        let pm_u8 = if is_pm { 1u8 } else { 0u8 };
        let d_mid = mid - self.prev_mid;
        let is_mid_chg = d_mid.abs() > 1e-9;
        let is_mid_up = d_mid > 1e-9;
        let is_mid_dn = d_mid < -1e-9;
        let is_bid1 = (bp1 - self.prev_bp1).abs() > 1e-9;
        let is_ask1 = (ap1 - self.prev_ap1).abs() > 1e-9;
        let d_sp = rel_sp - self.prev_rel_sp;
        let is_spw = d_sp > 1e-12;
        let is_spn = d_sp < -1e-12;

        if is_mid_chg {
            events[0].push((rel_us, pm_u8));
        }
        if is_mid_up {
            events[1].push((rel_us, pm_u8));
        }
        if is_mid_dn {
            events[2].push((rel_us, pm_u8));
        }
        if is_bid1 {
            events[3].push((rel_us, pm_u8));
        }
        if is_ask1 {
            events[4].push((rel_us, pm_u8));
        }
        if is_spw {
            events[5].push((rel_us, pm_u8));
        }
        if is_spn {
            events[6].push((rel_us, pm_u8));
        }

        let pr = &self.prev_snap;
        let mut ofi_s1 = 0.0;
        let mut ofi_s3 = 0.0;
        let mut ofi_s5 = 0.0;
        let mut ofi_s10 = 0.0;
        let mut br_l5 = 0.0;
        let mut br_l10 = 0.0;

        for k in 0..10 {
            let p_bp = pr.bid_prcs[k];
            let c_bp = r.bid_prcs[k];
            let p_bv = if pr.bid_vols[k].is_finite() && pr.bid_vols[k] > 0.0 {
                pr.bid_vols[k]
            } else {
                0.0
            };
            let c_bv = if r.bid_vols[k].is_finite() && r.bid_vols[k] > 0.0 {
                r.bid_vols[k]
            } else {
                0.0
            };
            let p_ap = pr.ask_prcs[k];
            let c_ap = r.ask_prcs[k];
            let p_av = if pr.ask_vols[k].is_finite() && pr.ask_vols[k] > 0.0 {
                pr.ask_vols[k]
            } else {
                0.0
            };
            let c_av = if r.ask_vols[k].is_finite() && r.ask_vols[k] > 0.0 {
                r.ask_vols[k]
            } else {
                0.0
            };

            let e_b = if p_bp > 0.0 && c_bp > 0.0 {
                if c_bp > p_bp + 1e-9 {
                    c_bv
                } else if (c_bp - p_bp).abs() <= 1e-9 {
                    c_bv - p_bv
                } else {
                    -p_bv
                }
            } else {
                0.0
            };
            let e_a = if p_ap > 0.0 && c_ap > 0.0 {
                if c_ap > p_ap + 1e-9 {
                    -p_av
                } else if (c_ap - p_ap).abs() <= 1e-9 {
                    c_av - p_av
                } else {
                    c_av
                }
            } else {
                0.0
            };
            let ofi_k = e_b - e_a;
            ofi_s10 += ofi_k;
            let db_k = (c_bv - p_bv).abs() + (c_av - p_av).abs();
            br_l10 += db_k;
            if k < 5 {
                ofi_s5 += ofi_k;
                br_l5 += db_k;
            }
            if k < 3 {
                ofi_s3 += ofi_k;
            }
            if k == 0 {
                ofi_s1 = ofi_k;
            }
        }

        let p_tot_bv = if pr.total_bid_vol.is_finite() && pr.total_bid_vol > 0.0 {
            pr.total_bid_vol
        } else {
            0.0
        };
        let p_tot_av = if pr.total_ask_vol.is_finite() && pr.total_ask_vol > 0.0 {
            pr.total_ask_vol
        } else {
            0.0
        };
        let br_tot = if (p_tot_bv + p_tot_av) > 0.0 && tot_vol > 0.0 {
            (tot_bv - p_tot_bv).abs() + (tot_av - p_tot_av).abs()
        } else {
            br_l10
        };

        let bslope_pulse = if bslope_imb.is_finite() && self.prev_bslope_imb.is_finite() {
            (bslope_imb - self.prev_bslope_imb).abs()
        } else {
            0.0
        };

        let macro_step: [f64; N_MACRO_STREAMS] = [
            0.0,
            ofi_s1.abs(),
            ofi_s3.abs(),
            ofi_s5.abs(),
            ofi_s10.abs(),
            br_l5,
            br_tot,
            bslope_pulse,
        ];

        for st in 1..N_MACRO_STREAMS {
            let v = macro_step[st];
            if v.is_finite() {
                self.mac32[st][b32] += v;
                self.mac64[st][b64] += v;
                self.mac237[st][b237] += v;
                for s in 0..N_SUB_MACRO_SEGS {
                    let sb = sub_bins[s];
                    if sb != usize::MAX {
                        if s == 5 && is_pm != self.prev_is_pm {
                            continue;
                        }
                        self.sub32_acc[st][s][sb] += v;
                    }
                }
            }
        }

        let mut trans_mask = mask & self.prev_mask;
        if is_pm != self.prev_is_pm {
            trans_mask &= !(1u16 << 12);
        }
        let mut trem = trans_mask;
        while trem != 0 {
            let s = trem.trailing_zeros() as usize;
            trem &= trem - 1;
            let acc = &mut self.seg_acc[s];
            acc.n_trans += 1;
            if is_mid_chg {
                acc.mid_cnt += 1;
            }
            if is_mid_up {
                acc.midup_cnt += 1;
            }
            if is_mid_dn {
                acc.middn_cnt += 1;
            }
            if is_bid1 {
                acc.bid1_cnt += 1;
            }
            if is_ask1 {
                acc.ask1_cnt += 1;
            }
            if is_spw {
                acc.spw_cnt += 1;
            }
            if is_spn {
                acc.spn_cnt += 1;
            }
            acc.ofi1_sum += ofi_s1;
            acc.ofi1_abs_sum += ofi_s1.abs();
            acc.ofi3_sum += ofi_s3;
            acc.ofi5_sum += ofi_s5;
            acc.ofi10_sum += ofi_s10;
            acc.br5_sum += br_l5;
            acc.brtot_sum += br_tot;
            if bslope_imb.is_finite() && self.prev_bslope_imb.is_finite() {
                acc.bslope_pulse_sum += bslope_pulse;
                acc.bslope_pulse_cnt += 1;
            }
        }

        self.prev_mid = mid;
        self.prev_bp1 = bp1;
        self.prev_ap1 = ap1;
        self.prev_rel_sp = rel_sp;
        self.prev_bslope_imb = bslope_imb;
        self.prev_mask = mask;
        self.prev_is_pm = is_pm;
        self.prev_snap = *r;
    }
}

/// Compact per-stock raw macro curves (kept through Stage 2/3 for cross-sectional background removal).
pub struct StockMacroRaw {
    pub p32: [Option<[f64; 32]>; N_MACRO_STREAMS],
    pub p64: [Option<[f64; 64]>; N_MACRO_STREAMS],
    pub p237: [Option<[f64; 237]>; N_MACRO_STREAMS],
    pub sub32: [[Option<[f64; 32]>; N_SUB_MACRO_SEGS]; N_MACRO_STREAMS],
}

pub struct ParsedStockObHeader {
    pub liq_score: f64,
    pub macro_raw: Box<StockMacroRaw>,
    pub disk_read_ns: u64,
    pub parse_ns: u64,
}

/// Stream-parse `market_data` directly into `nat_out` (len 510), `sc.events[0..7]`, and `StockMacroRaw`.
/// Zero `Vec<MarketRecord>` allocation in the 99.99% sorted fast path, exact fallback on out-of-order CSVs.
#[inline(never)]
pub fn extract_stock_orderbook_into(
    code: &str,
    date: i64,
    sc: &mut ObScratch,
    nat_out: &mut [f32],
) -> Option<ParsedStockObHeader> {
    sc.clear_for_stock();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let mut date_buf = [0u8; 24];
    let date_bytes = {
        use std::io::Write;
        let mut cur = std::io::Cursor::new(&mut date_buf[..]);
        let _ = write!(&mut cur, "{date}");
        let pos = cur.position() as usize;
        &date_buf[..pos]
    };

    let t_open = Instant::now();
    let mut t_parse_start = t_open;
    let has_snaps = with_market_csv_bytes(code, date, |data| -> bool {
        t_parse_start = Instant::now();
        let mut clock = FastDayTimeClock::new();
        let mut pending: Option<CompactSnap> = None;
        let mut out_of_order = false;
        let dlen = data.len();
        let mut pos = 0usize;

        while pos < dlen {
            let line_end = match find_byte(&data[pos..], b'\n') {
                Some(rel) => pos + rel,
                None => dlen,
            };
            let mut line = &data[pos..line_end];
            pos = (line_end + 1).min(dlen);
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if let Some(snap) =
                parse_compact_market_line(line, code_bytes, code_norm, date, date_bytes, &mut clock)
            {
                if let Some(pend) = pending {
                    if snap.time_us > pend.time_us {
                        sc.acc
                            .push_snap(&pend, &mut sc.sp_vals_all, &mut sc.events);
                        pending = Some(snap);
                    } else if snap.time_us == pend.time_us {
                        pending = Some(snap);
                    } else {
                        out_of_order = true;
                        break;
                    }
                } else {
                    pending = Some(snap);
                }
            }
        }

        if !out_of_order {
            if let Some(pend) = pending {
                sc.acc
                    .push_snap(&pend, &mut sc.sp_vals_all, &mut sc.events);
            }
            return sc.acc.n_snaps > 0;
        }

        // Rare out-of-order fallback: exact stable sort + dedup keeping latest
        sc.clear_for_stock();
        let mut clock2 = FastDayTimeClock::new();
        let mut pos2 = 0usize;
        while pos2 < dlen {
            let line_end = match find_byte(&data[pos2..], b'\n') {
                Some(rel) => pos2 + rel,
                None => dlen,
            };
            let mut line = &data[pos2..line_end];
            pos2 = (line_end + 1).min(dlen);
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if let Some(snap) = parse_compact_market_line(
                line,
                code_bytes,
                code_norm,
                date,
                date_bytes,
                &mut clock2,
            ) {
                sc.fallback_snaps.push(snap);
            }
        }
        if sc.fallback_snaps.is_empty() {
            return false;
        }
        sc.fallback_snaps.sort_by_key(|r| r.time_us);
        let mut w_idx = 0usize;
        let len_fb = sc.fallback_snaps.len();
        while w_idx < len_fb {
            let t = sc.fallback_snaps[w_idx].time_us;
            let mut end = w_idx + 1;
            while end < len_fb && sc.fallback_snaps[end].time_us == t {
                end += 1;
            }
            let snap = sc.fallback_snaps[end - 1];
            sc.acc
                .push_snap(&snap, &mut sc.sp_vals_all, &mut sc.events);
            w_idx = end;
        }
        sc.acc.n_snaps > 0
    })
    .unwrap_or(false);

    if !has_snaps {
        return None;
    }
    let disk_read_ns = (t_parse_start - t_open).as_nanos() as u64;
    let acc = &sc.acc;
    let n = acc.n_snaps;

    let tov_span = if acc.tov_max > acc.tov_min {
        acc.tov_max - acc.tov_min
    } else if acc.tov_max.is_finite() && acc.tov_max > 0.0 {
        acc.tov_max
    } else {
        0.0
    };

    // Finalize 13-segment native orderbook metrics + 4 drifts directly into nat_out[0..510]
    let mut nat_seg = [[f64::NAN; N_NAT_METRICS]; N_SEGS];
    for s in 0..N_SEGS {
        let sa = &acc.seg_acc[s];
        if sa.n_snaps < 4 {
            continue;
        }
        let nf = sa.n_snaps as f64;
        let nt = (sa.n_trans as f64).max(1.0);
        let sp_mean = sa.sp_sum / nf;
        let sp_var = (sa.sp_sq_sum / nf - sp_mean * sp_mean).max(0.0);
        let sp_std = sp_var.sqrt();
        let sp_cv = sp_std / (sp_mean + 1e-12);

        sc.sp_tmp.clear();
        let bit = 1u16 << s;
        for &(val, m) in &sc.sp_vals_all {
            if (m & bit) != 0 {
                sc.sp_tmp.push(val);
            }
        }
        let sp_p90_p10 = quantile_p90_m_p10(&mut sc.sp_tmp);

        let d1_m = (sa.depth1_sum / nf).max(1e-9);
        let d3_m = (sa.depth3_sum / nf).max(1e-9);
        let d5_m = (sa.depth5_sum / nf).max(1e-9);
        let d10_m = (sa.depth10_sum / nf).max(1e-9);
        let dtot_m = (sa.tot_depth_sum / nf).max(1e-9);

        let (imb_l1_m, imb_l1_s) = if sa.imb_l1_cnt >= 2 {
            let c = sa.imb_l1_cnt as f64;
            let m = sa.imb_l1_sum / c;
            let v = (sa.imb_l1_sq_sum / c - m * m).max(0.0);
            (m, v.sqrt())
        } else {
            (f64::NAN, f64::NAN)
        };

        let row = &mut nat_seg[s];
        row[0] = (sa.mid_cnt as f64) / nt;
        row[1] = (sa.midup_cnt as f64) / nt;
        row[2] = (sa.middn_cnt as f64) / nt;
        row[3] = ((sa.midup_cnt as f64) - (sa.middn_cnt as f64))
            / ((sa.midup_cnt + sa.middn_cnt) as f64 + 1.0);
        row[4] = (sa.bid1_cnt as f64) / nt;
        row[5] = (sa.ask1_cnt as f64) / nt;
        row[6] = ((sa.bid1_cnt as f64) - (sa.ask1_cnt as f64))
            / ((sa.bid1_cnt + sa.ask1_cnt) as f64 + 1.0);
        row[7] = sp_mean;
        row[8] = sp_std;
        row[9] = sp_cv;
        row[10] = sp_p90_p10;
        row[11] = (sa.spw_cnt as f64) / nt;
        row[12] = (sa.spn_cnt as f64) / nt;
        row[13] = ((sa.spw_cnt as f64) - (sa.spn_cnt as f64))
            / ((sa.spw_cnt + sa.spn_cnt) as f64 + 1.0);
        row[14] = sa.sp_abs_sum / nf;
        row[15] = (sa.ofi1_sum / nt) / d1_m;
        row[16] = (sa.ofi1_abs_sum / nt) / d1_m;
        row[17] = (sa.ofi3_sum / nt) / d3_m;
        row[18] = (sa.ofi5_sum / nt) / d5_m;
        row[19] = (sa.ofi10_sum / nt) / d10_m;
        row[20] = imb_l1_m;
        row[21] = if sa.imb_l5_cnt > 0 {
            sa.imb_l5_sum / (sa.imb_l5_cnt as f64)
        } else {
            f64::NAN
        };
        row[22] = if sa.imb_l10_cnt > 0 {
            sa.imb_l10_sum / (sa.imb_l10_cnt as f64)
        } else {
            f64::NAN
        };
        row[23] = if sa.imb_tot_cnt > 0 {
            sa.imb_tot_sum / (sa.imb_tot_cnt as f64)
        } else {
            f64::NAN
        };
        row[24] = imb_l1_s;
        row[25] = (sa.br5_sum / nt) / d5_m;
        row[26] = (sa.brtot_sum / nt) / dtot_m;
        row[27] = if sa.bslope_cnt > 0 {
            sa.bslope_steep_sum / (sa.bslope_cnt as f64)
        } else {
            f64::NAN
        };
        row[28] = if sa.bslope_cnt > 0 {
            sa.bslope_imb_sum / (sa.bslope_cnt as f64)
        } else {
            f64::NAN
        };
        row[29] = if sa.bslope_pulse_cnt > 0 {
            sa.bslope_pulse_sum / (sa.bslope_pulse_cnt as f64)
        } else {
            f64::NAN
        };
    }

    let mut idx_n = 0usize;
    for s in 0..N_SEGS {
        for m in 0..N_NAT_METRICS {
            let v = nat_seg[s][m];
            let f = if v.is_finite() { v as f32 } else { f32::NAN };
            nat_out[idx_n] = if f.is_finite() { f } else { f32::NAN };
            idx_n += 1;
        }
    }
    for d in 0..N_DRIFTS {
        let (sa, sb) = DRIFT_PAIRS[d];
        for m in 0..N_NAT_METRICS {
            let va = nat_seg[sa][m];
            let vb = nat_seg[sb][m];
            let f = if va.is_finite() && vb.is_finite() {
                (va - vb) as f32
            } else {
                f32::NAN
            };
            nat_out[idx_n] = if f.is_finite() { f } else { f32::NAN };
            idx_n += 1;
        }
    }

    let mean_sp_full = if acc.seg_acc[0].n_snaps > 0 {
        acc.seg_acc[0].sp_sum / (acc.seg_acc[0].n_snaps as f64)
    } else {
        1e-4
    };
    let mut p32 = [None; N_MACRO_STREAMS];
    let mut p64 = [None; N_MACRO_STREAMS];
    let mut p237 = [None; N_MACRO_STREAMS];

    if n >= MIN_MACRO_SNAPS_FULL {
        let sp32_f = fill_mean_bins(&acc.mac32[0], &acc.sp_cnt32, mean_sp_full);
        let sp64_f = fill_mean_bins(&acc.mac64[0], &acc.sp_cnt64, mean_sp_full);
        let sp237_f = fill_mean_bins(&acc.mac237[0], &acc.sp_cnt237, mean_sp_full);
        p32[0] = normalize_l1_arr(&sp32_f);
        p64[0] = normalize_l1_arr(&sp64_f);
        p237[0] = normalize_l1_arr(&sp237_f);
        for st in 1..N_MACRO_STREAMS {
            p32[st] = normalize_l1_arr(&acc.mac32[st]);
            p64[st] = normalize_l1_arr(&acc.mac64[st]);
            p237[st] = normalize_l1_arr(&acc.mac237[st]);
        }
    }

    let mut sub32 = [[None; N_SUB_MACRO_SEGS]; N_MACRO_STREAMS];
    for s in 0..N_SUB_MACRO_SEGS {
        if acc.sub_snap_cnt[s] < MIN_MACRO_SNAPS_SUB {
            continue;
        }
        let sp_sub_f = fill_mean_bins(&acc.sub32_acc[0][s], &acc.sub_sp_cnt[s], mean_sp_full);
        sub32[0][s] = normalize_l1_arr(&sp_sub_f);
        for st in 1..N_MACRO_STREAMS {
            sub32[st][s] = normalize_l1_arr(&acc.sub32_acc[st][s]);
        }
    }

    let liq_score = if tov_span > 0.0 {
        tov_span
    } else {
        sc.events[0].len() as f64
    };

    let parse_ns = t_parse_start.elapsed().as_nanos() as u64;
    Some(ParsedStockObHeader {
        liq_score,
        macro_raw: Box::new(StockMacroRaw {
            p32,
            p64,
            p237,
            sub32,
        }),
        disk_read_ns,
        parse_ns,
    })
}
