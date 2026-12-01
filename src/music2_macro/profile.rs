//! 逐股单趟流式 AVX2 列裁剪解析 + 7 条日内宏观曲线 × 13 个时段窗口 + 4 级截面背景音汇总：
//! 唯一通过 `crate::fast_csv_reader::with_transaction_csv_bytes` 获取逐笔字节流（自动复用线程缓冲并释放页缓存）。

use super::kernels::{exact_p75_f64, EPS_VAR_F64, N_MIN};
use crate::fast_csv_reader::with_transaction_csv_bytes;

pub const N_CURVES: usize = 7;
pub const CURVE_NAMES: [&str; N_CURVES] = ["amt", "cnt", "amp", "buy", "sell", "net", "big"];

pub const N_WIN64: usize = 4;
pub const WIN64_NAMES: [&str; N_WIN64] = ["full64", "am64", "pm64", "mid64"];

pub const N_WIN32: usize = 8;
pub const WIN32_NAMES: [&str; N_WIN32] = [
    "full32", "open30", "ammid", "amlate", "pmopen", "pmmid", "close42", "edgeoc",
];

pub const N_BGS: usize = 5;
pub const BG_NAMES: [&str; N_BGS] = ["raw", "exmkt", "exind", "exliq5", "exliq10"];

pub const N_IND_BUCKETS: usize = 32;
pub const N_LIQ5: usize = 5;
pub const N_LIQ10: usize = 10;

const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
const DAY_US: i64 = 86_400 * 1_000_000;
const MORNING_START_US: i64 = MORNING_START_SEC * 1_000_000;

const MIN_US: u64 = 60 * 1_000_000;
const T30: u64 = 30 * MIN_US;
const T75: u64 = 75 * MIN_US;
const T120: u64 = 120 * MIN_US;
const T150: u64 = 150 * MIN_US;
const T195: u64 = 195 * MIN_US;
const T207: u64 = 207 * MIN_US;
const T237: u64 = 237 * MIN_US;

const POW10: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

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
            let cmp = _mm256_cmpeq_epi8(chunk, vneedle);
            let mask = _mm256_movemask_epi8(cmp) as u32;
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

#[inline(always)]
fn parse_f64_onepass(bytes: &[u8]) -> f64 {
    let len = bytes.len();
    if len == 0 {
        return 0.0;
    }
    let mut i = 0usize;
    let neg = if bytes[0] == b'-' {
        i = 1;
        true
    } else if bytes[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    let int_start = i;
    let mut int_val: u64 = 0;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d <= 9 {
            int_val = int_val * 10 + d as u64;
            i += 1;
        } else {
            break;
        }
    }
    let int_digits = i - int_start;
    if i == len && int_digits <= 15 {
        return if neg {
            (-(int_val as i64)) as f64
        } else {
            int_val as f64
        };
    }
    if i < len && bytes[i] == b'.' && int_digits <= 15 {
        i += 1;
        let frac_start = i;
        let mut frac_val: u64 = 0;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d <= 9 {
                frac_val = frac_val * 10 + d as u64;
                i += 1;
            } else {
                break;
            }
        }
        let frac_digits = i - frac_start;
        if i == len && frac_digits <= 15 {
            let mut r = int_val as f64 + (frac_val as f64) / POW10[frac_digits];
            if neg {
                r = -r;
            }
            return r;
        }
    }
    parse_f64_fallback(bytes)
}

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

    #[inline(always)]
    fn classify_elapsed(&mut self, exchtime_us: i64) -> Option<u64> {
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
                let rel = (exchtime_us - self.morn_lo) as u64;
                return Some(rel.min(T120 - 1));
            } else if exchtime_us >= self.aft_lo && exchtime_us < self.aft_hi {
                let rel = T120 + (exchtime_us - self.aft_lo) as u64;
                return Some(rel.min(T237 - 1));
            } else {
                return None;
            }
        }
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86_400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            let final_us = total_us - SHIFT_US;
            let day_us = final_us.rem_euclid(DAY_US);
            let raw_elapsed = day_us - MORNING_START_US;
            Some(raw_elapsed.clamp(T120 as i64, (T237 - 1) as i64) as u64)
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            let day_us = total_us.rem_euclid(DAY_US);
            let raw_elapsed = day_us - MORNING_START_US;
            Some(raw_elapsed.clamp(0, (T120 - 1) as i64) as u64)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct PackedBins {
    m237: u8,
    b64: u8,
    am_pm: u8,
    sub6: u8,
    mid_edge: u8,
}

struct MonotonicBinCache {
    lo: u64,
    hi: u64,
    bins: PackedBins,
}

#[inline(always)]
fn linear_bin_bounds(e: u64, base: u64, span: u64, n_bins: u64) -> (usize, u64, u64) {
    let rel = e - base;
    let b = (rel * n_bins) / span;
    let lo = base + (b * span + n_bins - 1) / n_bins;
    let hi = base + ((b + 1) * span + n_bins - 1) / n_bins;
    (b as usize, lo, hi)
}

impl MonotonicBinCache {
    #[inline]
    fn new() -> Self {
        Self {
            lo: u64::MAX,
            hi: 0,
            bins: PackedBins {
                m237: 0,
                b64: 0,
                am_pm: 0,
                sub6: 0,
                mid_edge: 0,
            },
        }
    }

    #[inline(always)]
    fn resolve(&mut self, e: u64) -> PackedBins {
        if e >= self.lo && e < self.hi {
            return self.bins;
        }
        let m237 = (e / MIN_US) as usize;
        let lo0 = (m237 as u64) * MIN_US;
        let hi0 = lo0 + MIN_US;

        let (b64, lo1, hi1) = linear_bin_bounds(e, 0, T237, 64);

        let (am_pm, lo2, hi2) = if e < T120 {
            let (b, lo, hi) = linear_bin_bounds(e, 0, T120, 64);
            (b as u8, lo, hi)
        } else {
            let (b, lo, hi) = linear_bin_bounds(e, T120, T237 - T120, 64);
            ((b as u8) | 0x80, lo, hi)
        };

        let (seg, sb, lo3, hi3) = if e < T30 {
            let (b, lo, hi) = linear_bin_bounds(e, 0, T30, 32);
            (0u8, b, lo, hi)
        } else if e < T75 {
            let (b, lo, hi) = linear_bin_bounds(e, T30, T75 - T30, 32);
            (1u8, b, lo, hi)
        } else if e < T120 {
            let (b, lo, hi) = linear_bin_bounds(e, T75, T120 - T75, 32);
            (2u8, b, lo, hi)
        } else if e < T150 {
            let (b, lo, hi) = linear_bin_bounds(e, T120, T150 - T120, 32);
            (3u8, b, lo, hi)
        } else if e < T195 {
            let (b, lo, hi) = linear_bin_bounds(e, T150, T195 - T150, 32);
            (4u8, b, lo, hi)
        } else {
            let (b, lo, hi) = linear_bin_bounds(e, T195, T237 - T195, 32);
            (5u8, b, lo, hi)
        };
        let sub6 = (seg << 5) | (sb as u8);

        let (mid_edge, lo4, hi4) = if e >= T30 && e < T207 {
            let (b, lo, hi) = linear_bin_bounds(e, T30, T207 - T30, 64);
            (b as u8, lo, hi)
        } else if e < T30 {
            let (b, lo, hi) = linear_bin_bounds(e, 0, T30, 16);
            ((b as u8) | 0x80, lo, hi)
        } else {
            let (b, lo, hi) = linear_bin_bounds(e, T207, T237 - T207, 16);
            (((16 + b) as u8) | 0x80, lo, hi)
        };

        self.lo = lo0.max(lo1).max(lo2).max(lo3).max(lo4);
        self.hi = hi0.min(hi1).min(hi2).min(hi3).min(hi4);
        self.bins = PackedBins {
            m237: m237 as u8,
            b64: b64 as u8,
            am_pm,
            sub6,
            mid_edge,
        };
        self.bins
    }
}

pub struct Stage1Scratch {
    turnovers: Vec<f64>,
    packed: Vec<(f64, PackedBins)>,
}

impl Stage1Scratch {
    pub fn new() -> Self {
        Self {
            turnovers: Vec::with_capacity(65_536),
            packed: Vec::with_capacity(65_536),
        }
    }
}

#[derive(Clone, Copy)]
struct RawBin {
    amt: f64,
    cnt: u32,
    buy: f64,
    sell: f64,
    big: f64,
    hi: f64,
    lo: f64,
}

impl RawBin {
    const fn empty() -> Self {
        Self {
            amt: 0.0,
            cnt: 0,
            buy: 0.0,
            sell: 0.0,
            big: 0.0,
            hi: f64::NEG_INFINITY,
            lo: f64::INFINITY,
        }
    }

    #[inline(always)]
    fn add_base(&mut self, turnover: f64, price: f64, flag: i32) {
        self.amt += turnover;
        self.cnt += 1;
        if flag == 66 {
            self.buy += turnover;
        } else if flag == 83 {
            self.sell += turnover;
        }
        if price > self.hi {
            self.hi = price;
        }
        if price < self.lo {
            self.lo = price;
        }
    }

    #[inline]
    fn merge(a: RawBin, b: RawBin) -> RawBin {
        RawBin {
            amt: a.amt + b.amt,
            cnt: a.cnt + b.cnt,
            buy: a.buy + b.buy,
            sell: a.sell + b.sell,
            big: a.big + b.big,
            hi: a.hi.max(b.hi),
            lo: a.lo.min(b.lo),
        }
    }
}

pub struct StockProfile {
    pub total_amt: f64,
    pub ind_id: u8,
    pub liq5: u8,
    pub liq10: u8,
    pub has_any: bool,

    pub p237: [[f32; N_MIN]; N_CURVES],
    pub ok237: [bool; N_CURVES],

    pub p64: [[[f32; 64]; N_WIN64]; N_CURVES],
    pub ok64: [[bool; N_WIN64]; N_CURVES],

    pub p32: [[[f32; 32]; N_WIN32]; N_CURVES],
    pub ok32: [[bool; N_WIN32]; N_CURVES],
}

impl StockProfile {
    pub fn empty_boxed(ind_id: u8) -> Box<Self> {
        Box::new(Self {
            total_amt: 0.0,
            ind_id,
            liq5: 0,
            liq10: 0,
            has_any: false,
            p237: [[0.0f32; N_MIN]; N_CURVES],
            ok237: [false; N_CURVES],
            p64: [[[0.0f32; 64]; N_WIN64]; N_CURVES],
            ok64: [[false; N_WIN64]; N_CURVES],
            p32: [[[0.0f32; 32]; N_WIN32]; N_CURVES],
            ok32: [[false; N_WIN32]; N_CURVES],
        })
    }
}

fn finalize_grid<const N: usize>(
    bins: &[RawBin; N],
    out_p: &mut [[f32; N]; N_CURVES],
    out_ok: &mut [bool; N_CURVES],
) {
    let mut s_amt = 0.0f64;
    let mut s_cnt = 0.0f64;
    let mut s_amp = 0.0f64;
    let mut s_buy = 0.0f64;
    let mut s_sell = 0.0f64;
    let mut s_big = 0.0f64;

    let mut amp_raw = [0.0f64; N];
    for i in 0..N {
        let b = bins[i];
        s_amt += b.amt;
        s_cnt += b.cnt as f64;
        s_buy += b.buy;
        s_sell += b.sell;
        s_big += b.big;
        if b.cnt >= 2 && b.hi > b.lo && b.lo > 0.0 {
            let mid = 0.5 * (b.hi + b.lo);
            let a = (b.hi - b.lo) / mid;
            if a.is_finite() && a > 0.0 {
                amp_raw[i] = a;
                s_amp += a;
            }
        }
    }

    let fill_nonneg = |vals_fn: &dyn Fn(usize) -> f64, sum: f64, dst: &mut [f32; N]| -> bool {
        if !(sum > 1e-12 && sum.is_finite()) {
            return false;
        }
        let inv = 1.0 / sum;
        let mean = 1.0 / (N as f64);
        let mut var_sum = 0.0f64;
        for i in 0..N {
            let v = vals_fn(i) * inv;
            let d = v - mean;
            var_sum += d * d;
            dst[i] = v as f32;
        }
        (var_sum / (N as f64)) > EPS_VAR_F64
    };

    out_ok[0] = fill_nonneg(&|i| bins[i].amt, s_amt, &mut out_p[0]);
    out_ok[1] = fill_nonneg(&|i| bins[i].cnt as f64, s_cnt, &mut out_p[1]);
    out_ok[2] = fill_nonneg(&|i| amp_raw[i], s_amp, &mut out_p[2]);
    out_ok[3] = fill_nonneg(&|i| bins[i].buy, s_buy, &mut out_p[3]);
    out_ok[4] = fill_nonneg(&|i| bins[i].sell, s_sell, &mut out_p[4]);
    out_ok[6] = fill_nonneg(&|i| bins[i].big, s_big, &mut out_p[6]);

    let bs_sum = s_buy + s_sell;
    if bs_sum > 1e-12 && bs_sum.is_finite() {
        let inv = 1.0 / bs_sum;
        let mut mean_acc = 0.0f64;
        let mut tmp = [0.0f64; N];
        for i in 0..N {
            let v = (bins[i].buy - bins[i].sell) * inv;
            tmp[i] = v;
            mean_acc += v;
            out_p[5][i] = v as f32;
        }
        let mean = mean_acc / (N as f64);
        let mut var_sum = 0.0f64;
        for i in 0..N {
            let d = tmp[i] - mean;
            var_sum += d * d;
        }
        out_ok[5] = (var_sum / (N as f64)) > EPS_VAR_F64;
    } else {
        out_ok[5] = false;
    }
}

pub fn stream_extract_stock_profile(
    code: &str,
    date: i64,
    date_bytes: &[u8],
    ind_id: u8,
    sc: &mut Stage1Scratch,
) -> Box<StockProfile> {
    let mut prof = StockProfile::empty_boxed(ind_id);
    sc.turnovers.clear();
    sc.packed.clear();

    let mut g_full237 = [RawBin::empty(); N_MIN];
    let mut g_full64 = [RawBin::empty(); 64];
    let mut g_am64 = [RawBin::empty(); 64];
    let mut g_pm64 = [RawBin::empty(); 64];
    let mut g_mid64 = [RawBin::empty(); 64];
    let mut g_sub6 = [[RawBin::empty(); 32]; 6];
    let mut g_edgeoc = [RawBin::empty(); 32];

    let mut total_amt = 0.0f64;
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);

    let read_res = with_transaction_csv_bytes(code, date, |data| {
        let est_rows = data.len() / 90 + 32;
        if sc.turnovers.capacity() < est_rows {
            sc.turnovers.reserve(est_rows - sc.turnovers.capacity());
        }
        if sc.packed.capacity() < est_rows {
            sc.packed.reserve(est_rows - sc.packed.capacity());
        }

        let mut clock = FastDayTimeClock::new();
        let mut bcache = MonotonicBinCache::new();
        let mut pos = 0usize;
        let dlen = data.len();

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
            if line.is_empty() {
                continue;
            }

            let mut lp = 0usize;
            let f0 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if !symbol_field_matches(f0, code_bytes, code_norm) {
                continue;
            }
            if next_field(line, &mut lp).is_none() {
                continue;
            }
            let f2 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if f2 != date_bytes && parse_i64_fast(f2) != date {
                continue;
            }
            if next_field(line, &mut lp).is_none() {
                continue;
            }
            let f4 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if lp >= line.len() {
                continue;
            }
            let rel7 = match skip_n_commas(&line[lp..], 2) {
                Some(r) => r,
                None => continue,
            };
            lp += rel7;
            let f7 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if next_field(line, &mut lp).is_none() {
                continue;
            }
            let f9 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let f10 = next_field(line, &mut lp).unwrap_or(&[]);

            let flag = if f10 == b"66" {
                66
            } else if f10 == b"83" {
                83
            } else if f10 == b"32" || f10 == b"32.0" {
                continue;
            } else if f10.is_empty() {
                0
            } else {
                let fl = parse_i64_fast(f10) as i32;
                if fl == 32 {
                    continue;
                }
                fl
            };

            let exchtime_us = parse_i64_fast(f4);
            let elapsed_us = match clock.classify_elapsed(exchtime_us) {
                Some(e) => e,
                None => continue,
            };

            let price = parse_f64_onepass(f7);
            let turnover = parse_f64_onepass(f9);
            if !(turnover > 0.0 && turnover.is_finite() && price > 0.0 && price.is_finite()) {
                continue;
            }

            let pb = bcache.resolve(elapsed_us);
            g_full237[pb.m237 as usize].add_base(turnover, price, flag);
            g_full64[pb.b64 as usize].add_base(turnover, price, flag);
            if (pb.am_pm & 0x80) == 0 {
                g_am64[(pb.am_pm & 0x7F) as usize].add_base(turnover, price, flag);
            } else {
                g_pm64[(pb.am_pm & 0x7F) as usize].add_base(turnover, price, flag);
            }
            let seg = (pb.sub6 >> 5) as usize;
            let sb = (pb.sub6 & 0x1F) as usize;
            g_sub6[seg][sb].add_base(turnover, price, flag);
            if (pb.mid_edge & 0x80) == 0 {
                g_mid64[(pb.mid_edge & 0x7F) as usize].add_base(turnover, price, flag);
            } else {
                g_edgeoc[(pb.mid_edge & 0x7F) as usize].add_base(turnover, price, flag);
            }

            total_amt += turnover;
            sc.turnovers.push(turnover);
            sc.packed.push((turnover, pb));
        }

        if !sc.turnovers.is_empty() && total_amt > 0.0 && total_amt.is_finite() {
            let p75_thresh = exact_p75_f64(&mut sc.turnovers);
            for &(tv, pb) in &sc.packed {
                if tv >= p75_thresh {
                    g_full237[pb.m237 as usize].big += tv;
                    g_full64[pb.b64 as usize].big += tv;
                    if (pb.am_pm & 0x80) == 0 {
                        g_am64[(pb.am_pm & 0x7F) as usize].big += tv;
                    } else {
                        g_pm64[(pb.am_pm & 0x7F) as usize].big += tv;
                    }
                    let seg = (pb.sub6 >> 5) as usize;
                    let sb = (pb.sub6 & 0x1F) as usize;
                    g_sub6[seg][sb].big += tv;
                    if (pb.mid_edge & 0x80) == 0 {
                        g_mid64[(pb.mid_edge & 0x7F) as usize].big += tv;
                    } else {
                        g_edgeoc[(pb.mid_edge & 0x7F) as usize].big += tv;
                    }
                }
            }
        }
    });

    if read_res.is_err() || sc.turnovers.is_empty() || !(total_amt > 0.0 && total_amt.is_finite()) {
        return prof;
    }

    let mut g_full32 = [RawBin::empty(); 32];
    for i in 0..32 {
        g_full32[i] = RawBin::merge(g_full64[2 * i], g_full64[2 * i + 1]);
    }

    prof.total_amt = total_amt;
    prof.has_any = true;

    finalize_grid::<N_MIN>(&g_full237, &mut prof.p237, &mut prof.ok237);

    let grids64 = [&g_full64, &g_am64, &g_pm64, &g_mid64];
    for w in 0..N_WIN64 {
        let mut tmp_p = [[0.0f32; 64]; N_CURVES];
        let mut tmp_ok = [false; N_CURVES];
        finalize_grid::<64>(grids64[w], &mut tmp_p, &mut tmp_ok);
        for c in 0..N_CURVES {
            prof.p64[c][w] = tmp_p[c];
            prof.ok64[c][w] = tmp_ok[c];
        }
    }

    let grids32 = [
        &g_full32,
        &g_sub6[0],
        &g_sub6[1],
        &g_sub6[2],
        &g_sub6[3],
        &g_sub6[4],
        &g_sub6[5],
        &g_edgeoc,
    ];
    for w in 0..N_WIN32 {
        let mut tmp_p = [[0.0f32; 32]; N_CURVES];
        let mut tmp_ok = [false; N_CURVES];
        finalize_grid::<32>(grids32[w], &mut tmp_p, &mut tmp_ok);
        for c in 0..N_CURVES {
            prof.p32[c][w] = tmp_p[c];
            prof.ok32[c][w] = tmp_ok[c];
        }
    }

    prof
}

pub struct BgAccum<const N: usize> {
    pub mkt_sum: [f64; N],
    pub mkt_cnt: u32,
    pub ind_sum: [[f64; N]; N_IND_BUCKETS],
    pub ind_cnt: [u32; N_IND_BUCKETS],
    pub liq5_sum: [[f64; N]; N_LIQ5],
    pub liq5_cnt: [u32; N_LIQ5],
    pub liq10_sum: [[f64; N]; N_LIQ10],
    pub liq10_cnt: [u32; N_LIQ10],
}

impl<const N: usize> BgAccum<N> {
    fn new() -> Self {
        Self {
            mkt_sum: [0.0; N],
            mkt_cnt: 0,
            ind_sum: [[0.0; N]; N_IND_BUCKETS],
            ind_cnt: [0; N_IND_BUCKETS],
            liq5_sum: [[0.0; N]; N_LIQ5],
            liq5_cnt: [0; N_LIQ5],
            liq10_sum: [[0.0; N]; N_LIQ10],
            liq10_cnt: [0; N_LIQ10],
        }
    }

    fn add(&mut self, p: &[f32; N], ind_id: u8, liq5: u8, liq10: u8) {
        self.mkt_cnt += 1;
        for i in 0..N {
            self.mkt_sum[i] += p[i] as f64;
        }
        let ind = ind_id as usize;
        if ind > 0 && ind < N_IND_BUCKETS {
            self.ind_cnt[ind] += 1;
            for i in 0..N {
                self.ind_sum[ind][i] += p[i] as f64;
            }
        }
        let l5 = (liq5 as usize).min(N_LIQ5 - 1);
        self.liq5_cnt[l5] += 1;
        for i in 0..N {
            self.liq5_sum[l5][i] += p[i] as f64;
        }
        let l10 = (liq10 as usize).min(N_LIQ10 - 1);
        self.liq10_cnt[l10] += 1;
        for i in 0..N {
            self.liq10_sum[l10][i] += p[i] as f64;
        }
    }

    #[inline]
    pub fn loo_conductor(
        &self,
        tier: usize,
        p: &[f32; N],
        ind_id: u8,
        liq5: u8,
        liq10: u8,
        min_group_cnt: u32,
    ) -> Option<[f32; N]> {
        let (sum_arr, cnt) = match tier {
            0 => (&self.mkt_sum, self.mkt_cnt),
            1 => {
                let ind = ind_id as usize;
                if ind == 0 || ind >= N_IND_BUCKETS {
                    return None;
                }
                (&self.ind_sum[ind], self.ind_cnt[ind])
            }
            2 => {
                let l5 = (liq5 as usize).min(N_LIQ5 - 1);
                (&self.liq5_sum[l5], self.liq5_cnt[l5])
            }
            3 => {
                let l10 = (liq10 as usize).min(N_LIQ10 - 1);
                (&self.liq10_sum[l10], self.liq10_cnt[l10])
            }
            _ => return None,
        };
        if cnt < min_group_cnt || cnt < 2 {
            return None;
        }
        let inv = 1.0 / ((cnt - 1) as f64);
        let mut out = [0.0f32; N];
        for i in 0..N {
            out[i] = ((sum_arr[i] - (p[i] as f64)) * inv) as f32;
        }
        Some(out)
    }

    #[inline]
    pub fn excess_curve(
        &self,
        bg_idx: usize,
        p: &[f32; N],
        ind_id: u8,
        liq5: u8,
        liq10: u8,
    ) -> Option<[f32; N]> {
        if bg_idx == 0 {
            return Some(*p);
        }
        let cond = self.loo_conductor(bg_idx - 1, p, ind_id, liq5, liq10, 2)?;
        let mut out = [0.0f32; N];
        for i in 0..N {
            out[i] = p[i] - cond[i];
        }
        Some(out)
    }
}

pub struct CrossSectionBg {
    pub bg237: Vec<BgAccum<N_MIN>>,
    pub bg64: Vec<Vec<BgAccum<64>>>,
    pub bg32: Vec<Vec<BgAccum<32>>>,
}

pub fn build_cross_section_bg(profiles: &mut [Box<StockProfile>]) -> CrossSectionBg {
    let mut valid_idx: Vec<(f64, usize)> = profiles
        .iter()
        .enumerate()
        .filter(|(_, p)| p.has_any && p.total_amt > 0.0)
        .map(|(i, p)| (p.total_amt, i))
        .collect();
    valid_idx.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let nv = valid_idx.len();
    if nv > 0 {
        for (rk, &(_, sidx)) in valid_idx.iter().enumerate() {
            let q5 = ((rk * N_LIQ5) / nv).min(N_LIQ5 - 1) as u8;
            let q10 = ((rk * N_LIQ10) / nv).min(N_LIQ10 - 1) as u8;
            profiles[sidx].liq5 = q5;
            profiles[sidx].liq10 = q10;
        }
    }

    let mut bg237: Vec<BgAccum<N_MIN>> = (0..N_CURVES).map(|_| BgAccum::new()).collect();
    let mut bg64: Vec<Vec<BgAccum<64>>> = (0..N_CURVES)
        .map(|_| (0..N_WIN64).map(|_| BgAccum::new()).collect())
        .collect();
    let mut bg32: Vec<Vec<BgAccum<32>>> = (0..N_CURVES)
        .map(|_| (0..N_WIN32).map(|_| BgAccum::new()).collect())
        .collect();

    for prof in profiles.iter() {
        if !prof.has_any {
            continue;
        }
        let ind = prof.ind_id;
        let l5 = prof.liq5;
        let l10 = prof.liq10;
        for c in 0..N_CURVES {
            if prof.ok237[c] {
                bg237[c].add(&prof.p237[c], ind, l5, l10);
            }
            for w in 0..N_WIN64 {
                if prof.ok64[c][w] {
                    bg64[c][w].add(&prof.p64[c][w], ind, l5, l10);
                }
            }
            for w in 0..N_WIN32 {
                if prof.ok32[c][w] {
                    bg32[c][w].add(&prof.p32[c][w], ind, l5, l10);
                }
            }
        }
    }

    CrossSectionBg { bg237, bg64, bg32 }
}
