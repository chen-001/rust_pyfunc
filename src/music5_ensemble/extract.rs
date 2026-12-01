use super::corpus::{cosine_sim_17, jsd_sim, CentroidTemplates, N_CENTROIDS, N_REAL_GENRES};
use crate::fast_csv_reader::{with_market_csv_bytes, with_transaction_csv_bytes};

pub const N_MIN: usize = 237;
pub const N_BEAT: usize = 64;
pub const N_DNA: usize = 7 * N_CENTROIDS; // 84
pub const N_PROFILES: usize = 24;
pub const N_CORE_PROFILES: usize = 12;

pub const PROFILE_NAMES: [&str; N_PROFILES] = [
    "retd",    // 0: ret_inday
    "reto30",  // 1: ret_open30
    "retc42",  // 2: ret_close42
    "lamt",    // 3: log_amt
    "ampd",    // 4: amp_day
    "oib",     // 5: tx_oib
    "txalt",   // 6: tx_alt_idx
    "obalt",   // 7: ob_alt_idx
    "sment",   // 8: smooth_entropy
    "mbeauty", // 9: music_beauty_net
    "rompref", // 10: romantic_pref
    "grvpref", // 11: groove_pref
    "retam",   // 12: ret_am
    "retpm",   // 13: ret_pm
    "retpma",  // 14: ret_pm_minus_am
    "amtpm",   // 15: amt_pm_share
    "amtc42",  // 16: amt_close42_share
    "lavgtrd", // 17: avg_trade_size_log
    "ofim",    // 18: ob_ofi_mean
    "spdm",    // 19: ob_rel_spread_mean
    "smpvi",   // 20: tx_smooth_pvi
    "medpvi",  // 21: tx_median_pvi
    "barpref", // 22: baroque_pref
    "mchchr",  // 23: march_vs_chorale
];

const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

const MORNING_START_US: i64 = MORNING_START_SEC * 1_000_000;
const MORNING_SPAN_US: i64 = 120 * 60 * 1_000_000;
const TOTAL_SPAN_US: i64 = 237 * 60 * 1_000_000; // 14_220_000_000 (exact multiple of 64!)
const MINUTE_SPAN_US: i64 = 60_000_000;
const BEAT_SPAN_US: i64 = TOTAL_SPAN_US / (N_BEAT as i64); // 222_187_500 exact!
const DAY_US: i64 = 86_400 * 1_000_000;

const ONSET_MERGE_EPS_US: i64 = 20_000; // 20 ms
const SMOOTH_W: usize = 10;
const SMOOTH_LO: f64 = -3.0;
const SMOOTH_HI: f64 = 3.0;
const MOTIF_TH: f64 = 0.35;
const EPS_VAR: f64 = 1e-18;

const POW10: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

pub struct StockRawData {
    pub amt_237: [f32; N_MIN],
    pub amt_64: [f32; N_BEAT],
    pub has_amt: bool,

    pub ret_237: [f32; N_MIN],
    pub ret_64: [f32; N_BEAT],
    pub has_ret: bool,

    pub netbuy_64: [f32; N_BEAT],
    pub has_netbuy: bool,

    pub ofi_64: [f32; N_BEAT],
    pub has_ofi: bool,

    pub spread_64: [f32; N_BEAT],
    pub has_spread: bool,

    pub volamp_64: [f32; N_BEAT],
    pub has_volamp: bool,

    pub cnt_64: [f32; N_BEAT],
    pub has_cnt: bool,

    pub dna_raw: [f32; N_DNA],
    pub dna_ch_valid: [bool; 7],

    pub profile: [f64; N_PROFILES],
}

impl Default for StockRawData {
    fn default() -> Self {
        Self {
            amt_237: [0.0; N_MIN],
            amt_64: [0.0; N_BEAT],
            has_amt: false,
            ret_237: [0.0; N_MIN],
            ret_64: [0.0; N_BEAT],
            has_ret: false,
            netbuy_64: [0.0; N_BEAT],
            has_netbuy: false,
            ofi_64: [0.0; N_BEAT],
            has_ofi: false,
            spread_64: [0.0; N_BEAT],
            has_spread: false,
            volamp_64: [0.0; N_BEAT],
            has_volamp: false,
            cnt_64: [0.0; N_BEAT],
            has_cnt: false,
            dna_raw: [f32::NAN; N_DNA],
            dna_ch_valid: [false; 7],
            profile: [f64::NAN; N_PROFILES],
        }
    }
}

/// Thread-local reusable buffers for Stage 1 extraction (zero per-stock heap allocs).
pub struct ExtractScratch {
    on_t: Vec<i64>,
    on_va: Vec<f64>,
    on_vb: Vec<f64>,
    dt: Vec<f64>,
    dom_t: Vec<i64>,
    dom_l: Vec<u8>,
    dt_dom: Vec<f64>,
    mid_chg_t: Vec<i64>,
}

impl ExtractScratch {
    pub fn new() -> Self {
        Self {
            on_t: Vec::with_capacity(32_768),
            on_va: Vec::with_capacity(32_768),
            on_vb: Vec::with_capacity(32_768),
            dt: Vec::with_capacity(32_768),
            dom_t: Vec::with_capacity(32_768),
            dom_l: Vec::with_capacity(32_768),
            dt_dom: Vec::with_capacity(32_768),
            mid_chg_t: Vec::with_capacity(4_096),
        }
    }
}

// ============================================================================
// AVX2-accelerated CSV scanning & zero-division clock (exact match to fast_csv_reader)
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
    if neg { -val } else { val }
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
        let mut i = 0usize;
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
        let r = int_part + frac / scale;
        return if neg { -r } else { r };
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
            let r = int_val as f64 + (frac_val as f64) / POW10[frac_digits];
            return if neg { -r } else { r };
        }
    }
    parse_f64_fallback(bytes)
}

/// Zero-division intraday clock: exact microsecond equivalence to fast_csv_reader + elapsed_us.
struct FastDayClock {
    inited: bool,
    day_lo: i64,
    day_hi: i64,
    morn_lo: i64,
    morn_hi: i64,
    aft_lo: i64,
    aft_hi: i64,
    cur_m: usize,
    cur_m_lo: i64,
    cur_m_hi: i64,
    cur_b: usize,
    cur_b_lo: i64,
    cur_b_hi: i64,
}

impl FastDayClock {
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
            cur_m: 0,
            cur_m_lo: i64::MAX,
            cur_m_hi: i64::MIN,
            cur_b: 0,
            cur_b_lo: i64::MAX,
            cur_b_hi: i64::MIN,
        }
    }

    #[inline(always)]
    fn classify_elapsed(&mut self, exchtime_us: i64) -> Option<i64> {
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
                let el = (exchtime_us - self.morn_lo).min(MORNING_SPAN_US - 1);
                return Some(el);
            } else if exchtime_us >= self.aft_lo && exchtime_us < self.aft_hi {
                let el = (MORNING_SPAN_US + (exchtime_us - self.aft_lo)).min(TOTAL_SPAN_US - 1);
                return Some(el);
            } else {
                return None;
            }
        }
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            let final_us = total_us - SHIFT_US;
            let day_us = final_us.rem_euclid(DAY_US);
            Some((day_us - MORNING_START_US).clamp(MORNING_SPAN_US, TOTAL_SPAN_US - 1))
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            let day_us = total_us.rem_euclid(DAY_US);
            Some((day_us - MORNING_START_US).clamp(0, MORNING_SPAN_US - 1))
        } else {
            None
        }
    }

    #[inline(always)]
    fn minute_of(&mut self, el: i64) -> usize {
        if el >= self.cur_m_lo && el < self.cur_m_hi {
            return self.cur_m;
        }
        let m = (el / MINUTE_SPAN_US) as usize;
        self.cur_m = m;
        self.cur_m_lo = (m as i64) * MINUTE_SPAN_US;
        self.cur_m_hi = self.cur_m_lo + MINUTE_SPAN_US;
        m
    }

    #[inline(always)]
    fn beat_of(&mut self, el: i64) -> usize {
        if el >= self.cur_b_lo && el < self.cur_b_hi {
            return self.cur_b;
        }
        let b = (el / BEAT_SPAN_US) as usize;
        self.cur_b = b;
        self.cur_b_lo = (b as i64) * BEAT_SPAN_US;
        self.cur_b_hi = self.cur_b_lo + BEAT_SPAN_US;
        b
    }
}

#[inline(always)]
fn bin_idx_equal(x: f64, lo: f64, hi: f64, k: usize) -> usize {
    let xc = x.clamp(lo, hi);
    let pos = ((xc - lo) / (hi - lo)) * (k as f64);
    let b = pos.floor() as isize;
    b.clamp(0, (k - 1) as isize) as usize
}

struct SortedWindow10 {
    buf: [f64; 10],
}

impl SortedWindow10 {
    #[inline]
    fn from_first_10(vals: &[f64]) -> Self {
        let mut buf = [0.0f64; 10];
        buf.copy_from_slice(&vals[..10]);
        for i in 1..10 {
            let key = buf[i];
            let mut j = i;
            while j > 0 && buf[j - 1] > key {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = key;
        }
        Self { buf }
    }

    #[inline(always)]
    fn median(&self) -> f64 {
        0.5 * (self.buf[4] + self.buf[5])
    }

    #[inline(always)]
    fn replace(&mut self, old_val: f64, new_val: f64) {
        let mut idx = 0usize;
        while idx < 9 && self.buf[idx] != old_val {
            idx += 1;
        }
        if new_val >= old_val {
            while idx < 9 && self.buf[idx + 1] < new_val {
                self.buf[idx] = self.buf[idx + 1];
                idx += 1;
            }
        } else {
            while idx > 0 && self.buf[idx - 1] > new_val {
                self.buf[idx] = self.buf[idx - 1];
                idx -= 1;
            }
        }
        self.buf[idx] = new_val;
    }
}

#[inline(always)]
fn motif_state(u: f64) -> usize {
    if u < -MOTIF_TH {
        0
    } else if u > MOTIF_TH {
        2
    } else {
        1
    }
}

fn compute_xcorr_17_b64(va: &[f64; N_BEAT], vb: &[f64; N_BEAT]) -> Option<[f64; 17]> {
    let mut ma = 0.0f64;
    let mut mb = 0.0f64;
    for i in 0..N_BEAT {
        ma += va[i];
        mb += vb[i];
    }
    ma /= N_BEAT as f64;
    mb /= N_BEAT as f64;
    let mut ssa = 0.0f64;
    let mut ssb = 0.0f64;
    for i in 0..N_BEAT {
        let da = va[i] - ma;
        let db = vb[i] - mb;
        ssa += da * da;
        ssb += db * db;
    }
    if ssa <= EPS_VAR || ssb <= EPS_VAR {
        return None;
    }
    let mut out = [0.0f64; 17];
    for idx in 0..17 {
        let lag = idx as isize - 8;
        let (a_start, b_start, len) = if lag >= 0 {
            let l = lag as usize;
            (0usize, l, N_BEAT - l)
        } else {
            let l = (-lag) as usize;
            (l, 0usize, N_BEAT - l)
        };
        let mut sa = 0.0f64;
        let mut sb = 0.0f64;
        for k in 0..len {
            sa += va[a_start + k];
            sb += vb[b_start + k];
        }
        let inv_n = 1.0 / (len as f64);
        let mua = sa * inv_n;
        let mub = sb * inv_n;
        let mut num = 0.0f64;
        let mut vaa = 0.0f64;
        let mut vbb = 0.0f64;
        for k in 0..len {
            let xa = va[a_start + k] - mua;
            let xb = vb[b_start + k] - mub;
            num += xa * xb;
            vaa += xa * xa;
            vbb += xb * xb;
        }
        let den = (vaa * vbb).sqrt();
        out[idx] = if den > 1e-12 {
            (num / den).clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    Some(out)
}

fn stream_extract_trades(
    data: &[u8],
    code_bytes: &[u8],
    code_norm: Option<&[u8]>,
    date: i64,
    date_bytes: &[u8],
    corpus: &CentroidTemplates,
    sc: &mut ExtractScratch,
    out: &mut StockRawData,
) {
    if data.is_empty() {
        return;
    }

    let mut amt_237 = [0.0f64; N_MIN];
    let mut amt_64 = [0.0f64; N_BEAT];
    let mut buy_64 = [0.0f64; N_BEAT];
    let mut sell_64 = [0.0f64; N_BEAT];
    let mut cnt_64 = [0u32; N_BEAT];
    let mut hi_64 = [f64::NEG_INFINITY; N_BEAT];
    let mut lo_64 = [f64::INFINITY; N_BEAT];

    let mut first_px_237 = [0.0f64; N_MIN];
    let mut last_px_237 = [0.0f64; N_MIN];
    let mut has_px_237 = [false; N_MIN];

    let mut first_px_64 = [0.0f64; N_BEAT];
    let mut last_px_64 = [0.0f64; N_BEAT];
    let mut has_px_64 = [false; N_BEAT];

    let mut total_amt = 0.0f64;
    let mut total_buy = 0.0f64;
    let mut total_sell = 0.0f64;
    let mut n_valid_trades = 0u32;
    let mut day_first_px = f64::NAN;
    let mut day_last_px = f64::NAN;
    let mut day_hi = f64::NEG_INFINITY;
    let mut day_lo = f64::INFINITY;

    sc.on_t.clear();
    sc.on_va.clear();
    sc.on_vb.clear();
    let mut cur_t = i64::MIN;
    let mut cur_va = 0.0f64;
    let mut cur_vb = 0.0f64;

    let mut clock = FastDayClock::new();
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
        if line.len() > code_bytes.len()
            && &line[..code_bytes.len()] == code_bytes
            && line[code_bytes.len()] == b','
        {
            lp = code_bytes.len() + 1;
        } else {
            let f0 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if !symbol_field_matches(f0, code_bytes, code_norm) {
                continue;
            }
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
        let exchtime_us = parse_i64_fast(f4);
        let el = match clock.classify_elapsed(exchtime_us) {
            Some(e) => e,
            None => continue,
        };

        if lp >= line.len() {
            continue;
        }
        let rel_7 = match skip_n_commas(&line[lp..], 2) {
            Some(r) => r,
            None => continue,
        };
        lp += rel_7;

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
            66i32
        } else if f10 == b"83" {
            83i32
        } else if f10 == b"32" || f10 == b"32.0" {
            continue;
        } else if f10.is_empty() {
            0i32
        } else {
            let fl = parse_i64_fast(f10) as i32;
            if fl == 32 {
                continue;
            }
            fl
        };

        let turnover = parse_f64_onepass(f9);
        if !(turnover > 0.0 && turnover.is_finite()) {
            continue;
        }
        let price = parse_f64_onepass(f7);
        if !(price > 0.0 && price.is_finite()) {
            continue;
        }

        let m237 = clock.minute_of(el);
        let b64 = clock.beat_of(el);

        amt_237[m237] += turnover;
        amt_64[b64] += turnover;
        cnt_64[b64] += 1;
        total_amt += turnover;
        n_valid_trades += 1;

        if flag == 66 {
            buy_64[b64] += turnover;
            total_buy += turnover;
        } else if flag == 83 {
            sell_64[b64] += turnover;
            total_sell += turnover;
        }

        if day_first_px.is_nan() {
            day_first_px = price;
        }
        day_last_px = price;
        if price > day_hi {
            day_hi = price;
        }
        if price < day_lo {
            day_lo = price;
        }

        if !has_px_237[m237] {
            first_px_237[m237] = price;
            has_px_237[m237] = true;
        }
        last_px_237[m237] = price;

        if !has_px_64[b64] {
            first_px_64[b64] = price;
            has_px_64[b64] = true;
        }
        last_px_64[b64] = price;

        if price > hi_64[b64] {
            hi_64[b64] = price;
        }
        if price < lo_64[b64] {
            lo_64[b64] = price;
        }

        if cur_t == i64::MIN {
            cur_t = el;
            cur_va = if flag == 66 { turnover } else { 0.0 };
            cur_vb = if flag == 83 { turnover } else { 0.0 };
        } else if el <= cur_t || (el - cur_t) < ONSET_MERGE_EPS_US {
            if flag == 66 {
                cur_va += turnover;
            } else if flag == 83 {
                cur_vb += turnover;
            }
        } else {
            sc.on_t.push(cur_t);
            sc.on_va.push(cur_va);
            sc.on_vb.push(cur_vb);
            cur_t = el;
            cur_va = if flag == 66 { turnover } else { 0.0 };
            cur_vb = if flag == 83 { turnover } else { 0.0 };
        }
    }
    if cur_t != i64::MIN {
        sc.on_t.push(cur_t);
        sc.on_va.push(cur_va);
        sc.on_vb.push(cur_vb);
    }

    if n_valid_trades == 0 || !(total_amt > 0.0 && total_amt.is_finite()) {
        return;
    }

    let mut active_mins = 0usize;
    let mut amt_pm_sum = 0.0f64;
    let mut amt_c42_sum = 0.0f64;
    for m in 0..N_MIN {
        if amt_237[m] > 0.0 {
            active_mins += 1;
        }
        if m >= 120 {
            amt_pm_sum += amt_237[m];
        }
        if m >= 195 {
            amt_c42_sum += amt_237[m];
        }
    }
    let inv_amt = 1.0 / total_amt;
    if active_mins >= 5 {
        for m in 0..N_MIN {
            out.amt_237[m] = (amt_237[m] * inv_amt) as f32;
        }
        for b in 0..N_BEAT {
            out.amt_64[b] = (amt_64[b] * inv_amt) as f32;
        }
        out.has_amt = true;
    }

    let mut active_cnt_beats = 0usize;
    for b in 0..N_BEAT {
        if cnt_64[b] > 0 {
            active_cnt_beats += 1;
        }
    }
    if active_cnt_beats >= 5 && n_valid_trades >= 10 {
        let inv_cnt = 1.0 / (n_valid_trades as f64);
        for b in 0..N_BEAT {
            out.cnt_64[b] = (cnt_64[b] as f64 * inv_cnt) as f32;
        }
        out.has_cnt = true;
    }

    if (total_buy + total_sell) > 0.0 && active_cnt_beats >= 5 {
        for b in 0..N_BEAT {
            out.netbuy_64[b] = ((buy_64[b] - sell_64[b]) * inv_amt) as f32;
        }
        out.has_netbuy = true;
    }

    let mut amp_64 = [0.0f64; N_BEAT];
    let mut amp_sum = 0.0f64;
    let mut active_amp_beats = 0usize;
    for b in 0..N_BEAT {
        if cnt_64[b] >= 2 && hi_64[b] > lo_64[b] && lo_64[b] > 0.0 {
            let mid = 0.5 * (hi_64[b] + lo_64[b]);
            let a = (hi_64[b] - lo_64[b]) / mid;
            if a.is_finite() && a > 0.0 {
                amp_64[b] = a;
                amp_sum += a;
                active_amp_beats += 1;
            }
        }
    }
    if amp_sum > 1e-12 && active_amp_beats >= 3 {
        let inv_amp = 1.0 / amp_sum;
        for b in 0..N_BEAT {
            out.volamp_64[b] = (amp_64[b] * inv_amp) as f32;
        }
        out.has_volamp = true;
    }

    let mut prev_c = f64::NAN;
    let mut px_at_m29 = f64::NAN;
    let mut px_at_m119 = f64::NAN;
    let mut px_at_m194 = f64::NAN;
    let mut first_pm_px = f64::NAN;
    let mut first_c42_px = f64::NAN;
    let mut has_any_ret = false;
    for m in 0..N_MIN {
        if has_px_237[m] {
            let r = if prev_c.is_nan() {
                (last_px_237[m] / first_px_237[m]).ln()
            } else {
                (last_px_237[m] / prev_c).ln()
            };
            out.ret_237[m] = if r.is_finite() { r as f32 } else { 0.0 };
            if r.abs() > 1e-12 {
                has_any_ret = true;
            }
            if m >= 120 && first_pm_px.is_nan() {
                first_pm_px = first_px_237[m];
            }
            if m >= 195 && first_c42_px.is_nan() {
                first_c42_px = first_px_237[m];
            }
            prev_c = last_px_237[m];
        } else {
            out.ret_237[m] = 0.0;
        }
        if m == 29 {
            px_at_m29 = prev_c;
        }
        if m == 119 {
            px_at_m119 = prev_c;
        }
        if m == 194 {
            px_at_m194 = prev_c;
        }
    }
    let mut prev_c64 = f64::NAN;
    for b in 0..N_BEAT {
        if has_px_64[b] {
            let r = if prev_c64.is_nan() {
                (last_px_64[b] / first_px_64[b]).ln()
            } else {
                (last_px_64[b] / prev_c64).ln()
            };
            out.ret_64[b] = if r.is_finite() { r as f32 } else { 0.0 };
            prev_c64 = last_px_64[b];
        } else {
            out.ret_64[b] = 0.0;
        }
    }
    out.has_ret = has_any_ret && active_mins >= 5;

    if day_first_px > 0.0 && day_last_px > 0.0 {
        out.profile[0] = (day_last_px / day_first_px).ln();
    }
    if day_first_px > 0.0 && px_at_m29 > 0.0 {
        out.profile[1] = (px_at_m29 / day_first_px).ln();
    }
    let c42_base = if px_at_m194 > 0.0 { px_at_m194 } else { first_c42_px };
    if c42_base > 0.0 && day_last_px > 0.0 {
        out.profile[2] = (day_last_px / c42_base).ln();
    }
    out.profile[3] = (total_amt + 1.0).ln();
    if day_hi >= day_lo && day_lo > 0.0 {
        let mid = 0.5 * (day_hi + day_lo);
        out.profile[4] = (day_hi - day_lo) / mid;
    }
    if (total_buy + total_sell) > 0.0 {
        out.profile[5] = (total_buy - total_sell) / (total_buy + total_sell);
    }
    if day_first_px > 0.0 && px_at_m119 > 0.0 {
        out.profile[12] = (px_at_m119 / day_first_px).ln();
    }
    let pm_base = if px_at_m119 > 0.0 { px_at_m119 } else { first_pm_px };
    if pm_base > 0.0 && day_last_px > 0.0 {
        out.profile[13] = (day_last_px / pm_base).ln();
    }
    if out.profile[12].is_finite() && out.profile[13].is_finite() {
        out.profile[14] = out.profile[13] - out.profile[12];
    }
    out.profile[15] = amt_pm_sum * inv_amt;
    out.profile[16] = amt_c42_sum * inv_amt;
    out.profile[17] = (total_amt / (n_valid_trades as f64) + 1.0).ln();

    // Music DNA Channels 1..3
    let n_on = sc.on_t.len();
    if n_on >= SMOOTH_W + 6 {
        sc.dt.clear();
        for k in 1..n_on {
            let d = (sc.on_t[k] - sc.on_t[k - 1]) as f64 * 1e-6;
            if d > 0.0 && d.is_finite() {
                sc.dt.push(d);
            }
        }
        let ndt = sc.dt.len();
        if ndt >= SMOOTH_W + 5 {
            let mut h_sm = [0.0f64; 16];
            let mut h_med = [0.0f64; 16];
            let mut m27 = [0.0f64; 27];
            let mut sum_abs_u = 0.0f64;
            let mut sum_abs_umed = 0.0f64;

            let mut win_sum = 0.0f64;
            for k in 0..SMOOTH_W {
                win_sum += sc.dt[k];
            }
            let mut win_med = SortedWindow10::from_first_10(&sc.dt[..SMOOTH_W]);
            let mut n_u = 0usize;
            let mut s_prev2 = 0usize;
            let mut s_prev1 = 0usize;
            let mut n_tri = 0usize;

            for i in SMOOTH_W..ndt {
                let loc_m = win_sum / (SMOOTH_W as f64);
                let loc_med = win_med.median();
                if loc_m > EPS_VAR && loc_med > EPS_VAR {
                    let u = (sc.dt[i] / loc_m).log2();
                    let u_med = (sc.dt[i] / loc_med).log2();
                    if u.is_finite() && u_med.is_finite() {
                        h_sm[bin_idx_equal(u, SMOOTH_LO, SMOOTH_HI, 16)] += 1.0;
                        h_med[bin_idx_equal(u_med, SMOOTH_LO, SMOOTH_HI, 16)] += 1.0;
                        sum_abs_u += u.abs();
                        sum_abs_umed += u_med.abs();

                        let st = motif_state(u);
                        if n_u >= 2 {
                            m27[s_prev2 * 9 + s_prev1 * 3 + st] += 1.0;
                            n_tri += 1;
                        }
                        s_prev2 = s_prev1;
                        s_prev1 = st;
                        n_u += 1;
                    }
                }
                let old_v = sc.dt[i - SMOOTH_W];
                let new_v = sc.dt[i];
                win_sum += new_v - old_v;
                win_med.replace(old_v, new_v);
            }

            if n_u >= 5 {
                let inv_u = 1.0 / (n_u as f64);
                let mut ent = 0.0f64;
                for b in 0..16 {
                    h_sm[b] *= inv_u;
                    h_med[b] *= inv_u;
                    if h_sm[b] > 0.0 {
                        ent -= h_sm[b] * h_sm[b].log2();
                    }
                }
                out.profile[8] = ent.max(0.0);
                out.profile[20] = sum_abs_u * inv_u;
                out.profile[21] = sum_abs_umed * inv_u;

                let mut sm_sims = [0.0f64; N_CENTROIDS];
                let mut med_sims = [0.0f64; N_CENTROIDS];
                for ci in 0..N_CENTROIDS {
                    let s1 = jsd_sim(&h_sm, &corpus.smooth_w10[ci]);
                    let s2 = jsd_sim(&h_med, &corpus.median_w10[ci]);
                    sm_sims[ci] = s1;
                    med_sims[ci] = s2;
                    out.dna_raw[0 * N_CENTROIDS + ci] = s1 as f32;
                    out.dna_raw[1 * N_CENTROIDS + ci] = s2 as f32;
                }
                out.dna_ch_valid[0] = true;
                out.dna_ch_valid[1] = true;

                let mut avg_sim = [0.0f64; N_CENTROIDS];
                let mut max_real = f64::NEG_INFINITY;
                let mut mean_real = 0.0f64;
                let mut max_ctrl = f64::NEG_INFINITY;
                for ci in 0..N_CENTROIDS {
                    avg_sim[ci] = 0.5 * (sm_sims[ci] + med_sims[ci]);
                    if ci < N_REAL_GENRES {
                        if avg_sim[ci] > max_real {
                            max_real = avg_sim[ci];
                        }
                        mean_real += avg_sim[ci];
                    } else if avg_sim[ci] > max_ctrl {
                        max_ctrl = avg_sim[ci];
                    }
                }
                mean_real /= N_REAL_GENRES as f64;
                out.profile[9] = max_real - max_ctrl;
                out.profile[10] = avg_sim[corpus.idx_romantic] - mean_real;
                out.profile[11] = avg_sim[corpus.idx_groove] - mean_real;
                out.profile[22] = avg_sim[corpus.idx_baroque] - mean_real;
                out.profile[23] = avg_sim[corpus.idx_march] - avg_sim[corpus.idx_chorale];

                if n_tri >= 5 {
                    let inv_tri = 1.0 / (n_tri as f64);
                    for k in 0..27 {
                        m27[k] *= inv_tri;
                    }
                    for ci in 0..N_CENTROIDS {
                        out.dna_raw[2 * N_CENTROIDS + ci] =
                            jsd_sim(&m27, &corpus.motif_27[ci]) as f32;
                    }
                    out.dna_ch_valid[2] = true;
                }
            }
        }
    }

    // Music DNA Channel 4
    sc.dom_t.clear();
    sc.dom_l.clear();
    for k in 0..n_on {
        if sc.on_va[k] > sc.on_vb[k] {
            sc.dom_t.push(sc.on_t[k]);
            sc.dom_l.push(0);
        } else if sc.on_vb[k] > sc.on_va[k] {
            sc.dom_t.push(sc.on_t[k]);
            sc.dom_l.push(1);
        }
    }
    let nd = sc.dom_l.len();
    if nd >= 15 {
        let mut na = 0usize;
        let mut n_sw = 0usize;
        let mut jt = [0.0f64; 4];
        for k in 0..nd {
            if sc.dom_l[k] == 0 {
                na += 1;
            }
            if k > 0 {
                let prev = sc.dom_l[k - 1] as usize;
                let cur = sc.dom_l[k] as usize;
                jt[prev * 2 + cur] += 1.0;
                if prev != cur {
                    n_sw += 1;
                }
            }
        }
        let pa = (na as f64) / (nd as f64);
        let pb = 1.0 - pa;
        let e_alt = 2.0 * pa * pb;
        if e_alt > 1e-9 {
            out.profile[6] = ((n_sw as f64) / ((nd - 1) as f64)) / e_alt;
        }
        let inv_jt = 1.0 / ((nd - 1) as f64);
        for v in &mut jt {
            *v *= inv_jt;
        }

        sc.dt_dom.clear();
        for k in 1..nd {
            sc.dt_dom
                .push(((sc.dom_t[k] - sc.dom_t[k - 1]) as f64 * 1e-6).max(0.0));
        }
        let ndd = sc.dt_dom.len();
        if ndd > SMOOTH_W {
            let mut cg = [0.0f64; 12];
            let mut n_cg = 0usize;
            let mut wsum = 0.0f64;
            for k in 0..SMOOTH_W {
                wsum += sc.dt_dom[k];
            }
            for j in SMOOTH_W..ndd {
                if sc.dom_l[j + 1] != sc.dom_l[j] {
                    let loc_m = wsum / (SMOOTH_W as f64);
                    if loc_m > EPS_VAR && sc.dt_dom[j] > EPS_VAR {
                        let u = (sc.dt_dom[j] / loc_m).log2();
                        if u.is_finite() {
                            cg[bin_idx_equal(u, SMOOTH_LO, SMOOTH_HI, 12)] += 1.0;
                            n_cg += 1;
                        }
                    }
                }
                wsum += sc.dt_dom[j] - sc.dt_dom[j - SMOOTH_W];
            }
            if n_cg >= 3 {
                let inv_cg = 1.0 / (n_cg as f64);
                for v in &mut cg {
                    *v *= inv_cg;
                }
                for ci in 0..N_CENTROIDS {
                    let s_cg = jsd_sim(&cg, &corpus.cross_gap_12[ci]);
                    let s_jt = jsd_sim(&jt, &corpus.joint_trans_4[ci]);
                    out.dna_raw[3 * N_CENTROIDS + ci] = (0.5 * (s_cg + s_jt)) as f32;
                }
                out.dna_ch_valid[3] = true;
            }
        }
    }

    // Music DNA Channel 5
    if let Some(xc17) = compute_xcorr_17_b64(&buy_64, &sell_64) {
        for ci in 0..N_CENTROIDS {
            let sim = cosine_sim_17(&xc17, &corpus.xcorr_17_b64[ci], corpus.xcorr_17_b64_norm[ci]);
            out.dna_raw[4 * N_CENTROIDS + ci] = sim as f32;
        }
        out.dna_ch_valid[4] = true;
    }
}

fn stream_extract_market(
    data: &[u8],
    code_bytes: &[u8],
    code_norm: Option<&[u8]>,
    date: i64,
    date_bytes: &[u8],
    corpus: &CentroidTemplates,
    sc: &mut ExtractScratch,
    out: &mut StockRawData,
) {
    if data.is_empty() {
        return;
    }

    let mut ofi_sum_64 = [0.0f64; N_BEAT];
    let mut ofi_cnt_64 = [0u32; N_BEAT];
    let mut sp_sum_64 = [0.0f64; N_BEAT];
    let mut sp_cnt_64 = [0u32; N_BEAT];

    let mut total_ofi = 0.0f64;
    let mut total_ofi_n = 0u32;
    let mut total_sp = 0.0f64;
    let mut total_sp_n = 0u32;

    let mut prev_mid = f64::NAN;
    sc.mid_chg_t.clear();
    let mut n_up = 0usize;
    let mut n_dn = 0usize;
    let mut n_sw = 0usize;
    let mut prev_dir: i8 = -1;

    let mut clock = FastDayClock::new();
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
        if line.len() > code_bytes.len()
            && &line[..code_bytes.len()] == code_bytes
            && line[code_bytes.len()] == b','
        {
            lp = code_bytes.len() + 1;
        } else {
            let f0 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if !symbol_field_matches(f0, code_bytes, code_norm) {
                continue;
            }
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
        let exchtime_us = parse_i64_fast(f4);
        let el = match clock.classify_elapsed(exchtime_us) {
            Some(e) => e,
            None => continue,
        };

        if lp >= line.len() {
            continue;
        }
        let rel_21 = match skip_n_commas(&line[lp..], 16) {
            Some(r) => r,
            None => continue,
        };
        lp += rel_21;

        let f21 = match next_field(line, &mut lp) {
            Some(f) => f,
            None => continue,
        };
        let a1 = parse_f64_onepass(f21);
        if !(a1 > 0.0 && a1.is_finite()) {
            continue;
        }
        let f22 = next_field(line, &mut lp).unwrap_or(&[]);
        let f23 = next_field(line, &mut lp).unwrap_or(&[]);
        let b1 = parse_f64_onepass(f23);
        if !(b1 > 0.0 && b1.is_finite() && a1 >= b1) {
            continue;
        }
        let f24 = next_field(line, &mut lp).unwrap_or(&[]);

        let mut av5 = 0.0f64;
        let mut bv5 = 0.0f64;
        let av1 = parse_f64_onepass(f22);
        if av1 > 0.0 && av1.is_finite() {
            av5 += av1;
        }
        let bv1 = parse_f64_onepass(f24);
        if bv1 > 0.0 && bv1.is_finite() {
            bv5 += bv1;
        }
        for _lv in 1..5 {
            if next_field(line, &mut lp).is_none() {
                break;
            }
            let av_f = next_field(line, &mut lp).unwrap_or(&[]);
            if !av_f.is_empty() {
                let av = parse_f64_onepass(av_f);
                if av > 0.0 && av.is_finite() {
                    av5 += av;
                }
            }
            if next_field(line, &mut lp).is_none() {
                break;
            }
            let bv_f = next_field(line, &mut lp).unwrap_or(&[]);
            if !bv_f.is_empty() {
                let bv = parse_f64_onepass(bv_f);
                if bv > 0.0 && bv.is_finite() {
                    bv5 += bv;
                }
            }
        }

        let mid = 0.5 * (a1 + b1);
        let rel_sp = (a1 - b1) / mid;
        let b64 = clock.beat_of(el);

        if rel_sp.is_finite() {
            sp_sum_64[b64] += rel_sp;
            sp_cnt_64[b64] += 1;
            total_sp += rel_sp;
            total_sp_n += 1;
        }

        let sum5 = bv5 + av5;
        if sum5 > 0.0 {
            let ofi = (bv5 - av5) / sum5;
            ofi_sum_64[b64] += ofi;
            ofi_cnt_64[b64] += 1;
            total_ofi += ofi;
            total_ofi_n += 1;
        }

        if prev_mid.is_nan() {
            prev_mid = mid;
        } else if (mid - prev_mid).abs() > 1e-9 {
            let dir: i8 = if mid > prev_mid { 0 } else { 1 };
            if dir == 0 {
                n_up += 1;
            } else {
                n_dn += 1;
            }
            if prev_dir >= 0 && dir != prev_dir {
                n_sw += 1;
            }
            prev_dir = dir;
            if sc.mid_chg_t.last().map_or(true, |&lt| el > lt) {
                sc.mid_chg_t.push(el);
            }
            prev_mid = mid;
        }
    }

    if total_ofi_n > 0 {
        out.profile[18] = total_ofi / (total_ofi_n as f64);
    }
    if total_sp_n > 0 {
        out.profile[19] = total_sp / (total_sp_n as f64);
    }

    let n_mid = n_up + n_dn;
    if n_mid >= 5 && n_up > 0 && n_dn > 0 {
        let pu = (n_up as f64) / (n_mid as f64);
        let pd = 1.0 - pu;
        let e_alt = 2.0 * pu * pd;
        if e_alt > 1e-9 {
            out.profile[7] = ((n_sw as f64) / ((n_mid - 1) as f64)) / e_alt;
        }
    }

    let mut ofi_active = 0usize;
    let mut ofi_vals = [f64::NAN; N_BEAT];
    for b in 0..N_BEAT {
        if ofi_cnt_64[b] > 0 {
            ofi_vals[b] = ofi_sum_64[b] / (ofi_cnt_64[b] as f64);
            ofi_active += 1;
        }
    }
    if ofi_active >= 16 {
        let first_v = ofi_vals.iter().copied().find(|v| v.is_finite()).unwrap_or(0.0);
        let mut last_v = first_v;
        for b in 0..N_BEAT {
            if ofi_vals[b].is_finite() {
                last_v = ofi_vals[b];
            } else {
                ofi_vals[b] = last_v;
            }
            out.ofi_64[b] = ofi_vals[b] as f32;
        }
        out.has_ofi = true;
    }

    let mut sp_active = 0usize;
    let mut sp_vals = [f64::NAN; N_BEAT];
    for b in 0..N_BEAT {
        if sp_cnt_64[b] > 0 {
            sp_vals[b] = sp_sum_64[b] / (sp_cnt_64[b] as f64);
            sp_active += 1;
        }
    }
    let sp_mean = out.profile[19];
    if sp_active >= 16 && sp_mean.is_finite() && sp_mean > 1e-9 {
        let first_v = sp_vals.iter().copied().find(|v| v.is_finite()).unwrap_or(sp_mean);
        let mut last_v = first_v;
        let inv_m = 1.0 / sp_mean;
        for b in 0..N_BEAT {
            if sp_vals[b].is_finite() {
                last_v = sp_vals[b];
            } else {
                sp_vals[b] = last_v;
            }
            out.spread_64[b] = (sp_vals[b] * inv_m - 1.0) as f32;
        }
        out.has_spread = true;
    }

    // Music DNA Channels 6 & 7
    let nmc = sc.mid_chg_t.len();
    if nmc >= SMOOTH_W + 6 {
        sc.dt.clear();
        for k in 1..nmc {
            let d = (sc.mid_chg_t[k] - sc.mid_chg_t[k - 1]) as f64 * 1e-6;
            if d > 0.0 && d.is_finite() {
                sc.dt.push(d);
            }
        }
        let ndt = sc.dt.len();
        if ndt >= SMOOTH_W + 5 {
            let mut h_sm = [0.0f64; 16];
            let mut h_med = [0.0f64; 16];
            let mut m9 = [0.0f64; 9];
            let mut win_sum = 0.0f64;
            for k in 0..SMOOTH_W {
                win_sum += sc.dt[k];
            }
            let mut win_med = SortedWindow10::from_first_10(&sc.dt[..SMOOTH_W]);
            let mut n_u = 0usize;
            let mut prev_st = 0usize;
            let mut n_bi = 0usize;

            for i in SMOOTH_W..ndt {
                let loc_m = win_sum / (SMOOTH_W as f64);
                let loc_med = win_med.median();
                if loc_m > EPS_VAR && loc_med > EPS_VAR {
                    let u = (sc.dt[i] / loc_m).log2();
                    let u_med = (sc.dt[i] / loc_med).log2();
                    if u.is_finite() && u_med.is_finite() {
                        h_sm[bin_idx_equal(u, SMOOTH_LO, SMOOTH_HI, 16)] += 1.0;
                        h_med[bin_idx_equal(u_med, SMOOTH_LO, SMOOTH_HI, 16)] += 1.0;
                        let st = motif_state(u);
                        if n_u >= 1 {
                            m9[prev_st * 3 + st] += 1.0;
                            n_bi += 1;
                        }
                        prev_st = st;
                        n_u += 1;
                    }
                }
                let old_v = sc.dt[i - SMOOTH_W];
                let new_v = sc.dt[i];
                win_sum += new_v - old_v;
                win_med.replace(old_v, new_v);
            }

            if n_u >= 5 && n_bi >= 4 {
                let inv_u = 1.0 / (n_u as f64);
                let inv_bi = 1.0 / (n_bi as f64);
                for b in 0..16 {
                    h_sm[b] *= inv_u;
                    h_med[b] *= inv_u;
                }
                for b in 0..9 {
                    m9[b] *= inv_bi;
                }
                for ci in 0..N_CENTROIDS {
                    let s1 = jsd_sim(&h_sm, &corpus.smooth_w10[ci]);
                    let s2 = jsd_sim(&h_med, &corpus.median_w10[ci]);
                    let s3 = jsd_sim(&m9, &corpus.motif_9[ci]);
                    out.dna_raw[5 * N_CENTROIDS + ci] = s1 as f32;
                    out.dna_raw[6 * N_CENTROIDS + ci] = (0.5 * (s2 + s3)) as f32;
                }
                out.dna_ch_valid[5] = true;
                out.dna_ch_valid[6] = true;
            }
        }
    }
}

/// Single-stock zero-copy streaming extraction via unified crate::fast_csv_reader.
pub fn extract_stock_streaming(
    code: &str,
    date: i64,
    date_bytes: &[u8],
    corpus: &CentroidTemplates,
    sc: &mut ExtractScratch,
) -> StockRawData {
    let mut out = StockRawData::default();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);

    let _ = with_transaction_csv_bytes(code, date, |bytes| {
        stream_extract_trades(
            bytes,
            code_bytes,
            code_norm,
            date,
            date_bytes,
            corpus,
            sc,
            &mut out,
        );
    });
    let _ = with_market_csv_bytes(code, date, |bytes| {
        stream_extract_market(
            bytes,
            code_bytes,
            code_norm,
            date,
            date_bytes,
            corpus,
            sc,
            &mut out,
        );
    });

    out
}
