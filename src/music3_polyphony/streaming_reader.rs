//! AVX2 加速单趟列裁剪流式 CSV 解析核（零 `Vec<TradeRecord>` / `Vec<MarketRecord>` 分配）。
//! 底层统一委托 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes}`，
//! 100% 复刻 `read_trade_fast` / `read_market_fast` 行过滤与时间口径，带非 AVX2 标量安全回退。

use super::corpus::EPS_VAR;
use crate::fast_csv_reader::{with_market_csv_bytes, with_transaction_csv_bytes};
use std::io::Write;

pub const DAY_US: i64 = 86_400_000_000;
pub const OPEN_OFFSET_US: i64 = (9 * 3600 + 30 * 60) * 1_000_000;
pub const AUCTION_SPAN_US: i64 = 237 * 60 * 1_000_000; // 14,220,000,000 us

pub const US_900: i64 = 900 * 1_000_000;
pub const US_1800: i64 = 1800 * 1_000_000;
pub const US_5400: i64 = 5400 * 1_000_000;
pub const US_7200: i64 = 7200 * 1_000_000;
pub const US_9000: i64 = 9000 * 1_000_000;
pub const US_11700: i64 = 11700 * 1_000_000;
pub const US_13320: i64 = 13320 * 1_000_000;
pub const US_14220: i64 = 14220 * 1_000_000;
pub const US_EDGE_GAP: i64 = US_11700 - US_1800; // 9900s
pub const US_EDGE_SPAN: i64 = US_1800 + (US_14220 - US_11700); // 4320s

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

const POW10: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

#[derive(Clone, Copy)]
pub struct CompactTxEv {
    pub rel_us: i64,
    pub turnover: f64,
    pub price: f64,
    pub side: u8, // 0 = buy (66), 1 = sell (83)
}

#[derive(Clone, Copy)]
pub struct CompactMktSnap {
    pub rel_us: i64,
    pub bd5: f64,
    pub ad5: f64,
    pub bd1: f64,
    pub ad1: f64,
    pub tbid: f64,
    pub task: f64,
}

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
    fn classify_rel_us(&mut self, exchtime_us: i64) -> Option<i64> {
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
            self.aft_hi = (day_utc_sec + AFTERNOON_END_SEC) * 1_000_000 + 1;
            self.inited = true;
        }
        if self.inited && exchtime_us >= self.day_lo && exchtime_us < self.day_hi {
            if exchtime_us >= self.morn_lo && exchtime_us < self.morn_hi {
                let rel = exchtime_us - self.morn_lo;
                return if rel >= 0 && rel <= US_14220 {
                    Some(rel)
                } else {
                    None
                };
            } else if exchtime_us >= self.aft_lo && exchtime_us < self.aft_hi {
                let rel = (exchtime_us - self.aft_lo) + US_7200;
                return if rel >= 0 && rel <= US_14220 {
                    Some(rel)
                } else {
                    None
                };
            } else {
                return None;
            }
        }
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        let final_us = if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            total_us - SHIFT_US
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            total_us
        } else {
            return None;
        };
        let rel = final_us.rem_euclid(DAY_US) - OPEN_OFFSET_US;
        if rel >= 0 && rel <= US_14220 {
            Some(rel)
        } else {
            None
        }
    }
}

pub struct ProfileBuilder {
    pub full256: [f64; 256],
    pub tot_full: f64,
    pub sub64: [[f64; 64]; 6],
    pub tot_sub: [f64; 6],
}

#[derive(Default)]
pub struct CrossProfiles {
    pub full256: Option<[f64; 256]>,
    pub sub64: [Option<[f64; 64]>; 6],
}

#[inline]
pub fn has_pos_var(a: &[f64]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut s = 0.0f64;
    for i in 0..n {
        s += a[i];
    }
    let m = s / (n as f64);
    let mut v = 0.0f64;
    for i in 0..n {
        let d = a[i] - m;
        v += d * d;
    }
    v > EPS_VAR
}

#[inline]
fn finalize_l1_profile<const N: usize>(raw: &[f64; N], tot: f64) -> Option<[f64; N]> {
    if tot <= EPS_VAR || !has_pos_var(raw) {
        return None;
    }
    let inv = 1.0 / tot;
    let mut out = [0.0f64; N];
    for i in 0..N {
        out[i] = raw[i] * inv;
    }
    Some(out)
}

#[inline(always)]
fn bin_idx_u(rel_us: i64, lo_us: i64, span_us: i64, n_bins: usize) -> usize {
    let num = (rel_us - lo_us).clamp(0, span_us);
    let idx = (((num as f64) / (span_us as f64) * (n_bins as f64)).floor() as isize)
        .clamp(0, (n_bins as isize) - 1);
    idx as usize
}

impl ProfileBuilder {
    #[inline]
    pub fn new() -> Self {
        Self {
            full256: [0.0; 256],
            tot_full: 0.0,
            sub64: [[0.0; 64]; 6],
            tot_sub: [0.0; 6],
        }
    }

    #[inline(always)]
    pub fn add(&mut self, rel_us: i64, w: f64) {
        if rel_us < 0 || rel_us > US_14220 || w <= 0.0 || !w.is_finite() {
            return;
        }
        let b256 = bin_idx_u(rel_us, 0, AUCTION_SPAN_US, 256);
        self.full256[b256] += w;
        self.tot_full += w;

        if rel_us < US_7200 {
            let b = bin_idx_u(rel_us, 0, US_7200, 64);
            self.sub64[0][b] += w;
            self.tot_sub[0] += w;
        } else {
            let b = bin_idx_u(rel_us, US_7200, US_14220 - US_7200, 64);
            self.sub64[1][b] += w;
            self.tot_sub[1] += w;
        }

        if rel_us < US_1800 {
            let b = bin_idx_u(rel_us, 0, US_1800, 64);
            self.sub64[2][b] += w;
            self.tot_sub[2] += w;

            let be = bin_idx_u(rel_us, 0, US_EDGE_SPAN, 64);
            self.sub64[5][be] += w;
            self.tot_sub[5] += w;
        } else if rel_us < US_11700 {
            let b = bin_idx_u(rel_us, US_1800, US_11700 - US_1800, 64);
            self.sub64[4][b] += w;
            self.tot_sub[4] += w;
        } else {
            let b = bin_idx_u(rel_us, US_11700, US_14220 - US_11700, 64);
            self.sub64[3][b] += w;
            self.tot_sub[3] += w;

            let stitched = rel_us - US_EDGE_GAP;
            let be = bin_idx_u(stitched, 0, US_EDGE_SPAN, 64);
            self.sub64[5][be] += w;
            self.tot_sub[5] += w;
        }
    }

    pub fn finish(self) -> CrossProfiles {
        let mut sub64 = [None; 6];
        for i in 0..6 {
            sub64[i] = finalize_l1_profile(&self.sub64[i], self.tot_sub[i]);
        }
        CrossProfiles {
            full256: finalize_l1_profile(&self.full256, self.tot_full),
            sub64,
        }
    }
}

/// 流式列裁剪解析逐笔字节流（经 `crate::fast_csv_reader::with_transaction_csv_bytes`）。
pub fn stream_transaction_csv(
    code: &str,
    date: i64,
    out_evs: &mut Vec<CompactTxEv>,
) -> std::io::Result<(bool, f64, CrossProfiles)> {
    out_evs.clear();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let mut date_buf = [0u8; 24];
    let date_bytes = {
        let mut cur = std::io::Cursor::new(&mut date_buf[..]);
        let _ = write!(&mut cur, "{date}");
        let pos = cur.position() as usize;
        &date_buf[..pos]
    };

    let mut sorted = true;
    let mut tot_amt = 0.0f64;
    let mut pb = ProfileBuilder::new();

    with_transaction_csv_bytes(code, date, |data| {
        let est = data.len() / 120 + 64;
        if out_evs.capacity() < est {
            out_evs.reserve(est - out_evs.len());
        }
        let mut clock = FastDayTimeClock::new();
        let mut prev_t = i64::MIN;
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
            let f10 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };

            let side = if f10 == b"66" {
                0u8
            } else if f10 == b"83" {
                1u8
            } else if f10 == b"32" || f10 == b"32.0" || f10.is_empty() {
                continue;
            } else {
                let flg = parse_i64_fast(f10) as i32;
                if flg == 66 {
                    0u8
                } else if flg == 83 {
                    1u8
                } else {
                    continue;
                }
            };

            let exchtime_us = parse_i64_fast(f4);
            let rel = match clock.classify_rel_us(exchtime_us) {
                Some(r) => r,
                None => continue,
            };

            let turnover = parse_f64_onepass(f9);
            if !(turnover > 0.0 && turnover.is_finite()) {
                continue;
            }
            let price = parse_f64_onepass(f7);
            if !(price > 0.0 && price.is_finite()) {
                continue;
            }

            if rel < prev_t {
                sorted = false;
            }
            prev_t = rel;
            out_evs.push(CompactTxEv {
                rel_us: rel,
                turnover,
                price,
                side,
            });
            tot_amt += turnover;
            pb.add(rel, turnover);
        }
    })?;

    Ok((sorted, tot_amt, pb.finish()))
}

#[cold]
fn sum_levels_6_to_10(line: &[u8], mut lp: usize) -> (f64, f64) {
    let mut sum_ask = 0.0f64;
    let mut sum_bid = 0.0f64;
    for _ in 0..5 {
        if next_field(line, &mut lp).is_none() {
            break;
        }
        let av = match next_field(line, &mut lp) {
            Some(f) => parse_f64_onepass(f),
            None => break,
        };
        if next_field(line, &mut lp).is_none() {
            sum_ask += av;
            break;
        }
        let bv = match next_field(line, &mut lp) {
            Some(f) => parse_f64_onepass(f),
            None => {
                sum_ask += av;
                break;
            }
        };
        sum_ask += av;
        sum_bid += bv;
    }
    (sum_bid, sum_ask)
}

/// 流式列裁剪解析盘口字节流（经 `crate::fast_csv_reader::with_market_csv_bytes`）。
pub fn stream_market_csv(
    code: &str,
    date: i64,
    out_snaps: &mut Vec<CompactMktSnap>,
) -> std::io::Result<bool> {
    out_snaps.clear();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let mut date_buf = [0u8; 24];
    let date_bytes = {
        let mut cur = std::io::Cursor::new(&mut date_buf[..]);
        let _ = write!(&mut cur, "{date}");
        let pos = cur.position() as usize;
        &date_buf[..pos]
    };

    let mut sorted = true;

    with_market_csv_bytes(code, date, |data| {
        let est = data.len() / 220 + 64;
        if out_snaps.capacity() < est {
            out_snaps.reserve(est - out_snaps.len());
        }
        let mut clock = FastDayTimeClock::new();
        let mut prev_t = i64::MIN;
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
            let exchtime_us = parse_i64_fast(f4);
            let rel = match clock.classify_rel_us(exchtime_us) {
                Some(r) => r,
                None => continue,
            };

            if lp >= line.len() {
                continue;
            }
            let rel_19 = match skip_n_commas(&line[lp..], 14) {
                Some(r) => r,
                None => continue,
            };
            lp += rel_19;

            let f19 = next_field(line, &mut lp).unwrap_or(&[]);
            let f20 = next_field(line, &mut lp).unwrap_or(&[]);

            let f21 = next_field(line, &mut lp).unwrap_or(&[]);
            if f21 == b"0" || f21 == b"0.0" {
                continue;
            }
            let ask_prc1 = parse_f64_onepass(f21);
            if ask_prc1 == 0.0 {
                continue;
            }
            let f22 = next_field(line, &mut lp).unwrap_or(&[]);
            let f23 = next_field(line, &mut lp).unwrap_or(&[]);
            if f23 == b"0" || f23 == b"0.0" {
                continue;
            }
            let bid_prc1 = parse_f64_onepass(f23);
            if bid_prc1 == 0.0 {
                continue;
            }
            let f24 = next_field(line, &mut lp).unwrap_or(&[]);

            let av1 = parse_f64_onepass(f22);
            let bv1 = parse_f64_onepass(f24);

            let _ = next_field(line, &mut lp);
            let av2 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));
            let _ = next_field(line, &mut lp);
            let bv2 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));

            let _ = next_field(line, &mut lp);
            let av3 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));
            let _ = next_field(line, &mut lp);
            let bv3 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));

            let _ = next_field(line, &mut lp);
            let av4 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));
            let _ = next_field(line, &mut lp);
            let bv4 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));

            let _ = next_field(line, &mut lp);
            let av5 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));
            let _ = next_field(line, &mut lp);
            let bv5 = parse_f64_onepass(next_field(line, &mut lp).unwrap_or(&[]));

            let bd5 = 1.0 * bv1 + 0.8 * bv2 + 0.6 * bv3 + 0.4 * bv4 + 0.2 * bv5;
            let ad5 = 1.0 * av1 + 0.8 * av2 + 0.6 * av3 + 0.4 * av4 + 0.2 * av5;

            let total_ask_vol = parse_f64_onepass(f19);
            let total_bid_vol = parse_f64_onepass(f20);
            let (tbid, task) = if total_bid_vol + total_ask_vol > EPS_VAR
                && total_bid_vol.is_finite()
                && total_ask_vol.is_finite()
            {
                (total_bid_vol, total_ask_vol)
            } else {
                let (b6_10, a6_10) = sum_levels_6_to_10(line, lp);
                (
                    bv1 + bv2 + bv3 + bv4 + bv5 + b6_10,
                    av1 + av2 + av3 + av4 + av5 + a6_10,
                )
            };

            if rel < prev_t {
                sorted = false;
            }
            prev_t = rel;
            out_snaps.push(CompactMktSnap {
                rel_us: rel,
                bd5,
                ad5,
                bd1: bv1,
                ad1: av1,
                tbid,
                task,
            });
        }
    })?;

    Ok(sorted)
}
