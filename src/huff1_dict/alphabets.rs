//! 四套微观动作词典造字层（D1_trd_act, D2_trd_urg, D3_bigram, D4_ob_step）与单趟高速分箱直方图。

use crate::fast_csv_reader::{with_market_csv_bytes, with_transaction_csv_bytes};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::Mutex;

pub const N_HIST: usize = 14;
pub const N_SPECS: usize = 19;
pub const N_DYN_SPECS: usize = 12;
pub const N_WIN: usize = 48;

/// 8 个静态时段槽位：
/// 0: 09:30-10:00 (win 0..6)
/// 1: 10:00-11:30 (win 6..24)
/// 2: 13:00-13:30 (win 24..30)
/// 3: 13:30-14:30 (win 30..42)
/// 4: 14:30-14:57 (win 42..48)
/// 5: 全天 (win 0..48)
/// 6: 上半场 AM 09:30-11:30 (win 0..24)
/// 7: 下半场 PM 13:00-14:57 (win 24..48)
/// 外加 2 个状态段槽位（供跨时段稳态压异动使用）：
/// 8: 盘中稳态段 Calm（日内成交额最低的 24 个 5m 窗）
/// 9: 全天异动段 Surge（日内成交额最高的 12 个 5m 窗）
pub const N_SLOTS: usize = 10;

pub const PERIOD_NAMES_7: [&str; 7] = [
    "P_0930_1000",
    "P_1000_1130",
    "P_1300_1330",
    "P_1330_1430",
    "P_1430_1457",
    "P_fullday",
    "P_pm_minus_am",
];

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct SpecDef {
    pub dim: &'static str,
    pub param: &'static str,
    pub hist_idx: usize,
    pub k_full: usize,
    pub k_camp: usize,
    pub k_tier: usize,
    pub eps: f64,
    pub d_mid: u8,
    pub d_deep: u8,
    pub d_camp: u8,
    pub d_tier: u8,
    pub dyn_slot: Option<usize>,
}

pub const SPECS: [SpecDef; N_SPECS] = [
    // D1_trd_act (8 specs)
    SpecDef { dim: "D1_trd_act", param: "sz3loc_cnt_e6", hist_idx: 0, k_full: 18, k_camp: 9,  k_tier: 18, eps: 1e-6, d_mid: 6, d_deep: 8,  d_camp: 5, d_tier: 6, dyn_slot: Some(0) },
    SpecDef { dim: "D1_trd_act", param: "sz3loc_amt_e6", hist_idx: 1, k_full: 18, k_camp: 9,  k_tier: 18, eps: 1e-6, d_mid: 6, d_deep: 8,  d_camp: 5, d_tier: 6, dyn_slot: None },
    SpecDef { dim: "D1_trd_act", param: "sz4loc_cnt_e6", hist_idx: 2, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: Some(1) },
    SpecDef { dim: "D1_trd_act", param: "sz4loc_cnt_e4", hist_idx: 2, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-4, d_mid: 6, d_deep: 8,  d_camp: 5, d_tier: 6, dyn_slot: None },
    SpecDef { dim: "D1_trd_act", param: "sz4loc_amt_e6", hist_idx: 3, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: None },
    SpecDef { dim: "D1_trd_act", param: "sz4mkt_cnt_e6", hist_idx: 4, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: Some(2) },
    SpecDef { dim: "D1_trd_act", param: "sz4mkt_amt_e6", hist_idx: 5, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: Some(3) },
    SpecDef { dim: "D1_trd_act", param: "sz4mkt_cnt_e4", hist_idx: 4, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-4, d_mid: 6, d_deep: 8,  d_camp: 5, d_tier: 6, dyn_slot: None },
    // D2_trd_urg (4 specs)
    SpecDef { dim: "D2_trd_urg", param: "loc_cnt_e6",    hist_idx: 6, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: Some(4) },
    SpecDef { dim: "D2_trd_urg", param: "loc_cnt_e4",    hist_idx: 6, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-4, d_mid: 6, d_deep: 8,  d_camp: 5, d_tier: 6, dyn_slot: None },
    SpecDef { dim: "D2_trd_urg", param: "loc_amt_e6",    hist_idx: 7, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: Some(5) },
    SpecDef { dim: "D2_trd_urg", param: "mkt_cnt_e6",    hist_idx: 8, k_full: 24, k_camp: 12, k_tier: 24, eps: 1e-6, d_mid: 7, d_deep: 9,  d_camp: 6, d_tier: 7, dyn_slot: Some(6) },
    // D3_bigram (4 specs)
    SpecDef { dim: "D3_bigram",  param: "loc_cnt_e6",    hist_idx: 9,  k_full: 64, k_camp: 16, k_tier: 16, eps: 1e-6, d_mid: 9, d_deep: 11, d_camp: 6, d_tier: 6, dyn_slot: Some(7) },
    SpecDef { dim: "D3_bigram",  param: "loc_cnt_e4",    hist_idx: 9,  k_full: 64, k_camp: 16, k_tier: 16, eps: 1e-4, d_mid: 8, d_deep: 10, d_camp: 5, d_tier: 5, dyn_slot: Some(8) },
    SpecDef { dim: "D3_bigram",  param: "loc_amt_e6",    hist_idx: 10, k_full: 64, k_camp: 16, k_tier: 16, eps: 1e-6, d_mid: 9, d_deep: 11, d_camp: 6, d_tier: 6, dyn_slot: Some(9) },
    SpecDef { dim: "D3_bigram",  param: "mkt_cnt_e6",    hist_idx: 11, k_full: 64, k_camp: 16, k_tier: 16, eps: 1e-6, d_mid: 9, d_deep: 11, d_camp: 6, d_tier: 6, dyn_slot: None },
    // D4_ob_step (3 specs)
    SpecDef { dim: "D4_ob_step", param: "snap_cnt_e6",   hist_idx: 12, k_full: 18, k_camp: 18, k_tier: 18, eps: 1e-6, d_mid: 6, d_deep: 8,  d_camp: 6, d_tier: 6, dyn_slot: Some(10) },
    SpecDef { dim: "D4_ob_step", param: "snap_cnt_e4",   hist_idx: 12, k_full: 18, k_camp: 18, k_tier: 18, eps: 1e-4, d_mid: 5, d_deep: 7,  d_camp: 5, d_tier: 5, dyn_slot: None },
    SpecDef { dim: "D4_ob_step", param: "snap_vol_e6",   hist_idx: 13, k_full: 18, k_camp: 18, k_tier: 18, eps: 1e-6, d_mid: 6, d_deep: 8,  d_camp: 6, d_tier: 6, dyn_slot: Some(11) },
];

pub const DYN_SPEC_INDICES: [usize; N_DYN_SPECS] = [0, 2, 5, 6, 8, 10, 11, 12, 13, 14, 16, 18];

pub fn symbol_label(spec: &SpecDef, sym: usize) -> String {
    match spec.dim {
        "D1_trd_act" => {
            let n_sz = spec.k_full / 6;
            let dir = if sym / (3 * n_sz) == 0 { "主买" } else { "主卖" };
            let rem = sym % (3 * n_sz);
            let ps = match rem / n_sz {
                0 => "跳跌",
                1 => "平价",
                _ => "跳涨",
            };
            let sz = rem % n_sz;
            format!("{}_{}_额档{}", dir, ps, sz + 1)
        }
        "D2_trd_urg" => {
            let dir = if sym / 12 == 0 { "主买" } else { "主卖" };
            let rem = sym % 12;
            let urg = rem / 3;
            let spd = match rem % 3 {
                0 => "同戳极快",
                1 => "中速跟单",
                _ => "慢速间隔",
            };
            format!("{}_迫切Q{}_{}", dir, urg + 1, spd)
        }
        "D3_bigram" => {
            let s0 = sym / 8;
            let s1 = sym % 8;
            let dec = |s: usize| -> String {
                let d = if (s >> 2) == 0 { "买" } else { "卖" };
                let j = if ((s >> 1) & 1) == 0 { "平" } else { "跳" };
                let z = if (s & 1) == 0 { "小" } else { "大" };
                format!("{}{}{}", d, j, z)
            };
            format!("{}->{}", dec(s0), dec(s1))
        }
        "D4_ob_step" => {
            let b_step = match sym / 6 {
                0 => "买一减",
                1 => "买一平",
                _ => "买一增",
            };
            let rem = sym % 6;
            let a_step = match rem / 2 {
                0 => "卖一减",
                1 => "卖一平",
                _ => "卖一增",
            };
            let sp = if rem % 2 == 0 { "紧价差1分" } else { "宽价差" };
            format!("{}_{}_{}", b_step, a_step, sp)
        }
        _ => format!("sym_{}", sym),
    }
}

#[inline(always)]
fn cmp_f32(a: &f32, b: &f32) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

#[inline(always)]
fn q_idx(n: usize, q: f32) -> usize {
    (((n - 1) as f32 * q).round() as usize).min(n - 1)
}

/// 线性时间局部选择分位数（走 select_nth_unstable_by，严禁反复全排序）
#[inline]
pub fn quantile_mut_f32(buf: &mut [f32], q: f32) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return buf[0];
    }
    let idx = q_idx(n, q);
    buf.select_nth_unstable_by(idx, cmp_f32);
    buf[idx]
}

/// 分层局部选择 [q25, q50, q75]：先选 q50，再在左右半区选 q25 / q75，总工作量减半且逐位等价。
#[inline]
fn quantiles_3_mut_f32(buf: &mut [f32]) -> [f32; 3] {
    let n = buf.len();
    if n == 0 {
        return [0.0; 3];
    }
    if n == 1 {
        return [buf[0]; 3];
    }
    let i25 = q_idx(n, 0.25);
    let i50 = q_idx(n, 0.50);
    let i75 = q_idx(n, 0.75);
    buf.select_nth_unstable_by(i50, cmp_f32);
    let v50 = buf[i50];
    if i25 < i50 {
        buf[..i50].select_nth_unstable_by(i25, cmp_f32);
    }
    let v25 = buf[i25];
    if i75 > i50 {
        buf[i50 + 1..].select_nth_unstable_by(i75 - (i50 + 1), cmp_f32);
    }
    let v75 = buf[i75];
    [v25, v50, v75]
}

/// 分层局部选择 ([q33, q67], [q25, q50, q75])，减少重复全数组划分。
#[inline]
fn quantiles_5_mut_f32(buf: &mut [f32]) -> ([f32; 2], [f32; 3]) {
    let n = buf.len();
    if n == 0 {
        return ([0.0; 2], [0.0; 3]);
    }
    if n == 1 {
        let v = buf[0];
        return ([v, v], [v, v, v]);
    }
    let i25 = q_idx(n, 0.25);
    let i33 = q_idx(n, 0.33333334);
    let i50 = q_idx(n, 0.50);
    let i67 = q_idx(n, 0.6666667);
    let i75 = q_idx(n, 0.75);

    buf.select_nth_unstable_by(i50, cmp_f32);
    let v50 = buf[i50];
    if i33 < i50 {
        buf[..i50].select_nth_unstable_by(i33, cmp_f32);
    }
    let v33 = buf[i33];
    if i25 < i33 {
        buf[..i33].select_nth_unstable_by(i25, cmp_f32);
    }
    let v25 = buf[i25];
    if i67 > i50 {
        buf[i50 + 1..].select_nth_unstable_by(i67 - (i50 + 1), cmp_f32);
    }
    let v67 = buf[i67];
    if i75 > i67 {
        buf[i67 + 1..].select_nth_unstable_by(i75 - (i67 + 1), cmp_f32);
    }
    let v75 = buf[i75];
    ([v33, v67], [v25, v50, v75])
}

/// 分层局部选择 [q50, q70]
#[inline]
fn quantiles_50_70_mut_f32(buf: &mut [f32]) -> (f32, f32) {
    let n = buf.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (buf[0], buf[0]);
    }
    let i50 = q_idx(n, 0.50);
    let i70 = q_idx(n, 0.70);
    buf.select_nth_unstable_by(i50, cmp_f32);
    let v50 = buf[i50];
    if i70 > i50 {
        buf[i50 + 1..].select_nth_unstable_by(i70 - (i50 + 1), cmp_f32);
    }
    let v70 = buf[i70];
    (v50, v70)
}

#[inline(always)]
fn win_of_record_fallback(time_us: i64, raw_sec: u32) -> usize {
    let tod_us = time_us.rem_euclid(86_400_000_000);
    let rel_us = (tod_us - 34_200_000_000).max(0);
    let w = (rel_us / 300_000_000) as usize;
    if raw_sec <= 41_400 {
        w.min(23)
    } else {
        w.max(24).min(47)
    }
}

#[inline(always)]
fn sub_period_of_win(w: usize) -> usize {
    if w < 6 {
        0
    } else if w < 24 {
        1
    } else if w < 30 {
        2
    } else if w < 42 {
        3
    } else {
        4
    }
}

// ============================================================================
// AVX2 加速单趟流式 CSV 解析核（列裁剪、零中间 TradeRecord/MarketRecord 分配，带非 AVX2 标量安全回退）
// ============================================================================

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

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

/// 跳过 `n` 个逗号，返回第 `n` 个逗号之后的下标（供 market_data / transaction 批量跳过无用列）。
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

/// 单趟 `f64` 解析：对常规 <=15 位整数与小数走纯 u64 累加 + POW10 查表，与原 `parse_f64_fast` 逐位一致。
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

/// 日内时间窗口快速判定器（消除每行 2 次 64 位整数除法，与原公式微秒级完全等价）。
struct FastDayTimeClock {
    inited: bool,
    day_lo: i64,
    day_hi: i64,
    morn_lo: i64,
    morn_hi: i64,
    aft_lo: i64,
    aft_hi: i64,
    cur_w: usize,
    cur_w_lo: i64,
    cur_w_hi: i64,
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
            cur_w: 0,
            cur_w_lo: i64::MAX,
            cur_w_hi: i64::MIN,
        }
    }

    #[inline(always)]
    fn classify(&mut self, exchtime_us: i64) -> Option<(i64, bool, usize)> {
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
                let w = if exchtime_us >= self.cur_w_lo && exchtime_us < self.cur_w_hi {
                    self.cur_w
                } else {
                    let w = (((exchtime_us - self.morn_lo) / 300_000_000) as usize).min(23);
                    self.cur_w = w;
                    self.cur_w_lo = self.morn_lo + (w as i64) * 300_000_000;
                    self.cur_w_hi = if w == 23 {
                        self.morn_hi
                    } else {
                        self.cur_w_lo + 300_000_000
                    };
                    w
                };
                return Some((final_us, false, w));
            } else if exchtime_us >= self.aft_lo && exchtime_us < self.aft_hi {
                let final_us = exchtime_us + OFFSET_US - SHIFT_US;
                let w = if exchtime_us >= self.cur_w_lo && exchtime_us < self.cur_w_hi {
                    self.cur_w
                } else {
                    let w = (24 + ((exchtime_us - self.aft_lo) / 300_000_000) as usize).min(47);
                    self.cur_w = w;
                    self.cur_w_lo = self.aft_lo + ((w - 24) as i64) * 300_000_000;
                    self.cur_w_hi = if w == 47 {
                        self.aft_hi
                    } else {
                        self.cur_w_lo + 300_000_000
                    };
                    w
                };
                return Some((final_us, true, w));
            } else {
                return None;
            }
        }
        // Fallback for non-standard dates / negative timestamps
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            let final_us = total_us - SHIFT_US;
            let w = win_of_record_fallback(final_us, day_offset as u32);
            Some((final_us, true, w))
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            let w = win_of_record_fallback(total_us, day_offset as u32);
            Some((total_us, false, w))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct CompactMktSnap {
    turnover: f64,
    ask_prc1: f64,
    ask_vol1: f64,
    bid_prc1: f64,
    bid_vol1: f64,
    win: u8,
    is_afternoon: u8,
}

/// Stage 1 线程私有工作缓冲（配合 `rayon::map_init` 在单日 Stage 1 内零重分配复用，阶段结束立即 Drop 释放）。
pub struct Stage1Scratch {
    mk_snaps: Vec<CompactMktSnap>,
    snap_flows: Vec<f32>,
    buf_t: Vec<f32>,
    buf_urg: Vec<f32>,
    buf_pos_dt: Vec<f32>,
    big_vec: Vec<f32>,
}

impl Stage1Scratch {
    pub fn new_preallocated() -> Self {
        let mut buf_t = vec![0.0f32; 524_288];
        buf_t.clear();
        let mut buf_urg = vec![0.0f32; 524_288];
        buf_urg.clear();
        let mut buf_pos_dt = vec![0.0f32; 262_144];
        buf_pos_dt.clear();
        let mut big_vec = vec![0.0f32; 262_144];
        big_vec.clear();
        let mk_snaps = Vec::with_capacity(8_192);
        let mut snap_flows = vec![0.0f32; 8_192];
        snap_flows.clear();
        Self {
            mk_snaps,
            snap_flows,
            buf_t,
            buf_urg,
            buf_pos_dt,
            big_vec,
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct CompactTrade {
    pub turnover: f32,
    pub urg: f32,
    pub dt_us: f32,
    /// bit 0: is_sell (0=buy 66, 1=sell 83)
    /// bits 1..3: pstep (0=down, 1=flat, 2=up)
    /// bit 3: session_reset (1 if first trade of morning or first trade after lunch)
    pub flags: u8,
    pub win: u8,
    pub _pad: u16,
}

#[derive(Clone, Copy, Default)]
pub struct TradeSliceRef {
    pub slab_id: u16,
    pub chunk_id: u16,
    pub start: u32,
    pub len: u32,
}

#[derive(Clone, Copy)]
pub struct D4SlotRef {
    pub slab_id: u16,
    pub idx: u32,
}

impl D4SlotRef {
    pub const EMPTY: Self = Self {
        slab_id: 0,
        idx: u32::MAX,
    };
}

pub struct D4Compact {
    pub win_cnt: [[f64; 18]; N_WIN],
    pub win_vol: [[f64; 18]; N_WIN],
    pub win_n: [u32; N_WIN],
    pub win_flow: [f64; N_WIN],
    pub camp_cnt: [[[f64; 18]; 2]; 8],
    pub camp_vol: [[[f64; 18]; 2]; 8],
    pub camp_n: [[u32; 2]; 8],
    pub tier_cnt: [[[f64; 18]; 2]; 8],
    pub tier_vol: [[[f64; 18]; 2]; 8],
    pub tier_n: [[u32; 2]; 8],
}

static EMPTY_D4: D4Compact = D4Compact {
    win_cnt: [[0.0; 18]; N_WIN],
    win_vol: [[0.0; 18]; N_WIN],
    win_n: [0; N_WIN],
    win_flow: [0.0; N_WIN],
    camp_cnt: [[[0.0; 18]; 2]; 8],
    camp_vol: [[[0.0; 18]; 2]; 8],
    camp_n: [[0; 2]; 8],
    tier_cnt: [[[0.0; 18]; 2]; 8],
    tier_vol: [[[0.0; 18]; 2]; 8],
    tier_n: [[0; 2]; 8],
};

impl D4Compact {
    /// 直接在堆尾部原地零初始化 `D4Compact`，避免在 2MB worker 线程栈上构造 23.2KB 临时结构体。
    #[inline]
    fn push_zeroed(vec: &mut Vec<D4Compact>) -> usize {
        let idx = vec.len();
        vec.reserve(1);
        // SAFETY: `D4Compact` 全由 `f64`/`u32` 基础标量数组组成，全零字节完全等价于 `0.0`/`0`。
        unsafe {
            let dst = vec.as_mut_ptr().add(idx);
            std::ptr::write_bytes(dst, 0, 1);
            vec.set_len(idx + 1);
        }
        idx
    }
}

const SLAB_CHUNK_CAP: usize = 3_000_000; // 48 MiB per thread chunk（50 线程时与沙箱完全一致）

struct ThreadSlab {
    chunks: Vec<Vec<CompactTrade>>,
    cur_chunk: usize,
    d4s: Vec<D4Compact>,
}

pub struct Stage1Arena {
    slabs: Vec<Mutex<ThreadSlab>>,
}

pub struct Stage1ArenaFrozen {
    chunks: Vec<Vec<Vec<CompactTrade>>>,
    d4s: Vec<Vec<D4Compact>>,
}

impl Stage1Arena {
    /// 预分配并并行 pre-fault 各线程私有逐笔/盘口 slab，彻底消除 Stage 1 期间数万次 malloc/page-fault 争抢。
    pub fn new(n_threads: usize, full_market: bool) -> Self {
        let n_t = n_threads.max(1);
        let init_cap = if full_market {
            (150_000_000 / n_t).clamp(524_288, SLAB_CHUNK_CAP)
        } else {
            262_144
        };
        let init_d4_cap = if full_market {
            (7_000 / n_t).clamp(16, 256)
        } else {
            2
        };
        let slabs: Vec<Mutex<ThreadSlab>> = (0..n_t)
            .into_par_iter()
            .map(|_| {
                let mut ch = vec![CompactTrade::default(); init_cap];
                ch.clear();
                let mut d4s = Vec::with_capacity(init_d4_cap);
                if full_market {
                    // 堆上零触碰预留页表，零栈占用
                    unsafe {
                        std::ptr::write_bytes(d4s.as_mut_ptr(), 0, init_d4_cap);
                    }
                }
                Mutex::new(ThreadSlab {
                    chunks: vec![ch],
                    cur_chunk: 0,
                    d4s,
                })
            })
            .collect();
        Self { slabs }
    }

    pub fn freeze(self) -> Stage1ArenaFrozen {
        let mut chunks = Vec::with_capacity(self.slabs.len());
        let mut d4s = Vec::with_capacity(self.slabs.len());
        for m in self.slabs {
            let s = m.into_inner().expect("slab mutex poisoned");
            chunks.push(s.chunks);
            d4s.push(s.d4s);
        }
        Stage1ArenaFrozen { chunks, d4s }
    }
}

impl Stage1ArenaFrozen {
    #[inline(always)]
    pub fn trades(&self, r: TradeSliceRef) -> &[CompactTrade] {
        if r.len == 0 {
            &[]
        } else {
            let ch = &self.chunks[r.slab_id as usize][r.chunk_id as usize];
            &ch[r.start as usize..(r.start as usize + r.len as usize)]
        }
    }

    #[inline(always)]
    pub fn d4(&self, r: D4SlotRef) -> &D4Compact {
        if r.idx == u32::MAX {
            &EMPTY_D4
        } else {
            &self.d4s[r.slab_id as usize][r.idx as usize]
        }
    }
}

pub struct CompactStockRaw {
    pub code: String,
    pub trade_ref: TradeSliceRef,
    pub d4_ref: D4SlotRef,
    pub win_trd_flow: [f64; N_WIN],
    // 个股局部逐笔分位点
    pub t_q33: f32,
    pub t_q67: f32,
    pub t_q25: f32,
    pub t_q50: f32,
    pub t_q70: f32,
    pub t_q75: f32,
    pub big_sub3: [f32; 2],
    pub sml_sub3: [f32; 2],
    pub big_sub4: [f32; 3],
    pub sml_sub4: [f32; 3],
    pub urg_q: [f32; 3],
    pub pos_dt_med: f32,
    // 全市场分位数素描（最多 256 点）
    pub sketch_turnover: Vec<f32>,
    pub sketch_urg: Vec<f32>,
    pub sketch_pos_dt: Vec<f32>,
    pub n_mkt_snaps: u32,
    // 个股风格控制与圈层分组特征
    pub total_amt: f64,
    pub avg_price: f64,
    pub n_trades: u32,
    pub intra_vol: f64,
    pub tight_ratio: f64,
}

#[derive(Clone, Copy, Default)]
pub struct MarketThresholds {
    pub t_q25: f32,
    pub t_q50: f32,
    pub t_q70: f32,
    pub t_q75: f32,
    pub big_sub4: [f32; 3],
    pub sml_sub4: [f32; 3],
    pub urg_q: [f32; 3],
    pub pos_dt_med: f32,
}

/// 第 1 阶段（单股并行）：通过主库统一字节流入口单趟流式解析逐笔与盘口 CSV，
/// 跳过无用列与撤单行，复用线程私有缓冲消除 malloc 与缺页，直接产出紧凑中间态。
pub fn build_compact_stock_streaming(
    code: &str,
    date: i64,
    arena: &Stage1Arena,
    sc: &mut Stage1Scratch,
) -> Option<CompactStockRaw> {
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let mut date_buf = [0u8; 24];
    let date_bytes = {
        use std::io::Write;
        let mut cur = std::io::Cursor::new(&mut date_buf[..]);
        let _ = write!(&mut cur, "{}", date);
        let pos = cur.position() as usize;
        &date_buf[..pos]
    };

    // ---------- 1. 流式解析盘口 CSV 并压缩为 D4 直方图 ----------
    sc.mk_snaps.clear();
    sc.snap_flows.clear();
    let mut mkt_last_prc = 0.0f64;
    let mut has_mk_file = false;

    let _ = with_market_csv_bytes(code, date, |data| {
        has_mk_file = true;
        let mut clock = FastDayTimeClock::new();
        let mut last_prc_slice: &[u8] = &[];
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
            // col 0: symbol
            let f0 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if !symbol_field_matches(f0, code_bytes, code_norm) {
                continue;
            }
            // skip col 1 (datetime)
            if next_field(line, &mut lp).is_none() {
                continue;
            }
            // col 2: date
            let f2 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            if f2 != date_bytes && parse_i64_fast(f2) != date {
                continue;
            }
            // skip col 3 (time)
            if next_field(line, &mut lp).is_none() {
                continue;
            }
            // col 4: exchtime
            let f4 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let exchtime_us = parse_i64_fast(f4);
            let (_, is_aft, win) = match clock.classify(exchtime_us) {
                Some(t) => t,
                None => continue,
            };
            // skip col 5 (localtime)
            if next_field(line, &mut lp).is_none() {
                continue;
            }
            // col 6: last_prc (延迟到文件末尾只解析最后一条有效记录)
            let f6 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            // 跳过 cols 7..=14 (8 个逗号)
            if lp >= line.len() {
                continue;
            }
            let rel_15 = match skip_n_commas(&line[lp..], 8) {
                Some(r) => r,
                None => continue,
            };
            lp += rel_15;
            // col 15: turnover
            let f15 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            // 跳过 cols 16..=20 (5 个逗号)
            if lp >= line.len() {
                continue;
            }
            let rel_21 = match skip_n_commas(&line[lp..], 5) {
                Some(r) => r,
                None => continue,
            };
            lp += rel_21;
            // col 21: ask_prc1, col 22: ask_vol1, col 23: bid_prc1, col 24: bid_vol1
            let f21 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let ask_prc1 = parse_f64_onepass(f21);
            if ask_prc1 == 0.0 {
                continue;
            }
            let f22 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let f23 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let bid_prc1 = parse_f64_onepass(f23);
            if bid_prc1 == 0.0 {
                continue;
            }
            let f24 = next_field(line, &mut lp).unwrap_or(&[]);

            let turnover = parse_f64_onepass(f15);
            let ask_vol1 = parse_f64_onepass(f22);
            let bid_vol1 = parse_f64_onepass(f24);
            let is_aft_u8 = is_aft as u8;

            if let Some(prev) = sc.mk_snaps.last() {
                let same_sess = !(prev.is_afternoon == 0 && is_aft_u8 != 0);
                let d_amt = if same_sess {
                    (turnover - prev.turnover).max(0.0) as f32
                } else {
                    0.0
                };
                sc.snap_flows.push(d_amt);
            }

            sc.mk_snaps.push(CompactMktSnap {
                turnover,
                ask_prc1,
                ask_vol1,
                bid_prc1,
                bid_vol1,
                win: win as u8,
                is_afternoon: is_aft_u8,
            });
            last_prc_slice = f6;
        }
        if !last_prc_slice.is_empty() {
            mkt_last_prc = parse_f64_onepass(last_prc_slice);
        }
    });

    let tid = rayon::current_thread_index().unwrap_or(0) % arena.slabs.len();
    let mut tight_cnt = 0u32;
    let mut n_mkt_snaps = 0u32;
    let mut mkt_total_amt = 0.0f64;

    let d4_ref = if sc.mk_snaps.len() >= 2 {
        let (flow_q50, flow_q70) = quantiles_50_70_mut_f32(&mut sc.snap_flows);
        mkt_total_amt =
            (sc.mk_snaps.last().unwrap().turnover - sc.mk_snaps[0].turnover).max(0.0);

        let mut slab = arena.slabs[tid].lock().expect("slab lock");
        let d4_idx = D4Compact::push_zeroed(&mut slab.d4s);
        let d4 = &mut slab.d4s[d4_idx];

        let snaps = &sc.mk_snaps;
        for i in 1..snaps.len() {
            let prev = &snaps[i - 1];
            let cur = &snaps[i];
            if prev.is_afternoon == 0 && cur.is_afternoon != 0 {
                continue;
            }
            let w = cur.win as usize;
            let sp = sub_period_of_win(w);

            let db = if cur.bid_prc1 > prev.bid_prc1 + 1e-6 {
                2usize
            } else if cur.bid_prc1 < prev.bid_prc1 - 1e-6 {
                0usize
            } else if cur.bid_vol1 > prev.bid_vol1 + 1e-6 {
                2usize
            } else if cur.bid_vol1 < prev.bid_vol1 - 1e-6 {
                0usize
            } else {
                1usize
            };

            let da = if cur.ask_prc1 < prev.ask_prc1 - 1e-6 {
                2usize
            } else if cur.ask_prc1 > prev.ask_prc1 + 1e-6 {
                0usize
            } else if cur.ask_vol1 > prev.ask_vol1 + 1e-6 {
                2usize
            } else if cur.ask_vol1 < prev.ask_vol1 - 1e-6 {
                0usize
            } else {
                1usize
            };

            let is_tight = (cur.ask_prc1 - cur.bid_prc1) <= 0.015;
            if is_tight {
                tight_cnt += 1;
            }
            n_mkt_snaps += 1;
            let sp_bit = if is_tight { 0usize } else { 1usize };
            let sym = db * 6 + da * 2 + sp_bit;

            let liq_w = (cur.bid_vol1 + cur.ask_vol1).max(1.0);
            let d_amt = (cur.turnover - prev.turnover).max(0.0);

            d4.win_cnt[w][sym] += 1.0;
            d4.win_vol[w][sym] += liq_w;
            d4.win_n[w] += 1;
            d4.win_flow[w] += d_amt;

            let (camp, sym_role) = if cur.bid_vol1 >= cur.ask_vol1 {
                (0usize, sym)
            } else {
                (1usize, da * 6 + db * 2 + sp_bit)
            };
            d4.camp_cnt[sp][camp][sym_role] += 1.0;
            d4.camp_vol[sp][camp][sym_role] += liq_w;
            d4.camp_n[sp][camp] += 1;

            let d_amt_f32 = d_amt as f32;
            if d_amt_f32 > flow_q70 {
                d4.tier_cnt[sp][0][sym] += 1.0;
                d4.tier_vol[sp][0][sym] += liq_w;
                d4.tier_n[sp][0] += 1;
            } else if d_amt_f32 <= flow_q50 {
                d4.tier_cnt[sp][1][sym] += 1.0;
                d4.tier_vol[sp][1][sym] += liq_w;
                d4.tier_n[sp][1] += 1;
            }
        }

        for c in 0..2 {
            d4.camp_n[6][c] = d4.camp_n[0][c] + d4.camp_n[1][c];
            d4.camp_n[7][c] = d4.camp_n[2][c] + d4.camp_n[3][c] + d4.camp_n[4][c];
            d4.camp_n[5][c] = d4.camp_n[6][c] + d4.camp_n[7][c];
            d4.tier_n[6][c] = d4.tier_n[0][c] + d4.tier_n[1][c];
            d4.tier_n[7][c] = d4.tier_n[2][c] + d4.tier_n[3][c] + d4.tier_n[4][c];
            d4.tier_n[5][c] = d4.tier_n[6][c] + d4.tier_n[7][c];
            for s in 0..18 {
                let am_cc = d4.camp_cnt[0][c][s] + d4.camp_cnt[1][c][s];
                let pm_cc = d4.camp_cnt[2][c][s] + d4.camp_cnt[3][c][s] + d4.camp_cnt[4][c][s];
                d4.camp_cnt[6][c][s] = am_cc;
                d4.camp_cnt[7][c][s] = pm_cc;
                d4.camp_cnt[5][c][s] = am_cc + pm_cc;

                let am_cv = d4.camp_vol[0][c][s] + d4.camp_vol[1][c][s];
                let pm_cv = d4.camp_vol[2][c][s] + d4.camp_vol[3][c][s] + d4.camp_vol[4][c][s];
                d4.camp_vol[6][c][s] = am_cv;
                d4.camp_vol[7][c][s] = pm_cv;
                d4.camp_vol[5][c][s] = am_cv + pm_cv;

                let am_tc = d4.tier_cnt[0][c][s] + d4.tier_cnt[1][c][s];
                let pm_tc = d4.tier_cnt[2][c][s] + d4.tier_cnt[3][c][s] + d4.tier_cnt[4][c][s];
                d4.tier_cnt[6][c][s] = am_tc;
                d4.tier_cnt[7][c][s] = pm_tc;
                d4.tier_cnt[5][c][s] = am_tc + pm_tc;

                let am_tv = d4.tier_vol[0][c][s] + d4.tier_vol[1][c][s];
                let pm_tv = d4.tier_vol[2][c][s] + d4.tier_vol[3][c][s] + d4.tier_vol[4][c][s];
                d4.tier_vol[6][c][s] = am_tv;
                d4.tier_vol[7][c][s] = pm_tv;
                d4.tier_vol[5][c][s] = am_tv + pm_tv;
            }
        }

        D4SlotRef {
            slab_id: tid as u16,
            idx: d4_idx as u32,
        }
    } else {
        D4SlotRef::EMPTY
    };

    // ---------- 2. 流式解析逐笔 CSV 直接写入预分配线程 slab（零 clone / 零逐股 malloc） ----------
    sc.buf_t.clear();
    sc.buf_urg.clear();
    sc.buf_pos_dt.clear();

    let mut total_amt = 0.0f64;
    let mut total_vol = 0.0f64;
    let mut win_last_prc = [f64::NAN; N_WIN];
    let mut win_trd_flow = [0.0f64; N_WIN];
    let mut has_tr_file = false;
    let mut trade_ref = TradeSliceRef::default();
    let mut sketch_turnover = Vec::new();
    let mut sketch_urg = Vec::new();
    let mut sketch_pos_dt = Vec::new();

    let _ = with_transaction_csv_bytes(code, date, |data| {
        has_tr_file = true;
        let est_rows = data.len() / 80 + 64;
        if sc.buf_t.capacity() < est_rows {
            sc.buf_t.reserve(est_rows);
        }
        if sc.buf_urg.capacity() < est_rows {
            sc.buf_urg.reserve(est_rows);
        }
        if sc.buf_pos_dt.capacity() < est_rows / 2 + 16 {
            sc.buf_pos_dt.reserve(est_rows / 2 + 16);
        }

        let mut slab = arena.slabs[tid].lock().expect("slab lock");
        let mut cur_ch_idx = slab.cur_chunk;
        if slab.chunks[cur_ch_idx].capacity() - slab.chunks[cur_ch_idx].len() < est_rows {
            cur_ch_idx += 1;
            if cur_ch_idx >= slab.chunks.len() {
                let new_cap = SLAB_CHUNK_CAP.max(est_rows);
                slab.chunks.push(Vec::with_capacity(new_cap));
            }
            slab.cur_chunk = cur_ch_idx;
        }
        let mut start_idx = slab.chunks[cur_ch_idx].len();

        let mut clock = FastDayTimeClock::new();
        let mut prev_price = 0.0f64;
        let mut prev_us = 0i64;
        let mut prev_is_aft = false;
        let mut has_prev = false;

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
            let f8 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let f9 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };
            let f10 = match next_field(line, &mut lp) {
                Some(f) => f,
                None => continue,
            };

            let is_sell = if f10 == b"66" {
                0u8
            } else if f10 == b"83" {
                1u8
            } else if f10 == b"32" || f10.is_empty() {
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
            let (time_us, is_aft, w) = match clock.classify(exchtime_us) {
                Some(t) => t,
                None => continue,
            };

            let price = parse_f64_onepass(f7);
            let turnover = parse_f64_onepass(f9);
            if !turnover.is_finite() || !price.is_finite() || price <= 0.0 {
                continue;
            }
            let volume = parse_f64_onepass(f8);

            let (ask_order, bid_order) = if lp < line.len() {
                if let Some(rel_13) = skip_n_commas(&line[lp..], 2) {
                    lp += rel_13;
                    let f13 = next_field(line, &mut lp).unwrap_or(&[]);
                    let f14 = next_field(line, &mut lp).unwrap_or(&[]);
                    (parse_i64_fast(f13), parse_i64_fast(f14))
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };

            let session_reset = !has_prev || (!prev_is_aft && is_aft);
            let pstep = if session_reset {
                1u8
            } else {
                let dp = price - prev_price;
                if dp > 1e-6 {
                    2u8
                } else if dp < -1e-6 {
                    0u8
                } else {
                    1u8
                }
            };
            let dt_us = if session_reset {
                0.0f32
            } else {
                (time_us - prev_us).max(0) as f32
            };
            let urg = (bid_order - ask_order).unsigned_abs() as f32;
            let tv_pos = turnover.max(0.0);
            let tv = tv_pos as f32;
            let rst_bit = if session_reset { 8u8 } else { 0u8 };

            // 极端合成短行兜底：若当前 chunk 意外满，则迁入新 chunk 保持单股连续切片
            if slab.chunks[cur_ch_idx].len() == slab.chunks[cur_ch_idx].capacity() {
                let cur_len = slab.chunks[cur_ch_idx].len() - start_idx;
                let mut new_ch = Vec::with_capacity(SLAB_CHUNK_CAP.max(cur_len * 2 + 1024));
                new_ch.extend_from_slice(&slab.chunks[cur_ch_idx][start_idx..]);
                slab.chunks[cur_ch_idx].truncate(start_idx);
                slab.chunks.push(new_ch);
                cur_ch_idx = slab.chunks.len() - 1;
                slab.cur_chunk = cur_ch_idx;
                start_idx = 0;
            }

            slab.chunks[cur_ch_idx].push(CompactTrade {
                turnover: tv,
                urg,
                dt_us,
                flags: is_sell | (pstep << 1) | rst_bit,
                win: w as u8,
                _pad: 0,
            });
            sc.buf_t.push(tv);
            sc.buf_urg.push(urg);
            if dt_us > 0.0 {
                sc.buf_pos_dt.push(dt_us);
            }
            total_amt += tv_pos;
            total_vol += volume.max(0.0);
            win_last_prc[w] = price;
            win_trd_flow[w] += tv as f64;

            prev_price = price;
            prev_us = time_us;
            prev_is_aft = is_aft;
            has_prev = true;
        }

        let tr_len = slab.chunks[cur_ch_idx].len() - start_idx;
        trade_ref = TradeSliceRef {
            slab_id: tid as u16,
            chunk_id: cur_ch_idx as u16,
            start: start_idx as u32,
            len: tr_len as u32,
        };
        if tr_len > 0 {
            let slice = &slab.chunks[cur_ch_idx][start_idx..start_idx + tr_len];
            let step = (tr_len / 256).max(1);
            let cap = tr_len / step + 1;
            sketch_turnover.reserve(cap);
            sketch_urg.reserve(cap);
            sketch_pos_dt.reserve(cap);
            let mut idx = 0usize;
            while idx < tr_len {
                let t = &slice[idx];
                sketch_turnover.push(t.turnover);
                sketch_urg.push(t.urg);
                if t.dt_us > 0.0 {
                    sketch_pos_dt.push(t.dt_us);
                }
                idx += step;
            }
        }
    });

    let n_trades = trade_ref.len;
    if (!has_tr_file && !has_mk_file) || (n_trades == 0 && n_mkt_snaps == 0) {
        return None;
    }

    // 个股分层局部选择分位点（零大临时数组堆分配，与逐次调用 quantile_mut_f32 100% 逐位一致）
    let (t_q33, t_q67, t_q25, t_q50, t_q70, t_q75, big_sub3, big_sub4, sml_sub3, sml_sub4) = {
        let n = sc.buf_t.len();
        if n == 0 {
            (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                [0.0; 2],
                [0.0; 3],
                [0.0; 2],
                [0.0; 3],
            )
        } else if n == 1 {
            let v = sc.buf_t[0];
            (
                v,
                v,
                v,
                v,
                v,
                v,
                [0.0; 2],
                [0.0; 3],
                [v, v],
                [v, v, v],
            )
        } else {
            let i25 = q_idx(n, 0.25);
            let i33 = q_idx(n, 0.33333334);
            let i50 = q_idx(n, 0.50);
            let i67 = q_idx(n, 0.6666667);
            let i70 = q_idx(n, 0.70);
            let i75 = q_idx(n, 0.75);

            sc.buf_t.select_nth_unstable_by(i50, cmp_f32);
            let t_q50 = sc.buf_t[i50];
            if i33 < i50 {
                sc.buf_t[..i50].select_nth_unstable_by(i33, cmp_f32);
            }
            let t_q33 = sc.buf_t[i33];
            if i25 < i33 {
                sc.buf_t[..i33].select_nth_unstable_by(i25, cmp_f32);
            }
            let t_q25 = sc.buf_t[i25];
            if i70 > i50 {
                sc.buf_t[i50 + 1..].select_nth_unstable_by(i70 - (i50 + 1), cmp_f32);
            }
            let t_q70 = sc.buf_t[i70];
            if i67 > i50 && i67 < i70 {
                sc.buf_t[i50 + 1..i70].select_nth_unstable_by(i67 - (i50 + 1), cmp_f32);
            }
            let t_q67 = sc.buf_t[i67];
            if i75 > i70 {
                sc.buf_t[i70 + 1..].select_nth_unstable_by(i75 - (i70 + 1), cmp_f32);
            }
            let t_q75 = sc.buf_t[i75];

            // 大单子集 (> t_q70) 只存在于 buf_t[i70 + 1..]
            sc.big_vec.clear();
            for &v in &sc.buf_t[i70 + 1..] {
                if v > t_q70 {
                    sc.big_vec.push(v);
                }
            }
            let (big_sub3, big_sub4) = quantiles_5_mut_f32(&mut sc.big_vec);

            // 小单子集 (<= t_q50)：buf_t[..=i50] 全满足，再原地并入右侧等于 t_q50 的元素
            let upper = if t_q67 > t_q50 {
                i67
            } else if t_q70 > t_q50 {
                i70
            } else if t_q75 > t_q50 {
                i75
            } else {
                n
            };
            let mut sml_len = i50 + 1;
            for k in (i50 + 1)..upper {
                let v = sc.buf_t[k];
                if v <= t_q50 {
                    sc.buf_t[sml_len] = v;
                    sml_len += 1;
                }
            }
            let (sml_sub3, sml_sub4) = quantiles_5_mut_f32(&mut sc.buf_t[..sml_len]);

            (
                t_q33, t_q67, t_q25, t_q50, t_q70, t_q75, big_sub3, big_sub4, sml_sub3, sml_sub4,
            )
        }
    };

    let urg_q = quantiles_3_mut_f32(&mut sc.buf_urg);
    let pos_dt_med = quantile_mut_f32(&mut sc.buf_pos_dt, 0.50);

    // 日内 5m 已实现波动率
    let mut rv_sq = 0.0f64;
    let mut rv_n = 0u32;
    let mut last_p = f64::NAN;
    for w in 0..N_WIN {
        let p = win_last_prc[w];
        if p.is_finite() && p > 0.0 {
            if last_p.is_finite() && last_p > 0.0 {
                let r = (p / last_p).ln();
                rv_sq += r * r;
                rv_n += 1;
            }
            last_p = p;
        }
    }
    let intra_vol = if rv_n >= 2 { rv_sq.sqrt() } else { f64::NAN };
    let tight_ratio = if n_mkt_snaps > 0 {
        tight_cnt as f64 / n_mkt_snaps as f64
    } else {
        f64::NAN
    };
    let final_amt = if total_amt > 0.0 {
        total_amt
    } else {
        mkt_total_amt
    };
    let avg_price = if total_vol > 0.0 {
        total_amt / total_vol
    } else if mkt_last_prc > 0.0 {
        mkt_last_prc
    } else {
        f64::NAN
    };

    Some(CompactStockRaw {
        code: code.to_string(),
        trade_ref,
        d4_ref,
        win_trd_flow,
        t_q33,
        t_q67,
        t_q25,
        t_q50,
        t_q70,
        t_q75,
        big_sub3,
        sml_sub3,
        big_sub4,
        sml_sub4,
        urg_q,
        pos_dt_med,
        sketch_turnover,
        sketch_urg,
        sketch_pos_dt,
        n_mkt_snaps,
        total_amt: final_amt,
        avg_price,
        n_trades,
        intra_vol,
        tight_ratio,
    })
}

pub fn compute_market_thresholds(stocks: &[CompactStockRaw]) -> MarketThresholds {
    let total_t: usize = stocks.iter().map(|s| s.sketch_turnover.len()).sum();
    let total_u: usize = stocks.iter().map(|s| s.sketch_urg.len()).sum();
    let total_dt: usize = stocks.iter().map(|s| s.sketch_pos_dt.len()).sum();
    let mut all_t = Vec::with_capacity(total_t);
    let mut all_u = Vec::with_capacity(total_u);
    let mut all_dt = Vec::with_capacity(total_dt);
    for s in stocks {
        all_t.extend_from_slice(&s.sketch_turnover);
        all_u.extend_from_slice(&s.sketch_urg);
        all_dt.extend_from_slice(&s.sketch_pos_dt);
    }

    let ((t_q25, t_q50, t_q70, t_q75, big_sub4, sml_sub4), (urg_q, pos_dt_med)) = rayon::join(
        || {
            let n = all_t.len();
            if n == 0 {
                return (0.0, 0.0, 0.0, 0.0, [0.0; 3], [0.0; 3]);
            }
            if n == 1 {
                let v = all_t[0];
                return (v, v, v, v, [0.0; 3], [v; 3]);
            }
            let i25 = q_idx(n, 0.25);
            let i50 = q_idx(n, 0.50);
            let i70 = q_idx(n, 0.70);
            let i75 = q_idx(n, 0.75);
            all_t.select_nth_unstable_by(i50, cmp_f32);
            let t_q50 = all_t[i50];
            if i25 < i50 {
                all_t[..i50].select_nth_unstable_by(i25, cmp_f32);
            }
            let t_q25 = all_t[i25];
            if i70 > i50 {
                all_t[i50 + 1..].select_nth_unstable_by(i70 - (i50 + 1), cmp_f32);
            }
            let t_q70 = all_t[i70];
            if i75 > i70 {
                all_t[i70 + 1..].select_nth_unstable_by(i75 - (i70 + 1), cmp_f32);
            }
            let t_q75 = all_t[i75];

            let mut big_t: Vec<f32> = all_t[i70 + 1..].iter().copied().filter(|&v| v > t_q70).collect();
            let upper = if t_q70 > t_q50 {
                i70
            } else if t_q75 > t_q50 {
                i75
            } else {
                n
            };
            let mut sml_len = i50 + 1;
            for k in (i50 + 1)..upper {
                let v = all_t[k];
                if v <= t_q50 {
                    all_t[sml_len] = v;
                    sml_len += 1;
                }
            }
            let (big_sub4, sml_sub4) = rayon::join(
                || quantiles_3_mut_f32(&mut big_t),
                || quantiles_3_mut_f32(&mut all_t[..sml_len]),
            );
            (t_q25, t_q50, t_q70, t_q75, big_sub4, sml_sub4)
        },
        || {
            rayon::join(
                || quantiles_3_mut_f32(&mut all_u),
                || quantile_mut_f32(&mut all_dt, 0.50),
            )
        },
    );

    MarketThresholds {
        t_q25,
        t_q50,
        t_q70,
        t_q75,
        big_sub4,
        sml_sub4,
        urg_q,
        pos_dt_med,
    }
}

pub const K_FULL: [usize; N_HIST] = [18, 18, 24, 24, 24, 24, 24, 24, 24, 64, 64, 64, 18, 18];
pub const K_CAMP: [usize; N_HIST] = [9, 9, 12, 12, 12, 12, 12, 12, 12, 16, 16, 16, 18, 18];
pub const K_TIER: [usize; N_HIST] = [18, 18, 24, 24, 24, 24, 24, 24, 24, 16, 16, 16, 18, 18];

const SLOT_H_OFF: [usize; N_HIST] = [0, 18, 36, 60, 84, 108, 132, 156, 180, 204, 268, 332, 396, 414];
const SLOT_ROW_STRIDE: usize = 432;

const WIN_H_OFF: [usize; N_HIST] = [
    0,
    usize::MAX,
    18,
    usize::MAX,
    42,
    66,
    90,
    114,
    138,
    162,
    226,
    usize::MAX,
    290,
    308,
];
const WIN_ROW_STRIDE: usize = 326;
pub const NON_DYN_WIN_STRIDE: usize = 106; // h=1 (0..18), h=3 (18..42), h=11 (42..106)

const CAMP_H_OFF: [usize; N_HIST] = [0, 9, 18, 30, 42, 54, 66, 78, 90, 102, 118, 134, 150, 168];
const CAMP_ROW_STRIDE: usize = 186;

const TIER_H_OFF: [usize; N_HIST] = [0, 18, 36, 60, 84, 108, 132, 156, 180, 204, 220, 236, 252, 270];
const TIER_ROW_STRIDE: usize = 288;

const OFF_SLOT: usize = 0;
const OFF_WIN: usize = OFF_SLOT + N_SLOTS * SLOT_ROW_STRIDE; // 4320
const OFF_CAMP: usize = OFF_WIN + N_WIN * WIN_ROW_STRIDE; // 19968
const OFF_TIER: usize = OFF_CAMP + 8 * 2 * CAMP_ROW_STRIDE; // 22944
const TOTAL_HIST_F64: usize = OFF_TIER + 8 * 2 * TIER_ROW_STRIDE; // 27552 (220.4 KB vs 491 KB)

/// 单股全维度紧凑直方图（单块连续 220KB 堆缓冲，[w][h][sym] 布局高度契合 L1 cache）
pub struct StockHistograms {
    pub code: String,
    pub total_amt: f64,
    pub avg_price: f64,
    pub n_trades: u32,
    pub n_mkt_snaps: u32,
    pub intra_vol: f64,
    pub tight_ratio: f64,
    pub amt_decile: usize,
    pub prc_decile: usize,
    pub cohort25: usize,
    hist_buf: Box<[f64]>,
    pub slot_counts: [[u32; N_SLOTS]; N_HIST],
    pub win_counts: [[u32; N_WIN]; N_HIST],
    pub camp_counts: [[[u32; 2]; 8]; N_HIST],
    pub tier_counts: [[[u32; 2]; 8]; N_HIST],
}

impl StockHistograms {
    #[inline(always)]
    pub fn slot_hist(&self, h: usize, slot: usize) -> &[f64] {
        let base = OFF_SLOT + slot * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
        &self.hist_buf[base..base + K_FULL[h]]
    }

    #[inline(always)]
    pub fn win_hist(&self, h: usize, w: usize) -> &[f64] {
        let base = OFF_WIN + w * WIN_ROW_STRIDE + WIN_H_OFF[h];
        &self.hist_buf[base..base + K_FULL[h]]
    }

    #[inline(always)]
    pub fn camp_hist(&self, h: usize, slot: usize, c: usize) -> &[f64] {
        let base = OFF_CAMP + (slot * 2 + c) * CAMP_ROW_STRIDE + CAMP_H_OFF[h];
        &self.hist_buf[base..base + K_CAMP[h]]
    }

    #[inline(always)]
    pub fn tier_hist(&self, h: usize, slot: usize, c: usize) -> &[f64] {
        let base = OFF_TIER + (slot * 2 + c) * TIER_ROW_STRIDE + TIER_H_OFF[h];
        &self.hist_buf[base..base + K_TIER[h]]
    }
}

#[inline(always)]
fn bin3(v: f32, q0: f32, q1: f32) -> usize {
    if v <= q0 {
        0
    } else if v <= q1 {
        1
    } else {
        2
    }
}

#[inline(always)]
fn bin4(v: f32, q: &[f32; 3]) -> usize {
    if v <= q[0] {
        0
    } else if v <= q[1] {
        1
    } else if v <= q[2] {
        2
    } else {
        3
    }
}

#[inline(always)]
fn spd_bin(dt_us: f32, med_pos: f32) -> usize {
    if dt_us <= 0.0 {
        0
    } else if dt_us <= med_pos {
        1
    } else {
        2
    }
}

/// 第 2 阶段（单股并行，L1 缓存友好单趟扫描）：汇总全部 14 套紧凑直方图。
pub fn build_stock_histograms(
    raw: CompactStockRaw,
    arena: &Stage1ArenaFrozen,
    mkt_th: &MarketThresholds,
    nd_win: &mut Vec<f64>,
) -> StockHistograms {
    let trades = arena.trades(raw.trade_ref);
    let d4 = arena.d4(raw.d4_ref);

    let mut hist_buf = vec![0.0f64; TOTAL_HIST_F64].into_boxed_slice();
    let mut slot_counts = [[0u32; N_SLOTS]; N_HIST];
    let mut win_counts = [[0u32; N_WIN]; N_HIST];
    let mut camp_counts = [[[0u32; 2]; 8]; N_HIST];
    let mut tier_counts = [[[0u32; 2]; 8]; N_HIST];

    // 先确定每个窗口的成交额以划分稳态段（Calm 24 窗）与异动段（Surge 12 窗）
    let win_trd_flow = &raw.win_trd_flow;
    let mut win_order: [usize; N_WIN] = [0; N_WIN];
    for w in 0..N_WIN {
        win_order[w] = w;
    }
    win_order.sort_by(|&a, &b| {
        let fa = if !trades.is_empty() {
            win_trd_flow[a]
        } else {
            d4.win_flow[a]
        };
        let fb = if !trades.is_empty() {
            win_trd_flow[b]
        } else {
            d4.win_flow[b]
        };
        fa.partial_cmp(&fb)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut win_regime = [0u8; N_WIN]; // 1 = Calm, 2 = Surge
    for r in 0..24 {
        win_regime[win_order[r]] = 1;
    }
    for r in 36..N_WIN {
        win_regime[win_order[r]] = 2;
    }

    // ---------- 搬入 D4 (hist 12, 13) ----------
    for w in 0..N_WIN {
        let n = d4.win_n[w];
        if n == 0 {
            continue;
        }
        win_counts[12][w] = n;
        win_counts[13][w] = n;
        let sp = sub_period_of_win(w);
        let reg = win_regime[w];

        let w12 = OFF_WIN + w * WIN_ROW_STRIDE + WIN_H_OFF[12];
        let w13 = OFF_WIN + w * WIN_ROW_STRIDE + WIN_H_OFF[13];
        hist_buf[w12..w12 + 18].copy_from_slice(&d4.win_cnt[w]);
        hist_buf[w13..w13 + 18].copy_from_slice(&d4.win_vol[w]);

        let s12_sp = OFF_SLOT + sp * SLOT_ROW_STRIDE + SLOT_H_OFF[12];
        let s13_sp = OFF_SLOT + sp * SLOT_ROW_STRIDE + SLOT_H_OFF[13];
        for s in 0..18 {
            hist_buf[s12_sp + s] += d4.win_cnt[w][s];
            hist_buf[s13_sp + s] += d4.win_vol[w][s];
        }
        slot_counts[12][sp] += n;
        slot_counts[13][sp] += n;

        if reg == 1 {
            let s12_8 = OFF_SLOT + 8 * SLOT_ROW_STRIDE + SLOT_H_OFF[12];
            let s13_8 = OFF_SLOT + 8 * SLOT_ROW_STRIDE + SLOT_H_OFF[13];
            for s in 0..18 {
                hist_buf[s12_8 + s] += d4.win_cnt[w][s];
                hist_buf[s13_8 + s] += d4.win_vol[w][s];
            }
            slot_counts[12][8] += n;
            slot_counts[13][8] += n;
        } else if reg == 2 {
            let s12_9 = OFF_SLOT + 9 * SLOT_ROW_STRIDE + SLOT_H_OFF[12];
            let s13_9 = OFF_SLOT + 9 * SLOT_ROW_STRIDE + SLOT_H_OFF[13];
            for s in 0..18 {
                hist_buf[s12_9 + s] += d4.win_cnt[w][s];
                hist_buf[s13_9 + s] += d4.win_vol[w][s];
            }
            slot_counts[12][9] += n;
            slot_counts[13][9] += n;
        }
    }
    for slot in 0..8 {
        for c in 0..2 {
            camp_counts[12][slot][c] = d4.camp_n[slot][c];
            camp_counts[13][slot][c] = d4.camp_n[slot][c];
            tier_counts[12][slot][c] = d4.tier_n[slot][c];
            tier_counts[13][slot][c] = d4.tier_n[slot][c];
            let c12 = OFF_CAMP + (slot * 2 + c) * CAMP_ROW_STRIDE + CAMP_H_OFF[12];
            let c13 = OFF_CAMP + (slot * 2 + c) * CAMP_ROW_STRIDE + CAMP_H_OFF[13];
            hist_buf[c12..c12 + 18].copy_from_slice(&d4.camp_cnt[slot][c]);
            hist_buf[c13..c13 + 18].copy_from_slice(&d4.camp_vol[slot][c]);
            let t12 = OFF_TIER + (slot * 2 + c) * TIER_ROW_STRIDE + TIER_H_OFF[12];
            let t13 = OFF_TIER + (slot * 2 + c) * TIER_ROW_STRIDE + TIER_H_OFF[13];
            hist_buf[t12..t12 + 18].copy_from_slice(&d4.tier_cnt[slot][c]);
            hist_buf[t13..t13 + 18].copy_from_slice(&d4.tier_vol[slot][c]);
        }
    }

    // ---------- 单趟扫描逐笔填充 D1 (0..6), D2 (6..9), D3 (9..12) ----------
    // 热点循环内 camp/tier 仅写互斥子时段 slot = sp (0..5)，循环外一次合并 AM(6)/PM(7)/全天(5)
    if nd_win.len() < N_WIN * NON_DYN_WIN_STRIDE {
        nd_win.resize(N_WIN * NON_DYN_WIN_STRIDE, 0.0);
    } else {
        nd_win[..N_WIN * NON_DYN_WIN_STRIDE].fill(0.0);
    }

    let loc_q4 = [raw.t_q25, raw.t_q50, raw.t_q75];
    let mkt_q4 = [mkt_th.t_q25, mkt_th.t_q50, mkt_th.t_q75];

    let mut win_n_trd = [0u32; N_WIN];
    let mut win_n_bg = [0u32; N_WIN];
    let mut camp_n_trd = [[0u32; 2]; 5];
    let mut camp_n_bg = [[0u32; 2]; 5];
    let mut tier_n_loc = [[0u32; 2]; 5];
    let mut tier_n_mkt = [[0u32; 2]; 5];
    let mut tier_n_bg_loc = [[0u32; 2]; 5];
    let mut tier_n_bg_mkt = [[0u32; 2]; 5];

    let mut prev_s8_loc = 0usize;
    let mut prev_s8_mkt = 0usize;
    let mut prev_tv = 0.0f64;
    let mut prev_camp4_loc = [Option::<usize>::None; 2];
    let mut prev_camp4_mkt = [Option::<usize>::None; 2];
    let mut prev_camp_tv = [0.0f64; 2];

    for t in trades {
        let w = t.win as usize;
        let sp = sub_period_of_win(w);

        let is_sell = (t.flags & 1) as usize;
        let pstep = ((t.flags >> 1) & 3) as usize;
        let session_reset = (t.flags & 8) != 0;
        if session_reset {
            prev_camp4_loc = [None, None];
            prev_camp4_mkt = [None, None];
        }

        let tv = t.turnover;
        let tv_f64 = tv as f64;
        let pstep_role = if is_sell == 0 { pstep } else { 2 - pstep };

        let w_base = OFF_WIN + w * WIN_ROW_STRIDE;
        let nd_base = w * NON_DYN_WIN_STRIDE;
        let c_base = OFF_CAMP + (sp * 2 + is_sell) * CAMP_ROW_STRIDE;

        // ---- D1 (hist 0..6) ----
        let sz3_l = bin3(tv, raw.t_q33, raw.t_q67);
        let sz4_l = bin4(tv, &loc_q4);
        let sz4_m = bin4(tv, &mkt_q4);

        let sym_d1_3l = is_sell * 9 + pstep * 3 + sz3_l;
        let sym_d1_4l = is_sell * 12 + pstep * 4 + sz4_l;
        let sym_d1_4m = is_sell * 12 + pstep * 4 + sz4_m;

        hist_buf[w_base + WIN_H_OFF[0] + sym_d1_3l] += 1.0;
        nd_win[nd_base + sym_d1_3l] += tv_f64; // h=1
        hist_buf[w_base + WIN_H_OFF[2] + sym_d1_4l] += 1.0;
        nd_win[nd_base + 18 + sym_d1_4l] += tv_f64; // h=3
        hist_buf[w_base + WIN_H_OFF[4] + sym_d1_4m] += 1.0;
        hist_buf[w_base + WIN_H_OFF[5] + sym_d1_4m] += tv_f64;
        win_n_trd[w] += 1;

        let c_d1_3l = pstep_role * 3 + sz3_l;
        let c_d1_4l = pstep_role * 4 + sz4_l;
        let c_d1_4m = pstep_role * 4 + sz4_m;
        hist_buf[c_base + CAMP_H_OFF[0] + c_d1_3l] += 1.0;
        hist_buf[c_base + CAMP_H_OFF[1] + c_d1_3l] += tv_f64;
        hist_buf[c_base + CAMP_H_OFF[2] + c_d1_4l] += 1.0;
        hist_buf[c_base + CAMP_H_OFF[3] + c_d1_4l] += tv_f64;
        hist_buf[c_base + CAMP_H_OFF[4] + c_d1_4m] += 1.0;
        hist_buf[c_base + CAMP_H_OFF[5] + c_d1_4m] += tv_f64;
        camp_n_trd[sp][is_sell] += 1;

        // D1/D2 大小单阶层
        let tier_loc = if tv > raw.t_q70 {
            Some((
                0usize,
                bin3(tv, raw.big_sub3[0], raw.big_sub3[1]),
                bin4(tv, &raw.big_sub4),
            ))
        } else if tv <= raw.t_q50 {
            Some((
                1usize,
                bin3(tv, raw.sml_sub3[0], raw.sml_sub3[1]),
                bin4(tv, &raw.sml_sub4),
            ))
        } else {
            None
        };
        let tier_mkt = if tv > mkt_th.t_q70 {
            Some((0usize, bin4(tv, &mkt_th.big_sub4)))
        } else if tv <= mkt_th.t_q50 {
            Some((1usize, bin4(tv, &mkt_th.sml_sub4)))
        } else {
            None
        };

        // ---- D2 (hist 6..9) ----
        let urg_l = bin4(t.urg, &raw.urg_q);
        let spd_l = spd_bin(t.dt_us, raw.pos_dt_med);
        let urg_m = bin4(t.urg, &mkt_th.urg_q);
        let spd_m = spd_bin(t.dt_us, mkt_th.pos_dt_med);

        let sym_d2_l = is_sell * 12 + urg_l * 3 + spd_l;
        let sym_d2_m = is_sell * 12 + urg_m * 3 + spd_m;
        hist_buf[w_base + WIN_H_OFF[6] + sym_d2_l] += 1.0;
        hist_buf[w_base + WIN_H_OFF[7] + sym_d2_l] += tv_f64;
        hist_buf[w_base + WIN_H_OFF[8] + sym_d2_m] += 1.0;

        let c_d2_l = urg_l * 3 + spd_l;
        let c_d2_m = urg_m * 3 + spd_m;
        hist_buf[c_base + CAMP_H_OFF[6] + c_d2_l] += 1.0;
        hist_buf[c_base + CAMP_H_OFF[7] + c_d2_l] += tv_f64;
        hist_buf[c_base + CAMP_H_OFF[8] + c_d2_m] += 1.0;

        if let Some((tr, sub3, sub4)) = tier_loc {
            let s3 = is_sell * 9 + pstep * 3 + sub3;
            let s4 = is_sell * 12 + pstep * 4 + sub4;
            let t_base = OFF_TIER + (sp * 2 + tr) * TIER_ROW_STRIDE;
            hist_buf[t_base + TIER_H_OFF[0] + s3] += 1.0;
            hist_buf[t_base + TIER_H_OFF[1] + s3] += tv_f64;
            hist_buf[t_base + TIER_H_OFF[2] + s4] += 1.0;
            hist_buf[t_base + TIER_H_OFF[3] + s4] += tv_f64;
            hist_buf[t_base + TIER_H_OFF[6] + sym_d2_l] += 1.0;
            hist_buf[t_base + TIER_H_OFF[7] + sym_d2_l] += tv_f64;
            tier_n_loc[sp][tr] += 1;
        }
        if let Some((tr, sub4)) = tier_mkt {
            let s4 = is_sell * 12 + pstep * 4 + sub4;
            let t_base = OFF_TIER + (sp * 2 + tr) * TIER_ROW_STRIDE;
            hist_buf[t_base + TIER_H_OFF[4] + s4] += 1.0;
            hist_buf[t_base + TIER_H_OFF[5] + s4] += tv_f64;
            hist_buf[t_base + TIER_H_OFF[8] + sym_d2_m] += 1.0;
            tier_n_mkt[sp][tr] += 1;
        }

        // ---- D3 bigram (hist 9..12) ----
        let is_jump = if pstep != 1 { 1usize } else { 0usize };
        let is_big_l = if tv > raw.t_q50 { 1usize } else { 0usize };
        let is_big_m = if tv > mkt_th.t_q50 { 1usize } else { 0usize };
        let s8_l = (is_sell << 2) | (is_jump << 1) | is_big_l;
        let s8_m = (is_sell << 2) | (is_jump << 1) | is_big_m;
        let s4_dir_jmp = (is_sell << 1) | is_jump;
        let c4_l = (is_jump << 1) | is_big_l;
        let c4_m = (is_jump << 1) | is_big_m;

        if !session_reset {
            let bg_l = (prev_s8_loc << 3) | s8_l;
            let bg_m = (prev_s8_mkt << 3) | s8_m;
            let pair_amt = 0.5 * (prev_tv + tv_f64);

            hist_buf[w_base + WIN_H_OFF[9] + bg_l] += 1.0;
            hist_buf[w_base + WIN_H_OFF[10] + bg_l] += pair_amt;
            nd_win[nd_base + 42 + bg_m] += 1.0; // h=11
            win_n_bg[w] += 1;

            let prev_s4 = (prev_s8_loc >> 1) & 3;
            let bg16 = (prev_s4 << 2) | s4_dir_jmp;
            let tr_lead_l = if (prev_s8_loc & 1) == 1 { 0usize } else { 1usize };
            let tr_lead_m = if (prev_s8_mkt & 1) == 1 { 0usize } else { 1usize };
            let tl_base = OFF_TIER + (sp * 2 + tr_lead_l) * TIER_ROW_STRIDE;
            let tm_base = OFF_TIER + (sp * 2 + tr_lead_m) * TIER_ROW_STRIDE;
            hist_buf[tl_base + TIER_H_OFF[9] + bg16] += 1.0;
            hist_buf[tl_base + TIER_H_OFF[10] + bg16] += pair_amt;
            hist_buf[tm_base + TIER_H_OFF[11] + bg16] += 1.0;
            tier_n_bg_loc[sp][tr_lead_l] += 1;
            tier_n_bg_mkt[sp][tr_lead_m] += 1;
        }

        if let Some(p_c4_l) = prev_camp4_loc[is_sell] {
            let bg_c_l = (p_c4_l << 2) | c4_l;
            let bg_c_m = (prev_camp4_mkt[is_sell].unwrap_or(0) << 2) | c4_m;
            let pair_amt = 0.5 * (prev_camp_tv[is_sell] + tv_f64);
            hist_buf[c_base + CAMP_H_OFF[9] + bg_c_l] += 1.0;
            hist_buf[c_base + CAMP_H_OFF[10] + bg_c_l] += pair_amt;
            hist_buf[c_base + CAMP_H_OFF[11] + bg_c_m] += 1.0;
            camp_n_bg[sp][is_sell] += 1;
        }
        prev_camp4_loc[is_sell] = Some(c4_l);
        prev_camp4_mkt[is_sell] = Some(c4_m);
        prev_camp_tv[is_sell] = tv_f64;

        prev_s8_loc = s8_l;
        prev_s8_mkt = s8_m;
        prev_tv = tv_f64;
    }

    // 回填 win_counts
    for h in 0..9 {
        win_counts[h] = win_n_trd;
    }
    for h in 9..12 {
        win_counts[h] = win_n_bg;
    }

    // 回填 camp_counts / tier_counts 并一次合并子时段 sp(0..5) -> AM(6), PM(7), 全天(5)
    for sp in 0..5 {
        for c in 0..2 {
            let nc = camp_n_trd[sp][c];
            for h in 0..9 {
                camp_counts[h][sp][c] = nc;
            }
            let ncb = camp_n_bg[sp][c];
            for h in 9..12 {
                camp_counts[h][sp][c] = ncb;
            }
            let ntl = tier_n_loc[sp][c];
            for h in [0usize, 1, 2, 3, 6, 7] {
                tier_counts[h][sp][c] = ntl;
            }
            let ntm = tier_n_mkt[sp][c];
            for h in [4usize, 5, 8] {
                tier_counts[h][sp][c] = ntm;
            }
            tier_counts[9][sp][c] = tier_n_bg_loc[sp][c];
            tier_counts[10][sp][c] = tier_n_bg_loc[sp][c];
            tier_counts[11][sp][c] = tier_n_bg_mkt[sp][c];
        }
    }
    for h in 0..12 {
        for c in 0..2 {
            let am_c = camp_counts[h][0][c] + camp_counts[h][1][c];
            let pm_c = camp_counts[h][2][c] + camp_counts[h][3][c] + camp_counts[h][4][c];
            camp_counts[h][6][c] = am_c;
            camp_counts[h][7][c] = pm_c;
            camp_counts[h][5][c] = am_c + pm_c;

            let am_t = tier_counts[h][0][c] + tier_counts[h][1][c];
            let pm_t = tier_counts[h][2][c] + tier_counts[h][3][c] + tier_counts[h][4][c];
            tier_counts[h][6][c] = am_t;
            tier_counts[h][7][c] = pm_t;
            tier_counts[h][5][c] = am_t + pm_t;
        }
    }
    // 连续向量化合并 camp_hists (仅 h 0..12, 即前 150 列) 和 tier_hists (仅 h 0..12, 即前 252 列)
    for c in 0..2 {
        let b0 = OFF_CAMP + (0 * 2 + c) * CAMP_ROW_STRIDE;
        let b1 = OFF_CAMP + (1 * 2 + c) * CAMP_ROW_STRIDE;
        let b2 = OFF_CAMP + (2 * 2 + c) * CAMP_ROW_STRIDE;
        let b3 = OFF_CAMP + (3 * 2 + c) * CAMP_ROW_STRIDE;
        let b4 = OFF_CAMP + (4 * 2 + c) * CAMP_ROW_STRIDE;
        let b5 = OFF_CAMP + (5 * 2 + c) * CAMP_ROW_STRIDE;
        let b6 = OFF_CAMP + (6 * 2 + c) * CAMP_ROW_STRIDE;
        let b7 = OFF_CAMP + (7 * 2 + c) * CAMP_ROW_STRIDE;
        for i in 0..150 {
            let am = hist_buf[b0 + i] + hist_buf[b1 + i];
            let pm = hist_buf[b2 + i] + hist_buf[b3 + i] + hist_buf[b4 + i];
            hist_buf[b6 + i] = am;
            hist_buf[b7 + i] = pm;
            hist_buf[b5 + i] = am + pm;
        }

        let t0 = OFF_TIER + (0 * 2 + c) * TIER_ROW_STRIDE;
        let t1 = OFF_TIER + (1 * 2 + c) * TIER_ROW_STRIDE;
        let t2 = OFF_TIER + (2 * 2 + c) * TIER_ROW_STRIDE;
        let t3 = OFF_TIER + (3 * 2 + c) * TIER_ROW_STRIDE;
        let t4 = OFF_TIER + (4 * 2 + c) * TIER_ROW_STRIDE;
        let t5 = OFF_TIER + (5 * 2 + c) * TIER_ROW_STRIDE;
        let t6 = OFF_TIER + (6 * 2 + c) * TIER_ROW_STRIDE;
        let t7 = OFF_TIER + (7 * 2 + c) * TIER_ROW_STRIDE;
        for i in 0..252 {
            let am = hist_buf[t0 + i] + hist_buf[t1 + i];
            let pm = hist_buf[t2 + i] + hist_buf[t3 + i] + hist_buf[t4 + i];
            hist_buf[t6 + i] = am;
            hist_buf[t7 + i] = pm;
            hist_buf[t5 + i] = am + pm;
        }
    }

    // 把 48 个窗口的逐笔直方图聚合到子时段 sp(0..5) 与 Calm(8)/Surge(9)
    for w in 0..N_WIN {
        let n_trd = win_n_trd[w];
        let n_bg = win_n_bg[w];
        if n_trd == 0 && n_bg == 0 {
            continue;
        }
        let sp = sub_period_of_win(w);
        let reg = win_regime[w];
        let w_base = OFF_WIN + w * WIN_ROW_STRIDE;
        let nd_base = w * NON_DYN_WIN_STRIDE;

        for h in 0..9 {
            slot_counts[h][sp] += n_trd;
            if reg == 1 {
                slot_counts[h][8] += n_trd;
            } else if reg == 2 {
                slot_counts[h][9] += n_trd;
            }
        }
        for h in 9..12 {
            slot_counts[h][sp] += n_bg;
            if reg == 1 {
                slot_counts[h][8] += n_bg;
            } else if reg == 2 {
                slot_counts[h][9] += n_bg;
            }
        }

        // 动态 h (0, 2, 4, 5, 6, 7, 8, 9, 10)
        for h in [0usize, 2, 4, 5, 6, 7, 8, 9, 10] {
            let k = K_FULL[h];
            let src_off = w_base + WIN_H_OFF[h];
            let dst_sp = OFF_SLOT + sp * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
            for s in 0..k {
                hist_buf[dst_sp + s] += hist_buf[src_off + s];
            }
            if reg == 1 {
                let dst8 = OFF_SLOT + 8 * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
                for s in 0..k {
                    hist_buf[dst8 + s] += hist_buf[src_off + s];
                }
            } else if reg == 2 {
                let dst9 = OFF_SLOT + 9 * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
                for s in 0..k {
                    hist_buf[dst9 + s] += hist_buf[src_off + s];
                }
            }
        }
        // 非动态 h (1, 3, 11)
        for &(h, loc_off, k) in &[(1usize, 0usize, 18usize), (3, 18, 24), (11, 42, 64)] {
            let src = &nd_win[nd_base + loc_off..nd_base + loc_off + k];
            let dst_sp = OFF_SLOT + sp * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
            for s in 0..k {
                hist_buf[dst_sp + s] += src[s];
            }
            if reg == 1 {
                let dst8 = OFF_SLOT + 8 * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
                for s in 0..k {
                    hist_buf[dst8 + s] += src[s];
                }
            } else if reg == 2 {
                let dst9 = OFF_SLOT + 9 * SLOT_ROW_STRIDE + SLOT_H_OFF[h];
                for s in 0..k {
                    hist_buf[dst9 + s] += src[s];
                }
            }
        }
    }

    // 统一将所有 14 套直方图（含 D4）的 sp(0..5) 向量化合并至 AM(6), PM(7), 全天(5)
    for h in 0..N_HIST {
        let am_n = slot_counts[h][0] + slot_counts[h][1];
        let pm_n = slot_counts[h][2] + slot_counts[h][3] + slot_counts[h][4];
        slot_counts[h][6] = am_n;
        slot_counts[h][7] = pm_n;
        slot_counts[h][5] = am_n + pm_n;
    }
    let s0 = OFF_SLOT + 0 * SLOT_ROW_STRIDE;
    let s1 = OFF_SLOT + 1 * SLOT_ROW_STRIDE;
    let s2 = OFF_SLOT + 2 * SLOT_ROW_STRIDE;
    let s3 = OFF_SLOT + 3 * SLOT_ROW_STRIDE;
    let s4 = OFF_SLOT + 4 * SLOT_ROW_STRIDE;
    let s5 = OFF_SLOT + 5 * SLOT_ROW_STRIDE;
    let s6 = OFF_SLOT + 6 * SLOT_ROW_STRIDE;
    let s7 = OFF_SLOT + 7 * SLOT_ROW_STRIDE;
    for i in 0..SLOT_ROW_STRIDE {
        let am = hist_buf[s0 + i] + hist_buf[s1 + i];
        let pm = hist_buf[s2 + i] + hist_buf[s3 + i] + hist_buf[s4 + i];
        hist_buf[s6 + i] = am;
        hist_buf[s7 + i] = pm;
        hist_buf[s5 + i] = am + pm;
    }

    StockHistograms {
        code: raw.code,
        total_amt: raw.total_amt,
        avg_price: raw.avg_price,
        n_trades: raw.n_trades,
        n_mkt_snaps: raw.n_mkt_snaps,
        intra_vol: raw.intra_vol,
        tight_ratio: raw.tight_ratio,
        amt_decile: 0,
        prc_decile: 0,
        cohort25: 0,
        hist_buf,
        slot_counts,
        win_counts,
        camp_counts,
        tier_counts,
    }
}
