//! 单股零分配流式 Level2 解析与微观霍夫曼家谱提取核：
//! - 盘口（market_data）：100% 零堆分配单趟流式解析 + 单遍 `parse_f64_until_comma` + 无借位 SWAR 8 字节跳列，
//!   跳过 14 个无关列，早筛非交易时段与零价涨跌停快照，直接累积 48 窗与 22 格盘口谱。
//! - 逐笔（transaction）：由调用方传入工作线程局部 `TradeArena`（作用域结束即释放，无常驻 TLS），
//!   泛型单态化全内联回调挂接正式库 `crate::fast_csv_reader::with_{transaction,market}_csv_lines`，
//!   单遍整数解析与 `flag==32` 早退，8B 紧凑键 LSB 基数排序母单聚合 + 原生 `u64` 局部选择。
use super::huffman::two_queue_huffman_depths;
use super::network::N_FP;
use std::cmp::Ordering;

const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const DAY_US: i64 = 86_400_000_000;
const AM_START_US: i64 = 34_200_000_000;
const AM_END_EXCL_US: i64 = 41_401_000_000;
const PM_START_US: i64 = 46_800_000_000;
const PM_END_EXCL_US: i64 = 53_821_000_000;
const BUCKET_US: i64 = 300_000_000;

const POW10_F64: [f64; 23] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

const VALID_PX_BIT: u16 = 1 << 13;
const BIG_BUY_BIT: u16 = 1 << 14;

/// 单次广播内 `TradeArena` 超大票后的自动回缩上限（压低峰值 RSS，且广播结束即随栈释放）。
const ARENA_RETAIN_CAP: usize = 262_144;
const ARENA_SHRINK_THRESHOLD: usize = 1_048_576;

#[derive(Clone)]
pub struct PerStockRaw {
    pub amt_5m: [f64; 48],
    pub buy_5m: [f64; 48],
    pub sell_5m: [f64; 48],
    pub big_buy_5m: [f64; 48],
    pub ob_bid_sum_5m: [f64; 48],
    pub ob_hid_sum_5m: [f64; 48],
    pub ob_cnt_5m: [u32; 48],
    pub ret_day: f64,
    pub ret_tail30: f64,
    pub day_amt: f64,
    pub day_buy_amt: f64,
    pub day_sell_amt: f64,
    pub day_big_buy_amt: f64,
    pub fp_depths: [Option<Vec<u16>>; N_FP],
}

#[derive(Default)]
pub struct TradeArena {
    turnovers: Vec<f64>,
    urgs: Vec<u64>,
    meta: Vec<u16>,
    order_packed: Vec<u64>,
    order_wide: Vec<(i64, u32)>,
    radix_tmp: Vec<u64>,
    select_f64: Vec<f64>,
    select_u64: Vec<u64>,
}

impl TradeArena {
    #[inline]
    fn clear(&mut self) {
        self.turnovers.clear();
        self.urgs.clear();
        self.meta.clear();
        self.order_packed.clear();
        self.order_wide.clear();
    }

    fn trim_if_huge(&mut self) {
        if self.turnovers.capacity() > ARENA_SHRINK_THRESHOLD {
            self.turnovers.clear();
            self.turnovers.shrink_to(ARENA_RETAIN_CAP);
            self.urgs.clear();
            self.urgs.shrink_to(ARENA_RETAIN_CAP);
            self.meta.clear();
            self.meta.shrink_to(ARENA_RETAIN_CAP);
            self.order_packed.clear();
            self.order_packed.shrink_to(ARENA_RETAIN_CAP);
            self.radix_tmp.clear();
            self.radix_tmp.shrink_to(ARENA_RETAIN_CAP);
            self.select_f64.clear();
            self.select_f64.shrink_to(ARENA_RETAIN_CAP);
            self.select_u64.clear();
            self.select_u64.shrink_to(ARENA_RETAIN_CAP);
        }
        if self.order_wide.capacity() > ARENA_SHRINK_THRESHOLD {
            self.order_wide.clear();
            self.order_wide.shrink_to(1024);
        }
    }
}

#[inline(always)]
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
fn sym_matches_pre(field: &[u8], code_bytes: &[u8], code_norm: &[u8]) -> bool {
    if field == code_bytes || field == code_norm {
        return true;
    }
    normalize_symbol_digits(field) == Some(code_norm)
}

#[inline(always)]
fn parse_i64_slice(bytes: &[u8]) -> i64 {
    let len = bytes.len();
    let mut i = 0usize;
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    let mut neg = false;
    if i < len {
        let b = bytes[i];
        if b == b'-' {
            neg = true;
            i += 1;
        } else if b == b'+' {
            i += 1;
        }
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

/// 单遍解析 `i64` 并直接将游标推进到逗号之后（零 `memchr`）。
#[inline(always)]
fn parse_i64_until_comma(bytes: &[u8], pos: &mut usize) -> i64 {
    let len = bytes.len();
    let mut i = *pos;
    if i >= len {
        return 0;
    }
    let b0 = bytes[i];
    if b0 >= b'0' && b0 <= b'9' {
        let mut val = (b0 - b'0') as i64;
        i += 1;
        while i < len {
            let c = bytes[i];
            let d = c.wrapping_sub(b'0');
            if d <= 9 {
                val = val * 10 + d as i64;
                i += 1;
            } else if c == b',' {
                *pos = i + 1;
                return val;
            } else {
                // 如 "32.0"：跳过剩余字符直到逗号
                i += 1;
                while i < len && bytes[i] != b',' {
                    i += 1;
                }
                *pos = if i < len { i + 1 } else { len };
                return val;
            }
        }
        *pos = len;
        return val;
    }
    if b0 == b',' {
        *pos = i + 1;
        return 0;
    }
    let start = i;
    while i < len && bytes[i] != b',' {
        i += 1;
    }
    *pos = if i < len { i + 1 } else { len };
    parse_i64_slice(&bytes[start..i])
}

#[cold]
#[inline(never)]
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
            return parse_i64_slice(bytes) as f64;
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
        let r = int_part + frac / scale;
        return if neg { -r } else { r };
    }
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

#[inline(always)]
fn parse_f64_slice(bytes: &[u8]) -> f64 {
    let len = bytes.len();
    if len == 0 {
        return 0.0;
    }
    let mut i = 0usize;
    let mut neg = false;
    let b0 = bytes[0];
    if b0 == b'-' {
        neg = true;
        i = 1;
    } else if b0 == b'+' {
        i = 1;
    }
    let int_start = i;
    let mut int_val: u64 = 0;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d <= 9 {
            int_val = int_val.wrapping_mul(10).wrapping_add(d as u64);
            i += 1;
        } else {
            break;
        }
    }
    let int_digits = i - int_start;
    if i == len {
        if int_digits <= 15 {
            let r = int_val as f64;
            return if neg { -r } else { r };
        }
        return parse_f64_fallback(bytes);
    }
    if bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        let mut frac_val: u64 = 0;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d <= 9 {
                frac_val = frac_val.wrapping_mul(10).wrapping_add(d as u64);
                i += 1;
            } else {
                break;
            }
        }
        let frac_digits = i - frac_start;
        if i == len && int_digits <= 15 && frac_digits <= 15 {
            let r = if frac_val == 0 {
                int_val as f64
            } else {
                (int_val as f64) + (frac_val as f64) / POW10_F64[frac_digits]
            };
            return if neg { -r } else { r };
        }
    }
    parse_f64_fallback(bytes)
}

/// 单遍解析非负十进制 `f64` 并直接将游标推进到逗号之后（零 `memchr`，每字节只读一次，与标准解析逐位一致）。
#[inline(always)]
fn parse_f64_until_comma(bytes: &[u8], pos: &mut usize) -> f64 {
    let len = bytes.len();
    let mut i = *pos;
    if i >= len {
        return 0.0;
    }
    let start = i;
    let b0 = bytes[i];
    if b0 >= b'0' && b0 <= b'9' {
        let mut int_val = (b0 - b'0') as u64;
        i += 1;
        while i < len {
            let c = bytes[i];
            let d = c.wrapping_sub(b'0');
            if d <= 9 {
                int_val = int_val.wrapping_mul(10).wrapping_add(d as u64);
                i += 1;
            } else if c == b',' {
                let int_digits = i - start;
                *pos = i + 1;
                if int_digits <= 15 {
                    return int_val as f64;
                }
                return parse_f64_fallback(&bytes[start..i]);
            } else if c == b'.' {
                let int_digits = i - start;
                i += 1;
                if int_digits <= 15 {
                    if i + 6 < len && bytes[i + 6] == b',' && &bytes[i..i + 6] == b"000000" {
                        *pos = i + 7;
                        return int_val as f64;
                    }
                    if i + 4 < len && bytes[i + 4] == b',' && &bytes[i..i + 4] == b"0000" {
                        *pos = i + 5;
                        return int_val as f64;
                    }
                    if i + 1 < len && bytes[i] == b'0' && bytes[i + 1] == b',' {
                        *pos = i + 2;
                        return int_val as f64;
                    }
                    if i + 6 < len && bytes[i + 6] == b',' && &bytes[i + 2..i + 6] == b"0000" {
                        let d0 = bytes[i].wrapping_sub(b'0');
                        let d1 = bytes[i + 1].wrapping_sub(b'0');
                        if d0 <= 9 && d1 <= 9 {
                            *pos = i + 7;
                            let f2 = (d0 as u64) * 10 + (d1 as u64);
                            return if f2 == 0 {
                                int_val as f64
                            } else {
                                (int_val as f64) + (f2 as f64) / 100.0
                            };
                        }
                    }
                }
                let frac_start = i;
                let mut frac_val: u64 = 0;
                while i < len {
                    let fc = bytes[i];
                    let fd = fc.wrapping_sub(b'0');
                    if fd <= 9 {
                        frac_val = frac_val.wrapping_mul(10).wrapping_add(fd as u64);
                        i += 1;
                    } else if fc == b',' {
                        let frac_digits = i - frac_start;
                        *pos = i + 1;
                        if int_digits <= 15 && frac_digits <= 15 {
                            return if frac_val == 0 {
                                int_val as f64
                            } else {
                                (int_val as f64) + (frac_val as f64) / POW10_F64[frac_digits]
                            };
                        }
                        return parse_f64_fallback(&bytes[start..i]);
                    } else {
                        while i < len && bytes[i] != b',' {
                            i += 1;
                        }
                        *pos = if i < len { i + 1 } else { len };
                        return parse_f64_fallback(&bytes[start..i]);
                    }
                }
                let frac_digits = i - frac_start;
                *pos = len;
                if int_digits <= 15 && frac_digits <= 15 {
                    return if frac_val == 0 {
                        int_val as f64
                    } else {
                        (int_val as f64) + (frac_val as f64) / POW10_F64[frac_digits]
                    };
                }
                return parse_f64_fallback(&bytes[start..len]);
            } else {
                while i < len && bytes[i] != b',' {
                    i += 1;
                }
                *pos = if i < len { i + 1 } else { len };
                return parse_f64_fallback(&bytes[start..i]);
            }
        }
        let int_digits = i - start;
        *pos = len;
        if int_digits <= 15 {
            return int_val as f64;
        }
        return parse_f64_fallback(&bytes[start..len]);
    }
    if b0 == b',' {
        *pos = i + 1;
        return 0.0;
    }
    while i < len && bytes[i] != b',' {
        i += 1;
    }
    *pos = if i < len { i + 1 } else { len };
    parse_f64_slice(&bytes[start..i])
}

/// SWAR 8 字节 ASCII 十进制整数快速解析（零循环、严格校验 8 字节全为 '0'..='9'）。
#[inline(always)]
fn parse_8_digits_swar(b: &[u8; 8]) -> Option<u64> {
    let v = u64::from_le_bytes(*b);
    let d = v.wrapping_sub(0x3030_3030_3030_3030);
    if ((d | d.wrapping_add(0x7676_7676_7676_7676)) & 0x8080_8080_8080_8080) != 0 {
        return None;
    }
    let a = (d & 0x00FF_00FF_00FF_00FF).wrapping_mul(10) + ((d >> 8) & 0x00FF_00FF_00FF_00FF);
    let c = (a & 0x0000_FFFF_0000_FFFF).wrapping_mul(100) + ((a >> 16) & 0x0000_FFFF_0000_FFFF);
    Some((c & 0x0000_0000_FFFF_FFFF).wrapping_mul(10000) + (c >> 32))
}

/// 16 位微秒时间戳快路径（2 次 SWAR 解析，失败自动回退通用解析）。
#[inline(always)]
fn parse_exchtime_until_comma(bytes: &[u8], pos: &mut usize) -> i64 {
    let i = *pos;
    if i + 16 < bytes.len() && bytes[i + 16] == b',' {
        let hi = parse_8_digits_swar(bytes[i..i + 8].try_into().unwrap());
        let lo = parse_8_digits_swar(bytes[i + 8..i + 16].try_into().unwrap());
        if let (Some(h), Some(l)) = (hi, lo) {
            *pos = i + 17;
            return (h * 100_000_000 + l) as i64;
        }
    }
    parse_i64_until_comma(bytes, pos)
}

/// 固定长度日期时间跳过快路径（23 字节 `YYYY-MM-DD HH:MM:SS.mmm` 或 19 字节 `YYYY-MM-DD HH:MM:SS`）。
#[inline(always)]
fn skip_datetime_fast(bytes: &[u8], pos: &mut usize) {
    let i = *pos;
    let len = bytes.len();
    if i + 23 < len && bytes[i + 23] == b',' {
        *pos = i + 24;
    } else if i + 19 < len && bytes[i + 19] == b',' {
        *pos = i + 20;
    } else {
        skip_n_commas_swar(bytes, pos, 1);
    }
}

/// 快速检查 symbol + datetime + date + time + exchtime 公共前 5 列。
#[inline(always)]
fn parse_common_prefix(
    line: &[u8],
    code_bytes: &[u8],
    code_norm: &[u8],
    date: i64,
    date_bytes: &[u8],
    pos: &mut usize,
) -> Option<i64> {
    let len = line.len();
    let clen = code_bytes.len();
    let nlen = code_norm.len();
    if clen < len && line[clen] == b',' && &line[..clen] == code_bytes {
        *pos = clen + 1;
    } else if nlen < len && line[nlen] == b',' && &line[..nlen] == code_norm {
        *pos = nlen + 1;
    } else {
        let f0 = take_field_short(line, pos);
        if !sym_matches_pre(f0, code_bytes, code_norm) {
            return None;
        }
    }
    skip_datetime_fast(line, pos);
    let dlen = date_bytes.len();
    let p = *pos;
    if p + dlen < len && line[p + dlen] == b',' && &line[p..p + dlen] == date_bytes {
        *pos = p + dlen + 1;
    } else {
        let f2 = take_field_short(line, pos);
        if parse_i64_slice(f2) != date {
            return None;
        }
    }
    skip_one_short(line, pos);
    Some(parse_exchtime_until_comma(line, pos))
}

#[inline(always)]
fn take_field_short<'a>(bytes: &'a [u8], pos: &mut usize) -> &'a [u8] {
    let len = bytes.len();
    let start = *pos;
    if start >= len {
        return &[];
    }
    let mut i = start;
    while i < len && bytes[i] != b',' {
        i += 1;
    }
    *pos = if i < len { i + 1 } else { len };
    &bytes[start..i]
}

#[inline(always)]
fn skip_one_short(bytes: &[u8], pos: &mut usize) {
    let len = bytes.len();
    let mut i = *pos;
    while i < len && bytes[i] != b',' {
        i += 1;
    }
    *pos = if i < len { i + 1 } else { len };
}

/// 无跨字节借位的 SWAR 8 字节并行跳逗号（用于一次性跳过盘口 CSV 的 14 个无关列）。
#[inline(always)]
fn skip_n_commas_swar(bytes: &[u8], pos: &mut usize, mut n: usize) {
    const COMMA_MASK: u64 = 0x2C2C_2C2C_2C2C_2C2C;
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const HI1: u64 = 0x8080_8080_8080_8080;
    let len = bytes.len();
    let mut i = *pos;
    while n > 0 && i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let x = w ^ COMMA_MASK;
        let mut m = !(((x & LO7) + LO7) | x) & HI1;
        let cnt = m.count_ones() as usize;
        if cnt < n {
            n -= cnt;
            i += 8;
        } else {
            for _ in 1..n {
                m &= m - 1;
            }
            let off = (m.trailing_zeros() >> 3) as usize;
            *pos = i + off + 1;
            return;
        }
    }
    while n > 0 && i < len {
        if bytes[i] == b',' {
            n -= 1;
        }
        i += 1;
    }
    *pos = i;
}

/// 缓存当日零点微秒与当前 5 分钟桶边界，免除每行 64 位整数除法。
struct TimeBucketCache {
    midnight_us: i64,
    has_midnight: bool,
    cur_b5: usize,
    cur_lo: i64,
    cur_hi: i64,
}

impl TimeBucketCache {
    #[inline]
    fn new() -> Self {
        Self {
            midnight_us: 0,
            has_midnight: false,
            cur_b5: 0,
            cur_lo: 1,
            cur_hi: 0,
        }
    }

    #[inline(always)]
    fn classify(&mut self, exchtime_us: i64) -> Option<(i64, bool, usize)> {
        if exchtime_us == 0 {
            return None;
        }
        let total_us = exchtime_us + OFFSET_US;
        if !self.has_midnight {
            self.midnight_us = total_us - total_us.rem_euclid(DAY_US);
            self.has_midnight = true;
        }
        let mut day_us = total_us - self.midnight_us;
        if (day_us as u64) >= (DAY_US as u64) {
            day_us = total_us.rem_euclid(DAY_US);
        }

        if day_us >= self.cur_lo && day_us < self.cur_hi {
            let b5 = self.cur_b5;
            let is_am = b5 < 24;
            let final_us = if is_am { total_us } else { total_us - SHIFT_US };
            return Some((final_us, is_am, b5));
        }

        if day_us >= AM_START_US && day_us < AM_END_EXCL_US {
            let b5 = (((day_us - AM_START_US) / BUCKET_US) as usize).min(23);
            self.cur_b5 = b5;
            self.cur_lo = AM_START_US + (b5 as i64) * BUCKET_US;
            self.cur_hi = if b5 == 23 {
                AM_END_EXCL_US
            } else {
                self.cur_lo + BUCKET_US
            };
            Some((total_us, true, b5))
        } else if day_us >= PM_START_US && day_us < PM_END_EXCL_US {
            let pm_idx = (((day_us - PM_START_US) / BUCKET_US) as usize).min(23);
            let b5 = 24 + pm_idx;
            self.cur_b5 = b5;
            self.cur_lo = PM_START_US + (pm_idx as i64) * BUCKET_US;
            self.cur_hi = if pm_idx == 23 {
                PM_END_EXCL_US
            } else {
                self.cur_lo + BUCKET_US
            };
            Some((total_us - SHIFT_US, false, b5))
        } else {
            None
        }
    }
}

struct TradeStreamState<'a> {
    code_bytes: &'a [u8],
    code_norm: &'a [u8],
    date: i64,
    date_bytes: [u8; 16],
    date_len: usize,
    tcache: TimeBucketCache,
    has_wide_order: bool,
    prev_price: f64,
    prev_time_us: i64,
    prev_is_am: bool,
    amt_5m: [f64; 48],
    buy_5m: [f64; 48],
    sell_5m: [f64; 48],
    last_px_5m: [f64; 48],
    day_amt: f64,
    day_buy: f64,
    day_sell: f64,
    first_day_px: f64,
    last_day_px: f64,
    first_tail_px: f64,
}

impl<'a> TradeStreamState<'a> {
    fn new(code: &'a str, date: i64) -> Self {
        let code_bytes = code.as_bytes();
        let code_norm = normalize_symbol_digits(code_bytes).unwrap_or(code_bytes);
        let mut date_bytes = [0u8; 16];
        let ds = date.to_string();
        let dlen = ds.len().min(16);
        date_bytes[..dlen].copy_from_slice(&ds.as_bytes()[..dlen]);
        Self {
            code_bytes,
            code_norm,
            date,
            date_bytes,
            date_len: dlen,
            tcache: TimeBucketCache::new(),
            has_wide_order: false,
            prev_price: 0.0,
            prev_time_us: 0,
            prev_is_am: true,
            amt_5m: [0.0; 48],
            buy_5m: [0.0; 48],
            sell_5m: [0.0; 48],
            last_px_5m: [f64::NAN; 48],
            day_amt: 0.0,
            day_buy: 0.0,
            day_sell: 0.0,
            first_day_px: f64::NAN,
            last_day_px: f64::NAN,
            first_tail_px: f64::NAN,
        }
    }

    #[inline(always)]
    fn feed_line(&mut self, line: &[u8], arena: &mut TradeArena) {
        if line.is_empty() {
            return;
        }
        let mut pos = 0usize;
        let Some(exchtime_us) = parse_common_prefix(
            line,
            self.code_bytes,
            self.code_norm,
            self.date,
            &self.date_bytes[..self.date_len],
            &mut pos,
        ) else {
            return;
        };
        let Some((final_us, is_am, b5)) = self.tcache.classify(exchtime_us) else {
            return;
        };
        // skip col 5 (localtime, 16B 快路径) + col 6 (index)
        if pos + 16 < line.len() && line[pos + 16] == b',' {
            pos += 17;
        } else {
            skip_one_short(line, &mut pos);
        }
        skip_one_short(line, &mut pos);

        // col 7 (price), col 8 (volume skip), col 9 (turnover), col 10 (flag)
        let (px, turnover, flag) = if pos < line.len() && line[pos] != b'0' {
            let p = parse_f64_until_comma(line, &mut pos);
            skip_one_short(line, &mut pos);
            let tv = parse_f64_until_comma(line, &mut pos);
            let fl = parse_i64_until_comma(line, &mut pos) as i32;
            if fl == 32 {
                return;
            }
            (p, tv, fl)
        } else {
            let p_saved = pos;
            skip_n_commas_swar(line, &mut pos, 3);
            let fl = parse_i64_until_comma(line, &mut pos) as i32;
            if fl == 32 {
                return;
            }
            let mut p2 = p_saved;
            let p = parse_f64_until_comma(line, &mut p2);
            skip_one_short(line, &mut p2);
            let tv = parse_f64_until_comma(line, &mut p2);
            (p, tv, fl)
        };
        // skip col 11 (order_type) + col 12 (func_code)
        skip_one_short(line, &mut pos);
        skip_one_short(line, &mut pos);
        // col 13: ask_order, col 14: bid_order
        let ask_order = parse_i64_until_comma(line, &mut pos);
        let bid_order = parse_i64_until_comma(line, &mut pos);

        let k = arena.turnovers.len();
        arena.turnovers.push(turnover);
        let urg = bid_order.wrapping_sub(ask_order).unsigned_abs();
        arena.urgs.push(urg);

        if bid_order > 0 {
            if !self.has_wide_order && bid_order <= u32::MAX as i64 {
                let bo32 = bid_order as u32;
                arena.order_packed.push(((bo32 as u64) << 32) | (k as u64));
            } else {
                if !self.has_wide_order {
                    self.has_wide_order = true;
                    arena.order_wide.reserve(arena.order_packed.len() + 1);
                    for &pk in &arena.order_packed {
                        arena.order_wide.push(((pk >> 32) as i64, pk as u32));
                    }
                    arena.order_packed.clear();
                }
                arena.order_wide.push((bid_order, k as u32));
            }
        }

        let mut m_bits: u16 = 0;
        if px > 0.0 && px.is_finite() {
            let tv = turnover.max(0.0);
            if self.first_day_px.is_nan() {
                self.first_day_px = px;
            }
            self.last_day_px = px;
            if b5 >= 42 && self.first_tail_px.is_nan() {
                self.first_tail_px = px;
            }
            self.last_px_5m[b5] = px;

            self.amt_5m[b5] += tv;
            self.day_amt += tv;
            let is_buy = if flag == 66 {
                true
            } else if flag == 83 {
                false
            } else {
                k == 0 || px >= self.prev_price
            };
            if is_buy {
                self.buy_5m[b5] += tv;
                self.day_buy += tv;
            } else {
                self.sell_5m[b5] += tv;
                self.day_sell += tv;
            }

            let side = if is_buy { 0u16 } else { 1u16 };
            let dp_cat = if k == 0 {
                1u16
            } else if px < self.prev_price - 1e-6 {
                0u16
            } else if px > self.prev_price + 1e-6 {
                2u16
            } else {
                1u16
            };
            let dt_us = if k == 0 || is_am != self.prev_is_am {
                100_000i64
            } else {
                (final_us - self.prev_time_us).max(0)
            };
            let dt_cat = if dt_us == 0 {
                0u16
            } else if dt_us < 50_000 {
                1u16
            } else if dt_us <= 1_000_000 {
                2u16
            } else {
                3u16
            };
            let sess = if b5 < 6 {
                0u16
            } else if b5 < 42 {
                1u16
            } else {
                2u16
            };

            m_bits = (b5 as u16)
                | (side << 6)
                | (dp_cat << 7)
                | (dt_cat << 9)
                | (sess << 11)
                | VALID_PX_BIT;
        }
        arena.meta.push(m_bits);
        self.prev_price = px;
        self.prev_time_us = final_us;
        self.prev_is_am = is_am;
    }
}

struct MarketStreamState<'a> {
    code_bytes: &'a [u8],
    code_norm: &'a [u8],
    date: i64,
    date_bytes: [u8; 16],
    date_len: usize,
    tcache: TimeBucketCache,
    ob_bid_sum_5m: [f64; 48],
    ob_hid_sum_5m: [f64; 48],
    ob_cnt_5m: [u32; 48],
    f2_amt: [f64; 22],
    f2_chg: [f64; 22],
    prev_slots: [f64; 22],
    prev_am: Option<bool>,
    valid_mkt_snaps: usize,
}

impl<'a> MarketStreamState<'a> {
    fn new(code: &'a str, date: i64) -> Self {
        let code_bytes = code.as_bytes();
        let code_norm = normalize_symbol_digits(code_bytes).unwrap_or(code_bytes);
        let mut date_bytes = [0u8; 16];
        let ds = date.to_string();
        let dlen = ds.len().min(16);
        date_bytes[..dlen].copy_from_slice(&ds.as_bytes()[..dlen]);
        Self {
            code_bytes,
            code_norm,
            date,
            date_bytes,
            date_len: dlen,
            tcache: TimeBucketCache::new(),
            ob_bid_sum_5m: [0.0; 48],
            ob_hid_sum_5m: [0.0; 48],
            ob_cnt_5m: [0; 48],
            f2_amt: [0.0; 22],
            f2_chg: [0.0; 22],
            prev_slots: [0.0; 22],
            prev_am: None,
            valid_mkt_snaps: 0,
        }
    }

    #[inline(always)]
    fn feed_line(&mut self, line: &[u8]) {
        if line.is_empty() {
            return;
        }
        let mut pos = 0usize;
        let Some(exchtime_us) = parse_common_prefix(
            line,
            self.code_bytes,
            self.code_norm,
            self.date,
            &self.date_bytes[..self.date_len],
            &mut pos,
        ) else {
            return;
        };
        let Some((_, is_am, b5)) = self.tcache.classify(exchtime_us) else {
            return;
        };
        // SWAR 8 字节并行一次跳过 cols 5..=18 (共 14 列)
        skip_n_commas_swar(line, &mut pos, 14);
        // col 19: total_ask_vol, col 20: total_bid_vol
        let total_ask_vol = parse_f64_until_comma(line, &mut pos);
        let total_bid_vol = parse_f64_until_comma(line, &mut pos);
        // col 21..24: level 1
        let ask_prc0 = parse_f64_until_comma(line, &mut pos);
        if ask_prc0 == 0.0 {
            return;
        }
        let ask_vol0 = parse_f64_until_comma(line, &mut pos);
        let bid_prc0 = parse_f64_until_comma(line, &mut pos);
        if bid_prc0 == 0.0 {
            return;
        }
        let bid_vol0 = parse_f64_until_comma(line, &mut pos);

        let mut cur_slots = [0.0f64; 22];
        let ba0 = (bid_prc0 * bid_vol0).max(0.0);
        let aa0 = (ask_prc0 * ask_vol0).max(0.0);
        let mut obs_bid_vol = bid_vol0.max(0.0);
        let mut obs_ask_vol = ask_vol0.max(0.0);
        let mut obs_bid_amt = ba0;
        cur_slots[0] = ba0;
        cur_slots[11] = aa0;

        let mut ask_prc9 = 0.0f64;
        let mut bid_prc9 = 0.0f64;
        for lv in 1..10 {
            let ap = parse_f64_until_comma(line, &mut pos);
            let av = parse_f64_until_comma(line, &mut pos);
            let bp = parse_f64_until_comma(line, &mut pos);
            let bv = parse_f64_until_comma(line, &mut pos);
            let ba = (bp * bv).max(0.0);
            let aa = (ap * av).max(0.0);
            obs_bid_vol += bv.max(0.0);
            obs_ask_vol += av.max(0.0);
            obs_bid_amt += ba;
            cur_slots[lv] = ba;
            cur_slots[11 + lv] = aa;
            if lv == 9 {
                ask_prc9 = ap;
                bid_prc9 = bp;
            }
        }

        let ref_bid_p = if bid_prc9 > 0.0 { bid_prc9 } else { bid_prc0 };
        let ref_ask_p = if ask_prc9 > 0.0 { ask_prc9 } else { ask_prc0 };
        let hid_bid_amt = (total_bid_vol - obs_bid_vol).max(0.0) * ref_bid_p.max(0.0);
        let hid_ask_amt = (total_ask_vol - obs_ask_vol).max(0.0) * ref_ask_p.max(0.0);
        cur_slots[10] = hid_bid_amt;
        cur_slots[21] = hid_ask_amt;

        self.ob_bid_sum_5m[b5] += obs_bid_amt + hid_bid_amt;
        self.ob_hid_sum_5m[b5] += hid_bid_amt + hid_ask_amt;
        self.ob_cnt_5m[b5] += 1;
        self.valid_mkt_snaps += 1;

        for slot in 0..22 {
            self.f2_amt[slot] += cur_slots[slot];
        }
        if self.prev_am == Some(is_am) {
            for slot in 0..22 {
                self.f2_chg[slot] += (cur_slots[slot] - self.prev_slots[slot]).abs();
            }
        }
        self.prev_slots = cur_slots;
        self.prev_am = Some(is_am);
    }
}

#[inline]
fn cmp_f64_asc(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

#[inline(always)]
fn f64_to_u64_key(v: f64) -> u64 {
    let b = v.to_bits();
    if (b >> 63) == 0 {
        b | 0x8000_0000_0000_0000
    } else {
        !b
    }
}

#[inline(always)]
fn u64_key_to_f64(k: u64) -> f64 {
    let b = if (k >> 63) != 0 {
        k & 0x7FFF_FFFF_FFFF_FFFF
    } else {
        !k
    };
    f64::from_bits(b)
}

/// 单趟 4 字节联合直方图 + 乒乓缓冲 LSB 基数排序（自动跳过全同字节趟，占栈 8 KB）。
fn radix_sort_order_packed(vals: &mut [u64], tmp: &mut Vec<u64>) {
    let n = vals.len();
    if n < 2 {
        return;
    }
    if n < 512 {
        vals.sort_unstable_by_key(|&x| (x >> 32) as u32);
        return;
    }
    let mut h0 = [0usize; 256];
    let mut h1 = [0usize; 256];
    let mut h2 = [0usize; 256];
    let mut h3 = [0usize; 256];
    for &v in vals.iter() {
        let k = (v >> 32) as u32;
        h0[(k & 0xFF) as usize] += 1;
        h1[((k >> 8) & 0xFF) as usize] += 1;
        h2[((k >> 16) & 0xFF) as usize] += 1;
        h3[((k >> 24) & 0xFF) as usize] += 1;
    }

    let first_k = (vals[0] >> 32) as u32;
    let active = [
        h0[(first_k & 0xFF) as usize] != n,
        h1[((first_k >> 8) & 0xFF) as usize] != n,
        h2[((first_k >> 16) & 0xFF) as usize] != n,
        h3[((first_k >> 24) & 0xFF) as usize] != n,
    ];
    if !active.iter().any(|&b| b) {
        return;
    }

    tmp.resize(n, 0);
    let mut hists = [&mut h0, &mut h1, &mut h2, &mut h3];
    let mut in_tmp = false;

    for pass in 0..4 {
        if !active[pass] {
            continue;
        }
        let cnt = &mut hists[pass];
        let mut acc = 0usize;
        for c in cnt.iter_mut() {
            let t = *c;
            *c = acc;
            acc += t;
        }
        let shift = 32 + pass * 8;
        if !in_tmp {
            for &v in vals.iter() {
                let b = ((v >> shift) & 0xFF) as usize;
                tmp[cnt[b]] = v;
                cnt[b] += 1;
            }
        } else {
            for &v in tmp[..n].iter() {
                let b = ((v >> shift) & 0xFF) as usize;
                vals[cnt[b]] = v;
                cnt[b] += 1;
            }
        }
        in_tmp = !in_tmp;
    }
    if in_tmp {
        vals.copy_from_slice(&tmp[..n]);
    }
}

/// 完全泛型单态化的单股流式计算入口：直接挂接正式库 `crate::fast_csv_reader::with_{transaction,market}_csv_lines`。
pub fn compute_per_stock_streaming(
    code: &str,
    date: i64,
    tx_file_bytes: u64,
    arena: &mut TradeArena,
) -> Option<PerStockRaw> {
    arena.clear();
    let est_rows = ((tx_file_bytes / 180) as usize).min(ARENA_SHRINK_THRESHOLD);
    if arena.turnovers.capacity() < est_rows {
        arena.turnovers.reserve(est_rows);
        arena.urgs.reserve(est_rows);
        arena.meta.reserve(est_rows);
        arena.order_packed.reserve(est_rows);
    }

    // 1. 逐笔单态化全内联流式读取 + Pass 1
    let mut tx_st = TradeStreamState::new(code, date);
    if crate::fast_csv_reader::with_transaction_csv_lines(code, date, |line| {
        tx_st.feed_line(line, arena);
    })
    .is_err()
    {
        arena.trim_if_huge();
        return None;
    }

    let n = arena.turnovers.len();
    if n == 0
        || tx_st.day_amt <= 0.0
        || !tx_st.first_day_px.is_finite()
        || tx_st.first_day_px <= 0.0
    {
        arena.trim_if_huge();
        return None;
    }

    // 2. 盘口单态化全内联零分配流式读取（盘口缺失时退化为空快照，与原语义一致）
    let mut mk_st = MarketStreamState::new(code, date);
    let _ = crate::fast_csv_reader::with_market_csv_lines(code, date, |line| {
        mk_st.feed_line(line);
    });

    // 3A. 母单聚合
    if !tx_st.has_wide_order {
        let TradeArena {
            ref turnovers,
            ref mut meta,
            ref mut order_packed,
            ref mut radix_tmp,
            ..
        } = *arena;
        radix_sort_order_packed(order_packed, radix_tmp);
        let mut p = 0usize;
        let olen = order_packed.len();
        while p < olen {
            let ord_id = order_packed[p] >> 32;
            let mut q = p + 1;
            let mut sum_ord = turnovers[(order_packed[p] as u32) as usize];
            while q < olen && (order_packed[q] >> 32) == ord_id {
                sum_ord += turnovers[(order_packed[q] as u32) as usize];
                q += 1;
            }
            if sum_ord >= 200_000.0 {
                for k in p..q {
                    meta[(order_packed[k] as u32) as usize] |= BIG_BUY_BIT;
                }
            }
            p = q;
        }
    } else {
        let TradeArena {
            ref turnovers,
            ref mut meta,
            ref mut order_wide,
            ..
        } = *arena;
        order_wide.sort_unstable_by_key(|x| x.0);
        let mut p = 0usize;
        let olen = order_wide.len();
        while p < olen {
            let ord_id = order_wide[p].0;
            let mut q = p + 1;
            let mut sum_ord = turnovers[order_wide[p].1 as usize];
            while q < olen && order_wide[q].0 == ord_id {
                sum_ord += turnovers[order_wide[q].1 as usize];
                q += 1;
            }
            if sum_ord >= 200_000.0 {
                for k in p..q {
                    meta[order_wide[k].1 as usize] |= BIG_BUY_BIT;
                }
            }
            p = q;
        }
    }

    // 3B. 原生 u64 局部选择求三分位与四分位（零 f64 partial_cmp 分支）
    let i33 = (n - 1) / 3;
    let i67 = 2 * (n - 1) / 3;
    let mut any_nan = false;
    arena.select_u64.clear();
    arena.select_u64.reserve(n);
    for &v in &arena.turnovers {
        if v.is_nan() {
            any_nan = true;
            break;
        }
        arena.select_u64.push(f64_to_u64_key(v));
    }
    let (t33, t67) = if !any_nan {
        arena.select_u64.select_nth_unstable(i67);
        let t67 = u64_key_to_f64(arena.select_u64[i67]);
        if i33 < i67 {
            arena.select_u64[..i67].select_nth_unstable(i33);
        }
        let t33 = u64_key_to_f64(arena.select_u64[i33]);
        (t33, t67)
    } else {
        arena.select_f64.clear();
        arena.select_f64.extend_from_slice(&arena.turnovers);
        arena.select_f64.select_nth_unstable_by(i67, cmp_f64_asc);
        let t67 = arena.select_f64[i67];
        if i33 < i67 {
            arena.select_f64[..i67].select_nth_unstable_by(i33, cmp_f64_asc);
        }
        let t33 = arena.select_f64[i33];
        (t33, t67)
    };

    arena.select_u64.clear();
    arena.select_u64.extend_from_slice(&arena.urgs);
    let i50 = (n - 1) / 2;
    let i25 = (n - 1) / 4;
    let i75 = 3 * (n - 1) / 4;
    arena.select_u64.select_nth_unstable(i50);
    let q50 = arena.select_u64[i50];
    if i25 < i50 {
        arena.select_u64[..i50].select_nth_unstable(i25);
    }
    let q25 = arena.select_u64[i25];
    if i75 > i50 {
        let off = i75 - (i50 + 1);
        arena.select_u64[(i50 + 1)..].select_nth_unstable(off);
    }
    let q75 = arena.select_u64[i75];

    // 3C. 紧凑第二趟扫描 + 8 套栈上微观霍夫曼
    let mut big_buy_5m = [0.0f64; 48];
    let mut day_big_buy = 0.0f64;
    let mut f1_cnt = [0.0f64; 18];
    let mut f1_amt = [0.0f64; 18];
    let mut f3_cnt = [0.0f64; 32];
    let mut f3_amt = [0.0f64; 32];
    let mut f4_cnt = [0.0f64; 54];
    let mut f4_amt = [0.0f64; 54];

    let meta_s = &arena.meta[..n];
    let turn_s = &arena.turnovers[..n];
    let urgs_s = &arena.urgs[..n];

    for k in 0..n {
        let m = meta_s[k];
        if (m & VALID_PX_BIT) == 0 {
            continue;
        }
        let tv = turn_s[k].max(0.0);
        let b5 = (m & 0x3F) as usize;
        let side = ((m >> 6) & 1) as usize;
        if side == 0 && (m & BIG_BUY_BIT) != 0 {
            big_buy_5m[b5] += tv;
            day_big_buy += tv;
        }
        let dp_cat = ((m >> 7) & 3) as usize;
        let dt_cat = ((m >> 9) & 3) as usize;
        let sess = ((m >> 11) & 3) as usize;
        let sz_cat = (tv > t33) as usize + (tv > t67) as usize;
        let act18 = side * 9 + dp_cat * 3 + sz_cat;
        f1_cnt[act18] += 1.0;
        f1_amt[act18] += tv;
        let ampm54 = sess * 18 + act18;
        f4_cnt[ampm54] += 1.0;
        f4_amt[ampm54] += tv;

        let urg = urgs_s[k];
        let u_cat = (urg > q25) as usize + (urg > q50) as usize + (urg > q75) as usize;
        let urg32 = side * 16 + u_cat * 4 + dt_cat;
        f3_cnt[urg32] += 1.0;
        f3_amt[urg32] += tv;
    }

    let ret_day = (tx_st.last_day_px - tx_st.first_day_px) / tx_st.first_day_px;
    let mut pre_tail_px = tx_st.first_day_px;
    for b in 0..42 {
        let lp = tx_st.last_px_5m[b];
        if lp.is_finite() && lp > 0.0 {
            pre_tail_px = lp;
        }
    }
    let tail_start = if pre_tail_px > 0.0 {
        pre_tail_px
    } else if tx_st.first_tail_px.is_finite() && tx_st.first_tail_px > 0.0 {
        tx_st.first_tail_px
    } else {
        tx_st.first_day_px
    };
    let ret_tail30 = (tx_st.last_day_px - tail_start) / tail_start;

    let build_fp = |w: &[f64]| -> Vec<u16> {
        let mut d = vec![0u16; w.len()];
        two_queue_huffman_depths(w, &mut d);
        d
    };
    let fp_depths: [Option<Vec<u16>>; N_FP] = [
        Some(build_fp(&f1_cnt)),
        Some(build_fp(&f1_amt)),
        if mk_st.valid_mkt_snaps >= 2 { Some(build_fp(&mk_st.f2_amt)) } else { None },
        if mk_st.valid_mkt_snaps >= 3 { Some(build_fp(&mk_st.f2_chg)) } else { None },
        Some(build_fp(&f3_cnt)),
        Some(build_fp(&f3_amt)),
        Some(build_fp(&f4_cnt)),
        Some(build_fp(&f4_amt)),
    ];

    arena.trim_if_huge();

    Some(PerStockRaw {
        amt_5m: tx_st.amt_5m,
        buy_5m: tx_st.buy_5m,
        sell_5m: tx_st.sell_5m,
        big_buy_5m,
        ob_bid_sum_5m: mk_st.ob_bid_sum_5m,
        ob_hid_sum_5m: mk_st.ob_hid_sum_5m,
        ob_cnt_5m: mk_st.ob_cnt_5m,
        ret_day,
        ret_tail30,
        day_amt: tx_st.day_amt,
        day_buy_amt: tx_st.day_buy,
        day_sell_amt: tx_st.day_sell,
        day_big_buy_amt: day_big_buy,
        fp_depths,
    })
}
