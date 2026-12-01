//! Level 1 极速列裁剪流式逐笔 CSV 解析器（基于 `fast_csv_reader::with_transaction_csv_bytes`）。
//!
//! 严格 100% 复刻 `fast_csv_reader::read_trade_fast` 行过滤与数值解析口径：
//! - `symbol_field_matches`（兼容深市省略前导零与 `.0` 后缀）；
//! - `date` 匹配（快速字节比对 + `parse_i64_fast` 回退）；
//! - `exchtime != 0`，上午 `09:30:00..=11:30:00` (`34200..=41400`) 与下午 `13:00:00..=14:57:00` (`46800..=53820`) 平移 `-5400s`；
//! - `flag != 32`（兼容 `32` 与 `32.0`，在解析浮点数之前提前拦截撤单行）；
//! - 仅解析 `f0, f2, f4, f7(price), f9(turnover), f10(flag)`，`f8(volume)` 仅在 `turnover <= 0` 的冷路径懒解析，跳过 `f1, f3, f5, f6, f11+`；
//! - 正常时间单调文件直接流式写入 5 条起音合并缓冲 + `counts_1s`，零 `Vec<TradeRecord>` 分配；
//! - 罕见乱序文件自动触发 `#[cold]` 排序回退，保证 100% 逐位一致。

use crate::fast_csv_reader::with_transaction_csv_bytes;

pub const ONSET_MERGE_20MS_US: i64 = 20_000;
pub const ONSET_MERGE_200MS_US: i64 = 200_000;
pub const CONT_AUCTION_SECS: usize = 14_220;

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

const POW10: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

pub struct OnsetStream {
    pub times: Vec<i64>,
    pub secs: Vec<u32>,
    pub amts: Vec<f64>,
}

impl OnsetStream {
    pub fn with_cap(cap: usize, with_amt: bool) -> Self {
        Self {
            times: Vec::with_capacity(cap),
            secs: Vec::with_capacity(cap),
            amts: if with_amt {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.times.clear();
        self.secs.clear();
        self.amts.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.times.len()
    }
}

/// 线程复用解析缓冲（通过 `rayon::map_init` 创建，单日结束即 Drop 释放；堆上保存 56KB 计数数组防栈溢出）
pub struct ParsedStockBuf {
    pub counts_1s: Box<[u32; CONT_AUCTION_SECS]>,
    pub s_all: OnsetStream,
    pub s_buy: OnsetStream,
    pub s_sell: OnsetStream,
    pub s_px: OnsetStream,
    pub s_200: OnsetStream,
    pub s_big75: OnsetStream,
    pub s_big90: OnsetStream,
    pub q_scratch: Vec<f64>,
    pub total_turnover: f64,
    pub has_any_trade: bool,
}

impl ParsedStockBuf {
    pub fn new() -> Self {
        Self {
            counts_1s: vec![0u32; CONT_AUCTION_SECS]
                .into_boxed_slice()
                .try_into()
                .expect("counts_1s len"),
            s_all: OnsetStream::with_cap(16_384, true),
            s_buy: OnsetStream::with_cap(8_192, false),
            s_sell: OnsetStream::with_cap(8_192, false),
            s_px: OnsetStream::with_cap(8_192, false),
            s_200: OnsetStream::with_cap(4_096, false),
            s_big75: OnsetStream::with_cap(4_096, true),
            s_big90: OnsetStream::with_cap(2_048, true),
            q_scratch: Vec::with_capacity(16_384),
            total_turnover: 0.0,
            has_any_trade: false,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.counts_1s.fill(0);
        self.s_all.clear();
        self.s_buy.clear();
        self.s_sell.clear();
        self.s_px.clear();
        self.s_200.clear();
        self.s_big75.clear();
        self.s_big90.clear();
        self.q_scratch.clear();
        self.total_turnover = 0.0;
        self.has_any_trade = false;
    }

    /// 根据全天 `s_all.amts` 用线性时间 `select_nth_unstable_by` 构建 `s_big75` 与 `s_big90`。
    pub fn build_big_streams(&mut self) {
        let m_all = self.s_all.len();
        let (p75, p90) = if m_all >= 4 {
            self.q_scratch.clear();
            self.q_scratch.extend_from_slice(&self.s_all.amts);
            let idx90 = ((m_all - 1) * 9) / 10;
            let idx75 = ((m_all - 1) * 3) / 4;
            let (_, med90, _) = self
                .q_scratch
                .select_nth_unstable_by(idx90, |a, b| a.total_cmp(b));
            let v90 = *med90;
            let v75 = if idx75 < idx90 {
                let (_, med75, _) = self.q_scratch[0..idx90]
                    .select_nth_unstable_by(idx75, |a, b| a.total_cmp(b));
                *med75
            } else {
                v90
            };
            (v75, v90)
        } else {
            (f64::INFINITY, f64::INFINITY)
        };

        for i in 0..m_all {
            let a = self.s_all.amts[i];
            if a >= p75 {
                let t = self.s_all.times[i];
                let s = self.s_all.secs[i];
                self.s_big75.times.push(t);
                self.s_big75.secs.push(s);
                self.s_big75.amts.push(a);
                if a >= p90 {
                    self.s_big90.times.push(t);
                    self.s_big90.secs.push(s);
                    self.s_big90.amts.push(a);
                }
            }
        }
    }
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

/// 零除法连续竞价时钟：缓存当日边界 + 当前秒边界，与 `read_trade_fast` 100% 逐微秒等价。
struct FastDaySecClock {
    inited: bool,
    day_utc_us: i64,
    day_hi: i64,
    morn_lo: i64,
    morn_hi: i64,
    aft_lo: i64,
    aft_hi: i64,
    cur_sec_lo: i64,
    cur_sec_hi: i64,
    cur_raw_sec: u32,
    cur_bin: usize,
}

impl FastDaySecClock {
    #[inline]
    fn new() -> Self {
        Self {
            inited: false,
            day_utc_us: 0,
            day_hi: 0,
            morn_lo: 0,
            morn_hi: 0,
            aft_lo: 0,
            aft_hi: 0,
            cur_sec_lo: i64::MAX,
            cur_sec_hi: i64::MIN,
            cur_raw_sec: 0,
            cur_bin: 0,
        }
    }

    /// 返回 `(adjusted_time_us, raw_sec, bin_1s)`，若不在连续竞价时段返回 `None`。
    #[inline(always)]
    fn classify(&mut self, exchtime_us: i64) -> Option<(i64, u32, usize)> {
        if exchtime_us == 0 {
            return None;
        }
        if !self.inited && exchtime_us > 0 {
            let day_bj_sec = ((exchtime_us / 1_000_000) + 8 * 3600).div_euclid(86_400) * 86_400;
            let day_utc_sec = day_bj_sec - 8 * 3600;
            self.day_utc_us = day_utc_sec * 1_000_000;
            self.day_hi = (day_utc_sec + 86_400) * 1_000_000;
            self.morn_lo = (day_utc_sec + MORNING_START_SEC) * 1_000_000;
            self.morn_hi = (day_utc_sec + MORNING_END_SEC + 1) * 1_000_000;
            self.aft_lo = (day_utc_sec + AFTERNOON_START_SEC) * 1_000_000;
            self.aft_hi = (day_utc_sec + AFTERNOON_END_SEC + 1) * 1_000_000;
            self.inited = true;
        }
        if self.inited && exchtime_us >= self.day_utc_us && exchtime_us < self.day_hi {
            if exchtime_us >= self.morn_lo && exchtime_us < self.morn_hi {
                let final_us = exchtime_us + OFFSET_US;
                if exchtime_us >= self.cur_sec_lo && exchtime_us < self.cur_sec_hi {
                    return Some((final_us, self.cur_raw_sec, self.cur_bin));
                }
                let off_s = (exchtime_us - self.day_utc_us) / 1_000_000;
                let raw_sec = off_s as u32;
                let bin = ((raw_sec - 34_200) as usize).min(7_199);
                self.cur_sec_lo = self.day_utc_us + off_s * 1_000_000;
                self.cur_sec_hi = self.cur_sec_lo + 1_000_000;
                self.cur_raw_sec = raw_sec;
                self.cur_bin = bin;
                return Some((final_us, raw_sec, bin));
            } else if exchtime_us >= self.aft_lo && exchtime_us < self.aft_hi {
                let final_us = exchtime_us + OFFSET_US - SHIFT_US;
                if exchtime_us >= self.cur_sec_lo && exchtime_us < self.cur_sec_hi {
                    return Some((final_us, self.cur_raw_sec, self.cur_bin));
                }
                let off_s = (exchtime_us - self.day_utc_us) / 1_000_000;
                let raw_sec = off_s as u32;
                let bin = 7_200 + ((raw_sec - 46_800) as usize).min(7_019);
                self.cur_sec_lo = self.day_utc_us + off_s * 1_000_000;
                self.cur_sec_hi = self.cur_sec_lo + 1_000_000;
                self.cur_raw_sec = raw_sec;
                self.cur_bin = bin;
                return Some((final_us, raw_sec, bin));
            } else {
                return None;
            }
        }
        // Fallback for non-standard timestamps
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            let rs = day_offset as u32;
            Some((total_us - SHIFT_US, rs, 7_200 + ((rs - 46_800) as usize).min(7_019)))
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            let rs = day_offset as u32;
            Some((total_us, rs, ((rs - 34_200) as usize).min(7_199)))
        } else {
            None
        }
    }
}

/// 在线贪心起音合并状态机（同时维护 all/200ms/buy/sell/pxchg 5 条流 + counts_1s）
struct StreamMerger {
    started: bool,
    last_time_us: i64,

    all_cur_t: i64,
    all_cur_s: u32,
    all_cur_a: f64,

    s200_cur_t: i64,
    s200_cur_s: u32,

    has_buy: bool,
    buy_cur_t: i64,
    buy_cur_s: u32,

    has_sell: bool,
    sell_cur_t: i64,
    sell_cur_s: u32,

    has_px: bool,
    px_cur_t: i64,
    px_cur_s: u32,
    prev_price: f64,
}

impl StreamMerger {
    #[inline]
    fn new() -> Self {
        Self {
            started: false,
            last_time_us: i64::MIN,
            all_cur_t: 0,
            all_cur_s: 0,
            all_cur_a: 0.0,
            s200_cur_t: 0,
            s200_cur_s: 0,
            has_buy: false,
            buy_cur_t: 0,
            buy_cur_s: 0,
            has_sell: false,
            sell_cur_t: 0,
            sell_cur_s: 0,
            has_px: false,
            px_cur_t: 0,
            px_cur_s: 0,
            prev_price: 0.0,
        }
    }

    /// 返回 `false` 表示检测到乱序时间戳，调用方应转入 `#[cold]` 排序回退路径。
    #[inline(always)]
    fn push(
        &mut self,
        time_us: i64,
        raw_sec: u32,
        bin_1s: usize,
        price: f64,
        amt: f64,
        flag: i32,
        buf: &mut ParsedStockBuf,
    ) -> bool {
        if !self.started {
            self.started = true;
            self.last_time_us = time_us;
            buf.has_any_trade = true;
            buf.total_turnover += amt;
            buf.counts_1s[bin_1s] += 1;

            self.all_cur_t = time_us;
            self.all_cur_s = raw_sec;
            self.all_cur_a = amt;

            self.s200_cur_t = time_us;
            self.s200_cur_s = raw_sec;

            if flag == 66 {
                self.has_buy = true;
                self.buy_cur_t = time_us;
                self.buy_cur_s = raw_sec;
            } else if flag == 83 {
                self.has_sell = true;
                self.sell_cur_t = time_us;
                self.sell_cur_s = raw_sec;
            }
            self.prev_price = price;
            return true;
        }

        if time_us < self.last_time_us {
            return false;
        }
        self.last_time_us = time_us;
        buf.total_turnover += amt;
        buf.counts_1s[bin_1s] += 1;

        if time_us - self.all_cur_t < ONSET_MERGE_20MS_US {
            self.all_cur_a += amt;
        } else {
            buf.s_all.times.push(self.all_cur_t);
            buf.s_all.secs.push(self.all_cur_s);
            buf.s_all.amts.push(self.all_cur_a);
            self.all_cur_t = time_us;
            self.all_cur_s = raw_sec;
            self.all_cur_a = amt;
        }

        if time_us - self.s200_cur_t >= ONSET_MERGE_200MS_US {
            buf.s_200.times.push(self.s200_cur_t);
            buf.s_200.secs.push(self.s200_cur_s);
            self.s200_cur_t = time_us;
            self.s200_cur_s = raw_sec;
        }

        if flag == 66 {
            if !self.has_buy {
                self.has_buy = true;
                self.buy_cur_t = time_us;
                self.buy_cur_s = raw_sec;
            } else if time_us - self.buy_cur_t >= ONSET_MERGE_20MS_US {
                buf.s_buy.times.push(self.buy_cur_t);
                buf.s_buy.secs.push(self.buy_cur_s);
                self.buy_cur_t = time_us;
                self.buy_cur_s = raw_sec;
            }
        } else if flag == 83 {
            if !self.has_sell {
                self.has_sell = true;
                self.sell_cur_t = time_us;
                self.sell_cur_s = raw_sec;
            } else if time_us - self.sell_cur_t >= ONSET_MERGE_20MS_US {
                buf.s_sell.times.push(self.sell_cur_t);
                buf.s_sell.secs.push(self.sell_cur_s);
                self.sell_cur_t = time_us;
                self.sell_cur_s = raw_sec;
            }
        }

        if price != self.prev_price {
            if !self.has_px {
                self.has_px = true;
                self.px_cur_t = time_us;
                self.px_cur_s = raw_sec;
            } else if time_us - self.px_cur_t >= ONSET_MERGE_20MS_US {
                buf.s_px.times.push(self.px_cur_t);
                buf.s_px.secs.push(self.px_cur_s);
                self.px_cur_t = time_us;
                self.px_cur_s = raw_sec;
            }
        }
        self.prev_price = price;
        true
    }

    #[inline]
    fn finish(&self, buf: &mut ParsedStockBuf) {
        if !self.started {
            return;
        }
        buf.s_all.times.push(self.all_cur_t);
        buf.s_all.secs.push(self.all_cur_s);
        buf.s_all.amts.push(self.all_cur_a);

        buf.s_200.times.push(self.s200_cur_t);
        buf.s_200.secs.push(self.s200_cur_s);

        if self.has_buy {
            buf.s_buy.times.push(self.buy_cur_t);
            buf.s_buy.secs.push(self.buy_cur_s);
        }
        if self.has_sell {
            buf.s_sell.times.push(self.sell_cur_t);
            buf.s_sell.secs.push(self.sell_cur_s);
        }
        if self.has_px {
            buf.s_px.times.push(self.px_cur_t);
            buf.s_px.secs.push(self.px_cur_s);
        }
    }
}

#[derive(Clone, Copy)]
struct CompactTx {
    time_us: i64,
    raw_sec: u32,
    bin_1s: u16,
    flag: i16,
    price: f64,
    amt: f64,
}

#[inline(always)]
fn parse_line_fields(
    line: &[u8],
    code_bytes: &[u8],
    code_norm: Option<&[u8]>,
    date: i64,
    date_bytes: &[u8],
    clock: &mut FastDaySecClock,
) -> Option<(i64, u32, usize, f64, f64, i32)> {
    let mut lp = 0usize;
    // f0: symbol
    let f0 = next_field(line, &mut lp)?;
    if !symbol_field_matches(f0, code_bytes, code_norm) {
        return None;
    }
    // f1: datetime (skip)
    next_field(line, &mut lp)?;
    // f2: date
    let f2 = next_field(line, &mut lp)?;
    if f2 != date_bytes && parse_i64_fast(f2) != date {
        return None;
    }
    // f3: time (skip)
    next_field(line, &mut lp)?;
    // f4: exchtime (early reject non-continuous-auction before scanning f5..f10)
    let f4 = next_field(line, &mut lp)?;
    let exchtime_us = parse_i64_fast(f4);
    let (time_us, raw_sec, bin_1s) = clock.classify(exchtime_us)?;

    if lp >= line.len() {
        return None;
    }
    // skip f5 (localtime) and f6 (index) -> jump straight to f7 (price)
    let rel_7 = skip_n_commas(&line[lp..], 2)?;
    lp += rel_7;

    let f7 = next_field(line, &mut lp)?;
    let f8 = next_field(line, &mut lp)?;
    let f9 = next_field(line, &mut lp)?;
    let f10 = next_field(line, &mut lp).unwrap_or(&[]);

    // Check flag != 32 BEFORE parsing price / turnover / volume (skips ~45% SZSE rows!)
    let flag: i32 = if f10 == b"66" {
        66
    } else if f10 == b"83" {
        83
    } else if f10 == b"32" || f10 == b"32.0" {
        return None;
    } else if f10.is_empty() {
        0
    } else {
        let fl = parse_i64_fast(f10) as i32;
        if fl == 32 {
            return None;
        }
        fl
    };

    let price = parse_f64_onepass(f7);
    let turnover = parse_f64_onepass(f9);
    let amt = if turnover > 0.0 && turnover.is_finite() {
        turnover
    } else if price > 0.0 {
        let vol = parse_f64_onepass(f8);
        if vol > 0.0 {
            price * vol
        } else {
            0.0
        }
    } else {
        0.0
    };

    Some((time_us, raw_sec, bin_1s, price, amt, flag))
}

#[cold]
fn parse_bytes_sorted_fallback(
    data: &[u8],
    code_bytes: &[u8],
    code_norm: Option<&[u8]>,
    date: i64,
    date_bytes: &[u8],
    buf: &mut ParsedStockBuf,
) {
    buf.reset();
    let mut rows: Vec<CompactTx> = Vec::with_capacity(data.len() / 80 + 16);
    let mut clock = FastDaySecClock::new();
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
        if let Some((time_us, raw_sec, bin_1s, price, amt, flag)) =
            parse_line_fields(line, code_bytes, code_norm, date, date_bytes, &mut clock)
        {
            rows.push(CompactTx {
                time_us,
                raw_sec,
                bin_1s: bin_1s as u16,
                flag: flag as i16,
                price,
                amt,
            });
        }
    }
    rows.sort_by_key(|t| t.time_us);
    let mut merger = StreamMerger::new();
    for r in &rows {
        merger.push(
            r.time_us,
            r.raw_sec,
            r.bin_1s as usize,
            r.price,
            r.amt,
            r.flag as i32,
            buf,
        );
    }
    merger.finish(buf);
}

/// 读取并流式解析单只股票逐笔 CSV。
/// 底层唯一走 `crate::fast_csv_reader::with_transaction_csv_bytes`（TLS 缓冲复用 + `POSIX_FADV_DONTNEED`）。
pub fn read_and_stream_trade(
    code: &str,
    date: i64,
    date_bytes: &[u8],
    buf: &mut ParsedStockBuf,
) -> std::io::Result<()> {
    buf.reset();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);

    with_transaction_csv_bytes(code, date, |data| {
        let mut clock = FastDaySecClock::new();
        let mut merger = StreamMerger::new();
        let mut pos = 0usize;
        let dlen = data.len();
        let mut unsorted = false;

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
            if let Some((time_us, raw_sec, bin_1s, price, amt, flag)) =
                parse_line_fields(line, code_bytes, code_norm, date, date_bytes, &mut clock)
            {
                if !merger.push(time_us, raw_sec, bin_1s, price, amt, flag, buf) {
                    unsorted = true;
                    break;
                }
            }
        }

        if unsorted {
            parse_bytes_sorted_fallback(data, code_bytes, code_norm, date, date_bytes, buf);
        } else {
            merger.finish(buf);
        }
        if buf.has_any_trade {
            buf.build_big_streams();
        }
    })?;

    Ok(())
}
