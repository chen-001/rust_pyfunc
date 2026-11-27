//! 第二层：盘口与逐笔成交的多时段、多字母表离散化模块（流式零拷贝列裁剪 + 扁平零分配 + SWAR + 嵌套后缀哈希）。
//!
//! 关键设计：
//! - 3 个连续竞价基础时段（均已做下午前移 90 分钟拼合，剔除开收盘集合竞价与午休）：
//!   1. `all`（全天 09:30–14:57，14,220s，30s 一格 → 474 格）
//!   2. `pm` （下午 13:00–14:57，7,020s，15s 一格 → 468 格）
//!   3. `tail`（尾盘 14:27–14:57，1,800s，5s 一格 → 360 格）
//! - 6 套语义鲜明的 9 状态字母表（0 = 静默格，1..=8 = 八种有效微观行为）
//! - 扁平存储布局：`MarketDaySnap` 整日仅 1 块连续 `seq_data: Vec<u8>`（每股连续 7,812 字节），
//!   彻底消灭 55 万+ 次堆分配；
//! - 全部底层 Level2 读取唯一经 `super::reader` 委托 `crate::fast_csv_reader`；
//! - 每线程编码工作区经 `rayon::for_each_init` 承载并在批读结束后立即释放，无 TLS 常驻大缓冲，单函数栈帧 < 4 KB。

use super::csv_scan::{find_byte, find_commas_up_to};
use super::data_io::{cxl_available_with_flags, present_whitelisted_stocks, Whitelist};
use super::reader::{
    read_market_fast_inner, read_trade_fast_inner, with_market_csv_chunks,
    with_transaction_csv_chunks, MarketRecord, TradeRecord,
};
use rayon::prelude::*;

pub const N_WIN: usize = 3;
pub const N_ALPHA: usize = 6;
pub const K_STATES: usize = 9; // 0 = 静默，1..=8 = 有效行为态

/// 时段参数：(起始偏移秒, 格子宽度秒, 格子总数)
pub const WIN_SPECS: [(i64, i64, usize); N_WIN] = [
    (0, 30, 474),     // 09:30 - 14:57, 30s * 474 = 14,220s
    (7_200, 15, 468), // 13:00 - 14:57, 15s * 468 = 7,020s
    (12_420, 5, 360), // 14:27 - 14:57,  5s * 360 = 1,800s
];

const MAX_L: usize = 474;

/// 扁平单股序列字节布局：
/// `[wi=0: 6 * 474 = 2844B][wi=1: 6 * 468 = 2808B][wi=2: 6 * 360 = 2160B]`，合计 7,812 字节
pub const WIN_BYTE_OFFSETS: [usize; N_WIN] = [
    0,
    N_ALPHA * 474,
    N_ALPHA * 474 + N_ALPHA * 468,
];
pub const STOCK_SEQ_BYTES: usize = N_ALPHA * (474 + 468 + 360); // 7,812

pub const ALPHA_NAMES: [&str; N_ALPHA] = [
    "vol_dir",
    "cxl_act",
    "cxl_ratio",
    "rhythm_jump",
    "size_split",
    "book_state",
];

pub const ALPHA_USES_CXL: [bool; N_ALPHA] = [false, true, true, false, false, false];

const SEC_US: i64 = 1_000_000;
const OPEN_US: i64 = (9 * 3600 + 30 * 60) * SEC_US;
const DAY_END_OFFSET_US: i64 = 14_220 * SEC_US;
const PM_OFF_US: i64 = 7_200 * SEC_US;
const TAIL_OFF_US: i64 = 12_420 * SEC_US;
const W0_US: i64 = 30 * SEC_US;
const W1_US: i64 = 15 * SEC_US;
const W2_US: i64 = 5 * SEC_US;

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
const DAY_US: i64 = 86_400 * SEC_US;

const POW10: [f64; 19] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];

#[derive(Clone)]
pub struct MarketDaySnap {
    pub date: i64,
    pub sids: Vec<u32>,
    /// 连续扁平序列缓冲，长度 = `sids.len() * STOCK_SEQ_BYTES`
    pub seq_data: Vec<u8>,
}

impl MarketDaySnap {
    #[inline(always)]
    pub fn n_stocks(&self) -> usize {
        self.sids.len()
    }

    #[inline(always)]
    pub fn sid(&self, pos: usize) -> usize {
        self.sids[pos] as usize
    }

    #[inline(always)]
    pub fn seq(&self, pos: usize, wi: usize, ai: usize) -> &[u8] {
        let l = WIN_SPECS[wi].2;
        let off = pos * STOCK_SEQ_BYTES + WIN_BYTE_OFFSETS[wi] + ai * l;
        &self.seq_data[off..(off + l)]
    }

    /// 构建 `sid -> pos 下标` 的定长数组映射（`u32::MAX` 表示当日不在场），O(1) 确定性访问
    pub fn sid_lookup(&self, n_wl: usize) -> Vec<u32> {
        let mut lut = vec![u32::MAX; n_wl];
        for (idx, &sid_u32) in self.sids.iter().enumerate() {
            let sid = sid_u32 as usize;
            if sid < n_wl {
                lut[sid] = idx as u32;
            }
        }
        lut
    }
}

/// 紧凑单缓存行哈希槽（key 与稠密 order_vols 下标 oid 位于同一 16 字节，探测仅 1 次缓存行读）
#[derive(Clone, Copy)]
struct HtSlot {
    key: i64,
    oid: u32,
}

/// 精简的待大单判定成交记录（24 字节，复用工作区 Vec；入表后 `act` 原地覆写为稠密 `oid`）
#[derive(Clone, Copy)]
struct BigOrderRec {
    act: i64,
    vol: f64,
    b0: u16,
    b1: u16,
    b2: u16,
    is_buy: u8,
}

/// 单个时间窗口的累加器（堆分配 `Vec` 承载，栈尺寸仅 336 B；每线程初始化一次复用于全批股票）
struct WinAccum {
    vol: Vec<f64>,
    buy: Vec<f64>,
    sell: Vec<f64>,
    big_buy: Vec<f64>,
    big_sell: Vec<f64>,
    n_tr: Vec<f64>,
    age_wsum: Vec<f64>,
    age_w: Vec<f64>,
    cxl_bid: Vec<f64>,
    cxl_ask: Vec<f64>,
    mk_valid: Vec<u8>,
    mk_im: Vec<f64>,
    mk_sp: Vec<f64>,
    mk_top3: Vec<f64>,
}

impl WinAccum {
    fn new() -> Self {
        Self {
            vol: vec![0.0; MAX_L],
            buy: vec![0.0; MAX_L],
            sell: vec![0.0; MAX_L],
            big_buy: vec![0.0; MAX_L],
            big_sell: vec![0.0; MAX_L],
            n_tr: vec![0.0; MAX_L],
            age_wsum: vec![0.0; MAX_L],
            age_w: vec![0.0; MAX_L],
            cxl_bid: vec![0.0; MAX_L],
            cxl_ask: vec![0.0; MAX_L],
            mk_valid: vec![0; MAX_L],
            mk_im: vec![0.0; MAX_L],
            mk_sp: vec![0.0; MAX_L],
            mk_top3: vec![0.0; MAX_L],
        }
    }

    #[inline]
    fn clear(&mut self, l: usize) {
        self.vol[..l].fill(0.0);
        self.buy[..l].fill(0.0);
        self.sell[..l].fill(0.0);
        self.big_buy[..l].fill(0.0);
        self.big_sell[..l].fill(0.0);
        self.n_tr[..l].fill(0.0);
        self.age_wsum[..l].fill(0.0);
        self.age_w[..l].fill(0.0);
        self.cxl_bid[..l].fill(0.0);
        self.cxl_ask[..l].fill(0.0);
        self.mk_valid[..l].fill(0);
    }

    #[inline]
    fn clear_mk(&mut self, l: usize) {
        self.mk_valid[..l].fill(0);
    }
}

/// 每线程编码工作区：经 `rayon::for_each_init` 按需创建并随并行任务结束立即释放（零 TLS 常驻内存，栈占用 ~1.2 KB）
struct StockEncodeWork {
    wins: [WinAccum; N_WIN],
    big_recs: Vec<BigOrderRec>,
    ht_slots: Vec<HtSlot>,
    ht_used: Vec<u32>,
    order_vols: Vec<f64>,
    scratch_f64: Vec<f64>,
    imb: Vec<f64>,
    spread: Vec<f64>,
    depth_chg: Vec<f64>,
    avg_sz: Vec<f64>,
    mean_age: Vec<f64>,
}

impl StockEncodeWork {
    fn new() -> Self {
        Self {
            wins: [WinAccum::new(), WinAccum::new(), WinAccum::new()],
            big_recs: Vec::with_capacity(65_536),
            ht_slots: vec![HtSlot { key: 0, oid: 0 }; 1 << 18],
            ht_used: Vec::with_capacity(65_536),
            order_vols: Vec::with_capacity(65_536),
            scratch_f64: Vec::with_capacity(65_536),
            imb: vec![f64::NAN; MAX_L],
            spread: vec![f64::NAN; MAX_L],
            depth_chg: vec![0.0; MAX_L],
            avg_sz: vec![0.0; MAX_L],
            mean_age: vec![f64::NAN; MAX_L],
        }
    }

    #[inline]
    fn reset_for_stock(&mut self) {
        for wi in 0..N_WIN {
            self.wins[wi].clear(WIN_SPECS[wi].2);
        }
        self.big_recs.clear();
    }
}

// ========================= 快速且 100% 等价原版的字节解析函数 =========================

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
fn symbol_field_matches(field: &[u8], code_bytes: &[u8]) -> bool {
    if field == code_bytes {
        return true;
    }
    match (
        normalize_symbol_digits(field),
        normalize_symbol_digits(code_bytes),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// SWAR 8 字节 ASCII 数字解析（数学充要校验全为 `'0'..='9'`，无循环无分支）
#[inline(always)]
fn parse_u64_8digits_swar(bytes: &[u8]) -> Option<u64> {
    let raw = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let sub = raw.wrapping_sub(0x3030_3030_3030_3030);
    let check = (raw | raw.wrapping_add(0x4646_4646_4646_4646) | sub) & 0x8080_8080_8080_8080;
    if check != 0 {
        return None;
    }
    let lo1 = (sub & 0x00FF_00FF_00FF_00FF).wrapping_mul(10);
    let hi1 = (sub >> 8) & 0x00FF_00FF_00FF_00FF;
    let v1 = lo1.wrapping_add(hi1);
    let lo2 = (v1 & 0x0000_FFFF_0000_FFFF).wrapping_mul(100);
    let hi2 = (v1 >> 16) & 0x0000_FFFF_0000_FFFF;
    let v2 = lo2.wrapping_add(hi2);
    Some((v2 & 0xFFFF_FFFF).wrapping_mul(10000).wrapping_add(v2 >> 32))
}

#[inline(always)]
fn parse_exchtime_fast(bytes: &[u8]) -> i64 {
    if bytes.len() == 16 {
        if let (Some(hi), Some(lo)) = (
            parse_u64_8digits_swar(&bytes[0..8]),
            parse_u64_8digits_swar(&bytes[8..16]),
        ) {
            return (hi * 100_000_000 + lo) as i64;
        }
    }
    parse_i64_fast(bytes)
}

#[inline(always)]
fn parse_i64_fast(bytes: &[u8]) -> i64 {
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
    if neg {
        -val
    } else {
        val
    }
}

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
        if !c.is_ascii_digit() {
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
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            int_part = int_part * 10.0 + (bytes[i] - b'0') as f64;
            i += 1;
        }
        let mut frac = 0.0f64;
        let mut scale = 1.0f64;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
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
fn parse_f64_fast(bytes: &[u8]) -> f64 {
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

    let mut int_u: u64 = 0;
    let mut int_digits = 0usize;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d <= 9 {
            int_u = int_u * 10 + d as u64;
            int_digits += 1;
            i += 1;
            if int_digits > 15 {
                return parse_f64_fallback(bytes);
            }
        } else {
            break;
        }
    }
    if i == len {
        let v = int_u as f64;
        return if neg { -v } else { v };
    }
    if bytes[i] == b'.' {
        i += 1;
        let mut frac_u: u64 = 0;
        let mut frac_digits = 0usize;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d <= 9 {
                frac_u = frac_u * 10 + d as u64;
                frac_digits += 1;
                i += 1;
                if frac_digits > 15 {
                    return parse_f64_fallback(bytes);
                }
            } else {
                return parse_f64_fallback(bytes);
            }
        }
        let v = if frac_u == 0 {
            int_u as f64
        } else {
            (int_u as f64) + (frac_u as f64) / POW10[frac_digits]
        };
        return if neg { -v } else { v };
    }
    parse_f64_fallback(bytes)
}

#[inline(always)]
fn turnover_is_positive(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let b0 = bytes[0];
    if (b'1'..=b'9').contains(&b0) {
        for &b in &bytes[1..] {
            if !(b.is_ascii_digit() || b == b'.') {
                return parse_f64_fast(bytes) > 0.0;
            }
        }
        return true;
    }
    if b0 == b'0' {
        let mut seen_nonzero = false;
        for &b in &bytes[1..] {
            if (b'1'..=b'9').contains(&b) {
                seen_nonzero = true;
            } else if b != b'0' && b != b'.' {
                return parse_f64_fast(bytes) > 0.0;
            }
        }
        return seen_nonzero;
    }
    parse_f64_fast(bytes) > 0.0
}

#[inline(always)]
fn format_date_stack(date: i64, out: &mut [u8; 20]) -> usize {
    let mut v = date;
    let mut tmp = [0u8; 20];
    let mut n = 0usize;
    if v <= 0 {
        out[0] = b'0';
        return 1;
    }
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    for i in 0..n {
        out[i] = tmp[n - 1 - i];
    }
    n
}

#[inline(always)]
fn field_at<'a, const K: usize>(
    line: &'a [u8],
    commas: &[usize; K],
    n_commas: usize,
    col: usize,
) -> &'a [u8] {
    if col == 0 {
        if n_commas > 0 {
            &line[..commas[0]]
        } else {
            line
        }
    } else if col < n_commas {
        &line[(commas[col - 1] + 1)..commas[col]]
    } else if col == n_commas {
        &line[(commas[col - 1] + 1)..]
    } else {
        &[]
    }
}

#[inline(always)]
fn parse_flag_fast(f: &[u8]) -> i32 {
    if f.len() == 2 {
        match (f[0], f[1]) {
            (b'6', b'6') => return 66,
            (b'8', b'3') => return 83,
            (b'3', b'2') => return 32,
            _ => {}
        }
    } else if f.len() == 4 && f[2] == b'.' && f[3] == b'0' {
        match (f[0], f[1]) {
            (b'6', b'6') => return 66,
            (b'8', b'3') => return 83,
            (b'3', b'2') => return 32,
            _ => {}
        }
    }
    if f.is_empty() {
        0
    } else {
        parse_i64_fast(f) as i32
    }
}

/// 零除法连续竞价时间窗状态机（首条合法行锁定 `day_base_us` 后全程仅需整数比较与加减）
#[derive(Clone, Copy)]
struct DayTimeBounds {
    initialized: bool,
    day_base_us: i64,
    day_open_us: i64,
    day_lo_exch: i64,
    day_hi_exch: i64,
    morn_lo_exch: i64,
    morn_hi_exch: i64,
    aft_lo_exch: i64,
    aft_hi_exch: i64,
}

impl DayTimeBounds {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            initialized: false,
            day_base_us: 0,
            day_open_us: 0,
            day_lo_exch: 0,
            day_hi_exch: 0,
            morn_lo_exch: 0,
            morn_hi_exch: 0,
            aft_lo_exch: 0,
            aft_hi_exch: 0,
        }
    }

    #[inline(always)]
    fn init_from_day_base(&mut self, day_base_us: i64) {
        self.initialized = true;
        self.day_base_us = day_base_us;
        self.day_open_us = day_base_us + OPEN_US;
        let lo = day_base_us - OFFSET_US;
        self.day_lo_exch = lo;
        self.day_hi_exch = lo + DAY_US;
        self.morn_lo_exch = lo + MORNING_START_SEC * SEC_US;
        self.morn_hi_exch = lo + (MORNING_END_SEC + 1) * SEC_US - 1;
        self.aft_lo_exch = lo + AFTERNOON_START_SEC * SEC_US;
        self.aft_hi_exch = lo + (AFTERNOON_END_SEC + 1) * SEC_US - 1;
    }

    /// 返回 `Ok(Some((final_us, rel_us)))` 表示合法连续竞价行，`Ok(None)` 表示非连续竞价跳过，`Err(())` 表示跨日异常需回退
    #[inline(always)]
    fn classify_exchtime(&mut self, exchtime_us: i64) -> Result<Option<(i64, i64)>, ()> {
        if self.initialized {
            if exchtime_us >= self.morn_lo_exch && exchtime_us <= self.morn_hi_exch {
                let final_us = exchtime_us + OFFSET_US;
                return Ok(Some((final_us, exchtime_us - self.morn_lo_exch)));
            }
            if exchtime_us >= self.aft_lo_exch && exchtime_us <= self.aft_hi_exch {
                let final_us = exchtime_us + (OFFSET_US - SHIFT_US);
                return Ok(Some((
                    final_us,
                    (exchtime_us - self.aft_lo_exch) + PM_OFF_US,
                )));
            }
            if exchtime_us >= self.day_lo_exch && exchtime_us < self.day_hi_exch {
                return Ok(None);
            }
            // 仅在极端跨日时走原除法路径核对是否落在连续竞价
            let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
            if (AFTERNOON_START_SEC..=AFTERNOON_END_SEC).contains(&day_offset)
                || (MORNING_START_SEC..=MORNING_END_SEC).contains(&day_offset)
            {
                return Err(());
            }
            return Ok(None);
        }

        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        let final_us = if (AFTERNOON_START_SEC..=AFTERNOON_END_SEC).contains(&day_offset) {
            total_us - SHIFT_US
        } else if (MORNING_START_SEC..=MORNING_END_SEC).contains(&day_offset) {
            total_us
        } else {
            return Ok(None);
        };
        let base = final_us - final_us.rem_euclid(DAY_US);
        self.init_from_day_base(base);
        let rel_us = final_us - self.day_open_us;
        if rel_us < 0 {
            return Err(());
        }
        Ok(Some((final_us, rel_us)))
    }
}

/// 单调递增 `rel_us` 步进式分箱游标（零 64-bit 除法！）
#[derive(Clone, Copy)]
struct MonoBinCursor {
    b0: usize,
    next0: i64,
    b1: usize,
    next1: i64,
    b2: usize,
    next2: i64,
}

impl MonoBinCursor {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            b0: 0,
            next0: W0_US,
            b1: 0,
            next1: PM_OFF_US + W1_US,
            b2: 0,
            next2: TAIL_OFF_US + W2_US,
        }
    }

    #[inline(always)]
    fn step(&mut self, rel_us: i64) -> (usize, bool, usize, bool, usize) {
        while rel_us >= self.next0 && self.b0 < 473 {
            self.b0 += 1;
            self.next0 += W0_US;
        }
        let in_pm = rel_us >= PM_OFF_US;
        if in_pm {
            while rel_us >= self.next1 && self.b1 < 467 {
                self.b1 += 1;
                self.next1 += W1_US;
            }
        }
        let in_tail = rel_us >= TAIL_OFF_US;
        if in_tail {
            while rel_us >= self.next2 && self.b2 < 359 {
                self.b2 += 1;
                self.next2 += W2_US;
            }
        }
        (self.b0, in_pm, self.b1, in_tail, self.b2)
    }
}

// ========================= 统计辅助与字母编码核心 =========================

#[inline]
fn median_positive(vals: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    for &v in vals {
        if v.is_finite() && v > 0.0 {
            scratch.push(v);
        }
    }
    if scratch.is_empty() {
        return 1.0;
    }
    let mid = scratch.len() / 2;
    let (_, m_ref, _) = scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    (*m_ref).max(1e-9)
}

#[inline]
fn median_finite(vals: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    for &v in vals {
        if v.is_finite() {
            scratch.push(v);
        }
    }
    if scratch.is_empty() {
        return 0.0;
    }
    let mid = scratch.len() / 2;
    let (_, m_ref, _) = scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *m_ref
}

/// 嵌套后缀 O(N) 单缓存行开放寻址哈希 + 稠密 `order_vols`（常驻 L1/L2 Cache，零稀疏随机回查！）
fn compute_nested_big_orders(work: &mut StockEncodeWork, idx_pm: usize, idx_tail: usize) {
    let m = work.big_recs.len();
    if m == 0 {
        return;
    }
    let cap = (m + (m >> 1)).next_power_of_two().max(256);
    if work.ht_slots.len() < cap {
        work.ht_slots.resize(cap, HtSlot { key: 0, oid: 0 });
    }
    let mask = cap - 1;
    work.ht_used.clear();
    work.order_vols.clear();

    let insert_range = |lo: usize,
                        hi: usize,
                        recs: &mut [BigOrderRec],
                        ht_slots: &mut [HtSlot],
                        ht_used: &mut Vec<u32>,
                        order_vols: &mut Vec<f64>| {
        let mut last_act = i64::MIN;
        let mut last_oid = 0usize;
        for i in lo..hi {
            let rec = unsafe { recs.get_unchecked_mut(i) };
            let act = rec.act;
            let vol = rec.vol;
            if act == last_act {
                unsafe {
                    *order_vols.get_unchecked_mut(last_oid) += vol;
                }
                rec.act = last_oid as i64;
                continue;
            }
            let mut s = ((act as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
            loop {
                let slot = unsafe { ht_slots.get_unchecked_mut(s) };
                if slot.key == act {
                    let oid = slot.oid as usize;
                    unsafe {
                        *order_vols.get_unchecked_mut(oid) += vol;
                    }
                    rec.act = oid as i64;
                    last_act = act;
                    last_oid = oid;
                    break;
                }
                if slot.key == 0 {
                    let oid = order_vols.len();
                    slot.key = act;
                    slot.oid = oid as u32;
                    order_vols.push(vol);
                    ht_used.push(s as u32);
                    rec.act = oid as i64;
                    last_act = act;
                    last_oid = oid;
                    break;
                }
                s = (s + 1) & mask;
            }
        }
    };

    // 1. tail: [idx_tail..m)
    if idx_tail < m {
        insert_range(
            idx_tail,
            m,
            &mut work.big_recs,
            &mut work.ht_slots,
            &mut work.ht_used,
            &mut work.order_vols,
        );
        if !work.order_vols.is_empty() {
            work.scratch_f64.clear();
            work.scratch_f64.extend_from_slice(&work.order_vols);
            let q_idx = (work.scratch_f64.len() * 85 / 100).min(work.scratch_f64.len() - 1);
            let (_, thr_ref, _) = work
                .scratch_f64
                .select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
            let thr = *thr_ref;
            let w2 = &mut work.wins[2];
            for i in idx_tail..m {
                let rec = unsafe { *work.big_recs.get_unchecked(i) };
                if unsafe { *work.order_vols.get_unchecked(rec.act as usize) } >= thr {
                    let b = rec.b2 as usize;
                    if rec.is_buy != 0 {
                        w2.big_buy[b] += rec.vol;
                    } else {
                        w2.big_sell[b] += rec.vol;
                    }
                }
            }
        }
    }

    // 2. pm: [idx_pm..m)
    if idx_pm < m {
        if idx_pm < idx_tail {
            insert_range(
                idx_pm,
                idx_tail,
                &mut work.big_recs,
                &mut work.ht_slots,
                &mut work.ht_used,
                &mut work.order_vols,
            );
        }
        if !work.order_vols.is_empty() {
            work.scratch_f64.clear();
            work.scratch_f64.extend_from_slice(&work.order_vols);
            let q_idx = (work.scratch_f64.len() * 85 / 100).min(work.scratch_f64.len() - 1);
            let (_, thr_ref, _) = work
                .scratch_f64
                .select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
            let thr = *thr_ref;
            let w1 = &mut work.wins[1];
            for i in idx_pm..m {
                let rec = unsafe { *work.big_recs.get_unchecked(i) };
                if unsafe { *work.order_vols.get_unchecked(rec.act as usize) } >= thr {
                    let b = rec.b1 as usize;
                    if rec.is_buy != 0 {
                        w1.big_buy[b] += rec.vol;
                    } else {
                        w1.big_sell[b] += rec.vol;
                    }
                }
            }
        }
    }

    // 3. all: [0..m)
    if idx_pm > 0 {
        insert_range(
            0,
            idx_pm,
            &mut work.big_recs,
            &mut work.ht_slots,
            &mut work.ht_used,
            &mut work.order_vols,
        );
    }
    if !work.order_vols.is_empty() {
        work.scratch_f64.clear();
        work.scratch_f64.extend_from_slice(&work.order_vols);
        let q_idx = (work.scratch_f64.len() * 85 / 100).min(work.scratch_f64.len() - 1);
        let (_, thr_ref, _) = work
            .scratch_f64
            .select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
        let thr = *thr_ref;
        let w0 = &mut work.wins[0];
        for i in 0..m {
            let rec = unsafe { *work.big_recs.get_unchecked(i) };
            if unsafe { *work.order_vols.get_unchecked(rec.act as usize) } >= thr {
                let b = rec.b0 as usize;
                if rec.is_buy != 0 {
                    w0.big_buy[b] += rec.vol;
                } else {
                    w0.big_sell[b] += rec.vol;
                }
            }
        }
    }

    // 仅清零用过的哈希槽（单缓存行写，零重新分配！）
    for &s in &work.ht_used {
        unsafe {
            work.ht_slots.get_unchecked_mut(s as usize).key = 0;
        }
    }
}

/// 将单窗口累加器零分配直写进扁平输出槽 `dst_win`（长度 `N_ALPHA * l`）
fn finalize_window_into(
    work: &mut StockEncodeWork,
    wi: usize,
    need_cxl: bool,
    dst_win: &mut [u8],
) {
    let l = WIN_SPECS[wi].2;
    dst_win.fill(0);

    let mut last_state: Option<(f64, f64, f64)> = None;
    let mut prev_depth = f64::NAN;
    {
        let w = &work.wins[wi];
        for b in 0..l {
            work.imb[b] = f64::NAN;
            work.spread[b] = f64::NAN;
            work.depth_chg[b] = 0.0;
            if w.mk_valid[b] != 0 {
                last_state = Some((w.mk_im[b], w.mk_sp[b], w.mk_top3[b]));
            }
            if let Some((im, sp, d3)) = last_state {
                work.imb[b] = im;
                work.spread[b] = sp;
                if prev_depth.is_finite() && prev_depth > 0.0 {
                    work.depth_chg[b] = (d3 - prev_depth) / prev_depth;
                }
                prev_depth = d3;
            }
        }
        for b in 0..l {
            work.avg_sz[b] = if w.n_tr[b] > 0.0 {
                w.vol[b] / w.n_tr[b]
            } else {
                0.0
            };
            work.mean_age[b] = if w.age_w[b] > 0.0 {
                w.age_wsum[b] / w.age_w[b]
            } else {
                f64::NAN
            };
        }
    }

    let med_vol = median_positive(&work.wins[wi].vol[..l], &mut work.scratch_f64);
    let med_ntr = median_positive(&work.wins[wi].n_tr[..l], &mut work.scratch_f64);
    let med_sz = median_positive(&work.avg_sz[..l], &mut work.scratch_f64);
    let med_age = median_finite(&work.mean_age[..l], &mut work.scratch_f64);
    let med_sp = median_positive(&work.spread[..l], &mut work.scratch_f64);

    let (o0, rest) = dst_win.split_at_mut(l);
    let (o1, rest) = rest.split_at_mut(l);
    let (o2, rest) = rest.split_at_mut(l);
    let (o3, rest) = rest.split_at_mut(l);
    let (o4, o5) = rest.split_at_mut(l);

    let w = &work.wins[wi];
    for b in 0..l {
        let v = w.vol[b];

        // 0: vol_dir
        if v > 0.0 {
            let bs_sum = w.buy[b] + w.sell[b];
            let net = if bs_sum > 0.0 {
                (w.buy[b] - w.sell[b]) / bs_sum
            } else {
                0.0
            };
            let rel_v = v / med_vol;
            let mag_tier = if rel_v >= 2.2 {
                0
            } else if rel_v >= 1.15 {
                1
            } else if rel_v >= 0.55 {
                2
            } else {
                3
            };
            o0[b] = if net >= 0.0 {
                (1 + mag_tier) as u8
            } else {
                (8 - mag_tier) as u8
            };
        }

        // 1 & 2: cxl_act & cxl_ratio
        if need_cxl {
            let c_tot = w.cxl_bid[b] + w.cxl_ask[b];
            if v > 0.0 || c_tot > 0.0 {
                let c_share = c_tot / (v + c_tot + 1e-9);
                let c_imb = (w.cxl_ask[b] - w.cxl_bid[b]) / (c_tot + 1e-9);
                let bs_imb = (w.buy[b] - w.sell[b]) / (w.buy[b] + w.sell[b] + 1e-9);
                if c_share >= 0.42 || (c_share >= 0.25 && c_imb.abs() >= 0.35) {
                    if c_imb >= 0.0 {
                        o1[b] = if c_share >= 0.55 || w.cxl_ask[b] >= 0.8 * med_vol {
                            3
                        } else {
                            4
                        };
                    } else {
                        o1[b] = if c_share >= 0.55 || w.cxl_bid[b] >= 0.8 * med_vol {
                            6
                        } else {
                            5
                        };
                    }
                } else if bs_imb >= 0.0 {
                    let big_sh = w.big_buy[b] / (w.buy[b] + 1e-9);
                    o1[b] = if big_sh >= 0.45 || v >= 1.6 * med_vol {
                        1
                    } else {
                        2
                    };
                } else {
                    let big_sh = w.big_sell[b] / (w.sell[b] + 1e-9);
                    o1[b] = if big_sh >= 0.45 || v >= 1.6 * med_vol {
                        8
                    } else {
                        7
                    };
                }

                let net_bull = (w.buy[b] - w.sell[b] + 0.7 * (w.cxl_ask[b] - w.cxl_bid[b]))
                    / (v + 0.7 * c_tot + 1e-9);
                let tier_c = if c_share >= 0.60 {
                    0
                } else if c_share >= 0.38 {
                    1
                } else if c_share >= 0.18 {
                    2
                } else {
                    3
                };
                o2[b] = if net_bull >= 0.0 {
                    (1 + tier_c) as u8
                } else {
                    (8 - tier_c) as u8
                };
            }
        }

        // 3: rhythm_jump & 4: size_split
        if w.n_tr[b] > 0.0 {
            let fast = w.n_tr[b] >= med_ntr;
            let big_jump = work.mean_age[b].is_finite() && work.mean_age[b] >= med_age;
            let bull = w.buy[b] >= w.sell[b];
            let sub = match (fast, big_jump) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            };
            o3[b] = if bull {
                (1 + sub) as u8
            } else {
                (8 - sub) as u8
            };

            let large_avg = work.avg_sz[b] >= med_sz;
            let sub4 = match (fast, large_avg) {
                (true, true) => 0,
                (false, true) => 1,
                (true, false) => 2,
                (false, false) => 3,
            };
            o4[b] = if bull {
                (1 + sub4) as u8
            } else {
                (8 - sub4) as u8
            };
        }

        // 5: book_state
        if work.imb[b].is_finite() {
            let tight = work.spread[b].is_finite() && work.spread[b] <= 1.05 * med_sp;
            let adding = work.depth_chg[b] >= 0.0;
            let sub = match (tight, adding) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            };
            o5[b] = if work.imb[b] >= 0.0 {
                (1 + sub) as u8
            } else {
                (8 - sub) as u8
            };
        }
    }
}

// ========================= 乱序/异常安全回退路径（100% 原始逻辑） =========================

#[inline]
fn active_passive_rec(t: &TradeRecord) -> (i64, i64) {
    match t.flag {
        66 => (t.bid_order, t.ask_order),
        83 => (t.ask_order, t.bid_order),
        _ => (0, 0),
    }
}

fn mark_big_orders_fallback(ts: &[TradeRecord], scratch_f64: &mut Vec<f64>) -> Vec<bool> {
    if ts.is_empty() {
        return Vec::new();
    }
    let mut pairs: Vec<(i64, f64)> = Vec::with_capacity(ts.len());
    for t in ts {
        let (a, _) = active_passive_rec(t);
        if a > 0 {
            pairs.push((a, t.volume));
        }
    }
    if pairs.is_empty() {
        return vec![false; ts.len()];
    }
    pairs.sort_unstable_by(|x, y| x.0.cmp(&y.0));
    let mut agg: Vec<(i64, f64)> = Vec::with_capacity(pairs.len());
    for (id, v) in pairs {
        if let Some(last) = agg.last_mut() {
            if last.0 == id {
                last.1 += v;
                continue;
            }
        }
        agg.push((id, v));
    }
    scratch_f64.clear();
    scratch_f64.extend(agg.iter().map(|x| x.1));
    let q_idx = (scratch_f64.len() * 85 / 100).min(scratch_f64.len() - 1);
    let (_, thr_ref, _) = scratch_f64.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
    let thr = *thr_ref;

    let mut out = vec![false; ts.len()];
    for i in 0..ts.len() {
        let (a, _) = active_passive_rec(&ts[i]);
        if a > 0 {
            if let Ok(k) = agg.binary_search_by(|x| x.0.cmp(&a)) {
                out[i] = agg[k].1 >= thr;
            }
        }
    }
    out
}

fn slice_time<T>(v: &[T], lo: i64, hi: i64, f: impl Fn(&T) -> i64) -> &[T] {
    let a = v.partition_point(|x| f(x) < lo);
    let b = v.partition_point(|x| f(x) <= hi);
    &v[a..b.max(a)]
}

fn fill_market_accum_from_records(
    w: &mut WinAccum,
    mk_w: &[MarketRecord],
    win_lo_us: i64,
    width_us: i64,
    l: usize,
) {
    let mut p_mk = 0usize;
    for b in 0..l {
        let bin_end = win_lo_us + width_us * ((b + 1) as i64);
        while p_mk < mk_w.len() && (mk_w[p_mk].time_us < bin_end || b + 1 == l) {
            let s = &mk_w[p_mk];
            let bv = s.total_bid_vol;
            let av = s.total_ask_vol;
            let mid = 0.5 * (s.ask_prcs[0] + s.bid_prcs[0]);
            if bv + av > 0.0 && mid > 0.0 {
                w.mk_valid[b] = 1;
                w.mk_im[b] = (bv - av) / (bv + av);
                w.mk_sp[b] = (s.ask_prcs[0] - s.bid_prcs[0]) / mid;
                w.mk_top3[b] = s.bid_vols[0]
                    + s.bid_vols[1]
                    + s.bid_vols[2]
                    + s.ask_vols[0]
                    + s.ask_vols[1]
                    + s.ask_vols[2];
            }
            p_mk += 1;
        }
    }
}

fn build_stock_day_snap_fallback_into(
    code: &str,
    date: i64,
    need_cxl: bool,
    dst: &mut [u8],
    work: &mut StockEncodeWork,
) -> bool {
    let Ok(mut raw) = read_trade_fast_inner(code, date, need_cxl, true) else {
        return false;
    };
    let mut sorted = true;
    for i in 1..raw.len() {
        if raw[i - 1].time_us > raw[i].time_us {
            sorted = false;
            break;
        }
    }
    if !sorted {
        raw.sort_by_key(|r| r.time_us);
    }
    let mut tr = Vec::with_capacity(raw.len());
    let mut ca = Vec::with_capacity(if need_cxl { raw.len() / 4 } else { 0 });
    for r in raw {
        if r.flag == 32 {
            if need_cxl {
                ca.push(r);
            }
        } else if r.turnover > 0.0 && (r.flag == 66 || r.flag == 83) {
            tr.push(r);
        }
    }
    if tr.len() < 20 {
        return false;
    }
    let mut mk = read_market_fast_inner(code, date, true).unwrap_or_default();
    let mut mk_sorted = true;
    for i in 1..mk.len() {
        if mk[i - 1].time_us > mk[i].time_us {
            mk_sorted = false;
            break;
        }
    }
    if !mk_sorted {
        mk.sort_by_key(|m| m.time_us);
    }

    let t0 = tr[0].time_us;
    let day_base_us = t0 - t0.rem_euclid(DAY_US);
    let day_hi_us = day_base_us + OPEN_US + DAY_END_OFFSET_US;

    work.reset_for_stock();
    for wi in 0..N_WIN {
        let (off_s, w_s, l) = WIN_SPECS[wi];
        let win_lo_us = day_base_us + OPEN_US + off_s * SEC_US;
        let width_us = w_s * SEC_US;
        let tr_w = slice_time(&tr, win_lo_us, day_hi_us, |x| x.time_us);
        let ca_w = slice_time(&ca, win_lo_us, day_hi_us, |x| x.time_us);
        let mk_w = slice_time(&mk, win_lo_us, day_hi_us, |x| x.time_us);

        let big = if need_cxl {
            mark_big_orders_fallback(tr_w, &mut work.scratch_f64)
        } else {
            Vec::new()
        };
        let bin_of =
            |t_us: i64| -> usize { (((t_us - win_lo_us) / width_us).max(0) as usize).min(l - 1) };
        {
            let w = &mut work.wins[wi];
            for i in 0..tr_w.len() {
                let t = &tr_w[i];
                let b = bin_of(t.time_us);
                w.vol[b] += t.volume;
                w.n_tr[b] += 1.0;
                match t.flag {
                    66 => {
                        w.buy[b] += t.volume;
                        if need_cxl && big[i] {
                            w.big_buy[b] += t.volume;
                        }
                    }
                    83 => {
                        w.sell[b] += t.volume;
                        if need_cxl && big[i] {
                            w.big_sell[b] += t.volume;
                        }
                    }
                    _ => {}
                }
                let (act, pas) = active_passive_rec(t);
                if act > 0 && pas > 0 {
                    let jump = ((act - pas).abs().max(1) as f64).ln();
                    w.age_wsum[b] += t.volume * jump;
                    w.age_w[b] += t.volume;
                }
            }
            if need_cxl {
                for c in ca_w {
                    let b = bin_of(c.time_us);
                    if c.bid_order > 0 && c.ask_order == 0 {
                        w.cxl_bid[b] += c.volume;
                    } else if c.ask_order > 0 && c.bid_order == 0 {
                        w.cxl_ask[b] += c.volume;
                    } else if c.bid_order >= c.ask_order {
                        w.cxl_bid[b] += c.volume;
                    } else {
                        w.cxl_ask[b] += c.volume;
                    }
                }
            }
            fill_market_accum_from_records(w, mk_w, win_lo_us, width_us, l);
        }
        let wo = WIN_BYTE_OFFSETS[wi];
        finalize_window_into(work, wi, need_cxl, &mut dst[wo..(wo + N_ALPHA * l)]);
    }
    true
}

// ========================= 主流式快路径：单股单日零分配直编 =========================

fn build_stock_day_snap_into(
    code: &str,
    date: i64,
    need_cxl: bool,
    dst: &mut [u8],
    work: &mut StockEncodeWork,
) -> bool {
    debug_assert_eq!(dst.len(), STOCK_SEQ_BYTES);
    let code_bytes = code.as_bytes();
    let mut date_buf = [0u8; 20];
    let date_len = format_date_stack(date, &mut date_buf);
    let date_bytes = &date_buf[..date_len];

    work.reset_for_stock();

    let mut tr_total_count: usize = 0;
    let mut tbounds = DayTimeBounds::new();
    let mut prev_tr_us: i64 = i64::MIN;
    let mut prev_ca_us: i64 = i64::MIN;
    let mut tr_cur = MonoBinCursor::new();
    let mut ca_cur = MonoBinCursor::new();
    let mut idx_pm: usize = usize::MAX;
    let mut idx_tail: usize = usize::MAX;
    let mut need_fallback = false;

    let tx_io = with_transaction_csv_chunks(code, date, |chunk| {
        let mut pos = 0usize;
        let clen = chunk.len();
        let mut c_head = [0usize; 5];
        let mut c_tail = [0usize; 10];
        while pos < clen {
            let nl_rel = find_byte(&chunk[pos..], b'\n').unwrap_or(clen - pos);
            let mut line_end = pos + nl_rel;
            let next_pos = if line_end < clen { line_end + 1 } else { clen };
            if line_end > pos && chunk[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            let line = &chunk[pos..line_end];
            pos = next_pos;
            if line.is_empty() {
                continue;
            }

            // 阶段 A：先只扫前 5 个逗号，秒滤非目标股/日期/集合竞价行
            let nh = find_commas_up_to::<5>(line, &mut c_head);
            if nh < 5 {
                continue;
            }
            let f0 = &line[..c_head[0]];
            if !symbol_field_matches(f0, code_bytes) {
                continue;
            }
            let f2 = &line[(c_head[1] + 1)..c_head[2]];
            if f2 != date_bytes && parse_i64_fast(f2) != date {
                continue;
            }
            let f4 = &line[(c_head[3] + 1)..c_head[4]];
            let exchtime_us = parse_exchtime_fast(f4);
            if exchtime_us == 0 {
                continue;
            }
            let (final_us, rel_us) = match tbounds.classify_exchtime(exchtime_us) {
                Ok(Some(pair)) => pair,
                Ok(None) => continue,
                Err(()) => {
                    need_fallback = true;
                    return false;
                }
            };

            // 阶段 B：仅对连续竞价行扫描后续 10 个逗号（对应原始列 5..14）
            let rest = &line[(c_head[4] + 1)..];
            let nt = find_commas_up_to::<10>(rest, &mut c_tail);
            // rest 中 col_r = orig_col - 5: vol=3, turn=4, flag=5, ask=8, bid=9
            let f10 = field_at(rest, &c_tail, nt, 5);
            let flag = parse_flag_fast(f10);
            let is_cxl = if flag == 32 {
                if !need_cxl {
                    continue;
                }
                true
            } else if flag == 66 || flag == 83 {
                false
            } else {
                continue;
            };

            if !is_cxl {
                let f9 = field_at(rest, &c_tail, nt, 4);
                if !turnover_is_positive(f9) {
                    continue;
                }
                if final_us < prev_tr_us {
                    need_fallback = true;
                    return false;
                }
                prev_tr_us = final_us;
                tr_total_count += 1;
            } else {
                if final_us < prev_ca_us {
                    need_fallback = true;
                    return false;
                }
                prev_ca_us = final_us;
            }

            if rel_us > DAY_END_OFFSET_US {
                continue;
            }

            let vol = parse_f64_fast(field_at(rest, &c_tail, nt, 3));
            let ask_order = parse_i64_fast(field_at(rest, &c_tail, nt, 8));
            let bid_order = parse_i64_fast(field_at(rest, &c_tail, nt, 9));

            if is_cxl {
                let (b0, in_pm, b1, in_tail, b2) = ca_cur.step(rel_us);
                let is_bid = if bid_order > 0 && ask_order == 0 {
                    true
                } else if ask_order > 0 && bid_order == 0 {
                    false
                } else {
                    bid_order >= ask_order
                };
                if is_bid {
                    work.wins[0].cxl_bid[b0] += vol;
                    if in_pm {
                        work.wins[1].cxl_bid[b1] += vol;
                        if in_tail {
                            work.wins[2].cxl_bid[b2] += vol;
                        }
                    }
                } else {
                    work.wins[0].cxl_ask[b0] += vol;
                    if in_pm {
                        work.wins[1].cxl_ask[b1] += vol;
                        if in_tail {
                            work.wins[2].cxl_ask[b2] += vol;
                        }
                    }
                }
            } else {
                let (b0, in_pm, b1, in_tail, b2) = tr_cur.step(rel_us);
                let is_buy = flag == 66;
                let (act, pas) = if is_buy {
                    (bid_order, ask_order)
                } else {
                    (ask_order, bid_order)
                };

                {
                    let w0 = &mut work.wins[0];
                    w0.vol[b0] += vol;
                    w0.n_tr[b0] += 1.0;
                    if is_buy {
                        w0.buy[b0] += vol;
                    } else {
                        w0.sell[b0] += vol;
                    }
                }
                if in_pm {
                    let w1 = &mut work.wins[1];
                    w1.vol[b1] += vol;
                    w1.n_tr[b1] += 1.0;
                    if is_buy {
                        w1.buy[b1] += vol;
                    } else {
                        w1.sell[b1] += vol;
                    }
                    if in_tail {
                        let w2 = &mut work.wins[2];
                        w2.vol[b2] += vol;
                        w2.n_tr[b2] += 1.0;
                        if is_buy {
                            w2.buy[b2] += vol;
                        } else {
                            w2.sell[b2] += vol;
                        }
                    }
                }

                if act > 0 {
                    if pas > 0 {
                        let jump = ((act - pas).abs().max(1) as f64).ln();
                        let wj = vol * jump;
                        work.wins[0].age_wsum[b0] += wj;
                        work.wins[0].age_w[b0] += vol;
                        if in_pm {
                            work.wins[1].age_wsum[b1] += wj;
                            work.wins[1].age_w[b1] += vol;
                            if in_tail {
                                work.wins[2].age_wsum[b2] += wj;
                                work.wins[2].age_w[b2] += vol;
                            }
                        }
                    }
                    if need_cxl {
                        let cur_idx = work.big_recs.len();
                        if in_pm && idx_pm == usize::MAX {
                            idx_pm = cur_idx;
                        }
                        if in_tail && idx_tail == usize::MAX {
                            idx_tail = cur_idx;
                        }
                        work.big_recs.push(BigOrderRec {
                            act,
                            vol,
                            b0: b0 as u16,
                            b1: b1 as u16,
                            b2: b2 as u16,
                            is_buy: if is_buy { 1 } else { 0 },
                        });
                    }
                }
            }
        }
        true
    });

    if need_fallback {
        return build_stock_day_snap_fallback_into(code, date, need_cxl, dst, work);
    }
    if tx_io.is_err() || tr_total_count < 20 {
        return false;
    }

    // 流式列裁剪读取 market_data.csv（先扫 5 个逗号秒滤时段，再扫后 28 个逗号取 10 列，步进分箱零除法）
    let day_open_us = tbounds.day_open_us;
    let day_hi_us = day_open_us + DAY_END_OFFSET_US;
    let mut prev_mk_us = i64::MIN;
    let mut mk_cur = MonoBinCursor::new();
    let mut mk_fallback = false;
    let _ = with_market_csv_chunks(code, date, |chunk| {
        let mut pos = 0usize;
        let clen = chunk.len();
        let mut c_head = [0usize; 5];
        let mut c_tail = [0usize; 28];
        while pos < clen {
            let nl_rel = find_byte(&chunk[pos..], b'\n').unwrap_or(clen - pos);
            let mut line_end = pos + nl_rel;
            let next_pos = if line_end < clen { line_end + 1 } else { clen };
            if line_end > pos && chunk[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            let line = &chunk[pos..line_end];
            pos = next_pos;
            if line.is_empty() {
                continue;
            }

            let nh = find_commas_up_to::<5>(line, &mut c_head);
            if nh < 5 {
                continue;
            }
            let f0 = &line[..c_head[0]];
            if !symbol_field_matches(f0, code_bytes) {
                continue;
            }
            let f2 = &line[(c_head[1] + 1)..c_head[2]];
            if f2 != date_bytes && parse_i64_fast(f2) != date {
                continue;
            }
            let f4 = &line[(c_head[3] + 1)..c_head[4]];
            let exchtime_us = parse_exchtime_fast(f4);
            if exchtime_us == 0 {
                continue;
            }
            let (final_us, rel_us) = match tbounds.classify_exchtime(exchtime_us) {
                Ok(Some(pair)) => pair,
                Ok(None) => continue,
                Err(()) => {
                    mk_fallback = true;
                    return false;
                }
            };

            let rest = &line[(c_head[4] + 1)..];
            let nt = find_commas_up_to::<28>(rest, &mut c_tail);
            if nt < 27 {
                continue;
            }
            // rest 中 col_r = orig_col - 5:
            // av=14, bv=15, ask_p0=16, av0=17, bid_p0=18, bv0=19, av1=21, bv1=23, av2=25, bv2=27
            let ask_p0 = parse_f64_fast(&rest[(c_tail[15] + 1)..c_tail[16]]);
            if ask_p0 == 0.0 {
                continue;
            }
            let bid_p0 = parse_f64_fast(&rest[(c_tail[17] + 1)..c_tail[18]]);
            if bid_p0 == 0.0 {
                continue;
            }

            if final_us < prev_mk_us {
                mk_fallback = true;
                return false;
            }
            prev_mk_us = final_us;

            if final_us < day_open_us || final_us > day_hi_us {
                continue;
            }

            let av = parse_f64_fast(&rest[(c_tail[13] + 1)..c_tail[14]]);
            let bv = parse_f64_fast(&rest[(c_tail[14] + 1)..c_tail[15]]);
            let mid = 0.5 * (ask_p0 + bid_p0);
            if bv + av <= 0.0 || mid <= 0.0 {
                continue;
            }

            let av0 = parse_f64_fast(&rest[(c_tail[16] + 1)..c_tail[17]]);
            let bv0 = parse_f64_fast(&rest[(c_tail[18] + 1)..c_tail[19]]);
            let av1 = parse_f64_fast(&rest[(c_tail[20] + 1)..c_tail[21]]);
            let bv1 = parse_f64_fast(&rest[(c_tail[22] + 1)..c_tail[23]]);
            let av2 = parse_f64_fast(&rest[(c_tail[24] + 1)..c_tail[25]]);
            let bv2 = parse_f64_fast(field_at(rest, &c_tail, nt, 27));

            let im = (bv - av) / (bv + av);
            let sp = (ask_p0 - bid_p0) / mid;
            let top3 = bv0 + bv1 + bv2 + av0 + av1 + av2;

            let (b0, in_pm, b1, in_tail, b2) = mk_cur.step(rel_us);
            {
                let w0 = &mut work.wins[0];
                w0.mk_valid[b0] = 1;
                w0.mk_im[b0] = im;
                w0.mk_sp[b0] = sp;
                w0.mk_top3[b0] = top3;
            }
            if in_pm {
                let w1 = &mut work.wins[1];
                w1.mk_valid[b1] = 1;
                w1.mk_im[b1] = im;
                w1.mk_sp[b1] = sp;
                w1.mk_top3[b1] = top3;
                if in_tail {
                    let w2 = &mut work.wins[2];
                    w2.mk_valid[b2] = 1;
                    w2.mk_im[b2] = im;
                    w2.mk_sp[b2] = sp;
                    w2.mk_top3[b2] = top3;
                }
            }
        }
        true
    });

    if mk_fallback {
        for wi in 0..N_WIN {
            work.wins[wi].clear_mk(WIN_SPECS[wi].2);
        }
        let mut mk = read_market_fast_inner(code, date, true).unwrap_or_default();
        mk.sort_by_key(|m| m.time_us);
        for wi in 0..N_WIN {
            let (off_s, w_s, l) = WIN_SPECS[wi];
            let win_lo_us = day_open_us + off_s * SEC_US;
            let mk_w = slice_time(&mk, win_lo_us, day_hi_us, |x| x.time_us);
            fill_market_accum_from_records(&mut work.wins[wi], mk_w, win_lo_us, w_s * SEC_US, l);
        }
    }

    if need_cxl {
        let m = work.big_recs.len();
        let ipm = idx_pm.min(m);
        let itail = idx_tail.min(m);
        compute_nested_big_orders(work, ipm, itail);
    }

    for wi in 0..N_WIN {
        let wo = WIN_BYTE_OFFSETS[wi];
        let l = WIN_SPECS[wi].2;
        finalize_window_into(work, wi, need_cxl, &mut dst[wo..(wo + N_ALPHA * l)]);
    }
    true
}

/// 紧凑化：将预分配扁平数组中的有效股票原地前移，零额外巨型分配
fn compact_day_snap(
    date: i64,
    present: &[(usize, String)],
    valid_flags: &[u8],
    mut seq_buf: Vec<u8>,
) -> MarketDaySnap {
    let mut sids = Vec::with_capacity(present.len());
    let mut dst_idx = 0usize;
    for (src_idx, &(sid, _)) in present.iter().enumerate() {
        if valid_flags[src_idx] != 0 {
            if dst_idx != src_idx {
                let s_off = src_idx * STOCK_SEQ_BYTES;
                let d_off = dst_idx * STOCK_SEQ_BYTES;
                seq_buf.copy_within(s_off..(s_off + STOCK_SEQ_BYTES), d_off);
            }
            sids.push(sid as u32);
            dst_idx += 1;
        }
    }
    seq_buf.truncate(dst_idx * STOCK_SEQ_BYTES);
    MarketDaySnap {
        date,
        sids,
        seq_data: seq_buf,
    }
}

/// 现场并行构建单日全市场白名单股票扁平字母快照（复用当前 rayon 线程池，任务结束即释放工作区）。
pub fn build_day_snap(
    wl: &Whitelist,
    date: i64,
    sh_cxl_on: bool,
    sz_cxl_on: bool,
) -> Result<MarketDaySnap, String> {
    let present = present_whitelisted_stocks(wl, date, "transaction")?;
    let n_pres = present.len();
    let mut seq_buf = vec![0u8; n_pres * STOCK_SEQ_BYTES];
    let mut valid_flags = vec![0u8; n_pres];

    seq_buf
        .par_chunks_exact_mut(STOCK_SEQ_BYTES)
        .zip(valid_flags.par_iter_mut())
        .enumerate()
        .for_each_init(StockEncodeWork::new, |work, (idx, (slot, ok_flag))| {
            let (_, ref code) = present[idx];
            let need_cxl = cxl_available_with_flags(code, sh_cxl_on, sz_cxl_on);
            if build_stock_day_snap_into(code, date, need_cxl, slot, work) {
                *ok_flag = 1;
            }
        });

    Ok(compact_day_snap(date, &present, &valid_flags, seq_buf))
}

/// 批量并行构建未命中缓存的历史交易日快照（合并为单一扁平并行任务池，无单股堆分配，任务结束即释放工作区）。
pub fn build_hist_snaps_batch(
    wl: &Whitelist,
    miss_days: &[i64],
    target_date: i64,
    sh_cxl_on: bool,
    sz_cxl_on: bool,
) -> Result<Vec<MarketDaySnap>, String> {
    if miss_days.is_empty() {
        return Ok(Vec::new());
    }

    struct DayPlan {
        date: i64,
        present: Vec<(usize, String)>,
        seq_buf: Vec<u8>,
        valid_flags: Vec<u8>,
    }
    let mut plans: Vec<DayPlan> = Vec::with_capacity(miss_days.len());

    for &hd in miss_days {
        assert!(hd < target_date, "零前视断言失败: 历史日 {hd} >= 目标日 {target_date}");
        let present = present_whitelisted_stocks(wl, hd, "transaction")?;
        let n_pres = present.len();
        plans.push(DayPlan {
            date: hd,
            present,
            seq_buf: vec![0u8; n_pres * STOCK_SEQ_BYTES],
            valid_flags: vec![0u8; n_pres],
        });
    }

    let total_tasks: usize = plans.iter().map(|p| p.present.len()).sum();
    let mut flat_items: Vec<(&str, i64, &mut [u8], &mut u8)> = Vec::with_capacity(total_tasks);
    for plan in &mut plans {
        let date = plan.date;
        for ((_, code), (slot, flag)) in plan.present.iter().zip(
            plan.seq_buf
                .chunks_exact_mut(STOCK_SEQ_BYTES)
                .zip(plan.valid_flags.iter_mut()),
        ) {
            flat_items.push((code.as_str(), date, slot, flag));
        }
    }

    flat_items.into_par_iter().for_each_init(
        StockEncodeWork::new,
        |work, (code, date, slot, ok_flag)| {
            let need_cxl = cxl_available_with_flags(code, sh_cxl_on, sz_cxl_on);
            if build_stock_day_snap_into(code, date, need_cxl, slot, work) {
                *ok_flag = 1;
            }
        },
    );

    let snaps: Vec<MarketDaySnap> = plans
        .into_iter()
        .map(|plan| compact_day_snap(plan.date, &plan.present, &plan.valid_flags, plan.seq_buf))
        .collect();
    Ok(snaps)
}
