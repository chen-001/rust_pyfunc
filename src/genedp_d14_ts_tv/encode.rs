//! 多时段、双时钟粒度分桶与 6 套“双层次家族（嘌呤/嘧啶环）+ 三联体密码子”编码器。
//!
//! 高性能流式实现：
//! - 统一通过 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes}`
//!   单趟流式解析原始 CSV 字节（复用线程局部字节缓冲，解析结束无条件释放 OS 页缓存）；
//! - `market_data` 列裁剪：只解析 `exchtime/total_ask_vol/total_bid_vol/ask_prc1/bid_prc1` 5 列，跳过后 37 列；
//! - `transaction` 单趟 AVX2 切列并拆分成交与撤单到线程局部复用缓冲，消除中间 `Vec` 拷贝与高频 `mmap/munmap`；
//! - 全市场单日预触页连续仓库 `StockDayBank`，50 线程就地写入各自槽位，热路径零堆分配。

use crate::fast_csv_reader::{with_market_csv_bytes, with_transaction_csv_bytes};
use std::cell::RefCell;

pub const SEC_US: i64 = 1_000_000;
pub const OPEN_SEC: i64 = 9 * 3600 + 30 * 60;
pub const OPEN_US: i64 = OPEN_SEC * SEC_US;
pub const DAY_LEN_SEC: i64 = 14_220; // 09:30-11:30 (7200s) + 13:00-14:57 (7020s)

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

pub const N_WINS: usize = 3;
pub const WIN_NAMES: [&str; N_WINS] = ["all", "pm", "tail"];
pub const WIN_START_SEC: [i64; N_WINS] = [0, 7_200, DAY_LEN_SEC - 1_800];

pub const N_STREAMS: usize = 3;
pub const STREAM_NAMES: [&str; N_STREAMS] = ["t1", "t2", "v1"];

/// 每个时段下 3 条流（t1 细时间格、t2 粗时间格、v1 成交量等量格）的格数
pub const STREAM_LENS: [[usize; N_STREAMS]; N_WINS] = [
    [474, 237, 240], // all: 30s(474), 60s(237), vol(240)
    [468, 234, 180], // pm:  15s(468), 30s(234), vol(180)
    [360, 180, 120], // tail: 5s(360), 10s(180), vol(120)
];

/// 每个 (wi, si) 在扁平缓冲中的起始槽位偏移
pub const STREAM_OFFSETS: [[usize; N_STREAMS]; N_WINS] = [
    [0, 474, 711],
    [951, 1419, 1653],
    [1833, 2193, 2373],
];
pub const TOTAL_SLOTS: usize = 2493;

/// 时间钟流的单格宽度（秒），v1 流填 0
pub const TIME_WIDTH_SEC: [[i64; N_STREAMS]; N_WINS] = [
    [30, 60, 0],
    [15, 30, 0],
    [5, 10, 0],
];

/// 前半段切分点（用于场景 1 ampm：后半段 vs 前半段）
pub const HALF_SPLIT: [[usize; N_STREAMS]; N_WINS] = [
    [240, 120, 120], // all: 上午 120 分钟 vs 下午 117 分钟；vol 对半
    [234, 117, 90],  // pm: 前半 vs 后半
    [180, 90, 60],   // tail: 前 15 分钟 vs 后 15 分钟
];

pub const N_ALPHAS: usize = 6;
pub const ALPHA_NAMES: [&str; N_ALPHAS] = ["bs8", "cxl8", "codon12", "ord8", "ob8", "mom8"];
pub const ALPHA_K: [usize; N_ALPHAS] = [8, 8, 12, 8, 8, 8];

/// 只有 cxl8 (index == 1) 使用撤单数据
#[inline]
pub fn is_cxl_alpha(ai: usize) -> bool {
    ai == 1
}

/// 撤单可用性硬门禁：沪市 20211105 起，深市 20160104 起
#[inline]
pub fn cxl_available_on(code: &str, date: i64) -> bool {
    match code.as_bytes().first().copied() {
        Some(b'6') => date >= 20211105,
        Some(b'0') | Some(b'3') => date >= 20160104,
        _ => false,
    }
}

pub const BYTES_PER_STOCK: usize = 9 * TOTAL_SLOTS;

/// 全市场单日扁平预分配连续仓库（一次性预分配 + 并行首触页清零，多线程就地写入各自槽位，零堆分配争用）
pub struct StockDayBank {
    bytes: Vec<u8>,
    vol: Vec<f64>,
    pub valid: Vec<[[bool; N_STREAMS]; N_WINS]>,
}

impl StockDayBank {
    pub fn new(n_stocks: usize) -> Self {
        use rayon::prelude::*;
        use std::mem::MaybeUninit;
        let total_bytes = n_stocks * BYTES_PER_STOCK;
        let total_vol = n_stocks * TOTAL_SLOTS;
        let mut bytes: Vec<u8> = Vec::with_capacity(total_bytes);
        let mut vol: Vec<f64> = Vec::with_capacity(total_vol);
        // 在读盘之前并行首触页清零（NUMA 本地页预热，彻底消除 I/O 期间页面故障争用，且免去每只股票再 fill(0)）
        bytes.spare_capacity_mut()[..total_bytes]
            .par_chunks_mut(1024 * 1024)
            .for_each(|c| c.fill(MaybeUninit::new(0)));
        vol.spare_capacity_mut()[..total_vol]
            .par_chunks_mut(128 * 1024)
            .for_each(|c| c.fill(MaybeUninit::new(0.0)));
        unsafe {
            bytes.set_len(total_bytes);
            vol.set_len(total_vol);
        }
        Self {
            bytes,
            vol,
            valid: vec![[[false; N_STREAMS]; N_WINS]; n_stocks],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.valid.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.valid.is_empty()
    }

    #[inline]
    pub fn stream_valid(&self, idx: usize, wi: usize, si: usize) -> bool {
        self.valid[idx][wi][si]
    }

    #[inline]
    pub fn letters(&self, idx: usize, wi: usize, si: usize, ai: usize) -> &[u8] {
        let base = idx * BYTES_PER_STOCK + ai * TOTAL_SLOTS + STREAM_OFFSETS[wi][si];
        &self.bytes[base..base + STREAM_LENS[wi][si]]
    }

    #[inline]
    pub fn pheno(&self, idx: usize, wi: usize, si: usize) -> &[u8] {
        let base = idx * BYTES_PER_STOCK + 6 * TOTAL_SLOTS + STREAM_OFFSETS[wi][si];
        &self.bytes[base..base + STREAM_LENS[wi][si]]
    }

    #[inline]
    pub fn high_px_mask(&self, idx: usize, wi: usize, si: usize) -> &[u8] {
        let base = idx * BYTES_PER_STOCK + 7 * TOTAL_SLOTS + STREAM_OFFSETS[wi][si];
        &self.bytes[base..base + STREAM_LENS[wi][si]]
    }

    #[inline]
    pub fn high_vol_mask(&self, idx: usize, wi: usize, si: usize) -> &[u8] {
        let base = idx * BYTES_PER_STOCK + 8 * TOTAL_SLOTS + STREAM_OFFSETS[wi][si];
        &self.bytes[base..base + STREAM_LENS[wi][si]]
    }

    #[inline]
    pub fn vol(&self, idx: usize, wi: usize, si: usize) -> &[f64] {
        let off = idx * TOTAL_SLOTS + STREAM_OFFSETS[wi][si];
        &self.vol[off..off + STREAM_LENS[wi][si]]
    }

    /// 获取供多线程并行就地写入某一只股票槽位的裸指针句柄（调用方保证每个 `idx` 仅写一次）
    #[inline]
    pub fn writer(&mut self) -> StockDayBankWriter {
        StockDayBankWriter {
            bytes_ptr: self.bytes.as_mut_ptr(),
            vol_ptr: self.vol.as_mut_ptr(),
            valid_ptr: self.valid.as_mut_ptr(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct StockDayBankWriter {
    bytes_ptr: *mut u8,
    vol_ptr: *mut f64,
    valid_ptr: *mut [[bool; N_STREAMS]; N_WINS],
}
unsafe impl Send for StockDayBankWriter {}
unsafe impl Sync for StockDayBankWriter {}

impl StockDayBankWriter {
    /// # Safety
    /// 调用方必须保证每个 `idx < n_stocks` 仅被唯一线程写入一次，且在 `StockDayBank` 存活期间无并发读者。
    #[inline]
    pub unsafe fn write_stock(
        self,
        idx: usize,
        code: &str,
        date: i64,
        allow_cxl: bool,
        is_prev: bool,
    ) {
        let slot_bytes = std::slice::from_raw_parts_mut(
            self.bytes_ptr.add(idx * BYTES_PER_STOCK),
            BYTES_PER_STOCK,
        );
        let slot_vol = std::slice::from_raw_parts_mut(
            self.vol_ptr.add(idx * TOTAL_SLOTS),
            TOTAL_SLOTS,
        );
        let slot_valid = &mut *self.valid_ptr.add(idx);
        load_and_encode_into_slot(
            code,
            date,
            allow_cxl,
            is_prev,
            slot_bytes,
            slot_vol,
            slot_valid,
        );
    }

    /// 将已编码好的源仓库中 `src_idx` 槽位（全部字母表、表型、mask、成交量与有效标志）整槽拷贝到目标 `dst_idx`。
    ///
    /// # Safety
    /// 调用方必须保证 `dst_idx < dst_n_stocks` 仅被唯一线程写入一次、`src_idx < src.len()`，
    /// 且目标 `StockDayBank` 存活期间无并发读者。
    #[inline]
    pub unsafe fn copy_slot_from(self, dst_idx: usize, src: &StockDayBank, src_idx: usize) {
        let dst_bytes = std::slice::from_raw_parts_mut(
            self.bytes_ptr.add(dst_idx * BYTES_PER_STOCK),
            BYTES_PER_STOCK,
        );
        let src_bytes = &src.bytes[src_idx * BYTES_PER_STOCK..(src_idx + 1) * BYTES_PER_STOCK];
        dst_bytes.copy_from_slice(src_bytes);

        let dst_vol = std::slice::from_raw_parts_mut(
            self.vol_ptr.add(dst_idx * TOTAL_SLOTS),
            TOTAL_SLOTS,
        );
        let src_vol = &src.vol[src_idx * TOTAL_SLOTS..(src_idx + 1) * TOTAL_SLOTS];
        dst_vol.copy_from_slice(src_vol);

        *self.valid_ptr.add(dst_idx) = src.valid[src_idx];
    }
}

#[derive(Clone, Copy)]
struct SlimTrade {
    time_us: i64,
    index: i64,
    price: f64,
    volume: f64,
    turnover: f64,
    act_order: i64,
    flag: i32,
}

#[derive(Clone, Copy)]
struct SlimCancel {
    time_us: i64,
    index: i64,
    volume: f64,
    side: u8, // 1 = bid, 2 = ask
}

#[derive(Clone, Copy)]
struct SlimMarket {
    time_us: i64,
    imb: f64,
    tot: f64,
    spr: f64,
}

#[derive(Default, Clone, Copy)]
struct BarRaw {
    vol: f64,
    amt: f64,
    n: f64,
    buy_vol: f64,
    sell_vol: f64,
    rate: f64,
    px_close: f64,
    px_base: f64,
    px_hi: f64,
    px_lo: f64,
    ord_repeat_vol: f64,
    cxl_bid: f64,
    cxl_ask: f64,
    ob_imb: f64,
    ob_spread: f64,
    ob_net_add: f64,
    ob_valid: bool,
    t_start: i64,
    t_end: i64,
}

struct EncodeTls {
    trades: Vec<SlimTrade>,
    cancels: Vec<SlimCancel>,
    mkts: Vec<SlimMarket>,
    bars1: Vec<BarRaw>,
    bars2: Vec<BarRaw>,
    scratch: Vec<f64>,
}

impl EncodeTls {
    fn new() -> Self {
        Self {
            trades: Vec::with_capacity(262_144),
            cancels: Vec::with_capacity(131_072),
            mkts: Vec::with_capacity(16_384),
            bars1: Vec::with_capacity(512),
            bars2: Vec::with_capacity(512),
            scratch: Vec::with_capacity(512),
        }
    }
}

thread_local! {
    static ENCODE_TLS: RefCell<EncodeTls> = RefCell::new(EncodeTls::new());
}

pub fn release_tls_encode_bufs() {
    ENCODE_TLS.with(|cell| {
        if let Ok(mut tls) = cell.try_borrow_mut() {
            tls.trades = Vec::new();
            tls.cancels = Vec::new();
            tls.mkts = Vec::new();
        }
    });
}

// ======================= SIMD 字节查找与高速解析 =======================

#[inline]
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let v_needle = _mm256_set1_epi8(needle as i8);
        let mut i = 0usize;
        while i + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let cmp = _mm256_cmpeq_epi8(chunk, v_needle);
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

#[inline]
fn symbol_field_matches_fast(field: &[u8], code_bytes: &[u8], code_norm: Option<&[u8]>) -> bool {
    if field == code_bytes {
        return true;
    }
    match (normalize_symbol_digits(field), code_norm) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

#[inline]
fn parse_i64_fast(bytes: &[u8]) -> i64 {
    let len = bytes.len();
    if len == 0 {
        return 0;
    }
    let b0 = bytes[0];
    let d0 = b0.wrapping_sub(b'0');
    if d0 <= 9 {
        let mut val = d0 as i64;
        let mut i = 1usize;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            val = val * 10 + d as i64;
            i += 1;
        }
        return val;
    }
    let mut i = 0usize;
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    let mut neg = false;
    if i < len {
        let c = bytes[i];
        if c == b'-' {
            neg = true;
            i += 1;
        } else if c == b'+' {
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

const POW10: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

#[cold]
fn parse_f64_slow(bytes: &[u8]) -> f64 {
    // 严格复现原版 fast_csv_reader::parse_f64_fast 语义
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
        let r = int_part + frac / scale;
        return if neg { -r } else { r };
    }
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

/// 单趟快速 f64 解析：对于 <= 15 位纯十进制数与原 `parse_decimal_fast` 100% 逐位相等
#[inline]
fn parse_f64_fast(bytes: &[u8]) -> f64 {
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
    let mut int_val: u64 = 0;
    let mut int_digits: usize = 0;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d <= 9 {
            int_val = int_val * 10 + d as u64;
            int_digits += 1;
            i += 1;
        } else {
            break;
        }
    }
    if int_digits > 15 {
        return parse_f64_slow(bytes);
    }
    if i == len {
        let v = int_val as f64;
        return if neg { -v } else { v };
    }
    if bytes[i] != b'.' {
        return parse_f64_slow(bytes);
    }
    i += 1;
    let mut frac_val: u64 = 0;
    let mut frac_digits: usize = 0;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d <= 9 {
            frac_val = frac_val * 10 + d as u64;
            frac_digits += 1;
            i += 1;
        } else {
            return parse_f64_slow(bytes);
        }
    }
    if frac_digits > 15 {
        return parse_f64_slow(bytes);
    }
    let r = (int_val as f64) + (frac_val as f64) / POW10[frac_digits];
    if neg {
        -r
    } else {
        r
    }
}

/// 单趟 AVX2 从 `data[pos..]` 扫描一行并切出前 `N` 列，遇到第 `N` 个逗号或换行即停，并返回下一行起点。
/// - 对 `transaction` (N=15)：单趟 ~3 次 32B 加载同时完成切列与找行尾；
/// - 对 `market_data` (N=24)：切出前 24 列后直接 AVX2 飞过行尾剩余 37 列，零二次扫描。
#[inline]
fn scan_csv_line_cols<'a, const N: usize>(
    data: &'a [u8],
    pos: usize,
) -> ([&'a [u8]; N], usize, bool) {
    let mut fields: [&'a [u8]; N] = [&[][..]; N];
    let len = data.len();
    if pos >= len {
        return (fields, len, true);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let ptr = data.as_ptr();
        let v_comma = _mm256_set1_epi8(b',' as i8);
        let v_nl = _mm256_set1_epi8(b'\n' as i8);
        let mut cur = pos;
        let mut field_start = pos;
        let mut col = 0usize;

        while cur + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(cur) as *const __m256i);
            let m_nl = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_nl)) as u32;
            let m_comma = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_comma)) as u32;

            if m_nl != 0 {
                let nl_rel = m_nl.trailing_zeros() as usize;
                let nl_pos = cur + nl_rel;
                let before_nl_mask = if nl_rel == 0 { 0u32 } else { (1u32 << nl_rel) - 1 };
                let mut cm = m_comma & before_nl_mask;
                while cm != 0 && col < N {
                    let tz = cm.trailing_zeros() as usize;
                    let cpos = cur + tz;
                    fields[col] = &data[field_start..cpos];
                    field_start = cpos + 1;
                    col += 1;
                    cm &= cm - 1;
                }
                if col < N {
                    let end = if nl_pos > field_start && *ptr.add(nl_pos - 1) == b'\r' {
                        nl_pos - 1
                    } else {
                        nl_pos
                    };
                    fields[col] = &data[field_start..end];
                }
                let is_empty = nl_pos == pos || (nl_pos == pos + 1 && *ptr.add(pos) == b'\r');
                return (fields, nl_pos + 1, is_empty);
            }

            let mut cm = m_comma;
            while cm != 0 {
                let tz = cm.trailing_zeros() as usize;
                let cpos = cur + tz;
                fields[col] = &data[field_start..cpos];
                field_start = cpos + 1;
                col += 1;
                if col == N {
                    // 已拿齐所需前 N 列，直接 32B 跳到本行换行符
                    let next_pos = match find_byte(&data[field_start..], b'\n') {
                        Some(rel) => field_start + rel + 1,
                        None => len,
                    };
                    return (fields, next_pos, false);
                }
                cm &= cm - 1;
            }
            cur += 32;
        }

        // 处理末尾 < 32 字节残余
        while cur < len {
            let b = *ptr.add(cur);
            if b == b'\n' {
                if col < N {
                    let end = if cur > field_start && *ptr.add(cur - 1) == b'\r' {
                        cur - 1
                    } else {
                        cur
                    };
                    fields[col] = &data[field_start..end];
                }
                let is_empty = cur == pos || (cur == pos + 1 && *ptr.add(pos) == b'\r');
                return (fields, cur + 1, is_empty);
            } else if b == b',' && col < N {
                fields[col] = &data[field_start..cur];
                field_start = cur + 1;
                col += 1;
                if col == N {
                    let next_pos = match find_byte(&data[field_start..], b'\n') {
                        Some(rel) => field_start + rel + 1,
                        None => len,
                    };
                    return (fields, next_pos, false);
                }
            }
            cur += 1;
        }
        if col < N {
            let end = if len > field_start && *ptr.add(len - 1) == b'\r' {
                len - 1
            } else {
                len
            };
            fields[col] = &data[field_start..end];
        }
        let is_empty = len == pos || (len == pos + 1 && *ptr.add(pos) == b'\r');
        (fields, len, is_empty)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let rest = &data[pos..];
        let (line, next_pos) = match find_byte(rest, b'\n') {
            Some(rel) => {
                let end = if rel > 0 && rest[rel - 1] == b'\r' {
                    rel - 1
                } else {
                    rel
                };
                (&rest[..end], pos + rel + 1)
            }
            None => {
                let end = if !rest.is_empty() && rest[rest.len() - 1] == b'\r' {
                    rest.len() - 1
                } else {
                    rest.len()
                };
                (&rest[..end], len)
            }
        };
        if line.is_empty() {
            return (fields, next_pos, true);
        }
        let mut start = 0usize;
        let mut col = 0usize;
        while col < N {
            let sub = &line[start..];
            match find_byte(sub, b',') {
                Some(rel) => {
                    fields[col] = &sub[..rel];
                    start += rel + 1;
                    col += 1;
                }
                None => {
                    fields[col] = sub;
                    break;
                }
            }
        }
        (fields, next_pos, false)
    }
}

#[inline]
fn format_date_bytes(date: i64) -> [u8; 8] {
    let mut d = date.max(0) as u64;
    let mut buf = [b'0'; 8];
    for idx in (0..8).rev() {
        buf[idx] = b'0' + (d % 10) as u8;
        d /= 10;
    }
    buf
}

#[derive(Clone, Copy)]
struct FastDayTime {
    inited: bool,
    day_lo: i64,
    day_hi: i64,
    am_lo: i64,
    am_hi: i64,
    pm_lo: i64,
    pm_hi: i64,
}

impl FastDayTime {
    #[inline]
    fn new() -> Self {
        Self {
            inited: false,
            day_lo: 0,
            day_hi: -1,
            am_lo: 0,
            am_hi: -1,
            pm_lo: 0,
            pm_hi: -1,
        }
    }

    #[inline]
    fn adjust(&mut self, exchtime_us: i64) -> Option<i64> {
        if exchtime_us >= self.am_lo && exchtime_us <= self.am_hi {
            return Some(exchtime_us + OFFSET_US);
        }
        if exchtime_us >= self.pm_lo && exchtime_us <= self.pm_hi {
            return Some(exchtime_us + (OFFSET_US - SHIFT_US));
        }
        if exchtime_us >= self.day_lo && exchtime_us <= self.day_hi {
            return None;
        }
        self.adjust_slow(exchtime_us)
    }

    #[cold]
    fn adjust_slow(&mut self, exchtime_us: i64) -> Option<i64> {
        if exchtime_us <= 0 {
            if exchtime_us == 0 {
                return None;
            }
            let total_us = exchtime_us + OFFSET_US;
            let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
            return if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
                Some(total_us - SHIFT_US)
            } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
                Some(total_us)
            } else {
                None
            };
        }
        let sec = exchtime_us / 1_000_000;
        let day_offset = (sec + 8 * 3600).rem_euclid(86400);
        let day_base_sec = sec - day_offset;
        if !self.inited {
            self.inited = true;
            self.day_lo = day_base_sec * 1_000_000;
            self.day_hi = (day_base_sec + 86_400) * 1_000_000 - 1;
            self.am_lo = (day_base_sec + MORNING_START_SEC) * 1_000_000;
            self.am_hi = (day_base_sec + MORNING_END_SEC) * 1_000_000 + 999_999;
            self.pm_lo = (day_base_sec + AFTERNOON_START_SEC) * 1_000_000;
            self.pm_hi = (day_base_sec + AFTERNOON_END_SEC) * 1_000_000 + 999_999;
        }
        let total_us = exchtime_us + OFFSET_US;
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            Some(total_us - SHIFT_US)
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            Some(total_us)
        } else {
            None
        }
    }
}

/// 单趟流式解析 transaction CSV 到线程局部 `trades` / `cancels`（零中间 Vec、零二次拷贝）
fn parse_transaction_bytes(
    data: &[u8],
    code: &str,
    date: i64,
    allow_cxl: bool,
    trades: &mut Vec<SlimTrade>,
    cancels: &mut Vec<SlimCancel>,
) {
    trades.clear();
    cancels.clear();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let date_bytes = format_date_bytes(date);
    let mut day_time = FastDayTime::new();

    let mut tr_sorted = true;
    let mut prev_tr_key = (i64::MIN, i64::MIN);
    let mut ca_sorted = true;
    let mut prev_ca_key = (i64::MIN, i64::MIN);

    let mut pos = 0usize;
    let len = data.len();
    while pos < len {
        let (fields, next_pos, is_empty) = scan_csv_line_cols::<15>(data, pos);
        pos = next_pos;
        if is_empty {
            continue;
        }
        // 列：0=symbol, 2=date, 4=exchtime, 6=index, 7=price, 8=volume, 9=turnover, 10=flag, 13=ask_order, 14=bid_order
        if !symbol_field_matches_fast(fields[0], code_bytes, code_norm) {
            continue;
        }
        if fields[2] != &date_bytes[..] && parse_i64_fast(fields[2]) != date {
            continue;
        }
        let flag_bytes = fields[10];
        let flag = if flag_bytes.is_empty() {
            0
        } else {
            parse_i64_fast(flag_bytes) as i32
        };
        if flag == 32 && !allow_cxl {
            continue;
        }
        let exchtime_us = parse_i64_fast(fields[4]);
        let Some(final_us) = day_time.adjust(exchtime_us) else {
            continue;
        };

        if flag == 32 {
            let volume = parse_f64_fast(fields[8]);
            if volume > 0.0 {
                let bid_order = parse_i64_fast(fields[14]);
                let side = if bid_order > 0 {
                    1u8
                } else if parse_i64_fast(fields[13]) > 0 {
                    2u8
                } else {
                    0u8
                };
                if side != 0 {
                    let index = parse_i64_fast(fields[6]);
                    let key = (final_us, index);
                    if key < prev_ca_key {
                        ca_sorted = false;
                    }
                    prev_ca_key = key;
                    cancels.push(SlimCancel {
                        time_us: final_us,
                        index,
                        volume,
                        side,
                    });
                }
            }
        } else {
            let volume = parse_f64_fast(fields[8]);
            if volume <= 0.0 {
                continue;
            }
            let price = parse_f64_fast(fields[7]);
            if price <= 0.0 {
                continue;
            }
            let turnover = parse_f64_fast(fields[9]);
            if turnover <= 0.0 {
                continue;
            }
            let index = parse_i64_fast(fields[6]);
            let act_order = match flag {
                66 => parse_i64_fast(fields[14]),
                83 => parse_i64_fast(fields[13]),
                _ => 0,
            };
            let key = (final_us, index);
            if key < prev_tr_key {
                tr_sorted = false;
            }
            prev_tr_key = key;
            trades.push(SlimTrade {
                time_us: final_us,
                index,
                price,
                volume,
                turnover,
                act_order,
                flag,
            });
        }
    }

    if !tr_sorted {
        trades.sort_unstable_by(|a, b| a.time_us.cmp(&b.time_us).then(a.index.cmp(&b.index)));
    }
    if !ca_sorted {
        cancels.sort_unstable_by(|a, b| a.time_us.cmp(&b.time_us).then(a.index.cmp(&b.index)));
    }
}

/// 单趟列裁剪解析 market_data CSV（仅单趟 AVX2 切前 24 列，找到第 24 列直接跳过行尾 37 列）
fn parse_market_bytes_slim(data: &[u8], code: &str, date: i64, out: &mut Vec<SlimMarket>) {
    out.clear();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let date_bytes = format_date_bytes(date);
    let mut day_time = FastDayTime::new();

    let mut pos = 0usize;
    let len = data.len();
    while pos < len {
        let (fields, next_pos, is_empty) = scan_csv_line_cols::<24>(data, pos);
        pos = next_pos;
        if is_empty {
            continue;
        }
        if !symbol_field_matches_fast(fields[0], code_bytes, code_norm) {
            continue;
        }
        if fields[2] != &date_bytes[..] && parse_i64_fast(fields[2]) != date {
            continue;
        }
        let ask_prc1 = parse_f64_fast(fields[21]);
        let bid_prc1 = parse_f64_fast(fields[23]);
        if ask_prc1 == 0.0 || bid_prc1 == 0.0 {
            continue;
        }
        let exchtime_us = parse_i64_fast(fields[4]);
        let Some(final_us) = day_time.adjust(exchtime_us) else {
            continue;
        };
        let av = parse_f64_fast(fields[19]);
        let bv = parse_f64_fast(fields[20]);
        let tot = bv + av;
        let mid = 0.5 * (ask_prc1 + bid_prc1);
        if tot > 0.0 && mid > 0.0 {
            let imb = (bv - av) / tot;
            let spr = (ask_prc1 - bid_prc1) / mid;
            out.push(SlimMarket {
                time_us: final_us,
                imb,
                tot,
                spr,
            });
        }
    }
}

// ======================= 分桶与编码 =======================

/// 线性时间局部选择求分位数（严禁全排序，遵守原则四）
#[inline]
fn quantile_select(vals: &mut [f64], num: usize, den: usize) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let idx = (vals.len() * num / den).min(vals.len() - 1);
    let (_, q, _) = vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    *q
}

#[inline]
fn median_filtered(src: impl Iterator<Item = f64>, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    for v in src {
        if v.is_finite() {
            scratch.push(v);
        }
    }
    quantile_select(scratch, 1, 2)
}

#[inline]
fn q75_filtered(src: impl Iterator<Item = f64>, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    for v in src {
        if v.is_finite() {
            scratch.push(v);
        }
    }
    quantile_select(scratch, 3, 4)
}

#[inline]
fn slice_time<T>(v: &[T], lo: i64, hi: i64, tm: impl Fn(&T) -> i64) -> &[T] {
    let a = v.partition_point(|x| tm(x) < lo);
    let b = v.partition_point(|x| tm(x) <= hi);
    &v[a..b.max(a)]
}

/// 单趟同时构建 `t1` (细时间格) 与 `t2` (2倍粗时间格) 两组 bar，并顺带累加 `tot_vol` 供 `v1` 复用（将内存遍历次数砍半）
#[allow(clippy::too_many_arguments)]
fn build_bars_time_pair(
    tr: &[SlimTrade],
    ca: &[SlimCancel],
    mk: &[SlimMarket],
    win_start_us: i64,
    width1_us: i64,
    l1: usize,
    l2: usize,
    bars1: &mut Vec<BarRaw>,
    bars2: &mut Vec<BarRaw>,
) -> f64 {
    let width2_us = width1_us * 2;
    bars1.clear();
    for c in 0..l1 {
        bars1.push(BarRaw {
            t_start: win_start_us + c as i64 * width1_us,
            t_end: win_start_us + (c as i64 + 1) * width1_us,
            px_hi: f64::MIN,
            px_lo: f64::MAX,
            ..Default::default()
        });
    }
    bars2.clear();
    for c in 0..l2 {
        bars2.push(BarRaw {
            t_start: win_start_us + c as i64 * width2_us,
            t_end: win_start_us + (c as i64 + 1) * width2_us,
            px_hi: f64::MIN,
            px_lo: f64::MAX,
            ..Default::default()
        });
    }
    let width1_sec = (width1_us as f64) / 1e6;
    let width2_sec = (width2_us as f64) / 1e6;
    let last_bin1 = l1 - 1;

    let mut tot_vol = 0.0f64;
    let mut last_px = f64::NAN;
    let mut prev_act1 = i64::MIN;
    let mut prev_act2 = i64::MIN;
    let mut cur_bin1 = usize::MAX;
    let mut cur_bin2 = usize::MAX;
    let mut bin_cursor = 0usize;
    let mut next_edge = win_start_us + width1_us;

    for t in tr {
        tot_vol += t.volume;
        let c1 = if t.time_us < next_edge || bin_cursor == last_bin1 {
            bin_cursor
        } else {
            let nc = (((t.time_us - win_start_us) / width1_us).max(0) as usize).min(last_bin1);
            bin_cursor = nc;
            next_edge = win_start_us + (nc as i64 + 1) * width1_us;
            nc
        };
        let c2 = c1 >> 1;

        if c1 != cur_bin1 {
            cur_bin1 = c1;
            prev_act1 = i64::MIN;
            let b1 = &mut bars1[c1];
            b1.px_base = if last_px.is_finite() { last_px } else { t.price };
        }
        if c2 != cur_bin2 {
            cur_bin2 = c2;
            prev_act2 = i64::MIN;
            let b2 = &mut bars2[c2];
            b2.px_base = if last_px.is_finite() { last_px } else { t.price };
        }
        last_px = t.price;

        let b1 = &mut bars1[c1];
        b1.vol += t.volume;
        b1.amt += t.turnover;
        b1.n += 1.0;
        b1.px_close = t.price;
        if t.price > b1.px_hi {
            b1.px_hi = t.price;
        }
        if t.price < b1.px_lo {
            b1.px_lo = t.price;
        }

        let b2 = &mut bars2[c2];
        b2.vol += t.volume;
        b2.amt += t.turnover;
        b2.n += 1.0;
        b2.px_close = t.price;
        if t.price > b2.px_hi {
            b2.px_hi = t.price;
        }
        if t.price < b2.px_lo {
            b2.px_lo = t.price;
        }

        if t.flag == 66 {
            b1.buy_vol += t.volume;
            b2.buy_vol += t.volume;
        } else if t.flag == 83 {
            b1.sell_vol += t.volume;
            b2.sell_vol += t.volume;
        }
        let act = t.act_order;
        if act > 0 {
            if act == prev_act1 {
                b1.ord_repeat_vol += t.volume;
            }
            prev_act1 = act;
            if act == prev_act2 {
                b2.ord_repeat_vol += t.volume;
            }
            prev_act2 = act;
        }
    }
    for b in bars1.iter_mut() {
        if b.n > 0.0 {
            b.rate = b.n / width1_sec;
        }
    }
    for b in bars2.iter_mut() {
        if b.n > 0.0 {
            b.rate = b.n / width2_sec;
        }
    }

    let mut ca_bin = 0usize;
    let mut ca_edge = win_start_us + width1_us;
    for c_rec in ca {
        let c1 = if c_rec.time_us < ca_edge || ca_bin == last_bin1 {
            ca_bin
        } else {
            let nc = (((c_rec.time_us - win_start_us) / width1_us).max(0) as usize).min(last_bin1);
            ca_bin = nc;
            ca_edge = win_start_us + (nc as i64 + 1) * width1_us;
            nc
        };
        let c2 = c1 >> 1;
        if c_rec.side == 1 {
            bars1[c1].cxl_bid += c_rec.volume;
            bars2[c2].cxl_bid += c_rec.volume;
        } else {
            bars1[c1].cxl_ask += c_rec.volume;
            bars2[c2].cxl_ask += c_rec.volume;
        }
    }
    attach_market_to_bars(bars1, mk);
    attach_market_to_bars(bars2, mk);
    tot_vol
}

#[allow(clippy::too_many_arguments)]
fn build_bars_vol(
    tr: &[SlimTrade],
    ca: &[SlimCancel],
    mk: &[SlimMarket],
    win_start_us: i64,
    win_end_us: i64,
    l: usize,
    tot_vol: f64,
    bars: &mut Vec<BarRaw>,
) {
    bars.clear();
    bars.resize(
        l,
        BarRaw {
            px_hi: f64::MIN,
            px_lo: f64::MAX,
            ..Default::default()
        },
    );
    if tot_vol <= 0.0 || tr.is_empty() {
        return;
    }
    let mut acc = 0.0f64;
    let mut last_px = f64::NAN;
    let mut prev_act = i64::MIN;
    let mut cur_bin = usize::MAX;
    let l_f64 = l as f64;
    for t in tr {
        let mid_frac = (acc + 0.5 * t.volume) / tot_vol;
        acc += t.volume;
        let c = ((mid_frac * l_f64) as usize).min(l - 1);
        if c != cur_bin {
            cur_bin = c;
            prev_act = i64::MIN;
            if bars[c].n == 0.0 {
                bars[c].px_base = if last_px.is_finite() { last_px } else { t.price };
                bars[c].t_start = t.time_us;
            }
        }
        let b = &mut bars[c];
        b.vol += t.volume;
        b.amt += t.turnover;
        b.n += 1.0;
        b.px_close = t.price;
        b.t_end = t.time_us;
        if t.price > b.px_hi {
            b.px_hi = t.price;
        }
        if t.price < b.px_lo {
            b.px_lo = t.price;
        }
        last_px = t.price;
        if t.flag == 66 {
            b.buy_vol += t.volume;
        } else if t.flag == 83 {
            b.sell_vol += t.volume;
        }
        let act = t.act_order;
        if act > 0 {
            if act == prev_act {
                b.ord_repeat_vol += t.volume;
            }
            prev_act = act;
        }
    }
    let mut prev_end = win_start_us;
    for c in 0..l {
        if bars[c].n > 0.0 {
            if bars[c].t_start < prev_end {
                bars[c].t_start = prev_end;
            }
            if bars[c].t_end < bars[c].t_start {
                bars[c].t_end = bars[c].t_start;
            }
            let dur_sec = ((bars[c].t_end - bars[c].t_start) as f64 / 1e6).max(0.05);
            bars[c].rate = bars[c].n / dur_sec;
            prev_end = bars[c].t_end;
        } else {
            bars[c].t_start = prev_end;
            bars[c].t_end = prev_end;
        }
    }
    if let Some(last) = bars.last_mut() {
        if last.t_end < win_end_us {
            last.t_end = win_end_us;
        }
    }
    let mut bi = 0usize;
    for c_rec in ca {
        while bi + 1 < l && c_rec.time_us > bars[bi].t_end {
            bi += 1;
        }
        if c_rec.side == 1 {
            bars[bi].cxl_bid += c_rec.volume;
        } else {
            bars[bi].cxl_ask += c_rec.volume;
        }
    }
    attach_market_to_bars(bars, mk);
}

fn attach_market_to_bars(bars: &mut [BarRaw], mk: &[SlimMarket]) {
    let l = bars.len();
    let mut last_snap: Option<(f64, f64, f64)> = None;
    let mut prev_tot = f64::NAN;
    let mut p = 0usize;
    let mlen = mk.len();
    for c in 0..l {
        let end_t = bars[c].t_end;
        while p < mlen && (mk[p].time_us <= end_t || c == l - 1) {
            let s = &mk[p];
            last_snap = Some((s.imb, s.tot, s.spr));
            p += 1;
        }
        if let Some((imb, tot, spr)) = last_snap {
            bars[c].ob_imb = imb;
            bars[c].ob_spread = spr;
            bars[c].ob_net_add = if prev_tot.is_finite() && prev_tot > 0.0 {
                (tot - prev_tot + bars[c].vol) / prev_tot
            } else {
                0.0
            };
            bars[c].ob_valid = true;
            prev_tot = tot;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_bars_into(
    bars: &[BarRaw],
    allow_cxl: bool,
    need_masks: bool,
    scratch: &mut Vec<f64>,
    slot_bytes: &mut [u8],
    slot_vol: &mut [f64],
    slot_valid: &mut [[bool; N_STREAMS]; N_WINS],
    wi: usize,
    si: usize,
) {
    let l = bars.len();
    let off = STREAM_OFFSETS[wi][si];
    slot_valid[wi][si] = true;
    for i in 0..l {
        slot_vol[off + i] = bars[i].vol;
    }

    // 单次填入 scratch 同时求 avgsz 的中位数与三分位数（避免二次遍历+除法）
    scratch.clear();
    for b in bars {
        if b.n > 0.0 {
            let v = b.vol / b.n;
            if v.is_finite() {
                scratch.push(v);
            }
        }
    }
    let (med_avgsz, sz_t1, sz_t2) = if scratch.is_empty() {
        (f64::NAN, f64::NAN, f64::NAN)
    } else {
        let n = scratch.len();
        let i_med = (n / 2).min(n - 1);
        let (_, med_ref, _) = scratch.select_nth_unstable_by(i_med, |a, b| a.total_cmp(b));
        let med = *med_ref;
        let i1 = (n / 3).min(n - 1);
        let q1 = if i1 == i_med {
            med
        } else {
            let (_, q1_ref, _) =
                scratch[..i_med].select_nth_unstable_by(i1, |a, b| a.total_cmp(b));
            *q1_ref
        };
        let i2 = (n * 2 / 3).min(n - 1);
        let q2 = if i2 == i_med {
            med
        } else {
            let (_, q2_ref, _) = scratch[(i_med + 1)..]
                .select_nth_unstable_by(i2 - i_med - 1, |a, b| a.total_cmp(b));
            *q2_ref
        };
        (med, q1, q2)
    };
    let med_rate = median_filtered(
        bars.iter().filter(|b| b.n > 0.0).map(|b| b.rate),
        scratch,
    );
    let med_ord_rep = median_filtered(
        bars.iter()
            .filter(|b| b.vol > 0.0)
            .map(|b| b.ord_repeat_vol / b.vol),
        scratch,
    );
    // 单次填入 scratch 同时求 vol 的中位数与 Q75
    scratch.clear();
    for b in bars {
        if b.n > 0.0 && b.vol.is_finite() {
            scratch.push(b.vol);
        }
    }
    let (med_vol, q75_vol) = if scratch.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        let n = scratch.len();
        let i_med = (n / 2).min(n - 1);
        let (_, med_ref, _) = scratch.select_nth_unstable_by(i_med, |a, b| a.total_cmp(b));
        let med = *med_ref;
        let q75 = if need_masks {
            let i75 = (n * 3 / 4).min(n - 1);
            if i75 == i_med {
                med
            } else {
                let (_, q_ref, _) = scratch[(i_med + 1)..]
                    .select_nth_unstable_by(i75 - i_med - 1, |a, b| a.total_cmp(b));
                *q_ref
            }
        } else {
            f64::NAN
        };
        (med, q75)
    };
    let med_spr = median_filtered(
        bars.iter().filter(|b| b.ob_valid).map(|b| b.ob_spread),
        scratch,
    );
    let med_netadd = median_filtered(
        bars.iter().filter(|b| b.ob_valid).map(|b| b.ob_net_add),
        scratch,
    );
    let med_abs_imb = median_filtered(
        bars.iter().filter(|b| b.ob_valid).map(|b| b.ob_imb.abs()),
        scratch,
    );
    let (med_range, q75_px) = if need_masks {
        let mr = median_filtered(
            bars.iter()
                .filter(|b| b.n > 0.0 && b.px_lo > 0.0)
                .map(|b| (b.px_hi - b.px_lo) / b.px_lo),
            scratch,
        );
        let qp = q75_filtered(
            bars.iter().filter(|b| b.vol > 0.0).map(|b| b.amt / b.vol),
            scratch,
        );
        (mr, qp)
    } else {
        (f64::NAN, f64::NAN)
    };
    let med_act_cxl = if allow_cxl {
        median_filtered(
            bars.iter()
                .filter(|b| b.vol + b.cxl_bid + b.cxl_ask > 0.0)
                .map(|b| b.vol + b.cxl_bid + b.cxl_ask),
            scratch,
        )
    } else {
        f64::NAN
    };

    let b_ptr = slot_bytes.as_mut_ptr();
    let mut prev_trend = 0.0f64;

    for i in 0..l {
        let b = &bars[i];
        let idx = off + i;

        if need_masks {
            if b.vol > 0.0 && q75_px.is_finite() && (b.amt / b.vol) >= q75_px {
                unsafe { *b_ptr.add(7 * TOTAL_SLOTS + idx) = 1 };
            }
            let rng = if b.n > 0.0 && b.px_lo > 0.0 {
                (b.px_hi - b.px_lo) / b.px_lo
            } else {
                0.0
            };
            if b.n > 0.0
                && ((q75_vol.is_finite() && b.vol >= q75_vol)
                    || (med_range.is_finite() && rng > med_range * 1.5 && rng > 0.0))
            {
                unsafe { *b_ptr.add(8 * TOTAL_SLOTS + idx) = 1 };
            }
        }

        let mut ph = 0u8;
        if b.n > 0.0 && b.px_base > 0.0 {
            let dp = b.px_close - b.px_base;
            ph = if dp >= 0.005 {
                3
            } else if dp <= -0.005 {
                1
            } else {
                2
            };
        }

        if b.n > 0.0 {
            let avg_sz = b.vol / b.n;
            let is_big = med_avgsz.is_finite() && avg_sz > med_avgsz;
            let is_fast = med_rate.is_finite() && b.rate > med_rate;
            let net_buy = b.buy_vol >= b.sell_vol;

            let rank4 = (if is_big { 2 } else { 0 }) + (if is_fast { 1 } else { 0 });
            let l0 = if net_buy { 1 + rank4 } else { 5 + rank4 };

            let sz3 = if sz_t2.is_finite() && avg_sz > sz_t2 {
                2
            } else if sz_t1.is_finite() && avg_sz > sz_t1 {
                1
            } else {
                0
            };
            let r6 = sz3 * 2 + (if is_fast { 1 } else { 0 });
            let l2 = (if net_buy { 1 + r6 } else { 7 + r6 }) as u8;

            let rep_ratio = if b.vol > 0.0 {
                b.ord_repeat_vol / b.vol
            } else {
                0.0
            };
            let is_chain = med_ord_rep.is_finite() && rep_ratio > med_ord_rep && rep_ratio > 0.0;
            let is_heavy = med_vol.is_finite() && b.vol > med_vol;
            let ord_rank = (if is_heavy { 2 } else { 0 }) + (if is_chain { 1 } else { 0 });
            let l3 = if net_buy { 1 + ord_rank } else { 5 + ord_rank };

            let dp = if b.px_base > 0.0 {
                b.px_close - b.px_base
            } else {
                0.0
            };
            let flow_sign = if b.buy_vol > b.sell_vol {
                1.0
            } else if b.sell_vol > b.buy_vol {
                -1.0
            } else {
                0.0
            };
            let px_sign = if dp >= 0.005 {
                1.0
            } else if dp <= -0.005 {
                -1.0
            } else {
                0.0
            };
            let is_momentum = (px_sign != 0.0 && px_sign == flow_sign)
                || (px_sign != 0.0 && prev_trend != 0.0 && px_sign == prev_trend && is_fast);
            let mag_rank = (if is_heavy { 2 } else { 0 }) + (if net_buy { 1 } else { 0 });
            let l5 = if is_momentum {
                1 + mag_rank
            } else {
                5 + mag_rank
            };
            if px_sign != 0.0 {
                prev_trend = px_sign;
            }

            unsafe {
                *b_ptr.add(idx) = l0;
                *b_ptr.add(2 * TOTAL_SLOTS + idx) = l2;
                *b_ptr.add(3 * TOTAL_SLOTS + idx) = l3;
                *b_ptr.add(5 * TOTAL_SLOTS + idx) = l5;
            }
        }

        if allow_cxl {
            let tot_act = b.vol + b.cxl_bid + b.cxl_ask;
            if tot_act > 0.0 {
                let bull_score = b.buy_vol + b.cxl_ask;
                let bear_score = b.sell_vol + b.cxl_bid;
                let big_act = med_act_cxl.is_finite() && tot_act > med_act_cxl;
                let l1 = if bull_score >= bear_score {
                    let real_exec = b.buy_vol >= b.cxl_ask;
                    1 + (if real_exec { 2 } else { 0 }) + (if big_act { 1 } else { 0 })
                } else {
                    let real_exec = b.sell_vol >= b.cxl_bid;
                    5 + (if real_exec { 2 } else { 0 }) + (if big_act { 1 } else { 0 })
                };
                unsafe { *b_ptr.add(TOTAL_SLOTS + idx) = l1 };
            }
        }

        if b.ob_valid {
            let tight_spr = med_spr.is_finite() && b.ob_spread <= med_spr;
            let strong_imb = med_abs_imb.is_finite() && b.ob_imb.abs() > med_abs_imb;
            let adding = med_netadd.is_finite() && b.ob_net_add > med_netadd;
            let ob_rank = if strong_imb && (adding || tight_spr) {
                3
            } else if strong_imb {
                2
            } else if tight_spr || adding {
                1
            } else {
                0
            };
            let l4 = if b.ob_imb >= 0.0 {
                1 + ob_rank
            } else {
                5 + ob_rank
            };
            unsafe { *b_ptr.add(4 * TOTAL_SLOTS + idx) = l4 };
            if ph == 0 {
                ph = 2;
            }
        }

        unsafe { *b_ptr.add(6 * TOTAL_SLOTS + idx) = ph };
    }
}

/// 一站式流式读取并就地写入预分配槽位（全热路径零堆分配、零 mmap/munmap）
fn load_and_encode_into_slot(
    code: &str,
    date: i64,
    allow_cxl: bool,
    is_prev: bool,
    slot_bytes: &mut [u8],
    slot_vol: &mut [f64],
    slot_valid: &mut [[bool; N_STREAMS]; N_WINS],
) {
    *slot_valid = [[false; N_STREAMS]; N_WINS];

    ENCODE_TLS.with(|cell| {
        let mut tls = cell.borrow_mut();
        let EncodeTls {
            trades,
            cancels,
            mkts,
            bars1,
            bars2,
            scratch,
        } = &mut *tls;

        if trades.capacity() == 0 {
            trades.reserve(262_144);
        }
        if cancels.capacity() == 0 {
            cancels.reserve(131_072);
        }
        if mkts.capacity() == 0 {
            mkts.reserve(16_384);
        }

        let ok_tr = with_transaction_csv_bytes(code, date, |bytes| {
            parse_transaction_bytes(bytes, code, date, allow_cxl, trades, cancels);
        })
        .is_ok();

        if !ok_tr || trades.len() < 200 {
            return;
        }

        // 仅在有效交易日再读取盘口（跳过停牌股无效读取）
        mkts.clear();
        let _ = with_market_csv_bytes(code, date, |bytes| {
            parse_market_bytes_slim(bytes, code, date, mkts);
        });

        // slot_bytes 已在 StockDayBank::new 阶段并行清零，无需重复 memset
        let t0 = trades[0].time_us;
        let day_us = t0 - t0.rem_euclid(86_400 * SEC_US);

        for wi in 0..N_WINS {
            let w_start = day_us + OPEN_US + WIN_START_SEC[wi] * SEC_US;
            let w_end = day_us + OPEN_US + DAY_LEN_SEC * SEC_US;
            let tr_w = slice_time(trades, w_start, w_end, |t| t.time_us);
            if tr_w.len() < 60 {
                continue;
            }
            let ca_w = if allow_cxl {
                slice_time(cancels, w_start, w_end, |t| t.time_us)
            } else {
                &[][..]
            };
            let mk_w = slice_time(mkts, w_start, w_end, |m| m.time_us);

            // 1) 单趟同时构建 t1 (si=0) 与 t2 (si=1) 两组时间桶，并顺带返回 tot_vol
            let tot_vol = build_bars_time_pair(
                tr_w,
                ca_w,
                mk_w,
                w_start,
                TIME_WIDTH_SEC[wi][0] * SEC_US,
                STREAM_LENS[wi][0],
                STREAM_LENS[wi][1],
                bars1,
                bars2,
            );
            let need_masks_t1 = !is_prev || (wi == 0 || wi == 1);
            encode_bars_into(
                bars1,
                allow_cxl,
                need_masks_t1,
                scratch,
                slot_bytes,
                slot_vol,
                slot_valid,
                wi,
                0,
            );
            let need_masks_t2 = !is_prev;
            encode_bars_into(
                bars2,
                allow_cxl,
                need_masks_t2,
                scratch,
                slot_bytes,
                slot_vol,
                slot_valid,
                wi,
                1,
            );

            // 2) 成交量等量桶 v1 (si=2)，复用 tot_vol 免二次扫描
            build_bars_vol(
                tr_w,
                ca_w,
                mk_w,
                w_start,
                w_end,
                STREAM_LENS[wi][2],
                tot_vol,
                bars1,
            );
            let need_masks_v1 = !is_prev || (wi == 0 || wi == 1);
            encode_bars_into(
                bars1,
                allow_cxl,
                need_masks_v1,
                scratch,
                slot_bytes,
                slot_vol,
                slot_valid,
                wi,
                2,
            );
        }
    });
}
