//! 零中间巨型分配的流式列裁剪 Level2 CSV 解析器。
//!
//! 底层文件打开、256 KiB 分块预读（`POSIX_FADV_SEQUENTIAL`）、线程局部缓冲复用与
//! 读完即时页缓存释放（`POSIX_FADV_DONTNEED`）全部统一委托给
//! `crate::fast_csv_reader::with_transaction_csv_lines` / `with_market_csv_lines`。

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
const DAY_US: i64 = 86_400 * 1_000_000;

const POW10: [f64; 19] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];

/// 精简逐笔成交记录（56 字节，预存 vol_log_age 避免 12 次重复 ln()）
#[derive(Clone, Copy, Debug)]
pub struct TradeLite {
    pub time_us: i64,
    pub price: f64,
    pub volume: f64,
    pub turnover: f64,
    pub active_order: i64,
    pub vol_log_age: f64,
    pub flag: u8, // 66='B', 83='S', 0=other
    pub has_age: bool,
}

/// 精简逐笔撤单记录（24 字节）
#[derive(Clone, Copy, Debug)]
pub struct CancelLite {
    pub time_us: i64,
    pub volume: f64,
    pub side: u8, // 1=bid_order>0, 2=ask_order>0, 0=none
}

/// 精简盘口快照记录（24 字节，缩小 16 倍）
#[derive(Clone, Copy, Debug)]
pub struct MktLite {
    pub time_us: i64,
    pub imb: f64,
    pub top: f64,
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
fn symbol_matches_fast(field: &[u8], code_bytes: &[u8], code_norm: Option<&[u8]>) -> bool {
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
    let mut i = 0;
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

/// 单遍无二次扫描的快速 f64 解析，在 <= 15 位十进制数范围内与标准十进制解析 100% 逐位一致。
#[inline(always)]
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
    let mut int_u: u64 = 0;
    let int_start = i;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        int_u = int_u * 10 + d as u64;
        i += 1;
    }
    let int_digits = i - int_start;
    if i == len {
        if int_digits <= 15 {
            let v = int_u as f64;
            return if neg { -v } else { v };
        }
        return parse_f64_fallback(bytes);
    }
    if bytes[i] == b'.' && int_digits <= 15 {
        i += 1;
        let frac_start = i;
        let mut frac_u: u64 = 0;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            frac_u = frac_u * 10 + d as u64;
            i += 1;
        }
        let frac_digits = i - frac_start;
        if i == len && frac_digits <= 15 {
            let v = (int_u as f64) + (frac_u as f64) / POW10[frac_digits];
            return if neg { -v } else { v };
        }
    }
    parse_f64_fallback(bytes)
}

#[inline(always)]
fn next_field<'a>(line: &'a [u8], pos: &mut usize) -> &'a [u8] {
    let start = *pos;
    let len = line.len();
    let mut p = start;
    while p < len && line[p] != b',' {
        p += 1;
    }
    *pos = if p < len { p + 1 } else { len };
    &line[start..p]
}

#[inline(always)]
fn skip_fields(line: &[u8], pos: &mut usize, mut count: usize) -> bool {
    let mut p = *pos;
    let len = line.len();
    while count > 0 {
        while p < len && line[p] != b',' {
            p += 1;
        }
        if p >= len {
            *pos = len;
            return false;
        }
        p += 1;
        count -= 1;
    }
    *pos = p;
    true
}

/// 日内时间窗缓存（避免每行做 64 位整数除法与 rem_euclid(86400)）
struct DayTimeFilter {
    valid: bool,
    day_base_us: i64, // total_us 的零点 (UTC+8)
    m_lo_us: i64,
    m_hi_us: i64, // exclusive: (11:30:00 + 1s)
    a_lo_us: i64,
    a_hi_us: i64, // exclusive: (14:57:00 + 1s)
}

impl DayTimeFilter {
    #[inline]
    fn new() -> Self {
        Self {
            valid: false,
            day_base_us: 0,
            m_lo_us: 0,
            m_hi_us: 0,
            a_lo_us: 0,
            a_hi_us: 0,
        }
    }

    #[inline(always)]
    fn adjust(&mut self, exchtime_us: i64) -> Option<i64> {
        if exchtime_us == 0 {
            return None;
        }
        let total_us = exchtime_us + OFFSET_US;
        if self.valid && total_us >= self.day_base_us && total_us < self.day_base_us + DAY_US {
            if total_us >= self.a_lo_us && total_us < self.a_hi_us {
                return Some(total_us - SHIFT_US);
            } else if total_us >= self.m_lo_us && total_us < self.m_hi_us {
                return Some(total_us);
            } else {
                return None;
            }
        }
        self.adjust_slow(exchtime_us, total_us)
    }

    #[inline(never)]
    fn adjust_slow(&mut self, exchtime_us: i64, total_us: i64) -> Option<i64> {
        let total_sec = exchtime_us / 1_000_000 + 8 * 3600;
        let day_offset = total_sec.rem_euclid(86_400);
        if exchtime_us > 0 {
            let base_sec = total_sec - day_offset;
            let base_us = base_sec * 1_000_000;
            self.valid = true;
            self.day_base_us = base_us;
            self.m_lo_us = base_us + MORNING_START_SEC * 1_000_000;
            self.m_hi_us = base_us + (MORNING_END_SEC + 1) * 1_000_000;
            self.a_lo_us = base_us + AFTERNOON_START_SEC * 1_000_000;
            self.a_hi_us = base_us + (AFTERNOON_END_SEC + 1) * 1_000_000;
        }
        if (AFTERNOON_START_SEC..=AFTERNOON_END_SEC).contains(&day_offset) {
            Some(total_us - SHIFT_US)
        } else if (MORNING_START_SEC..=MORNING_END_SEC).contains(&day_offset) {
            Some(total_us)
        } else {
            None
        }
    }
}

/// 流式解析单只股票的逐笔成交与撤单 CSV，直接分离并填充复用缓冲 `trades` 与 `cancels`（确保按 time_us 稳定升序）。
pub fn read_trade_stream(
    code: &str,
    date: i64,
    date_bytes: &[u8],
    need_cancels: bool,
    trades: &mut Vec<TradeLite>,
    cancels: &mut Vec<CancelLite>,
) -> std::io::Result<()> {
    trades.clear();
    cancels.clear();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);

    let mut tf = DayTimeFilter::new();
    let mut tr_sorted = true;
    let mut tr_prev_t = i64::MIN;
    let mut cx_sorted = true;
    let mut cx_prev_t = i64::MIN;

    crate::fast_csv_reader::with_transaction_csv_lines(code, date, |line| {
        if line.is_empty() {
            return;
        }
        let mut pos = 0usize;
        // col 0: symbol
        let f0 = next_field(line, &mut pos);
        if !symbol_matches_fast(f0, code_bytes, code_norm) {
            return;
        }
        // skip col 1 (datetime)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 2: date
        let f2 = next_field(line, &mut pos);
        if f2 != date_bytes && parse_i64_fast(f2) != date {
            return;
        }
        // skip col 3 (time)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 4: exchtime
        let f4 = next_field(line, &mut pos);
        let exchtime_us = parse_i64_fast(f4);
        let Some(final_us) = tf.adjust(exchtime_us) else {
            return;
        };
        // skip col 5 (localtime), col 6 (index)
        if !skip_fields(line, &mut pos, 2) {
            return;
        }
        // col 7: price, col 8: volume, col 9: turnover, col 10: flag
        let f7_price = next_field(line, &mut pos);
        let f8_vol = next_field(line, &mut pos);
        let f9_turn = next_field(line, &mut pos);
        let f10_flag = next_field(line, &mut pos);

        let flag = if f10_flag.is_empty() {
            0
        } else {
            parse_i64_fast(f10_flag) as i32
        };

        if flag == 32 {
            if !need_cancels {
                return;
            }
            // skip col 11 (order_type), col 12 (func_code)
            let _ = skip_fields(line, &mut pos, 2);
            let f13_ask = next_field(line, &mut pos);
            let f14_bid = next_field(line, &mut pos);
            let ask_order = parse_i64_fast(f13_ask);
            let bid_order = parse_i64_fast(f14_bid);
            let side = if bid_order > 0 {
                1u8
            } else if ask_order > 0 {
                2u8
            } else {
                0u8
            };
            if final_us < cx_prev_t {
                cx_sorted = false;
            }
            cx_prev_t = final_us;
            cancels.push(CancelLite {
                time_us: final_us,
                volume: parse_f64_fast(f8_vol),
                side,
            });
        } else {
            let turnover = parse_f64_fast(f9_turn);
            if !(turnover > 0.0) {
                return;
            }
            let volume = parse_f64_fast(f8_vol);
            if !(flag == 66 || flag == 83 || volume > 0.0) {
                return;
            }
            let price = parse_f64_fast(f7_price);
            let _ = skip_fields(line, &mut pos, 2);
            let f13_ask = next_field(line, &mut pos);
            let f14_bid = next_field(line, &mut pos);
            let ask_order = parse_i64_fast(f13_ask);
            let bid_order = parse_i64_fast(f14_bid);
            let (active, passive, fl_u8) = match flag {
                66 => (bid_order, ask_order, 66u8),
                83 => (ask_order, bid_order, 83u8),
                _ => (0, 0, 0u8),
            };
            let has_age = active > 0 && passive > 0;
            let vol_log_age = if has_age {
                volume * (((active - passive).abs().max(1)) as f64).ln()
            } else {
                0.0
            };
            if final_us < tr_prev_t {
                tr_sorted = false;
            }
            tr_prev_t = final_us;
            trades.push(TradeLite {
                time_us: final_us,
                price,
                volume,
                turnover,
                active_order: active,
                vol_log_age,
                flag: fl_u8,
                has_age,
            });
        }
    })?;

    if !tr_sorted {
        trades.sort_by_key(|r| r.time_us);
    }
    if !cx_sorted {
        cancels.sort_by_key(|r| r.time_us);
    }
    Ok(())
}

/// 流式列裁剪解析盘口快照 CSV：仅扫前 25 列（0..25），跳过后 36 列，只提取 `(time_us, imb, top)`。
pub fn read_market_stream(
    code: &str,
    date: i64,
    date_bytes: &[u8],
    mkt: &mut Vec<MktLite>,
) -> std::io::Result<()> {
    mkt.clear();
    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);

    let mut tf = DayTimeFilter::new();
    let mut sorted = true;
    let mut prev_t = i64::MIN;

    crate::fast_csv_reader::with_market_csv_lines(code, date, |line| {
        if line.is_empty() {
            return;
        }
        let mut pos = 0usize;
        // col 0: symbol
        let f0 = next_field(line, &mut pos);
        if !symbol_matches_fast(f0, code_bytes, code_norm) {
            return;
        }
        // skip col 1 (datetime)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 2: date
        let f2 = next_field(line, &mut pos);
        if f2 != date_bytes && parse_i64_fast(f2) != date {
            return;
        }
        // skip col 3 (time)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 4: exchtime
        let f4 = next_field(line, &mut pos);
        let exchtime_us = parse_i64_fast(f4);
        let Some(final_us) = tf.adjust(exchtime_us) else {
            return;
        };
        // skip cols 5..=18 (14 fields)
        if !skip_fields(line, &mut pos, 14) {
            return;
        }
        // col 19: total_ask_vol, col 20: total_bid_vol
        // col 21: ask_prc1, col 22: ask_vol1, col 23: bid_prc1, col 24: bid_vol1
        let f19_ask_tot = next_field(line, &mut pos);
        let f20_bid_tot = next_field(line, &mut pos);
        let f21_ask_p1 = next_field(line, &mut pos);
        let f22_ask_v1 = next_field(line, &mut pos);
        let f23_bid_p1 = next_field(line, &mut pos);
        let f24_bid_v1 = next_field(line, &mut pos);

        let ask_prc1 = parse_f64_fast(f21_ask_p1);
        if ask_prc1 == 0.0 {
            return;
        }
        let bid_prc1 = parse_f64_fast(f23_bid_p1);
        if bid_prc1 == 0.0 {
            return;
        }
        let total_ask_vol = parse_f64_fast(f19_ask_tot);
        let total_bid_vol = parse_f64_fast(f20_bid_tot);
        let tot = total_bid_vol + total_ask_vol;
        if tot > 0.0 {
            let imb = (total_bid_vol - total_ask_vol) / tot;
            let top = parse_f64_fast(f24_bid_v1) + parse_f64_fast(f22_ask_v1);
            if final_us < prev_t {
                sorted = false;
            }
            prev_t = final_us;
            mkt.push(MktLite {
                time_us: final_us,
                imb,
                top,
            });
        }
    })?;

    if !sorted {
        mkt.sort_by_key(|r| r.time_us);
    }
    Ok(())
}
