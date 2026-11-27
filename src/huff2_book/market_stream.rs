//! 流式十档盘口零拷贝字节行解析器（直接输出 192 B 紧凑 `CompactFrame`）。
//! 底层文件读取、256 KiB 分块缓冲复用、`POSIX_FADV_SEQUENTIAL` 与 `POSIX_FADV_DONTNEED`
//! 全部唯一委托正式库统一入口 `crate::fast_csv_reader::with_market_csv_lines`。

use super::huff_engine::{CompactFrame, DECAY_WEIGHTS_11, N_PARAMS};

const AFTERNOON_START_SEC: i64 = 13 * 3600;
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;

const POW10: [f64; 16] = [
    1.0,
    1e1,
    1e2,
    1e3,
    1e4,
    1e5,
    1e6,
    1e7,
    1e8,
    1e9,
    1e10,
    1e11,
    1e12,
    1e13,
    1e14,
    1e15,
];

/// Pass 1 线程局部临时缓冲（随单日 Pass 1 作用域创建与释放，零常驻 worker TLS 内存）
pub(crate) struct Pass1Scratch {
    d_turns: Vec<f32>,
    valid_dt: Vec<f32>,
}

impl Pass1Scratch {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            d_turns: Vec::with_capacity(5000),
            valid_dt: Vec::with_capacity(5000),
        }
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
    if let Some(dot) = memchr::memchr(b'.', s) {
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
fn symbol_field_matches_pre(field: &[u8], code_bytes: &[u8], norm_code: Option<&[u8]>) -> bool {
    if field == code_bytes {
        return true;
    }
    if let Some(nc) = norm_code {
        if field == nc {
            return true;
        }
        if let Some(nf) = normalize_symbol_digits(field) {
            return nf == nc;
        }
    }
    false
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
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    let mut val: i64 = 0;
    while i < len {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        val = val * 10 + (d as i64);
        i += 1;
    }
    if neg {
        -val
    } else {
        val
    }
}

/// 直接从 `line[*pos..]` 单趟解析下一个逗号分隔的 `f64` 并前进 `*pos` 到逗号之后。
/// 省去对每个短数字字段的 `memchr` 调用与二次扫描，数值与 `fast_csv_reader::parse_f64_fast` 逐位一致。
#[inline(always)]
fn parse_next_f64(line: &[u8], pos: &mut usize) -> f64 {
    let len = line.len();
    let start = *pos;
    if start >= len {
        return 0.0;
    }
    let mut i = start;
    let b0 = line[i];
    if b0 == b',' {
        *pos = i + 1;
        return 0.0;
    }
    let mut neg = false;
    if b0 == b'-' {
        neg = true;
        i += 1;
    } else if b0 == b'+' {
        i += 1;
    }

    let mut int_u: u64 = 0;
    let mut int_digits = 0usize;
    while i < len {
        let c = line[i];
        let d = c.wrapping_sub(b'0');
        if d <= 9 {
            int_u = int_u * 10 + (d as u64);
            int_digits += 1;
            i += 1;
            if int_digits > 15 {
                return parse_next_f64_slow(line, start, pos);
            }
        } else if c == b',' {
            *pos = i + 1;
            let r = int_u as f64;
            return if neg { -r } else { r };
        } else if c == b'.' {
            i += 1;
            let mut frac_u: u64 = 0;
            let mut frac_digits = 0usize;
            while i < len {
                let cf = line[i];
                let df = cf.wrapping_sub(b'0');
                if df <= 9 {
                    frac_u = frac_u * 10 + (df as u64);
                    frac_digits += 1;
                    i += 1;
                    if frac_digits > 15 {
                        return parse_next_f64_slow(line, start, pos);
                    }
                } else if cf == b',' {
                    *pos = i + 1;
                    let mut r = if frac_u == 0 {
                        int_u as f64
                    } else {
                        (int_u as f64) + (frac_u as f64) / POW10[frac_digits]
                    };
                    if neg {
                        r = -r;
                    }
                    return r;
                } else {
                    return parse_next_f64_slow(line, start, pos);
                }
            }
            *pos = len;
            let mut r = if frac_u == 0 {
                int_u as f64
            } else {
                (int_u as f64) + (frac_u as f64) / POW10[frac_digits]
            };
            if neg {
                r = -r;
            }
            return r;
        } else {
            return parse_next_f64_slow(line, start, pos);
        }
    }
    *pos = len;
    let r = int_u as f64;
    if neg {
        -r
    } else {
        r
    }
}

#[cold]
#[inline(never)]
fn parse_next_f64_slow(line: &[u8], start: usize, pos: &mut usize) -> f64 {
    let field = if let Some(rel) = memchr::memchr(b',', &line[start..]) {
        let end = start + rel;
        *pos = end + 1;
        &line[start..end]
    } else {
        *pos = line.len();
        &line[start..]
    };
    parse_f64_fallback(field)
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

/// 从字节切片按逗号前进取下一字段（空返回 `&[]`）
#[inline(always)]
fn next_field<'a>(line: &'a [u8], pos: &mut usize) -> &'a [u8] {
    let p = *pos;
    if p >= line.len() {
        return &[];
    }
    if let Some(rel) = memchr::memchr(b',', &line[p..]) {
        let end = p + rel;
        *pos = end + 1;
        &line[p..end]
    } else {
        *pos = line.len();
        &line[p..]
    }
}

/// 连续跳过 `k` 个逗号（快速跳列）
#[inline(always)]
fn skip_fields(line: &[u8], pos: &mut usize, k: usize) -> bool {
    let mut p = *pos;
    for _ in 0..k {
        if p >= line.len() {
            *pos = line.len();
            return false;
        }
        if let Some(rel) = memchr::memchr(b',', &line[p..]) {
            p += rel + 1;
        } else {
            *pos = line.len();
            return false;
        }
    }
    *pos = p;
    true
}

pub(crate) struct StreamStockResult {
    pub(crate) start_idx: usize,
    pub(crate) len: usize,
    pub(crate) mean_prc: f64,
    pub(crate) avg_share: [[f64; 22]; N_PARAMS],
}

/// 经由正式库统一入口 `crate::fast_csv_reader::with_market_csv_lines` 流式读取单股盘口，
/// 直接把 192 B 紧凑帧追加写入 `slab_out`。有效帧 `< 10` 时回滚 `slab_out` 并返回 `Ok(None)`。
pub(crate) fn stream_stock_into_slab(
    code: &str,
    date: i64,
    slab_out: &mut Vec<CompactFrame>,
    scratch: &mut Pass1Scratch,
) -> std::io::Result<Option<StreamStockResult>> {
    let start_idx = slab_out.len();
    let code_bytes = code.as_bytes();
    let norm_code = normalize_symbol_digits(code_bytes);

    let mut prev_vol = 0.0f64;
    let mut prev_turn = 0.0f64;
    let mut prev_mid = 0.0f64;
    let mut prev_raw_sec = 0u16;
    let mut prev_is_pm = 0u8;
    let mut has_prev = false;

    let mut sum_prc = 0.0f64;
    let mut sum_share = [[0.0f64; 22]; N_PARAMS];

    let d_turns = &mut scratch.d_turns;
    let valid_dt = &mut scratch.valid_dt;
    d_turns.clear();
    valid_dt.clear();

    crate::fast_csv_reader::with_market_csv_lines(code, date, |line| {
        if line.is_empty() {
            return;
        }
        let mut pos = 0usize;
        // col 0: symbol
        let f_sym = next_field(line, &mut pos);
        if !symbol_field_matches_pre(f_sym, code_bytes, norm_code) {
            return;
        }
        // col 1: datetime (skip)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 2: date
        let f_date = next_field(line, &mut pos);
        if parse_i64_fast(f_date) != date {
            return;
        }
        // col 3: time (skip)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 4: exchtime
        let f_exch = next_field(line, &mut pos);
        let exchtime_us = parse_i64_fast(f_exch);
        if exchtime_us == 0 {
            return;
        }
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        let is_pm: u8 = if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            1
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            0
        } else {
            return;
        };

        // col 5: localtime (skip)
        if !skip_fields(line, &mut pos, 1) {
            return;
        }
        // col 6: last_prc
        let last_prc_raw = parse_next_f64(line, &mut pos);

        // cols 7..13 (7 fields: status..low_limited) skip
        if !skip_fields(line, &mut pos, 7) {
            return;
        }
        // col 14: volume, col 15: turnover
        let volume = parse_next_f64(line, &mut pos);
        let turnover = parse_next_f64(line, &mut pos);

        // cols 16..18 (3 fields: num_trades, weighted_ask_prc, weighted_bid_prc) skip
        if !skip_fields(line, &mut pos, 3) {
            return;
        }
        // col 19: total_ask_vol, col 20: total_bid_vol
        let total_ask_vol = parse_next_f64(line, &mut pos);
        let total_bid_vol = parse_next_f64(line, &mut pos);

        // col 21..24: ask_prc1, ask_vol1, bid_prc1, bid_vol1
        let a1 = parse_next_f64(line, &mut pos);
        let av0 = parse_next_f64(line, &mut pos);
        let b1 = parse_next_f64(line, &mut pos);
        let bv0 = parse_next_f64(line, &mut pos);
        if b1 <= 0.0 || a1 <= 0.0 || !b1.is_finite() || !a1.is_finite() {
            return;
        }

        let mid = 0.5 * (b1 + a1);
        let lprc = if last_prc_raw > 0.0 && last_prc_raw.is_finite() {
            last_prc_raw
        } else {
            mid
        };

        let mut vols22 = [0.0f32; 22];
        let mut amts22 = [0.0f32; 22];
        let bv0_c = bv0.max(0.0);
        let av0_c = av0.max(0.0);
        let mut sum_bv = bv0_c;
        let mut sum_av = av0_c;
        let mut last_valid_bp = b1;
        let mut last_valid_ap = a1;
        vols22[0] = bv0_c as f32;
        vols22[11] = av0_c as f32;
        amts22[0] = (bv0_c * b1) as f32;
        amts22[11] = (av0_c * a1) as f32;

        for k in 1..10 {
            let ap_raw = parse_next_f64(line, &mut pos);
            let av_raw = parse_next_f64(line, &mut pos);
            let bp_raw = parse_next_f64(line, &mut pos);
            let bv_raw = parse_next_f64(line, &mut pos);

            let bv = bv_raw.max(0.0);
            let av = av_raw.max(0.0);
            let bp = if bp_raw > 0.0 {
                last_valid_bp = bp_raw;
                bp_raw
            } else {
                last_valid_bp
            };
            let ap = if ap_raw > 0.0 {
                last_valid_ap = ap_raw;
                ap_raw
            } else {
                last_valid_ap
            };
            sum_bv += bv;
            sum_av += av;
            vols22[k] = bv as f32;
            vols22[11 + k] = av as f32;
            amts22[k] = (bv * bp) as f32;
            amts22[11 + k] = (av * ap) as f32;
        }

        let b_hid = (total_bid_vol - sum_bv).max(0.0);
        let a_hid = (total_ask_vol - sum_av).max(0.0);
        let tot_v = sum_bv + b_hid + sum_av + a_hid;
        if tot_v <= 0.0 || !tot_v.is_finite() {
            return;
        }
        vols22[10] = b_hid as f32;
        vols22[21] = a_hid as f32;
        amts22[10] = (b_hid * last_valid_bp) as f32;
        amts22[21] = (a_hid * last_valid_ap) as f32;

        let raw_sec = day_offset as u16;
        let cont_sec: u16 = if is_pm == 1 {
            (((day_offset as u32) - 46800 + 7200).min(14399)) as u16
        } else {
            (((day_offset as u32).saturating_sub(34200)).min(7200)) as u16
        };

        let (d_vol, d_turn, d_mid, break_chain) = if has_prev {
            let bc = is_pm != prev_is_pm || raw_sec.saturating_sub(prev_raw_sec) > 15;
            (
                (volume - prev_vol).max(0.0) as f32,
                (turnover - prev_turn).max(0.0) as f32,
                (mid - prev_mid) as f32,
                bc,
            )
        } else {
            (0.0f32, 0.0f32, 0.0f32, false)
        };

        let spread = (a1 - b1).max(0.0) as f32;
        let mut slice_bits: u16 = 1u16; // bit 0: all
        if cont_sec < 1800 {
            slice_bits |= 1 << 1; // open30m
        }
        if cont_sec >= 1800 && cont_sec <= 7200 && is_pm == 0 {
            slice_bits |= 1 << 2; // late_am
        }
        if is_pm == 1 && cont_sec < 9000 {
            slice_bits |= 1 << 3; // early_pm
        }
        if cont_sec >= 1800 && cont_sec < 12600 {
            slice_bits |= 1 << 4; // midday
        }
        if cont_sec >= 12600 {
            slice_bits |= 1 << 5; // tail30m
        }
        if spread > 0.015 {
            slice_bits |= 1 << 6; // wide_spr
        } else {
            slice_bits |= 1 << 7; // tight_spr
        }
        // bit 8 (shock_trd) 在本股流式读完算出 shock_thr 后回填
        if has_prev {
            if d_vol <= 0.0 {
                slice_bits |= 1 << 9; // quiet_zero
            }
            if d_mid > 1e-5 {
                slice_bits |= 1 << 10; // up_tick
            }
            if d_mid < -1e-5 {
                slice_bits |= 1 << 11; // dn_tick
            }
        }
        if break_chain {
            slice_bits |= 1 << 12;
        }
        if is_pm == 1 {
            slice_bits |= 1 << 13;
        }

        prev_vol = volume;
        prev_turn = turnover;
        prev_mid = mid;
        prev_raw_sec = raw_sec;
        prev_is_pm = is_pm;
        has_prev = true;

        d_turns.push(d_turn);
        if d_turn > 0.0 && d_turn.is_finite() {
            valid_dt.push(d_turn);
        }

        // 累加 3 套权重份额（与 extract_weights22 逐位一致）
        let mut sw0 = 0.0f64;
        let mut sw1 = 0.0f64;
        let mut sw2 = 0.0f64;
        for i in 0..22 {
            sw0 += vols22[i] as f64;
            sw1 += amts22[i] as f64;
        }
        let mut w2 = [0.0f64; 22];
        for k in 0..11 {
            let dw = DECAY_WEIGHTS_11[k];
            w2[k] = (vols22[k] as f64) * dw;
            w2[11 + k] = (vols22[11 + k] as f64) * dw;
        }
        for i in 0..22 {
            sw2 += w2[i];
        }
        if sw0 > 0.0 {
            let inv0 = 1.0 / sw0;
            for i in 0..22 {
                sum_share[0][i] += (vols22[i] as f64) * inv0;
            }
        }
        if sw1 > 0.0 {
            let inv1 = 1.0 / sw1;
            for i in 0..22 {
                sum_share[1][i] += (amts22[i] as f64) * inv1;
            }
        }
        if sw2 > 0.0 {
            let inv2 = 1.0 / sw2;
            for i in 0..22 {
                sum_share[2][i] += w2[i] * inv2;
            }
        }

        sum_prc += lprc;
        slab_out.push(CompactFrame {
            vols22,
            amts22,
            last_prc: lprc as f32,
            tot_vol_sum: tot_v as f32,
            raw_sec,
            slice_bits,
            bar_idx: ((cont_sec as usize) / 300).min(47) as u8,
            _pad: [0; 3],
        });
    })?;

    let nf = slab_out.len() - start_idx;
    if nf < 10 {
        slab_out.truncate(start_idx);
        return Ok(None);
    }

    // 计算该股 P80 大单冲击阈值并回填 slice_bits bit 8（帧仍热在 L2 缓存中）
    let m_dt = valid_dt.len();
    let shock_thr = if m_dt == 0 {
        f32::INFINITY
    } else {
        let idx = ((m_dt - 1) * 80) / 100;
        valid_dt.select_nth_unstable_by(idx, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        valid_dt[idx]
    };
    if shock_thr.is_finite() {
        let fr_slice = &mut slab_out[start_idx..start_idx + nf];
        for t in 1..nf {
            if d_turns[t] >= shock_thr {
                fr_slice[t].slice_bits |= 1 << 8;
            }
        }
    }

    let nf_f = nf as f64;
    for p_idx in 0..N_PARAMS {
        for i in 0..22 {
            sum_share[p_idx][i] /= nf_f;
        }
    }

    Ok(Some(StreamStockResult {
        start_idx,
        len: nf,
        mean_prc: sum_prc / nf_f,
        avg_share: sum_share,
    }))
}
