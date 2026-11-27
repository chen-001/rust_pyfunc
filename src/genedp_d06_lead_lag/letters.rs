//! 多时段 × 多时钟（时间钟 10s/15s/30s/60s + 成交量钟 + 事件钟）× 8 大微观行为字母表。
//! 采用 5 秒微格（全天 2,844 格）单趟扫描，O(L) 无损聚合出全部 3 时段 × 4 档时间钟 Bars，
//! 并支持群体锚点累加与剔除个股自身（Leave-One-Out）后的确定性编码。

use super::reader::{MarketRecord, TradeRecord};

pub const SEC_US: i64 = 1_000_000;
pub const OPEN_US: i64 = (9 * 3600 + 30 * 60) * SEC_US;
pub const DAY_SEC: usize = 14_220; // 09:30-11:30 (7200s) + 13:00-14:57 (7020s)
pub const BASE_STEP_SEC: usize = 5;
pub const N_BASE5: usize = DAY_SEC / BASE_STEP_SEC; // 2844 个 5s 基础格

/// 三个连续竞价分析时段：(名称, 在 5s 基础格中的起点下标, 在秒中的起点)
pub const WINDOWS: [(&str, usize, i64); 3] = [
    ("all", 0, 0),            // 09:30 - 14:57 (14220s, 2844 base5)
    ("pm", 1440, 7200),       // 13:00 - 14:57 (7020s, 1404 base5)
    ("tail", 2484, 12420),    // 14:27 - 14:57 (1800s, 360 base5)
];

/// 四档时间钟粒度：(标记, 秒数, 合并几个 5s 格)
pub const TIME_GRAINS: [(&str, f64, usize); 4] = [
    ("t1", 10.0, 2),
    ("t2", 15.0, 3),
    ("t3", 30.0, 6),
    ("t4", 60.0, 12),
];

/// 8 大微观行为字母表（均为 3×3 双属性编码，1..10，0 为静默格；仅 CXL 依赖撤单且名字含 cxl）
pub const A_PX: usize = 0;
pub const A_FLOW: usize = 1;
pub const A_SIZE: usize = 2;
pub const A_BIG: usize = 3;
pub const A_CXL: usize = 4;
pub const A_OID: usize = 5;
pub const A_OBI: usize = 6;

/// 成交量钟与事件钟采用的 5 个逐笔类字母表（不含依赖物理时钟的撤单与盘口快照）
pub const EV_ALPHAS: [usize; 5] = [A_PX, A_FLOW, A_SIZE, A_BIG, A_OID];

/// 每个时段共 42 条行为序列流：
///   0..32: 时间钟 t1, t2, t3, t4 × 8 个字母表
///   32..37: 成交量钟 v1（格数同 t3）× 5 个逐笔字母表
///   37..42: 事件钟 e1（格数同 t3）× 5 个逐笔字母表
pub const N_STREAMS: usize = 42;

#[derive(Clone, Copy)]
pub struct StreamSpec {
    pub tag: &'static str,    // 如 "t1_px", "v1_flow"
    pub clock_idx: usize,     // 0..4 为 t1..t4, 4 为 v1, 5 为 e1
    pub alpha: usize,         // 0..8
    pub unit_scale: f64,      // 将格差 (j - i) 转为物理单位的乘子：时间钟为秒数，量钟/事件钟为进度百分点 (100/L)
    pub is_cxl: bool,
}

pub fn stream_specs_for_win(wi: usize) -> Vec<StreamSpec> {
    const NAMES_T: [[&str; 8]; 4] = [
        ["t1_px", "t1_flow", "t1_size", "t1_big", "t1_cxl", "t1_oid", "t1_obi", "t1_spr"],
        ["t2_px", "t2_flow", "t2_size", "t2_big", "t2_cxl", "t2_oid", "t2_obi", "t2_spr"],
        ["t3_px", "t3_flow", "t3_size", "t3_big", "t3_cxl", "t3_oid", "t3_obi", "t3_spr"],
        ["t4_px", "t4_flow", "t4_size", "t4_big", "t4_cxl", "t4_oid", "t4_obi", "t4_spr"],
    ];
    const NAMES_V: [&str; 5] = ["v1_px", "v1_flow", "v1_size", "v1_big", "v1_oid"];
    const NAMES_E: [&str; 5] = ["e1_px", "e1_flow", "e1_size", "e1_big", "e1_oid"];

    let l_t3 = (N_BASE5 - WINDOWS[wi].1) / TIME_GRAINS[2].2;
    let pct_scale = 100.0 / (l_t3 as f64);
    let mut v = Vec::with_capacity(N_STREAMS);
    for gi in 0..4 {
        let dt = TIME_GRAINS[gi].1;
        for al in 0..8 {
            v.push(StreamSpec {
                tag: NAMES_T[gi][al],
                clock_idx: gi,
                alpha: al,
                unit_scale: dt,
                is_cxl: al == A_CXL,
            });
        }
    }
    for (idx, &al) in EV_ALPHAS.iter().enumerate() {
        v.push(StreamSpec {
            tag: NAMES_V[idx],
            clock_idx: 4,
            alpha: al,
            unit_scale: pct_scale,
            is_cxl: false,
        });
    }
    for (idx, &al) in EV_ALPHAS.iter().enumerate() {
        v.push(StreamSpec {
            tag: NAMES_E[idx],
            clock_idx: 5,
            alpha: al,
            unit_scale: pct_scale,
            is_cxl: false,
        });
    }
    debug_assert_eq!(v.len(), N_STREAMS);
    v
}

/// 撤单起始日规则：沪市 20211105，深市 20160104，北交所无统一逐笔撤单置 false
#[inline]
pub fn cxl_ok_single(code: &str, date: i64) -> bool {
    let start = match code.as_bytes().first().copied().unwrap_or(0) {
        b'6' => 20211105,
        b'0' | b'3' => 20160104,
        _ => i64::MAX,
    };
    date >= start
}

#[inline]
pub fn active_passive(t: &TradeRecord) -> (i64, i64) {
    match t.flag {
        66 => (t.bid_order, t.ask_order),
        83 => (t.ask_order, t.bid_order),
        _ => (0, 0),
    }
}

/// 按主动委托号聚合成交量，达到本序列 P90 的主动大单标记
pub fn mark_big_orders(
    ts: &[TradeRecord],
    out_big: &mut Vec<bool>,
    scratch: &mut Vec<(i64, f64)>,
    qbuf: &mut Vec<f64>,
) {
    out_big.clear();
    out_big.resize(ts.len(), false);
    scratch.clear();
    let mut prev_a = 0i64;
    let mut prev_v = 0.0f64;
    for t in ts {
        let (a, _) = active_passive(t);
        if a > 0 && t.volume > 0.0 {
            if a == prev_a {
                prev_v += t.volume;
            } else {
                if prev_a > 0 {
                    scratch.push((prev_a, prev_v));
                }
                prev_a = a;
                prev_v = t.volume;
            }
        }
    }
    if prev_a > 0 {
        scratch.push((prev_a, prev_v));
    }
    if scratch.is_empty() {
        return;
    }
    scratch.sort_unstable_by(|x, y| x.0.cmp(&y.0));
    let mut w = 0usize;
    for r in 1..scratch.len() {
        if scratch[r].0 == scratch[w].0 {
            scratch[w].1 += scratch[r].1;
        } else {
            w += 1;
            scratch[w] = scratch[r];
        }
    }
    scratch.truncate(w + 1);
    qbuf.clear();
    qbuf.extend(scratch.iter().map(|x| x.1));
    let q_idx = (qbuf.len() * 9 / 10).min(qbuf.len() - 1);
    let (_, thr_ref, _) = qbuf.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
    let thr = *thr_ref;
    // 只保留 >= thr 的大单委托号（原顺序已严格升序，体积缩小约 10 倍，常驻 L1 cache）
    let mut bw = 0usize;
    for r in 0..scratch.len() {
        if scratch[r].1 >= thr {
            scratch[bw].0 = scratch[r].0;
            bw += 1;
        }
    }
    let big_slice = &scratch[..bw];
    let mut last_a = 0i64;
    let mut last_hit = false;
    for (idx, t) in ts.iter().enumerate() {
        let (a, _) = active_passive(t);
        if a > 0 {
            if a == last_a {
                out_big[idx] = last_hit;
            } else {
                let hit = big_slice.binary_search_by(|x| x.0.cmp(&a)).is_ok();
                last_a = a;
                last_hit = hit;
                out_big[idx] = hit;
            }
        }
    }
}

/// 5 秒基础微格统计（支持无损合并到 10s/15s/30s/60s）
#[derive(Clone, Copy, Default)]
pub struct Cell5s {
    pub vol: f64,
    pub buy: f64,
    pub sell: f64,
    pub n: f64,
    pub big_buy: f64,
    pub big_sell: f64,
    pub cancel: f64,
    pub cancel_bid: f64,
    pub cancel_ask: f64,
    pub px_open: f64,
    pub px_close: f64,
    pub px_high: f64,
    pub px_low: f64,
    pub first_act: i64,
    pub last_act: i64,
    pub sw_inner: f64,
    pub age_sum: f64,
    pub age_w: f64,
    pub has_mkt: bool,
    pub imb: f64,
    pub tot_book: f64,
    pub spread: f64,
    pub top_vol: f64,
}

/// 任意时钟与粒度下的标准格子统计序列
#[derive(Clone, Default)]
pub struct Bars {
    pub len: usize,
    pub vol: Vec<f64>,
    pub mag: Vec<f64>,
    pub buy: Vec<f64>,
    pub sell: Vec<f64>,
    pub n: Vec<f64>,
    pub ret: Vec<f64>,
    pub range: Vec<f64>,
    pub big_buy: Vec<f64>,
    pub big_sell: Vec<f64>,
    pub cancel: Vec<f64>,
    pub cancel_bid: Vec<f64>,
    pub cancel_ask: Vec<f64>,
    pub log_age: Vec<f64>,
    pub switch_rate: Vec<f64>,
    pub imb: Vec<f64>,
    pub net_add: Vec<f64>,
    pub spread: Vec<f64>,
    pub top_vol: Vec<f64>,
}

impl Bars {
    pub fn with_len(l: usize) -> Self {
        let z = vec![0.0; l];
        let nan = vec![f64::NAN; l];
        Self {
            len: l,
            vol: z.clone(),
            mag: z.clone(),
            buy: z.clone(),
            sell: z.clone(),
            n: z.clone(),
            ret: nan.clone(),
            range: nan.clone(),
            big_buy: z.clone(),
            big_sell: z.clone(),
            cancel: z.clone(),
            cancel_bid: z.clone(),
            cancel_ask: z,
            log_age: nan.clone(),
            switch_rate: nan,
            imb: vec![f64::NAN; l],
            net_add: vec![f64::NAN; l],
            spread: vec![f64::NAN; l],
            top_vol: vec![f64::NAN; l],
        }
    }
}

/// 预计算每笔成交的对数委托差（仅算一次 ln，供 5s 与全部量钟/事件钟复用，逐位等价）
pub fn precompute_log_ages(trades: &[TradeRecord]) -> Vec<f64> {
    let mut out = vec![0.0f64; trades.len()];
    for (idx, t) in trades.iter().enumerate() {
        let (act, pas) = active_passive(t);
        if act > 0 && pas > 0 {
            out[idx] = (((act - pas).max(1)) as f64).ln();
        }
    }
    out
}

/// 单趟扫描构建全天 2,844 个 5 秒基础微格
pub fn build_base5s(
    trades: &[TradeRecord],
    big: &[bool],
    log_ages: &[f64],
    cancels: &[TradeRecord],
    mkt: &[MarketRecord],
    day_us: i64,
) -> Vec<Cell5s> {
    let mut cells = vec![Cell5s::default(); N_BASE5];
    let step_us = (BASE_STEP_SEC as i64) * SEC_US;
    let open_abs = day_us + OPEN_US;
    let bin_of = |t_us: i64| -> usize {
        (((t_us - open_abs) / step_us).max(0) as usize).min(N_BASE5 - 1)
    };

    for (idx, t) in trades.iter().enumerate() {
        let b = bin_of(t.time_us);
        let c = &mut cells[b];
        if c.n == 0.0 {
            c.px_open = t.price;
            c.px_high = t.price;
            c.px_low = t.price;
        } else {
            if t.price > c.px_high {
                c.px_high = t.price;
            }
            if t.price < c.px_low {
                c.px_low = t.price;
            }
        }
        c.px_close = t.price;
        c.vol += t.volume;
        c.n += 1.0;
        match t.flag {
            66 => c.buy += t.volume,
            83 => c.sell += t.volume,
            _ => {}
        }
        if big[idx] {
            if t.flag == 66 {
                c.big_buy += t.volume;
            } else if t.flag == 83 {
                c.big_sell += t.volume;
            }
        }
        let (act, pas) = active_passive(t);
        if act > 0 {
            if c.first_act == 0 {
                c.first_act = act;
            } else if act != c.last_act {
                c.sw_inner += 1.0;
            }
            c.last_act = act;
            if pas > 0 {
                c.age_sum += t.volume * log_ages[idx];
                c.age_w += t.volume;
            }
        }
    }

    for t in cancels {
        let b = bin_of(t.time_us);
        let c = &mut cells[b];
        c.cancel += t.volume;
        if t.bid_order > 0 {
            c.cancel_bid += t.volume;
        } else if t.ask_order > 0 {
            c.cancel_ask += t.volume;
        }
    }

    let mut last_mkt: Option<(f64, f64, f64, f64)> = None;
    let mut p = 0usize;
    for b in 0..N_BASE5 {
        let end_us = open_abs + step_us * ((b + 1) as i64);
        while p < mkt.len() && (mkt[p].time_us < end_us || b == N_BASE5 - 1) {
            let s = &mkt[p];
            let (bv, av) = (s.total_bid_vol, s.total_ask_vol);
            let mid = (s.ask_prcs[0] + s.bid_prcs[0]) * 0.5;
            if bv + av > 0.0 && mid > 0.0 {
                last_mkt = Some((
                    (bv - av) / (bv + av),
                    bv + av,
                    (s.ask_prcs[0] - s.bid_prcs[0]) / mid,
                    s.ask_vols[0] + s.bid_vols[0],
                ));
            }
            p += 1;
        }
        if let Some((imb, tot, spr, top)) = last_mkt {
            cells[b].has_mkt = true;
            cells[b].imb = imb;
            cells[b].tot_book = tot;
            cells[b].spread = spr;
            cells[b].top_vol = top;
        }
    }
    cells
}

/// 从 5 秒微格切片合并出指定时段与时间钟粒度的 Bars
pub fn aggregate_time_bars(cells: &[Cell5s], start5: usize, merge_k: usize) -> Bars {
    let slice = &cells[start5..];
    let l = slice.len() / merge_k;
    let mut out = Bars::with_len(l);
    let mut prev_close = f64::NAN;
    let mut prev_book = f64::NAN;

    for idx in 0..l {
        let sub = &slice[(idx * merge_k)..((idx + 1) * merge_k)];
        let (mut vol, mut buy, mut sell, mut n) = (0.0, 0.0, 0.0, 0.0);
        let (mut bbuy, mut bsell, mut cxl, mut cb, mut ca) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut px_o, mut px_c, mut px_h, mut px_l) = (0.0, 0.0, f64::MIN, f64::MAX);
        let mut has_tr = false;
        let mut sw = 0.0;
        let mut last_act = 0i64;
        let mut age_s = 0.0;
        let mut age_w = 0.0;
        let mut mkt_snap: Option<(f64, f64, f64, f64)> = None;

        for sc in sub {
            vol += sc.vol;
            buy += sc.buy;
            sell += sc.sell;
            n += sc.n;
            bbuy += sc.big_buy;
            bsell += sc.big_sell;
            cxl += sc.cancel;
            cb += sc.cancel_bid;
            ca += sc.cancel_ask;
            if sc.n > 0.0 {
                if !has_tr {
                    has_tr = true;
                    px_o = sc.px_open;
                }
                px_c = sc.px_close;
                if sc.px_high > px_h {
                    px_h = sc.px_high;
                }
                if sc.px_low < px_l {
                    px_l = sc.px_low;
                }
                if sc.first_act > 0 {
                    if last_act > 0 && sc.first_act != last_act {
                        sw += 1.0;
                    }
                    sw += sc.sw_inner;
                    last_act = sc.last_act;
                }
                age_s += sc.age_sum;
                age_w += sc.age_w;
            }
            if sc.has_mkt {
                mkt_snap = Some((sc.imb, sc.tot_book, sc.spread, sc.top_vol));
            }
        }

        out.vol[idx] = vol;
        out.mag[idx] = vol;
        out.buy[idx] = buy;
        out.sell[idx] = sell;
        out.n[idx] = n;
        out.big_buy[idx] = bbuy;
        out.big_sell[idx] = bsell;
        out.cancel[idx] = cxl;
        out.cancel_bid[idx] = cb;
        out.cancel_ask[idx] = ca;

        if has_tr {
            let base = if prev_close.is_finite() { prev_close } else { px_o };
            if base > 0.0 {
                out.ret[idx] = px_c / base - 1.0;
            }
            if px_l > 0.0 && px_h >= px_l {
                out.range[idx] = px_h / px_l - 1.0;
            }
            prev_close = px_c;
            if n > 0.0 {
                out.switch_rate[idx] = sw / n;
            }
            if age_w > 0.0 {
                out.log_age[idx] = age_s / age_w;
            }
        }
        if let Some((imb, tot_b, spr, top)) = mkt_snap {
            out.imb[idx] = imb;
            out.spread[idx] = spr;
            out.top_vol[idx] = top;
            if prev_book.is_finite() {
                out.net_add[idx] = tot_b - prev_book + vol;
            }
            prev_book = tot_b;
        }
    }
    out
}

/// 成交量钟（use_vol=true）与事件/等笔数钟（use_vol=false）Bars 构建
pub fn build_event_clock_bars(
    trades: &[TradeRecord],
    big: &[bool],
    log_ages: &[f64],
    l: usize,
    use_vol: bool,
) -> Bars {
    let mut b = Bars::with_len(l);
    if trades.is_empty() || l == 0 {
        return b;
    }
    let total_v: f64 = if use_vol {
        trades.iter().map(|t| t.volume).sum()
    } else {
        trades.len() as f64
    };
    if total_v <= 0.0 {
        return b;
    }
    let mut acc = 0.0f64;
    let mut cur = usize::MAX;
    let (mut px_o, mut px_c, mut hi, mut lo, mut prev_c) = (0.0, 0.0, f64::MIN, f64::MAX, f64::NAN);
    let (mut first_t, mut last_t) = (0i64, 0i64);
    let (mut sw, mut prev_act, mut age_s, mut age_w) = (0.0, 0i64, 0.0, 0.0);

    let flush = |b: &mut Bars,
                 c: usize,
                 px_o: f64,
                 px_c: f64,
                 hi: f64,
                 lo: f64,
                 prev_c: f64,
                 first_t: i64,
                 last_t: i64,
                 sw: f64,
                 age_s: f64,
                 age_w: f64| {
        let base = if prev_c.is_finite() { prev_c } else { px_o };
        if base > 0.0 {
            b.ret[c] = px_c / base - 1.0;
        }
        if lo > 0.0 && hi >= lo {
            b.range[c] = hi / lo - 1.0;
        }
        if b.n[c] > 0.0 {
            b.switch_rate[c] = sw / b.n[c];
        }
        if age_w > 0.0 {
            b.log_age[c] = age_s / age_w;
        }
        b.mag[c] = if use_vol {
            ((last_t - first_t).max(0) as f64) / 1e6
        } else {
            b.vol[c]
        };
    };

    for (idx, t) in trades.iter().enumerate() {
        let c = if use_vol {
            let mid = (acc + t.volume * 0.5) / total_v;
            acc += t.volume;
            ((mid * (l as f64)) as usize).min(l - 1)
        } else {
            (idx * l / trades.len()).min(l - 1)
        };
        if c != cur {
            if cur != usize::MAX {
                flush(
                    &mut b, cur, px_o, px_c, hi, lo, prev_c, first_t, last_t, sw, age_s, age_w,
                );
                prev_c = px_c;
            }
            cur = c;
            px_o = t.price;
            hi = t.price;
            lo = t.price;
            first_t = t.time_us;
            sw = 0.0;
            prev_act = 0;
            age_s = 0.0;
            age_w = 0.0;
        } else {
            if t.price > hi {
                hi = t.price;
            }
            if t.price < lo {
                lo = t.price;
            }
        }
        px_c = t.price;
        last_t = t.time_us;
        b.vol[c] += t.volume;
        b.n[c] += 1.0;
        match t.flag {
            66 => b.buy[c] += t.volume,
            83 => b.sell[c] += t.volume,
            _ => {}
        }
        if big[idx] {
            if t.flag == 66 {
                b.big_buy[c] += t.volume;
            } else if t.flag == 83 {
                b.big_sell[c] += t.volume;
            }
        }
        let (act, pas) = active_passive(t);
        if act > 0 {
            if prev_act > 0 && act != prev_act {
                sw += 1.0;
            }
            prev_act = act;
            if pas > 0 {
                age_s += t.volume * log_ages[idx];
                age_w += t.volume;
            }
        }
    }
    if cur != usize::MAX {
        flush(
            &mut b, cur, px_o, px_c, hi, lo, prev_c, first_t, last_t, sw, age_s, age_w,
        );
    }
    b
}

/// 三分位阈值（使用 select_nth_unstable_by 局部选择，免全量排序）
fn tertile_cuts(vals: &[f64], active: impl Fn(usize) -> bool, buf: &mut Vec<f64>) -> [f64; 2] {
    buf.clear();
    for (i, &v) in vals.iter().enumerate() {
        if active(i) && v.is_finite() {
            buf.push(v);
        }
    }
    if buf.is_empty() {
        return [f64::INFINITY, f64::INFINITY];
    }
    let m = buf.len();
    let i1 = (m / 3).min(m - 1);
    let i2 = (m * 2 / 3).min(m - 1);
    let (_, v2_ref, _) = buf.select_nth_unstable_by(i2, |a, b| a.total_cmp(b));
    let c2 = *v2_ref;
    let sub = &mut buf[..(i2 + 1)];
    let (_, v1_ref, _) = sub.select_nth_unstable_by(i1, |a, b| a.total_cmp(b));
    let c1 = *v1_ref;
    [c1, c2]
}

#[inline]
fn tier3(v: f64, c: &[f64; 2]) -> usize {
    if !v.is_finite() {
        1
    } else if v > c[1] {
        2
    } else if v > c[0] {
        1
    } else {
        0
    }
}

#[inline]
fn sign3(v: f64, th: f64) -> usize {
    if !v.is_finite() {
        1
    } else if v > th {
        0
    } else if v < -th {
        2
    } else {
        1
    }
}

/// 将 Bars 编码为指定字母表的行为字母序列 (0..=9) 以及可选的连续有向特征序列（need_sig=false 时跳过 sig 计算）
pub fn encode_stream_ex(
    b: &Bars,
    alpha: usize,
    out_let: &mut Vec<u8>,
    out_sig: &mut Vec<f32>,
    buf: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    need_sig: bool,
) -> usize {
    let l = b.len;
    out_let.clear();
    out_let.resize(l, 0);
    if need_sig {
        out_sig.clear();
        out_sig.resize(l, 0.0);
    }
    let mk = |x: usize, y: usize| (1 + x * 3 + y) as u8;
    let has_tr = |i: usize| b.n[i] > 0.0;
    let mut nz = 0usize;

    match alpha {
        A_PX => {
            let c = tertile_cuts(&b.range, has_tr, buf);
            for i in 0..l {
                if has_tr(i) {
                    let r = if b.ret[i].is_finite() { b.ret[i] } else { 0.0 };
                    out_let[i] = mk(sign3(r, 0.0), tier3(b.range[i], &c));
                    if need_sig {
                        out_sig[i] = r as f32;
                    }
                    nz += 1;
                }
            }
        }
        A_FLOW => {
            let c = tertile_cuts(&b.mag, has_tr, buf);
            for i in 0..l {
                if has_tr(i) {
                    let s = b.buy[i] + b.sell[i];
                    let d = if s > 0.0 {
                        (b.buy[i] - b.sell[i]) / s
                    } else {
                        0.0
                    };
                    out_let[i] = mk(sign3(d, 0.2), tier3(b.mag[i], &c));
                    if need_sig {
                        out_sig[i] = d as f32;
                    }
                    nz += 1;
                }
            }
        }
        A_SIZE => {
            tmp.clear();
            tmp.resize(l, f64::NAN);
            for i in 0..l {
                if b.n[i] > 0.0 {
                    tmp[i] = b.vol[i] / b.n[i];
                }
            }
            let c1 = tertile_cuts(&b.n, has_tr, buf);
            let c2 = tertile_cuts(tmp, has_tr, buf);
            for i in 0..l {
                if has_tr(i) {
                    out_let[i] = mk(tier3(b.n[i], &c1), tier3(tmp[i], &c2));
                    if need_sig {
                        out_sig[i] = (tmp[i].ln_1p()) as f32;
                    }
                    nz += 1;
                }
            }
        }
        A_BIG => {
            tmp.clear();
            tmp.resize(l, f64::NAN);
            for i in 0..l {
                if b.vol[i] > 0.0 {
                    tmp[i] = (b.big_buy[i] + b.big_sell[i]) / b.vol[i];
                }
            }
            let c = tertile_cuts(tmp, has_tr, buf);
            for i in 0..l {
                if has_tr(i) {
                    let s = b.big_buy[i] + b.big_sell[i];
                    let d = if s > 0.0 {
                        (b.big_buy[i] - b.big_sell[i]) / s
                    } else {
                        0.0
                    };
                    out_let[i] = mk(tier3(tmp[i], &c), sign3(d, 0.2));
                    if need_sig {
                        out_sig[i] = (d * tmp[i]) as f32;
                    }
                    nz += 1;
                }
            }
        }
        A_CXL => {
            tmp.clear();
            tmp.resize(l, f64::NAN);
            let act = |i: usize| b.cancel[i] > 0.0 || b.n[i] > 0.0;
            for i in 0..l {
                let s = b.cancel[i] + b.vol[i];
                if s > 0.0 {
                    tmp[i] = b.cancel[i] / s;
                }
            }
            let c = tertile_cuts(tmp, act, buf);
            for i in 0..l {
                if act(i) {
                    let s = b.cancel_bid[i] + b.cancel_ask[i];
                    let d = if s > 0.0 {
                        (b.cancel_bid[i] - b.cancel_ask[i]) / s
                    } else {
                        0.0
                    };
                    out_let[i] = mk(tier3(tmp[i], &c), sign3(d, 0.2));
                    if need_sig {
                        out_sig[i] = (d * tmp[i]) as f32;
                    }
                    nz += 1;
                }
            }
        }
        A_OID => {
            let c1 = tertile_cuts(&b.log_age, has_tr, buf);
            let c2 = tertile_cuts(&b.switch_rate, has_tr, buf);
            for i in 0..l {
                if has_tr(i) {
                    out_let[i] = mk(tier3(b.log_age[i], &c1), tier3(b.switch_rate[i], &c2));
                    if need_sig {
                        out_sig[i] = if b.log_age[i].is_finite() {
                            b.log_age[i] as f32
                        } else {
                            0.0
                        };
                    }
                    nz += 1;
                }
            }
        }
        A_OBI => {
            let ok = |i: usize| b.imb[i].is_finite();
            let c1 = tertile_cuts(&b.imb, ok, buf);
            let c2 = tertile_cuts(&b.net_add, ok, buf);
            for i in 0..l {
                if ok(i) {
                    out_let[i] = mk(tier3(b.imb[i], &c1), tier3(b.net_add[i], &c2));
                    if need_sig {
                        out_sig[i] = b.imb[i] as f32;
                    }
                    nz += 1;
                }
            }
        }
        _ => {
            // A_SPR
            let ok = |i: usize| b.spread[i].is_finite();
            let c1 = tertile_cuts(&b.spread, ok, buf);
            let c2 = tertile_cuts(&b.top_vol, ok, buf);
            for i in 0..l {
                if ok(i) {
                    out_let[i] = mk(tier3(b.spread[i], &c1), tier3(b.top_vol[i], &c2));
                    if need_sig {
                        out_sig[i] = (-b.spread[i]) as f32;
                    }
                    nz += 1;
                }
            }
        }
    }
    nz
}

/// 每只股票单时钟 Bars 的归一化分母标量（只计算一次，供所有群体累加与 LOO 复用，逐位一致）
#[derive(Clone, Copy, Default)]
pub struct BarNorms {
    pub tot_v: f64,
    pub tot_m: f64,
    pub tot_n: f64,
    pub mean_top: f64,
}

impl BarNorms {
    pub fn from_bars(b: &Bars) -> Self {
        let l = b.len;
        let tot_v: f64 = b.vol.iter().sum::<f64>().max(1.0);
        let tot_m: f64 = b.mag.iter().sum::<f64>().max(1e-6);
        let tot_n: f64 = b.n.iter().sum::<f64>().max(1.0);
        let mut tot_top = 0.0;
        let mut top_c = 0.0;
        for i in 0..l {
            if b.top_vol[i].is_finite() {
                tot_top += b.top_vol[i];
                top_c += 1.0;
            }
        }
        let mean_top = if top_c > 0.0 {
            (tot_top / top_c).max(1.0)
        } else {
            1.0
        };
        Self {
            tot_v,
            tot_m,
            tot_n,
            mean_top,
        }
    }
}

/// 群体锚点线性累加器：支持 O(L) 累加多只股票的标准化格子特征，并支持剔除单只股票自身（Leave-One-Out）
#[derive(Clone, Default)]
pub struct GroupAccum {
    pub len: usize,
    pub stock_cnt: usize,
    pub tr_cnt: Vec<u32>,
    pub mkt_cnt: Vec<u32>,
    pub cxl_cnt: Vec<u32>,
    pub vol_share: Vec<f64>,
    pub mag_share: Vec<f64>,
    pub buy_ratio_sum: Vec<f64>,
    pub n_share: Vec<f64>,
    pub ret_sum: Vec<f64>,
    pub range_sum: Vec<f64>,
    pub big_share_sum: Vec<f64>,
    pub big_dir_sum: Vec<f64>,
    pub cxl_share_sum: Vec<f64>,
    pub cxl_dir_sum: Vec<f64>,
    pub log_age_sum: Vec<f64>,
    pub sw_sum: Vec<f64>,
    pub imb_sum: Vec<f64>,
    pub net_add_ratio_sum: Vec<f64>,
    pub spread_sum: Vec<f64>,
    pub top_vol_share_sum: Vec<f64>,
}

impl GroupAccum {
    pub fn with_len(l: usize) -> Self {
        let z = vec![0.0; l];
        let u = vec![0u32; l];
        Self {
            len: l,
            stock_cnt: 0,
            tr_cnt: u.clone(),
            mkt_cnt: u.clone(),
            cxl_cnt: u,
            vol_share: z.clone(),
            mag_share: z.clone(),
            buy_ratio_sum: z.clone(),
            n_share: z.clone(),
            ret_sum: z.clone(),
            range_sum: z.clone(),
            big_share_sum: z.clone(),
            big_dir_sum: z.clone(),
            cxl_share_sum: z.clone(),
            cxl_dir_sum: z.clone(),
            log_age_sum: z.clone(),
            sw_sum: z.clone(),
            imb_sum: z.clone(),
            net_add_ratio_sum: z.clone(),
            spread_sum: z.clone(),
            top_vol_share_sum: z,
        }
    }

    /// 仅正向累加单只股票的 [lo..hi] 格子到 self 的 [0..(hi - lo)]（用于零重复 norm 且严格保序并行构建）
    #[inline]
    pub fn add_pos_range(&mut self, b: &Bars, norms: BarNorms, has_cxl: bool, lo: usize, hi: usize) {
        self.stock_cnt += 1;
        let tot_v = norms.tot_v;
        let tot_m = norms.tot_m;
        let tot_n = norms.tot_n;
        let mean_top = norms.mean_top;
        for i in lo..hi {
            let d = i - lo;
            if b.n[i] > 0.0 {
                self.tr_cnt[d] += 1;
                self.vol_share[d] += b.vol[i] / tot_v;
                self.mag_share[d] += b.mag[i] / tot_m;
                let bs = b.buy[i] + b.sell[i];
                if bs > 0.0 {
                    self.buy_ratio_sum[d] += (b.buy[i] - b.sell[i]) / bs;
                }
                self.n_share[d] += b.n[i] / tot_n;
                if b.ret[i].is_finite() {
                    self.ret_sum[d] += b.ret[i];
                }
                if b.range[i].is_finite() {
                    self.range_sum[d] += b.range[i];
                }
                if b.vol[i] > 0.0 {
                    let btot = b.big_buy[i] + b.big_sell[i];
                    self.big_share_sum[d] += btot / b.vol[i];
                    if btot > 0.0 {
                        self.big_dir_sum[d] += (b.big_buy[i] - b.big_sell[i]) / btot;
                    }
                }
                if b.log_age[i].is_finite() {
                    self.log_age_sum[d] += b.log_age[i];
                }
                if b.switch_rate[i].is_finite() {
                    self.sw_sum[d] += b.switch_rate[i];
                }
            }
            if has_cxl && (b.cancel[i] > 0.0 || b.n[i] > 0.0) {
                self.cxl_cnt[d] += 1;
                let s = b.cancel[i] + b.vol[i];
                if s > 0.0 {
                    self.cxl_share_sum[d] += b.cancel[i] / s;
                }
                let cb = b.cancel_bid[i] + b.cancel_ask[i];
                if cb > 0.0 {
                    self.cxl_dir_sum[d] += (b.cancel_bid[i] - b.cancel_ask[i]) / cb;
                }
            }
            if b.imb[i].is_finite() {
                self.mkt_cnt[d] += 1;
                self.imb_sum[d] += b.imb[i];
                if b.net_add[i].is_finite() {
                    self.net_add_ratio_sum[d] += b.net_add[i] / mean_top;
                }
                if b.spread[i].is_finite() {
                    self.spread_sum[d] += b.spread[i];
                }
                if b.top_vol[i].is_finite() {
                    self.top_vol_share_sum[d] += b.top_vol[i] / mean_top;
                }
            }
        }
    }

    /// 合并分片构建的相邻 GroupAccum 切片
    pub fn concat_chunks(chunks: &[GroupAccum]) -> Self {
        let total_len: usize = chunks.iter().map(|c| c.len).sum();
        let stock_cnt = chunks.first().map(|c| c.stock_cnt).unwrap_or(0);
        let mut out = Self {
            len: total_len,
            stock_cnt,
            tr_cnt: Vec::with_capacity(total_len),
            mkt_cnt: Vec::with_capacity(total_len),
            cxl_cnt: Vec::with_capacity(total_len),
            vol_share: Vec::with_capacity(total_len),
            mag_share: Vec::with_capacity(total_len),
            buy_ratio_sum: Vec::with_capacity(total_len),
            n_share: Vec::with_capacity(total_len),
            ret_sum: Vec::with_capacity(total_len),
            range_sum: Vec::with_capacity(total_len),
            big_share_sum: Vec::with_capacity(total_len),
            big_dir_sum: Vec::with_capacity(total_len),
            cxl_share_sum: Vec::with_capacity(total_len),
            cxl_dir_sum: Vec::with_capacity(total_len),
            log_age_sum: Vec::with_capacity(total_len),
            sw_sum: Vec::with_capacity(total_len),
            imb_sum: Vec::with_capacity(total_len),
            net_add_ratio_sum: Vec::with_capacity(total_len),
            spread_sum: Vec::with_capacity(total_len),
            top_vol_share_sum: Vec::with_capacity(total_len),
        };
        for c in chunks {
            out.tr_cnt.extend_from_slice(&c.tr_cnt);
            out.mkt_cnt.extend_from_slice(&c.mkt_cnt);
            out.cxl_cnt.extend_from_slice(&c.cxl_cnt);
            out.vol_share.extend_from_slice(&c.vol_share);
            out.mag_share.extend_from_slice(&c.mag_share);
            out.buy_ratio_sum.extend_from_slice(&c.buy_ratio_sum);
            out.n_share.extend_from_slice(&c.n_share);
            out.ret_sum.extend_from_slice(&c.ret_sum);
            out.range_sum.extend_from_slice(&c.range_sum);
            out.big_share_sum.extend_from_slice(&c.big_share_sum);
            out.big_dir_sum.extend_from_slice(&c.big_dir_sum);
            out.cxl_share_sum.extend_from_slice(&c.cxl_share_sum);
            out.cxl_dir_sum.extend_from_slice(&c.cxl_dir_sum);
            out.log_age_sum.extend_from_slice(&c.log_age_sum);
            out.sw_sum.extend_from_slice(&c.sw_sum);
            out.imb_sum.extend_from_slice(&c.imb_sum);
            out.net_add_ratio_sum.extend_from_slice(&c.net_add_ratio_sum);
            out.spread_sum.extend_from_slice(&c.spread_sum);
            out.top_vol_share_sum.extend_from_slice(&c.top_vol_share_sum);
        }
        out
    }

    /// 一步融合 Leave-One-Out：直接从 parent 剔除自身 b 并还原为锚点 Bars（免中间 copy 与 acc_tmp，逐位相等）
    pub fn loo_to_bars(&self, b: &Bars, norms: BarNorms, has_cxl: bool, out: &mut Bars) {
        let l = self.len;
        out.len = l;
        for v in [
            &mut out.vol,
            &mut out.mag,
            &mut out.buy,
            &mut out.sell,
            &mut out.n,
            &mut out.big_buy,
            &mut out.big_sell,
            &mut out.cancel,
            &mut out.cancel_bid,
            &mut out.cancel_ask,
        ] {
            v.clear();
            v.resize(l, 0.0);
        }
        for v in [
            &mut out.ret,
            &mut out.range,
            &mut out.log_age,
            &mut out.switch_rate,
            &mut out.imb,
            &mut out.net_add,
            &mut out.spread,
            &mut out.top_vol,
        ] {
            v.clear();
            v.resize(l, f64::NAN);
        }
        if self.stock_cnt.saturating_sub(1) == 0 {
            return;
        }
        let tot_v = norms.tot_v;
        let tot_m = norms.tot_m;
        let tot_n = norms.tot_n;
        let mean_top = norms.mean_top;

        for i in 0..l {
            let has_tr = b.n[i] > 0.0;
            let tc_u = if has_tr {
                self.tr_cnt[i].saturating_sub(1)
            } else {
                self.tr_cnt[i]
            };
            if tc_u > 0 {
                let tc = tc_u as f64;
                let (mut vs, mut ms, mut brs, mut ns, mut rs, mut rgs, mut bss, mut bds, mut las, mut sws) = (
                    self.vol_share[i],
                    self.mag_share[i],
                    self.buy_ratio_sum[i],
                    self.n_share[i],
                    self.ret_sum[i],
                    self.range_sum[i],
                    self.big_share_sum[i],
                    self.big_dir_sum[i],
                    self.log_age_sum[i],
                    self.sw_sum[i],
                );
                if has_tr {
                    vs += -(b.vol[i] / tot_v);
                    ms += -(b.mag[i] / tot_m);
                    let bs = b.buy[i] + b.sell[i];
                    if bs > 0.0 {
                        brs += -((b.buy[i] - b.sell[i]) / bs);
                    }
                    ns += -(b.n[i] / tot_n);
                    if b.ret[i].is_finite() {
                        rs += -b.ret[i];
                    }
                    if b.range[i].is_finite() {
                        rgs += -b.range[i];
                    }
                    if b.vol[i] > 0.0 {
                        let btot = b.big_buy[i] + b.big_sell[i];
                        bss += -(btot / b.vol[i]);
                        if btot > 0.0 {
                            bds += -((b.big_buy[i] - b.big_sell[i]) / btot);
                        }
                    }
                    if b.log_age[i].is_finite() {
                        las += -b.log_age[i];
                    }
                    if b.switch_rate[i].is_finite() {
                        sws += -b.switch_rate[i];
                    }
                }
                let v = (vs / tc).max(1e-9);
                let n = (ns / tc).max(1e-9);
                out.vol[i] = v;
                out.mag[i] = (ms / tc).max(1e-9);
                out.n[i] = n;
                let br = (brs / tc).clamp(-1.0, 1.0);
                out.buy[i] = 0.5 * (1.0 + br) * v;
                out.sell[i] = 0.5 * (1.0 - br) * v;
                out.ret[i] = rs / tc;
                out.range[i] = (rgs / tc).max(0.0);
                let bsh = (bss / tc).clamp(0.0, 1.0);
                let bdir = (bds / tc).clamp(-1.0, 1.0);
                out.big_buy[i] = 0.5 * (1.0 + bdir) * bsh * v;
                out.big_sell[i] = 0.5 * (1.0 - bdir) * bsh * v;
                out.log_age[i] = las / tc;
                out.switch_rate[i] = (sws / tc).max(0.0);
            }

            let has_c = has_cxl && (b.cancel[i] > 0.0 || has_tr);
            let cc_u = if has_c {
                self.cxl_cnt[i].saturating_sub(1)
            } else {
                self.cxl_cnt[i]
            };
            if cc_u > 0 {
                let cc = cc_u as f64;
                let mut css = self.cxl_share_sum[i];
                let mut cds = self.cxl_dir_sum[i];
                if has_c {
                    let s = b.cancel[i] + b.vol[i];
                    if s > 0.0 {
                        css += -(b.cancel[i] / s);
                    }
                    let cb = b.cancel_bid[i] + b.cancel_ask[i];
                    if cb > 0.0 {
                        cds += -((b.cancel_bid[i] - b.cancel_ask[i]) / cb);
                    }
                }
                let csh = (css / cc).clamp(0.0, 0.999);
                let cdir = (cds / cc).clamp(-1.0, 1.0);
                let base_v = out.vol[i].max(1e-6);
                let ctot = base_v * csh / (1.0 - csh);
                out.cancel[i] = ctot;
                out.cancel_bid[i] = 0.5 * (1.0 + cdir) * ctot;
                out.cancel_ask[i] = 0.5 * (1.0 - cdir) * ctot;
            }

            let has_m = b.imb[i].is_finite();
            let mc_u = if has_m {
                self.mkt_cnt[i].saturating_sub(1)
            } else {
                self.mkt_cnt[i]
            };
            if mc_u > 0 {
                let mc = mc_u as f64;
                let (mut imbs, mut nas, mut sprs, mut tops) = (
                    self.imb_sum[i],
                    self.net_add_ratio_sum[i],
                    self.spread_sum[i],
                    self.top_vol_share_sum[i],
                );
                if has_m {
                    imbs += -b.imb[i];
                    if b.net_add[i].is_finite() {
                        nas += -(b.net_add[i] / mean_top);
                    }
                    if b.spread[i].is_finite() {
                        sprs += -b.spread[i];
                    }
                    if b.top_vol[i].is_finite() {
                        tops += -(b.top_vol[i] / mean_top);
                    }
                }
                out.imb[i] = imbs / mc;
                out.net_add[i] = nas / mc;
                out.spread[i] = (sprs / mc).max(0.0);
                out.top_vol[i] = (tops / mc).max(0.0);
            }
        }
    }

    /// 还原为锚点代表 Bars（复用已有 Vec 容量，热路径零堆重分配）
    pub fn to_bars(&self, out: &mut Bars) {
        let l = self.len;
        out.len = l;
        for v in [
            &mut out.vol,
            &mut out.mag,
            &mut out.buy,
            &mut out.sell,
            &mut out.n,
            &mut out.big_buy,
            &mut out.big_sell,
            &mut out.cancel,
            &mut out.cancel_bid,
            &mut out.cancel_ask,
        ] {
            v.clear();
            v.resize(l, 0.0);
        }
        for v in [
            &mut out.ret,
            &mut out.range,
            &mut out.log_age,
            &mut out.switch_rate,
            &mut out.imb,
            &mut out.net_add,
            &mut out.spread,
            &mut out.top_vol,
        ] {
            v.clear();
            v.resize(l, f64::NAN);
        }
        if self.stock_cnt == 0 {
            return;
        }
        for i in 0..l {
            let tc = self.tr_cnt[i] as f64;
            if tc > 0.0 {
                let v = (self.vol_share[i] / tc).max(1e-9);
                let n = (self.n_share[i] / tc).max(1e-9);
                out.vol[i] = v;
                out.mag[i] = (self.mag_share[i] / tc).max(1e-9);
                out.n[i] = n;
                let br = (self.buy_ratio_sum[i] / tc).clamp(-1.0, 1.0);
                out.buy[i] = 0.5 * (1.0 + br) * v;
                out.sell[i] = 0.5 * (1.0 - br) * v;
                out.ret[i] = self.ret_sum[i] / tc;
                out.range[i] = (self.range_sum[i] / tc).max(0.0);
                let bsh = (self.big_share_sum[i] / tc).clamp(0.0, 1.0);
                let bdir = (self.big_dir_sum[i] / tc).clamp(-1.0, 1.0);
                out.big_buy[i] = 0.5 * (1.0 + bdir) * bsh * v;
                out.big_sell[i] = 0.5 * (1.0 - bdir) * bsh * v;
                out.log_age[i] = self.log_age_sum[i] / tc;
                out.switch_rate[i] = (self.sw_sum[i] / tc).max(0.0);
            }
            let cc = self.cxl_cnt[i] as f64;
            if cc > 0.0 {
                let csh = (self.cxl_share_sum[i] / cc).clamp(0.0, 0.999);
                let cdir = (self.cxl_dir_sum[i] / cc).clamp(-1.0, 1.0);
                let base_v = out.vol[i].max(1e-6);
                let ctot = base_v * csh / (1.0 - csh);
                out.cancel[i] = ctot;
                out.cancel_bid[i] = 0.5 * (1.0 + cdir) * ctot;
                out.cancel_ask[i] = 0.5 * (1.0 - cdir) * ctot;
            }
            let mc = self.mkt_cnt[i] as f64;
            if mc > 0.0 {
                out.imb[i] = self.imb_sum[i] / mc;
                out.net_add[i] = self.net_add_ratio_sum[i] / mc;
                out.spread[i] = (self.spread_sum[i] / mc).max(0.0);
                out.top_vol[i] = (self.top_vol_share_sum[i] / mc).max(0.0);
            }
        }
    }
}
