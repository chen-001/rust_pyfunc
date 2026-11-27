//! 基因动态规划 · 方向 8（演化树）：多时段、多时钟、多行为字母表编码层。
//! 覆盖 8 套微观行为字母表（含撤单 cxl、盘口 book、订单编号 oid、成交量钟 vc_volsig 等），
//! 同时提取每只股票在对应时段内的连续对照序列（用于计算传统相关距离树）与零前视横截面状态。

use super::reader::{MarketRecord, TradeRecord};

pub const SEC_US: i64 = 1_000_000;
pub const OPEN_US: i64 = (9 * 3600 + 30 * 60) * SEC_US;
pub const DAY_LEN_SEC: i64 = 14_220; // 09:30-11:30 (7200s) + 13:00-14:57 (7020s)

pub const N_ALPHAS: usize = 8;
pub const ALPHA_PRICE: usize = 0;
pub const ALPHA_VOLSIG: usize = 1;
pub const ALPHA_SIZE: usize = 2;
pub const ALPHA_BIG: usize = 3;
pub const ALPHA_CXL: usize = 4;
pub const ALPHA_OID: usize = 5;
pub const ALPHA_BOOK: usize = 6;
pub const ALPHA_VC_VOLSIG: usize = 7;

/// 唯一含撤单数据的字母表是 ALPHA_CXL（索引 4），名字含 "cxl"，其余均不含 "cxl"。
pub const ALPHA_NAMES: [&str; N_ALPHAS] = [
    "price",
    "volsig",
    "size",
    "big",
    "cxl",
    "oid",
    "book",
    "vc_volsig",
];

/// 窗口切片规格
#[derive(Clone, Copy, Debug)]
pub struct SliceSpec {
    pub tag: &'static str,
    pub start_sec: i64,
    pub end_sec: i64,
    pub step_sec: i64,
    pub vc_len: usize,
    pub min_trades: usize,
    pub min_active_bars: usize,
}

pub const SLICE_ALL: usize = 0;
pub const SLICE_PM: usize = 1;
pub const SLICE_TAIL: usize = 2;
pub const SLICE_AM: usize = 3;
pub const SLICE_ALL60: usize = 4;
pub const N_TODAY_SLICES: usize = 5;

pub const TODAY_SLICES: [SliceSpec; N_TODAY_SLICES] = [
    SliceSpec {
        tag: "all",
        start_sec: 0,
        end_sec: DAY_LEN_SEC,
        step_sec: 30,
        vc_len: 240,
        min_trades: 100,
        min_active_bars: 20,
    },
    SliceSpec {
        tag: "pm",
        start_sec: 7_200,
        end_sec: DAY_LEN_SEC,
        step_sec: 30,
        vc_len: 120,
        min_trades: 50,
        min_active_bars: 12,
    },
    SliceSpec {
        tag: "tail",
        start_sec: 12_420,
        end_sec: DAY_LEN_SEC,
        step_sec: 10,
        vc_len: 90,
        min_trades: 20,
        min_active_bars: 10,
    },
    SliceSpec {
        tag: "am",
        start_sec: 0,
        end_sec: 7_200,
        step_sec: 30,
        vc_len: 120,
        min_trades: 50,
        min_active_bars: 12,
    },
    SliceSpec {
        tag: "all60",
        start_sec: 0,
        end_sec: DAY_LEN_SEC,
        step_sec: 60,
        vc_len: 240,
        min_trades: 100,
        min_active_bars: 15,
    },
];

pub const N_PREV_SLICES: usize = 3; // prev_all, prev_pm, prev_tail -> 对应 TODAY_SLICES[0..3]

/// 撤单可用日规则：沪市 20211105 起，深市 20160104 起，北交所无撤单标志 32。
#[inline]
pub fn cxl_available_single(code: &str, date: i64) -> bool {
    let first = code.as_bytes().first().copied().unwrap_or(0);
    let start = match first {
        b'6' => 20211105,
        b'0' | b'3' => 20160104,
        _ => i64::MAX,
    };
    date >= start
}

/// 单只股票在单个（窗口, 字母表）下的编码产物
#[derive(Clone, Default)]
pub struct EncodedSeq {
    pub valid: bool,
    pub seq: Vec<u8>,         // 0 = 静默, 1..=9 = 3x3 组合字母
    pub self_max: f32,        // 自比对最高分 S_max(A)
    pub cont: Vec<f32>,       // 固定时刻连续对照序列（无缺失已填 0 或前值，供算皮尔逊相关距离）
    pub kmer_prof: [f32; 18], // 9 维单字母频率 + 9 维相邻主属性 2-mer 转移频率（用于全市场锚点联合预筛）
}

/// 单只股票在单个窗口下的微观状态（零未来信息，由该窗口自身逐笔现算）
#[derive(Clone, Copy, Default)]
pub struct WinStockState {
    pub valid_trade: bool,
    pub ret: f64,     // 窗口内首末成交价涨跌幅
    pub flow: f64,    // 窗口内主买净流入率 (buy_amt - sell_amt) / total_amt
    pub log_amt: f64, // 窗口内对数成交额 ln(total_amt + 1)
}

/// 单只股票在某个交易日的全切片特征包
#[derive(Clone, Default)]
pub struct StockDayPack {
    pub states: Vec<WinStockState>,          // len = n_slices
    pub alphas: Vec<[EncodedSeq; N_ALPHAS]>, // len = n_slices
}

#[inline]
fn active_passive(t: &TradeRecord) -> (i64, i64) {
    match t.flag {
        66 => (t.bid_order, t.ask_order),
        83 => (t.ask_order, t.bid_order),
        _ => (0, 0),
    }
}

#[derive(Clone, Copy)]
pub struct CancelRec {
    pub time_us: i64,
    pub volume: f64,
    pub side: i8, // 1 = bid, -1 = ask, 0 = unknown
}

/// 原地紧缩分离有效成交与紧凑撤单记录（零 `tr` 堆重分配，且 `keep_cancels=false` 时直接跳过撤单）
pub fn split_trades_cancels(
    mut all: Vec<TradeRecord>,
    keep_cancels: bool,
) -> (Vec<TradeRecord>, Vec<CancelRec>) {
    if !all.windows(2).all(|w| w[0].time_us <= w[1].time_us) {
        all.sort_by_key(|t| t.time_us);
    }
    let mut ca = if keep_cancels {
        Vec::with_capacity(all.len() / 8)
    } else {
        Vec::new()
    };
    let mut w = 0usize;
    for i in 0..all.len() {
        let t = all[i];
        if t.flag == 32 {
            if keep_cancels {
                let side = if t.bid_order > 0 {
                    1
                } else if t.ask_order > 0 {
                    -1
                } else {
                    0
                };
                ca.push(CancelRec {
                    time_us: t.time_us,
                    volume: t.volume,
                    side,
                });
            }
        } else if t.turnover > 0.0 && (t.flag == 66 || t.flag == 83 || t.volume > 0.0) {
            if w != i {
                all[w] = t;
            }
            w += 1;
        }
    }
    all.truncate(w);
    (all, ca)
}

#[inline]
fn slice_by_time<T>(v: &[T], lo: i64, hi: i64, tm: impl Fn(&T) -> i64) -> &[T] {
    let a = v.partition_point(|x| tm(x) < lo);
    let b = v.partition_point(|x| tm(x) <= hi);
    &v[a..b.max(a)]
}

fn big_order_flags(ts: &[TradeRecord]) -> Vec<bool> {
    let n = ts.len();
    if n == 0 {
        return Vec::new();
    }
    // 1. 单趟相邻游程合并：同一主动单横扫多档连续成交直接合并为 1 条 run，条目数骤降 2~4x
    #[derive(Clone, Copy)]
    struct BigRun {
        id: i64,
        vol: f64,
        start: u32,
        end: u32,
    }
    let mut runs: Vec<BigRun> = Vec::with_capacity(n / 2 + 1);
    for (idx, t) in ts.iter().enumerate() {
        let (a, _) = active_passive(t);
        if a > 0 {
            let idx32 = idx as u32;
            if let Some(last) = runs.last_mut() {
                if last.id == a && last.end == idx32 {
                    last.vol += t.volume;
                    last.end = idx32 + 1;
                    continue;
                }
            }
            runs.push(BigRun {
                id: a,
                vol: t.volume,
                start: idx32,
                end: idx32 + 1,
            });
        }
    }
    let mut flags = vec![false; n];
    if runs.is_empty() {
        return flags;
    }

    // 2. O(R) 开放寻址线性探测表聚合唯一主动单总量，彻底消除 O(R log R) 排序与二分查找
    // （id > 0 恒成立，以 0 作为空槽哨兵；仅统计多重集分位阈值，与哈希表槽位顺序无关，100% 逐位一致）
    let cap = (runs.len() * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut keys = vec![0i64; cap];
    let mut vals = vec![0.0f64; cap];
    let mut run_slot = vec![0u32; runs.len()];
    let mut n_unique = 0usize;

    #[inline]
    fn hash_id(id: i64) -> usize {
        ((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    for (ri, r) in runs.iter().enumerate() {
        let id = r.id;
        let mut slot = hash_id(id) & mask;
        loop {
            let k = keys[slot];
            if k == 0 {
                keys[slot] = id;
                vals[slot] = r.vol;
                n_unique += 1;
                run_slot[ri] = slot as u32;
                break;
            }
            if k == id {
                vals[slot] += r.vol;
                run_slot[ri] = slot as u32;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }

    let mut tot = Vec::with_capacity(n_unique);
    for slot in 0..cap {
        if keys[slot] != 0 {
            tot.push(vals[slot]);
        }
    }
    let q_idx = (tot.len() * 9 / 10).min(tot.len() - 1);
    let (_, thr_ref, _) = tot.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
    let thr = *thr_ref;

    for (ri, r) in runs.iter().enumerate() {
        if vals[run_slot[ri] as usize] >= thr {
            flags[r.start as usize..r.end as usize].fill(true);
        }
    }
    flags
}

#[derive(Default)]
struct GridBars {
    vol: Vec<f64>,
    buy: Vec<f64>,
    sell: Vec<f64>,
    n: Vec<f64>,
    gap_cv: Vec<f64>,
    switch_rate: Vec<f64>,
    log_age: Vec<f64>,
    ret: Vec<f64>,
    range: Vec<f64>,
    big_vol: Vec<f64>,
    cancel_vol: Vec<f64>,
    cancel_bid: Vec<f64>,
    cancel_ask: Vec<f64>,
    book_imb: Vec<f64>,
    book_net_add: Vec<f64>,
}

impl GridBars {
    fn new(l: usize) -> Self {
        let z = vec![0.0; l];
        let nan = vec![f64::NAN; l];
        Self {
            vol: z.clone(),
            buy: z.clone(),
            sell: z.clone(),
            n: z.clone(),
            gap_cv: nan.clone(),
            switch_rate: nan.clone(),
            log_age: nan.clone(),
            ret: nan.clone(),
            range: nan.clone(),
            big_vol: z.clone(),
            cancel_vol: z.clone(),
            cancel_bid: z.clone(),
            cancel_ask: z,
            book_imb: nan.clone(),
            book_net_add: nan,
        }
    }
}

fn accumulate_trades(
    b: &mut GridBars,
    ts: &[TradeRecord],
    big: &[bool],
    bin_of: impl Fn(usize, &TradeRecord) -> usize,
) {
    let mut cur = usize::MAX;
    let mut first = true;
    let (mut gs, mut gs2, mut gn, mut first_t, mut last_t) = (0.0f64, 0.0f64, 0.0f64, 0i64, 0i64);
    let (mut sw, mut prev_active, mut age_sum, mut age_w) = (0.0f64, i64::MIN, 0.0f64, 0.0f64);
    let (mut px_open, mut px_last, mut hi, mut lo, mut prev_px) =
        (0.0f64, 0.0f64, f64::MIN, f64::MAX, f64::NAN);

    let flush = |b: &mut GridBars,
                 c: usize,
                 gs: f64,
                 gs2: f64,
                 gn: f64,
                 sw: f64,
                 age_sum: f64,
                 age_w: f64,
                 px_open: f64,
                 px_last: f64,
                 hi: f64,
                 lo: f64,
                 prev_px: f64,
                 first_t: i64,
                 last_t: i64| {
        if gn >= 2.0 && gs > 0.0 {
            let m = gs / gn;
            b.gap_cv[c] = ((gs2 / gn - m * m).max(0.0)).sqrt() / m;
        } else if b.n[c] > 0.0 {
            b.gap_cv[c] = 0.0;
        }
        if b.n[c] > 0.0 {
            b.switch_rate[c] = sw / b.n[c];
        }
        if age_w > 0.0 {
            b.log_age[c] = age_sum / age_w;
        }
        let base = if prev_px.is_finite() && prev_px > 0.0 {
            prev_px
        } else {
            px_open
        };
        if base > 0.0 {
            b.ret[c] = px_last / base - 1.0;
        }
        if lo > 0.0 && hi >= lo {
            b.range[c] = hi / lo - 1.0;
        }
        let _ = (first_t, last_t);
    };

    for (idx, t) in ts.iter().enumerate() {
        let c = bin_of(idx, t);
        if c != cur {
            if cur != usize::MAX {
                flush(
                    b, cur, gs, gs2, gn, sw, age_sum, age_w, px_open, px_last, hi, lo, prev_px,
                    first_t, last_t,
                );
                prev_px = px_last;
            }
            cur = c;
            first = true;
            gs = 0.0;
            gs2 = 0.0;
            gn = 0.0;
            sw = 0.0;
            prev_active = i64::MIN;
            age_sum = 0.0;
            age_w = 0.0;
            hi = f64::MIN;
            lo = f64::MAX;
        }
        b.vol[c] += t.volume;
        b.n[c] += 1.0;
        if first {
            first = false;
            px_open = t.price;
            first_t = t.time_us;
        } else if t.time_us > last_t {
            let g = (t.time_us - last_t) as f64 / 1e6;
            gs += g;
            gs2 += g * g;
            gn += 1.0;
        }
        last_t = t.time_us;
        px_last = t.price;
        if t.price > hi {
            hi = t.price;
        }
        if t.price > 0.0 && t.price < lo {
            lo = t.price;
        }
        match t.flag {
            66 => b.buy[c] += t.volume,
            83 => b.sell[c] += t.volume,
            _ => {}
        }
        if big[idx] {
            b.big_vol[c] += t.volume;
        }
        let (act, pas) = active_passive(t);
        if act > 0 {
            if act != prev_active {
                sw += 1.0;
                prev_active = act;
            }
            if pas > 0 {
                age_sum += t.volume * (((act - pas).max(1)) as f64).ln();
                age_w += t.volume;
            }
        }
    }
    if cur != usize::MAX {
        flush(
            b, cur, gs, gs2, gn, sw, age_sum, age_w, px_open, px_last, hi, lo, prev_px, first_t,
            last_t,
        );
    }
}

fn build_time_bars(
    ts: &[TradeRecord],
    big: &[bool],
    cancels: &[CancelRec],
    mkt: &[MarketRecord],
    lo_us: i64,
    step_us: i64,
    l: usize,
) -> GridBars {
    let mut b = GridBars::new(l);
    let bin = |t_us: i64| -> usize { (((t_us - lo_us) / step_us).max(0) as usize).min(l - 1) };
    accumulate_trades(&mut b, ts, big, |_, t| bin(t.time_us));
    for cxl in cancels {
        let c = bin(cxl.time_us);
        b.cancel_vol[c] += cxl.volume;
        if cxl.side > 0 {
            b.cancel_bid[c] += cxl.volume;
        } else if cxl.side < 0 {
            b.cancel_ask[c] += cxl.volume;
        }
    }
    let mut last_mkt: Option<(f64, f64)> = None;
    let mut prev_tot = f64::NAN;
    let mut p = 0usize;
    for c in 0..l {
        let end_us = lo_us + step_us * (c as i64 + 1);
        let mut last_valid_idx: Option<usize> = None;
        while p < mkt.len() && (mkt[p].time_us < end_us || c == l - 1) {
            let s = &mkt[p];
            if s.total_bid_vol + s.total_ask_vol > 0.0 {
                last_valid_idx = Some(p);
            }
            p += 1;
        }
        if let Some(idx) = last_valid_idx {
            let s = &mkt[idx];
            let tot = s.total_bid_vol + s.total_ask_vol;
            last_mkt = Some(((s.total_bid_vol - s.total_ask_vol) / tot, tot));
        }
        if let Some((imb, tot)) = last_mkt {
            b.book_imb[c] = imb;
            b.book_net_add[c] = if prev_tot.is_finite() {
                (tot - prev_tot + b.vol[c]) / (tot + 1.0)
            } else {
                0.0
            };
            prev_tot = tot;
        }
    }
    b
}

/// 轻量成交量钟聚合：只算 ALPHA_VC_VOLSIG 真正用到的 `n, buy, sell, dur_sec`，
/// 彻底省去 12 个无用数组、中间 bins 分配及数亿次 `ln()` 调用，与原版 100% 逐位一致！
struct VcBarsLite {
    n: Vec<f64>,
    buy: Vec<f64>,
    sell: Vec<f64>,
    dur_sec: Vec<f64>,
}

fn build_volume_clock_bars_lite(ts: &[TradeRecord], l: usize) -> VcBarsLite {
    let mut n = vec![0.0f64; l];
    let mut buy = vec![0.0f64; l];
    let mut sell = vec![0.0f64; l];
    let mut dur_sec = vec![0.0f64; l];
    if ts.is_empty() || l == 0 {
        return VcBarsLite {
            n,
            buy,
            sell,
            dur_sec,
        };
    }
    let total_vol: f64 = ts.iter().map(|t| t.volume).sum();
    if total_vol <= 0.0 {
        return VcBarsLite {
            n,
            buy,
            sell,
            dur_sec,
        };
    }
    let lf = l as f64;
    let mut acc = 0.0f64;
    let mut cur = usize::MAX;
    let mut first_t = 0i64;
    let mut last_t = 0i64;
    for t in ts {
        let mid_frac = (acc + 0.5 * t.volume) / total_vol;
        let c = ((mid_frac * lf) as usize).min(l - 1);
        acc += t.volume;
        if c != cur {
            if cur != usize::MAX {
                dur_sec[cur] = ((last_t - first_t).max(0) as f64) / 1e6;
            }
            cur = c;
            first_t = t.time_us;
        }
        last_t = t.time_us;
        n[c] += 1.0;
        match t.flag {
            66 => buy[c] += t.volume,
            83 => sell[c] += t.volume,
            _ => {}
        }
    }
    if cur != usize::MAX {
        dur_sec[cur] = ((last_t - first_t).max(0) as f64) / 1e6;
    }
    VcBarsLite {
        n,
        buy,
        sell,
        dur_sec,
    }
}

fn tertiles(vals: &[f64], active: impl Fn(usize) -> bool, scratch: &mut Vec<f64>) -> [f64; 2] {
    scratch.clear();
    for (i, &v) in vals.iter().enumerate() {
        if active(i) && v.is_finite() {
            scratch.push(v);
        }
    }
    let n = scratch.len();
    if n == 0 {
        return [0.0, 0.0];
    }
    let q2 = (n * 2 / 3).min(n - 1);
    let q1 = (n / 3).min(n - 1);
    let (_, v2_ref, _) = scratch.select_nth_unstable_by(q2, |a, b| a.total_cmp(b));
    let v2 = *v2_ref;
    if q1 == q2 {
        return [v2, v2];
    }
    let (_, v1_ref, _) = scratch[..q2].select_nth_unstable_by(q1, |a, b| a.total_cmp(b));
    [*v1_ref, v2]
}

#[inline]
fn tier3(v: f64, cut: &[f64; 2]) -> usize {
    if !v.is_finite() {
        1
    } else if v <= cut[0] {
        0
    } else if v <= cut[1] {
        1
    } else {
        2
    }
}

#[inline]
fn sign3(v: f64, th: f64) -> usize {
    if !v.is_finite() {
        1
    } else if v > th {
        2
    } else if v < -th {
        0
    } else {
        1
    }
}

fn finalize_seq(seq: Vec<u8>, cont: Vec<f32>, min_active: usize) -> EncodedSeq {
    let mut active_cnt = 0usize;
    let mut self_max = 0.0f32;
    let mut counts = [0.0f32; 9];
    let mut trans = [0.0f32; 9];
    let mut prev_a: Option<usize> = None;

    for &x in &seq {
        if x == 0 {
            self_max += 1.0;
        } else {
            active_cnt += 1;
            self_max += 4.0;
            let idx = (x - 1) as usize;
            if idx < 9 {
                counts[idx] += 1.0;
                let cur_a = idx / 3;
                if let Some(pa) = prev_a {
                    trans[pa * 3 + cur_a] += 1.0;
                }
                prev_a = Some(cur_a);
            }
        }
    }
    if active_cnt < min_active || self_max <= 0.0 {
        return EncodedSeq::default();
    }
    // 检查连续序列方差是否非退化
    let n = cont.len() as f64;
    let mean = cont.iter().map(|&v| v as f64).sum::<f64>() / n.max(1.0);
    let var = cont
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n.max(1.0);
    if var < 1e-16 {
        return EncodedSeq::default();
    }

    let mut kmer_prof = [0.0f32; 18];
    let inv_act = 1.0 / (active_cnt as f32);
    for k in 0..9 {
        kmer_prof[k] = counts[k] * inv_act;
    }
    let tot_tr: f32 = trans.iter().sum();
    if tot_tr > 0.0 {
        for k in 0..9 {
            kmer_prof[9 + k] = trans[k] / tot_tr;
        }
    }
    EncodedSeq {
        valid: true,
        seq,
        self_max,
        cont,
        kmer_prof,
    }
}

fn slice_bounds_idx<T>(v: &[T], lo: i64, hi: i64, tm: impl Fn(&T) -> i64) -> (usize, usize) {
    let a = v.partition_point(|x| tm(x) < lo);
    let b = v.partition_point(|x| tm(x) <= hi);
    (a, b.max(a))
}

#[allow(clippy::too_many_arguments)]
fn encode_slice_alphas_with_precomputed(
    code: &str,
    date: i64,
    spec: &SliceSpec,
    ts: &[TradeRecord],
    big_slice: &[bool],
    cancels: &[CancelRec],
    mkt: &[MarketRecord],
    precomputed_tb: Option<(&GridBars, usize)>,
    day_us: i64,
    scratch: &mut Vec<f64>,
) -> (WinStockState, [EncodedSeq; N_ALPHAS]) {
    let mut out: [EncodedSeq; N_ALPHAS] = Default::default();
    if ts.len() < spec.min_trades {
        return (WinStockState::default(), out);
    }
    let p_first = ts.first().map(|t| t.price).unwrap_or(0.0);
    let p_last = ts.last().map(|t| t.price).unwrap_or(0.0);
    let mut buy_amt = 0.0f64;
    let mut sell_amt = 0.0f64;
    let mut tot_amt = 0.0f64;
    for t in ts {
        tot_amt += t.turnover;
        if t.flag == 66 {
            buy_amt += t.turnover;
        } else if t.flag == 83 {
            sell_amt += t.turnover;
        }
    }
    if p_first <= 0.0 || tot_amt <= 0.0 {
        return (WinStockState::default(), out);
    }
    let state = WinStockState {
        valid_trade: true,
        ret: p_last / p_first - 1.0,
        flow: (buy_amt - sell_amt) / tot_amt,
        log_amt: (tot_amt + 1.0).ln(),
    };

    let l = ((spec.end_sec - spec.start_sec) / spec.step_sec) as usize;
    let lo_us = day_us + OPEN_US + spec.start_sec * SEC_US;
    let step_us = spec.step_sec * SEC_US;
    let owned_tb: Option<GridBars>;
    let (tb, off) = match precomputed_tb {
        Some((pre, off)) => (pre, off),
        None => {
            owned_tb = Some(build_time_bars(ts, big_slice, cancels, mkt, lo_us, step_us, l));
            (owned_tb.as_ref().unwrap(), 0usize)
        }
    };
    let tb_vol = &tb.vol[off..off + l];
    let tb_buy = &tb.buy[off..off + l];
    let tb_sell = &tb.sell[off..off + l];
    let tb_n = &tb.n[off..off + l];
    let tb_gap_cv = &tb.gap_cv[off..off + l];
    let tb_switch_rate = &tb.switch_rate[off..off + l];
    let tb_log_age = &tb.log_age[off..off + l];
    let tb_ret = &tb.ret[off..off + l];
    let tb_range = &tb.range[off..off + l];
    let tb_big_vol = &tb.big_vol[off..off + l];
    let tb_cancel_vol = &tb.cancel_vol[off..off + l];
    let tb_cancel_bid = &tb.cancel_bid[off..off + l];
    let tb_cancel_ask = &tb.cancel_ask[off..off + l];
    let tb_book_imb = &tb.book_imb[off..off + l];
    let tb_book_net_add = &tb.book_net_add[off..off + l];

    let has_tr = |i: usize| tb_n[i] > 0.0;
    let mk = |a: usize, b: usize| (1 + a * 3 + b) as u8;

    // 0. ALPHA_PRICE: 收益率方向 × 振幅分位
    {
        let c_rng = tertiles(tb_range, has_tr, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if has_tr(i) {
                seq[i] = mk(sign3(tb_ret[i], 0.0), tier3(tb_range[i], &c_rng));
                cont[i] = if tb_ret[i].is_finite() {
                    tb_ret[i] as f32
                } else {
                    0.0
                };
            }
        }
        out[ALPHA_PRICE] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 1. ALPHA_VOLSIG: 主买卖失衡 × 成交量分位
    {
        let c_vol = tertiles(tb_vol, has_tr, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if has_tr(i) {
                let s = tb_buy[i] + tb_sell[i];
                let imb = if s > 0.0 {
                    (tb_buy[i] - tb_sell[i]) / s
                } else {
                    0.0
                };
                seq[i] = mk(sign3(imb, 0.2), tier3(tb_vol[i], &c_vol));
                cont[i] = imb as f32;
            }
        }
        out[ALPHA_VOLSIG] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 2. ALPHA_SIZE: 成交笔数分位 × 笔均成交量分位
    {
        let avg_sz: Vec<f64> = (0..l)
            .map(|i| {
                if tb_n[i] > 0.0 {
                    tb_vol[i] / tb_n[i]
                } else {
                    f64::NAN
                }
            })
            .collect();
        let c_n = tertiles(tb_n, has_tr, scratch);
        let c_sz = tertiles(&avg_sz, has_tr, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if has_tr(i) {
                seq[i] = mk(tier3(tb_n[i], &c_n), tier3(avg_sz[i], &c_sz));
                cont[i] = (avg_sz[i] + 1.0).ln() as f32;
            }
        }
        out[ALPHA_SIZE] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 3. ALPHA_BIG: 大单占比分位 × 成交间隔离散度分位
    {
        let big_sh: Vec<f64> = (0..l)
            .map(|i| {
                if tb_vol[i] > 0.0 {
                    tb_big_vol[i] / tb_vol[i]
                } else {
                    f64::NAN
                }
            })
            .collect();
        let c_big = tertiles(&big_sh, has_tr, scratch);
        let c_gap = tertiles(tb_gap_cv, has_tr, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if has_tr(i) {
                seq[i] = mk(tier3(big_sh[i], &c_big), tier3(tb_gap_cv[i], &c_gap));
                cont[i] = big_sh[i] as f32;
            }
        }
        out[ALPHA_BIG] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 4. ALPHA_CXL: 撤单占比 × 撤买撤卖方向（仅当撤单可用时计算，否则留空 valid=false）
    if cxl_available_single(code, date) && !cancels.is_empty() {
        let has_ev = |i: usize| tb_n[i] > 0.0 || tb_cancel_vol[i] > 0.0;
        let cxl_sh: Vec<f64> = (0..l)
            .map(|i| {
                let s = tb_vol[i] + tb_cancel_vol[i];
                if s > 0.0 {
                    tb_cancel_vol[i] / s
                } else {
                    f64::NAN
                }
            })
            .collect();
        let c_cxl = tertiles(&cxl_sh, has_ev, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if has_ev(i) {
                let cs = tb_cancel_bid[i] + tb_cancel_ask[i];
                let d = if cs > 0.0 {
                    (tb_cancel_bid[i] - tb_cancel_ask[i]) / cs
                } else {
                    0.0
                };
                seq[i] = mk(tier3(cxl_sh[i], &c_cxl), sign3(d, 0.2));
                cont[i] = cxl_sh[i] as f32;
            }
        }
        out[ALPHA_CXL] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 5. ALPHA_OID: 主被动委托号跨度分位 × 主动单切换率分位
    {
        let c_age = tertiles(tb_log_age, has_tr, scratch);
        let c_sw = tertiles(tb_switch_rate, has_tr, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if has_tr(i) {
                seq[i] = mk(
                    tier3(tb_log_age[i], &c_age),
                    tier3(tb_switch_rate[i], &c_sw),
                );
                cont[i] = if tb_log_age[i].is_finite() {
                    tb_log_age[i] as f32
                } else {
                    0.0
                };
            }
        }
        out[ALPHA_OID] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 6. ALPHA_BOOK: 十档盘口挂单失衡 × 挂单净新增强度
    {
        let ok_bk = |i: usize| tb_book_imb[i].is_finite();
        let c_imb = tertiles(tb_book_imb, ok_bk, scratch);
        let c_add = tertiles(tb_book_net_add, ok_bk, scratch);
        let mut seq = vec![0u8; l];
        let mut cont = vec![0.0f32; l];
        for i in 0..l {
            if ok_bk(i) {
                seq[i] = mk(
                    tier3(tb_book_imb[i], &c_imb),
                    tier3(tb_book_net_add[i], &c_add),
                );
                cont[i] = tb_book_imb[i] as f32;
            }
        }
        out[ALPHA_BOOK] = finalize_seq(seq, cont, spec.min_active_bars);
    }

    // 7. ALPHA_VC_VOLSIG: 成交量钟（仅对非 all60 计算，all60 只用前 7 个时间钟字母表）
    if spec.tag != "all60" {
        let vl = spec.vc_len;
        let vb = build_volume_clock_bars_lite(ts, vl);
        let has_v = |i: usize| vb.n[i] > 0.0;
        let c_dur = tertiles(&vb.dur_sec, has_v, scratch);
        let mut seq = vec![0u8; vl];
        let mut cont = vec![0.0f32; vl];
        for i in 0..vl {
            if has_v(i) {
                let s = vb.buy[i] + vb.sell[i];
                let imb = if s > 0.0 {
                    (vb.buy[i] - vb.sell[i]) / s
                } else {
                    0.0
                };
                seq[i] = mk(sign3(imb, 0.2), tier3(vb.dur_sec[i], &c_dur));
                cont[i] = imb as f32;
            }
        }
        out[ALPHA_VC_VOLSIG] = finalize_seq(seq, cont, spec.min_active_bars.min(vl / 2));
    }

    (state, out)
}

pub fn encode_stock_day(
    code: &str,
    date: i64,
    specs: &[SliceSpec],
    trades: &[TradeRecord],
    cancels: &[CancelRec],
    mkt: &[MarketRecord],
) -> StockDayPack {
    let mut pack = StockDayPack {
        states: vec![WinStockState::default(); specs.len()],
        alphas: vec![Default::default(); specs.len()],
    };
    let Some(first_tr) = trades.first() else {
        return pack;
    };
    let day_us = first_tr.time_us - first_tr.time_us.rem_euclid(86_400 * SEC_US);
    let mut scratch = Vec::with_capacity(512);

    // 全天只跑 1 次大单识别与 1 次 30s 时间格聚合，am (0..240) 与 pm (240..474) 直接零拷贝视图复用！
    let full_lo = day_us + OPEN_US;
    let full_hi = day_us + OPEN_US + DAY_LEN_SEC * SEC_US;
    let (f_ta, f_tb) = slice_bounds_idx(trades, full_lo, full_hi, |t| t.time_us);
    if f_tb <= f_ta {
        return pack;
    }
    let full_trades = &trades[f_ta..f_tb];
    let full_big = big_order_flags(full_trades);
    let ca_full = slice_by_time(cancels, full_lo, full_hi, |t| t.time_us);
    let mk_full = slice_by_time(mkt, full_lo, full_hi, |m| m.time_us);
    let tb_30s_full = build_time_bars(full_trades, &full_big, ca_full, mk_full, full_lo, 30 * SEC_US, 474);

    for (si, spec) in specs.iter().enumerate() {
        let lo_us = day_us + OPEN_US + spec.start_sec * SEC_US;
        let hi_us = day_us + OPEN_US + spec.end_sec * SEC_US;
        let (sa, sb) = slice_bounds_idx(full_trades, lo_us, hi_us, |t| t.time_us);
        let tr_sub = &full_trades[sa..sb];
        let big_sub = &full_big[sa..sb];
        let ca_sub = slice_by_time(ca_full, lo_us, hi_us, |t| t.time_us);
        let mk_sub = slice_by_time(mk_full, lo_us, hi_us, |m| m.time_us);

        let pre_tb = match spec.tag {
            "all" => Some((&tb_30s_full, 0usize)),
            "am" => Some((&tb_30s_full, 0usize)),
            "pm" => Some((&tb_30s_full, 240usize)),
            _ => None,
        };
        let (st, al) = encode_slice_alphas_with_precomputed(
            code, date, spec, tr_sub, big_sub, ca_sub, mk_sub, pre_tb, day_us, &mut scratch,
        );
        pack.states[si] = st;
        pack.alphas[si] = al;
    }
    pack
}
