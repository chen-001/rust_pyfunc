//! 行为序列字母化层（基因水平转移方向专用）。
//! 覆盖 3 个时段（全天 all / 下午 pm / 尾盘 tail）× 32 条行为序列流：
//!   - 时间钟 3 档粒度 × 8 套行为字母表 = 24 条流
//!   - 成交量钟 2 档粒度 × 4 套核心逐笔字母表 = 8 条流
//! 字母 0 表示静默格；字母 1..=9 表示 3×3 双属性编码。
//! 依赖撤单的字母表唯一命名为 `cxl`，确保所有派生列名均含 `cxl`。

#![allow(dead_code)]
use super::reader::{MarketRecord, TradeRecord};

pub const ALPHA_CAP: usize = 10; // 0: 静默, 1..=9: 3x3 属性组合
pub const SEC: i64 = 1_000_000;
pub const OPEN_US: i64 = (9 * 3600 + 30 * 60) * SEC;
pub const DAY_LEN: i64 = 14_220; // 09:30-11:30 (7200s) + 13:00-14:57 (7020s, 已前移90m)

pub const WINDOWS: [(&str, i64); 3] = [
    ("all", 0),
    ("pm", 7_200),
    ("tail", DAY_LEN - 1_800), // 14:27 - 14:57
];

pub const TIME_GRAINS: [[i64; 3]; 3] = [
    [30, 60, 120], // all: 474, 237, 118 格
    [15, 30, 60],  // pm:  468, 234, 117 格
    [5, 10, 20],   // tail: 360, 180, 90 格
];

pub const AL_VOLSIG: usize = 0;
pub const AL_SIZEL: usize = 1;
pub const AL_BIGIMP: usize = 2;
pub const AL_RHYTHM: usize = 3;
pub const AL_OIDJUMP: usize = 4;
pub const AL_CXL: usize = 5;
pub const AL_BOOKMUT: usize = 6;
pub const AL_BOOKSHP: usize = 7;

pub const ALPHA_NAMES: [&str; 8] = [
    "volsig", "sizel", "bigimp", "rhythm", "oidjump", "cxl", "bookmut", "bookshp",
];
pub const VOL_ALPHAS: [usize; 4] = [AL_VOLSIG, AL_SIZEL, AL_RHYTHM, AL_OIDJUMP];

pub const N_TIME_STREAMS: usize = 3 * 8; // 24
pub const N_VOL_STREAMS: usize = 2 * 4;  // 8
pub const N_STREAMS: usize = N_TIME_STREAMS + N_VOL_STREAMS; // 32

#[derive(Clone, Copy)]
pub struct StreamSpec {
    pub is_vol_clock: bool,
    pub grain_idx: usize, // 时间钟 0..3; 成交量钟 0..2 (对应时间钟 gi=1,2 的格数)
    pub alpha: usize,
}

pub fn stream_specs() -> [StreamSpec; N_STREAMS] {
    let mut out = [StreamSpec { is_vol_clock: false, grain_idx: 0, alpha: 0 }; N_STREAMS];
    let mut k = 0;
    for gi in 0..3 {
        for al in 0..8 {
            out[k] = StreamSpec { is_vol_clock: false, grain_idx: gi, alpha: al };
            k += 1;
        }
    }
    for vi in 0..2 {
        for &al in VOL_ALPHAS.iter() {
            out[k] = StreamSpec { is_vol_clock: true, grain_idx: vi, alpha: al };
            k += 1;
        }
    }
    out
}

pub fn stream_tag(s: StreamSpec) -> String {
    if !s.is_vol_clock {
        format!("t{}_{}", s.grain_idx + 1, ALPHA_NAMES[s.alpha])
    } else {
        format!("v{}_{}", s.grain_idx + 1, ALPHA_NAMES[s.alpha])
    }
}

#[inline]
pub fn time_grain_len(wi: usize, gi: usize) -> usize {
    ((DAY_LEN - WINDOWS[wi].1) / TIME_GRAINS[wi][gi]) as usize
}

#[inline]
pub fn stream_len(wi: usize, s: StreamSpec) -> usize {
    if !s.is_vol_clock {
        time_grain_len(wi, s.grain_idx)
    } else {
        time_grain_len(wi, s.grain_idx + 1)
    }
}

/// 撤单数据可用门控：沪市 20211105 起，深市 20160104 起（今天与昨天均须满足）
#[inline]
pub fn cxl_available(code: &str, date: i64, prev: i64) -> bool {
    let first = code.as_bytes().first().copied().unwrap_or(0);
    let start = match first {
        b'6' => 20211105,
        b'0' | b'3' => 20160104,
        _ => i64::MAX,
    };
    date >= start && prev >= start
}

/// 单格统计量（仅在编码期作为线程局部 scratch 复用，零重复分配）
#[derive(Clone, Default)]
pub struct BarSeries {
    pub len: usize,
    pub vol: Vec<f64>,
    pub turn: Vec<f64>,
    pub buy_turn: Vec<f64>,
    pub sell_turn: Vec<f64>,
    pub cnt: Vec<f64>,
    pub n_event: Vec<f64>,
    pub gap_cv: Vec<f64>,
    pub switch_rate: Vec<f64>,
    pub log_age: Vec<f64>,
    pub ret: Vec<f64>,
    pub amp: Vec<f64>,
    pub big_turn: Vec<f64>,
    pub cxl_vol: Vec<f64>,
    pub cxl_bid: Vec<f64>,
    pub cxl_ask: Vec<f64>,
    pub imb: Vec<f64>,
    pub net_add: Vec<f64>,
    pub spread: Vec<f64>,
    pub top_conc: Vec<f64>,
}

impl BarSeries {
    pub fn reset(&mut self, l: usize, need_cxl_mkt: bool) {
        self.len = l;
        self.vol.clear();
        self.vol.resize(l, 0.0);
        self.turn.clear();
        self.turn.resize(l, 0.0);
        self.buy_turn.clear();
        self.buy_turn.resize(l, 0.0);
        self.sell_turn.clear();
        self.sell_turn.resize(l, 0.0);
        self.cnt.clear();
        self.cnt.resize(l, 0.0);
        self.n_event.clear();
        self.n_event.resize(l, 0.0);
        self.gap_cv.clear();
        self.gap_cv.resize(l, f64::NAN);
        self.switch_rate.clear();
        self.switch_rate.resize(l, f64::NAN);
        self.log_age.clear();
        self.log_age.resize(l, f64::NAN);
        self.ret.clear();
        self.ret.resize(l, f64::NAN);
        self.amp.clear();
        self.amp.resize(l, f64::NAN);
        self.big_turn.clear();
        self.big_turn.resize(l, 0.0);
        if need_cxl_mkt {
            self.cxl_vol.clear();
            self.cxl_vol.resize(l, 0.0);
            self.cxl_bid.clear();
            self.cxl_bid.resize(l, 0.0);
            self.cxl_ask.clear();
            self.cxl_ask.resize(l, 0.0);
            self.imb.clear();
            self.imb.resize(l, f64::NAN);
            self.net_add.clear();
            self.net_add.resize(l, f64::NAN);
            self.spread.clear();
            self.spread.resize(l, f64::NAN);
            self.top_conc.clear();
            self.top_conc.resize(l, f64::NAN);
        }
    }
}

/// 编码后持久化保留的最小量价明细（今日时间钟保留 6 字段；今日量钟及昨日全流仅保留 turn 1 字段）
#[derive(Clone, Default)]
pub struct BarKeep {
    pub turn: Vec<f64>,
    pub buy_turn: Vec<f64>,
    pub sell_turn: Vec<f64>,
    pub ret: Vec<f64>,
    pub amp: Vec<f64>,
    pub big_turn: Vec<f64>,
}

impl BarKeep {
    fn from_full(b: &BarSeries) -> Self {
        Self {
            turn: b.turn.clone(),
            buy_turn: b.buy_turn.clone(),
            sell_turn: b.sell_turn.clone(),
            ret: b.ret.clone(),
            amp: b.amp.clone(),
            big_turn: b.big_turn.clone(),
        }
    }
    fn turn_only(b: &BarSeries) -> Self {
        Self {
            turn: b.turn.clone(),
            buy_turn: Vec::new(),
            sell_turn: Vec::new(),
            ret: Vec::new(),
            amp: Vec::new(),
            big_turn: Vec::new(),
        }
    }
    /// 释放仅当日用到的 5 个辅助量价字段（归还堆内存），瘦身为与 `turn_only` 逐位一致的昨日形态。
    pub fn strip_to_turn_only(&mut self) {
        self.buy_turn = Vec::new();
        self.sell_turn = Vec::new();
        self.ret = Vec::new();
        self.amp = Vec::new();
        self.big_turn = Vec::new();
    }
}

/// 线程局部预处理缓冲（单线程跨股票 100% 复用，消除百万次堆分配与 page fault）
#[derive(Default)]
pub struct PrepScratch {
    pub tmp: Vec<f64>,
    pub scratch: Vec<f64>,
    pub ca_buf: Vec<TradeRecord>,
    pub age_terms: Vec<f64>,
    pub act_ids: Vec<i64>,
    pub big_flags: Vec<bool>,
    pub big_ids: Vec<(i64, f64, u32)>,
    pub big_groups: Vec<(u32, u32, f64)>,
    pub vol_bins: Vec<usize>,
    pub time_bars: [BarSeries; 3],
    pub vol_bars: [BarSeries; 2],
}

/// 单条序列流的字母编码与自身组分背景特征
#[derive(Clone, Default)]
pub struct EncodedStream {
    pub seq: Vec<u8>,
    pub active_cnt: usize,
    /// 非静默字母 1..=9 的归一化经验分布（拉普拉斯平滑后，长 9）
    pub bg_prob: [f64; 9],
    /// 相邻非静默格同第一属性保持率、同第二属性保持率
    pub bg_stay_a: f64,
    pub bg_stay_b: f64,
}

/// 一只股票单日单时段的全部预处理结构
#[derive(Clone, Default)]
pub struct WinPrepared {
    pub time_bars: [BarKeep; 3],
    pub vol_bars: [BarKeep; 2],
    pub streams: Vec<EncodedStream>, // 长度 32
    pub total_turn: f64,
    pub total_trades: usize,
    pub act_shock_score: f64, // 时段活跃与冲击强度（用于无前视选拔当日盘中异动供体池）
}

#[derive(Clone, Default)]
pub struct StockDayPrepared {
    pub wins: [WinPrepared; 3],
    pub full_day_turn: f64,
    pub full_day_trades: f64,
}

impl StockDayPrepared {
    /// 原地释放仅当日计算所需的 5 个时间钟辅助字段，瘦身为与 `prepare_stock_day(..., false, ...)`
    /// 100% 逐位一致的昨日复用结构，供进程内 1 日滚动缓存复用。
    pub fn strip_to_yest_only(&mut self) {
        for w in &mut self.wins {
            for tb in &mut w.time_bars {
                tb.strip_to_turn_only();
            }
        }
    }
}

#[inline]
fn active_passive(t: &TradeRecord) -> (i64, i64) {
    match t.flag {
        66 => (t.bid_order, t.ask_order),
        83 => (t.ask_order, t.bid_order),
        _ => (0, 0),
    }
}

/// 原地分离成交与撤单（flag == 32），成交原地压缩在 all 中，撤单推入复用 ca_buf，零额外大 Vec 分配
pub fn split_trades_cancels_inplace(all: &mut Vec<TradeRecord>, ca_buf: &mut Vec<TradeRecord>) {
    if !all.windows(2).all(|w| w[0].time_us <= w[1].time_us) {
        all.sort_by_key(|t| t.time_us);
    }
    ca_buf.clear();
    let mut write_tr = 0usize;
    let n = all.len();
    for read_i in 0..n {
        let t = all[read_i];
        if t.flag == 32 {
            ca_buf.push(t);
        } else if t.turnover > 0.0 && (t.flag == 66 || t.flag == 83 || t.volume > 0.0) {
            all[write_tr] = t;
            write_tr += 1;
        }
    }
    all.truncate(write_tr);
}

fn slice_range_by_time<T>(v: &[T], lo: i64, hi: i64, tm: impl Fn(&T) -> i64) -> (usize, usize) {
    let a = v.partition_point(|x| tm(x) < lo);
    let b = v.partition_point(|x| tm(x) <= hi);
    (a, b.max(a))
}

/// 按主动委托号归并成交额，达到 90% 分位的主动母单标为大单（复用缓冲 + 消除 binary_search_by）
fn compute_big_flags_into(
    ts: &[TradeRecord],
    act_ids: &[i64],
    big_ids: &mut Vec<(i64, f64, u32)>,
    big_groups: &mut Vec<(u32, u32, f64)>,
    scratch: &mut Vec<f64>,
    big_flags: &mut Vec<bool>,
) {
    big_flags.clear();
    big_flags.resize(ts.len(), false);
    big_ids.clear();
    for (idx, (&a, t)) in act_ids.iter().zip(ts.iter()).enumerate() {
        if a > 0 {
            big_ids.push((a, t.turnover, idx as u32));
        }
    }
    if big_ids.is_empty() {
        return;
    }
    big_ids.sort_unstable_by(|x, y| x.0.cmp(&y.0));
    big_groups.clear();
    scratch.clear();
    let mut g_start = 0usize;
    let len = big_ids.len();
    while g_start < len {
        let id = big_ids[g_start].0;
        let mut sum = big_ids[g_start].1;
        let mut g_end = g_start + 1;
        while g_end < len && big_ids[g_end].0 == id {
            sum += big_ids[g_end].1;
            g_end += 1;
        }
        big_groups.push((g_start as u32, g_end as u32, sum));
        scratch.push(sum);
        g_start = g_end;
    }
    let q_idx = (scratch.len() * 9 / 10).min(scratch.len() - 1);
    let (_, thr_ref, _) = scratch.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
    let thr = *thr_ref;
    for &(gs, ge, sum) in big_groups.iter() {
        if sum >= thr {
            for k in (gs as usize)..(ge as usize) {
                let ti = big_ids[k].2 as usize;
                big_flags[ti] = true;
            }
        }
    }
}

fn fill_bars_from_trades(
    b: &mut BarSeries,
    ts: &[TradeRecord],
    act_ids: &[i64],
    age_terms: &[f64],
    big: &[bool],
    bin_of: impl Fn(usize, &TradeRecord) -> usize,
) {
    let mut cur = usize::MAX;
    let mut first = true;
    let (mut gs, mut gs2, mut gn, mut last_t) = (0.0f64, 0.0f64, 0.0f64, 0i64);
    let (mut sw, mut prev_act, mut age_s, mut age_w) = (0.0f64, i64::MIN, 0.0f64, 0.0f64);
    let (mut px_open, mut px_last, mut hi, mut lo, mut prev_close) =
        (0.0f64, 0.0f64, f64::MIN, f64::MAX, f64::NAN);

    let close_bin = |b: &mut BarSeries,
                     c: usize,
                     gs: f64,
                     gs2: f64,
                     gn: f64,
                     sw: f64,
                     age_s: f64,
                     age_w: f64,
                     px_open: f64,
                     px_last: f64,
                     hi: f64,
                     lo: f64,
                     prev_close: f64| {
        if gn >= 2.0 && gs > 0.0 {
            let m = gs / gn;
            b.gap_cv[c] = ((gs2 / gn - m * m).max(0.0)).sqrt() / m;
        }
        if b.cnt[c] > 0.0 {
            b.switch_rate[c] = sw / b.cnt[c];
        }
        if age_w > 0.0 {
            b.log_age[c] = age_s / age_w;
        }
        let base = if prev_close.is_finite() && prev_close > 0.0 { prev_close } else { px_open };
        if base > 0.0 {
            b.ret[c] = px_last / base - 1.0;
        }
        if lo > 0.0 && hi >= lo {
            b.amp[c] = hi / lo - 1.0;
        }
    };

    for (idx, t) in ts.iter().enumerate() {
        let c = bin_of(idx, t);
        if c != cur {
            if cur != usize::MAX {
                close_bin(b, cur, gs, gs2, gn, sw, age_s, age_w, px_open, px_last, hi, lo, prev_close);
                prev_close = px_last;
            }
            cur = c;
            first = true;
            gs = 0.0;
            gs2 = 0.0;
            gn = 0.0;
            sw = 0.0;
            prev_act = i64::MIN;
            age_s = 0.0;
            age_w = 0.0;
            hi = f64::MIN;
            lo = f64::MAX;
        }
        b.vol[c] += t.volume;
        b.turn[c] += t.turnover;
        b.cnt[c] += 1.0;
        if first {
            first = false;
            px_open = t.price;
            b.n_event[c] += 1.0;
        } else if t.time_us != last_t {
            let g = (t.time_us - last_t) as f64 / 1e6;
            gs += g;
            gs2 += g * g;
            gn += 1.0;
            b.n_event[c] += 1.0;
        }
        last_t = t.time_us;
        px_last = t.price;
        if t.price > hi {
            hi = t.price;
        }
        if t.price < lo {
            lo = t.price;
        }
        match t.flag {
            66 => b.buy_turn[c] += t.turnover,
            83 => b.sell_turn[c] += t.turnover,
            _ => {}
        }
        if big[idx] {
            b.big_turn[c] += t.turnover;
        }
        let act = act_ids[idx];
        if act > 0 {
            if act != prev_act {
                sw += 1.0;
                prev_act = act;
            }
            let at = age_terms[idx];
            if at >= 0.0 {
                age_s += at;
                age_w += t.turnover;
            }
        }
    }
    if cur != usize::MAX {
        close_bin(b, cur, gs, gs2, gn, sw, age_s, age_w, px_open, px_last, hi, lo, prev_close);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_time_bars_into(
    b: &mut BarSeries,
    tr: &[TradeRecord],
    act_ids: &[i64],
    age_terms: &[f64],
    big: &[bool],
    ca: &[TradeRecord],
    mk: &[MarketRecord],
    start_us: i64,
    width_us: i64,
    l: usize,
    day_us: i64,
) {
    b.reset(l, true);
    let bin = |t: i64| -> usize { (((t - day_us - start_us) / width_us).max(0) as usize).min(l - 1) };
    fill_bars_from_trades(b, tr, act_ids, age_terms, big, |_, t| bin(t.time_us));
    for c in ca {
        let idx = bin(c.time_us);
        b.cxl_vol[idx] += c.volume;
        if c.bid_order > 0 {
            b.cxl_bid[idx] += c.volume;
        } else if c.ask_order > 0 {
            b.cxl_ask[idx] += c.volume;
        }
    }
    let mut last_snap: Option<(f64, f64, f64, f64)> = None;
    let mut prev_tot = f64::NAN;
    let mut p = 0usize;
    for idx in 0..l {
        let end_t = day_us + start_us + width_us * (idx as i64 + 1);
        while p < mk.len() && (mk[p].time_us < end_t || idx == l - 1) {
            let s = &mk[p];
            let (bv, av) = (s.total_bid_vol, s.total_ask_vol);
            let mid = (s.ask_prcs[0] + s.bid_prcs[0]) * 0.5;
            if bv + av > 0.0 && mid > 0.0 {
                let mut ten_v = 0.0;
                for k in 0..10 {
                    ten_v += s.ask_vols[k] + s.bid_vols[k];
                }
                let top1 = if ten_v > 0.0 {
                    (s.ask_vols[0] + s.bid_vols[0]) / ten_v
                } else {
                    0.0
                };
                last_snap = Some((
                    (bv - av) / (bv + av),
                    bv + av,
                    (s.ask_prcs[0] - s.bid_prcs[0]) / mid,
                    top1,
                ));
            }
            p += 1;
        }
        if let Some((imb, tot, spr, topc)) = last_snap {
            b.imb[idx] = imb;
            b.spread[idx] = spr;
            b.top_conc[idx] = topc;
            if prev_tot.is_finite() {
                b.net_add[idx] = (tot - prev_tot + b.vol[idx]) / (tot + prev_tot + 1.0);
            }
            prev_tot = tot;
        }
    }
}

fn build_vol_bars_into(
    b: &mut BarSeries,
    tr: &[TradeRecord],
    act_ids: &[i64],
    age_terms: &[f64],
    big: &[bool],
    vol_bins: &mut Vec<usize>,
    l: usize,
) {
    b.reset(l, false);
    if tr.is_empty() {
        return;
    }
    let total_v: f64 = tr.iter().map(|t| t.volume).sum();
    if total_v <= 0.0 {
        return;
    }
    vol_bins.clear();
    vol_bins.resize(tr.len(), 0);
    let mut acc = 0.0;
    let lf = l as f64;
    for (i, t) in tr.iter().enumerate() {
        let frac = (acc + t.volume * 0.5) / total_v;
        vol_bins[i] = ((frac * lf) as usize).min(l - 1);
        acc += t.volume;
    }
    fill_bars_from_trades(b, tr, act_ids, age_terms, big, |i, _| vol_bins[i]);
}

/// 用 select_nth_unstable_by 线性时间求三分位点 (1/3, 2/3)
#[inline]
fn tertiles(vals: &[f64], active: impl Fn(usize) -> bool, buf: &mut Vec<f64>) -> (f64, f64) {
    buf.clear();
    for (i, &v) in vals.iter().enumerate() {
        if active(i) && v.is_finite() {
            buf.push(v);
        }
    }
    if buf.len() < 3 {
        let m = buf.first().copied().unwrap_or(0.0);
        return (m, m);
    }
    let n = buf.len();
    let i1 = n / 3;
    let i2 = (2 * n) / 3;
    buf.select_nth_unstable_by(i2, |a, b| a.total_cmp(b));
    let c2 = buf[i2];
    buf[..i2].select_nth_unstable_by(i1, |a, b| a.total_cmp(b));
    let c1 = buf[i1];
    (c1, c2)
}

#[inline]
fn tier3(v: f64, c: (f64, f64)) -> usize {
    if !v.is_finite() {
        1
    } else if v <= c.0 {
        0
    } else if v <= c.1 {
        1
    } else {
        2
    }
}

#[inline]
fn sign3(v: f64, th: f64) -> usize {
    if !v.is_finite() {
        1
    } else if v < -th {
        0
    } else if v > th {
        2
    } else {
        1
    }
}

fn encode_one_stream(b: &BarSeries, alpha: usize, tmp: &mut Vec<f64>, scratch: &mut Vec<f64>) -> EncodedStream {
    let l = b.len;
    let mut seq = vec![0u8; l];
    let has_tr = |i: usize| b.cnt[i] > 0.0;
    let mk = |a: usize, d: usize| (1 + a * 3 + d) as u8;

    match alpha {
        AL_VOLSIG => {
            let c_vol = tertiles(&b.turn, has_tr, scratch);
            for i in 0..l {
                if has_tr(i) {
                    let s = b.buy_turn[i] + b.sell_turn[i];
                    let imb = if s > 0.0 { (b.buy_turn[i] - b.sell_turn[i]) / s } else { 0.0 };
                    seq[i] = mk(sign3(imb, 0.20), tier3(b.turn[i], c_vol));
                }
            }
        }
        AL_SIZEL => {
            tmp.clear();
            tmp.resize(l, f64::NAN);
            for i in 0..l {
                if has_tr(i) {
                    tmp[i] = b.turn[i] / b.cnt[i];
                }
            }
            let c_n = tertiles(&b.cnt, has_tr, scratch);
            let c_sz = tertiles(tmp, has_tr, scratch);
            for i in 0..l {
                if has_tr(i) {
                    seq[i] = mk(tier3(b.cnt[i], c_n), tier3(tmp[i], c_sz));
                }
            }
        }
        AL_BIGIMP => {
            tmp.clear();
            tmp.resize(l, f64::NAN);
            for i in 0..l {
                if has_tr(i) && b.turn[i] > 0.0 {
                    tmp[i] = b.big_turn[i] / b.turn[i];
                }
            }
            let c_big = tertiles(tmp, has_tr, scratch);
            let c_amp = tertiles(&b.amp, has_tr, scratch);
            for i in 0..l {
                if has_tr(i) {
                    seq[i] = mk(tier3(tmp[i], c_big), tier3(b.amp[i], c_amp));
                }
            }
        }
        AL_RHYTHM => {
            let c_ev = tertiles(&b.n_event, has_tr, scratch);
            let c_cv = tertiles(&b.gap_cv, has_tr, scratch);
            for i in 0..l {
                if has_tr(i) {
                    seq[i] = mk(tier3(b.n_event[i], c_ev), tier3(b.gap_cv[i], c_cv));
                }
            }
        }
        AL_OIDJUMP => {
            let c_age = tertiles(&b.log_age, has_tr, scratch);
            let c_sw = tertiles(&b.switch_rate, has_tr, scratch);
            for i in 0..l {
                if has_tr(i) {
                    seq[i] = mk(tier3(b.log_age[i], c_age), tier3(b.switch_rate[i], c_sw));
                }
            }
        }
        AL_CXL => {
            tmp.clear();
            tmp.resize(l, f64::NAN);
            let has_act = |i: usize| b.cxl_vol[i] > 0.0 || b.vol[i] > 0.0;
            for i in 0..l {
                let s = b.cxl_vol[i] + b.vol[i];
                if s > 0.0 {
                    tmp[i] = b.cxl_vol[i] / s;
                }
            }
            let c_sh = tertiles(tmp, has_act, scratch);
            for i in 0..l {
                if has_act(i) {
                    let cs = b.cxl_bid[i] + b.cxl_ask[i];
                    let cd = if cs > 0.0 { (b.cxl_bid[i] - b.cxl_ask[i]) / cs } else { 0.0 };
                    seq[i] = mk(tier3(tmp[i], c_sh), sign3(cd, 0.20));
                }
            }
        }
        AL_BOOKMUT => {
            let ok = |i: usize| b.net_add[i].is_finite() && b.imb[i].is_finite();
            let c_na = tertiles(&b.net_add, ok, scratch);
            let c_im = tertiles(&b.imb, ok, scratch);
            for i in 0..l {
                if ok(i) {
                    seq[i] = mk(tier3(b.net_add[i], c_na), tier3(b.imb[i], c_im));
                }
            }
        }
        _ => {
            let ok = |i: usize| b.spread[i].is_finite() && b.top_conc[i].is_finite();
            let c_sp = tertiles(&b.spread, ok, scratch);
            let c_tc = tertiles(&b.top_conc, ok, scratch);
            for i in 0..l {
                if ok(i) {
                    seq[i] = mk(tier3(b.spread[i], c_sp), tier3(b.top_conc[i], c_tc));
                }
            }
        }
    }

    let mut counts = [0.5f64; 9]; // 拉普拉斯平滑
    let mut active_cnt = 0usize;
    let mut prev_nz: u8 = 0;
    let (mut stay_a, mut stay_b, mut pairs) = (0.0f64, 0.0f64, 0.0f64);
    for &x in &seq {
        if (1..=9).contains(&x) {
            active_cnt += 1;
            counts[(x - 1) as usize] += 1.0;
            if prev_nz >= 1 {
                let (pa, pb) = ((prev_nz - 1) / 3, (prev_nz - 1) % 3);
                let (ca, cb) = ((x - 1) / 3, (x - 1) % 3);
                if pa == ca {
                    stay_a += 1.0;
                }
                if pb == cb {
                    stay_b += 1.0;
                }
                pairs += 1.0;
            }
            prev_nz = x;
        }
    }
    let tot: f64 = counts.iter().sum();
    let mut bg_prob = [1.0 / 9.0; 9];
    for k in 0..9 {
        bg_prob[k] = counts[k] / tot;
    }
    EncodedStream {
        seq,
        active_cnt,
        bg_prob,
        bg_stay_a: if pairs > 0.0 { stay_a / pairs } else { 1.0 / 3.0 },
        bg_stay_b: if pairs > 0.0 { stay_b / pairs } else { 1.0 / 3.0 },
    }
}

pub fn prepare_stock_day(
    trades: &[TradeRecord],
    cancels: &[TradeRecord],
    mkt: &[MarketRecord],
    specs: &[StreamSpec; N_STREAMS],
    keep_full_time_bars: bool,
    ps: &mut PrepScratch,
) -> Option<StockDayPrepared> {
    let t0 = trades.first()?.time_us;
    let day_us = t0 - t0.rem_euclid(86_400 * SEC);

    // 预计算全天逐笔主动单号与 ln(age) 项一次，供 3 时段 × 5 个 bar 复用，消除 87% 重复 f64::ln()
    ps.act_ids.clear();
    ps.act_ids.reserve(trades.len());
    ps.age_terms.clear();
    ps.age_terms.reserve(trades.len());
    for t in trades {
        let (act, pas) = active_passive(t);
        ps.act_ids.push(act);
        if act > 0 && pas > 0 {
            ps.age_terms.push(t.turnover * (((act - pas).max(1)) as f64).ln());
        } else {
            ps.age_terms.push(-1.0);
        }
    }

    let mut wins: [WinPrepared; 3] = Default::default();
    let mut full_day_turn = 0.0;
    let mut full_day_trades = 0.0;

    for (wi, &(_, s_off)) in WINDOWS.iter().enumerate() {
        let start_us = OPEN_US + s_off * SEC;
        let lo = day_us + start_us;
        let hi = day_us + OPEN_US + DAY_LEN * SEC;
        let (ta, tb) = slice_range_by_time(trades, lo, hi, |t| t.time_us);
        let (ca_a, ca_b) = slice_range_by_time(cancels, lo, hi, |t| t.time_us);
        let (mk_a, mk_b) = slice_range_by_time(mkt, lo, hi, |t| t.time_us);
        let tr = &trades[ta..tb];
        let act_slice = &ps.act_ids[ta..tb];
        let age_slice = &ps.age_terms[ta..tb];
        let ca = &cancels[ca_a..ca_b];
        let mk = &mkt[mk_a..mk_b];

        let total_turn: f64 = tr.iter().map(|t| t.turnover).sum();
        if wi == 0 {
            full_day_turn = total_turn;
            full_day_trades = tr.len() as f64;
        }

        compute_big_flags_into(
            tr,
            act_slice,
            &mut ps.big_ids,
            &mut ps.big_groups,
            &mut ps.scratch,
            &mut ps.big_flags,
        );

        for gi in 0..3 {
            build_time_bars_into(
                &mut ps.time_bars[gi],
                tr,
                act_slice,
                age_slice,
                &ps.big_flags,
                ca,
                mk,
                start_us,
                TIME_GRAINS[wi][gi] * SEC,
                time_grain_len(wi, gi),
                day_us,
            );
        }
        for vi in 0..2 {
            build_vol_bars_into(
                &mut ps.vol_bars[vi],
                tr,
                act_slice,
                age_slice,
                &ps.big_flags,
                &mut ps.vol_bins,
                time_grain_len(wi, vi + 1),
            );
        }

        let mut streams = Vec::with_capacity(N_STREAMS);
        for spec in specs.iter() {
            let bs = if !spec.is_vol_clock {
                &ps.time_bars[spec.grain_idx]
            } else {
                &ps.vol_bars[spec.grain_idx]
            };
            streams.push(encode_one_stream(bs, spec.alpha, &mut ps.tmp, &mut ps.scratch));
        }

        // 计算该时段综合异动分（活跃度 + 大单集中 + 平均波动振幅）
        let tb1 = &ps.time_bars[1];
        let mut amp_s = 0.0;
        let mut amp_n = 0.0;
        let mut big_s = 0.0;
        for i in 0..tb1.len {
            if tb1.amp[i].is_finite() {
                amp_s += tb1.amp[i];
                amp_n += 1.0;
            }
            big_s += tb1.big_turn[i];
        }
        let mean_amp = if amp_n > 0.0 { amp_s / amp_n } else { 0.0 };
        let big_ratio = if total_turn > 0.0 { big_s / total_turn } else { 0.0 };
        let act_shock_score = (total_turn + 1.0).ln() * 0.4 + mean_amp * 80.0 + big_ratio * 2.5;

        let kept_time = if keep_full_time_bars {
            [
                BarKeep::from_full(&ps.time_bars[0]),
                BarKeep::from_full(&ps.time_bars[1]),
                BarKeep::from_full(&ps.time_bars[2]),
            ]
        } else {
            [
                BarKeep::turn_only(&ps.time_bars[0]),
                BarKeep::turn_only(&ps.time_bars[1]),
                BarKeep::turn_only(&ps.time_bars[2]),
            ]
        };
        let kept_vol = [
            BarKeep::turn_only(&ps.vol_bars[0]),
            BarKeep::turn_only(&ps.vol_bars[1]),
        ];

        wins[wi] = WinPrepared {
            time_bars: kept_time,
            vol_bars: kept_vol,
            streams,
            total_turn,
            total_trades: tr.len(),
            act_shock_score,
        };
    }

    Some(StockDayPrepared {
        wins,
        full_day_turn,
        full_day_trades,
    })
}
