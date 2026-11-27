//! 字母化层：将每只股票在 3 个时段（全天、下午、尾盘半小时）× 4 种时钟（15s、30s、60s、成交量钟）
//! 的逐笔成交、逐笔撤单与盘口快照编码为 6 套二维属性行为字母序列（字母 0 表示静默格，1..=9 表示 3×3 行为状态）。

use super::stream_reader::{CancelLite, MktLite, TradeLite};

pub const SEC_US: i64 = 1_000_000;
pub const OPEN_US: i64 = (9 * 3600 + 30 * 60) * SEC_US;
pub const DAY_LEN_SEC: i64 = 14_220; // 09:30-11:30 (7200s) + 13:00-14:57 (7020s)
pub const MAX_SEQ_LEN: usize = 948;

pub const N_WINS: usize = 3;
pub const WIN_NAMES: [&str; N_WINS] = ["all", "pm", "tail"];
/// 各时段相对 09:30 的起始秒数（下午已平移 -90 分钟）
pub const WIN_START_SEC: [i64; N_WINS] = [0, 7_200, DAY_LEN_SEC - 1_800];

pub const N_CLOCKS: usize = 4;
pub const CLOCK_NAMES: [&str; N_CLOCKS] = ["t15", "t30", "t60", "vol"];
/// 时间钟步长（秒）；第 4 项为成交量钟（0 表示按等量切格）
pub const CLOCK_STEP_SEC: [i64; N_CLOCKS] = [15, 30, 60, 0];

pub const N_ALPHAS: usize = 6;
pub const AL_DIR: usize = 0;
pub const AL_PRC: usize = 1;
pub const AL_SIZ: usize = 2;
pub const AL_CXL: usize = 3; // 唯一依赖撤单的字母表，列名统一含 cxl
pub const AL_OID: usize = 4;
pub const ALPHA_NAMES: [&str; N_ALPHAS] = ["dir", "prc", "siz", "cxl", "oid", "bk"];

pub const N_STREAMS_PER_WIN: usize = N_CLOCKS * N_ALPHAS; // 24

const RETAIN_TRADES_CAP: usize = 65_536;
const SHRINK_TRADES_THRESH: usize = 131_072;
const RETAIN_CANCELS_CAP: usize = 32_768;
const SHRINK_CANCELS_THRESH: usize = 65_536;
const RETAIN_MKT_CAP: usize = 8_192;
const SHRINK_MKT_THRESH: usize = 16_384;
const RETAIN_HT_CAP: usize = 131_072;
const SHRINK_HT_THRESH: usize = 262_144;
const RETAIN_SMALL_CAP: usize = 16_384;
const SHRINK_SMALL_THRESH: usize = 65_536;

/// 给定 (wi, ci) 返回序列格子长度 L
#[inline]
pub fn seq_len_of(wi: usize, ci: usize) -> usize {
    let dur = DAY_LEN_SEC - WIN_START_SEC[wi];
    match ci {
        0 => (dur / 15) as usize, // 948, 468, 120
        1 => (dur / 30) as usize, // 474, 234, 60
        2 => (dur / 60) as usize, // 237, 117, 30
        _ => match wi {
            0 => 237,
            1 => 117,
            _ => 60,
        },
    }
}

/// 标准带状 DP 带宽 B（窄带取 B/2.max(1)，宽带取 B*2）
#[inline]
pub fn std_band_of(wi: usize, ci: usize) -> usize {
    match (wi, ci) {
        (0, 0) | (1, 0) => 8,
        (2, 0) => 6,
        (0, 1) | (1, 1) => 6,
        (2, 1) => 4,
        (0, 2) | (1, 2) => 4,
        (2, 2) => 2,
        (0, 3) | (1, 3) => 6,
        _ => 4,
    }
}

/// 撤单数据可用期判定：沪市 20211105 起，深市 20160104 起；其余写空值。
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

/// 线程局部复用的单股读取与字母化工作缓冲（全堆预分配，结构体栈大小仅 ~664B；超限后自动缩容）。
pub struct StockDayScratch {
    pub trades: Vec<TradeLite>,
    pub cancels: Vec<CancelLite>,
    pub mkt: Vec<MktLite>,
    // 开放寻址母单归集表（key=0 表示空槽）
    ht_keys: Vec<i64>,
    ht_vals: Vec<f64>,
    ht_used: Vec<usize>,
    order_slot: Vec<u32>,
    scratch_tot: Vec<f64>,
    big: Vec<bool>,
    vol_bins: Vec<usize>,
    tertile_buf: Vec<f64>,
    // 复用的 GridBars 数组（堆上一次性预分配长度 MAX_SEQ_LEN=948，避免线程栈溢出）
    gb: GridBars,
    bin_end_us: Box<[i64]>,
    avg_sz: Box<[f64]>,
    cxl_share: Box<[f64]>,
    // 同窗口 t15 撤单与盘口缓存，供 t30/t60 直接降采样复用
    t15_cxl_vol: Box<[f64]>,
    t15_cxl_bid: Box<[f64]>,
    t15_cxl_ask: Box<[f64]>,
    t15_bk_imb: Box<[f64]>,
    t15_bk_top: Box<[f64]>,
}

impl Default for StockDayScratch {
    fn default() -> Self {
        Self {
            trades: Vec::with_capacity(RETAIN_TRADES_CAP),
            cancels: Vec::with_capacity(RETAIN_CANCELS_CAP),
            mkt: Vec::with_capacity(RETAIN_MKT_CAP),
            ht_keys: Vec::new(),
            ht_vals: Vec::new(),
            ht_used: Vec::with_capacity(RETAIN_SMALL_CAP),
            order_slot: Vec::with_capacity(RETAIN_TRADES_CAP),
            scratch_tot: Vec::with_capacity(RETAIN_SMALL_CAP),
            big: Vec::with_capacity(RETAIN_TRADES_CAP),
            vol_bins: Vec::with_capacity(RETAIN_TRADES_CAP),
            tertile_buf: Vec::with_capacity(MAX_SEQ_LEN),
            gb: GridBars::new(),
            bin_end_us: vec![0i64; MAX_SEQ_LEN].into_boxed_slice(),
            avg_sz: vec![0.0f64; MAX_SEQ_LEN].into_boxed_slice(),
            cxl_share: vec![0.0f64; MAX_SEQ_LEN].into_boxed_slice(),
            t15_cxl_vol: vec![0.0f64; MAX_SEQ_LEN].into_boxed_slice(),
            t15_cxl_bid: vec![0.0f64; MAX_SEQ_LEN].into_boxed_slice(),
            t15_cxl_ask: vec![0.0f64; MAX_SEQ_LEN].into_boxed_slice(),
            t15_bk_imb: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
            t15_bk_top: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
        }
    }
}

impl StockDayScratch {
    /// 单只股票处理完毕后检查并收缩超大缓冲，防止 50 线程 TLS 遇到巨量成交股后长期占用峰值内存。
    #[inline]
    pub fn shrink_oversized(&mut self) {
        self.trades.clear();
        if self.trades.capacity() > SHRINK_TRADES_THRESH {
            self.trades.shrink_to(RETAIN_TRADES_CAP);
        }
        self.cancels.clear();
        if self.cancels.capacity() > SHRINK_CANCELS_THRESH {
            self.cancels.shrink_to(RETAIN_CANCELS_CAP);
        }
        self.mkt.clear();
        if self.mkt.capacity() > SHRINK_MKT_THRESH {
            self.mkt.shrink_to(RETAIN_MKT_CAP);
        }
        if self.ht_keys.capacity() > SHRINK_HT_THRESH {
            // 调用前所有 ht_used 槽均已清零，截断后前缀仍严格保持全 0 不变量
            self.ht_keys.truncate(RETAIN_HT_CAP);
            self.ht_keys.shrink_to(RETAIN_HT_CAP);
            self.ht_vals.truncate(RETAIN_HT_CAP);
            self.ht_vals.shrink_to(RETAIN_HT_CAP);
        }
        self.ht_used.clear();
        if self.ht_used.capacity() > SHRINK_SMALL_THRESH {
            self.ht_used.shrink_to(RETAIN_SMALL_CAP);
        }
        self.order_slot.clear();
        if self.order_slot.capacity() > SHRINK_TRADES_THRESH {
            self.order_slot.shrink_to(RETAIN_TRADES_CAP);
        }
        self.scratch_tot.clear();
        if self.scratch_tot.capacity() > SHRINK_SMALL_THRESH {
            self.scratch_tot.shrink_to(RETAIN_SMALL_CAP);
        }
        self.big.clear();
        if self.big.capacity() > SHRINK_TRADES_THRESH {
            self.big.shrink_to(RETAIN_TRADES_CAP);
        }
        self.vol_bins.clear();
        if self.vol_bins.capacity() > SHRINK_TRADES_THRESH {
            self.vol_bins.shrink_to(RETAIN_TRADES_CAP);
        }
    }
}

struct GridBars {
    vol: Box<[f64]>,
    amt: Box<[f64]>,
    rate_mag: Box<[f64]>,
    buy: Box<[f64]>,
    sell: Box<[f64]>,
    n: Box<[f64]>,
    big_buy: Box<[f64]>,
    big_sell: Box<[f64]>,
    ret: Box<[f64]>,
    range: Box<[f64]>,
    repeat_rate: Box<[f64]>,
    log_age: Box<[f64]>,
    cxl_vol: Box<[f64]>,
    cxl_bid: Box<[f64]>,
    cxl_ask: Box<[f64]>,
    bk_imb: Box<[f64]>,
    bk_top: Box<[f64]>,
}

impl GridBars {
    fn new() -> Self {
        Self {
            vol: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            amt: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            rate_mag: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            buy: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            sell: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            n: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            big_buy: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            big_sell: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            ret: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
            range: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
            repeat_rate: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
            log_age: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
            cxl_vol: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            cxl_bid: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            cxl_ask: vec![0.0; MAX_SEQ_LEN].into_boxed_slice(),
            bk_imb: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
            bk_top: vec![f64::NAN; MAX_SEQ_LEN].into_boxed_slice(),
        }
    }

    #[inline]
    fn reset(&mut self, l: usize) {
        self.vol[..l].fill(0.0);
        self.amt[..l].fill(0.0);
        self.rate_mag[..l].fill(0.0);
        self.buy[..l].fill(0.0);
        self.sell[..l].fill(0.0);
        self.n[..l].fill(0.0);
        self.big_buy[..l].fill(0.0);
        self.big_sell[..l].fill(0.0);
        self.ret[..l].fill(f64::NAN);
        self.range[..l].fill(f64::NAN);
        self.repeat_rate[..l].fill(f64::NAN);
        self.log_age[..l].fill(f64::NAN);
        self.cxl_vol[..l].fill(0.0);
        self.cxl_bid[..l].fill(0.0);
        self.cxl_ask[..l].fill(0.0);
        self.bk_imb[..l].fill(f64::NAN);
        self.bk_top[..l].fill(f64::NAN);
    }
}

/// 填充逐笔成交统计，同时记录每个格子的结束微秒时间戳供撤单与盘口对齐。
/// 标量累加保持与原版完全相同的浮点运算顺序，同桶内驻留寄存器减少内存写。
fn fill_grid_trades(
    b: &mut GridBars,
    ts: &[TradeLite],
    big: &[bool],
    bin_of: impl Fn(usize, &TradeLite) -> usize,
    is_vol_clock: bool,
    bin_end_us: &mut [i64],
) {
    let mut cur = usize::MAX;
    let mut first_in_bin = true;
    let mut first_t = 0i64;
    let mut last_t = 0i64;
    let mut sw = 0.0f64;
    let mut prev_active = i64::MIN;
    let mut age_sum = 0.0f64;
    let mut age_w = 0.0f64;
    let mut px_open = 0.0f64;
    let mut px_last = 0.0f64;
    let mut hi = f64::MIN;
    let mut lo = f64::MAX;
    let mut prev_px_last = f64::NAN;

    let mut acc_vol = 0.0f64;
    let mut acc_amt = 0.0f64;
    let mut acc_n = 0.0f64;
    let mut acc_buy = 0.0f64;
    let mut acc_sell = 0.0f64;
    let mut acc_big_buy = 0.0f64;
    let mut acc_big_sell = 0.0f64;

    macro_rules! flush_bin {
        ($c:expr) => {{
            let c = $c;
            b.vol[c] += acc_vol;
            b.amt[c] += acc_amt;
            b.n[c] += acc_n;
            b.buy[c] += acc_buy;
            b.sell[c] += acc_sell;
            b.big_buy[c] += acc_big_buy;
            b.big_sell[c] += acc_big_sell;

            if b.n[c] > 0.0 {
                let sw_rate = (sw / b.n[c]).clamp(0.0, 1.0);
                b.repeat_rate[c] = 1.0 - sw_rate;
            }
            if age_w > 0.0 {
                b.log_age[c] = age_sum / age_w;
            }
            let base = if prev_px_last.is_finite() && prev_px_last > 0.0 {
                prev_px_last
            } else {
                px_open
            };
            if base > 0.0 {
                b.ret[c] = px_last / base - 1.0;
            }
            if lo > 0.0 && hi >= lo {
                b.range[c] = hi / lo - 1.0;
            }
            if is_vol_clock {
                let dt_sec = ((last_t - first_t).max(100_000) as f64) / 1e6;
                b.rate_mag[c] = b.vol[c] / dt_sec;
                bin_end_us[c] = last_t;
            } else {
                b.rate_mag[c] = b.vol[c];
            }
        }};
    }

    for (idx, t) in ts.iter().enumerate() {
        let c = bin_of(idx, t);
        if c != cur {
            if cur != usize::MAX {
                flush_bin!(cur);
                prev_px_last = px_last;
            }
            cur = c;
            first_in_bin = true;
            sw = 0.0;
            prev_active = i64::MIN;
            age_sum = 0.0;
            age_w = 0.0;
            hi = f64::MIN;
            lo = f64::MAX;
            acc_vol = 0.0;
            acc_amt = 0.0;
            acc_n = 0.0;
            acc_buy = 0.0;
            acc_sell = 0.0;
            acc_big_buy = 0.0;
            acc_big_sell = 0.0;
        }
        let v = t.volume;
        acc_vol += v;
        acc_amt += t.turnover;
        acc_n += 1.0;
        if first_in_bin {
            first_in_bin = false;
            px_open = t.price;
            first_t = t.time_us;
        }
        last_t = t.time_us;
        px_last = t.price;
        if t.price > hi {
            hi = t.price;
        }
        if t.price < lo {
            lo = t.price;
        }
        if t.flag == 66 {
            acc_buy += v;
            if big[idx] {
                acc_big_buy += v;
            }
        } else if t.flag == 83 {
            acc_sell += v;
            if big[idx] {
                acc_big_sell += v;
            }
        }
        let active = t.active_order;
        if active > 0 {
            if prev_active != i64::MIN && active != prev_active {
                sw += 1.0;
            }
            prev_active = active;
            if t.has_age {
                age_sum += t.vol_log_age;
                age_w += v;
            }
        }
    }
    if cur != usize::MAX {
        flush_bin!(cur);
    }
}

/// 用 `select_nth_unstable_by` 在 O(n) 时间内提取三等分点（1/3 与 2/3 分位），避免全排序。
#[inline]
fn tertile_cuts(vals: &[f64], active: impl Fn(usize) -> bool, buf: &mut Vec<f64>) -> (f64, f64) {
    buf.clear();
    for (i, &v) in vals.iter().enumerate() {
        if active(i) && v.is_finite() {
            buf.push(v);
        }
    }
    if buf.is_empty() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let n = buf.len();
    let i2 = (n * 2 / 3).min(n - 1);
    let (left, q2_ref, _) = buf.select_nth_unstable_by(i2, |a, b| a.total_cmp(b));
    let q2 = *q2_ref;
    let i1 = (n / 3).min(n - 1);
    let q1 = if i1 < left.len() {
        let (_, q1_ref, _) = left.select_nth_unstable_by(i1, |a, b| a.total_cmp(b));
        *q1_ref
    } else {
        q2
    };
    (q1, q2)
}

#[inline]
fn tier3(v: f64, c1: f64, c2: f64) -> usize {
    if !v.is_finite() {
        1
    } else if v <= c1 {
        0
    } else if v <= c2 {
        1
    } else {
        2
    }
}

#[inline]
fn polar3(v: f64, th: f64) -> usize {
    if !v.is_finite() {
        1
    } else if v > th {
        0 // 正向极性（主买 / 上涨 / 大买 / 撤卖 / 连扫 / 买盘厚）
    } else if v < -th {
        2 // 负向极性（主卖 / 下跌 / 大卖 / 撤买 / 散单 / 卖盘厚）
    } else {
        1 // 中性均衡
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_alpha_into(
    b: &GridBars,
    l: usize,
    alpha: usize,
    cxl_ok: bool,
    buf: &mut Vec<f64>,
    avg_sz: &mut [f64],
    cxl_share: &mut [f64],
    seq: &mut [u8],
) -> bool {
    if alpha == AL_CXL && !cxl_ok {
        return false;
    }
    let mut nz = 0usize;
    let mk = |a: usize, s: usize| (1 + a * 3 + s) as u8;

    match alpha {
        AL_DIR => {
            let (c1, c2) = tertile_cuts(&b.rate_mag[..l], |i| b.n[i] > 0.0, buf);
            for i in 0..l {
                if b.n[i] > 0.0 {
                    let s = b.buy[i] + b.sell[i];
                    let imb = if s > 0.0 {
                        (b.buy[i] - b.sell[i]) / s
                    } else {
                        0.0
                    };
                    seq[i] = mk(polar3(imb, 0.20), tier3(b.rate_mag[i], c1, c2));
                    nz += 1;
                }
            }
        }
        AL_PRC => {
            let (c1, c2) = tertile_cuts(&b.range[..l], |i| b.n[i] > 0.0, buf);
            for i in 0..l {
                if b.n[i] > 0.0 {
                    seq[i] = mk(polar3(b.ret[i], 1e-4), tier3(b.range[i], c1, c2));
                    nz += 1;
                }
            }
        }
        AL_SIZ => {
            for i in 0..l {
                avg_sz[i] = if b.n[i] > 0.0 {
                    b.vol[i] / b.n[i]
                } else {
                    f64::NAN
                };
            }
            let (c1, c2) = tertile_cuts(&avg_sz[..l], |i| b.n[i] > 0.0, buf);
            for i in 0..l {
                if b.n[i] > 0.0 {
                    let big_net = if b.vol[i] > 0.0 {
                        (b.big_buy[i] - b.big_sell[i]) / b.vol[i]
                    } else {
                        0.0
                    };
                    seq[i] = mk(polar3(big_net, 0.10), tier3(avg_sz[i], c1, c2));
                    nz += 1;
                }
            }
        }
        AL_CXL => {
            for i in 0..l {
                let tot = b.cxl_vol[i] + b.vol[i];
                cxl_share[i] = if tot > 0.0 {
                    b.cxl_vol[i] / tot
                } else {
                    f64::NAN
                };
            }
            let act = |i: usize| b.cxl_vol[i] > 0.0 || b.n[i] > 0.0;
            let (c1, c2) = tertile_cuts(&cxl_share[..l], act, buf);
            for i in 0..l {
                if act(i) {
                    let cs = b.cxl_ask[i] + b.cxl_bid[i];
                    let d = if cs > 0.0 {
                        (b.cxl_ask[i] - b.cxl_bid[i]) / cs
                    } else {
                        0.0
                    };
                    seq[i] = mk(polar3(d, 0.20), tier3(cxl_share[i], c1, c2));
                    nz += 1;
                }
            }
        }
        AL_OID => {
            let (c1, c2) = tertile_cuts(&b.log_age[..l], |i| b.n[i] > 0.0, buf);
            for i in 0..l {
                if b.n[i] > 0.0 {
                    let rep = b.repeat_rate[i];
                    let a = if !rep.is_finite() {
                        1
                    } else if rep > 0.35 {
                        0 // 高连扫（母单集中吃单）
                    } else if rep < 0.10 {
                        2 // 零散切换
                    } else {
                        1
                    };
                    seq[i] = mk(a, tier3(b.log_age[i], c1, c2));
                    nz += 1;
                }
            }
        }
        _ => {
            // AL_BK: 盘口失衡 × 顶档深度
            let (c1, c2) = tertile_cuts(&b.bk_top[..l], |i| b.bk_imb[i].is_finite(), buf);
            for i in 0..l {
                if b.bk_imb[i].is_finite() {
                    seq[i] = mk(polar3(b.bk_imb[i], 0.15), tier3(b.bk_top[i], c1, c2));
                    nz += 1;
                }
            }
        }
    }

    let min_active = (l / 20).max(5);
    nz >= min_active
}

pub const BAR_VOL_OFFS: [[usize; N_CLOCKS]; N_WINS] = [
    [0, 948, 1422, 1659],
    [1896, 2364, 2598, 2715],
    [2832, 2952, 3012, 3042],
];
pub const TOTAL_BAR_VOLS: usize = 3102;
pub const TOTAL_SEQ_BYTES: usize = TOTAL_BAR_VOLS * N_ALPHAS; // 18,612

/// 单只股票在某一天的元信息（实际数据存放在 `DaySeqsSlab` 的连续大数组中，读盘循环内零堆分配）。
#[derive(Clone, Copy, Default)]
pub struct StockDayMeta {
    pub valid: bool,
    pub win_amt: [f64; N_WINS],
    pub valid_mask: u128,
}

/// 全市场单日全部股票的连续大块存储（2 次总分配取代原版 ~43 万次碎片堆分配）。
pub struct DaySeqsSlab {
    pub bar_vols: Vec<f64>, // nrow * TOTAL_BAR_VOLS
    pub seqs: Vec<u8>,      // nrow * TOTAL_SEQ_BYTES
    pub metas: Vec<StockDayMeta>,
}

impl DaySeqsSlab {
    pub fn new(nrow: usize) -> Self {
        let mut bar_vols = vec![0.0f64; nrow * TOTAL_BAR_VOLS];
        let mut seqs = vec![0u8; nrow * TOTAL_SEQ_BYTES];
        // 提前触发物理页映射（每 4KB 写 0），避免在 50 线程密集磁盘读取期间并发触发匿名页缺页
        for i in (0..bar_vols.len()).step_by(512) {
            bar_vols[i] = 0.0;
        }
        for i in (0..seqs.len()).step_by(4096) {
            seqs[i] = 0;
        }
        Self {
            bar_vols,
            seqs,
            metas: vec![StockDayMeta::default(); nrow],
        }
    }

    #[inline]
    pub fn bar_vols_slice(&self, idx: usize, wi: usize, ci: usize) -> &[f64] {
        let base = idx * TOTAL_BAR_VOLS + BAR_VOL_OFFS[wi][ci];
        let l = seq_len_of(wi, ci);
        &self.bar_vols[base..base + l]
    }

    #[inline]
    pub fn seq_slice(&self, idx: usize, wi: usize, ci: usize, al: usize) -> Option<&[u8]> {
        let m = &self.metas[idx];
        if !m.valid {
            return None;
        }
        let bit = wi * N_STREAMS_PER_WIN + ci * N_ALPHAS + al;
        if (m.valid_mask & (1u128 << bit)) == 0 {
            return None;
        }
        let l = seq_len_of(wi, ci);
        let base = idx * TOTAL_SEQ_BYTES + BAR_VOL_OFFS[wi][ci] * N_ALPHAS + al * l;
        Some(&self.seqs[base..base + l])
    }
}

#[inline]
fn slice_time_range<T>(v: &[T], lo: i64, hi: i64, tm: impl Fn(&T) -> i64) -> (usize, usize) {
    let a = v.partition_point(|x| tm(x) < lo);
    let b = v.partition_point(|x| tm(x) <= hi);
    (a, b.max(a))
}

/// 基于线程局部缓冲中的已解析 `sc.trades` / `sc.cancels` / `sc.mkt`，零堆分配直接写入预分配切片。
pub fn build_stock_day_into(
    code: &str,
    date: i64,
    sc: &mut StockDayScratch,
    bar_vols_out: &mut [f64],
    seqs_out: &mut [u8],
) -> StockDayMeta {
    if sc.trades.len() < 10 {
        return StockDayMeta::default();
    }

    let t0 = sc.trades[0].time_us;
    let day_us = t0 - t0.rem_euclid(86_400 * SEC_US);
    let cxl_ok = cxl_available_single(code, date);

    let mut win_amt = [0.0f64; N_WINS];
    let mut valid_mask = 0u128;

    for wi in 0..N_WINS {
        let win_lo = day_us + OPEN_US + WIN_START_SEC[wi] * SEC_US;
        let win_hi = day_us + OPEN_US + DAY_LEN_SEC * SEC_US;
        let (tr_a, tr_b) = slice_time_range(&sc.trades, win_lo, win_hi, |t| t.time_us);
        let (ca_a, ca_b) = slice_time_range(&sc.cancels, win_lo, win_hi, |t| t.time_us);
        let (mk_a, mk_b) = slice_time_range(&sc.mkt, win_lo, win_hi, |t| t.time_us);

        let mut wamt = 0.0f64;
        for t in &sc.trades[tr_a..tr_b] {
            wamt += t.turnover;
        }
        win_amt[wi] = wamt;
        if tr_b - tr_a < 5 {
            continue;
        }

        // 按本窗口 trades 切片使用开放寻址哈希表计算母单归集大单标志
        {
            let trades_slice = &sc.trades[tr_a..tr_b];
            let n = trades_slice.len();
            sc.big.clear();
            sc.big.resize(n, false);
            let need_cap = (n * 2).next_power_of_two().max(64);
            if sc.ht_keys.len() < need_cap {
                sc.ht_keys.clear();
                sc.ht_keys.resize(need_cap, 0);
                sc.ht_vals.clear();
                sc.ht_vals.resize(need_cap, 0.0);
            }
            let mask = need_cap - 1;
            sc.ht_used.clear();
            sc.order_slot.clear();
            if sc.order_slot.capacity() < n {
                sc.order_slot.reserve(n);
            }
            let mut last_a = 0i64;
            let mut last_slot = 0usize;
            for t in trades_slice {
                let a = t.active_order;
                if a <= 0 {
                    sc.order_slot.push(u32::MAX);
                    continue;
                }
                let slot = if a == last_a {
                    last_slot
                } else {
                    let mut h =
                        ((a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
                    loop {
                        let k = sc.ht_keys[h];
                        if k == a {
                            break h;
                        }
                        if k == 0 {
                            sc.ht_keys[h] = a;
                            sc.ht_vals[h] = 0.0;
                            sc.ht_used.push(h);
                            break h;
                        }
                        h = (h + 1) & mask;
                    }
                };
                sc.ht_vals[slot] += t.volume;
                last_a = a;
                last_slot = slot;
                sc.order_slot.push(slot as u32);
            }
            if !sc.ht_used.is_empty() {
                sc.scratch_tot.clear();
                sc.scratch_tot
                    .extend(sc.ht_used.iter().map(|&s| sc.ht_vals[s]));
                let m = sc.scratch_tot.len();
                let q_idx = (m * 9 / 10).min(m - 1);
                let (_, thr_ref, _) = sc
                    .scratch_tot
                    .select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
                let thr = *thr_ref;
                for i in 0..n {
                    let s = sc.order_slot[i];
                    if s != u32::MAX && sc.ht_vals[s as usize] >= thr {
                        sc.big[i] = true;
                    }
                }
                for &s in &sc.ht_used {
                    sc.ht_keys[s] = 0;
                }
                sc.ht_used.clear();
            }
        }

        let tr = &sc.trades[tr_a..tr_b];
        let ca = &sc.cancels[ca_a..ca_b];
        let mk = &sc.mkt[mk_a..mk_b];

        for ci in 0..N_CLOCKS {
            let l = seq_len_of(wi, ci);
            let step_us = CLOCK_STEP_SEC[ci] * SEC_US;
            sc.gb.reset(l);
            sc.bin_end_us[..l].fill(0);

            if step_us > 0 {
                let lm1 = l - 1;
                match ci {
                    0 => {
                        const STEP15: i64 = 15 * SEC_US;
                        fill_grid_trades(
                            &mut sc.gb,
                            tr,
                            &sc.big,
                            |_, t| (((t.time_us - win_lo) / STEP15).max(0) as usize).min(lm1),
                            false,
                            &mut sc.bin_end_us[..l],
                        );
                    }
                    1 => {
                        const STEP30: i64 = 30 * SEC_US;
                        fill_grid_trades(
                            &mut sc.gb,
                            tr,
                            &sc.big,
                            |_, t| (((t.time_us - win_lo) / STEP30).max(0) as usize).min(lm1),
                            false,
                            &mut sc.bin_end_us[..l],
                        );
                    }
                    _ => {
                        const STEP60: i64 = 60 * SEC_US;
                        fill_grid_trades(
                            &mut sc.gb,
                            tr,
                            &sc.big,
                            |_, t| (((t.time_us - win_lo) / STEP60).max(0) as usize).min(lm1),
                            false,
                            &mut sc.bin_end_us[..l],
                        );
                    }
                }
                if ci == 0 {
                    // t15: 扫描一次 cancels 与 mkt，并缓存供 t30/t60 无损复用
                    if cxl_ok {
                        const STEP15: i64 = 15 * SEC_US;
                        for cxl in ca {
                            let c = (((cxl.time_us - win_lo) / STEP15).max(0) as usize).min(lm1);
                            sc.gb.cxl_vol[c] += cxl.volume;
                            if cxl.side == 1 {
                                sc.gb.cxl_bid[c] += cxl.volume;
                            } else if cxl.side == 2 {
                                sc.gb.cxl_ask[c] += cxl.volume;
                            }
                        }
                        sc.t15_cxl_vol[..l].copy_from_slice(&sc.gb.cxl_vol[..l]);
                        sc.t15_cxl_bid[..l].copy_from_slice(&sc.gb.cxl_bid[..l]);
                        sc.t15_cxl_ask[..l].copy_from_slice(&sc.gb.cxl_ask[..l]);
                    }
                    let mut last_bk: Option<(f64, f64)> = None;
                    let mut p = 0usize;
                    let mlen = mk.len();
                    for c in 0..l {
                        let end_t = win_lo + step_us * (c as i64 + 1);
                        while p < mlen && (mk[p].time_us <= end_t || c + 1 == l) {
                            last_bk = Some((mk[p].imb, mk[p].top));
                            p += 1;
                        }
                        if let Some((imb, top)) = last_bk {
                            sc.gb.bk_imb[c] = imb;
                            sc.gb.bk_top[c] = top;
                        }
                    }
                    sc.t15_bk_imb[..l].copy_from_slice(&sc.gb.bk_imb[..l]);
                    sc.t15_bk_top[..l].copy_from_slice(&sc.gb.bk_top[..l]);
                } else if ci == 1 {
                    // t30 = 2 × t15 严格精确合并
                    if cxl_ok {
                        for c in 0..l {
                            let c0 = c * 2;
                            sc.gb.cxl_vol[c] = sc.t15_cxl_vol[c0] + sc.t15_cxl_vol[c0 + 1];
                            sc.gb.cxl_bid[c] = sc.t15_cxl_bid[c0] + sc.t15_cxl_bid[c0 + 1];
                            sc.gb.cxl_ask[c] = sc.t15_cxl_ask[c0] + sc.t15_cxl_ask[c0 + 1];
                        }
                    }
                    for c in 0..l {
                        let idx = c * 2 + 1;
                        sc.gb.bk_imb[c] = sc.t15_bk_imb[idx];
                        sc.gb.bk_top[c] = sc.t15_bk_top[idx];
                    }
                } else {
                    // t60 = 4 × t15 严格精确合并
                    if cxl_ok {
                        for c in 0..l {
                            let c0 = c * 4;
                            sc.gb.cxl_vol[c] = (sc.t15_cxl_vol[c0] + sc.t15_cxl_vol[c0 + 1])
                                + (sc.t15_cxl_vol[c0 + 2] + sc.t15_cxl_vol[c0 + 3]);
                            sc.gb.cxl_bid[c] = (sc.t15_cxl_bid[c0] + sc.t15_cxl_bid[c0 + 1])
                                + (sc.t15_cxl_bid[c0 + 2] + sc.t15_cxl_bid[c0 + 3]);
                            sc.gb.cxl_ask[c] = (sc.t15_cxl_ask[c0] + sc.t15_cxl_ask[c0 + 1])
                                + (sc.t15_cxl_ask[c0 + 2] + sc.t15_cxl_ask[c0 + 3]);
                        }
                    }
                    for c in 0..l {
                        let idx = c * 4 + 3;
                        sc.gb.bk_imb[c] = sc.t15_bk_imb[idx];
                        sc.gb.bk_top[c] = sc.t15_bk_top[idx];
                    }
                }
            } else {
                // 成交量进度钟
                let total_vol: f64 = tr.iter().map(|t| t.volume).sum();
                if total_vol > 0.0 {
                    sc.vol_bins.clear();
                    if sc.vol_bins.capacity() < tr.len() {
                        sc.vol_bins.reserve(tr.len());
                    }
                    let mut acc = 0.0f64;
                    let lf = l as f64;
                    let lm1 = l - 1;
                    for t in tr {
                        let frac = (acc + 0.5 * t.volume) / total_vol;
                        sc.vol_bins.push(((frac * lf) as usize).min(lm1));
                        acc += t.volume;
                    }
                    fill_grid_trades(
                        &mut sc.gb,
                        tr,
                        &sc.big,
                        |i, _| sc.vol_bins[i],
                        true,
                        &mut sc.bin_end_us[..l],
                    );
                    let mut last_valid = win_lo;
                    for c in 0..l {
                        if sc.bin_end_us[c] <= last_valid {
                            sc.bin_end_us[c] = last_valid;
                        } else {
                            last_valid = sc.bin_end_us[c];
                        }
                    }
                    if l > 0 {
                        sc.bin_end_us[l - 1] = win_hi;
                    }
                    if cxl_ok {
                        let mut c_idx = 0usize;
                        for cxl in ca {
                            while c_idx + 1 < l && cxl.time_us > sc.bin_end_us[c_idx] {
                                c_idx += 1;
                            }
                            sc.gb.cxl_vol[c_idx] += cxl.volume;
                            if cxl.side == 1 {
                                sc.gb.cxl_bid[c_idx] += cxl.volume;
                            } else if cxl.side == 2 {
                                sc.gb.cxl_ask[c_idx] += cxl.volume;
                            }
                        }
                    }
                    let mut last_bk: Option<(f64, f64)> = None;
                    let mut p = 0usize;
                    let mlen = mk.len();
                    for c in 0..l {
                        let end_t = sc.bin_end_us[c];
                        while p < mlen && (mk[p].time_us <= end_t || c + 1 == l) {
                            last_bk = Some((mk[p].imb, mk[p].top));
                            p += 1;
                        }
                        if let Some((imb, top)) = last_bk {
                            sc.gb.bk_imb[c] = imb;
                            sc.gb.bk_top[c] = top;
                        }
                    }
                }
            }

            let bv_off = BAR_VOL_OFFS[wi][ci];
            let seq_base = bv_off * N_ALPHAS;
            for al in 0..N_ALPHAS {
                let s_off = seq_base + al * l;
                let ok = encode_alpha_into(
                    &sc.gb,
                    l,
                    al,
                    cxl_ok,
                    &mut sc.tertile_buf,
                    &mut sc.avg_sz,
                    &mut sc.cxl_share,
                    &mut seqs_out[s_off..s_off + l],
                );
                if ok {
                    let bit = wi * N_STREAMS_PER_WIN + ci * N_ALPHAS + al;
                    valid_mask |= 1u128 << bit;
                }
            }
            bar_vols_out[bv_off..bv_off + l].copy_from_slice(&sc.gb.vol[..l]);
        }
    }

    StockDayMeta {
        valid: true,
        win_amt,
        valid_mask,
    }
}
