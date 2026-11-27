//! 基因动态规划 · 方向 13：基因组组装（Read → Contig → Scaffold 动态规划最优链式组装与 Nx/Lx/auN 谱系）
//!
//! 三层递进架构：
//!   Stage 0 (Reads)    : 逐笔成交片段（flag=66 主买 / 83 主卖）与逐笔撤单记录（flag=32，附当时成交参考价）
//!   Stage 1 (Contigs)  : 按物理委托编号（bid_order / ask_order）排序线性扫描精确聚合，零 HashMap，逐位确定
//!   Stage 2 (Scaffolds): 在时间-委托号有向无环图（DAG）上用动态规划最优链式组装（同基因组 Minimap2 Chaining），
//!                        融合①委托编号连续性、②发单间隔与三节点定频共振、③稀有度加权单量模版一致、
//!                        ④报价追单/冰山护盘阶梯连续性（及撤单流专属的“撤旧单即刻改价重发”接力证据），
//!                        回溯提取非交叉顶点不相交的超级母单支架（严格满足 ΣW(Scaffold) == ΣW(Contig)）！

use super::reader::TradeRecord;
use std::sync::OnceLock;

pub const N_WINS: usize = 3;
pub const WIN_NAMES: [&str; N_WINS] = ["all", "pm", "tail"];
/// 原始时钟秒数起点：全天 09:30:00 (34200)，下午 13:00:00 (46800)，尾盘 14:27:00 (52020)
pub const WIN_RAW_SEC_MIN: [u32; N_WINS] = [9 * 3600 + 30 * 60, 13 * 3600, 14 * 3600 + 27 * 60];
pub const WIN_SPAN_SEC: [f64; N_WINS] = [14_220.0, 7_020.0, 1_800.0];

pub const N_STREAMS: usize = 8;
pub const STREAM_NAMES: [&str; N_STREAMS] = [
    "buy_all",
    "sell_all",
    "buy_agg",
    "sell_agg",
    "buy_pas",
    "sell_pas",
    "buy_cxl",
    "sell_cxl",
];

pub const N_MODES: usize = 5;
pub const MODE_NAMES: [&str; N_MODES] = ["s1", "dp_strict", "dp_bal", "dp_wide", "dp_rhythm"];

pub const N_WEIGHTS: usize = 3;
pub const WEIGHT_NAMES: [&str; N_WEIGHTS] = ["amt", "vol", "cnt"];

pub const N_SPEC_METRICS: usize = 12;
pub const SPEC_METRIC_NAMES: [&str; N_SPEC_METRICS] = [
    "n50",
    "n75",
    "n90",
    "aun",
    "l50_ratio",
    "l90_ratio",
    "l50_log",
    "max_share",
    "top5_share",
    "n10_n90_slope",
    "asm_rate",
    "island_rate",
];

pub const N_DP_MODES: usize = 4;
pub const DP_MODE_NAMES: [&str; N_DP_MODES] = ["dp_strict", "dp_bal", "dp_wide", "dp_rhythm"];

pub const N_DP_METRICS: usize = 14;
pub const DP_METRIC_NAMES: [&str; N_DP_METRICS] = [
    "dp_n50_gain",
    "dp_aun_gain",
    "dp_l50_comp",
    "dp_asm_lift",
    "chain_mult",
    "chain_span",
    "chain_score",
    "fork_rate",
    "fork_margin",
    "px_slope",
    "impact_eff",
    "oid_compact",
    "dt_cv",
    "relay_share",
];

pub const N_PAIRS: usize = 4;
pub const PAIR_NAMES: [&str; N_PAIRS] = ["all_bs", "agg_bs", "pas_bs", "cxl_bs"];
pub const PAIR_INDICES: [(usize, usize); N_PAIRS] = [(0, 1), (2, 3), (4, 5), (6, 7)];

pub const N_PAIR_METRICS: usize = 12;
pub const PAIR_METRIC_NAMES: [&str; N_PAIR_METRICS] = [
    "n50_amt_diff",
    "n50_amt_imb",
    "n90_amt_imb",
    "aun_amt_diff",
    "l50_mono_imb",
    "max_share_diff",
    "asm_rate_diff",
    "island_diff",
    "n50_vol_imb",
    "n50_cnt_imb",
    "fork_diff",
    "slope_net",
];

pub const N_NAIVE_METRICS: usize = 12;
pub const NAIVE_METRIC_NAMES: [&str; N_NAIVE_METRICS] = [
    "naive_big20w_buy",
    "naive_big20w_sell",
    "naive_big20w_bs",
    "naive_ord100w_buy",
    "naive_ord100w_sell",
    "naive_ord100w_bs",
    "naive_ord_amt_buy",
    "naive_ord_amt_sell",
    "naive_ord_amt_bs",
    "naive_trade_bs_imb",
    "naive_cxl_buy_rate",
    "naive_cxl_sell_rate",
];

pub const N_SUB_A: usize = N_STREAMS * N_MODES * N_WEIGHTS * N_SPEC_METRICS; // 1440
pub const N_SUB_B: usize = N_STREAMS * N_DP_MODES * N_DP_METRICS; // 448
pub const N_SUB_C: usize = N_PAIRS * N_MODES * N_PAIR_METRICS; // 240
pub const N_SUB_D: usize = N_NAIVE_METRICS; // 12
pub const PER_WIN: usize = N_SUB_A + N_SUB_B + N_SUB_C + N_SUB_D; // 2140
pub const N_RAW: usize = N_WINS * PER_WIN; // 6420

const LOCAL_LOOKBACK: usize = 24;
const N_SIZE_BINS: usize = 16;
const ANCHORS_PER_BIN: usize = 3;

#[derive(Clone, Copy)]
struct DpRegime {
    max_dt_sec: f32,
    tau_dt_sec: f32,
    min_theta: f32,
    w_oid: f32,
    w_time: f32,
    w_size: f32,
    w_price: f32,
    w_cxl: f32,
}

const REGIMES: [DpRegime; N_DP_MODES] = [
    // 1. dp_strict: 15s 短窗高精度（连号突发拆单 + 即刻撤改接力）
    DpRegime {
        max_dt_sec: 15.0,
        tau_dt_sec: 8.0,
        min_theta: 2.10,
        w_oid: 1.30,
        w_time: 1.00,
        w_size: 1.05,
        w_price: 1.15,
        w_cxl: 1.35,
    },
    // 2. dp_bal: 60s 均衡四维综合支架组装（主力基准）
    DpRegime {
        max_dt_sec: 60.0,
        tau_dt_sec: 30.0,
        min_theta: 1.45,
        w_oid: 1.00,
        w_time: 1.00,
        w_size: 1.10,
        w_price: 1.00,
        w_cxl: 1.25,
    },
    // 3. dp_wide: 180s 宽松长程跨杂单穿透组装
    DpRegime {
        max_dt_sec: 180.0,
        tau_dt_sec: 90.0,
        min_theta: 1.08,
        w_oid: 0.80,
        w_time: 0.90,
        w_size: 1.15,
        w_price: 0.90,
        w_cxl: 1.20,
    },
    // 4. dp_rhythm: 120s 定频等量机器拆单专精组装
    DpRegime {
        max_dt_sec: 120.0,
        tau_dt_sec: 60.0,
        min_theta: 1.55,
        w_oid: 0.55,
        w_time: 1.45,
        w_size: 1.50,
        w_price: 0.85,
        w_cxl: 1.10,
    },
];

/// Stage 0 规整化读段（含预对齐当时成交价的撤单记录）
#[derive(Clone, Copy, Default)]
pub struct PreppedRead {
    pub time_us: i64,
    pub raw_sec: u32,
    pub flag: i32, // 66=主买, 83=主卖, 32=撤单
    pub price: f64,
    pub volume: f64,
    pub turnover: f64,
    pub bid_order: i64,
    pub ask_order: i64,
}

/// Stage 1 物理委托单（Contig）：由同一委托号的全部成交与撤单聚合而成
#[derive(Clone, Copy, Default)]
pub struct RawContig {
    pub oid: i64,
    pub t_first_us: i64,
    pub t_last_us: i64,
    pub t_first_tr_us: i64,
    pub t_last_tr_us: i64,
    pub t_cxl_us: i64,
    pub vol_tr: f64,
    pub amt_tr: f64,
    pub vol_cxl: f64,
    pub amt_cxl_est: f64,
    pub p_first: f64,
    pub p_last: f64,
    pub p_cxl_ref: f64,
    pub log_vol_tr: f32,
    pub log_vol_tot: f32,
    pub log_vol_cxl: f32,
    pub n_tr: u32,
    pub n_agg: u32,
    pub n_cxl: u32,
}

/// 乱序回退路径节点（仅在非撤单流出现成交前先撤单导致 t_first_tr_us 乱序时触发）
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct FastNode {
    oid: i64,
    t_first_us: i64,
    t_last_us: i64,
    amt: f64,
    vol: f64,
    cnt: f64,
    px_first: f64,
    px_last: f64,
    px_vwap: f64,
    log_vol: f32,
    rare_w: f32,
    size_bin: u8,
    multi_read: u8,
    is_singleton_read: u8,
}

#[derive(Clone, Copy, Default)]
struct SpecSummary {
    vals: [f32; N_SPEC_METRICS],
    raw_n50: f64,
    raw_aun_norm: f64,
    raw_l50: f64,
}

#[derive(Clone, Copy, Default)]
struct ModeSummary {
    spec: [SpecSummary; N_WEIGHTS],
    fork_rate: f32,
    px_slope: f32,
}

/// 缓存行对齐紧凑提取节点（严格 64 字节 = 1 条 L1/L2 缓存行，零跨行裂访，消除独立端点数组）
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct ExtNode {
    oid: i64,
    t_first_us: i64,
    t_last_us: i64,
    amt: f64,
    vol: f64,
    px_first: f64,
    px_last: f64,
    cnt: u32,
    flags: u32, // bit0 = multi_read, bit1 = is_singleton_read
}

/// 单模式节点回溯元数据（打包 4 个只写字段为 12 字节连续结构，减少前向 DP 活跃写流与 TLB 压力）
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct ModeBack {
    pred: u32,
    pred_edge: f32,
    in_deg: u16,
    pred_relay: u8,
    _pad: u8,
}

/// 线程局部预分配工作区（在每次全市场计算作用域结束后自动释放，不在 worker TLS 常驻）
#[derive(Default)]
pub struct ThreadScratch {
    pub reads: Vec<PreppedRead>,
    oid_keys: Vec<u64>,
    oid_keys_tmp: Vec<u64>,
    oid_pairs: Vec<(i64, u32)>,
    buy_raw: Vec<RawContig>,
    sell_raw: Vec<RawContig>,
    contig_tmp: Vec<RawContig>,
    nodes: Vec<FastNode>,
    ext_nodes: Vec<ExtNode>,
    hot_oid: Vec<i64>,
    hot_oid_rel: Vec<i32>,
    oid_rel_ok: bool,
    hot_t_first: Vec<i64>,
    hot_t_last: Vec<i64>,
    hot_t_cxl: Vec<i64>,
    hot_px_vwap: Vec<f32>,
    hot_log_vol: Vec<f32>,
    hot_log_cxl_vol: Vec<f32>,
    hot_rare_w: Vec<f32>,
    hot_size_bin: Vec<u8>,
    tmp_f64: Vec<f64>,
    dp_m: [Vec<f32>; N_DP_MODES],
    pred_dt_m: [Vec<f32>; N_DP_MODES],
    back_m: [Vec<ModeBack>; N_DP_MODES],
    out_deg_m: [Vec<u8>; N_DP_MODES],
    has_child_m: [Vec<u8>; N_DP_MODES],
    margin_sum_m: [f64; N_DP_MODES],
    margin_cnt_m: [u32; N_DP_MODES],
    order_keys: Vec<u64>,
    order_keys_tmp: Vec<u64>,
    used: Vec<u8>,
    chain_buf: Vec<u32>,
    w_amt: Vec<f32>,
    w_vol: Vec<f32>,
    cnt_overflow: Vec<f32>,
    radix_tmp: Vec<f32>,
    spec_b_cnt: Vec<u32>,
    spec_b_sum: Vec<f64>,
    spec_b_off: Vec<u32>,
}

impl ThreadScratch {
    /// 预留常用容量的工作区，消除并发 I/O 期间早期大票触发的倍增重分配与 mmap_lock 争用
    pub fn with_initial_cap(cap_reads: usize, cap_nodes: usize) -> Self {
        let mut sc = Self::default();
        sc.reads.reserve(cap_reads);
        sc.oid_keys.reserve(cap_reads);
        sc.oid_keys_tmp.reserve(cap_reads);
        sc.buy_raw.reserve(cap_nodes);
        sc.sell_raw.reserve(cap_nodes);
        sc.contig_tmp.reserve(cap_nodes);
        sc.ext_nodes.reserve(cap_nodes);
        sc.hot_oid.reserve(cap_nodes);
        sc.hot_oid_rel.reserve(cap_nodes);
        sc.hot_t_first.reserve(cap_nodes);
        sc.hot_t_last.reserve(cap_nodes);
        sc.hot_t_cxl.reserve(cap_nodes);
        sc.hot_px_vwap.reserve(cap_nodes);
        sc.hot_log_vol.reserve(cap_nodes);
        sc.hot_log_cxl_vol.reserve(cap_nodes);
        sc.hot_rare_w.reserve(cap_nodes);
        sc.hot_size_bin.reserve(cap_nodes);
        sc.tmp_f64.reserve(1024);
        for dm in 0..N_DP_MODES {
            sc.dp_m[dm].reserve(cap_nodes);
            sc.pred_dt_m[dm].reserve(cap_nodes);
            sc.back_m[dm].reserve(cap_nodes);
            sc.out_deg_m[dm].reserve(cap_nodes);
            sc.has_child_m[dm].reserve(cap_nodes);
        }
        sc.order_keys.reserve(cap_nodes + 1);
        sc.order_keys_tmp.reserve(cap_nodes + 1);
        sc.used.reserve(cap_nodes);
        sc.chain_buf.reserve(64);
        sc.w_amt.reserve(cap_nodes);
        sc.w_vol.reserve(cap_nodes);
        sc.radix_tmp.reserve(cap_nodes);
        sc.spec_b_cnt.resize(SPEC_NB, 0);
        sc.spec_b_sum.resize(SPEC_NB, 0.0);
        sc.spec_b_off.resize(SPEC_NB, u32::MAX);
        sc
    }
}

#[inline]
fn lot_bin(vol: f64) -> usize {
    // 股数模版分桶（精确分离 100股散户一手党 与 各级机构标准拆单手数）
    if vol <= 105.0 {
        0
    } else if vol <= 205.0 {
        1
    } else if vol <= 305.0 {
        2
    } else if vol <= 505.0 {
        3
    } else if vol <= 805.0 {
        4
    } else if vol <= 1005.0 {
        5
    } else if vol <= 1505.0 {
        6
    } else if vol <= 2005.0 {
        7
    } else if vol <= 3005.0 {
        8
    } else if vol <= 5005.0 {
        9
    } else if vol <= 8005.0 {
        10
    } else if vol <= 10005.0 {
        11
    } else if vol <= 20005.0 {
        12
    } else if vol <= 50005.0 {
        13
    } else if vol <= 100005.0 {
        14
    } else {
        15
    }
}

/// Stage 0 预处理：确保按微秒时间升序（并用 index 稳定破平局），为每条撤单赋予当时最新成交价，返回有效成交笔数
pub fn prep_day_reads(mut raw: Vec<TradeRecord>, out: &mut Vec<PreppedRead>) -> u32 {
    out.clear();
    if raw.is_empty() {
        return 0;
    }
    if !raw
        .windows(2)
        .all(|w| (w[0].time_us, w[0].index) <= (w[1].time_us, w[1].index))
    {
        raw.sort_unstable_by_key(|r| (r.time_us, r.index));
    }
    let first_px = raw
        .iter()
        .find(|r| (r.flag == 66 || r.flag == 83) && r.price > 0.0)
        .map(|r| r.price)
        .unwrap_or(0.0);
    if first_px <= 0.0 {
        return 0;
    }
    out.reserve(raw.len());
    let mut cur_px = first_px;
    let mut n_tr = 0u32;
    for r in raw {
        if (r.flag == 66 || r.flag == 83) && r.price > 0.0 && r.volume > 0.0 && r.turnover > 0.0 {
            cur_px = r.price;
            n_tr += 1;
            out.push(PreppedRead {
                time_us: r.time_us,
                raw_sec: r.raw_sec,
                flag: r.flag,
                price: r.price,
                volume: r.volume,
                turnover: r.turnover,
                bid_order: r.bid_order,
                ask_order: r.ask_order,
            });
        } else if r.flag == 32 && r.volume > 0.0 && (r.bid_order > 0 || r.ask_order > 0) {
            out.push(PreppedRead {
                time_us: r.time_us,
                raw_sec: r.raw_sec,
                flag: 32,
                price: cur_px,
                volume: r.volume,
                turnover: r.volume * cur_px,
                bid_order: r.bid_order,
                ask_order: r.ask_order,
            });
        }
    }
    n_tr
}

const LN_F32_LUT_LEN: usize = 16384;
const LN_F64_LUT_LEN: usize = 64;

#[cold]
#[inline(never)]
fn ln_f32_cold(k: i64) -> f32 {
    (k.max(1) as f32).ln()
}

#[inline(always)]
fn get_ln_f32_lut() -> &'static [f32; LN_F32_LUT_LEN] {
    static LUT: OnceLock<Box<[f32; LN_F32_LUT_LEN]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; LN_F32_LUT_LEN];
        for i in 1..LN_F32_LUT_LEN {
            v[i] = (i as f32).ln();
        }
        v.into_boxed_slice().try_into().unwrap()
    })
}

#[inline(always)]
fn ln_f32_with_lut(lut: &[f32; LN_F32_LUT_LEN], k: i64) -> f32 {
    if (k as u64) < (LN_F32_LUT_LEN as u64) && k >= 1 {
        lut[k as usize]
    } else {
        ln_f32_cold(k)
    }
}

#[cold]
#[inline(never)]
fn ln_f64_cold(k: u32) -> f64 {
    (k as f64).ln()
}

#[inline(always)]
fn get_ln_f64_lut() -> &'static [f64; LN_F64_LUT_LEN] {
    static LUT: OnceLock<[f64; LN_F64_LUT_LEN]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut a = [0.0f64; LN_F64_LUT_LEN];
        for i in 1..LN_F64_LUT_LEN {
            a[i] = (i as f64).ln();
        }
        a
    })
}

#[inline(always)]
fn ln_f64_with_lut(lut: &[f64; LN_F64_LUT_LEN], k: u32) -> f64 {
    if (k as usize) < LN_F64_LUT_LEN && k >= 1 {
        lut[k as usize]
    } else {
        ln_f64_cold(k)
    }
}

const LN_LOT100_LUT_LEN: usize = 16384;

#[cold]
#[inline(never)]
fn ln_vol_f32_cold(v: f64) -> f32 {
    (v as f32).ln()
}

#[inline(always)]
fn get_ln_lot100_lut() -> &'static [f32; LN_LOT100_LUT_LEN] {
    static LUT: OnceLock<Box<[f32; LN_LOT100_LUT_LEN]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; LN_LOT100_LUT_LEN];
        for i in 1..LN_LOT100_LUT_LEN {
            v[i] = ((i * 100) as f32).ln();
        }
        v.into_boxed_slice().try_into().unwrap()
    })
}

#[inline(always)]
fn ln_vol_f32_with_lut(lut: &[f32; LN_LOT100_LUT_LEN], vol: f64) -> f32 {
    let vi = vol as u64;
    if (vi as f64) == vol && vi > 0 {
        let q = vi / 100;
        if q * 100 == vi && (q as usize) < LN_LOT100_LUT_LEN {
            return lut[q as usize];
        }
    }
    ln_vol_f32_cold(vol)
}

/// 针对 `((oid as u64) << 32) | (i as u64)` 的稳定基数排序（低 32 位天然升序，仅排高 32 位 oid，2~3 趟线性扫描）
fn radix_sort_oid_keys_u64(keys: &mut Vec<u64>, tmp: &mut Vec<u64>, max_oid: u32) {
    let n = keys.len();
    if n < 256 {
        keys.sort_unstable();
        return;
    }
    tmp.resize(n, 0);
    let need_p2 = max_oid >= (1u32 << 22);
    let mut cnt0 = [0u32; 2048];
    let mut cnt1 = [0u32; 2048];
    let mut cnt2 = [0u32; 1024];
    for &k in keys.iter() {
        let hi = (k >> 32) as usize;
        cnt0[hi & 0x7FF] += 1;
        cnt1[(hi >> 11) & 0x7FF] += 1;
        if need_p2 {
            cnt2[hi >> 22] += 1;
        }
    }
    let mut acc = 0u32;
    for c in cnt0.iter_mut() {
        let t = *c;
        *c = acc;
        acc += t;
    }
    for &k in keys.iter() {
        let b = ((k >> 32) as usize) & 0x7FF;
        let p = cnt0[b] as usize;
        tmp[p] = k;
        cnt0[b] = (p + 1) as u32;
    }

    acc = 0;
    for c in cnt1.iter_mut() {
        let t = *c;
        *c = acc;
        acc += t;
    }
    for &k in tmp.iter() {
        let b = ((k >> 43) as usize) & 0x7FF;
        let p = cnt1[b] as usize;
        keys[p] = k;
        cnt1[b] = (p + 1) as u32;
    }

    if need_p2 {
        acc = 0;
        for c in cnt2.iter_mut() {
            let t = *c;
            *c = acc;
            acc += t;
        }
        for &k in keys.iter() {
            let b = (k >> 54) as usize;
            let p = cnt2[b] as usize;
            tmp[p] = k;
            cnt2[b] = (p + 1) as u32;
        }
        std::mem::swap(keys, tmp);
    }
}

/// Stage 1 精确重叠聚合：按委托号基数排序后单趟顺序扫描生成 RawContig（零 HashMap、100% 逐位确定）
fn build_side_raw_contigs(
    reads: &[PreppedRead],
    is_buy: bool,
    include_cxl: bool,
    keys_u64: &mut Vec<u64>,
    keys_tmp: &mut Vec<u64>,
    pairs_fallback: &mut Vec<(i64, u32)>,
    contig_tmp: &mut Vec<RawContig>,
    out: &mut Vec<RawContig>,
) {
    keys_u64.clear();
    pairs_fallback.clear();
    out.clear();
    let agg_flag = if is_buy { 66 } else { 83 };
    let lot_lut = get_ln_lot100_lut();
    let mut min_t = i64::MAX;
    let mut max_t = i64::MIN;

    let mut use_u32_fast = reads.len() < (u32::MAX as usize);
    let mut max_oid_u32 = 0u32;
    if use_u32_fast {
        keys_u64.reserve(reads.len());
        for i in 0..reads.len() {
            let r = &reads[i];
            if r.flag == 32 && !include_cxl {
                continue;
            }
            let oid = if is_buy { r.bid_order } else { r.ask_order };
            if oid > 0 {
                if oid >= (u32::MAX as i64) {
                    use_u32_fast = false;
                    keys_u64.clear();
                    break;
                }
                let ou = oid as u32;
                if ou > max_oid_u32 {
                    max_oid_u32 = ou;
                }
                keys_u64.push(((ou as u64) << 32) | (i as u64));
            }
        }
    }

    if use_u32_fast {
        if keys_u64.is_empty() {
            return;
        }
        radix_sort_oid_keys_u64(keys_u64, keys_tmp, max_oid_u32);
        let n = keys_u64.len();
        out.reserve(n / 2 + 1);
        let mut s = 0usize;
        while s < n {
            let oid_u32 = (keys_u64[s] >> 32) as u32;
            let mut e = s + 1;
            while e < n && ((keys_u64[e] >> 32) as u32) == oid_u32 {
                e += 1;
            }
            let mut c = RawContig {
                oid: oid_u32 as i64,
                t_first_us: i64::MAX,
                t_last_us: i64::MIN,
                t_first_tr_us: i64::MAX,
                t_last_tr_us: i64::MIN,
                ..Default::default()
            };
            for k in s..e {
                let r = &reads[(keys_u64[k] as u32) as usize];
                if r.time_us < c.t_first_us {
                    c.t_first_us = r.time_us;
                }
                if r.time_us > c.t_last_us {
                    c.t_last_us = r.time_us;
                }
                if r.flag == 32 {
                    c.vol_cxl += r.volume;
                    c.amt_cxl_est += r.turnover;
                    c.t_cxl_us = r.time_us;
                    c.p_cxl_ref = r.price;
                    c.n_cxl += 1;
                } else {
                    if r.time_us < c.t_first_tr_us {
                        c.t_first_tr_us = r.time_us;
                    }
                    if r.time_us > c.t_last_tr_us {
                        c.t_last_tr_us = r.time_us;
                    }
                    if c.n_tr == 0 {
                        c.p_first = r.price;
                    }
                    c.p_last = r.price;
                    c.vol_tr += r.volume;
                    c.amt_tr += r.turnover;
                    c.n_tr += 1;
                    if r.flag == agg_flag {
                        c.n_agg += 1;
                    }
                }
            }
            if c.n_tr == 0 {
                c.p_first = c.p_cxl_ref;
                c.p_last = c.p_cxl_ref;
            }
            if c.vol_cxl == 0.0 && c.vol_tr > 0.0 {
                let lv = ln_vol_f32_with_lut(lot_lut, c.vol_tr);
                c.log_vol_tr = lv;
                c.log_vol_tot = lv;
                c.log_vol_cxl = -1e9;
            } else if c.vol_tr == 0.0 && c.vol_cxl > 0.0 {
                let lv = ln_vol_f32_with_lut(lot_lut, c.vol_cxl);
                c.log_vol_tr = -1e9;
                c.log_vol_tot = lv;
                c.log_vol_cxl = lv;
            } else {
                c.log_vol_tr = if c.vol_tr > 0.0 {
                    ln_vol_f32_with_lut(lot_lut, c.vol_tr)
                } else {
                    -1e9
                };
                c.log_vol_tot = ln_vol_f32_with_lut(lot_lut, (c.vol_tr + c.vol_cxl).max(1e-9));
                c.log_vol_cxl = if c.vol_cxl > 0.0 {
                    ln_vol_f32_with_lut(lot_lut, c.vol_cxl)
                } else {
                    -1e9
                };
            }
            if c.t_first_us < min_t {
                min_t = c.t_first_us;
            }
            if c.t_first_us > max_t {
                max_t = c.t_first_us;
            }
            out.push(c);
            s = e;
        }
    } else {
        for i in 0..reads.len() {
            let r = &reads[i];
            if r.flag == 32 && !include_cxl {
                continue;
            }
            let oid = if is_buy { r.bid_order } else { r.ask_order };
            if oid > 0 {
                pairs_fallback.push((oid, i as u32));
            }
        }
        if pairs_fallback.is_empty() {
            return;
        }
        pairs_fallback.sort_unstable_by_key(|&(oid, idx)| (oid, idx));
        let n = pairs_fallback.len();
        let mut s = 0usize;
        while s < n {
            let oid = pairs_fallback[s].0;
            let mut e = s + 1;
            while e < n && pairs_fallback[e].0 == oid {
                e += 1;
            }
            let mut c = RawContig {
                oid,
                t_first_us: i64::MAX,
                t_last_us: i64::MIN,
                t_first_tr_us: i64::MAX,
                t_last_tr_us: i64::MIN,
                ..Default::default()
            };
            for k in s..e {
                let r = &reads[pairs_fallback[k].1 as usize];
                if r.time_us < c.t_first_us {
                    c.t_first_us = r.time_us;
                }
                if r.time_us > c.t_last_us {
                    c.t_last_us = r.time_us;
                }
                if r.flag == 32 {
                    c.vol_cxl += r.volume;
                    c.amt_cxl_est += r.turnover;
                    c.t_cxl_us = r.time_us;
                    c.p_cxl_ref = r.price;
                    c.n_cxl += 1;
                } else {
                    if r.time_us < c.t_first_tr_us {
                        c.t_first_tr_us = r.time_us;
                    }
                    if r.time_us > c.t_last_tr_us {
                        c.t_last_tr_us = r.time_us;
                    }
                    if c.n_tr == 0 {
                        c.p_first = r.price;
                    }
                    c.p_last = r.price;
                    c.vol_tr += r.volume;
                    c.amt_tr += r.turnover;
                    c.n_tr += 1;
                    if r.flag == agg_flag {
                        c.n_agg += 1;
                    }
                }
            }
            if c.n_tr == 0 {
                c.p_first = c.p_cxl_ref;
                c.p_last = c.p_cxl_ref;
            }
            if c.vol_cxl == 0.0 && c.vol_tr > 0.0 {
                let lv = ln_vol_f32_with_lut(lot_lut, c.vol_tr);
                c.log_vol_tr = lv;
                c.log_vol_tot = lv;
                c.log_vol_cxl = -1e9;
            } else if c.vol_tr == 0.0 && c.vol_cxl > 0.0 {
                let lv = ln_vol_f32_with_lut(lot_lut, c.vol_cxl);
                c.log_vol_tr = -1e9;
                c.log_vol_tot = lv;
                c.log_vol_cxl = lv;
            } else {
                c.log_vol_tr = if c.vol_tr > 0.0 {
                    ln_vol_f32_with_lut(lot_lut, c.vol_tr)
                } else {
                    -1e9
                };
                c.log_vol_tot = ln_vol_f32_with_lut(lot_lut, (c.vol_tr + c.vol_cxl).max(1e-9));
                c.log_vol_cxl = if c.vol_cxl > 0.0 {
                    ln_vol_f32_with_lut(lot_lut, c.vol_cxl)
                } else {
                    -1e9
                };
            }
            if c.t_first_us < min_t {
                min_t = c.t_first_us;
            }
            if c.t_first_us > max_t {
                max_t = c.t_first_us;
            }
            out.push(c);
            s = e;
        }
    }
    // 按首次出现微秒时间与委托号升序排列（out 当前已严格按 oid 升序，用紧凑 u64 键排索引避免搬运 136B 结构体）
    let m = out.len();
    if m >= 64 && m < (1 << 24) && max_t >= min_t && (max_t - min_t) < (1i64 << 39) {
        keys_u64.clear();
        keys_u64.reserve(m);
        for (idx, c) in out.iter().enumerate() {
            keys_u64.push((((c.t_first_us - min_t) as u64) << 24) | (idx as u64));
        }
        keys_u64.sort_unstable();
        contig_tmp.clear();
        contig_tmp.reserve(m);
        for &k in keys_u64.iter() {
            contig_tmp.push(out[(k & 0xFF_FFFF) as usize]);
        }
        std::mem::swap(out, contig_tmp);
    } else {
        out.sort_unstable_by_key(|c| (c.t_first_us, c.oid));
    }
}

/// 乱序回退路径：按 `(t_first_tr_us, oid)` 重排非撤单通道节点（保证与原版 100% 逐位一致）
fn prepare_stream_nodes(raw: &[RawContig], mode_kind: u8, nodes: &mut Vec<FastNode>) {
    // mode_kind: 0=all_traded, 1=agg_traded, 2=pas_traded
    nodes.clear();
    nodes.reserve(raw.len());
    let mut bin_counts = [0u32; N_SIZE_BINS];
    let mut is_sorted = true;
    let mut prev_t0 = i64::MIN;
    let mut prev_oid = i64::MIN;
    for c in raw {
        let keep = match mode_kind {
            0 => c.n_tr > 0,
            1 => c.n_tr > 0 && c.n_agg > 0,
            _ => c.n_tr > 0 && c.n_agg == 0,
        };
        if !keep {
            continue;
        }
        let (vol, amt, cnt, log_v) = (c.vol_tr, c.amt_tr, c.n_tr as f64, c.log_vol_tr);
        if vol <= 0.0 || amt <= 0.0 {
            continue;
        }
        let px_vwap = amt / vol;
        let sb = lot_bin(vol);
        bin_counts[sb] += 1;
        let (t0_u, t1_u) = (c.t_first_tr_us, c.t_last_tr_us);
        if t0_u < prev_t0 || (t0_u == prev_t0 && c.oid < prev_oid) {
            is_sorted = false;
        }
        prev_t0 = t0_u;
        prev_oid = c.oid;
        let n_reads_eff = c.n_tr;
        nodes.push(FastNode {
            oid: c.oid,
            t_first_us: t0_u,
            t_last_us: t1_u,
            amt,
            vol,
            cnt,
            px_first: c.p_first,
            px_last: c.p_last,
            px_vwap,
            log_vol: log_v,
            rare_w: 1.0,
            size_bin: sb as u8,
            multi_read: u8::from(n_reads_eff >= 2),
            is_singleton_read: u8::from(n_reads_eff == 1),
        });
    }
    let total = nodes.len() as f32;
    if total > 0.0 {
        let mut bin_rare = [1.0f32; N_SIZE_BINS];
        for b in 0..N_SIZE_BINS {
            let p = ((bin_counts[b] as f32) + 1.0) / (total + N_SIZE_BINS as f32);
            // 自信息稀有度权重：高频散户 100 股若占 40% 则权重压低至 ~0.25，防一手党杂单误连；稀有整百大单权重升至 ~1.45
            let mut rw = (-p.ln() / 2.2).clamp(0.18, 1.55);
            if b == 0 {
                rw *= 0.45;
            }
            bin_rare[b] = rw;
        }
        for nd in nodes.iter_mut() {
            nd.rare_w = bin_rare[nd.size_bin as usize];
        }
        if !is_sorted {
            nodes.sort_unstable_by_key(|nd| (nd.t_first_us, nd.oid));
        }
    }
}

/// 热路径零拷贝通道构建：直接填充 SoA（前向 DP）+ 40B ExtNode（Stage1/回溯）+ 24B ExtEnd（首尾端点），跳过 104B FastNode 中转
fn prepare_stream_soa(raw: &[RawContig], mode_kind: u8, sc: &mut ThreadScratch) -> usize {
    let cap = raw.len();
    sc.hot_oid.clear();
    sc.hot_t_first.clear();
    sc.hot_t_last.clear();
    sc.hot_px_vwap.clear();
    sc.hot_log_vol.clear();
    sc.hot_rare_w.clear();
    sc.hot_size_bin.clear();
    sc.ext_nodes.clear();

    sc.hot_oid.reserve(cap);
    sc.hot_t_first.reserve(cap);
    sc.hot_t_last.reserve(cap);
    sc.hot_px_vwap.reserve(cap);
    sc.hot_log_vol.reserve(cap);
    sc.hot_rare_w.reserve(cap);
    sc.hot_size_bin.reserve(cap);
    sc.ext_nodes.reserve(cap);
    if mode_kind == 3 {
        sc.hot_t_cxl.clear();
        sc.hot_log_cxl_vol.clear();
        sc.hot_t_cxl.reserve(cap);
        sc.hot_log_cxl_vol.reserve(cap);
    }

    let mut bin_counts = [0u32; N_SIZE_BINS];
    let mut is_sorted = true;
    let mut prev_t0 = i64::MIN;
    let mut prev_oid = i64::MIN;
    let mut min_oid = i64::MAX;
    let mut max_oid = i64::MIN;

    let p_oid = sc.hot_oid.as_mut_ptr();
    let p_tf = sc.hot_t_first.as_mut_ptr();
    let p_tl = sc.hot_t_last.as_mut_ptr();
    let p_px = sc.hot_px_vwap.as_mut_ptr();
    let p_lv = sc.hot_log_vol.as_mut_ptr();
    let p_sb = sc.hot_size_bin.as_mut_ptr();
    let p_tc = sc.hot_t_cxl.as_mut_ptr();
    let p_lcv = sc.hot_log_cxl_vol.as_mut_ptr();
    let p_ext = sc.ext_nodes.as_mut_ptr();
    let mut m = 0usize;

    for c in raw {
        let keep = match mode_kind {
            0 => c.n_tr > 0,
            1 => c.n_tr > 0 && c.n_agg > 0,
            2 => c.n_tr > 0 && c.n_agg == 0,
            _ => c.n_tr > 0 || c.n_cxl > 0,
        };
        if !keep {
            continue;
        }
        let (vol, amt, n_reads_eff, log_v, log_cxl) = if mode_kind == 3 {
            (
                c.vol_tr + c.vol_cxl,
                c.amt_tr + c.amt_cxl_est,
                c.n_tr + c.n_cxl,
                c.log_vol_tot,
                c.log_vol_cxl,
            )
        } else {
            (c.vol_tr, c.amt_tr, c.n_tr, c.log_vol_tr, -1e9)
        };
        if vol <= 0.0 || amt <= 0.0 {
            continue;
        }
        let px_vwap = (amt / vol) as f32;
        let sb = lot_bin(vol);
        bin_counts[sb] += 1;
        let (t0_u, t1_u) = if mode_kind == 3 {
            (c.t_first_us, c.t_last_us)
        } else {
            (c.t_first_tr_us, c.t_last_tr_us)
        };
        if mode_kind != 3 {
            if t0_u < prev_t0 || (t0_u == prev_t0 && c.oid < prev_oid) {
                is_sorted = false;
            }
            prev_t0 = t0_u;
            prev_oid = c.oid;
        }
        if c.oid < min_oid {
            min_oid = c.oid;
        }
        if c.oid > max_oid {
            max_oid = c.oid;
        }
        let flags = u32::from(n_reads_eff >= 2) | (u32::from(n_reads_eff == 1) << 1);
        unsafe {
            *p_oid.add(m) = c.oid;
            *p_tf.add(m) = t0_u;
            *p_tl.add(m) = t1_u;
            *p_px.add(m) = px_vwap;
            *p_lv.add(m) = log_v;
            *p_sb.add(m) = sb as u8;
            if mode_kind == 3 {
                *p_tc.add(m) = if c.n_cxl > 0 && c.t_cxl_us > 0 { c.t_cxl_us } else { 0 };
                *p_lcv.add(m) = log_cxl;
            }
            *p_ext.add(m) = ExtNode {
                oid: c.oid,
                t_first_us: t0_u,
                t_last_us: t1_u,
                amt,
                vol,
                px_first: c.p_first,
                px_last: c.p_last,
                cnt: n_reads_eff,
                flags,
            };
        }
        m += 1;
    }

    unsafe {
        sc.hot_oid.set_len(m);
        sc.hot_t_first.set_len(m);
        sc.hot_t_last.set_len(m);
        sc.hot_px_vwap.set_len(m);
        sc.hot_log_vol.set_len(m);
        sc.hot_size_bin.set_len(m);
        sc.ext_nodes.set_len(m);
        if mode_kind == 3 {
            sc.hot_t_cxl.set_len(m);
            sc.hot_log_cxl_vol.set_len(m);
        }
    }

    if m == 0 {
        return 0;
    }

    if mode_kind != 3 && !is_sorted {
        // 极罕见乱序回退：走原版排序路径再写入 SoA，保证 100% 逐位一致
        let mut nodes = std::mem::take(&mut sc.nodes);
        prepare_stream_nodes(raw, mode_kind, &mut nodes);
        let nm = nodes.len();
        sc.hot_oid.clear();
        sc.hot_t_first.clear();
        sc.hot_t_last.clear();
        sc.hot_px_vwap.clear();
        sc.hot_log_vol.clear();
        sc.hot_rare_w.clear();
        sc.hot_size_bin.clear();
        sc.ext_nodes.clear();
        for nd in &nodes {
            sc.hot_oid.push(nd.oid);
            sc.hot_t_first.push(nd.t_first_us);
            sc.hot_t_last.push(nd.t_last_us);
            sc.hot_px_vwap.push(nd.px_vwap as f32);
            sc.hot_log_vol.push(nd.log_vol);
            sc.hot_rare_w.push(nd.rare_w);
            sc.hot_size_bin.push(nd.size_bin);
            let flags = u32::from(nd.multi_read != 0) | (u32::from(nd.is_singleton_read != 0) << 1);
            sc.ext_nodes.push(ExtNode {
                oid: nd.oid,
                t_first_us: nd.t_first_us,
                t_last_us: nd.t_last_us,
                amt: nd.amt,
                vol: nd.vol,
                px_first: nd.px_first,
                px_last: nd.px_last,
                cnt: nd.cnt as u32,
                flags,
            });
        }
        sc.nodes = nodes;
        sc.oid_rel_ok = false;
        return nm;
    }

    let total = m as f32;
    let mut bin_rare = [1.0f32; N_SIZE_BINS];
    for b in 0..N_SIZE_BINS {
        let p = ((bin_counts[b] as f32) + 1.0) / (total + N_SIZE_BINS as f32);
        let mut rw = (-p.ln() / 2.2).clamp(0.18, 1.55);
        if b == 0 {
            rw *= 0.45;
        }
        bin_rare[b] = rw;
    }
    let p_rw = sc.hot_rare_w.as_mut_ptr();
    for i in 0..m {
        unsafe {
            *p_rw.add(i) = bin_rare[*sc.hot_size_bin.get_unchecked(i) as usize];
        }
    }
    unsafe {
        sc.hot_rare_w.set_len(m);
    }
    sc.hot_oid_rel.clear();
    if max_oid >= min_oid && (max_oid - min_oid) <= 1_000_000_000 {
        sc.hot_oid_rel.reserve(m);
        let p_rel = sc.hot_oid_rel.as_mut_ptr();
        for i in 0..m {
            unsafe {
                *p_rel.add(i) = (*sc.hot_oid.get_unchecked(i) - min_oid) as i32;
            }
        }
        unsafe {
            sc.hot_oid_rel.set_len(m);
        }
        sc.oid_rel_ok = true;
    } else {
        sc.oid_rel_ok = false;
    }
    m
}

/// 基于 SoA 热数组计算相邻委托号典型步长与有效价格跳档（与 calibrate_stream_scales 逐位一致）
fn calibrate_stream_scales_soa(hot_oid: &[i64], ext_nodes: &[ExtNode], tmp: &mut Vec<f64>) -> (f32, f32) {
    let m = hot_oid.len();
    if m < 3 {
        return (100.0, 0.01);
    }
    tmp.clear();
    let step = (m / 512).max(1);
    let mut i = 1usize;
    while i < m {
        let doid = hot_oid[i] - hot_oid[i - 1];
        if doid > 0 {
            tmp.push(doid as f64);
        }
        i += step;
    }
    let n = tmp.len();
    let med_doid = if n >= 2 {
        let mid = n / 2;
        tmp.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let hi = tmp[mid];
        let med = if n % 2 == 1 {
            hi
        } else {
            let lo = tmp[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            0.5 * (lo + hi)
        };
        if med.is_finite() {
            med.max(10.0) as f32
        } else {
            200.0
        }
    } else {
        200.0
    };
    let mid_nd = &ext_nodes[m / 2];
    let mid_px = mid_nd.amt / mid_nd.vol;
    let eff_tick = (mid_px * 0.0003).max(0.01) as f32;
    (med_doid, eff_tick)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_and_update_scalar<const IS_CXL: bool, const IS_LOCAL: bool>(
    i: usize,
    nj_oid: i64,
    nj_t_first: i64,
    nj_px: f32,
    nj_lv: f32,
    nj_rw: f32,
    hot_oid: &[i64],
    hot_t_first: &[i64],
    hot_t_last: &[i64],
    hot_t_cxl: &[i64],
    hot_px: &[f32],
    hot_lv: &[f32],
    hot_lcv: &[f32],
    hot_rw: &[f32],
    inv_med_doid: f32,
    inv_tick: f32,
    inv_tau: &[f32; N_DP_MODES],
    pred_dt_m: &[Vec<f32>; N_DP_MODES],
    dp_m: &[Vec<f32>; N_DP_MODES],
    out_deg_m: &mut [Vec<u8>; N_DP_MODES],
    best_dp: &mut [f32; N_DP_MODES],
    best_p: &mut [u32; N_DP_MODES],
    best_e: &mut [f32; N_DP_MODES],
    sec_e: &mut [f32; N_DP_MODES],
    best_dt: &mut [f32; N_DP_MODES],
    best_rel: &mut [u8; N_DP_MODES],
    in_d: &mut [u16; N_DP_MODES],
) {
    let doid = nj_oid - hot_oid[i];
    if doid <= 0 {
        return;
    }
    let dt_sec = ((nj_t_first - hot_t_first[i]) as f32) * 1e-6;
    if dt_sec < 0.0 || dt_sec > 180.0 {
        return;
    }

    let doid_f = doid as f32;
    let r_oid = doid_f * inv_med_doid;
    let e_oid = if doid <= 12 && dt_sec <= 1.2 {
        1.25 - 0.03 * doid_f
    } else if r_oid <= 2.5 {
        0.85 - 0.26 * r_oid
    } else {
        let excess = r_oid - 2.5;
        0.20 - 0.85 * (excess / (4.0 + excess))
    };

    let overlap_sec = ((hot_t_last[i] - nj_t_first) as f32) * 1e-6;
    let overlap_pen = if overlap_sec > 2.0 && dt_sec > 0.5 {
        (0.12 * overlap_sec).min(0.65)
    } else {
        0.0
    };

    let dv = (nj_lv - hot_lv[i]).abs();
    let rare = 0.5 * (hot_rw[i] + nj_rw);
    let e_size = if dv < 0.04 {
        1.15 * rare
    } else if dv < 0.25 {
        (0.90 - 2.2 * dv) * rare
    } else {
        -0.55 * (dv - 0.25).min(1.6)
    };

    let step_ticks = (nj_px - hot_px[i]) * inv_tick;
    let e_price = if step_ticks.abs() <= 0.6 {
        0.72
    } else if step_ticks > 0.6 && step_ticks <= 5.5 {
        0.84 - 0.09 * (step_ticks - 1.0).max(0.0)
    } else if step_ticks >= -2.5 && step_ticks < -0.6 {
        0.22
    } else {
        -0.22 * (step_ticks.abs() - 5.0).min(5.0)
    };

    let mut e_cxl = 0.0f32;
    let mut rel_u8 = 0u8;
    if IS_CXL {
        let ni_t_cxl = hot_t_cxl[i];
        if ni_t_cxl > 0 {
            let dt_after_cxl = ((nj_t_first - ni_t_cxl) as f32) * 1e-6;
            if dt_after_cxl >= -0.05 && dt_after_cxl <= 15.0 {
                let dv_rem = (nj_lv - hot_lcv[i]).abs();
                let best_dv = dv_rem.min(dv);
                if best_dv < 0.35 && step_ticks >= -0.3 && step_ticks <= 8.0 {
                    let time_tight = 1.0 - (dt_after_cxl.max(0.0) / 15.0);
                    let step_bonus = if step_ticks >= 0.5 { 0.45 } else { 0.20 };
                    e_cxl = 0.85 + 0.55 * time_tight + step_bonus - 1.2 * best_dv;
                    rel_u8 = u8::from(e_cxl > 0.55);
                }
            }
        }
    }

    let dm_start = if IS_LOCAL { 0 } else { 1 };
    for dm in dm_start..N_DP_MODES {
        let reg = &REGIMES[dm];
        if dt_sec > reg.max_dt_sec {
            continue;
        }
        let mut e_time = 0.45 - dt_sec * inv_tau[dm] - overlap_pen;
        let p_dt = pred_dt_m[dm][i];
        if p_dt >= 0.15 && dt_sec >= 0.15 {
            let max_dt = p_dt.max(dt_sec);
            let abs_diff = (dt_sec - p_dt).abs();
            if abs_diff < 0.300001 * max_dt {
                let rel_err = abs_diff / max_dt;
                if rel_err < 0.30 {
                    e_time += 1.05 * (1.0 - rel_err / 0.30);
                }
            }
        }
        let mut e_score = reg.w_oid * e_oid
            + reg.w_time * e_time
            + reg.w_size * e_size
            + reg.w_price * e_price;
        if IS_CXL {
            e_score += reg.w_cxl * e_cxl;
        }
        if e_score > reg.min_theta {
            in_d[dm] = in_d[dm].saturating_add(1);
            out_deg_m[dm][i] = out_deg_m[dm][i].saturating_add(1);
            if e_score > best_e[dm] {
                sec_e[dm] = best_e[dm];
                best_e[dm] = e_score;
            } else if e_score > sec_e[dm] {
                sec_e[dm] = e_score;
            }
            let cand_dp = dp_m[dm][i] + e_score;
            if cand_dp > best_dp[dm]
                || ((cand_dp - best_dp[dm]).abs() < 1e-6
                    && best_p[dm] != u32::MAX
                    && i > best_p[dm] as usize)
            {
                best_dp[dm] = cand_dp;
                best_p[dm] = i as u32;
                best_dt[dm] = dt_sec;
                best_rel[dm] = rel_u8;
            }
        }
    }
}

const ANC_SLOTS: usize = N_SIZE_BINS * ANCHORS_PER_BIN + 16; // 48 + 16 = 64

/// L1 驻留平坦 SoA 长程锚点表（16 桶 × 3 槽位连续排布，支持相邻 3 桶 9 槽直接 8+1 路向量加载，零指针收集与零标量打包）
#[repr(align(64))]
struct AnchorSoA {
    idx: [u32; ANC_SLOTS],
    oid_rel: [i32; ANC_SLOTS],
    t_first: [i64; ANC_SLOTS],
    t_last: [i64; ANC_SLOTS],
    t_cxl: [i64; ANC_SLOTS],
    px: [f32; ANC_SLOTS],
    lv: [f32; ANC_SLOTS],
    lcv: [f32; ANC_SLOTS],
    rw: [f32; ANC_SLOTS],
    p_dt: [[f32; ANC_SLOTS]; 3], // modes 1, 2, 3
    dp: [[f32; ANC_SLOTS]; 3],   // modes 1, 2, 3
}

impl AnchorSoA {
    #[inline]
    fn new() -> Self {
        Self {
            idx: [u32::MAX; ANC_SLOTS],
            oid_rel: [0; ANC_SLOTS],
            t_first: [0; ANC_SLOTS],
            t_last: [0; ANC_SLOTS],
            t_cxl: [0; ANC_SLOTS],
            px: [0.0; ANC_SLOTS],
            lv: [0.0; ANC_SLOTS],
            lcv: [0.0; ANC_SLOTS],
            rw: [0.0; ANC_SLOTS],
            p_dt: [[-1.0; ANC_SLOTS]; 3],
            dp: [[0.0; ANC_SLOTS]; 3],
        }
    }
}

/// 单个 SoA 槽位长程锚点评估（用于第 9 槽位或非 AVX-512 回退，含精确节奏上界剪枝）
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_long_soa_one<const IS_CXL: bool>(
    slot: usize,
    anc: &AnchorSoA,
    nj_oid_rel: i32,
    nj_t_first: i64,
    nj_px: f32,
    nj_lv: f32,
    nj_rw: f32,
    inv_med_doid: f32,
    inv_tick: f32,
    inv_tau: &[f32; N_DP_MODES],
    out_deg_m: &mut [Vec<u8>; N_DP_MODES],
    best_dp: &mut [f32; N_DP_MODES],
    best_p: &mut [u32; N_DP_MODES],
    best_e: &mut [f32; N_DP_MODES],
    sec_e: &mut [f32; N_DP_MODES],
    best_dt: &mut [f32; N_DP_MODES],
    best_rel: &mut [u8; N_DP_MODES],
    in_d: &mut [u16; N_DP_MODES],
) {
    let doid = nj_oid_rel - anc.oid_rel[slot];
    if doid <= 0 {
        return;
    }
    let dt_sec = ((nj_t_first - anc.t_first[slot]) as f32) * 1e-6;
    if dt_sec < 0.0 || dt_sec > 180.0 {
        return;
    }
    let doid_f = doid as f32;
    let r_oid = doid_f * inv_med_doid;
    let e_oid = if doid <= 12 && dt_sec <= 1.2 {
        1.25 - 0.03 * doid_f
    } else if r_oid <= 2.5 {
        0.85 - 0.26 * r_oid
    } else {
        let excess = r_oid - 2.5;
        0.20 - 0.85 * (excess / (4.0 + excess))
    };

    let overlap_sec = ((anc.t_last[slot] - nj_t_first) as f32) * 1e-6;
    let overlap_pen = if overlap_sec > 2.0 && dt_sec > 0.5 {
        (0.12 * overlap_sec).min(0.65)
    } else {
        0.0
    };

    let dv = (nj_lv - anc.lv[slot]).abs();
    let rare = 0.5 * (anc.rw[slot] + nj_rw);
    let e_size = if dv < 0.04 {
        1.15 * rare
    } else if dv < 0.25 {
        (0.90 - 2.2 * dv) * rare
    } else {
        -0.55 * (dv - 0.25).min(1.6)
    };

    let step_ticks = (nj_px - anc.px[slot]) * inv_tick;
    let e_price = if step_ticks.abs() <= 0.6 {
        0.72
    } else if step_ticks > 0.6 && step_ticks <= 5.5 {
        0.84 - 0.09 * (step_ticks - 1.0).max(0.0)
    } else if step_ticks >= -2.5 && step_ticks < -0.6 {
        0.22
    } else {
        -0.22 * (step_ticks.abs() - 5.0).min(5.0)
    };

    let mut e_cxl = 0.0f32;
    let mut rel_u8 = 0u8;
    if IS_CXL {
        let tc = anc.t_cxl[slot];
        if tc > 0 {
            let dt_after_cxl = ((nj_t_first - tc) as f32) * 1e-6;
            if dt_after_cxl >= -0.05 && dt_after_cxl <= 15.0 {
                let dv_rem = (nj_lv - anc.lcv[slot]).abs();
                let best_dv = dv_rem.min(dv);
                if best_dv < 0.35 && step_ticks >= -0.3 && step_ticks <= 8.0 {
                    let time_tight = 1.0 - (dt_after_cxl.max(0.0) / 15.0);
                    let step_bonus = if step_ticks >= 0.5 { 0.45 } else { 0.20 };
                    e_cxl = 0.85 + 0.55 * time_tight + step_bonus - 1.2 * best_dv;
                    rel_u8 = u8::from(e_cxl > 0.55);
                }
            }
        }
    }

    let idx_u32 = anc.idx[slot];
    let i = idx_u32 as usize;
    for dm in 1..N_DP_MODES {
        let reg = &REGIMES[dm];
        if dt_sec > reg.max_dt_sec {
            continue;
        }
        let dmi = dm - 1;
        let mut e_time = 0.45 - dt_sec * inv_tau[dm] - overlap_pen;
        let t_oid = reg.w_oid * e_oid;
        let t_size = reg.w_size * e_size;
        let t_price = reg.w_price * e_price;
        let t_cxl = if IS_CXL { reg.w_cxl * e_cxl } else { 0.0 };
        let mut e_score = ((t_oid + reg.w_time * e_time) + t_size) + t_price;
        if IS_CXL {
            e_score += t_cxl;
        }
        if dt_sec >= 0.15 && e_score > reg.min_theta - 1.051 * reg.w_time {
            let p_dt = anc.p_dt[dmi][slot];
            if p_dt >= 0.15 {
                let max_dt = p_dt.max(dt_sec);
                let abs_diff = (dt_sec - p_dt).abs();
                if abs_diff < 0.300001 * max_dt {
                    let rel_err = abs_diff / max_dt;
                    if rel_err < 0.30 {
                        e_time += 1.05 * (1.0 - rel_err / 0.30);
                        e_score = ((t_oid + reg.w_time * e_time) + t_size) + t_price;
                        if IS_CXL {
                            e_score += t_cxl;
                        }
                    }
                }
            }
        }
        if e_score > reg.min_theta {
            in_d[dm] = in_d[dm].saturating_add(1);
            out_deg_m[dm][i] = out_deg_m[dm][i].saturating_add(1);
            if e_score > best_e[dm] {
                sec_e[dm] = best_e[dm];
                best_e[dm] = e_score;
            } else if e_score > sec_e[dm] {
                sec_e[dm] = e_score;
            }
            let cand_dp = anc.dp[dmi][slot] + e_score;
            if cand_dp > best_dp[dm]
                || ((cand_dp - best_dp[dm]).abs() < 1e-6
                    && best_p[dm] != u32::MAX
                    && i > best_p[dm] as usize)
            {
                best_dp[dm] = cand_dp;
                best_p[dm] = idx_u32;
                best_dt[dm] = dt_sec;
                best_rel[dm] = rel_u8;
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
unsafe fn hmax8_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
    _mm_cvtss_f32(m32)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
unsafe fn hmax16_ps(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm512_extractf32x8_ps::<1>(v);
    let lo = _mm512_castps512_ps256(v);
    hmax8_ps(_mm256_max_ps(lo, hi))
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_mode16_dm<const DM: usize, const IS_CXL: bool>(
    base: usize,
    nj_t_first: i64,
    hot_t_first: &[i64],
    valid_mask: u16,
    m_dt_ge_015: u16,
    dt_sec: std::arch::x86_64::__m512,
    e_oid: std::arch::x86_64::__m512,
    overlap_pen: std::arch::x86_64::__m512,
    e_size: std::arch::x86_64::__m512,
    e_price: std::arch::x86_64::__m512,
    e_cxl: std::arch::x86_64::__m512,
    relay_mask: u16,
    inv_tau_dm: f32,
    pred_dt: &[f32],
    dp_sl: &[f32],
    out_deg: &mut [u8],
    best_dp: &mut f32,
    best_p: &mut u32,
    best_e: &mut f32,
    sec_e: &mut f32,
    best_dt: &mut f32,
    best_rel: &mut u8,
    in_d: &mut u16,
) {
    use std::arch::x86_64::*;

    let reg = &REGIMES[DM];
    let m_dt = valid_mask & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm512_set1_ps(reg.max_dt_sec));
    if m_dt == 0 {
        return;
    }
    let mut e_time = _mm512_sub_ps(
        _mm512_sub_ps(_mm512_set1_ps(0.45), _mm512_mul_ps(dt_sec, _mm512_set1_ps(inv_tau_dm))),
        overlap_pen,
    );
    let t_oid = if DM == 1 {
        e_oid
    } else {
        _mm512_mul_ps(_mm512_set1_ps(reg.w_oid), e_oid)
    };
    let t_size = _mm512_mul_ps(_mm512_set1_ps(reg.w_size), e_size);
    let t_price = if DM == 1 {
        e_price
    } else {
        _mm512_mul_ps(_mm512_set1_ps(reg.w_price), e_price)
    };
    let t_cxl = if IS_CXL {
        _mm512_mul_ps(_mm512_set1_ps(reg.w_cxl), e_cxl)
    } else {
        _mm512_setzero_ps()
    };
    let t_time0 = if DM == 0 || DM == 1 {
        e_time
    } else {
        _mm512_mul_ps(_mm512_set1_ps(reg.w_time), e_time)
    };
    let mut e_score = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(t_oid, t_time0), t_size), t_price);
    if IS_CXL {
        e_score = _mm512_add_ps(e_score, t_cxl);
    }

    let m_rhy_cand = m_dt
        & m_dt_ge_015
        & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(
            e_score,
            _mm512_set1_ps(reg.min_theta - 1.051 * reg.w_time),
        );
    if m_rhy_cand != 0 {
        let p_dt = _mm512_loadu_ps(pred_dt.as_ptr().add(base));
        let c0_15 = _mm512_set1_ps(0.15);
        let m_rhy = m_rhy_cand & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(p_dt, c0_15);
        let sign_bit = _mm512_set1_ps(-0.0);
        let max_dt = _mm512_max_ps(p_dt, dt_sec);
        let abs_diff = _mm512_andnot_ps(sign_bit, _mm512_sub_ps(dt_sec, p_dt));
        let m_close = m_rhy
            & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(
                abs_diff,
                _mm512_mul_ps(_mm512_set1_ps(0.300001), max_dt),
            );
        if m_close != 0 {
            let denom = _mm512_max_ps(max_dt, c0_15);
            let rel_err = _mm512_div_ps(abs_diff, denom);
            let c0_30 = _mm512_set1_ps(0.30);
            let m_rel = m_close & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(rel_err, c0_30);
            let bonus = _mm512_mul_ps(
                _mm512_set1_ps(1.05),
                _mm512_sub_ps(_mm512_set1_ps(1.0), _mm512_div_ps(rel_err, c0_30)),
            );
            e_time = _mm512_mask_add_ps(e_time, m_rel, e_time, bonus);
            let t_time = if DM == 0 || DM == 1 {
                e_time
            } else {
                _mm512_mul_ps(_mm512_set1_ps(reg.w_time), e_time)
            };
            e_score = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(t_oid, t_time), t_size), t_price);
            if IS_CXL {
                e_score = _mm512_add_ps(e_score, t_cxl);
            }
        }
    }

    let pass = m_dt & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(e_score, _mm512_set1_ps(reg.min_theta));
    if pass != 0 {
        *in_d = in_d.saturating_add(pass.count_ones() as u16);
        let od_ptr = out_deg.as_mut_ptr().add(base) as *mut __m128i;
        let od_cur = _mm_loadu_si128(od_ptr);
        let od_upd = _mm_mask_adds_epu8(od_cur, pass, od_cur, _mm_set1_epi8(1));
        _mm_storeu_si128(od_ptr, od_upd);

        let es_masked = _mm512_maskz_mov_ps(pass, e_score);
        let max1 = hmax16_ps(es_masked);
        if max1 > *best_e {
            let m_eq = pass & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(es_masked, _mm512_set1_ps(max1));
            let one_bit = 1u16 << m_eq.trailing_zeros();
            let rem = pass & !one_bit;
            let max2 = if rem != 0 {
                hmax16_ps(_mm512_maskz_mov_ps(rem, e_score))
            } else {
                0.0
            };
            *sec_e = (*best_e).max(max2);
            *best_e = max1;
        } else if max1 > *sec_e {
            *sec_e = max1;
        }

        let dp_i = _mm512_loadu_ps(dp_sl.as_ptr().add(base));
        let cand_dp_v = _mm512_add_ps(dp_i, e_score);
        let max_cdp = hmax16_ps(_mm512_maskz_mov_ps(pass, cand_dp_v));
        if max_cdp > *best_dp {
            let m_win = pass & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(cand_dp_v, _mm512_set1_ps(max_cdp));
            let lane = 15 - m_win.leading_zeros() as usize;
            let win_i = base + lane;
            *best_dp = max_cdp;
            *best_p = win_i as u32;
            *best_dt = ((nj_t_first - hot_t_first[win_i]) as f32) * 1e-6;
            if IS_CXL {
                *best_rel = u8::from((relay_mask & (1u16 << lane)) != 0);
            }
        }
    }
}

/// 16 路 AVX-512 全宽局部前驱评估核（一次处理 j-16..j，零分支误预测、单指令更新 16 个 u8 out_deg）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_local_chunk16_avx512<const IS_CXL: bool>(
    base: usize,
    nj_oid_rel: i32,
    nj_t_first: i64,
    nj_px: f32,
    nj_lv: f32,
    nj_rw: f32,
    hot_oid_rel: &[i32],
    hot_t_first: &[i64],
    hot_t_last: &[i64],
    hot_t_cxl: &[i64],
    hot_px: &[f32],
    hot_lv: &[f32],
    hot_lcv: &[f32],
    hot_rw: &[f32],
    inv_med_doid: f32,
    inv_tick: f32,
    inv_tau: &[f32; N_DP_MODES],
    pred_dt_m: &[Vec<f32>; N_DP_MODES],
    dp_m: &[Vec<f32>; N_DP_MODES],
    out_deg_m: &mut [Vec<u8>; N_DP_MODES],
    best_dp: &mut [f32; N_DP_MODES],
    best_p: &mut [u32; N_DP_MODES],
    best_e: &mut [f32; N_DP_MODES],
    sec_e: &mut [f32; N_DP_MODES],
    best_dt: &mut [f32; N_DP_MODES],
    best_rel: &mut [u8; N_DP_MODES],
    in_d: &mut [u16; N_DP_MODES],
) {
    use std::arch::x86_64::*;

    let zero_i64 = _mm512_setzero_si512();
    let doid_v = _mm512_sub_epi32(
        _mm512_set1_epi32(nj_oid_rel),
        _mm512_loadu_epi32(hot_oid_rel.as_ptr().add(base)),
    );
    let mut valid_mask: u16 = _mm512_cmpgt_epi32_mask(doid_v, zero_i64);
    if valid_mask == 0 {
        return;
    }

    let nj_t_v = _mm512_set1_epi64(nj_t_first);
    let dt_lo = _mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, _mm512_loadu_epi64(hot_t_first.as_ptr().add(base))));
    let dt_hi = _mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, _mm512_loadu_epi64(hot_t_first.as_ptr().add(base + 8))));
    let dt_us_f = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(dt_lo), dt_hi);
    let c1e_6 = _mm512_set1_ps(1e-6);
    let dt_sec = _mm512_mul_ps(dt_us_f, c1e_6);
    let zero_f = _mm512_setzero_ps();
    valid_mask &= _mm512_cmp_ps_mask::<_CMP_GE_OQ>(dt_sec, zero_f)
        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm512_set1_ps(180.0));
    if valid_mask == 0 {
        return;
    }

    // ① E_oid (16-wide，单条 512-bit i32 加载与转换，零跨通道拼接)
    let doid_f = _mm512_cvtepi32_ps(doid_v);
    let r_oid = _mm512_mul_ps(doid_f, _mm512_set1_ps(inv_med_doid));
    let le12: u16 = _mm512_cmple_epi32_mask(doid_v, _mm512_set1_epi32(12));
    let m_short = le12 & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm512_set1_ps(1.2));
    let c2_5 = _mm512_set1_ps(2.5);
    let m_mid = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(r_oid, c2_5);
    let e_oid_short = _mm512_sub_ps(_mm512_set1_ps(1.25), _mm512_mul_ps(_mm512_set1_ps(0.03), doid_f));
    let e_oid_mid = _mm512_sub_ps(_mm512_set1_ps(0.85), _mm512_mul_ps(_mm512_set1_ps(0.26), r_oid));
    let need_far = valid_mask & !(m_short | m_mid);
    let e_oid = if need_far == 0 {
        _mm512_mask_blend_ps(m_short, e_oid_mid, e_oid_short)
    } else {
        let excess = _mm512_sub_ps(r_oid, c2_5);
        let denom = _mm512_max_ps(_mm512_add_ps(_mm512_set1_ps(4.0), excess), _mm512_set1_ps(1.0));
        let e_oid_far = _mm512_sub_ps(
            _mm512_set1_ps(0.20),
            _mm512_mul_ps(_mm512_set1_ps(0.85), _mm512_div_ps(excess, denom)),
        );
        let tmp = _mm512_mask_blend_ps(m_mid, e_oid_far, e_oid_mid);
        _mm512_mask_blend_ps(m_short, tmp, e_oid_short)
    };

    // ② overlap_pen (16-wide，仅在存在 dt_sec > 0.5 的通道时加载 hot_t_last)
    let m_dt_gt_05 = valid_mask & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(dt_sec, _mm512_set1_ps(0.5));
    let overlap_pen = if m_dt_gt_05 == 0 {
        zero_f
    } else {
        let ov_lo = _mm512_cvtepi64_ps(_mm512_sub_epi64(_mm512_loadu_epi64(hot_t_last.as_ptr().add(base)), nj_t_v));
        let ov_hi = _mm512_cvtepi64_ps(_mm512_sub_epi64(_mm512_loadu_epi64(hot_t_last.as_ptr().add(base + 8)), nj_t_v));
        let ov_sec = _mm512_mul_ps(_mm512_insertf32x8::<1>(_mm512_castps256_ps512(ov_lo), ov_hi), c1e_6);
        let m_ov = m_dt_gt_05 & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(ov_sec, _mm512_set1_ps(2.0));
        _mm512_maskz_mov_ps(
            m_ov,
            _mm512_min_ps(_mm512_mul_ps(_mm512_set1_ps(0.12), ov_sec), _mm512_set1_ps(0.65)),
        )
    };

    // ③ E_size (16-wide)
    let sign_bit = _mm512_set1_ps(-0.0);
    let nj_lv_v = _mm512_set1_ps(nj_lv);
    let dv = _mm512_andnot_ps(sign_bit, _mm512_sub_ps(nj_lv_v, _mm512_loadu_ps(hot_lv.as_ptr().add(base))));
    let rare = _mm512_mul_ps(
        _mm512_set1_ps(0.5),
        _mm512_add_ps(_mm512_loadu_ps(hot_rw.as_ptr().add(base)), _mm512_set1_ps(nj_rw)),
    );
    let m_s0 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(dv, _mm512_set1_ps(0.04));
    let c0_25 = _mm512_set1_ps(0.25);
    let m_s1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(dv, c0_25);
    let v_s0 = _mm512_mul_ps(_mm512_set1_ps(1.15), rare);
    let v_s1 = _mm512_mul_ps(
        _mm512_sub_ps(_mm512_set1_ps(0.90), _mm512_mul_ps(_mm512_set1_ps(2.2), dv)),
        rare,
    );
    let v_s2 = _mm512_mul_ps(
        _mm512_set1_ps(-0.55),
        _mm512_min_ps(_mm512_sub_ps(dv, c0_25), _mm512_set1_ps(1.6)),
    );
    let e_size = _mm512_mask_blend_ps(m_s0, _mm512_mask_blend_ps(m_s1, v_s2, v_s1), v_s0);

    // ④ E_price (16-wide)
    let step_ticks = _mm512_mul_ps(
        _mm512_sub_ps(_mm512_set1_ps(nj_px), _mm512_loadu_ps(hot_px.as_ptr().add(base))),
        _mm512_set1_ps(inv_tick),
    );
    let abs_st = _mm512_andnot_ps(sign_bit, step_ticks);
    let c0_6 = _mm512_set1_ps(0.6);
    let m_p0 = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(abs_st, c0_6);
    let m_p1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(step_ticks, c0_6)
        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(step_ticks, _mm512_set1_ps(5.5));
    let m_p2 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm512_set1_ps(-2.5))
        & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(step_ticks, _mm512_set1_ps(-0.6));
    let c5_0 = _mm512_set1_ps(5.0);
    let v_far = _mm512_mul_ps(
        _mm512_set1_ps(-0.22),
        _mm512_min_ps(_mm512_sub_ps(abs_st, c5_0), c5_0),
    );
    let v_p1 = _mm512_sub_ps(
        _mm512_set1_ps(0.84),
        _mm512_mul_ps(
            _mm512_set1_ps(0.09),
            _mm512_max_ps(_mm512_sub_ps(step_ticks, _mm512_set1_ps(1.0)), zero_f),
        ),
    );
    let e_p = _mm512_mask_blend_ps(m_p2, v_far, _mm512_set1_ps(0.22));
    let e_p = _mm512_mask_blend_ps(m_p1, e_p, v_p1);
    let e_price = _mm512_mask_blend_ps(m_p0, e_p, _mm512_set1_ps(0.72));

    // ⑤ E_cxl (16-wide)
    let mut e_cxl = zero_f;
    let mut relay_mask = 0u16;
    if IS_CXL {
        let tc_lo = _mm512_loadu_epi64(hot_t_cxl.as_ptr().add(base));
        let tc_hi = _mm512_loadu_epi64(hot_t_cxl.as_ptr().add(base + 8));
        let m_cxl_has = valid_mask
            & ((_mm512_cmpgt_epi64_mask(tc_lo, zero_i64) as u16)
                | ((_mm512_cmpgt_epi64_mask(tc_hi, zero_i64) as u16) << 8));
        if m_cxl_has != 0 {
            let ac_lo = _mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, tc_lo));
            let ac_hi = _mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, tc_hi));
            let dt_ac = _mm512_mul_ps(_mm512_insertf32x8::<1>(_mm512_castps256_ps512(ac_lo), ac_hi), c1e_6);
            let c15 = _mm512_set1_ps(15.0);
            let m_dt_cxl = m_cxl_has
                & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(dt_ac, _mm512_set1_ps(-0.05))
                & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(dt_ac, c15);
            if m_dt_cxl != 0 {
                let dv_rem = _mm512_andnot_ps(
                    sign_bit,
                    _mm512_sub_ps(nj_lv_v, _mm512_loadu_ps(hot_lcv.as_ptr().add(base))),
                );
                let best_dv = _mm512_min_ps(dv_rem, dv);
                let m_cond = m_dt_cxl
                    & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(best_dv, _mm512_set1_ps(0.35))
                    & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm512_set1_ps(-0.3))
                    & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(step_ticks, _mm512_set1_ps(8.0));
                if m_cond != 0 {
                    let time_tight = _mm512_sub_ps(
                        _mm512_set1_ps(1.0),
                        _mm512_div_ps(_mm512_max_ps(dt_ac, zero_f), c15),
                    );
                    let m_sb = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm512_set1_ps(0.5));
                    let step_bonus = _mm512_mask_blend_ps(m_sb, _mm512_set1_ps(0.20), _mm512_set1_ps(0.45));
                    let ec_raw = _mm512_sub_ps(
                        _mm512_add_ps(
                            _mm512_add_ps(_mm512_set1_ps(0.85), _mm512_mul_ps(_mm512_set1_ps(0.55), time_tight)),
                            step_bonus,
                        ),
                        _mm512_mul_ps(_mm512_set1_ps(1.2), best_dv),
                    );
                    e_cxl = _mm512_maskz_mov_ps(m_cond, ec_raw);
                    relay_mask = m_cond & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(e_cxl, _mm512_set1_ps(0.55));
                }
            }
        }
    }

    let m_dt_ge_015 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(dt_sec, _mm512_set1_ps(0.15));
    eval_mode16_dm::<0, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[0], &pred_dt_m[0], &dp_m[0], &mut out_deg_m[0],
        &mut best_dp[0], &mut best_p[0], &mut best_e[0], &mut sec_e[0], &mut best_dt[0], &mut best_rel[0], &mut in_d[0],
    );
    eval_mode16_dm::<1, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[1], &pred_dt_m[1], &dp_m[1], &mut out_deg_m[1],
        &mut best_dp[1], &mut best_p[1], &mut best_e[1], &mut sec_e[1], &mut best_dt[1], &mut best_rel[1], &mut in_d[1],
    );
    eval_mode16_dm::<2, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[2], &pred_dt_m[2], &dp_m[2], &mut out_deg_m[2],
        &mut best_dp[2], &mut best_p[2], &mut best_e[2], &mut sec_e[2], &mut best_dt[2], &mut best_rel[2], &mut in_d[2],
    );
    eval_mode16_dm::<3, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[3], &pred_dt_m[3], &dp_m[3], &mut out_deg_m[3],
        &mut best_dp[3], &mut best_p[3], &mut best_e[3], &mut sec_e[3], &mut best_dt[3], &mut best_rel[3], &mut in_d[3],
    );
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_mode8_dm<const DM: usize, const IS_CXL: bool>(
    base: usize,
    nj_t_first: i64,
    hot_t_first: &[i64],
    valid_mask: u8,
    m_dt_ge_015: u8,
    dt_sec: std::arch::x86_64::__m256,
    e_oid: std::arch::x86_64::__m256,
    overlap_pen: std::arch::x86_64::__m256,
    e_size: std::arch::x86_64::__m256,
    e_price: std::arch::x86_64::__m256,
    e_cxl: std::arch::x86_64::__m256,
    relay_mask: u8,
    inv_tau_dm: f32,
    pred_dt: &[f32],
    dp_sl: &[f32],
    out_deg: &mut [u8],
    best_dp: &mut f32,
    best_p: &mut u32,
    best_e: &mut f32,
    sec_e: &mut f32,
    best_dt: &mut f32,
    best_rel: &mut u8,
    in_d: &mut u16,
) {
    use std::arch::x86_64::*;

    let reg = &REGIMES[DM];
    let m_dt = valid_mask & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm256_set1_ps(reg.max_dt_sec));
    if m_dt == 0 {
        return;
    }
    let mut e_time = _mm256_sub_ps(
        _mm256_sub_ps(_mm256_set1_ps(0.45), _mm256_mul_ps(dt_sec, _mm256_set1_ps(inv_tau_dm))),
        overlap_pen,
    );
    let t_oid = if DM == 1 {
        e_oid
    } else {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_oid), e_oid)
    };
    let t_size = _mm256_mul_ps(_mm256_set1_ps(reg.w_size), e_size);
    let t_price = if DM == 1 {
        e_price
    } else {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_price), e_price)
    };
    let t_cxl = if IS_CXL {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_cxl), e_cxl)
    } else {
        _mm256_setzero_ps()
    };
    let t_time0 = if DM == 0 || DM == 1 {
        e_time
    } else {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_time), e_time)
    };
    let mut e_score = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t_oid, t_time0), t_size), t_price);
    if IS_CXL {
        e_score = _mm256_add_ps(e_score, t_cxl);
    }

    let m_rhy_cand = m_dt
        & m_dt_ge_015
        & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(
            e_score,
            _mm256_set1_ps(reg.min_theta - 1.051 * reg.w_time),
        );
    if m_rhy_cand != 0 {
        let p_dt = _mm256_loadu_ps(pred_dt.as_ptr().add(base));
        let c0_15 = _mm256_set1_ps(0.15);
        let m_rhy = m_rhy_cand & _mm256_cmp_ps_mask::<_CMP_GE_OQ>(p_dt, c0_15);
        let sign_bit = _mm256_set1_ps(-0.0);
        let max_dt = _mm256_max_ps(p_dt, dt_sec);
        let abs_diff = _mm256_andnot_ps(sign_bit, _mm256_sub_ps(dt_sec, p_dt));
        let m_close = m_rhy
            & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(
                abs_diff,
                _mm256_mul_ps(_mm256_set1_ps(0.300001), max_dt),
            );
        if m_close != 0 {
            let denom = _mm256_max_ps(max_dt, c0_15);
            let rel_err = _mm256_div_ps(abs_diff, denom);
            let c0_30 = _mm256_set1_ps(0.30);
            let m_rel = m_close & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(rel_err, c0_30);
            let bonus = _mm256_mul_ps(
                _mm256_set1_ps(1.05),
                _mm256_sub_ps(_mm256_set1_ps(1.0), _mm256_div_ps(rel_err, c0_30)),
            );
            e_time = _mm256_mask_add_ps(e_time, m_rel, e_time, bonus);
            let t_time = if DM == 0 || DM == 1 {
                e_time
            } else {
                _mm256_mul_ps(_mm256_set1_ps(reg.w_time), e_time)
            };
            e_score = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t_oid, t_time), t_size), t_price);
            if IS_CXL {
                e_score = _mm256_add_ps(e_score, t_cxl);
            }
        }
    }

    let pass = m_dt & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(e_score, _mm256_set1_ps(reg.min_theta));
    if pass != 0 {
        *in_d = in_d.saturating_add(pass.count_ones() as u16);
        let od_ptr = out_deg.as_mut_ptr().add(base) as *mut __m128i;
        let od_cur = _mm_loadl_epi64(od_ptr);
        let od_upd = _mm_mask_adds_epu8(od_cur, pass as u16, od_cur, _mm_set1_epi8(1));
        _mm_storel_epi64(od_ptr, od_upd);

        let es_masked = _mm256_maskz_mov_ps(pass, e_score);
        let max1 = hmax8_ps(es_masked);
        if max1 > *best_e {
            let m_eq = pass & _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(es_masked, _mm256_set1_ps(max1));
            let one_bit = 1u8 << m_eq.trailing_zeros();
            let rem = pass & !one_bit;
            let max2 = if rem != 0 {
                hmax8_ps(_mm256_maskz_mov_ps(rem, e_score))
            } else {
                0.0
            };
            *sec_e = (*best_e).max(max2);
            *best_e = max1;
        } else if max1 > *sec_e {
            *sec_e = max1;
        }

        let dp_i = _mm256_loadu_ps(dp_sl.as_ptr().add(base));
        let cand_dp_v = _mm256_add_ps(dp_i, e_score);
        let max_cdp = hmax8_ps(_mm256_maskz_mov_ps(pass, cand_dp_v));
        if max_cdp > *best_dp {
            let m_win = pass & _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(cand_dp_v, _mm256_set1_ps(max_cdp));
            let lane = 7 - m_win.leading_zeros() as usize;
            let win_i = base + lane;
            *best_dp = max_cdp;
            *best_p = win_i as u32;
            *best_dt = ((nj_t_first - hot_t_first[win_i]) as f32) * 1e-6;
            if IS_CXL {
                *best_rel = u8::from((relay_mask & (1u8 << lane)) != 0);
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_local_chunk8_avx512<const IS_CXL: bool>(
    base: usize,
    nj_oid_rel: i32,
    nj_t_first: i64,
    nj_px: f32,
    nj_lv: f32,
    nj_rw: f32,
    hot_oid_rel: &[i32],
    hot_t_first: &[i64],
    hot_t_last: &[i64],
    hot_t_cxl: &[i64],
    hot_px: &[f32],
    hot_lv: &[f32],
    hot_lcv: &[f32],
    hot_rw: &[f32],
    inv_med_doid: f32,
    inv_tick: f32,
    inv_tau: &[f32; N_DP_MODES],
    pred_dt_m: &[Vec<f32>; N_DP_MODES],
    dp_m: &[Vec<f32>; N_DP_MODES],
    out_deg_m: &mut [Vec<u8>; N_DP_MODES],
    best_dp: &mut [f32; N_DP_MODES],
    best_p: &mut [u32; N_DP_MODES],
    best_e: &mut [f32; N_DP_MODES],
    sec_e: &mut [f32; N_DP_MODES],
    best_dt: &mut [f32; N_DP_MODES],
    best_rel: &mut [u8; N_DP_MODES],
    in_d: &mut [u16; N_DP_MODES],
) {
    use std::arch::x86_64::*;

    let zero_i64 = _mm512_setzero_si512();
    let zero_i32 = _mm256_setzero_si256();
    let doid_v = _mm256_sub_epi32(
        _mm256_set1_epi32(nj_oid_rel),
        _mm256_loadu_si256(hot_oid_rel.as_ptr().add(base) as *const __m256i),
    );
    let mut valid_mask = _mm256_cmpgt_epi32_mask(doid_v, zero_i32);
    if valid_mask == 0 {
        return;
    }

    let nj_t_v = _mm512_set1_epi64(nj_t_first);
    let ni_t_v = _mm512_loadu_epi64(hot_t_first.as_ptr().add(base));
    let dt_us_v = _mm512_sub_epi64(nj_t_v, ni_t_v);
    let c1e_6 = _mm256_set1_ps(1e-6);
    let dt_sec = _mm256_mul_ps(_mm512_cvtepi64_ps(dt_us_v), c1e_6);
    let zero_f = _mm256_setzero_ps();
    valid_mask &= _mm256_cmp_ps_mask::<_CMP_GE_OQ>(dt_sec, zero_f)
        & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm256_set1_ps(180.0));
    if valid_mask == 0 {
        return;
    }

    let doid_f = _mm256_cvtepi32_ps(doid_v);
    let r_oid = _mm256_mul_ps(doid_f, _mm256_set1_ps(inv_med_doid));
    let m_short = _mm256_cmple_epi32_mask(doid_v, _mm256_set1_epi32(12))
        & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm256_set1_ps(1.2));
    let c2_5 = _mm256_set1_ps(2.5);
    let m_mid = _mm256_cmp_ps_mask::<_CMP_LE_OQ>(r_oid, c2_5);
    let e_oid_short = _mm256_sub_ps(_mm256_set1_ps(1.25), _mm256_mul_ps(_mm256_set1_ps(0.03), doid_f));
    let e_oid_mid = _mm256_sub_ps(_mm256_set1_ps(0.85), _mm256_mul_ps(_mm256_set1_ps(0.26), r_oid));
    let need_far = valid_mask & !(m_short | m_mid);
    let e_oid = if need_far == 0 {
        _mm256_mask_blend_ps(m_short, e_oid_mid, e_oid_short)
    } else {
        let excess = _mm256_sub_ps(r_oid, c2_5);
        let denom = _mm256_max_ps(_mm256_add_ps(_mm256_set1_ps(4.0), excess), _mm256_set1_ps(1.0));
        let e_oid_far = _mm256_sub_ps(
            _mm256_set1_ps(0.20),
            _mm256_mul_ps(_mm256_set1_ps(0.85), _mm256_div_ps(excess, denom)),
        );
        let tmp = _mm256_mask_blend_ps(m_mid, e_oid_far, e_oid_mid);
        _mm256_mask_blend_ps(m_short, tmp, e_oid_short)
    };

    let m_dt_gt_05 = valid_mask & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(dt_sec, _mm256_set1_ps(0.5));
    let overlap_pen = if m_dt_gt_05 == 0 {
        zero_f
    } else {
        let ni_t_last_v = _mm512_loadu_epi64(hot_t_last.as_ptr().add(base));
        let ov_sec = _mm256_mul_ps(_mm512_cvtepi64_ps(_mm512_sub_epi64(ni_t_last_v, nj_t_v)), c1e_6);
        let m_ov = m_dt_gt_05 & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(ov_sec, _mm256_set1_ps(2.0));
        _mm256_maskz_mov_ps(
            m_ov,
            _mm256_min_ps(_mm256_mul_ps(_mm256_set1_ps(0.12), ov_sec), _mm256_set1_ps(0.65)),
        )
    };

    let sign_bit = _mm256_set1_ps(-0.0);
    let nj_lv_v = _mm256_set1_ps(nj_lv);
    let ni_lv_v = _mm256_loadu_ps(hot_lv.as_ptr().add(base));
    let dv = _mm256_andnot_ps(sign_bit, _mm256_sub_ps(nj_lv_v, ni_lv_v));
    let ni_rw_v = _mm256_loadu_ps(hot_rw.as_ptr().add(base));
    let rare = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(ni_rw_v, _mm256_set1_ps(nj_rw)));
    let m_s0 = _mm256_cmp_ps_mask::<_CMP_LT_OQ>(dv, _mm256_set1_ps(0.04));
    let c0_25 = _mm256_set1_ps(0.25);
    let m_s1 = _mm256_cmp_ps_mask::<_CMP_LT_OQ>(dv, c0_25);
    let v_s0 = _mm256_mul_ps(_mm256_set1_ps(1.15), rare);
    let v_s1 = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_set1_ps(0.90), _mm256_mul_ps(_mm256_set1_ps(2.2), dv)),
        rare,
    );
    let v_s2 = _mm256_mul_ps(
        _mm256_set1_ps(-0.55),
        _mm256_min_ps(_mm256_sub_ps(dv, c0_25), _mm256_set1_ps(1.6)),
    );
    let e_size = _mm256_mask_blend_ps(m_s0, _mm256_mask_blend_ps(m_s1, v_s2, v_s1), v_s0);

    let ni_px_v = _mm256_loadu_ps(hot_px.as_ptr().add(base));
    let step_ticks = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_set1_ps(nj_px), ni_px_v),
        _mm256_set1_ps(inv_tick),
    );
    let abs_st = _mm256_andnot_ps(sign_bit, step_ticks);
    let c0_6 = _mm256_set1_ps(0.6);
    let m_p0 = _mm256_cmp_ps_mask::<_CMP_LE_OQ>(abs_st, c0_6);
    let m_p1 = _mm256_cmp_ps_mask::<_CMP_GT_OQ>(step_ticks, c0_6)
        & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(step_ticks, _mm256_set1_ps(5.5));
    let m_p2 = _mm256_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm256_set1_ps(-2.5))
        & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(step_ticks, _mm256_set1_ps(-0.6));
    let c5_0 = _mm256_set1_ps(5.0);
    let v_far = _mm256_mul_ps(
        _mm256_set1_ps(-0.22),
        _mm256_min_ps(_mm256_sub_ps(abs_st, c5_0), c5_0),
    );
    let v_p1 = _mm256_sub_ps(
        _mm256_set1_ps(0.84),
        _mm256_mul_ps(
            _mm256_set1_ps(0.09),
            _mm256_max_ps(_mm256_sub_ps(step_ticks, _mm256_set1_ps(1.0)), zero_f),
        ),
    );
    let e_p = _mm256_mask_blend_ps(m_p2, v_far, _mm256_set1_ps(0.22));
    let e_p = _mm256_mask_blend_ps(m_p1, e_p, v_p1);
    let e_price = _mm256_mask_blend_ps(m_p0, e_p, _mm256_set1_ps(0.72));

    let mut e_cxl = zero_f;
    let mut relay_mask = 0u8;
    if IS_CXL {
        let ni_t_cxl_v = _mm512_loadu_epi64(hot_t_cxl.as_ptr().add(base));
        let m_cxl_has = valid_mask & _mm512_cmpgt_epi64_mask(ni_t_cxl_v, zero_i64);
        if m_cxl_has != 0 {
            let dt_ac = _mm256_mul_ps(_mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, ni_t_cxl_v)), c1e_6);
            let c15 = _mm256_set1_ps(15.0);
            let m_dt_cxl = m_cxl_has
                & _mm256_cmp_ps_mask::<_CMP_GE_OQ>(dt_ac, _mm256_set1_ps(-0.05))
                & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_ac, c15);
            if m_dt_cxl != 0 {
                let ni_lcv_v = _mm256_loadu_ps(hot_lcv.as_ptr().add(base));
                let dv_rem = _mm256_andnot_ps(sign_bit, _mm256_sub_ps(nj_lv_v, ni_lcv_v));
                let best_dv = _mm256_min_ps(dv_rem, dv);
                let m_cond = m_dt_cxl
                    & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(best_dv, _mm256_set1_ps(0.35))
                    & _mm256_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm256_set1_ps(-0.3))
                    & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(step_ticks, _mm256_set1_ps(8.0));
                if m_cond != 0 {
                    let time_tight = _mm256_sub_ps(
                        _mm256_set1_ps(1.0),
                        _mm256_div_ps(_mm256_max_ps(dt_ac, zero_f), c15),
                    );
                    let m_sb = _mm256_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm256_set1_ps(0.5));
                    let step_bonus = _mm256_mask_blend_ps(m_sb, _mm256_set1_ps(0.20), _mm256_set1_ps(0.45));
                    let ec_raw = _mm256_sub_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_set1_ps(0.85), _mm256_mul_ps(_mm256_set1_ps(0.55), time_tight)),
                            step_bonus,
                        ),
                        _mm256_mul_ps(_mm256_set1_ps(1.2), best_dv),
                    );
                    e_cxl = _mm256_maskz_mov_ps(m_cond, ec_raw);
                    relay_mask = m_cond & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(e_cxl, _mm256_set1_ps(0.55));
                }
            }
        }
    }

    let m_dt_ge_015 = _mm256_cmp_ps_mask::<_CMP_GE_OQ>(dt_sec, _mm256_set1_ps(0.15));
    eval_mode8_dm::<0, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[0], &pred_dt_m[0], &dp_m[0], &mut out_deg_m[0],
        &mut best_dp[0], &mut best_p[0], &mut best_e[0], &mut sec_e[0], &mut best_dt[0], &mut best_rel[0], &mut in_d[0],
    );
    eval_mode8_dm::<1, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[1], &pred_dt_m[1], &dp_m[1], &mut out_deg_m[1],
        &mut best_dp[1], &mut best_p[1], &mut best_e[1], &mut sec_e[1], &mut best_dt[1], &mut best_rel[1], &mut in_d[1],
    );
    eval_mode8_dm::<2, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[2], &pred_dt_m[2], &dp_m[2], &mut out_deg_m[2],
        &mut best_dp[2], &mut best_p[2], &mut best_e[2], &mut sec_e[2], &mut best_dt[2], &mut best_rel[2], &mut in_d[2],
    );
    eval_mode8_dm::<3, IS_CXL>(
        base, nj_t_first, hot_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[3], &pred_dt_m[3], &dp_m[3], &mut out_deg_m[3],
        &mut best_dp[3], &mut best_p[3], &mut best_e[3], &mut sec_e[3], &mut best_dt[3], &mut best_rel[3], &mut in_d[3],
    );
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_long_mode8_dm<const DM: usize, const IS_CXL: bool>(
    base_slot: usize,
    anc: &AnchorSoA,
    nj_t_first: i64,
    valid_mask: u8,
    m_dt_ge_015: u8,
    dt_sec: std::arch::x86_64::__m256,
    e_oid: std::arch::x86_64::__m256,
    overlap_pen: std::arch::x86_64::__m256,
    e_size: std::arch::x86_64::__m256,
    e_price: std::arch::x86_64::__m256,
    e_cxl: std::arch::x86_64::__m256,
    relay_mask: u8,
    inv_tau_dm: f32,
    out_deg: &mut [u8],
    best_dp: &mut f32,
    best_p: &mut u32,
    best_e: &mut f32,
    sec_e: &mut f32,
    best_dt: &mut f32,
    best_rel: &mut u8,
    in_d: &mut u16,
) {
    use std::arch::x86_64::*;

    let reg = &REGIMES[DM];
    let m_dt = valid_mask & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm256_set1_ps(reg.max_dt_sec));
    if m_dt == 0 {
        return;
    }
    let dmi = DM - 1;
    let mut e_time = _mm256_sub_ps(
        _mm256_sub_ps(_mm256_set1_ps(0.45), _mm256_mul_ps(dt_sec, _mm256_set1_ps(inv_tau_dm))),
        overlap_pen,
    );
    let t_oid = if DM == 1 {
        e_oid
    } else {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_oid), e_oid)
    };
    let t_size = _mm256_mul_ps(_mm256_set1_ps(reg.w_size), e_size);
    let t_price = if DM == 1 {
        e_price
    } else {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_price), e_price)
    };
    let t_cxl = if IS_CXL {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_cxl), e_cxl)
    } else {
        _mm256_setzero_ps()
    };
    let t_time0 = if DM == 1 {
        e_time
    } else {
        _mm256_mul_ps(_mm256_set1_ps(reg.w_time), e_time)
    };
    let mut e_score = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t_oid, t_time0), t_size), t_price);
    if IS_CXL {
        e_score = _mm256_add_ps(e_score, t_cxl);
    }

    let m_rhy_cand = m_dt
        & m_dt_ge_015
        & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(
            e_score,
            _mm256_set1_ps(reg.min_theta - 1.051 * reg.w_time),
        );
    if m_rhy_cand != 0 {
        let p_dt = _mm256_loadu_ps(anc.p_dt[dmi].as_ptr().add(base_slot));
        let c0_15 = _mm256_set1_ps(0.15);
        let m_rhy = m_rhy_cand & _mm256_cmp_ps_mask::<_CMP_GE_OQ>(p_dt, c0_15);
        let sign_bit = _mm256_set1_ps(-0.0);
        let max_dt = _mm256_max_ps(p_dt, dt_sec);
        let abs_diff = _mm256_andnot_ps(sign_bit, _mm256_sub_ps(dt_sec, p_dt));
        let m_close = m_rhy
            & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(
                abs_diff,
                _mm256_mul_ps(_mm256_set1_ps(0.300001), max_dt),
            );
        if m_close != 0 {
            let denom = _mm256_max_ps(max_dt, c0_15);
            let rel_err = _mm256_div_ps(abs_diff, denom);
            let c0_30 = _mm256_set1_ps(0.30);
            let m_rel = m_close & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(rel_err, c0_30);
            let bonus = _mm256_mul_ps(
                _mm256_set1_ps(1.05),
                _mm256_sub_ps(_mm256_set1_ps(1.0), _mm256_div_ps(rel_err, c0_30)),
            );
            e_time = _mm256_mask_add_ps(e_time, m_rel, e_time, bonus);
            let t_time = if DM == 1 {
                e_time
            } else {
                _mm256_mul_ps(_mm256_set1_ps(reg.w_time), e_time)
            };
            e_score = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t_oid, t_time), t_size), t_price);
            if IS_CXL {
                e_score = _mm256_add_ps(e_score, t_cxl);
            }
        }
    }

    let pass = m_dt & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(e_score, _mm256_set1_ps(reg.min_theta));
    if pass != 0 {
        *in_d = in_d.saturating_add(pass.count_ones() as u16);
        let mut ob = pass;
        while ob != 0 {
            let lane = ob.trailing_zeros() as usize;
            ob &= ob - 1;
            let idx = anc.idx[base_slot + lane] as usize;
            out_deg[idx] = out_deg[idx].saturating_add(1);
        }

        let es_masked = _mm256_maskz_mov_ps(pass, e_score);
        let max1 = hmax8_ps(es_masked);
        if max1 > *best_e {
            let m_eq = pass & _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(es_masked, _mm256_set1_ps(max1));
            let one_bit = 1u8 << m_eq.trailing_zeros();
            let rem = pass & !one_bit;
            let max2 = if rem != 0 {
                hmax8_ps(_mm256_maskz_mov_ps(rem, e_score))
            } else {
                0.0
            };
            *sec_e = (*best_e).max(max2);
            *best_e = max1;
        } else if max1 > *sec_e {
            *sec_e = max1;
        }

        let dp_i = _mm256_loadu_ps(anc.dp[dmi].as_ptr().add(base_slot));
        let cand_dp_v = _mm256_add_ps(dp_i, e_score);
        let thresh = *best_dp - 1e-6;
        let m_cand = pass & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(cand_dp_v, _mm256_set1_ps(thresh));
        if m_cand != 0 {
            let mut arr_cdp = [0.0f32; 8];
            _mm256_storeu_ps(arr_cdp.as_mut_ptr(), cand_dp_v);
            let mut bits = m_cand;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let s = base_slot + lane;
                let idx_u32 = anc.idx[s];
                let i = idx_u32 as usize;
                let cdp = arr_cdp[lane];
                if cdp > *best_dp
                    || ((cdp - *best_dp).abs() < 1e-6
                        && *best_p != u32::MAX
                        && i > *best_p as usize)
                {
                    *best_dp = cdp;
                    *best_p = idx_u32;
                    *best_dt = ((nj_t_first - anc.t_first[s]) as f32) * 1e-6;
                    if IS_CXL {
                        *best_rel = u8::from((relay_mask & (1u8 << lane)) != 0);
                    }
                }
            }
        }
    }
}

/// 8 路连续 SoA 长程锚点评估核（直接从 L1 驻留 AnchorSoA 连续向量加载，零指针收集与零标量打包）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_long_soa8_avx512<const IS_CXL: bool>(
    base_slot: usize,
    lane_mask: u8,
    anc: &AnchorSoA,
    nj_oid_rel: i32,
    nj_t_first: i64,
    nj_px: f32,
    nj_lv: f32,
    nj_rw: f32,
    inv_med_doid: f32,
    inv_tick: f32,
    inv_tau: &[f32; N_DP_MODES],
    out_deg_m: &mut [Vec<u8>; N_DP_MODES],
    best_dp: &mut [f32; N_DP_MODES],
    best_p: &mut [u32; N_DP_MODES],
    best_e: &mut [f32; N_DP_MODES],
    sec_e: &mut [f32; N_DP_MODES],
    best_dt: &mut [f32; N_DP_MODES],
    best_rel: &mut [u8; N_DP_MODES],
    in_d: &mut [u16; N_DP_MODES],
) {
    use std::arch::x86_64::*;

    let zero_i64 = _mm512_setzero_si512();
    let zero_i32 = _mm256_setzero_si256();
    let doid_v = _mm256_sub_epi32(
        _mm256_set1_epi32(nj_oid_rel),
        _mm256_loadu_si256(anc.oid_rel.as_ptr().add(base_slot) as *const __m256i),
    );
    let mut valid_mask = lane_mask & _mm256_cmpgt_epi32_mask(doid_v, zero_i32);
    if valid_mask == 0 {
        return;
    }

    let nj_t_v = _mm512_set1_epi64(nj_t_first);
    let ni_tf_v = _mm512_loadu_epi64(anc.t_first.as_ptr().add(base_slot));
    let c1e_6 = _mm256_set1_ps(1e-6);
    let dt_sec = _mm256_mul_ps(_mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, ni_tf_v)), c1e_6);
    let zero_f = _mm256_setzero_ps();
    valid_mask &= _mm256_cmp_ps_mask::<_CMP_GE_OQ>(dt_sec, zero_f)
        & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm256_set1_ps(180.0));
    if valid_mask == 0 {
        return;
    }

    let doid_f = _mm256_cvtepi32_ps(doid_v);
    let r_oid = _mm256_mul_ps(doid_f, _mm256_set1_ps(inv_med_doid));
    let m_short = _mm256_cmple_epi32_mask(doid_v, _mm256_set1_epi32(12))
        & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_sec, _mm256_set1_ps(1.2));
    let c2_5 = _mm256_set1_ps(2.5);
    let m_mid = _mm256_cmp_ps_mask::<_CMP_LE_OQ>(r_oid, c2_5);
    let e_oid_short = _mm256_sub_ps(_mm256_set1_ps(1.25), _mm256_mul_ps(_mm256_set1_ps(0.03), doid_f));
    let e_oid_mid = _mm256_sub_ps(_mm256_set1_ps(0.85), _mm256_mul_ps(_mm256_set1_ps(0.26), r_oid));
    let need_far = valid_mask & !(m_short | m_mid);
    let e_oid = if need_far == 0 {
        _mm256_mask_blend_ps(m_short, e_oid_mid, e_oid_short)
    } else {
        let excess = _mm256_sub_ps(r_oid, c2_5);
        let denom = _mm256_max_ps(_mm256_add_ps(_mm256_set1_ps(4.0), excess), _mm256_set1_ps(1.0));
        let e_oid_far = _mm256_sub_ps(
            _mm256_set1_ps(0.20),
            _mm256_mul_ps(_mm256_set1_ps(0.85), _mm256_div_ps(excess, denom)),
        );
        let tmp = _mm256_mask_blend_ps(m_mid, e_oid_far, e_oid_mid);
        _mm256_mask_blend_ps(m_short, tmp, e_oid_short)
    };

    let m_dt_gt_05 = valid_mask & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(dt_sec, _mm256_set1_ps(0.5));
    let overlap_pen = if m_dt_gt_05 == 0 {
        zero_f
    } else {
        let ni_tl_v = _mm512_loadu_epi64(anc.t_last.as_ptr().add(base_slot));
        let ov_sec = _mm256_mul_ps(_mm512_cvtepi64_ps(_mm512_sub_epi64(ni_tl_v, nj_t_v)), c1e_6);
        let m_ov = m_dt_gt_05 & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(ov_sec, _mm256_set1_ps(2.0));
        _mm256_maskz_mov_ps(
            m_ov,
            _mm256_min_ps(_mm256_mul_ps(_mm256_set1_ps(0.12), ov_sec), _mm256_set1_ps(0.65)),
        )
    };

    let sign_bit = _mm256_set1_ps(-0.0);
    let nj_lv_v = _mm256_set1_ps(nj_lv);
    let ni_lv_v = _mm256_loadu_ps(anc.lv.as_ptr().add(base_slot));
    let dv = _mm256_andnot_ps(sign_bit, _mm256_sub_ps(nj_lv_v, ni_lv_v));
    let ni_rw_v = _mm256_loadu_ps(anc.rw.as_ptr().add(base_slot));
    let rare = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(ni_rw_v, _mm256_set1_ps(nj_rw)));
    let m_s0 = _mm256_cmp_ps_mask::<_CMP_LT_OQ>(dv, _mm256_set1_ps(0.04));
    let c0_25 = _mm256_set1_ps(0.25);
    let m_s1 = _mm256_cmp_ps_mask::<_CMP_LT_OQ>(dv, c0_25);
    let v_s0 = _mm256_mul_ps(_mm256_set1_ps(1.15), rare);
    let v_s1 = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_set1_ps(0.90), _mm256_mul_ps(_mm256_set1_ps(2.2), dv)),
        rare,
    );
    let v_s2 = _mm256_mul_ps(
        _mm256_set1_ps(-0.55),
        _mm256_min_ps(_mm256_sub_ps(dv, c0_25), _mm256_set1_ps(1.6)),
    );
    let e_size = _mm256_mask_blend_ps(m_s0, _mm256_mask_blend_ps(m_s1, v_s2, v_s1), v_s0);

    let ni_px_v = _mm256_loadu_ps(anc.px.as_ptr().add(base_slot));
    let step_ticks = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_set1_ps(nj_px), ni_px_v),
        _mm256_set1_ps(inv_tick),
    );
    let abs_st = _mm256_andnot_ps(sign_bit, step_ticks);
    let c0_6 = _mm256_set1_ps(0.6);
    let m_p0 = _mm256_cmp_ps_mask::<_CMP_LE_OQ>(abs_st, c0_6);
    let m_p1 = _mm256_cmp_ps_mask::<_CMP_GT_OQ>(step_ticks, c0_6)
        & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(step_ticks, _mm256_set1_ps(5.5));
    let m_p2 = _mm256_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm256_set1_ps(-2.5))
        & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(step_ticks, _mm256_set1_ps(-0.6));
    let c5_0 = _mm256_set1_ps(5.0);
    let v_far = _mm256_mul_ps(
        _mm256_set1_ps(-0.22),
        _mm256_min_ps(_mm256_sub_ps(abs_st, c5_0), c5_0),
    );
    let v_p1 = _mm256_sub_ps(
        _mm256_set1_ps(0.84),
        _mm256_mul_ps(
            _mm256_set1_ps(0.09),
            _mm256_max_ps(_mm256_sub_ps(step_ticks, _mm256_set1_ps(1.0)), zero_f),
        ),
    );
    let e_p = _mm256_mask_blend_ps(m_p2, v_far, _mm256_set1_ps(0.22));
    let e_p = _mm256_mask_blend_ps(m_p1, e_p, v_p1);
    let e_price = _mm256_mask_blend_ps(m_p0, e_p, _mm256_set1_ps(0.72));

    let mut e_cxl = zero_f;
    let mut relay_mask = 0u8;
    if IS_CXL {
        let ni_tc_v = _mm512_loadu_epi64(anc.t_cxl.as_ptr().add(base_slot));
        let m_cxl_has = valid_mask & _mm512_cmpgt_epi64_mask(ni_tc_v, zero_i64);
        if m_cxl_has != 0 {
            let dt_ac = _mm256_mul_ps(_mm512_cvtepi64_ps(_mm512_sub_epi64(nj_t_v, ni_tc_v)), c1e_6);
            let c15 = _mm256_set1_ps(15.0);
            let m_dt_cxl = m_cxl_has
                & _mm256_cmp_ps_mask::<_CMP_GE_OQ>(dt_ac, _mm256_set1_ps(-0.05))
                & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(dt_ac, c15);
            if m_dt_cxl != 0 {
                let ni_lcv_v = _mm256_loadu_ps(anc.lcv.as_ptr().add(base_slot));
                let dv_rem = _mm256_andnot_ps(sign_bit, _mm256_sub_ps(nj_lv_v, ni_lcv_v));
                let best_dv = _mm256_min_ps(dv_rem, dv);
                let m_cond = m_dt_cxl
                    & _mm256_cmp_ps_mask::<_CMP_LT_OQ>(best_dv, _mm256_set1_ps(0.35))
                    & _mm256_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm256_set1_ps(-0.3))
                    & _mm256_cmp_ps_mask::<_CMP_LE_OQ>(step_ticks, _mm256_set1_ps(8.0));
                if m_cond != 0 {
                    let time_tight = _mm256_sub_ps(
                        _mm256_set1_ps(1.0),
                        _mm256_div_ps(_mm256_max_ps(dt_ac, zero_f), c15),
                    );
                    let m_sb = _mm256_cmp_ps_mask::<_CMP_GE_OQ>(step_ticks, _mm256_set1_ps(0.5));
                    let step_bonus = _mm256_mask_blend_ps(m_sb, _mm256_set1_ps(0.20), _mm256_set1_ps(0.45));
                    let ec_raw = _mm256_sub_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_set1_ps(0.85), _mm256_mul_ps(_mm256_set1_ps(0.55), time_tight)),
                            step_bonus,
                        ),
                        _mm256_mul_ps(_mm256_set1_ps(1.2), best_dv),
                    );
                    e_cxl = _mm256_maskz_mov_ps(m_cond, ec_raw);
                    relay_mask = m_cond & _mm256_cmp_ps_mask::<_CMP_GT_OQ>(e_cxl, _mm256_set1_ps(0.55));
                }
            }
        }
    }

    let m_dt_ge_015 = _mm256_cmp_ps_mask::<_CMP_GE_OQ>(dt_sec, _mm256_set1_ps(0.15));
    eval_long_mode8_dm::<1, IS_CXL>(
        base_slot, anc, nj_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[1], &mut out_deg_m[1],
        &mut best_dp[1], &mut best_p[1], &mut best_e[1], &mut sec_e[1], &mut best_dt[1], &mut best_rel[1], &mut in_d[1],
    );
    eval_long_mode8_dm::<2, IS_CXL>(
        base_slot, anc, nj_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[2], &mut out_deg_m[2],
        &mut best_dp[2], &mut best_p[2], &mut best_e[2], &mut sec_e[2], &mut best_dt[2], &mut best_rel[2], &mut in_d[2],
    );
    eval_long_mode8_dm::<3, IS_CXL>(
        base_slot, anc, nj_t_first, valid_mask, m_dt_ge_015, dt_sec, e_oid, overlap_pen, e_size, e_price, e_cxl,
        relay_mask, inv_tau[3], &mut out_deg_m[3],
        &mut best_dp[3], &mut best_p[3], &mut best_e[3], &mut sec_e[3], &mut best_dt[3], &mut best_rel[3], &mut in_d[3],
    );
}

fn forward_stage2_all4_fused_impl<const IS_CXL: bool>(
    m: usize,
    is_buy: bool,
    med_doid: f32,
    eff_tick: f32,
    sc: &mut ThreadScratch,
) {
    // dp_m / pred_dt_m / back_m 在 j=0..m 上严格先写后读，免去无用清零带宽；仅清零 out_deg_m / has_child_m
    for dm in 0..N_DP_MODES {
        sc.dp_m[dm].clear();
        sc.dp_m[dm].reserve(m);
        unsafe {
            sc.dp_m[dm].set_len(m);
        }
        sc.pred_dt_m[dm].clear();
        sc.pred_dt_m[dm].reserve(m);
        unsafe {
            sc.pred_dt_m[dm].set_len(m);
        }
        sc.back_m[dm].clear();
        sc.back_m[dm].reserve(m);
        unsafe {
            sc.back_m[dm].set_len(m);
        }
        sc.out_deg_m[dm].clear();
        sc.out_deg_m[dm].resize(m, 0);
        sc.has_child_m[dm].clear();
        sc.has_child_m[dm].resize(m, 0);
    }
    sc.margin_sum_m = [0.0; N_DP_MODES];
    sc.margin_cnt_m = [0; N_DP_MODES];

    // 平坦 L1 驻留 SoA 长程锚点表（16 桶 × 3 槽连续排布，8+1 路直接向量加载）
    let mut anc = AnchorSoA::new();
    let mut bin_len = [0usize; N_SIZE_BINS];
    let max_all_dt_us: i64 = 180_500_000;
    let inv_med_doid = 1.0f32 / med_doid;
    let inv_tick = if is_buy { 1.0f32 / eff_tick } else { -1.0f32 / eff_tick };
    let inv_tau: [f32; N_DP_MODES] = [
        0.75 / REGIMES[0].tau_dt_sec,
        0.75 / REGIMES[1].tau_dt_sec,
        0.75 / REGIMES[2].tau_dt_sec,
        0.75 / REGIMES[3].tau_dt_sec,
    ];

    let hot_oid = &sc.hot_oid[..m];
    let hot_t_first = &sc.hot_t_first[..m];
    let hot_t_last = &sc.hot_t_last[..m];
    let hot_t_cxl = &sc.hot_t_cxl[..];
    let hot_px = &sc.hot_px_vwap[..m];
    let hot_lv = &sc.hot_log_vol[..m];
    let hot_lcv = &sc.hot_log_cxl_vol[..];
    let hot_rw = &sc.hot_rare_w[..m];
    let hot_sb = &sc.hot_size_bin[..m];

    let dp_m = &mut sc.dp_m;
    let pred_dt_m = &mut sc.pred_dt_m;
    let back_m = &mut sc.back_m;
    let out_deg_m = &mut sc.out_deg_m;
    let has_child_m = &mut sc.has_child_m;
    let mut margin_sum_m = [0.0f64; N_DP_MODES];
    let mut margin_cnt_m = [0u32; N_DP_MODES];

    if !sc.oid_rel_ok {
        // 极罕见 i64 委托号跨度 > 1e9 安全回退路径
        let mut bin_idx = [[u32::MAX; ANCHORS_PER_BIN]; N_SIZE_BINS];
        for j in 0..m {
            let nj_oid = hot_oid[j];
            let nj_t_first = hot_t_first[j];
            let nj_px = hot_px[j];
            let nj_lv = hot_lv[j];
            let nj_rw = hot_rw[j];
            let sb = hot_sb[j] as usize;
            let lo_local = j.saturating_sub(LOCAL_LOOKBACK);
            let mut best_dp = [0.0f32; N_DP_MODES];
            let mut best_p = [u32::MAX; N_DP_MODES];
            let mut best_e = [0.0f32; N_DP_MODES];
            let mut sec_e = [0.0f32; N_DP_MODES];
            let mut best_dt = [-1.0f32; N_DP_MODES];
            let mut best_rel = [0u8; N_DP_MODES];
            let mut in_d = [0u16; N_DP_MODES];
            let mut back = j;
            while back > lo_local {
                back -= 1;
                if nj_t_first - hot_t_first[back] > max_all_dt_us {
                    break;
                }
                eval_and_update_scalar::<IS_CXL, true>(
                    back, nj_oid, nj_t_first, nj_px, nj_lv, nj_rw, hot_oid, hot_t_first, hot_t_last,
                    hot_t_cxl, hot_px, hot_lv, hot_lcv, hot_rw, inv_med_doid, inv_tick, &inv_tau,
                    pred_dt_m, dp_m, out_deg_m, &mut best_dp, &mut best_p, &mut best_e, &mut sec_e,
                    &mut best_dt, &mut best_rel, &mut in_d,
                );
            }
            if lo_local > 0 {
                let b_lo = sb.saturating_sub(1);
                let b_hi = (sb + 2).min(N_SIZE_BINS);
                for b in b_lo..b_hi {
                    for slot in 0..bin_len[b] {
                        let i = bin_idx[b][slot] as usize;
                        if i < lo_local && nj_t_first - hot_t_first[i] <= max_all_dt_us {
                            eval_and_update_scalar::<IS_CXL, false>(
                                i, nj_oid, nj_t_first, nj_px, nj_lv, nj_rw, hot_oid, hot_t_first,
                                hot_t_last, hot_t_cxl, hot_px, hot_lv, hot_lcv, hot_rw, inv_med_doid,
                                inv_tick, &inv_tau, pred_dt_m, dp_m, out_deg_m, &mut best_dp,
                                &mut best_p, &mut best_e, &mut sec_e, &mut best_dt, &mut best_rel,
                                &mut in_d,
                            );
                        }
                    }
                }
            }
            for dm in 0..N_DP_MODES {
                dp_m[dm][j] = best_dp[dm];
                pred_dt_m[dm][j] = best_dt[dm];
                let bp = best_p[dm];
                let ind = in_d[dm];
                back_m[dm][j] = ModeBack {
                    pred: bp,
                    pred_edge: best_e[dm],
                    in_deg: ind,
                    pred_relay: if IS_CXL { best_rel[dm] } else { 0 },
                    _pad: 0,
                };
                if ind >= 2 {
                    margin_sum_m[dm] += (best_e[dm] - sec_e[dm]) as f64;
                    margin_cnt_m[dm] += 1;
                }
                if bp != u32::MAX {
                    has_child_m[dm][bp as usize] = 1;
                }
            }
            let len = bin_len[sb];
            if len < ANCHORS_PER_BIN {
                bin_idx[sb][len] = j as u32;
                bin_len[sb] = len + 1;
            } else {
                bin_idx[sb][0] = bin_idx[sb][1];
                bin_idx[sb][1] = bin_idx[sb][2];
                bin_idx[sb][2] = j as u32;
            }
        }
        sc.margin_sum_m = margin_sum_m;
        sc.margin_cnt_m = margin_cnt_m;
        return;
    }

    let hot_oid_rel = &sc.hot_oid_rel[..m];

    for j in 0..m {
        let nj_oid = hot_oid[j];
        let nj_oid_rel = hot_oid_rel[j];
        let nj_t_first = hot_t_first[j];
        let nj_px = hot_px[j];
        let nj_lv = hot_lv[j];
        let nj_rw = hot_rw[j];
        let sb = hot_sb[j] as usize;
        let lo_local = j.saturating_sub(LOCAL_LOOKBACK);

        let mut best_dp = [0.0f32; N_DP_MODES];
        let mut best_p = [u32::MAX; N_DP_MODES];
        let mut best_e = [0.0f32; N_DP_MODES];
        let mut sec_e = [0.0f32; N_DP_MODES];
        let mut best_dt = [-1.0f32; N_DP_MODES];
        let mut best_rel = [0u8; N_DP_MODES];
        let mut in_d = [0u16; N_DP_MODES];

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512bw",
            target_feature = "avx512vl"
        ))]
        {
            if j >= LOCAL_LOOKBACK {
                if nj_t_first - hot_t_first[j - 1] <= max_all_dt_us {
                    unsafe {
                        // 16 路全宽 AVX-512 一次扫完 [j-16..j]，再以 8 路扫完 [j-24..j-16]
                        eval_local_chunk16_avx512::<IS_CXL>(
                            j - 16,
                            nj_oid_rel,
                            nj_t_first,
                            nj_px,
                            nj_lv,
                            nj_rw,
                            hot_oid_rel,
                            hot_t_first,
                            hot_t_last,
                            hot_t_cxl,
                            hot_px,
                            hot_lv,
                            hot_lcv,
                            hot_rw,
                            inv_med_doid,
                            inv_tick,
                            &inv_tau,
                            pred_dt_m,
                            dp_m,
                            out_deg_m,
                            &mut best_dp,
                            &mut best_p,
                            &mut best_e,
                            &mut sec_e,
                            &mut best_dt,
                            &mut best_rel,
                            &mut in_d,
                        );
                        if nj_t_first - hot_t_first[j - 16] <= max_all_dt_us {
                            eval_local_chunk8_avx512::<IS_CXL>(
                                j - 24,
                                nj_oid_rel,
                                nj_t_first,
                                nj_px,
                                nj_lv,
                                nj_rw,
                                hot_oid_rel,
                                hot_t_first,
                                hot_t_last,
                                hot_t_cxl,
                                hot_px,
                                hot_lv,
                                hot_lcv,
                                hot_rw,
                                inv_med_doid,
                                inv_tick,
                                &inv_tau,
                                pred_dt_m,
                                dp_m,
                                out_deg_m,
                                &mut best_dp,
                                &mut best_p,
                                &mut best_e,
                                &mut sec_e,
                                &mut best_dt,
                                &mut best_rel,
                                &mut in_d,
                            );
                        }
                    }
                }
            } else {
                let mut back = j;
                while back > lo_local {
                    back -= 1;
                    if nj_t_first - hot_t_first[back] > max_all_dt_us {
                        break;
                    }
                    eval_and_update_scalar::<IS_CXL, true>(
                        back,
                        nj_oid,
                        nj_t_first,
                        nj_px,
                        nj_lv,
                        nj_rw,
                        hot_oid,
                        hot_t_first,
                        hot_t_last,
                        hot_t_cxl,
                        hot_px,
                        hot_lv,
                        hot_lcv,
                        hot_rw,
                        inv_med_doid,
                        inv_tick,
                        &inv_tau,
                        pred_dt_m,
                        dp_m,
                        out_deg_m,
                        &mut best_dp,
                        &mut best_p,
                        &mut best_e,
                        &mut sec_e,
                        &mut best_dt,
                        &mut best_rel,
                        &mut in_d,
                    );
                }
            }
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512bw",
            target_feature = "avx512vl"
        )))]
        {
            let mut back = j;
            while back > lo_local {
                back -= 1;
                if nj_t_first - hot_t_first[back] > max_all_dt_us {
                    break;
                }
                eval_and_update_scalar::<IS_CXL, true>(
                    back,
                    nj_oid,
                    nj_t_first,
                    nj_px,
                    nj_lv,
                    nj_rw,
                    hot_oid,
                    hot_t_first,
                    hot_t_last,
                    hot_t_cxl,
                    hot_px,
                    hot_lv,
                    hot_lcv,
                    hot_rw,
                    inv_med_doid,
                    inv_tick,
                    &inv_tau,
                    pred_dt_m,
                    dp_m,
                    out_deg_m,
                    &mut best_dp,
                    &mut best_p,
                    &mut best_e,
                    &mut sec_e,
                    &mut best_dt,
                    &mut best_rel,
                    &mut in_d,
                );
            }
        }

        // 2) 长程锚点平坦 SoA 直接向量评估（相邻 3 桶 6~9 槽位连续排布，单指令过滤 idx < lo_local）
        if lo_local > 0 {
            let b_lo = sb.saturating_sub(1);
            let base_slot = b_lo * ANCHORS_PER_BIN;
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512dq",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ))]
            {
                use std::arch::x86_64::*;
                let slot_mask: u16 = if sb == 0 || sb == N_SIZE_BINS - 1 {
                    0x3F
                } else {
                    0x1FF
                };
                unsafe {
                    let idx_v = _mm512_loadu_epi32(anc.idx.as_ptr().add(base_slot) as *const i32);
                    let m_idx: u16 =
                        slot_mask & _mm512_cmplt_epu32_mask(idx_v, _mm512_set1_epi32(lo_local as i32));
                    if m_idx != 0 {
                        let m_lo = (m_idx & 0xFF) as u8;
                        if m_lo != 0 {
                            eval_long_soa8_avx512::<IS_CXL>(
                                base_slot,
                                m_lo,
                                &anc,
                                nj_oid_rel,
                                nj_t_first,
                                nj_px,
                                nj_lv,
                                nj_rw,
                                inv_med_doid,
                                inv_tick,
                                &inv_tau,
                                out_deg_m,
                                &mut best_dp,
                                &mut best_p,
                                &mut best_e,
                                &mut sec_e,
                                &mut best_dt,
                                &mut best_rel,
                                &mut in_d,
                            );
                        }
                        if (m_idx & 0x100) != 0 {
                            eval_long_soa_one::<IS_CXL>(
                                base_slot + 8,
                                &anc,
                                nj_oid_rel,
                                nj_t_first,
                                nj_px,
                                nj_lv,
                                nj_rw,
                                inv_med_doid,
                                inv_tick,
                                &inv_tau,
                                out_deg_m,
                                &mut best_dp,
                                &mut best_p,
                                &mut best_e,
                                &mut sec_e,
                                &mut best_dt,
                                &mut best_rel,
                                &mut in_d,
                            );
                        }
                    }
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512dq",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            )))]
            {
                let b_hi = (sb + 2).min(N_SIZE_BINS);
                let lo_u32 = lo_local as u32;
                let end_slot = b_hi * ANCHORS_PER_BIN;
                for slot in base_slot..end_slot {
                    if anc.idx[slot] < lo_u32 {
                        eval_long_soa_one::<IS_CXL>(
                            slot,
                            &anc,
                            nj_oid_rel,
                            nj_t_first,
                            nj_px,
                            nj_lv,
                            nj_rw,
                            inv_med_doid,
                            inv_tick,
                            &inv_tau,
                            out_deg_m,
                            &mut best_dp,
                            &mut best_p,
                            &mut best_e,
                            &mut sec_e,
                            &mut best_dt,
                            &mut best_rel,
                            &mut in_d,
                        );
                    }
                }
            }
        }

        for dm in 0..N_DP_MODES {
            dp_m[dm][j] = best_dp[dm];
            pred_dt_m[dm][j] = best_dt[dm];
            let bp = best_p[dm];
            let ind = in_d[dm];
            back_m[dm][j] = ModeBack {
                pred: bp,
                pred_edge: best_e[dm],
                in_deg: ind,
                pred_relay: if IS_CXL { best_rel[dm] } else { 0 },
                _pad: 0,
            };
            if ind >= 2 {
                margin_sum_m[dm] += (best_e[dm] - sec_e[dm]) as f64;
                margin_cnt_m[dm] += 1;
            }
            if bp != u32::MAX {
                has_child_m[dm][bp as usize] = 1;
            }
        }

        // 更新 SoA 长程锚点表（保持同桶 3 槽严格最老到最新顺序）
        let s = sb * ANCHORS_PER_BIN;
        let len = bin_len[sb];
        if len < ANCHORS_PER_BIN {
            let dst = s + len;
            anc.idx[dst] = j as u32;
            anc.oid_rel[dst] = nj_oid_rel;
            anc.t_first[dst] = nj_t_first;
            anc.t_last[dst] = hot_t_last[j];
            if IS_CXL {
                anc.t_cxl[dst] = hot_t_cxl[j];
                anc.lcv[dst] = hot_lcv[j];
            }
            anc.px[dst] = nj_px;
            anc.lv[dst] = nj_lv;
            anc.rw[dst] = nj_rw;
            anc.p_dt[0][dst] = best_dt[1];
            anc.p_dt[1][dst] = best_dt[2];
            anc.p_dt[2][dst] = best_dt[3];
            anc.dp[0][dst] = best_dp[1];
            anc.dp[1][dst] = best_dp[2];
            anc.dp[2][dst] = best_dp[3];
            bin_len[sb] = len + 1;
        } else {
            anc.idx[s] = anc.idx[s + 1];
            anc.idx[s + 1] = anc.idx[s + 2];
            anc.idx[s + 2] = j as u32;
            anc.oid_rel[s] = anc.oid_rel[s + 1];
            anc.oid_rel[s + 1] = anc.oid_rel[s + 2];
            anc.oid_rel[s + 2] = nj_oid_rel;
            anc.t_first[s] = anc.t_first[s + 1];
            anc.t_first[s + 1] = anc.t_first[s + 2];
            anc.t_first[s + 2] = nj_t_first;
            anc.t_last[s] = anc.t_last[s + 1];
            anc.t_last[s + 1] = anc.t_last[s + 2];
            anc.t_last[s + 2] = hot_t_last[j];
            if IS_CXL {
                anc.t_cxl[s] = anc.t_cxl[s + 1];
                anc.t_cxl[s + 1] = anc.t_cxl[s + 2];
                anc.t_cxl[s + 2] = hot_t_cxl[j];
                anc.lcv[s] = anc.lcv[s + 1];
                anc.lcv[s + 1] = anc.lcv[s + 2];
                anc.lcv[s + 2] = hot_lcv[j];
            }
            anc.px[s] = anc.px[s + 1];
            anc.px[s + 1] = anc.px[s + 2];
            anc.px[s + 2] = nj_px;
            anc.lv[s] = anc.lv[s + 1];
            anc.lv[s + 1] = anc.lv[s + 2];
            anc.lv[s + 2] = nj_lv;
            anc.rw[s] = anc.rw[s + 1];
            anc.rw[s + 1] = anc.rw[s + 2];
            anc.rw[s + 2] = nj_rw;
            anc.p_dt[0][s] = anc.p_dt[0][s + 1];
            anc.p_dt[0][s + 1] = anc.p_dt[0][s + 2];
            anc.p_dt[0][s + 2] = best_dt[1];
            anc.p_dt[1][s] = anc.p_dt[1][s + 1];
            anc.p_dt[1][s + 1] = anc.p_dt[1][s + 2];
            anc.p_dt[1][s + 2] = best_dt[2];
            anc.p_dt[2][s] = anc.p_dt[2][s + 1];
            anc.p_dt[2][s + 1] = anc.p_dt[2][s + 2];
            anc.p_dt[2][s + 2] = best_dt[3];
            anc.dp[0][s] = anc.dp[0][s + 1];
            anc.dp[0][s + 1] = anc.dp[0][s + 2];
            anc.dp[0][s + 2] = best_dp[1];
            anc.dp[1][s] = anc.dp[1][s + 1];
            anc.dp[1][s + 1] = anc.dp[1][s + 2];
            anc.dp[1][s + 2] = best_dp[2];
            anc.dp[2][s] = anc.dp[2][s + 1];
            anc.dp[2][s + 1] = anc.dp[2][s + 2];
            anc.dp[2][s + 2] = best_dp[3];
        }
    }

    sc.margin_sum_m = margin_sum_m;
    sc.margin_cnt_m = margin_cnt_m;
}

/// 四模式单趟融合前向动态规划（按模式连续 SoA + 16/8 路 AVX-512 精确评分 + 平坦 L1 SoA 长程锚点，逐位等价）
fn forward_stage2_all4_fused(
    m: usize,
    is_buy: bool,
    is_cxl_stream: bool,
    med_doid: f32,
    eff_tick: f32,
    sc: &mut ThreadScratch,
) {
    if is_cxl_stream {
        forward_stage2_all4_fused_impl::<true>(m, is_buy, med_doid, eff_tick, sc);
    } else {
        forward_stage2_all4_fused_impl::<false>(m, is_buy, med_doid, eff_tick, sc);
    }
}

const SPEC_NB: usize = 2048;
const CNT_HIST_LEN: usize = 1024;

#[inline]
fn build_spec_summary(
    n10_v: f64,
    n50_v: f64,
    n75_v: f64,
    n90_v: f64,
    l50_i: usize,
    l90_i: usize,
    max_v: f64,
    top5_sum: f64,
    k_len: usize,
    tot: f64,
    sq_raw: f64,
    asm_w: f64,
    island_w: f64,
) -> SpecSummary {
    let n10_s = n10_v / tot;
    let n50_s = n50_v / tot;
    let n75_s = n75_v / tot;
    let n90_s = n90_v / tot;
    let aun_s = sq_raw / (tot * tot);
    let kf = k_len as f64;
    let l50_f = l50_i as f64;
    let l90_f = l90_i as f64;
    let max_share = max_v / tot;
    let top5_share = top5_sum / tot;
    let slope_10_90 = (n10_s - n90_s) / (n10_s + n90_s + 1e-12);

    SpecSummary {
        vals: [
            n50_s as f32,
            n75_s as f32,
            n90_s as f32,
            aun_s as f32,
            (l50_f / kf) as f32,
            (l90_f / kf) as f32,
            (1.0 + l50_f).ln() as f32,
            max_share as f32,
            top5_share as f32,
            slope_10_90 as f32,
            (asm_w / tot) as f32,
            (island_w / tot) as f32,
        ],
        raw_n50: n50_v,
        raw_aun_norm: aun_s,
        raw_l50: l50_f,
    }
}

/// 正实数权重谱系精确计算（小数组直接排，常规大数组走 11-bit MSB 桶化精确加权选择，仅排序命中的边界桶）
#[allow(clippy::too_many_arguments)]
fn eval_spectrum_f32(
    weights: &[f32],
    tot: f64,
    sq_raw: f64,
    asm_w: f64,
    island_w: f64,
    radix_tmp: &mut Vec<f32>,
    b_cnt: &mut Vec<u32>,
    b_sum: &mut Vec<f64>,
    b_off: &mut Vec<u32>,
) -> SpecSummary {
    let k_len = weights.len();
    if k_len == 0 || tot <= 0.0 {
        return SpecSummary {
            vals: [f32::NAN; N_SPEC_METRICS],
            raw_n50: f64::NAN,
            raw_aun_norm: f64::NAN,
            raw_l50: f64::NAN,
        };
    }

    let (n10_v, n50_v, n75_v, n90_v, l50_i, l90_i, max_v, top5_sum);

    if k_len < 256 {
        let targets_core = [0.10, 0.50, 0.75, 0.90];
        radix_tmp.clear();
        radix_tmp.extend_from_slice(weights);
        radix_tmp.sort_unstable_by(|a, b| b.to_bits().cmp(&a.to_bits()));
        let mut nx_val = [0.0f64; 4];
        let mut lx_val = [k_len; 4];
        let mut cum = 0.0f64;
        let mut t_ptr = 0usize;
        for r in 0..k_len {
            let w = radix_tmp[r] as f64;
            cum += w;
            let frac = cum / tot;
            while t_ptr < 4 && frac + 1e-12 >= targets_core[t_ptr] {
                nx_val[t_ptr] = w;
                lx_val[t_ptr] = r + 1;
                t_ptr += 1;
            }
            if t_ptr >= 4 {
                break;
            }
        }
        while t_ptr < 4 {
            nx_val[t_ptr] = radix_tmp[k_len - 1] as f64;
            lx_val[t_ptr] = k_len;
            t_ptr += 1;
        }
        n10_v = nx_val[0];
        n50_v = nx_val[1];
        n75_v = nx_val[2];
        n90_v = nx_val[3];
        l50_i = lx_val[1];
        l90_i = lx_val[3];
        max_v = radix_tmp[0] as f64;
        let mut t5 = 0.0f64;
        for r in 0..k_len.min(5) {
            t5 += radix_tmp[r] as f64;
        }
        top5_sum = t5;
    } else {
        let targets_core = [0.10, 0.50, 0.75, 0.90];
        if b_cnt.len() < SPEC_NB {
            b_cnt.resize(SPEC_NB, 0);
            b_sum.resize(SPEC_NB, 0.0);
            b_off.resize(SPEC_NB, u32::MAX);
        }
        let mut min_b = SPEC_NB;
        let mut max_b = 0usize;
        for &w in weights {
            let b = (w.to_bits() >> 20) as usize;
            b_cnt[b] += 1;
            b_sum[b] += w as f64;
            if b < min_b {
                min_b = b;
            }
            if b > max_b {
                max_b = b;
            }
        }

        #[derive(Clone, Copy, Default)]
        struct ActiveBucket {
            start: usize,
            len: usize,
            cum_above: f64,
            r_above: usize,
        }
        let mut active = [ActiveBucket::default(); 64];
        let mut n_act = 0usize;
        let mut tot_act = 0usize;
        let mut cum_above = 0.0f64;
        let mut r_above = 0usize;
        let eps_w = 1e-9 * tot;
        let t_thr = [
            targets_core[0] * tot,
            targets_core[1] * tot,
            targets_core[2] * tot,
            targets_core[3] * tot,
        ];

        let mut b = max_b;
        loop {
            let c = b_cnt[b] as usize;
            if c > 0 {
                let next_cum = cum_above + b_sum[b];
                let mut need = r_above < 5;
                if !need {
                    for &th in &t_thr {
                        if cum_above <= th + eps_w && next_cum >= th - eps_w {
                            need = true;
                            break;
                        }
                    }
                }
                if need && n_act < active.len() {
                    b_off[b] = tot_act as u32;
                    active[n_act] = ActiveBucket {
                        start: tot_act,
                        len: c,
                        cum_above,
                        r_above,
                    };
                    n_act += 1;
                    tot_act += c;
                }
                cum_above = next_cum;
                r_above += c;
            }
            if b == min_b {
                break;
            }
            b -= 1;
        }

        radix_tmp.resize(tot_act, 0.0);
        for &w in weights {
            let bi = (w.to_bits() >> 20) as usize;
            let pos = b_off[bi];
            if pos != u32::MAX {
                radix_tmp[pos as usize] = w;
                b_off[bi] = pos + 1;
            }
        }

        let mut nx_val = [0.0f64; 4];
        let mut lx_val = [k_len; 4];
        let mut t_ptr = 0usize;
        let mut top5_collected = 0usize;
        let mut t5 = 0.0f64;
        let mut mv = 0.0f64;

        for ai in 0..n_act {
            let ab = active[ai];
            let sl = &mut radix_tmp[ab.start..ab.start + ab.len];
            sl.sort_unstable_by(|x, y| y.to_bits().cmp(&x.to_bits()));
            let mut cum = ab.cum_above;
            let mut r = ab.r_above;
            for &wf in sl.iter() {
                let w = wf as f64;
                if top5_collected < 5 {
                    if top5_collected == 0 {
                        mv = w;
                    }
                    t5 += w;
                    top5_collected += 1;
                }
                cum += w;
                r += 1;
                let frac = cum / tot;
                while t_ptr < 4 && frac + 1e-12 >= targets_core[t_ptr] {
                    nx_val[t_ptr] = w;
                    lx_val[t_ptr] = r;
                    t_ptr += 1;
                }
            }
        }
        if t_ptr < 4 {
            let mut min_w = f32::INFINITY;
            for &w in weights {
                if w < min_w {
                    min_w = w;
                }
            }
            while t_ptr < 4 {
                nx_val[t_ptr] = min_w as f64;
                lx_val[t_ptr] = k_len;
                t_ptr += 1;
            }
        }

        for bi in min_b..=max_b {
            b_cnt[bi] = 0;
            b_sum[bi] = 0.0;
            b_off[bi] = u32::MAX;
        }

        n10_v = nx_val[0];
        n50_v = nx_val[1];
        n75_v = nx_val[2];
        n90_v = nx_val[3];
        l50_i = lx_val[1];
        l90_i = lx_val[3];
        max_v = mv;
        top5_sum = t5;
    }

    build_spec_summary(
        n10_v, n50_v, n75_v, n90_v, l50_i, l90_i, max_v, top5_sum, k_len, tot, sq_raw, asm_w,
        island_w,
    )
}

/// 正整数笔数权重（cnt）的 O(K) 零排序计数直方图精确谱系计算（与全排序逐位一致）
fn eval_spectrum_cnt(
    hist: &[u32; CNT_HIST_LEN],
    max_small: usize,
    overflow: &mut Vec<f32>,
    k_len: usize,
    tot: f64,
    sq_raw: f64,
    asm_w: f64,
    island_w: f64,
) -> SpecSummary {
    if k_len == 0 || tot <= 0.0 {
        return SpecSummary {
            vals: [f32::NAN; N_SPEC_METRICS],
            raw_n50: f64::NAN,
            raw_aun_norm: f64::NAN,
            raw_l50: f64::NAN,
        };
    }
    let targets_core = [0.10, 0.50, 0.75, 0.90];
    let mut nx_val = [0.0f64; 4];
    let mut lx_val = [k_len; 4];
    let mut t_ptr = 0usize;
    let mut cum = 0.0f64;
    let mut r = 0usize;
    let mut top5_collected = 0usize;
    let mut t5 = 0.0f64;
    let mut mv = 0.0f64;

    if !overflow.is_empty() {
        overflow.sort_unstable_by(|a, b| b.to_bits().cmp(&a.to_bits()));
        for &wf in overflow.iter() {
            let w = wf as f64;
            if top5_collected < 5 {
                if top5_collected == 0 {
                    mv = w;
                }
                t5 += w;
                top5_collected += 1;
            }
            cum += w;
            r += 1;
            let frac = cum / tot;
            while t_ptr < 4 && frac + 1e-12 >= targets_core[t_ptr] {
                nx_val[t_ptr] = w;
                lx_val[t_ptr] = r;
                t_ptr += 1;
            }
        }
    }

    let mut min_w = f64::INFINITY;
    let mut c = max_small;
    while c >= 1 {
        let cnt = hist[c] as usize;
        if cnt > 0 {
            let w = c as f64;
            min_w = w;
            if top5_collected < 5 {
                let take = (5 - top5_collected).min(cnt);
                if top5_collected == 0 {
                    mv = w;
                }
                t5 += (take as f64) * w;
                top5_collected += take;
            }
            let next_cum = cum + (cnt as f64) * w;
            while t_ptr < 4 && (next_cum / tot) + 1e-12 >= targets_core[t_ptr] {
                let raw_step = (((targets_core[t_ptr] - 1e-12) * tot - cum) / w).ceil();
                let mut step = if raw_step <= 1.0 {
                    1usize
                } else if raw_step >= cnt as f64 {
                    cnt
                } else {
                    raw_step as usize
                };
                while step > 1 && ((cum + ((step - 1) as f64) * w) / tot) + 1e-12 >= targets_core[t_ptr] {
                    step -= 1;
                }
                while step < cnt && ((cum + (step as f64) * w) / tot) + 1e-12 < targets_core[t_ptr] {
                    step += 1;
                }
                nx_val[t_ptr] = w;
                lx_val[t_ptr] = r + step;
                t_ptr += 1;
            }
            cum = next_cum;
            r += cnt;
            if t_ptr >= 4 && top5_collected >= 5 {
                break;
            }
        }
        c -= 1;
    }

    if t_ptr < 4 {
        let fallback_w = if min_w.is_finite() {
            min_w
        } else {
            overflow.last().copied().unwrap_or(1.0) as f64
        };
        while t_ptr < 4 {
            nx_val[t_ptr] = fallback_w;
            lx_val[t_ptr] = k_len;
            t_ptr += 1;
        }
    }

    build_spec_summary(
        nx_val[0], nx_val[1], nx_val[2], nx_val[3], lx_val[1], lx_val[3], mv, t5, k_len, tot,
        sq_raw, asm_w, island_w,
    )
}

/// Stage 1 零 ScaffoldItem 融合三权重谱系计算（直接单趟扫描 64B ExtNode）
fn eval_stage1_all_weights(m: usize, sc: &mut ThreadScratch) -> [SpecSummary; N_WEIGHTS] {
    sc.w_amt.clear();
    sc.w_vol.clear();
    sc.cnt_overflow.clear();
    sc.w_amt.reserve(m);
    sc.w_vol.reserve(m);
    let mut cnt_hist = [0u32; CNT_HIST_LEN];
    let mut max_small_cnt = 0usize;

    let mut tot = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut asm = [0.0f64; 3];
    let mut isl = [0.0f64; 3];

    let ext_nodes = &sc.ext_nodes[..m];
    let w_amt = &mut sc.w_amt;
    let w_vol = &mut sc.w_vol;
    let cnt_overflow = &mut sc.cnt_overflow;
    for nd in ext_nodes {
        let is_mr = (nd.flags & 1) != 0;
        let is_si = (nd.flags & 2) != 0;
        let wa = nd.amt;
        w_amt.push(wa as f32);
        tot[0] += wa;
        sq[0] += wa * wa;

        let wv = nd.vol;
        w_vol.push(wv as f32);
        tot[1] += wv;
        sq[1] += wv * wv;

        let ci = nd.cnt as usize;
        let wc = nd.cnt as f64;
        if ci < CNT_HIST_LEN {
            cnt_hist[ci] += 1;
            if ci > max_small_cnt {
                max_small_cnt = ci;
            }
        } else {
            cnt_overflow.push(nd.cnt as f32);
        }
        tot[2] += wc;
        sq[2] += wc * wc;

        if is_mr {
            asm[0] += wa;
            asm[1] += wv;
            asm[2] += wc;
        }
        if is_si {
            isl[0] += wa;
            isl[1] += wv;
            isl[2] += wc;
        }
    }

    let s0 = eval_spectrum_f32(
        &sc.w_amt,
        tot[0],
        sq[0],
        asm[0],
        isl[0],
        &mut sc.radix_tmp,
        &mut sc.spec_b_cnt,
        &mut sc.spec_b_sum,
        &mut sc.spec_b_off,
    );
    let s1 = eval_spectrum_f32(
        &sc.w_vol,
        tot[1],
        sq[1],
        asm[1],
        isl[1],
        &mut sc.radix_tmp,
        &mut sc.spec_b_cnt,
        &mut sc.spec_b_sum,
        &mut sc.spec_b_off,
    );
    let s2 = eval_spectrum_cnt(
        &cnt_hist,
        max_small_cnt,
        &mut sc.cnt_overflow,
        m,
        tot[2],
        sq[2],
        asm[2],
        isl[2],
    );
    [s0, s1, s2]
}

/// 针对 `order_keys`（高 32 位 = !dp_bits，低 32 位 = !k 已天然升序）的稳定 3 趟基数排序（O(K) 零比较）
fn radix_sort_order_keys_u64(keys: &mut Vec<u64>, tmp: &mut Vec<u64>) {
    let n = keys.len();
    if n < 512 {
        keys.sort_unstable();
        return;
    }
    tmp.resize(n, 0);
    let mut cnt0 = [0u32; 2048];
    let mut cnt1 = [0u32; 2048];
    let mut cnt2 = [0u32; 1024];
    let first_top = (keys[0] >> 54) as usize;
    let mut same_top = true;
    for &k in keys.iter() {
        let hi = (k >> 32) as usize;
        cnt0[hi & 0x7FF] += 1;
        cnt1[(hi >> 11) & 0x7FF] += 1;
        let b2 = hi >> 22;
        cnt2[b2] += 1;
        if b2 != first_top {
            same_top = false;
        }
    }
    let mut acc = 0u32;
    for c in cnt0.iter_mut() {
        let t = *c;
        *c = acc;
        acc += t;
    }
    for &k in keys.iter() {
        let b = ((k >> 32) as usize) & 0x7FF;
        let p = cnt0[b] as usize;
        tmp[p] = k;
        cnt0[b] = (p + 1) as u32;
    }

    acc = 0;
    for c in cnt1.iter_mut() {
        let t = *c;
        *c = acc;
        acc += t;
    }
    for &k in tmp.iter() {
        let b = ((k >> 43) as usize) & 0x7FF;
        let p = cnt1[b] as usize;
        keys[p] = k;
        cnt1[b] = (p + 1) as u32;
    }

    if !same_top {
        acc = 0;
        for c in cnt2.iter_mut() {
            let t = *c;
            *c = acc;
            acc += t;
        }
        for &k in keys.iter() {
            let b = (k >> 54) as usize;
            let p = cnt2[b] as usize;
            tmp[p] = k;
            cnt2[b] = (p + 1) as u32;
        }
        std::mem::swap(keys, tmp);
    }
}

/// Stage 2 融合提取 + 三权重谱系 + 14 项深度指标一步算完（零 ScaffoldItem，64B ExtNode + 2 节点快路径 + 叶节点基数排序）
#[allow(clippy::too_many_arguments)]
fn extract_and_eval_fused_mode(
    m: usize,
    dm: usize,
    s1_amt: &SpecSummary,
    win_span_sec: f64,
    is_cxl_stream: bool,
    sc: &mut ThreadScratch,
    out_dp_deep: &mut [f32],
) -> ([SpecSummary; N_WEIGHTS], f32, f32) {
    for v in out_dp_deep.iter_mut() {
        *v = f32::NAN;
    }
    if m == 0 {
        let empty = [SpecSummary {
            vals: [f32::NAN; N_SPEC_METRICS],
            raw_n50: f64::NAN,
            raw_aun_norm: f64::NAN,
            raw_l50: f64::NAN,
        }; N_WEIGHTS];
        return (empty, f32::NAN, 0.0);
    }

    let back_sl = &sc.back_m[dm][..m];
    let out_deg = &sc.out_deg_m[dm][..m];
    let dp_sl = &sc.dp_m[dm][..m];
    let has_child = &sc.has_child_m[dm][..m];

    let mut fork_nodes = 0u32;
    sc.order_keys.clear();
    sc.order_keys.reserve(m + 1);
    // 逆序无分支扫描 k：零分支误预测写入叶节点打包键（高 32 位 !dp_bits，低 32 位 !k 天然升序）
    let out_ptr = sc.order_keys.as_mut_ptr();
    let mut n_leaves = 0usize;
    let mut k = m;
    while k > 0 {
        k -= 1;
        let bk = &back_sl[k];
        fork_nodes += u32::from(bk.in_deg >= 2 || out_deg[k] >= 2);
        let is_leaf = (has_child[k] == 0) & (bk.pred != u32::MAX);
        let key = ((dp_sl[k].to_bits() as u64) << 32) | (k as u64);
        unsafe {
            *out_ptr.add(n_leaves) = !key;
        }
        n_leaves += is_leaf as usize;
    }
    unsafe {
        sc.order_keys.set_len(n_leaves);
    }
    let fork_rate = (fork_nodes as f32) / (m as f32);
    let margin_cnt = sc.margin_cnt_m[dm];
    let fork_margin = if margin_cnt > 0 {
        (sc.margin_sum_m[dm] / margin_cnt as f64) as f32
    } else {
        0.0
    };

    radix_sort_order_keys_u64(&mut sc.order_keys, &mut sc.order_keys_tmp);

    sc.used.clear();
    sc.used.resize(m, 0);
    sc.w_amt.clear();
    sc.w_vol.clear();
    sc.cnt_overflow.clear();
    sc.w_amt.reserve(m);
    sc.w_vol.reserve(m);

    let mut cnt_hist = [0u32; CNT_HIST_LEN];
    let mut max_small_cnt = 0usize;
    let mut cnt_k_len = 0usize;
    let mut tot = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut asm = [0.0f64; 3];
    let mut isl = [0.0f64; 3];

    let mut tot_amt_all = 0.0f64;
    let mut multi_amt = 0.0f64;
    let mut mult_w = 0.0f64;
    let mut span_w = 0.0f64;
    let mut score_w = 0.0f64;
    let mut slope_w = 0.0f64;
    let mut oid_w = 0.0f64;
    let mut cv_w = 0.0f64;
    let mut relay_amt = 0.0f64;

    let ln32_lut = get_ln_f32_lut();
    let ln64_lut = get_ln_f64_lut();
    let ext_nodes = &sc.ext_nodes[..m];
    let back_sl = &sc.back_m[dm][..m];
    let order_keys = &sc.order_keys[..];
    let used = &mut sc.used[..m];
    let chain_buf = &mut sc.chain_buf;
    let w_amt = &mut sc.w_amt;
    let w_vol = &mut sc.w_vol;
    let cnt_overflow = &mut sc.cnt_overflow;

    for &key in order_keys {
        let end_v = ((!key) & 0xFFFF_FFFF) as usize;
        // 定理：order_keys 全是 has_child==0 的叶节点，故 used[end_v] 恒为 0 且 pred != u32::MAX
        let p0 = back_sl[end_v].pred as usize;
        if used[p0] != 0 {
            continue;
        }
        let p1 = back_sl[p0].pred;

        let (amt, vol, cnt_u, n_contigs, first_u, last_u, score_mean, mean_log_doid, dt_cv, relay_edges) =
            if p1 == u32::MAX || used[p1 as usize] != 0 {
                // 2 节点高频快路径：免 chain_buf / reverse / dt_var / sqrt / 除法
                used[p0] = 1;
                used[end_v] = 1;
                let n0 = &ext_nodes[p0];
                let n1 = &ext_nodes[end_v];
                let doid = (n1.oid - n0.oid).max(1);
                let bk1 = &back_sl[end_v];
                (
                    n0.amt + n1.amt,
                    n0.vol + n1.vol,
                    n0.cnt + n1.cnt,
                    2u32,
                    p0,
                    end_v,
                    bk1.pred_edge as f64,
                    ln_f32_with_lut(ln32_lut, doid) as f64,
                    0.0f64,
                    bk1.pred_relay as u32,
                )
            } else {
                chain_buf.clear();
                chain_buf.push(end_v as u32);
                chain_buf.push(p0 as u32);
                let mut cur = p1 as usize;
                loop {
                    chain_buf.push(cur as u32);
                    let p = back_sl[cur].pred;
                    if p == u32::MAX || used[p as usize] != 0 {
                        break;
                    }
                    cur = p as usize;
                }
                chain_buf.reverse();
                let clen = chain_buf.len();
                let first_u = chain_buf[0] as usize;
                used[first_u] = 1;
                let n_first = &ext_nodes[first_u];
                let mut amt = n_first.amt;
                let mut vol = n_first.vol;
                let mut cnt_u = n_first.cnt;
                let mut prev_oid = n_first.oid;
                let mut prev_t = n_first.t_first_us;
                let mut score_sum = 0.0f64;
                let mut doid_log_sum = 0.0f64;
                let mut dt_sum = 0.0f64;
                let mut dt_sq_sum = 0.0f64;
                let mut relay_edges = 0u32;

                for pos in 1..clen {
                    let u = chain_buf[pos] as usize;
                    used[u] = 1;
                    let nu = &ext_nodes[u];
                    amt += nu.amt;
                    vol += nu.vol;
                    cnt_u += nu.cnt;
                    let doid = (nu.oid - prev_oid).max(1);
                    prev_oid = nu.oid;
                    doid_log_sum += ln_f32_with_lut(ln32_lut, doid) as f64;
                    let dt = ((nu.t_first_us - prev_t).max(0) as f64) * 1e-6;
                    prev_t = nu.t_first_us;
                    dt_sum += dt;
                    dt_sq_sum += dt * dt;
                    let bku = &back_sl[u];
                    score_sum += bku.pred_edge as f64;
                    relay_edges += bku.pred_relay as u32;
                }
                let n_edges = (clen - 1) as f64;
                let dt_mean = dt_sum / n_edges;
                let dt_var = (dt_sq_sum / n_edges - dt_mean * dt_mean).max(0.0);
                let dt_cv = if dt_mean > 1e-4 {
                    dt_var.sqrt() / dt_mean
                } else {
                    0.0
                };
                (
                    amt,
                    vol,
                    cnt_u,
                    clen as u32,
                    first_u,
                    end_v,
                    score_sum / n_edges,
                    doid_log_sum / n_edges,
                    dt_cv,
                    relay_edges,
                )
            };

        let n_first = &ext_nodes[first_u];
        let n_last = &ext_nodes[last_u];
        let t_start_us = n_first.t_first_us;
        let t_end_us = n_last.t_last_us.max(n_last.t_first_us);
        let px_start = n_first.px_first;
        let px_end = n_last.px_last;
        let cnt = cnt_u as f64;

        tot_amt_all += amt;
        multi_amt += amt;
        mult_w += amt * ln_f64_with_lut(ln64_lut, n_contigs);
        let span_s = ((t_end_us - t_start_us).max(0) as f64) * 1e-6;
        span_w += amt * (span_s / win_span_sec);
        score_w += amt * score_mean;
        if px_start > 0.0 && px_end != px_start {
            let ret = (px_end - px_start) / px_start;
            slope_w += amt * ret;
        }
        oid_w += amt * (1.0 / (1.0 + mean_log_doid));
        cv_w += amt * dt_cv.min(5.0);
        if is_cxl_stream {
            if relay_edges > 0 {
                relay_amt += amt;
            }
        } else if cnt_u > n_contigs {
            relay_amt += amt;
        }

        w_amt.push(amt as f32);
        tot[0] += amt;
        sq[0] += amt * amt;
        asm[0] += amt;

        w_vol.push(vol as f32);
        tot[1] += vol;
        sq[1] += vol * vol;
        asm[1] += vol;

        let ci = cnt_u as usize;
        if ci < CNT_HIST_LEN {
            cnt_hist[ci] += 1;
            if ci > max_small_cnt {
                max_small_cnt = ci;
            }
        } else {
            cnt_overflow.push(cnt_u as f32);
        }
        cnt_k_len += 1;
        tot[2] += cnt;
        sq[2] += cnt * cnt;
        asm[2] += cnt;
    }

    for k in 0..m {
        if used[k] == 0 {
            let nd = &ext_nodes[k];
            let wa = nd.amt;
            tot_amt_all += wa;
            let wv = nd.vol;
            let ci = nd.cnt as usize;
            let wc = nd.cnt as f64;
            w_amt.push(wa as f32);
            tot[0] += wa;
            sq[0] += wa * wa;

            w_vol.push(wv as f32);
            tot[1] += wv;
            sq[1] += wv * wv;

            if ci < CNT_HIST_LEN {
                cnt_hist[ci] += 1;
                if ci > max_small_cnt {
                    max_small_cnt = ci;
                }
            } else {
                cnt_overflow.push(nd.cnt as f32);
            }
            cnt_k_len += 1;
            tot[2] += wc;
            sq[2] += wc * wc;

            if (nd.flags & 2) != 0 {
                isl[0] += wa;
                isl[1] += wv;
                isl[2] += wc;
            }
        }
    }

    let s0 = eval_spectrum_f32(
        &sc.w_amt,
        tot[0],
        sq[0],
        asm[0],
        isl[0],
        &mut sc.radix_tmp,
        &mut sc.spec_b_cnt,
        &mut sc.spec_b_sum,
        &mut sc.spec_b_off,
    );
    let s1 = eval_spectrum_f32(
        &sc.w_vol,
        tot[1],
        sq[1],
        asm[1],
        isl[1],
        &mut sc.radix_tmp,
        &mut sc.spec_b_cnt,
        &mut sc.spec_b_sum,
        &mut sc.spec_b_off,
    );
    let s2 = eval_spectrum_cnt(
        &cnt_hist,
        max_small_cnt,
        &mut sc.cnt_overflow,
        cnt_k_len,
        tot[2],
        sq[2],
        asm[2],
        isl[2],
    );

    let px_slope = if !s1_amt.raw_n50.is_finite() || !s0.raw_n50.is_finite() || s1_amt.raw_n50 <= 0.0 {
        0.0
    } else {
        out_dp_deep[0] = ((s0.raw_n50 / s1_amt.raw_n50).max(1e-9)).ln() as f32;
        out_dp_deep[1] = (s0.raw_aun_norm - s1_amt.raw_aun_norm) as f32;
        out_dp_deep[2] = if s1_amt.raw_l50 > 0.0 {
            (1.0 - s0.raw_l50 / s1_amt.raw_l50) as f32
        } else {
            0.0
        };
        out_dp_deep[3] = s0.vals[10];
        out_dp_deep[7] = fork_rate;
        out_dp_deep[8] = fork_margin;
        if multi_amt > 0.0 && tot_amt_all > 0.0 {
            out_dp_deep[4] = (mult_w / multi_amt) as f32;
            out_dp_deep[5] = (span_w / multi_amt) as f32;
            out_dp_deep[6] = (score_w / multi_amt) as f32;
            let mean_slope = slope_w / multi_amt;
            out_dp_deep[9] = (mean_slope * 1e4) as f32;
            let share_multi = multi_amt / tot_amt_all;
            out_dp_deep[10] = ((mean_slope.abs() * 1e4) / (share_multi + 0.05)) as f32;
            out_dp_deep[11] = (oid_w / multi_amt) as f32;
            out_dp_deep[12] = (cv_w / multi_amt) as f32;
            out_dp_deep[13] = (relay_amt / tot_amt_all) as f32;
            (mean_slope * 1e4) as f32
        } else {
            out_dp_deep[4] = 0.0;
            out_dp_deep[5] = 0.0;
            out_dp_deep[6] = 0.0;
            out_dp_deep[9] = 0.0;
            out_dp_deep[10] = 0.0;
            out_dp_deep[11] = 0.0;
            out_dp_deep[12] = 0.0;
            out_dp_deep[13] = 0.0;
            0.0
        }
    };

    ([s0, s1, s2], fork_rate, px_slope)
}

/// 计算单股全天/下午/尾盘三时段全部原始层因子（6,420 列）（调用方须保证 out_raw 已预置为 f32::NAN）
pub fn compute_stock_raw(
    reads: &[PreppedRead],
    cxl_ok: bool,
    sc: &mut ThreadScratch,
    out_raw: &mut [f32],
) {
    debug_assert!(out_raw.iter().all(|v| v.is_nan()));
    if reads.len() < 20 {
        return;
    }

    for wi in 0..N_WINS {
        let min_sec = WIN_RAW_SEC_MIN[wi];
        let win_reads_start = if wi == 0 {
            0
        } else {
            reads.partition_point(|r| r.raw_sec < min_sec)
        };
        let win_reads = &reads[win_reads_start..];
        let mut n_tr_win = 0usize;
        let mut buy_amt_sum = 0.0f64;
        let mut sell_amt_sum = 0.0f64;
        let mut big20_buy = 0.0f64;
        let mut big20_sell = 0.0f64;
        let mut tr_vol_sum = 0.0f64;
        let mut cxl_buy_vol = 0.0f64;
        let mut cxl_sell_vol = 0.0f64;

        for r in win_reads {
            if r.flag == 66 {
                n_tr_win += 1;
                buy_amt_sum += r.turnover;
                tr_vol_sum += r.volume;
                if r.turnover >= 200_000.0 {
                    big20_buy += r.turnover;
                }
            } else if r.flag == 83 {
                n_tr_win += 1;
                sell_amt_sum += r.turnover;
                tr_vol_sum += r.volume;
                if r.turnover >= 200_000.0 {
                    big20_sell += r.turnover;
                }
            } else if r.flag == 32 {
                if r.bid_order > 0 {
                    cxl_buy_vol += r.volume;
                } else if r.ask_order > 0 {
                    cxl_sell_vol += r.volume;
                }
            }
        }
        let tot_tr_amt = buy_amt_sum + sell_amt_sum;
        if n_tr_win < 20 || tot_tr_amt <= 0.0 {
            continue;
        }

        let wbase = wi * PER_WIN;

        // 一次线性排序扫描构建买卖两侧物理委托单（Stage 1 Contigs）
        let mut oid_keys = std::mem::take(&mut sc.oid_keys);
        let mut oid_keys_tmp = std::mem::take(&mut sc.oid_keys_tmp);
        let mut oid_pairs = std::mem::take(&mut sc.oid_pairs);
        let mut contig_tmp = std::mem::take(&mut sc.contig_tmp);
        let mut buy_raw = std::mem::take(&mut sc.buy_raw);
        let mut sell_raw = std::mem::take(&mut sc.sell_raw);
        build_side_raw_contigs(
            win_reads,
            true,
            cxl_ok,
            &mut oid_keys,
            &mut oid_keys_tmp,
            &mut oid_pairs,
            &mut contig_tmp,
            &mut buy_raw,
        );
        build_side_raw_contigs(
            win_reads,
            false,
            cxl_ok,
            &mut oid_keys,
            &mut oid_keys_tmp,
            &mut oid_pairs,
            &mut contig_tmp,
            &mut sell_raw,
        );
        sc.oid_keys = oid_keys;
        sc.oid_keys_tmp = oid_keys_tmp;
        sc.oid_pairs = oid_pairs;
        sc.contig_tmp = contig_tmp;

        // 提前提取物理委托单朴素对照指标（子集 D，12 列）
        let (mut ord100_b, mut b_ord_sum, mut b_ord_n) = (0.0f64, 0.0f64, 0u32);
        for c in &buy_raw {
            if c.n_tr > 0 {
                b_ord_sum += c.amt_tr;
                b_ord_n += 1;
                if c.amt_tr >= 1_000_000.0 {
                    ord100_b += c.amt_tr;
                }
            }
        }
        let (mut ord100_s, mut s_ord_sum, mut s_ord_n) = (0.0f64, 0.0f64, 0u32);
        for c in &sell_raw {
            if c.n_tr > 0 {
                s_ord_sum += c.amt_tr;
                s_ord_n += 1;
                if c.amt_tr >= 1_000_000.0 {
                    ord100_s += c.amt_tr;
                }
            }
        }
        let d_off = wbase + N_SUB_A + N_SUB_B + N_SUB_C;
        let big_b_sh = big20_buy / tot_tr_amt;
        let big_s_sh = big20_sell / tot_tr_amt;
        out_raw[d_off] = big_b_sh as f32;
        out_raw[d_off + 1] = big_s_sh as f32;
        out_raw[d_off + 2] = (big_b_sh - big_s_sh) as f32;
        let ord_b_sh = if b_ord_sum > 0.0 { ord100_b / b_ord_sum } else { 0.0 };
        let ord_s_sh = if s_ord_sum > 0.0 { ord100_s / s_ord_sum } else { 0.0 };
        out_raw[d_off + 3] = ord_b_sh as f32;
        out_raw[d_off + 4] = ord_s_sh as f32;
        out_raw[d_off + 5] = (ord_b_sh - ord_s_sh) as f32;
        let mean_b_ord = if b_ord_n > 0 { b_ord_sum / b_ord_n as f64 } else { 0.0 };
        let mean_s_ord = if s_ord_n > 0 { s_ord_sum / s_ord_n as f64 } else { 0.0 };
        out_raw[d_off + 6] = if mean_b_ord > 0.0 { mean_b_ord.ln() as f32 } else { f32::NAN };
        out_raw[d_off + 7] = if mean_s_ord > 0.0 { mean_s_ord.ln() as f32 } else { f32::NAN };
        out_raw[d_off + 8] = if mean_b_ord + mean_s_ord > 0.0 {
            ((mean_b_ord - mean_s_ord) / (mean_b_ord + mean_s_ord)) as f32
        } else {
            f32::NAN
        };
        out_raw[d_off + 9] = ((buy_amt_sum - sell_amt_sum) / tot_tr_amt) as f32;
        if cxl_ok && tr_vol_sum > 0.0 {
            out_raw[d_off + 10] = (cxl_buy_vol / tr_vol_sum) as f32;
            out_raw[d_off + 11] = (cxl_sell_vol / tr_vol_sum) as f32;
        }

        // 逐流向运行 Stage 1 与 4 种 Stage 2 动态规划支架组装
        let mut mode_summaries = [[ModeSummary::default(); N_MODES]; N_STREAMS];
        for s_idx in 0..N_STREAMS {
            let is_buy = s_idx % 2 == 0;
            let mode_kind = (s_idx / 2) as u8; // 0=all, 1=agg, 2=pas, 3=cxl
            let is_cxl_stream = mode_kind == 3;
            if is_cxl_stream && !cxl_ok {
                continue;
            }
            let m = if is_buy {
                prepare_stream_soa(&buy_raw, mode_kind, sc)
            } else {
                prepare_stream_soa(&sell_raw, mode_kind, sc)
            };
            if m < 4 {
                continue;
            }
            let (med_doid, eff_tick) =
                calibrate_stream_scales_soa(&sc.hot_oid[..m], &sc.ext_nodes[..m], &mut sc.tmp_f64);

            // Mode 0: Stage 1 Contig 基准（零 ScaffoldItem 单趟三权重融合计算）
            let s1_specs = eval_stage1_all_weights(m, sc);
            for wk in 0..N_WEIGHTS {
                let a_off = wbase + (((s_idx * N_MODES) * N_WEIGHTS + wk) * N_SPEC_METRICS);
                out_raw[a_off..a_off + N_SPEC_METRICS].copy_from_slice(&s1_specs[wk].vals);
            }
            mode_summaries[s_idx][0] = ModeSummary {
                spec: s1_specs,
                fork_rate: 0.0,
                px_slope: 0.0,
            };

            // Modes 1..4: 单趟四模式融合前向 DAG DP + 逐模式提取与谱系/深度指标一步融合计算
            forward_stage2_all4_fused(m, is_buy, is_cxl_stream, med_doid, eff_tick, sc);
            for dm in 0..N_DP_MODES {
                let m_idx = dm + 1;
                let b_off = wbase + N_SUB_A + (s_idx * N_DP_MODES + dm) * N_DP_METRICS;
                let (m_specs, fork_rate, px_slope) = extract_and_eval_fused_mode(
                    m,
                    dm,
                    &s1_specs[0],
                    WIN_SPAN_SEC[wi],
                    is_cxl_stream,
                    sc,
                    &mut out_raw[b_off..b_off + N_DP_METRICS],
                );
                for wk in 0..N_WEIGHTS {
                    let a_off = wbase + (((s_idx * N_MODES + m_idx) * N_WEIGHTS + wk) * N_SPEC_METRICS);
                    out_raw[a_off..a_off + N_SPEC_METRICS].copy_from_slice(&m_specs[wk].vals);
                }

                mode_summaries[s_idx][m_idx] = ModeSummary {
                    spec: m_specs,
                    fork_rate,
                    px_slope,
                };
            }
        }

        // 子集 C：买卖双侧对称博弈差与不对称比（4 配对 × 5 模式 × 12 指标 = 240 列）
        for p_idx in 0..N_PAIRS {
            if p_idx == 3 && !cxl_ok {
                continue;
            }
            let (bi, si) = PAIR_INDICES[p_idx];
            for m_idx in 0..N_MODES {
                let bm = &mode_summaries[bi][m_idx];
                let sm = &mode_summaries[si][m_idx];
                let b_n50 = bm.spec[0].vals[0];
                let s_n50 = sm.spec[0].vals[0];
                if !b_n50.is_finite() || !s_n50.is_finite() {
                    continue;
                }
                let c_off = wbase + N_SUB_A + N_SUB_B + (p_idx * N_MODES + m_idx) * N_PAIR_METRICS;
                let imb = |a: f32, b: f32| -> f32 { (a - b) / (a + b + 1e-9) };
                out_raw[c_off] = b_n50 - s_n50;
                out_raw[c_off + 1] = imb(b_n50, s_n50);
                out_raw[c_off + 2] = imb(bm.spec[0].vals[2], sm.spec[0].vals[2]); // n90 imb
                out_raw[c_off + 3] = bm.spec[0].vals[3] - sm.spec[0].vals[3]; // aun diff
                // L50 越小越垄断：买方垄断强于卖方 <=> s_l50_ratio > b_l50_ratio
                out_raw[c_off + 4] = imb(sm.spec[0].vals[4], bm.spec[0].vals[4]);
                out_raw[c_off + 5] = bm.spec[0].vals[7] - sm.spec[0].vals[7]; // max_share diff
                out_raw[c_off + 6] = bm.spec[0].vals[10] - sm.spec[0].vals[10]; // asm_rate diff
                out_raw[c_off + 7] = bm.spec[0].vals[11] - sm.spec[0].vals[11]; // island_rate diff
                out_raw[c_off + 8] = imb(bm.spec[1].vals[0], sm.spec[1].vals[0]); // vol n50 imb
                out_raw[c_off + 9] = imb(bm.spec[2].vals[0], sm.spec[2].vals[0]); // cnt n50 imb
                out_raw[c_off + 10] = bm.fork_rate - sm.fork_rate;
                out_raw[c_off + 11] = bm.px_slope + sm.px_slope;
            }
        }

        sc.buy_raw = buy_raw;
        sc.sell_raw = sell_raw;
    }
}

/// 生成单时段 2,140 个列名（带窗口前缀）
pub fn raw_window_names(win: &str) -> Vec<String> {
    let mut v = Vec::with_capacity(PER_WIN);
    for s_name in STREAM_NAMES {
        for m_name in MODE_NAMES {
            for w_name in WEIGHT_NAMES {
                for sp_name in SPEC_METRIC_NAMES {
                    v.push(format!("{win}_{s_name}_{m_name}_{w_name}_{sp_name}"));
                }
            }
        }
    }
    for s_name in STREAM_NAMES {
        for dm_name in DP_MODE_NAMES {
            for dp_name in DP_METRIC_NAMES {
                v.push(format!("{win}_{s_name}_{dm_name}_{dp_name}"));
            }
        }
    }
    for p_name in PAIR_NAMES {
        for m_name in MODE_NAMES {
            for pm_name in PAIR_METRIC_NAMES {
                v.push(format!("{win}_{p_name}_{m_name}_{pm_name}"));
            }
        }
    }
    for nv_name in NAIVE_METRIC_NAMES {
        v.push(format!("{win}_{nv_name}"));
    }
    assert_eq!(v.len(), PER_WIN);
    v
}
