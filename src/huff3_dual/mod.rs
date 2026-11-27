//! 霍夫曼系列三：多测度“同盘异树”（笔数热闹树 vs 金额真金树 vs 迫切度树 vs 价格推动树落差系列）。
//! 由极限压速版 `sandbox_huff3_dual` 无损迁入，共 39,240 列（不含撤单列），仅依赖当日逐笔成交与日频流通市值/换手率。
//!
//! 关键工程特性：
//! - 统一走 `crate::fast_csv_reader::{with_transaction_csv_lines, transaction_csv_file_size}`，零私有 Level2 读取器；
//! - 股票白名单与日频 H5 路径全走 `crate::data_paths` / `crate::genedp_common`，零硬编码路径；
//! - 全程无常驻 TLS 大缓冲（工作区走 `rayon::for_each_init`，单次调用结束即刻释放）；
//! - 全部大结构体/缓冲区堆装箱（`AggScratch`、`core_slab`、`MktBenchData`）并配 `#[inline(never)]` 栈隔离，
//!   fat LTO 下最大单函数栈帧约 21 KB，杜绝 2 MB worker 线程栈溢出；
//! - 保留全部无损极限优化：列裁剪早退 AVX2/SWAR 解析、单数组紧致 `Vec<u64>` 开放寻址拆单重数、
//!   11+11+10 bit LSB 基数排序迫切度秩、van Leeuwen 双队列 O(m) 霍夫曼建树、4 趟合并 32B 对齐聚合、
//!   47 桶整型直方图分位数、96 组并行汇总与日频 H5 重叠、64 列瓦片求横截面参数与行并行连续写回。

pub mod reader;

use crate::fast_csv_reader::{transaction_csv_file_size, with_transaction_csv_lines};
use crate::features_core::{
    extract_features_col_major_f32, features_output_len, generate_feature_names, FeaturesScratch,
};
use hdf5_metno as hdf5;
use ndarray::s;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Error, ErrorKind};
use std::sync::OnceLock;

pub const N_FACTORS: usize = 39240;

const MAX_STATES: usize = 24;
const N_TREES: usize = 4; // 0:cnt, 1:amt, 2:urg, 3:imp
const N_VIEWS: usize = 6; // (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)
const N_DIMS: usize = 4; // A_urg16, B_split18, C_pace24, D_grid16
const N_CFGS: usize = 2; // g1(self), g2(mkt/fixed)
const N_SMS: usize = 2; // s1(1e-6), s2(5e-3)
const N_PARAMS: usize = 4; // cfg*2 + sm
const N_PERIODS: usize = 7; // full + 6 intraday periods
const N_WINS: usize = 48; // 48 x 5min windows

const L1_RAW_LEN: usize = N_DIMS * N_PARAMS * N_PERIODS * N_VIEWS * 14; // 9,408
const L2_RAW_LEN: usize = N_DIMS * N_PARAMS * N_VIEWS * 18; // 1,728
const L3_RAW_LEN: usize = N_DIMS * 2 * 3 * 159; // 3,816

const DIM_NAMES: [&str; N_DIMS] = ["A_urg16", "B_split18", "C_pace24", "D_grid16"];
const DIM_STATES: [usize; N_DIMS] = [16, 18, 24, 16];
const VIEW_NAMES: [&str; N_VIEWS] = [
    "V1_cnt_amt",
    "V2_cnt_urg",
    "V3_cnt_imp",
    "V4_amt_urg",
    "V5_amt_imp",
    "V6_urg_imp",
];
const VIEW_PAIRS: [(usize, usize); N_VIEWS] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const PARAM_NAMES: [&str; N_PARAMS] = ["g1_s1", "g1_s2", "g2_s1", "g2_s2"];
const SMOOTH_EPS: [f64; N_SMS] = [1e-6, 5e-3];
const PERIOD_NAMES: [&str; N_PERIODS] = [
    "P0_full",
    "P1_open30",
    "P2_morn1",
    "P3_morn2",
    "P4_noon",
    "P5_aft",
    "P6_close27",
];
const CORE_PERIOD_IDXS: [usize; 3] = [0, 1, 6]; // full, open30, close27

const L1_STAT_NAMES: [&str; 14] = [
    "max_pos_leap",
    "min_neg_disguise",
    "l1_abs_gap",
    "wb_weighted_gap",
    "sym_jeffreys_gap",
    "code_corr",
    "top3_jaccard",
    "net_wb_rev",
    "net_cond_wb_rev",
    "net_wa_disguise",
    "net_max_leap",
    "net_min_disguise",
    "net_top_depth_adv",
    "discrete_step_excess",
];

const L2_STAT_NAMES: [&str; 18] = [
    "u_mean",
    "u_std",
    "u_skew",
    "u_kurt",
    "u_q10",
    "u_median",
    "u_q90",
    "u_iqr",
    "u_jump_ge2_rate",
    "u_drop_le2_rate",
    "u_ac1",
    "u_jump_mad",
    "u_half_diff",
    "sd_mean",
    "sd_std",
    "sd_skew",
    "sd_ac1",
    "sd_half_diff",
];

const SEQ_KIND_NAMES: [&str; 3] = ["WlocNet", "WlocGap", "WfixNet"];
const MKT_BASE_NAMES: [&str; 2] = ["mtot", "meq"];
const L4_STAT_NAMES: [&str; 8] = [
    "ex_max_pos",
    "ex_min_neg",
    "ex_l1_abs",
    "ex_wb_mean",
    "ex_net_wb",
    "ex_net_cond_wb",
    "ex_net_max",
    "ex_profile_corr",
];

/// 全市场统一相对订单跨度对数网格阈值（7 个切点 -> 8 档）
const FIXED_URG_CUTS: [f64; 7] = [1e-5, 8e-5, 4e-4, 1.8e-3, 7e-3, 2.5e-2, 0.10];

// ============================================================================
// 堆装箱工作区与零初始化分配辅助（防 fat LTO 栈溢出、无常驻 TLS 内存）
// ============================================================================

struct AggScratch {
    // 布局 [2][N_WINS][MAX_STATES][N_TREES]：一次同时聚合某 dim 的 cfg=0/1 两套配置（8 趟减半为 4 趟）
    // 同一 (w, s) 的 4 棵树权重连续占 32 字节（单 AVX2 寄存器 / 单缓存行）
    win_w: [[[[f64; N_TREES]; MAX_STATES]; N_WINS]; N_CFGS],
    per_w: [[[f64; MAX_STATES]; N_TREES]; N_PERIODS],
    per_probs: [[[f64; MAX_STATES]; N_TREES]; N_PERIODS],
    trans: [[[u32; MAX_STATES]; MAX_STATES]; N_CFGS],
    nz_trans: [(u8, u8, f64); MAX_STATES * MAX_STATES],
}

fn alloc_zeroed_box<T>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    assert!(layout.size() > 0);
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

fn alloc_zeroed_vec<T>(len: usize) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let layout = std::alloc::Layout::array::<T>(len).expect("array layout overflow");
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(ptr, len, len)
    }
}

struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// 按 `rayon::for_each_init` 生命周期分配与复用（调用结束自动释放，不挂在常驻 worker TLS 上）
struct TradeScratch {
    // 紧凑打包单笔 4 个字节属性：(win5m << 8) | (cent_mod10 << 4) | (prc_move << 1) | is_sell
    meta: Vec<u32>,
    price: Vec<f64>,
    turnover: Vec<f64>,
    dp_abs: Vec<f64>, // 预处理后就地加 imp_floor 复用为 w_imp
    dt_us: Vec<i64>,
    ord_gap: Vec<u64>,
    w_urg: Vec<f64>,
    bid_ord: Vec<i64>,
    ask_ord: Vec<i64>,
    bid_mult: Vec<u32>,
    ask_mult: Vec<u32>,
    ht_u64: Vec<u64>,
    ht_keys: Vec<i64>,
    ht_cnts: Vec<u32>,
    radix_a: Vec<u64>,
    radix_b: Vec<u64>,
    gap_pairs: Vec<(u64, u32)>,
    tmp_f64: Vec<f64>,
    tmp_i64: Vec<i64>,
    feat_out_5m: Vec<f32>,
    fsc: FeaturesScratch,
    agg: Box<AggScratch>,
}

impl Default for TradeScratch {
    fn default() -> Self {
        Self {
            meta: Vec::new(),
            price: Vec::new(),
            turnover: Vec::new(),
            dp_abs: Vec::new(),
            dt_us: Vec::new(),
            ord_gap: Vec::new(),
            w_urg: Vec::new(),
            bid_ord: Vec::new(),
            ask_ord: Vec::new(),
            bid_mult: Vec::new(),
            ask_mult: Vec::new(),
            ht_u64: Vec::new(),
            ht_keys: Vec::new(),
            ht_cnts: Vec::new(),
            radix_a: Vec::new(),
            radix_b: Vec::new(),
            gap_pairs: Vec::new(),
            tmp_f64: Vec::new(),
            tmp_i64: Vec::new(),
            feat_out_5m: Vec::new(),
            fsc: FeaturesScratch::new(),
            agg: alloc_zeroed_box::<AggScratch>(),
        }
    }
}

// ============================================================================
// 股票白名单与日频控制变量读取（全走 data_paths / genedp_common，零硬编码路径）
// ============================================================================

fn list_codes(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("日期 {date} 在白名单过滤后无任何有效股票文件"),
        ));
    }
    Ok(codes)
}

struct DailyControls {
    ln_mv: BTreeMap<String, f64>,
    ln_turn: BTreeMap<String, f64>,
}

#[inline(never)]
fn load_daily_controls(date: i64) -> DailyControls {
    let cal_path = crate::genedp_common::vars_file("DailyDerived/calendar_map.csv");
    let sym_path = crate::genedp_common::vars_file("DailyDerived/symbol_map.csv");
    let cal_str = match std::fs::read_to_string(&cal_path) {
        Ok(s) => s,
        Err(_) => {
            return DailyControls {
                ln_mv: BTreeMap::new(),
                ln_turn: BTreeMap::new(),
            };
        }
    };
    let sym_str = match std::fs::read_to_string(&sym_path) {
        Ok(s) => s,
        Err(_) => {
            return DailyControls {
                ln_mv: BTreeMap::new(),
                ln_turn: BTreeMap::new(),
            };
        }
    };
    let dates: Vec<i64> = cal_str
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let codes: Vec<String> = sym_str
        .lines()
        .skip(1)
        .filter_map(|l| l.split(',').next().map(|x| x.trim().to_string()))
        .filter(|c| !c.is_empty())
        .collect();

    let Ok(row_idx) = dates.binary_search(&date) else {
        return DailyControls {
            ln_mv: BTreeMap::new(),
            ln_turn: BTreeMap::new(),
        };
    };
    let n_sym = codes.len();
    let mut ln_mv = BTreeMap::new();
    let mut ln_turn = BTreeMap::new();

    let mv_path = crate::genedp_common::vars_file("DailyDerived/S_DQ_MV.h5");
    if let Ok(f_mv) = hdf5::File::open(&mv_path) {
        if let Ok(ds) = f_mv.dataset("data") {
            let n_read = n_sym.min(ds.shape().get(1).copied().unwrap_or(0));
            if n_read > 0 {
                if let Ok(arr) = ds.read_slice_2d::<f64, _>(s![row_idx..row_idx + 1, 0..n_read]) {
                    for j in 0..n_read {
                        let v = arr[[0, j]];
                        if v.is_finite() && v > 0.0 {
                            ln_mv.insert(codes[j].clone(), v.ln());
                        }
                    }
                }
            }
        }
    }
    let tr_path = crate::genedp_common::vars_file("DailyDerived/S_DQ_TURN.h5");
    if let Ok(f_tr) = hdf5::File::open(&tr_path) {
        if let Ok(ds) = f_tr.dataset("data") {
            let n_read = n_sym.min(ds.shape().get(1).copied().unwrap_or(0));
            if n_read > 0 {
                if let Ok(arr) = ds.read_slice_2d::<f64, _>(s![row_idx..row_idx + 1, 0..n_read]) {
                    for j in 0..n_read {
                        let v = arr[[0, j]];
                        if v.is_finite() && v > 0.0 {
                            ln_turn.insert(codes[j].clone(), (v / 100.0).ln());
                        }
                    }
                }
            }
        }
    }
    DailyControls { ln_mv, ln_turn }
}

// ============================================================================
// 栈上零分配确定性霍夫曼二叉树构建（van Leeuwen 双队列 O(m)，严格满足 Kraft 等式）
// ============================================================================

/// 由已知 `raw_probs[0..m]` 与平滑参数 `eps`，通过 van Leeuwen 双队列 O(m) 确定性霍夫曼建树 + 线性逆向算深度。
/// 严格等价原最小堆/线性扫实现（等权严格按 min_sym 升序打破平局，100% 逐位一致）。
#[inline]
fn build_huffman_tree_from_probs(
    raw_probs: &[f64; MAX_STATES],
    m: usize,
    eps: f64,
    codes: &mut [u8; MAX_STATES],
) {
    let denom = 1.0 + (m as f64) * eps;
    let mut q1_w = [0.0f64; MAX_STATES];
    let mut q1_sym = [0u8; MAX_STATES];
    let mut q1_id = [0u8; MAX_STATES];

    // 插入排序 m <= 24 叶子；因 s 严格递增，仅比较 nw < q1_w[j - 1] 即自动保序 min_sym
    for s in 0..m {
        let nw = (raw_probs[s] + eps) / denom;
        let ns = s as u8;
        let mut j = s;
        while j > 0 && nw < q1_w[j - 1] {
            q1_w[j] = q1_w[j - 1];
            q1_sym[j] = q1_sym[j - 1];
            q1_id[j] = q1_id[j - 1];
            j -= 1;
        }
        q1_w[j] = nw;
        q1_sym[j] = ns;
        q1_id[j] = ns;
    }

    let mut q2_w = [0.0f64; MAX_STATES];
    let mut q2_sym = [0u8; MAX_STATES];
    let mut q2_id = [0u8; MAX_STATES];
    let mut parent = [0u8; MAX_STATES * 2];

    let mut h1 = 0usize;
    let mut h2 = 0usize;
    let mut t2 = 0usize;

    for step in 0..(m - 1) {
        let new_id = (m + step) as u8;
        let (w1, sym1, id1) = if h2 >= t2
            || (h1 < m
                && (q1_w[h1] < q2_w[h2]
                    || (q1_w[h1] == q2_w[h2] && q1_sym[h1] < q2_sym[h2])))
        {
            let r = (q1_w[h1], q1_sym[h1], q1_id[h1]);
            h1 += 1;
            r
        } else {
            let r = (q2_w[h2], q2_sym[h2], q2_id[h2]);
            h2 += 1;
            r
        };
        let (w2, sym2, id2) = if h2 >= t2
            || (h1 < m
                && (q1_w[h1] < q2_w[h2]
                    || (q1_w[h1] == q2_w[h2] && q1_sym[h1] < q2_sym[h2])))
        {
            let r = (q1_w[h1], q1_sym[h1], q1_id[h1]);
            h1 += 1;
            r
        } else {
            let r = (q2_w[h2], q2_sym[h2], q2_id[h2]);
            h2 += 1;
            r
        };

        parent[id1 as usize] = new_id;
        parent[id2 as usize] = new_id;
        let nw = w1 + w2;
        let nsym = sym1.min(sym2);

        // 绝大多数情况直接尾插；仅在极端浮点吸收等权平局时做一次局部位移确保严格 (w, min_sym) 有序
        let mut pos = t2;
        while pos > h2
            && (nw < q2_w[pos - 1] || (nw == q2_w[pos - 1] && nsym < q2_sym[pos - 1]))
        {
            q2_w[pos] = q2_w[pos - 1];
            q2_sym[pos] = q2_sym[pos - 1];
            q2_id[pos] = q2_id[pos - 1];
            pos -= 1;
        }
        q2_w[pos] = nw;
        q2_sym[pos] = nsym;
        q2_id[pos] = new_id;
        t2 += 1;
    }

    // 逆向单趟计算所有节点深度（因 parent[u] > u 恒成立，零栈零分支）
    let root = 2 * m - 2;
    let mut depth = [0u8; MAX_STATES * 2];
    depth[root] = 0;
    for u in (0..root).rev() {
        depth[u] = depth[parent[u] as usize] + 1;
    }
    for s in 0..m {
        codes[s] = depth[s];
    }
}

#[inline]
fn normalize_weights_to_probs(
    weights: &[f64],
    m: usize,
    raw_probs: &mut [f64; MAX_STATES],
) -> bool {
    let mut sum_w = 0.0f64;
    for s in 0..m {
        let w = weights[s];
        if w.is_finite() && w > 0.0 {
            sum_w += w;
        }
    }
    if sum_w <= 0.0 || m < 2 {
        return false;
    }
    for s in 0..m {
        let w = if weights[s].is_finite() && weights[s] > 0.0 {
            weights[s]
        } else {
            0.0
        };
        raw_probs[s] = w / sum_w;
    }
    true
}

/// 构建满二叉霍夫曼树，返回整数码长 `codes[0..m]` 与原始归一化占比 `raw_probs[0..m]`。
#[inline]
fn build_huffman_tree(
    weights: &[f64],
    m: usize,
    eps: f64,
    codes: &mut [u8; MAX_STATES],
    raw_probs: &mut [f64; MAX_STATES],
) -> bool {
    if !normalize_weights_to_probs(weights, m, raw_probs) {
        return false;
    }
    build_huffman_tree_from_probs(raw_probs, m, eps, codes);
    true
}

// ============================================================================
// 双树对决算子与逐笔回代统计核
// ============================================================================

#[inline]
fn top3_mask(codes: &[u8; MAX_STATES], probs: &[f64; MAX_STATES], m: usize) -> [usize; 3] {
    #[inline(always)]
    fn is_better(a: usize, b: usize, codes: &[u8; MAX_STATES], probs: &[f64; MAX_STATES]) -> bool {
        let ca = codes[a];
        let cb = codes[b];
        if ca != cb {
            ca < cb
        } else if probs[a] != probs[b] {
            probs[a] > probs[b]
        } else {
            a < b
        }
    }
    let mut top = [usize::MAX; 3];
    for s in 0..m {
        if top[0] == usize::MAX || is_better(s, top[0], codes, probs) {
            top[2] = top[1];
            top[1] = top[0];
            top[0] = s;
        } else if top[1] == usize::MAX || is_better(s, top[1], codes, probs) {
            top[2] = top[1];
            top[1] = s;
        } else if top[2] == usize::MAX || is_better(s, top[2], codes, probs) {
            top[2] = s;
        }
    }
    top
}

#[inline]
fn corr_small_slice(a: &[f64], b: &[f64], m: usize) -> f32 {
    if m < 2 {
        return f32::NAN;
    }
    let mf = m as f64;
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    for i in 0..m {
        sa += a[i];
        sb += b[i];
    }
    let ma = sa / mf;
    let mb = sb / mf;
    let (mut cov, mut va, mut vb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..m {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va <= 1e-24 || vb <= 1e-24 {
        0.0
    } else {
        (cov / (va.sqrt() * vb.sqrt())) as f32
    }
}

/// L1_tree: 提取两棵同源树的 14 个核心对决指标（外部预计算 top3 避免 12 次重复求前 3 名）
#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_l1_pair_stats(
    la: &[u8; MAX_STATES],
    pa: &[f64; MAX_STATES],
    t3a: [usize; 3],
    lb: &[u8; MAX_STATES],
    pb: &[f64; MAX_STATES],
    t3b: [usize; 3],
    m: usize,
    eps: f64,
    out: &mut [f32; 14],
) {
    let half = m / 2;
    let mut la_f = [0.0f64; MAX_STATES];
    let mut lb_f = [0.0f64; MAX_STATES];

    let mut max_pos = f64::NEG_INFINITY;
    let mut min_neg = f64::INFINITY;
    let mut l1_abs = 0.0f64;
    let mut wb_gap = 0.0f64;
    let mut sym_jeff = 0.0f64;

    let mut buy_wb_rev = 0.0f64;
    let mut sell_wb_rev = 0.0f64;
    let mut buy_wb_sum = 0.0f64;
    let mut sell_wb_sum = 0.0f64;

    let mut buy_wa_dis = 0.0f64;
    let mut sell_wa_dis = 0.0f64;
    let mut buy_wa_sum = 0.0f64;
    let mut sell_wa_sum = 0.0f64;

    let mut buy_max_leap = f64::NEG_INFINITY;
    let mut sell_max_leap = f64::NEG_INFINITY;
    let mut buy_min_dis = f64::INFINITY;
    let mut sell_min_dis = f64::INFINITY;
    let mut buy_min_lb = u8::MAX;
    let mut sell_min_lb = u8::MAX;

    let mut buy_disc_ex = 0.0f64;
    let mut sell_disc_ex = 0.0f64;
    let denom = 1.0 + (m as f64) * eps;

    for s in 0..m {
        let d = (la[s] as i32 - lb[s] as i32) as f64;
        la_f[s] = la[s] as f64;
        lb_f[s] = lb[s] as f64;

        if d > max_pos {
            max_pos = d;
        }
        if d < min_neg {
            min_neg = d;
        }
        l1_abs += d.abs();
        wb_gap += pb[s] * d;
        sym_jeff += (pb[s] - pa[s]) * d;

        let pas = (pa[s] + eps) / denom;
        let pbs = (pb[s] + eps) / denom;
        let shannon_gap = (pbs / pas).log2();
        let disc_excess = d - shannon_gap;

        if s < half {
            buy_wb_rev += pb[s] * d;
            buy_wb_sum += pb[s];
            buy_wa_dis += pa[s] * d;
            buy_wa_sum += pa[s];
            if d > buy_max_leap {
                buy_max_leap = d;
            }
            if d < buy_min_dis {
                buy_min_dis = d;
            }
            if lb[s] < buy_min_lb {
                buy_min_lb = lb[s];
            }
            buy_disc_ex += pb[s] * disc_excess;
        } else {
            sell_wb_rev += pb[s] * d;
            sell_wb_sum += pb[s];
            sell_wa_dis += pa[s] * d;
            sell_wa_sum += pa[s];
            if d > sell_max_leap {
                sell_max_leap = d;
            }
            if d < sell_min_dis {
                sell_min_dis = d;
            }
            if lb[s] < sell_min_lb {
                sell_min_lb = lb[s];
            }
            sell_disc_ex += pb[s] * disc_excess;
        }
    }

    let mut overlap = 0usize;
    for i in 0..3 {
        for j in 0..3 {
            if t3a[i] == t3b[j] {
                overlap += 1;
            }
        }
    }

    let cond_buy_wb = if buy_wb_sum > 1e-9 {
        buy_wb_rev / buy_wb_sum
    } else {
        0.0
    };
    let cond_sell_wb = if sell_wb_sum > 1e-9 {
        sell_wb_rev / sell_wb_sum
    } else {
        0.0
    };
    let cond_buy_wa = if buy_wa_sum > 1e-9 {
        buy_wa_dis / buy_wa_sum
    } else {
        0.0
    };
    let cond_sell_wa = if sell_wa_sum > 1e-9 {
        sell_wa_dis / sell_wa_sum
    } else {
        0.0
    };

    out[0] = max_pos as f32;
    out[1] = min_neg as f32;
    out[2] = (l1_abs / m as f64) as f32;
    out[3] = wb_gap as f32;
    out[4] = sym_jeff as f32;
    out[5] = corr_small_slice(&la_f, &lb_f, m);
    out[6] = (overlap as f32) / 3.0;
    out[7] = (buy_wb_rev - sell_wb_rev) as f32;
    out[8] = (cond_buy_wb - cond_sell_wb) as f32;
    out[9] = (cond_buy_wa - cond_sell_wa) as f32;
    out[10] = (buy_max_leap - sell_max_leap) as f32;
    out[11] = (buy_min_dis - sell_min_dis) as f32;
    out[12] = (sell_min_lb as i32 - buy_min_lb as i32) as f32;
    out[13] = (buy_disc_ex - sell_disc_ex) as f32;
}

/// L2_tick: 利用充分统计量 (cnt, cnt_h1, cnt_h2, row_sum, col_sum, nz_trans) + 47 桶整型直方图
/// 精确还原全天 N 笔逐笔落差流 d_t 与多空有符号流 sd_t
#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_l2_tick_stats(
    la: &[u8; MAX_STATES],
    lb: &[u8; MAX_STATES],
    cnt: &[u32; MAX_STATES],
    cnt_h1: &[u32; MAX_STATES],
    cnt_h2: &[u32; MAX_STATES],
    n_tot: u64,
    n_h1: u64,
    n_h2: u64,
    n_tr: u64,
    row_sum: &[u64; MAX_STATES],
    col_sum: &[u64; MAX_STATES],
    nz_trans: &[(u8, u8, f64)],
    m: usize,
    out: &mut [f32; 18],
) {
    if n_tot < 16 {
        out.fill(f32::NAN);
        return;
    }
    let nf = n_tot as f64;
    let half = m / 2;

    let mut d_val = [0.0f64; MAX_STATES];
    let mut sd_val = [0.0f64; MAX_STATES];
    let mut hist = [0u64; 47]; // d in -23..=23 -> bucket d + 23（零排序精确离散分位数）
    let mut min_b = 46usize;
    let mut max_b = 0usize;
    let mut sum_u = 0.0f64;
    let mut sum_sd = 0.0f64;
    let mut sum_u_h1 = 0.0f64;
    let mut sum_u_h2 = 0.0f64;
    let mut sum_sd_h1 = 0.0f64;
    let mut sum_sd_h2 = 0.0f64;
    let mut ge2_cnt = 0u64;
    let mut le2_cnt = 0u64;

    for s in 0..m {
        let di = la[s] as i32 - lb[s] as i32;
        let d = di as f64;
        let sgn = if s < half { 1.0 } else { -1.0 };
        let sd = sgn * d;
        d_val[s] = d;
        sd_val[s] = sd;
        let cs = cnt[s] as u64;
        if cs > 0 {
            let b = (di + 23) as usize;
            hist[b] += cs;
            if b < min_b {
                min_b = b;
            }
            if b > max_b {
                max_b = b;
            }
        }
        let c = cs as f64;
        sum_u += c * d;
        sum_sd += c * sd;
        sum_u_h1 += (cnt_h1[s] as f64) * d;
        sum_u_h2 += (cnt_h2[s] as f64) * d;
        sum_sd_h1 += (cnt_h1[s] as f64) * sd;
        sum_sd_h2 += (cnt_h2[s] as f64) * sd;
        if di >= 2 {
            ge2_cnt += cs;
        }
        if di <= -2 {
            le2_cnt += cs;
        }
    }

    let mean_u = sum_u / nf;
    let mean_sd = sum_sd / nf;

    let (mut u2, mut u3, mut u4) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sd2, mut sd3) = (0.0f64, 0.0f64);
    for s in 0..m {
        let c = cnt[s] as f64;
        if c <= 0.0 {
            continue;
        }
        let du = d_val[s] - mean_u;
        let du2 = du * du;
        u2 += c * du2;
        u3 += c * du2 * du;
        u4 += c * du2 * du2;

        let ds = sd_val[s] - mean_sd;
        let ds2 = ds * ds;
        sd2 += c * ds2;
        sd3 += c * ds2 * ds;
    }

    let k2_u = u2 / (nf - 1.0);
    let std_u = k2_u.sqrt();
    let skew_u = if k2_u.abs() < 1e-24 {
        0.0
    } else {
        (nf * u3 / ((nf - 1.0) * (nf - 2.0))) / k2_u.powf(1.5)
    };
    let kurt_u = if k2_u.abs() < 1e-24 {
        0.0
    } else {
        let k4 = nf * ((nf + 1.0) * u4 - 3.0 * (nf - 1.0) * u2 * u2 / nf)
            / ((nf - 1.0) * (nf - 2.0) * (nf - 3.0));
        k4 / (k2_u * k2_u)
    };

    let k2_sd = sd2 / (nf - 1.0);
    let std_sd = k2_sd.sqrt();
    let skew_sd = if k2_sd.abs() < 1e-24 {
        0.0
    } else {
        (nf * sd3 / ((nf - 1.0) * (nf - 2.0))) / k2_sd.powf(1.5)
    };

    // 单趟扫桶提取全部 5 个精确离散分位数（零排序，100% 逐位一致）
    let qs = [0.10f64, 0.25, 0.50, 0.75, 0.90];
    let mut q_out = [0.0f64; 5];
    let mut b = min_b;
    let mut b_next = hist[b];
    for qi in 0..5 {
        let pos = qs[qi] * (n_tot - 1) as f64;
        let lo = pos.floor() as u64;
        let hi = (lo + 1).min(n_tot - 1);
        let frac = pos - lo as f64;
        while b < max_b && lo >= b_next {
            b += 1;
            b_next += hist[b];
        }
        let v_lo = (b as i32 - 23) as f64;
        let mut b2 = b;
        let mut bn2 = b_next;
        while b2 < max_b && hi >= bn2 {
            b2 += 1;
            bn2 += hist[b2];
        }
        let v_hi = (b2 as i32 - 23) as f64;
        q_out[qi] = v_lo * (1.0 - frac) + v_hi * frac;
    }
    let q10 = q_out[0];
    let q25 = q_out[1];
    let med = q_out[2];
    let q75 = q_out[3];
    let q90 = q_out[4];

    // 精确逐笔一阶自相关与相邻跳变绝对均值（利用预计算的 row_sum/col_sum + 紧凑非零转移列表单趟求值）
    let (ac1_u, ac1_sd, jump_mad) = if n_tr < 2 {
        (f32::NAN, f32::NAN, f32::NAN)
    } else {
        let mtr = n_tr as f64;
        let (mut sum_prev_u, mut sum_curr_u) = (0.0f64, 0.0f64);
        let (mut sum_prev_sd, mut sum_curr_sd) = (0.0f64, 0.0f64);
        for s in 0..m {
            let rs = row_sum[s] as f64;
            let cs = col_sum[s] as f64;
            sum_prev_u += rs * d_val[s];
            sum_curr_u += cs * d_val[s];
            sum_prev_sd += rs * sd_val[s];
            sum_curr_sd += cs * sd_val[s];
        }
        let mpu = sum_prev_u / mtr;
        let mcu = sum_curr_u / mtr;
        let mps = sum_prev_sd / mtr;
        let mcs = sum_curr_sd / mtr;

        let mut dpu_arr = [0.0f64; MAX_STATES];
        let mut dcu_arr = [0.0f64; MAX_STATES];
        let mut dps_arr = [0.0f64; MAX_STATES];
        let mut dcs_arr = [0.0f64; MAX_STATES];
        let (mut vpu, mut vcu, mut vps, mut vcs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for s in 0..m {
            let dpu = d_val[s] - mpu;
            let dcu = d_val[s] - mcu;
            let dps = sd_val[s] - mps;
            let dcs = sd_val[s] - mcs;
            dpu_arr[s] = dpu;
            dcu_arr[s] = dcu;
            dps_arr[s] = dps;
            dcs_arr[s] = dcs;
            let rs = row_sum[s] as f64;
            let cs = col_sum[s] as f64;
            vpu += rs * dpu * dpu;
            vcu += cs * dcu * dcu;
            vps += rs * dps * dps;
            vcs += cs * dcs * dcs;
        }
        let (mut cov_u, mut cov_s, mut jump_abs_sum) = (0.0f64, 0.0f64, 0.0f64);
        for &(uu, vv, cf) in nz_trans {
            let u = uu as usize;
            let v = vv as usize;
            cov_u += cf * dpu_arr[u] * dcu_arr[v];
            cov_s += cf * dps_arr[u] * dcs_arr[v];
            jump_abs_sum += cf * (d_val[v] - d_val[u]).abs();
        }
        let au = if vpu <= 1e-24 || vcu <= 1e-24 {
            0.0
        } else {
            (cov_u / (vpu.sqrt() * vcu.sqrt())) as f32
        };
        let asd = if vps <= 1e-24 || vcs <= 1e-24 {
            0.0
        } else {
            (cov_s / (vps.sqrt() * vcs.sqrt())) as f32
        };
        (au, asd, (jump_abs_sum / mtr) as f32)
    };

    let half_diff_u = if n_h1 > 0 && n_h2 > 0 {
        (sum_u_h2 / n_h2 as f64 - sum_u_h1 / n_h1 as f64) as f32
    } else {
        f32::NAN
    };
    let half_diff_sd = if n_h1 > 0 && n_h2 > 0 {
        (sum_sd_h2 / n_h2 as f64 - sum_sd_h1 / n_h1 as f64) as f32
    } else {
        f32::NAN
    };

    out[0] = mean_u as f32;
    out[1] = std_u as f32;
    out[2] = skew_u as f32;
    out[3] = kurt_u as f32;
    out[4] = q10 as f32;
    out[5] = med as f32;
    out[6] = q90 as f32;
    out[7] = (q75 - q25) as f32;
    out[8] = (ge2_cnt as f64 / nf) as f32;
    out[9] = (le2_cnt as f64 / nf) as f32;
    out[10] = ac1_u;
    out[11] = jump_mad;
    out[12] = half_diff_u;
    out[13] = mean_sd as f32;
    out[14] = std_sd as f32;
    out[15] = skew_sd as f32;
    out[16] = ac1_sd;
    out[17] = half_diff_sd;
}

/// L4_mktex: 计算个股双树落差相对全市场基准双树落差的超额异常指标
#[inline]
fn compute_l4_excess_stats(
    la: &[u8; MAX_STATES],
    lb: &[u8; MAX_STATES],
    pb: &[f64; MAX_STATES],
    mkt_la: &[u8; MAX_STATES],
    mkt_lb: &[u8; MAX_STATES],
    m: usize,
    out: &mut [f32; 8],
) {
    let half = m / 2;
    let mut dl_i = [0.0f64; MAX_STATES];
    let mut dl_m = [0.0f64; MAX_STATES];

    let mut ex_max = f64::NEG_INFINITY;
    let mut ex_min = f64::INFINITY;
    let mut ex_l1 = 0.0f64;
    let mut ex_wb = 0.0f64;
    let mut buy_ex_wb = 0.0f64;
    let mut sell_ex_wb = 0.0f64;
    let mut buy_wb_sum = 0.0f64;
    let mut sell_wb_sum = 0.0f64;
    let mut buy_ex_max = f64::NEG_INFINITY;
    let mut sell_ex_max = f64::NEG_INFINITY;

    for s in 0..m {
        let di = (la[s] as i32 - lb[s] as i32) as f64;
        let dm = (mkt_la[s] as i32 - mkt_lb[s] as i32) as f64;
        let ex = di - dm;
        dl_i[s] = di;
        dl_m[s] = dm;
        if ex > ex_max {
            ex_max = ex;
        }
        if ex < ex_min {
            ex_min = ex;
        }
        ex_l1 += ex.abs();
        ex_wb += pb[s] * ex;
        if s < half {
            buy_ex_wb += pb[s] * ex;
            buy_wb_sum += pb[s];
            if ex > buy_ex_max {
                buy_ex_max = ex;
            }
        } else {
            sell_ex_wb += pb[s] * ex;
            sell_wb_sum += pb[s];
            if ex > sell_ex_max {
                sell_ex_max = ex;
            }
        }
    }

    let cond_buy = if buy_wb_sum > 1e-9 {
        buy_ex_wb / buy_wb_sum
    } else {
        0.0
    };
    let cond_sell = if sell_wb_sum > 1e-9 {
        sell_ex_wb / sell_wb_sum
    } else {
        0.0
    };

    out[0] = ex_max as f32;
    out[1] = ex_min as f32;
    out[2] = (ex_l1 / m as f64) as f32;
    out[3] = ex_wb as f32;
    out[4] = (buy_ex_wb - sell_ex_wb) as f32;
    out[5] = (cond_buy - cond_sell) as f32;
    out[6] = (buy_ex_max - sell_ex_max) as f32;
    out[7] = corr_small_slice(&dl_i, &dl_m, m);
}

// ============================================================================
// 因子名称表与布局偏移定义（进程级缓存，零重名严格校验）
// ============================================================================

struct FactorLayout {
    names: Vec<String>,
    off_l1_raw: usize,
    off_l2_raw: usize,
    off_l3_raw: usize,
    off_l4_raw: usize,
    total_cols: usize,
    cs_pairs: Vec<(usize, usize, usize)>, // (src_col, dst_zscore_col, dst_resid_col)
}

fn build_factor_layout() -> FactorLayout {
    let mut names = Vec::with_capacity(N_FACTORS);
    let mut cs_pairs = Vec::with_capacity(20_000);

    // ---- 1. L1_tree raw (4 * 4 * 7 * 6 * 14 = 9,408) ----
    let off_l1_raw = names.len();
    let mut l1_core_srcs = Vec::new();
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for per in 0..N_PERIODS {
                let is_core = CORE_PERIOD_IDXS.contains(&per);
                for v in 0..N_VIEWS {
                    for st in 0..14 {
                        let col_idx = names.len();
                        let base = format!(
                            "L1_tree__{}__{}__{}__{}__{}",
                            DIM_NAMES[d],
                            VIEW_NAMES[v],
                            PARAM_NAMES[p],
                            PERIOD_NAMES[per],
                            L1_STAT_NAMES[st]
                        );
                        if is_core {
                            l1_core_srcs.push((col_idx, base.clone()));
                        }
                        names.push(base);
                    }
                }
            }
        }
    }

    // ---- L1_tree zscore + resid (4,032 * 2 = 8,064) ----
    for (src_idx, base) in l1_core_srcs {
        let z_idx = names.len();
        names.push(format!("{base}__zscore"));
        let r_idx = names.len();
        names.push(format!("{base}__resid"));
        cs_pairs.push((src_idx, z_idx, r_idx));
    }

    // ---- 2. L2_tick raw (4 * 4 * 6 * 18 = 1,728) ----
    let off_l2_raw = names.len();
    let mut l2_srcs = Vec::new();
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for v in 0..N_VIEWS {
                for st in 0..18 {
                    let col_idx = names.len();
                    let base = format!(
                        "L2_tick__{}__{}__{}__P0_full__{}",
                        DIM_NAMES[d], VIEW_NAMES[v], PARAM_NAMES[p], L2_STAT_NAMES[st]
                    );
                    l2_srcs.push((col_idx, base.clone()));
                    names.push(base);
                }
            }
        }
    }

    for (src_idx, base) in l2_srcs {
        let z_idx = names.len();
        names.push(format!("{base}__zscore"));
        let r_idx = names.len();
        names.push(format!("{base}__resid"));
        cs_pairs.push((src_idx, z_idx, r_idx));
    }

    // ---- 3. L3_win5m raw (4 * 2 * 3 * 159 = 3,816) ----
    let off_l3_raw = names.len();
    let mut l3_cs_srcs = Vec::new();
    let dummy_cols: Vec<String> = VIEW_NAMES.iter().map(|s| s.to_string()).collect();
    let raw_feat_names = generate_feature_names(&dummy_cols, true, true);
    assert_eq!(
        raw_feat_names.len(),
        features_output_len(N_VIEWS, true, true)
    );

    let win_params = [0usize, 2usize]; // g1_s1 (self) vs g2_s1 (mkt/fixed)
    for d in 0..N_DIMS {
        for &p in &win_params {
            for sk in 0..3 {
                let want_cs = sk == 0 || sk == 2; // WlocNet & WfixNet
                // 153 features from extract_features_col_major_f32
                for fnm in &raw_feat_names {
                    let col_idx = names.len();
                    let base = if let Some(pos) = fnm.find("_corr_") {
                        let va = &fnm[0..pos];
                        let vb = &fnm[pos + 6..];
                        format!(
                            "L3_win5m__{}__{}_x_{}__{}__{}__xcorr",
                            DIM_NAMES[d], va, vb, PARAM_NAMES[p], SEQ_KIND_NAMES[sk]
                        )
                    } else {
                        let mut matched = None;
                        for &vn in &VIEW_NAMES {
                            if let Some(rest) = fnm.strip_prefix(vn) {
                                if let Some(stat_sfx) = rest.strip_prefix('_') {
                                    matched = Some((vn, stat_sfx));
                                    break;
                                }
                            }
                        }
                        let (vn, stat_sfx) = matched.expect("feature name prefix match");
                        format!(
                            "L3_win5m__{}__{}__{}__{}__{}",
                            DIM_NAMES[d], vn, PARAM_NAMES[p], SEQ_KIND_NAMES[sk], stat_sfx
                        )
                    };
                    if want_cs {
                        l3_cs_srcs.push((col_idx, base.clone()));
                    }
                    names.push(base);
                }
                // +6 last3_mean (尾盘最后 3 个 5 分钟窗均值)
                for v in 0..N_VIEWS {
                    let col_idx = names.len();
                    let base = format!(
                        "L3_win5m__{}__{}__{}__{}__last3_mean",
                        DIM_NAMES[d], VIEW_NAMES[v], PARAM_NAMES[p], SEQ_KIND_NAMES[sk]
                    );
                    if want_cs {
                        l3_cs_srcs.push((col_idx, base.clone()));
                    }
                    names.push(base);
                }
            }
        }
    }

    for (src_idx, base) in l3_cs_srcs {
        let z_idx = names.len();
        names.push(format!("{base}__zscore"));
        let r_idx = names.len();
        names.push(format!("{base}__resid"));
        cs_pairs.push((src_idx, z_idx, r_idx));
    }

    // ---- 4. L4_mktex raw (4 * 4 * 3 * 6 * 2 * 8 = 4,608) ----
    let off_l4_raw = names.len();
    let mut l4_full_srcs = Vec::new();
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for (pi, &per) in CORE_PERIOD_IDXS.iter().enumerate() {
                for v in 0..N_VIEWS {
                    for mb in 0..2 {
                        for st in 0..8 {
                            let col_idx = names.len();
                            let base = format!(
                                "L4_mktex__{}__{}__{}_{}__{}__{}",
                                DIM_NAMES[d],
                                VIEW_NAMES[v],
                                PARAM_NAMES[p],
                                MKT_BASE_NAMES[mb],
                                PERIOD_NAMES[per],
                                L4_STAT_NAMES[st]
                            );
                            if pi == 0 {
                                l4_full_srcs.push((col_idx, base.clone()));
                            }
                            names.push(base);
                        }
                    }
                }
            }
        }
    }

    for (src_idx, base) in l4_full_srcs {
        let z_idx = names.len();
        names.push(format!("{base}__zscore"));
        let r_idx = names.len();
        names.push(format!("{base}__resid"));
        cs_pairs.push((src_idx, z_idx, r_idx));
    }

    let total_cols = names.len();
    assert_eq!(total_cols, N_FACTORS, "huff3_dual 因子列数不匹配！");
    let uniq: BTreeSet<&str> = names.iter().map(|s| s.as_str()).collect();
    assert_eq!(uniq.len(), total_cols, "存在重复因子名！");

    FactorLayout {
        names,
        off_l1_raw,
        off_l2_raw,
        off_l3_raw,
        off_l4_raw,
        total_cols,
        cs_pairs,
    }
}

fn factor_layout() -> &'static FactorLayout {
    static LAYOUT: OnceLock<FactorLayout> = OnceLock::new();
    LAYOUT.get_or_init(build_factor_layout)
}

// ============================================================================
// 跨股聚合所需紧致数据结构（全堆分配，零大栈帧）
// ============================================================================

#[derive(Clone, Copy)]
struct StockMeta {
    trade_count: u32,
    total_turnover: f64,
}

struct PerStockCore {
    // 供 L4 全市场基准树聚合与超额逆袭计算：3 个核心时段 × 4 套 dim × 2 套 cfg × 4 把尺子 × 24 态
    core_weights: [[[[[f64; MAX_STATES]; N_TREES]; N_CFGS]; N_DIMS]; 3],
    // raw_probs 与 valid 不依赖平滑参数 sm，只按 cfg 存储（省一半内存与带宽）
    core_probs: [[[[[f64; MAX_STATES]; N_TREES]; N_CFGS]; N_DIMS]; 3],
    core_valid: [[[[bool; N_TREES]; N_CFGS]; N_DIMS]; 3],
    core_codes: [[[[[u8; MAX_STATES]; N_TREES]; N_PARAMS]; N_DIMS]; 3],
}

struct MktBenchData {
    mkt_tot_w: [[[[[f64; MAX_STATES]; N_TREES]; N_CFGS]; N_DIMS]; 3],
    mkt_eq_w: [[[[[f64; MAX_STATES]; N_TREES]; N_CFGS]; N_DIMS]; 3],
    mkt_codes: [[[[[[u8; MAX_STATES]; N_TREES]; 2]; N_PARAMS]; N_DIMS]; 3],
    mkt_ok: [[[[[bool; N_TREES]; 2]; N_PARAMS]; N_DIMS]; 3],
}

// ============================================================================
// 单股 O(n) 拆单重数、LSB 基数排序与融合双配置单趟聚合核
// ============================================================================

/// O(n) 拆单重数计算：委托号 <= u32::MAX 时走单数组紧致 u64 开放定址哈希表（单缓存行同时存 key|cnt，减半访存），
/// 否则退化至 i64 双数组版。
#[inline]
fn fill_order_multiplicity_ht(
    ords: &[i64],
    max_ord: i64,
    out_mult: &mut Vec<u32>,
    ht_u64: &mut Vec<u64>,
    ht_keys: &mut Vec<i64>,
    ht_cnts: &mut Vec<u32>,
) {
    let n = ords.len();
    out_mult.clear();
    out_mult.resize(n, 0);
    if n == 0 {
        return;
    }
    let cap = (n.saturating_mul(2)).next_power_of_two().max(64);
    let shift = 64 - cap.trailing_zeros();
    let mask = cap - 1;

    if max_ord <= u32::MAX as i64 {
        if ht_u64.len() < cap {
            ht_u64.resize(cap, 0);
        }
        let ht = &mut ht_u64[0..cap];
        ht.fill(0);

        let mut prev_ord = 0i64;
        let mut prev_slot = 0usize;
        for i in 0..n {
            let ord = ords[i];
            if ord <= 0 {
                out_mult[i] = u32::MAX;
                continue;
            }
            if ord == prev_ord {
                ht[prev_slot] += 1;
                out_mult[i] = prev_slot as u32;
                continue;
            }
            let key_hi = (ord as u64) << 32;
            let mut slot = ((ord as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
            loop {
                let entry = ht[slot];
                if (entry & 0xFFFF_FFFF_0000_0000) == key_hi {
                    ht[slot] = entry + 1;
                    break;
                }
                if entry == 0 {
                    ht[slot] = key_hi | 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            prev_ord = ord;
            prev_slot = slot;
            out_mult[i] = slot as u32;
        }
        for i in 0..n {
            let s = out_mult[i];
            out_mult[i] = if s == u32::MAX {
                1
            } else {
                ht[s as usize] as u32
            };
        }
        return;
    }

    if ht_keys.len() < cap {
        ht_keys.resize(cap, 0);
        ht_cnts.resize(cap, 0);
    }
    ht_keys[0..cap].fill(0);

    let mut prev_ord = 0i64;
    let mut prev_slot = 0usize;
    for i in 0..n {
        let ord = ords[i];
        if ord <= 0 {
            out_mult[i] = u32::MAX;
            continue;
        }
        if ord == prev_ord {
            ht_cnts[prev_slot] += 1;
            out_mult[i] = prev_slot as u32;
            continue;
        }
        let mut slot = ((ord as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
        loop {
            let k = ht_keys[slot];
            if k == ord {
                ht_cnts[slot] += 1;
                break;
            }
            if k == 0 {
                ht_keys[slot] = ord;
                ht_cnts[slot] = 1;
                break;
            }
            slot = (slot + 1) & mask;
        }
        prev_ord = ord;
        prev_slot = slot;
        out_mult[i] = slot as u32;
    }
    for i in 0..n {
        let s = out_mult[i];
        out_mult[i] = if s == u32::MAX {
            1
        } else {
            ht_cnts[s as usize]
        };
    }
}

/// 融合双配置单趟聚合核：每套 dim 一次性完成 cfg=0/1 聚合（8 趟减半为 4 趟，直接读打包 meta u32）
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn agg_pair_cfg<F: Fn(usize, u32) -> (usize, usize)>(
    n: usize,
    half_idx: usize,
    meta: &[u32],
    turnover: &[f64],
    w_urg: &[f64],
    w_imp: &[f64],
    agg: &mut AggScratch,
    win_cnt: &mut [u32; N_WINS],
    cnt_h1: &mut [[u32; MAX_STATES]; N_CFGS],
    cnt_h2: &mut [[u32; MAX_STATES]; N_CFGS],
    state_pair_fn: F,
) {
    unsafe {
        std::ptr::write_bytes(&mut agg.win_w as *mut _, 0, 1);
        std::ptr::write_bytes(&mut agg.trans as *mut _, 0, 1);
    }
    *win_cnt = [0u32; N_WINS];
    *cnt_h1 = [[0u32; MAX_STATES]; N_CFGS];
    *cnt_h2 = [[0u32; MAX_STATES]; N_CFGS];

    let m0 = meta[0];
    let (mut prev_s0, mut prev_s1) = state_pair_fn(0, m0);
    {
        let w = ((m0 >> 8) & 63) as usize;
        let amt = turnover[0];
        let wu = w_urg[0];
        let wi = w_imp[0];
        let d0 = &mut agg.win_w[0][w][prev_s0];
        d0[0] += 1.0;
        d0[1] += amt;
        d0[2] += wu;
        d0[3] += wi;
        let d1 = &mut agg.win_w[1][w][prev_s1];
        d1[0] += 1.0;
        d1[1] += amt;
        d1[2] += wu;
        d1[3] += wi;
        win_cnt[w] += 1;
        if 0 < half_idx {
            cnt_h1[0][prev_s0] += 1;
            cnt_h1[1][prev_s1] += 1;
        } else {
            cnt_h2[0][prev_s0] += 1;
            cnt_h2[1][prev_s1] += 1;
        }
    }
    for i in 1..half_idx {
        let mi = meta[i];
        let (s0, s1) = state_pair_fn(i, mi);
        let w = ((mi >> 8) & 63) as usize;
        let amt = turnover[i];
        let wu = w_urg[i];
        let wi = w_imp[i];
        let d0 = &mut agg.win_w[0][w][s0];
        d0[0] += 1.0;
        d0[1] += amt;
        d0[2] += wu;
        d0[3] += wi;
        let d1 = &mut agg.win_w[1][w][s1];
        d1[0] += 1.0;
        d1[1] += amt;
        d1[2] += wu;
        d1[3] += wi;
        win_cnt[w] += 1;
        cnt_h1[0][s0] += 1;
        cnt_h1[1][s1] += 1;
        agg.trans[0][prev_s0][s0] += 1;
        agg.trans[1][prev_s1][s1] += 1;
        prev_s0 = s0;
        prev_s1 = s1;
    }
    let start_h2 = half_idx.max(1);
    for i in start_h2..n {
        let mi = meta[i];
        let (s0, s1) = state_pair_fn(i, mi);
        let w = ((mi >> 8) & 63) as usize;
        let amt = turnover[i];
        let wu = w_urg[i];
        let wi = w_imp[i];
        let d0 = &mut agg.win_w[0][w][s0];
        d0[0] += 1.0;
        d0[1] += amt;
        d0[2] += wu;
        d0[3] += wi;
        let d1 = &mut agg.win_w[1][w][s1];
        d1[0] += 1.0;
        d1[1] += amt;
        d1[2] += wu;
        d1[3] += wi;
        win_cnt[w] += 1;
        cnt_h2[0][s0] += 1;
        cnt_h2[1][s1] += 1;
        agg.trans[0][prev_s0][s0] += 1;
        agg.trans[1][prev_s1][s1] += 1;
        prev_s0 = s0;
        prev_s1 = s1;
    }
}

/// 11+11+10 bit LSB 基数排序（20 KB 栈直方图独立成帧，零分支预测失败），排序 key = (gap << 32) | idx。
/// 返回 true 表示排序结果在 `buf_a`，false 表示在 `buf_b`。
#[inline(never)]
fn radix_sort_gap_u64(
    ord_gap: &[u64],
    max_gap: u64,
    buf_a: &mut Vec<u64>,
    buf_b: &mut Vec<u64>,
) -> bool {
    let n = ord_gap.len();
    buf_a.clear();
    buf_a.reserve(n);
    buf_b.resize(n, 0);

    let need1 = max_gap >= (1u64 << 11);
    let need2 = max_gap >= (1u64 << 22);

    let mut c0 = [0u32; 2048];
    let mut c1 = [0u32; 2048];
    let mut c2 = [0u32; 1024];

    for i in 0..n {
        let g = ord_gap[i];
        buf_a.push((g << 32) | (i as u64));
        c0[(g as usize) & 0x7FF] += 1;
        if need1 {
            c1[((g >> 11) as usize) & 0x7FF] += 1;
        }
        if need2 {
            c2[((g >> 22) as usize) & 0x3FF] += 1;
        }
    }

    // Pass 0: bits 0..11 of gap (bits 32..43 of u64)
    let mut acc = 0u32;
    for b in 0..2048 {
        let cnt = c0[b];
        c0[b] = acc;
        acc += cnt;
    }
    for i in 0..n {
        let x = buf_a[i];
        let b = ((x >> 32) as usize) & 0x7FF;
        let p = c0[b] as usize;
        c0[b] = (p + 1) as u32;
        buf_b[p] = x;
    }
    if !need1 {
        return false; // result in buf_b
    }

    // Pass 1: bits 11..22 of gap (bits 43..54 of u64)
    acc = 0;
    for b in 0..2048 {
        let cnt = c1[b];
        c1[b] = acc;
        acc += cnt;
    }
    for i in 0..n {
        let x = buf_b[i];
        let b = ((x >> 43) as usize) & 0x7FF;
        let p = c1[b] as usize;
        c1[b] = (p + 1) as u32;
        buf_a[p] = x;
    }
    if !need2 {
        return true; // result in buf_a
    }

    // Pass 2: bits 22..32 of gap (bits 54..64 of u64)
    acc = 0;
    for b in 0..1024 {
        let cnt = c2[b];
        c2[b] = acc;
        acc += cnt;
    }
    for i in 0..n {
        let x = buf_a[i];
        let b = ((x >> 54) as usize) & 0x3FF;
        let p = c2[b] as usize;
        c2[b] = (p + 1) as u32;
        buf_b[p] = x;
    }
    false // result in buf_b
}

// ============================================================================
// 列裁剪早退 AVX2 / SWAR 逐行解析核（消费 crate::fast_csv_reader::with_transaction_csv_lines）
// ============================================================================

const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
const SHIFT_US: i64 = 90 * 60 * 1_000_000;
const MORNING_START_US: i64 = (9 * 3600 + 30 * 60) * 1_000_000;
const MORNING_END_EXCL_US: i64 = (11 * 3600 + 30 * 60 + 1) * 1_000_000;
const AFTERNOON_START_US: i64 = (13 * 3600) * 1_000_000;
const AFTERNOON_END_EXCL_US: i64 = (14 * 3600 + 57 * 60 + 1) * 1_000_000;

const POW10_F64: [f64; 16] = [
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
    if neg { -val } else { val }
}

#[cold]
#[inline(never)]
fn parse_f64_slow(bytes: &[u8]) -> f64 {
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
fn parse_f64_fast_exact(bytes: &[u8]) -> f64 {
    let len = bytes.len();
    if len == 0 {
        return 0.0;
    }
    let mut i = 0usize;
    let mut neg = false;
    if bytes[0] == b'-' {
        neg = true;
        i = 1;
    } else if bytes[0] == b'+' {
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
    if int_digits > 15 {
        return parse_f64_slow(bytes);
    }
    if i == len {
        let r = int_u as f64;
        return if neg { -r } else { r };
    }
    if bytes[i] != b'.' {
        return parse_f64_slow(bytes);
    }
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
    if i != len || frac_digits > 15 {
        return parse_f64_slow(bytes);
    }
    let r = if frac_u == 0 {
        int_u as f64
    } else {
        (int_u as f64) + (frac_u as f64) / POW10_F64[frac_digits]
    };
    if neg { -r } else { r }
}

#[inline(always)]
fn parse_8_digits_swar(b: &[u8]) -> Option<u64> {
    let chunk = u64::from_le_bytes(b[0..8].try_into().unwrap());
    let x = chunk ^ 0x3030_3030_3030_3030;
    if ((x | x.wrapping_add(0x0606_0606_0606_0606)) & 0xF0F0_F0F0_F0F0_F0F0) != 0 {
        return None;
    }
    let x = (x & 0x00FF_00FF_00FF_00FF).wrapping_mul(10) + ((x >> 8) & 0x00FF_00FF_00FF_00FF);
    let x = (x & 0x0000_FFFF_0000_FFFF).wrapping_mul(100) + ((x >> 16) & 0x0000_FFFF_0000_FFFF);
    let x = (x & 0x0000_0000_FFFF_FFFF).wrapping_mul(10000) + (x >> 32);
    Some(x)
}

#[inline(always)]
fn parse_exchtime_fast(b: &[u8]) -> i64 {
    if b.len() == 16 {
        if let (Some(hi), Some(lo)) = (parse_8_digits_swar(&b[0..8]), parse_8_digits_swar(&b[8..16]))
        {
            return (hi * 100_000_000 + lo) as i64;
        }
    }
    parse_i64_fast(b)
}

/// AVX2 32 字节分块查找前 `target` 个逗号（支持先找前 11 个判 flag 早退，再续找剩余 4 个，零栈清零开销）
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn find_commas_u16_range(
    line: &[u8],
    start_byte: usize,
    start_cnt: usize,
    target: usize,
    out: &mut [u16; 15],
) -> usize {
    use std::arch::x86_64::*;
    let len = line.len();
    let ptr = line.as_ptr();
    let mut cnt = start_cnt;
    let mut i = start_byte;
    unsafe {
        let v_comma = _mm256_set1_epi8(b',' as i8);
        while i + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let eq = _mm256_cmpeq_epi8(chunk, v_comma);
            let mut mask = _mm256_movemask_epi8(eq) as u32;
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                *out.get_unchecked_mut(cnt) = (i + tz) as u16;
                cnt += 1;
                if cnt == target {
                    return target;
                }
                mask &= mask - 1;
            }
            i += 32;
        }
    }
    while i < len {
        if unsafe { *ptr.add(i) } == b',' {
            out[cnt] = i as u16;
            cnt += 1;
            if cnt == target {
                return target;
            }
        }
        i += 1;
    }
    cnt
}

/// 非 AVX2 平台/目标特性的标量安全回退分支
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn find_commas_u16_range(
    line: &[u8],
    start_byte: usize,
    start_cnt: usize,
    target: usize,
    out: &mut [u16; 15],
) -> usize {
    let mut cnt = start_cnt;
    let mut i = start_byte;
    let len = line.len();
    while i < len {
        if line[i] == b',' {
            out[cnt] = i as u16;
            cnt += 1;
            if cnt == target {
                return target;
            }
        }
        i += 1;
    }
    cnt
}

#[inline(never)]
fn compute_per_stock_stream(
    code: &str,
    date: i64,
    est_file_size: u64,
    layout: &FactorLayout,
    ts: &mut TradeScratch,
    row: &mut [f32],
    core: &mut PerStockCore,
) -> Option<StockMeta> {
    ts.meta.clear();
    ts.price.clear();
    ts.turnover.clear();
    ts.dp_abs.clear();
    ts.dt_us.clear();
    ts.ord_gap.clear();
    ts.bid_ord.clear();
    ts.ask_ord.clear();

    // 粗估成交笔数，减少流式解析中途扩容
    let est_cap = ((est_file_size as usize) / 110).max(256);
    ts.meta.reserve(est_cap);
    ts.price.reserve(est_cap);
    ts.turnover.reserve(est_cap);
    ts.dp_abs.reserve(est_cap);
    ts.dt_us.reserve(est_cap);
    ts.ord_gap.reserve(est_cap);
    ts.bid_ord.reserve(est_cap);
    ts.ask_ord.reserve(est_cap);

    let code_bytes = code.as_bytes();
    let code_norm = normalize_symbol_digits(code_bytes);
    let mut date_buf = [0u8; 16];
    let date_str = {
        let mut x = date;
        let mut k = 16usize;
        while x > 0 {
            k -= 1;
            date_buf[k] = b'0' + (x % 10) as u8;
            x /= 10;
        }
        &date_buf[k..16]
    };

    let mut prev_price = 0.0f64;
    let mut prev_us = 0i64;
    let mut day_base_us = i64::MIN;
    let mut min_ord = i64::MAX;
    let mut max_ord = i64::MIN;
    let mut max_gap = 0u64;
    let mut min_prc = f64::INFINITY;
    let mut max_prc = f64::NEG_INFINITY;
    let mut sum_prc = 0.0f64;
    let mut sum_amt = 0.0f64;

    let read_res = with_transaction_csv_lines(code, date, |line: &[u8]| {
        let len = line.len();
        if len == 0 || len > u16::MAX as usize {
            return;
        }
        let mut commas = [0u16; 15];
        // 第一段仅扫到第 11 个逗号即可拿到 col 10 (flag)，撤单(32)直接早退，免扫行尾 4 个逗号
        let nc11 = find_commas_u16_range(line, 0, 0, 11, &mut commas);
        if nc11 < 10 {
            return;
        }
        let c9 = commas[9] as usize;
        let f10_end = if nc11 > 10 { commas[10] as usize } else { len };
        let f10 = &line[c9 + 1..f10_end];
        let sell: u8 = if f10 == b"66" {
            0
        } else if f10 == b"83" {
            1
        } else if f10 == b"32" || f10 == b"0" || f10.is_empty() {
            return;
        } else {
            match parse_i64_fast(f10) {
                66 => 0,
                83 => 1,
                _ => return,
            }
        };

        // col 0: symbol
        let f0 = &line[0..commas[0] as usize];
        if f0 != code_bytes {
            match code_norm {
                Some(cn) if f0 == cn => {}
                Some(cn) if normalize_symbol_digits(f0) == Some(cn) => {}
                _ => return,
            }
        }
        // col 2: date
        let f2 = &line[commas[1] as usize + 1..commas[2] as usize];
        if f2 != date_str && parse_i64_fast(f2) != date {
            return;
        }
        // col 4: exchtime (us, SWAR 16 位快速解析)
        let f4 = &line[commas[3] as usize + 1..commas[4] as usize];
        let exchtime_us = parse_exchtime_fast(f4);
        if exchtime_us == 0 {
            return;
        }
        let total_us = exchtime_us + OFFSET_US;
        let day_us = if day_base_us != i64::MIN
            && total_us >= day_base_us
            && total_us < day_base_us + 86_400_000_000
        {
            total_us - day_base_us
        } else {
            let d = total_us.rem_euclid(86_400_000_000);
            day_base_us = total_us - d;
            d
        };
        let (final_us, w) = if day_us >= MORNING_START_US && day_us < MORNING_END_EXCL_US {
            let m_us = day_us - MORNING_START_US;
            (total_us, ((m_us / 300_000_000) as usize).min(23) as u8)
        } else if day_us >= AFTERNOON_START_US && day_us < AFTERNOON_END_EXCL_US {
            let a_us = day_us - AFTERNOON_START_US;
            (
                total_us - SHIFT_US,
                (24 + ((a_us / 300_000_000) as usize).min(23)) as u8,
            )
        } else {
            return;
        };

        // col 7: price, col 9: turnover
        let f7 = &line[commas[6] as usize + 1..commas[7] as usize];
        let f9 = &line[commas[8] as usize + 1..c9];
        let p = parse_f64_fast_exact(f7);
        let amt = parse_f64_fast_exact(f9);
        if !p.is_finite() || !amt.is_finite() || p <= 0.0 || amt <= 0.0 {
            return;
        }

        // 仅对有效 66/83 连续竞价成交续扫剩余 4 个逗号（col 11..14）
        let nc = if nc11 == 11 {
            find_commas_u16_range(line, f10_end + 1, 11, 15, &mut commas)
        } else {
            nc11
        };
        let f13 = if nc > 12 {
            let end = if nc > 13 { commas[13] as usize } else { len };
            &line[commas[12] as usize + 1..end]
        } else {
            &[][..]
        };
        let f14 = if nc > 13 {
            let end = if nc > 14 { commas[14] as usize } else { len };
            &line[commas[13] as usize + 1..end]
        } else {
            &[][..]
        };
        let ask_order = parse_i64_fast(f13);
        let bid_order = parse_i64_fast(f14);

        let idx = ts.price.len();
        let (pm, dp) = if idx == 0 {
            (1u8, 0.0f64)
        } else {
            let d = p - prev_price;
            let mv = if d > 1e-6 {
                2u8
            } else if d < -1e-6 {
                0u8
            } else {
                1u8
            };
            (mv, d.abs())
        };
        let dt = if idx == 0 {
            0i64
        } else {
            (final_us - prev_us).max(0)
        };
        prev_price = p;
        prev_us = final_us;

        let cent = (((p * 100.0 + 0.5) as u64) % 10) as u8;
        let gap = bid_order.abs_diff(ask_order);
        if gap > max_gap {
            max_gap = gap;
        }
        if bid_order > 0 {
            min_ord = min_ord.min(bid_order);
            max_ord = max_ord.max(bid_order);
        }
        if ask_order > 0 {
            min_ord = min_ord.min(ask_order);
            max_ord = max_ord.max(ask_order);
        }
        min_prc = min_prc.min(p);
        max_prc = max_prc.max(p);
        sum_prc += p;
        sum_amt += amt;

        let packed_meta: u32 = ((w as u32) << 8)
            | ((cent as u32) << 4)
            | ((pm as u32) << 1)
            | (sell as u32);
        ts.meta.push(packed_meta);
        ts.bid_ord.push(bid_order);
        ts.ask_ord.push(ask_order);
        ts.price.push(p);
        ts.turnover.push(amt);
        ts.dp_abs.push(dp);
        ts.dt_us.push(dt);
        ts.ord_gap.push(gap);
    });
    if read_res.is_err() {
        return None;
    }

    let n = ts.price.len();
    if n < 32 || sum_amt <= 0.0 {
        return None;
    }
    let nf = n as f64;
    let mean_prc = sum_prc / nf;
    let imp_floor = (mean_prc * 1e-4).max(1e-6);
    let day_ord_span = if max_ord > min_ord {
        (max_ord - min_ord) as f64
    } else {
        1.0
    };

    // 1) 拆单重数：O(n) 单数组 u64 开放定址哈希表（零排序、零额外堆分配、100% 确定性且逐位一致）
    fill_order_multiplicity_ht(
        &ts.bid_ord,
        max_ord,
        &mut ts.bid_mult,
        &mut ts.ht_u64,
        &mut ts.ht_keys,
        &mut ts.ht_cnts,
    );
    fill_order_multiplicity_ht(
        &ts.ask_ord,
        max_ord,
        &mut ts.ask_mult,
        &mut ts.ht_u64,
        &mut ts.ht_keys,
        &mut ts.ht_cnts,
    );

    // 2) ord_gap 基数排序：O(n) 11+11+10 bit LSB radix sort，直接写 w_urg[i] = turnover[i] * avg_rk
    ts.w_urg.resize(n, 0.0);
    let mut self_urg_cuts = [0u64; 7];
    if max_gap <= u32::MAX as u64 {
        let in_a = radix_sort_gap_u64(&ts.ord_gap, max_gap, &mut ts.radix_a, &mut ts.radix_b);
        let sorted: &[u64] = if in_a { &ts.radix_a } else { &ts.radix_b };
        let mut st = 0usize;
        while st < n {
            let gval = sorted[st] >> 32;
            let mut ed = st + 1;
            while ed < n && (sorted[ed] >> 32) == gval {
                ed += 1;
            }
            let avg_rk = (0.5 * ((st + ed - 1) as f64) + 1.0) / nf;
            for k in st..ed {
                let idx = sorted[k] as u32 as usize;
                ts.w_urg[idx] = ts.turnover[idx] * avg_rk;
            }
            st = ed;
        }
        for q in 0..7 {
            let pos = (((n - 1) * (q + 1)) / 8).min(n - 1);
            self_urg_cuts[q] = sorted[pos] >> 32;
        }
    } else {
        ts.gap_pairs.clear();
        ts.gap_pairs.reserve(n);
        for i in 0..n {
            ts.gap_pairs.push((ts.ord_gap[i], i as u32));
        }
        ts.gap_pairs.sort_unstable_by_key(|&(g, _)| g);
        let mut st = 0usize;
        while st < n {
            let gval = ts.gap_pairs[st].0;
            let mut ed = st + 1;
            while ed < n && ts.gap_pairs[ed].0 == gval {
                ed += 1;
            }
            let avg_rk = (0.5 * ((st + ed - 1) as f64) + 1.0) / nf;
            for k in st..ed {
                let idx = ts.gap_pairs[k].1 as usize;
                ts.w_urg[idx] = ts.turnover[idx] * avg_rk;
            }
            st = ed;
        }
        for q in 0..7 {
            let pos = (((n - 1) * (q + 1)) / 8).min(n - 1);
            self_urg_cuts[q] = ts.gap_pairs[pos].0;
        }
    }

    // 就地计算 w_imp[i] = dp_abs[i] + imp_floor（复用 dp_abs，免多分配一个 Vec<f64>）
    for i in 0..n {
        ts.dp_abs[i] += imp_floor;
    }

    // 3) 价格四分位数 & 正微秒间隔三分位数（分区复用 select_nth_unstable）
    ts.tmp_f64.clear();
    ts.tmp_f64.extend_from_slice(&ts.price);
    let idx50 = (((n - 1) as f64) * 0.50).round().clamp(0.0, (n - 1) as f64) as usize;
    let idx25 = (((n - 1) as f64) * 0.25).round().clamp(0.0, (n - 1) as f64) as usize;
    let idx75 = (((n - 1) as f64) * 0.75).round().clamp(0.0, (n - 1) as f64) as usize;
    let cmp_f64 = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(Ordering::Equal);
    ts.tmp_f64.select_nth_unstable_by(idx50, cmp_f64);
    let prc_p50 = ts.tmp_f64[idx50];
    let prc_p25 = if idx25 < idx50 {
        ts.tmp_f64[0..idx50].select_nth_unstable_by(idx25, cmp_f64);
        ts.tmp_f64[idx25]
    } else {
        prc_p50
    };
    let prc_p75 = if idx75 > idx50 {
        ts.tmp_f64[idx50 + 1..n].select_nth_unstable_by(idx75 - idx50 - 1, cmp_f64);
        ts.tmp_f64[idx75]
    } else {
        prc_p50
    };
    let prc_span = (max_prc - min_prc).max(1e-6);

    ts.tmp_i64.clear();
    for &dt in &ts.dt_us {
        if dt > 0 {
            ts.tmp_i64.push(dt);
        }
    }
    let (dt_q1, dt_q2) = if ts.tmp_i64.len() >= 3 {
        let m_dt = ts.tmp_i64.len();
        let i1 = (((m_dt - 1) as f64) * (1.0 / 3.0))
            .round()
            .clamp(0.0, (m_dt - 1) as f64) as usize;
        let i2 = (((m_dt - 1) as f64) * (2.0 / 3.0))
            .round()
            .clamp(0.0, (m_dt - 1) as f64) as usize;
        ts.tmp_i64.select_nth_unstable(i1);
        let q1 = ts.tmp_i64[i1];
        let q2 = if i2 > i1 {
            ts.tmp_i64[i1 + 1..m_dt].select_nth_unstable(i2 - i1 - 1);
            ts.tmp_i64[i2]
        } else {
            q1
        };
        (q1.max(1), q2.max(q1 + 1))
    } else {
        (50_000i64, 500_000i64)
    };

    // L1/L2/L3 全部槽位均在下方显式写入（无效位写 NAN）
    let off_l1 = layout.off_l1_raw;
    let off_l2 = layout.off_l2_raw;
    let off_l3 = layout.off_l3_raw;

    // 逐 dim 一次性双配置融合单趟聚合（4 趟代替 8 趟，直接读打包 meta u32）
    let half_idx = n / 2;
    let c0 = self_urg_cuts[0];
    let c1 = self_urg_cuts[1];
    let c2 = self_urg_cuts[2];
    let c3 = self_urg_cuts[3];
    let c4 = self_urg_cuts[4];
    let c5 = self_urg_cuts[5];
    let c6 = self_urg_cuts[6];

    let agg = &mut *ts.agg;
    let fsc = &mut ts.fsc;
    let feat_out_5m = &mut ts.feat_out_5m;
    let meta = ts.meta.as_slice();
    let price = ts.price.as_slice();
    let turnover = ts.turnover.as_slice();
    let dt_us = ts.dt_us.as_slice();
    let ord_gap = ts.ord_gap.as_slice();
    let w_urg = ts.w_urg.as_slice();
    let w_imp = ts.dp_abs.as_slice();
    let bid_mult = ts.bid_mult.as_slice();
    let ask_mult = ts.ask_mult.as_slice();

    for d in 0..N_DIMS {
        let m = DIM_STATES[d];
        let mut win_cnt = [0u32; N_WINS];
        let mut cnt_h1_pair = [[0u32; MAX_STATES]; N_CFGS];
        let mut cnt_h2_pair = [[0u32; MAX_STATES]; N_CFGS];

        match d {
            0 => agg_pair_cfg(
                n,
                half_idx,
                meta,
                turnover,
                w_urg,
                w_imp,
                agg,
                &mut win_cnt,
                &mut cnt_h1_pair,
                &mut cnt_h2_pair,
                |i, mi| {
                    let dir8 = ((mi & 1) as usize) * 8;
                    let g = ord_gap[i];
                    let b0 = (g > c0) as usize
                        + (g > c1) as usize
                        + (g > c2) as usize
                        + (g > c3) as usize
                        + (g > c4) as usize
                        + (g > c5) as usize
                        + (g > c6) as usize;
                    let ratio = (g as f64) / day_ord_span;
                    let b1 = (ratio > FIXED_URG_CUTS[0]) as usize
                        + (ratio > FIXED_URG_CUTS[1]) as usize
                        + (ratio > FIXED_URG_CUTS[2]) as usize
                        + (ratio > FIXED_URG_CUTS[3]) as usize
                        + (ratio > FIXED_URG_CUTS[4]) as usize
                        + (ratio > FIXED_URG_CUTS[5]) as usize
                        + (ratio > FIXED_URG_CUTS[6]) as usize;
                    (dir8 + b0, dir8 + b1)
                },
            ),
            1 => agg_pair_cfg(
                n,
                half_idx,
                meta,
                turnover,
                w_urg,
                w_imp,
                agg,
                &mut win_cnt,
                &mut cnt_h1_pair,
                &mut cnt_h2_pair,
                |i, mi| {
                    let dir9 = ((mi & 1) as usize) * 9;
                    let bm = bid_mult[i];
                    let am = ask_mult[i];
                    let bt0 = (bm > 1) as usize + (bm > 4) as usize;
                    let at0 = (am > 1) as usize + (am > 4) as usize;
                    let bt1 = (bm > 2) as usize + (bm > 9) as usize;
                    let at1 = (am > 2) as usize + (am > 9) as usize;
                    (dir9 + bt0 * 3 + at0, dir9 + bt1 * 3 + at1)
                },
            ),
            2 => agg_pair_cfg(
                n,
                half_idx,
                meta,
                turnover,
                w_urg,
                w_imp,
                agg,
                &mut win_cnt,
                &mut cnt_h1_pair,
                &mut cnt_h2_pair,
                |i, mi| {
                    let base = ((mi & 1) as usize) * 12 + (((mi >> 1) & 3) as usize) * 4;
                    let dt = dt_us[i];
                    let pt0 = (dt != 0) as usize + (dt > dt_q1) as usize + (dt > dt_q2) as usize;
                    let pt1 = (dt >= 10_000) as usize
                        + (dt >= 200_000) as usize
                        + (dt >= 2_000_000) as usize;
                    (base + pt0, base + pt1)
                },
            ),
            _ => agg_pair_cfg(
                n,
                half_idx,
                meta,
                turnover,
                w_urg,
                w_imp,
                agg,
                &mut win_cnt,
                &mut cnt_h1_pair,
                &mut cnt_h2_pair,
                |i, mi| {
                    let dir8 = ((mi & 1) as usize) * 8;
                    let c10 = (mi >> 4) & 15;
                    let p = price[i];
                    let rg0 = (c10 == 0 || c10 == 5) as usize;
                    let pos0 =
                        (p > prc_p25) as usize + (p > prc_p50) as usize + (p > prc_p75) as usize;
                    let rg1 = (c10 == 0) as usize;
                    let rel = (p - min_prc) / prc_span;
                    let pos1 = (rel > 0.25) as usize
                        + (rel > 0.50) as usize
                        + (rel > 0.75) as usize;
                    (dir8 + rg0 * 4 + pos0, dir8 + rg1 * 4 + pos1)
                },
            ),
        }

        for cfg in 0..N_CFGS {
            let cnt_h1 = &cnt_h1_pair[cfg];
            let cnt_h2 = &cnt_h2_pair[cfg];
            let mut cnt_full = [0u32; MAX_STATES];
            let (mut n_tot_u64, mut n_h1_u64, mut n_h2_u64) = (0u64, 0u64, 0u64);
            for s in 0..m {
                cnt_full[s] = cnt_h1[s] + cnt_h2[s];
                n_tot_u64 += cnt_full[s] as u64;
                n_h1_u64 += cnt_h1[s] as u64;
                n_h2_u64 += cnt_h2[s] as u64;
            }

            // 预计算紧凑非零转移列表与行列和（供 L2 的 12 次对决共用，省去 24 次 24x24 扫描）
            let mut row_sum = [0u64; MAX_STATES];
            let mut col_sum = [0u64; MAX_STATES];
            let mut n_tr_u64 = 0u64;
            let mut n_nz = 0usize;
            for u in 0..m {
                let mut rs = 0u64;
                for v in 0..m {
                    let c = agg.trans[cfg][u][v];
                    if c != 0 {
                        let cu = c as u64;
                        rs += cu;
                        col_sum[v] += cu;
                        agg.nz_trans[n_nz] = (u as u8, v as u8, c as f64);
                        n_nz += 1;
                    }
                }
                row_sum[u] = rs;
                n_tr_u64 += rs;
            }

            // 由 48 个 5 分钟窗汇总出 7 个日内时段权重（按原 w 升序逐态累加保持逐位一致）
            unsafe {
                std::ptr::write_bytes(&mut agg.per_w as *mut _, 0, 1);
                std::ptr::write_bytes(&mut agg.per_probs as *mut _, 0, 1);
            }
            let mut per_cnt = [0u32; N_PERIODS];
            let seg_ranges: [(usize, usize); 6] =
                [(0, 6), (6, 12), (12, 24), (24, 36), (36, 42), (42, 48)];
            for seg in 0..6 {
                let (w0, w1) = seg_ranges[seg];
                let pidx = seg + 1;
                for w in w0..w1 {
                    per_cnt[pidx] += win_cnt[w];
                    for s in 0..m {
                        let ws = &agg.win_w[cfg][w][s];
                        for t in 0..N_TREES {
                            let val = ws[t];
                            agg.per_w[pidx][t][s] += val;
                            agg.per_w[0][t][s] += val;
                        }
                    }
                }
                per_cnt[0] += per_cnt[pidx];
            }

            for (ci, &cp) in CORE_PERIOD_IDXS.iter().enumerate() {
                core.core_weights[ci][d][cfg] = agg.per_w[cp];
            }

            // 先对 7 个时段一次性归一化 raw_probs，再对 sm = 0, 1 共用（省 50% 归一化与除法）
            let mut full_s1_codes = [[0u8; MAX_STATES]; N_TREES];
            let mut full_s1_ok = [false; N_TREES];
            let mut per_ok = [[false; N_TREES]; N_PERIODS];

            for per in 0..N_PERIODS {
                if per_cnt[per] >= 16 {
                    for t in 0..N_TREES {
                        per_ok[per][t] = normalize_weights_to_probs(
                            &agg.per_w[per][t],
                            m,
                            &mut agg.per_probs[per][t],
                        );
                    }
                }
                if let Some(ci) = CORE_PERIOD_IDXS.iter().position(|&x| x == per) {
                    core.core_valid[ci][d][cfg] = per_ok[per];
                    core.core_probs[ci][d][cfg] = agg.per_probs[per];
                }
            }

            let nz_slice = &agg.nz_trans[0..n_nz];
            for sm in 0..N_SMS {
                let p = cfg * 2 + sm;
                let eps = SMOOTH_EPS[sm];

                for per in 0..N_PERIODS {
                    let t_ok = per_ok[per];
                    let mut t_codes = [[0u8; MAX_STATES]; N_TREES];
                    let mut t_top3 = [[0usize; 3]; N_TREES];
                    for t in 0..N_TREES {
                        if t_ok[t] {
                            build_huffman_tree_from_probs(
                                &agg.per_probs[per][t],
                                m,
                                eps,
                                &mut t_codes[t],
                            );
                            t_top3[t] = top3_mask(&t_codes[t], &agg.per_probs[per][t], m);
                        }
                    }
                    if per == 0 && sm == 0 {
                        full_s1_codes = t_codes;
                        full_s1_ok = t_ok;
                    }
                    if let Some(ci) = CORE_PERIOD_IDXS.iter().position(|&x| x == per) {
                        core.core_codes[ci][d][p] = t_codes;
                    }

                    // 直接写入 flat_mat 的 L1_tree raw（无效位显式写 NAN）
                    let base_l1 = off_l1 + (((d * N_PARAMS + p) * N_PERIODS + per) * N_VIEWS) * 14;
                    for v in 0..N_VIEWS {
                        let (ta, tb) = VIEW_PAIRS[v];
                        let dst = base_l1 + v * 14;
                        if t_ok[ta] && t_ok[tb] {
                            let mut st_buf = [0.0f32; 14];
                            compute_l1_pair_stats(
                                &t_codes[ta],
                                &agg.per_probs[per][ta],
                                t_top3[ta],
                                &t_codes[tb],
                                &agg.per_probs[per][tb],
                                t_top3[tb],
                                m,
                                eps,
                                &mut st_buf,
                            );
                            row[dst..dst + 14].copy_from_slice(&st_buf);
                        } else {
                            row[dst..dst + 14].fill(f32::NAN);
                        }
                    }

                    // 全天时段直接写入 flat_mat 的 L2_tick raw
                    if per == 0 {
                        let base_l2 = off_l2 + ((d * N_PARAMS + p) * N_VIEWS) * 18;
                        for v in 0..N_VIEWS {
                            let (ta, tb) = VIEW_PAIRS[v];
                            let dst = base_l2 + v * 18;
                            if t_ok[ta] && t_ok[tb] {
                                let mut tk_buf = [0.0f32; 18];
                                compute_l2_tick_stats(
                                    &t_codes[ta],
                                    &t_codes[tb],
                                    &cnt_full,
                                    cnt_h1,
                                    cnt_h2,
                                    n_tot_u64,
                                    n_h1_u64,
                                    n_h2_u64,
                                    n_tr_u64,
                                    &row_sum,
                                    &col_sum,
                                    nz_slice,
                                    m,
                                    &mut tk_buf,
                                );
                                row[dst..dst + 18].copy_from_slice(&tk_buf);
                            } else {
                                row[dst..dst + 18].fill(f32::NAN);
                            }
                        }
                    }
                }
            }

            // ---- L3_win5m: 48 个 5 分钟窗口多树对决序列 -> extract_features_col_major_f32 ----
            let mut seq_loc_net = [f32::NAN; N_WINS * N_VIEWS];
            let mut seq_loc_gap = [f32::NAN; N_WINS * N_VIEWS];
            let mut seq_fix_net = [f32::NAN; N_WINS * N_VIEWS];
            let half_m = m / 2;

            for w in 0..N_WINS {
                let wc = win_cnt[w];
                if wc == 0 {
                    continue;
                }
                let mut w_probs = [[0.0f64; MAX_STATES]; N_TREES];
                let mut w_ok = [false; N_TREES];
                let t_start = if wc >= 8 { 0 } else { 1 };
                for t in t_start..N_TREES {
                    let mut sw = 0.0f64;
                    for s in 0..m {
                        let v = agg.win_w[cfg][w][s][t];
                        if v.is_finite() && v > 0.0 {
                            sw += v;
                        }
                    }
                    if sw > 0.0 {
                        w_ok[t] = true;
                        for s in 0..m {
                            let v = agg.win_w[cfg][w][s][t];
                            let vv = if v.is_finite() && v > 0.0 { v } else { 0.0 };
                            w_probs[t][s] = vv / sw;
                        }
                    }
                }

                for v in 0..N_VIEWS {
                    let (ta, tb) = VIEW_PAIRS[v];
                    if full_s1_ok[ta] && full_s1_ok[tb] && w_ok[tb] {
                        let mut net = 0.0f64;
                        for s in 0..half_m {
                            let dlt =
                                (full_s1_codes[ta][s] as i32 - full_s1_codes[tb][s] as i32) as f64;
                            net += w_probs[tb][s] * dlt;
                        }
                        for s in half_m..m {
                            let dlt =
                                (full_s1_codes[ta][s] as i32 - full_s1_codes[tb][s] as i32) as f64;
                            net -= w_probs[tb][s] * dlt;
                        }
                        seq_fix_net[v * N_WINS + w] = net as f32;
                    }
                }

                if wc >= 8 {
                    let mut w_codes = [[0u8; MAX_STATES]; N_TREES];
                    for t in 0..N_TREES {
                        if w_ok[t] {
                            build_huffman_tree_from_probs(
                                &w_probs[t],
                                m,
                                SMOOTH_EPS[0],
                                &mut w_codes[t],
                            );
                        }
                    }
                    for v in 0..N_VIEWS {
                        let (ta, tb) = VIEW_PAIRS[v];
                        if w_ok[ta] && w_ok[tb] {
                            let mut net = 0.0f64;
                            let mut gap = 0.0f64;
                            for s in 0..half_m {
                                let dlt =
                                    (w_codes[ta][s] as i32 - w_codes[tb][s] as i32) as f64;
                                let x = w_probs[tb][s] * dlt;
                                gap += x;
                                net += x;
                            }
                            for s in half_m..m {
                                let dlt =
                                    (w_codes[ta][s] as i32 - w_codes[tb][s] as i32) as f64;
                                let x = w_probs[tb][s] * dlt;
                                gap += x;
                                net -= x;
                            }
                            seq_loc_net[v * N_WINS + w] = net as f32;
                            seq_loc_gap[v * N_WINS + w] = gap as f32;
                        }
                    }
                }
            }

            let seqs = [&seq_loc_net, &seq_loc_gap, &seq_fix_net];
            for sk in 0..3 {
                let col_slice = seqs[sk];
                extract_features_col_major_f32(
                    col_slice,
                    N_WINS,
                    N_VIEWS,
                    true,
                    true,
                    fsc,
                    feat_out_5m,
                );
                let block_off = off_l3 + ((d * 2 + cfg) * 3 + sk) * 159;
                row[block_off..block_off + 153].copy_from_slice(feat_out_5m);
                // 尾盘最后 3 个窗口 (w = 45, 46, 47) 均值
                for v in 0..N_VIEWS {
                    let mut s_tail = 0.0f32;
                    let mut n_tail = 0usize;
                    for w in 45..48 {
                        let x = col_slice[v * N_WINS + w];
                        if x.is_finite() {
                            s_tail += x;
                            n_tail += 1;
                        }
                    }
                    row[block_off + 153 + v] = if n_tail > 0 {
                        s_tail / n_tail as f32
                    } else {
                        f32::NAN
                    };
                }
            }
        }
    }

    Some(StockMeta {
        trade_count: n as u32,
        total_turnover: sum_amt,
    })
}

// ============================================================================
// 全市场四生基准树、L4 超额写入、64 列瓦片横截面标准化与回归残差
// ============================================================================

#[inline]
fn solve3x3(mut m: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    for k in 0..3 {
        let mut piv = k;
        for i in (k + 1)..3 {
            if m[i][k].abs() > m[piv][k].abs() {
                piv = i;
            }
        }
        if m[piv][k].abs() < 1e-24 {
            return None;
        }
        if piv != k {
            m.swap(piv, k);
        }
        for i in 0..3 {
            if i != k {
                let f = m[i][k] / m[k][k];
                for j in k..4 {
                    m[i][j] -= f * m[k][j];
                }
            }
        }
    }
    Some([m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]])
}

#[derive(Clone, Copy, Default)]
struct CsColParams {
    src_c: u32,
    z_c: u32,
    r_c: u32,
    z_valid: bool,
    r_valid: bool,
    my: f64,
    std_y: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    mr: f64,
    std_r: f64,
}

#[inline]
fn compute_cs_col_params(
    src_c: usize,
    z_c: usize,
    r_c: usize,
    y: &[f32],
    x1: &[f64],
    x2: &[f64],
    r_tmp: &mut [f32],
) -> CsColParams {
    let n_rows = y.len();
    let mut z_valid = false;
    let mut my = 0.0f64;
    let mut std_y = 0.0f64;

    // 单趟同时累积 Z-score 一阶量与 OLS 正规方程量（严格保持 0..n_rows 顺序，100% 逐位一致）
    let (mut sy, mut ny) = (0.0f64, 0usize);
    let (mut n_reg, mut s_y, mut s_1, mut s_2) = (0usize, 0.0f64, 0.0f64, 0.0f64);
    let (mut s_11, mut s_22, mut s_12, mut s_1y, mut s_2y) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n_rows {
        let v = y[i] as f64;
        if v.is_finite() {
            sy += v;
            ny += 1;
            let a = x1[i];
            let b = x2[i];
            if a.is_finite() && b.is_finite() {
                n_reg += 1;
                s_y += v;
                s_1 += a;
                s_2 += b;
                s_11 += a * a;
                s_22 += b * b;
                s_12 += a * b;
                s_1y += a * v;
                s_2y += b * v;
            }
        }
    }
    if ny >= 10 {
        my = sy / ny as f64;
        let mut vy = 0.0f64;
        for i in 0..n_rows {
            let v = y[i] as f64;
            if v.is_finite() {
                let d = v - my;
                vy += d * d;
            }
        }
        std_y = (vy / (ny - 1) as f64).sqrt();
        if std_y > 1e-12 {
            z_valid = true;
        }
    }

    let mut r_valid = false;
    let (mut b0, mut b1, mut b2, mut mr, mut std_r) = (0.0, 0.0, 0.0, 0.0, 0.0);
    if n_reg >= 30 {
        let nf = n_reg as f64;
        let mat = [
            [nf, s_1, s_2, s_y],
            [s_1, s_11, s_12, s_1y],
            [s_2, s_12, s_22, s_2y],
        ];
        if let Some([tb0, tb1, tb2]) = solve3x3(mat) {
            let mut sr = 0.0f64;
            for i in 0..n_rows {
                let v = y[i] as f64;
                let a = x1[i];
                let b = x2[i];
                if v.is_finite() && a.is_finite() && b.is_finite() {
                    let r = v - (tb0 + tb1 * a + tb2 * b);
                    r_tmp[i] = r as f32;
                    sr += r;
                } else {
                    r_tmp[i] = f32::NAN;
                }
            }
            mr = sr / nf;
            let mut vr = 0.0f64;
            for i in 0..n_rows {
                let r = r_tmp[i] as f64;
                if r.is_finite() {
                    let d = r - mr;
                    vr += d * d;
                }
            }
            std_r = (vr / (nf - 1.0)).sqrt();
            if std_r > 1e-12 {
                r_valid = true;
                b0 = tb0;
                b1 = tb1;
                b2 = tb2;
            }
        }
    }

    CsColParams {
        src_c: src_c as u32,
        z_c: z_c as u32,
        r_c: r_c as u32,
        z_valid,
        r_valid,
        my,
        std_y,
        b0,
        b1,
        b2,
        mr,
        std_r,
    }
}

fn standardize_control_vec(raw: &[f64]) -> Vec<f64> {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &v in raw {
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt < 10 {
        return vec![f64::NAN; raw.len()];
    }
    let mean = sum / cnt as f64;
    let mut var = 0.0f64;
    for &v in raw {
        if v.is_finite() {
            let d = v - mean;
            var += d * d;
        }
    }
    let std = (var / (cnt - 1) as f64).sqrt();
    if std <= 1e-12 {
        return vec![f64::NAN; raw.len()];
    }
    raw.iter()
        .map(|&v| if v.is_finite() { (v - mean) / std } else { f64::NAN })
        .collect()
}

/// ③ 并行汇总 96 组全市场四生基准树（严格保持 0..n_stocks 字母序累加，堆装箱返回避免大栈帧）
#[inline(never)]
fn build_mkt_bench(core_slab: &[PerStockCore]) -> Box<MktBenchData> {
    let agg96: Vec<([f64; MAX_STATES], [f64; MAX_STATES])> = (0..(3 * N_DIMS * N_CFGS * N_TREES))
        .into_par_iter()
        .map(|idx| {
            let t = idx % N_TREES;
            let q1 = idx / N_TREES;
            let cfg = q1 % N_CFGS;
            let q2 = q1 / N_CFGS;
            let d = q2 % N_DIMS;
            let ci = q2 / N_DIMS;
            let m = DIM_STATES[d];
            let mut tot = [0.0f64; MAX_STATES];
            let mut eq = [0.0f64; MAX_STATES];
            for sc in core_slab {
                let w = &sc.core_weights[ci][d][cfg][t];
                for s in 0..m {
                    tot[s] += w[s];
                }
                if sc.core_valid[ci][d][cfg][t] {
                    let pr = &sc.core_probs[ci][d][cfg][t];
                    for s in 0..m {
                        eq[s] += pr[s];
                    }
                }
            }
            (tot, eq)
        })
        .collect();

    let mut mkt = alloc_zeroed_box::<MktBenchData>();
    for (idx, (tot, eq)) in agg96.into_iter().enumerate() {
        let t = idx % N_TREES;
        let q1 = idx / N_TREES;
        let cfg = q1 % N_CFGS;
        let q2 = q1 / N_CFGS;
        let d = q2 % N_DIMS;
        let ci = q2 / N_DIMS;
        mkt.mkt_tot_w[ci][d][cfg][t] = tot;
        mkt.mkt_eq_w[ci][d][cfg][t] = eq;
    }

    let mut dummy_probs = [0.0f64; MAX_STATES];
    for ci in 0..3 {
        for d in 0..N_DIMS {
            let m = DIM_STATES[d];
            for cfg in 0..N_CFGS {
                for sm in 0..N_SMS {
                    let p = cfg * 2 + sm;
                    let eps = SMOOTH_EPS[sm];
                    for t in 0..N_TREES {
                        mkt.mkt_ok[ci][d][p][0][t] = build_huffman_tree(
                            &mkt.mkt_tot_w[ci][d][cfg][t],
                            m,
                            eps,
                            &mut mkt.mkt_codes[ci][d][p][0][t],
                            &mut dummy_probs,
                        );
                        mkt.mkt_ok[ci][d][p][1][t] = build_huffman_tree(
                            &mkt.mkt_eq_w[ci][d][cfg][t],
                            m,
                            eps,
                            &mut mkt.mkt_codes[ci][d][p][1][t],
                            &mut dummy_probs,
                        );
                    }
                }
            }
        }
    }
    mkt
}

/// ④ 并行计算全部股票的 L4_mktex 并直接写入 `flat_mat`
#[inline(never)]
fn compute_l4_into_flat(
    flat_mat: &mut [f32],
    core_slab: &[PerStockCore],
    mkt_ref: &MktBenchData,
    total_cols: usize,
    off_l4: usize,
) {
    flat_mat
        .par_chunks_mut(total_cols)
        .zip(core_slab.par_iter())
        .for_each(|(row, sc)| {
            for d in 0..N_DIMS {
                let m = DIM_STATES[d];
                for p in 0..N_PARAMS {
                    let cfg = p / 2;
                    for ci in 0..3 {
                        for v in 0..N_VIEWS {
                            let (ta, tb) = VIEW_PAIRS[v];
                            let sc_ok =
                                sc.core_valid[ci][d][cfg][ta] && sc.core_valid[ci][d][cfg][tb];
                            for mb in 0..2 {
                                let dst = off_l4
                                    + (((((d * N_PARAMS + p) * 3 + ci) * N_VIEWS + v) * 2 + mb)
                                        * 8);
                                if !sc_ok
                                    || !mkt_ref.mkt_ok[ci][d][p][mb][ta]
                                    || !mkt_ref.mkt_ok[ci][d][p][mb][tb]
                                {
                                    row[dst..dst + 8].fill(f32::NAN);
                                    continue;
                                }
                                let mut ex_buf = [0.0f32; 8];
                                compute_l4_excess_stats(
                                    &sc.core_codes[ci][d][p][ta],
                                    &sc.core_codes[ci][d][p][tb],
                                    &sc.core_probs[ci][d][cfg][tb],
                                    &mkt_ref.mkt_codes[ci][d][p][mb][ta],
                                    &mkt_ref.mkt_codes[ci][d][p][mb][tb],
                                    m,
                                    &mut ex_buf,
                                );
                                row[dst..dst + 8].copy_from_slice(&ex_buf);
                            }
                        }
                    }
                }
            }
        });
}

/// ⑤ 64 列瓦片求全部 9,840 组横截面参数（`for_each_init` 零常驻 TLS）+ 行并行连续写回 `__zscore`/`__resid`
#[inline(never)]
fn compute_cs_and_writeback(
    flat_mat: &mut [f32],
    n_stocks: usize,
    total_cols: usize,
    cs_pairs: &[(usize, usize, usize)],
    x1: &[f64],
    x2: &[f64],
) {
    const CS_TILE: usize = 64;
    let mut cs_params = vec![CsColParams::default(); cs_pairs.len()];
    let flat_ro: &[f32] = flat_mat;

    cs_params
        .par_chunks_mut(CS_TILE)
        .zip(cs_pairs.par_chunks(CS_TILE))
        .for_each_init(
            || (Vec::<f32>::new(), Vec::<f32>::new()),
            |(y_tile, r_tmp), (out_chunk, chunk)| {
                let k_len = chunk.len();
                let need = k_len * n_stocks;
                if y_tile.len() < need {
                    y_tile.resize(need, 0.0);
                }
                if r_tmp.len() < n_stocks {
                    r_tmp.resize(n_stocks, 0.0);
                }
                // 按行顺序每次突发读取 64 个相邻源列，极大降低 157 KB 步长 TLB/cache miss
                for i in 0..n_stocks {
                    let row = &flat_ro[i * total_cols..(i + 1) * total_cols];
                    for k in 0..k_len {
                        y_tile[k * n_stocks + i] = row[chunk[k].0];
                    }
                }
                for k in 0..k_len {
                    let (src_c, z_c, r_c) = chunk[k];
                    let y_slice = &y_tile[k * n_stocks..(k + 1) * n_stocks];
                    out_chunk[k] = compute_cs_col_params(
                        src_c,
                        z_c,
                        r_c,
                        y_slice,
                        x1,
                        x2,
                        &mut r_tmp[0..n_stocks],
                    );
                }
            },
        );

    // 行并行连续写回所有 __zscore 与 __resid（每核独享 157 KB 行驻留 L2，零假共享、零跨行步长写）
    flat_mat
        .par_chunks_mut(total_cols)
        .enumerate()
        .for_each(|(i, row)| {
            let a = x1[i];
            let b = x2[i];
            let ab_ok = a.is_finite() && b.is_finite();
            for p in &cs_params {
                let v = row[p.src_c as usize] as f64;
                if v.is_finite() {
                    row[p.z_c as usize] = if p.z_valid {
                        ((v - p.my) / p.std_y) as f32
                    } else {
                        f32::NAN
                    };
                    row[p.r_c as usize] = if p.r_valid && ab_ok {
                        let r = ((v - (p.b0 + p.b1 * a + p.b2 * b)) as f32) as f64;
                        if r.is_finite() {
                            ((r - p.mr) / p.std_r) as f32
                        } else {
                            f32::NAN
                        }
                    } else {
                        f32::NAN
                    };
                } else {
                    row[p.z_c as usize] = f32::NAN;
                    row[p.r_c as usize] = f32::NAN;
                }
            }
        });
}

// ============================================================================
// 对外标准接口：列名、全市场纯计算核心、PyO3 包装
// ============================================================================

/// 全部列名（39,240 列），顺序与沙箱 `sandbox_huff3_dual` 100% 一致。
pub fn huff3_dual_names() -> Vec<String> {
    factor_layout().names.clone()
}

/// 单日全市场核心计算：LPT 降序流式读全市场白名单股票逐笔 -> 单股 L1/L2/L3 就地写回 ->
/// 并行汇总 96 组全市场四生基准树（并发读日频 H5） -> L4 写回 -> 64 列瓦片求横截面参数与行并行连续写回。
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平的 `Vec<f32>`（长度恒等于 `codes.len() * N_FACTORS`）。
/// 使用当前 rayon 线程池并行（不自建线程池）。
#[inline(never)]
pub fn compute_huff3_dual_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let layout = factor_layout();
    let codes = list_codes(date)?;
    let present_codes = codes.len();
    let total_cols = layout.total_cols;
    let off_l1 = layout.off_l1_raw;
    let off_l2 = layout.off_l2_raw;
    let off_l3 = layout.off_l3_raw;
    let off_l4 = layout.off_l4_raw;

    // LPT 负载均衡：统一通过 fast_csv_reader::transaction_csv_file_size 查询大小降序调度；
    // 写回仍严格按升序代码索引保持 100% 确定性。
    let file_sizes: Vec<u64> = codes
        .par_iter()
        .map(|c| transaction_csv_file_size(c, date))
        .collect();
    let mut lpt_order: Vec<usize> = (0..present_codes).collect();
    lpt_order.sort_unstable_by(|&a, &b| file_sizes[b].cmp(&file_sizes[a]).then_with(|| a.cmp(&b)));

    // 预先一次性分配 flat_mat (calloc/mmap 零页) 与 core_slab，彻底消除热路径内万次并发 malloc 锁争用
    let mut flat_mat: Vec<f32> = alloc_zeroed_vec::<f32>(present_codes * total_cols);
    let mut core_slab: Vec<PerStockCore> = alloc_zeroed_vec::<PerStockCore>(present_codes);
    let mut meta_slab: Vec<Option<StockMeta>> = vec![None; present_codes];

    // ①+② rayon 并行流式读全市场白名单股票逐笔 + 直接就地写入 flat_mat 与 core_slab（for_each_init 随调用释放）
    let flat_ptr = SyncMutPtr(flat_mat.as_mut_ptr());
    let core_ptr = SyncMutPtr(core_slab.as_mut_ptr());
    let meta_ptr = SyncMutPtr(meta_slab.as_mut_ptr());
    lpt_order
        .par_iter()
        .for_each_init(TradeScratch::default, |ts, &idx| {
            let c = &codes[idx];
            let sz = file_sizes[idx];
            // lpt_order 是 0..present_codes 的置换，每个 idx 严格互斥，切片完全不相交
            let row_slice: &mut [f32] = unsafe {
                std::slice::from_raw_parts_mut(flat_ptr.as_ptr().add(idx * total_cols), total_cols)
            };
            let core_ref: &mut PerStockCore = unsafe { &mut *core_ptr.as_ptr().add(idx) };
            let res = compute_per_stock_stream(c, date, sz, layout, ts, row_slice, core_ref);
            unsafe {
                *meta_ptr.as_ptr().add(idx) = res;
            }
        });

    // 若存在少数无效股，就地紧凑压实有效行（只搬 59.8 KB 的 L1/L2/L3 原始段）
    let mut valid_codes = Vec::with_capacity(present_codes);
    let mut metas = Vec::with_capacity(present_codes);
    let mut dst_i = 0usize;
    for src_i in 0..present_codes {
        if let Some(mt) = meta_slab[src_i].take() {
            if dst_i != src_i {
                let s_base = src_i * total_cols;
                let d_base = dst_i * total_cols;
                flat_mat.copy_within(s_base + off_l1..s_base + off_l1 + L1_RAW_LEN, d_base + off_l1);
                flat_mat.copy_within(s_base + off_l2..s_base + off_l2 + L2_RAW_LEN, d_base + off_l2);
                flat_mat.copy_within(s_base + off_l3..s_base + off_l3 + L3_RAW_LEN, d_base + off_l3);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        core_slab.as_ptr().add(src_i),
                        core_slab.as_mut_ptr().add(dst_i),
                        1,
                    );
                }
            }
            valid_codes.push(codes[src_i].clone());
            metas.push(mt);
            dst_i += 1;
        }
    }
    let n_stocks = dst_i;
    if n_stocks == 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("日期 {date} 无有效交易股票"),
        ));
    }
    flat_mat.truncate(n_stocks * total_cols);
    core_slab.truncate(n_stocks);

    // ③ 并行汇总 96 组全市场四生基准树，同时并发读取日频控制变量 H5
    let (mkt, ctrls) = rayon::join(|| build_mkt_bench(&core_slab), || load_daily_controls(date));

    // ④ 并行直接计算 L4_mktex 写入 flat_mat
    compute_l4_into_flat(&mut flat_mat, &core_slab, &mkt, total_cols, off_l4);
    drop(core_slab);
    drop(mkt);

    // 准备横截面控制变量：优先使用日频流通市值/换手率，离线缺失时回退至当日连续竞价 ln(total_turnover) 与 ln(trade_count)
    let raw_mv: Vec<f64> = valid_codes
        .iter()
        .map(|c| ctrls.ln_mv.get(c).copied().unwrap_or(f64::NAN))
        .collect();
    let raw_tr: Vec<f64> = valid_codes
        .iter()
        .map(|c| ctrls.ln_turn.get(c).copied().unwrap_or(f64::NAN))
        .collect();
    let x1 = if raw_mv.iter().filter(|x| x.is_finite()).count() >= 30 {
        standardize_control_vec(&raw_mv)
    } else {
        let fb: Vec<f64> = metas.iter().map(|s| s.total_turnover.ln()).collect();
        standardize_control_vec(&fb)
    };
    let x2 = if raw_tr.iter().filter(|x| x.is_finite()).count() >= 30 {
        standardize_control_vec(&raw_tr)
    } else {
        let fb: Vec<f64> = metas.iter().map(|s| (s.trade_count as f64).ln()).collect();
        standardize_control_vec(&fb)
    };
    drop(ctrls);
    drop(metas);

    // ⑤ 64 列瓦片求全部 9,840 组横截面参数 + 行并行连续写回 __zscore 与 __resid
    compute_cs_and_writeback(
        &mut flat_mat,
        n_stocks,
        total_cols,
        &layout.cs_pairs,
        &x1,
        &x2,
    );

    Ok((valid_codes, flat_mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS`（39,240）列。
#[pyfunction]
pub fn py_huff3_dual(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| crate::genedp_common::run_in_50_threads(|| compute_huff3_dual_full(date)))
        .and_then(|r| r)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_huff3_dual_names() -> Vec<String> {
    huff3_dual_names()
}
