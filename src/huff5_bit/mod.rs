//! 霍夫曼系列五：二阶“0-1 电报带”密码学（规范比特流游程、冷门连击簇与失步自愈系列）。
//! 由极限压速版沙箱 `sandbox_huff5_bit` 无损迁入（33,312 列，与沙箱 100% 逐位一致；纯当日全市场横截面，不依赖历史日与撤单列）。
//!
//! 结构：
//!   - 11,104 列基础特征：
//!       1. 单电报带静态时段（S1_trd18 / S2_urg16 / S3_ob16 × 4 套码本 × 无未来因果时段 × 64 项 = 4,800）
//!       2. 多空镜像电报带静态时段（S4_buy_vs_sell × 4 套码本 × 25 时段 × 40 项 = 1,000）
//!       3. 单电报带 5m 时序特征（3 流 × 4 码本 × (342 + 24) = 4,392）
//!       4. 多空镜像电报带 5m 时序特征（4 码本 × (212 + 16) = 912）
//!   - 三层横截面展开：原始 11,104 + 横截面标准化 `__zscore` 11,104 + 长度/规模/波动率中性 OLS 残差 `__lenres` 11,104 = 33,312 列。

pub mod huff_core;
pub mod reader;

use crate::features_core::{extract_features_col_major_f32, features_output_len, FeaturesScratch};
use huff_core::{
    compute_camp_5m_8, compute_camp_slice_40, scan_bucket_into_sub_and_5m, HuffmanBook,
    TapeDiagTracker, TapeScratch, CAMP_18_IDX, N_CAMP_5M_METRICS, N_CAMP_SLICE_METRICS,
    N_CORE_5M_METRICS, N_SLICE_METRICS,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use reader::{read_market_fast, read_trade_fast, MarketRecord};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

const N_BUCKETS_5M: usize = 48;
const A_S1: usize = 18;
const A_S2: usize = 16;
const A_S3: usize = 16;
const A_S4: usize = 9;

const K_BASE: usize = 11_104;
const CS_TILE: usize = 32;
pub const N_FACTORS: usize = 33_312;
const _: () = assert!(K_BASE * 3 == N_FACTORS);
const _: () = assert!(K_BASE % CS_TILE == 0);

/// 线程局部（随单次 `compute_huff5_bit_full` 结束自动释放，零常驻 worker TLS 大内存）S4 临时拆分缓冲
struct S4Scratch {
    buy_syms: Vec<u8>,
    buy_time: Vec<f32>,
    buy_wy: Vec<f32>,
    buy_boff: [usize; N_BUCKETS_5M + 1],
    sell_syms: Vec<u8>,
    sell_time: Vec<f32>,
    sell_wy: Vec<f32>,
    sell_boff: [usize; N_BUCKETS_5M + 1],
}

impl S4Scratch {
    fn new() -> Self {
        Self {
            buy_syms: Vec::new(),
            buy_time: Vec::new(),
            buy_wy: Vec::new(),
            buy_boff: [0; N_BUCKETS_5M + 1],
            sell_syms: Vec::new(),
            sell_time: Vec::new(),
            sell_wy: Vec::new(),
            sell_boff: [0; N_BUCKETS_5M + 1],
        }
    }
}

/// 第二遍每线程工作区（堆驻留，在 `rayon::broadcast` 闭包内创建并跨股复用，退出自动释放）
struct StockComputeWork {
    ta: TapeScratch,
    tb: TapeScratch,
    s4: S4Scratch,
    feat_sc: FeaturesScratch,
    ts_out: Vec<f32>,
    col_major: Vec<f32>,
}

impl StockComputeWork {
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            ta: TapeScratch::default(),
            tb: TapeScratch::default(),
            s4: S4Scratch::new(),
            feat_sc: FeaturesScratch::new(),
            ts_out: Vec::with_capacity(360),
            col_major: Vec::with_capacity(N_BUCKETS_5M * N_CORE_5M_METRICS),
        })
    }
}

/// 严格按 `symbol_map.csv` 白名单列举当日 `transaction ∪ market_data` 有效证券（升序）。
/// 白名单缺失、损坏或为空时立即报错，绝不静默退化。
fn list_universe_codes(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let _ = crate::genedp_common::load_symbol_whitelist(&sym_map)
        .map_err(crate::genedp_common::invalid)?;
    let trd = crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction");
    let mkt = crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data");
    let mut merged = BTreeSet::new();
    match (trd, mkt) {
        (Ok((tc, _, _)), Ok((mc, _, _))) => {
            merged.extend(tc);
            merged.extend(mc);
        }
        (Ok((tc, _, _)), Err(_)) => {
            merged.extend(tc);
        }
        (Err(_), Ok((mc, _, _))) => {
            merged.extend(mc);
        }
        (Err(e_trd), Err(e_mkt)) => {
            return Err(crate::genedp_common::invalid(format!(
                "日期 {date} 缺少 Level2 原始目录: transaction=({e_trd}); market_data=({e_mkt})"
            )));
        }
    }
    if merged.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单有效证券数为 0"
        )));
    }
    Ok(merged.into_iter().collect())
}

// ============================================================================
// 因子名称全集构建（严格结构化：<logic>__<dim>__<view>__<param>__<period>__<stat>[__<cs>]）
// ============================================================================

const SLICE_64_META: [(&str, &str, &str); N_SLICE_METRICS] = [
    // 逻辑 A: L1_run0 (25)
    ("L1_run0", "r0", "zero_density"),
    ("L1_run0", "r0", "r0_mean"),
    ("L1_run0", "r0", "r0_std"),
    ("L1_run0", "r0", "r0_skew"),
    ("L1_run0", "r0", "r0_p95"),
    ("L1_run0", "r0", "r0_p99"),
    ("L1_run0", "r0", "r0_max_cal"),
    ("L1_run0", "r1_asym", "r1_mean"),
    ("L1_run0", "r1_asym", "r1_std"),
    ("L1_run0", "r1_asym", "r1_p95"),
    ("L1_run0", "r1_asym", "r01_mean_ratio"),
    ("L1_run0", "r1_asym", "r01_p95_ratio"),
    ("L1_run0", "r1_asym", "r01_max_diff"),
    ("L1_run0", "k4", "trig_rate"),
    ("L1_run0", "k4", "bit_share"),
    ("L1_run0", "k4", "wait_cv"),
    ("L1_run0", "k4", "burstiness"),
    ("L1_run0", "k6", "trig_rate"),
    ("L1_run0", "k6", "bit_share"),
    ("L1_run0", "k6", "wait_cv"),
    ("L1_run0", "k6", "burstiness"),
    ("L1_run0", "k8", "trig_rate"),
    ("L1_run0", "k8", "bit_share"),
    ("L1_run0", "k8", "wait_cv"),
    ("L1_run0", "k8", "burstiness"),
    // 逻辑 B: L2_rate (12)
    ("L2_rate", "time", "bits_per_sec"),
    ("L2_rate", "time", "span_bps"),
    ("L2_rate", "event", "bits_per_evt"),
    ("L2_rate", "event", "code_len_std"),
    ("L2_rate", "event", "short_code_share"),
    ("L2_rate", "event", "deep_code_share"),
    ("L2_rate", "capital", "bits_per_wanyuan"),
    ("L2_rate", "capital", "wanyuan_per_zbit"),
    ("L2_rate", "jump_flat", "jump_bpe_ratio"),
    ("L2_rate", "jump_flat", "jump_bit_share"),
    ("L2_rate", "jump_flat", "jump_zero_excess"),
    ("L2_rate", "jump_flat", "jump_rate_speedup"),
    // 逻辑 C: L3_sync (12)
    ("L3_sync", "drop1_c256", "sync_bits_mean"),
    ("L3_sync", "drop1_c256", "sync_bits_std"),
    ("L3_sync", "drop1_c256", "sync_bits_p90"),
    ("L3_sync", "drop1_c256", "sync_bits_p99"),
    ("L3_sync", "drop1_c256", "lockloss_r256"),
    ("L3_sync", "drop1_c256", "lockloss_r64"),
    ("L3_sync", "drop1_c256", "instant_heal_rate"),
    ("L3_sync", "mid_trd", "mid_sync_mean"),
    ("L3_sync", "mid_trd", "mid_sync_p95"),
    ("L3_sync", "mid_trd", "garbled_trds_mean"),
    ("L3_sync", "mid_trd", "garbled_trds_p95"),
    ("L3_sync", "mid_trd", "sync_per_codelen"),
    // 逻辑 D: L4_kmer (15)
    ("L4_kmer", "xword", "p0_to_0"),
    ("L4_kmer", "xword", "p1_to_1"),
    ("L4_kmer", "xword", "xword_stickiness"),
    ("L4_kmer", "xword", "xword_mi"),
    ("L4_kmer", "xword", "first_bit_zero_rate"),
    ("L4_kmer", "kmer3", "ent3_norm"),
    ("L4_kmer", "kmer3", "top1_share3"),
    ("L4_kmer", "kmer3", "all0_excess3"),
    ("L4_kmer", "kmer4", "ent4_norm"),
    ("L4_kmer", "kmer4", "top1_share4"),
    ("L4_kmer", "kmer4", "alt_motif_share4"),
    ("L4_kmer", "kmer6_lz", "ent6_norm"),
    ("L4_kmer", "kmer6_lz", "top3_share6"),
    ("L4_kmer", "kmer6_lz", "hhi6"),
    ("L4_kmer", "kmer6_lz", "blk_lz"),
];

const CORE_5M_12_META: [(&str, &str); N_CORE_5M_METRICS] = [
    ("L1_run0", "s5m_zero_dens"),
    ("L1_run0", "s5m_r0_mean"),
    ("L1_run0", "s5m_r0_max_cal"),
    ("L1_run0", "s5m_k4_share"),
    ("L2_rate", "s5m_bps"),
    ("L2_rate", "s5m_bpe"),
    ("L2_rate", "s5m_bpw"),
    ("L2_rate", "s5m_jmp_zexc"),
    ("L3_sync", "s5m_sync_mean"),
    ("L3_sync", "s5m_garble_trd"),
    ("L4_kmer", "s5m_xword_p00"),
    ("L4_kmer", "s5m_ent4"),
];

const CAMP_5M_8_PARAMS: [&str; N_CAMP_5M_METRICS] = [
    "c5m_diff_zero_dens",
    "c5m_diff_r0_max_cal",
    "c5m_diff_k4_share",
    "c5m_diff_bpw",
    "c5m_diff_sync_mean",
    "c5m_diff_xword_p00",
    "c5m_imb_tape_bits",
    "c5m_imb_zero_bits",
];

const DIMS_SINGLE: [&str; 3] = ["S1_trd18", "S2_urg16", "S3_ob16"];
const VIEWS: [&str; 4] = ["C_self", "C_morn30", "C_morn60", "C_mkt"];

const TS_UNIV_STATS_1: [&str; 18] = [
    "mean",
    "median",
    "std",
    "skew",
    "kurt",
    "p5",
    "p25",
    "p75",
    "p95",
    "iqr",
    "cv",
    "autocorr1",
    "autocorr1_abs",
    "trend",
    "curvature",
    "quad_coef",
    "period_diff",
    "period_ratio",
];
const TS_UNIV_STATS_2: [&str; 2] = ["mean_above_p90", "mean_below_p10"];
const TS_UNIV_STATS_3: [&str; 3] = ["lz_complexity", "entropy_1d", "max_range_product"];

/// 为 view 返回严格无未来因果的静态时段列表：(时段名, 起始5m桶, 结束5m桶, 名义秒数)
fn view_static_periods(view_idx: usize) -> &'static [(&'static str, usize, usize, f64)] {
    const P_ALL: [(&str, usize, usize, f64); 7] = [
        ("P0_full", 0, 48, 14400.0),
        ("P1_open40", 0, 8, 2400.0),
        ("P2_midmorn40", 8, 16, 2400.0),
        ("P3_prelunch40", 16, 24, 2400.0),
        ("P4_reopen40", 24, 32, 2400.0),
        ("P5_midpm40", 32, 40, 2400.0),
        ("P6_close40", 40, 48, 2400.0),
    ];
    const P_M30: [(&str, usize, usize, f64); 6] = [
        ("P0_post30", 6, 48, 12600.0),
        ("P2_midmorn40", 8, 16, 2400.0),
        ("P3_prelunch40", 16, 24, 2400.0),
        ("P4_reopen40", 24, 32, 2400.0),
        ("P5_midpm40", 32, 40, 2400.0),
        ("P6_close40", 40, 48, 2400.0),
    ];
    const P_M60: [(&str, usize, usize, f64); 5] = [
        ("P0_post60", 12, 48, 10800.0),
        ("P3_prelunch40", 16, 24, 2400.0),
        ("P4_reopen40", 24, 32, 2400.0),
        ("P5_midpm40", 32, 40, 2400.0),
        ("P6_close40", 40, 48, 2400.0),
    ];
    match view_idx {
        1 => &P_M30,
        2 => &P_M60,
        _ => &P_ALL,
    }
}

fn view_w5m_spec(view_idx: usize) -> (&'static str, usize, usize) {
    match view_idx {
        1 => ("W5m_post42", 6, 48),
        2 => ("W5m_post36", 12, 48),
        _ => ("W5m_48", 0, 48),
    }
}

fn build_base_factor_names() -> Vec<String> {
    let mut names = Vec::with_capacity(K_BASE);

    // 1. 单电报带静态时段因子 (3 dims * 25 view-periods * 64 = 4800)
    for dim in DIMS_SINGLE {
        for (vi, view) in VIEWS.iter().enumerate() {
            for &(pname, _, _, _) in view_static_periods(vi) {
                for &(logic, param, stat) in &SLICE_64_META {
                    names.push(format!("{logic}__{dim}__{view}__{param}__{pname}__{stat}"));
                }
            }
        }
    }

    // 2. 多空镜像电报带静态时段因子 (1 dim * 25 view-periods * 40 = 1000)
    for (vi, view) in VIEWS.iter().enumerate() {
        for &(pname, _, _, _) in view_static_periods(vi) {
            for k in 0..18 {
                let (_, _, stat) = SLICE_64_META[CAMP_18_IDX[k]];
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__diff__{pname}__{stat}"
                ));
            }
            for k in 0..18 {
                let (_, _, stat) = SLICE_64_META[CAMP_18_IDX[k]];
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__norm_imb__{pname}__{stat}"
                ));
            }
            for stat in [
                "tape_bit_imb",
                "zero_bit_imb",
                "pulse6_cnt_imb",
                "sync_garble_imb",
            ] {
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__overall__{pname}__{stat}"
                ));
            }
        }
    }

    // 3. 单电报带 5m 时序特征 (3 dims * 4 views * (342 + 24) = 4392)
    for dim in DIMS_SINGLE {
        for (vi, view) in VIEWS.iter().enumerate() {
            let (wperiod, _, _) = view_w5m_spec(vi);
            for sfx in TS_UNIV_STATS_1 {
                for &(logic, param) in &CORE_5M_12_META {
                    names.push(format!("{logic}__{dim}__{view}__{param}__{wperiod}__{sfx}"));
                }
            }
            for sfx in TS_UNIV_STATS_2 {
                for &(logic, param) in &CORE_5M_12_META {
                    names.push(format!("{logic}__{dim}__{view}__{param}__{wperiod}__{sfx}"));
                }
            }
            // 两两跨序列相关 (66 项，与 extract_features_col_major_f32 的 i < j 顺序严格一致)
            for i in 0..N_CORE_5M_METRICS {
                for j in (i + 1)..N_CORE_5M_METRICS {
                    let (li, pi) = CORE_5M_12_META[i];
                    let (lj, pj) = CORE_5M_12_META[j];
                    let logic = if li == "L3_sync" || lj == "L3_sync" {
                        "L3_sync"
                    } else if li == lj {
                        li
                    } else {
                        "L4_kmer"
                    };
                    let p_short_i = pi.strip_prefix("s5m_").unwrap_or(pi);
                    let p_short_j = pj.strip_prefix("s5m_").unwrap_or(pj);
                    names.push(format!(
                        "{logic}__{dim}__{view}__{p_short_i}_x_{p_short_j}__{wperiod}__corr"
                    ));
                }
            }
            for sfx in TS_UNIV_STATS_3 {
                for &(logic, param) in &CORE_5M_12_META {
                    names.push(format!("{logic}__{dim}__{view}__{param}__{wperiod}__{sfx}"));
                }
            }
            // 额外压法：行取最大 (w5m_max) 与 高冲击 Top-8 桶入选集合均值 (top8_shock_mean)
            for &(logic, param) in &CORE_5M_12_META {
                names.push(format!(
                    "{logic}__{dim}__{view}__{param}__{wperiod}__w5m_max"
                ));
            }
            for &(logic, param) in &CORE_5M_12_META {
                names.push(format!(
                    "{logic}__{dim}__{view}__{param}__{wperiod}__top8_shock_mean"
                ));
            }
        }
    }

    // 4. 多空镜像电报带 5m 时序特征 (4 views * (212 + 16) = 912)
    for (vi, view) in VIEWS.iter().enumerate() {
        let (wperiod, _, _) = view_w5m_spec(vi);
        for sfx in TS_UNIV_STATS_1 {
            for &param in &CAMP_5M_8_PARAMS {
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__{param}__{wperiod}__{sfx}"
                ));
            }
        }
        for sfx in TS_UNIV_STATS_2 {
            for &param in &CAMP_5M_8_PARAMS {
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__{param}__{wperiod}__{sfx}"
                ));
            }
        }
        for i in 0..N_CAMP_5M_METRICS {
            for j in (i + 1)..N_CAMP_5M_METRICS {
                let pi = CAMP_5M_8_PARAMS[i]
                    .strip_prefix("c5m_")
                    .unwrap_or(CAMP_5M_8_PARAMS[i]);
                let pj = CAMP_5M_8_PARAMS[j]
                    .strip_prefix("c5m_")
                    .unwrap_or(CAMP_5M_8_PARAMS[j]);
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__{pi}_x_{pj}__{wperiod}__corr"
                ));
            }
        }
        for sfx in TS_UNIV_STATS_3 {
            for &param in &CAMP_5M_8_PARAMS {
                names.push(format!(
                    "L5_camp__S4_buy_vs_sell__{view}__{param}__{wperiod}__{sfx}"
                ));
            }
        }
        for &param in &CAMP_5M_8_PARAMS {
            names.push(format!(
                "L5_camp__S4_buy_vs_sell__{view}__{param}__{wperiod}__w5m_max"
            ));
        }
        for &param in &CAMP_5M_8_PARAMS {
            names.push(format!(
                "L5_camp__S4_buy_vs_sell__{view}__{param}__{wperiod}__top8_shock_mean"
            ));
        }
    }

    assert_eq!(names.len(), K_BASE);
    names
}

fn ob_col_mask() -> &'static [bool] {
    static MASK: OnceLock<Vec<bool>> = OnceLock::new();
    MASK.get_or_init(|| {
        build_base_factor_names()
            .iter()
            .map(|name| name.contains("__S3_ob16__"))
            .collect()
    })
}

/// 全部 33,312 个因子列名（顺序与沙箱 `sandbox_huff5_bit` 100% 一致）：
/// 原始 11,104 列 → `__zscore` 11,104 列 → `__lenres` 11,104 列。
pub fn huff5_bit_names() -> Vec<String> {
    let base = build_base_factor_names();
    let mut all = Vec::with_capacity(N_FACTORS);
    for name in &base {
        all.push(name.clone());
    }
    for name in &base {
        all.push(format!("{name}__zscore"));
    }
    for name in &base {
        all.push(format!("{name}__lenres"));
    }
    assert_eq!(all.len(), N_FACTORS);
    let uniq: BTreeSet<&str> = all.iter().map(|s| s.as_str()).collect();
    assert_eq!(uniq.len(), all.len(), "因子列名存在重复！");
    all
}

// ============================================================================
// 第一遍读取与紧凑事件流离散化（单次打开 CSV，在线单调检测，瘦身 PreparedStock）
// ============================================================================

struct CompactStream {
    syms: Vec<u8>,
    time_sec: Vec<f32>,
    wanyuan: Vec<f32>,
    is_jump: Vec<u8>,
    bucket_off: [usize; N_BUCKETS_5M + 1],
    bucket_shock: [f32; N_BUCKETS_5M],
    hist_full: [u64; A_S1],
    hist_m30: [u64; A_S1],
    hist_m60: [u64; A_S1],
}

impl CompactStream {
    fn empty() -> Self {
        Self {
            syms: Vec::new(),
            time_sec: Vec::new(),
            wanyuan: Vec::new(),
            is_jump: Vec::new(),
            bucket_off: [0usize; N_BUCKETS_5M + 1],
            bucket_shock: [0.0f32; N_BUCKETS_5M],
            hist_full: [0u64; A_S1],
            hist_m30: [0u64; A_S1],
            hist_m60: [0u64; A_S1],
        }
    }
}

struct PreparedStock {
    n_trades: usize,
    total_turnover: f64,
    ret_vol_5m: f64,
    s1: CompactStream,
    s2_syms: Vec<u8>,
    s2_hist_full: [u64; A_S2],
    s2_hist_m30: [u64; A_S2],
    s2_hist_m60: [u64; A_S2],
    s3: CompactStream,
}

#[inline(always)]
fn bucket_from_raw_sec(raw_sec: u32) -> usize {
    if raw_sec < 12 * 3600 {
        (raw_sec.saturating_sub(34_200) / 300).min(23) as usize
    } else {
        (24 + raw_sec.saturating_sub(46_800) / 300).min(47) as usize
    }
}

#[inline(never)]
fn prepare_one_stock(code: &str, date: i64) -> PreparedStock {
    let mut prep = PreparedStock {
        n_trades: 0,
        total_turnover: 0.0,
        ret_vol_5m: f64::NAN,
        s1: CompactStream::empty(),
        s2_syms: Vec::new(),
        s2_hist_full: [0u64; A_S2],
        s2_hist_m30: [0u64; A_S2],
        s2_hist_m60: [0u64; A_S2],
        s3: CompactStream::empty(),
    };

    // 1. 逐笔成交离散化（单趟在线单调性检测，仅极罕见乱序时排序重扫；免 s1.is_jump 与 s4 常驻存储）
    if let Ok(mut trades) = read_trade_fast(code, date) {
        if !trades.is_empty() {
            let n = trades.len();
            prep.n_trades = n;
            prep.s1.syms.reserve_exact(n);
            prep.s1.time_sec.reserve_exact(n);
            prep.s1.wanyuan.reserve_exact(n);
            prep.s2_syms.reserve_exact(n);

            for attempt in 0..2 {
                if attempt == 1 {
                    trades.sort_by_key(|r| bucket_from_raw_sec(r.raw_sec));
                    prep.total_turnover = 0.0;
                    prep.s1.syms.clear();
                    prep.s1.time_sec.clear();
                    prep.s1.wanyuan.clear();
                    prep.s2_syms.clear();
                    prep.s1.hist_full.fill(0);
                    prep.s1.hist_m30.fill(0);
                    prep.s1.hist_m60.fill(0);
                    prep.s2_hist_full.fill(0);
                    prep.s2_hist_m30.fill(0);
                    prep.s2_hist_m60.fill(0);
                    prep.s1.bucket_shock.fill(0.0);
                }
                let mut bkt_cnt_all = [0usize; N_BUCKETS_5M];
                let mut bkt_first_px = [f64::NAN; N_BUCKETS_5M];
                let mut bkt_last_px = [f64::NAN; N_BUCKETS_5M];

                let t0_sec = (trades[0].time_us as f64) * 1e-6;
                let mut prev_px = trades[0].price;
                let mut prev_us = trades[0].time_us;
                let mut last_dir = 0u8;
                let mut prev_b = 0usize;
                let mut mono_ok = true;

                for i in 0..n {
                    let tr = &trades[i];
                    let b = bucket_from_raw_sec(tr.raw_sec);
                    if attempt == 0 && b < prev_b {
                        mono_ok = false;
                        break;
                    }
                    prev_b = b;
                    let dir: u8 = if tr.flag == 66 {
                        0 // 主买
                    } else if tr.flag == 83 {
                        1 // 主卖
                    } else if tr.price > prev_px + 1e-6 {
                        0
                    } else if tr.price < prev_px - 1e-6 {
                        1
                    } else {
                        last_dir
                    };
                    last_dir = dir;

                    let dp: usize = if i == 0 || (tr.price - prev_px).abs() <= 1e-6 {
                        1 // 平价
                    } else if tr.price > prev_px + 1e-6 {
                        2 // 跳涨
                    } else {
                        0 // 跳跌
                    };

                    let amt = tr.turnover.max(0.0);
                    prep.total_turnover += amt;
                    let size_tier: usize = if amt < 5_000.0 {
                        0
                    } else if amt < 30_000.0 {
                        1
                    } else {
                        2
                    };

                    let ord_gap = (tr.bid_order - tr.ask_order).unsigned_abs();
                    let urg_tier: usize = if ord_gap <= 2_000 {
                        0
                    } else if ord_gap <= 15_000 {
                        1
                    } else if ord_gap <= 80_000 {
                        2
                    } else {
                        3
                    };
                    let speed_tier: usize = if i > 0 && tr.time_us == prev_us {
                        0 // 同微秒连扫吃单
                    } else {
                        1 // 独立跨时刻到达
                    };

                    let sym9 = (dp * 3 + size_tier) as u8;
                    let sym_s1 = ((dir as usize) * 9 + (sym9 as usize)) as u8;
                    let sym_s2 = (((dir as usize) * 8) + urg_tier * 2 + speed_tier) as u8;

                    let rel_sec = (((tr.time_us as f64) * 1e-6) - t0_sec) as f32;
                    let wy = (amt * 1e-4) as f32;

                    prep.s1.syms.push(sym_s1);
                    prep.s1.time_sec.push(rel_sec);
                    prep.s1.wanyuan.push(wy);
                    prep.s2_syms.push(sym_s2);

                    prep.s1.hist_full[sym_s1 as usize] += 1;
                    prep.s2_hist_full[sym_s2 as usize] += 1;
                    if b < 6 {
                        prep.s1.hist_m30[sym_s1 as usize] += 1;
                        prep.s2_hist_m30[sym_s2 as usize] += 1;
                    }
                    if b < 12 {
                        prep.s1.hist_m60[sym_s1 as usize] += 1;
                        prep.s2_hist_m60[sym_s2 as usize] += 1;
                    }

                    bkt_cnt_all[b] += 1;
                    prep.s1.bucket_shock[b] += wy;
                    if tr.price > 0.0 {
                        if bkt_first_px[b].is_nan() {
                            bkt_first_px[b] = tr.price;
                        }
                        bkt_last_px[b] = tr.price;
                    }

                    prev_px = tr.price;
                    prev_us = tr.time_us;
                }

                if !mono_ok {
                    continue;
                }

                let mut acc_all = 0usize;
                for b in 0..N_BUCKETS_5M {
                    prep.s1.bucket_off[b] = acc_all;
                    acc_all += bkt_cnt_all[b];
                }
                prep.s1.bucket_off[N_BUCKETS_5M] = acc_all;

                let mut rets = Vec::with_capacity(N_BUCKETS_5M);
                let mut last_valid_close = f64::NAN;
                for b in 0..N_BUCKETS_5M {
                    let cpx = bkt_last_px[b];
                    let opx = bkt_first_px[b];
                    if cpx.is_finite() && cpx > 0.0 {
                        let base_px = if last_valid_close.is_finite() && last_valid_close > 0.0 {
                            last_valid_close
                        } else {
                            opx
                        };
                        if base_px.is_finite() && base_px > 0.0 {
                            rets.push((cpx / base_px).ln());
                        }
                        last_valid_close = cpx;
                    }
                }
                if rets.len() >= 4 {
                    let rn = rets.len() as f64;
                    let rm = rets.iter().sum::<f64>() / rn;
                    let rv = rets.iter().map(|&x| (x - rm) * (x - rm)).sum::<f64>() / (rn - 1.0);
                    prep.ret_vol_5m = rv.max(0.0).sqrt();
                }
                break;
            }
        }
    }

    // 2. 盘口快照流离散化（单趟在线单调性检测）
    if let Ok(mut snaps) = read_market_fast(code, date) {
        if !snaps.is_empty() {
            let n = snaps.len();
            prep.s3.syms.reserve_exact(n);
            prep.s3.time_sec.reserve_exact(n);
            prep.s3.wanyuan.reserve_exact(n);
            prep.s3.is_jump.reserve_exact(n);

            for attempt in 0..2 {
                if attempt == 1 {
                    snaps.sort_by_key(|s| bucket_from_raw_sec(s.raw_sec));
                    prep.s3.syms.clear();
                    prep.s3.time_sec.clear();
                    prep.s3.wanyuan.clear();
                    prep.s3.is_jump.clear();
                    prep.s3.hist_full.fill(0);
                    prep.s3.hist_m30.fill(0);
                    prep.s3.hist_m60.fill(0);
                    prep.s3.bucket_shock.fill(0.0);
                }
                let mut bkt_cnt = [0usize; N_BUCKETS_5M];
                let t0_sec = (snaps[0].time_us as f64) * 1e-6;
                let mut prev_b1p = snaps[0].bid_prcs[0];
                let mut prev_a1p = snaps[0].ask_prcs[0];
                let mut prev_b1v = snaps[0].bid_vols[0];
                let mut prev_a1v = snaps[0].ask_vols[0];
                let mut prev_mid = 0.5 * (prev_b1p + prev_a1p);
                let mut prev_turn = snaps[0].turnover;
                let mut prev_b = 0usize;
                let mut mono_ok = true;

                for i in 0..n {
                    let s: &MarketRecord = &snaps[i];
                    let b = bucket_from_raw_sec(s.raw_sec);
                    if attempt == 0 && b < prev_b {
                        mono_ok = false;
                        break;
                    }
                    prev_b = b;
                    let b1p = s.bid_prcs[0];
                    let a1p = s.ask_prcs[0];
                    let b1v = s.bid_vols[0];
                    let a1v = s.ask_vols[0];
                    let mid = 0.5 * (b1p + a1p);
                    let sp = (a1p - b1p).max(0.0);
                    let prev_sp = (prev_a1p - prev_b1p).max(0.0);

                    let bid_up = if b1p > prev_b1p + 1e-6 {
                        true
                    } else if b1p < prev_b1p - 1e-6 {
                        false
                    } else {
                        b1v >= prev_b1v
                    };
                    let ask_up = if a1p < prev_a1p - 1e-6 {
                        true
                    } else if a1p > prev_a1p + 1e-6 {
                        false
                    } else {
                        a1v > prev_a1v
                    };
                    let ob_chg: usize = match (bid_up, ask_up) {
                        (true, false) => 0,
                        (true, true) => 1,
                        (false, false) => 2,
                        (false, true) => 3,
                    };
                    let sp_state: usize = if i > 0 && sp < prev_sp - 1e-6 {
                        2
                    } else if i > 0 && sp > prev_sp + 1e-6 {
                        3
                    } else if sp <= 0.015 {
                        0
                    } else {
                        1
                    };
                    let sym_s3 = (ob_chg * 4 + sp_state) as u8;

                    let rel_sec = (((s.time_us as f64) * 1e-6) - t0_sec) as f32;
                    let d_wy = ((s.turnover - prev_turn).max(0.0) * 1e-4) as f32;
                    let mid_jmp = if i > 0 && (mid - prev_mid).abs() > 1e-6 {
                        1u8
                    } else {
                        0u8
                    };

                    prep.s3.syms.push(sym_s3);
                    prep.s3.time_sec.push(rel_sec);
                    prep.s3.wanyuan.push(d_wy);
                    prep.s3.is_jump.push(mid_jmp);
                    prep.s3.hist_full[sym_s3 as usize] += 1;
                    if b < 6 {
                        prep.s3.hist_m30[sym_s3 as usize] += 1;
                    }
                    if b < 12 {
                        prep.s3.hist_m60[sym_s3 as usize] += 1;
                    }
                    bkt_cnt[b] += 1;
                    prep.s3.bucket_shock[b] += d_wy + (mid_jmp as f32) * 0.1;

                    prev_b1p = b1p;
                    prev_a1p = a1p;
                    prev_b1v = b1v;
                    prev_a1v = a1v;
                    prev_mid = mid;
                    prev_turn = s.turnover;
                }
                if !mono_ok {
                    continue;
                }
                let mut acc = 0usize;
                for b in 0..N_BUCKETS_5M {
                    prep.s3.bucket_off[b] = acc;
                    acc += bkt_cnt[b];
                }
                prep.s3.bucket_off[N_BUCKETS_5M] = acc;
                break;
            }
        }
    }

    prep
}

// ============================================================================
// 第二遍：单股全套 11,104 个基础因子提取（48 桶单趟可组合累加器 + 扁平原位写入）
// ============================================================================

#[derive(Clone, Copy)]
struct StockCovMeta {
    n_trades: usize,
    turnover: f64,
    ret_vol_5m: f64,
    m_bits_s1_mkt: usize,
    m_bits_s3_self: usize,
}

impl StockCovMeta {
    const EMPTY: Self = Self {
        n_trades: 0,
        turnover: 0.0,
        ret_vol_5m: f64::NAN,
        m_bits_s1_mkt: 0,
        m_bits_s3_self: 0,
    };
}

struct MarketBooks {
    s1: Option<HuffmanBook>,
    s2: Option<HuffmanBook>,
    s3: Option<HuffmanBook>,
    s4_buy: Option<HuffmanBook>,
    s4_sell: Option<HuffmanBook>,
}

impl MarketBooks {
    #[inline(never)]
    fn build_boxed(
        mkt_h_s1: &[u64; A_S1],
        mkt_h_s2: &[u64; A_S2],
        mkt_h_s3: &[u64; A_S3],
        mkt_h_s4b: &[u64; A_S4],
        mkt_h_s4s: &[u64; A_S4],
    ) -> Box<Self> {
        Box::new(Self {
            s1: HuffmanBook::build(mkt_h_s1, A_S1, 100),
            s2: HuffmanBook::build(mkt_h_s2, A_S2, 100),
            s3: HuffmanBook::build(mkt_h_s3, A_S3, 100),
            s4_buy: HuffmanBook::build(mkt_h_s4b, A_S4, 100),
            s4_sell: HuffmanBook::build(mkt_h_s4s, A_S4, 100),
        })
    }
}

/// 选取区间 `[b_start..b_end)` 内冲击最大的前 `top_k` 个有效 5m 桶求均值，同时求区间行最大值
fn extra_w5m_aggregations(
    col_major: &[f32],
    n_rows: usize,
    n_cols: usize,
    shock_slice: &[f32],
    out_max: &mut [f32],
    out_top8: &mut [f32],
) {
    let mut order: [usize; N_BUCKETS_5M] = [0; N_BUCKETS_5M];
    for r in 0..n_rows {
        order[r] = r;
    }
    order[0..n_rows].sort_by(|&a, &b| {
        shock_slice[b]
            .partial_cmp(&shock_slice[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let k_take = n_rows.min(8);

    for c in 0..n_cols {
        let col = &col_major[c * n_rows..(c + 1) * n_rows];
        let mut mx = f32::NEG_INFINITY;
        let mut cnt_any = 0usize;
        for r in 0..n_rows {
            let v = col[r];
            if v.is_finite() {
                if v > mx {
                    mx = v;
                }
                cnt_any += 1;
            }
        }
        out_max[c] = if cnt_any > 0 { mx } else { f32::NAN };

        let mut s_top = 0.0f64;
        let mut n_top = 0usize;
        for idx in 0..k_take {
            let r = order[idx];
            if shock_slice[r] > 0.0 {
                let v = col[r];
                if v.is_finite() {
                    s_top += v as f64;
                    n_top += 1;
                }
            }
        }
        out_top8[c] = if n_top > 0 {
            (s_top / (n_top as f64)) as f32
        } else {
            f32::NAN
        };
    }
}

/// A. 3 套单电报带流 (S1_trd18, S2_urg16, S3_ob16) × 4 套词典（独立栈帧，仅驻留 1 个 `Option<HuffmanBook>`）
#[inline(never)]
fn compute_single_streams(
    prep: &PreparedStock,
    mkt: &MarketBooks,
    work: &mut StockComputeWork,
    off_ts_single: usize,
    per_single_ts: usize,
    out: &mut [f32],
    meta: &mut StockCovMeta,
) {
    let ta = &mut work.ta;
    let ts_out = &mut work.ts_out;
    let col_major = &mut work.col_major;
    let feat_sc = &mut work.feat_sc;

    let mut static_cursor = 0usize;
    for dim_idx in 0..3 {
        let (syms, time_sec, wanyuan, jump_src, bucket_off, bucket_shock) = match dim_idx {
            0 => (
                &prep.s1.syms[..],
                &prep.s1.time_sec[..],
                &prep.s1.wanyuan[..],
                &prep.s1.syms[..],
                &prep.s1.bucket_off,
                &prep.s1.bucket_shock,
            ),
            1 => (
                &prep.s2_syms[..],
                &prep.s1.time_sec[..],
                &prep.s1.wanyuan[..],
                &prep.s1.syms[..],
                &prep.s1.bucket_off,
                &prep.s1.bucket_shock,
            ),
            _ => (
                &prep.s3.syms[..],
                &prep.s3.time_sec[..],
                &prep.s3.wanyuan[..],
                &prep.s3.is_jump[..],
                &prep.s3.bucket_off,
                &prep.s3.bucket_shock,
            ),
        };
        let is_s1_jump = dim_idx != 2;

        for vi in 0..4 {
            let periods = view_static_periods(vi);
            let n_static_cols = periods.len() * N_SLICE_METRICS;
            let ts_slot_start = off_ts_single + (dim_idx * 4 + vi) * per_single_ts;

            let local_book: Option<HuffmanBook> = match (dim_idx, vi) {
                (0, 0) => HuffmanBook::build(&prep.s1.hist_full, A_S1, 16),
                (0, 1) => HuffmanBook::build(&prep.s1.hist_m30, A_S1, 10),
                (0, 2) => HuffmanBook::build(&prep.s1.hist_m60, A_S1, 10),
                (0, 3) => None,
                (1, 0) => HuffmanBook::build(&prep.s2_hist_full, A_S2, 16),
                (1, 1) => HuffmanBook::build(&prep.s2_hist_m30, A_S2, 10),
                (1, 2) => HuffmanBook::build(&prep.s2_hist_m60, A_S2, 10),
                (1, 3) => None,
                (_, 0) => HuffmanBook::build(&prep.s3.hist_full, A_S3, 16),
                (_, 1) => HuffmanBook::build(&prep.s3.hist_m30, A_S3, 10),
                (_, 2) => HuffmanBook::build(&prep.s3.hist_m60, A_S3, 10),
                (_, _) => None,
            };
            let book_ref: Option<&HuffmanBook> = if vi == 3 {
                match dim_idx {
                    0 => mkt.s1.as_ref(),
                    1 => mkt.s2.as_ref(),
                    _ => mkt.s3.as_ref(),
                }
            } else {
                local_book.as_ref()
            };

            if syms.len() >= 16 {
                if let Some(book) = book_ref {
                    let (_, wb0, wb1) = view_w5m_spec(vi);
                    let start_t = bucket_off[wb0];

                    // 只编译 [start_t..]（C_morn30 省 12.5%，C_morn60 省 25%，C_self/C_mkt 为全天）
                    ta.compile_and_solve_sync(&syms[start_t..], book);

                    if dim_idx == 0 && vi == 3 {
                        meta.m_bits_s1_mkt = ta.m_bits;
                    } else if dim_idx == 2 && vi == 0 {
                        meta.m_bits_s3_self = ta.m_bits;
                    }

                    // 单趟扫完 48 桶，同时产出 5m 序列 + 各 40m 时段 + P0 全时段
                    let n_rows = wb1 - wb0;
                    col_major.clear();
                    col_major.resize(n_rows * N_CORE_5M_METRICS, f32::NAN);

                    let mut dummy_trk = TapeDiagTracker::default();
                    let mut buf64 = [f32::NAN; N_SLICE_METRICS];
                    let mut row12 = [f32::NAN; N_CORE_5M_METRICS];

                    ta.acc_p0.reset();

                    // 若 view 有前缀桶（如 C_morn30 的 [6,8) 或 C_morn60 的 [12,16)），先扫入 acc_p0
                    let first_sub_b0 = periods[1].1;
                    if wb0 < first_sub_b0 {
                        ta.acc_sub.reset();
                        for b in wb0..first_sub_b0 {
                            let t0 = bucket_off[b];
                            let t1 = bucket_off[b + 1];
                            if is_s1_jump {
                                scan_bucket_into_sub_and_5m::<false, true>(
                                    &ta.bits_u64,
                                    ta.m_bits,
                                    &ta.word_start,
                                    &ta.next_sync_tid,
                                    start_t,
                                    syms,
                                    book,
                                    time_sec,
                                    wanyuan,
                                    jump_src,
                                    t0,
                                    t1,
                                    &mut ta.acc_sub,
                                    &mut dummy_trk,
                                    &mut row12,
                                );
                            } else {
                                scan_bucket_into_sub_and_5m::<false, false>(
                                    &ta.bits_u64,
                                    ta.m_bits,
                                    &ta.word_start,
                                    &ta.next_sync_tid,
                                    start_t,
                                    syms,
                                    book,
                                    time_sec,
                                    wanyuan,
                                    jump_src,
                                    t0,
                                    t1,
                                    &mut ta.acc_sub,
                                    &mut dummy_trk,
                                    &mut row12,
                                );
                            }
                            let r = b - wb0;
                            for c in 0..N_CORE_5M_METRICS {
                                col_major[c * n_rows + r] = row12[c];
                            }
                        }
                        if is_s1_jump {
                            ta.acc_p0.merge_right::<true>(
                                &ta.acc_sub,
                                &ta.bits_u64,
                                syms,
                                book,
                                time_sec,
                                jump_src,
                            );
                        } else {
                            ta.acc_p0.merge_right::<false>(
                                &ta.acc_sub,
                                &ta.bits_u64,
                                syms,
                                book,
                                time_sec,
                                jump_src,
                            );
                        }
                    }

                    // 逐个 40m 子时段扫描（每个桶仅扫一遍！）
                    for (pi_sub, &(_, b0, b1, nom_sec)) in periods[1..].iter().enumerate() {
                        let pi = pi_sub + 1;
                        ta.acc_sub.reset();
                        for b in b0..b1 {
                            let t0 = bucket_off[b];
                            let t1 = bucket_off[b + 1];
                            if is_s1_jump {
                                scan_bucket_into_sub_and_5m::<false, true>(
                                    &ta.bits_u64,
                                    ta.m_bits,
                                    &ta.word_start,
                                    &ta.next_sync_tid,
                                    start_t,
                                    syms,
                                    book,
                                    time_sec,
                                    wanyuan,
                                    jump_src,
                                    t0,
                                    t1,
                                    &mut ta.acc_sub,
                                    &mut dummy_trk,
                                    &mut row12,
                                );
                            } else {
                                scan_bucket_into_sub_and_5m::<false, false>(
                                    &ta.bits_u64,
                                    ta.m_bits,
                                    &ta.word_start,
                                    &ta.next_sync_tid,
                                    start_t,
                                    syms,
                                    book,
                                    time_sec,
                                    wanyuan,
                                    jump_src,
                                    t0,
                                    t1,
                                    &mut ta.acc_sub,
                                    &mut dummy_trk,
                                    &mut row12,
                                );
                            }
                            let r = b - wb0;
                            for c in 0..N_CORE_5M_METRICS {
                                col_major[c * n_rows + r] = row12[c];
                            }
                        }
                        ta.acc_sub
                            .finalize_64(&ta.bits_u64, time_sec, nom_sec, &mut buf64);
                        let dst = static_cursor + pi * N_SLICE_METRICS;
                        out[dst..dst + N_SLICE_METRICS].copy_from_slice(&buf64);

                        if is_s1_jump {
                            ta.acc_p0.merge_right::<true>(
                                &ta.acc_sub,
                                &ta.bits_u64,
                                syms,
                                book,
                                time_sec,
                                jump_src,
                            );
                        } else {
                            ta.acc_p0.merge_right::<false>(
                                &ta.acc_sub,
                                &ta.bits_u64,
                                syms,
                                book,
                                time_sec,
                                jump_src,
                            );
                        }
                    }

                    // P0 全时段汇总输出（零重扫！）
                    ta.acc_p0
                        .finalize_64(&ta.bits_u64, time_sec, periods[0].3, &mut buf64);
                    out[static_cursor..static_cursor + N_SLICE_METRICS].copy_from_slice(&buf64);

                    extract_features_col_major_f32(
                        col_major,
                        n_rows,
                        N_CORE_5M_METRICS,
                        true,
                        true,
                        feat_sc,
                        ts_out,
                    );
                    let core_len = ts_out.len();
                    out[ts_slot_start..ts_slot_start + core_len].copy_from_slice(ts_out);
                    let (s_max, s_top) = out[ts_slot_start + core_len
                        ..ts_slot_start + core_len + 2 * N_CORE_5M_METRICS]
                        .split_at_mut(N_CORE_5M_METRICS);
                    extra_w5m_aggregations(
                        col_major,
                        n_rows,
                        N_CORE_5M_METRICS,
                        &bucket_shock[wb0..wb1],
                        s_max,
                        s_top,
                    );
                }
            }
            static_cursor += n_static_cols;
        }
    }
}

/// B. 多空镜像电报带密码差 (L5_camp on S4_buy_vs_sell × 4 views)（独立栈帧，与 A 段不叠加）
#[inline(never)]
fn compute_camp_streams(
    prep: &PreparedStock,
    mkt: &MarketBooks,
    work: &mut StockComputeWork,
    off_static_camp: usize,
    off_ts_camp: usize,
    per_camp_ts: usize,
    out: &mut [f32],
) {
    let ta = &mut work.ta;
    let tb = &mut work.tb;
    let s4 = &mut work.s4;
    let ts_out = &mut work.ts_out;
    let col_major = &mut work.col_major;
    let feat_sc = &mut work.feat_sc;

    let n_s1 = prep.s1.syms.len();
    s4.buy_syms.clear();
    s4.buy_time.clear();
    s4.buy_wy.clear();
    s4.sell_syms.clear();
    s4.sell_time.clear();
    s4.sell_wy.clear();
    if n_s1 >= 16 {
        let half = n_s1 / 2 + 64;
        s4.buy_syms.reserve(half);
        s4.buy_time.reserve(half);
        s4.buy_wy.reserve(half);
        s4.sell_syms.reserve(half);
        s4.sell_time.reserve(half);
        s4.sell_wy.reserve(half);
        let mut bc = 0usize;
        let mut sc = 0usize;
        for b in 0..N_BUCKETS_5M {
            s4.buy_boff[b] = bc;
            s4.sell_boff[b] = sc;
            let t0 = prep.s1.bucket_off[b];
            let t1 = prep.s1.bucket_off[b + 1];
            for t in t0..t1 {
                let sym = prep.s1.syms[t];
                if sym < 9 {
                    s4.buy_syms.push(sym);
                    s4.buy_time.push(prep.s1.time_sec[t]);
                    s4.buy_wy.push(prep.s1.wanyuan[t]);
                    bc += 1;
                } else {
                    s4.sell_syms.push(sym - 9);
                    s4.sell_time.push(prep.s1.time_sec[t]);
                    s4.sell_wy.push(prep.s1.wanyuan[t]);
                    sc += 1;
                }
            }
        }
        s4.buy_boff[N_BUCKETS_5M] = bc;
        s4.sell_boff[N_BUCKETS_5M] = sc;
    }

    let mut camp_static_cursor = off_static_camp;
    for vi in 0..4 {
        let periods = view_static_periods(vi);
        let n_static_cols = periods.len() * N_CAMP_SLICE_METRICS;
        let ts_slot_start = off_ts_camp + vi * per_camp_ts;

        let (b_local, s_local) = match vi {
            0 => (
                HuffmanBook::build(&prep.s1.hist_full[0..A_S4], A_S4, 12),
                HuffmanBook::build(&prep.s1.hist_full[A_S4..A_S1], A_S4, 12),
            ),
            1 => (
                HuffmanBook::build(&prep.s1.hist_m30[0..A_S4], A_S4, 8),
                HuffmanBook::build(&prep.s1.hist_m30[A_S4..A_S1], A_S4, 8),
            ),
            2 => (
                HuffmanBook::build(&prep.s1.hist_m60[0..A_S4], A_S4, 8),
                HuffmanBook::build(&prep.s1.hist_m60[A_S4..A_S1], A_S4, 8),
            ),
            _ => (None, None),
        };
        let (b_book_ref, s_book_ref) = if vi == 3 {
            (mkt.s4_buy.as_ref(), mkt.s4_sell.as_ref())
        } else {
            (b_local.as_ref(), s_local.as_ref())
        };

        if s4.buy_syms.len() >= 12 && s4.sell_syms.len() >= 12 {
            if let (Some(b_book), Some(s_book)) = (b_book_ref, s_book_ref) {
                let (_, wb0, wb1) = view_w5m_spec(vi);
                let b_start_t = s4.buy_boff[wb0];
                let s_start_t = s4.sell_boff[wb0];

                ta.compile_and_solve_sync(&s4.buy_syms[b_start_t..], b_book);
                tb.compile_and_solve_sync(&s4.sell_syms[s_start_t..], s_book);

                let n_rows = wb1 - wb0;
                col_major.clear();
                col_major.resize(n_rows * N_CAMP_5M_METRICS, f32::NAN);

                let mut buy64 = [f32::NAN; N_SLICE_METRICS];
                let mut sell64 = [f32::NAN; N_SLICE_METRICS];
                let mut camp40 = [f32::NAN; N_CAMP_SLICE_METRICS];
                let mut b12 = [f32::NAN; N_CORE_5M_METRICS];
                let mut s12 = [f32::NAN; N_CORE_5M_METRICS];
                let mut c8 = [f32::NAN; N_CAMP_5M_METRICS];
                let mut dummy_trk = TapeDiagTracker::default();

                ta.acc_p0.reset();
                tb.acc_p0.reset();

                let first_sub_b0 = periods[1].1;
                if wb0 < first_sub_b0 {
                    ta.acc_sub.reset();
                    tb.acc_sub.reset();
                    for b in wb0..first_sub_b0 {
                        let (mb, zb) = scan_bucket_into_sub_and_5m::<false, true>(
                            &ta.bits_u64,
                            ta.m_bits,
                            &ta.word_start,
                            &ta.next_sync_tid,
                            b_start_t,
                            &s4.buy_syms,
                            b_book,
                            &s4.buy_time,
                            &s4.buy_wy,
                            &s4.buy_syms,
                            s4.buy_boff[b],
                            s4.buy_boff[b + 1],
                            &mut ta.acc_sub,
                            &mut dummy_trk,
                            &mut b12,
                        );
                        let (ms, zs) = scan_bucket_into_sub_and_5m::<false, true>(
                            &tb.bits_u64,
                            tb.m_bits,
                            &tb.word_start,
                            &tb.next_sync_tid,
                            s_start_t,
                            &s4.sell_syms,
                            s_book,
                            &s4.sell_time,
                            &s4.sell_wy,
                            &s4.sell_syms,
                            s4.sell_boff[b],
                            s4.sell_boff[b + 1],
                            &mut tb.acc_sub,
                            &mut dummy_trk,
                            &mut s12,
                        );
                        compute_camp_5m_8(&b12, &s12, mb, zb, ms, zs, &mut c8);
                        let r = b - wb0;
                        for c in 0..N_CAMP_5M_METRICS {
                            col_major[c * n_rows + r] = c8[c];
                        }
                    }
                    ta.acc_p0.merge_right::<true>(
                        &ta.acc_sub,
                        &ta.bits_u64,
                        &s4.buy_syms,
                        b_book,
                        &s4.buy_time,
                        &s4.buy_syms,
                    );
                    tb.acc_p0.merge_right::<true>(
                        &tb.acc_sub,
                        &tb.bits_u64,
                        &s4.sell_syms,
                        s_book,
                        &s4.sell_time,
                        &s4.sell_syms,
                    );
                }

                for (pi_sub, &(_, b0, b1, nom_sec)) in periods[1..].iter().enumerate() {
                    let pi = pi_sub + 1;
                    ta.acc_sub.reset();
                    tb.acc_sub.reset();
                    for b in b0..b1 {
                        let (mb, zb) = scan_bucket_into_sub_and_5m::<false, true>(
                            &ta.bits_u64,
                            ta.m_bits,
                            &ta.word_start,
                            &ta.next_sync_tid,
                            b_start_t,
                            &s4.buy_syms,
                            b_book,
                            &s4.buy_time,
                            &s4.buy_wy,
                            &s4.buy_syms,
                            s4.buy_boff[b],
                            s4.buy_boff[b + 1],
                            &mut ta.acc_sub,
                            &mut dummy_trk,
                            &mut b12,
                        );
                        let (ms, zs) = scan_bucket_into_sub_and_5m::<false, true>(
                            &tb.bits_u64,
                            tb.m_bits,
                            &tb.word_start,
                            &tb.next_sync_tid,
                            s_start_t,
                            &s4.sell_syms,
                            s_book,
                            &s4.sell_time,
                            &s4.sell_wy,
                            &s4.sell_syms,
                            s4.sell_boff[b],
                            s4.sell_boff[b + 1],
                            &mut tb.acc_sub,
                            &mut dummy_trk,
                            &mut s12,
                        );
                        compute_camp_5m_8(&b12, &s12, mb, zb, ms, zs, &mut c8);
                        let r = b - wb0;
                        for c in 0..N_CAMP_5M_METRICS {
                            col_major[c * n_rows + r] = c8[c];
                        }
                    }
                    let (mb, zb, p6b, gb) =
                        ta.acc_sub
                            .finalize_64(&ta.bits_u64, &s4.buy_time, nom_sec, &mut buy64);
                    let (ms, zs, p6s, gs) =
                        tb.acc_sub
                            .finalize_64(&tb.bits_u64, &s4.sell_time, nom_sec, &mut sell64);
                    compute_camp_slice_40(
                        &buy64, &sell64, mb, zb, p6b, gb, ms, zs, p6s, gs, &mut camp40,
                    );
                    let dst = camp_static_cursor + pi * N_CAMP_SLICE_METRICS;
                    out[dst..dst + N_CAMP_SLICE_METRICS].copy_from_slice(&camp40);

                    ta.acc_p0.merge_right::<true>(
                        &ta.acc_sub,
                        &ta.bits_u64,
                        &s4.buy_syms,
                        b_book,
                        &s4.buy_time,
                        &s4.buy_syms,
                    );
                    tb.acc_p0.merge_right::<true>(
                        &tb.acc_sub,
                        &tb.bits_u64,
                        &s4.sell_syms,
                        s_book,
                        &s4.sell_time,
                        &s4.sell_syms,
                    );
                }

                // P0 多空阵营差（零重扫、零 quick_tape_totals！）
                let (mb, zb, p6b, gb) =
                    ta.acc_p0
                        .finalize_64(&ta.bits_u64, &s4.buy_time, periods[0].3, &mut buy64);
                let (ms, zs, p6s, gs) =
                    tb.acc_p0
                        .finalize_64(&tb.bits_u64, &s4.sell_time, periods[0].3, &mut sell64);
                compute_camp_slice_40(
                    &buy64, &sell64, mb, zb, p6b, gb, ms, zs, p6s, gs, &mut camp40,
                );
                out[camp_static_cursor..camp_static_cursor + N_CAMP_SLICE_METRICS]
                    .copy_from_slice(&camp40);

                extract_features_col_major_f32(
                    col_major,
                    n_rows,
                    N_CAMP_5M_METRICS,
                    true,
                    true,
                    feat_sc,
                    ts_out,
                );
                let core_len = ts_out.len();
                out[ts_slot_start..ts_slot_start + core_len].copy_from_slice(ts_out);
                let (s_max, s_top) = out[ts_slot_start + core_len
                    ..ts_slot_start + core_len + 2 * N_CAMP_5M_METRICS]
                    .split_at_mut(N_CAMP_5M_METRICS);
                extra_w5m_aggregations(
                    col_major,
                    n_rows,
                    N_CAMP_5M_METRICS,
                    &prep.s1.bucket_shock[wb0..wb1],
                    s_max,
                    s_top,
                );
            }
        }
        camp_static_cursor += n_static_cols;
    }
}

fn compute_stock_base_factors(
    prep: &PreparedStock,
    mkt: &MarketBooks,
    work: &mut StockComputeWork,
    out: &mut [f32],
) -> StockCovMeta {
    out[0..K_BASE].fill(f32::NAN);
    let mut meta = StockCovMeta {
        n_trades: prep.n_trades,
        turnover: prep.total_turnover,
        ret_vol_5m: prep.ret_vol_5m,
        m_bits_s1_mkt: 0,
        m_bits_s3_self: 0,
    };

    // 预计算偏移起点，使静态时段与 5m 时序严格对齐 build_base_factor_names
    let off_static_camp = 4800usize;
    let per_single_ts = features_output_len(N_CORE_5M_METRICS, true, true) + 2 * N_CORE_5M_METRICS; // 342 + 24 = 366
    let off_ts_single = off_static_camp + 1000; // 5800
    let per_camp_ts = features_output_len(N_CAMP_5M_METRICS, true, true) + 2 * N_CAMP_5M_METRICS; // 212 + 16 = 228
    let off_ts_camp = off_ts_single + 12 * per_single_ts; // 5800 + 4392 = 10192
    debug_assert_eq!(off_ts_camp + 4 * per_camp_ts, K_BASE);

    compute_single_streams(prep, mkt, work, off_ts_single, per_single_ts, out, &mut meta);
    compute_camp_streams(prep, mkt, work, off_static_camp, off_ts_camp, per_camp_ts, out);
    meta
}

// ============================================================================
// 横截面标准化 (__zscore) 与 长度/规模/波动率中性 OLS 残差 (__lenres)
// ============================================================================

fn solve_linear_5x5(mut a: [[f64; 6]; 5]) -> Option<[f64; 5]> {
    for k in 0..5 {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for i in (k + 1)..5 {
            let v = a[i][k].abs();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if max_v < 1e-12 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
        }
        let diag = a[k][k];
        for j in k..6 {
            a[k][j] /= diag;
        }
        for i in 0..5 {
            if i != k {
                let factor = a[i][k];
                if factor.abs() > 0.0 {
                    for j in k..6 {
                        a[i][j] -= factor * a[k][j];
                    }
                }
            }
        }
    }
    Some([a[0][5], a[1][5], a[2][5], a[3][5], a[4][5]])
}

fn compute_zscore_and_lenres_for_col(
    raw_col: &[f32],
    covs: &[[f64; 5]], // [1.0, ln_M, ln_N_trd, ln_turnover, ret_vol_5m]
    cov_ok: &[u8],
    out_z: &mut [f32],
    out_res: &mut [f32],
) {
    let n = raw_col.len();
    out_z.fill(f32::NAN);
    out_res.fill(f32::NAN);

    // 1. Z-score（轻量化两遍扫描，退化列早退出不白算 OLS）
    let mut cnt = 0usize;
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = unsafe { *raw_col.get_unchecked(i) } as f64;
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt < 20 {
        return;
    }
    let mean = sum / (cnt as f64);
    let mut z_s2 = 0.0f64;
    for i in 0..n {
        let v = unsafe { *raw_col.get_unchecked(i) } as f64;
        if v.is_finite() {
            let d = v - mean;
            z_s2 += d * d;
        }
    }
    let std = (z_s2 / ((cnt - 1) as f64)).sqrt();
    if std <= 1e-12 {
        return;
    }
    for i in 0..n {
        let v = unsafe { *raw_col.get_unchecked(i) } as f64;
        if v.is_finite() {
            unsafe {
                *out_z.get_unchecked_mut(i) = ((v - mean) / std) as f32;
            }
        }
    }

    // 2. 长度/规模/波动率中性 OLS 残差 + 残差标准化（预计算 cov_ok 免 4x is_finite）
    let mut xtx = [[0.0f64; 6]; 5];
    let mut n_reg = 0usize;
    for i in 0..n {
        let y = unsafe { *raw_col.get_unchecked(i) } as f64;
        if y.is_finite() && unsafe { *cov_ok.get_unchecked(i) } != 0 {
            let x = unsafe { covs.get_unchecked(i) };
            n_reg += 1;
            for r in 0..5 {
                let xr = x[r];
                for c in r..5 {
                    xtx[r][c] += xr * x[c];
                }
                xtx[r][5] += xr * y;
            }
        }
    }
    if n_reg < 30 {
        return;
    }
    for r in 0..5 {
        for c in 0..r {
            xtx[r][c] = xtx[c][r];
        }
        if r > 0 {
            xtx[r][r] += 1e-8; // 极小岭项防极端共线奇异
        }
    }
    if let Some(beta) = solve_linear_5x5(xtx) {
        let (b0, b1, b2, b3, b4) = (beta[0], beta[1], beta[2], beta[3], beta[4]);
        let mut r_sum = 0.0f64;
        let mut r_cnt = 0usize;
        for i in 0..n {
            let y = unsafe { *raw_col.get_unchecked(i) } as f64;
            if y.is_finite() && unsafe { *cov_ok.get_unchecked(i) } != 0 {
                let x = unsafe { covs.get_unchecked(i) };
                let yhat = b0 + b1 * x[1] + b2 * x[2] + b3 * x[3] + b4 * x[4];
                let r = y - yhat;
                unsafe {
                    *out_res.get_unchecked_mut(i) = r as f32;
                }
                r_sum += r;
                r_cnt += 1;
            }
        }
        if r_cnt >= 20 {
            let rm = r_sum / (r_cnt as f64);
            let mut rs2 = 0.0f64;
            for i in 0..n {
                let rv = unsafe { *out_res.get_unchecked(i) } as f64;
                if rv.is_finite() {
                    let d = rv - rm;
                    rs2 += d * d;
                }
            }
            let rstd = (rs2 / ((r_cnt - 1) as f64)).sqrt();
            if rstd > 1e-12 {
                for i in 0..n {
                    let rv = unsafe { *out_res.get_unchecked(i) } as f64;
                    if rv.is_finite() {
                        unsafe {
                            *out_res.get_unchecked_mut(i) = ((rv - rm) / rstd) as f32;
                        }
                    }
                }
            } else {
                out_res.fill(f32::NAN);
            }
        }
    }
}

struct SendMutPtr<T>(*mut T);
impl<T> SendMutPtr<T> {
    #[inline(always)]
    fn ptr(&self) -> *mut T {
        self.0
    }
}
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

/// 核心唯一真相源：读取当日全市场白名单股票 Level2 逐笔与盘口 → 汇总公用霍夫曼码本 →
/// 动态 LPT 调度每股 11,104 基础因子 → TILE=32 无伪共享并行横截面 Z-score 与长度中性残差。
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平的 `Vec<f32>`（长度恒等于 `codes.len() * N_FACTORS`）。
/// 复用当前 rayon 线程池（不在内部自建 `ThreadPoolBuilder`），所有工作区缓冲随函数返回立即释放。
pub fn compute_huff5_bit_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes = list_universe_codes(date)?;
    let n_stocks = codes.len();

    // 第一遍并行读取并离散化（with_max_len(1) 动态细粒度负载均衡）
    let preps: Vec<PreparedStock> = codes
        .par_iter()
        .with_max_len(1)
        .map(|c| prepare_one_stock(c, date))
        .collect();

    // 按股票升序确定性汇总当日全市场公用频次直方图，建立全市场统一电报码本 C_mkt
    let mut mkt_h_s1 = [0u64; A_S1];
    let mut mkt_h_s2 = [0u64; A_S2];
    let mut mkt_h_s3 = [0u64; A_S3];
    let mut mkt_h_s4b = [0u64; A_S4];
    let mut mkt_h_s4s = [0u64; A_S4];

    for p in &preps {
        if p.s1.syms.len() >= 16 {
            for s in 0..A_S1 {
                mkt_h_s1[s] += p.s1.hist_full[s];
            }
            for s in 0..A_S2 {
                mkt_h_s2[s] += p.s2_hist_full[s];
            }
            for s in 0..A_S4 {
                mkt_h_s4b[s] += p.s1.hist_full[s];
                mkt_h_s4s[s] += p.s1.hist_full[A_S4 + s];
            }
        }
        if p.s3.syms.len() >= 16 {
            for s in 0..A_S3 {
                mkt_h_s3[s] += p.s3.hist_full[s];
            }
        }
    }

    let mkt_books =
        MarketBooks::build_boxed(&mkt_h_s1, &mkt_h_s2, &mkt_h_s3, &mkt_h_s4b, &mkt_h_s4s);

    // 第二遍：动态单股拉取 LPT（大票最先入队、小票收尾），直接原位写入行主序扁平 final_flat
    let mut final_flat: Vec<f32> = Vec::with_capacity(n_stocks * N_FACTORS);
    #[allow(clippy::uninit_vec)]
    unsafe {
        final_flat.set_len(n_stocks * N_FACTORS);
    }
    let flat_ptr = SendMutPtr(final_flat.as_mut_ptr());

    let mut stock_order: Vec<usize> = (0..n_stocks).collect();
    stock_order.sort_unstable_by(|&a, &b| preps[b].n_trades.cmp(&preps[a].n_trades));

    let mut stock_meta_slots: Vec<StockCovMeta> = vec![StockCovMeta::EMPTY; n_stocks];
    let meta_ptr = SendMutPtr(stock_meta_slots.as_mut_ptr());
    let next_task = AtomicUsize::new(0);

    rayon::broadcast(|_| {
        let mut work = StockComputeWork::new_boxed();
        loop {
            let k = next_task.fetch_add(1, Ordering::Relaxed);
            if k >= n_stocks {
                break;
            }
            let idx = stock_order[k];
            let row = unsafe {
                std::slice::from_raw_parts_mut(flat_ptr.ptr().add(idx * N_FACTORS), N_FACTORS)
            };
            let meta = compute_stock_base_factors(&preps[idx], &mkt_books, &mut work, row);
            unsafe {
                *meta_ptr.ptr().add(idx) = meta;
            }
        }
    });
    drop(preps);
    drop(mkt_books);

    // 整理协变量矩阵与有效掩码（逐笔列用 ln(M_trd_mkt)，盘口列用 ln(M_ob_self)）
    let mut cov_trd = vec![[1.0f64, f64::NAN, f64::NAN, f64::NAN, f64::NAN]; n_stocks];
    let mut cov_ob = vec![[1.0f64, f64::NAN, f64::NAN, f64::NAN, f64::NAN]; n_stocks];
    let mut cov_trd_ok = vec![0u8; n_stocks];
    let mut cov_ob_ok = vec![0u8; n_stocks];

    for (i, meta) in stock_meta_slots.iter().enumerate() {
        let ln_nt = if meta.n_trades >= 16 {
            (meta.n_trades as f64).ln()
        } else {
            f64::NAN
        };
        let ln_amt = if meta.turnover > 1.0 {
            meta.turnover.ln()
        } else {
            f64::NAN
        };
        let ln_m_trd = if meta.m_bits_s1_mkt >= 16 {
            (meta.m_bits_s1_mkt as f64).ln()
        } else {
            f64::NAN
        };
        let ln_m_ob = if meta.m_bits_s3_self >= 16 {
            (meta.m_bits_s3_self as f64).ln()
        } else {
            f64::NAN
        };
        cov_trd[i] = [1.0, ln_m_trd, ln_nt, ln_amt, meta.ret_vol_5m];
        cov_ob[i] = [1.0, ln_m_ob, ln_nt, ln_amt, meta.ret_vol_5m];
        let base_ok = ln_nt.is_finite() && ln_amt.is_finite() && meta.ret_vol_5m.is_finite();
        cov_trd_ok[i] = (base_ok && ln_m_trd.is_finite()) as u8;
        cov_ob_ok[i] = (base_ok && ln_m_ob.is_finite()) as u8;
    }

    // 并行按 TILE=32 列（128 字节对齐 = 2 个完整缓存行，零伪共享、L2 驻留）原位计算 __zscore 与 __lenres
    let is_ob_col = ob_col_mask();
    let n_tiles = K_BASE / CS_TILE;
    (0..n_tiles).into_par_iter().for_each_init(
        || {
            (
                vec![0.0f32; CS_TILE * n_stocks],
                vec![f32::NAN; CS_TILE * n_stocks],
                vec![f32::NAN; CS_TILE * n_stocks],
            )
        },
        |(tile_raw, tile_z, tile_r), ti| {
            let c0 = ti * CS_TILE;
            let base_ptr = flat_ptr.ptr();
            // 1. 连续按行收集 32 列到 L2 局部列主序缓冲
            for i in 0..n_stocks {
                let row_off = i * N_FACTORS + c0;
                unsafe {
                    let src = base_ptr.add(row_off);
                    for k in 0..CS_TILE {
                        *tile_raw.get_unchecked_mut(k * n_stocks + i) = *src.add(k);
                    }
                }
            }
            // 2. 在 L2 驻留列缓冲上算 32 列 zscore 与 OLS lenres
            for k in 0..CS_TILE {
                let c = c0 + k;
                let off = k * n_stocks;
                let raw_col = &tile_raw[off..off + n_stocks];
                let zcol = &mut tile_z[off..off + n_stocks];
                let rcol = &mut tile_r[off..off + n_stocks];
                if is_ob_col[c] {
                    compute_zscore_and_lenres_for_col(raw_col, &cov_ob, &cov_ob_ok, zcol, rcol);
                } else {
                    compute_zscore_and_lenres_for_col(raw_col, &cov_trd, &cov_trd_ok, zcol, rcol);
                }
            }
            // 3. 写回扁平矩阵各自独立 128B 对齐列带 [K_BASE + c0..+32] 与 [2*K_BASE + c0..+32]
            for i in 0..n_stocks {
                let z_off = i * N_FACTORS + K_BASE + c0;
                let r_off = i * N_FACTORS + 2 * K_BASE + c0;
                unsafe {
                    let dst_z = base_ptr.add(z_off);
                    let dst_r = base_ptr.add(r_off);
                    for k in 0..CS_TILE {
                        let idx = k * n_stocks + i;
                        *dst_z.add(k) = *tile_z.get_unchecked(idx);
                        *dst_r.add(k) = *tile_r.get_unchecked(idx);
                    }
                }
            }
        },
    );

    Ok((codes, final_flat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 展平因子值)`，每股 `N_FACTORS` (33,312) 列
#[pyfunction]
pub fn py_huff5_bit(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| crate::genedp_common::run_in_50_threads(|| compute_huff5_bit_full(date)))
        .and_then(|r| r)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_huff5_bit_names() -> Vec<String> {
    huff5_bit_names()
}
