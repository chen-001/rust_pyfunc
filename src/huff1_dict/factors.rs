//! 六大轴系统化因子合成（11,401 基础因子 × 4 横截面变换 = 45,604 列）。

use super::alphabets::{
    StockHistograms, DYN_SPEC_INDICES, K_FULL, N_DYN_SPECS, N_HIST, N_SPECS, N_WIN, PERIOD_NAMES_7,
    SPECS,
};
use super::huffman::{
    build_huff_dict_into, eval_cross_cohort, eval_cross_dyn, eval_cross_fast, CrossEval, HuffDict,
    MAX_K,
};
use crate::features_core::{extract_features_col_major_f32, f32_sort_key, with_tls_scratch};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::mem::MaybeUninit;

pub const N_BASE_FACTORS: usize = 11_401;
pub const N_BASE_EXPECTED: usize = N_BASE_FACTORS;

const MIN_EVENTS_STATIC: u32 = 8;
const MIN_EVENTS_WIN5M: u32 = 5;

const CS_SUFFIXES: [&str; 4] = ["raw", "zscore", "pctrank", "resid4"];

const DYN_SERIES_VIEWS: [&str; 8] = [
    "V_adj5m_fwd",
    "V_adj5m_bwd",
    "V_adj5m_asym",
    "V_open5m_drift",
    "V_mkt5m_dialect",
    "V_self5m_len",
    "V_adj5m_step",
    "V_mkt5m_step",
];

const DYN_SERIES_SHORT: [&str; 8] = [
    "fwd", "bwd", "asym", "odrift", "mdial", "slen", "astep", "mstep",
];

const FEAT_CORE_STATS_18: [&str; 18] = [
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
    // followed by mean_above_p90, mean_below_p10, corrs, lz_complexity, entropy_1d, max_range_product
];

/// 全市场公用词典集合（全扁平连续堆存储，避免在 worker 2MB 栈上构造大嵌套数组）。
pub struct MarketDicts {
    mandarin: Vec<HuffDict>,       // N_SPECS * 8
    amt10: Vec<HuffDict>,          // 10 * N_SPECS * 8
    prc10: Vec<HuffDict>,          // 10 * N_SPECS * 8
    cohort25: Vec<HuffDict>,       // 25 * N_SPECS * 8
    mandarin_win5m: Vec<HuffDict>, // N_DYN_SPECS * N_WIN
}

impl MarketDicts {
    #[inline(always)]
    pub fn mandarin(&self, sp_i: usize, slot: usize) -> &HuffDict {
        &self.mandarin[sp_i * 8 + slot]
    }

    #[inline(always)]
    pub fn amt10(&self, d: usize, sp_i: usize, slot: usize) -> &HuffDict {
        &self.amt10[(d * N_SPECS + sp_i) * 8 + slot]
    }

    #[inline(always)]
    pub fn prc10(&self, d: usize, sp_i: usize, slot: usize) -> &HuffDict {
        &self.prc10[(d * N_SPECS + sp_i) * 8 + slot]
    }

    #[inline(always)]
    pub fn cohort25(&self, g: usize, sp_i: usize, slot: usize) -> &HuffDict {
        &self.cohort25[(g * N_SPECS + sp_i) * 8 + slot]
    }

    #[inline(always)]
    pub fn mandarin_win5m(&self, dyn_i: usize, w: usize) -> &HuffDict {
        &self.mandarin_win5m[dyn_i * N_WIN + w]
    }
}

struct StaticSpecDicts {
    sp_i: usize,
    mkt: Box<HuffDict>,
    a10: Box<[HuffDict]>,
    p10: Box<[HuffDict]>,
    c25: Box<[HuffDict]>,
}

pub fn assign_cohorts_and_build_market_dicts(stocks: &mut [StockHistograms]) -> MarketDicts {
    let n = stocks.len();
    if n > 0 {
        let (amt_ord, prc_ord) = rayon::join(
            || {
                let mut ord: Vec<usize> = (0..n).collect();
                ord.sort_unstable_by(|&a, &b| {
                    let va = if stocks[a].total_amt.is_finite() {
                        stocks[a].total_amt
                    } else {
                        -1.0
                    };
                    let vb = if stocks[b].total_amt.is_finite() {
                        stocks[b].total_amt
                    } else {
                        -1.0
                    };
                    va.partial_cmp(&vb)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| stocks[a].code.cmp(&stocks[b].code))
                });
                ord
            },
            || {
                let mut ord: Vec<usize> = (0..n).collect();
                ord.sort_unstable_by(|&a, &b| {
                    let va = if stocks[a].avg_price.is_finite() {
                        stocks[a].avg_price
                    } else {
                        -1.0
                    };
                    let vb = if stocks[b].avg_price.is_finite() {
                        stocks[b].avg_price
                    } else {
                        -1.0
                    };
                    va.partial_cmp(&vb)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| stocks[a].code.cmp(&stocks[b].code))
                });
                ord
            },
        );
        for (rank, &idx) in amt_ord.iter().enumerate() {
            stocks[idx].amt_decile = (rank * 10) / n;
            let q5 = (rank * 5) / n;
            stocks[idx].cohort25 = q5 * 5;
        }
        for (rank, &idx) in prc_ord.iter().enumerate() {
            stocks[idx].prc_decile = (rank * 10) / n;
            let q5 = (rank * 5) / n;
            stocks[idx].cohort25 += q5;
        }
    }

    // 静态时段：按 14 个互异 hist_idx × 8 时段 = 112 路并行聚合（同 hist_idx 不同 eps 零重复扫股票）
    // 全部大权重数组与词典均在堆上原地构建，单帧栈占用 < 4 KB。
    let stocks_ref: &[StockHistograms] = &*stocks;
    let static_results: Vec<(usize, Vec<StaticSpecDicts>)> = (0..(N_HIST * 8))
        .into_par_iter()
        .map(|task_id| {
            let h = task_id / 8;
            let slot = task_id % 8;
            let k = K_FULL[h];

            // 堆上连续聚合缓冲：[mkt(1) | a10(10) | p10(10) | c25(25)] × MAX_K
            let mut weights_buf = vec![0.0f64; (1 + 10 + 10 + 25) * MAX_K];
            let mut mkt_cnt = 0u64;
            let mut a10_cnt = [0u64; 10];
            let mut p10_cnt = [0u64; 10];
            let mut c25_cnt = [0u64; 25];

            let (mkt_w, rest) = weights_buf.split_at_mut(MAX_K);
            let (a10_w, rest) = rest.split_at_mut(10 * MAX_K);
            let (p10_w, c25_w) = rest.split_at_mut(10 * MAX_K);

            for st in stocks_ref.iter() {
                let c = st.slot_counts[h][slot] as u64;
                if c == 0 {
                    continue;
                }
                mkt_cnt += c;
                let ad = st.amt_decile;
                let pd = st.prc_decile;
                let g25 = st.cohort25;
                a10_cnt[ad] += c;
                p10_cnt[pd] += c;
                c25_cnt[g25] += c;
                let sh = st.slot_hist(h, slot);
                let ad_off = ad * MAX_K;
                let pd_off = pd * MAX_K;
                let g25_off = g25 * MAX_K;
                for s in 0..k {
                    let v = sh[s];
                    mkt_w[s] += v;
                    a10_w[ad_off + s] += v;
                    p10_w[pd_off + s] += v;
                    c25_w[g25_off + s] += v;
                }
            }

            let mut sp_outs = Vec::with_capacity(2);
            for sp_i in 0..N_SPECS {
                let sp = &SPECS[sp_i];
                if sp.hist_idx != h {
                    continue;
                }
                let mut d_mkt = Box::new(HuffDict::default());
                build_huff_dict_into(
                    &mkt_w[..k],
                    mkt_cnt.min(u32::MAX as u64) as u32,
                    MIN_EVENTS_STATIC,
                    sp.eps,
                    &mut d_mkt,
                );
                let mut d_a10 = vec![HuffDict::default(); 10].into_boxed_slice();
                let mut d_p10 = vec![HuffDict::default(); 10].into_boxed_slice();
                let mut d_c25 = vec![HuffDict::default(); 25].into_boxed_slice();
                for d in 0..10 {
                    let off = d * MAX_K;
                    build_huff_dict_into(
                        &a10_w[off..off + k],
                        a10_cnt[d].min(u32::MAX as u64) as u32,
                        MIN_EVENTS_STATIC,
                        sp.eps,
                        &mut d_a10[d],
                    );
                    build_huff_dict_into(
                        &p10_w[off..off + k],
                        p10_cnt[d].min(u32::MAX as u64) as u32,
                        MIN_EVENTS_STATIC,
                        sp.eps,
                        &mut d_p10[d],
                    );
                }
                for g in 0..25 {
                    let off = g * MAX_K;
                    build_huff_dict_into(
                        &c25_w[off..off + k],
                        c25_cnt[g].min(u32::MAX as u64) as u32,
                        MIN_EVENTS_STATIC,
                        sp.eps,
                        &mut d_c25[g],
                    );
                }
                sp_outs.push(StaticSpecDicts {
                    sp_i,
                    mkt: d_mkt,
                    a10: d_a10,
                    p10: d_p10,
                    c25: d_c25,
                });
            }
            (slot, sp_outs)
        })
        .collect();

    // 动态 48×5m 普通话词典：11 个互异动态 hist_idx × 48 窗口 = 528 路并行聚合
    const DYN_HIST_LIST: [usize; 11] = [0, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13];
    let dyn_results: Vec<(usize, Vec<(usize, Box<HuffDict>)>)> = (0..(11 * N_WIN))
        .into_par_iter()
        .map(|task_id| {
            let h = DYN_HIST_LIST[task_id / N_WIN];
            let w = task_id % N_WIN;
            let k = K_FULL[h];
            let mut mkt_w = [0.0f64; MAX_K];
            let mut mkt_cnt = 0u64;
            for st in stocks_ref.iter() {
                let c = st.win_counts[h][w] as u64;
                if c == 0 {
                    continue;
                }
                mkt_cnt += c;
                let wh = st.win_hist(h, w);
                for s in 0..k {
                    mkt_w[s] += wh[s];
                }
            }
            let mut out_dicts = Vec::with_capacity(2);
            for dyn_i in 0..N_DYN_SPECS {
                let sp = &SPECS[DYN_SPEC_INDICES[dyn_i]];
                if sp.hist_idx != h {
                    continue;
                }
                let mut d_win = Box::new(HuffDict::default());
                build_huff_dict_into(
                    &mkt_w[..k],
                    mkt_cnt.min(u32::MAX as u64) as u32,
                    MIN_EVENTS_WIN5M,
                    sp.eps,
                    &mut d_win,
                );
                out_dicts.push((dyn_i, d_win));
            }
            (w, out_dicts)
        })
        .collect();

    let mut mandarin = vec![HuffDict::default(); N_SPECS * 8];
    let mut amt10 = vec![HuffDict::default(); 10 * N_SPECS * 8];
    let mut prc10 = vec![HuffDict::default(); 10 * N_SPECS * 8];
    let mut cohort25 = vec![HuffDict::default(); 25 * N_SPECS * 8];
    let mut mandarin_win5m = vec![HuffDict::default(); N_DYN_SPECS * N_WIN];

    for (slot, sp_outs) in static_results {
        for sd in sp_outs {
            let sp_i = sd.sp_i;
            mandarin[sp_i * 8 + slot] = *sd.mkt;
            for d in 0..10 {
                amt10[(d * N_SPECS + sp_i) * 8 + slot] = sd.a10[d];
                prc10[(d * N_SPECS + sp_i) * 8 + slot] = sd.p10[d];
            }
            for g in 0..25 {
                cohort25[(g * N_SPECS + sp_i) * 8 + slot] = sd.c25[g];
            }
        }
    }
    for (w, out_dicts) in dyn_results {
        for (dyn_i, d_win) in out_dicts {
            mandarin_win5m[dyn_i * N_WIN + w] = *d_win;
        }
    }

    MarketDicts {
        mandarin,
        amt10,
        prc10,
        cohort25,
        mandarin_win5m,
    }
}

/// 生成全部结构化因子名：<logic>__<dim>__<view>__<param>__<period>__<stat>__<cs>
/// 返回 (全量列名列表, 基础因子数 n_base)。
pub fn generate_all_factor_names() -> (Vec<String>, usize) {
    let mut base_prefixes = Vec::with_capacity(12_000);

    let mut push_b =
        |logic: &str, dim: &str, view: &str, param: &str, period: &str, stat: &str| {
            let s = format!("{}__{}__{}__{}__{}__{}", logic, dim, view, param, period, stat);
            debug_assert_eq!(s.split("__").count(), 6, "bad base name: {}", s);
            base_prefixes.push(s);
        };

    // 1. L1_pub_dialect (3,059)
    for sp in &SPECS {
        for &per in &PERIOD_NAMES_7 {
            for &vw in &["V_mandarin", "V_amt_decile", "V_prc_decile"] {
                for &st in &[
                    "cross_len",
                    "dialect_excess",
                    "step_redund",
                    "net_step_diff",
                    "rare_mid",
                    "rare_deep",
                ] {
                    push_b("L1_pub_dialect", sp.dim, vw, sp.param, per, st);
                }
            }
            for &st in &["self_len", "self_step_redund", "self_max_depth"] {
                push_b("L1_pub_dialect", sp.dim, "V_self", sp.param, per, st);
            }
            for &st in &["mandarin_vs_amt10", "mandarin_vs_prc10"] {
                push_b("L1_pub_dialect", sp.dim, "V_dialect_gap", sp.param, per, st);
            }
        }
    }

    // 2. L2_time_cross static (912)
    let static_pairs = [
        ("P_open_close", "V_open2close", "V_close2open", "V_oc_sym", "V_oc_asym"),
        ("P_am_pm", "V_am2pm", "V_pm2am", "V_ampm_sym", "V_ampm_asym"),
        ("P_calm_surge", "V_calm2surge", "V_surge2calm", "V_cs_sym", "V_cs_asym"),
    ];
    for sp in &SPECS {
        for &(per, v_fwd, v_bwd, v_sym, v_asym) in &static_pairs {
            for &vw in &[v_fwd, v_bwd] {
                for &st in &[
                    "cross_len",
                    "excess_bits",
                    "step_redund",
                    "net_step_diff",
                    "rare_mid",
                ] {
                    push_b("L2_time_cross", sp.dim, vw, sp.param, per, st);
                }
            }
            for &vw in &[v_sym, v_asym] {
                for &st in &["excess_bits", "step_redund", "rare_mid"] {
                    push_b("L2_time_cross", sp.dim, vw, sp.param, per, st);
                }
            }
        }
    }

    // 3. L2_time_cross dynamic 48x5m (2,832)
    for &sp_i in &DYN_SPEC_INDICES {
        let sp = &SPECS[sp_i];
        // 对齐 extract_features_col_major_f32(with_threshold_counts=true, with_curvature=true) 输出顺序
        for &st in &FEAT_CORE_STATS_18 {
            for c in 0..8 {
                push_b("L2_time_cross", sp.dim, DYN_SERIES_VIEWS[c], sp.param, "P_win5m", st);
            }
        }
        for &st in &["mean_above_p90", "mean_below_p10"] {
            for c in 0..8 {
                push_b("L2_time_cross", sp.dim, DYN_SERIES_VIEWS[c], sp.param, "P_win5m", st);
            }
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                let st = format!("corr_{}_{}", DYN_SERIES_SHORT[i], DYN_SERIES_SHORT[j]);
                push_b("L2_time_cross", sp.dim, "V_win5m_xcorr", sp.param, "P_win5m", &st);
            }
        }
        for &st in &["lz_complexity", "entropy_1d", "max_range_product"] {
            for c in 0..8 {
                push_b("L2_time_cross", sp.dim, DYN_SERIES_VIEWS[c], sp.param, "P_win5m", st);
            }
        }
        // 额外分位点 p10, p90, max
        for &st in &["p10", "p90", "max"] {
            for c in 0..8 {
                push_b("L2_time_cross", sp.dim, DYN_SERIES_VIEWS[c], sp.param, "P_win5m", st);
            }
        }
    }

    // 4. L3_camp_ls (1,729)
    for sp in &SPECS {
        for &per in &PERIOD_NAMES_7 {
            for &vw in &["V_buy2sell", "V_sell2buy"] {
                for &st in &["excess_bits", "cross_len", "step_redund", "rare_mid"] {
                    push_b("L3_camp_ls", sp.dim, vw, sp.param, per, st);
                }
            }
            for &st in &["excess_bits", "step_redund", "rare_mid"] {
                push_b("L3_camp_ls", sp.dim, "V_ls_sym", sp.param, per, st);
            }
            for &st in &["excess_asym", "self_len_diff"] {
                push_b("L3_camp_ls", sp.dim, "V_ls_asym", sp.param, per, st);
            }
        }
    }

    // 5. L4_tier_sl (1,729)
    for sp in &SPECS {
        for &per in &PERIOD_NAMES_7 {
            for &vw in &["V_big2small", "V_small2big"] {
                for &st in &["excess_bits", "cross_len", "step_redund", "rare_mid"] {
                    push_b("L4_tier_sl", sp.dim, vw, sp.param, per, st);
                }
            }
            for &st in &["excess_bits", "step_redund", "rare_mid"] {
                push_b("L4_tier_sl", sp.dim, "V_sl_sym", sp.param, per, st);
            }
            for &st in &["excess_asym", "self_len_diff"] {
                push_b("L4_tier_sl", sp.dim, "V_sl_asym", sp.param, per, st);
            }
        }
    }

    // 6. L5_cohort_net (1,140)
    let cohort_periods = ["P_0930_1000", "P_1430_1457", "P_fullday", "P_pm_minus_am"];
    for sp in &SPECS {
        for &per in &cohort_periods {
            for &vw in &["V_cohort_excess", "V_cohort_step", "V_cohort_rare"] {
                for &st in &[
                    "row_mean",
                    "row_max",
                    "row_min",
                    "sel_peer_mean",
                    "alien_spread",
                ] {
                    push_b("L5_cohort_net", sp.dim, vw, sp.param, per, st);
                }
            }
        }
    }

    let n_base = base_prefixes.len();
    assert_eq!(n_base, N_BASE_FACTORS, "基础因子数与常量 N_BASE_FACTORS 不一致");
    let mut full_names = Vec::with_capacity(n_base * 4);
    for cs in &CS_SUFFIXES {
        for b in &base_prefixes {
            full_names.push(format!("{}__{}", b, cs));
        }
    }

    // 运行时严格自检：零重名、7段结构完整
    let mut uniq = HashSet::with_capacity(full_names.len());
    for nm in &full_names {
        assert_eq!(nm.split("__").count(), 7, "因子名不满足7段规范: {}", nm);
        assert!(uniq.insert(nm.as_str()), "检测到重复因子名: {}", nm);
    }

    (full_names, n_base)
}

#[inline]
fn diff_f32(a: f32, b: f32) -> f32 {
    if a.is_finite() && b.is_finite() {
        a - b
    } else {
        f32::NAN
    }
}

#[inline]
fn eval_6(ev: &CrossEval) -> [f32; 6] {
    if ev.valid {
        [
            ev.cross_len as f32,
            ev.excess_bits as f32,
            ev.step_redund as f32,
            ev.net_step_diff as f32,
            ev.rare_mid as f32,
            ev.rare_deep as f32,
        ]
    } else {
        [f32::NAN; 6]
    }
}

#[inline]
fn eval_4(ev: &CrossEval) -> [f32; 4] {
    if ev.valid {
        [
            ev.excess_bits as f32,
            ev.cross_len as f32,
            ev.step_redund as f32,
            ev.rare_mid as f32,
        ]
    } else {
        [f32::NAN; 4]
    }
}

#[inline]
fn compress_cohort25(vals: &[f64; 25], valid_mask: &[bool; 25], own_c25: usize) -> [f32; 5] {
    let own_aq = own_c25 / 5;
    let own_pq = own_c25 % 5;
    let mut sum_all = 0.0f64;
    let mut n_all = 0usize;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut sum_peer = 0.0f64;
    let mut n_peer = 0usize;

    for g in 0..25 {
        if valid_mask[g] && vals[g].is_finite() {
            let v = vals[g];
            sum_all += v;
            n_all += 1;
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
            if (g / 5 == own_aq) || (g % 5 == own_pq) {
                sum_peer += v;
                n_peer += 1;
            }
        }
    }
    if n_all == 0 {
        return [f32::NAN; 5];
    }
    let r_mean = (sum_all / n_all as f64) as f32;
    let r_max = vmax as f32;
    let r_min = vmin as f32;
    let p_mean = if n_peer > 0 {
        (sum_peer / n_peer as f64) as f32
    } else {
        f32::NAN
    };
    let spread = (vmax - vmin) as f32;
    [r_mean, r_max, r_min, p_mean, spread]
}

/// Stage 4 线程私有工作缓冲（全堆分配保证栈帧 < 4 KB，配合 `for_each_init` 随阶段结束自动释放）。
pub struct Stage4Scratch {
    self_dicts: Box<[HuffDict]>, // N_SPECS * 10
    win_dicts: Box<[HuffDict]>,  // N_WIN
    d_tmp0: Box<HuffDict>,
    d_tmp1: Box<HuffDict>,
    col_major: Box<[f32; N_WIN * 8]>,
    feat_buf: Vec<f32>,
}

impl Stage4Scratch {
    pub fn new() -> Self {
        Self {
            self_dicts: vec![HuffDict::default(); N_SPECS * 10].into_boxed_slice(),
            win_dicts: vec![HuffDict::default(); N_WIN].into_boxed_slice(),
            d_tmp0: Box::new(HuffDict::default()),
            d_tmp1: Box::new(HuffDict::default()),
            col_major: Box::new([f32::NAN; N_WIN * 8]),
            feat_buf: Vec::with_capacity(256),
        }
    }
}

#[inline(always)]
fn cmp_f32_ord(a: &f32, b: &f32) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

/// 长度 <= 48 的单列一次提取 (p10, p90, max)，与 `col_quantile` 逐位一致且零 TLS/Vec 分配。
#[inline]
fn p10_p90_max_48(slice: &[f32]) -> (f32, f32, f32) {
    let mut vals = [0.0f32; N_WIN];
    let mut n = 0usize;
    let mut mx = f32::NEG_INFINITY;
    let mut any_fin = false;
    for &v in slice {
        if !v.is_nan() {
            vals[n] = v;
            n += 1;
            if v.is_finite() {
                any_fin = true;
                if v > mx {
                    mx = v;
                }
            }
        }
    }
    let max_v = if any_fin { mx } else { f32::NAN };
    if n == 0 {
        return (f32::NAN, f32::NAN, max_v);
    }
    if n == 1 {
        return (vals[0], vals[0], max_v);
    }
    let valid = &mut vals[..n];
    valid.sort_unstable_by(cmp_f32_ord);
    let q_at = |q: f32| -> f32 {
        let pos = q * (n - 1) as f32;
        let lower = pos.floor() as usize;
        let upper = (lower + 1).min(n - 1);
        let frac = pos - lower as f32;
        valid[lower] * (1.0 - frac) + valid[upper] * frac
    };
    (q_at(0.10), q_at(0.90), max_v)
}

/// 单股合成全部 n_base 个基础因子值并直接写入 `MaybeUninit<f32>` 目标切片（零堆分配、零 `log2` 串台调用）。
pub fn compute_stock_base_factors_into_uninit(
    st: &StockHistograms,
    mkt: &MarketDicts,
    out_slice: &mut [MaybeUninit<f32>],
    sc: &mut Stage4Scratch,
) {
    let n_base = out_slice.len();
    let mut pos = 0usize;

    #[inline(always)]
    fn push_one(dst: &mut [MaybeUninit<f32>], pos: &mut usize, v: f32) {
        dst[*pos].write(v);
        *pos += 1;
    }

    #[inline(always)]
    fn push_slice(dst: &mut [MaybeUninit<f32>], pos: &mut usize, src: &[f32]) {
        let end = *pos + src.len();
        for (d, &v) in dst[*pos..end].iter_mut().zip(src.iter()) {
            d.write(v);
        }
        *pos = end;
    }

    // 预建当前个股在 19 套规格 × 10 个时段槽位上的自家词典，供 L1 / L2 / L5 复用
    for sp_i in 0..N_SPECS {
        let sp = &SPECS[sp_i];
        let h = sp.hist_idx;
        let base_off = sp_i * 10;
        for slot in 0..10 {
            build_huff_dict_into(
                st.slot_hist(h, slot),
                st.slot_counts[h][slot],
                MIN_EVENTS_STATIC,
                sp.eps,
                &mut sc.self_dicts[base_off + slot],
            );
        }
    }

    // ---------- 1. L1_pub_dialect ----------
    for sp_i in 0..N_SPECS {
        let sp = &SPECS[sp_i];
        let base_off = sp_i * 10;
        let mut slot_vals = [[f32::NAN; 23]; 8];
        for slot in 0..8 {
            let sd = &sc.self_dicts[base_off + slot];
            let md = eval_cross_fast(sd, mkt.mandarin(sp_i, slot), sp.d_mid, sp.d_deep);
            let ad = eval_cross_fast(
                sd,
                mkt.amt10(st.amt_decile, sp_i, slot),
                sp.d_mid,
                sp.d_deep,
            );
            let pd = eval_cross_fast(
                sd,
                mkt.prc10(st.prc_decile, sp_i, slot),
                sp.d_mid,
                sp.d_deep,
            );

            let m6 = eval_6(&md);
            let a6 = eval_6(&ad);
            let p6 = eval_6(&pd);
            for j in 0..6 {
                slot_vals[slot][j] = m6[j];
                slot_vals[slot][6 + j] = a6[j];
                slot_vals[slot][12 + j] = p6[j];
            }
            if sd.valid {
                slot_vals[slot][18] = sd.self_len as f32;
                slot_vals[slot][19] = sd.self_step_redund as f32;
                slot_vals[slot][20] = sd.max_active_depth as f32;
            }
            slot_vals[slot][21] = diff_f32(m6[1], a6[1]);
            slot_vals[slot][22] = diff_f32(m6[1], p6[1]);
        }

        for slot in 0..6 {
            push_slice(out_slice, &mut pos, &slot_vals[slot]);
        }
        for j in 0..23 {
            push_one(out_slice, &mut pos, diff_f32(slot_vals[7][j], slot_vals[6][j]));
        }
    }

    // ---------- 2. L2_time_cross static ----------
    let pair_slots = [(0usize, 4usize), (6usize, 7usize), (8usize, 9usize)];
    for sp_i in 0..N_SPECS {
        let sp = &SPECS[sp_i];
        let base_off = sp_i * 10;
        for &(sa, sb) in &pair_slots {
            let da = &sc.self_dicts[base_off + sa];
            let db = &sc.self_dicts[base_off + sb];
            let fwd = eval_cross_fast(db, da, sp.d_mid, sp.d_deep);
            let bwd = eval_cross_fast(da, db, sp.d_mid, sp.d_deep);

            if fwd.valid {
                push_one(out_slice, &mut pos, fwd.cross_len as f32);
                push_one(out_slice, &mut pos, fwd.excess_bits as f32);
                push_one(out_slice, &mut pos, fwd.step_redund as f32);
                push_one(out_slice, &mut pos, fwd.net_step_diff as f32);
                push_one(out_slice, &mut pos, fwd.rare_mid as f32);
            } else {
                push_slice(out_slice, &mut pos, &[f32::NAN; 5]);
            }

            if bwd.valid {
                push_one(out_slice, &mut pos, bwd.cross_len as f32);
                push_one(out_slice, &mut pos, bwd.excess_bits as f32);
                push_one(out_slice, &mut pos, bwd.step_redund as f32);
                push_one(out_slice, &mut pos, bwd.net_step_diff as f32);
                push_one(out_slice, &mut pos, bwd.rare_mid as f32);
            } else {
                push_slice(out_slice, &mut pos, &[f32::NAN; 5]);
            }

            if fwd.valid && bwd.valid {
                push_one(out_slice, &mut pos, (0.5 * (fwd.excess_bits + bwd.excess_bits)) as f32);
                push_one(out_slice, &mut pos, (0.5 * (fwd.step_redund + bwd.step_redund)) as f32);
                push_one(out_slice, &mut pos, (0.5 * (fwd.rare_mid + bwd.rare_mid)) as f32);
                push_one(out_slice, &mut pos, (fwd.excess_bits - bwd.excess_bits) as f32);
                push_one(out_slice, &mut pos, (fwd.step_redund - bwd.step_redund) as f32);
                push_one(out_slice, &mut pos, (fwd.rare_mid - bwd.rare_mid) as f32);
            } else {
                push_slice(out_slice, &mut pos, &[f32::NAN; 6]);
            }
        }
    }

    // ---------- 3. L2_time_cross dynamic 48x5m ----------
    for dyn_i in 0..N_DYN_SPECS {
        let sp_i = DYN_SPEC_INDICES[dyn_i];
        let sp = &SPECS[sp_i];
        let h = sp.hist_idx;

        sc.col_major.fill(f32::NAN);
        let mut valid_wins = 0usize;
        for w in 0..N_WIN {
            build_huff_dict_into(
                st.win_hist(h, w),
                st.win_counts[h][w],
                MIN_EVENTS_WIN5M,
                sp.eps,
                &mut sc.win_dicts[w],
            );
            if sc.win_dicts[w].valid {
                valid_wins += 1;
            }
        }

        if valid_wins >= 8 {
            let open_anchor = &sc.self_dicts[sp_i * 10];
            for w in 0..N_WIN {
                let cur = &sc.win_dicts[w];
                if !cur.valid {
                    continue;
                }
                sc.col_major[5 * N_WIN + w] = cur.self_len as f32;

                if open_anchor.valid {
                    if let Some((ex, _)) = eval_cross_dyn(cur, open_anchor) {
                        sc.col_major[3 * N_WIN + w] = ex as f32;
                    }
                }

                if let Some((ex, sr)) = eval_cross_dyn(cur, mkt.mandarin_win5m(dyn_i, w)) {
                    sc.col_major[4 * N_WIN + w] = ex as f32;
                    sc.col_major[7 * N_WIN + w] = sr as f32;
                }

                if w > 0 && w != 24 && sc.win_dicts[w - 1].valid {
                    let prev = &sc.win_dicts[w - 1];
                    if let (Some((ef_ex, ef_sr)), Some((eb_ex, _))) =
                        (eval_cross_dyn(cur, prev), eval_cross_dyn(prev, cur))
                    {
                        sc.col_major[0 * N_WIN + w] = ef_ex as f32;
                        sc.col_major[1 * N_WIN + w] = eb_ex as f32;
                        sc.col_major[2 * N_WIN + w] = (ef_ex - eb_ex) as f32;
                        sc.col_major[6 * N_WIN + w] = ef_sr as f32;
                    }
                }
            }

            with_tls_scratch(|fsc| {
                extract_features_col_major_f32(
                    &*sc.col_major,
                    N_WIN,
                    8,
                    true,
                    true,
                    fsc,
                    &mut sc.feat_buf,
                );
            });
            push_slice(out_slice, &mut pos, &sc.feat_buf);

            let mut p10s = [f32::NAN; 8];
            let mut p90s = [f32::NAN; 8];
            let mut maxs = [f32::NAN; 8];
            for c in 0..8 {
                let slice = &sc.col_major[c * N_WIN..(c + 1) * N_WIN];
                let (p10, p90, mx) = p10_p90_max_48(slice);
                p10s[c] = p10;
                p90s[c] = p90;
                maxs[c] = mx;
            }
            push_slice(out_slice, &mut pos, &p10s);
            push_slice(out_slice, &mut pos, &p90s);
            push_slice(out_slice, &mut pos, &maxs);
        } else {
            for d in &mut out_slice[pos..pos + 236] {
                d.write(f32::NAN);
            }
            pos += 236;
        }
    }

    // ---------- 4. L3_camp_ls ----------
    for sp_i in 0..N_SPECS {
        let sp = &SPECS[sp_i];
        let h = sp.hist_idx;
        let mut slot_vals = [[f32::NAN; 13]; 8];

        for slot in 0..8 {
            build_huff_dict_into(
                st.camp_hist(h, slot, 0),
                st.camp_counts[h][slot][0],
                MIN_EVENTS_STATIC,
                sp.eps,
                &mut sc.d_tmp0,
            );
            build_huff_dict_into(
                st.camp_hist(h, slot, 1),
                st.camp_counts[h][slot][1],
                MIN_EVENTS_STATIC,
                sp.eps,
                &mut sc.d_tmp1,
            );
            let b2s = eval_cross_fast(&sc.d_tmp1, &sc.d_tmp0, sp.d_camp, sp.d_camp + 2);
            let s2b = eval_cross_fast(&sc.d_tmp0, &sc.d_tmp1, sp.d_camp, sp.d_camp + 2);
            let f_b2s = eval_4(&b2s);
            let f_s2b = eval_4(&s2b);
            for j in 0..4 {
                slot_vals[slot][j] = f_b2s[j];
                slot_vals[slot][4 + j] = f_s2b[j];
            }
            if b2s.valid && s2b.valid {
                slot_vals[slot][8] = (0.5 * (b2s.excess_bits + s2b.excess_bits)) as f32;
                slot_vals[slot][9] = (0.5 * (b2s.step_redund + s2b.step_redund)) as f32;
                slot_vals[slot][10] = (0.5 * (b2s.rare_mid + s2b.rare_mid)) as f32;
                slot_vals[slot][11] = (b2s.excess_bits - s2b.excess_bits) as f32;
                slot_vals[slot][12] = (sc.d_tmp0.self_len - sc.d_tmp1.self_len) as f32;
            }
        }
        for slot in 0..6 {
            push_slice(out_slice, &mut pos, &slot_vals[slot]);
        }
        for j in 0..13 {
            push_one(out_slice, &mut pos, diff_f32(slot_vals[7][j], slot_vals[6][j]));
        }
    }

    // ---------- 5. L4_tier_sl ----------
    for sp_i in 0..N_SPECS {
        let sp = &SPECS[sp_i];
        let h = sp.hist_idx;
        let mut slot_vals = [[f32::NAN; 13]; 8];

        for slot in 0..8 {
            build_huff_dict_into(
                st.tier_hist(h, slot, 0),
                st.tier_counts[h][slot][0],
                MIN_EVENTS_STATIC,
                sp.eps,
                &mut sc.d_tmp0,
            );
            build_huff_dict_into(
                st.tier_hist(h, slot, 1),
                st.tier_counts[h][slot][1],
                MIN_EVENTS_STATIC,
                sp.eps,
                &mut sc.d_tmp1,
            );
            let b2s = eval_cross_fast(&sc.d_tmp1, &sc.d_tmp0, sp.d_tier, sp.d_tier + 2);
            let s2b = eval_cross_fast(&sc.d_tmp0, &sc.d_tmp1, sp.d_tier, sp.d_tier + 2);
            let f_b2s = eval_4(&b2s);
            let f_s2b = eval_4(&s2b);
            for j in 0..4 {
                slot_vals[slot][j] = f_b2s[j];
                slot_vals[slot][4 + j] = f_s2b[j];
            }
            if b2s.valid && s2b.valid {
                slot_vals[slot][8] = (0.5 * (b2s.excess_bits + s2b.excess_bits)) as f32;
                slot_vals[slot][9] = (0.5 * (b2s.step_redund + s2b.step_redund)) as f32;
                slot_vals[slot][10] = (0.5 * (b2s.rare_mid + s2b.rare_mid)) as f32;
                slot_vals[slot][11] = (b2s.excess_bits - s2b.excess_bits) as f32;
                slot_vals[slot][12] = (sc.d_tmp0.self_len - sc.d_tmp1.self_len) as f32;
            }
        }
        for slot in 0..6 {
            push_slice(out_slice, &mut pos, &slot_vals[slot]);
        }
        for j in 0..13 {
            push_one(out_slice, &mut pos, diff_f32(slot_vals[7][j], slot_vals[6][j]));
        }
    }

    // ---------- 6. L5_cohort_net ----------
    let c_slots = [0usize, 4usize, 5usize, 6usize, 7usize];
    for sp_i in 0..N_SPECS {
        let sp = &SPECS[sp_i];
        let base_off = sp_i * 10;
        let mut slot_c15 = [[f32::NAN; 15]; 5];
        for (si, &slot) in c_slots.iter().enumerate() {
            let sd = &sc.self_dicts[base_off + slot];
            if !sd.valid {
                continue;
            }
            let mut ex_arr = [0.0f64; 25];
            let mut st_arr = [0.0f64; 25];
            let mut rr_arr = [0.0f64; 25];
            let mut v_mask = [false; 25];
            for g in 0..25 {
                if let Some((ex, sr, rm)) =
                    eval_cross_cohort(sd, mkt.cohort25(g, sp_i, slot), sp.d_mid, sp.d_deep)
                {
                    v_mask[g] = true;
                    ex_arr[g] = ex;
                    st_arr[g] = sr;
                    rr_arr[g] = rm;
                }
            }
            let c_ex = compress_cohort25(&ex_arr, &v_mask, st.cohort25);
            let c_st = compress_cohort25(&st_arr, &v_mask, st.cohort25);
            let c_rr = compress_cohort25(&rr_arr, &v_mask, st.cohort25);
            for j in 0..5 {
                slot_c15[si][j] = c_ex[j];
                slot_c15[si][5 + j] = c_st[j];
                slot_c15[si][10 + j] = c_rr[j];
            }
        }
        push_slice(out_slice, &mut pos, &slot_c15[0]);
        push_slice(out_slice, &mut pos, &slot_c15[1]);
        push_slice(out_slice, &mut pos, &slot_c15[2]);
        for j in 0..15 {
            push_one(out_slice, &mut pos, diff_f32(slot_c15[4][j], slot_c15[3][j]));
        }
    }

    assert_eq!(pos, n_base, "单股因子长度与 n_base 不一致");
}

// ============================================================================
// 横截面标准化与四因子风格回归残差（零临时矩阵原地分块并行列变换）
// ============================================================================

#[inline]
fn solve_linear_5(mut m: [[f64; 6]; 5]) -> Option<[f64; 5]> {
    for k in 0..5 {
        let mut piv = k;
        for i in (k + 1)..5 {
            if m[i][k].abs() > m[piv][k].abs() {
                piv = i;
            }
        }
        if m[piv][k].abs() < 1e-12 {
            return None;
        }
        if piv != k {
            m.swap(piv, k);
        }
        let diag = m[k][k];
        for j in k..6 {
            m[k][j] /= diag;
        }
        for i in 0..5 {
            if i != k {
                let factor = m[i][k];
                if factor != 0.0 {
                    for j in k..6 {
                        m[i][j] -= factor * m[k][j];
                    }
                }
            }
        }
    }
    Some([m[0][5], m[1][5], m[2][5], m[3][5], m[4][5]])
}

fn standardize_control_col(raw: &[f64]) -> Vec<f64> {
    let mut valid: Vec<f64> = raw.iter().copied().filter(|v| v.is_finite()).collect();
    if valid.len() < 10 {
        return vec![0.0; raw.len()];
    }
    valid.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let p01 = valid[(valid.len() - 1) / 100];
    let p99 = valid[((valid.len() - 1) * 99) / 100];
    let med = valid[valid.len() / 2];

    let mut clipped: Vec<f64> = raw
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(p01, p99) } else { med })
        .collect();
    let mean = clipped.iter().sum::<f64>() / clipped.len() as f64;
    let var = clipped.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / clipped.len() as f64;
    let sd = var.sqrt();
    if sd > 1e-12 {
        for v in &mut clipped {
            *v = (*v - mean) / sd;
        }
    } else {
        clipped.fill(0.0);
    }
    clipped
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut MaybeUninit<f32>);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

const CS_TILE_COLS: usize = 64;

/// Stage 5 线程私有工作缓冲（配合 `for_each_init` 随阶段结束立即释放，绝不滞留大内存于长驻 worker TLS）。
struct Stage5Scratch {
    tile_in: Vec<f32>,
    tile_z: Vec<f32>,
    tile_r: Vec<f32>,
    tile_e: Vec<f32>,
    keys: Vec<u64>,
}

impl Stage5Scratch {
    fn with_capacity(n_stocks: usize) -> Self {
        let cap = CS_TILE_COLS * n_stocks;
        Self {
            tile_in: vec![0.0f32; cap],
            tile_z: vec![f32::NAN; cap],
            tile_r: vec![f32::NAN; cap],
            tile_e: vec![f32::NAN; cap],
            keys: Vec::with_capacity(n_stocks),
        }
    }
}

#[inline(always)]
fn pack_f32_idx_key(v: f32, idx: usize) -> u64 {
    let vn = if v == 0.0 { 0.0f32 } else { v };
    ((f32_sort_key(vn) as u64) << 32) | (idx as u64)
}

/// 原地分块并行展开横截面变换：
/// 输入 `flat` 已在每行前 `n_base` 槽 `[i*n_total .. i*n_total + n_base]` 完整写入 raw 基础因子，
/// 本函数按 64 列块并行直接写入 `[n_base..2*n_base]`(zscore)、`[2*n_base..3*n_base]`(pctrank)、`[3*n_base..4*n_base]`(resid4)，
/// 消除 45,604 个临时 Vec 分配、中间矩阵与单线程 932MB memset。
pub fn expand_cross_section_transforms_inplace_uninit(
    stocks: &[StockHistograms],
    flat: &mut [MaybeUninit<f32>],
    n_base: usize,
) {
    let n_stocks = stocks.len();
    let n_total = n_base * 4;
    if n_stocks == 0 || n_base == 0 {
        return;
    }
    assert_eq!(flat.len(), n_stocks * n_total);

    // 构造 4 个横截面控制变量
    let z_amt = standardize_control_col(
        &stocks
            .iter()
            .map(|s| if s.total_amt > 0.0 { (s.total_amt + 1.0).ln() } else { f64::NAN })
            .collect::<Vec<_>>(),
    );
    let z_ntrd = standardize_control_col(
        &stocks
            .iter()
            .map(|s| if s.n_trades > 0 { (s.n_trades as f64 + 1.0).ln() } else { f64::NAN })
            .collect::<Vec<_>>(),
    );
    let z_vol = standardize_control_col(&stocks.iter().map(|s| s.intra_vol).collect::<Vec<_>>());
    let z_tight = standardize_control_col(&stocks.iter().map(|s| s.tight_ratio).collect::<Vec<_>>());

    let mut x_rows = Vec::with_capacity(n_stocks);
    let mut xtx_full = [[0.0f64; 5]; 5];
    for r in 0..5 {
        xtx_full[r][r] = 1e-6;
    }
    for i in 0..n_stocks {
        let xr = [1.0f64, z_amt[i], z_ntrd[i], z_vol[i], z_tight[i]];
        for a in 0..5 {
            let xa = xr[a];
            for b in a..5 {
                xtx_full[a][b] += xa * xr[b];
            }
        }
        x_rows.push(xr);
    }
    for a in 0..5 {
        for b in 0..a {
            xtx_full[a][b] = xtx_full[b][a];
        }
    }

    let n_tiles = (n_base + CS_TILE_COLS - 1) / CS_TILE_COLS;
    let flat_ptr = SendMutPtr(flat.as_mut_ptr());

    (0..n_tiles)
        .into_par_iter()
        .for_each_init(
            || Stage5Scratch::with_capacity(n_stocks),
            |sc, tile_idx| {
                let c0 = tile_idx * CS_TILE_COLS;
                let w_c = (n_base - c0).min(CS_TILE_COLS);
                let base_ptr = {
                    let p = flat_ptr;
                    p.0
                };

                // 1. 顺序按 256B 条带从已初始化的 flat[..n_base] 搬入 L2 友好的列主序 tile_in
                for i in 0..n_stocks {
                    // SAFETY: Stage 4 已完整初始化 [0..n_base)，且与 Stage 5 写区 [n_base..4*n_base) 互斥。
                    let src = unsafe {
                        std::slice::from_raw_parts(
                            base_ptr.add(i * n_total + c0) as *const f32,
                            w_c,
                        )
                    };
                    for k in 0..w_c {
                        sc.tile_in[k * n_stocks + i] = src[k];
                    }
                }

                // 2. 逐列在 L1 缓存内计算 zscore / pctrank / resid4
                for k in 0..w_c {
                    let col_off = k * n_stocks;
                    let col = &sc.tile_in[col_off..col_off + n_stocks];
                    let z_col = &mut sc.tile_z[col_off..col_off + n_stocks];
                    let r_col = &mut sc.tile_r[col_off..col_off + n_stocks];
                    let e_col = &mut sc.tile_e[col_off..col_off + n_stocks];
                    z_col.fill(f32::NAN);
                    r_col.fill(f32::NAN);
                    e_col.fill(f32::NAN);

                    sc.keys.clear();
                    let mut sum = 0.0f64;
                    let mut xty = [0.0f64; 5];

                    for i in 0..n_stocks {
                        let v = col[i];
                        if v.is_finite() {
                            let vf = v as f64;
                            sum += vf;
                            sc.keys.push(pack_f32_idx_key(v, i));
                            let xr = &x_rows[i];
                            xty[0] += xr[0] * vf;
                            xty[1] += xr[1] * vf;
                            xty[2] += xr[2] * vf;
                            xty[3] += xr[3] * vf;
                            xty[4] += xr[4] * vf;
                        }
                    }
                    let cnt = sc.keys.len();

                    if cnt >= 5 {
                        let mean = sum / cnt as f64;
                        let mut s2 = 0.0f64;
                        for &ky in &sc.keys {
                            let idx = ky as u32 as usize;
                            let d = col[idx] as f64 - mean;
                            s2 += d * d;
                        }
                        let sd = (s2 / cnt as f64).sqrt();
                        if sd > 1e-12 {
                            for &ky in &sc.keys {
                                let idx = ky as u32 as usize;
                                z_col[idx] = ((col[idx] as f64 - mean) / sd) as f32;
                            }
                        }

                        // 零分配整数键不稳定排序，与 (v, idx) 升序 100% 逐位一致
                        sc.keys.sort_unstable();
                        let denom = (cnt - 1).max(1) as f32;
                        let mut p = 0usize;
                        while p < cnt {
                            let mut q = p + 1;
                            let vp = col[sc.keys[p] as u32 as usize];
                            while q < cnt && (col[sc.keys[q] as u32 as usize] - vp).abs() <= 1e-12 {
                                q += 1;
                            }
                            let avg_rank = 0.5 * ((p + q - 1) as f32) / denom;
                            for t in p..q {
                                r_col[sc.keys[t] as u32 as usize] = avg_rank;
                            }
                            p = q;
                        }
                    }

                    if cnt >= 30 {
                        let mut xtx = [[0.0f64; 6]; 5];
                        if cnt == n_stocks {
                            for a in 0..5 {
                                for b in 0..5 {
                                    xtx[a][b] = xtx_full[a][b];
                                }
                                xtx[a][5] = xty[a];
                            }
                        } else {
                            for r in 0..5 {
                                xtx[r][r] = 1e-6;
                            }
                            for i in 0..n_stocks {
                                if col[i].is_finite() {
                                    let xr = &x_rows[i];
                                    for a in 0..5 {
                                        let xa = xr[a];
                                        for b in a..5 {
                                            xtx[a][b] += xa * xr[b];
                                        }
                                    }
                                }
                            }
                            for a in 0..5 {
                                for b in 0..a {
                                    xtx[a][b] = xtx[b][a];
                                }
                                xtx[a][5] = xty[a];
                            }
                        }

                        if let Some(beta) = solve_linear_5(xtx) {
                            let mut esum = 0.0f64;
                            let mut es2 = 0.0f64;
                            for &ky in &sc.keys {
                                let idx = ky as u32 as usize;
                                let xr = &x_rows[idx];
                                let hat = beta[0]
                                    + beta[1] * xr[1]
                                    + beta[2] * xr[2]
                                    + beta[3] * xr[3]
                                    + beta[4] * xr[4];
                                let res = col[idx] as f64 - hat;
                                e_col[idx] = res as f32;
                                esum += res;
                            }
                            let emean = esum / cnt as f64;
                            for &ky in &sc.keys {
                                let idx = ky as u32 as usize;
                                let d = e_col[idx] as f64 - emean;
                                es2 += d * d;
                            }
                            let esd = (es2 / cnt as f64).sqrt();
                            if esd > 1e-12 {
                                for &ky in &sc.keys {
                                    let idx = ky as u32 as usize;
                                    e_col[idx] = ((e_col[idx] as f64 - emean) / esd) as f32;
                                }
                            } else {
                                for &ky in &sc.keys {
                                    let idx = ky as u32 as usize;
                                    e_col[idx] = f32::NAN;
                                }
                            }
                        }
                    }
                }

                // 3. 将本 64 列块直接写回 flat 互不相交的目标区间
                for i in 0..n_stocks {
                    let row_base = i * n_total;
                    // SAFETY: 不同 tile_idx 的列区间 [c0..c0+w_c) 严格互斥，且均落在 [n_base..4*n_base)。
                    unsafe {
                        let dz = std::slice::from_raw_parts_mut(
                            base_ptr.add(row_base + n_base + c0),
                            w_c,
                        );
                        let dr = std::slice::from_raw_parts_mut(
                            base_ptr.add(row_base + 2 * n_base + c0),
                            w_c,
                        );
                        let de = std::slice::from_raw_parts_mut(
                            base_ptr.add(row_base + 3 * n_base + c0),
                            w_c,
                        );
                        for k in 0..w_c {
                            let off = k * n_stocks + i;
                            dz[k].write(sc.tile_z[off]);
                            dr[k].write(sc.tile_r[off]);
                            de[k].write(sc.tile_e[off]);
                        }
                    }
                }
            },
        );
}
