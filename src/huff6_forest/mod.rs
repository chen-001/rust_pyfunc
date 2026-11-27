//! 霍夫曼系列六：全市场“吸金座次大树”与跨股“同构家谱”共振（宏观 5000 叶资金树 + 微观同构网络）。
//! 由沙箱 `sandbox_huff6_forest` 极限压速版无损同步：
//! - 单态内联 SWAR 逐笔/盘口流式解析（委托 `crate::fast_csv_reader::with_{transaction,market}_csv_lines`）
//! - `TradeArena` + LSB 基数排序母单 + 原生 `u64` 局部选择 + LPT `rayon::broadcast` 动态负载均衡
//! - 4×16 列面板并行 `Z^T Z` + 64×64 L1 镜像 + 单趟无分支 `reduce_one_network`
//! - `FwlFullCache` 预计算正交基 + 512 列分块转置并行首触输出
//! 6,620 基础因子 × 4 横截面模式（raw / zsc / res_sz / res_ind）= 26,480 列，单日独立计算。
pub mod daily_h5;
pub mod huffman;
pub mod network;
pub mod per_stock;
pub mod reader;

use crate::features_core::{
    col_summary_f64, extract_features_col_major_f32, features_output_len, FeaturesScratch,
};
use daily_h5::DailyControls;
use huffman::{
    compute_cs_variants_fast, compute_jump_kinetics, two_queue_huffman_depths_with_scratch,
    FwlFullCache, FwlScratch, HuffmanScratch,
};
use network::{
    compute_corr_sym_par_into, compute_multi_fp_consensus, generate_consensus_base_names,
    generate_one_network_base_names, reduce_one_network, ObsPrepared, CONSENSUS_COLS, FP_DIMS,
    FP_NAMES, NET_OUT_COLS, N_FP, N_OBS,
};
use per_stock::{compute_per_stock_streaming, PerStockRaw, TradeArena};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};

const N_MEAS: usize = 8;
const N_DIFF: usize = 12;
const N_P1_BASE: usize = 3380;
const N_BASE: usize = N_P1_BASE + N_FP * NET_OUT_COLS + CONSENSUS_COLS; // 6620

/// 全部因子列数：6,620 基础列 × 4 横截面模式（raw / zsc / res_sz / res_ind）= 26,480 列。
pub const N_FACTORS: usize = 26480;
const _: () = assert!(N_FACTORS == N_BASE * 4);

const MEAS_NAMES: [&str; N_MEAS] = [
    "m1_amt",
    "m2_buy_amt",
    "m3_sell_amt",
    "m4_big_buy",
    "m5_net_buy_pos",
    "m6_net_sell_pos",
    "m7_ob_bid_amt",
    "m8_ob_hid_amt",
];

const DIFF_SPECS: [(&str, &str, usize, usize, bool); N_DIFF] = [
    // (dim_name, view_name, idx_a, idx_b, use_ind_tree): L^(a) - L^(b)
    ("d01_sell_m_buy", "mkt", 2, 1, false),
    ("d02_nsell_m_nbuy", "mkt", 5, 4, false),
    ("d03_sell_m_bigbuy", "mkt", 2, 3, false),
    ("d04_amt_m_bigbuy", "mkt", 0, 3, false),
    ("d05_amt_m_obbid", "mkt", 0, 6, false),
    ("d06_obbid_m_buy", "mkt", 6, 1, false),
    ("d07_obbid_m_bigbuy", "mkt", 6, 3, false),
    ("d08_amt_m_obhid", "mkt", 0, 7, false),
    ("d09_obbid_m_obhid", "mkt", 6, 7, false),
    ("d10_ind_sell_m_buy", "ind", 2, 1, true),
    ("d11_ind_amt_m_obbid", "ind", 0, 6, true),
    ("d12_ind_obbid_m_bigbuy", "ind", 6, 3, true),
];

const PERIOD10_NAMES: [&str; 10] = [
    "full",
    "p1_open30",
    "p2_ammid60",
    "p3_amcls30",
    "p4_pmopn30",
    "p5_pmmid60",
    "p6_tail30",
    "tail_m_open",
    "pm_m_am",
    "ext_m_mid",
];

const JUMP10_NAMES: [&str; 10] = [
    "jmp_rate",
    "up_rate",
    "big2_rate",
    "max_promo",
    "max_demo",
    "asym_max",
    "net_promo15",
    "abs_step",
    "best_seat",
    "tail_m_best",
];

const CS4_NAMES: [&str; 4] = ["raw", "zsc", "res_sz", "res_ind"];

#[inline(always)]
fn write_slice_uninit(dst: &mut [MaybeUninit<f32>], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut f32, src.len());
    }
}

/// 从 5m 桶范围 `[b0..b1)` 汇总某只股票在窗口内的 8 种资金/挂单火力测度。
#[inline]
fn window_firepower(ps: &PerStockRaw, b0: usize, b1: usize) -> [f64; N_MEAS] {
    let (mut amt, mut buy, mut sell, mut bbuy, mut ob_bid, mut ob_hid, mut ob_n) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0u32);
    for b in b0..b1 {
        amt += ps.amt_5m[b];
        buy += ps.buy_5m[b];
        sell += ps.sell_5m[b];
        bbuy += ps.big_buy_5m[b];
        ob_bid += ps.ob_bid_sum_5m[b];
        ob_hid += ps.ob_hid_sum_5m[b];
        ob_n += ps.ob_cnt_5m[b];
    }
    let avg_bid = if ob_n > 0 { ob_bid / ob_n as f64 } else { 0.0 };
    let avg_hid = if ob_n > 0 { ob_hid / ob_n as f64 } else { 0.0 };
    [
        amt,
        buy,
        sell,
        bbuy,
        (buy - sell).max(0.0),
        (sell - buy).max(0.0),
        avg_bid,
        avg_hid,
    ]
}

struct WindowTreeResult {
    mkt_len: [Vec<u16>; N_MEAS],
    mkt_exc: [Vec<f32>; N_MEAS],
    ind_len: [Vec<f32>; N_MEAS],
    ind_rel: [Vec<f32>; N_MEAS],
}

fn build_window_trees(
    stocks: &[PerStockRaw],
    ind_members: &[Vec<usize>; 32],
    b0: usize,
    b1: usize,
) -> WindowTreeResult {
    let n = stocks.len();
    let log2_n = (n as f64).log2();
    let mut raw_w: [Vec<f64>; N_MEAS] = std::array::from_fn(|_| vec![0.0f64; n]);
    for (i, ps) in stocks.iter().enumerate() {
        let fp = window_firepower(ps, b0, b1);
        for m in 0..N_MEAS {
            raw_w[m][i] = fp[m];
        }
    }

    let mut mkt_len: [Vec<u16>; N_MEAS] = std::array::from_fn(|_| vec![0u16; n]);
    let mut mkt_exc: [Vec<f32>; N_MEAS] = std::array::from_fn(|_| vec![f32::NAN; n]);
    let mut ind_len: [Vec<f32>; N_MEAS] = std::array::from_fn(|_| vec![f32::NAN; n]);
    let mut ind_rel: [Vec<f32>; N_MEAS] = std::array::from_fn(|_| vec![f32::NAN; n]);

    let mut hsc = HuffmanScratch::new();
    let max_ind_sz = ind_members[1..=31].iter().map(|v| v.len()).max().unwrap_or(0);
    let mut sub_w: Vec<f64> = Vec::with_capacity(max_ind_sz);
    let mut sub_d: Vec<u16> = Vec::with_capacity(max_ind_sz);

    for m in 0..N_MEAS {
        two_queue_huffman_depths_with_scratch(&raw_w[m], &mut mkt_len[m], &mut hsc);

        let mut tot_pos = 0.0f64;
        for &x in &raw_w[m] {
            if x > 0.0 && x.is_finite() {
                tot_pos += x;
            }
        }
        if tot_pos > 0.0 {
            for i in 0..n {
                let w = raw_w[m][i];
                if w > 0.0 && w.is_finite() {
                    let p = w / tot_pos;
                    mkt_exc[m][i] = (mkt_len[m][i] as f64 + p.log2()) as f32;
                }
            }
        }

        // 31 个申万一级行业内部各自搭霍夫曼座次树（复用 sub_w/sub_d/hsc，零重复分配）
        for g in 1..=31 {
            let mem = &ind_members[g];
            let mlen = mem.len();
            if mlen < 2 {
                continue;
            }
            sub_w.clear();
            for &idx in mem {
                sub_w.push(raw_w[m][idx]);
            }
            sub_d.resize(mlen, 0u16);
            two_queue_huffman_depths_with_scratch(&sub_w, &mut sub_d, &mut hsc);
            let scale_shift = (log2_n - (mlen as f64).log2()) as f32;
            for (pos, &idx) in mem.iter().enumerate() {
                let ld = sub_d[pos] as f32;
                ind_len[m][idx] = ld;
                ind_rel[m][idx] = (mkt_len[m][idx] as f32) - ld - scale_shift;
            }
        }
    }

    WindowTreeResult {
        mkt_len,
        mkt_exc,
        ind_len,
        ind_rel,
    }
}

#[inline]
fn eval_diff_for_stock(wt: &WindowTreeResult, d_idx: usize, i: usize) -> f32 {
    let (_, _, ma, mb, is_ind) = DIFF_SPECS[d_idx];
    if is_ind {
        let a = wt.ind_len[ma][i];
        let b = wt.ind_len[mb][i];
        if a.is_finite() && b.is_finite() { a - b } else { f32::NAN }
    } else {
        (wt.mkt_len[ma][i] as f32) - (wt.mkt_len[mb][i] as f32)
    }
}

fn push_extract_feature_names(
    out_names: &mut Vec<String>,
    col_dims: &[&str],
    view_tag: &str,
    grid_tag: &str,
    period_tag: &str,
) {
    let n_cols = col_dims.len();
    let sfx_before_corr = [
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
        "mean_above_p90",
        "mean_below_p10",
    ];
    for &st in &sfx_before_corr {
        for &dm in col_dims {
            out_names.push(format!("p1_traj__{}__{}__{}__{}__{}", dm, view_tag, grid_tag, period_tag, st));
        }
    }
    if n_cols >= 2 {
        for a in 0..n_cols {
            for b in (a + 1)..n_cols {
                out_names.push(format!(
                    "p1_xcorr__{}_vs_{}__{}__{}__{}__corr",
                    col_dims[a], col_dims[b], view_tag, grid_tag, period_tag
                ));
            }
        }
    }
    for &st in &["lz_complexity", "entropy_1d", "max_range_product"] {
        for &dm in col_dims {
            out_names.push(format!("p1_traj__{}__{}__{}__{}__{}", dm, view_tag, grid_tag, period_tag, st));
        }
    }
}

fn generate_all_base_names() -> Vec<String> {
    let mut names = Vec::with_capacity(N_BASE);

    // Pillar 1A: 44 quantities × 10 periods = 440
    for &prd in &PERIOD10_NAMES {
        for m in 0..N_MEAS {
            names.push(format!("p1_seat__{}__mkt__huff_l__{}__level", MEAS_NAMES[m], prd));
        }
        for m in 0..N_MEAS {
            names.push(format!("p1_step_exc__{}__mkt__dyadic__{}__level", MEAS_NAMES[m], prd));
        }
        for m in 0..N_MEAS {
            names.push(format!("p1_seat__{}__ind__huff_l__{}__level", MEAS_NAMES[m], prd));
        }
        for m in 0..N_MEAS {
            names.push(format!("p1_ind_rel__{}__mkt_vs_ind__sz_adj__{}__level", MEAS_NAMES[m], prd));
        }
        for d in 0..N_DIFF {
            let (dm, vw, _, _, _) = DIFF_SPECS[d];
            names.push(format!("p1_tree_diff__{}__{}__gap__{}__level", dm, vw, prd));
        }
    }

    // Pillar 1B: w5m (T=48) & w15m (T=16) extract_features_col_major_f32 -> 2380
    let diff_dims: Vec<&str> = DIFF_SPECS.iter().map(|s| s.0).collect();
    for &(grid_tag, period_tag) in &[("grid48", "w5m"), ("grid16", "w15m")] {
        push_extract_feature_names(&mut names, &MEAS_NAMES, "mkt", grid_tag, period_tag);
        push_extract_feature_names(&mut names, &MEAS_NAMES, "ind", grid_tag, period_tag);
        push_extract_feature_names(&mut names, &MEAS_NAMES, "mkt_vs_ind", grid_tag, period_tag);
        push_extract_feature_names(&mut names, &MEAS_NAMES, "dyadic_exc", grid_tag, period_tag);
        push_extract_feature_names(&mut names, &diff_dims, "tree_diff", grid_tag, period_tag);
    }

    // Pillar 1C: Discrete Jump Kinetics (28 series × 2 scales × 10 stats = 560)
    for &period_tag in &["w5m", "w15m"] {
        for m in 0..N_MEAS {
            for &jst in &JUMP10_NAMES {
                names.push(format!("p1_jump__{}__mkt__step_int__{}__{}", MEAS_NAMES[m], period_tag, jst));
            }
        }
        for m in 0..N_MEAS {
            for &jst in &JUMP10_NAMES {
                names.push(format!("p1_jump__{}__ind__step_int__{}__{}", MEAS_NAMES[m], period_tag, jst));
            }
        }
        for d in 0..N_DIFF {
            let (dm, vw, _, _, _) = DIFF_SPECS[d];
            for &jst in &JUMP10_NAMES {
                names.push(format!("p1_jump__{}__{}__step_int__{}__{}", dm, vw, period_tag, jst));
            }
        }
    }
    assert_eq!(names.len(), N_P1_BASE);

    // Pillar 2: 8 networks × 383 + 176 consensus = 3240
    for f in 0..N_FP {
        names.extend(generate_one_network_base_names(FP_NAMES[f]));
    }
    names.extend(generate_consensus_base_names());
    assert_eq!(names.len(), N_BASE);
    names
}

/// 全部因子列名（26,480 列）：与沙箱 `sandbox_huff6_forest` 顺序 100% 一致。
pub fn huff6_forest_names() -> Vec<String> {
    let base_names = generate_all_base_names();
    let mut full_names = Vec::with_capacity(N_FACTORS);
    for bn in &base_names {
        for &cs_tag in &CS4_NAMES {
            full_names.push(format!("{}__{}", bn, cs_tag));
        }
    }
    assert_eq!(full_names.len(), N_FACTORS);
    full_names
}

/// 核心唯一真相源：单日全市场横截面计算（支柱一宏观吸金座次树 + 支柱二微观家谱同构网络 + 四模式横截面控制）。
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平的 `Vec<f32>`（长度恒等于 `codes.len() * N_FACTORS`）。
/// 复用当前 rayon 线程池并行（不在内部硬建线程池，无全局副作用与常驻大内存）。
pub fn compute_huff6_forest_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    // 1. 股票白名单严格门禁 + LPT 降序文件大小查询（统一委托 fast_csv_reader）
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (day_codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if day_codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单内无任何可用逐笔文件"
        )));
    }
    let tx_sizes: Vec<u64> = day_codes
        .par_iter()
        .map(|code| crate::fast_csv_reader::transaction_csv_file_size(code, date))
        .collect();

    // 2. 加载当日申万一级行业与流通市值/换手率只读映射
    let daily_ctrl = DailyControls::load_for_date(date as i32)?;

    // 3. 真 LPT（AtomicUsize 动态领取 + 按逐笔文件大小降序）并行流式读取全市场逐笔与盘口
    //    每线程栈局部 TradeArena 随 broadcast 结束即时释放，零常驻 TLS 内存。
    let n_cand = day_codes.len();
    let mut work_order: Vec<usize> = (0..n_cand).collect();
    work_order.sort_unstable_by(|&a, &b| tx_sizes[b].cmp(&tx_sizes[a]).then_with(|| a.cmp(&b)));

    let n_threads = rayon::current_num_threads().max(1);
    let next_job = AtomicUsize::new(0);
    let per_thread_results: Vec<Vec<(usize, Option<PerStockRaw>)>> = rayon::broadcast(|_| {
        let mut arena = TradeArena::default();
        let mut local = Vec::with_capacity(n_cand / n_threads + 32);
        loop {
            let job = next_job.fetch_add(1, AtomicOrd::Relaxed);
            if job >= n_cand {
                break;
            }
            let orig_idx = work_order[job];
            let code = &day_codes[orig_idx];
            let tx_sz = tx_sizes[orig_idx];
            let res = compute_per_stock_streaming(code, date, tx_sz, &mut arena);
            local.push((orig_idx, res));
        }
        local
    });

    // 按原始字典序还原，确保股票行号、霍夫曼平局下标与同伴平局下标 100% 确定性一致
    let mut raw_opt: Vec<Option<PerStockRaw>> = vec![None; n_cand];
    for chunk in per_thread_results {
        for (orig_idx, opt) in chunk {
            raw_opt[orig_idx] = opt;
        }
    }

    let mut codes: Vec<String> = Vec::with_capacity(n_cand);
    let mut stocks: Vec<PerStockRaw> = Vec::with_capacity(n_cand);
    for (c, opt) in day_codes.into_iter().zip(raw_opt.into_iter()) {
        if let Some(ps) = opt {
            codes.push(c);
            stocks.push(ps);
        }
    }
    let n = codes.len();
    if n < 2 {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 有效活跃股票数不足 2 只 (n={n})"
        )));
    }

    // 映射行业、控制变量（市值/成交额/换手率中位数填充极少量新股缺失，避免因控制变量缺失丢弃股票）
    let mut ind: Vec<u8> = vec![0u8; n];
    let mut ind_members: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    let mut ln_mv_raw: Vec<f64> = Vec::with_capacity(n);
    let mut ln_tr_raw: Vec<f64> = Vec::with_capacity(n);
    for (i, c) in codes.iter().enumerate() {
        let g = daily_ctrl.ind_by_code.get(c).copied().unwrap_or(0);
        ind[i] = g;
        ind_members[(g as usize).min(31)].push(i);
        if let Some(&mv) = daily_ctrl.mv_by_code.get(c) {
            ln_mv_raw.push(mv.ln());
        }
        if let Some(&tr) = daily_ctrl.turn_by_code.get(c) {
            ln_tr_raw.push((1.0 + tr).ln());
        }
    }
    let mv_sum = col_summary_f64(&ln_mv_raw);
    let tr_sum = col_summary_f64(&ln_tr_raw);
    let med_mv = if mv_sum.median.is_finite() { mv_sum.median } else { 15.0 };
    let med_tr = if tr_sum.median.is_finite() { tr_sum.median } else { 0.02 };

    let mut ctrl3: Vec<[f64; 3]> = vec![[0.0; 3]; n];
    for (i, c) in codes.iter().enumerate() {
        let lmv = daily_ctrl
            .mv_by_code
            .get(c)
            .map(|&v| v.ln().clamp(mv_sum.p5 - 2.0, mv_sum.p95 + 2.0))
            .unwrap_or(med_mv);
        let lamt = (stocks[i].day_amt + 1.0).ln();
        let ltr = daily_ctrl
            .turn_by_code
            .get(c)
            .map(|&v| (1.0 + v).ln().clamp(0.0, tr_sum.p95 + 0.5))
            .unwrap_or(med_tr);
        ctrl3[i] = [lmv, lamt, ltr];
    }

    // =========================================================================
    // 4. 支柱一：全市场 5000 叶“吸金座次大树”与行业座次树 + 阶梯跃迁动力学
    // =========================================================================
    // 71 个时间窗口：[0]: full (0..48), [1..7]: 6大日内时段, [7..23]: 16个15m窗, [23..71]: 48个5m窗
    let mut win_ranges: Vec<(usize, usize)> = Vec::with_capacity(71);
    win_ranges.push((0, 48));
    win_ranges.extend_from_slice(&[(0, 6), (6, 18), (18, 24), (24, 30), (30, 42), (42, 48)]);
    for w15 in 0..16 {
        win_ranges.push((w15 * 3, (w15 + 1) * 3));
    }
    for w5 in 0..48 {
        win_ranges.push((w5, w5 + 1));
    }
    debug_assert_eq!(win_ranges.len(), 71);

    let win_trees: Vec<WindowTreeResult> = win_ranges
        .par_iter()
        .map(|&(b0, b1)| build_window_trees(&stocks, &ind_members, b0, b1))
        .collect();

    // 并行按股票提取支柱一全部 3380 列基础特征（并行首触单块分配 + 栈定长工作数组，零每股堆分配）
    let mut p1_flat: Vec<f32> = Vec::with_capacity(n * N_P1_BASE);
    {
        let p1_spare = &mut p1_flat.spare_capacity_mut()[..n * N_P1_BASE];
        p1_spare
            .par_chunks_mut(N_P1_BASE)
            .enumerate()
            .for_each_init(
                || (FeaturesScratch::new(), Vec::with_capacity(400)),
                |(sc, feat_buf), (i, row)| {
                    let mut pos = 0usize;

                    let extract_44 = |wt: &WindowTreeResult| -> [f32; 44] {
                        let mut v = [f32::NAN; 44];
                        for m in 0..N_MEAS {
                            v[m] = wt.mkt_len[m][i] as f32;
                            v[8 + m] = wt.mkt_exc[m][i];
                            v[16 + m] = wt.ind_len[m][i];
                            v[24 + m] = wt.ind_rel[m][i];
                        }
                        for d in 0..N_DIFF {
                            v[32 + d] = eval_diff_for_stock(wt, d, i);
                        }
                        v
                    };

                    let v_full = extract_44(&win_trees[0]);
                    let v_p: [[f32; 44]; 6] =
                        std::array::from_fn(|p| extract_44(&win_trees[1 + p]));
                    write_slice_uninit(&mut row[pos..pos + 44], &v_full);
                    pos += 44;
                    for p in 0..6 {
                        write_slice_uninit(&mut row[pos..pos + 44], &v_p[p]);
                        pos += 44;
                    }
                    for k in 0..44 {
                        row[pos + k].write(if v_p[5][k].is_finite() && v_p[0][k].is_finite() {
                            v_p[5][k] - v_p[0][k]
                        } else {
                            f32::NAN
                        });
                    }
                    pos += 44;
                    for k in 0..44 {
                        let am = (v_p[0][k] + v_p[1][k] + v_p[2][k]) / 3.0;
                        let pm = (v_p[3][k] + v_p[4][k] + v_p[5][k]) / 3.0;
                        row[pos + k].write(if am.is_finite() && pm.is_finite() {
                            pm - am
                        } else {
                            f32::NAN
                        });
                    }
                    pos += 44;
                    for k in 0..44 {
                        let ext = 0.5 * (v_p[0][k] + v_p[5][k]);
                        let mid = 0.5 * (v_p[1][k] + v_p[4][k]);
                        row[pos + k].write(if ext.is_finite() && mid.is_finite() {
                            ext - mid
                        } else {
                            f32::NAN
                        });
                    }
                    pos += 44;
                    debug_assert_eq!(pos, 440);

                    let mut w5_28_seqs = [[f32::NAN; 48]; 28];
                    let mut w15_28_seqs = [[f32::NAN; 16]; 28];

                    // --- w5m (T=48) ---
                    {
                        let t_len = 48usize;
                        let mut cm_mkt = [0.0f32; 8 * 48];
                        let mut cm_ind = [0.0f32; 8 * 48];
                        let mut cm_rel = [0.0f32; 8 * 48];
                        let mut cm_exc = [0.0f32; 8 * 48];
                        let mut cm_dif = [0.0f32; 12 * 48];
                        for t in 0..t_len {
                            let wt = &win_trees[23 + t];
                            for m in 0..8 {
                                let ml = wt.mkt_len[m][i] as f32;
                                let il = wt.ind_len[m][i];
                                cm_mkt[m * t_len + t] = ml;
                                cm_ind[m * t_len + t] = il;
                                cm_rel[m * t_len + t] = wt.ind_rel[m][i];
                                cm_exc[m * t_len + t] = wt.mkt_exc[m][i];
                                w5_28_seqs[m][t] = ml;
                                w5_28_seqs[8 + m][t] = il;
                            }
                            for d in 0..12 {
                                let dv = eval_diff_for_stock(wt, d, i);
                                cm_dif[d * t_len + t] = dv;
                                w5_28_seqs[16 + d][t] = dv;
                            }
                        }
                        let mats: [(&[f32], usize); 5] = [
                            (&cm_mkt, 8),
                            (&cm_ind, 8),
                            (&cm_rel, 8),
                            (&cm_exc, 8),
                            (&cm_dif, 12),
                        ];
                        for (cm, nc) in mats {
                            extract_features_col_major_f32(
                                cm, t_len, nc, true, true, sc, feat_buf,
                            );
                            let fl = feat_buf.len();
                            debug_assert_eq!(fl, features_output_len(nc, true, true));
                            write_slice_uninit(&mut row[pos..pos + fl], feat_buf);
                            pos += fl;
                        }
                    }

                    // --- w15m (T=16) ---
                    {
                        let t_len = 16usize;
                        let mut cm_mkt = [0.0f32; 8 * 16];
                        let mut cm_ind = [0.0f32; 8 * 16];
                        let mut cm_rel = [0.0f32; 8 * 16];
                        let mut cm_exc = [0.0f32; 8 * 16];
                        let mut cm_dif = [0.0f32; 12 * 16];
                        for t in 0..t_len {
                            let wt = &win_trees[7 + t];
                            for m in 0..8 {
                                let ml = wt.mkt_len[m][i] as f32;
                                let il = wt.ind_len[m][i];
                                cm_mkt[m * t_len + t] = ml;
                                cm_ind[m * t_len + t] = il;
                                cm_rel[m * t_len + t] = wt.ind_rel[m][i];
                                cm_exc[m * t_len + t] = wt.mkt_exc[m][i];
                                w15_28_seqs[m][t] = ml;
                                w15_28_seqs[8 + m][t] = il;
                            }
                            for d in 0..12 {
                                let dv = eval_diff_for_stock(wt, d, i);
                                cm_dif[d * t_len + t] = dv;
                                w15_28_seqs[16 + d][t] = dv;
                            }
                        }
                        let mats: [(&[f32], usize); 5] = [
                            (&cm_mkt, 8),
                            (&cm_ind, 8),
                            (&cm_rel, 8),
                            (&cm_exc, 8),
                            (&cm_dif, 12),
                        ];
                        for (cm, nc) in mats {
                            extract_features_col_major_f32(
                                cm, t_len, nc, true, true, sc, feat_buf,
                            );
                            let fl = feat_buf.len();
                            write_slice_uninit(&mut row[pos..pos + fl], feat_buf);
                            pos += fl;
                        }
                    }

                    // --- 离散阶梯跃迁动力学 (28 × 10 × 2 = 560) ---
                    for s_idx in 0..28 {
                        let lower_better = s_idx < 16;
                        let jk = compute_jump_kinetics(&w5_28_seqs[s_idx], lower_better);
                        write_slice_uninit(&mut row[pos..pos + 10], &jk);
                        pos += 10;
                    }
                    for s_idx in 0..28 {
                        let lower_better = s_idx < 16;
                        let jk = compute_jump_kinetics(&w15_28_seqs[s_idx], lower_better);
                        write_slice_uninit(&mut row[pos..pos + 10], &jk);
                        pos += 10;
                    }
                    assert_eq!(pos, N_P1_BASE);
                },
            );
    }
    unsafe {
        p1_flat.set_len(n * N_P1_BASE);
    }

    // =========================================================================
    // 5. 支柱二：5000×5000 微观家谱同构共振网络 + 宏观大树×微观网络共振
    // =========================================================================
    let mut obs_mat: Vec<[f32; N_OBS]> = vec![[f32::NAN; N_OBS]; n];
    for i in 0..n {
        let ps = &stocks[i];
        let seat_open30 = win_trees[1].mkt_len[0][i] as f32;
        let seat_tail30 = win_trees[6].mkt_len[0][i] as f32;
        obs_mat[i] = [
            ps.ret_day as f32,
            ps.ret_tail30 as f32,
            ((ps.day_buy_amt - ps.day_sell_amt) / (ps.day_amt + 1e-9)) as f32,
            (ps.day_big_buy_amt / (ps.day_amt + 1e-9)) as f32,
            seat_open30 - seat_tail30,
            eval_diff_for_stock(&win_trees[0], 0, i),
            eval_diff_for_stock(&win_trees[0], 6, i),
            win_trees[0].ind_rel[0][i],
        ];
    }
    // 立即释放全部 71 个窗口树降低峰值 RSS
    drop(win_trees);

    let obs_prep = ObsPrepared::from_raw(obs_mat);
    let mut net_outs_vec: Vec<Vec<[f32; NET_OUT_COLS]>> = Vec::with_capacity(N_FP);
    let mut sym_scratch: Vec<f32> = Vec::new();

    for f in 0..N_FP {
        let d_dim = FP_DIMS[f];
        let mut fp_rm: Vec<f64> = Vec::with_capacity(d_dim * n);
        {
            let spare = &mut fp_rm.spare_capacity_mut()[..d_dim * n];
            spare.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                for i in 0..n {
                    row[i].write(match stocks[i].fp_depths[f] {
                        Some(ref dv) => dv[r] as f64,
                        None => f64::NAN,
                    });
                }
            });
        }
        unsafe {
            fp_rm.set_len(d_dim * n);
        }

        compute_corr_sym_par_into(&fp_rm, d_dim, n, &mut sym_scratch);
        let red = reduce_one_network(&sym_scratch, n, &ind, &obs_prep);
        net_outs_vec.push(red);
    }
    drop(sym_scratch);
    drop(obs_prep);
    drop(stocks);

    let net_outs: [Vec<[f32; NET_OUT_COLS]>; N_FP] = net_outs_vec
        .try_into()
        .map_err(|_| crate::genedp_common::invalid("net_outs length mismatch"))?;
    let cons_out = compute_multi_fp_consensus(&net_outs, n);

    // =========================================================================
    // 6. 横截面四模式扩展（raw, zsc, res_sz, res_ind）-> 6,620 × 4 = 26,480 列
    // =========================================================================
    // 并行首触组装列主序基础矩阵 [N_BASE × n]
    let mut base_col_major: Vec<f32> = Vec::with_capacity(N_BASE * n);
    {
        let spare = &mut base_col_major.spare_capacity_mut()[..N_BASE * n];
        spare.par_chunks_mut(n).enumerate().for_each(|(c, dst)| {
            if c < N_P1_BASE {
                for i in 0..n {
                    dst[i].write(p1_flat[i * N_P1_BASE + c]);
                }
            } else if c < N_P1_BASE + N_FP * NET_OUT_COLS {
                let rel = c - N_P1_BASE;
                let f = rel / NET_OUT_COLS;
                let lc = rel % NET_OUT_COLS;
                let net_f = &net_outs[f];
                for i in 0..n {
                    dst[i].write(net_f[i][lc]);
                }
            } else {
                let lc = c - (N_P1_BASE + N_FP * NET_OUT_COLS);
                for i in 0..n {
                    dst[i].write(cons_out[i][lc]);
                }
            }
        });
    }
    unsafe {
        base_col_major.set_len(N_BASE * n);
    }
    drop(p1_flat);
    drop(net_outs);
    drop(cons_out);

    let fwl_cache = FwlFullCache::new(&ind, &ctrl3);

    // 并行首触单块扁平输出矩阵 [n × N_FACTORS] + 512 列分块 FWL & 转置（无常驻 TLS）
    const BLK_COLS: usize = 512;
    let blk_total = BLK_COLS * 3 * n;
    let mut blk_cs: Vec<f32> = Vec::with_capacity(blk_total);
    {
        let spare = &mut blk_cs.spare_capacity_mut()[..blk_total];
        spare.par_chunks_mut(65536).for_each(|c| {
            for slot in c {
                slot.write(f32::NAN);
            }
        });
    }
    unsafe {
        blk_cs.set_len(blk_total);
    }

    let mut flat_out: Vec<f32> = Vec::with_capacity(n * N_FACTORS);
    {
        let flat_spare = &mut flat_out.spare_capacity_mut()[..n * N_FACTORS];
        let mut c0 = 0usize;
        while c0 < N_BASE {
            let c1 = (c0 + BLK_COLS).min(N_BASE);
            let cnt = c1 - c0;

            blk_cs[..cnt * 3 * n]
                .par_chunks_mut(3 * n)
                .enumerate()
                .for_each_init(
                    || FwlScratch::new(n),
                    |sc, (lc, dst3)| {
                        let c = c0 + lc;
                        let raw_c = &base_col_major[c * n..(c + 1) * n];
                        let (zsc, rest) = dst3.split_at_mut(n);
                        let (rsz, rind) = rest.split_at_mut(n);
                        compute_cs_variants_fast(raw_c, &ctrl3, &fwl_cache, sc, zsc, rsz, rind);
                    },
                );

            let blk_ref = &blk_cs[..cnt * 3 * n];
            let base_ref = &base_col_major[c0 * n..c1 * n];
            flat_spare
                .par_chunks_mut(N_FACTORS)
                .enumerate()
                .for_each(|(i, row)| {
                    let dst = &mut row[c0 * 4..c1 * 4];
                    for lc in 0..cnt {
                        let o = lc * 4;
                        let cs_off = lc * 3 * n + i;
                        dst[o].write(base_ref[lc * n + i]);
                        dst[o + 1].write(blk_ref[cs_off]);
                        dst[o + 2].write(blk_ref[cs_off + n]);
                        dst[o + 3].write(blk_ref[cs_off + 2 * n]);
                    }
                });
            c0 = c1;
        }
    }
    unsafe {
        flat_out.set_len(n * N_FACTORS);
    }

    Ok((codes, flat_out))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` 列。
#[pyfunction]
pub fn py_huff6_forest(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_huff6_forest_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_huff6_forest_names() -> Vec<String> {
    huff6_forest_names()
}
