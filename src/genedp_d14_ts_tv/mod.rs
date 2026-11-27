//! 基因动态规划 · 方向 14「转换与颠换」：同类加码替换（转换）vs 跨类买卖反转替换（颠换）+ dN/dS 演化计分体系。
//! 由沙箱 `sandbox_genedp_d14_ts_tv` 极限压速版无损同步（全市场 22,464 列，计算结果逐位一致）：
//! - 统一通过 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes}` 单趟 AVX2 切列列裁剪解析；
//! - `StockDayBank` 预触页连续仓库 + 2N 交错无锁派发；
//! - 13 组扁平并行共识（20 KB L1 栈投票，零堆分配，共识主体放堆上避免大栈帧）；
//! - AVX-512VL 16 股 × 4/3 档 κ 锁步 `i16` 带状仿射空位 Kimura DP 引擎（含非 AVX-512 标量安全回退）；
//! - 72 块无伪共享并行横截面行业排名与市值十档超额。
//!
//! 依赖前一日（t-1）Level2 数据及前一日流通市值（严格零前视），不落盘任何中间结果：
//! - 3 时段（all / pm / tail）× 3 流（t1 / t2 / v1）× 6 字母表（bs8 / cxl8 / codon12 / ord8 / ob8 / mom8）× 4 场景（ampm / d2d / ind / adj）× 56 特征 = 12,096 列
//! - 三时段差（pm_m_all / tail_m_all / tail_m_pm）× 72 单元 × 32 特征 = 6,912 列
//! - 申万一级行业组内百分位排名（ind_rk）与前日流通市值十档组内中位数超额（cap_ex）= 2,304 列
//! - 跨日演化差（d1_，当日 - 前一日同口径特征）= 1,152 列
//! - 合计 22,464 列（其中含撤单 cxl8 列 3,744 列，缺失撤单期按沪 20211105 / 深 20160104 门禁写 NaN）。

pub mod dp;
pub mod encode;
pub mod reader;

use dp::{
    compute_adjacent_segments_batch16, compute_d1_pair_batch16, compute_pair_batch16,
    unit_feat_names, AlphaSpec, BatchDpScratch, PairInput, SeqInput, MAX_SYM, N_UNIT_FEATS,
};
use encode::{
    cxl_available_on, is_cxl_alpha, release_tls_encode_bufs, StockDayBank, ALPHA_K, ALPHA_NAMES,
    HALF_SPLIT, N_ALPHAS, N_STREAMS, N_WINS, STREAM_LENS, STREAM_NAMES, WIN_NAMES,
};
use hdf5_metno as hdf5;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const N_SCENES: usize = 4;
const SCENE_NAMES: [&str; N_SCENES] = ["ampm", "d2d", "ind", "adj"];

const UNITS_PER_WIN: usize = N_STREAMS * N_ALPHAS * N_SCENES; // 3 * 6 * 4 = 72
const FEATS_PER_WIN: usize = UNITS_PER_WIN * N_UNIT_FEATS; // 72 * 56 = 4,032
const N_BASE_FEATS: usize = N_WINS * FEATS_PER_WIN; // 3 * 4,032 = 12,096

const DIFF32_IDX: [usize; 32] = [
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, // k4 全部 10 项
    1, 2, 3, 7, // k1 代表 4 项
    31, 32, 33, 37, // k8 代表 4 项
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 54, 55, // B 组 14 项
];
const WIN_DIFF_PAIRS: [(&str, usize, usize); 3] = [
    ("pm_m_all", 1, 0),
    ("tail_m_all", 2, 0),
    ("tail_m_pm", 2, 1),
];
const N_DIFF_FEATS: usize = 3 * UNITS_PER_WIN * DIFF32_IDX.len(); // 3 * 72 * 32 = 6,912

const GRP_WINS: [usize; 2] = [0, 1]; // all, pm
const GRP_STREAMS: [usize; 2] = [0, 2]; // t1, v1
const GRP12_IDX: [usize; 12] = [20, 21, 22, 23, 24, 25, 26, 27, 42, 46, 50, 55];
const N_GRP_FEATS: usize =
    GRP_WINS.len() * GRP_STREAMS.len() * N_ALPHAS * N_SCENES * GRP12_IDX.len() * 2; // 2,304

const D1_SCENES: [usize; 3] = [0, 2, 3]; // ampm, ind, adj（不涉 t-2，零前视自包含）
const D1_16_IDX: [usize; 16] = [
    20, 21, 22, 23, 24, 25, 26, 27, 28, 42, 43, 46, 48, 50, 51, 55,
];
const N_D1_FEATS: usize =
    GRP_WINS.len() * GRP_STREAMS.len() * N_ALPHAS * D1_SCENES.len() * D1_16_IDX.len(); // 1,152

pub const N_FACTORS: usize = N_BASE_FEATS + N_DIFF_FEATS + N_GRP_FEATS + N_D1_FEATS; // 22,464
const _: () = assert!(N_FACTORS == 22_464);

/// 读取日频 H5 单行（取 <= target_date 的最近一行）并按 codes 对齐
fn read_h5_aligned_row(
    sub: &str,
    field: &str,
    target_date: i64,
    codes: &[String],
) -> std::io::Result<Vec<f64>> {
    let cal_path = crate::genedp_common::vars_file(&format!("{sub}/calendar_map.csv"));
    let cal_txt = std::fs::read_to_string(&cal_path)
        .map_err(|e| crate::genedp_common::invalid(format!("calendar_map 读取失败 {cal_path}: {e}")))?;
    let dates: Vec<i64> = cal_txt
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let r = dates.partition_point(|&d| d <= target_date);
    if r == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "{sub}/{field}.h5 无 <= {target_date} 的行"
        )));
    }
    let sym_path = crate::genedp_common::vars_file(&format!("{sub}/symbol_map.csv"));
    let sym_txt = std::fs::read_to_string(&sym_path)
        .map_err(|e| crate::genedp_common::invalid(format!("symbol_map 读取失败 {sym_path}: {e}")))?;
    let mut pos_map: HashMap<String, usize> = HashMap::with_capacity(6500); // 只做查找，不遍历
    for line in sym_txt.lines().skip(1) {
        let mut it = line.split(',');
        let c = it.next().unwrap_or("").trim();
        let p = it.next().unwrap_or("").trim();
        if !c.is_empty() {
            if let Ok(idx) = p.parse::<usize>() {
                pos_map.insert(format!("{c:0>6}"), idx);
            }
        }
    }
    let h5_path = crate::genedp_common::vars_file(&format!("{sub}/{field}.h5"));
    let file = hdf5::File::open(&h5_path)
        .map_err(|e| crate::genedp_common::invalid(format!("打开 {h5_path} 失败: {e}")))?;
    let ds = file
        .dataset("data")
        .map_err(|e| crate::genedp_common::invalid(format!("读取 dataset data 失败: {e}")))?;
    let ncol = ds.shape()[1];
    let row: ndarray::Array1<f64> = ds
        .read_slice_1d(ndarray::s![r - 1, ..])
        .map_err(|e| crate::genedp_common::invalid(format!("切片读取失败: {e}")))?;
    Ok(codes
        .iter()
        .map(|c| match pos_map.get(c) {
            Some(&idx) if idx < ncol => row[idx],
            _ => f64::NAN,
        })
        .collect())
}

#[derive(Clone, Default)]
struct ConsensusSeq {
    letters: [Vec<u8>; N_ALPHAS],
    pheno: Vec<u8>,
    vol: Vec<f64>,
}

const CONS_TOTAL_SLOTS: usize = N_WINS * N_STREAMS * 32;

#[inline]
fn cons_index(wi: usize, si: usize, g: usize) -> usize {
    (wi * N_STREAMS + si) * 32 + g
}

/// 单层扁平并行构建全部 13 组行业共识序列（9 组 cur + 4 组 prev），
/// 每任务逐位点在 ~21 KB 栈上完成投票（100% L1 缓存、零堆分配、与原版逐位一致），
/// 共识结果以扁平 `Vec<ConsensusSeq>` 存于堆上，保证函数栈帧严格 < 64 KB。
fn build_all_consensus_parallel(
    cur_bank: &StockDayBank,
    prev_bank: &StockDayBank,
    ind_ids: &[usize],
    weights: &[f64],
) -> (Vec<ConsensusSeq>, Vec<ConsensusSeq>) {
    let cons_jobs: [(bool, usize, usize); 13] = [
        (false, 0, 0),
        (false, 0, 1),
        (false, 0, 2),
        (false, 1, 0),
        (false, 1, 1),
        (false, 1, 2),
        (false, 2, 0),
        (false, 2, 1),
        (false, 2, 2),
        (true, 0, 0),
        (true, 0, 2),
        (true, 1, 0),
        (true, 1, 2),
    ];

    let mut cons_cur: Vec<ConsensusSeq> = (0..CONS_TOTAL_SLOTS)
        .map(|_| ConsensusSeq::default())
        .collect();
    let mut cons_prev: Vec<ConsensusSeq> = (0..CONS_TOTAL_SLOTS)
        .map(|_| ConsensusSeq::default())
        .collect();

    struct GroupMeta {
        is_prev: bool,
        wi: usize,
        si: usize,
        l: usize,
        active: Vec<(usize, usize, f64)>,
        use_g_arr: [usize; 32],
        tw_arr: [f64; 32],
    }

    // 预构建 13 组的有效股票列表与输出缓冲
    let metas: Vec<GroupMeta> = cons_jobs
        .par_iter()
        .map(|&(is_prev, wi, si)| {
            let bank = if is_prev { prev_bank } else { cur_bank };
            let l = STREAM_LENS[wi][si];
            let mut active = Vec::with_capacity(bank.len());
            let mut total_w = [0.0f64; 32];
            for idx in 0..bank.len() {
                if !bank.stream_valid(idx, wi, si) {
                    continue;
                }
                let w = weights[idx];
                let g = ind_ids[idx];
                total_w[0] += w;
                if g >= 1 && g <= 31 {
                    total_w[g] += w;
                }
                active.push((idx, g, w));
            }
            let mut use_g_arr = [0usize; 32];
            let mut tw_arr = [0.0f64; 32];
            for g in 0..32 {
                tw_arr[g] = if total_w[g] > 0.0 {
                    total_w[g]
                } else {
                    total_w[0]
                };
                use_g_arr[g] = if total_w[g] >= 3.0 { g } else { 0 };
            }
            GroupMeta {
                is_prev,
                wi,
                si,
                l,
                active,
                use_g_arr,
                tw_arr,
            }
        })
        .collect();

    #[derive(Clone, Copy)]
    struct GroupOutPtrs {
        letters: [[*mut u8; N_ALPHAS]; 32],
        pheno: [*mut u8; 32],
        vol: [*mut f64; 32],
    }
    unsafe impl Send for GroupOutPtrs {}
    unsafe impl Sync for GroupOutPtrs {}

    let mut out_ptrs: Vec<GroupOutPtrs> = Vec::with_capacity(13);
    for meta in &metas {
        let l = meta.l;
        let base_idx = cons_index(meta.wi, meta.si, 0);
        let dst = if meta.is_prev {
            &mut cons_prev[base_idx..base_idx + 32]
        } else {
            &mut cons_cur[base_idx..base_idx + 32]
        };
        for g in 0..32 {
            dst[g] = ConsensusSeq {
                letters: std::array::from_fn(|_| vec![0u8; l]),
                pheno: vec![2u8; l],
                vol: vec![1.0f64; l],
            };
        }
        out_ptrs.push(GroupOutPtrs {
            letters: std::array::from_fn(|g| {
                std::array::from_fn(|ai| dst[g].letters[ai].as_mut_ptr())
            }),
            pheno: std::array::from_fn(|g| dst[g].pheno.as_mut_ptr()),
            vol: std::array::from_fn(|g| dst[g].vol.as_mut_ptr()),
        });
    }

    // 扁平化为 (group_idx, pos_lo, pos_hi) 子任务（每任务 ~32 个位点，合计 ~130 任务，零嵌套 rayon）
    const POS_STEP: usize = 32;
    let mut flat_tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(160);
    for (gi, meta) in metas.iter().enumerate() {
        let mut p = 0usize;
        while p < meta.l {
            let p_hi = (p + POS_STEP).min(meta.l);
            flat_tasks.push((gi, p, p_hi));
            p = p_hi;
        }
    }

    flat_tasks.par_iter().for_each(|&(gi, pos_lo, pos_hi)| {
        let meta = &metas[gi];
        let bank = if meta.is_prev { prev_bank } else { cur_bank };
        let ptrs = out_ptrs[gi];
        let (wi, si) = (meta.wi, meta.si);

        // 单个位点的投票表仅 ~21 KB，放栈上 100% 驻留 L1 缓存、零堆分配
        let mut sym_votes = [[[0.0f64; MAX_SYM]; N_ALPHAS]; 32];
        let mut ph_votes = [[0.0f64; 4]; 32];
        let mut active_w = [0.0f64; 32];

        for pos in pos_lo..pos_hi {
            sym_votes.fill([[0.0f64; MAX_SYM]; N_ALPHAS]);
            ph_votes.fill([0.0f64; 4]);
            active_w.fill(0.0f64);

            for &(idx, g, w) in &meta.active {
                let ph = bank.pheno(idx, wi, si)[pos] as usize;
                let has_g = g >= 1 && g <= 31;
                if ph >= 1 && ph <= 3 {
                    ph_votes[0][ph] += w;
                    active_w[0] += w;
                    if has_g {
                        ph_votes[g][ph] += w;
                        active_w[g] += w;
                    }
                }
                for ai in 0..N_ALPHAS {
                    let s = bank.letters(idx, wi, si, ai)[pos] as usize;
                    if s > 0 && s < MAX_SYM {
                        sym_votes[0][ai][s] += w;
                        if has_g {
                            sym_votes[g][ai][s] += w;
                        }
                    }
                }
            }

            for g in 0..32 {
                let tw = meta.tw_arr[g];
                let use_g = meta.use_g_arr[g];
                unsafe {
                    *ptrs.vol[g].add(pos) = active_w[use_g].max(1.0);
                }
                let pv = &ph_votes[use_g];
                let mut best_p = 2u8;
                let mut best_pw = -1.0f64;
                for p in 1..4 {
                    if pv[p] > best_pw {
                        best_pw = pv[p];
                        best_p = p as u8;
                    }
                }
                unsafe {
                    *ptrs.pheno[g].add(pos) = if best_pw > 0.0 { best_p } else { 0 };
                }

                for ai in 0..N_ALPHAS {
                    let sv = &sym_votes[use_g][ai];
                    let k = ALPHA_K[ai];
                    let sum_nz: f64 = sv[1..(k + 1)].iter().sum();
                    let val = if tw > 0.0 && sum_nz < 0.20 * tw {
                        0u8
                    } else {
                        let mut best_s = 0u8;
                        let mut best_sw = 0.0f64;
                        for s in 1..(k + 1) {
                            if sv[s] > best_sw {
                                best_sw = sv[s];
                                best_s = s as u8;
                            }
                        }
                        best_s
                    };
                    unsafe {
                        *ptrs.letters[g][ai].add(pos) = val;
                    }
                }
            }
        }
    });

    (cons_cur, cons_prev)
}

/// 全部 22,464 个因子名，顺序与沙箱 100% 一致
pub fn genedp_d14_ts_tv_names() -> Vec<String> {
    let u_names = unit_feat_names();
    let mut names = Vec::with_capacity(N_FACTORS);

    // 1) 基础三时段因子: 3 * 3 * 6 * 4 * 56 = 12,096
    for wn in &WIN_NAMES {
        for sn in &STREAM_NAMES {
            for an in &ALPHA_NAMES {
                for cn in &SCENE_NAMES {
                    for un in &u_names {
                        names.push(format!("{wn}_{sn}_{an}_{cn}_{un}"));
                    }
                }
            }
        }
    }
    // 2) 三时段差因子: 3 * 72 * 32 = 6,912
    for &(dtag, _, _) in &WIN_DIFF_PAIRS {
        for sn in &STREAM_NAMES {
            for an in &ALPHA_NAMES {
                for cn in &SCENE_NAMES {
                    for &fidx in &DIFF32_IDX {
                        names.push(format!("{dtag}_{sn}_{an}_{cn}_{}", u_names[fidx]));
                    }
                }
            }
        }
    }
    // 3) 行业组内百分位排名与前日市值十档组内超额: 2 * 2 * 6 * 4 * 12 * 2 = 2,304
    for &wi in &GRP_WINS {
        for &si in &GRP_STREAMS {
            for an in &ALPHA_NAMES {
                for cn in &SCENE_NAMES {
                    for &fidx in &GRP12_IDX {
                        names.push(format!(
                            "{}_{}_{an}_{cn}_{}_ind_rk",
                            WIN_NAMES[wi], STREAM_NAMES[si], u_names[fidx]
                        ));
                        names.push(format!(
                            "{}_{}_{an}_{cn}_{}_cap_ex",
                            WIN_NAMES[wi], STREAM_NAMES[si], u_names[fidx]
                        ));
                    }
                }
            }
        }
    }
    // 4) 跨日演化差 d1_: 2 * 2 * 6 * 3 * 16 = 1,152
    for &wi in &GRP_WINS {
        for &si in &GRP_STREAMS {
            for an in &ALPHA_NAMES {
                for &ci in &D1_SCENES {
                    for &fidx in &D1_16_IDX {
                        names.push(format!(
                            "d1_{}_{}_{an}_{}_{}",
                            WIN_NAMES[wi], STREAM_NAMES[si], SCENE_NAMES[ci], u_names[fidx]
                        ));
                    }
                }
            }
        }
    }

    assert_eq!(names.len(), N_FACTORS);
    names
}

#[inline]
fn unit_offset(wi: usize, si: usize, ai: usize, ci: usize) -> usize {
    (((wi * N_STREAMS + si) * N_ALPHAS + ai) * N_SCENES + ci) * N_UNIT_FEATS
}

/// 16 只股票锁步批量计算 3 时段基础特征、三时段差及跨日演化差 d1_（AVX-512VL 16-lane × 4/3-κ 批量引擎）。
/// 调用方已将 `rows_chunk` 初始化为 `f32::NAN`。
#[allow(clippy::too_many_arguments)]
fn compute_batch16_base_and_d1(
    start: usize,
    b_len: usize,
    codes: &[String],
    date: i64,
    prev_date: i64,
    ind_ids: &[usize],
    cur_bank: &StockDayBank,
    prev_bank: &StockDayBank,
    cons_cur: &[ConsensusSeq],
    cons_prev: &[ConsensusSeq],
    specs: &[AlphaSpec; N_ALPHAS],
    ws: &mut BatchDpScratch,
    rows_chunk: &mut [f32],
) {
    debug_assert!(b_len <= 16);
    debug_assert_eq!(rows_chunk.len(), b_len * N_FACTORS);

    let mut cxl_cur_ok = [false; 16];
    let mut cxl_both_ok = [false; 16];
    for lane in 0..b_len {
        let idx = start + lane;
        let ok_c = cxl_available_on(&codes[idx], date);
        cxl_cur_ok[lane] = ok_c;
        cxl_both_ok[lane] = ok_c && cxl_available_on(&codes[idx], prev_date);
    }

    // ① 3 时段基础特征 (0..N_BASE_FEATS)
    for wi in 0..N_WINS {
        for si in 0..N_STREAMS {
            let l = STREAM_LENS[wi][si];
            let half = HALF_SPLIT[wi][si];

            for ai in 0..N_ALPHAS {
                let spec = &specs[ai];
                let need_cxl = is_cxl_alpha(ai);

                // Scene 0: ampm (后半段 A vs 前半段 B)
                let off0 = unit_offset(wi, si, ai, 0);
                let mut pair_in: [Option<PairInput<'_>>; 16] = std::array::from_fn(|_| None);
                for lane in 0..b_len {
                    let idx = start + lane;
                    if cur_bank.stream_valid(idx, wi, si) && (!need_cxl || cxl_cur_ok[lane]) {
                        let seq = cur_bank.letters(idx, wi, si, ai);
                        let ph = cur_bank.pheno(idx, wi, si);
                        let vol = cur_bank.vol(idx, wi, si);
                        let hpx = cur_bank.high_px_mask(idx, wi, si);
                        let hvol = cur_bank.high_vol_mask(idx, wi, si);
                        pair_in[lane] = Some(PairInput {
                            a: &seq[half..],
                            pa: &ph[half..],
                            va: &vol[half..],
                            hipx_a: &hpx[half..],
                            hivol_a: &hvol[half..],
                            b: &seq[..half],
                            pb: &ph[..half],
                            vb: &vol[..half],
                        });
                    }
                }
                compute_pair_batch16(
                    &pair_in[..b_len],
                    l - half,
                    half,
                    spec,
                    ws,
                    |lane, feats| {
                        let dst = lane * N_FACTORS + off0;
                        rows_chunk[dst..dst + N_UNIT_FEATS].copy_from_slice(feats);
                    },
                );

                // Scene 1: d2d (今天同段 A vs 昨天同段 B)
                let off1 = unit_offset(wi, si, ai, 1);
                let mut pair_in: [Option<PairInput<'_>>; 16] = std::array::from_fn(|_| None);
                for lane in 0..b_len {
                    let idx = start + lane;
                    if cur_bank.stream_valid(idx, wi, si)
                        && prev_bank.stream_valid(idx, wi, si)
                        && (!need_cxl || cxl_both_ok[lane])
                    {
                        pair_in[lane] = Some(PairInput {
                            a: cur_bank.letters(idx, wi, si, ai),
                            pa: cur_bank.pheno(idx, wi, si),
                            va: cur_bank.vol(idx, wi, si),
                            hipx_a: cur_bank.high_px_mask(idx, wi, si),
                            hivol_a: cur_bank.high_vol_mask(idx, wi, si),
                            b: prev_bank.letters(idx, wi, si, ai),
                            pb: prev_bank.pheno(idx, wi, si),
                            vb: prev_bank.vol(idx, wi, si),
                        });
                    }
                }
                compute_pair_batch16(&pair_in[..b_len], l, l, spec, ws, |lane, feats| {
                    let dst = lane * N_FACTORS + off1;
                    rows_chunk[dst..dst + N_UNIT_FEATS].copy_from_slice(feats);
                });

                // Scene 2: ind (个股当日 A vs 申万一级行业共识 B)
                let off2 = unit_offset(wi, si, ai, 2);
                let mut pair_in: [Option<PairInput<'_>>; 16] = std::array::from_fn(|_| None);
                for lane in 0..b_len {
                    let idx = start + lane;
                    if cur_bank.stream_valid(idx, wi, si) && (!need_cxl || cxl_cur_ok[lane]) {
                        let cons = &cons_cur[cons_index(wi, si, ind_ids[idx])];
                        pair_in[lane] = Some(PairInput {
                            a: cur_bank.letters(idx, wi, si, ai),
                            pa: cur_bank.pheno(idx, wi, si),
                            va: cur_bank.vol(idx, wi, si),
                            hipx_a: cur_bank.high_px_mask(idx, wi, si),
                            hivol_a: cur_bank.high_vol_mask(idx, wi, si),
                            b: &cons.letters[ai],
                            pb: &cons.pheno,
                            vb: &cons.vol,
                        });
                    }
                }
                compute_pair_batch16(&pair_in[..b_len], l, l, spec, ws, |lane, feats| {
                    let dst = lane * N_FACTORS + off2;
                    rows_chunk[dst..dst + N_UNIT_FEATS].copy_from_slice(feats);
                });

                // Scene 3: adj (日内相邻战术片段递进自对齐)
                let off3 = unit_offset(wi, si, ai, 3);
                let mut seq_in: [Option<SeqInput<'_>>; 16] = std::array::from_fn(|_| None);
                for lane in 0..b_len {
                    let idx = start + lane;
                    if cur_bank.stream_valid(idx, wi, si) && (!need_cxl || cxl_cur_ok[lane]) {
                        seq_in[lane] = Some(SeqInput {
                            seq: cur_bank.letters(idx, wi, si, ai),
                            pheno: cur_bank.pheno(idx, wi, si),
                            vol: cur_bank.vol(idx, wi, si),
                            hipx: cur_bank.high_px_mask(idx, wi, si),
                            hivol: cur_bank.high_vol_mask(idx, wi, si),
                        });
                    }
                }
                compute_adjacent_segments_batch16::<true>(
                    &seq_in[..b_len],
                    l,
                    spec,
                    ws,
                    |lane, feats| {
                        let dst = lane * N_FACTORS + off3;
                        rows_chunk[dst..dst + N_UNIT_FEATS].copy_from_slice(feats);
                    },
                );
            }
        }
    }

    // ② 三时段差特征 (N_BASE_FEATS .. N_BASE_FEATS + N_DIFF_FEATS)
    for lane in 0..b_len {
        let row = &mut rows_chunk[lane * N_FACTORS..(lane + 1) * N_FACTORS];
        let mut ptr = N_BASE_FEATS;
        for &(_, w_a, w_b) in &WIN_DIFF_PAIRS {
            for si in 0..N_STREAMS {
                for ai in 0..N_ALPHAS {
                    for ci in 0..N_SCENES {
                        let oa = unit_offset(w_a, si, ai, ci);
                        let ob = unit_offset(w_b, si, ai, ci);
                        for &fidx in &DIFF32_IDX {
                            let va = row[oa + fidx];
                            let vb = row[ob + fidx];
                            if va.is_finite() && vb.is_finite() {
                                row[ptr] = va - vb;
                            }
                            ptr += 1;
                        }
                    }
                }
            }
        }
        debug_assert_eq!(ptr, N_BASE_FEATS + N_DIFF_FEATS);
    }

    // ④ 跨日演化差 d1_（仅计算 3 个 κ: k1/k4/k8，且当今日该流无效时直接跳过昨日计算）
    let mut d1_col = N_BASE_FEATS + N_DIFF_FEATS + N_GRP_FEATS;
    for &wi in &GRP_WINS {
        for &si in &GRP_STREAMS {
            let l = STREAM_LENS[wi][si];
            let half = HALF_SPLIT[wi][si];

            for ai in 0..N_ALPHAS {
                let spec = &specs[ai];
                let need_cxl = is_cxl_alpha(ai);

                for &ci in &D1_SCENES {
                    let cur_off = unit_offset(wi, si, ai, ci);
                    let dst_d1 = d1_col;
                    d1_col += D1_16_IDX.len();

                    match ci {
                        0 => {
                            let mut pair_in: [Option<PairInput<'_>>; 16] =
                                std::array::from_fn(|_| None);
                            for lane in 0..b_len {
                                let idx = start + lane;
                                if cur_bank.stream_valid(idx, wi, si)
                                    && prev_bank.stream_valid(idx, wi, si)
                                    && (!need_cxl || cxl_both_ok[lane])
                                {
                                    let seq_p = prev_bank.letters(idx, wi, si, ai);
                                    let ph_p = prev_bank.pheno(idx, wi, si);
                                    let vol_p = prev_bank.vol(idx, wi, si);
                                    let hpx_p = prev_bank.high_px_mask(idx, wi, si);
                                    let hvol_p = prev_bank.high_vol_mask(idx, wi, si);
                                    pair_in[lane] = Some(PairInput {
                                        a: &seq_p[half..],
                                        pa: &ph_p[half..],
                                        va: &vol_p[half..],
                                        hipx_a: &hpx_p[half..],
                                        hivol_a: &hvol_p[half..],
                                        b: &seq_p[..half],
                                        pb: &ph_p[..half],
                                        vb: &vol_p[..half],
                                    });
                                }
                            }
                            compute_d1_pair_batch16(
                                &pair_in[..b_len],
                                l - half,
                                half,
                                spec,
                                ws,
                                |lane, tmp_prev| {
                                    let rb = lane * N_FACTORS;
                                    for (k, &fidx) in D1_16_IDX.iter().enumerate() {
                                        let vc = rows_chunk[rb + cur_off + fidx];
                                        let vp = tmp_prev[fidx];
                                        if vc.is_finite() && vp.is_finite() {
                                            rows_chunk[rb + dst_d1 + k] = vc - vp;
                                        }
                                    }
                                },
                            );
                        }
                        2 => {
                            let mut pair_in: [Option<PairInput<'_>>; 16] =
                                std::array::from_fn(|_| None);
                            for lane in 0..b_len {
                                let idx = start + lane;
                                if cur_bank.stream_valid(idx, wi, si)
                                    && prev_bank.stream_valid(idx, wi, si)
                                    && (!need_cxl || cxl_both_ok[lane])
                                {
                                    let cons_p = &cons_prev[cons_index(wi, si, ind_ids[idx])];
                                    pair_in[lane] = Some(PairInput {
                                        a: prev_bank.letters(idx, wi, si, ai),
                                        pa: prev_bank.pheno(idx, wi, si),
                                        va: prev_bank.vol(idx, wi, si),
                                        hipx_a: prev_bank.high_px_mask(idx, wi, si),
                                        hivol_a: prev_bank.high_vol_mask(idx, wi, si),
                                        b: &cons_p.letters[ai],
                                        pb: &cons_p.pheno,
                                        vb: &cons_p.vol,
                                    });
                                }
                            }
                            compute_d1_pair_batch16(
                                &pair_in[..b_len],
                                l,
                                l,
                                spec,
                                ws,
                                |lane, tmp_prev| {
                                    let rb = lane * N_FACTORS;
                                    for (k, &fidx) in D1_16_IDX.iter().enumerate() {
                                        let vc = rows_chunk[rb + cur_off + fidx];
                                        let vp = tmp_prev[fidx];
                                        if vc.is_finite() && vp.is_finite() {
                                            rows_chunk[rb + dst_d1 + k] = vc - vp;
                                        }
                                    }
                                },
                            );
                        }
                        _ => {
                            let mut seq_in: [Option<SeqInput<'_>>; 16] =
                                std::array::from_fn(|_| None);
                            for lane in 0..b_len {
                                let idx = start + lane;
                                if cur_bank.stream_valid(idx, wi, si)
                                    && prev_bank.stream_valid(idx, wi, si)
                                    && (!need_cxl || cxl_both_ok[lane])
                                {
                                    seq_in[lane] = Some(SeqInput {
                                        seq: prev_bank.letters(idx, wi, si, ai),
                                        pheno: prev_bank.pheno(idx, wi, si),
                                        vol: prev_bank.vol(idx, wi, si),
                                        hipx: prev_bank.high_px_mask(idx, wi, si),
                                        hivol: prev_bank.high_vol_mask(idx, wi, si),
                                    });
                                }
                            }
                            compute_adjacent_segments_batch16::<false>(
                                &seq_in[..b_len],
                                l,
                                spec,
                                ws,
                                |lane, tmp_prev| {
                                    let rb = lane * N_FACTORS;
                                    for (k, &fidx) in D1_16_IDX.iter().enumerate() {
                                        let vc = rows_chunk[rb + cur_off + fidx];
                                        let vp = tmp_prev[fidx];
                                        if vc.is_finite() && vp.is_finite() {
                                            rows_chunk[rb + dst_d1 + k] = vc - vp;
                                        }
                                    }
                                },
                            );
                        }
                    }
                }
            }
        }
    }
    debug_assert_eq!(d1_col, N_FACTORS);
}

#[derive(Clone, Copy)]
struct SyncMutF32(*mut f32);
unsafe impl Send for SyncMutF32 {}
unsafe impl Sync for SyncMutF32 {}
impl SyncMutF32 {
    #[inline]
    fn as_ptr(self) -> *mut f32 {
        self.0
    }
}

/// 在行优先展平矩阵上并行完成申万一级行业内百分位排名 `ind_rk` 与前日流通市值十档组内中位数超额 `cap_ex`。
/// 按 16 源列（32 输出列 = 128 字节 = 2 个 cache line，共 72 块）分块并行，彻底消除伪共享与额外内存分配。
fn fill_cross_section_group_transforms(
    mat: &mut [f32],
    n_stocks: usize,
    ind_ids: &[usize],
    cap_deciles: &[usize], // 0=无市值, 1..=10 为前日流通市值十档
) {
    let mut ind_members: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    let mut cap_members: [Vec<usize>; 11] = std::array::from_fn(|_| Vec::new());
    for i in 0..n_stocks {
        let g = ind_ids[i];
        if g >= 1 && g <= 31 {
            ind_members[g].push(i);
        }
        let d = cap_deciles[i];
        if d >= 1 && d <= 10 {
            cap_members[d].push(i);
        }
    }

    let mut jobs: Vec<(usize, usize, usize)> = Vec::with_capacity(N_GRP_FEATS / 2);
    let mut grp_col_offset = N_BASE_FEATS + N_DIFF_FEATS;
    for &wi in &GRP_WINS {
        for &si in &GRP_STREAMS {
            for ai in 0..N_ALPHAS {
                for ci in 0..N_SCENES {
                    let src_base = unit_offset(wi, si, ai, ci);
                    for &fidx in &GRP12_IDX {
                        jobs.push((src_base + fidx, grp_col_offset, grp_col_offset + 1));
                        grp_col_offset += 2;
                    }
                }
            }
        }
    }
    assert_eq!(grp_col_offset, N_BASE_FEATS + N_DIFF_FEATS + N_GRP_FEATS);

    let base_ptr = SyncMutF32(mat.as_mut_ptr());
    // 每 16 个 job 对应连续 32 个 f32 输出列（128 字节对齐，零 cache-line 伪共享）
    jobs.par_chunks(16).for_each(|chunk| {
        let mut pairs_buf: Vec<(f32, usize)> = Vec::with_capacity(512);
        let mut vals_buf: Vec<f32> = Vec::with_capacity(600);
        let ptr = base_ptr.as_ptr();

        for &(src_col, dst_ind, dst_cap) in chunk {
            // 1) 行业内百分位排名 [0, 1]（平局取平均秩）
            for g in 1..32 {
                pairs_buf.clear();
                for &idx in &ind_members[g] {
                    let v = unsafe { *ptr.add(idx * N_FACTORS + src_col) };
                    if v.is_finite() {
                        pairs_buf.push((v, idx));
                    }
                }
                let m = pairs_buf.len();
                if m < 5 {
                    continue;
                }
                pairs_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let denom = (m - 1) as f32;
                let mut p = 0usize;
                while p < m {
                    let mut q = p;
                    while q + 1 < m && pairs_buf[q + 1].0 == pairs_buf[p].0 {
                        q += 1;
                    }
                    let avg_rk = ((p + q) as f32 * 0.5) / denom;
                    for t in p..(q + 1) {
                        let idx = pairs_buf[t].1;
                        unsafe { *ptr.add(idx * N_FACTORS + dst_ind) = avg_rk };
                    }
                    p = q + 1;
                }
            }

            // 2) 前日流通市值十档组内去中位数超额
            for d in 1..11 {
                vals_buf.clear();
                for &idx in &cap_members[d] {
                    let v = unsafe { *ptr.add(idx * N_FACTORS + src_col) };
                    if v.is_finite() {
                        vals_buf.push(v);
                    }
                }
                let m = vals_buf.len();
                if m < 10 {
                    continue;
                }
                let mid = m / 2;
                let (_, med_ref, _) =
                    vals_buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                let med = *med_ref;
                for &idx in &cap_members[d] {
                    let v = unsafe { *ptr.add(idx * N_FACTORS + src_col) };
                    if v.is_finite() {
                        unsafe { *ptr.add(idx * N_FACTORS + dst_cap) = v - med };
                    }
                }
            }
        }
    });
}

fn compute_cap_deciles(prev_mv: &[f64]) -> Vec<usize> {
    let n = prev_mv.len();
    let mut valid: Vec<(f64, usize)> = prev_mv
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite() && v > 0.0)
        .map(|(i, &v)| (v, i))
        .collect();
    valid.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out = vec![0usize; n];
    let m = valid.len();
    if m == 0 {
        return out;
    }
    for (rk, &(_, idx)) in valid.iter().enumerate() {
        out[idx] = ((rk * 10) / m).min(9) + 1; // 1..=10
    }
    out
}

type DayCacheKey = (String, u64, i64);
type DayCacheVal = Arc<(Vec<String>, StockDayBank)>;
type DayCacheSlot = Option<(DayCacheKey, DayCacheVal)>;

/// 进程内有界 1 日滚动内存缓存（键 = `(level2_root, whitelist_hash, date)`）。
/// 配合 `factor_pipeline` 升序成块派发，连续交易日复用昨日已算好的 `StockDayBank` 省去 50% Level2 读盘与编码。
/// 单条容量约 ~42.4 KB/股（5,100 股 ≈ 206 MiB，5,500 股 ≈ 222 MiB），写入新日时直接覆盖释放旧日。
fn day_bank_cache() -> &'static Mutex<DayCacheSlot> {
    static CACHE: OnceLock<Mutex<DayCacheSlot>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn get_cached_day_bank(key: &DayCacheKey) -> Option<DayCacheVal> {
    if crate::genedp_common::day_cache_disabled() {
        return None;
    }
    let guard = day_bank_cache().lock().ok()?;
    match &*guard {
        Some((k, v)) if k == key => Some(Arc::clone(v)),
        _ => None,
    }
}

fn put_cached_day_bank(key: DayCacheKey, val: DayCacheVal) {
    if crate::genedp_common::day_cache_disabled() {
        return;
    }
    if let Ok(mut guard) = day_bank_cache().lock() {
        *guard = Some((key, val));
    }
}

/// 核对昨日作为当日编码时的撤单门禁与今日所需昨日撤单门禁是否完全一致。
/// `cxl_available_on(code, d)` 对所有市场板块随日期单调非降，故只要 `prev_date < date` 即恒成立；
/// 显式逐股核对可保证即使未来门禁变化也绝不误复用。
#[inline]
fn prev_cxl_cache_compatible(code: &str, date: i64, prev_date: i64) -> bool {
    let as_cur_on_prev = cxl_available_on(code, prev_date);
    let as_prev_for_cur = cxl_available_on(code, date) && as_cur_on_prev;
    as_cur_on_prev == as_prev_for_cur
}

enum PrevBank {
    Borrowed(DayCacheVal),
    Owned(StockDayBank),
}

impl PrevBank {
    #[inline]
    fn as_bank(&self) -> &StockDayBank {
        match self {
            PrevBank::Borrowed(arc) => &arc.1,
            PrevBank::Owned(bank) => bank,
        }
    }
}

/// 核心唯一真相源：读当日与前一日全市场 Level2、申万一级行业与前日流通市值 → 编码 → 共识 → DP 特征 → 组内变换。
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平、每股 `N_FACTORS = 22,464` 列。使用当前 rayon 线程池并行。
pub fn compute_genedp_d14_ts_tv_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let prev_date = crate::genedp_common::prev_level2_date(date).ok_or_else(|| {
        crate::genedp_common::invalid(format!(
            "{date} 之前没有 Level2 数据目录，无法计算跨日转换/颠换特征"
        ))
    })?;
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, wl_hash) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "date={date} 在白名单内无任何股票文件"
        )));
    }

    // 读取申万一级行业（当日）与前一日流通市值（严格 <= prev_date，零前视）
    let ind_raw = read_h5_aligned_row("SzBa", "industry", date, &codes)?;
    let prev_mv = read_h5_aligned_row("DailyDerived", "S_DQ_MV", prev_date, &codes)?;

    let ind_ids: Vec<usize> = ind_raw
        .iter()
        .map(|&v| {
            if v.is_finite() && (1.0..=31.0).contains(&v) {
                v.round() as usize
            } else {
                0
            }
        })
        .collect();
    let weights: Vec<f64> = prev_mv
        .iter()
        .map(|&v| {
            if v.is_finite() && v > 0.0 {
                (v + 1.0).ln()
            } else {
                1.0
            }
        })
        .collect();
    let cap_deciles = compute_cap_deciles(&prev_mv);

    // 尝试命中进程内 1 日滚动缓存（键 = (root, wl_hash, prev_date)）
    let n_codes = codes.len();
    let n_workers = rayon::current_num_threads();
    let mut cur_days = StockDayBank::new(n_codes);
    let cur_writer = cur_days.writer();

    let prev_cache_key = (root.clone(), wl_hash, prev_date);
    let prev_days: PrevBank = if let Some(cached_prev) = get_cached_day_bank(&prev_cache_key) {
        let cached_codes = &cached_prev.0;
        let can_zero_copy = cached_codes == &codes
            && codes
                .iter()
                .all(|c| prev_cxl_cache_compatible(c, date, prev_date));

        if can_zero_copy {
            // 极速快路径：零拷贝直接借用昨日 StockDayBank，仅并行读算当日 n_codes 只股票
            let cursor = AtomicUsize::new(0);
            (0..n_workers).into_par_iter().for_each(|_| {
                let cw = cur_writer;
                loop {
                    let idx = cursor.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_codes {
                        break;
                    }
                    let c = &codes[idx];
                    let allow_cxl = cxl_available_on(c, date);
                    unsafe {
                        cw.write_stock(idx, c, date, allow_cxl, false);
                    }
                }
            });
            PrevBank::Borrowed(cached_prev)
        } else {
            // 对齐路径：按升序 codes 二分映射拷贝命中槽位，仅对极少数未命中或门禁差异股回退读盘
            let mut prev_bank = StockDayBank::new(n_codes);
            let prev_writer = prev_bank.writer();
            let mut missing_prev: Vec<usize> = Vec::new();
            let mut map_src: Vec<Option<usize>> = Vec::with_capacity(n_codes);
            for (idx, c) in codes.iter().enumerate() {
                if prev_cxl_cache_compatible(c, date, prev_date) {
                    if let Ok(src_idx) = cached_codes.binary_search(c) {
                        map_src.push(Some(src_idx));
                        continue;
                    }
                }
                map_src.push(None);
                missing_prev.push(idx);
            }

            // 并行整槽内存拷贝已命中的昨日股票
            (0..n_codes).into_par_iter().for_each(|idx| {
                if let Some(src_idx) = map_src[idx] {
                    unsafe {
                        prev_writer.copy_slot_from(idx, &cached_prev.1, src_idx);
                    }
                }
            });
            drop(cached_prev);

            // 动态负载均衡派发：当日全部 n_codes + 极少数昨日未命中股
            let total_io = n_codes + missing_prev.len();
            let cursor = AtomicUsize::new(0);
            (0..n_workers).into_par_iter().for_each(|_| {
                let cw = cur_writer;
                let pw = prev_writer;
                loop {
                    let pos = cursor.fetch_add(1, Ordering::Relaxed);
                    if pos >= total_io {
                        break;
                    }
                    if pos < n_codes {
                        let idx = pos;
                        let c = &codes[idx];
                        let allow_cxl = cxl_available_on(c, date);
                        unsafe {
                            cw.write_stock(idx, c, date, allow_cxl, false);
                        }
                    } else {
                        let idx = missing_prev[pos - n_codes];
                        let c = &codes[idx];
                        let allow_cxl =
                            cxl_available_on(c, date) && cxl_available_on(c, prev_date);
                        unsafe {
                            pw.write_stock(idx, c, prev_date, allow_cxl, true);
                        }
                    }
                }
            });
            PrevBank::Owned(prev_bank)
        }
    } else {
        // 冷读路径（首日或禁用缓存）：2N 交错无锁派发同时读取当日与前一日全市场 Level2
        let total_tasks = 2 * n_codes;
        let mut prev_bank = StockDayBank::new(n_codes);
        let prev_writer = prev_bank.writer();
        let cursor = AtomicUsize::new(0);

        (0..n_workers).into_par_iter().for_each(|_| {
            let cw = cur_writer;
            let pw = prev_writer;
            loop {
                let pos = cursor.fetch_add(1, Ordering::Relaxed);
                if pos >= total_tasks {
                    break;
                }
                let idx = pos >> 1;
                let is_prev = (pos & 1) == 1;
                let c = &codes[idx];
                let d = if is_prev { prev_date } else { date };
                let allow_cxl = if is_prev {
                    cxl_available_on(c, date) && cxl_available_on(c, prev_date)
                } else {
                    cxl_available_on(c, date)
                };
                unsafe {
                    if is_prev {
                        pw.write_stock(idx, c, d, allow_cxl, true);
                    } else {
                        cw.write_stock(idx, c, d, allow_cxl, false);
                    }
                }
            }
        });
        PrevBank::Owned(prev_bank)
    };

    // 构建当日全部 9 组 + 前一日仅 d1_ 所需的 4 组申万一级行业共识序列（单层扁平并行 + 21KB 栈 L1 投票）
    let prev_ref = prev_days.as_bank();
    let (cons_cur, cons_prev) =
        build_all_consensus_parallel(&cur_days, prev_ref, &ind_ids, &weights);

    // 释放编码大 TLS 缓冲，降低后续 DP 阶段与长驻 worker 峰值 RSS
    rayon::broadcast(|_| {
        release_tls_encode_bufs();
    });

    // 并行执行全市场 4 场景 × 4/3 档 κ AVX-512VL 16-lane 锁步批量动态规划比对与特征提取
    let specs: [AlphaSpec; N_ALPHAS] = std::array::from_fn(|ai| AlphaSpec::new(ALPHA_K[ai]));
    let total_elems = n_codes * N_FACTORS;
    let mut mat: Vec<f32> = Vec::with_capacity(total_elems);
    mat.spare_capacity_mut()[..total_elems]
        .par_chunks_mut(16 * N_FACTORS)
        .enumerate()
        .for_each_init(BatchDpScratch::default, |ws, (bi, raw_chunk)| {
            raw_chunk.fill(MaybeUninit::new(f32::NAN));
            let rows_chunk = unsafe {
                std::slice::from_raw_parts_mut(
                    raw_chunk.as_mut_ptr() as *mut f32,
                    raw_chunk.len(),
                )
            };
            let start = bi * 16;
            let end = (start + 16).min(n_codes);
            compute_batch16_base_and_d1(
                start,
                end - start,
                &codes,
                date,
                prev_date,
                &ind_ids,
                &cur_days,
                prev_ref,
                &cons_cur,
                &cons_prev,
                &specs,
                ws,
                rows_chunk,
            );
        });
    unsafe {
        mat.set_len(total_elems);
    }

    // 释放共识与昨日仓库，并将当日 StockDayBank 零克隆移入有界 1 日滚动缓存（同时覆盖释放旧日缓存）
    drop(cons_cur);
    drop(cons_prev);
    drop(prev_days);
    if !crate::genedp_common::day_cache_disabled() {
        put_cached_day_bank((root, wl_hash, date), Arc::new((codes.clone(), cur_days)));
    } else {
        drop(cur_days);
    }

    fill_cross_section_group_transforms(&mut mat, n_codes, &ind_ids, &cap_deciles);

    Ok((codes, mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS = 22,464` 列
#[pyfunction]
pub fn py_genedp_d14_ts_tv(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d14_ts_tv_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d14_ts_tv_names() -> Vec<String> {
    genedp_d14_ts_tv_names()
}
