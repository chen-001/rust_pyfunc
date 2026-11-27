//! 第四层与第五层：四大产出支柱、三类时段差、跨字母表语法耦合、以及三类横截面组内超额合成模块。
//!
//! 极致无损优化架构：
//! - 精确 18,960 列全量无损，零删列、零降精度、零近似；
//! - 全局单一扁平 `Vec<f32>` 矩阵（`n_stocks * 18,960`），零逐行堆分配、零中间 6,480 列堆分配；
//! - 共享参考表全部预打包与预摘要（消除 55 万次无用幂迭代与 96% 的重复量化）；
//! - 16 车道 AVX-512 双任务融合 DP（单趟同步跑 `d2d` + `vsind`）+ 8 车道 AVX2 DP（`h1h2`）+ 标量安全回退；
//! - 两阶段 144×15 列 L1 分块 6,480 列组内超额并行核（阶段 1 确定性顺序累加，阶段 2 逐行顺序连续写出）；
//! - 全部工作区经 `rayon::for_each_init` 生命周期管理，无 TLS 常驻大缓冲，单函数栈帧 < 24 KB。

use super::data_io::{cxl_available, HistoricalDailyContext, Whitelist};
use super::dp_simd::{
    align_8_dual_same_len, align_8_packed_banded, LaneAlnStats, PackedTables8, SimdDpWork,
    BAND_DEFAULT, N_LANES,
};
use super::letters::{
    MarketDaySnap, ALPHA_NAMES, ALPHA_USES_CXL, K_STATES, N_ALPHA, N_WIN, WIN_SPECS,
};
use super::matrices::{
    build_stock_stream_profile, counts_to_blosum, extract_seq_counts, frob_and_cos_8x8,
    mat_diag_and_off_pos_mean, pam_stat_and_spec_gap, summarize_matrix, LearnedSuite, Mat9,
    MatSummary, StockHistProfile, StreamLearnedTables, TodayCloseAggregate, N_IND,
};
use crate::features_core::{col_skew, col_std};
use rayon::prelude::*;
use std::sync::Arc;

pub const N_PILLAR_A: usize = 192;
pub const N_PILLAR_B: usize = 56;
pub const N_PILLAR_C: usize = 40;
pub const N_PILLAR_D: usize = 32;
pub const N_PER_STREAM: usize = N_PILLAR_A + N_PILLAR_B + N_PILLAR_C + N_PILLAR_D; // 320

pub const N_TIME_VIEWS: usize = 6; // all, pm, tail, pm_m_all, tail_m_all, tail_m_pm
pub const TIME_VIEW_NAMES: [&str; N_TIME_VIEWS] = [
    "all",
    "pm",
    "tail",
    "pm_m_all",
    "tail_m_all",
    "tail_m_pm",
];

pub const CROSS_ALPHA_PAIRS: [(usize, usize, &str, bool); 5] = [
    (1, 0, "cxl_act_vs_vol_dir", true),
    (2, 4, "cxl_ratio_vs_size_split", true),
    (5, 0, "book_state_vs_vol_dir", false),
    (4, 3, "size_split_vs_rhythm_jump", false),
    (1, 5, "cxl_act_vs_book_state", true),
];

pub const CROSS_KEY_32: [usize; 32] = [
    8, 9, 10, 25, 72, 73, 74, 89, 136, 137, 138, 153, 192, 193, 197, 198, 232, 233, 234, 235, 248,
    255, 260, 267, 272, 287, 289, 298, 299, 300, 303, 309,
];

pub const GROUP_KEY_60: [usize; 60] = [
    1, 8, 9, 10, 17, 25, 33, 41, 49, 61, 72, 73, 74, 89, 97, 105, 113, 136, 137, 138, 142, 153,
    169, 177, 192, 193, 194, 195, 196, 197, 198, 199, 204, 223, 232, 233, 234, 240, 248, 249, 252,
    253, 255, 260, 261, 267, 268, 272, 274, 280, 289, 291, 294, 298, 299, 300, 301, 303, 308, 309,
];

pub const N_BASE_LAYER: usize = 3 * N_ALPHA * N_PER_STREAM; // 5,760
pub const N_DIFF_LAYER: usize = 3 * N_ALPHA * N_PER_STREAM; // 5,760
pub const N_CROSS_LAYER: usize = N_TIME_VIEWS * CROSS_ALPHA_PAIRS.len() * CROSS_KEY_32.len(); // 960
pub const N_GROUP_LAYER: usize = N_TIME_VIEWS * N_ALPHA * GROUP_KEY_60.len() * 3; // 6,480
pub const TOTAL_FACTORS: usize = N_BASE_LAYER + N_DIFF_LAYER + N_CROSS_LAYER + N_GROUP_LAYER; // 18,960

const N_GROUP_SRC_COLS: usize = N_TIME_VIEWS * N_ALPHA * GROUP_KEY_60.len(); // 2,160
const MAX_WIN_LEN: usize = 474;

pub fn stream_metric_names() -> Vec<String> {
    let mut v = Vec::with_capacity(N_PER_STREAM);

    let tasks = ["d2d", "h1h2", "vsind"];
    let learned_7 = [
        "mkt_b45", "mkt_b62", "mkt_b80", "ind_b62", "self_hist", "pam5", "sup_up",
    ];
    let aln_8 = [
        "aln_score",
        "emp_gain",
        "soft_equiv",
        "hard_clash",
        "dp_flex",
        "gap_rate",
        "lag_mean",
        "ins_del_asym",
    ];
    for tk in tasks {
        for tb in learned_7 {
            for m in aln_8 {
                v.push(format!("pA_{tk}_{tb}_{m}"));
            }
        }
        for m in ["aln_score", "id_rate", "gap_rate", "lag_mean"] {
            v.push(format!("pA_{tk}_fixed_{m}"));
        }
        for d in ["b80_m_b45", "ind_m_mkt", "self_m_mkt", "sup_m_mkt"] {
            v.push(format!("pA_{tk}_diff_{d}"));
        }
    }
    assert_eq!(v.len(), N_PILLAR_A);

    let refs_6 = [
        "mkt_b62",
        "ind_b62",
        "cap_large",
        "cap_small",
        "pam5",
        "sup_diff",
    ];
    let b_mat_6 = [
        "frob_dist",
        "cos_sim",
        "diag_exc",
        "offpos_exc",
        "asym_norm",
        "kl_surp",
    ];
    for rf in refs_6 {
        for m in b_mat_6 {
            v.push(format!("pB_{rf}_{m}"));
        }
    }
    let cells_10 = [
        "c12_pos_step",
        "c78_neg_step",
        "c13_buy_ask_eq",
        "c86_sell_bid_eq",
        "c16_buy_bid_spoof",
        "c83_sell_ask_spoof",
        "c18_clash_churn",
        "c27_mild_friction",
        "camp_pos_coh",
        "camp_neg_coh",
    ];
    for cl in cells_10 {
        v.push(format!("pB_cell_{cl}_raw"));
        v.push(format!("pB_cell_{cl}_ind_exc"));
    }
    assert_eq!(v.len(), N_PILLAR_A + N_PILLAR_B);

    let drift_12 = [
        "frob",
        "cos",
        "diag",
        "offdiag",
        "entropy",
        "spec_top1",
        "asym",
        "sign_flip",
        "d_c13",
        "d_c86",
        "d_c18",
        "d_camp_diff",
    ];
    for m in drift_12 {
        v.push(format!("pC_drift1d_{m}"));
    }
    for m in drift_12 {
        v.push(format!("pC_drift5d_{m}"));
    }
    let co_16 = [
        "co_ind_cos",
        "co_ind_proj",
        "res_ind_frob",
        "co_mkt_cos",
        "co_mkt_proj",
        "res_mkt_frob",
        "hist_vel_w",
        "hist_acc_w",
        "state_kl_5d",
        "state_tv_5d",
        "pos_share_d5",
        "intense_share_d5",
        "silent_share_d5",
        "trans_ent_d5",
        "pam5_stat_tv_d5",
        "spec_gap_d5",
    ];
    for m in co_16 {
        v.push(format!("pC_{m}"));
    }
    assert_eq!(v.len(), N_PILLAR_A + N_PILLAR_B + N_PILLAR_C);

    let ll_10 = [
        "mkt_b45",
        "mkt_b62",
        "mkt_b80",
        "ind_b62",
        "cap_large",
        "cap_small",
        "self_hist",
        "pam1",
        "pam5",
        "pam20",
    ];
    for m in ll_10 {
        v.push(format!("pD_ll_{m}"));
    }
    let dial_8 = [
        "large_m_small",
        "up_m_dn",
        "ind_m_mkt",
        "self_m_ind",
        "b80_m_b45",
        "pam1_m_pam20",
        "pam5_m_pam1",
        "mkt_m_fixed",
    ];
    for m in dial_8 {
        v.push(format!("pD_dial_{m}"));
    }
    for m in ["std", "skew", "h2m1", "p10", "p90", "trend"] {
        v.push(format!("pD_win_mkt_{m}"));
    }
    for m in ["std", "h2m1", "p90", "trend"] {
        v.push(format!("pD_win_lms_{m}"));
    }
    for m in ["std", "h2m1", "p90", "trend"] {
        v.push(format!("pD_win_umd_{m}"));
    }
    assert_eq!(v.len(), N_PER_STREAM);

    for nm in &v {
        assert!(!nm.contains("cxl"), "基础指标后缀名不应含 cxl: {nm}");
    }
    v
}

pub fn build_all_factor_names() -> Vec<String> {
    let base_m = stream_metric_names();
    let mut names = Vec::with_capacity(TOTAL_FACTORS);

    for tv in TIME_VIEW_NAMES {
        for ai in 0..N_ALPHA {
            let a_nm = ALPHA_NAMES[ai];
            for m in &base_m {
                names.push(format!("d15_{tv}_{a_nm}_{m}"));
            }
        }
    }
    assert_eq!(names.len(), N_BASE_LAYER + N_DIFF_LAYER);

    for tv in TIME_VIEW_NAMES {
        for &(_, _, pair_tag, _) in &CROSS_ALPHA_PAIRS {
            for &k_idx in &CROSS_KEY_32 {
                names.push(format!("d15_{tv}_xalpha_{pair_tag}_{}", base_m[k_idx]));
            }
        }
    }
    assert_eq!(names.len(), N_BASE_LAYER + N_DIFF_LAYER + N_CROSS_LAYER);

    for grp in ["indx", "capx", "liqx"] {
        for tv in TIME_VIEW_NAMES {
            for ai in 0..N_ALPHA {
                let a_nm = ALPHA_NAMES[ai];
                for &k_idx in &GROUP_KEY_60 {
                    names.push(format!("d15_{grp}_{tv}_{a_nm}_{}", base_m[k_idx]));
                }
            }
        }
    }
    assert_eq!(names.len(), TOTAL_FACTORS);
    names
}

#[inline]
fn cell_features_10(m: &Mat9) -> [f64; 10] {
    let mut pos_s = 0.0f64;
    let mut neg_s = 0.0f64;
    for i in 1..5 {
        for j in 1..5 {
            if i != j {
                pos_s += m[i][j];
            }
        }
    }
    for i in 5..9 {
        for j in 5..9 {
            if i != j {
                neg_s += m[i][j];
            }
        }
    }
    [
        0.5 * (m[1][2] + m[2][1]),
        0.5 * (m[7][8] + m[8][7]),
        0.5 * (m[1][3] + m[3][1]),
        0.5 * (m[8][6] + m[6][8]),
        0.5 * (m[1][6] + m[6][1]),
        0.5 * (m[8][3] + m[3][8]),
        0.5 * (m[1][8] + m[8][1]),
        0.5 * (m[2][7] + m[7][2]),
        pos_s / 12.0,
        neg_s / 12.0,
    ]
}

#[inline]
fn avg_pair_score(co_counts: &Mat9, score_mat: &Mat9) -> f64 {
    let mut s = 0.0;
    let mut w = 0.0;
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            let c = co_counts[i][j];
            if c > 0.0 && (i != 0 || j != 0) {
                s += c * score_mat[i][j];
                w += c;
            }
        }
    }
    if w > 0.0 {
        s / w
    } else {
        0.0
    }
}

#[inline]
fn drift_12_metrics(
    cur_mat: &Mat9,
    cur_sum: &MatSummary,
    cur_c: &[f64; 10],
    ref_mat: &Mat9,
    ref_sum: &MatSummary,
) -> [f64; 12] {
    let (frob, cos) = frob_and_cos_8x8(cur_mat, ref_mat);
    let mut flips = 0.0;
    let mut valid_pairs = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            if i != j {
                let a = cur_mat[i][j];
                let b = ref_mat[i][j];
                if a.abs() > 0.05 || b.abs() > 0.05 {
                    valid_pairs += 1.0;
                    if (a > 0.05 && b < -0.05) || (a < -0.05 && b > 0.05) {
                        flips += 1.0;
                    }
                }
            }
        }
    }
    let ref_c = cell_features_10(ref_mat);
    [
        frob,
        cos,
        cur_sum.diag_mean - ref_sum.diag_mean,
        cur_sum.off_pos_mean - ref_sum.off_pos_mean,
        cur_sum.pair_entropy - ref_sum.pair_entropy,
        cur_sum.spec_top1_ratio - ref_sum.spec_top1_ratio,
        cur_sum.asym_norm - ref_sum.asym_norm,
        if valid_pairs > 0.0 {
            flips / valid_pairs
        } else {
            0.0
        },
        cur_c[2] - ref_c[2],
        cur_c[3] - ref_c[3],
        cur_c[6] - ref_c[6],
        (cur_c[8] - cur_c[9]) - (ref_c[8] - ref_c[9]),
    ]
}

#[inline]
fn projection_and_resid_8x8(self_delta: &Mat9, bench_delta: &Mat9) -> (f64, f64, f64) {
    let mut dot = 0.0;
    let mut ns = 0.0;
    let mut nb = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            let ds = self_delta[i][j];
            let db = bench_delta[i][j];
            dot += ds * db;
            ns += ds * ds;
            nb += db * db;
        }
    }
    let cos = if ns > 1e-12 && nb > 1e-12 {
        (dot / (ns * nb).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let beta = if nb > 1e-12 { dot / nb } else { 0.0 };
    let proj = if nb > 1e-12 {
        dot / (64.0 * nb).sqrt()
    } else {
        0.0
    };
    let mut res_sq = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            let r = self_delta[i][j] - beta * bench_delta[i][j];
            res_sq += r * r;
        }
    }
    (cos, proj, (res_sq / 64.0).sqrt())
}

/// 局部滑动窗轨迹特征提取（栈数组零堆分配，复用 `crate::features_core::{col_std, col_skew}`）
#[inline]
fn window_traj_stats_6(vals: &[f32]) -> [f32; 6] {
    let n = vals.len();
    if n < 3 {
        return [0.0; 6];
    }
    let sd = col_std(vals);
    let sk = col_skew(vals);
    let sd = if sd.is_finite() { sd } else { 0.0 };
    let sk = if sk.is_finite() { sk } else { 0.0 };

    let half = n / 2;
    let mut s1 = 0.0f32;
    for &v in &vals[0..half] {
        s1 += v;
    }
    let mut s2 = 0.0f32;
    for &v in &vals[half..n] {
        s2 += v;
    }
    let h2m1 = s2 / ((n - half) as f32) - s1 / (half as f32);

    let mut scratch = [0.0f32; 48];
    let sc = &mut scratch[..n];
    sc.copy_from_slice(vals);
    let i10 = ((n - 1) * 10) / 100;
    let (_, p10_r, _) = sc.select_nth_unstable_by(i10, |a, b| a.total_cmp(b));
    let p10 = *p10_r;

    let i90 = ((n - 1) * 90) / 100;
    let (_, p90_r, _) = sc.select_nth_unstable_by(i90, |a, b| a.total_cmp(b));
    let p90 = *p90_r;

    let mx = 0.5 * (n as f32 - 1.0);
    let mut my = 0.0f32;
    for &v in vals {
        my += v;
    }
    my /= n as f32;
    let (mut cov, mut vx, mut vy) = (0.0f32, 0.0f32, 0.0f32);
    for (i, &v) in vals.iter().enumerate() {
        let dx = i as f32 - mx;
        let dy = v - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let trend = if vx > 1e-12 && vy > 1e-12 {
        cov / (vx * vy).sqrt()
    } else {
        0.0
    };

    [sd, sk, h2m1, p10, p90, trend]
}

/// 单条 `(wi, ai)` 流全市场/同行业共享预计算包（算 1 次复用于当日全市场股票）
struct StreamPrecomp {
    packed_by_ind: Vec<PackedTables8>, // len = N_IND
    diag_off_mkt_b62: (f64, f64),
    diag_off_ind_b62: [(f64, f64); N_IND],
    diag_off_cap_large: (f64, f64),
    diag_off_cap_small: (f64, f64),
    diag_off_pam5: (f64, f64),
    diag_off_sup_diff: (f64, f64),
    cell_ind_10: [[f64; 10]; N_IND],
    delta_mkt: Mat9,
    delta_ind: Vec<Mat9>, // len = N_IND
    hist_vel_mat: Mat9,
    cur_vel_mat: Mat9,
    cap_lms_mat: Mat9,
    sup_umd_mat: Mat9,
}

fn build_stream_precomp(
    lt: &StreamLearnedTables,
    mkt_today_mat: &Mat9,
    ind_today_mats: &[Mat9],
) -> StreamPrecomp {
    let mut packed_by_ind = Vec::with_capacity(N_IND);
    let mut diag_off_ind_b62 = [(0.0, 0.0); N_IND];
    let mut cell_ind_10 = [[0.0; 10]; N_IND];
    let mut delta_ind = Vec::with_capacity(N_IND);

    for ind in 0..N_IND {
        let ind_m = &lt.ind_b62[ind];
        packed_by_ind.push(PackedTables8::from_shared_7(
            &lt.fixed,
            &lt.mkt_b45,
            &lt.mkt_b62,
            &lt.mkt_b80,
            ind_m,
            &lt.pam5,
            &lt.sup_up,
        ));
        diag_off_ind_b62[ind] = mat_diag_and_off_pos_mean(ind_m);
        cell_ind_10[ind] = cell_features_10(ind_m);

        let mut di = [[0.0f64; K_STATES]; K_STATES];
        let it_m = &ind_today_mats[ind];
        for x in 0..K_STATES {
            for y in 0..K_STATES {
                di[x][y] = it_m[x][y] - ind_m[x][y];
            }
        }
        delta_ind.push(di);
    }

    let mut delta_mkt = [[0.0f64; K_STATES]; K_STATES];
    let mut hist_vel_mat = [[0.0f64; K_STATES]; K_STATES];
    let mut cur_vel_mat = [[0.0f64; K_STATES]; K_STATES];
    let mut cap_lms_mat = [[0.0f64; K_STATES]; K_STATES];
    let mut sup_umd_mat = [[0.0f64; K_STATES]; K_STATES];
    for x in 0..K_STATES {
        for y in 0..K_STATES {
            delta_mkt[x][y] = mkt_today_mat[x][y] - lt.mkt_b62[x][y];
            hist_vel_mat[x][y] = (lt.mkt_prev1_only[x][y] - lt.mkt_prev5_only[x][y]).abs();
            cur_vel_mat[x][y] = (mkt_today_mat[x][y] - lt.mkt_prev1_only[x][y]).abs();
            cap_lms_mat[x][y] = lt.cap_large[x][y] - lt.cap_small[x][y];
            sup_umd_mat[x][y] = lt.sup_up[x][y] - lt.sup_dn[x][y];
        }
    }

    StreamPrecomp {
        packed_by_ind,
        diag_off_mkt_b62: mat_diag_and_off_pos_mean(&lt.mkt_b62),
        diag_off_ind_b62,
        diag_off_cap_large: mat_diag_and_off_pos_mean(&lt.cap_large),
        diag_off_cap_small: mat_diag_and_off_pos_mean(&lt.cap_small),
        diag_off_pam5: mat_diag_and_off_pos_mean(&lt.pam5),
        diag_off_sup_diff: mat_diag_and_off_pos_mean(&lt.sup_diff),
        cell_ind_10,
        delta_mkt,
        delta_ind,
        hist_vel_mat,
        cur_vel_mat,
        cap_lms_mat,
        sup_umd_mat,
    }
}

#[inline]
fn write_pillar_a_task(res: &[LaneAlnStats; N_LANES], out_task: &mut [f32]) {
    let fix_s = res[0];
    for k in 0..7 {
        let r = res[k + 1];
        let o = k * 8;
        out_task[o] = r.norm_score as f32;
        out_task[o + 1] = (r.norm_score - fix_s.norm_score) as f32;
        out_task[o + 2] = r.soft_equiv_rate as f32;
        out_task[o + 3] = r.hard_clash_rate as f32;
        out_task[o + 4] = r.dp_flex_gain as f32;
        out_task[o + 5] = r.gap_rate as f32;
        out_task[o + 6] = r.lag_mean as f32;
        out_task[o + 7] = r.ins_del_asym as f32;
    }
    out_task[56] = fix_s.norm_score as f32;
    out_task[57] = fix_s.id_rate as f32;
    out_task[58] = fix_s.gap_rate as f32;
    out_task[59] = fix_s.lag_mean as f32;

    out_task[60] = (res[3].norm_score - res[1].norm_score) as f32;
    out_task[61] = (res[4].norm_score - res[2].norm_score) as f32;
    out_task[62] = (res[5].norm_score - res[2].norm_score) as f32;
    out_task[63] = (res[7].norm_score - res[2].norm_score) as f32;
}

#[allow(clippy::too_many_arguments)]
fn compute_single_stream(
    seq_today: &[u8],
    seq_prev1: Option<&[u8]>,
    seq_ind_consensus: &[u8],
    ind: usize,
    lt: &StreamLearnedTables,
    pre: &StreamPrecomp,
    hist_prof: &StockHistProfile,
    dp_work: &mut SimdDpWork,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), N_PER_STREAM);
    let ind_c = ind.min(N_IND - 1);
    let ind_hist_mat = &lt.ind_b62[ind_c];

    let self_hist_mat = if hist_prof.has_5d {
        counts_to_blosum(&hist_prof.counts_5d, Some(ind_hist_mat), 80.0)
    } else {
        *ind_hist_mat
    };
    let self_prev1_mat = if hist_prof.has_prev1 {
        counts_to_blosum(&hist_prof.counts_prev1, Some(&self_hist_mat), 40.0)
    } else {
        self_hist_mat
    };

    // ==================== 支柱 A：预打包 + AVX-512 16 车道融合 DP (192 列) ====================
    let mut packed = pre.packed_by_ind[ind_c].clone();
    if hist_prof.has_5d {
        packed.set_lane5(&self_hist_mat);
    }

    // 任务 0 (d2d) 与 任务 2 (vsind)：存在 prev1 时 AVX-512 16 车道单趟双任务融合！
    if let Some(sp1) = seq_prev1 {
        let (res_d2d, res_vsind) = align_8_dual_same_len(
            seq_today,
            sp1,
            seq_ind_consensus,
            &packed,
            BAND_DEFAULT,
            dp_work,
        );
        write_pillar_a_task(&res_d2d, &mut out[0..64]);
        write_pillar_a_task(&res_vsind, &mut out[128..192]);
    } else {
        out[0..64].fill(f32::NAN);
        let res_vsind =
            align_8_packed_banded(seq_today, seq_ind_consensus, &packed, BAND_DEFAULT, dp_work);
        write_pillar_a_task(&res_vsind, &mut out[128..192]);
    }

    // 任务 1 (h1h2)：8 车道 AVX2 DP（非 AVX2 自动标量回退）
    let half = seq_today.len() / 2;
    let res_h1h2 = align_8_packed_banded(
        &seq_today[0..half],
        &seq_today[half..seq_today.len()],
        &packed,
        16,
        dp_work,
    );
    write_pillar_a_task(&res_h1h2, &mut out[64..128]);

    // ==================== 支柱 B：个体今日语法 vs 历史基准语法偏离 (56 列) ====================
    let (co_today, tr_today, marg_today) = extract_seq_counts(seq_today);
    let self_today_mat = counts_to_blosum(&co_today, Some(&lt.fixed), 15.0);
    let sum_today = summarize_matrix(&self_today_mat, &co_today, &tr_today);

    let refs_b: [(&Mat9, (f64, f64)); 6] = [
        (&lt.mkt_b62, pre.diag_off_mkt_b62),
        (ind_hist_mat, pre.diag_off_ind_b62[ind_c]),
        (&lt.cap_large, pre.diag_off_cap_large),
        (&lt.cap_small, pre.diag_off_cap_small),
        (&lt.pam5, pre.diag_off_pam5),
        (&lt.sup_diff, pre.diag_off_sup_diff),
    ];
    let self_ll_own = avg_pair_score(&co_today, &self_today_mat);

    // 保存可被支柱 D 直接复用的 5 个 avg_pair_score（免重算）
    let mut ref_lls = [0.0f64; 6];
    for (ri, &(rmat, (r_diag, r_offpos))) in refs_b.iter().enumerate() {
        let (frob, cos) = frob_and_cos_8x8(&self_today_mat, rmat);
        let ref_ll = avg_pair_score(&co_today, rmat);
        ref_lls[ri] = ref_ll;
        let bo = N_PILLAR_A + ri * 6;
        out[bo] = frob as f32;
        out[bo + 1] = cos as f32;
        out[bo + 2] = (sum_today.diag_mean - r_diag) as f32;
        out[bo + 3] = (sum_today.off_pos_mean - r_offpos) as f32;
        out[bo + 4] = sum_today.asym_norm as f32;
        out[bo + 5] = (self_ll_own - ref_ll) as f32;
    }

    let c_self = cell_features_10(&self_today_mat);
    let c_ind = &pre.cell_ind_10[ind_c];
    let cell_off = N_PILLAR_A + 36;
    for k in 0..10 {
        out[cell_off + k * 2] = c_self[k] as f32;
        out[cell_off + k * 2 + 1] = (c_self[k] - c_ind[k]) as f32;
    }

    // ==================== 支柱 C：计分表跨日漂移与动力学演化 (40 列) ====================
    let c_base = N_PILLAR_A + N_PILLAR_B;

    if hist_prof.has_prev1 {
        let sum_prev1 = summarize_matrix(
            &self_prev1_mat,
            &hist_prof.counts_prev1,
            &hist_prof.trans_prev1,
        );
        let d1 = drift_12_metrics(
            &self_today_mat,
            &sum_today,
            &c_self,
            &self_prev1_mat,
            &sum_prev1,
        );
        for k in 0..12 {
            out[c_base + k] = d1[k] as f32;
        }
    } else {
        out[c_base..(c_base + 12)].fill(f32::NAN);
    }

    if hist_prof.has_5d {
        let sum_hist5 =
            summarize_matrix(&self_hist_mat, &hist_prof.counts_5d, &hist_prof.trans_5d);
        let d5 = drift_12_metrics(
            &self_today_mat,
            &sum_today,
            &c_self,
            &self_hist_mat,
            &sum_hist5,
        );
        for k in 0..12 {
            out[c_base + 12 + k] = d5[k] as f32;
        }
    } else {
        out[(c_base + 12)..(c_base + 24)].fill(f32::NAN);
    }

    let co_off = c_base + 24;
    let mut delta_self = [[0.0f64; K_STATES]; K_STATES];
    for x in 1..K_STATES {
        for y in 1..K_STATES {
            delta_self[x][y] = self_today_mat[x][y] - self_hist_mat[x][y];
        }
    }
    let (co_ind_cos, co_ind_proj, res_ind_frob) =
        projection_and_resid_8x8(&delta_self, &pre.delta_ind[ind_c]);
    let (co_mkt_cos, co_mkt_proj, res_mkt_frob) =
        projection_and_resid_8x8(&delta_self, &pre.delta_mkt);
    let hist_vel_w = avg_pair_score(&co_today, &pre.hist_vel_mat);
    let cur_vel_w = avg_pair_score(&co_today, &pre.cur_vel_mat);
    let hist_acc_w = cur_vel_w - 0.25 * hist_vel_w;

    let tot_today: f64 = marg_today.iter().sum::<f64>().max(1.0);
    let mut p_today = [0.0f64; K_STATES];
    for s in 0..K_STATES {
        p_today[s] = marg_today[s] / tot_today;
    }
    let mut p_hist5 = [0.0f64; K_STATES];
    let mut h_tot = 0.0;
    for s in 0..K_STATES {
        let rs: f64 = hist_prof.counts_5d[s].iter().sum();
        p_hist5[s] = rs;
        h_tot += rs;
    }
    if h_tot > 0.0 {
        for s in 0..K_STATES {
            p_hist5[s] /= h_tot;
        }
    } else {
        p_hist5 = p_today;
    }
    let mut kl_5d = 0.0;
    let mut tv_5d = 0.0;
    for s in 0..K_STATES {
        let pt = p_today[s];
        let ph = p_hist5[s];
        tv_5d += 0.5 * (pt - ph).abs();
        if pt > 1e-9 {
            kl_5d += pt * ((pt + 1e-9) / (ph + 1e-9)).ln();
        }
    }
    let pos_t = p_today[1] + p_today[2] + p_today[3] + p_today[4];
    let pos_h = p_hist5[1] + p_hist5[2] + p_hist5[3] + p_hist5[4];
    let int_t = p_today[1] + p_today[8];
    let int_h = p_hist5[1] + p_hist5[8];
    let sil_d5 = p_today[0] - p_hist5[0];

    let cond_ent = |tr: &Mat9| -> f64 {
        let mut tot = 0.0;
        for i in 0..K_STATES {
            for j in 0..K_STATES {
                tot += tr[i][j];
            }
        }
        if tot < 1e-6 {
            return 0.0;
        }
        let mut h = 0.0;
        for i in 0..K_STATES {
            let rs: f64 = tr[i].iter().sum();
            if rs > 1e-9 {
                let pi = rs / tot;
                for j in 0..K_STATES {
                    let pij = tr[i][j] / rs;
                    if pij > 1e-12 {
                        h -= pi * pij * pij.ln();
                    }
                }
            }
        }
        h / (K_STATES as f64).ln()
    };
    let trans_ent_d5 = cond_ent(&tr_today) - cond_ent(&hist_prof.trans_5d);
    let (pi_t, gap_t) = pam_stat_and_spec_gap(&tr_today);
    let (pi_h, gap_h) = if hist_prof.has_5d {
        pam_stat_and_spec_gap(&hist_prof.trans_5d)
    } else {
        (pi_t, gap_t)
    };
    let mut stat_tv = 0.0;
    for s in 0..K_STATES {
        stat_tv += 0.5 * (pi_t[s] - pi_h[s]).abs();
    }

    out[co_off] = co_ind_cos as f32;
    out[co_off + 1] = co_ind_proj as f32;
    out[co_off + 2] = res_ind_frob as f32;
    out[co_off + 3] = co_mkt_cos as f32;
    out[co_off + 4] = co_mkt_proj as f32;
    out[co_off + 5] = res_mkt_frob as f32;
    out[co_off + 6] = hist_vel_w as f32;
    out[co_off + 7] = hist_acc_w as f32;
    out[co_off + 8] = kl_5d as f32;
    out[co_off + 9] = tv_5d as f32;
    out[co_off + 10] = (pos_t - pos_h) as f32;
    out[co_off + 11] = (int_t - int_h) as f32;
    out[co_off + 12] = sil_d5 as f32;
    out[co_off + 13] = trans_ent_d5 as f32;
    out[co_off + 14] = stat_tv as f32;
    out[co_off + 15] = (gap_t - gap_h) as f32;

    // ==================== 支柱 D：多计分表自洽似然分与方言归属 (32 列) ====================
    // 直接复用支柱 B 已算好的 5 个 avg_pair_score：mkt_b62(0), ind_b62(1), cap_large(2), cap_small(3), pam5(4)
    let d_base = N_PILLAR_A + N_PILLAR_B + N_PILLAR_C;
    let ll_b45 = avg_pair_score(&co_today, &lt.mkt_b45);
    let ll_b62 = ref_lls[0];
    let ll_b80 = avg_pair_score(&co_today, &lt.mkt_b80);
    let ll_ind = ref_lls[1];
    let ll_lrg = ref_lls[2];
    let ll_sml = ref_lls[3];
    let ll_slf = if hist_prof.has_5d {
        avg_pair_score(&co_today, &self_hist_mat)
    } else {
        ll_ind
    };
    let ll_p1 = avg_pair_score(&co_today, &lt.pam1);
    let ll_p5 = ref_lls[4];
    let ll_p20 = avg_pair_score(&co_today, &lt.pam20);
    let ll_up = avg_pair_score(&co_today, &lt.sup_up);
    let ll_dn = avg_pair_score(&co_today, &lt.sup_dn);
    let ll_fix = avg_pair_score(&co_today, &lt.fixed);

    let lls = [
        ll_b45, ll_b62, ll_b80, ll_ind, ll_lrg, ll_sml, ll_slf, ll_p1, ll_p5, ll_p20,
    ];
    for k in 0..10 {
        out[d_base + k] = lls[k] as f32;
    }

    let dials = [
        ll_lrg - ll_sml,
        ll_up - ll_dn,
        ll_ind - ll_b62,
        ll_slf - ll_ind,
        ll_b80 - ll_b45,
        ll_p1 - ll_p20,
        ll_p5 - ll_p1,
        ll_b62 - ll_fix,
    ];
    for k in 0..8 {
        out[d_base + 10 + k] = dials[k] as f32;
    }

    // 局部窗口（栈数组零堆分配，最多 474/12 = 39 个窗）
    let win_sz = 12usize;
    let n_wins = seq_today.len() / win_sz;
    let mut w_mkt = [0.0f32; 48];
    let mut w_lms = [0.0f32; 48];
    let mut w_umd = [0.0f32; 48];
    let mut nw = 0usize;
    for wi_k in 0..n_wins {
        let s0 = wi_k * win_sz;
        let s1 = s0 + win_sz;
        let (mut sm, mut sl, mut su, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for b in s0..(s1 - 1) {
            let ux = seq_today[b] as usize;
            let vy = seq_today[b + 1] as usize;
            if ux != 0 || vy != 0 {
                sm += lt.mkt_b62[ux][vy];
                sl += pre.cap_lms_mat[ux][vy];
                su += pre.sup_umd_mat[ux][vy];
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            w_mkt[nw] = (sm / cnt) as f32;
            w_lms[nw] = (sl / cnt) as f32;
            w_umd[nw] = (su / cnt) as f32;
            nw += 1;
        }
    }
    let st_mkt = window_traj_stats_6(&w_mkt[..nw]);
    let st_lms = window_traj_stats_6(&w_lms[..nw]);
    let st_umd = window_traj_stats_6(&w_umd[..nw]);

    let w_off = d_base + 18;
    for k in 0..6 {
        out[w_off + k] = st_mkt[k];
    }
    out[w_off + 6] = st_lms[0];
    out[w_off + 7] = st_lms[2];
    out[w_off + 8] = st_lms[4];
    out[w_off + 9] = st_lms[5];

    out[w_off + 10] = st_umd[0];
    out[w_off + 11] = st_umd[2];
    out[w_off + 12] = st_umd[4];
    out[w_off + 13] = st_umd[5];
}

/// 全市场单日因子核心计算：直接输出 `(codes, flat_vals)`，其中 `flat_vals` 为行优先展平的 `Vec<f32>`，
/// 长度恒等于 `codes.len() * TOTAL_FACTORS`。使用当前 rayon 线程池并行。
#[allow(clippy::too_many_arguments)]
pub fn compute_all_factors_for_day(
    target_date: i64,
    wl: &Whitelist,
    hist_snaps: &[Arc<MarketDaySnap>],
    hist_luts: &[Vec<u32>],
    today_snap: &MarketDaySnap,
    hist_ctx: &HistoricalDailyContext,
    learned: &LearnedSuite,
    today_agg: &TodayCloseAggregate,
) -> (Vec<String>, Vec<f32>) {
    let n_stocks = today_snap.n_stocks();
    let earliest_date = hist_snaps[0].date;
    let prev1_snap = hist_snaps.last().unwrap();
    let prev1_lut = hist_luts.last().unwrap();

    // 0. 并行预计算 18 条流的共享表与摘要（省去 55 万次幂迭代与 96% 量化）
    let pairs_wa: Vec<(usize, usize)> = (0..N_WIN)
        .flat_map(|wi| (0..N_ALPHA).map(move |ai| (wi, ai)))
        .collect();
    let precomp_vec: Vec<StreamPrecomp> = pairs_wa
        .par_iter()
        .map(|&(wi, ai)| {
            let agg_s = today_agg.get(wi, ai);
            build_stream_precomp(learned.get(wi, ai), &agg_s.mkt_today, &agg_s.ind_today)
        })
        .collect();

    // 1. 分配单一连续扁平矩阵 `mat: Vec<f32>`
    let mut mat = vec![f32::NAN; n_stocks * TOTAL_FACTORS];
    let pre_group_len = N_BASE_LAYER + N_DIFF_LAYER + N_CROSS_LAYER;

    mat.par_chunks_exact_mut(TOTAL_FACTORS)
        .enumerate()
        .for_each_init(SimdDpWork::default, |dp_work, (pos, row)| {
            let sid = today_snap.sid(pos);
            let code = &wl.codes[sid];
            let cxl_ok = cxl_available(code, earliest_date, target_date);
            let ind = hist_ctx.industry[sid] as usize;
            let prev1_pos = prev1_lut[sid];

            let mut ind_cons = [0u8; MAX_WIN_LEN];

            for wi in 0..N_WIN {
                let l = WIN_SPECS[wi].2;

                for ai in 0..N_ALPHA {
                    let stream_idx = wi * N_ALPHA + ai;
                    let off = stream_idx * N_PER_STREAM;
                    if ALPHA_USES_CXL[ai] && !cxl_ok {
                        continue;
                    }
                    let seq_t = today_snap.seq(pos, wi, ai);
                    let seq_p1 = if prev1_pos != u32::MAX {
                        Some(prev1_snap.seq(prev1_pos as usize, wi, ai))
                    } else {
                        None
                    };

                    // 构造同行业（leave-one-out）众数共识序列（栈数组零分配）
                    let agg_s = today_agg.get(wi, ai);
                    let counts_slice = if ind > 0 && ind < N_IND {
                        &agg_s.ind_bin_counts[ind]
                    } else {
                        &agg_s.mkt_bin_counts
                    };
                    for b in 0..l {
                        let own_st = seq_t[b] as usize;
                        let counts_ref = &counts_slice[b];
                        let mut best_s = 0u8;
                        let mut best_c = 0i32;
                        let mut non_zero_sum = 0i32;
                        for s_id in 1..K_STATES {
                            let c = counts_ref[s_id] as i32 - if s_id == own_st { 1 } else { 0 };
                            non_zero_sum += c.max(0);
                            if c > best_c {
                                best_c = c;
                                best_s = s_id as u8;
                            }
                        }
                        let sil_c = counts_ref[0] as i32 - if own_st == 0 { 1 } else { 0 };
                        ind_cons[b] = if non_zero_sum >= sil_c && best_c > 0 {
                            best_s
                        } else {
                            0
                        };
                    }

                    // 按需在栈上汇总该股历史 5 日画像（省去 270 MB 全局数组）
                    let hist_prof =
                        build_stock_stream_profile(sid, wi, ai, hist_snaps, hist_luts);

                    compute_single_stream(
                        seq_t,
                        seq_p1,
                        &ind_cons[..l],
                        ind,
                        learned.get(wi, ai),
                        &precomp_vec[stream_idx],
                        &hist_prof,
                        dp_work,
                        &mut row[off..(off + N_PER_STREAM)],
                    );
                }
            }

            // 第五层 (a)：3 类时段差
            let diff_pairs = [(1usize, 0usize), (2usize, 0usize), (2usize, 1usize)];
            for (di, &(w_hi, w_lo)) in diff_pairs.iter().enumerate() {
                for ai in 0..N_ALPHA {
                    let dst_off = N_BASE_LAYER + (di * N_ALPHA + ai) * N_PER_STREAM;
                    if ALPHA_USES_CXL[ai] && !cxl_ok {
                        continue;
                    }
                    let src_hi = (w_hi * N_ALPHA + ai) * N_PER_STREAM;
                    let src_lo = (w_lo * N_ALPHA + ai) * N_PER_STREAM;
                    for m in 0..N_PER_STREAM {
                        let a = row[src_hi + m];
                        let b = row[src_lo + m];
                        row[dst_off + m] = if a.is_finite() && b.is_finite() {
                            a - b
                        } else {
                            f32::NAN
                        };
                    }
                }
            }

            // 第五层 (b)：跨字母表语法耦合 (960 列)
            let x_base = N_BASE_LAYER + N_DIFF_LAYER;
            for tvi in 0..N_TIME_VIEWS {
                for (pi, &(a_lhs, a_rhs, _, pair_cxl)) in CROSS_ALPHA_PAIRS.iter().enumerate() {
                    let dst_off =
                        x_base + (tvi * CROSS_ALPHA_PAIRS.len() + pi) * CROSS_KEY_32.len();
                    if pair_cxl && !cxl_ok {
                        continue;
                    }
                    let lhs_base = (tvi * N_ALPHA + a_lhs) * N_PER_STREAM;
                    let rhs_base = (tvi * N_ALPHA + a_rhs) * N_PER_STREAM;
                    for (ki, &m_idx) in CROSS_KEY_32.iter().enumerate() {
                        let lv = row[lhs_base + m_idx];
                        let rv = row[rhs_base + m_idx];
                        row[dst_off + ki] = if lv.is_finite() && rv.is_finite() {
                            lv - rv
                        } else {
                            f32::NAN
                        };
                    }
                }
            }
        });

    // 2. 第五层 (c)：6,480 列横截面组内超额 —— 两阶段 144×15 列 L1 分块零中间大内存并行核
    let mut grp_ind = vec![255u8; n_stocks];
    let mut grp_cap = vec![255u8; n_stocks];
    let mut grp_liq = vec![255u8; n_stocks];
    for pos in 0..n_stocks {
        let sid = today_snap.sid(pos);
        let ind = hist_ctx.industry[sid];
        if (1..32).contains(&ind) {
            grp_ind[pos] = ind;
        }
        grp_cap[pos] = hist_ctx.cap_decile[sid];
        grp_liq[pos] = hist_ctx.liq_decile[sid];
    }

    let mut src_cols = Vec::with_capacity(N_GROUP_SRC_COLS);
    for tvi in 0..N_TIME_VIEWS {
        for ai in 0..N_ALPHA {
            let base = (tvi * N_ALPHA + ai) * N_PER_STREAM;
            for &k in &GROUP_KEY_60 {
                src_cols.push(base + k);
            }
        }
    }
    debug_assert_eq!(src_cols.len(), N_GROUP_SRC_COLS);

    // 阶段 2a：按 15 列分块（144 块并行），L1 驻留同时累加 ind(32)/cap(10)/liq(10) 三组统计量！
    // 严格按股票 pos = 0..n_stocks 顺序累加，与原版浮点加法顺序 100% 逐位一致。
    const BLK_C: usize = 15; // 2160 / 15 = 144 块
    const BLK_STRIDE_IND_M: usize = 0;
    const BLK_STRIDE_IND_I: usize = 32 * BLK_C;
    const BLK_STRIDE_CAP_M: usize = 64 * BLK_C;
    const BLK_STRIDE_CAP_I: usize = 74 * BLK_C;
    const BLK_STRIDE_LIQ_M: usize = 84 * BLK_C;
    const BLK_STRIDE_LIQ_I: usize = 94 * BLK_C;
    const BLK_TOTAL_F64: usize = 104 * BLK_C;
    let n_blks = N_GROUP_SRC_COLS / BLK_C;

    let mat_ref: &[f32] = &mat;
    let src_cols_ref: &[usize] = &src_cols;
    let blk_stats: Vec<Vec<f64>> = (0..n_blks)
        .into_par_iter()
        .map(|bi| {
            let c0 = bi * BLK_C;
            let cols = &src_cols_ref[c0..(c0 + BLK_C)];

            let mut ind_s = [[0.0f64; BLK_C]; 32];
            let mut ind_s2 = [[0.0f64; BLK_C]; 32];
            let mut ind_n = [[0u32; BLK_C]; 32];

            let mut cap_s = [[0.0f64; BLK_C]; 10];
            let mut cap_s2 = [[0.0f64; BLK_C]; 10];
            let mut cap_n = [[0u32; BLK_C]; 10];

            let mut liq_s = [[0.0f64; BLK_C]; 10];
            let mut liq_s2 = [[0.0f64; BLK_C]; 10];
            let mut liq_n = [[0u32; BLK_C]; 10];

            for pos in 0..n_stocks {
                let row = &mat_ref[(pos * TOTAL_FACTORS)..((pos + 1) * TOTAL_FACTORS)];
                let gi = grp_ind[pos] as usize;
                let gc = grp_cap[pos] as usize;
                let gl = grp_liq[pos] as usize;

                if gi < 32 {
                    for k in 0..BLK_C {
                        let v = unsafe { *row.get_unchecked(*cols.get_unchecked(k)) };
                        if v.is_finite() {
                            let vf = v as f64;
                            ind_s[gi][k] += vf;
                            ind_s2[gi][k] += vf * vf;
                            ind_n[gi][k] += 1;
                        }
                    }
                }
                if gc < 10 {
                    for k in 0..BLK_C {
                        let v = unsafe { *row.get_unchecked(*cols.get_unchecked(k)) };
                        if v.is_finite() {
                            let vf = v as f64;
                            cap_s[gc][k] += vf;
                            cap_s2[gc][k] += vf * vf;
                            cap_n[gc][k] += 1;
                        }
                    }
                }
                if gl < 10 {
                    for k in 0..BLK_C {
                        let v = unsafe { *row.get_unchecked(*cols.get_unchecked(k)) };
                        if v.is_finite() {
                            let vf = v as f64;
                            liq_s[gl][k] += vf;
                            liq_s2[gl][k] += vf * vf;
                            liq_n[gl][k] += 1;
                        }
                    }
                }
            }

            let mut out = vec![f64::NAN; BLK_TOTAL_F64];
            for g in 0..32 {
                let off_m = BLK_STRIDE_IND_M + g * BLK_C;
                let off_i = BLK_STRIDE_IND_I + g * BLK_C;
                for k in 0..BLK_C {
                    if ind_n[g][k] >= 3 {
                        let cnt = ind_n[g][k] as f64;
                        let m = ind_s[g][k] / cnt;
                        let var = (ind_s2[g][k] / cnt - m * m).max(0.0);
                        out[off_m + k] = m;
                        out[off_i + k] = if var > 1e-16 { 1.0 / var.sqrt() } else { 0.0 };
                    } else {
                        out[off_i + k] = 0.0;
                    }
                }
            }
            for g in 0..10 {
                let off_cm = BLK_STRIDE_CAP_M + g * BLK_C;
                let off_ci = BLK_STRIDE_CAP_I + g * BLK_C;
                let off_lm = BLK_STRIDE_LIQ_M + g * BLK_C;
                let off_li = BLK_STRIDE_LIQ_I + g * BLK_C;
                for k in 0..BLK_C {
                    if cap_n[g][k] >= 3 {
                        let cnt = cap_n[g][k] as f64;
                        let m = cap_s[g][k] / cnt;
                        let var = (cap_s2[g][k] / cnt - m * m).max(0.0);
                        out[off_cm + k] = m;
                        out[off_ci + k] = if var > 1e-16 { 1.0 / var.sqrt() } else { 0.0 };
                    } else {
                        out[off_ci + k] = 0.0;
                    }
                    if liq_n[g][k] >= 3 {
                        let cnt = liq_n[g][k] as f64;
                        let m = liq_s[g][k] / cnt;
                        let var = (liq_s2[g][k] / cnt - m * m).max(0.0);
                        out[off_lm + k] = m;
                        out[off_li + k] = if var > 1e-16 { 1.0 / var.sqrt() } else { 0.0 };
                    } else {
                        out[off_li + k] = 0.0;
                    }
                }
            }
            out
        })
        .collect();

    // 整理为按组索引连续排列的紧凑表（总大小 1.8 MB，阶段 2b 逐行连续写满 6,480 列缓存 100% 命中）
    let mut ind_mean_flat = vec![f64::NAN; 32 * N_GROUP_SRC_COLS];
    let mut ind_inv_flat = vec![0.0f64; 32 * N_GROUP_SRC_COLS];
    let mut cap_mean_flat = vec![f64::NAN; 10 * N_GROUP_SRC_COLS];
    let mut cap_inv_flat = vec![0.0f64; 10 * N_GROUP_SRC_COLS];
    let mut liq_mean_flat = vec![f64::NAN; 10 * N_GROUP_SRC_COLS];
    let mut liq_inv_flat = vec![0.0f64; 10 * N_GROUP_SRC_COLS];

    for (bi, bs) in blk_stats.iter().enumerate() {
        let c0 = bi * BLK_C;
        for g in 0..32 {
            let dst = g * N_GROUP_SRC_COLS + c0;
            let sm = BLK_STRIDE_IND_M + g * BLK_C;
            let si = BLK_STRIDE_IND_I + g * BLK_C;
            ind_mean_flat[dst..(dst + BLK_C)].copy_from_slice(&bs[sm..(sm + BLK_C)]);
            ind_inv_flat[dst..(dst + BLK_C)].copy_from_slice(&bs[si..(si + BLK_C)]);
        }
        for g in 0..10 {
            let dst = g * N_GROUP_SRC_COLS + c0;
            let scm = BLK_STRIDE_CAP_M + g * BLK_C;
            let sci = BLK_STRIDE_CAP_I + g * BLK_C;
            let slm = BLK_STRIDE_LIQ_M + g * BLK_C;
            let sli = BLK_STRIDE_LIQ_I + g * BLK_C;
            cap_mean_flat[dst..(dst + BLK_C)].copy_from_slice(&bs[scm..(scm + BLK_C)]);
            cap_inv_flat[dst..(dst + BLK_C)].copy_from_slice(&bs[sci..(sci + BLK_C)]);
            liq_mean_flat[dst..(dst + BLK_C)].copy_from_slice(&bs[slm..(slm + BLK_C)]);
            liq_inv_flat[dst..(dst + BLK_C)].copy_from_slice(&bs[sli..(sli + BLK_C)]);
        }
    }

    // 阶段 2b：按行并行顺序写出末尾 6,480 列（完全顺序写，零跨步 cache miss，零堆分配）
    mat.par_chunks_exact_mut(TOTAL_FACTORS)
        .enumerate()
        .for_each(|(pos, row)| {
            let gi = grp_ind[pos] as usize;
            let gc = grp_cap[pos] as usize;
            let gl = grp_liq[pos] as usize;

            let (src_part, grp_part) = row.split_at_mut(pre_group_len);
            let (out_ind, rest) = grp_part.split_at_mut(N_GROUP_SRC_COLS);
            let (out_cap, out_liq) = rest.split_at_mut(N_GROUP_SRC_COLS);

            if gi < 32 {
                let off = gi * N_GROUP_SRC_COLS;
                let ms = &ind_mean_flat[off..(off + N_GROUP_SRC_COLS)];
                let is = &ind_inv_flat[off..(off + N_GROUP_SRC_COLS)];
                for j in 0..N_GROUP_SRC_COLS {
                    let v = unsafe { *src_part.get_unchecked(*src_cols_ref.get_unchecked(j)) };
                    let m = ms[j];
                    if v.is_finite() && m.is_finite() {
                        let inv = is[j];
                        out_ind[j] = if inv > 0.0 {
                            ((v as f64 - m) * inv) as f32
                        } else {
                            0.0
                        };
                    }
                }
            }
            if gc < 10 {
                let off = gc * N_GROUP_SRC_COLS;
                let ms = &cap_mean_flat[off..(off + N_GROUP_SRC_COLS)];
                let is = &cap_inv_flat[off..(off + N_GROUP_SRC_COLS)];
                for j in 0..N_GROUP_SRC_COLS {
                    let v = unsafe { *src_part.get_unchecked(*src_cols_ref.get_unchecked(j)) };
                    let m = ms[j];
                    if v.is_finite() && m.is_finite() {
                        let inv = is[j];
                        out_cap[j] = if inv > 0.0 {
                            ((v as f64 - m) * inv) as f32
                        } else {
                            0.0
                        };
                    }
                }
            }
            if gl < 10 {
                let off = gl * N_GROUP_SRC_COLS;
                let ms = &liq_mean_flat[off..(off + N_GROUP_SRC_COLS)];
                let is = &liq_inv_flat[off..(off + N_GROUP_SRC_COLS)];
                for j in 0..N_GROUP_SRC_COLS {
                    let v = unsafe { *src_part.get_unchecked(*src_cols_ref.get_unchecked(j)) };
                    let m = ms[j];
                    if v.is_finite() && m.is_finite() {
                        let inv = is[j];
                        out_liq[j] = if inv > 0.0 {
                            ((v as f64 - m) * inv) as f32
                        } else {
                            0.0
                        };
                    }
                }
            }
        });

    let codes: Vec<String> = (0..n_stocks)
        .map(|pos| wl.codes[today_snap.sid(pos)].clone())
        .collect();

    (codes, mat)
}
