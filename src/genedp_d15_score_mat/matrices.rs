//! 第三层：市场行为计分表学习引擎（BLOSUM 多严格度 / 行业专属 / 大小盘分层 / PAM 多步演化 / 零前视收益条件表）
//! 以及当日收盘替换矩阵与漂移度量提取器（90 路并行学习 + 18 路并行当日聚合 + 整数计数核 + 零全局画像堆分配）。
//!
//! 零前视硬约束：
//! `learn_historical_suite` 只接收 `hist_snaps`（全部 `date < target_date`）与 `hist_ctx`（全部 `<= prev_1_date`），
//! 物理签名上完全接触不到 `today_snap`！
//! 全部跨函数传递的大表结构体（`LearnedSuite` / `TodayCloseAggregate`）均以 `Vec` 堆承载，栈尺寸仅 24 B。

use super::data_io::{cxl_available, HistoricalDailyContext, Whitelist};
use super::letters::{MarketDaySnap, ALPHA_USES_CXL, K_STATES, N_ALPHA, N_WIN, WIN_SPECS};
use rayon::prelude::*;
use std::sync::Arc;

pub const N_IND: usize = 32; // 0 = 未知回退市场，1..=31 = 申万一级行业
pub const SCALE_INT: f64 = 100.0; // 浮点计分表 [-4.0, +4.0] 放大 100 倍转 i32 供高精度 SIMD DP

pub type Mat9 = [[f64; K_STATES]; K_STATES];
pub type Mat9Int = [[i32; K_STATES]; K_STATES];

#[inline]
pub fn quantize_mat(m: &Mat9) -> Mat9Int {
    let mut out = [[0i32; K_STATES]; K_STATES];
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            out[i][j] = (m[i][j] * SCALE_INT).round() as i32;
        }
    }
    out
}

/// 手工拍脑袋固定基准计分表（用于对照计算「市场经验计分增益」）
pub fn build_fixed_matrix() -> Mat9 {
    let mut m = [[-0.60f64; K_STATES]; K_STATES];
    m[0][0] = 0.30;
    for x in 1..K_STATES {
        for y in 1..K_STATES {
            if x == y {
                m[x][y] = 0.90;
            } else {
                let camp_x = x <= 4;
                let camp_y = y <= 4;
                if camp_x == camp_y {
                    if (x as i32 - y as i32).abs() == 1 {
                        m[x][y] = 0.25;
                    } else {
                        m[x][y] = 0.0;
                    }
                } else {
                    m[x][y] = -0.60;
                }
            }
        }
    }
    m
}

/// 从对称共现计数矩阵 `counts[9][9]`（f64）计算 BLOSUM 对数奇数比矩阵
pub fn counts_to_blosum(counts: &Mat9, prior_mat: Option<&Mat9>, prior_weight: f64) -> Mat9 {
    let mut sym = [[0.0f64; K_STATES]; K_STATES];
    let mut total = 0.0f64;
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            let v = 0.5 * (counts[i][j] + counts[j][i]);
            sym[i][j] = v;
            total += v;
        }
    }
    if total < 1e-6 {
        return prior_mat.copied().unwrap_or_else(build_fixed_matrix);
    }

    let mut q = [0.0f64; K_STATES];
    for i in 0..K_STATES {
        let mut row_s = 0.0;
        for j in 0..K_STATES {
            row_s += sym[i][j];
        }
        q[i] = row_s / total;
    }

    let eps = 1e-7;
    let mut raw_llr = [[0.0f64; K_STATES]; K_STATES];
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            let p_ij = sym[i][j] / total;
            let expected = q[i] * q[j];
            let ratio = (p_ij + eps) / (expected + eps);
            raw_llr[i][j] = ratio.log2().clamp(-4.0, 4.0);
        }
    }

    if let Some(pm) = prior_mat {
        let alpha = total / (total + prior_weight.max(1.0));
        let one_m_a = 1.0 - alpha;
        let mut blended = [[0.0f64; K_STATES]; K_STATES];
        for i in 0..K_STATES {
            for j in 0..K_STATES {
                blended[i][j] = (alpha * raw_llr[i][j] + one_m_a * pm[i][j]).clamp(-4.0, 4.0);
            }
        }
        blended
    } else {
        raw_llr
    }
}

#[inline]
fn mat_mul_9(a: &Mat9, b: &Mat9) -> Mat9 {
    let mut c = [[0.0f64; K_STATES]; K_STATES];
    for i in 0..K_STATES {
        for k in 0..K_STATES {
            let aik = a[i][k];
            for j in 0..K_STATES {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

#[inline]
fn mat_pow_9(mut base: Mat9, mut exp: usize) -> Mat9 {
    let mut res = [[0.0f64; K_STATES]; K_STATES];
    for i in 0..K_STATES {
        res[i][i] = 1.0;
    }
    while exp > 0 {
        if exp & 1 == 1 {
            res = mat_mul_9(&res, &base);
        }
        exp >>= 1;
        if exp > 0 {
            base = mat_mul_9(&base, &base);
        }
    }
    res
}

/// 仅计算 PAM-20 演化稳态分布 `pi_stat` 与裸转移 `P_raw^3` 谱间隙代理 `spec_gap_proxy`
/// （免算 3 张 81× `log2()` 计分表与 `m5`，数学与 `build_pam_matrices` 返回的后两项逐位等价）
#[inline]
pub fn pam_stat_and_spec_gap(trans: &Mat9) -> ([f64; K_STATES], f64) {
    let mut p_raw = [[0.0f64; K_STATES]; K_STATES];
    let mut row_sums = [0.0f64; K_STATES];
    let mut grand = 0.0f64;
    for i in 0..K_STATES {
        let mut rs = 0.0;
        for j in 0..K_STATES {
            rs += trans[i][j] + 0.05;
        }
        row_sums[i] = rs;
        grand += rs;
        for j in 0..K_STATES {
            p_raw[i][j] = (trans[i][j] + 0.05) / rs;
        }
    }
    let mut pi = [1.0 / (K_STATES as f64); K_STATES];
    if grand > 0.0 {
        for i in 0..K_STATES {
            pi[i] = row_sums[i] / grand;
        }
    }

    let mu = 0.08f64;
    let mut m1 = [[0.0f64; K_STATES]; K_STATES];
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            m1[i][j] = (if i == j { 1.0 - mu } else { 0.0 }) + mu * p_raw[i][j];
        }
    }
    let m20 = mat_pow_9(m1, 20);
    let p_raw3 = mat_pow_9(p_raw, 3);

    let mut diff_sq = 0.0;
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            let d = p_raw3[i][j] - pi[j];
            diff_sq += d * d;
        }
    }
    let spec_gap_proxy = (1.0 - (diff_sq / (K_STATES as f64)).sqrt()).clamp(0.0, 1.0);

    let mut pi_stat = [0.0f64; K_STATES];
    for j in 0..K_STATES {
        let mut s = 0.0;
        for i in 0..K_STATES {
            s += pi[i] * m20[i][j];
        }
        pi_stat[j] = s;
    }
    (pi_stat, spec_gap_proxy)
}

pub fn build_pam_matrices(trans: &Mat9) -> (Mat9, Mat9, Mat9, [f64; K_STATES], f64) {
    let mut p_raw = [[0.0f64; K_STATES]; K_STATES];
    let mut row_sums = [0.0f64; K_STATES];
    let mut grand = 0.0f64;
    for i in 0..K_STATES {
        let mut rs = 0.0;
        for j in 0..K_STATES {
            let v = trans[i][j] + 0.05;
            rs += v;
        }
        row_sums[i] = rs;
        grand += rs;
        for j in 0..K_STATES {
            p_raw[i][j] = (trans[i][j] + 0.05) / rs;
        }
    }
    let mut pi = [1.0 / (K_STATES as f64); K_STATES];
    if grand > 0.0 {
        for i in 0..K_STATES {
            pi[i] = row_sums[i] / grand;
        }
    }

    let mu = 0.08f64;
    let mut m1 = [[0.0f64; K_STATES]; K_STATES];
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            m1[i][j] = (if i == j { 1.0 - mu } else { 0.0 }) + mu * p_raw[i][j];
        }
    }
    let m5 = mat_pow_9(m1, 5);
    let m20 = mat_pow_9(m1, 20);

    let to_pam_score = |mk: &Mat9| -> Mat9 {
        let mut s = [[0.0f64; K_STATES]; K_STATES];
        let eps = 1e-7;
        for i in 0..K_STATES {
            for j in 0..K_STATES {
                let joint = 0.5 * (pi[i] * mk[i][j] + pi[j] * mk[j][i]);
                let indep = pi[i] * pi[j];
                s[i][j] = ((joint + eps) / (indep + eps)).log2().clamp(-4.0, 4.0);
            }
        }
        s
    };

    let p_raw3 = mat_pow_9(p_raw, 3);
    let mut diff_sq = 0.0;
    for i in 0..K_STATES {
        for j in 0..K_STATES {
            let d = p_raw3[i][j] - pi[j];
            diff_sq += d * d;
        }
    }
    let spec_gap_proxy = (1.0 - (diff_sq / (K_STATES as f64)).sqrt()).clamp(0.0, 1.0);

    let mut pi_stat = [0.0f64; K_STATES];
    for j in 0..K_STATES {
        let mut s = 0.0;
        for i in 0..K_STATES {
            s += pi[i] * m20[i][j];
        }
        pi_stat[j] = s;
    }

    (
        to_pam_score(&m1),
        to_pam_score(&m5),
        to_pam_score(&m20),
        pi_stat,
        spec_gap_proxy,
    )
}

#[derive(Clone)]
pub struct StreamLearnedTables {
    pub fixed: Mat9,
    pub mkt_b45: Mat9,
    pub mkt_b62: Mat9,
    pub mkt_b80: Mat9,
    pub ind_b62: Vec<Mat9>, // len = N_IND (32)
    pub cap_large: Mat9,
    pub cap_small: Mat9,
    pub pam1: Mat9,
    pub pam5: Mat9,
    pub pam20: Mat9,
    pub sup_up: Mat9,
    pub sup_dn: Mat9,
    pub sup_diff: Mat9,
    pub mkt_prev1_only: Mat9,
    pub mkt_prev5_only: Mat9,
}

/// 全部 18 条流的历史计分表家族（`Vec` 堆承载，栈大小 24 B，避免 160 KB 大栈帧）
pub struct LearnedSuite {
    pub streams: Vec<StreamLearnedTables>,
}

impl LearnedSuite {
    #[inline(always)]
    pub fn get(&self, wi: usize, ai: usize) -> &StreamLearnedTables {
        &self.streams[wi * N_ALPHA + ai]
    }
}

#[derive(Clone)]
pub struct StockHistProfile {
    pub counts_5d: Mat9,
    pub trans_5d: Mat9,
    pub counts_prev1: Mat9,
    pub trans_prev1: Mat9,
    pub has_5d: bool,
    pub has_prev1: bool,
}

impl Default for StockHistProfile {
    fn default() -> Self {
        Self {
            counts_5d: [[0.0; K_STATES]; K_STATES],
            trans_5d: [[0.0; K_STATES]; K_STATES],
            counts_prev1: [[0.0; K_STATES]; K_STATES],
            trans_prev1: [[0.0; K_STATES]; K_STATES],
            has_5d: false,
            has_prev1: false,
        }
    }
}

/// 整数 2 倍加速计数（所有步长为 1.0 或 0.5，2 倍整数零舍入且比 f64 读改写快 3x，100% 逐位一致！）
#[inline]
pub fn extract_seq_counts_u32(
    seq: &[u8],
) -> (
    [[u32; K_STATES]; K_STATES],
    [[u32; K_STATES]; K_STATES],
    [u32; K_STATES],
) {
    let mut co2 = [[0u32; K_STATES]; K_STATES];
    let mut tr = [[0u32; K_STATES]; K_STATES];
    let mut marg = [0u32; K_STATES];
    let n = seq.len();
    if n == 0 {
        return (co2, tr, marg);
    }
    for &b in seq {
        marg[b as usize] += 1;
    }
    for i in 0..n.saturating_sub(1) {
        let a = seq[i] as usize;
        let b = seq[i + 1] as usize;
        tr[a][b] += 1;
        co2[a][b] += 2;
        co2[b][a] += 2;
    }
    for i in 0..n.saturating_sub(2) {
        let a = seq[i] as usize;
        let b2 = seq[i + 2] as usize;
        co2[a][b2] += 1;
        co2[b2][a] += 1;
    }
    let half = n / 2;
    for i in 0..half {
        let a = seq[i] as usize;
        let b = seq[i + half] as usize;
        co2[a][b] += 1;
        co2[b][a] += 1;
    }
    (co2, tr, marg)
}

#[inline]
pub fn extract_seq_counts(seq: &[u8]) -> (Mat9, Mat9, [f64; K_STATES]) {
    let (co2, tr_u, marg_u) = extract_seq_counts_u32(seq);
    let mut co = [[0.0f64; K_STATES]; K_STATES];
    let mut tr = [[0.0f64; K_STATES]; K_STATES];
    let mut marg = [0.0f64; K_STATES];
    for x in 0..K_STATES {
        marg[x] = marg_u[x] as f64;
        for y in 0..K_STATES {
            co[x][y] = (co2[x][y] as f64) * 0.5;
            tr[x][y] = tr_u[x][y] as f64;
        }
    }
    (co, tr, marg)
}

/// 按需在栈上汇总单只股票单条流的 5 日历史画像（零全局 270 MB 堆分配，严格只读 `< target_date` 的 `hist_snaps`！）
#[inline]
pub fn build_stock_stream_profile(
    sid: usize,
    wi: usize,
    ai: usize,
    hist_snaps: &[Arc<MarketDaySnap>],
    hist_luts: &[Vec<u32>],
) -> StockHistProfile {
    let n_hist = hist_snaps.len();
    let l = WIN_SPECS[wi].2;
    let mut co5_2 = [[0u32; K_STATES]; K_STATES];
    let mut tr5 = [[0u32; K_STATES]; K_STATES];
    let mut co_p1_2 = [[0u32; K_STATES]; K_STATES];
    let mut tr_p1 = [[0u32; K_STATES]; K_STATES];
    let mut has_5d = false;
    let mut has_prev1 = false;

    for d_idx in 0..n_hist {
        let pos = hist_luts[d_idx][sid];
        if pos == u32::MAX {
            continue;
        }
        let seq = hist_snaps[d_idx].seq(pos as usize, wi, ai);
        let (co2, tr, _) = extract_seq_counts_u32(seq);
        has_5d = true;
        for x in 0..K_STATES {
            for y in 0..K_STATES {
                co5_2[x][y] += co2[x][y];
                tr5[x][y] += tr[x][y];
            }
        }
        if d_idx + 1 == n_hist {
            has_prev1 = true;
            co_p1_2 = co2;
            tr_p1 = tr;
        }
        if d_idx > 0 {
            let prev_pos = hist_luts[d_idx - 1][sid];
            if prev_pos != u32::MAX {
                let pseq = hist_snaps[d_idx - 1].seq(prev_pos as usize, wi, ai);
                for b in 0..l {
                    let ux = seq[b] as usize;
                    let vx = pseq[b] as usize;
                    co5_2[ux][vx] += 1;
                    co5_2[vx][ux] += 1;
                }
            }
        }
    }

    let mut prof = StockHistProfile {
        has_5d,
        has_prev1,
        ..Default::default()
    };
    if has_5d {
        for x in 0..K_STATES {
            for y in 0..K_STATES {
                prof.counts_5d[x][y] = (co5_2[x][y] as f64) * 0.5;
                prof.trans_5d[x][y] = tr5[x][y] as f64;
            }
        }
    }
    if has_prev1 {
        for x in 0..K_STATES {
            for y in 0..K_STATES {
                prof.counts_prev1[x][y] = (co_p1_2[x][y] as f64) * 0.5;
                prof.trans_prev1[x][y] = tr_p1[x][y] as f64;
            }
        }
    }
    prof
}

#[derive(Clone, Copy, Default)]
pub struct MatSummary {
    pub diag_mean: f64,
    pub off_pos_mean: f64,
    pub pair_entropy: f64,
    pub spec_top1_ratio: f64,
    pub asym_norm: f64,
}

/// 仅提取 8×8 有效状态的 `(diag_mean, off_pos_mean)`（支柱 B 参考表预计算专用，零幂迭代与 `ln`）
#[inline]
pub fn mat_diag_and_off_pos_mean(s_mat: &Mat9) -> (f64, f64) {
    let mut diag_s = 0.0;
    let mut off_pos_s = 0.0;
    for i in 1..K_STATES {
        diag_s += s_mat[i][i];
        for j in 1..K_STATES {
            if i != j && s_mat[i][j] > 0.0 {
                off_pos_s += s_mat[i][j];
            }
        }
    }
    (diag_s / 8.0, off_pos_s / 56.0)
}

pub fn summarize_matrix(s_mat: &Mat9, co_counts: &Mat9, dir_trans: &Mat9) -> MatSummary {
    let (diag_mean, off_pos_mean) = mat_diag_and_off_pos_mean(s_mat);

    let mut tot = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            tot += co_counts[i][j];
        }
    }
    let mut ent = 0.0;
    if tot > 1e-6 {
        for i in 1..K_STATES {
            for j in 1..K_STATES {
                let p = co_counts[i][j] / tot;
                if p > 1e-12 {
                    ent -= p * p.ln();
                }
            }
        }
        ent /= (64.0f64).ln();
    }

    let mut mean_all = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            mean_all += s_mat[i][j];
        }
    }
    mean_all /= 64.0;
    let mut a8 = [[0.0f64; 8]; 8];
    let mut frob2 = 0.0;
    for i in 0..8 {
        for j in 0..8 {
            let v = 0.5 * (s_mat[i + 1][j + 1] + s_mat[j + 1][i + 1]) - mean_all;
            a8[i][j] = v;
            frob2 += v * v;
        }
    }
    let mut spec_top1_ratio = 0.0;
    if frob2 > 1e-12 {
        let mut v = [1.0 / (8.0f64).sqrt(); 8];
        for _ in 0..10 {
            let mut u = [0.0f64; 8];
            for r in 0..8 {
                let mut s = 0.0;
                for c in 0..8 {
                    s += a8[r][c] * v[c];
                }
                u[r] = s;
            }
            let mut w = [0.0f64; 8];
            let mut norm2 = 0.0;
            for r in 0..8 {
                let mut s = 0.0;
                for c in 0..8 {
                    s += a8[r][c] * u[c];
                }
                w[r] = s;
                norm2 += s * s;
            }
            let nrm = norm2.sqrt();
            if nrm < 1e-15 {
                break;
            }
            for r in 0..8 {
                v[r] = w[r] / nrm;
            }
        }
        let mut rayleigh = 0.0;
        for r in 0..8 {
            let mut s = 0.0;
            for c in 0..8 {
                s += a8[r][c] * v[c];
            }
            rayleigh += s * s;
        }
        spec_top1_ratio = (rayleigh / frob2).clamp(0.0, 1.0);
    }

    let mut tr_tot = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            tr_tot += dir_trans[i][j];
        }
    }
    let mut asym_sq = 0.0;
    if tr_tot > 1e-6 {
        for i in 1..K_STATES {
            for j in (i + 1)..K_STATES {
                let d = (dir_trans[i][j] - dir_trans[j][i]) / tr_tot;
                asym_sq += d * d;
            }
        }
    }

    MatSummary {
        diag_mean,
        off_pos_mean,
        pair_entropy: ent,
        spec_top1_ratio,
        asym_norm: asym_sq.sqrt(),
    }
}

#[inline]
pub fn frob_and_cos_8x8(a: &Mat9, b: &Mat9) -> (f64, f64) {
    let mut ma = 0.0;
    let mut mb = 0.0;
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            ma += a[i][j];
            mb += b[i][j];
        }
    }
    ma /= 64.0;
    mb /= 64.0;
    let (mut d2, mut va, mut vb, mut cov) = (0.0, 0.0, 0.0, 0.0);
    for i in 1..K_STATES {
        for j in 1..K_STATES {
            let diff = a[i][j] - b[i][j];
            d2 += diff * diff;
            let da = a[i][j] - ma;
            let db = b[i][j] - mb;
            va += da * da;
            vb += db * db;
            cov += da * db;
        }
    }
    let frob = (d2 / 64.0).sqrt();
    let cos = if va > 1e-12 && vb > 1e-12 {
        (cov / (va * vb).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (frob, cos)
}

#[inline]
fn add_mat9(dst: &mut Mat9, src: &Mat9) {
    for x in 0..K_STATES {
        for y in 0..K_STATES {
            dst[x][y] += src[x][y];
        }
    }
}

/// 单日单流的历史计数包（用于 90 路并行统计后按确定性 `d_idx` 顺序规约）
struct DayStreamCounts {
    cnt_b45: Mat9,
    cnt_b62: Mat9,
    cnt_b80: Mat9,
    cnt_ind: Vec<Mat9>,
    cnt_large: Mat9,
    cnt_small: Mat9,
    cnt_pam_trans: Mat9,
    cnt_sup_up: Mat9,
    cnt_sup_dn: Mat9,
    cnt_prev1: Mat9,
    cnt_prev5: Mat9,
}

/// 严格从历史 `t-5..t-1` 快照学习全部 18 条流的计分表（90 路并行 + 确定性规约，零全局 `stock_profiles` 分配！）
pub fn learn_historical_suite(
    target_date: i64,
    wl: &Whitelist,
    hist_snaps: &[Arc<MarketDaySnap>],
    hist_ctx: &HistoricalDailyContext,
) -> (LearnedSuite, Vec<Vec<u32>>) {
    let n_hist = hist_snaps.len();
    assert!(n_hist >= 2, "至少需要 2 个历史交易日学习计分表");
    for hs in hist_snaps {
        assert!(
            hs.date < target_date,
            "FATAL 零前视拦截: 历史快照日期 {} >= 目标日 {}",
            hs.date,
            target_date
        );
    }
    let earliest_date = hist_snaps[0].date;
    let n_wl = wl.codes.len();
    let luts: Vec<Vec<u32>> = hist_snaps.iter().map(|s| s.sid_lookup(n_wl)).collect();
    let cxl_ok_vec: Vec<bool> = wl
        .codes
        .iter()
        .map(|c| cxl_available(c, earliest_date, target_date))
        .collect();

    // 90 路并行：按 (wi, ai, d_idx) 全部铺满工作线程池
    let tasks_90: Vec<(usize, usize, usize)> = (0..N_WIN)
        .flat_map(|wi| {
            (0..N_ALPHA).flat_map(move |ai| (0..n_hist).map(move |d_idx| (wi, ai, d_idx)))
        })
        .collect();

    let day_counts: Vec<DayStreamCounts> = tasks_90
        .par_iter()
        .map(|&(wi, ai, d_idx)| {
            let l = WIN_SPECS[wi].2;
            let uses_cxl = ALPHA_USES_CXL[ai];
            let snap = &hist_snaps[d_idx];
            let lut = &luts[d_idx];

            // 整数累加器加速热循环（所有权重均为 1.0，零舍入！）
            let mut u_pam = [[0u32; K_STATES]; K_STATES];
            let mut u_prev1 = [[0u32; K_STATES]; K_STATES];
            let mut u_prev5 = [[0u32; K_STATES]; K_STATES];
            let mut u_large = [[0u32; K_STATES]; K_STATES];
            let mut u_small = [[0u32; K_STATES]; K_STATES];
            let mut u_sup_up = [[0u32; K_STATES]; K_STATES];
            let mut u_sup_dn = [[0u32; K_STATES]; K_STATES];
            let mut u_b45 = [[0u32; K_STATES]; K_STATES];
            let mut u_b62 = [[0u32; K_STATES]; K_STATES];
            let mut u_b80 = [[0u32; K_STATES]; K_STATES];
            let mut u_ind = vec![[[0u32; K_STATES]; K_STATES]; N_IND];

            let mut ind_bin_cnt = vec![[0u16; K_STATES]; N_IND * l];
            let is_last_hist = d_idx + 1 == n_hist;
            let is_first_hist = d_idx == 0;
            let out_lbl_slice = if d_idx < hist_ctx.hist_outcome_label.len() {
                Some(hist_ctx.hist_outcome_label[d_idx].as_slice())
            } else {
                None
            };

            for sid in 0..n_wl {
                let pos = lut[sid];
                if pos == u32::MAX {
                    continue;
                }
                if uses_cxl && !cxl_ok_vec[sid] {
                    continue;
                }
                let seq = snap.seq(pos as usize, wi, ai);
                let ind = hist_ctx.industry[sid] as usize;
                let cap_r = hist_ctx.cap_regime[sid];
                let out_lbl = out_lbl_slice.map_or(255, |s| s[sid]);

                if ind > 0 && ind < N_IND {
                    let ind_off = ind * l;
                    for b in 0..l {
                        let x = seq[b] as usize;
                        let cell = &mut ind_bin_cnt[ind_off + b][x];
                        *cell = cell.saturating_add(1);
                    }
                }

                // 单趟相邻步转移统计
                let mut tr_local = [[0u16; K_STATES]; K_STATES];
                for b in 0..(l - 1) {
                    let x = seq[b] as usize;
                    let y = seq[b + 1] as usize;
                    tr_local[x][y] += 1;
                }
                for x in 0..K_STATES {
                    for y in 0..K_STATES {
                        let c = tr_local[x][y] as u32;
                        if c == 0 {
                            continue;
                        }
                        u_pam[x][y] += c;
                        if is_last_hist {
                            u_prev1[x][y] += c;
                            u_prev1[y][x] += c;
                        }
                        if is_first_hist {
                            u_prev5[x][y] += c;
                            u_prev5[y][x] += c;
                        }
                        if cap_r == 2 {
                            u_large[x][y] += c;
                            u_large[y][x] += c;
                        } else if cap_r == 0 {
                            u_small[x][y] += c;
                            u_small[y][x] += c;
                        }
                        if out_lbl == 2 {
                            u_sup_up[x][y] += c;
                            u_sup_up[y][x] += c;
                        } else if out_lbl == 0 {
                            u_sup_dn[x][y] += c;
                            u_sup_dn[y][x] += c;
                        }
                    }
                }

                // 跨日同股保守块共现（d_idx 与 d_idx - 1）
                if d_idx > 0 {
                    let prev_pos = luts[d_idx - 1][sid];
                    if prev_pos != u32::MAX {
                        let pseq = hist_snaps[d_idx - 1].seq(prev_pos as usize, wi, ai);
                        let blk = 12usize;
                        let mut s0 = 0usize;
                        while s0 < l {
                            let s1 = (s0 + blk).min(l);
                            let mut camp_match = 0usize;
                            let mut active_n = 0usize;
                            for b in s0..s1 {
                                let u = seq[b];
                                let v = pseq[b];
                                if u != 0 || v != 0 {
                                    active_n += 1;
                                    if (u == v)
                                        || ((1..=4).contains(&u) && (1..=4).contains(&v))
                                        || (u >= 5 && v >= 5)
                                    {
                                        camp_match += 1;
                                    }
                                }
                            }
                            if active_n >= 4 {
                                let ratio = camp_match as f64 / active_n as f64;
                                if ratio >= 0.45 {
                                    let ge62 = ratio >= 0.62;
                                    let ge80 = ratio >= 0.80;
                                    for b in s0..s1 {
                                        let ux = seq[b] as usize;
                                        let vx = pseq[b] as usize;
                                        u_b45[ux][vx] += 1;
                                        u_b45[vx][ux] += 1;
                                        if ge62 {
                                            u_b62[ux][vx] += 1;
                                            u_b62[vx][ux] += 1;
                                            if ind > 0 && ind < N_IND {
                                                u_ind[ind][ux][vx] += 1;
                                                u_ind[ind][vx][ux] += 1;
                                            }
                                            if cap_r == 2 {
                                                u_large[ux][vx] += 1;
                                                u_large[vx][ux] += 1;
                                            } else if cap_r == 0 {
                                                u_small[ux][vx] += 1;
                                                u_small[vx][ux] += 1;
                                            }
                                            if ge80 {
                                                u_b80[ux][vx] += 1;
                                                u_b80[vx][ux] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            s0 += blk;
                        }
                    }
                }
            }

            let mut dc = DayStreamCounts {
                cnt_b45: [[0.0f64; K_STATES]; K_STATES],
                cnt_b62: [[0.0f64; K_STATES]; K_STATES],
                cnt_b80: [[0.0f64; K_STATES]; K_STATES],
                cnt_ind: vec![[[0.0f64; K_STATES]; K_STATES]; N_IND],
                cnt_large: [[0.0f64; K_STATES]; K_STATES],
                cnt_small: [[0.0f64; K_STATES]; K_STATES],
                cnt_pam_trans: [[0.0f64; K_STATES]; K_STATES],
                cnt_sup_up: [[0.0f64; K_STATES]; K_STATES],
                cnt_sup_dn: [[0.0f64; K_STATES]; K_STATES],
                cnt_prev1: [[0.0f64; K_STATES]; K_STATES],
                cnt_prev5: [[0.0f64; K_STATES]; K_STATES],
            };
            for x in 0..K_STATES {
                for y in 0..K_STATES {
                    dc.cnt_pam_trans[x][y] = u_pam[x][y] as f64;
                    dc.cnt_prev1[x][y] = u_prev1[x][y] as f64;
                    dc.cnt_prev5[x][y] = u_prev5[x][y] as f64;
                    dc.cnt_large[x][y] = u_large[x][y] as f64;
                    dc.cnt_small[x][y] = u_small[x][y] as f64;
                    dc.cnt_sup_up[x][y] = u_sup_up[x][y] as f64;
                    dc.cnt_sup_dn[x][y] = u_sup_dn[x][y] as f64;
                    dc.cnt_b45[x][y] = u_b45[x][y] as f64;
                    dc.cnt_b62[x][y] = u_b62[x][y] as f64;
                    dc.cnt_b80[x][y] = u_b80[x][y] as f64;
                }
            }
            for ind in 1..N_IND {
                for x in 0..K_STATES {
                    for y in 0..K_STATES {
                        dc.cnt_ind[ind][x][y] = u_ind[ind][x][y] as f64;
                    }
                }
            }

            // (B) 同行业横截面保守块共现（严格与原版相同顺序累加）
            for ind in 1..N_IND {
                let ind_off = ind * l;
                for b in 0..l {
                    let c = &ind_bin_cnt[ind_off + b];
                    let bull_cnt = (c[1] as u32) + (c[2] as u32) + (c[3] as u32) + (c[4] as u32);
                    let bear_cnt = (c[5] as u32) + (c[6] as u32) + (c[7] as u32) + (c[8] as u32);
                    let non_zero = bull_cnt + bear_cnt;
                    if non_zero < 6 {
                        continue;
                    }
                    let agree = bull_cnt.max(bear_cnt) as f64 / non_zero as f64;
                    if agree < 0.45 {
                        continue;
                    }
                    let tot_stocks = (non_zero + c[0] as u32) as f64;
                    let scale = 1.0 / tot_stocks.max(1.0);
                    let ge62 = agree >= 0.62;
                    let ge80 = agree >= 0.80;
                    for x in 0..K_STATES {
                        let cx = c[x] as f64;
                        if cx == 0.0 {
                            continue;
                        }
                        let same_pairs = cx * (cx - 1.0) * scale;
                        dc.cnt_b45[x][x] += same_pairs;
                        if ge62 {
                            dc.cnt_b62[x][x] += same_pairs;
                            dc.cnt_ind[ind][x][x] += same_pairs;
                            if ge80 {
                                dc.cnt_b80[x][x] += same_pairs;
                            }
                        }
                        for y in (x + 1)..K_STATES {
                            let cy = c[y] as f64;
                            if cy == 0.0 {
                                continue;
                            }
                            let cross = cx * cy * scale;
                            dc.cnt_b45[x][y] += cross;
                            dc.cnt_b45[y][x] += cross;
                            if ge62 {
                                dc.cnt_b62[x][y] += cross;
                                dc.cnt_b62[y][x] += cross;
                                dc.cnt_ind[ind][x][y] += cross;
                                dc.cnt_ind[ind][y][x] += cross;
                                if ge80 {
                                    dc.cnt_b80[x][y] += cross;
                                    dc.cnt_b80[y][x] += cross;
                                }
                            }
                        }
                    }
                }
            }

            dc
        })
        .collect();

    // 按 18 条流并行、严格按 d_idx = 0..n_hist 确定性规约并合成计分表家族
    let learned_vec: Vec<StreamLearnedTables> = (0..(N_WIN * N_ALPHA))
        .into_par_iter()
        .map(|wa_idx| {
            let base = wa_idx * n_hist;
            let mut cnt_b45 = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_b62 = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_b80 = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_ind = vec![[[0.0f64; K_STATES]; K_STATES]; N_IND];
            let mut cnt_large = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_small = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_pam_trans = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_sup_up = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_sup_dn = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_prev1 = [[0.0f64; K_STATES]; K_STATES];
            let mut cnt_prev5 = [[0.0f64; K_STATES]; K_STATES];

            for d_idx in 0..n_hist {
                let dc = &day_counts[base + d_idx];
                add_mat9(&mut cnt_b45, &dc.cnt_b45);
                add_mat9(&mut cnt_b62, &dc.cnt_b62);
                add_mat9(&mut cnt_b80, &dc.cnt_b80);
                for ind in 1..N_IND {
                    add_mat9(&mut cnt_ind[ind], &dc.cnt_ind[ind]);
                }
                add_mat9(&mut cnt_large, &dc.cnt_large);
                add_mat9(&mut cnt_small, &dc.cnt_small);
                add_mat9(&mut cnt_pam_trans, &dc.cnt_pam_trans);
                add_mat9(&mut cnt_sup_up, &dc.cnt_sup_up);
                add_mat9(&mut cnt_sup_dn, &dc.cnt_sup_dn);
                add_mat9(&mut cnt_prev1, &dc.cnt_prev1);
                add_mat9(&mut cnt_prev5, &dc.cnt_prev5);
            }

            let fixed = build_fixed_matrix();
            let mkt_b45 = counts_to_blosum(&cnt_b45, Some(&fixed), 50.0);
            let mkt_b62 = counts_to_blosum(&cnt_b62, Some(&mkt_b45), 50.0);
            let mkt_b80 = counts_to_blosum(&cnt_b80, Some(&mkt_b62), 50.0);

            let mut ind_b62 = vec![mkt_b62; N_IND];
            for ind in 1..N_IND {
                ind_b62[ind] = counts_to_blosum(&cnt_ind[ind], Some(&mkt_b62), 1500.0);
            }
            let cap_large = counts_to_blosum(&cnt_large, Some(&mkt_b62), 1500.0);
            let cap_small = counts_to_blosum(&cnt_small, Some(&mkt_b62), 1500.0);
            let (pam1, pam5, pam20, _, _) = build_pam_matrices(&cnt_pam_trans);

            let sup_up = counts_to_blosum(&cnt_sup_up, Some(&mkt_b62), 2000.0);
            let sup_dn = counts_to_blosum(&cnt_sup_dn, Some(&mkt_b62), 2000.0);
            let mut sup_diff = [[0.0f64; K_STATES]; K_STATES];
            for i in 0..K_STATES {
                for j in 0..K_STATES {
                    sup_diff[i][j] = (2.5 * (sup_up[i][j] - sup_dn[i][j])).clamp(-4.0, 4.0);
                }
            }

            let mkt_prev1_only = counts_to_blosum(&cnt_prev1, Some(&mkt_b62), 500.0);
            let mkt_prev5_only = counts_to_blosum(&cnt_prev5, Some(&mkt_b62), 500.0);

            StreamLearnedTables {
                fixed,
                mkt_b45,
                mkt_b62,
                mkt_b80,
                ind_b62,
                cap_large,
                cap_small,
                pam1,
                pam5,
                pam20,
                sup_up,
                sup_dn,
                sup_diff,
                mkt_prev1_only,
                mkt_prev5_only,
            }
        })
        .collect();

    (LearnedSuite { streams: learned_vec }, luts)
}

pub struct StreamTodayAgg {
    pub mkt_today: Mat9,
    pub ind_today: Vec<Mat9>,
    pub ind_bin_counts: Vec<Vec<[u16; K_STATES]>>,
    pub mkt_bin_counts: Vec<[u16; K_STATES]>,
}

/// 截至 `t` 收盘的当日行业与全市场观测计分表（仅用于支柱 C 计算个股漂移与行业/市场漂移的共振与背离，绝不用于支柱 A 的 DP 比对！）
pub struct TodayCloseAggregate {
    pub streams: Vec<StreamTodayAgg>,
}

impl TodayCloseAggregate {
    #[inline(always)]
    pub fn get(&self, wi: usize, ai: usize) -> &StreamTodayAgg {
        &self.streams[wi * N_ALPHA + ai]
    }
}

/// 18 路全面并行化的当日收盘观测聚合
pub fn build_today_close_aggregate(
    wl: &Whitelist,
    earliest_date: i64,
    target_date: i64,
    today_snap: &MarketDaySnap,
    hist_ctx: &HistoricalDailyContext,
    hist_tables: &LearnedSuite,
) -> TodayCloseAggregate {
    let n_today = today_snap.n_stocks();
    let cxl_ok_today: Vec<bool> = (0..n_today)
        .map(|pos| cxl_available(&wl.codes[today_snap.sid(pos)], earliest_date, target_date))
        .collect();
    let ind_today_arr: Vec<usize> = (0..n_today)
        .map(|pos| hist_ctx.industry[today_snap.sid(pos)] as usize)
        .collect();

    let pairs_wa: Vec<(usize, usize)> = (0..N_WIN)
        .flat_map(|wi| (0..N_ALPHA).map(move |ai| (wi, ai)))
        .collect();

    let agg_vec: Vec<StreamTodayAgg> = pairs_wa
        .par_iter()
        .map(|&(wi, ai)| {
            let l = WIN_SPECS[wi].2;
            let uses_cxl = ALPHA_USES_CXL[ai];
            let mut mkt_bin_counts = vec![[0u16; K_STATES]; l];
            let mut ind_bin_counts: Vec<Vec<[u16; K_STATES]>> =
                (0..N_IND).map(|_| vec![[0u16; K_STATES]; l]).collect();

            let mut u_mkt_cnt = [[0u32; K_STATES]; K_STATES];
            let mut u_ind_cnt = vec![[[0u32; K_STATES]; K_STATES]; N_IND];

            let half = l / 2;
            let blk = 12usize;

            for pos in 0..n_today {
                if uses_cxl && !cxl_ok_today[pos] {
                    continue;
                }
                let seq = today_snap.seq(pos, wi, ai);
                let ind = ind_today_arr[pos];
                for b in 0..l {
                    let x = seq[b] as usize;
                    mkt_bin_counts[b][x] = mkt_bin_counts[b][x].saturating_add(1);
                }
                if ind > 0 && ind < N_IND {
                    let ibc = &mut ind_bin_counts[ind];
                    for b in 0..l {
                        let x = seq[b] as usize;
                        ibc[b][x] = ibc[b][x].saturating_add(1);
                    }
                }

                let mut s0 = 0usize;
                while s0 + blk <= half {
                    let s1 = s0 + blk;
                    let mut camp_match = 0usize;
                    let mut active_n = 0usize;
                    for b in s0..s1 {
                        let u = seq[b];
                        let v = seq[b + half];
                        if u != 0 || v != 0 {
                            active_n += 1;
                            if (u == v)
                                || ((1..=4).contains(&u) && (1..=4).contains(&v))
                                || (u >= 5 && v >= 5)
                            {
                                camp_match += 1;
                            }
                        }
                    }
                    if active_n >= 4 && (camp_match as f64 / active_n as f64) >= 0.62 {
                        for b in s0..s1 {
                            let ux = seq[b] as usize;
                            let vx = seq[b + half] as usize;
                            u_mkt_cnt[ux][vx] += 1;
                            u_mkt_cnt[vx][ux] += 1;
                            if ind > 0 && ind < N_IND {
                                u_ind_cnt[ind][ux][vx] += 1;
                                u_ind_cnt[ind][vx][ux] += 1;
                            }
                        }
                    }
                    s0 += blk;
                }
            }

            let mut mkt_cnt = [[0.0f64; K_STATES]; K_STATES];
            let mut ind_cnt = vec![[[0.0f64; K_STATES]; K_STATES]; N_IND];
            for x in 0..K_STATES {
                for y in 0..K_STATES {
                    mkt_cnt[x][y] = u_mkt_cnt[x][y] as f64;
                }
            }
            for ind in 1..N_IND {
                for x in 0..K_STATES {
                    for y in 0..K_STATES {
                        ind_cnt[ind][x][y] = u_ind_cnt[ind][x][y] as f64;
                    }
                }
            }

            for ind in 1..N_IND {
                let ibc = &ind_bin_counts[ind];
                for b in 0..l {
                    let c = &ibc[b];
                    let bull_cnt = (c[1] as u32) + (c[2] as u32) + (c[3] as u32) + (c[4] as u32);
                    let bear_cnt = (c[5] as u32) + (c[6] as u32) + (c[7] as u32) + (c[8] as u32);
                    let non_zero = bull_cnt + bear_cnt;
                    if non_zero < 6 {
                        continue;
                    }
                    let agree = bull_cnt.max(bear_cnt) as f64 / non_zero as f64;
                    if agree < 0.62 {
                        continue;
                    }
                    let tot_stocks = (non_zero + c[0] as u32) as f64;
                    let scale = 1.0 / tot_stocks.max(1.0);
                    for x in 0..K_STATES {
                        let cx = c[x] as f64;
                        if cx == 0.0 {
                            continue;
                        }
                        let same_p = cx * (cx - 1.0) * scale;
                        mkt_cnt[x][x] += same_p;
                        ind_cnt[ind][x][x] += same_p;
                        for y in (x + 1)..K_STATES {
                            let cy = c[y] as f64;
                            if cy == 0.0 {
                                continue;
                            }
                            let cross_p = cx * cy * scale;
                            mkt_cnt[x][y] += cross_p;
                            mkt_cnt[y][x] += cross_p;
                            ind_cnt[ind][x][y] += cross_p;
                            ind_cnt[ind][y][x] += cross_p;
                        }
                    }
                }
            }

            let base_mkt = counts_to_blosum(&mkt_cnt, Some(&hist_tables.get(wi, ai).mkt_b62), 50.0);
            let mut ind_t = vec![base_mkt; N_IND];
            for ind in 1..N_IND {
                ind_t[ind] = counts_to_blosum(&ind_cnt[ind], Some(&base_mkt), 250.0);
            }

            StreamTodayAgg {
                mkt_today: base_mkt,
                ind_today: ind_t,
                ind_bin_counts,
                mkt_bin_counts,
            }
        })
        .collect();

    TodayCloseAggregate { streams: agg_vec }
}
