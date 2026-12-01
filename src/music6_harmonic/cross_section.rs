//! Module D: Zero-Copy In-Place Parallel 3-Scale Cross-Sectional Standardization
//! Reads initialized `[0..n_base]` directly from the `MaybeUninit<f32>` flat matrix and writes
//! `xsm` (full market), `xsi` (Shenwan L1 industry), `xsa` (amount quintile) directly into `[n_base..n_total]`.
//! Eliminates 500 MB intermediate base Vec allocations & 500 MB copy!

use rayon::prelude::*;
use std::mem::MaybeUninit;

#[inline(always)]
fn sanitize_f32(v: f64) -> f32 {
    if v.is_finite() {
        let f = v as f32;
        if f.is_finite() {
            f
        } else {
            f32::NAN
        }
    } else {
        f32::NAN
    }
}

pub fn build_amount_quintiles(turnovers: &[f64]) -> Vec<u8> {
    let n = turnovers.len();
    let mut order: Vec<(f64, usize)> = turnovers
        .iter()
        .enumerate()
        .map(|(i, &t)| (if t.is_finite() { t } else { -1.0 }, i))
        .collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut q = vec![0u8; n];
    if n == 0 {
        return q;
    }
    for (rank, &(_, idx)) in order.iter().enumerate() {
        let bin = ((rank * 5) / n).min(4) as u8;
        q[idx] = bin;
    }
    q
}

/// Fill `[n_base..n_total]` of every stock row in `vals_uninit` in parallel.
///
/// # Safety
/// Every element `vals_uninit[i * n_total + c]` for `i in 0..n_stocks`, `c in 0..n_base`
/// MUST already be initialized before calling this function.
pub unsafe fn fill_cs_in_place_uninit(
    vals_uninit: &mut [MaybeUninit<f32>],
    n_stocks: usize,
    n_base: usize,
    n_total: usize,
    cs_source_indices: &[usize],
    industries: &[u8],
    amt_quintiles: &[u8],
) {
    let n_cs = cs_source_indices.len();
    debug_assert_eq!(n_total, n_base + 3 * n_cs);
    debug_assert_eq!(vals_uninit.len(), n_stocks * n_total);
    if n_stocks == 0 || n_cs == 0 {
        return;
    }

    // Read-only base view (safe: only reads [0..n_base] of each row)
    let base_ptr = vals_uninit.as_ptr() as usize;

    // Step 1: Parallel column-major CS stats & z-score computation across all cs_source_indices
    let cs_cols: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = cs_source_indices
        .par_iter()
        .map(|&src_col| {
            let ptr = base_ptr as *const MaybeUninit<f32>;
            let mut xsm = vec![f32::NAN; n_stocks];
            let mut xsi = vec![f32::NAN; n_stocks];
            let mut xsa = vec![f32::NAN; n_stocks];

            let mut all_sum = 0.0f64;
            let mut all_cnt = 0usize;
            let mut ind_sum = [0.0f64; 32];
            let mut ind_cnt = [0usize; 32];
            let mut q_sum = [0.0f64; 5];
            let mut q_cnt = [0usize; 5];

            for i in 0..n_stocks {
                let v = (*ptr.add(i * n_total + src_col)).assume_init();
                if v.is_finite() {
                    let vf = v as f64;
                    all_sum += vf;
                    all_cnt += 1;
                    let ind = industries[i] as usize;
                    if ind >= 1 && ind < 32 {
                        ind_sum[ind] += vf;
                        ind_cnt[ind] += 1;
                    }
                    let qi = amt_quintiles[i] as usize;
                    if qi < 5 {
                        q_sum[qi] += vf;
                        q_cnt[qi] += 1;
                    }
                }
            }

            let all_mu = if all_cnt >= 3 { all_sum / (all_cnt as f64) } else { 0.0 };
            let mut ind_mu = [0.0f64; 32];
            for g in 1..32 {
                if ind_cnt[g] >= 3 {
                    ind_mu[g] = ind_sum[g] / (ind_cnt[g] as f64);
                }
            }
            let mut q_mu = [0.0f64; 5];
            for g in 0..5 {
                if q_cnt[g] >= 3 {
                    q_mu[g] = q_sum[g] / (q_cnt[g] as f64);
                }
            }

            let mut all_ss = 0.0f64;
            let mut ind_ss = [0.0f64; 32];
            let mut q_ss = [0.0f64; 5];

            for i in 0..n_stocks {
                let v = (*ptr.add(i * n_total + src_col)).assume_init();
                if v.is_finite() {
                    let vf = v as f64;
                    if all_cnt >= 3 {
                        let d = vf - all_mu;
                        all_ss += d * d;
                    }
                    let ind = industries[i] as usize;
                    if ind >= 1 && ind < 32 && ind_cnt[ind] >= 3 {
                        let d = vf - ind_mu[ind];
                        ind_ss[ind] += d * d;
                    }
                    let qi = amt_quintiles[i] as usize;
                    if qi < 5 && q_cnt[qi] >= 3 {
                        let d = vf - q_mu[qi];
                        q_ss[qi] += d * d;
                    }
                }
            }

            let all_sd = if all_cnt >= 3 { (all_ss / (all_cnt as f64)).sqrt() } else { 0.0 };
            let mut ind_sd = [0.0f64; 32];
            for g in 1..32 {
                if ind_cnt[g] >= 3 {
                    ind_sd[g] = (ind_ss[g] / (ind_cnt[g] as f64)).sqrt();
                }
            }
            let mut q_sd = [0.0f64; 5];
            for g in 0..5 {
                if q_cnt[g] >= 3 {
                    q_sd[g] = (q_ss[g] / (q_cnt[g] as f64)).sqrt();
                }
            }

            let all_inv = if all_sd > 1e-12 { 1.0 / all_sd } else { 0.0 };
            for i in 0..n_stocks {
                let v = (*ptr.add(i * n_total + src_col)).assume_init();
                if v.is_finite() {
                    let vf = v as f64;
                    if all_inv > 0.0 {
                        xsm[i] = sanitize_f32((vf - all_mu) * all_inv);
                    }
                    let ind = industries[i] as usize;
                    if ind >= 1 && ind < 32 && ind_sd[ind] > 1e-12 {
                        xsi[i] = sanitize_f32((vf - ind_mu[ind]) / ind_sd[ind]);
                    }
                    let qi = amt_quintiles[i] as usize;
                    if qi < 5 && q_sd[qi] > 1e-12 {
                        xsa[i] = sanitize_f32((vf - q_mu[qi]) / q_sd[qi]);
                    }
                }
            }

            (xsm, xsi, xsa)
        })
        .collect();

    // Step 2: Parallel scatter ONLY the 3*n_cs tail columns into [n_base..n_total] (base untouched!)
    let off_xsm = n_base;
    let off_xsi = n_base + n_cs;
    let off_xsa = n_base + 2 * n_cs;

    vals_uninit
        .par_chunks_mut(n_total)
        .enumerate()
        .for_each(|(i, row)| {
            for k in 0..n_cs {
                let (ref c_m, ref c_i, ref c_a) = cs_cols[k];
                row[off_xsm + k].write(c_m[i]);
                row[off_xsi + k].write(c_i[i]);
                row[off_xsa + k].write(c_a[i]);
            }
        });
}
