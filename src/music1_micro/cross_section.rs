use rayon::prelude::*;
use std::mem::MaybeUninit;

/// Deterministically assigns 5 turnover quantile buckets (0..5) with tie-break by sorted stock index.
pub fn assign_liq5_buckets(turnovers: &[f64]) -> Vec<u8> {
    let n = turnovers.len();
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(n);
    for (i, &t) in turnovers.iter().enumerate() {
        let v = if t.is_finite() && t > 0.0 { t } else { 0.0 };
        order.push((v, i));
    }
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut buckets = vec![0u8; n];
    if n == 0 {
        return buckets;
    }
    for (rank, &(_, idx)) in order.iter().enumerate() {
        let b = ((rank * 5) / n).min(4) as u8;
        buckets[idx] = b;
    }
    buckets
}

/// Parallel column-major 3-scale cross-sectional z-score (market, SW1 industry, turnover 5-quantile).
/// Initializes ALL `[n_base..n_total)` slots of `vals_flat` (MaybeUninit) in place with parallel first-touch & cache-blocked scatter.
pub fn fill_module6_cross_section_uninit(
    vals_flat: &mut [MaybeUninit<f32>],
    n_stocks: usize,
    n_total: usize,
    n_base: usize,
    cs_src_indices: &[usize],
    industries: &[u8],
    liq5: &[u8],
) {
    let m = cs_src_indices.len();
    assert_eq!(n_base + 3 * m, n_total);
    assert_eq!(vals_flat.len(), n_stocks * n_total);

    if n_stocks < 2 || m == 0 {
        // Guarantee complete initialization of [n_base..n_total) even for sparse 1-stock days!
        for i in 0..n_stocks {
            let row = &mut vals_flat[i * n_total..(i + 1) * n_total];
            for j in n_base..n_total {
                row[j].write(f32::NAN);
            }
        }
        return;
    }

    // 1. Gather tagged base columns into cache-contiguous column-major buffer (m x n_stocks), parallel first-touch
    let mut cs_in_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(m * n_stocks);
    unsafe {
        cs_in_uninit.set_len(m * n_stocks);
    }

    let tile = 64usize;
    let base_ref: &[MaybeUninit<f32>] = &*vals_flat;
    cs_in_uninit
        .par_chunks_mut(tile * n_stocks)
        .enumerate()
        .for_each(|(t_idx, dst_tile)| {
            let c_start = t_idx * tile;
            let c_end = (c_start + tile).min(m);
            let width = c_end - c_start;
            let src_cols = &cs_src_indices[c_start..c_end];
            for i in 0..n_stocks {
                let row = &base_ref[i * n_total..(i + 1) * n_total];
                for local_c in 0..width {
                    // SAFETY: [0..n_base) was completely initialized by Stage 1 before this function is called.
                    let v = unsafe { row[src_cols[local_c]].assume_init() };
                    dst_tile[local_c * n_stocks + i].write(v);
                }
            }
        });

    let cs_in: Vec<f32> = unsafe {
        let ptr = cs_in_uninit.as_mut_ptr() as *mut f32;
        let len = cs_in_uninit.len();
        let cap = cs_in_uninit.capacity();
        std::mem::forget(cs_in_uninit);
        Vec::from_raw_parts(ptr, len, cap)
    };

    // 2. Compute all 3 standardizations in parallel per column (each column = n_stocks f32 in L1 cache!)
    let mut cs_out_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(3 * m * n_stocks);
    unsafe {
        cs_out_uninit.set_len(3 * m * n_stocks);
    }
    let (out_mkt, rest) = cs_out_uninit.split_at_mut(m * n_stocks);
    let (out_ind, out_liq) = rest.split_at_mut(m * n_stocks);

    out_mkt
        .par_chunks_exact_mut(n_stocks)
        .zip(out_ind.par_chunks_exact_mut(n_stocks))
        .zip(out_liq.par_chunks_exact_mut(n_stocks))
        .enumerate()
        .for_each(|(c, ((dst_mkt, dst_ind), dst_liq))| {
            let col = &cs_in[c * n_stocks..(c + 1) * n_stocks];

            // ---- (a) Full-market z-score ----
            let mut m_sum = 0.0f64;
            let mut m_cnt = 0u32;
            for i in 0..n_stocks {
                let v = col[i] as f64;
                if v.is_finite() {
                    m_sum += v;
                    m_cnt += 1;
                }
            }
            let mut mkt_inv_sd = 0.0f64;
            let mut mkt_mu = 0.0f64;
            if m_cnt >= 2 {
                mkt_mu = m_sum / (m_cnt as f64);
                let mut var_s = 0.0f64;
                for i in 0..n_stocks {
                    let v = col[i] as f64;
                    if v.is_finite() {
                        let d = v - mkt_mu;
                        var_s += d * d;
                    }
                }
                let sd = (var_s / (m_cnt as f64)).sqrt();
                if sd > 1e-12 && sd.is_finite() {
                    mkt_inv_sd = 1.0 / sd;
                }
            }
            if mkt_inv_sd > 0.0 {
                for i in 0..n_stocks {
                    let v = col[i] as f64;
                    dst_mkt[i].write(if v.is_finite() {
                        ((v - mkt_mu) * mkt_inv_sd) as f32
                    } else {
                        f32::NAN
                    });
                }
            } else {
                for i in 0..n_stocks {
                    dst_mkt[i].write(f32::NAN);
                }
            }

            // ---- (b) SW1 industry z-score (buckets 1..=31, 0 = unknown -> NaN) ----
            let mut ind_sum = [0.0f64; 32];
            let mut ind_cnt = [0u32; 32];
            for i in 0..n_stocks {
                let g = industries[i] as usize;
                if g >= 1 && g < 32 {
                    let v = col[i] as f64;
                    if v.is_finite() {
                        ind_sum[g] += v;
                        ind_cnt[g] += 1;
                    }
                }
            }
            let mut ind_mu = [0.0f64; 32];
            for g in 1..32 {
                if ind_cnt[g] >= 2 {
                    ind_mu[g] = ind_sum[g] / (ind_cnt[g] as f64);
                }
            }
            let mut ind_var = [0.0f64; 32];
            for i in 0..n_stocks {
                let g = industries[i] as usize;
                if g >= 1 && g < 32 && ind_cnt[g] >= 2 {
                    let v = col[i] as f64;
                    if v.is_finite() {
                        let d = v - ind_mu[g];
                        ind_var[g] += d * d;
                    }
                }
            }
            let mut ind_inv_sd = [0.0f64; 32];
            for g in 1..32 {
                if ind_cnt[g] >= 2 {
                    let sd = (ind_var[g] / (ind_cnt[g] as f64)).sqrt();
                    if sd > 1e-12 && sd.is_finite() {
                        ind_inv_sd[g] = 1.0 / sd;
                    }
                }
            }
            for i in 0..n_stocks {
                let g = industries[i] as usize;
                let out_v = if g >= 1 && g < 32 {
                    let inv = ind_inv_sd[g];
                    if inv > 0.0 {
                        let v = col[i] as f64;
                        if v.is_finite() {
                            ((v - ind_mu[g]) * inv) as f32
                        } else {
                            f32::NAN
                        }
                    } else {
                        f32::NAN
                    }
                } else {
                    f32::NAN
                };
                dst_ind[i].write(out_v);
            }

            // ---- (c) Turnover 5-quantile bucket z-score (buckets 0..5) ----
            let mut lq_sum = [0.0f64; 5];
            let mut lq_cnt = [0u32; 5];
            for i in 0..n_stocks {
                let b = liq5[i] as usize;
                if b < 5 {
                    let v = col[i] as f64;
                    if v.is_finite() {
                        lq_sum[b] += v;
                        lq_cnt[b] += 1;
                    }
                }
            }
            let mut lq_mu = [0.0f64; 5];
            for b in 0..5 {
                if lq_cnt[b] >= 2 {
                    lq_mu[b] = lq_sum[b] / (lq_cnt[b] as f64);
                }
            }
            let mut lq_var = [0.0f64; 5];
            for i in 0..n_stocks {
                let b = liq5[i] as usize;
                if b < 5 && lq_cnt[b] >= 2 {
                    let v = col[i] as f64;
                    if v.is_finite() {
                        let d = v - lq_mu[b];
                        lq_var[b] += d * d;
                    }
                }
            }
            let mut lq_inv_sd = [0.0f64; 5];
            for b in 0..5 {
                if lq_cnt[b] >= 2 {
                    let sd = (lq_var[b] / (lq_cnt[b] as f64)).sqrt();
                    if sd > 1e-12 && sd.is_finite() {
                        lq_inv_sd[b] = 1.0 / sd;
                    }
                }
            }
            for i in 0..n_stocks {
                let b = liq5[i] as usize;
                let out_v = if b < 5 {
                    let inv = lq_inv_sd[b];
                    if inv > 0.0 {
                        let v = col[i] as f64;
                        if v.is_finite() {
                            ((v - lq_mu[b]) * inv) as f32
                        } else {
                            f32::NAN
                        }
                    } else {
                        f32::NAN
                    }
                } else {
                    f32::NAN
                };
                dst_liq[i].write(out_v);
            }
        });

    let cs_out: Vec<f32> = unsafe {
        let ptr = cs_out_uninit.as_mut_ptr() as *mut f32;
        let len = cs_out_uninit.len();
        let cap = cs_out_uninit.capacity();
        std::mem::forget(cs_out_uninit);
        Vec::from_raw_parts(ptr, len, cap)
    };

    // 3. Cache-blocked (64 rows x 64 cols) parallel scatter back into vals_flat[n_base..n_total]
    let n_cs_total = 3 * m;
    let r_tile = 64usize;
    let c_tile = 64usize;
    vals_flat
        .par_chunks_mut(r_tile * n_total)
        .enumerate()
        .for_each(|(rt, block)| {
            let r_start = rt * r_tile;
            let n_rows = block.len() / n_total;
            let mut c0 = 0usize;
            while c0 < n_cs_total {
                let c1 = (c0 + c_tile).min(n_cs_total);
                for j in c0..c1 {
                    let col_slice = &cs_out[j * n_stocks + r_start..j * n_stocks + r_start + n_rows];
                    let dst_col = n_base + j;
                    for li in 0..n_rows {
                        block[li * n_total + dst_col].write(col_slice[li]);
                    }
                }
                c0 = c1;
            }
        });
}
