#![allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]

//! High-speed Rust AVX2/AVX-512 streaming scanner & materializer for Black Whirlwind V2 (G10):
//! - Block 0 (50 B0 faces): dual-basis (10-Barra + ColdV2) × dual-horizon (gap5 + gap1) + Full & Causal FP
//! - Block 1 (28 DynTs + 15 IndSW1 = 43 new faces): cache-friendly flipped-loop L1/L2 streaming scan + materializer
//! - Exact asym_bot16 left-tail veto transform

use rayon::prelude::*;
use std::cell::RefCell;

use super::pool;

const U16_NAN: u16 = 65535;

#[inline]
fn f32_order_u32(v: f32) -> u32 {
    let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

const SQRT_12: f32 = 3.4641016;
const N_INDS: usize = 31;

#[inline]
fn pack_f32_idx(v: f32, idx: usize) -> u64 {
    ((f32_order_u32(v) as u64) << 32) | (idx as u64)
}

#[inline]
fn load_u16_row_into_rk_pct(u_row: &[u16], n_stocks: usize, out_rk: &mut [f32], out_pct: &mut [f32]) {
    let mut cnt = 0usize;
    for s in 0..n_stocks {
        if u_row[s] != U16_NAN {
            cnt += 1;
        }
    }
    if cnt < 10 {
        out_rk[..n_stocks].fill(f32::NAN);
        out_pct[..n_stocks].fill(f32::NAN);
        return;
    }
    let inv_cnt = 1.0f32 / (cnt as f32);
    for s in 0..n_stocks {
        let c = u_row[s];
        if c == U16_NAN {
            out_rk[s] = f32::NAN;
            out_pct[s] = f32::NAN;
        } else {
            let avg_rk = (c as f32) * 0.5f32;
            out_rk[s] = avg_rk;
            out_pct[s] = (avg_rk - 0.5f32) * inv_cnt;
        }
    }
}

#[inline]
fn load_u16_row_into_pct(u_row: &[u16], n_stocks: usize, out_pct: &mut [f32]) {
    let mut cnt = 0usize;
    for s in 0..n_stocks {
        if u_row[s] != U16_NAN {
            cnt += 1;
        }
    }
    if cnt < 10 {
        out_pct[..n_stocks].fill(f32::NAN);
        return;
    }
    let inv_cnt = 1.0f64 / (cnt as f64);
    for s in 0..n_stocks {
        let c = u_row[s];
        if c == U16_NAN {
            out_pct[s] = f32::NAN;
        } else {
            out_pct[s] = (((c as f64) * 0.5 - 0.5) * inv_cnt) as f32;
        }
    }
}

/// Stable 3-pass (11 + 11 + 10 bits) LSB radix sort for (u32, u16) pairs.
/// Bit-for-bit identical tie ordering to 4-pass 8-bit radix sort, ~25-30% faster in L1d.
#[inline]
fn radix_sort_u32_idx_3pass(
    keys: &mut [u32],
    idxs: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    cnt: usize,
) {
    if cnt <= 1 {
        return;
    }
    if cnt < 48 {
        for i in 1..cnt {
            let k = keys[i];
            let s = idxs[i];
            let mut j = i;
            while j > 0 && (keys[j - 1] > k || (keys[j - 1] == k && idxs[j - 1] > s)) {
                keys[j] = keys[j - 1];
                idxs[j] = idxs[j - 1];
                j -= 1;
            }
            keys[j] = k;
            idxs[j] = s;
        }
        return;
    }

    let mut h0 = [0u16; 2048];
    let mut h1 = [0u16; 2048];
    let mut h2 = [0u16; 1024];
    for p in 0..cnt {
        let k = keys[p];
        h0[(k & 0x7FF) as usize] += 1;
        h1[((k >> 11) & 0x7FF) as usize] += 1;
        h2[(k >> 22) as usize] += 1;
    }

    let cnt_u16 = cnt as u16;
    let mut in_tmp = false;

    // Pass 0: bits 0..11
    let mut triv0 = false;
    for b in 0..2048 {
        let c = h0[b];
        if c == cnt_u16 { triv0 = true; break; }
        if c != 0 { break; }
    }
    if !triv0 {
        let mut off0 = [0u16; 2048];
        let mut sum = 0u16;
        for b in 0..2048 {
            off0[b] = sum;
            sum += h0[b];
        }
        for p in 0..cnt {
            let k = keys[p];
            let bk = (k & 0x7FF) as usize;
            let dst = off0[bk] as usize;
            off0[bk] = (dst + 1) as u16;
            tmp_k[dst] = k;
            tmp_i[dst] = idxs[p];
        }
        in_tmp = true;
    }

    // Pass 1: bits 11..22
    let mut triv1 = false;
    for b in 0..2048 {
        let c = h1[b];
        if c == cnt_u16 { triv1 = true; break; }
        if c != 0 { break; }
    }
    if !triv1 {
        let mut off1 = [0u16; 2048];
        let mut sum = 0u16;
        for b in 0..2048 {
            off1[b] = sum;
            sum += h1[b];
        }
        if !in_tmp {
            for p in 0..cnt {
                let k = keys[p];
                let bk = ((k >> 11) & 0x7FF) as usize;
                let dst = off1[bk] as usize;
                off1[bk] = (dst + 1) as u16;
                tmp_k[dst] = k;
                tmp_i[dst] = idxs[p];
            }
        } else {
            for p in 0..cnt {
                let k = tmp_k[p];
                let bk = ((k >> 11) & 0x7FF) as usize;
                let dst = off1[bk] as usize;
                off1[bk] = (dst + 1) as u16;
                keys[dst] = k;
                idxs[dst] = tmp_i[p];
            }
        }
        in_tmp = !in_tmp;
    }

    // Pass 2: bits 22..32
    let mut triv2 = false;
    for b in 0..1024 {
        let c = h2[b];
        if c == cnt_u16 { triv2 = true; break; }
        if c != 0 { break; }
    }
    if !triv2 {
        let mut off2 = [0u16; 1024];
        let mut sum = 0u16;
        for b in 0..1024 {
            off2[b] = sum;
            sum += h2[b];
        }
        if !in_tmp {
            for p in 0..cnt {
                let k = keys[p];
                let bk = (k >> 22) as usize;
                let dst = off2[bk] as usize;
                off2[bk] = (dst + 1) as u16;
                tmp_k[dst] = k;
                tmp_i[dst] = idxs[p];
            }
        } else {
            for p in 0..cnt {
                let k = tmp_k[p];
                let bk = (k >> 22) as usize;
                let dst = off2[bk] as usize;
                off2[bk] = (dst + 1) as u16;
                keys[dst] = k;
                idxs[dst] = tmp_i[p];
            }
        }
        in_tmp = !in_tmp;
    }

    if in_tmp {
        keys[..cnt].copy_from_slice(&tmp_k[..cnt]);
        idxs[..cnt].copy_from_slice(&tmp_i[..cnt]);
    }
}

#[inline]
fn quantize_fp_vec(fp_vec: &[f32], dst_i8: &mut [i8]) -> f32 {
    let d_fp = fp_vec.len();
    if d_fp == 0 {
        return 0.0;
    }
    let mut mean = 0.0f64;
    for &v in fp_vec {
        mean += v as f64;
    }
    mean /= d_fp as f64;
    let mut var = 0.0f64;
    for &v in fp_vec {
        let d = (v as f64) - mean;
        var += d * d;
    }
    let sd = (var / (d_fp as f64)).sqrt();
    if sd <= 1e-8 {
        dst_i8.fill(0);
        return 0.0;
    }
    let inv_sd = 1.0 / sd;
    let mut q_sq_sum = 0.0f64;
    for k in 0..d_fp {
        let z = ((fp_vec[k] as f64 - mean) * inv_sd).clamp(-3.5, 3.5);
        let qi = (z * 36.0).round() as i8;
        dst_i8[k] = qi;
        let qf = qi as f64;
        q_sq_sum += qf * qf;
    }
    if q_sq_sum > 1e-9 {
        (1.0 / q_sq_sum.sqrt()) as f32
    } else {
        0.0
    }
}

#[inline]
fn standardize_rank_row_barra_free(
    f_row: &[f32],
    sign: f32,
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    out_u: &mut [f32],
) {
    let n = f_row.len();
    out_u.fill(f32::NAN);
    let mut cnt = 0usize;
    for s in 0..n {
        let v = f_row[s];
        if v.is_finite() {
            k_u32[cnt] = f32_order_u32(v);
            s_u16[cnt] = s as u16;
            cnt += 1;
        }
    }
    if cnt < 12 {
        return;
    }
    radix_sort_u32_idx_3pass(k_u32, s_u16, tmp_k, tmp_i, cnt);
    let inv_cnt = 1.0f32 / (cnt as f32);
    let scale = sign * SQRT_12;
    let mut i = 0usize;
    while i < cnt {
        let hi0 = k_u32[i];
        let mut j = i + 1;
        while j < cnt && k_u32[j] == hi0 {
            j += 1;
        }
        let avg_rk = 0.5f32 * ((i + 1 + j) as f32);
        let u_val = ((avg_rk - 0.5f32) * inv_cnt - 0.5f32) * scale;
        for p in i..j {
            out_u[s_u16[p] as usize] = u_val;
        }
        i = j;
    }
}

#[inline]
pub(crate) fn apply_asym_bot16_row_inplace(row: &mut [f32]) {
    let n = row.len();
    let mut cnt = 0usize;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    for s in 0..n {
        let u = row[s] as f64;
        if !u.is_finite() {
            row[s] = f32::NAN;
            continue;
        }
        let v = if u >= 0.0 { u } else { -((-u).powf(1.6)) };
        row[s] = v as f32;
        cnt += 1;
        s1 += v;
        s2 += v * v;
    }
    if cnt >= 12 {
        let cf = cnt as f64;
        let mu = s1 / cf;
        let var = s2 / cf - mu * mu;
        if var > 1e-12 {
            let inv_sd = 1.0 / var.sqrt();
            for s in 0..n {
                let v0 = row[s] as f64;
                if v0.is_finite() {
                    row[s] = ((v0 - mu) * inv_sd) as f32;
                }
            }
        }
    }
}

/// Compact active-stock subset ONCE per day (amortized across all 25/28/15 faces!)
/// Eliminates all `ev_row[s] != 0` branches and skips ~25-35% inactive stocks in every projection/sort!
#[inline]
fn build_compact_day(
    ev_row: &[u8],
    q14_day: &[f32],
    n_q_copy: usize,
    ret_ord_row: &[f32],
    n_stocks: usize,
    need_s_to_act: bool,
    act_s: &mut [u16],
    s_to_act: &mut [i32],
    q_cmp: &mut [f32],
    ret_cmp: &mut [f32],
) -> usize {
    let mut cnt = 0usize;
    if need_s_to_act {
        for s in 0..n_stocks {
            if ev_row[s] != 0 {
                act_s[cnt] = s as u16;
                s_to_act[s] = cnt as i32;
                ret_cmp[cnt] = ret_ord_row[s];
                cnt += 1;
            } else {
                s_to_act[s] = -1;
            }
        }
    } else {
        for s in 0..n_stocks {
            if ev_row[s] != 0 {
                act_s[cnt] = s as u16;
                ret_cmp[cnt] = ret_ord_row[s];
                cnt += 1;
            }
        }
    }
    if cnt < 200 {
        return cnt;
    }
    for b in 0..n_q_copy {
        let q_src = &q14_day[b * n_stocks..(b + 1) * n_stocks];
        let q_dst = &mut q_cmp[b * cnt..(b + 1) * cnt];
        for i in 0..cnt {
            q_dst[i] = q_src[act_s[i] as usize];
        }
    }
    cnt
}

/// Fast branchless compact neutralizer + Spearman IC supporting:
/// - 10-Barra projection & IC (always when `do_10_ic`)
/// - ColdV2 incremental projection & IC (when `do_c2_ic`)
/// - Up to 2 independent 10-Barra fingerprint destinations (full & causal train) in the SAME pass!
#[inline]
fn neutralize_and_spearman_dual_v2_compact(
    f_row: &[f32],
    cnt: usize,
    act_s: &[u16],
    s_to_act: &[i32],
    q_cmp: &[f32],
    n_b10: usize,
    n_c2: usize,
    do_10_ic: bool,
    do_c2_ic: bool,
    ret_cmp: &[f32],
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    fin_buf: &mut Vec<u32>,
    rk_f32: &mut [f32],
    e10_f32: &mut [f32],
    ec2_f32: &mut [f32],
    proj_c: &mut [f32],
    mut fp_full_opt: Option<(&[i32], &mut [f32])>,
    mut fp_tr_opt: Option<(&[i32], &mut [f32])>,
) -> (f32, f32, f32) {
    if cnt < 200 {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    fin_buf.clear();
    for i in 0..cnt {
        let v = f_row[act_s[i] as usize];
        if v.is_finite() {
            let ku = f32_order_u32(v);
            fin_buf.push(ku);
            k_u32[i] = ku;
        } else {
            k_u32[i] = u32::MAX; // sentinel replaced by med_key below if any NaN
        }
        s_u16[i] = i as u16;
    }
    let n_fin = fin_buf.len();
    if n_fin * 2 < cnt {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    if n_fin < cnt {
        let mid = n_fin / 2;
        fin_buf.select_nth_unstable(mid);
        let med_key = fin_buf[mid];
        for i in 0..cnt {
            if !f_row[act_s[i] as usize].is_finite() {
                k_u32[i] = med_key;
            }
        }
    }

    radix_sort_u32_idx_3pass(k_u32, s_u16, tmp_k, tmp_i, cnt);

    for ord_idx in 0..cnt {
        rk_f32[s_u16[ord_idx] as usize] = (ord_idx + 1) as f32;
    }

    let cnt_f = cnt as f64;
    let rk_norm_sq = cnt_f * (cnt_f + 1.0) * (2.0 * cnt_f + 1.0) / 6.0;
    let mean_rk = 0.5 * (cnt_f + 1.0);
    let centered_rk_sq = (rk_norm_sq - cnt_f * mean_rk * mean_rk).max(1e-9);

    // 4-way + 3-way unrolled compact projection onto 10-Barra basis (n_b10 = 11 -> 3 passes!)
    let mut proj_sq_10 = 0.0f64;
    let mut b = 0usize;
    while b + 4 <= n_b10 {
        let q0 = &q_cmp[b * cnt..(b + 1) * cnt];
        let q1 = &q_cmp[(b + 1) * cnt..(b + 2) * cnt];
        let q2 = &q_cmp[(b + 2) * cnt..(b + 3) * cnt];
        let q3 = &q_cmp[(b + 3) * cnt..(b + 4) * cnt];
        let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..cnt {
            let rv = rk_f32[i];
            d0 += rv * q0[i];
            d1 += rv * q1[i];
            d2 += rv * q2[i];
            d3 += rv * q3[i];
        }
        proj_c[b] = d0;
        proj_c[b + 1] = d1;
        proj_c[b + 2] = d2;
        proj_c[b + 3] = d3;
        proj_sq_10 += (d0 as f64) * (d0 as f64)
            + (d1 as f64) * (d1 as f64)
            + (d2 as f64) * (d2 as f64)
            + (d3 as f64) * (d3 as f64);
        b += 4;
    }
    if b + 3 <= n_b10 {
        let q0 = &q_cmp[b * cnt..(b + 1) * cnt];
        let q1 = &q_cmp[(b + 1) * cnt..(b + 2) * cnt];
        let q2 = &q_cmp[(b + 2) * cnt..(b + 3) * cnt];
        let (mut d0, mut d1, mut d2) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..cnt {
            let rv = rk_f32[i];
            d0 += rv * q0[i];
            d1 += rv * q1[i];
            d2 += rv * q2[i];
        }
        proj_c[b] = d0;
        proj_c[b + 1] = d1;
        proj_c[b + 2] = d2;
        proj_sq_10 += (d0 as f64) * (d0 as f64) + (d1 as f64) * (d1 as f64) + (d2 as f64) * (d2 as f64);
        b += 3;
    }
    while b < n_b10 {
        let q_row = &q_cmp[b * cnt..(b + 1) * cnt];
        let mut dot = 0.0f32;
        for i in 0..cnt {
            dot += rk_f32[i] * q_row[i];
        }
        proj_c[b] = dot;
        proj_sq_10 += (dot as f64) * (dot as f64);
        b += 1;
    }
    let resid_sq_10 = rk_norm_sq - proj_sq_10;
    if resid_sq_10 <= 1e-9 {
        return (f32::NAN, f32::NAN, f32::NAN);
    }

    e10_f32[..cnt].copy_from_slice(&rk_f32[..cnt]);
    let mut bs = 0usize;
    while bs + 4 <= n_b10 {
        let (c0_b, c1_b, c2_b, c3_b) = (proj_c[bs], proj_c[bs + 1], proj_c[bs + 2], proj_c[bs + 3]);
        let q0 = &q_cmp[bs * cnt..(bs + 1) * cnt];
        let q1 = &q_cmp[(bs + 1) * cnt..(bs + 2) * cnt];
        let q2 = &q_cmp[(bs + 2) * cnt..(bs + 3) * cnt];
        let q3 = &q_cmp[(bs + 3) * cnt..(bs + 4) * cnt];
        for i in 0..cnt {
            e10_f32[i] -= c0_b * q0[i] + c1_b * q1[i] + c2_b * q2[i] + c3_b * q3[i];
        }
        bs += 4;
    }
    if bs + 3 <= n_b10 {
        let (c0_b, c1_b, c2_b) = (proj_c[bs], proj_c[bs + 1], proj_c[bs + 2]);
        let q0 = &q_cmp[bs * cnt..(bs + 1) * cnt];
        let q1 = &q_cmp[(bs + 1) * cnt..(bs + 2) * cnt];
        let q2 = &q_cmp[(bs + 2) * cnt..(bs + 3) * cnt];
        for i in 0..cnt {
            e10_f32[i] -= c0_b * q0[i] + c1_b * q1[i] + c2_b * q2[i];
        }
        bs += 3;
    }
    while bs < n_b10 {
        let c_b = proj_c[bs];
        let q_row = &q_cmp[bs * cnt..(bs + 1) * cnt];
        for i in 0..cnt {
            e10_f32[i] -= c_b * q_row[i];
        }
        bs += 1;
    }

    let sig_10 = (resid_sq_10 / centered_rk_sq).clamp(0.01, 1.0).sqrt() as f32;
    let std_10 = (cnt_f / resid_sq_10).sqrt() as f32;

    if let Some((fp_cols, dst_10)) = fp_full_opt.as_mut() {
        for (k_fp, &s_idx) in fp_cols.iter().enumerate() {
            if s_idx >= 0 {
                let ci = s_to_act[s_idx as usize];
                dst_10[k_fp] = if ci >= 0 { e10_f32[ci as usize] * std_10 } else { 0.0 };
            } else {
                dst_10[k_fp] = 0.0;
            }
        }
    }
    if let Some((fp_cols, dst_tr)) = fp_tr_opt.as_mut() {
        for (k_fp, &s_idx) in fp_cols.iter().enumerate() {
            if s_idx >= 0 {
                let ci = s_to_act[s_idx as usize];
                dst_tr[k_fp] = if ci >= 0 { e10_f32[ci as usize] * std_10 } else { 0.0 };
            } else {
                dst_tr[k_fp] = 0.0;
            }
        }
    }

    if !do_10_ic && !do_c2_ic {
        return (f32::NAN, f32::NAN, sig_10);
    }

    let mean_ord = 0.5f32 * ((cnt - 1) as f32);
    let norm_ord = (cnt_f * (cnt_f * cnt_f - 1.0) / 12.0).sqrt();
    if norm_ord <= 1e-9 {
        return (f32::NAN, f32::NAN, f32::NAN);
    }

    let ic_10 = if do_10_ic {
        for i in 0..cnt {
            k_u32[i] = f32_order_u32(e10_f32[i]);
            s_u16[i] = i as u16;
        }
        radix_sort_u32_idx_3pass(k_u32, s_u16, tmp_k, tmp_i, cnt);
        let mut dot_10 = 0.0f64;
        for ord_rk in 0..cnt {
            dot_10 += ((ord_rk as f32 - mean_ord) as f64) * (ret_cmp[s_u16[ord_rk] as usize] as f64);
        }
        (dot_10 / norm_ord) as f32
    } else {
        f32::NAN
    };

    let ic_c2 = if do_c2_ic {
        let mut proj_sq_c2 = proj_sq_10;
        let mut b_idx = n_b10;
        if b_idx + 3 <= n_c2 {
            let q0 = &q_cmp[b_idx * cnt..(b_idx + 1) * cnt];
            let q1 = &q_cmp[(b_idx + 1) * cnt..(b_idx + 2) * cnt];
            let q2 = &q_cmp[(b_idx + 2) * cnt..(b_idx + 3) * cnt];
            let (mut d0, mut d1, mut d2) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..cnt {
                let rv = rk_f32[i];
                d0 += rv * q0[i];
                d1 += rv * q1[i];
                d2 += rv * q2[i];
            }
            proj_c[b_idx] = d0;
            proj_c[b_idx + 1] = d1;
            proj_c[b_idx + 2] = d2;
            proj_sq_c2 += (d0 as f64) * (d0 as f64) + (d1 as f64) * (d1 as f64) + (d2 as f64) * (d2 as f64);
            b_idx += 3;
        }
        while b_idx < n_c2 {
            let q_row = &q_cmp[b_idx * cnt..(b_idx + 1) * cnt];
            let mut dot = 0.0f32;
            for i in 0..cnt {
                dot += rk_f32[i] * q_row[i];
            }
            proj_c[b_idx] = dot;
            proj_sq_c2 += (dot as f64) * (dot as f64);
            b_idx += 1;
        }
        let resid_sq_c2 = rk_norm_sq - proj_sq_c2;
        if resid_sq_c2 > 1e-9 {
            ec2_f32[..cnt].copy_from_slice(&e10_f32[..cnt]);
            let mut b_s = n_b10;
            if b_s + 3 <= n_c2 {
                let (c0_b, c1_b, c2_b) = (proj_c[b_s], proj_c[b_s + 1], proj_c[b_s + 2]);
                let q0 = &q_cmp[b_s * cnt..(b_s + 1) * cnt];
                let q1 = &q_cmp[(b_s + 1) * cnt..(b_s + 2) * cnt];
                let q2 = &q_cmp[(b_s + 2) * cnt..(b_s + 3) * cnt];
                for i in 0..cnt {
                    ec2_f32[i] -= c0_b * q0[i] + c1_b * q1[i] + c2_b * q2[i];
                }
                b_s += 3;
            }
            while b_s < n_c2 {
                let c_b = proj_c[b_s];
                let q_row = &q_cmp[b_s * cnt..(b_s + 1) * cnt];
                for i in 0..cnt {
                    ec2_f32[i] -= c_b * q_row[i];
                }
                b_s += 1;
            }
            for i in 0..cnt {
                k_u32[i] = f32_order_u32(ec2_f32[i]);
                s_u16[i] = i as u16;
            }
            radix_sort_u32_idx_3pass(k_u32, s_u16, tmp_k, tmp_i, cnt);
            let mut dot_c2 = 0.0f64;
            for ord_rk in 0..cnt {
                dot_c2 += ((ord_rk as f32 - mean_ord) as f64) * (ret_cmp[s_u16[ord_rk] as usize] as f64);
            }
            (dot_c2 / norm_ord) as f32
        } else {
            f32::NAN
        }
    } else {
        f32::NAN
    };

    (ic_10, ic_c2, sig_10)
}

// ==============================================================================
// Thread-local scratch for Block 0 (50 B0 faces) and Block 1 (43 new faces)
// ==============================================================================
struct V2Scratch {
    // Shared rings
    ring_a: Vec<f32>,    // 40 * N
    ring_b: Vec<f32>,    // 40 * N
    ring_achg: Vec<f32>, // 10 * N
    faces_day: Vec<f32>, // 28 * N (reused for 25 B0, 28 DynTs, 15 IndSW1)

    // Accumulators (cache-friendly flipped-loop buffers, length N)
    c5: Vec<u16>,
    sm5: Vec<f64>,
    sq5: Vec<f64>,
    mx5: Vec<f32>,
    mn5: Vec<f32>,
    ur5: Vec<f64>,
    lr5: Vec<f64>,

    c10: Vec<u16>,
    sm10: Vec<f64>,
    sq10: Vec<f64>,
    mx10: Vec<f32>,
    mn10: Vec<f32>,
    lt10: Vec<f32>,
    eq10: Vec<f32>,
    slp_t10: Vec<f64>,
    slp_t2_10: Vec<f64>,
    slp_ty10: Vec<f64>,

    c20: Vec<u16>,
    sm20: Vec<f64>,
    sq20: Vec<f64>,
    mx20: Vec<f32>,
    mn20: Vec<f32>,
    ur20: Vec<f64>,
    lr20: Vec<f64>,
    lt20: Vec<f32>,
    eq20: Vec<f32>,
    slp_t20: Vec<f64>,
    slp_t2_20: Vec<f64>,
    slp_ty20: Vec<f64>,

    c40: Vec<u16>,
    sm40: Vec<f64>,
    lt40: Vec<f32>,
    eq40: Vec<f32>,

    cnt_t: [Vec<u16>; 3],
    sum_t: [Vec<f64>; 3],
    sq_t: [Vec<f64>; 3],
    max_t: [Vec<f32>; 3],
    min_t: [Vec<f32>; 3],
    minp_t: [Vec<u16>; 3],

    // Fold / Ind fold accumulators
    fc5: Vec<u16>,
    fsm5: Vec<f64>,
    fc10: Vec<u16>,
    fsm10: Vec<f64>,
    fc20: Vec<u16>,
    fsm20: Vec<f64>,
    fsq20: Vec<f64>,

    // EWMA states
    ew_hl2: Vec<f32>,
    ew_hl3: Vec<f32>,
    ew_hl5: Vec<f32>,
    ew_hl12: Vec<f32>,
    ew_hl15: Vec<f32>,
    ew_hl25: Vec<f32>,
    ew_seen: Vec<i32>,
    few_hl12: Vec<f32>,
    few_hl25: Vec<f32>,
    few_seen: Vec<i32>,
    prev_x: Vec<f32>,

    // Abs chg accumulators
    ca: Vec<u16>,
    sa: Vec<f64>,

    // Industry bucket sort buffers
    ind_keys: Vec<u32>,
    ind_cnt: [usize; N_INDS],
    ind_off: [usize; N_INDS + 1],
    ind_pos: [usize; N_INDS],

    // Neutralizer & radix scratch
    k_u32: Vec<u32>,
    s_u16: Vec<u16>,
    tmp_k: Vec<u32>,
    tmp_i: Vec<u16>,
    fin_buf: Vec<u32>,
    rk_f32: Vec<f32>,
    e10_f32: Vec<f32>,
    ec2_f32: Vec<f32>,
    proj_c: Vec<f32>,
    sort_u64: Vec<u64>,

    // Compact per-day active-stock buffers (reused across all 25/28/15 faces!)
    act_s1: Vec<u16>,
    s_to_act1: Vec<i32>,
    q_cmp1: Vec<f32>,
    ret_cmp1: Vec<f32>,
    act_s5: Vec<u16>,
    q_cmp5: Vec<f32>,
    ret_cmp5: Vec<f32>,

    // FP accumulators (up to 50 faces × d_fp)
    fp_full_acc: Vec<Vec<f32>>,
    fp_tr_acc: Vec<Vec<f32>>,
    sig_full_sum: [f64; 50],
    sig_tr_sum: [f64; 50],
    sig_tr_cnt: [u16; 50],
}

impl V2Scratch {
    fn new() -> Self {
        Self {
            ring_a: Vec::new(),
            ring_b: Vec::new(),
            ring_achg: Vec::new(),
            faces_day: Vec::new(),
            c5: Vec::new(),
            sm5: Vec::new(),
            sq5: Vec::new(),
            mx5: Vec::new(),
            mn5: Vec::new(),
            ur5: Vec::new(),
            lr5: Vec::new(),
            c10: Vec::new(),
            sm10: Vec::new(),
            sq10: Vec::new(),
            mx10: Vec::new(),
            mn10: Vec::new(),
            lt10: Vec::new(),
            eq10: Vec::new(),
            slp_t10: Vec::new(),
            slp_t2_10: Vec::new(),
            slp_ty10: Vec::new(),
            c20: Vec::new(),
            sm20: Vec::new(),
            sq20: Vec::new(),
            mx20: Vec::new(),
            mn20: Vec::new(),
            ur20: Vec::new(),
            lr20: Vec::new(),
            lt20: Vec::new(),
            eq20: Vec::new(),
            slp_t20: Vec::new(),
            slp_t2_20: Vec::new(),
            slp_ty20: Vec::new(),
            c40: Vec::new(),
            sm40: Vec::new(),
            lt40: Vec::new(),
            eq40: Vec::new(),
            cnt_t: [Vec::new(), Vec::new(), Vec::new()],
            sum_t: [Vec::new(), Vec::new(), Vec::new()],
            sq_t: [Vec::new(), Vec::new(), Vec::new()],
            max_t: [Vec::new(), Vec::new(), Vec::new()],
            min_t: [Vec::new(), Vec::new(), Vec::new()],
            minp_t: [Vec::new(), Vec::new(), Vec::new()],
            fc5: Vec::new(),
            fsm5: Vec::new(),
            fc10: Vec::new(),
            fsm10: Vec::new(),
            fc20: Vec::new(),
            fsm20: Vec::new(),
            fsq20: Vec::new(),
            ew_hl2: Vec::new(),
            ew_hl3: Vec::new(),
            ew_hl5: Vec::new(),
            ew_hl12: Vec::new(),
            ew_hl15: Vec::new(),
            ew_hl25: Vec::new(),
            ew_seen: Vec::new(),
            few_hl12: Vec::new(),
            few_hl25: Vec::new(),
            few_seen: Vec::new(),
            prev_x: Vec::new(),
            ca: Vec::new(),
            sa: Vec::new(),
            ind_keys: Vec::new(),
            ind_cnt: [0; N_INDS],
            ind_off: [0; N_INDS + 1],
            ind_pos: [0; N_INDS],
            k_u32: Vec::new(),
            s_u16: Vec::new(),
            tmp_k: Vec::new(),
            tmp_i: Vec::new(),
            fin_buf: Vec::new(),
            rk_f32: Vec::new(),
            e10_f32: Vec::new(),
            ec2_f32: Vec::new(),
            proj_c: Vec::new(),
            sort_u64: Vec::new(),
            act_s1: Vec::new(),
            s_to_act1: Vec::new(),
            q_cmp1: Vec::new(),
            ret_cmp1: Vec::new(),
            act_s5: Vec::new(),
            q_cmp5: Vec::new(),
            ret_cmp5: Vec::new(),
            fp_full_acc: Vec::new(),
            fp_tr_acc: Vec::new(),
            sig_full_sum: [0.0; 50],
            sig_tr_sum: [0.0; 50],
            sig_tr_cnt: [0; 50],
        }
    }

    fn ensure(&mut self, n: usize, n_c2: usize, d_fp: usize, need_fp_full: bool, need_fp_tr: bool) {
        if self.rk_f32.len() < n {
            self.ring_a.resize(40 * n, f32::NAN);
            self.ring_b.resize(40 * n, f32::NAN);
            self.ring_achg.resize(10 * n, f32::NAN);
            self.faces_day.resize(28 * n, f32::NAN);
            self.c5.resize(n, 0);
            self.sm5.resize(n, 0.0);
            self.sq5.resize(n, 0.0);
            self.mx5.resize(n, 0.0);
            self.mn5.resize(n, 0.0);
            self.ur5.resize(n, 0.0);
            self.lr5.resize(n, 0.0);
            self.c10.resize(n, 0);
            self.sm10.resize(n, 0.0);
            self.sq10.resize(n, 0.0);
            self.mx10.resize(n, 0.0);
            self.mn10.resize(n, 0.0);
            self.lt10.resize(n, 0.0);
            self.eq10.resize(n, 0.0);
            self.slp_t10.resize(n, 0.0);
            self.slp_t2_10.resize(n, 0.0);
            self.slp_ty10.resize(n, 0.0);
            self.c20.resize(n, 0);
            self.sm20.resize(n, 0.0);
            self.sq20.resize(n, 0.0);
            self.mx20.resize(n, 0.0);
            self.mn20.resize(n, 0.0);
            self.ur20.resize(n, 0.0);
            self.lr20.resize(n, 0.0);
            self.lt20.resize(n, 0.0);
            self.eq20.resize(n, 0.0);
            self.slp_t20.resize(n, 0.0);
            self.slp_t2_20.resize(n, 0.0);
            self.slp_ty20.resize(n, 0.0);
            self.c40.resize(n, 0);
            self.sm40.resize(n, 0.0);
            self.lt40.resize(n, 0.0);
            self.eq40.resize(n, 0.0);
            for h in 0..3 {
                self.cnt_t[h].resize(n, 0);
                self.sum_t[h].resize(n, 0.0);
                self.sq_t[h].resize(n, 0.0);
                self.max_t[h].resize(n, 0.0);
                self.min_t[h].resize(n, 0.0);
                self.minp_t[h].resize(n, 0);
            }
            self.fc5.resize(n, 0);
            self.fsm5.resize(n, 0.0);
            self.fc10.resize(n, 0);
            self.fsm10.resize(n, 0.0);
            self.fc20.resize(n, 0);
            self.fsm20.resize(n, 0.0);
            self.fsq20.resize(n, 0.0);
            self.ew_hl2.resize(n, 0.0);
            self.ew_hl3.resize(n, 0.0);
            self.ew_hl5.resize(n, 0.0);
            self.ew_hl12.resize(n, 0.0);
            self.ew_hl15.resize(n, 0.0);
            self.ew_hl25.resize(n, 0.0);
            self.ew_seen.resize(n, 0);
            self.few_hl12.resize(n, 0.0);
            self.few_hl25.resize(n, 0.0);
            self.few_seen.resize(n, 0);
            self.prev_x.resize(n, f32::NAN);
            self.ca.resize(n, 0);
            self.sa.resize(n, 0.0);
            self.ind_keys.resize(n, 0);
            self.k_u32.resize(n, 0);
            self.s_u16.resize(n, 0);
            self.tmp_k.resize(n, 0);
            self.tmp_i.resize(n, 0);
            self.fin_buf.reserve(n);
            self.rk_f32.resize(n, 0.0);
            self.e10_f32.resize(n, 0.0);
            self.ec2_f32.resize(n, 0.0);
            self.sort_u64.reserve(n);
            self.act_s1.resize(n, 0);
            self.s_to_act1.resize(n, -1);
            self.ret_cmp1.resize(n, 0.0);
            self.act_s5.resize(n, 0);
            self.ret_cmp5.resize(n, 0.0);
        }
        if self.proj_c.len() < n_c2 {
            self.proj_c.resize(n_c2, 0.0);
        }
        if self.q_cmp1.len() < n_c2 * n {
            self.q_cmp1.resize(n_c2 * n, 0.0);
            self.q_cmp5.resize(n_c2 * n, 0.0);
        }
        if need_fp_full && d_fp > 0 {
            if self.fp_full_acc.len() < 50 {
                self.fp_full_acc.resize_with(50, Vec::new);
            }
            for f in 0..50 {
                if self.fp_full_acc[f].len() < d_fp {
                    self.fp_full_acc[f].resize(d_fp, 0.0);
                }
            }
        }
        if need_fp_tr && d_fp > 0 {
            if self.fp_tr_acc.len() < 50 {
                self.fp_tr_acc.resize_with(50, Vec::new);
            }
            for f in 0..50 {
                if self.fp_tr_acc[f].len() < d_fp {
                    self.fp_tr_acc[f].resize(d_fp, 0.0);
                }
            }
        }
    }
}

thread_local! {
    static V2_SCRATCH: RefCell<V2Scratch> = RefCell::new(V2Scratch::new());
}

// ==============================================================================
// Block 0: Exact 25 faces (identical to kernels.rs::compute_25_faces_at_t)
// ==============================================================================
fn compute_25_b0_faces_at_t(
    t_row: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    sc: &mut V2Scratch,
) {
    let cur_slot = t_row % 40;
    let cur_rk = &sc.ring_a[cur_slot * n_stocks..(cur_slot + 1) * n_stocks];
    sc.faces_day[0..n_stocks].copy_from_slice(cur_rk);

    let max_lag = (t_row + 1).min(40);
    let tn = t_len * n_stocks;
    let w15_row = &win_len_turn[t_row * n_stocks..(t_row + 1) * n_stocks];
    let w30_row = &win_len_turn[tn + t_row * n_stocks..tn + (t_row + 1) * n_stocks];
    let w60_row = &win_len_turn[2 * tn + t_row * n_stocks..2 * tn + (t_row + 1) * n_stocks];

    sc.c20[..n_stocks].fill(0);
    sc.sm20[..n_stocks].fill(0.0);
    sc.sq20[..n_stocks].fill(0.0);
    sc.mx20[..n_stocks].fill(f32::NEG_INFINITY);
    sc.mn20[..n_stocks].fill(f32::INFINITY);

    for h in 0..3 {
        sc.cnt_t[h][..n_stocks].fill(0);
        sc.sum_t[h][..n_stocks].fill(0.0);
        sc.sq_t[h][..n_stocks].fill(0.0);
        sc.max_t[h][..n_stocks].fill(f32::NEG_INFINITY);
        sc.min_t[h][..n_stocks].fill(f32::INFINITY);
    }
    for s in 0..n_stocks {
        sc.minp_t[0][s] = ((w15_row[s] as u16) / 2).max(2);
        sc.minp_t[1][s] = ((w30_row[s] as u16) / 2).max(2);
        sc.minp_t[2][s] = ((w60_row[s] as u16) / 2).max(2);
    }

    for lag in 0..max_lag {
        let r_slot = (t_row + 40 - lag) % 40;
        if lag < 20 {
            let row_rk = &sc.ring_a[r_slot * n_stocks..(r_slot + 1) * n_stocks];
            for s in 0..n_stocks {
                let v = row_rk[s];
                if v.is_finite() {
                    let vf = v as f64;
                    sc.c20[s] += 1;
                    sc.sm20[s] += vf;
                    sc.sq20[s] += vf * vf;
                    if v > sc.mx20[s] {
                        sc.mx20[s] = v;
                    }
                    if v < sc.mn20[s] {
                        sc.mn20[s] = v;
                    }
                }
            }
            if lag == 4 {
                sc.c5[..n_stocks].copy_from_slice(&sc.c20[..n_stocks]);
                sc.sm5[..n_stocks].copy_from_slice(&sc.sm20[..n_stocks]);
                sc.sq5[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
                sc.mx5[..n_stocks].copy_from_slice(&sc.mx20[..n_stocks]);
                sc.mn5[..n_stocks].copy_from_slice(&sc.mn20[..n_stocks]);
            }
            if lag == 9 {
                sc.c10[..n_stocks].copy_from_slice(&sc.c20[..n_stocks]);
                sc.sm10[..n_stocks].copy_from_slice(&sc.sm20[..n_stocks]);
                sc.sq10[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
                sc.mx10[..n_stocks].copy_from_slice(&sc.mx20[..n_stocks]);
                sc.mn10[..n_stocks].copy_from_slice(&sc.mn20[..n_stocks]);
            }
        }
        let row_pct = &sc.ring_b[r_slot * n_stocks..(r_slot + 1) * n_stocks];
        let lag_u8 = lag as u8;
        for s in 0..n_stocks {
            let v = row_pct[s];
            if v.is_finite() {
                let vf = v as f64;
                if lag_u8 < w15_row[s] {
                    sc.cnt_t[0][s] += 1;
                    sc.sum_t[0][s] += vf;
                    sc.sq_t[0][s] += vf * vf;
                    if v > sc.max_t[0][s] {
                        sc.max_t[0][s] = v;
                    }
                    if v < sc.min_t[0][s] {
                        sc.min_t[0][s] = v;
                    }
                }
                if lag_u8 < w30_row[s] {
                    sc.cnt_t[1][s] += 1;
                    sc.sum_t[1][s] += vf;
                    sc.sq_t[1][s] += vf * vf;
                    if v > sc.max_t[1][s] {
                        sc.max_t[1][s] = v;
                    }
                    if v < sc.min_t[1][s] {
                        sc.min_t[1][s] = v;
                    }
                }
                if lag_u8 < w60_row[s] {
                    sc.cnt_t[2][s] += 1;
                    sc.sum_t[2][s] += vf;
                    sc.sq_t[2][s] += vf * vf;
                    if v > sc.max_t[2][s] {
                        sc.max_t[2][s] = v;
                    }
                    if v < sc.min_t[2][s] {
                        sc.min_t[2][s] = v;
                    }
                }
            }
        }
    }

    if max_lag <= 4 {
        sc.c5[..n_stocks].copy_from_slice(&sc.c20[..n_stocks]);
        sc.sm5[..n_stocks].copy_from_slice(&sc.sm20[..n_stocks]);
        sc.sq5[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
        sc.mx5[..n_stocks].copy_from_slice(&sc.mx20[..n_stocks]);
        sc.mn5[..n_stocks].copy_from_slice(&sc.mn20[..n_stocks]);
    }
    if max_lag <= 9 {
        sc.c10[..n_stocks].copy_from_slice(&sc.c20[..n_stocks]);
        sc.sm10[..n_stocks].copy_from_slice(&sc.sm20[..n_stocks]);
        sc.sq10[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
        sc.mx10[..n_stocks].copy_from_slice(&sc.mx20[..n_stocks]);
        sc.mn10[..n_stocks].copy_from_slice(&sc.mn20[..n_stocks]);
    }

    #[inline]
    fn write_4_fixed(cnt: &[u16], sum: &[f64], sq: &[f64], mx: &[f32], mn: &[f32], min_p: usize, n: usize, out4: &mut [f32]) {
        let (o_mean, r1) = out4.split_at_mut(n);
        let (o_max, r2) = r1.split_at_mut(n);
        let (o_min, o_std) = r2.split_at_mut(n);
        for s in 0..n {
            let c = cnt[s] as usize;
            if c >= min_p {
                let cf = c as f64;
                o_mean[s] = (sum[s] / cf) as f32;
                o_max[s] = mx[s];
                o_min[s] = mn[s];
                o_std[s] = if c > 1 {
                    (((sq[s] - (sum[s] * sum[s]) / cf) / ((c - 1) as f64)).max(0.0)).sqrt() as f32
                } else {
                    f32::NAN
                };
            } else {
                o_mean[s] = f32::NAN;
                o_max[s] = f32::NAN;
                o_min[s] = f32::NAN;
                o_std[s] = f32::NAN;
            }
        }
    }

    #[inline]
    fn write_4_turn(cnt: &[u16], sum: &[f64], sq: &[f64], mx: &[f32], mn: &[f32], min_p: &[u16], n: usize, out4: &mut [f32]) {
        let (o_mean, r1) = out4.split_at_mut(n);
        let (o_max, r2) = r1.split_at_mut(n);
        let (o_min, o_std) = r2.split_at_mut(n);
        for s in 0..n {
            let c = cnt[s] as usize;
            if c >= (min_p[s] as usize) {
                let cf = c as f64;
                o_mean[s] = (sum[s] / cf) as f32;
                o_max[s] = mx[s];
                o_min[s] = mn[s];
                o_std[s] = if c > 1 {
                    (((sq[s] - (sum[s] * sum[s]) / cf) / ((c - 1) as f64)).max(0.0)).sqrt() as f32
                } else {
                    f32::NAN
                };
            } else {
                o_mean[s] = f32::NAN;
                o_max[s] = f32::NAN;
                o_min[s] = f32::NAN;
                o_std[s] = f32::NAN;
            }
        }
    }

    write_4_fixed(&sc.c5, &sc.sm5, &sc.sq5, &sc.mx5, &sc.mn5, 2, n_stocks, &mut sc.faces_day[n_stocks..5 * n_stocks]);
    write_4_fixed(&sc.c10, &sc.sm10, &sc.sq10, &sc.mx10, &sc.mn10, 5, n_stocks, &mut sc.faces_day[5 * n_stocks..9 * n_stocks]);
    write_4_fixed(&sc.c20, &sc.sm20, &sc.sq20, &sc.mx20, &sc.mn20, 10, n_stocks, &mut sc.faces_day[9 * n_stocks..13 * n_stocks]);
    for h in 0..3 {
        let base = (13 + h * 4) * n_stocks;
        write_4_turn(&sc.cnt_t[h], &sc.sum_t[h], &sc.sq_t[h], &sc.max_t[h], &sc.min_t[h], &sc.minp_t[h], n_stocks, &mut sc.faces_day[base..base + 4 * n_stocks]);
    }
}

// ==============================================================================
// Block 1A: Exact 28 DynTs faces (cache-friendly flipped loop!)
// ==============================================================================
fn compute_28_ts_faces_at_t(
    t: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    sc: &mut V2Scratch,
) {
    let max_lag = (t + 1).min(40);
    let cur_slot = t % 40;
    let tn = t_len * n_stocks;
    let w15_row = &win_len_turn[t * n_stocks..(t + 1) * n_stocks];
    let w60_row = &win_len_turn[2 * tn + t * n_stocks..2 * tn + (t + 1) * n_stocks];

    sc.c5[..n_stocks].fill(0);
    sc.sm5[..n_stocks].fill(0.0);
    sc.ur5[..n_stocks].fill(0.0);
    sc.lr5[..n_stocks].fill(0.0);

    sc.c10[..n_stocks].fill(0);
    sc.sm10[..n_stocks].fill(0.0);
    sc.lt10[..n_stocks].fill(0.0);
    sc.eq10[..n_stocks].fill(0.0);
    sc.slp_t10[..n_stocks].fill(0.0);
    sc.slp_t2_10[..n_stocks].fill(0.0);
    sc.slp_ty10[..n_stocks].fill(0.0);

    sc.c20[..n_stocks].fill(0);
    sc.sm20[..n_stocks].fill(0.0);
    sc.sq20[..n_stocks].fill(0.0);
    sc.mx20[..n_stocks].fill(f32::NEG_INFINITY);
    sc.mn20[..n_stocks].fill(f32::INFINITY);
    sc.ur20[..n_stocks].fill(0.0);
    sc.lr20[..n_stocks].fill(0.0);
    sc.lt20[..n_stocks].fill(0.0);
    sc.eq20[..n_stocks].fill(0.0);
    sc.slp_t20[..n_stocks].fill(0.0);
    sc.slp_t2_20[..n_stocks].fill(0.0);
    sc.slp_ty20[..n_stocks].fill(0.0);

    sc.c40[..n_stocks].fill(0);
    sc.sm40[..n_stocks].fill(0.0);
    sc.lt40[..n_stocks].fill(0.0);
    sc.eq40[..n_stocks].fill(0.0);

    sc.cnt_t[0][..n_stocks].fill(0);
    sc.sum_t[0][..n_stocks].fill(0.0);
    sc.cnt_t[2][..n_stocks].fill(0);
    sc.sum_t[2][..n_stocks].fill(0.0);
    sc.sq_t[2][..n_stocks].fill(0.0);

    sc.fc5[..n_stocks].fill(0);
    sc.fsm5[..n_stocks].fill(0.0);
    sc.fc20[..n_stocks].fill(0);
    sc.fsm20[..n_stocks].fill(0.0);
    sc.fsq20[..n_stocks].fill(0.0);

    // Copy current x0 row into rk_f32 temporarily for fast L1 read (zero alias with ring_a)
    let x0_off = cur_slot * n_stocks;
    sc.rk_f32[..n_stocks].copy_from_slice(&sc.ring_a[x0_off..x0_off + n_stocks]);

    for lag in 0..max_lag {
        let rs = (t + 40 - lag) % 40;
        let row_x = &sc.ring_a[rs * n_stocks..(rs + 1) * n_stocks];
        let lag_u8 = lag as u8;
        let tau = -(lag as f64);
        let tau2 = tau * tau;

        if lag < 5 {
            let row_xf = &sc.ring_b[rs * n_stocks..(rs + 1) * n_stocks];
            for s in 0..n_stocks {
                let v = row_x[s];
                if v.is_finite() {
                    let vf = v as f64;
                    let x0 = sc.rk_f32[s];
                    sc.c40[s] += 1;
                    sc.sm40[s] += vf;
                    sc.c20[s] += 1;
                    sc.sm20[s] += vf;
                    sc.sq20[s] += vf * vf;
                    if v > sc.mx20[s] {
                        sc.mx20[s] = v;
                    }
                    if v < sc.mn20[s] {
                        sc.mn20[s] = v;
                    }
                    let u_v = vf - 0.70;
                    if u_v > 0.0 {
                        sc.ur20[s] += u_v;
                        sc.ur5[s] += u_v;
                    }
                    let l_v = 0.30 - vf;
                    if l_v > 0.0 {
                        sc.lr20[s] += l_v;
                        sc.lr5[s] += l_v;
                    }
                    if x0.is_finite() {
                        if v < x0 {
                            sc.lt40[s] += 1.0;
                            sc.lt20[s] += 1.0;
                            sc.lt10[s] += 1.0;
                        } else if v == x0 {
                            sc.eq40[s] += 1.0;
                            sc.eq20[s] += 1.0;
                            sc.eq10[s] += 1.0;
                        }
                    }
                    sc.slp_t20[s] += tau;
                    sc.slp_t2_20[s] += tau2;
                    sc.slp_ty20[s] += tau * vf;
                    sc.c10[s] += 1;
                    sc.sm10[s] += vf;
                    sc.slp_t10[s] += tau;
                    sc.slp_t2_10[s] += tau2;
                    sc.slp_ty10[s] += tau * vf;
                    sc.c5[s] += 1;
                    sc.sm5[s] += vf;
                    if lag_u8 < w15_row[s] {
                        sc.cnt_t[0][s] += 1;
                        sc.sum_t[0][s] += vf;
                    }
                    if lag_u8 < w60_row[s] {
                        sc.cnt_t[2][s] += 1;
                        sc.sum_t[2][s] += vf;
                        sc.sq_t[2][s] += vf * vf;
                    }
                }
                let vf_f = row_xf[s];
                if vf_f.is_finite() {
                    let vfd = vf_f as f64;
                    sc.fc20[s] += 1;
                    sc.fsm20[s] += vfd;
                    sc.fsq20[s] += vfd * vfd;
                    sc.fc5[s] += 1;
                    sc.fsm5[s] += vfd;
                }
            }
        } else if lag < 10 {
            let row_xf = &sc.ring_b[rs * n_stocks..(rs + 1) * n_stocks];
            for s in 0..n_stocks {
                let v = row_x[s];
                if v.is_finite() {
                    let vf = v as f64;
                    let x0 = sc.rk_f32[s];
                    sc.c40[s] += 1;
                    sc.sm40[s] += vf;
                    sc.c20[s] += 1;
                    sc.sm20[s] += vf;
                    sc.sq20[s] += vf * vf;
                    if v > sc.mx20[s] {
                        sc.mx20[s] = v;
                    }
                    if v < sc.mn20[s] {
                        sc.mn20[s] = v;
                    }
                    let u_v = vf - 0.70;
                    if u_v > 0.0 {
                        sc.ur20[s] += u_v;
                    }
                    let l_v = 0.30 - vf;
                    if l_v > 0.0 {
                        sc.lr20[s] += l_v;
                    }
                    if x0.is_finite() {
                        if v < x0 {
                            sc.lt40[s] += 1.0;
                            sc.lt20[s] += 1.0;
                            sc.lt10[s] += 1.0;
                        } else if v == x0 {
                            sc.eq40[s] += 1.0;
                            sc.eq20[s] += 1.0;
                            sc.eq10[s] += 1.0;
                        }
                    }
                    sc.slp_t20[s] += tau;
                    sc.slp_t2_20[s] += tau2;
                    sc.slp_ty20[s] += tau * vf;
                    sc.c10[s] += 1;
                    sc.sm10[s] += vf;
                    sc.slp_t10[s] += tau;
                    sc.slp_t2_10[s] += tau2;
                    sc.slp_ty10[s] += tau * vf;
                    if lag_u8 < w15_row[s] {
                        sc.cnt_t[0][s] += 1;
                        sc.sum_t[0][s] += vf;
                    }
                    if lag_u8 < w60_row[s] {
                        sc.cnt_t[2][s] += 1;
                        sc.sum_t[2][s] += vf;
                        sc.sq_t[2][s] += vf * vf;
                    }
                }
                let vf_f = row_xf[s];
                if vf_f.is_finite() {
                    let vfd = vf_f as f64;
                    sc.fc20[s] += 1;
                    sc.fsm20[s] += vfd;
                    sc.fsq20[s] += vfd * vfd;
                }
            }
        } else if lag < 20 {
            let row_xf = &sc.ring_b[rs * n_stocks..(rs + 1) * n_stocks];
            for s in 0..n_stocks {
                let v = row_x[s];
                if v.is_finite() {
                    let vf = v as f64;
                    let x0 = sc.rk_f32[s];
                    sc.c40[s] += 1;
                    sc.sm40[s] += vf;
                    sc.c20[s] += 1;
                    sc.sm20[s] += vf;
                    sc.sq20[s] += vf * vf;
                    if v > sc.mx20[s] {
                        sc.mx20[s] = v;
                    }
                    if v < sc.mn20[s] {
                        sc.mn20[s] = v;
                    }
                    let u_v = vf - 0.70;
                    if u_v > 0.0 {
                        sc.ur20[s] += u_v;
                    }
                    let l_v = 0.30 - vf;
                    if l_v > 0.0 {
                        sc.lr20[s] += l_v;
                    }
                    if x0.is_finite() {
                        if v < x0 {
                            sc.lt40[s] += 1.0;
                            sc.lt20[s] += 1.0;
                        } else if v == x0 {
                            sc.eq40[s] += 1.0;
                            sc.eq20[s] += 1.0;
                        }
                    }
                    sc.slp_t20[s] += tau;
                    sc.slp_t2_20[s] += tau2;
                    sc.slp_ty20[s] += tau * vf;
                    if lag_u8 < w15_row[s] {
                        sc.cnt_t[0][s] += 1;
                        sc.sum_t[0][s] += vf;
                    }
                    if lag_u8 < w60_row[s] {
                        sc.cnt_t[2][s] += 1;
                        sc.sum_t[2][s] += vf;
                        sc.sq_t[2][s] += vf * vf;
                    }
                }
                let vf_f = row_xf[s];
                if vf_f.is_finite() {
                    let vfd = vf_f as f64;
                    sc.fc20[s] += 1;
                    sc.fsm20[s] += vfd;
                    sc.fsq20[s] += vfd * vfd;
                }
            }
        } else {
            for s in 0..n_stocks {
                let v = row_x[s];
                if v.is_finite() {
                    let vf = v as f64;
                    let x0 = sc.rk_f32[s];
                    sc.c40[s] += 1;
                    sc.sm40[s] += vf;
                    if x0.is_finite() {
                        if v < x0 {
                            sc.lt40[s] += 1.0;
                        } else if v == x0 {
                            sc.eq40[s] += 1.0;
                        }
                    }
                    if lag_u8 < w15_row[s] {
                        sc.cnt_t[0][s] += 1;
                        sc.sum_t[0][s] += vf;
                    }
                    if lag_u8 < w60_row[s] {
                        sc.cnt_t[2][s] += 1;
                        sc.sum_t[2][s] += vf;
                        sc.sq_t[2][s] += vf * vf;
                    }
                }
            }
        }
    }

    // ts_abs_chg_10 (outer lag over ring_achg)
    let lim_a = (t + 1).min(10);
    sc.ca[..n_stocks].fill(0);
    sc.sa[..n_stocks].fill(0.0);
    for lag in 0..lim_a {
        let row_a = &sc.ring_achg[((t + 10 - lag) % 10) * n_stocks..(((t + 10 - lag) % 10) + 1) * n_stocks];
        for s in 0..n_stocks {
            let va = row_a[s];
            if va.is_finite() {
                sc.ca[s] += 1;
                sc.sa[s] += va as f64;
            }
        }
    }

    let xf0_row = &sc.ring_b[cur_slot * n_stocks..(cur_slot + 1) * n_stocks];
    let out = &mut sc.faces_day;
    for s in 0..n_stocks {
        let x0 = sc.rk_f32[s] as f64;
        let x0_fin = x0.is_finite();
        let c5 = sc.c5[s] as usize;
        let c10 = sc.c10[s] as usize;
        let c20 = sc.c20[s] as usize;
        let c40 = sc.c40[s] as usize;

        let ma5 = if c5 >= 2 { sc.sm5[s] / (c5 as f64) } else { f64::NAN };
        let ma10 = if c10 >= 5 { sc.sm10[s] / (c10 as f64) } else { f64::NAN };
        let ma20 = if c20 >= 10 { sc.sm20[s] / (c20 as f64) } else { f64::NAN };
        let ma40 = if c40 >= 20 { sc.sm40[s] / (c40 as f64) } else { f64::NAN };

        let std20 = if c20 >= 10 {
            let cf = c20 as f64;
            let vv = (sc.sq20[s] - sc.sm20[s] * sc.sm20[s] / cf) / ((c20 - 1) as f64);
            if vv > 0.0 { vv.sqrt() } else { 0.0 }
        } else {
            f64::NAN
        };

        let minp15 = ((w15_row[s] as usize) / 2).max(2);
        let minp60 = ((w60_row[s] as usize) / 2).max(2);
        let ct15 = sc.cnt_t[0][s] as usize;
        let ct60 = sc.cnt_t[2][s] as usize;
        let t15 = if ct15 >= minp15 { sc.sum_t[0][s] / (ct15 as f64) } else { f64::NAN };
        let t60 = if ct60 >= minp60 { sc.sum_t[2][s] / (ct60 as f64) } else { f64::NAN };
        let std_t60 = if ct60 >= minp60 && ct60 > 1 {
            let cf = ct60 as f64;
            let vv = (sc.sq_t[2][s] - sc.sum_t[2][s] * sc.sum_t[2][s] / cf) / ((ct60 - 1) as f64);
            if vv > 0.0 { vv.sqrt() } else { 0.0 }
        } else {
            f64::NAN
        };

        // Family A (0..4)
        out[0 * n_stocks + s] = if x0_fin && ma5.is_finite() { (x0 - ma5) as f32 } else { f32::NAN };
        out[1 * n_stocks + s] = if x0_fin && ma20.is_finite() { (x0 - ma20) as f32 } else { f32::NAN };
        out[2 * n_stocks + s] = if ma5.is_finite() && ma20.is_finite() { (ma5 - ma20) as f32 } else { f32::NAN };
        out[3 * n_stocks + s] = if ma5.is_finite() && ma40.is_finite() { (ma5 - ma40) as f32 } else { f32::NAN };
        out[4 * n_stocks + s] = if t15.is_finite() && t60.is_finite() { (t15 - t60) as f32 } else { f32::NAN };

        // Family B (5..9)
        let ew_ok = c5 >= 1 && sc.ew_seen[s] >= 3;
        if ew_ok {
            out[5 * n_stocks + s] = sc.ew_hl2[s];
            out[6 * n_stocks + s] = sc.ew_hl5[s];
            out[7 * n_stocks + s] = sc.ew_hl12[s];
            out[8 * n_stocks + s] = sc.ew_hl25[s];
            out[9 * n_stocks + s] = ((sc.ew_hl3[s] as f64) - (sc.ew_hl15[s] as f64)) as f32;
        } else {
            out[5 * n_stocks + s] = f32::NAN;
            out[6 * n_stocks + s] = f32::NAN;
            out[7 * n_stocks + s] = f32::NAN;
            out[8 * n_stocks + s] = f32::NAN;
            out[9 * n_stocks + s] = f32::NAN;
        }

        // Family C (10..14)
        out[10 * n_stocks + s] = if x0_fin && c10 >= 5 {
            ((sc.lt10[s] as f64 + 0.5 * sc.eq10[s] as f64) / (c10 as f64)) as f32
        } else {
            f32::NAN
        };
        out[11 * n_stocks + s] = if x0_fin && c20 >= 10 {
            ((sc.lt20[s] as f64 + 0.5 * sc.eq20[s] as f64) / (c20 as f64)) as f32
        } else {
            f32::NAN
        };
        out[12 * n_stocks + s] = if x0_fin && c40 >= 20 {
            ((sc.lt40[s] as f64 + 0.5 * sc.eq40[s] as f64) / (c40 as f64)) as f32
        } else {
            f32::NAN
        };
        out[13 * n_stocks + s] = if x0_fin && std20.is_finite() {
            ((x0 - ma20) / (std20 + 0.05)) as f32
        } else {
            f32::NAN
        };
        out[14 * n_stocks + s] = if x0_fin && std_t60.is_finite() {
            ((x0 - t60) / (std_t60 + 0.05)) as f32
        } else {
            f32::NAN
        };

        // Family D (15..18)
        out[15 * n_stocks + s] = if c10 >= 5 {
            let cf = c10 as f64;
            let den10 = sc.slp_t2_10[s] - sc.slp_t10[s] * sc.slp_t10[s] / cf;
            if den10 > 1e-9 {
                ((sc.slp_ty10[s] - sc.slp_t10[s] * sc.sm10[s] / cf) / den10) as f32
            } else {
                f32::NAN
            }
        } else {
            f32::NAN
        };
        out[16 * n_stocks + s] = if c20 >= 10 {
            let cf = c20 as f64;
            let den20 = sc.slp_t2_20[s] - sc.slp_t20[s] * sc.slp_t20[s] / cf;
            if den20 > 1e-9 {
                ((sc.slp_ty20[s] - sc.slp_t20[s] * sc.sm20[s] / cf) / den20) as f32
            } else {
                f32::NAN
            }
        } else {
            f32::NAN
        };
        out[17 * n_stocks + s] = if ma5.is_finite() && ma10.is_finite() && ma20.is_finite() {
            (ma5 - 2.0 * ma10 + ma20) as f32
        } else {
            f32::NAN
        };
        let ca = sc.ca[s] as usize;
        out[18 * n_stocks + s] = if ca >= 4 { (sc.sa[s] / (ca as f64)) as f32 } else { f32::NAN };

        // Family E (19..23)
        out[19 * n_stocks + s] = if c5 >= 2 { (sc.ur5[s] / (c5 as f64)) as f32 } else { f32::NAN };
        out[20 * n_stocks + s] = if c5 >= 2 { (sc.lr5[s] / (c5 as f64)) as f32 } else { f32::NAN };
        out[21 * n_stocks + s] = if c20 >= 10 { (sc.ur20[s] / (c20 as f64)) as f32 } else { f32::NAN };
        out[22 * n_stocks + s] = if c20 >= 10 { (sc.lr20[s] / (c20 as f64)) as f32 } else { f32::NAN };
        out[23 * n_stocks + s] = if c20 >= 10 {
            (0.5 * (sc.mx20[s] as f64 + sc.mn20[s] as f64) - ma20) as f32
        } else {
            f32::NAN
        };

        // Family F (24..27)
        let fc5 = sc.fc5[s] as usize;
        let fc20 = sc.fc20[s] as usize;
        let few_ok = fc5 >= 1 && sc.few_seen[s] >= 3;
        out[24 * n_stocks + s] = if few_ok { sc.few_hl12[s] } else { f32::NAN };
        out[25 * n_stocks + s] = if few_ok { sc.few_hl25[s] } else { f32::NAN };
        let fma5 = if fc5 >= 2 { sc.fsm5[s] / (fc5 as f64) } else { f64::NAN };
        let fma20 = if fc20 >= 10 { sc.fsm20[s] / (fc20 as f64) } else { f64::NAN };
        out[26 * n_stocks + s] = if fma5.is_finite() && fma20.is_finite() {
            (fma5 - fma20) as f32
        } else {
            f32::NAN
        };
        let xf0 = xf0_row[s] as f64;
        if xf0.is_finite() && fc20 >= 10 {
            let cf = fc20 as f64;
            let fvv = (sc.fsq20[s] - sc.fsm20[s] * sc.fsm20[s] / cf) / ((fc20 - 1) as f64);
            let fstd20 = if fvv > 0.0 { fvv.sqrt() } else { 0.0 };
            out[27 * n_stocks + s] = ((xf0 - fma20) / (fstd20 + 0.05)) as f32;
        } else {
            out[27 * n_stocks + s] = f32::NAN;
        }
    }
}

// ==============================================================================
// Block 1B: Exact 15 IndSW1 faces (31-bucket industry sort + flipped loop!)
// ==============================================================================
#[inline]
fn compute_ind_pct_fold_into(
    u_row: &[u16],
    ind_row: &[i8],
    n_stocks: usize,
    mut out_pct: Option<&mut [f32]>,
    mut out_fold: Option<&mut [f32]>,
    ind_keys: &mut [u32],
    ind_cnt: &mut [usize; N_INDS],
    ind_off: &mut [usize; N_INDS + 1],
    ind_pos: &mut [usize; N_INDS],
) {
    if let Some(p) = out_pct.as_deref_mut() {
        p[..n_stocks].fill(f32::NAN);
    }
    if let Some(f) = out_fold.as_deref_mut() {
        f[..n_stocks].fill(f32::NAN);
    }
    ind_cnt.fill(0);

    let mut tot = 0usize;
    for s in 0..n_stocks {
        let ind = ind_row[s];
        if ind >= 0 && (ind as usize) < N_INDS && u_row[s] != U16_NAN {
            ind_cnt[ind as usize] += 1;
            tot += 1;
        }
    }
    if tot < 50 {
        return;
    }

    let mut acc = 0usize;
    for k in 0..N_INDS {
        ind_off[k] = acc;
        ind_pos[k] = acc;
        acc += ind_cnt[k];
    }
    ind_off[N_INDS] = acc;

    for s in 0..n_stocks {
        let ind = ind_row[s];
        let code = u_row[s];
        if ind >= 0 && (ind as usize) < N_INDS && code != U16_NAN {
            let k = ind as usize;
            let dst = ind_pos[k];
            ind_pos[k] = dst + 1;
            ind_keys[dst] = ((code as u32) << 16) | (s as u32);
        }
    }

    match (out_pct, out_fold) {
        (Some(p_dst), Some(f_dst)) => {
            for k in 0..N_INDS {
                let p0 = ind_off[k];
                let p1 = ind_off[k + 1];
                let seg_n = p1 - p0;
                if seg_n < 8 {
                    continue;
                }
                ind_keys[p0..p1].sort_unstable();
                let inv_n = 1.0f64 / (seg_n as f64);
                let mut i = p0;
                while i < p1 {
                    let code0 = ind_keys[i] >> 16;
                    let mut j = i + 1;
                    while j < p1 && (ind_keys[j] >> 16) == code0 {
                        j += 1;
                    }
                    let avg_rk = 0.5 * ((i - p0 + 1 + j - p0) as f64);
                    let pct = (avg_rk - 0.5) * inv_n;
                    let fld = (pct - 0.5).abs() * 2.0;
                    let pct_f = pct as f32;
                    let fld_f = fld as f32;
                    for m in i..j {
                        let st = (ind_keys[m] & 0xFFFF) as usize;
                        p_dst[st] = pct_f;
                        f_dst[st] = fld_f;
                    }
                    i = j;
                }
            }
        }
        (Some(p_dst), None) => {
            for k in 0..N_INDS {
                let p0 = ind_off[k];
                let p1 = ind_off[k + 1];
                let seg_n = p1 - p0;
                if seg_n < 8 {
                    continue;
                }
                ind_keys[p0..p1].sort_unstable();
                let inv_n = 1.0f64 / (seg_n as f64);
                let mut i = p0;
                while i < p1 {
                    let code0 = ind_keys[i] >> 16;
                    let mut j = i + 1;
                    while j < p1 && (ind_keys[j] >> 16) == code0 {
                        j += 1;
                    }
                    let avg_rk = 0.5 * ((i - p0 + 1 + j - p0) as f64);
                    let pct_f = ((avg_rk - 0.5) * inv_n) as f32;
                    for m in i..j {
                        let st = (ind_keys[m] & 0xFFFF) as usize;
                        p_dst[st] = pct_f;
                    }
                    i = j;
                }
            }
        }
        (None, Some(f_dst)) => {
            for k in 0..N_INDS {
                let p0 = ind_off[k];
                let p1 = ind_off[k + 1];
                let seg_n = p1 - p0;
                if seg_n < 8 {
                    continue;
                }
                ind_keys[p0..p1].sort_unstable();
                let inv_n = 1.0f64 / (seg_n as f64);
                let mut i = p0;
                while i < p1 {
                    let code0 = ind_keys[i] >> 16;
                    let mut j = i + 1;
                    while j < p1 && (ind_keys[j] >> 16) == code0 {
                        j += 1;
                    }
                    let avg_rk = 0.5 * ((i - p0 + 1 + j - p0) as f64);
                    let pct = (avg_rk - 0.5) * inv_n;
                    let fld_f = ((pct - 0.5).abs() * 2.0) as f32;
                    for m in i..j {
                        let st = (ind_keys[m] & 0xFFFF) as usize;
                        f_dst[st] = fld_f;
                    }
                    i = j;
                }
            }
        }
        (None, None) => {}
    }
}

#[inline]
fn compute_ind_pct_and_fold_row(
    u_row: &[u16],
    ind_row: &[i8],
    n_stocks: usize,
    sc: &mut V2Scratch,
    out_slot: usize,
) {
    let off = out_slot * n_stocks;
    compute_ind_pct_fold_into(
        u_row,
        ind_row,
        n_stocks,
        Some(&mut sc.ring_a[off..off + n_stocks]),
        Some(&mut sc.ring_b[off..off + n_stocks]),
        &mut sc.ind_keys,
        &mut sc.ind_cnt,
        &mut sc.ind_off,
        &mut sc.ind_pos,
    );
}

fn compute_15_ind_faces_at_t(
    t: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    sc: &mut V2Scratch,
) {
    let max_lag = (t + 1).min(40);
    let cur_slot = t % 40;
    let tn = t_len * n_stocks;
    let w15_row = &win_len_turn[t * n_stocks..(t + 1) * n_stocks];
    let w30_row = &win_len_turn[tn + t * n_stocks..tn + (t + 1) * n_stocks];
    let w60_row = &win_len_turn[2 * tn + t * n_stocks..2 * tn + (t + 1) * n_stocks];

    sc.c5[..n_stocks].fill(0);
    sc.sm5[..n_stocks].fill(0.0);
    sc.c10[..n_stocks].fill(0);
    sc.sm10[..n_stocks].fill(0.0);
    sc.c20[..n_stocks].fill(0);
    sc.sm20[..n_stocks].fill(0.0);
    sc.sq20[..n_stocks].fill(0.0);
    sc.mx20[..n_stocks].fill(f32::NEG_INFINITY);
    sc.mn20[..n_stocks].fill(f32::INFINITY);
    sc.fc10[..n_stocks].fill(0);
    sc.fsm10[..n_stocks].fill(0.0);
    sc.fc20[..n_stocks].fill(0);
    sc.fsm20[..n_stocks].fill(0.0);
    for h in 0..3 {
        sc.cnt_t[h][..n_stocks].fill(0);
        sc.sum_t[h][..n_stocks].fill(0.0);
    }

    for lag in 0..max_lag {
        let rs = (t + 40 - lag) % 40;
        let row_p = &sc.ring_a[rs * n_stocks..(rs + 1) * n_stocks];
        let lag_u8 = lag as u8;
        if lag < 20 {
            let row_f = &sc.ring_b[rs * n_stocks..(rs + 1) * n_stocks];
            for s in 0..n_stocks {
                let v = row_p[s];
                if v.is_finite() {
                    let vf = v as f64;
                    sc.c20[s] += 1;
                    sc.sm20[s] += vf;
                    sc.sq20[s] += vf * vf;
                    if v > sc.mx20[s] {
                        sc.mx20[s] = v;
                    }
                    if v < sc.mn20[s] {
                        sc.mn20[s] = v;
                    }
                    if lag < 10 {
                        sc.c10[s] += 1;
                        sc.sm10[s] += vf;
                        if lag < 5 {
                            sc.c5[s] += 1;
                            sc.sm5[s] += vf;
                        }
                    }
                    if lag_u8 < w15_row[s] {
                        sc.cnt_t[0][s] += 1;
                        sc.sum_t[0][s] += vf;
                    }
                    if lag_u8 < w30_row[s] {
                        sc.cnt_t[1][s] += 1;
                        sc.sum_t[1][s] += vf;
                    }
                    if lag_u8 < w60_row[s] {
                        sc.cnt_t[2][s] += 1;
                        sc.sum_t[2][s] += vf;
                    }
                }
                let vf_f = row_f[s];
                if vf_f.is_finite() {
                    let vfd = vf_f as f64;
                    sc.fc20[s] += 1;
                    sc.fsm20[s] += vfd;
                    if lag < 10 {
                        sc.fc10[s] += 1;
                        sc.fsm10[s] += vfd;
                    }
                }
            }
        } else {
            for s in 0..n_stocks {
                let v = row_p[s];
                if v.is_finite() {
                    let vf = v as f64;
                    if lag_u8 < w15_row[s] {
                        sc.cnt_t[0][s] += 1;
                        sc.sum_t[0][s] += vf;
                    }
                    if lag_u8 < w30_row[s] {
                        sc.cnt_t[1][s] += 1;
                        sc.sum_t[1][s] += vf;
                    }
                    if lag_u8 < w60_row[s] {
                        sc.cnt_t[2][s] += 1;
                        sc.sum_t[2][s] += vf;
                    }
                }
            }
        }
    }

    let cur_p = &sc.ring_a[cur_slot * n_stocks..(cur_slot + 1) * n_stocks];
    let cur_f = &sc.ring_b[cur_slot * n_stocks..(cur_slot + 1) * n_stocks];
    let out = &mut sc.faces_day;
    out[0..n_stocks].copy_from_slice(cur_p);
    out[12 * n_stocks..13 * n_stocks].copy_from_slice(cur_f);

    for s in 0..n_stocks {
        let c5 = sc.c5[s] as usize;
        let c10 = sc.c10[s] as usize;
        let c20 = sc.c20[s] as usize;
        let ma5 = if c5 >= 2 { sc.sm5[s] / (c5 as f64) } else { f64::NAN };
        let ma10 = if c10 >= 5 { sc.sm10[s] / (c10 as f64) } else { f64::NAN };
        let ma20 = if c20 >= 10 { sc.sm20[s] / (c20 as f64) } else { f64::NAN };
        out[1 * n_stocks + s] = ma5 as f32;
        out[2 * n_stocks + s] = ma10 as f32;
        out[3 * n_stocks + s] = ma20 as f32;
        out[4 * n_stocks + s] = if c20 >= 10 { sc.mx20[s] } else { f32::NAN };
        out[5 * n_stocks + s] = if c20 >= 10 { sc.mn20[s] } else { f32::NAN };
        out[6 * n_stocks + s] = if c20 >= 10 {
            let cf = c20 as f64;
            let vv = (sc.sq20[s] - sc.sm20[s] * sc.sm20[s] / cf) / ((c20 - 1) as f64);
            (if vv > 0.0 { vv.sqrt() } else { 0.0 }) as f32
        } else {
            f32::NAN
        };
        out[7 * n_stocks + s] = if c5 >= 1 && sc.ew_seen[s] >= 3 { sc.ew_hl12[s] } else { f32::NAN };
        out[8 * n_stocks + s] = if ma5.is_finite() && ma20.is_finite() { (ma5 - ma20) as f32 } else { f32::NAN };
        let ct15 = sc.cnt_t[0][s] as usize;
        let ct30 = sc.cnt_t[1][s] as usize;
        let ct60 = sc.cnt_t[2][s] as usize;
        out[9 * n_stocks + s] = if ct15 >= ((w15_row[s] as usize) / 2).max(2) {
            (sc.sum_t[0][s] / (ct15 as f64)) as f32
        } else {
            f32::NAN
        };
        out[10 * n_stocks + s] = if ct30 >= ((w30_row[s] as usize) / 2).max(2) {
            (sc.sum_t[1][s] / (ct30 as f64)) as f32
        } else {
            f32::NAN
        };
        out[11 * n_stocks + s] = if ct60 >= ((w60_row[s] as usize) / 2).max(2) {
            (sc.sum_t[2][s] / (ct60 as f64)) as f32
        } else {
            f32::NAN
        };
        let fc10 = sc.fc10[s] as usize;
        let fc20 = sc.fc20[s] as usize;
        out[13 * n_stocks + s] = if fc10 >= 5 { (sc.fsm10[s] / (fc10 as f64)) as f32 } else { f32::NAN };
        out[14 * n_stocks + s] = if fc20 >= 10 { (sc.fsm20[s] / (fc20 as f64)) as f32 } else { f32::NAN };
    }
}

// ==============================================================================
// Public FFI #1: Block 0 (50 B0 faces) batch streaming scanner
// ==============================================================================
#[no_mangle]
pub unsafe extern "C" fn sf_v2_scan_batch_b0_50faces_dual_g5g1(
    batch_raw_u16_ptr: *const u16,
    batch_fold_u16_ptr: *const u16,
    n_batch: usize,
    t_full: usize,
    n_stocks: usize,
    win_len_turn_ptr: *const u8,
    n_b10: usize,
    n_c2: usize,
    need_g5_c2: i32,
    need_g1_b10: i32,
    need_g1_c2: i32,
    need_fp_full: i32,
    need_fp_tr: i32,
    n_g5_tr: usize,
    g1_rows_ptr: *const i32,
    n_g1: usize,
    ev_g1_ptr: *const u8,
    q14_g1_ptr: *const f32,
    ret1_ord_ptr: *const f32,
    g5_from_g1_ptr: *const i32,
    n_g5: usize,
    ev_g5_ptr: *const u8,
    q14_g5_ptr: *const f32,
    ret5_ord_ptr: *const f32,
    fp_g1_map_full_ptr: *const i32,
    fp_stock_idx_full_ptr: *const i32,
    fp_g1_map_tr_ptr: *const i32,
    fp_stock_idx_tr_ptr: *const i32,
    n_fp_dates: usize,
    fp_k_per_day: usize,
    out_raw_offset: usize,
    out_ic5_b10_ptr: *mut f32,
    out_ic5_c2_ptr: *mut f32,
    out_ic1_b10_ptr: *mut f32,
    out_ic1_c2_ptr: *mut f32,
    out_fp_full_i8_ptr: *mut i8,
    out_fp_full_sc_ptr: *mut f32,
    out_res_full_sc_ptr: *mut f32,
    out_fp_tr_i8_ptr: *mut i8,
    out_fp_tr_sc_ptr: *mut f32,
    out_res_tr_sc_ptr: *mut f32,
    out_vd5_ptr: *mut u16,
    out_vd1_ptr: *mut u16,
) -> i32 {
    if batch_raw_u16_ptr.is_null() || batch_fold_u16_ptr.is_null() || n_batch == 0 || t_full == 0 || n_stocks == 0 {
        return -1;
    }
    let tn = t_full * n_stocks;
    let d_fp = n_fp_dates * fp_k_per_day;
    let do_g5_c2 = need_g5_c2 != 0 && !out_ic5_c2_ptr.is_null();
    let do_g1_10 = need_g1_b10 != 0 && !out_ic1_b10_ptr.is_null();
    let do_g1_c2 = need_g1_c2 != 0 && !out_ic1_c2_ptr.is_null();
    let do_fp_full = need_fp_full != 0 && !out_fp_full_i8_ptr.is_null() && !fp_g1_map_full_ptr.is_null();
    let do_fp_tr = need_fp_tr != 0 && !out_fp_tr_i8_ptr.is_null() && !fp_g1_map_tr_ptr.is_null();

    let batch_raw = std::slice::from_raw_parts(batch_raw_u16_ptr, n_batch * tn);
    let batch_fold = std::slice::from_raw_parts(batch_fold_u16_ptr, n_batch * tn);
    let win_len_turn = std::slice::from_raw_parts(win_len_turn_ptr, 3 * tn);
    let g1_rows = std::slice::from_raw_parts(g1_rows_ptr, n_g1);
    let ev_g1 = std::slice::from_raw_parts(ev_g1_ptr, n_g1 * n_stocks);
    let q14_g1 = std::slice::from_raw_parts(q14_g1_ptr, n_g1 * n_c2 * n_stocks);
    let ret1_ord = std::slice::from_raw_parts(ret1_ord_ptr, n_g1 * n_stocks);
    let g5_from_g1 = std::slice::from_raw_parts(g5_from_g1_ptr, n_g1);
    let ev_g5 = std::slice::from_raw_parts(ev_g5_ptr, n_g5 * n_stocks);
    let q14_g5 = std::slice::from_raw_parts(q14_g5_ptr, n_g5 * n_c2 * n_stocks);
    let ret5_ord = std::slice::from_raw_parts(ret5_ord_ptr, n_g5 * n_stocks);
    let fp_g1_map_full = if do_fp_full { std::slice::from_raw_parts(fp_g1_map_full_ptr, n_g1) } else { &[] };
    let fp_stock_idx_full = if do_fp_full { std::slice::from_raw_parts(fp_stock_idx_full_ptr, d_fp) } else { &[] };
    let fp_g1_map_tr = if do_fp_tr { std::slice::from_raw_parts(fp_g1_map_tr_ptr, n_g1) } else { &[] };
    let fp_stock_idx_tr = if do_fp_tr { std::slice::from_raw_parts(fp_stock_idx_tr_ptr, d_fp) } else { &[] };

    let p_ic5_10 = out_ic5_b10_ptr as usize;
    let p_ic5_c2 = out_ic5_c2_ptr as usize;
    let p_ic1_10 = out_ic1_b10_ptr as usize;
    let p_ic1_c2 = out_ic1_c2_ptr as usize;
    let p_fpf_i8 = out_fp_full_i8_ptr as usize;
    let p_fpf_sc = out_fp_full_sc_ptr as usize;
    let p_rsf_sc = out_res_full_sc_ptr as usize;
    let p_fpt_i8 = out_fp_tr_i8_ptr as usize;
    let p_fpt_sc = out_fp_tr_sc_ptr as usize;
    let p_rst_sc = out_res_tr_sc_ptr as usize;
    let p_vd5 = out_vd5_ptr as usize;
    let p_vd1 = out_vd1_ptr as usize;

    pool().install(|| {
        (0..n_batch).into_par_iter().for_each(|r| {
            V2_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure(n_stocks, n_c2, d_fp, do_fp_full, do_fp_tr);

                let g_raw = out_raw_offset + r;
                let base50 = g_raw * 50;
                let ic5_10_c = std::slice::from_raw_parts_mut((p_ic5_10 as *mut f32).add(base50 * n_g5), 50 * n_g5);
                let mut ic5_c2_c = if do_g5_c2 {
                    Some(std::slice::from_raw_parts_mut((p_ic5_c2 as *mut f32).add(base50 * n_g5), 50 * n_g5))
                } else {
                    None
                };
                let mut ic1_10_c = if do_g1_10 {
                    Some(std::slice::from_raw_parts_mut((p_ic1_10 as *mut f32).add(base50 * n_g1), 50 * n_g1))
                } else {
                    None
                };
                let mut ic1_c2_c = if do_g1_c2 {
                    Some(std::slice::from_raw_parts_mut((p_ic1_c2 as *mut f32).add(base50 * n_g1), 50 * n_g1))
                } else {
                    None
                };
                let vd5_c = std::slice::from_raw_parts_mut((p_vd5 as *mut u16).add(base50), 50);
                let mut vd1_c = if do_g1_10 && p_vd1 != 0 {
                    Some(std::slice::from_raw_parts_mut((p_vd1 as *mut u16).add(base50), 50))
                } else {
                    None
                };

                ic5_10_c.fill(f32::NAN);
                if let Some(s) = ic5_c2_c.as_deref_mut() { s.fill(f32::NAN); }
                if let Some(s) = ic1_10_c.as_deref_mut() { s.fill(f32::NAN); }
                if let Some(s) = ic1_c2_c.as_deref_mut() { s.fill(f32::NAN); }
                vd5_c.fill(0);
                if let Some(s) = vd1_c.as_deref_mut() { s.fill(0); }

                sc.sig_full_sum.fill(0.0);
                sc.sig_tr_sum.fill(0.0);
                sc.sig_tr_cnt.fill(0);
                for f in 0..50 {
                    if do_fp_full { sc.fp_full_acc[f][..d_fp].fill(0.0); }
                    if do_fp_tr { sc.fp_tr_acc[f][..d_fp].fill(0.0); }
                }

                let raw_src = &batch_raw[r * tn..(r + 1) * tn];
                let fold_src = &batch_fold[r * tn..(r + 1) * tn];

                for var_id in 0..2usize {
                    sc.ring_a[..40 * n_stocks].fill(f32::NAN);
                    sc.ring_b[..40 * n_stocks].fill(f32::NAN);
                    let u_mat = if var_id == 0 { raw_src } else { fold_src };

                    let mut te1_ptr = 0usize;
                    for t in 0..t_full {
                        let rs = t % 40;
                        let u_day = &u_mat[t * n_stocks..(t + 1) * n_stocks];
                        {
                            let sc_ref = &mut *sc;
                            load_u16_row_into_rk_pct(
                                u_day,
                                n_stocks,
                                &mut sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks],
                                &mut sc_ref.ring_b[rs * n_stocks..(rs + 1) * n_stocks],
                            );
                        }

                        while te1_ptr < n_g1 && (g1_rows[te1_ptr] as usize) == t {
                            let te1 = te1_ptr;
                            let fp_f = if do_fp_full { fp_g1_map_full[te1] } else { -1 };
                            let fp_t = if do_fp_tr { fp_g1_map_tr[te1] } else { -1 };
                            let te5_idx = g5_from_g1[te1];
                            let need_g1_step = do_g1_10 || do_g1_c2 || fp_f >= 0 || fp_t >= 0;
                            if !need_g1_step && te5_idx < 0 {
                                te1_ptr += 1;
                                continue;
                            }

                            compute_25_b0_faces_at_t(t, n_stocks, t_full, win_len_turn, &mut sc);

                            let sc_ref = &mut *sc;
                            let cnt1 = if need_g1_step {
                                let ev1_row = &ev_g1[te1 * n_stocks..(te1 + 1) * n_stocks];
                                let q1_day = &q14_g1[te1 * n_c2 * n_stocks..(te1 + 1) * n_c2 * n_stocks];
                                let r1_row = &ret1_ord[te1 * n_stocks..(te1 + 1) * n_stocks];
                                build_compact_day(
                                    ev1_row, q1_day, if do_g1_c2 { n_c2 } else { n_b10 }, r1_row, n_stocks,
                                    fp_f >= 0 || fp_t >= 0,
                                    &mut sc_ref.act_s1, &mut sc_ref.s_to_act1, &mut sc_ref.q_cmp1, &mut sc_ref.ret_cmp1,
                                )
                            } else {
                                0
                            };
                            let cnt5 = if te5_idx >= 0 {
                                let p5 = te5_idx as usize;
                                let ev5_row = &ev_g5[p5 * n_stocks..(p5 + 1) * n_stocks];
                                let q5_day = &q14_g5[p5 * n_c2 * n_stocks..(p5 + 1) * n_c2 * n_stocks];
                                let r5_row = &ret5_ord[p5 * n_stocks..(p5 + 1) * n_stocks];
                                build_compact_day(
                                    ev5_row, q5_day, if do_g5_c2 { n_c2 } else { n_b10 }, r5_row, n_stocks,
                                    false,
                                    &mut sc_ref.act_s5, &mut sc_ref.s_to_act1, &mut sc_ref.q_cmp5, &mut sc_ref.ret_cmp5,
                                )
                            } else {
                                0
                            };

                            for slot_id in 0..25usize {
                                let m_loc = var_id * 25 + slot_id;
                                let f_row = &sc_ref.faces_day[slot_id * n_stocks..(slot_id + 1) * n_stocks];

                                if need_g1_step {
                                    let fpf_opt = if fp_f >= 0 {
                                        let fs = fp_f as usize;
                                        Some((
                                            &fp_stock_idx_full[fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                            &mut sc_ref.fp_full_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                        ))
                                    } else {
                                        None
                                    };
                                    let fpt_opt = if fp_t >= 0 {
                                        let fs = fp_t as usize;
                                        Some((
                                            &fp_stock_idx_tr[fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                            &mut sc_ref.fp_tr_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                        ))
                                    } else {
                                        None
                                    };
                                    let (ic1_10, ic1_c2, sig1_10) = neutralize_and_spearman_dual_v2_compact(
                                        f_row, cnt1, &sc_ref.act_s1, &sc_ref.s_to_act1, &sc_ref.q_cmp1, n_b10, n_c2,
                                        do_g1_10, do_g1_c2,
                                        &sc_ref.ret_cmp1,
                                        &mut sc_ref.k_u32, &mut sc_ref.s_u16,
                                        &mut sc_ref.tmp_k, &mut sc_ref.tmp_i,
                                        &mut sc_ref.fin_buf,
                                        &mut sc_ref.rk_f32,
                                        &mut sc_ref.e10_f32,
                                        &mut sc_ref.ec2_f32,
                                        &mut sc_ref.proj_c[..n_c2],
                                        fpf_opt, fpt_opt,
                                    );
                                    if let Some(s_g1) = ic1_10_c.as_deref_mut() {
                                        if ic1_10.is_finite() {
                                            s_g1[m_loc * n_g1 + te1] = ic1_10;
                                            if let Some(v1) = vd1_c.as_deref_mut() {
                                                v1[m_loc] = v1[m_loc].saturating_add(1);
                                            }
                                            sc_ref.sig_full_sum[m_loc] += sig1_10 as f64;
                                        }
                                    }
                                    if let Some(s_g1c) = ic1_c2_c.as_deref_mut() {
                                        if ic1_c2.is_finite() {
                                            s_g1c[m_loc * n_g1 + te1] = ic1_c2;
                                        }
                                    }
                                }

                                if te5_idx >= 0 {
                                    let p5 = te5_idx as usize;
                                    let (ic5_10, ic5_c2, sig5_10) = neutralize_and_spearman_dual_v2_compact(
                                        f_row, cnt5, &sc_ref.act_s5, &sc_ref.s_to_act1, &sc_ref.q_cmp5, n_b10, n_c2,
                                        true, do_g5_c2,
                                        &sc_ref.ret_cmp5,
                                        &mut sc_ref.k_u32, &mut sc_ref.s_u16,
                                        &mut sc_ref.tmp_k, &mut sc_ref.tmp_i,
                                        &mut sc_ref.fin_buf,
                                        &mut sc_ref.rk_f32,
                                        &mut sc_ref.e10_f32,
                                        &mut sc_ref.ec2_f32,
                                        &mut sc_ref.proj_c[..n_c2],
                                        None, None,
                                    );
                                    if ic5_10.is_finite() {
                                        ic5_10_c[m_loc * n_g5 + p5] = ic5_10;
                                        if !do_g1_10 {
                                            sc_ref.sig_full_sum[m_loc] += sig5_10 as f64;
                                        }
                                        if p5 < n_g5_tr {
                                            sc_ref.sig_tr_sum[m_loc] += sig5_10 as f64;
                                            sc_ref.sig_tr_cnt[m_loc] = sc_ref.sig_tr_cnt[m_loc].saturating_add(1);
                                        }
                                        vd5_c[m_loc] = vd5_c[m_loc].saturating_add(1);
                                    }
                                    if let Some(s_c2) = ic5_c2_c.as_deref_mut() {
                                        if ic5_c2.is_finite() {
                                            s_c2[m_loc * n_g5 + p5] = ic5_c2;
                                        }
                                    }
                                }
                            }
                            te1_ptr += 1;
                        }
                    }
                }

                // Finalize FP & res_sc
                if do_fp_full {
                    let fpf_i8 = std::slice::from_raw_parts_mut((p_fpf_i8 as *mut i8).add(base50 * d_fp), 50 * d_fp);
                    let fpf_sc = std::slice::from_raw_parts_mut((p_fpf_sc as *mut f32).add(base50), 50);
                    let rsf_sc = std::slice::from_raw_parts_mut((p_rsf_sc as *mut f32).add(base50), 50);
                    for m_loc in 0..50usize {
                        let vd_ref = if let Some(v1) = vd1_c.as_deref() {
                            v1[m_loc] as usize
                        } else {
                            vd5_c[m_loc] as usize
                        };
                        rsf_sc[m_loc] = if vd_ref > 0 {
                            (sc.sig_full_sum[m_loc] / (vd_ref as f64)).clamp(0.10, 1.0) as f32
                        } else {
                            0.95
                        };
                        fpf_sc[m_loc] = quantize_fp_vec(
                            &sc.fp_full_acc[m_loc][..d_fp],
                            &mut fpf_i8[m_loc * d_fp..(m_loc + 1) * d_fp],
                        );
                    }
                }
                if do_fp_tr {
                    let fpt_i8 = std::slice::from_raw_parts_mut((p_fpt_i8 as *mut i8).add(base50 * d_fp), 50 * d_fp);
                    let fpt_sc = std::slice::from_raw_parts_mut((p_fpt_sc as *mut f32).add(base50), 50);
                    let rst_sc = std::slice::from_raw_parts_mut((p_rst_sc as *mut f32).add(base50), 50);
                    for m_loc in 0..50usize {
                        let c_tr = sc.sig_tr_cnt[m_loc] as usize;
                        rst_sc[m_loc] = if c_tr > 0 {
                            (sc.sig_tr_sum[m_loc] / (c_tr as f64)).clamp(0.10, 1.0) as f32
                        } else {
                            0.95
                        };
                        fpt_sc[m_loc] = quantize_fp_vec(
                            &sc.fp_tr_acc[m_loc][..d_fp],
                            &mut fpt_i8[m_loc * d_fp..(m_loc + 1) * d_fp],
                        );
                    }
                }
            });
        });
    });

    0
}

// ==============================================================================
// Public FFI #2: Block 1 (28 DynTs + 15 IndSW1 = 43 new faces) batch streaming scanner
// Writes into stride-50 Block 1 arrays at `(out_raw_offset + r) * 50 + f` (f in 0..43)
// ==============================================================================
#[no_mangle]
pub unsafe extern "C" fn sf_v2_scan_batch_new43_dual_g5g1(
    batch_raw_u16_ptr: *const u16,
    batch_fold_u16_ptr: *const u16,
    ind_mat_ptr: *const i8,
    n_batch: usize,
    t_full: usize,
    n_stocks: usize,
    win_len_turn_ptr: *const u8,
    n_b10: usize,
    n_c2: usize,
    need_g5_c2: i32,
    need_g1_b10: i32,
    need_g1_c2: i32,
    need_fp_full: i32,
    need_fp_tr: i32,
    n_g5_tr: usize,
    g1_rows_ptr: *const i32,
    n_g1: usize,
    ev_g1_ptr: *const u8,
    q14_g1_ptr: *const f32,
    ret1_ord_ptr: *const f32,
    g5_from_g1_ptr: *const i32,
    n_g5: usize,
    ev_g5_ptr: *const u8,
    q14_g5_ptr: *const f32,
    ret5_ord_ptr: *const f32,
    fp_g1_map_full_ptr: *const i32,
    fp_stock_idx_full_ptr: *const i32,
    fp_g1_map_tr_ptr: *const i32,
    fp_stock_idx_tr_ptr: *const i32,
    n_fp_dates: usize,
    fp_k_per_day: usize,
    out_raw_offset: usize,
    out_ic5_b10_ptr: *mut f32,
    out_ic5_c2_ptr: *mut f32,
    out_ic1_b10_ptr: *mut f32,
    out_ic1_c2_ptr: *mut f32,
    out_fp_full_i8_ptr: *mut i8,
    out_fp_full_sc_ptr: *mut f32,
    out_res_full_sc_ptr: *mut f32,
    out_fp_tr_i8_ptr: *mut i8,
    out_fp_tr_sc_ptr: *mut f32,
    out_res_tr_sc_ptr: *mut f32,
    out_vd5_ptr: *mut u16,
    out_vd1_ptr: *mut u16,
) -> i32 {
    if batch_raw_u16_ptr.is_null() || batch_fold_u16_ptr.is_null() || ind_mat_ptr.is_null() || n_batch == 0 {
        return -1;
    }
    let tn = t_full * n_stocks;
    let d_fp = n_fp_dates * fp_k_per_day;
    let do_g5_c2 = need_g5_c2 != 0 && !out_ic5_c2_ptr.is_null();
    let do_g1_10 = need_g1_b10 != 0 && !out_ic1_b10_ptr.is_null();
    let do_g1_c2 = need_g1_c2 != 0 && !out_ic1_c2_ptr.is_null();
    let do_fp_full = need_fp_full != 0 && !out_fp_full_i8_ptr.is_null() && !fp_g1_map_full_ptr.is_null();
    let do_fp_tr = need_fp_tr != 0 && !out_fp_tr_i8_ptr.is_null() && !fp_g1_map_tr_ptr.is_null();

    let batch_raw = std::slice::from_raw_parts(batch_raw_u16_ptr, n_batch * tn);
    let batch_fold = std::slice::from_raw_parts(batch_fold_u16_ptr, n_batch * tn);
    let ind_mat = std::slice::from_raw_parts(ind_mat_ptr, tn);
    let win_len_turn = std::slice::from_raw_parts(win_len_turn_ptr, 3 * tn);
    let g1_rows = std::slice::from_raw_parts(g1_rows_ptr, n_g1);
    let ev_g1 = std::slice::from_raw_parts(ev_g1_ptr, n_g1 * n_stocks);
    let q14_g1 = std::slice::from_raw_parts(q14_g1_ptr, n_g1 * n_c2 * n_stocks);
    let ret1_ord = std::slice::from_raw_parts(ret1_ord_ptr, n_g1 * n_stocks);
    let g5_from_g1 = std::slice::from_raw_parts(g5_from_g1_ptr, n_g1);
    let ev_g5 = std::slice::from_raw_parts(ev_g5_ptr, n_g5 * n_stocks);
    let q14_g5 = std::slice::from_raw_parts(q14_g5_ptr, n_g5 * n_c2 * n_stocks);
    let ret5_ord = std::slice::from_raw_parts(ret5_ord_ptr, n_g5 * n_stocks);
    let fp_g1_map_full = if do_fp_full { std::slice::from_raw_parts(fp_g1_map_full_ptr, n_g1) } else { &[] };
    let fp_stock_idx_full = if do_fp_full { std::slice::from_raw_parts(fp_stock_idx_full_ptr, d_fp) } else { &[] };
    let fp_g1_map_tr = if do_fp_tr { std::slice::from_raw_parts(fp_g1_map_tr_ptr, n_g1) } else { &[] };
    let fp_stock_idx_tr = if do_fp_tr { std::slice::from_raw_parts(fp_stock_idx_tr_ptr, d_fp) } else { &[] };

    let p_ic5_10 = out_ic5_b10_ptr as usize;
    let p_ic5_c2 = out_ic5_c2_ptr as usize;
    let p_ic1_10 = out_ic1_b10_ptr as usize;
    let p_ic1_c2 = out_ic1_c2_ptr as usize;
    let p_fpf_i8 = out_fp_full_i8_ptr as usize;
    let p_fpf_sc = out_fp_full_sc_ptr as usize;
    let p_rsf_sc = out_res_full_sc_ptr as usize;
    let p_fpt_i8 = out_fp_tr_i8_ptr as usize;
    let p_fpt_sc = out_fp_tr_sc_ptr as usize;
    let p_rst_sc = out_res_tr_sc_ptr as usize;
    let p_vd5 = out_vd5_ptr as usize;
    let p_vd1 = out_vd1_ptr as usize;

    let a2 = 1.0 - 0.5f64.powf(1.0 / 2.0);
    let a3 = 1.0 - 0.5f64.powf(1.0 / 3.0);
    let a5 = 1.0 - 0.5f64.powf(1.0 / 5.0);
    let a12 = 1.0 - 0.5f64.powf(1.0 / 12.0);
    let a15 = 1.0 - 0.5f64.powf(1.0 / 15.0);
    let a25 = 1.0 - 0.5f64.powf(1.0 / 25.0);

    pool().install(|| {
        (0..n_batch).into_par_iter().for_each(|r| {
            V2_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure(n_stocks, n_c2, d_fp, do_fp_full, do_fp_tr);

                let g_raw = out_raw_offset + r;
                let base50 = g_raw * 50;
                let ic5_10_c = std::slice::from_raw_parts_mut((p_ic5_10 as *mut f32).add(base50 * n_g5), 50 * n_g5);
                let mut ic5_c2_c = if do_g5_c2 {
                    Some(std::slice::from_raw_parts_mut((p_ic5_c2 as *mut f32).add(base50 * n_g5), 50 * n_g5))
                } else {
                    None
                };
                let mut ic1_10_c = if do_g1_10 {
                    Some(std::slice::from_raw_parts_mut((p_ic1_10 as *mut f32).add(base50 * n_g1), 50 * n_g1))
                } else {
                    None
                };
                let mut ic1_c2_c = if do_g1_c2 {
                    Some(std::slice::from_raw_parts_mut((p_ic1_c2 as *mut f32).add(base50 * n_g1), 50 * n_g1))
                } else {
                    None
                };
                let vd5_c = std::slice::from_raw_parts_mut((p_vd5 as *mut u16).add(base50), 50);
                let mut vd1_c = if do_g1_10 && p_vd1 != 0 {
                    Some(std::slice::from_raw_parts_mut((p_vd1 as *mut u16).add(base50), 50))
                } else {
                    None
                };

                ic5_10_c.fill(f32::NAN);
                if let Some(s) = ic5_c2_c.as_deref_mut() { s.fill(f32::NAN); }
                if let Some(s) = ic1_10_c.as_deref_mut() { s.fill(f32::NAN); }
                if let Some(s) = ic1_c2_c.as_deref_mut() { s.fill(f32::NAN); }
                vd5_c.fill(0);
                if let Some(s) = vd1_c.as_deref_mut() { s.fill(0); }

                sc.sig_full_sum.fill(0.0);
                sc.sig_tr_sum.fill(0.0);
                sc.sig_tr_cnt.fill(0);
                for f in 0..43 {
                    if do_fp_full { sc.fp_full_acc[f][..d_fp].fill(0.0); }
                    if do_fp_tr { sc.fp_tr_acc[f][..d_fp].fill(0.0); }
                }

                let raw_src = &batch_raw[r * tn..(r + 1) * tn];
                let fold_src = &batch_fold[r * tn..(r + 1) * tn];

                // ---------- Pass A: 28 DynTs faces (slots 0..27) ----------
                sc.ring_a[..40 * n_stocks].fill(f32::NAN);
                sc.ring_b[..40 * n_stocks].fill(f32::NAN);
                sc.ring_achg[..10 * n_stocks].fill(f32::NAN);
                sc.ew_hl2[..n_stocks].fill(0.0);
                sc.ew_hl3[..n_stocks].fill(0.0);
                sc.ew_hl5[..n_stocks].fill(0.0);
                sc.ew_hl12[..n_stocks].fill(0.0);
                sc.ew_hl15[..n_stocks].fill(0.0);
                sc.ew_hl25[..n_stocks].fill(0.0);
                sc.ew_seen[..n_stocks].fill(0);
                sc.few_hl12[..n_stocks].fill(0.0);
                sc.few_hl25[..n_stocks].fill(0.0);
                sc.few_seen[..n_stocks].fill(0);
                sc.prev_x[..n_stocks].fill(f32::NAN);

                let mut te1_ptr = 0usize;
                for t in 0..t_full {
                    let rs = t % 40;
                    let aslot = t % 10;
                    {
                        let sc_ref = &mut *sc;
                        load_u16_row_into_pct(&raw_src[t * n_stocks..(t + 1) * n_stocks], n_stocks, &mut sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks]);
                        load_u16_row_into_pct(&fold_src[t * n_stocks..(t + 1) * n_stocks], n_stocks, &mut sc_ref.ring_b[rs * n_stocks..(rs + 1) * n_stocks]);

                        let row_x = &sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks];
                        let row_xf = &sc_ref.ring_b[rs * n_stocks..(rs + 1) * n_stocks];
                        let row_a = &mut sc_ref.ring_achg[aslot * n_stocks..(aslot + 1) * n_stocks];
                        for s in 0..n_stocks {
                            let xv = row_x[s] as f64;
                            if xv.is_finite() {
                                let pv = sc_ref.prev_x[s] as f64;
                                row_a[s] = if pv.is_finite() { (xv - pv).abs() as f32 } else { f32::NAN };
                                sc_ref.prev_x[s] = xv as f32;
                                if sc_ref.ew_seen[s] == 0 {
                                    let x32 = xv as f32;
                                    sc_ref.ew_hl2[s] = x32;
                                    sc_ref.ew_hl3[s] = x32;
                                    sc_ref.ew_hl5[s] = x32;
                                    sc_ref.ew_hl12[s] = x32;
                                    sc_ref.ew_hl15[s] = x32;
                                    sc_ref.ew_hl25[s] = x32;
                                } else {
                                    sc_ref.ew_hl2[s] = (a2 * xv + (1.0 - a2) * (sc_ref.ew_hl2[s] as f64)) as f32;
                                    sc_ref.ew_hl3[s] = (a3 * xv + (1.0 - a3) * (sc_ref.ew_hl3[s] as f64)) as f32;
                                    sc_ref.ew_hl5[s] = (a5 * xv + (1.0 - a5) * (sc_ref.ew_hl5[s] as f64)) as f32;
                                    sc_ref.ew_hl12[s] = (a12 * xv + (1.0 - a12) * (sc_ref.ew_hl12[s] as f64)) as f32;
                                    sc_ref.ew_hl15[s] = (a15 * xv + (1.0 - a15) * (sc_ref.ew_hl15[s] as f64)) as f32;
                                    sc_ref.ew_hl25[s] = (a25 * xv + (1.0 - a25) * (sc_ref.ew_hl25[s] as f64)) as f32;
                                }
                                sc_ref.ew_seen[s] += 1;
                            } else {
                                row_a[s] = f32::NAN;
                            }
                            let xfv = row_xf[s] as f64;
                            if xfv.is_finite() {
                                if sc_ref.few_seen[s] == 0 {
                                    let xf32 = xfv as f32;
                                    sc_ref.few_hl12[s] = xf32;
                                    sc_ref.few_hl25[s] = xf32;
                                } else {
                                    sc_ref.few_hl12[s] = (a12 * xfv + (1.0 - a12) * (sc_ref.few_hl12[s] as f64)) as f32;
                                    sc_ref.few_hl25[s] = (a25 * xfv + (1.0 - a25) * (sc_ref.few_hl25[s] as f64)) as f32;
                                }
                                sc_ref.few_seen[s] += 1;
                            }
                        }
                    }

                    while te1_ptr < n_g1 && (g1_rows[te1_ptr] as usize) == t {
                        let te1 = te1_ptr;
                        let fp_f = if do_fp_full { fp_g1_map_full[te1] } else { -1 };
                        let fp_t = if do_fp_tr { fp_g1_map_tr[te1] } else { -1 };
                        let te5_idx = g5_from_g1[te1];
                        let need_g1_step = do_g1_10 || do_g1_c2 || fp_f >= 0 || fp_t >= 0;
                        if !need_g1_step && te5_idx < 0 {
                            te1_ptr += 1;
                            continue;
                        }

                        compute_28_ts_faces_at_t(t, n_stocks, t_full, win_len_turn, &mut sc);

                        let sc_ref = &mut *sc;
                        let cnt1 = if need_g1_step {
                            let ev1_row = &ev_g1[te1 * n_stocks..(te1 + 1) * n_stocks];
                            let q1_day = &q14_g1[te1 * n_c2 * n_stocks..(te1 + 1) * n_c2 * n_stocks];
                            let r1_row = &ret1_ord[te1 * n_stocks..(te1 + 1) * n_stocks];
                            build_compact_day(
                                ev1_row, q1_day, if do_g1_c2 { n_c2 } else { n_b10 }, r1_row, n_stocks,
                                fp_f >= 0 || fp_t >= 0,
                                &mut sc_ref.act_s1, &mut sc_ref.s_to_act1, &mut sc_ref.q_cmp1, &mut sc_ref.ret_cmp1,
                            )
                        } else {
                            0
                        };
                        let cnt5 = if te5_idx >= 0 {
                            let p5 = te5_idx as usize;
                            let ev5_row = &ev_g5[p5 * n_stocks..(p5 + 1) * n_stocks];
                            let q5_day = &q14_g5[p5 * n_c2 * n_stocks..(p5 + 1) * n_c2 * n_stocks];
                            let r5_row = &ret5_ord[p5 * n_stocks..(p5 + 1) * n_stocks];
                            build_compact_day(
                                ev5_row, q5_day, if do_g5_c2 { n_c2 } else { n_b10 }, r5_row, n_stocks,
                                false,
                                &mut sc_ref.act_s5, &mut sc_ref.s_to_act1, &mut sc_ref.q_cmp5, &mut sc_ref.ret_cmp5,
                            )
                        } else {
                            0
                        };

                        for m_loc in 0..28usize {
                            let f_row = &sc_ref.faces_day[m_loc * n_stocks..(m_loc + 1) * n_stocks];
                            if need_g1_step {
                                let fpf_opt = if fp_f >= 0 {
                                    let fs = fp_f as usize;
                                    Some((
                                        &fp_stock_idx_full[fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                        &mut sc_ref.fp_full_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                    ))
                                } else {
                                    None
                                };
                                let fpt_opt = if fp_t >= 0 {
                                    let fs = fp_t as usize;
                                    Some((
                                        &fp_stock_idx_tr[fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                        &mut sc_ref.fp_tr_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                    ))
                                } else {
                                    None
                                };
                                let (ic1_10, ic1_c2, sig1_10) = neutralize_and_spearman_dual_v2_compact(
                                    f_row, cnt1, &sc_ref.act_s1, &sc_ref.s_to_act1, &sc_ref.q_cmp1, n_b10, n_c2,
                                    do_g1_10, do_g1_c2,
                                    &sc_ref.ret_cmp1,
                                    &mut sc_ref.k_u32, &mut sc_ref.s_u16,
                                    &mut sc_ref.tmp_k, &mut sc_ref.tmp_i,
                                    &mut sc_ref.fin_buf,
                                    &mut sc_ref.rk_f32,
                                    &mut sc_ref.e10_f32,
                                    &mut sc_ref.ec2_f32,
                                    &mut sc_ref.proj_c[..n_c2],
                                    fpf_opt, fpt_opt,
                                );
                                if let Some(s_g1) = ic1_10_c.as_deref_mut() {
                                    if ic1_10.is_finite() {
                                        s_g1[m_loc * n_g1 + te1] = ic1_10;
                                        if let Some(v1) = vd1_c.as_deref_mut() {
                                            v1[m_loc] = v1[m_loc].saturating_add(1);
                                        }
                                        sc_ref.sig_full_sum[m_loc] += sig1_10 as f64;
                                    }
                                }
                                if let Some(s_g1c) = ic1_c2_c.as_deref_mut() {
                                    if ic1_c2.is_finite() {
                                        s_g1c[m_loc * n_g1 + te1] = ic1_c2;
                                    }
                                }
                            }
                            if te5_idx >= 0 {
                                let p5 = te5_idx as usize;
                                let (ic5_10, ic5_c2, sig5_10) = neutralize_and_spearman_dual_v2_compact(
                                    f_row, cnt5, &sc_ref.act_s5, &sc_ref.s_to_act1, &sc_ref.q_cmp5, n_b10, n_c2,
                                    true, do_g5_c2,
                                    &sc_ref.ret_cmp5,
                                    &mut sc_ref.k_u32, &mut sc_ref.s_u16,
                                    &mut sc_ref.tmp_k, &mut sc_ref.tmp_i,
                                    &mut sc_ref.fin_buf,
                                    &mut sc_ref.rk_f32,
                                    &mut sc_ref.e10_f32,
                                    &mut sc_ref.ec2_f32,
                                    &mut sc_ref.proj_c[..n_c2],
                                    None, None,
                                );
                                if ic5_10.is_finite() {
                                    ic5_10_c[m_loc * n_g5 + p5] = ic5_10;
                                    if !do_g1_10 {
                                        sc_ref.sig_full_sum[m_loc] += sig5_10 as f64;
                                    }
                                    if p5 < n_g5_tr {
                                        sc_ref.sig_tr_sum[m_loc] += sig5_10 as f64;
                                        sc_ref.sig_tr_cnt[m_loc] = sc_ref.sig_tr_cnt[m_loc].saturating_add(1);
                                    }
                                    vd5_c[m_loc] = vd5_c[m_loc].saturating_add(1);
                                }
                                if let Some(s_c2) = ic5_c2_c.as_deref_mut() {
                                    if ic5_c2.is_finite() {
                                        s_c2[m_loc * n_g5 + p5] = ic5_c2;
                                    }
                                }
                            }
                        }
                        te1_ptr += 1;
                    }
                }

                // ---------- Pass B: 15 IndSW1 faces (slots 28..42) ----------
                sc.ring_a[..40 * n_stocks].fill(f32::NAN);
                sc.ring_b[..40 * n_stocks].fill(f32::NAN);
                sc.ew_hl12[..n_stocks].fill(0.0);
                sc.ew_seen[..n_stocks].fill(0);

                let mut te1_ptr = 0usize;
                for t in 0..t_full {
                    let rs = t % 40;
                    compute_ind_pct_and_fold_row(
                        &raw_src[t * n_stocks..(t + 1) * n_stocks],
                        &ind_mat[t * n_stocks..(t + 1) * n_stocks],
                        n_stocks,
                        &mut sc,
                        rs,
                    );
                    {
                        let sc_ref = &mut *sc;
                        let row_p = &sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks];
                        for s in 0..n_stocks {
                            let xv = row_p[s] as f64;
                            if xv.is_finite() {
                                if sc_ref.ew_seen[s] == 0 {
                                    sc_ref.ew_hl12[s] = xv as f32;
                                } else {
                                    sc_ref.ew_hl12[s] = (a12 * xv + (1.0 - a12) * (sc_ref.ew_hl12[s] as f64)) as f32;
                                }
                                sc_ref.ew_seen[s] += 1;
                            }
                        }
                    }

                    while te1_ptr < n_g1 && (g1_rows[te1_ptr] as usize) == t {
                        let te1 = te1_ptr;
                        let fp_f = if do_fp_full { fp_g1_map_full[te1] } else { -1 };
                        let fp_t = if do_fp_tr { fp_g1_map_tr[te1] } else { -1 };
                        let te5_idx = g5_from_g1[te1];
                        let need_g1_step = do_g1_10 || do_g1_c2 || fp_f >= 0 || fp_t >= 0;
                        if !need_g1_step && te5_idx < 0 {
                            te1_ptr += 1;
                            continue;
                        }

                        compute_15_ind_faces_at_t(t, n_stocks, t_full, win_len_turn, &mut sc);

                        let sc_ref = &mut *sc;
                        let cnt1 = if need_g1_step {
                            let ev1_row = &ev_g1[te1 * n_stocks..(te1 + 1) * n_stocks];
                            let q1_day = &q14_g1[te1 * n_c2 * n_stocks..(te1 + 1) * n_c2 * n_stocks];
                            let r1_row = &ret1_ord[te1 * n_stocks..(te1 + 1) * n_stocks];
                            build_compact_day(
                                ev1_row, q1_day, if do_g1_c2 { n_c2 } else { n_b10 }, r1_row, n_stocks,
                                fp_f >= 0 || fp_t >= 0,
                                &mut sc_ref.act_s1, &mut sc_ref.s_to_act1, &mut sc_ref.q_cmp1, &mut sc_ref.ret_cmp1,
                            )
                        } else {
                            0
                        };
                        let cnt5 = if te5_idx >= 0 {
                            let p5 = te5_idx as usize;
                            let ev5_row = &ev_g5[p5 * n_stocks..(p5 + 1) * n_stocks];
                            let q5_day = &q14_g5[p5 * n_c2 * n_stocks..(p5 + 1) * n_c2 * n_stocks];
                            let r5_row = &ret5_ord[p5 * n_stocks..(p5 + 1) * n_stocks];
                            build_compact_day(
                                ev5_row, q5_day, if do_g5_c2 { n_c2 } else { n_b10 }, r5_row, n_stocks,
                                false,
                                &mut sc_ref.act_s5, &mut sc_ref.s_to_act1, &mut sc_ref.q_cmp5, &mut sc_ref.ret_cmp5,
                            )
                        } else {
                            0
                        };

                        for j in 0..15usize {
                            let m_loc = 28 + j;
                            let f_row = &sc_ref.faces_day[j * n_stocks..(j + 1) * n_stocks];
                            if need_g1_step {
                                let fpf_opt = if fp_f >= 0 {
                                    let fs = fp_f as usize;
                                    Some((
                                        &fp_stock_idx_full[fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                        &mut sc_ref.fp_full_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                    ))
                                } else {
                                    None
                                };
                                let fpt_opt = if fp_t >= 0 {
                                    let fs = fp_t as usize;
                                    Some((
                                        &fp_stock_idx_tr[fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                        &mut sc_ref.fp_tr_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day],
                                    ))
                                } else {
                                    None
                                };
                                let (ic1_10, ic1_c2, sig1_10) = neutralize_and_spearman_dual_v2_compact(
                                    f_row, cnt1, &sc_ref.act_s1, &sc_ref.s_to_act1, &sc_ref.q_cmp1, n_b10, n_c2,
                                    do_g1_10, do_g1_c2,
                                    &sc_ref.ret_cmp1,
                                    &mut sc_ref.k_u32, &mut sc_ref.s_u16,
                                    &mut sc_ref.tmp_k, &mut sc_ref.tmp_i,
                                    &mut sc_ref.fin_buf,
                                    &mut sc_ref.rk_f32,
                                    &mut sc_ref.e10_f32,
                                    &mut sc_ref.ec2_f32,
                                    &mut sc_ref.proj_c[..n_c2],
                                    fpf_opt, fpt_opt,
                                );
                                if let Some(s_g1) = ic1_10_c.as_deref_mut() {
                                    if ic1_10.is_finite() {
                                        s_g1[m_loc * n_g1 + te1] = ic1_10;
                                        if let Some(v1) = vd1_c.as_deref_mut() {
                                            v1[m_loc] = v1[m_loc].saturating_add(1);
                                        }
                                        sc_ref.sig_full_sum[m_loc] += sig1_10 as f64;
                                    }
                                }
                                if let Some(s_g1c) = ic1_c2_c.as_deref_mut() {
                                    if ic1_c2.is_finite() {
                                        s_g1c[m_loc * n_g1 + te1] = ic1_c2;
                                    }
                                }
                            }
                            if te5_idx >= 0 {
                                let p5 = te5_idx as usize;
                                let (ic5_10, ic5_c2, sig5_10) = neutralize_and_spearman_dual_v2_compact(
                                    f_row, cnt5, &sc_ref.act_s5, &sc_ref.s_to_act1, &sc_ref.q_cmp5, n_b10, n_c2,
                                    true, do_g5_c2,
                                    &sc_ref.ret_cmp5,
                                    &mut sc_ref.k_u32, &mut sc_ref.s_u16,
                                    &mut sc_ref.tmp_k, &mut sc_ref.tmp_i,
                                    &mut sc_ref.fin_buf,
                                    &mut sc_ref.rk_f32,
                                    &mut sc_ref.e10_f32,
                                    &mut sc_ref.ec2_f32,
                                    &mut sc_ref.proj_c[..n_c2],
                                    None, None,
                                );
                                if ic5_10.is_finite() {
                                    ic5_10_c[m_loc * n_g5 + p5] = ic5_10;
                                    if !do_g1_10 {
                                        sc_ref.sig_full_sum[m_loc] += sig5_10 as f64;
                                    }
                                    if p5 < n_g5_tr {
                                        sc_ref.sig_tr_sum[m_loc] += sig5_10 as f64;
                                        sc_ref.sig_tr_cnt[m_loc] = sc_ref.sig_tr_cnt[m_loc].saturating_add(1);
                                    }
                                    vd5_c[m_loc] = vd5_c[m_loc].saturating_add(1);
                                }
                                if let Some(s_c2) = ic5_c2_c.as_deref_mut() {
                                    if ic5_c2.is_finite() {
                                        s_c2[m_loc * n_g5 + p5] = ic5_c2;
                                    }
                                }
                            }
                        }
                        te1_ptr += 1;
                    }
                }

                // Finalize FP & res_sc for 0..43 (leave 43..50 zeroed/invalid)
                if do_fp_full {
                    let fpf_i8 = std::slice::from_raw_parts_mut((p_fpf_i8 as *mut i8).add(base50 * d_fp), 50 * d_fp);
                    let fpf_sc = std::slice::from_raw_parts_mut((p_fpf_sc as *mut f32).add(base50), 50);
                    let rsf_sc = std::slice::from_raw_parts_mut((p_rsf_sc as *mut f32).add(base50), 50);
                    for m_loc in 0..43usize {
                        let vd_ref = if let Some(v1) = vd1_c.as_deref() {
                            v1[m_loc] as usize
                        } else {
                            vd5_c[m_loc] as usize
                        };
                        rsf_sc[m_loc] = if vd_ref > 0 {
                            (sc.sig_full_sum[m_loc] / (vd_ref as f64)).clamp(0.10, 1.0) as f32
                        } else {
                            0.95
                        };
                        fpf_sc[m_loc] = quantize_fp_vec(
                            &sc.fp_full_acc[m_loc][..d_fp],
                            &mut fpf_i8[m_loc * d_fp..(m_loc + 1) * d_fp],
                        );
                    }
                    for m_loc in 43..50usize {
                        fpf_sc[m_loc] = 0.0;
                        rsf_sc[m_loc] = 0.95;
                        fpf_i8[m_loc * d_fp..(m_loc + 1) * d_fp].fill(0);
                    }
                }
                if do_fp_tr {
                    let fpt_i8 = std::slice::from_raw_parts_mut((p_fpt_i8 as *mut i8).add(base50 * d_fp), 50 * d_fp);
                    let fpt_sc = std::slice::from_raw_parts_mut((p_fpt_sc as *mut f32).add(base50), 50);
                    let rst_sc = std::slice::from_raw_parts_mut((p_rst_sc as *mut f32).add(base50), 50);
                    for m_loc in 0..43usize {
                        let c_tr = sc.sig_tr_cnt[m_loc] as usize;
                        rst_sc[m_loc] = if c_tr > 0 {
                            (sc.sig_tr_sum[m_loc] / (c_tr as f64)).clamp(0.10, 1.0) as f32
                        } else {
                            0.95
                        };
                        fpt_sc[m_loc] = quantize_fp_vec(
                            &sc.fp_tr_acc[m_loc][..d_fp],
                            &mut fpt_i8[m_loc * d_fp..(m_loc + 1) * d_fp],
                        );
                    }
                    for m_loc in 43..50usize {
                        fpt_sc[m_loc] = 0.0;
                        rst_sc[m_loc] = 0.95;
                        fpt_i8[m_loc * d_fp..(m_loc + 1) * d_fp].fill(0);
                    }
                }
            });
        });
    });

    0
}

// ==============================================================================
// Unified lightweight thread-local accumulator for Block 1 single-face materialization
// Supports BOTH pre-decoded flat buffers (`groups.len() < 64` 400-core path)
// and 40-day ring buffers (`groups.len() >= 64` group-parallel path).
// ==============================================================================
struct V2MatAccum {
    c_a: Vec<u16>,
    c_b: Vec<u16>,
    c_c: Vec<u16>,
    s_a: Vec<f64>,
    s_b: Vec<f64>,
    s_c: Vec<f64>,
    s_d: Vec<f64>,
    f_a: Vec<f32>,
    f_b: Vec<f32>,
    f_c: Vec<f32>,
    out_row: Vec<f32>,
    k_u32: Vec<u32>,
    s_u16: Vec<u16>,
    tmp_k: Vec<u32>,
    tmp_i: Vec<u16>,
    ind_keys: Vec<u32>,
    ind_cnt: [usize; N_INDS],
    ind_off: [usize; N_INDS + 1],
    ind_pos: [usize; N_INDS],
}

impl V2MatAccum {
    fn new() -> Self {
        Self {
            c_a: Vec::new(),
            c_b: Vec::new(),
            c_c: Vec::new(),
            s_a: Vec::new(),
            s_b: Vec::new(),
            s_c: Vec::new(),
            s_d: Vec::new(),
            f_a: Vec::new(),
            f_b: Vec::new(),
            f_c: Vec::new(),
            out_row: Vec::new(),
            k_u32: Vec::new(),
            s_u16: Vec::new(),
            tmp_k: Vec::new(),
            tmp_i: Vec::new(),
            ind_keys: Vec::new(),
            ind_cnt: [0; N_INDS],
            ind_off: [0; N_INDS + 1],
            ind_pos: [0; N_INDS],
        }
    }

    fn ensure(&mut self, n: usize) {
        if self.out_row.len() < n {
            self.c_a.resize(n, 0);
            self.c_b.resize(n, 0);
            self.c_c.resize(n, 0);
            self.s_a.resize(n, 0.0);
            self.s_b.resize(n, 0.0);
            self.s_c.resize(n, 0.0);
            self.s_d.resize(n, 0.0);
            self.f_a.resize(n, 0.0);
            self.f_b.resize(n, 0.0);
            self.f_c.resize(n, 0.0);
            self.out_row.resize(n, f32::NAN);
            self.k_u32.resize(n, 0);
            self.s_u16.resize(n, 0);
            self.tmp_k.resize(n, 0);
            self.tmp_i.resize(n, 0);
            self.ind_keys.resize(n, 0);
        }
    }
}

thread_local! {
    static V2_MAT_ACCUM: RefCell<V2MatAccum> = RefCell::new(V2MatAccum::new());
}

const STATEFUL_TS_RAW_MASK: u32 = (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 18);
const STATEFUL_TS_FOLD_MASK: u32 = (1 << 24) | (1 << 25);
const STATEFUL_TS_MASK: u32 = STATEFUL_TS_RAW_MASK | STATEFUL_TS_FOLD_MASK;

#[inline]
fn is_stateful_new43_face(fid: usize) -> bool {
    if fid < 28 {
        (STATEFUL_TS_MASK & (1u32 << fid)) != 0
    } else {
        fid == 35 // IndSW1 j == 7: ind_ewma_hl12
    }
}

#[inline]
fn ts_face_window(fid: usize) -> usize {
    match fid {
        0 | 19 | 20 => 5,
        10 | 15 | 18 => 10,
        1 | 2 | 11 | 13 | 16 | 17 | 21 | 22 | 23 | 26 | 27 => 20,
        3 | 4 | 12 | 14 => 40,
        _ => 5,
    }
}

#[inline]
fn ind_face_window(j: usize) -> usize {
    match j {
        0 | 12 => 1,
        1 => 5,
        2 | 13 => 10,
        3 | 4 | 5 | 6 | 8 | 14 => 20,
        9 | 10 | 11 => 40,
        _ => 5,
    }
}

#[inline(always)]
fn fetch_day_row<'a>(buf: &'a [f32], day_map: Option<&[i32]>, day_t: usize, n_stocks: usize) -> &'a [f32] {
    let slot = match day_map {
        Some(m) => m[day_t] as usize,
        None => day_t % 40,
    };
    &buf[slot * n_stocks..(slot + 1) * n_stocks]
}

/// Bit-exact single stateless DynTs face evaluator (`fid in 0..28`, excluding stateful 5..9, 18, 24, 25).
fn compute_single_ts_face_core(
    fid: usize,
    t: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    raw_buf: &[f32],
    raw_map: Option<&[i32]>,
    fold_buf: &[f32],
    fold_map: Option<&[i32]>,
    acc: &mut V2MatAccum,
) {
    let tn = t_len * n_stocks;
    let out_row = &mut acc.out_row[..n_stocks];
    match fid {
        0 => {
            // diff_1_5: x0 - ma5
            let max_lag = (t + 1).min(5);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        acc.s_a[s] += v as f64;
                    }
                }
            }
            let x0_row = fetch_day_row(raw_buf, raw_map, t, n_stocks);
            for s in 0..n_stocks {
                let x0 = x0_row[s] as f64;
                let c5 = acc.c_a[s] as usize;
                out_row[s] = if x0.is_finite() && c5 >= 2 {
                    (x0 - acc.s_a[s] / (c5 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        1 => {
            // diff_1_20: x0 - ma20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        acc.s_a[s] += v as f64;
                    }
                }
            }
            let x0_row = fetch_day_row(raw_buf, raw_map, t, n_stocks);
            for s in 0..n_stocks {
                let x0 = x0_row[s] as f64;
                let c20 = acc.c_a[s] as usize;
                out_row[s] = if x0.is_finite() && c20 >= 10 {
                    (x0 - acc.s_a[s] / (c20 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        2 => {
            // diff_5_20: ma5 - ma20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.c_b[..n_stocks].fill(0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                if lag < 5 {
                    for s in 0..n_stocks {
                        let v = row_x[s];
                        if v.is_finite() {
                            let vf = v as f64;
                            acc.c_a[s] += 1;
                            acc.s_a[s] += vf;
                            acc.c_b[s] += 1;
                            acc.s_b[s] += vf;
                        }
                    }
                } else {
                    for s in 0..n_stocks {
                        let v = row_x[s];
                        if v.is_finite() {
                            acc.c_b[s] += 1;
                            acc.s_b[s] += v as f64;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c5 = acc.c_a[s] as usize;
                let c20 = acc.c_b[s] as usize;
                out_row[s] = if c5 >= 2 && c20 >= 10 {
                    (acc.s_a[s] / (c5 as f64) - acc.s_b[s] / (c20 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        3 => {
            // diff_5_40: ma5 - ma40
            let max_lag = (t + 1).min(40);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.c_b[..n_stocks].fill(0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                if lag < 5 {
                    for s in 0..n_stocks {
                        let v = row_x[s];
                        if v.is_finite() {
                            let vf = v as f64;
                            acc.c_a[s] += 1;
                            acc.s_a[s] += vf;
                            acc.c_b[s] += 1;
                            acc.s_b[s] += vf;
                        }
                    }
                } else {
                    for s in 0..n_stocks {
                        let v = row_x[s];
                        if v.is_finite() {
                            acc.c_b[s] += 1;
                            acc.s_b[s] += v as f64;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c5 = acc.c_a[s] as usize;
                let c40 = acc.c_b[s] as usize;
                out_row[s] = if c5 >= 2 && c40 >= 20 {
                    (acc.s_a[s] / (c5 as f64) - acc.s_b[s] / (c40 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        4 => {
            // tceq_diff_15_60
            let max_lag = (t + 1).min(40);
            let w15_row = &win_len_turn[t * n_stocks..(t + 1) * n_stocks];
            let w60_row = &win_len_turn[2 * tn + t * n_stocks..2 * tn + (t + 1) * n_stocks];
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.c_b[..n_stocks].fill(0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        let vf = v as f64;
                        if lag_u8 < w15_row[s] {
                            acc.c_a[s] += 1;
                            acc.s_a[s] += vf;
                        }
                        if lag_u8 < w60_row[s] {
                            acc.c_b[s] += 1;
                            acc.s_b[s] += vf;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let ct15 = acc.c_a[s] as usize;
                let ct60 = acc.c_b[s] as usize;
                let mp15 = ((w15_row[s] as usize) / 2).max(2);
                let mp60 = ((w60_row[s] as usize) / 2).max(2);
                out_row[s] = if ct15 >= mp15 && ct60 >= mp60 {
                    (acc.s_a[s] / (ct15 as f64) - acc.s_b[s] / (ct60 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        10 | 11 | 12 => {
            // ts_rank_10 / 20 / 40
            let (win, min_p) = match fid {
                10 => (10usize, 5usize),
                11 => (20usize, 10usize),
                _ => (40usize, 20usize),
            };
            let max_lag = (t + 1).min(win);
            acc.c_a[..n_stocks].fill(0);
            acc.f_a[..n_stocks].fill(0.0); // lt
            acc.f_b[..n_stocks].fill(0.0); // eq
            let x0_row = fetch_day_row(raw_buf, raw_map, t, n_stocks);
            acc.f_c[..n_stocks].copy_from_slice(x0_row);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        let x0 = acc.f_c[s];
                        if x0.is_finite() {
                            if v < x0 {
                                acc.f_a[s] += 1.0;
                            } else if v == x0 {
                                acc.f_b[s] += 1.0;
                            }
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c = acc.c_a[s] as usize;
                out_row[s] = if acc.f_c[s].is_finite() && c >= min_p {
                    ((acc.f_a[s] as f64 + 0.5 * acc.f_b[s] as f64) / (c as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        13 => {
            // ts_zscore_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        let vf = v as f64;
                        acc.c_a[s] += 1;
                        acc.s_a[s] += vf;
                        acc.s_b[s] += vf * vf;
                    }
                }
            }
            let x0_row = fetch_day_row(raw_buf, raw_map, t, n_stocks);
            for s in 0..n_stocks {
                let x0 = x0_row[s] as f64;
                let c20 = acc.c_a[s] as usize;
                if x0.is_finite() && c20 >= 10 {
                    let cf = c20 as f64;
                    let ma20 = acc.s_a[s] / cf;
                    let vv = (acc.s_b[s] - acc.s_a[s] * acc.s_a[s] / cf) / ((c20 - 1) as f64);
                    let std20 = if vv > 0.0 { vv.sqrt() } else { 0.0 };
                    out_row[s] = ((x0 - ma20) / (std20 + 0.05)) as f32;
                } else {
                    out_row[s] = f32::NAN;
                }
            }
        }
        14 => {
            // tceq_zscore_60
            let max_lag = (t + 1).min(40);
            let w60_row = &win_len_turn[2 * tn + t * n_stocks..2 * tn + (t + 1) * n_stocks];
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() && lag_u8 < w60_row[s] {
                        let vf = v as f64;
                        acc.c_a[s] += 1;
                        acc.s_a[s] += vf;
                        acc.s_b[s] += vf * vf;
                    }
                }
            }
            let x0_row = fetch_day_row(raw_buf, raw_map, t, n_stocks);
            for s in 0..n_stocks {
                let x0 = x0_row[s] as f64;
                let ct60 = acc.c_a[s] as usize;
                let mp60 = ((w60_row[s] as usize) / 2).max(2);
                if x0.is_finite() && ct60 >= mp60 && ct60 > 1 {
                    let cf = ct60 as f64;
                    let t60 = acc.s_a[s] / cf;
                    let vv = (acc.s_b[s] - acc.s_a[s] * acc.s_a[s] / cf) / ((ct60 - 1) as f64);
                    let std_t60 = if vv > 0.0 { vv.sqrt() } else { 0.0 };
                    out_row[s] = ((x0 - t60) / (std_t60 + 0.05)) as f32;
                } else {
                    out_row[s] = f32::NAN;
                }
            }
        }
        15 | 16 => {
            // ts_slope_10 / 20
            let (win, min_p) = if fid == 15 { (10usize, 5usize) } else { (20usize, 10usize) };
            let max_lag = (t + 1).min(win);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0); // sm
            acc.s_b[..n_stocks].fill(0.0); // slp_t
            acc.s_c[..n_stocks].fill(0.0); // slp_t2
            acc.s_d[..n_stocks].fill(0.0); // slp_ty
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                let tau = -(lag as f64);
                let tau2 = tau * tau;
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        let vf = v as f64;
                        acc.c_a[s] += 1;
                        acc.s_a[s] += vf;
                        acc.s_b[s] += tau;
                        acc.s_c[s] += tau2;
                        acc.s_d[s] += tau * vf;
                    }
                }
            }
            for s in 0..n_stocks {
                let c = acc.c_a[s] as usize;
                if c >= min_p {
                    let cf = c as f64;
                    let den = acc.s_c[s] - acc.s_b[s] * acc.s_b[s] / cf;
                    out_row[s] = if den > 1e-9 {
                        ((acc.s_d[s] - acc.s_b[s] * acc.s_a[s] / cf) / den) as f32
                    } else {
                        f32::NAN
                    };
                } else {
                    out_row[s] = f32::NAN;
                }
            }
        }
        17 => {
            // accel_5_10_20: ma5 - 2*ma10 + ma20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.c_b[..n_stocks].fill(0);
            acc.s_b[..n_stocks].fill(0.0);
            acc.c_c[..n_stocks].fill(0);
            acc.s_c[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        let vf = v as f64;
                        acc.c_c[s] += 1;
                        acc.s_c[s] += vf;
                        if lag < 10 {
                            acc.c_b[s] += 1;
                            acc.s_b[s] += vf;
                            if lag < 5 {
                                acc.c_a[s] += 1;
                                acc.s_a[s] += vf;
                            }
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c5 = acc.c_a[s] as usize;
                let c10 = acc.c_b[s] as usize;
                let c20 = acc.c_c[s] as usize;
                out_row[s] = if c5 >= 2 && c10 >= 5 && c20 >= 10 {
                    (acc.s_a[s] / (c5 as f64) - 2.0 * (acc.s_b[s] / (c10 as f64)) + acc.s_c[s] / (c20 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        19 | 20 | 21 | 22 => {
            // upper_relu_5 / lower_relu_5 / upper_relu_20 / lower_relu_20
            let is_20 = fid >= 21;
            let is_upper = fid == 19 || fid == 21;
            let (win, min_p) = if is_20 { (20usize, 10usize) } else { (5usize, 2usize) };
            let max_lag = (t + 1).min(win);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                if is_upper {
                    for s in 0..n_stocks {
                        let v = row_x[s];
                        if v.is_finite() {
                            acc.c_a[s] += 1;
                            let d = (v as f64) - 0.70;
                            if d > 0.0 {
                                acc.s_a[s] += d;
                            }
                        }
                    }
                } else {
                    for s in 0..n_stocks {
                        let v = row_x[s];
                        if v.is_finite() {
                            acc.c_a[s] += 1;
                            let d = 0.30 - (v as f64);
                            if d > 0.0 {
                                acc.s_a[s] += d;
                            }
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c = acc.c_a[s] as usize;
                out_row[s] = if c >= min_p { (acc.s_a[s] / (c as f64)) as f32 } else { f32::NAN };
            }
        }
        23 => {
            // skew_pos_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.f_a[..n_stocks].fill(f32::NEG_INFINITY);
            acc.f_b[..n_stocks].fill(f32::INFINITY);
            for lag in 0..max_lag {
                let row_x = fetch_day_row(raw_buf, raw_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_x[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        acc.s_a[s] += v as f64;
                        if v > acc.f_a[s] {
                            acc.f_a[s] = v;
                        }
                        if v < acc.f_b[s] {
                            acc.f_b[s] = v;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c = acc.c_a[s] as usize;
                out_row[s] = if c >= 10 {
                    (0.5 * (acc.f_a[s] as f64 + acc.f_b[s] as f64) - acc.s_a[s] / (c as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        26 => {
            // fold_diff_5_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.c_b[..n_stocks].fill(0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_xf = fetch_day_row(fold_buf, fold_map, t - lag, n_stocks);
                if lag < 5 {
                    for s in 0..n_stocks {
                        let v = row_xf[s];
                        if v.is_finite() {
                            let vf = v as f64;
                            acc.c_a[s] += 1;
                            acc.s_a[s] += vf;
                            acc.c_b[s] += 1;
                            acc.s_b[s] += vf;
                        }
                    }
                } else {
                    for s in 0..n_stocks {
                        let v = row_xf[s];
                        if v.is_finite() {
                            acc.c_b[s] += 1;
                            acc.s_b[s] += v as f64;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let fc5 = acc.c_a[s] as usize;
                let fc20 = acc.c_b[s] as usize;
                out_row[s] = if fc5 >= 2 && fc20 >= 10 {
                    (acc.s_a[s] / (fc5 as f64) - acc.s_b[s] / (fc20 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        27 => {
            // fold_ts_zscore_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_xf = fetch_day_row(fold_buf, fold_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_xf[s];
                    if v.is_finite() {
                        let vf = v as f64;
                        acc.c_a[s] += 1;
                        acc.s_a[s] += vf;
                        acc.s_b[s] += vf * vf;
                    }
                }
            }
            let xf0_row = fetch_day_row(fold_buf, fold_map, t, n_stocks);
            for s in 0..n_stocks {
                let xf0 = xf0_row[s] as f64;
                let fc20 = acc.c_a[s] as usize;
                if xf0.is_finite() && fc20 >= 10 {
                    let cf = fc20 as f64;
                    let fma20 = acc.s_a[s] / cf;
                    let fvv = (acc.s_b[s] - acc.s_a[s] * acc.s_a[s] / cf) / ((fc20 - 1) as f64);
                    let fstd20 = if fvv > 0.0 { fvv.sqrt() } else { 0.0 };
                    out_row[s] = ((xf0 - fma20) / (fstd20 + 0.05)) as f32;
                } else {
                    out_row[s] = f32::NAN;
                }
            }
        }
        _ => {
            out_row[..n_stocks].fill(f32::NAN);
        }
    }
}

/// Bit-exact single stateless IndSW1 face evaluator (`j in 0..15`, excluding stateful `j == 7`).
/// Never scans the fold track when `j < 12`, and never computes all 15 faces when a single face is requested!
fn compute_single_ind_face_at_t(
    j: usize,
    t: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    pct_buf: &[f32],
    pct_map: Option<&[i32]>,
    fold_buf: &[f32],
    fold_map: Option<&[i32]>,
    acc: &mut V2MatAccum,
) {
    let tn = t_len * n_stocks;
    let out_row = &mut acc.out_row[..n_stocks];
    match j {
        0 => {
            // ind_smooth_1
            let cur_p = fetch_day_row(pct_buf, pct_map, t, n_stocks);
            out_row.copy_from_slice(cur_p);
        }
        1 | 2 | 3 => {
            // ind_ma_5 / 10 / 20
            let (win, min_p) = match j {
                1 => (5usize, 2usize),
                2 => (10usize, 5usize),
                _ => (20usize, 10usize),
            };
            let max_lag = (t + 1).min(win);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_p = fetch_day_row(pct_buf, pct_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_p[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        acc.s_a[s] += v as f64;
                    }
                }
            }
            for s in 0..n_stocks {
                let c = acc.c_a[s] as usize;
                out_row[s] = if c >= min_p { (acc.s_a[s] / (c as f64)) as f32 } else { f32::NAN };
            }
        }
        4 => {
            // ind_max_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.f_a[..n_stocks].fill(f32::NEG_INFINITY);
            for lag in 0..max_lag {
                let row_p = fetch_day_row(pct_buf, pct_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_p[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        if v > acc.f_a[s] {
                            acc.f_a[s] = v;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                out_row[s] = if (acc.c_a[s] as usize) >= 10 { acc.f_a[s] } else { f32::NAN };
            }
        }
        5 => {
            // ind_min_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.f_a[..n_stocks].fill(f32::INFINITY);
            for lag in 0..max_lag {
                let row_p = fetch_day_row(pct_buf, pct_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_p[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        if v < acc.f_a[s] {
                            acc.f_a[s] = v;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                out_row[s] = if (acc.c_a[s] as usize) >= 10 { acc.f_a[s] } else { f32::NAN };
            }
        }
        6 => {
            // ind_std_20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_p = fetch_day_row(pct_buf, pct_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_p[s];
                    if v.is_finite() {
                        let vf = v as f64;
                        acc.c_a[s] += 1;
                        acc.s_a[s] += vf;
                        acc.s_b[s] += vf * vf;
                    }
                }
            }
            for s in 0..n_stocks {
                let c20 = acc.c_a[s] as usize;
                out_row[s] = if c20 >= 10 {
                    let cf = c20 as f64;
                    let vv = (acc.s_b[s] - acc.s_a[s] * acc.s_a[s] / cf) / ((c20 - 1) as f64);
                    (if vv > 0.0 { vv.sqrt() } else { 0.0 }) as f32
                } else {
                    f32::NAN
                };
            }
        }
        8 => {
            // ind_diff_5_20: ma5 - ma20
            let max_lag = (t + 1).min(20);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            acc.c_b[..n_stocks].fill(0);
            acc.s_b[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_p = fetch_day_row(pct_buf, pct_map, t - lag, n_stocks);
                if lag < 5 {
                    for s in 0..n_stocks {
                        let v = row_p[s];
                        if v.is_finite() {
                            let vf = v as f64;
                            acc.c_a[s] += 1;
                            acc.s_a[s] += vf;
                            acc.c_b[s] += 1;
                            acc.s_b[s] += vf;
                        }
                    }
                } else {
                    for s in 0..n_stocks {
                        let v = row_p[s];
                        if v.is_finite() {
                            acc.c_b[s] += 1;
                            acc.s_b[s] += v as f64;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let c5 = acc.c_a[s] as usize;
                let c20 = acc.c_b[s] as usize;
                out_row[s] = if c5 >= 2 && c20 >= 10 {
                    (acc.s_a[s] / (c5 as f64) - acc.s_b[s] / (c20 as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        9 | 10 | 11 => {
            // ind_turn_15 / 30 / 60
            let h = j - 9;
            let max_lag = (t + 1).min(40);
            let w_row = &win_len_turn[h * tn + t * n_stocks..h * tn + (t + 1) * n_stocks];
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_p = fetch_day_row(pct_buf, pct_map, t - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    if lag_u8 < w_row[s] {
                        let v = row_p[s];
                        if v.is_finite() {
                            acc.c_a[s] += 1;
                            acc.s_a[s] += v as f64;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let ct = acc.c_a[s] as usize;
                out_row[s] = if ct >= ((w_row[s] as usize) / 2).max(2) {
                    (acc.s_a[s] / (ct as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        12 => {
            // ind_fold_smooth_1
            let cur_f = fetch_day_row(fold_buf, fold_map, t, n_stocks);
            out_row.copy_from_slice(cur_f);
        }
        13 | 14 => {
            // ind_fold_ma_10 / 20
            let (win, min_p) = if j == 13 { (10usize, 5usize) } else { (20usize, 10usize) };
            let max_lag = (t + 1).min(win);
            acc.c_a[..n_stocks].fill(0);
            acc.s_a[..n_stocks].fill(0.0);
            for lag in 0..max_lag {
                let row_f = fetch_day_row(fold_buf, fold_map, t - lag, n_stocks);
                for s in 0..n_stocks {
                    let v = row_f[s];
                    if v.is_finite() {
                        acc.c_a[s] += 1;
                        acc.s_a[s] += v as f64;
                    }
                }
            }
            for s in 0..n_stocks {
                let fc = acc.c_a[s] as usize;
                out_row[s] = if fc >= min_p { (acc.s_a[s] / (fc as f64)) as f32 } else { f32::NAN };
            }
        }
        _ => {
            out_row[..n_stocks].fill(f32::NAN);
        }
    }
}

fn build_needed_days_union(
    sub_rows: &[i32],
    t_full: usize,
    max_w: usize,
    full_prefix_end: Option<usize>,
) -> (Vec<i32>, Vec<usize>) {
    let mut day_map = vec![-1i32; t_full];
    let mut days = Vec::new();
    if let Some(max_t) = full_prefix_end {
        days.reserve(max_t + 1);
        for t in 0..=max_t {
            day_map[t] = t as i32;
            days.push(t);
        }
        return (day_map, days);
    }
    if max_w == 0 {
        return (day_map, days);
    }
    let mut need = vec![0u8; t_full];
    for &tr in sub_rows {
        let t = tr as usize;
        let t0 = (t + 1).saturating_sub(max_w);
        for d in t0..=t {
            need[d] = 1;
        }
    }
    for t in 0..t_full {
        if need[t] != 0 {
            day_map[t] = days.len() as i32;
            days.push(t);
        }
    }
    (day_map, days)
}

unsafe fn materialize_new43_faces_core(
    raw_slab_ptr: *const u16,
    fold_slab_ptr: *const u16,
    ind_mat_ptr: *const i8,
    raw_cap: usize,
    t_full: usize,
    n_stocks: usize,
    win_len_turn_ptr: *const u8,
    sub_rows_ptr: *const i32,
    n_sub: usize,
    specs_ptr: *const i32,
    dst_slots_opt: Option<(*const i32, usize)>,
    l_cnt: usize,
    do_asym: bool,
    out_slab_ptr: *mut f32,
) -> i32 {
    if l_cnt == 0 || n_sub == 0 {
        return 0;
    }
    if raw_slab_ptr.is_null()
        || fold_slab_ptr.is_null()
        || win_len_turn_ptr.is_null()
        || sub_rows_ptr.is_null()
        || specs_ptr.is_null()
        || out_slab_ptr.is_null()
        || raw_cap == 0
        || t_full == 0
        || n_stocks == 0
    {
        return -1;
    }

    let sub_rows = std::slice::from_raw_parts(sub_rows_ptr, n_sub);
    let specs = std::slice::from_raw_parts(specs_ptr, l_cnt * 3);

    // Validate sub_rows and build CSR linked-list t -> su (supports arbitrary order & duplicates)
    let mut sub_head = vec![-1i32; t_full];
    let mut sub_next = vec![-1i32; n_sub];
    let mut max_sub_t = 0usize;
    for (si, &tr) in sub_rows.iter().enumerate() {
        if tr < 0 || (tr as usize) >= t_full {
            return -2;
        }
        let tru = tr as usize;
        sub_next[si] = sub_head[tru];
        sub_head[tru] = si as i32;
        if tru > max_sub_t {
            max_sub_t = tru;
        }
    }

    // Validate specs & dst_slots, and group deterministically by local raw slot
    let mut order: Vec<(usize, usize, usize, f32)> = Vec::with_capacity(l_cnt);
    let mut any_ind = false;
    if let Some((dst_slots_ptr, slab_cap)) = dst_slots_opt {
        if dst_slots_ptr.is_null() || slab_cap == 0 {
            return -1;
        }
        let dst_slots = std::slice::from_raw_parts(dst_slots_ptr, l_cnt);
        let mut uniq_chk = Vec::with_capacity(l_cnt);
        for idx in 0..l_cnt {
            let sl_i = specs[idx * 3];
            let fid_i = specs[idx * 3 + 1];
            let sgn = specs[idx * 3 + 2] as f32;
            let ds_i = dst_slots[idx];
            if sl_i < 0
                || (sl_i as usize) >= raw_cap
                || fid_i < 0
                || (fid_i as usize) >= 43
                || ds_i < 0
                || (ds_i as usize) >= slab_cap
            {
                return -2;
            }
            if fid_i >= 28 {
                any_ind = true;
            }
            uniq_chk.push(ds_i);
            order.push((sl_i as usize, ds_i as usize, fid_i as usize, sgn));
        }
        uniq_chk.sort_unstable();
        for w in uniq_chk.windows(2) {
            if w[0] == w[1] {
                return -2;
            }
        }
    } else {
        for idx in 0..l_cnt {
            let sl_i = specs[idx * 3];
            let fid_i = specs[idx * 3 + 1];
            let sgn = specs[idx * 3 + 2] as f32;
            if sl_i < 0 || (sl_i as usize) >= raw_cap || fid_i < 0 || (fid_i as usize) >= 43 {
                return -2;
            }
            if fid_i >= 28 {
                any_ind = true;
            }
            order.push((sl_i as usize, idx, fid_i as usize, sgn));
        }
    }

    if any_ind && ind_mat_ptr.is_null() {
        return -1;
    }

    let tn = t_full * n_stocks;
    let raw_slab = std::slice::from_raw_parts(raw_slab_ptr, raw_cap * tn);
    let fold_slab = std::slice::from_raw_parts(fold_slab_ptr, raw_cap * tn);
    let ind_mat = if any_ind {
        std::slice::from_raw_parts(ind_mat_ptr, tn)
    } else {
        &[][..]
    };
    let win_len_turn = std::slice::from_raw_parts(win_len_turn_ptr, 3 * tn);

    order.sort_by_key(|x| (x.0, x.2, x.1));

    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    let mut p = 0usize;
    while p < l_cnt {
        let sl0 = order[p].0;
        let mut q = p + 1;
        while q < l_cnt && order[q].0 == sl0 {
            q += 1;
        }
        groups.push((sl0, p, q));
        p = q;
    }

    let p_out = out_slab_ptr as usize;
    let a2 = 1.0 - 0.5f64.powf(1.0 / 2.0);
    let a3 = 1.0 - 0.5f64.powf(1.0 / 3.0);
    let a5 = 1.0 - 0.5f64.powf(1.0 / 5.0);
    let a12 = 1.0 - 0.5f64.powf(1.0 / 12.0);
    let a15 = 1.0 - 0.5f64.powf(1.0 / 15.0);
    let a25 = 1.0 - 0.5f64.powf(1.0 / 25.0);

    // ==========================================================================
    // High-parallel 2-stage 400-core path when groups.len() < 64 (Stage 2 misses)
    // ==========================================================================
    if groups.len() < 64 {
        struct GroupPlan {
            sl: usize,
            g0: usize,
            g1: usize,
            ts_mask: u32,
            ind_mask: u32,
            raw_map: Vec<i32>,
            raw_days: Vec<usize>,
            fold_map: Vec<i32>,
            fold_days: Vec<usize>,
            ind_pct_map: Vec<i32>,
            ind_pct_days: Vec<usize>,
            ind_fold_map: Vec<i32>,
            ind_fold_days: Vec<usize>,
            total_rows: usize,
        }

        let mut plans: Vec<GroupPlan> = Vec::with_capacity(groups.len());
        for &(sl, g0, g1) in &groups {
            let mut ts_mask = 0u32;
            let mut ind_mask = 0u32;
            for &(_, _, fid, _) in &order[g0..g1] {
                if fid < 28 {
                    ts_mask |= 1u32 << fid;
                } else {
                    ind_mask |= 1u32 << (fid - 28);
                }
            }

            let ts_raw_mask = ts_mask & 0x00FF_FFFF;
            let ts_fold_mask = ts_mask & 0x0F00_0000;
            let ind_pct_mask = ind_mask & 0x0FFF;
            let ind_fold_mask = ind_mask & 0x7000;

            let (raw_map, raw_days) = if ts_raw_mask != 0 {
                if (ts_raw_mask & STATEFUL_TS_RAW_MASK) != 0 {
                    build_needed_days_union(sub_rows, t_full, 0, Some(max_sub_t))
                } else {
                    let mut mw = 0usize;
                    for b in 0..24usize {
                        if (ts_raw_mask & (1u32 << b)) != 0 {
                            mw = mw.max(ts_face_window(b));
                        }
                    }
                    build_needed_days_union(sub_rows, t_full, mw, None)
                }
            } else {
                (Vec::new(), Vec::new())
            };

            let (fold_map, fold_days) = if ts_fold_mask != 0 {
                if (ts_fold_mask & STATEFUL_TS_FOLD_MASK) != 0 {
                    build_needed_days_union(sub_rows, t_full, 0, Some(max_sub_t))
                } else {
                    build_needed_days_union(sub_rows, t_full, 20, None)
                }
            } else {
                (Vec::new(), Vec::new())
            };

            let (ind_pct_map, ind_pct_days) = if ind_pct_mask != 0 {
                if (ind_pct_mask & (1u32 << 7)) != 0 {
                    build_needed_days_union(sub_rows, t_full, 0, Some(max_sub_t))
                } else {
                    let mut mw = 0usize;
                    for b in 0..12usize {
                        if (ind_pct_mask & (1u32 << b)) != 0 {
                            mw = mw.max(ind_face_window(b));
                        }
                    }
                    build_needed_days_union(sub_rows, t_full, mw, None)
                }
            } else {
                (Vec::new(), Vec::new())
            };

            let (ind_fold_map, ind_fold_days) = if ind_fold_mask != 0 {
                let mut mw = 0usize;
                for b in 12..15usize {
                    if (ind_fold_mask & (1u32 << b)) != 0 {
                        mw = mw.max(ind_face_window(b));
                    }
                }
                build_needed_days_union(sub_rows, t_full, mw, None)
            } else {
                (Vec::new(), Vec::new())
            };

            let total_rows = raw_days.len() + fold_days.len() + ind_pct_days.len() + ind_fold_days.len();
            plans.push(GroupPlan {
                sl,
                g0,
                g1,
                ts_mask,
                ind_mask,
                raw_map,
                raw_days,
                fold_map,
                fold_days,
                ind_pct_map,
                ind_pct_days,
                ind_fold_map,
                ind_fold_days,
                total_rows,
            });
        }

        // Cap temporary pre-decoded buffer per wave (~512 MiB, always >= 1 group)
        let row_bytes = (n_stocks * 4).max(1);
        let max_wave_rows = (512 * 1024 * 1024 / row_bytes).max(t_full * 4);

        #[derive(Clone, Copy)]
        enum DecodeJob {
            TsRaw { sl: usize, t: usize, dst_row: usize },
            TsFold { sl: usize, t: usize, dst_row: usize },
            IndBoth { sl: usize, t: usize, dst_pct: usize, dst_fold: usize },
            IndPctOnly { sl: usize, t: usize, dst_pct: usize },
            IndFoldOnly { sl: usize, t: usize, dst_fold: usize },
        }

        #[derive(Clone, Copy)]
        enum StatefulTrackKind {
            TsRaw,
            TsFold,
            IndPct,
        }

        struct StatefulTrack {
            kind: StatefulTrackKind,
            buf_base_row: usize,
            mask: u32,
            items_off: usize,
            items_len: usize,
        }

        pool().install(|| {
            let mut wg0 = 0usize;
            while wg0 < plans.len() {
                let mut wg1 = wg0 + 1;
                let mut wave_rows = plans[wg0].total_rows;
                while wg1 < plans.len() && wave_rows + plans[wg1].total_rows <= max_wave_rows {
                    wave_rows += plans[wg1].total_rows;
                    wg1 += 1;
                }

                // Allocate one contiguous wave buffer for all pre-decoded tracks in this wave
                let mut wave_buf = vec![0.0f32; wave_rows * n_stocks];
                let p_wave_buf = wave_buf.as_mut_ptr() as usize;

                // Record per-group offsets into wave_buf & build Stage 1 decode jobs
                struct WaveGroupLoc {
                    raw_base: usize,
                    fold_base: usize,
                    ind_pct_base: usize,
                    ind_fold_base: usize,
                }
                let mut locs = Vec::with_capacity(wg1 - wg0);
                let mut decode_jobs: Vec<DecodeJob> = Vec::with_capacity(wave_rows);
                let mut cur_row = 0usize;

                for pl in &plans[wg0..wg1] {
                    let raw_base = cur_row;
                    for (idx, &t) in pl.raw_days.iter().enumerate() {
                        decode_jobs.push(DecodeJob::TsRaw {
                            sl: pl.sl,
                            t,
                            dst_row: raw_base + idx,
                        });
                    }
                    cur_row += pl.raw_days.len();

                    let fold_base = cur_row;
                    for (idx, &t) in pl.fold_days.iter().enumerate() {
                        decode_jobs.push(DecodeJob::TsFold {
                            sl: pl.sl,
                            t,
                            dst_row: fold_base + idx,
                        });
                    }
                    cur_row += pl.fold_days.len();

                    let ind_pct_base = cur_row;
                    cur_row += pl.ind_pct_days.len();
                    let ind_fold_base = cur_row;
                    cur_row += pl.ind_fold_days.len();

                    // Coalesce IndPct and IndFold on shared days so 31-industry sort runs ONCE per day
                    if !pl.ind_pct_days.is_empty() && !pl.ind_fold_days.is_empty() {
                        for (idx_p, &t) in pl.ind_pct_days.iter().enumerate() {
                            let fm = pl.ind_fold_map[t];
                            if fm >= 0 {
                                decode_jobs.push(DecodeJob::IndBoth {
                                    sl: pl.sl,
                                    t,
                                    dst_pct: ind_pct_base + idx_p,
                                    dst_fold: ind_fold_base + (fm as usize),
                                });
                            } else {
                                decode_jobs.push(DecodeJob::IndPctOnly {
                                    sl: pl.sl,
                                    t,
                                    dst_pct: ind_pct_base + idx_p,
                                });
                            }
                        }
                        for (idx_f, &t) in pl.ind_fold_days.iter().enumerate() {
                            if pl.ind_pct_map[t] < 0 {
                                decode_jobs.push(DecodeJob::IndFoldOnly {
                                    sl: pl.sl,
                                    t,
                                    dst_fold: ind_fold_base + idx_f,
                                });
                            }
                        }
                    } else if !pl.ind_pct_days.is_empty() {
                        for (idx_p, &t) in pl.ind_pct_days.iter().enumerate() {
                            decode_jobs.push(DecodeJob::IndPctOnly {
                                sl: pl.sl,
                                t,
                                dst_pct: ind_pct_base + idx_p,
                            });
                        }
                    } else if !pl.ind_fold_days.is_empty() {
                        for (idx_f, &t) in pl.ind_fold_days.iter().enumerate() {
                            decode_jobs.push(DecodeJob::IndFoldOnly {
                                sl: pl.sl,
                                t,
                                dst_fold: ind_fold_base + idx_f,
                            });
                        }
                    }

                    locs.push(WaveGroupLoc {
                        raw_base,
                        fold_base,
                        ind_pct_base,
                        ind_fold_base,
                    });
                }

                // Stage 1: 400-core parallel pre-decode of all needed days in this wave
                decode_jobs.par_iter().for_each(|&job| match job {
                    DecodeJob::TsRaw { sl, t, dst_row } => {
                        let u_day = &raw_slab[sl * tn + t * n_stocks..sl * tn + (t + 1) * n_stocks];
                        let dst = std::slice::from_raw_parts_mut(
                            (p_wave_buf as *mut f32).add(dst_row * n_stocks),
                            n_stocks,
                        );
                        load_u16_row_into_pct(u_day, n_stocks, dst);
                    }
                    DecodeJob::TsFold { sl, t, dst_row } => {
                        let u_day = &fold_slab[sl * tn + t * n_stocks..sl * tn + (t + 1) * n_stocks];
                        let dst = std::slice::from_raw_parts_mut(
                            (p_wave_buf as *mut f32).add(dst_row * n_stocks),
                            n_stocks,
                        );
                        load_u16_row_into_pct(u_day, n_stocks, dst);
                    }
                    DecodeJob::IndBoth { sl, t, dst_pct, dst_fold } => {
                        let u_day = &raw_slab[sl * tn + t * n_stocks..sl * tn + (t + 1) * n_stocks];
                        let ind_day = &ind_mat[t * n_stocks..(t + 1) * n_stocks];
                        let p_dst = std::slice::from_raw_parts_mut(
                            (p_wave_buf as *mut f32).add(dst_pct * n_stocks),
                            n_stocks,
                        );
                        let f_dst = std::slice::from_raw_parts_mut(
                            (p_wave_buf as *mut f32).add(dst_fold * n_stocks),
                            n_stocks,
                        );
                        V2_MAT_ACCUM.with(|cell| {
                            let mut acc = cell.borrow_mut();
                            acc.ensure(n_stocks);
                            let a = &mut *acc;
                            compute_ind_pct_fold_into(
                                u_day,
                                ind_day,
                                n_stocks,
                                Some(p_dst),
                                Some(f_dst),
                                &mut a.ind_keys,
                                &mut a.ind_cnt,
                                &mut a.ind_off,
                                &mut a.ind_pos,
                            );
                        });
                    }
                    DecodeJob::IndPctOnly { sl, t, dst_pct } => {
                        let u_day = &raw_slab[sl * tn + t * n_stocks..sl * tn + (t + 1) * n_stocks];
                        let ind_day = &ind_mat[t * n_stocks..(t + 1) * n_stocks];
                        let p_dst = std::slice::from_raw_parts_mut(
                            (p_wave_buf as *mut f32).add(dst_pct * n_stocks),
                            n_stocks,
                        );
                        V2_MAT_ACCUM.with(|cell| {
                            let mut acc = cell.borrow_mut();
                            acc.ensure(n_stocks);
                            let a = &mut *acc;
                            compute_ind_pct_fold_into(
                                u_day,
                                ind_day,
                                n_stocks,
                                Some(p_dst),
                                None,
                                &mut a.ind_keys,
                                &mut a.ind_cnt,
                                &mut a.ind_off,
                                &mut a.ind_pos,
                            );
                        });
                    }
                    DecodeJob::IndFoldOnly { sl, t, dst_fold } => {
                        let u_day = &raw_slab[sl * tn + t * n_stocks..sl * tn + (t + 1) * n_stocks];
                        let ind_day = &ind_mat[t * n_stocks..(t + 1) * n_stocks];
                        let f_dst = std::slice::from_raw_parts_mut(
                            (p_wave_buf as *mut f32).add(dst_fold * n_stocks),
                            n_stocks,
                        );
                        V2_MAT_ACCUM.with(|cell| {
                            let mut acc = cell.borrow_mut();
                            acc.ensure(n_stocks);
                            let a = &mut *acc;
                            compute_ind_pct_fold_into(
                                u_day,
                                ind_day,
                                n_stocks,
                                None,
                                Some(f_dst),
                                &mut a.ind_keys,
                                &mut a.ind_cnt,
                                &mut a.ind_off,
                                &mut a.ind_pos,
                            );
                        });
                    }
                });

                // Stage 2A: Stock-chunk parallel exact f64 recursion for stateful faces
                let mut stateful_tracks: Vec<StatefulTrack> = Vec::new();
                let mut stateful_items: Vec<(usize, usize)> = Vec::new(); // (dst_slot, fid)
                for (li_g, pl) in plans[wg0..wg1].iter().enumerate() {
                    let loc = &locs[li_g];
                    let raw_st_mask = pl.ts_mask & STATEFUL_TS_RAW_MASK;
                    if raw_st_mask != 0 {
                        let off = stateful_items.len();
                        for &(_, ds, fid, _) in &order[pl.g0..pl.g1] {
                            if fid < 28 && (STATEFUL_TS_RAW_MASK & (1u32 << fid)) != 0 {
                                stateful_items.push((ds, fid));
                            }
                        }
                        stateful_tracks.push(StatefulTrack {
                            kind: StatefulTrackKind::TsRaw,
                            buf_base_row: loc.raw_base,
                            mask: raw_st_mask,
                            items_off: off,
                            items_len: stateful_items.len() - off,
                        });
                    }
                    let fold_st_mask = pl.ts_mask & STATEFUL_TS_FOLD_MASK;
                    if fold_st_mask != 0 {
                        let off = stateful_items.len();
                        for &(_, ds, fid, _) in &order[pl.g0..pl.g1] {
                            if fid == 24 || fid == 25 {
                                stateful_items.push((ds, fid));
                            }
                        }
                        stateful_tracks.push(StatefulTrack {
                            kind: StatefulTrackKind::TsFold,
                            buf_base_row: loc.fold_base,
                            mask: fold_st_mask,
                            items_off: off,
                            items_len: stateful_items.len() - off,
                        });
                    }
                    if (pl.ind_mask & (1u32 << 7)) != 0 {
                        let off = stateful_items.len();
                        for &(_, ds, fid, _) in &order[pl.g0..pl.g1] {
                            if fid == 35 {
                                stateful_items.push((ds, fid));
                            }
                        }
                        stateful_tracks.push(StatefulTrack {
                            kind: StatefulTrackKind::IndPct,
                            buf_base_row: loc.ind_pct_base,
                            mask: 1u32 << 7,
                            items_off: off,
                            items_len: stateful_items.len() - off,
                        });
                    }
                }

                if !stateful_tracks.is_empty() {
                    let chunk_s = if stateful_tracks.len() <= 4 { 16usize } else { 64usize };
                    let n_chunks = (n_stocks + chunk_s - 1) / chunk_s;
                    let total_st_tasks = stateful_tracks.len() * n_chunks;
                    (0..total_st_tasks).into_par_iter().for_each(|tid| {
                        let tr = &stateful_tracks[tid / n_chunks];
                        let ci = tid % n_chunks;
                        let s0 = ci * chunk_s;
                        let s1 = (s0 + chunk_s).min(n_stocks);
                        let len = s1 - s0;
                        let tr_items = &stateful_items[tr.items_off..tr.items_off + tr.items_len];

                        match tr.kind {
                            StatefulTrackKind::TsRaw => {
                                let need_hl2 = (tr.mask & (1 << 5)) != 0;
                                let need_hl5 = (tr.mask & (1 << 6)) != 0;
                                let need_hl12 = (tr.mask & (1 << 7)) != 0;
                                let need_hl25 = (tr.mask & (1 << 8)) != 0;
                                let need_hl3_15 = (tr.mask & (1 << 9)) != 0;
                                let need_any_ew = (tr.mask & ((1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9))) != 0;
                                let need_achg = (tr.mask & (1 << 18)) != 0;

                                let mut ew_hl2 = [0.0f32; 64];
                                let mut ew_hl3 = [0.0f32; 64];
                                let mut ew_hl5 = [0.0f32; 64];
                                let mut ew_hl12 = [0.0f32; 64];
                                let mut ew_hl15 = [0.0f32; 64];
                                let mut ew_hl25 = [0.0f32; 64];
                                let mut ew_seen = [0i32; 64];
                                let mut last_valid_t = [-100i32; 64];
                                let mut prev_x = [f32::NAN; 64];
                                let mut ring_achg = [[f32::NAN; 64]; 10];

                                for t in 0..=max_sub_t {
                                    let row_off = (tr.buf_base_row + t) * n_stocks + s0;
                                    let row_x = &wave_buf[row_off..row_off + len];
                                    let t_i32 = t as i32;
                                    if need_achg {
                                        let aslot = t % 10;
                                        for k in 0..len {
                                            let xv = row_x[k] as f64;
                                            if xv.is_finite() {
                                                let pv = prev_x[k] as f64;
                                                ring_achg[aslot][k] = if pv.is_finite() {
                                                    (xv - pv).abs() as f32
                                                } else {
                                                    f32::NAN
                                                };
                                                prev_x[k] = xv as f32;
                                            } else {
                                                ring_achg[aslot][k] = f32::NAN;
                                            }
                                        }
                                    }
                                    if need_any_ew {
                                        for k in 0..len {
                                            let xv = row_x[k] as f64;
                                            if xv.is_finite() {
                                                last_valid_t[k] = t_i32;
                                                if ew_seen[k] == 0 {
                                                    let x32 = xv as f32;
                                                    if need_hl2 { ew_hl2[k] = x32; }
                                                    if need_hl5 { ew_hl5[k] = x32; }
                                                    if need_hl12 { ew_hl12[k] = x32; }
                                                    if need_hl25 { ew_hl25[k] = x32; }
                                                    if need_hl3_15 {
                                                        ew_hl3[k] = x32;
                                                        ew_hl15[k] = x32;
                                                    }
                                                } else {
                                                    if need_hl2 {
                                                        ew_hl2[k] = (a2 * xv + (1.0 - a2) * (ew_hl2[k] as f64)) as f32;
                                                    }
                                                    if need_hl5 {
                                                        ew_hl5[k] = (a5 * xv + (1.0 - a5) * (ew_hl5[k] as f64)) as f32;
                                                    }
                                                    if need_hl12 {
                                                        ew_hl12[k] = (a12 * xv + (1.0 - a12) * (ew_hl12[k] as f64)) as f32;
                                                    }
                                                    if need_hl25 {
                                                        ew_hl25[k] = (a25 * xv + (1.0 - a25) * (ew_hl25[k] as f64)) as f32;
                                                    }
                                                    if need_hl3_15 {
                                                        ew_hl3[k] = (a3 * xv + (1.0 - a3) * (ew_hl3[k] as f64)) as f32;
                                                        ew_hl15[k] = (a15 * xv + (1.0 - a15) * (ew_hl15[k] as f64)) as f32;
                                                    }
                                                }
                                                ew_seen[k] += 1;
                                            }
                                        }
                                    }

                                    let mut cur_si = sub_head[t];
                                    if cur_si >= 0 {
                                        let mut achg_out = [f32::NAN; 64];
                                        if need_achg {
                                            let lim_a = (t + 1).min(10);
                                            let mut ca = [0u16; 64];
                                            let mut sa = [0.0f64; 64];
                                            for lag in 0..lim_a {
                                                let slot = (t + 10 - lag) % 10;
                                                for k in 0..len {
                                                    let va = ring_achg[slot][k];
                                                    if va.is_finite() {
                                                        ca[k] += 1;
                                                        sa[k] += va as f64;
                                                    }
                                                }
                                            }
                                            for k in 0..len {
                                                achg_out[k] = if ca[k] >= 4 {
                                                    (sa[k] / (ca[k] as f64)) as f32
                                                } else {
                                                    f32::NAN
                                                };
                                            }
                                        }
                                        while cur_si >= 0 {
                                            let su = cur_si as usize;
                                            for &(ds, fid) in tr_items {
                                                let dst = std::slice::from_raw_parts_mut(
                                                    (p_out as *mut f32).add((ds * n_sub + su) * n_stocks + s0),
                                                    len,
                                                );
                                                match fid {
                                                    5 => for k in 0..len {
                                                        dst[k] = if (t_i32 - last_valid_t[k] < 5) && ew_seen[k] >= 3 { ew_hl2[k] } else { f32::NAN };
                                                    },
                                                    6 => for k in 0..len {
                                                        dst[k] = if (t_i32 - last_valid_t[k] < 5) && ew_seen[k] >= 3 { ew_hl5[k] } else { f32::NAN };
                                                    },
                                                    7 => for k in 0..len {
                                                        dst[k] = if (t_i32 - last_valid_t[k] < 5) && ew_seen[k] >= 3 { ew_hl12[k] } else { f32::NAN };
                                                    },
                                                    8 => for k in 0..len {
                                                        dst[k] = if (t_i32 - last_valid_t[k] < 5) && ew_seen[k] >= 3 { ew_hl25[k] } else { f32::NAN };
                                                    },
                                                    9 => for k in 0..len {
                                                        dst[k] = if (t_i32 - last_valid_t[k] < 5) && ew_seen[k] >= 3 {
                                                            ((ew_hl3[k] as f64) - (ew_hl15[k] as f64)) as f32
                                                        } else {
                                                            f32::NAN
                                                        };
                                                    },
                                                    18 => dst.copy_from_slice(&achg_out[..len]),
                                                    _ => {}
                                                }
                                            }
                                            cur_si = sub_next[su];
                                        }
                                    }
                                }
                            }
                            StatefulTrackKind::TsFold => {
                                let need_f12 = (tr.mask & (1 << 24)) != 0;
                                let need_f25 = (tr.mask & (1 << 25)) != 0;
                                let mut few_hl12 = [0.0f32; 64];
                                let mut few_hl25 = [0.0f32; 64];
                                let mut few_seen = [0i32; 64];
                                let mut flast_valid_t = [-100i32; 64];

                                for t in 0..=max_sub_t {
                                    let row_off = (tr.buf_base_row + t) * n_stocks + s0;
                                    let row_xf = &wave_buf[row_off..row_off + len];
                                    let t_i32 = t as i32;
                                    for k in 0..len {
                                        let xfv = row_xf[k] as f64;
                                        if xfv.is_finite() {
                                            flast_valid_t[k] = t_i32;
                                            if few_seen[k] == 0 {
                                                let xf32 = xfv as f32;
                                                if need_f12 { few_hl12[k] = xf32; }
                                                if need_f25 { few_hl25[k] = xf32; }
                                            } else {
                                                if need_f12 {
                                                    few_hl12[k] = (a12 * xfv + (1.0 - a12) * (few_hl12[k] as f64)) as f32;
                                                }
                                                if need_f25 {
                                                    few_hl25[k] = (a25 * xfv + (1.0 - a25) * (few_hl25[k] as f64)) as f32;
                                                }
                                            }
                                            few_seen[k] += 1;
                                        }
                                    }

                                    let mut cur_si = sub_head[t];
                                    while cur_si >= 0 {
                                        let su = cur_si as usize;
                                        for &(ds, fid) in tr_items {
                                            let dst = std::slice::from_raw_parts_mut(
                                                (p_out as *mut f32).add((ds * n_sub + su) * n_stocks + s0),
                                                len,
                                            );
                                            if fid == 24 {
                                                for k in 0..len {
                                                    dst[k] = if (t_i32 - flast_valid_t[k] < 5) && few_seen[k] >= 3 { few_hl12[k] } else { f32::NAN };
                                                }
                                            } else if fid == 25 {
                                                for k in 0..len {
                                                    dst[k] = if (t_i32 - flast_valid_t[k] < 5) && few_seen[k] >= 3 { few_hl25[k] } else { f32::NAN };
                                                }
                                            }
                                        }
                                        cur_si = sub_next[su];
                                    }
                                }
                            }
                            StatefulTrackKind::IndPct => {
                                let mut ew_hl12 = [0.0f32; 64];
                                let mut ew_seen = [0i32; 64];
                                let mut last_valid_t = [-100i32; 64];

                                for t in 0..=max_sub_t {
                                    let row_off = (tr.buf_base_row + t) * n_stocks + s0;
                                    let row_p = &wave_buf[row_off..row_off + len];
                                    let t_i32 = t as i32;
                                    for k in 0..len {
                                        let xv = row_p[k] as f64;
                                        if xv.is_finite() {
                                            last_valid_t[k] = t_i32;
                                            if ew_seen[k] == 0 {
                                                ew_hl12[k] = xv as f32;
                                            } else {
                                                ew_hl12[k] = (a12 * xv + (1.0 - a12) * (ew_hl12[k] as f64)) as f32;
                                            }
                                            ew_seen[k] += 1;
                                        }
                                    }

                                    let mut cur_si = sub_head[t];
                                    while cur_si >= 0 {
                                        let su = cur_si as usize;
                                        for &(ds, _) in tr_items {
                                            let dst = std::slice::from_raw_parts_mut(
                                                (p_out as *mut f32).add((ds * n_sub + su) * n_stocks + s0),
                                                len,
                                            );
                                            for k in 0..len {
                                                dst[k] = if (t_i32 - last_valid_t[k] < 5) && ew_seen[k] >= 3 { ew_hl12[k] } else { f32::NAN };
                                            }
                                        }
                                        cur_si = sub_next[su];
                                    }
                                }
                            }
                        }
                    });
                }

                // Stage 2B + 2C: 400-core parallel across ALL (wave_item, su)
                // Stateful items rank their pre-computed unranked row in-place;
                // Stateless items compute single-face window stat + 3-pass rank + optional asym_bot16.
                struct WaveFaceItem {
                    li_g: usize,
                    ds: usize,
                    fid: usize,
                    sgn: f32,
                    stateful: bool,
                }
                let mut wave_items: Vec<WaveFaceItem> = Vec::new();
                for (li_g, pl) in plans[wg0..wg1].iter().enumerate() {
                    for &(_, ds, fid, sgn) in &order[pl.g0..pl.g1] {
                        wave_items.push(WaveFaceItem {
                            li_g,
                            ds,
                            fid,
                            sgn,
                            stateful: is_stateful_new43_face(fid),
                        });
                    }
                }

                let total_face_days = wave_items.len() * n_sub;
                (0..total_face_days).into_par_iter().for_each(|tid| {
                    let it = &wave_items[tid / n_sub];
                    let su = tid % n_sub;
                    let t = sub_rows[su] as usize;
                    let dst = std::slice::from_raw_parts_mut(
                        (p_out as *mut f32).add((it.ds * n_sub + su) * n_stocks),
                        n_stocks,
                    );

                    V2_MAT_ACCUM.with(|cell| {
                        let mut acc = cell.borrow_mut();
                        acc.ensure(n_stocks);
                        let a = &mut *acc;

                        if it.stateful {
                            a.out_row[..n_stocks].copy_from_slice(dst);
                        } else {
                            let pl = &plans[wg0 + it.li_g];
                            let loc = &locs[it.li_g];
                            if it.fid < 28 {
                                let raw_slice = if pl.raw_days.is_empty() {
                                    &[][..]
                                } else {
                                    &wave_buf[loc.raw_base * n_stocks..(loc.raw_base + pl.raw_days.len()) * n_stocks]
                                };
                                let fold_slice = if pl.fold_days.is_empty() {
                                    &[][..]
                                } else {
                                    &wave_buf[loc.fold_base * n_stocks..(loc.fold_base + pl.fold_days.len()) * n_stocks]
                                };
                                compute_single_ts_face_core(
                                    it.fid,
                                    t,
                                    n_stocks,
                                    t_full,
                                    win_len_turn,
                                    raw_slice,
                                    Some(&pl.raw_map),
                                    fold_slice,
                                    Some(&pl.fold_map),
                                    a,
                                );
                            } else {
                                let j = it.fid - 28;
                                let pct_slice = if pl.ind_pct_days.is_empty() {
                                    &[][..]
                                } else {
                                    &wave_buf[loc.ind_pct_base * n_stocks..(loc.ind_pct_base + pl.ind_pct_days.len()) * n_stocks]
                                };
                                let fold_slice = if pl.ind_fold_days.is_empty() {
                                    &[][..]
                                } else {
                                    &wave_buf[loc.ind_fold_base * n_stocks..(loc.ind_fold_base + pl.ind_fold_days.len()) * n_stocks]
                                };
                                compute_single_ind_face_at_t(
                                    j,
                                    t,
                                    n_stocks,
                                    t_full,
                                    win_len_turn,
                                    pct_slice,
                                    Some(&pl.ind_pct_map),
                                    fold_slice,
                                    Some(&pl.ind_fold_map),
                                    a,
                                );
                            }
                        }

                        standardize_rank_row_barra_free(
                            &a.out_row[..n_stocks],
                            it.sgn,
                            &mut a.k_u32,
                            &mut a.s_u16,
                            &mut a.tmp_k,
                            &mut a.tmp_i,
                            dst,
                        );
                        if do_asym {
                            apply_asym_bot16_row_inplace(dst);
                        }
                    });
                });

                wg0 = wg1;
            }
        });

        return 0;
    }

    // ==========================================================================
    // Large-batch path (`groups.len() >= 64`): parallel across raw groups
    // with 3-pass radix rank, union-of-windows skipping, and single-face fast paths!
    // ==========================================================================
    pool().install(|| {
        groups.par_iter().for_each(|&(sl, g0, g1)| {
            let items = &order[g0..g1];
            let mut ts_mask: u32 = 0;
            let mut ind_mask: u32 = 0;
            for &(_, _, fid, _) in items {
                if fid < 28 {
                    ts_mask |= 1u32 << fid;
                } else {
                    ind_mask |= 1u32 << (fid - 28);
                }
            }
            let raw_src = &raw_slab[sl * tn..(sl + 1) * tn];
            let fold_src = &fold_slab[sl * tn..(sl + 1) * tn];

            V2_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure(n_stocks, 14, 0, false, false);

                if ts_mask != 0 {
                    const EW_RAW_MASK: u32 = (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9);
                    const EW_FOLD_MASK: u32 = (1 << 24) | (1 << 25);
                    let need_raw = (ts_mask & 0x00FF_FFFF) != 0;
                    let need_fold = (ts_mask & 0x0F00_0000) != 0;
                    let need_ew_raw = (ts_mask & EW_RAW_MASK) != 0;
                    let need_ew_fold = (ts_mask & EW_FOLD_MASK) != 0;
                    let need_achg = (ts_mask & (1 << 18)) != 0;
                    let has_stateful_ts = (ts_mask & STATEFUL_TS_MASK) != 0;
                    let use_sparse_ts = ts_mask.count_ones() <= 4;

                    if need_raw {
                        sc.ring_a[..40 * n_stocks].fill(f32::NAN);
                    }
                    if need_fold {
                        sc.ring_b[..40 * n_stocks].fill(f32::NAN);
                    }
                    if need_achg {
                        sc.ring_achg[..10 * n_stocks].fill(f32::NAN);
                        sc.prev_x[..n_stocks].fill(f32::NAN);
                    }
                    if need_ew_raw {
                        sc.ew_hl2[..n_stocks].fill(0.0);
                        sc.ew_hl3[..n_stocks].fill(0.0);
                        sc.ew_hl5[..n_stocks].fill(0.0);
                        sc.ew_hl12[..n_stocks].fill(0.0);
                        sc.ew_hl15[..n_stocks].fill(0.0);
                        sc.ew_hl25[..n_stocks].fill(0.0);
                        sc.ew_seen[..n_stocks].fill(0);
                    }
                    if need_ew_fold {
                        sc.few_hl12[..n_stocks].fill(0.0);
                        sc.few_hl25[..n_stocks].fill(0.0);
                        sc.few_seen[..n_stocks].fill(0);
                    }

                    let need_hl2 = (ts_mask & (1 << 5)) != 0 || !use_sparse_ts;
                    let need_hl5 = (ts_mask & (1 << 6)) != 0 || !use_sparse_ts;
                    let need_hl12 = (ts_mask & (1 << 7)) != 0 || !use_sparse_ts;
                    let need_hl25 = (ts_mask & (1 << 8)) != 0 || !use_sparse_ts;
                    let need_hl3_15 = (ts_mask & (1 << 9)) != 0 || !use_sparse_ts;
                    let need_f12 = (ts_mask & (1 << 24)) != 0 || !use_sparse_ts;
                    let need_f25 = (ts_mask & (1 << 25)) != 0 || !use_sparse_ts;

                    // When completely stateless, skip days outside union of sub_rows windows!
                    let need_day_mask = if !has_stateful_ts {
                        let mut mw = 0usize;
                        for b in 0..28usize {
                            if (ts_mask & (1u32 << b)) != 0 {
                                mw = mw.max(ts_face_window(b));
                            }
                        }
                        let mut m = vec![0u8; max_sub_t + 1];
                        for &tr in sub_rows {
                            let t = tr as usize;
                            let t0 = (t + 1).saturating_sub(mw);
                            for d in t0..=t {
                                m[d] = 1;
                            }
                        }
                        Some(m)
                    } else {
                        None
                    };

                    let mut ew_last_t = if need_ew_raw && use_sparse_ts { vec![-100i32; n_stocks] } else { Vec::new() };
                    let mut few_last_t = if need_ew_fold && use_sparse_ts { vec![-100i32; n_stocks] } else { Vec::new() };

                    for t in 0..=max_sub_t {
                        if let Some(ref dm) = need_day_mask {
                            if dm[t] == 0 {
                                continue;
                            }
                        }
                        let rs = t % 40;
                        let aslot = t % 10;
                        let t_i32 = t as i32;
                        {
                            let sc_ref = &mut *sc;
                            if need_raw {
                                load_u16_row_into_pct(
                                    &raw_src[t * n_stocks..(t + 1) * n_stocks],
                                    n_stocks,
                                    &mut sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks],
                                );
                                if need_achg {
                                    let row_x = &sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks];
                                    let row_a = &mut sc_ref.ring_achg[aslot * n_stocks..(aslot + 1) * n_stocks];
                                    for s in 0..n_stocks {
                                        let xv = row_x[s] as f64;
                                        if xv.is_finite() {
                                            let pv = sc_ref.prev_x[s] as f64;
                                            row_a[s] = if pv.is_finite() { (xv - pv).abs() as f32 } else { f32::NAN };
                                            sc_ref.prev_x[s] = xv as f32;
                                        } else {
                                            row_a[s] = f32::NAN;
                                        }
                                    }
                                }
                                if need_ew_raw {
                                    let row_x = &sc_ref.ring_a[rs * n_stocks..(rs + 1) * n_stocks];
                                    let track_last = !ew_last_t.is_empty();
                                    for s in 0..n_stocks {
                                        let xv = row_x[s] as f64;
                                        if xv.is_finite() {
                                            if track_last {
                                                ew_last_t[s] = t_i32;
                                            }
                                            if sc_ref.ew_seen[s] == 0 {
                                                let x32 = xv as f32;
                                                if need_hl2 { sc_ref.ew_hl2[s] = x32; }
                                                if need_hl5 { sc_ref.ew_hl5[s] = x32; }
                                                if need_hl12 { sc_ref.ew_hl12[s] = x32; }
                                                if need_hl25 { sc_ref.ew_hl25[s] = x32; }
                                                if need_hl3_15 {
                                                    sc_ref.ew_hl3[s] = x32;
                                                    sc_ref.ew_hl15[s] = x32;
                                                }
                                            } else {
                                                if need_hl2 {
                                                    sc_ref.ew_hl2[s] = (a2 * xv + (1.0 - a2) * (sc_ref.ew_hl2[s] as f64)) as f32;
                                                }
                                                if need_hl5 {
                                                    sc_ref.ew_hl5[s] = (a5 * xv + (1.0 - a5) * (sc_ref.ew_hl5[s] as f64)) as f32;
                                                }
                                                if need_hl12 {
                                                    sc_ref.ew_hl12[s] = (a12 * xv + (1.0 - a12) * (sc_ref.ew_hl12[s] as f64)) as f32;
                                                }
                                                if need_hl25 {
                                                    sc_ref.ew_hl25[s] = (a25 * xv + (1.0 - a25) * (sc_ref.ew_hl25[s] as f64)) as f32;
                                                }
                                                if need_hl3_15 {
                                                    sc_ref.ew_hl3[s] = (a3 * xv + (1.0 - a3) * (sc_ref.ew_hl3[s] as f64)) as f32;
                                                    sc_ref.ew_hl15[s] = (a15 * xv + (1.0 - a15) * (sc_ref.ew_hl15[s] as f64)) as f32;
                                                }
                                            }
                                            sc_ref.ew_seen[s] += 1;
                                        }
                                    }
                                }
                            }
                            if need_fold {
                                load_u16_row_into_pct(
                                    &fold_src[t * n_stocks..(t + 1) * n_stocks],
                                    n_stocks,
                                    &mut sc_ref.ring_b[rs * n_stocks..(rs + 1) * n_stocks],
                                );
                                if need_ew_fold {
                                    let row_xf = &sc_ref.ring_b[rs * n_stocks..(rs + 1) * n_stocks];
                                    let track_last = !few_last_t.is_empty();
                                    for s in 0..n_stocks {
                                        let xfv = row_xf[s] as f64;
                                        if xfv.is_finite() {
                                            if track_last {
                                                few_last_t[s] = t_i32;
                                            }
                                            if sc_ref.few_seen[s] == 0 {
                                                let xf32 = xfv as f32;
                                                if need_f12 { sc_ref.few_hl12[s] = xf32; }
                                                if need_f25 { sc_ref.few_hl25[s] = xf32; }
                                            } else {
                                                if need_f12 {
                                                    sc_ref.few_hl12[s] = (a12 * xfv + (1.0 - a12) * (sc_ref.few_hl12[s] as f64)) as f32;
                                                }
                                                if need_f25 {
                                                    sc_ref.few_hl25[s] = (a25 * xfv + (1.0 - a25) * (sc_ref.few_hl25[s] as f64)) as f32;
                                                }
                                            }
                                            sc_ref.few_seen[s] += 1;
                                        }
                                    }
                                }
                            }
                        }

                        let mut cur_si = sub_head[t];
                        if cur_si >= 0 {
                            if use_sparse_ts {
                                V2_MAT_ACCUM.with(|acell| {
                                    let mut acc = acell.borrow_mut();
                                    acc.ensure(n_stocks);
                                    let a = &mut *acc;
                                    let sc_ref = &mut *sc;

                                    for &(_, out_l, fid, sgn) in items {
                                        if fid >= 28 {
                                            continue;
                                        }
                                        if (STATEFUL_TS_MASK & (1u32 << fid)) != 0 {
                                            match fid {
                                                5 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - ew_last_t[s] < 5) && sc_ref.ew_seen[s] >= 3 { sc_ref.ew_hl2[s] } else { f32::NAN };
                                                },
                                                6 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - ew_last_t[s] < 5) && sc_ref.ew_seen[s] >= 3 { sc_ref.ew_hl5[s] } else { f32::NAN };
                                                },
                                                7 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - ew_last_t[s] < 5) && sc_ref.ew_seen[s] >= 3 { sc_ref.ew_hl12[s] } else { f32::NAN };
                                                },
                                                8 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - ew_last_t[s] < 5) && sc_ref.ew_seen[s] >= 3 { sc_ref.ew_hl25[s] } else { f32::NAN };
                                                },
                                                9 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - ew_last_t[s] < 5) && sc_ref.ew_seen[s] >= 3 {
                                                        ((sc_ref.ew_hl3[s] as f64) - (sc_ref.ew_hl15[s] as f64)) as f32
                                                    } else {
                                                        f32::NAN
                                                    };
                                                },
                                                18 => {
                                                    let lim_a = (t + 1).min(10);
                                                    a.c_a[..n_stocks].fill(0);
                                                    a.s_a[..n_stocks].fill(0.0);
                                                    for lag in 0..lim_a {
                                                        let row_a = &sc_ref.ring_achg[((t + 10 - lag) % 10) * n_stocks..(((t + 10 - lag) % 10) + 1) * n_stocks];
                                                        for s in 0..n_stocks {
                                                            let va = row_a[s];
                                                            if va.is_finite() {
                                                                a.c_a[s] += 1;
                                                                a.s_a[s] += va as f64;
                                                            }
                                                        }
                                                    }
                                                    for s in 0..n_stocks {
                                                        let ca = a.c_a[s] as usize;
                                                        a.out_row[s] = if ca >= 4 { (a.s_a[s] / (ca as f64)) as f32 } else { f32::NAN };
                                                    }
                                                }
                                                24 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - few_last_t[s] < 5) && sc_ref.few_seen[s] >= 3 { sc_ref.few_hl12[s] } else { f32::NAN };
                                                },
                                                25 => for s in 0..n_stocks {
                                                    a.out_row[s] = if (t_i32 - few_last_t[s] < 5) && sc_ref.few_seen[s] >= 3 { sc_ref.few_hl25[s] } else { f32::NAN };
                                                },
                                                _ => {}
                                            }
                                        } else {
                                            compute_single_ts_face_core(
                                                fid,
                                                t,
                                                n_stocks,
                                                t_full,
                                                win_len_turn,
                                                &sc_ref.ring_a,
                                                None,
                                                &sc_ref.ring_b,
                                                None,
                                                a,
                                            );
                                        }
                                        let mut si2 = cur_si;
                                        while si2 >= 0 {
                                            let su = si2 as usize;
                                            let dst = std::slice::from_raw_parts_mut(
                                                (p_out as *mut f32).add((out_l * n_sub + su) * n_stocks),
                                                n_stocks,
                                            );
                                            standardize_rank_row_barra_free(
                                                &a.out_row[..n_stocks],
                                                sgn,
                                                &mut a.k_u32,
                                                &mut a.s_u16,
                                                &mut a.tmp_k,
                                                &mut a.tmp_i,
                                                dst,
                                            );
                                            if do_asym {
                                                apply_asym_bot16_row_inplace(dst);
                                            }
                                            si2 = sub_next[su];
                                        }
                                    }
                                });
                            } else {
                                compute_28_ts_faces_at_t(t, n_stocks, t_full, win_len_turn, &mut sc);
                                let sc_ref = &mut *sc;
                                while cur_si >= 0 {
                                    let su = cur_si as usize;
                                    for &(_, out_l, fid, sgn) in items {
                                        if fid < 28 {
                                            let dst = std::slice::from_raw_parts_mut(
                                                (p_out as *mut f32).add((out_l * n_sub + su) * n_stocks),
                                                n_stocks,
                                            );
                                            let f_row = &sc_ref.faces_day[fid * n_stocks..(fid + 1) * n_stocks];
                                            standardize_rank_row_barra_free(
                                                f_row,
                                                sgn,
                                                &mut sc_ref.k_u32,
                                                &mut sc_ref.s_u16,
                                                &mut sc_ref.tmp_k,
                                                &mut sc_ref.tmp_i,
                                                dst,
                                            );
                                            if do_asym {
                                                apply_asym_bot16_row_inplace(dst);
                                            }
                                        }
                                    }
                                    cur_si = sub_next[su];
                                }
                            }
                        }
                    }
                }

                if ind_mask != 0 {
                    let need_ind_pct = (ind_mask & 0x0FFF) != 0;
                    let need_ind_fold = (ind_mask & 0x7000) != 0;
                    let need_ind_ew = (ind_mask & (1 << 7)) != 0;
                    let use_sparse_ind = ind_mask.count_ones() <= 4;

                    if need_ind_pct {
                        sc.ring_a[..40 * n_stocks].fill(f32::NAN);
                    }
                    if need_ind_fold {
                        sc.ring_b[..40 * n_stocks].fill(f32::NAN);
                    }
                    if need_ind_ew {
                        sc.ew_hl12[..n_stocks].fill(0.0);
                        sc.ew_seen[..n_stocks].fill(0);
                    }

                    // When stateless, ONLY run 31-industry sort on union of needed window days!
                    let need_day_mask = if !need_ind_ew {
                        let mut mw = 0usize;
                        for b in 0..15usize {
                            if (ind_mask & (1u32 << b)) != 0 {
                                mw = mw.max(ind_face_window(b));
                            }
                        }
                        let mut m = vec![0u8; max_sub_t + 1];
                        for &tr in sub_rows {
                            let t = tr as usize;
                            let t0 = (t + 1).saturating_sub(mw);
                            for d in t0..=t {
                                m[d] = 1;
                            }
                        }
                        Some(m)
                    } else {
                        None
                    };

                    let mut ew_last_t = if need_ind_ew && use_sparse_ind { vec![-100i32; n_stocks] } else { Vec::new() };

                    for t in 0..=max_sub_t {
                        if let Some(ref dm) = need_day_mask {
                            if dm[t] == 0 {
                                continue;
                            }
                        }
                        let rs = t % 40;
                        let off = rs * n_stocks;
                        let t_i32 = t as i32;
                        {
                            let sc_ref = &mut *sc;
                            let out_pct = if need_ind_pct { Some(&mut sc_ref.ring_a[off..off + n_stocks]) } else { None };
                            let out_fold = if need_ind_fold { Some(&mut sc_ref.ring_b[off..off + n_stocks]) } else { None };
                            compute_ind_pct_fold_into(
                                &raw_src[t * n_stocks..(t + 1) * n_stocks],
                                &ind_mat[t * n_stocks..(t + 1) * n_stocks],
                                n_stocks,
                                out_pct,
                                out_fold,
                                &mut sc_ref.ind_keys,
                                &mut sc_ref.ind_cnt,
                                &mut sc_ref.ind_off,
                                &mut sc_ref.ind_pos,
                            );
                            if need_ind_ew {
                                let row_p = &sc_ref.ring_a[off..off + n_stocks];
                                let track_last = !ew_last_t.is_empty();
                                for s in 0..n_stocks {
                                    let xv = row_p[s] as f64;
                                    if xv.is_finite() {
                                        if track_last {
                                            ew_last_t[s] = t_i32;
                                        }
                                        if sc_ref.ew_seen[s] == 0 {
                                            sc_ref.ew_hl12[s] = xv as f32;
                                        } else {
                                            sc_ref.ew_hl12[s] = (a12 * xv + (1.0 - a12) * (sc_ref.ew_hl12[s] as f64)) as f32;
                                        }
                                        sc_ref.ew_seen[s] += 1;
                                    }
                                }
                            }
                        }

                        let mut cur_si = sub_head[t];
                        if cur_si >= 0 {
                            if use_sparse_ind {
                                V2_MAT_ACCUM.with(|acell| {
                                    let mut acc = acell.borrow_mut();
                                    acc.ensure(n_stocks);
                                    let a = &mut *acc;
                                    let sc_ref = &*sc;

                                    for &(_, out_l, fid, sgn) in items {
                                        if fid < 28 {
                                            continue;
                                        }
                                        let j = fid - 28;
                                        if j == 7 {
                                            for s in 0..n_stocks {
                                                a.out_row[s] = if (t_i32 - ew_last_t[s] < 5) && sc_ref.ew_seen[s] >= 3 {
                                                    sc_ref.ew_hl12[s]
                                                } else {
                                                    f32::NAN
                                                };
                                            }
                                        } else {
                                            compute_single_ind_face_at_t(
                                                j,
                                                t,
                                                n_stocks,
                                                t_full,
                                                win_len_turn,
                                                &sc_ref.ring_a,
                                                None,
                                                &sc_ref.ring_b,
                                                None,
                                                a,
                                            );
                                        }
                                        let mut si2 = cur_si;
                                        while si2 >= 0 {
                                            let su = si2 as usize;
                                            let dst = std::slice::from_raw_parts_mut(
                                                (p_out as *mut f32).add((out_l * n_sub + su) * n_stocks),
                                                n_stocks,
                                            );
                                            standardize_rank_row_barra_free(
                                                &a.out_row[..n_stocks],
                                                sgn,
                                                &mut a.k_u32,
                                                &mut a.s_u16,
                                                &mut a.tmp_k,
                                                &mut a.tmp_i,
                                                dst,
                                            );
                                            if do_asym {
                                                apply_asym_bot16_row_inplace(dst);
                                            }
                                            si2 = sub_next[su];
                                        }
                                    }
                                });
                            } else {
                                compute_15_ind_faces_at_t(t, n_stocks, t_full, win_len_turn, &mut sc);
                                let sc_ref = &mut *sc;
                                while cur_si >= 0 {
                                    let su = cur_si as usize;
                                    for &(_, out_l, fid, sgn) in items {
                                        if fid >= 28 {
                                            let j = fid - 28;
                                            let dst = std::slice::from_raw_parts_mut(
                                                (p_out as *mut f32).add((out_l * n_sub + su) * n_stocks),
                                                n_stocks,
                                            );
                                            let f_row = &sc_ref.faces_day[j * n_stocks..(j + 1) * n_stocks];
                                            standardize_rank_row_barra_free(
                                                f_row,
                                                sgn,
                                                &mut sc_ref.k_u32,
                                                &mut sc_ref.s_u16,
                                                &mut sc_ref.tmp_k,
                                                &mut sc_ref.tmp_i,
                                                dst,
                                            );
                                            if do_asym {
                                                apply_asym_bot16_row_inplace(dst);
                                            }
                                        }
                                    }
                                    cur_si = sub_next[su];
                                }
                            }
                        }
                    }
                }
            });
        });
    });

    0
}

// ==============================================================================
// Public FFI #3: Fast parallel materializer for Block 1 (43 new faces: 0..27 DynTs, 28..42 IndSW1)
// specs_ptr: (l_cnt, 3) int32 = [local_slot_idx, face_id_0_42, sign]
// shape_mode: 0 = uniform [-sqrt(3), +sqrt(3)], 1 = asym_bot16
// ==============================================================================
#[no_mangle]
pub unsafe extern "C" fn sf_v2_materialize_new43_faces(
    raw_slab_ptr: *const u16,
    fold_slab_ptr: *const u16,
    max_slots: usize,
    t_full: usize,
    n_stocks: usize,
    ind_mat_ptr: *const i8,
    win_len_turn_ptr: *const u8,
    sub_rows_ptr: *const i32,
    n_sub: usize,
    specs_ptr: *const i32,
    l_cnt: usize,
    shape_mode: i32,
    out_u_ptr: *mut f32,
) -> i32 {
    if raw_slab_ptr.is_null() || fold_slab_ptr.is_null() || ind_mat_ptr.is_null() || out_u_ptr.is_null() {
        return -1;
    }
    materialize_new43_faces_core(
        raw_slab_ptr,
        fold_slab_ptr,
        ind_mat_ptr,
        max_slots,
        t_full,
        n_stocks,
        win_len_turn_ptr,
        sub_rows_ptr,
        n_sub,
        specs_ptr,
        None,
        l_cnt,
        shape_mode == 1,
        out_u_ptr,
    )
}

#[no_mangle]
pub unsafe extern "C" fn sf_v2_materialize_new43_faces_into_slots(
    raw_u16_ptr: *const u16,
    fold_u16_ptr: *const u16,
    ind_mat_ptr: *const i8,
    raw_cap: usize,
    t_len: usize,
    n_stocks: usize,
    win_len_turn_ptr: *const u8,
    sub_rows_ptr: *const i32,
    n_sub: usize,
    specs_ptr: *const i32,
    dst_slots_ptr: *const i32,
    l_cnt: usize,
    slab_cap: usize,
    asym_bot16: i32,
    out_slab_ptr: *mut f32,
) -> i32 {
    materialize_new43_faces_core(
        raw_u16_ptr,
        fold_u16_ptr,
        ind_mat_ptr,
        raw_cap,
        t_len,
        n_stocks,
        win_len_turn_ptr,
        sub_rows_ptr,
        n_sub,
        specs_ptr,
        Some((dst_slots_ptr, slab_cap)),
        l_cnt,
        asym_bot16 != 0,
        out_slab_ptr,
    )
}

// ==============================================================================
// Public FFI #4: In-place parallel asym_bot16 on any (n_rows, n_stocks) f32 array
// ==============================================================================
#[no_mangle]
pub unsafe extern "C" fn sf_v2_apply_asym_bot16_inplace(
    u_ptr: *mut f32,
    n_rows: usize,
    n_stocks: usize,
) -> i32 {
    if u_ptr.is_null() || n_rows == 0 || n_stocks == 0 {
        return 0;
    }
    let slice = std::slice::from_raw_parts_mut(u_ptr, n_rows * n_stocks);
    pool().install(|| {
        slice.par_chunks_mut(n_stocks).for_each(|row| {
            apply_asym_bot16_row_inplace(row);
        });
    });
    0
}


// =============================================================================
// Multi-Segment Exhaustive Helper Scan Kernel (for V2 EWMA/H1-H2 proxy scan)
// =============================================================================

#[inline]
fn eval_multi_score(
    mu0: f64, sd0: f64,
    mu2: f64, sd2: f64,
    mu4: f64, sd4: f64,
    mu1: f64, mu3: f64,
    ir_sqrt: f64,
    mu_floor: f64,
    w0: f64, w2: f64, w4: f64,
    combine_mode: i32,
    guard_mode: i32,
) -> f64 {
    if mu0 <= mu_floor {
        return -1e9;
    }
    if guard_mode >= 1 && mu4 < 0.0 {
        return -1e9;
    }
    if guard_mode >= 2 && (mu1 <= 0.0 || mu2 <= 0.0 || mu3 <= 0.0 || mu4 < 0.0) {
        return -1e9;
    }
    if guard_mode >= 3 && (mu1 <= 0.0 || mu2 <= 0.0 || mu3 <= 0.0 || mu4 <= 0.0) {
        return -1e9;
    }
    let ir0 = (mu0 / sd0.max(1e-6)) * ir_sqrt;
    let ir2 = (mu2 / sd2.max(1e-6)) * ir_sqrt;
    let ir4 = (mu4 / sd4.max(1e-6)) * ir_sqrt;
    if combine_mode == 1 {
        if ir0 <= 0.0 || ir2 <= 0.0 || ir4 <= 0.0 {
            return -1e9;
        }
        (ir0 * ir2 * ir4).cbrt()
    } else {
        let sc = w0 * ir0 + w2 * ir2 + w4 * ir4;
        if sc > 0.0 { sc } else { -1e9 }
    }
}

#[inline]
fn dot_i8_f32_simd(fp_row: &[i8], sq_fp: &[f32]) -> f64 {
    let n = fp_row.len().min(sq_fp.len());
    let mut acc0 = [0.0f32; 16];
    let mut acc1 = [0.0f32; 16];
    let mut acc2 = [0.0f32; 16];
    let mut acc3 = [0.0f32; 16];
    let fp_chunks = fp_row[..n].chunks_exact(64);
    let sq_chunks = sq_fp[..n].chunks_exact(64);
    let fp_rem = fp_chunks.remainder();
    let sq_rem = sq_chunks.remainder();
    for (fc, sc) in fp_chunks.zip(sq_chunks) {
        for j in 0..16 {
            acc0[j] += (fc[j] as f32) * sc[j];
            acc1[j] += (fc[j + 16] as f32) * sc[j + 16];
            acc2[j] += (fc[j + 32] as f32) * sc[j + 32];
            acc3[j] += (fc[j + 48] as f32) * sc[j + 48];
        }
    }
    let mut sum = 0.0f64;
    for j in 0..16 {
        sum += ((acc0[j] + acc1[j]) + (acc2[j] + acc3[j])) as f64;
    }
    for (&f, &s) in fp_rem.iter().zip(sq_rem.iter()) {
        sum += ((f as f32) * s) as f64;
    }
    sum
}

#[inline]
fn ir_upper_bound(
    u_mu: f64,
    u_q: f64,
    cf: f64,
    inv_min: f64,
    inv_max: f64,
    ir_ann_sqrt: f64,
) -> f64 {
    if !u_mu.is_finite() || !u_q.is_finite() {
        return f64::NAN;
    }
    let q_mean = u_q / cf;
    let u_var = (q_mean - u_mu * u_mu).max(0.0);
    let fp_margin = 1e-12 * q_mean.abs().max(1.0);
    if u_mu > 0.0 {
        let u_sd_lo = (u_var - fp_margin).max(0.0).sqrt();
        let b1 = (u_mu * inv_max) / 1e-6;
        let ratio = if u_sd_lo > 0.0 { (u_mu / u_sd_lo).min(b1) } else { b1 };
        ratio * ir_ann_sqrt
    } else if u_mu == 0.0 {
        0.0
    } else {
        let u_sd_hi = (u_var + fp_margin).sqrt();
        let b1 = (u_mu * inv_min) / 1e-6;
        let ratio = if u_sd_hi > 0.0 { (u_mu / u_sd_hi).max(b1) } else { b1 };
        ratio * ir_ann_sqrt
    }
}

/// 3) Exhaustive multi-target helper scan across ALL 160,000 derived faces.
/// `ic_multi5` has shape `(5, m_total, n_eval_stride)` for `[total_5d, day1, day25, overnight_5d, daytime_5d]`.
/// `sq_ic_multi5` has shape `(5, win_end)`.
#[no_mangle]
pub unsafe extern "C" fn sf_v2_exhaustive_helper_scan_multi5(
    ic_multi5_ptr: *const f32,
    m_total: usize,
    n_eval_stride: usize,
    win_end: usize,
    fp_i8_ptr: *const i8,
    fp_scale_ptr: *const f32,
    resid_scale_ptr: *const f32,
    d_fp: usize,
    col_sgn_ptr: *const i8,
    base_valid_ptr: *const u8,
    blocked_raws_ptr: *const i32,
    n_blocked_raws: usize,
    sq_ic_multi5_ptr: *const f32,
    sq_fp_ptr: *const f32,
    sq_norm_sq: f64,
    weights_ptr: *const f32,
    n_weights: usize,
    intra_corr_max: f64,
    ir_ann_sqrt: f64,
    mu_floor: f64,
    w_tot5: f64,
    w_day25: f64,
    w_daytime: f64,
    combine_mode: i32,
    guard_mode: i32,
    min_rel_gain_scan: f64,
    prefer_eq_rel: f64,
    top_k: usize,
    out_top_idx_ptr: *mut i32,
    out_top_score_ptr: *mut f32,
) -> usize {
    if m_total < 50 || win_end == 0 || top_k == 0 || n_weights == 0 {
        return 0;
    }
    let seg_stride = m_total * n_eval_stride;
    let ic_all = std::slice::from_raw_parts(ic_multi5_ptr, 5 * seg_stride);
    let fp_i8 = std::slice::from_raw_parts(fp_i8_ptr, m_total * d_fp);
    let fp_scale = std::slice::from_raw_parts(fp_scale_ptr, m_total);
    let resid_scale = std::slice::from_raw_parts(resid_scale_ptr, m_total);
    let col_sgn = std::slice::from_raw_parts(col_sgn_ptr, m_total);
    let base_valid = std::slice::from_raw_parts(base_valid_ptr, m_total);
    let blocked_raws = if n_blocked_raws > 0 && !blocked_raws_ptr.is_null() {
        std::slice::from_raw_parts(blocked_raws_ptr, n_blocked_raws)
    } else {
        &[][..]
    };
    let sq_ic = std::slice::from_raw_parts(sq_ic_multi5_ptr, 5 * win_end);
    let sq_fp = std::slice::from_raw_parts(sq_fp_ptr, d_fp);
    let weights = std::slice::from_raw_parts(weights_ptr, n_weights);
    let out_top_idx = std::slice::from_raw_parts_mut(out_top_idx_ptr, top_k);
    let out_top_score = std::slice::from_raw_parts_mut(out_top_score_ptr, top_k);

    let n_raw_tot = m_total / 50;
    let mut raw_blocked = vec![0u8; n_raw_tot + 1];
    for &r in blocked_raws {
        if r >= 0 && (r as usize) < raw_blocked.len() {
            raw_blocked[r as usize] = 1;
        }
    }

    // Narrow to active raws (unblocked & containing at least one valid face)
    let mut active_raws: Vec<usize> = Vec::with_capacity(n_raw_tot);
    for r in 0..n_raw_tot {
        if raw_blocked[r] != 0 {
            continue;
        }
        let m0 = r * 50;
        let m1 = m0 + 50;
        let mut any_valid = false;
        for m in m0..m1 {
            if base_valid[m] != 0 && fp_scale[m] > 0.0 && resid_scale[m] > 0.0 {
                any_valid = true;
                break;
            }
        }
        if any_valid {
            active_raws.push(r);
        }
    }
    if active_raws.is_empty() {
        return 0;
    }

    let sq_norm = sq_norm_sq.sqrt().max(1e-9);
    let inv_base_norm = 1.0 / sq_norm;
    let max_dot_abs = intra_corr_max * sq_norm;
    let can_prune = w_tot5 >= 0.0
        && w_day25 >= 0.0
        && w_daytime >= 0.0
        && ir_ann_sqrt >= 0.0
        && (1.0 + prefer_eq_rel) > 0.0
        && intra_corr_max >= 0.0;

    let need_s4_sd = w_daytime != 0.0 || combine_mode == 1;
    let need_s4_mu = need_s4_sd || guard_mode >= 1;
    let need_s13_mu = guard_mode >= 2;
    let need_s2_sd = w_day25 != 0.0 || combine_mode == 1;
    let need_s2_mu = need_s2_sd || guard_mode >= 2;

    let sq0 = &sq_ic[0..win_end];
    let sq1 = &sq_ic[win_end..2 * win_end];
    let sq2 = &sq_ic[2 * win_end..3 * win_end];
    let sq3 = &sq_ic[3 * win_end..4 * win_end];
    let sq4 = &sq_ic[4 * win_end..5 * win_end];

    let n_threads = pool().current_num_threads().max(1);
    let target_chunks = n_threads * 8;
    let raw_chunk = ((active_raws.len() + target_chunks - 1) / target_chunks).max(1);

    let winners: Vec<(f32, i32)> = pool().install(|| {
        active_raws
            .par_chunks(raw_chunk)
            .fold(
                || (Vec::<(f32, i32)>::with_capacity(top_k + 1), f32::NEG_INFINITY),
                |(mut local_top, mut min_sc), r_chunk| {
                    for &r in r_chunk {
                        let mut raw_best_sc = f32::NEG_INFINITY;
                        let mut raw_best_m = -1i32;

                        for m in (r * 50)..((r + 1) * 50) {
                            if base_valid[m] == 0 {
                                continue;
                            }
                            let scale_m = fp_scale[m] as f64;
                            let sig_m = resid_scale[m] as f64;
                            if scale_m <= 0.0 || sig_m <= 0.0 {
                                continue;
                            }
                            let sgn_f = col_sgn[m] as f64;

                            // 1) Scan short IC series FIRST (~2 KB in L1) before touching 32 KB fp_i8!
                            let off_m = m * n_eval_stride;
                            let r_ic0 = &ic_all[0 * seg_stride + off_m..0 * seg_stride + off_m + win_end];
                            let r_ic1 = &ic_all[1 * seg_stride + off_m..1 * seg_stride + off_m + win_end];
                            let r_ic2 = &ic_all[2 * seg_stride + off_m..2 * seg_stride + off_m + win_end];
                            let r_ic3 = &ic_all[3 * seg_stride + off_m..3 * seg_stride + off_m + win_end];
                            let r_ic4 = &ic_all[4 * seg_stride + off_m..4 * seg_stride + off_m + win_end];

                            let mut cnt = 0usize;
                            let (mut s0_a, mut s0_b, mut q0_a, mut q0_b, mut x0) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
                            let (mut s2_a, mut s2_b, mut q2_a, mut q2_b, mut x2) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
                            let (mut s4_a, mut s4_b, mut q4_a, mut q4_b, mut x4) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
                            let (mut s1_a, mut s1_b, mut s3_a, mut s3_b) = (0.0f64, 0.0, 0.0, 0.0);

                            if !need_s4_sd && need_s4_mu && need_s2_sd && need_s13_mu {
                                // Hot production V2 path: w_daytime == 0, combine == 0, guard >= 2
                                // Skips redundant q4/x4 multiplications!
                                for t in 0..win_end {
                                    let a0 = sq0[t];
                                    let b0 = r_ic0[t];
                                    if a0.is_finite() && b0.is_finite() {
                                        let af0 = a0 as f64;
                                        let bf0 = (b0 as f64) * sgn_f;
                                        let af2 = sq2[t] as f64;
                                        let bf2 = (r_ic2[t] as f64) * sgn_f;
                                        cnt += 1;
                                        s0_a += af0; s0_b += bf0; q0_a += af0 * af0; q0_b += bf0 * bf0; x0 += af0 * bf0;
                                        s2_a += af2; s2_b += bf2; q2_a += af2 * af2; q2_b += bf2 * bf2; x2 += af2 * bf2;
                                        s1_a += sq1[t] as f64; s1_b += (r_ic1[t] as f64) * sgn_f;
                                        s3_a += sq3[t] as f64; s3_b += (r_ic3[t] as f64) * sgn_f;
                                        s4_a += sq4[t] as f64; s4_b += (r_ic4[t] as f64) * sgn_f;
                                    }
                                }
                            } else if !need_s4_mu && need_s2_sd && !need_s13_mu {
                                // Fast path: w_daytime == 0, combine == 0, guard == 0 (skips s1/s3/s4/q4/x4!)
                                for t in 0..win_end {
                                    let a0 = sq0[t];
                                    let b0 = r_ic0[t];
                                    if a0.is_finite() && b0.is_finite() {
                                        let af0 = a0 as f64;
                                        let bf0 = (b0 as f64) * sgn_f;
                                        let af2 = sq2[t] as f64;
                                        let bf2 = (r_ic2[t] as f64) * sgn_f;
                                        cnt += 1;
                                        s0_a += af0; s0_b += bf0; q0_a += af0 * af0; q0_b += bf0 * bf0; x0 += af0 * bf0;
                                        s2_a += af2; s2_b += bf2; q2_a += af2 * af2; q2_b += bf2 * bf2; x2 += af2 * bf2;
                                    }
                                }
                            } else {
                                for t in 0..win_end {
                                    let a0 = sq0[t];
                                    let b0 = r_ic0[t];
                                    if a0.is_finite() && b0.is_finite() {
                                        let af0 = a0 as f64;
                                        let bf0 = (b0 as f64) * sgn_f;
                                        cnt += 1;
                                        s0_a += af0; s0_b += bf0; q0_a += af0 * af0; q0_b += bf0 * bf0; x0 += af0 * bf0;
                                        if need_s2_mu {
                                            let af2 = sq2[t] as f64;
                                            let bf2 = (r_ic2[t] as f64) * sgn_f;
                                            s2_a += af2; s2_b += bf2;
                                            if need_s2_sd {
                                                q2_a += af2 * af2; q2_b += bf2 * bf2; x2 += af2 * bf2;
                                            }
                                        }
                                        if need_s4_mu {
                                            let af4 = sq4[t] as f64;
                                            let bf4 = (r_ic4[t] as f64) * sgn_f;
                                            s4_a += af4; s4_b += bf4;
                                            if need_s4_sd {
                                                q4_a += af4 * af4; q4_b += bf4 * bf4; x4 += af4 * bf4;
                                            }
                                        }
                                        if need_s13_mu {
                                            s1_a += sq1[t] as f64; s1_b += (r_ic1[t] as f64) * sgn_f;
                                            s3_a += sq3[t] as f64; s3_b += (r_ic3[t] as f64) * sgn_f;
                                        }
                                    }
                                }
                            }

                            if cnt < win_end / 2 {
                                continue;
                            }
                            let cf = cnt as f64;
                            let inv_b2 = inv_base_norm * inv_base_norm;
                            let b_mu0 = (s0_a * inv_base_norm) / cf;
                            let b_sd0 = ((q0_a * inv_b2) / cf - b_mu0 * b_mu0).max(0.0).sqrt();
                            let b_mu2 = if need_s2_mu { (s2_a * inv_base_norm) / cf } else { 0.0 };
                            let b_sd2 = if need_s2_sd {
                                ((q2_a * inv_b2) / cf - b_mu2 * b_mu2).max(0.0).sqrt()
                            } else {
                                1.0
                            };
                            let b_mu4 = if need_s4_mu { (s4_a * inv_base_norm) / cf } else { 0.0 };
                            let b_sd4 = if need_s4_sd {
                                ((q4_a * inv_b2) / cf - b_mu4 * b_mu4).max(0.0).sqrt()
                            } else {
                                1.0
                            };
                            let b_mu1 = if need_s13_mu { (s1_a * inv_base_norm) / cf } else { 0.0 };
                            let b_mu3 = if need_s13_mu { (s3_a * inv_base_norm) / cf } else { 0.0 };

                            let base_sc = eval_multi_score(
                                b_mu0, b_sd0, b_mu2, b_sd2, b_mu4, b_sd4, b_mu1, b_mu3,
                                ir_ann_sqrt, 0.0, w_tot5, w_day25, w_daytime, combine_mode, guard_mode,
                            );
                            if base_sc <= 0.0 {
                                continue;
                            }
                            let min_target = base_sc * (1.0 + min_rel_gain_scan);

                            // 2) Strict mathematical upper-bound pruning BEFORE reading 32 KB fp_row!
                            if can_prune {
                                let thresh = raw_best_sc
                                    .max(if local_top.len() >= top_k { min_sc } else { f32::NEG_INFINITY })
                                    as f64;
                                let mut best_eff_ub = f64::NEG_INFINITY;
                                for (wi, &w_f32) in weights.iter().take(4).enumerate() {
                                    let w_eff = (w_f32 as f64) * sig_m;
                                    let w_abs = w_eff.abs();
                                    let d_min = (sq_norm_sq + w_eff * w_eff - 2.0 * w_abs * max_dot_abs).max(0.05);
                                    let d_max = (sq_norm_sq + w_eff * w_eff + 2.0 * w_abs * max_dot_abs).max(0.05);
                                    let inv_max = 1.0 / d_min.sqrt();
                                    let inv_min = 1.0 / d_max.sqrt();

                                    let u_mu0 = (s0_a + w_eff * s0_b) / cf;
                                    let mu0_ub = if u_mu0 > 0.0 { u_mu0 * inv_max } else { u_mu0 * inv_min };
                                    if !mu0_ub.is_finite() {
                                        best_eff_ub = f64::INFINITY;
                                        break;
                                    }
                                    if mu0_ub <= mu_floor - 1e-7 {
                                        continue;
                                    }

                                    let u_mu4 = if need_s4_mu { (s4_a + w_eff * s4_b) / cf } else { 0.0 };
                                    if guard_mode >= 1 && u_mu4 < -1e-12 {
                                        continue;
                                    }
                                    let u_mu2 = if need_s2_mu { (s2_a + w_eff * s2_b) / cf } else { 0.0 };
                                    let u_mu1 = if need_s13_mu { (s1_a + w_eff * s1_b) / cf } else { 0.0 };
                                    let u_mu3 = if need_s13_mu { (s3_a + w_eff * s3_b) / cf } else { 0.0 };
                                    if guard_mode >= 2 && (u_mu1 <= -1e-12 || u_mu2 <= -1e-12 || u_mu3 <= -1e-12 || u_mu4 < -1e-12) {
                                        continue;
                                    }
                                    if guard_mode >= 3 && (u_mu1 <= -1e-12 || u_mu2 <= -1e-12 || u_mu3 <= -1e-12 || u_mu4 <= -1e-12) {
                                        continue;
                                    }

                                    let q0_u = q0_a + w_eff * w_eff * q0_b + 2.0 * w_eff * x0;
                                    let ir0_ub = ir_upper_bound(u_mu0, q0_u, cf, inv_min, inv_max, ir_ann_sqrt);
                                    let ir2_ub = if need_s2_sd {
                                        let q2_u = q2_a + w_eff * w_eff * q2_b + 2.0 * w_eff * x2;
                                        ir_upper_bound(u_mu2, q2_u, cf, inv_min, inv_max, ir_ann_sqrt)
                                    } else {
                                        0.0
                                    };
                                    let ir4_ub = if need_s4_sd {
                                        let q4_u = q4_a + w_eff * w_eff * q4_b + 2.0 * w_eff * x4;
                                        ir_upper_bound(u_mu4, q4_u, cf, inv_min, inv_max, ir_ann_sqrt)
                                    } else {
                                        0.0
                                    };

                                    let sc_ub = if combine_mode == 1 {
                                        if ir0_ub <= 0.0 || ir2_ub <= 0.0 || ir4_ub <= 0.0 {
                                            continue;
                                        }
                                        (ir0_ub * ir2_ub * ir4_ub).cbrt()
                                    } else {
                                        let s_lin = w_tot5 * ir0_ub + w_day25 * ir2_ub + w_daytime * ir4_ub;
                                        if s_lin <= 0.0 {
                                            continue;
                                        }
                                        s_lin
                                    };

                                    if !sc_ub.is_finite() {
                                        best_eff_ub = f64::INFINITY;
                                        break;
                                    }
                                    // Safety cushion (+1e-5 relative & absolute) guarantees zero false pruning
                                    let sc_ub_safe = sc_ub * (1.0 + 1e-5) + 1e-5;
                                    if sc_ub_safe > min_target {
                                        let eff_ub = if wi == 0 {
                                            sc_ub_safe
                                        } else {
                                            sc_ub_safe / (1.0 + prefer_eq_rel)
                                        };
                                        if eff_ub > best_eff_ub {
                                            best_eff_ub = eff_ub;
                                        }
                                    }
                                }
                                if best_eff_ub <= -1e8 || best_eff_ub <= thresh {
                                    continue;
                                }
                            }

                            // 3) Surviving candidate (<5%): AVX-512 SIMD fp_i8 dot + exact eval_multi_score
                            let fp_row = &fp_i8[m * d_fp..(m + 1) * d_fp];
                            let raw_dot = dot_i8_f32_simd(fp_row, sq_fp);
                            let dot_signed = sgn_f * scale_m * raw_dot;
                            if (dot_signed / sq_norm).abs() > intra_corr_max {
                                continue;
                            }

                            let mut best_eff = f64::NEG_INFINITY;
                            for (wi, &w_f32) in weights.iter().take(4).enumerate() {
                                let w_eff = (w_f32 as f64) * sig_m;
                                let denom_var_cs = (sq_norm_sq + w_eff * w_eff + 2.0 * w_eff * dot_signed).max(0.05);
                                let inv_n = 1.0 / denom_var_cs.sqrt();
                                let inv_n2 = inv_n * inv_n;

                                let mu0 = ((s0_a + w_eff * s0_b) * inv_n) / cf;
                                let sd0 = (((q0_a + w_eff * w_eff * q0_b + 2.0 * w_eff * x0) * inv_n2) / cf - mu0 * mu0)
                                    .max(0.0)
                                    .sqrt();
                                let mu2 = if need_s2_mu { ((s2_a + w_eff * s2_b) * inv_n) / cf } else { 0.0 };
                                let sd2 = if need_s2_sd {
                                    (((q2_a + w_eff * w_eff * q2_b + 2.0 * w_eff * x2) * inv_n2) / cf - mu2 * mu2)
                                        .max(0.0)
                                        .sqrt()
                                } else {
                                    1.0
                                };
                                let mu4 = if need_s4_mu { ((s4_a + w_eff * s4_b) * inv_n) / cf } else { 0.0 };
                                let sd4 = if need_s4_sd {
                                    (((q4_a + w_eff * w_eff * q4_b + 2.0 * w_eff * x4) * inv_n2) / cf - mu4 * mu4)
                                        .max(0.0)
                                        .sqrt()
                                } else {
                                    1.0
                                };
                                let mu1 = if need_s13_mu { ((s1_a + w_eff * s1_b) * inv_n) / cf } else { 0.0 };
                                let mu3 = if need_s13_mu { ((s3_a + w_eff * s3_b) * inv_n) / cf } else { 0.0 };

                                let sc_all = eval_multi_score(
                                    mu0, sd0, mu2, sd2, mu4, sd4, mu1, mu3,
                                    ir_ann_sqrt, mu_floor, w_tot5, w_day25, w_daytime, combine_mode, guard_mode,
                                );
                                if sc_all > min_target {
                                    let eff = if wi == 0 { sc_all } else { sc_all / (1.0 + prefer_eq_rel) };
                                    if eff > best_eff {
                                        best_eff = eff;
                                    }
                                }
                            }

                            if best_eff.is_finite() && best_eff > -1e8 {
                                let sc32 = best_eff as f32;
                                if sc32 > raw_best_sc {
                                    raw_best_sc = sc32;
                                    raw_best_m = m as i32;
                                }
                            }
                        }

                        if raw_best_m >= 0 && (local_top.len() < top_k || raw_best_sc >= min_sc) {
                            local_top.push((raw_best_sc, raw_best_m));
                            if local_top.len() > top_k {
                                local_top.sort_unstable_by(|a, b| {
                                    b.0.partial_cmp(&a.0)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                        .then_with(|| a.1.cmp(&b.1))
                                });
                                local_top.truncate(top_k);
                                min_sc = local_top[top_k - 1].0;
                            }
                        }
                    }
                    (local_top, min_sc)
                },
            )
            .map(|(v, _)| v)
            .reduce(Vec::new, |mut acc, mut v| {
                acc.append(&mut v);
                if acc.len() > top_k * 2 {
                    acc.sort_unstable_by(|a, b| {
                        b.0.partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    acc.truncate(top_k);
                }
                acc
            })
    });

    let mut final_w = winners;
    final_w.sort_unstable_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let n_ret = final_w.len().min(top_k);
    for i in 0..n_ret {
        out_top_score[i] = final_w[i].0;
        out_top_idx[i] = final_w[i].1;
    }
    n_ret
}

