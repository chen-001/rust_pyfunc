use super::pool;
use rayon::prelude::*;
use std::cell::RefCell;

pub(crate) const U16_NAN: u16 = 65535;
const SQRT_12: f32 = 3.4641016151377544;

#[inline]
fn f32_order_u32(v: f32) -> u32 {
    let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Branchless, stable 3-pass (11 + 11 + 10-bit) LSB radix sort on `(keys_u32[0..cnt], idxs_u16[0..cnt])`.
/// Bit-for-bit identical tie ordering to 4-pass 8-bit radix sort, ~25-30% faster in L1d.
#[inline]
fn radix_sort_u32_idx(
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
        if c == cnt_u16 {
            triv0 = true;
            break;
        }
        if c != 0 {
            break;
        }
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
        if c == cnt_u16 {
            triv1 = true;
            break;
        }
        if c != 0 {
            break;
        }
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
        if c == cnt_u16 {
            triv2 = true;
            break;
        }
        if c != 0 {
            break;
        }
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
fn dot4_i8_f32_16w(
    fp_row: &[i8],
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
) -> (f64, f64, f64, f64) {
    let n = fp_row.len().min(r0.len()).min(r1.len()).min(r2.len()).min(r3.len());
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let mut a2 = [0.0f32; 16];
    let mut a3 = [0.0f32; 16];
    let n16 = n & !15;
    let fp_s = &fp_row[..n];
    let r0_s = &r0[..n];
    let r1_s = &r1[..n];
    let r2_s = &r2[..n];
    let r3_s = &r3[..n];
    for ((((fc, c0), c1), c2), c3) in fp_s[..n16]
        .chunks_exact(16)
        .zip(r0_s[..n16].chunks_exact(16))
        .zip(r1_s[..n16].chunks_exact(16))
        .zip(r2_s[..n16].chunks_exact(16))
        .zip(r3_s[..n16].chunks_exact(16))
    {
        for j in 0..16 {
            let fv = fc[j] as f32;
            a0[j] += c0[j] * fv;
            a1[j] += c1[j] * fv;
            a2[j] += c2[j] * fv;
            a3[j] += c3[j] * fv;
        }
    }
    let (mut d0, mut d1, mut d2, mut d3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for j in 0..16 {
        d0 += a0[j] as f64;
        d1 += a1[j] as f64;
        d2 += a2[j] as f64;
        d3 += a3[j] as f64;
    }
    for k in n16..n {
        let fv = fp_s[k] as f32;
        d0 += (r0_s[k] * fv) as f64;
        d1 += (r1_s[k] * fv) as f64;
        d2 += (r2_s[k] * fv) as f64;
        d3 += (r3_s[k] * fv) as f64;
    }
    (d0, d1, d2, d3)
}

#[inline]
fn dot4_f32_16w(
    x: &[f32],
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
) -> (f32, f32, f32, f32) {
    let n = x.len().min(q0.len()).min(q1.len()).min(q2.len()).min(q3.len());
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let mut a2 = [0.0f32; 16];
    let mut a3 = [0.0f32; 16];
    let n16 = n & !15;
    let x_s = &x[..n];
    let q0_s = &q0[..n];
    let q1_s = &q1[..n];
    let q2_s = &q2[..n];
    let q3_s = &q3[..n];
    for ((((xc, c0), c1), c2), c3) in x_s[..n16]
        .chunks_exact(16)
        .zip(q0_s[..n16].chunks_exact(16))
        .zip(q1_s[..n16].chunks_exact(16))
        .zip(q2_s[..n16].chunks_exact(16))
        .zip(q3_s[..n16].chunks_exact(16))
    {
        for j in 0..16 {
            let rv = xc[j];
            a0[j] += rv * c0[j];
            a1[j] += rv * c1[j];
            a2[j] += rv * c2[j];
            a3[j] += rv * c3[j];
        }
    }
    let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for j in 0..16 {
        d0 += a0[j];
        d1 += a1[j];
        d2 += a2[j];
        d3 += a3[j];
    }
    for i in n16..n {
        let rv = x_s[i];
        d0 += rv * q0_s[i];
        d1 += rv * q1_s[i];
        d2 += rv * q2_s[i];
        d3 += rv * q3_s[i];
    }
    (d0, d1, d2, d3)
}

#[inline]
fn dot3_f32_16w(x: &[f32], q0: &[f32], q1: &[f32], q2: &[f32]) -> (f32, f32, f32) {
    let n = x.len().min(q0.len()).min(q1.len()).min(q2.len());
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let mut a2 = [0.0f32; 16];
    let n16 = n & !15;
    let x_s = &x[..n];
    let q0_s = &q0[..n];
    let q1_s = &q1[..n];
    let q2_s = &q2[..n];
    for (((xc, c0), c1), c2) in x_s[..n16]
        .chunks_exact(16)
        .zip(q0_s[..n16].chunks_exact(16))
        .zip(q1_s[..n16].chunks_exact(16))
        .zip(q2_s[..n16].chunks_exact(16))
    {
        for j in 0..16 {
            let rv = xc[j];
            a0[j] += rv * c0[j];
            a1[j] += rv * c1[j];
            a2[j] += rv * c2[j];
        }
    }
    let (mut d0, mut d1, mut d2) = (0.0f32, 0.0f32, 0.0f32);
    for j in 0..16 {
        d0 += a0[j];
        d1 += a1[j];
        d2 += a2[j];
    }
    for i in n16..n {
        let rv = x_s[i];
        d0 += rv * q0_s[i];
        d1 += rv * q1_s[i];
        d2 += rv * q2_s[i];
    }
    (d0, d1, d2)
}

#[inline]
fn dot1_f32_16w(x: &[f32], q0: &[f32]) -> f32 {
    let n = x.len().min(q0.len());
    let mut a0 = [0.0f32; 16];
    let n16 = n & !15;
    let x_s = &x[..n];
    let q0_s = &q0[..n];
    for (xc, c0) in x_s[..n16].chunks_exact(16).zip(q0_s[..n16].chunks_exact(16)) {
        for j in 0..16 {
            a0[j] += xc[j] * c0[j];
        }
    }
    let mut d0 = 0.0f32;
    for j in 0..16 {
        d0 += a0[j];
    }
    for i in n16..n {
        d0 += x_s[i] * q0_s[i];
    }
    d0
}

#[inline]
fn sub4_f32_16w(
    e: &mut [f32],
    c0_b: f32,
    c1_b: f32,
    c2_b: f32,
    c3_b: f32,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
) {
    let n = e.len().min(q0.len()).min(q1.len()).min(q2.len()).min(q3.len());
    let n16 = n & !15;
    let e_s = &mut e[..n];
    let q0_s = &q0[..n];
    let q1_s = &q1[..n];
    let q2_s = &q2[..n];
    let q3_s = &q3[..n];
    for ((((ec, s0), s1), s2), s3) in e_s[..n16]
        .chunks_exact_mut(16)
        .zip(q0_s[..n16].chunks_exact(16))
        .zip(q1_s[..n16].chunks_exact(16))
        .zip(q2_s[..n16].chunks_exact(16))
        .zip(q3_s[..n16].chunks_exact(16))
    {
        for j in 0..16 {
            ec[j] -= c0_b * s0[j] + c1_b * s1[j] + c2_b * s2[j] + c3_b * s3[j];
        }
    }
    for i in n16..n {
        e_s[i] -= c0_b * q0_s[i] + c1_b * q1_s[i] + c2_b * q2_s[i] + c3_b * q3_s[i];
    }
}

#[inline]
fn sub3_f32_16w(
    e: &mut [f32],
    c0_b: f32,
    c1_b: f32,
    c2_b: f32,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
) {
    let n = e.len().min(q0.len()).min(q1.len()).min(q2.len());
    let n16 = n & !15;
    let e_s = &mut e[..n];
    let q0_s = &q0[..n];
    let q1_s = &q1[..n];
    let q2_s = &q2[..n];
    for (((ec, s0), s1), s2) in e_s[..n16]
        .chunks_exact_mut(16)
        .zip(q0_s[..n16].chunks_exact(16))
        .zip(q1_s[..n16].chunks_exact(16))
        .zip(q2_s[..n16].chunks_exact(16))
    {
        for j in 0..16 {
            ec[j] -= c0_b * s0[j] + c1_b * s1[j] + c2_b * s2[j];
        }
    }
    for i in n16..n {
        e_s[i] -= c0_b * q0_s[i] + c1_b * q1_s[i] + c2_b * q2_s[i];
    }
}

#[inline]
fn sub1_f32_16w(e: &mut [f32], c0_b: f32, q0: &[f32]) {
    let n = e.len().min(q0.len());
    let n16 = n & !15;
    let e_s = &mut e[..n];
    let q0_s = &q0[..n];
    for (ec, s0) in e_s[..n16].chunks_exact_mut(16).zip(q0_s[..n16].chunks_exact(16)) {
        for j in 0..16 {
            ec[j] -= c0_b * s0[j];
        }
    }
    for i in n16..n {
        e_s[i] -= c0_b * q0_s[i];
    }
}

pub(crate) struct SfThreadScratch {
    pub(crate) k_u32: Vec<u32>,
    pub(crate) s_u16: Vec<u16>,
    pub(crate) tmp_k: Vec<u32>,
    pub(crate) tmp_i: Vec<u16>,
    pub(crate) fin_buf: Vec<u32>,
    pub(crate) fold_vals: Vec<f32>,
    pub(crate) raw_mat_tl: Vec<f32>,
    pub(crate) raw_u16_tl: Vec<u16>,
    pub(crate) fold_u16_tl: Vec<u16>,
    pub(crate) dec_scratch: Vec<u8>,
    pub(crate) shuf_scratch: Vec<u8>,
    win_ring_rk: Vec<f32>,
    win_ring_pct: Vec<f32>,
    faces_day: Vec<f32>,
    cnt5: Vec<u16>,
    cnt10: Vec<u16>,
    cnt20: Vec<u16>,
    sum5: Vec<f64>,
    sum10: Vec<f64>,
    sum20: Vec<f64>,
    sq5: Vec<f64>,
    sq10: Vec<f64>,
    sq20: Vec<f64>,
    max5: Vec<f32>,
    max10: Vec<f32>,
    max20: Vec<f32>,
    min5: Vec<f32>,
    min10: Vec<f32>,
    min20: Vec<f32>,
    cnt_t: [Vec<u16>; 3],
    sum_t: [Vec<f64>; 3],
    sq_t: [Vec<f64>; 3],
    max_t: [Vec<f32>; 3],
    min_t: [Vec<f32>; 3],
    minp_t: [Vec<u16>; 3],
    rk_f32: Vec<f32>,
    e10_f32: Vec<f32>,
    ec2_f32: Vec<f32>,
    proj_c: Vec<f32>,
    fp_b10_acc: Vec<Vec<f32>>,
    fp_c2_acc: Vec<Vec<f32>>,
    sig_b10_sum: [f64; 50],
    sig_c2_sum: [f64; 50],
    // Compact per-day active-stock buffers (reused across k_block in dual_ptrs & neutralize_block)
    act_s: Vec<u16>,
    q_cmp: Vec<f32>,
    ret_cmp: Vec<f32>,
    base_sum_cmp: Vec<f32>,
    base_w2_cmp: Vec<f32>,
    base_cnt_cmp: Vec<u16>,
    // Filter scratch
    filter_comb: Vec<f32>,
    filter_mask: Vec<u8>,
    // Backtest scratch
    bt_sig: Vec<f32>,
    bt_ret: Vec<f32>,
    bt_fut: Vec<f32>,
    bt_rk: Vec<f64>,
    bt_gsum: Vec<f64>,
    bt_gcnt: Vec<usize>,
}

impl SfThreadScratch {
    fn new() -> Self {
        Self {
            k_u32: Vec::new(),
            s_u16: Vec::new(),
            tmp_k: Vec::new(),
            tmp_i: Vec::new(),
            fin_buf: Vec::new(),
            fold_vals: Vec::new(),
            raw_mat_tl: Vec::new(),
            raw_u16_tl: Vec::new(),
            fold_u16_tl: Vec::new(),
            dec_scratch: Vec::new(),
            shuf_scratch: Vec::new(),
            win_ring_rk: Vec::new(),
            win_ring_pct: Vec::new(),
            faces_day: Vec::new(),
            cnt5: Vec::new(),
            cnt10: Vec::new(),
            cnt20: Vec::new(),
            sum5: Vec::new(),
            sum10: Vec::new(),
            sum20: Vec::new(),
            sq5: Vec::new(),
            sq10: Vec::new(),
            sq20: Vec::new(),
            max5: Vec::new(),
            max10: Vec::new(),
            max20: Vec::new(),
            min5: Vec::new(),
            min10: Vec::new(),
            min20: Vec::new(),
            cnt_t: [Vec::new(), Vec::new(), Vec::new()],
            sum_t: [Vec::new(), Vec::new(), Vec::new()],
            sq_t: [Vec::new(), Vec::new(), Vec::new()],
            max_t: [Vec::new(), Vec::new(), Vec::new()],
            min_t: [Vec::new(), Vec::new(), Vec::new()],
            minp_t: [Vec::new(), Vec::new(), Vec::new()],
            rk_f32: Vec::new(),
            e10_f32: Vec::new(),
            ec2_f32: Vec::new(),
            proj_c: Vec::new(),
            fp_b10_acc: Vec::new(),
            fp_c2_acc: Vec::new(),
            sig_b10_sum: [0.0; 50],
            sig_c2_sum: [0.0; 50],
            act_s: Vec::new(),
            q_cmp: Vec::new(),
            ret_cmp: Vec::new(),
            base_sum_cmp: Vec::new(),
            base_w2_cmp: Vec::new(),
            base_cnt_cmp: Vec::new(),
            filter_comb: Vec::new(),
            filter_mask: Vec::new(),
            bt_sig: Vec::new(),
            bt_ret: Vec::new(),
            bt_fut: Vec::new(),
            bt_rk: Vec::new(),
            bt_gsum: Vec::new(),
            bt_gcnt: Vec::new(),
        }
    }

    pub(crate) fn ensure_matrix_tl(&mut self, tn: usize) {
        if self.raw_mat_tl.len() < tn {
            self.raw_mat_tl.resize(tn, f32::NAN);
            self.raw_u16_tl.resize(tn, U16_NAN);
            self.fold_u16_tl.resize(tn, U16_NAN);
        }
    }

    pub(crate) fn ensure(&mut self, n_stocks: usize, n_basis_c2: usize, d_fp: usize) {
        if self.fold_vals.len() < n_stocks {
            self.k_u32.resize(n_stocks, 0);
            self.s_u16.resize(n_stocks, 0);
            self.tmp_k.resize(n_stocks, 0);
            self.tmp_i.resize(n_stocks, 0);
            self.fin_buf.reserve(n_stocks.saturating_sub(self.fin_buf.capacity()));
            self.fold_vals.resize(n_stocks, f32::NAN);
            self.win_ring_rk.resize(40 * n_stocks, f32::NAN);
            self.win_ring_pct.resize(40 * n_stocks, f32::NAN);
            self.faces_day.resize(25 * n_stocks, f32::NAN);
            self.cnt5.resize(n_stocks, 0);
            self.cnt10.resize(n_stocks, 0);
            self.cnt20.resize(n_stocks, 0);
            self.sum5.resize(n_stocks, 0.0);
            self.sum10.resize(n_stocks, 0.0);
            self.sum20.resize(n_stocks, 0.0);
            self.sq5.resize(n_stocks, 0.0);
            self.sq10.resize(n_stocks, 0.0);
            self.sq20.resize(n_stocks, 0.0);
            self.max5.resize(n_stocks, f32::NEG_INFINITY);
            self.max10.resize(n_stocks, f32::NEG_INFINITY);
            self.max20.resize(n_stocks, f32::NEG_INFINITY);
            self.min5.resize(n_stocks, f32::INFINITY);
            self.min10.resize(n_stocks, f32::INFINITY);
            self.min20.resize(n_stocks, f32::INFINITY);
            for h in 0..3 {
                self.cnt_t[h].resize(n_stocks, 0);
                self.sum_t[h].resize(n_stocks, 0.0);
                self.sq_t[h].resize(n_stocks, 0.0);
                self.max_t[h].resize(n_stocks, f32::NEG_INFINITY);
                self.min_t[h].resize(n_stocks, f32::INFINITY);
                self.minp_t[h].resize(n_stocks, 2);
            }
            self.rk_f32.resize(n_stocks, 0.0);
            self.e10_f32.resize(n_stocks, 0.0);
            self.ec2_f32.resize(n_stocks, 0.0);
        }
        if self.proj_c.len() < n_basis_c2 {
            self.proj_c.resize(n_basis_c2, 0.0);
        }
        if d_fp > 0 && (self.fp_b10_acc.len() < 50 || self.fp_b10_acc[0].len() < d_fp) {
            self.fp_b10_acc = vec![vec![0.0f32; d_fp]; 50];
            self.fp_c2_acc = vec![vec![0.0f32; d_fp]; 50];
        }
    }

    fn ensure_compact(&mut self, n_stocks: usize, n_basis: usize, need_base: bool) {
        if self.act_s.len() < n_stocks {
            self.act_s.resize(n_stocks, 0);
            self.ret_cmp.resize(n_stocks, 0.0);
        }
        if need_base && self.base_sum_cmp.len() < n_stocks {
            self.base_sum_cmp.resize(n_stocks, 0.0);
            self.base_w2_cmp.resize(n_stocks, 0.0);
            self.base_cnt_cmp.resize(n_stocks, 0);
        }
        let need_q = n_basis * n_stocks;
        if self.q_cmp.len() < need_q {
            self.q_cmp.resize(need_q, 0.0);
        }
    }

    fn ensure_filter(&mut self, n_t: usize) {
        if self.filter_comb.len() < n_t {
            self.filter_comb.resize(n_t, 0.0);
            self.filter_mask.resize(n_t, 0);
        }
    }

    fn ensure_bt(&mut self, n_stocks: usize, portf_num: usize) {
        if self.k_u32.len() < n_stocks {
            self.k_u32.resize(n_stocks, 0);
            self.s_u16.resize(n_stocks, 0);
            self.tmp_k.resize(n_stocks, 0);
            self.tmp_i.resize(n_stocks, 0);
        }
        if self.bt_rk.len() < n_stocks {
            self.bt_rk.resize(n_stocks, 0.0);
        }
        if self.bt_sig.capacity() < n_stocks {
            self.bt_sig.reserve(n_stocks - self.bt_sig.capacity());
            self.bt_ret.reserve(n_stocks - self.bt_ret.capacity());
            self.bt_fut.reserve(n_stocks - self.bt_fut.capacity());
        }
        if self.bt_gsum.len() < portf_num {
            self.bt_gsum.resize(portf_num, 0.0);
            self.bt_gcnt.resize(portf_num, 0);
        }
    }
}

thread_local! {
    pub(crate) static SF_SCRATCH: RefCell<SfThreadScratch> = RefCell::new(SfThreadScratch::new());
}

#[inline]
pub(crate) fn rank_slice_to_u16_radix(
    vals: &[f32],
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    out_u16: &mut [u16],
) {
    let n = vals.len();
    let mut cnt = 0usize;
    for s in 0..n {
        out_u16[s] = U16_NAN;
        let v = vals[s];
        if v.is_finite() {
            k_u32[cnt] = f32_order_u32(v);
            s_u16[cnt] = s as u16;
            cnt += 1;
        }
    }
    if cnt < 10 {
        return;
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, cnt);
    let mut i = 0usize;
    while i < cnt {
        let hi0 = k_u32[i];
        let mut j = i + 1;
        while j < cnt && k_u32[j] == hi0 {
            j += 1;
        }
        let two_rk = (i + 1 + j).min(65534) as u16;
        for p in i..j {
            out_u16[s_u16[p] as usize] = two_rk;
        }
        i = j;
    }
}

#[inline]
pub(crate) fn rank_raw_mat_into_u16(
    raw_mat: &[f32],
    t_len: usize,
    n_stocks: usize,
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    fold_vals: &mut [f32],
    raw_u16_out: &mut [u16],
    fold_u16_out: &mut [u16],
) {
    for t in 0..t_len {
        let off = t * n_stocks;
        let r_row = &raw_mat[off..off + n_stocks];
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for s in 0..n_stocks {
            let v = r_row[s];
            if v.is_finite() {
                sum += v as f64;
                cnt += 1;
            }
        }
        if cnt >= 10 {
            let mean = (sum / (cnt as f64)) as f32;
            for s in 0..n_stocks {
                let v = r_row[s];
                fold_vals[s] = if v.is_finite() { (v - mean).abs() } else { f32::NAN };
            }
            rank_slice_to_u16_radix(
                r_row,
                k_u32,
                s_u16,
                tmp_k,
                tmp_i,
                &mut raw_u16_out[off..off + n_stocks],
            );
            rank_slice_to_u16_radix(
                &fold_vals[..n_stocks],
                k_u32,
                s_u16,
                tmp_k,
                tmp_i,
                &mut fold_u16_out[off..off + n_stocks],
            );
        } else {
            raw_u16_out[off..off + n_stocks].fill(U16_NAN);
            fold_u16_out[off..off + n_stocks].fill(U16_NAN);
        }
    }
}

#[inline]
fn load_u16_day_into_rings(
    u_src: &[u16],
    n_stocks: usize,
    r_rk: &mut [f32],
    r_pct: &mut [f32],
) {
    let mut cnt = 0usize;
    for s in 0..n_stocks {
        if u_src[s] != U16_NAN {
            cnt += 1;
        }
    }
    if cnt < 10 {
        r_rk[..n_stocks].fill(f32::NAN);
        r_pct[..n_stocks].fill(f32::NAN);
        return;
    }
    let inv_cnt = 1.0f32 / (cnt as f32);
    for s in 0..n_stocks {
        let code = u_src[s];
        if code == U16_NAN {
            r_rk[s] = f32::NAN;
            r_pct[s] = f32::NAN;
        } else {
            let avg_rk = (code as f32) * 0.5f32;
            r_rk[s] = avg_rk;
            r_pct[s] = (avg_rk - 0.5f32) * inv_cnt;
        }
    }
}

fn compute_25_faces_at_t(
    t_row: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    sc: &mut SfThreadScratch,
) {
    let tn = t_len * n_stocks;
    let max_lag = (t_row + 1).min(40);
    let cur_rk = &sc.win_ring_rk[(t_row % 40) * n_stocks..(t_row % 40 + 1) * n_stocks];
    sc.faces_day[0..n_stocks].copy_from_slice(cur_rk);

    sc.cnt20[..n_stocks].fill(0);
    sc.sum20[..n_stocks].fill(0.0);
    sc.sq20[..n_stocks].fill(0.0);
    sc.max20[..n_stocks].fill(f32::NEG_INFINITY);
    sc.min20[..n_stocks].fill(f32::INFINITY);

    let w15_row = &win_len_turn[t_row * n_stocks..(t_row + 1) * n_stocks];
    let w30_row = &win_len_turn[tn + t_row * n_stocks..tn + (t_row + 1) * n_stocks];
    let w60_row = &win_len_turn[2 * tn + t_row * n_stocks..2 * tn + (t_row + 1) * n_stocks];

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
        let row_rk = &sc.win_ring_rk[r_slot * n_stocks..(r_slot + 1) * n_stocks];
        let row_pct = &sc.win_ring_pct[r_slot * n_stocks..(r_slot + 1) * n_stocks];

        if lag < 20 {
            for s in 0..n_stocks {
                let v = row_rk[s];
                if v.is_finite() {
                    let vf = v as f64;
                    sc.cnt20[s] += 1;
                    sc.sum20[s] += vf;
                    sc.sq20[s] += vf * vf;
                    if v > sc.max20[s] {
                        sc.max20[s] = v;
                    }
                    if v < sc.min20[s] {
                        sc.min20[s] = v;
                    }
                }
            }
            if lag == 4 {
                sc.cnt5[..n_stocks].copy_from_slice(&sc.cnt20[..n_stocks]);
                sc.sum5[..n_stocks].copy_from_slice(&sc.sum20[..n_stocks]);
                sc.sq5[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
                sc.max5[..n_stocks].copy_from_slice(&sc.max20[..n_stocks]);
                sc.min5[..n_stocks].copy_from_slice(&sc.min20[..n_stocks]);
            } else if lag == 9 {
                sc.cnt10[..n_stocks].copy_from_slice(&sc.cnt20[..n_stocks]);
                sc.sum10[..n_stocks].copy_from_slice(&sc.sum20[..n_stocks]);
                sc.sq10[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
                sc.max10[..n_stocks].copy_from_slice(&sc.max20[..n_stocks]);
                sc.min10[..n_stocks].copy_from_slice(&sc.min20[..n_stocks]);
            }
        }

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
        sc.cnt5[..n_stocks].copy_from_slice(&sc.cnt20[..n_stocks]);
        sc.sum5[..n_stocks].copy_from_slice(&sc.sum20[..n_stocks]);
        sc.sq5[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
        sc.max5[..n_stocks].copy_from_slice(&sc.max20[..n_stocks]);
        sc.min5[..n_stocks].copy_from_slice(&sc.min20[..n_stocks]);
    }
    if max_lag <= 9 {
        sc.cnt10[..n_stocks].copy_from_slice(&sc.cnt20[..n_stocks]);
        sc.sum10[..n_stocks].copy_from_slice(&sc.sum20[..n_stocks]);
        sc.sq10[..n_stocks].copy_from_slice(&sc.sq20[..n_stocks]);
        sc.max10[..n_stocks].copy_from_slice(&sc.max20[..n_stocks]);
        sc.min10[..n_stocks].copy_from_slice(&sc.min20[..n_stocks]);
    }

    #[inline]
    fn write_4_fixed(
        cnt: &[u16],
        sum: &[f64],
        sq: &[f64],
        mx: &[f32],
        mn: &[f32],
        min_p: usize,
        n_stocks: usize,
        out4: &mut [f32],
    ) {
        let (o_mean, r1) = out4.split_at_mut(n_stocks);
        let (o_max, r2) = r1.split_at_mut(n_stocks);
        let (o_min, o_std) = r2.split_at_mut(n_stocks);
        for s in 0..n_stocks {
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
    fn write_4_turn(
        cnt: &[u16],
        sum: &[f64],
        sq: &[f64],
        mx: &[f32],
        mn: &[f32],
        min_p_arr: &[u16],
        n_stocks: usize,
        out4: &mut [f32],
    ) {
        let (o_mean, r1) = out4.split_at_mut(n_stocks);
        let (o_max, r2) = r1.split_at_mut(n_stocks);
        let (o_min, o_std) = r2.split_at_mut(n_stocks);
        for s in 0..n_stocks {
            let c = cnt[s] as usize;
            if c >= (min_p_arr[s] as usize) {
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

    write_4_fixed(&sc.cnt5, &sc.sum5, &sc.sq5, &sc.max5, &sc.min5, 2, n_stocks, &mut sc.faces_day[n_stocks..5 * n_stocks]);
    write_4_fixed(&sc.cnt10, &sc.sum10, &sc.sq10, &sc.max10, &sc.min10, 5, n_stocks, &mut sc.faces_day[5 * n_stocks..9 * n_stocks]);
    write_4_fixed(&sc.cnt20, &sc.sum20, &sc.sq20, &sc.max20, &sc.min20, 10, n_stocks, &mut sc.faces_day[9 * n_stocks..13 * n_stocks]);
    for h in 0..3 {
        let base = (13 + h * 4) * n_stocks;
        write_4_turn(&sc.cnt_t[h], &sc.sum_t[h], &sc.sq_t[h], &sc.max_t[h], &sc.min_t[h], &sc.minp_t[h], n_stocks, &mut sc.faces_day[base..base + 4 * n_stocks]);
    }
}

#[inline(always)]
fn fetch_slot_day<'a>(buf: &'a [f32], day_map: Option<&[i32]>, day_t: usize, n_stocks: usize) -> &'a [f32] {
    let slot = match day_map {
        Some(m) => m[day_t] as usize,
        None => day_t % 40,
    };
    &buf[slot * n_stocks..(slot + 1) * n_stocks]
}

/// Stat-specialized single-slot evaluator (`slot_id in 0..25`), computing ONLY the requested
/// statistic (mean / max / min / std) from either a 40-day ring (`day_map == None`) or a
/// pre-decoded day-union buffer (`day_map == Some(map)`).
fn compute_single_slot_from_buf(
    slot_id: usize,
    t_row: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    src_buf: &[f32],
    day_map: Option<&[i32]>,
    cnt_buf: &mut [u16],
    sum_buf: &mut [f64],
    sq_buf: &mut [f64],
    max_buf: &mut [f32],
    min_buf: &mut [f32],
    out: &mut [f32],
) {
    if slot_id == 0 {
        let cur_rk = fetch_slot_day(src_buf, day_map, t_row, n_stocks);
        out[..n_stocks].copy_from_slice(cur_rk);
        return;
    }
    if slot_id < 13 {
        let grp = (slot_id - 1) / 4;
        let stat = (slot_id - 1) % 4;
        let (w, min_p) = match grp {
            0 => (5usize, 2usize),
            1 => (10usize, 5usize),
            _ => (20usize, 10usize),
        };
        let max_lag = (t_row + 1).min(w);
        cnt_buf[..n_stocks].fill(0);
        match stat {
            0 => {
                // mean only
                sum_buf[..n_stocks].fill(0.0);
                for lag in 0..max_lag {
                    let row_rk = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                    for s in 0..n_stocks {
                        let v = row_rk[s];
                        if v.is_finite() {
                            cnt_buf[s] += 1;
                            sum_buf[s] += v as f64;
                        }
                    }
                }
                for s in 0..n_stocks {
                    let c = cnt_buf[s] as usize;
                    out[s] = if c >= min_p {
                        (sum_buf[s] / (c as f64)) as f32
                    } else {
                        f32::NAN
                    };
                }
            }
            1 => {
                // max only
                max_buf[..n_stocks].fill(f32::NEG_INFINITY);
                for lag in 0..max_lag {
                    let row_rk = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                    for s in 0..n_stocks {
                        let v = row_rk[s];
                        if v.is_finite() {
                            cnt_buf[s] += 1;
                            if v > max_buf[s] {
                                max_buf[s] = v;
                            }
                        }
                    }
                }
                for s in 0..n_stocks {
                    out[s] = if (cnt_buf[s] as usize) >= min_p {
                        max_buf[s]
                    } else {
                        f32::NAN
                    };
                }
            }
            2 => {
                // min only
                min_buf[..n_stocks].fill(f32::INFINITY);
                for lag in 0..max_lag {
                    let row_rk = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                    for s in 0..n_stocks {
                        let v = row_rk[s];
                        if v.is_finite() {
                            cnt_buf[s] += 1;
                            if v < min_buf[s] {
                                min_buf[s] = v;
                            }
                        }
                    }
                }
                for s in 0..n_stocks {
                    out[s] = if (cnt_buf[s] as usize) >= min_p {
                        min_buf[s]
                    } else {
                        f32::NAN
                    };
                }
            }
            _ => {
                // std only
                sum_buf[..n_stocks].fill(0.0);
                sq_buf[..n_stocks].fill(0.0);
                for lag in 0..max_lag {
                    let row_rk = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                    for s in 0..n_stocks {
                        let v = row_rk[s];
                        if v.is_finite() {
                            let vf = v as f64;
                            cnt_buf[s] += 1;
                            sum_buf[s] += vf;
                            sq_buf[s] += vf * vf;
                        }
                    }
                }
                for s in 0..n_stocks {
                    let c = cnt_buf[s] as usize;
                    out[s] = if c >= min_p && c > 1 {
                        let cf = c as f64;
                        let var = ((sq_buf[s] - (sum_buf[s] * sum_buf[s]) / cf) / ((c - 1) as f64)).max(0.0);
                        var.sqrt() as f32
                    } else {
                        f32::NAN
                    };
                }
            }
        }
        return;
    }

    let h = (slot_id - 13) / 4;
    let stat = (slot_id - 13) % 4;
    let tn = t_len * n_stocks;
    let max_lag = (t_row + 1).min(40);
    let w_row = &win_len_turn[h * tn + t_row * n_stocks..h * tn + (t_row + 1) * n_stocks];
    let mut max_w = 0u8;
    for &wv in w_row {
        if wv > max_w {
            max_w = wv;
        }
    }
    let eff_max_lag = max_lag.min(max_w as usize);

    cnt_buf[..n_stocks].fill(0);
    match stat {
        0 => {
            // mean only
            sum_buf[..n_stocks].fill(0.0);
            for lag in 0..eff_max_lag {
                let row_pct = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    if lag_u8 < w_row[s] {
                        let v = row_pct[s];
                        if v.is_finite() {
                            cnt_buf[s] += 1;
                            sum_buf[s] += v as f64;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let min_p = ((w_row[s] as usize) / 2).max(2);
                let c = cnt_buf[s] as usize;
                out[s] = if c >= min_p {
                    (sum_buf[s] / (c as f64)) as f32
                } else {
                    f32::NAN
                };
            }
        }
        1 => {
            // max only
            max_buf[..n_stocks].fill(f32::NEG_INFINITY);
            for lag in 0..eff_max_lag {
                let row_pct = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    if lag_u8 < w_row[s] {
                        let v = row_pct[s];
                        if v.is_finite() {
                            cnt_buf[s] += 1;
                            if v > max_buf[s] {
                                max_buf[s] = v;
                            }
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let min_p = ((w_row[s] as usize) / 2).max(2);
                out[s] = if (cnt_buf[s] as usize) >= min_p {
                    max_buf[s]
                } else {
                    f32::NAN
                };
            }
        }
        2 => {
            // min only
            min_buf[..n_stocks].fill(f32::INFINITY);
            for lag in 0..eff_max_lag {
                let row_pct = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    if lag_u8 < w_row[s] {
                        let v = row_pct[s];
                        if v.is_finite() {
                            cnt_buf[s] += 1;
                            if v < min_buf[s] {
                                min_buf[s] = v;
                            }
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let min_p = ((w_row[s] as usize) / 2).max(2);
                out[s] = if (cnt_buf[s] as usize) >= min_p {
                    min_buf[s]
                } else {
                    f32::NAN
                };
            }
        }
        _ => {
            // std only
            sum_buf[..n_stocks].fill(0.0);
            sq_buf[..n_stocks].fill(0.0);
            for lag in 0..eff_max_lag {
                let row_pct = fetch_slot_day(src_buf, day_map, t_row - lag, n_stocks);
                let lag_u8 = lag as u8;
                for s in 0..n_stocks {
                    if lag_u8 < w_row[s] {
                        let v = row_pct[s];
                        if v.is_finite() {
                            let vf = v as f64;
                            cnt_buf[s] += 1;
                            sum_buf[s] += vf;
                            sq_buf[s] += vf * vf;
                        }
                    }
                }
            }
            for s in 0..n_stocks {
                let min_p = ((w_row[s] as usize) / 2).max(2);
                let c = cnt_buf[s] as usize;
                out[s] = if c >= min_p && c > 1 {
                    let cf = c as f64;
                    let var = ((sq_buf[s] - (sum_buf[s] * sum_buf[s]) / cf) / ((c - 1) as f64)).max(0.0);
                    var.sqrt() as f32
                } else {
                    f32::NAN
                };
            }
        }
    }
}

fn compute_single_slot_at_t(
    slot_id: usize,
    t_row: usize,
    n_stocks: usize,
    t_len: usize,
    win_len_turn: &[u8],
    sc: &mut SfThreadScratch,
) {
    let src_buf = if slot_id < 13 {
        &sc.win_ring_rk[..]
    } else {
        &sc.win_ring_pct[..]
    };
    compute_single_slot_from_buf(
        slot_id,
        t_row,
        n_stocks,
        t_len,
        win_len_turn,
        src_buf,
        None,
        &mut sc.cnt20,
        &mut sc.sum20,
        &mut sc.sq20,
        &mut sc.max20,
        &mut sc.min20,
        &mut sc.faces_day[0..n_stocks],
    );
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
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, cnt);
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
fn neutralize_and_spearman_row(
    f_row: &[f32],
    ev_row: &[u8],
    q_day: &[f32],
    n_basis: usize,
    ret_ord_row: &[f32],
    n_stocks: usize,
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    fin_buf: &mut Vec<u32>,
    rk_f32: &mut [f32],
    e_f32: &mut [f32],
    proj_c: &mut [f32],
    mut z_out_opt: Option<(&mut [f32], f32)>,
) -> (f32, f32) {
    fin_buf.clear();
    let mut tot_ev = 0usize;
    for s in 0..n_stocks {
        if ev_row[s] != 0 {
            tot_ev += 1;
            let v = f_row[s];
            if v.is_finite() {
                fin_buf.push(f32_order_u32(v));
            }
        }
    }
    if tot_ev < 200 || fin_buf.len() * 2 < tot_ev {
        return (f32::NAN, f32::NAN);
    }
    let med_key = if fin_buf.len() == tot_ev {
        0u32
    } else {
        let mid = fin_buf.len() / 2;
        fin_buf.select_nth_unstable(mid);
        fin_buf[mid]
    };

    let mut cnt = 0usize;
    for s in 0..n_stocks {
        rk_f32[s] = 0.0;
        if ev_row[s] != 0 {
            let v = f_row[s];
            k_u32[cnt] = if v.is_finite() { f32_order_u32(v) } else { med_key };
            s_u16[cnt] = s as u16;
            cnt += 1;
        }
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, cnt);

    for ord_idx in 0..cnt {
        rk_f32[s_u16[ord_idx] as usize] = (ord_idx + 1) as f32;
    }

    let cnt_f = cnt as f64;
    let rk_norm_sq = cnt_f * (cnt_f + 1.0) * (2.0 * cnt_f + 1.0) / 6.0;
    let mean_rk = 0.5 * (cnt_f + 1.0);
    let centered_rk_sq = (rk_norm_sq - cnt_f * mean_rk * mean_rk).max(1e-9);

    let mut proj_sq = 0.0f64;
    for b in 0..n_basis {
        let q_row = &q_day[b * n_stocks..(b + 1) * n_stocks];
        let dot = dot1_f32_16w(&rk_f32[..n_stocks], q_row);
        proj_c[b] = dot;
        proj_sq += (dot as f64) * (dot as f64);
    }
    let resid_sq = rk_norm_sq - proj_sq;
    if resid_sq <= 1e-9 {
        return (f32::NAN, f32::NAN);
    }

    e_f32[..n_stocks].copy_from_slice(&rk_f32[..n_stocks]);
    for b in 0..n_basis {
        let c_b = proj_c[b];
        let q_row = &q_day[b * n_stocks..(b + 1) * n_stocks];
        sub1_f32_16w(&mut e_f32[..n_stocks], c_b, q_row);
    }

    let sigma_ratio = (resid_sq / centered_rk_sq).clamp(0.01, 1.0).sqrt() as f32;
    let std_scale = (cnt_f / resid_sq).sqrt() as f32;

    if let Some((z_out, sign)) = z_out_opt.as_mut() {
        let sc_z = std_scale * (*sign);
        for s in 0..n_stocks {
            z_out[s] = if ev_row[s] != 0 { e_f32[s] * sc_z } else { f32::NAN };
        }
    }

    let mut c2 = 0usize;
    for s in 0..n_stocks {
        if ev_row[s] != 0 {
            k_u32[c2] = f32_order_u32(e_f32[s]);
            s_u16[c2] = s as u16;
            c2 += 1;
        }
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, c2);

    let mean_ord = 0.5f32 * ((cnt - 1) as f32);
    let norm_ord = (cnt_f * (cnt_f * cnt_f - 1.0) / 12.0).sqrt();
    if norm_ord <= 1e-9 {
        return (f32::NAN, f32::NAN);
    }
    let mut dot_sp = 0.0f64;
    for ord_rk in 0..c2 {
        let s = s_u16[ord_rk] as usize;
        let u_x = ((ord_rk as f32) - mean_ord) as f64;
        dot_sp += u_x * (ret_ord_row[s] as f64);
    }
    ((dot_sp / norm_ord) as f32, sigma_ratio)
}

#[inline]
fn neutralize_and_spearman_dual_radix(
    f_row: &[f32],
    ev_row: &[u8],
    q14_day: &[f32],
    n_b10: usize,
    n_c2: usize,
    do_c2_proj: bool,
    do_c2_ic: bool,
    ret_ord_row: &[f32],
    n_stocks: usize,
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    fin_buf: &mut Vec<u32>,
    rk_f32: &mut [f32],
    e10_f32: &mut [f32],
    ec2_f32: &mut [f32],
    proj_c: &mut [f32],
    mut fp_dual_opt: Option<(&[i32], &mut [f32], &mut [f32])>,
) -> (f32, f32, f32, f32) {
    fin_buf.clear();
    let mut tot_ev = 0usize;
    for s in 0..n_stocks {
        if ev_row[s] != 0 {
            tot_ev += 1;
            let v = f_row[s];
            if v.is_finite() {
                fin_buf.push(f32_order_u32(v));
            }
        }
    }
    if tot_ev < 200 || fin_buf.len() * 2 < tot_ev {
        return (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }

    let med_key = if fin_buf.len() == tot_ev {
        0u32
    } else {
        let mid = fin_buf.len() / 2;
        fin_buf.select_nth_unstable(mid);
        fin_buf[mid]
    };

    let mut cnt = 0usize;
    for s in 0..n_stocks {
        rk_f32[s] = 0.0;
        if ev_row[s] != 0 {
            let v = f_row[s];
            k_u32[cnt] = if v.is_finite() { f32_order_u32(v) } else { med_key };
            s_u16[cnt] = s as u16;
            cnt += 1;
        }
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, cnt);

    for ord_idx in 0..cnt {
        rk_f32[s_u16[ord_idx] as usize] = (ord_idx + 1) as f32;
    }

    let cnt_f = cnt as f64;
    let rk_norm_sq = cnt_f * (cnt_f + 1.0) * (2.0 * cnt_f + 1.0) / 6.0;
    let mean_rk = 0.5 * (cnt_f + 1.0);
    let centered_rk_sq = (rk_norm_sq - cnt_f * mean_rk * mean_rk).max(1e-9);

    let mut proj_sq_10 = 0.0f64;
    let mut b = 0usize;
    while b + 4 <= n_b10 {
        let q0 = &q14_day[b * n_stocks..(b + 1) * n_stocks];
        let q1 = &q14_day[(b + 1) * n_stocks..(b + 2) * n_stocks];
        let q2 = &q14_day[(b + 2) * n_stocks..(b + 3) * n_stocks];
        let q3 = &q14_day[(b + 3) * n_stocks..(b + 4) * n_stocks];
        let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for s in 0..n_stocks {
            let rv = rk_f32[s];
            d0 += rv * q0[s];
            d1 += rv * q1[s];
            d2 += rv * q2[s];
            d3 += rv * q3[s];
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
    while b < n_b10 {
        let q_row = &q14_day[b * n_stocks..(b + 1) * n_stocks];
        let mut dot = 0.0f32;
        for s in 0..n_stocks {
            dot += rk_f32[s] * q_row[s];
        }
        proj_c[b] = dot;
        proj_sq_10 += (dot as f64) * (dot as f64);
        b += 1;
    }
    let resid_sq_10 = rk_norm_sq - proj_sq_10;
    if resid_sq_10 <= 1e-9 {
        return (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }

    e10_f32[..n_stocks].copy_from_slice(&rk_f32[..n_stocks]);
    let mut bs = 0usize;
    while bs + 4 <= n_b10 {
        let (c0_b, c1_b, c2_b, c3_b) = (proj_c[bs], proj_c[bs + 1], proj_c[bs + 2], proj_c[bs + 3]);
        let q0 = &q14_day[bs * n_stocks..(bs + 1) * n_stocks];
        let q1 = &q14_day[(bs + 1) * n_stocks..(bs + 2) * n_stocks];
        let q2 = &q14_day[(bs + 2) * n_stocks..(bs + 3) * n_stocks];
        let q3 = &q14_day[(bs + 3) * n_stocks..(bs + 4) * n_stocks];
        for s in 0..n_stocks {
            e10_f32[s] -= c0_b * q0[s] + c1_b * q1[s] + c2_b * q2[s] + c3_b * q3[s];
        }
        bs += 4;
    }
    while bs < n_b10 {
        let c_b = proj_c[bs];
        let q_row = &q14_day[bs * n_stocks..(bs + 1) * n_stocks];
        for s in 0..n_stocks {
            e10_f32[s] -= c_b * q_row[s];
        }
        bs += 1;
    }

    let sig_10 = (resid_sq_10 / centered_rk_sq).clamp(0.01, 1.0).sqrt() as f32;
    let std_10 = (cnt_f / resid_sq_10).sqrt() as f32;

    let mut sig_c2 = f32::NAN;
    let mut std_c2 = 0.0f32;
    let mut c2_valid = false;
    if do_c2_proj {
        let mut proj_sq_c2 = proj_sq_10;
        for b_idx in n_b10..n_c2 {
            let q_row = &q14_day[b_idx * n_stocks..(b_idx + 1) * n_stocks];
            let mut dot = 0.0f32;
            for s in 0..n_stocks {
                dot += rk_f32[s] * q_row[s];
            }
            proj_c[b_idx] = dot;
            proj_sq_c2 += (dot as f64) * (dot as f64);
        }
        let resid_sq_c2 = rk_norm_sq - proj_sq_c2;
        if resid_sq_c2 > 1e-9 {
            ec2_f32[..n_stocks].copy_from_slice(&e10_f32[..n_stocks]);
            for b_idx in n_b10..n_c2 {
                let c_b = proj_c[b_idx];
                let q_row = &q14_day[b_idx * n_stocks..(b_idx + 1) * n_stocks];
                for s in 0..n_stocks {
                    ec2_f32[s] -= c_b * q_row[s];
                }
            }
            sig_c2 = (resid_sq_c2 / centered_rk_sq).clamp(0.01, 1.0).sqrt() as f32;
            std_c2 = (cnt_f / resid_sq_c2).sqrt() as f32;
            c2_valid = true;
        }
    }

    if let Some((fp_cols, dst_10, dst_c2)) = fp_dual_opt.as_mut() {
        for (k_fp, &s_idx) in fp_cols.iter().enumerate() {
            if s_idx >= 0 {
                let s = s_idx as usize;
                if ev_row[s] != 0 {
                    dst_10[k_fp] = e10_f32[s] * std_10;
                    if c2_valid {
                        dst_c2[k_fp] = ec2_f32[s] * std_c2;
                    }
                } else {
                    dst_10[k_fp] = 0.0;
                    if c2_valid {
                        dst_c2[k_fp] = 0.0;
                    }
                }
            } else {
                dst_10[k_fp] = 0.0;
                if c2_valid {
                    dst_c2[k_fp] = 0.0;
                }
            }
        }
    }

    let mean_ord = 0.5f32 * ((cnt - 1) as f32);
    let norm_ord = (cnt_f * (cnt_f * cnt_f - 1.0) / 12.0).sqrt();
    if norm_ord <= 1e-9 {
        return (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }

    let mut c1 = 0usize;
    for s in 0..n_stocks {
        if ev_row[s] != 0 {
            k_u32[c1] = f32_order_u32(e10_f32[s]);
            s_u16[c1] = s as u16;
            c1 += 1;
        }
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, c1);
    let mut dot_10 = 0.0f64;
    for ord_rk in 0..c1 {
        let s = s_u16[ord_rk] as usize;
        dot_10 += ((ord_rk as f32 - mean_ord) as f64) * (ret_ord_row[s] as f64);
    }
    let ic_10 = (dot_10 / norm_ord) as f32;

    let ic_c2 = if do_c2_ic && c2_valid {
        let mut c2 = 0usize;
        for s in 0..n_stocks {
            if ev_row[s] != 0 {
                k_u32[c2] = f32_order_u32(ec2_f32[s]);
                s_u16[c2] = s as u16;
                c2 += 1;
            }
        }
        radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, c2);
        let mut dot_c2 = 0.0f64;
        for ord_rk in 0..c2 {
            let s = s_u16[ord_rk] as usize;
            dot_c2 += ((ord_rk as f32 - mean_ord) as f64) * (ret_ord_row[s] as f64);
        }
        (dot_c2 / norm_ord) as f32
    } else {
        f32::NAN
    };

    (ic_10, ic_c2, sig_10, sig_c2)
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

pub(crate) fn eval_50faces_from_tl_u16(
    sc: &mut SfThreadScratch,
    t_len: usize,
    n_stocks: usize,
    win_len_turn: &[u8],
    n_b10: usize,
    n_c2: usize,
    has_c2: bool,
    g1_rows: &[i32],
    n_g1: usize,
    ev_g1: &[u8],
    q14_g1: &[f32],
    ret1_ord: &[f32],
    g5_from_g1: &[i32],
    n_g5: usize,
    ev_g5: &[u8],
    q14_g5: &[f32],
    ret5_ord: &[f32],
    fp_g1_map: &[i32],
    fp_stock_idx: &[i32],
    n_fp_dates: usize,
    fp_k_per_day: usize,
    ic5_b10_c: &mut [f32],
    mut ic5_c2_opt: Option<&mut [f32]>,
    mut ic1_b10_opt: Option<&mut [f32]>,
    fp10_i8_c: &mut [i8],
    fp10_sc_c: &mut [f32],
    rs10_sc_c: &mut [f32],
    mut fpc2_opt: Option<(&mut [i8], &mut [f32], &mut [f32])>,
    vd5_c: &mut [u16],
    vd1_c: &mut [u16],
) {
    let d_fp = n_fp_dates * fp_k_per_day;
    let has_g1 = ic1_b10_opt.is_some();
    ic5_b10_c.fill(f32::NAN);
    if let Some(s_c2) = ic5_c2_opt.as_deref_mut() {
        s_c2.fill(f32::NAN);
    }
    if let Some(s_g1) = ic1_b10_opt.as_deref_mut() {
        s_g1.fill(f32::NAN);
    }
    fp10_i8_c.fill(0);
    fp10_sc_c.fill(0.0);
    rs10_sc_c.fill(0.95);
    vd5_c.fill(0);
    vd1_c.fill(0);
    sc.sig_b10_sum.fill(0.0);
    sc.sig_c2_sum.fill(0.0);
    for m_loc in 0..50 {
        sc.fp_b10_acc[m_loc][..d_fp].fill(0.0);
        if has_c2 {
            sc.fp_c2_acc[m_loc][..d_fp].fill(0.0);
        }
    }

    for var_id in 0..2usize {
        sc.win_ring_rk[..40 * n_stocks].fill(f32::NAN);
        sc.win_ring_pct[..40 * n_stocks].fill(f32::NAN);

        let mut te1_ptr = 0usize;
        for t in 0..t_len {
            {
                let sc_ref = &mut *sc;
                let r_rk = &mut sc_ref.win_ring_rk[(t % 40) * n_stocks..(t % 40 + 1) * n_stocks];
                let r_pct = &mut sc_ref.win_ring_pct[(t % 40) * n_stocks..(t % 40 + 1) * n_stocks];
                let u_src = if var_id == 0 {
                    &sc_ref.raw_u16_tl[t * n_stocks..(t + 1) * n_stocks]
                } else {
                    &sc_ref.fold_u16_tl[t * n_stocks..(t + 1) * n_stocks]
                };
                load_u16_day_into_rings(u_src, n_stocks, r_rk, r_pct);
            }

            while te1_ptr < n_g1 && (g1_rows[te1_ptr] as usize) == t {
                let te1 = te1_ptr;
                let fp_slot = fp_g1_map[te1];
                let te5_idx = g5_from_g1[te1];
                if !has_g1 && fp_slot < 0 && te5_idx < 0 {
                    te1_ptr += 1;
                    continue;
                }

                compute_25_faces_at_t(t, n_stocks, t_len, win_len_turn, sc);

                let ev1_row = &ev_g1[te1 * n_stocks..(te1 + 1) * n_stocks];
                let q1_day = &q14_g1[te1 * n_c2 * n_stocks..(te1 + 1) * n_c2 * n_stocks];
                let r1_row = &ret1_ord[te1 * n_stocks..(te1 + 1) * n_stocks];
                let do_g1_c2_proj = has_c2 && fp_slot >= 0;

                let sc_ref = &mut *sc;
                for slot_id in 0..25usize {
                    let m_loc = var_id * 25 + slot_id;
                    let f_row = &sc_ref.faces_day[slot_id * n_stocks..(slot_id + 1) * n_stocks];

                    if has_g1 || fp_slot >= 0 {
                        let fp_opt = if fp_slot >= 0 {
                            let fs = fp_slot as usize;
                            let cols = &fp_stock_idx[fs * fp_k_per_day..(fs + 1) * fp_k_per_day];
                            let d10 = &mut sc_ref.fp_b10_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day];
                            let dc2 = &mut sc_ref.fp_c2_acc[m_loc][fs * fp_k_per_day..(fs + 1) * fp_k_per_day];
                            Some((cols, d10, dc2))
                        } else {
                            None
                        };

                        let (ic1_10, _, sig1_10, _) = neutralize_and_spearman_dual_radix(
                            f_row,
                            ev1_row,
                            q1_day,
                            n_b10,
                            n_c2,
                            do_g1_c2_proj,
                            false,
                            r1_row,
                            n_stocks,
                            &mut sc_ref.k_u32,
                            &mut sc_ref.s_u16,
                            &mut sc_ref.tmp_k,
                            &mut sc_ref.tmp_i,
                            &mut sc_ref.fin_buf,
                            &mut sc_ref.rk_f32[..n_stocks],
                            &mut sc_ref.e10_f32[..n_stocks],
                            &mut sc_ref.ec2_f32[..n_stocks],
                            &mut sc_ref.proj_c[..n_c2],
                            fp_opt,
                        );
                        if let Some(s_g1) = ic1_b10_opt.as_deref_mut() {
                            if ic1_10.is_finite() {
                                s_g1[m_loc * n_g1 + te1] = ic1_10;
                                vd1_c[m_loc] = vd1_c[m_loc].saturating_add(1);
                                sc_ref.sig_b10_sum[m_loc] += sig1_10 as f64;
                            }
                        }
                    }

                    if te5_idx >= 0 {
                        let p5 = te5_idx as usize;
                        let ev5_row = &ev_g5[p5 * n_stocks..(p5 + 1) * n_stocks];
                        let q5_day = &q14_g5[p5 * n_c2 * n_stocks..(p5 + 1) * n_c2 * n_stocks];
                        let r5_row = &ret5_ord[p5 * n_stocks..(p5 + 1) * n_stocks];
                        let (ic5_10, ic5_c2, sig5_10, sig5_c2) = neutralize_and_spearman_dual_radix(
                            f_row,
                            ev5_row,
                            q5_day,
                            n_b10,
                            n_c2,
                            has_c2,
                            has_c2,
                            r5_row,
                            n_stocks,
                            &mut sc_ref.k_u32,
                            &mut sc_ref.s_u16,
                            &mut sc_ref.tmp_k,
                            &mut sc_ref.tmp_i,
                            &mut sc_ref.fin_buf,
                            &mut sc_ref.rk_f32[..n_stocks],
                            &mut sc_ref.e10_f32[..n_stocks],
                            &mut sc_ref.ec2_f32[..n_stocks],
                            &mut sc_ref.proj_c[..n_c2],
                            None,
                        );
                        if ic5_10.is_finite() && (!has_c2 || ic5_c2.is_finite()) {
                            ic5_b10_c[m_loc * n_g5 + p5] = ic5_10;
                            if !has_g1 {
                                sc_ref.sig_b10_sum[m_loc] += sig5_10 as f64;
                            }
                            if let Some(s_c2) = ic5_c2_opt.as_deref_mut() {
                                s_c2[m_loc * n_g5 + p5] = ic5_c2;
                                sc_ref.sig_c2_sum[m_loc] += sig5_c2 as f64;
                            }
                            vd5_c[m_loc] = vd5_c[m_loc].saturating_add(1);
                        }
                    }
                }
                te1_ptr += 1;
            }
        }
    }

    for m_loc in 0..50usize {
        let vd_ref = if has_g1 { vd1_c[m_loc] as usize } else { vd5_c[m_loc] as usize };
        if vd_ref > 0 {
            rs10_sc_c[m_loc] = (sc.sig_b10_sum[m_loc] / (vd_ref as f64)).clamp(0.10, 1.0) as f32;
        }
        fp10_sc_c[m_loc] = quantize_fp_vec(&sc.fp_b10_acc[m_loc][..d_fp], &mut fp10_i8_c[m_loc * d_fp..(m_loc + 1) * d_fp]);
    }
    if let Some((fpc2_i8_c, fpc2_sc_c, rsc2_sc_c)) = fpc2_opt.as_mut() {
        fpc2_i8_c.fill(0);
        fpc2_sc_c.fill(0.0);
        rsc2_sc_c.fill(0.90);
        for m_loc in 0..50usize {
            let vd5 = vd5_c[m_loc] as usize;
            if vd5 > 0 {
                rsc2_sc_c[m_loc] = (sc.sig_c2_sum[m_loc] / (vd5 as f64)).clamp(0.10, 1.0) as f32;
            }
            fpc2_sc_c[m_loc] = quantize_fp_vec(&sc.fp_c2_acc[m_loc][..d_fp], &mut fpc2_i8_c[m_loc * d_fp..(m_loc + 1) * d_fp]);
        }
    }
}

#[inline]
fn load_u16_day_rk_only(u_src: &[u16], n_stocks: usize, out_rk: &mut [f32]) {
    let mut cnt = 0usize;
    for s in 0..n_stocks {
        let code = u_src[s];
        if code == U16_NAN {
            out_rk[s] = f32::NAN;
        } else {
            cnt += 1;
            out_rk[s] = (code as f32) * 0.5f32;
        }
    }
    if cnt < 10 {
        out_rk[..n_stocks].fill(f32::NAN);
    }
}

#[inline]
fn load_u16_day_pct_only(u_src: &[u16], n_stocks: usize, out_pct: &mut [f32]) {
    let mut cnt = 0usize;
    for s in 0..n_stocks {
        if u_src[s] != U16_NAN {
            cnt += 1;
        }
    }
    if cnt < 10 {
        out_pct[..n_stocks].fill(f32::NAN);
        return;
    }
    let inv_cnt = 1.0f32 / (cnt as f32);
    for s in 0..n_stocks {
        let code = u_src[s];
        if code == U16_NAN {
            out_pct[s] = f32::NAN;
        } else {
            let avg_rk = (code as f32) * 0.5f32;
            out_pct[s] = (avg_rk - 0.5f32) * inv_cnt;
        }
    }
}

#[inline]
fn slot_need_win(slot_id: usize) -> usize {
    if slot_id == 0 {
        1
    } else if slot_id < 5 {
        5
    } else if slot_id < 9 {
        10
    } else if slot_id < 13 {
        20
    } else {
        40
    }
}

fn build_day_union_u16(sub_rows: &[i32], t_len: usize, max_w: usize) -> (Vec<i32>, Vec<usize>) {
    let mut day_map = vec![-1i32; t_len];
    let mut days = Vec::new();
    if max_w == 0 {
        return (day_map, days);
    }
    let mut need = vec![0u8; t_len];
    for &tr in sub_rows {
        let t = tr as usize;
        let t0 = (t + 1).saturating_sub(max_w);
        for d in t0..=t {
            need[d] = 1;
        }
    }
    for t in 0..t_len {
        if need[t] != 0 {
            day_map[t] = days.len() as i32;
            days.push(t);
        }
    }
    (day_map, days)
}

unsafe fn materialize_faces_u16_barra_free_core(
    raw_u16_ptr: *const u16,
    fold_u16_ptr: *const u16,
    raw_cap: usize,
    t_len: usize,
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
    if raw_u16_ptr.is_null()
        || fold_u16_ptr.is_null()
        || win_len_turn_ptr.is_null()
        || sub_rows_ptr.is_null()
        || specs_ptr.is_null()
        || out_slab_ptr.is_null()
        || raw_cap == 0
        || t_len == 0
        || n_stocks == 0
    {
        return -1;
    }

    let sub_rows = std::slice::from_raw_parts(sub_rows_ptr, n_sub);
    for &tr in sub_rows {
        if tr < 0 || (tr as usize) >= t_len {
            return -2;
        }
    }

    let specs = std::slice::from_raw_parts(specs_ptr, l_cnt * 4);
    #[derive(Clone, Copy)]
    struct B0Item {
        raw_idx: usize,
        var_id: usize,
        slot_id: usize,
        sign: f32,
        dst_slot: usize,
    }
    let mut items: Vec<B0Item> = Vec::with_capacity(l_cnt);

    if let Some((dst_slots_ptr, slab_cap)) = dst_slots_opt {
        if dst_slots_ptr.is_null() || slab_cap == 0 {
            return -1;
        }
        let dst_slots = std::slice::from_raw_parts(dst_slots_ptr, l_cnt);
        let mut uniq_chk = Vec::with_capacity(l_cnt);
        for li in 0..l_cnt {
            let r_i = specs[li * 4];
            let v_i = specs[li * 4 + 1];
            let sl_i = specs[li * 4 + 2];
            let sgn = specs[li * 4 + 3] as f32;
            let ds_i = dst_slots[li];
            if r_i < 0
                || (r_i as usize) >= raw_cap
                || (v_i != 0 && v_i != 1)
                || sl_i < 0
                || (sl_i as usize) >= 25
                || ds_i < 0
                || (ds_i as usize) >= slab_cap
            {
                return -2;
            }
            uniq_chk.push(ds_i);
            items.push(B0Item {
                raw_idx: r_i as usize,
                var_id: v_i as usize,
                slot_id: sl_i as usize,
                sign: sgn,
                dst_slot: ds_i as usize,
            });
        }
        uniq_chk.sort_unstable();
        for w in uniq_chk.windows(2) {
            if w[0] == w[1] {
                return -2;
            }
        }
    } else {
        for li in 0..l_cnt {
            let r_i = specs[li * 4];
            let v_i = specs[li * 4 + 1];
            let sl_i = specs[li * 4 + 2];
            let sgn = specs[li * 4 + 3] as f32;
            if r_i < 0
                || (r_i as usize) >= raw_cap
                || (v_i != 0 && v_i != 1)
                || sl_i < 0
                || (sl_i as usize) >= 25
            {
                return -2;
            }
            items.push(B0Item {
                raw_idx: r_i as usize,
                var_id: v_i as usize,
                slot_id: sl_i as usize,
                sign: sgn,
                dst_slot: li,
            });
        }
    }

    let tn = t_len * n_stocks;
    let raw_u16 = std::slice::from_raw_parts(raw_u16_ptr, raw_cap * tn);
    let fold_u16 = std::slice::from_raw_parts(fold_u16_ptr, raw_cap * tn);
    let win_len_turn = std::slice::from_raw_parts(win_len_turn_ptr, 3 * tn);
    let p_out = out_slab_ptr as usize;

    // Partition into direct-no-overlap items (slot_id == 0 or tiny n_sub < 4) vs windowed items
    let mut direct_items: Vec<B0Item> = Vec::new();
    let mut win_items: Vec<B0Item> = Vec::new();
    for it in items {
        if it.slot_id == 0 || n_sub < 4 {
            direct_items.push(it);
        } else {
            win_items.push(it);
        }
    }

    pool().install(|| {
        if !direct_items.is_empty() {
            let total_dir = direct_items.len() * n_sub;
            (0..total_dir).into_par_iter().for_each(|flat_idx| {
                let it = direct_items[flat_idx / n_sub];
                let su = flat_idx % n_sub;
                let target_t = sub_rows[su] as usize;
                let z_dst = std::slice::from_raw_parts_mut(
                    (p_out as *mut f32).add((it.dst_slot * n_sub + su) * n_stocks),
                    n_stocks,
                );
                let src_all = if it.var_id == 0 { raw_u16 } else { fold_u16 };
                let src_mat = &src_all[it.raw_idx * tn..(it.raw_idx + 1) * tn];

                SF_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    sc.ensure(n_stocks, 1, 0);
                    let sc_ref = &mut *sc;

                    if it.slot_id == 0 {
                        let u_src = &src_mat[target_t * n_stocks..(target_t + 1) * n_stocks];
                        load_u16_day_rk_only(u_src, n_stocks, &mut sc_ref.faces_day[0..n_stocks]);
                    } else {
                        let need_win = slot_need_win(it.slot_id);
                        let t_start = (target_t + 1).saturating_sub(need_win);
                        for t in t_start..(target_t + 1) {
                            let u_src = &src_mat[t * n_stocks..(t + 1) * n_stocks];
                            if it.slot_id < 13 {
                                let r_rk = &mut sc_ref.win_ring_rk[(t % 40) * n_stocks..(t % 40 + 1) * n_stocks];
                                load_u16_day_rk_only(u_src, n_stocks, r_rk);
                            } else {
                                let r_pct = &mut sc_ref.win_ring_pct[(t % 40) * n_stocks..(t % 40 + 1) * n_stocks];
                                load_u16_day_pct_only(u_src, n_stocks, r_pct);
                            }
                        }
                        compute_single_slot_at_t(it.slot_id, target_t, n_stocks, t_len, win_len_turn, sc_ref);
                    }

                    standardize_rank_row_barra_free(
                        &sc_ref.faces_day[0..n_stocks],
                        it.sign,
                        &mut sc_ref.k_u32,
                        &mut sc_ref.s_u16,
                        &mut sc_ref.tmp_k,
                        &mut sc_ref.tmp_i,
                        z_dst,
                    );
                    if do_asym {
                        super::v2_kernels::apply_asym_bot16_row_inplace(z_dst);
                    }
                });
            });
        }

        if !win_items.is_empty() {
            // Group windowed items by (raw_idx, var_id) so each u16 day is decoded AT MOST ONCE!
            win_items.sort_by_key(|x| (x.raw_idx, x.var_id, x.slot_id, x.dst_slot));
            struct B0Group {
                raw_idx: usize,
                var_id: usize,
                i0: usize,
                i1: usize,
                rk_map: Vec<i32>,
                rk_days: Vec<usize>,
                pct_map: Vec<i32>,
                pct_days: Vec<usize>,
                total_rows: usize,
            }
            let mut groups: Vec<B0Group> = Vec::new();
            let mut p = 0usize;
            while p < win_items.len() {
                let r0 = win_items[p].raw_idx;
                let v0 = win_items[p].var_id;
                let mut q = p + 1;
                let mut max_rk_w = 0usize;
                let mut max_pct_w = 0usize;
                if win_items[p].slot_id < 13 {
                    max_rk_w = slot_need_win(win_items[p].slot_id);
                } else {
                    max_pct_w = 40;
                }
                while q < win_items.len() && win_items[q].raw_idx == r0 && win_items[q].var_id == v0 {
                    if win_items[q].slot_id < 13 {
                        max_rk_w = max_rk_w.max(slot_need_win(win_items[q].slot_id));
                    } else {
                        max_pct_w = 40;
                    }
                    q += 1;
                }
                let (rk_map, rk_days) = build_day_union_u16(sub_rows, t_len, max_rk_w);
                let (pct_map, pct_days) = build_day_union_u16(sub_rows, t_len, max_pct_w);
                let total_rows = rk_days.len() + pct_days.len();
                groups.push(B0Group {
                    raw_idx: r0,
                    var_id: v0,
                    i0: p,
                    i1: q,
                    rk_map,
                    rk_days,
                    pct_map,
                    pct_days,
                    total_rows,
                });
                p = q;
            }

            let row_bytes = (n_stocks * 4).max(1);
            let max_wave_rows = (256 * 1024 * 1024 / row_bytes).max(t_len * 2);

            let mut wg0 = 0usize;
            while wg0 < groups.len() {
                let mut wg1 = wg0 + 1;
                let mut wave_rows = groups[wg0].total_rows;
                while wg1 < groups.len() && wave_rows + groups[wg1].total_rows <= max_wave_rows {
                    wave_rows += groups[wg1].total_rows;
                    wg1 += 1;
                }

                let mut wave_buf = vec![0.0f32; wave_rows * n_stocks];
                let p_wave = wave_buf.as_mut_ptr() as usize;

                let mut g_locs: Vec<(usize, usize)> = Vec::with_capacity(wg1 - wg0); // (rk_base, pct_base)
                // (raw_idx, var_id, is_pct, t, dst_row)
                let mut decode_jobs: Vec<(usize, usize, bool, usize, usize)> = Vec::with_capacity(wave_rows);
                let mut cur_row = 0usize;
                for g in &groups[wg0..wg1] {
                    let rk_base = cur_row;
                    for (idx, &t) in g.rk_days.iter().enumerate() {
                        decode_jobs.push((g.raw_idx, g.var_id, false, t, rk_base + idx));
                    }
                    cur_row += g.rk_days.len();
                    let pct_base = cur_row;
                    for (idx, &t) in g.pct_days.iter().enumerate() {
                        decode_jobs.push((g.raw_idx, g.var_id, true, t, pct_base + idx));
                    }
                    cur_row += g.pct_days.len();
                    g_locs.push((rk_base, pct_base));
                }

                // Stage 1: 400-core parallel pre-decode of unique needed days
                decode_jobs.par_iter().for_each(|&(raw_idx, var_id, is_pct, t, dst_row)| {
                    let src_all = if var_id == 0 { raw_u16 } else { fold_u16 };
                    let u_src = &src_all[raw_idx * tn + t * n_stocks..raw_idx * tn + (t + 1) * n_stocks];
                    let dst = std::slice::from_raw_parts_mut(
                        (p_wave as *mut f32).add(dst_row * n_stocks),
                        n_stocks,
                    );
                    if is_pct {
                        load_u16_day_pct_only(u_src, n_stocks, dst);
                    } else {
                        load_u16_day_rk_only(u_src, n_stocks, dst);
                    }
                });

                // Stage 2: 400-core parallel (item, su) stat-specialized window + 3-pass rank + optional asym_bot16
                let mut wave_items: Vec<(usize, B0Item)> = Vec::new();
                for (li_g, g) in groups[wg0..wg1].iter().enumerate() {
                    for &it in &win_items[g.i0..g.i1] {
                        wave_items.push((li_g, it));
                    }
                }
                let total_tasks = wave_items.len() * n_sub;
                (0..total_tasks).into_par_iter().for_each(|tid| {
                    let (li_g, it) = wave_items[tid / n_sub];
                    let su = tid % n_sub;
                    let target_t = sub_rows[su] as usize;
                    let g = &groups[wg0 + li_g];
                    let (rk_base, pct_base) = g_locs[li_g];
                    let z_dst = std::slice::from_raw_parts_mut(
                        (p_out as *mut f32).add((it.dst_slot * n_sub + su) * n_stocks),
                        n_stocks,
                    );

                    SF_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        sc.ensure(n_stocks, 1, 0);
                        let sc_ref = &mut *sc;
                        if it.slot_id < 13 {
                            let src_buf = &wave_buf[rk_base * n_stocks..(rk_base + g.rk_days.len()) * n_stocks];
                            compute_single_slot_from_buf(
                                it.slot_id,
                                target_t,
                                n_stocks,
                                t_len,
                                win_len_turn,
                                src_buf,
                                Some(&g.rk_map),
                                &mut sc_ref.cnt20,
                                &mut sc_ref.sum20,
                                &mut sc_ref.sq20,
                                &mut sc_ref.max20,
                                &mut sc_ref.min20,
                                &mut sc_ref.faces_day[0..n_stocks],
                            );
                        } else {
                            let src_buf = &wave_buf[pct_base * n_stocks..(pct_base + g.pct_days.len()) * n_stocks];
                            compute_single_slot_from_buf(
                                it.slot_id,
                                target_t,
                                n_stocks,
                                t_len,
                                win_len_turn,
                                src_buf,
                                Some(&g.pct_map),
                                &mut sc_ref.cnt20,
                                &mut sc_ref.sum20,
                                &mut sc_ref.sq20,
                                &mut sc_ref.max20,
                                &mut sc_ref.min20,
                                &mut sc_ref.faces_day[0..n_stocks],
                            );
                        }
                        standardize_rank_row_barra_free(
                            &sc_ref.faces_day[0..n_stocks],
                            it.sign,
                            &mut sc_ref.k_u32,
                            &mut sc_ref.s_u16,
                            &mut sc_ref.tmp_k,
                            &mut sc_ref.tmp_i,
                            z_dst,
                        );
                        if do_asym {
                            super::v2_kernels::apply_asym_bot16_row_inplace(z_dst);
                        }
                    });
                });

                wg0 = wg1;
            }
        }
    });

    0
}

#[no_mangle]
pub unsafe extern "C" fn sf_materialize_faces_u16_into_slots(
    raw_u16_ptr: *const u16,
    fold_u16_ptr: *const u16,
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
    materialize_faces_u16_barra_free_core(
        raw_u16_ptr,
        fold_u16_ptr,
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

#[no_mangle]
pub unsafe extern "C" fn sf_materialize_faces_u16(
    raw_u16_ptr: *const u16,
    fold_u16_ptr: *const u16,
    n_raw: usize,
    t_len: usize,
    n_stocks: usize,
    win_len_turn_ptr: *const u8,
    output_mode: i32,
    sub_idx_ptr: *const i32,
    n_sub: usize,
    eval_rows_ptr: *const i32,
    n_eval: usize,
    eval_valid_ptr: *const u8,
    style_q_ptr: *const f32,
    n_basis: usize,
    ret_ord_rk_ptr: *const f32,
    specs_ptr: *const i32,
    l_count: usize,
    out_z_ptr: *mut f32,
) {
    if l_count == 0 || n_sub == 0 {
        return;
    }
    if output_mode == 0 {
        let _ = materialize_faces_u16_barra_free_core(
            raw_u16_ptr,
            fold_u16_ptr,
            n_raw,
            t_len,
            n_stocks,
            win_len_turn_ptr,
            sub_idx_ptr,
            n_sub,
            specs_ptr,
            None,
            l_count,
            false,
            out_z_ptr,
        );
        return;
    }

    let tn = t_len * n_stocks;
    let raw_u16 = std::slice::from_raw_parts(raw_u16_ptr, n_raw * tn);
    let fold_u16 = std::slice::from_raw_parts(fold_u16_ptr, n_raw * tn);
    let win_len_turn = std::slice::from_raw_parts(win_len_turn_ptr, 3 * tn);
    let sub_idx = std::slice::from_raw_parts(sub_idx_ptr, n_sub);
    let specs = std::slice::from_raw_parts(specs_ptr, l_count * 4);
    let out_z = std::slice::from_raw_parts_mut(out_z_ptr, l_count * n_sub * n_stocks);

    let (eval_rows, eval_valid, style_q, ret_ord_rk) = if output_mode == 1 && n_eval > 0 {
        (
            std::slice::from_raw_parts(eval_rows_ptr, n_eval),
            std::slice::from_raw_parts(eval_valid_ptr, n_eval * n_stocks),
            std::slice::from_raw_parts(style_q_ptr, n_eval * n_basis * n_stocks),
            std::slice::from_raw_parts(ret_ord_rk_ptr, n_eval * n_stocks),
        )
    } else {
        (&[][..], &[][..], &[][..], &[][..])
    };

    pool().install(|| {
        out_z
            .par_chunks_mut(n_stocks)
            .enumerate()
            .for_each(|(flat_idx, z_dst)| {
                SF_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    sc.ensure(n_stocks, n_basis.max(1), 0);
                    z_dst.fill(f32::NAN);

                    let li = flat_idx / n_sub;
                    let sub_ptr = flat_idx % n_sub;

                    let raw_idx = specs[li * 4] as usize;
                    let var_id = specs[li * 4 + 1] as usize;
                    let slot_id = specs[li * 4 + 2] as usize;
                    let sign = specs[li * 4 + 3] as f32;

                    let target_t = eval_rows[sub_idx[sub_ptr] as usize] as usize;
                    let need_win = slot_need_win(slot_id);
                    let t_start = (target_t + 1).saturating_sub(need_win);

                    let src_all = if var_id == 0 { &raw_u16[..] } else { &fold_u16[..] };
                    let src_mat = &src_all[raw_idx * tn..(raw_idx + 1) * tn];

                    for t in t_start..(target_t + 1) {
                        let sc_ref = &mut *sc;
                        let u_src = &src_mat[t * n_stocks..(t + 1) * n_stocks];
                        if slot_id < 13 {
                            let r_rk = &mut sc_ref.win_ring_rk[(t % 40) * n_stocks..(t % 40 + 1) * n_stocks];
                            load_u16_day_rk_only(u_src, n_stocks, r_rk);
                        } else {
                            let r_pct = &mut sc_ref.win_ring_pct[(t % 40) * n_stocks..(t % 40 + 1) * n_stocks];
                            load_u16_day_pct_only(u_src, n_stocks, r_pct);
                        }
                    }

                    compute_single_slot_at_t(slot_id, target_t, n_stocks, t_len, win_len_turn, &mut sc);
                    let sc_ref = &mut *sc;
                    let f_row = &sc_ref.faces_day[0..n_stocks];

                    let te = sub_idx[sub_ptr] as usize;
                    let ev_row = &eval_valid[te * n_stocks..(te + 1) * n_stocks];
                    let q_day = &style_q[te * n_basis * n_stocks..(te + 1) * n_basis * n_stocks];
                    let ret_ord_row = &ret_ord_rk[te * n_stocks..(te + 1) * n_stocks];
                    let _ = neutralize_and_spearman_row(
                        f_row,
                        ev_row,
                        q_day,
                        n_basis,
                        ret_ord_row,
                        n_stocks,
                        &mut sc_ref.k_u32,
                        &mut sc_ref.s_u16,
                        &mut sc_ref.tmp_k,
                        &mut sc_ref.tmp_i,
                        &mut sc_ref.fin_buf,
                        &mut sc_ref.rk_f32[..n_stocks],
                        &mut sc_ref.e10_f32[..n_stocks],
                        &mut sc_ref.proj_c[..n_basis],
                        Some((z_dst, sign)),
                    );
                });
            });
    });
}

#[no_mangle]
pub unsafe extern "C" fn sf_eval_squad_candidates_dual_ptrs(
    base_ptrs_ptr: *const *const f32,
    base_weights_ptr: *const f32,
    n_base: usize,
    cand_ptrs_ptr: *const *const f32,
    cand_weights_ptr: *const f32,
    min_fin_need: usize,
    k_fin: usize,
    n_sub: usize,
    n_stocks: usize,
    sub_eval_idx_ptr: *const i32,
    n_eval: usize,
    eval_valid_ptr: *const u8,
    q14_ptr: *const f32,
    n_b10: usize,
    n_c2: usize,
    need_c2: i32,
    ret_ord_rk_ptr: *const f32,
    out_ic_b10_ptr: *mut f32,
    out_ic_c2_ptr: *mut f32,
) {
    if k_fin == 0 || n_sub == 0 || n_stocks == 0 {
        return;
    }
    let do_c2 = need_c2 != 0;
    let n_q_copy = if do_c2 { n_c2 } else { n_b10 };
    let sn = n_sub * n_stocks;
    let base_slices: Vec<&[f32]> = if n_base > 0 {
        let ptrs = std::slice::from_raw_parts(base_ptrs_ptr, n_base);
        ptrs.iter().map(|&p| std::slice::from_raw_parts(p, sn)).collect()
    } else {
        Vec::new()
    };
    let base_weights = if n_base > 0 {
        std::slice::from_raw_parts(base_weights_ptr, n_base)
    } else {
        &[][..]
    };
    let cand_ptrs = std::slice::from_raw_parts(cand_ptrs_ptr, k_fin);
    let cand_slices: Vec<&[f32]> = cand_ptrs.iter().map(|&p| std::slice::from_raw_parts(p, sn)).collect();
    let cand_weights = std::slice::from_raw_parts(cand_weights_ptr, k_fin);

    let sub_eval_idx = std::slice::from_raw_parts(sub_eval_idx_ptr, n_sub);
    let eval_valid = std::slice::from_raw_parts(eval_valid_ptr, n_eval * n_stocks);
    let q14 = std::slice::from_raw_parts(q14_ptr, n_eval * n_c2 * n_stocks);
    let ret_ord_rk = std::slice::from_raw_parts(ret_ord_rk_ptr, n_eval * n_stocks);

    let p_ic10 = out_ic_b10_ptr as usize;
    let p_icc2 = out_ic_c2_ptr as usize;

    let n_threads = pool().current_num_threads().max(1);
    let n_kblocks_target = ((n_threads * 4 + n_sub - 1) / n_sub).max(1);
    let k_block = ((k_fin + n_kblocks_target - 1) / n_kblocks_target).clamp(1, 32);
    let n_kblocks = (k_fin + k_block - 1) / k_block;
    let total_tasks = n_sub * n_kblocks;

    pool().install(|| {
        (0..total_tasks).into_par_iter().for_each(|task_id| {
            let si = task_id / n_kblocks;
            let kb = task_id % n_kblocks;
            let k0 = kb * k_block;
            let k1 = (k0 + k_block).min(k_fin);
            let te = sub_eval_idx[si] as usize;
            let row_off = si * n_stocks;

            SF_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure(n_stocks, n_c2.max(n_b10).max(1), 0);
                sc.ensure_compact(n_stocks, n_q_copy.max(1), n_base > 0);
                let sc_ref = &mut *sc;

                let ev_row = &eval_valid[te * n_stocks..(te + 1) * n_stocks];
                let q_day = &q14[te * n_c2 * n_stocks..(te + 1) * n_c2 * n_stocks];
                let ret_ord_row = &ret_ord_rk[te * n_stocks..(te + 1) * n_stocks];

                // Compact active stocks ONCE per (si, kb) (~210 KB L2-resident!)
                let mut cnt = 0usize;
                for s in 0..n_stocks {
                    if ev_row[s] != 0 {
                        sc_ref.act_s[cnt] = s as u16;
                        sc_ref.ret_cmp[cnt] = ret_ord_row[s];
                        cnt += 1;
                    }
                }
                if cnt < 200 {
                    for k in k0..k1 {
                        *(p_ic10 as *mut f32).add(k * n_sub + si) = f32::NAN;
                        if p_icc2 != 0 {
                            *(p_icc2 as *mut f32).add(k * n_sub + si) = f32::NAN;
                        }
                    }
                    return;
                }

                for b in 0..n_q_copy {
                    let q_src = &q_day[b * n_stocks..(b + 1) * n_stocks];
                    let q_dst = &mut sc_ref.q_cmp[b * cnt..(b + 1) * cnt];
                    for i in 0..cnt {
                        q_dst[i] = q_src[sc_ref.act_s[i] as usize];
                    }
                }

                // Pre-accumulate base members ONCE for all k in k0..k1!
                if n_base > 0 {
                    for i in 0..cnt {
                        let s = sc_ref.act_s[i] as usize;
                        let mut tsum = 0.0f32;
                        let mut tw2 = 0.0f32;
                        let mut tcnt = 0u16;
                        for bi in 0..n_base {
                            let vb = base_slices[bi][row_off + s];
                            if vb.is_finite() {
                                let wb = base_weights[bi];
                                tsum += vb * wb;
                                tw2 += wb * wb;
                                tcnt += 1;
                            }
                        }
                        sc_ref.base_sum_cmp[i] = tsum;
                        sc_ref.base_w2_cmp[i] = tw2;
                        sc_ref.base_cnt_cmp[i] = tcnt;
                    }
                }

                let cnt_f = cnt as f64;
                let rk_norm_sq = cnt_f * (cnt_f + 1.0) * (2.0 * cnt_f + 1.0) / 6.0;
                let mean_ord = 0.5f32 * ((cnt - 1) as f32);
                let norm_ord = (cnt_f * (cnt_f * cnt_f - 1.0) / 12.0).sqrt();
                let q_cmp = &sc_ref.q_cmp;

                for k in k0..k1 {
                    let f_c = &cand_slices[k][row_off..row_off + n_stocks];
                    let w_c = cand_weights[k];
                    let w2_c = w_c * w_c;

                    // Fused gather + combine + finite median buf + u32 key build (u32::MAX sentinel for NaN)
                    sc_ref.fin_buf.clear();
                    if n_base > 0 {
                        for i in 0..cnt {
                            let vc = f_c[sc_ref.act_s[i] as usize];
                            let mut tsum = sc_ref.base_sum_cmp[i];
                            let mut tw2 = sc_ref.base_w2_cmp[i];
                            let mut tcnt = sc_ref.base_cnt_cmp[i] as usize;
                            if vc.is_finite() {
                                tsum += vc * w_c;
                                tw2 += w2_c;
                                tcnt += 1;
                            }
                            if tcnt >= min_fin_need {
                                let v = tsum / tw2.max(1e-6).sqrt();
                                if v.is_finite() {
                                    let ku = f32_order_u32(v);
                                    sc_ref.fin_buf.push(ku);
                                    sc_ref.k_u32[i] = ku;
                                } else {
                                    sc_ref.k_u32[i] = u32::MAX;
                                }
                            } else {
                                sc_ref.k_u32[i] = u32::MAX;
                            }
                            sc_ref.s_u16[i] = i as u16;
                        }
                    } else {
                        let inv_w = 1.0f32 / w2_c.max(1e-6).sqrt();
                        for i in 0..cnt {
                            let vc = f_c[sc_ref.act_s[i] as usize];
                            if vc.is_finite() && 1 >= min_fin_need {
                                let v = (vc * w_c) * inv_w;
                                if v.is_finite() {
                                    let ku = f32_order_u32(v);
                                    sc_ref.fin_buf.push(ku);
                                    sc_ref.k_u32[i] = ku;
                                } else {
                                    sc_ref.k_u32[i] = u32::MAX;
                                }
                            } else {
                                sc_ref.k_u32[i] = u32::MAX;
                            }
                            sc_ref.s_u16[i] = i as u16;
                        }
                    }

                    let n_fin = sc_ref.fin_buf.len();
                    if n_fin * 2 < cnt || norm_ord <= 1e-9 {
                        *(p_ic10 as *mut f32).add(k * n_sub + si) = f32::NAN;
                        if p_icc2 != 0 {
                            *(p_icc2 as *mut f32).add(k * n_sub + si) = f32::NAN;
                        }
                        continue;
                    }
                    if n_fin < cnt {
                        let mid = n_fin / 2;
                        sc_ref.fin_buf.select_nth_unstable(mid);
                        let med_key = sc_ref.fin_buf[mid];
                        for i in 0..cnt {
                            if sc_ref.k_u32[i] == u32::MAX {
                                sc_ref.k_u32[i] = med_key;
                            }
                        }
                    }

                    // 1st 3-pass radix sort
                    radix_sort_u32_idx(
                        &mut sc_ref.k_u32,
                        &mut sc_ref.s_u16,
                        &mut sc_ref.tmp_k,
                        &mut sc_ref.tmp_i,
                        cnt,
                    );
                    for ord_idx in 0..cnt {
                        sc_ref.rk_f32[sc_ref.s_u16[ord_idx] as usize] = (ord_idx + 1) as f32;
                    }

                    // 16-wide 4-way vectorized projection onto 10-Barra basis
                    let rk_sl = &sc_ref.rk_f32[..cnt];
                    let mut proj_sq_10 = 0.0f64;
                    let mut b = 0usize;
                    while b + 4 <= n_b10 {
                        let (d0, d1, d2, d3) = dot4_f32_16w(
                            rk_sl,
                            &q_cmp[b * cnt..(b + 1) * cnt],
                            &q_cmp[(b + 1) * cnt..(b + 2) * cnt],
                            &q_cmp[(b + 2) * cnt..(b + 3) * cnt],
                            &q_cmp[(b + 3) * cnt..(b + 4) * cnt],
                        );
                        sc_ref.proj_c[b] = d0;
                        sc_ref.proj_c[b + 1] = d1;
                        sc_ref.proj_c[b + 2] = d2;
                        sc_ref.proj_c[b + 3] = d3;
                        proj_sq_10 += (d0 as f64) * (d0 as f64)
                            + (d1 as f64) * (d1 as f64)
                            + (d2 as f64) * (d2 as f64)
                            + (d3 as f64) * (d3 as f64);
                        b += 4;
                    }
                    if b + 3 <= n_b10 {
                        let (d0, d1, d2) = dot3_f32_16w(
                            rk_sl,
                            &q_cmp[b * cnt..(b + 1) * cnt],
                            &q_cmp[(b + 1) * cnt..(b + 2) * cnt],
                            &q_cmp[(b + 2) * cnt..(b + 3) * cnt],
                        );
                        sc_ref.proj_c[b] = d0;
                        sc_ref.proj_c[b + 1] = d1;
                        sc_ref.proj_c[b + 2] = d2;
                        proj_sq_10 += (d0 as f64) * (d0 as f64)
                            + (d1 as f64) * (d1 as f64)
                            + (d2 as f64) * (d2 as f64);
                        b += 3;
                    }
                    while b < n_b10 {
                        let d0 = dot1_f32_16w(rk_sl, &q_cmp[b * cnt..(b + 1) * cnt]);
                        sc_ref.proj_c[b] = d0;
                        proj_sq_10 += (d0 as f64) * (d0 as f64);
                        b += 1;
                    }

                    let resid_sq_10 = rk_norm_sq - proj_sq_10;
                    if resid_sq_10 <= 1e-9 {
                        *(p_ic10 as *mut f32).add(k * n_sub + si) = f32::NAN;
                        if p_icc2 != 0 {
                            *(p_icc2 as *mut f32).add(k * n_sub + si) = f32::NAN;
                        }
                        continue;
                    }

                    sc_ref.e10_f32[..cnt].copy_from_slice(&sc_ref.rk_f32[..cnt]);
                    let e10_sl = &mut sc_ref.e10_f32[..cnt];
                    let mut bs = 0usize;
                    while bs + 4 <= n_b10 {
                        sub4_f32_16w(
                            e10_sl,
                            sc_ref.proj_c[bs],
                            sc_ref.proj_c[bs + 1],
                            sc_ref.proj_c[bs + 2],
                            sc_ref.proj_c[bs + 3],
                            &q_cmp[bs * cnt..(bs + 1) * cnt],
                            &q_cmp[(bs + 1) * cnt..(bs + 2) * cnt],
                            &q_cmp[(bs + 2) * cnt..(bs + 3) * cnt],
                            &q_cmp[(bs + 3) * cnt..(bs + 4) * cnt],
                        );
                        bs += 4;
                    }
                    if bs + 3 <= n_b10 {
                        sub3_f32_16w(
                            e10_sl,
                            sc_ref.proj_c[bs],
                            sc_ref.proj_c[bs + 1],
                            sc_ref.proj_c[bs + 2],
                            &q_cmp[bs * cnt..(bs + 1) * cnt],
                            &q_cmp[(bs + 1) * cnt..(bs + 2) * cnt],
                            &q_cmp[(bs + 2) * cnt..(bs + 3) * cnt],
                        );
                        bs += 3;
                    }
                    while bs < n_b10 {
                        sub1_f32_16w(e10_sl, sc_ref.proj_c[bs], &q_cmp[bs * cnt..(bs + 1) * cnt]);
                        bs += 1;
                    }

                    // 2nd 3-pass radix sort -> 10-Barra Spearman IC
                    for i in 0..cnt {
                        sc_ref.k_u32[i] = f32_order_u32(sc_ref.e10_f32[i]);
                        sc_ref.s_u16[i] = i as u16;
                    }
                    radix_sort_u32_idx(
                        &mut sc_ref.k_u32,
                        &mut sc_ref.s_u16,
                        &mut sc_ref.tmp_k,
                        &mut sc_ref.tmp_i,
                        cnt,
                    );
                    let mut dot_10 = 0.0f64;
                    for ord_rk in 0..cnt {
                        dot_10 += ((ord_rk as f32 - mean_ord) as f64)
                            * (sc_ref.ret_cmp[sc_ref.s_u16[ord_rk] as usize] as f64);
                    }
                    let ic10 = (dot_10 / norm_ord) as f32;

                    // Optional ColdV2 incremental projection & Spearman IC
                    let icc2 = if do_c2 {
                        let rk_sl = &sc_ref.rk_f32[..cnt];
                        let mut proj_sq_c2 = proj_sq_10;
                        let mut b_idx = n_b10;
                        if b_idx + 3 <= n_c2 {
                            let (d0, d1, d2) = dot3_f32_16w(
                                rk_sl,
                                &q_cmp[b_idx * cnt..(b_idx + 1) * cnt],
                                &q_cmp[(b_idx + 1) * cnt..(b_idx + 2) * cnt],
                                &q_cmp[(b_idx + 2) * cnt..(b_idx + 3) * cnt],
                            );
                            sc_ref.proj_c[b_idx] = d0;
                            sc_ref.proj_c[b_idx + 1] = d1;
                            sc_ref.proj_c[b_idx + 2] = d2;
                            proj_sq_c2 += (d0 as f64) * (d0 as f64)
                                + (d1 as f64) * (d1 as f64)
                                + (d2 as f64) * (d2 as f64);
                            b_idx += 3;
                        }
                        while b_idx < n_c2 {
                            let d0 = dot1_f32_16w(rk_sl, &q_cmp[b_idx * cnt..(b_idx + 1) * cnt]);
                            sc_ref.proj_c[b_idx] = d0;
                            proj_sq_c2 += (d0 as f64) * (d0 as f64);
                            b_idx += 1;
                        }
                        let resid_sq_c2 = rk_norm_sq - proj_sq_c2;
                        if resid_sq_c2 > 1e-9 {
                            sc_ref.ec2_f32[..cnt].copy_from_slice(&sc_ref.e10_f32[..cnt]);
                            let ec2_sl = &mut sc_ref.ec2_f32[..cnt];
                            let mut b_s = n_b10;
                            if b_s + 3 <= n_c2 {
                                sub3_f32_16w(
                                    ec2_sl,
                                    sc_ref.proj_c[b_s],
                                    sc_ref.proj_c[b_s + 1],
                                    sc_ref.proj_c[b_s + 2],
                                    &q_cmp[b_s * cnt..(b_s + 1) * cnt],
                                    &q_cmp[(b_s + 1) * cnt..(b_s + 2) * cnt],
                                    &q_cmp[(b_s + 2) * cnt..(b_s + 3) * cnt],
                                );
                                b_s += 3;
                            }
                            while b_s < n_c2 {
                                sub1_f32_16w(ec2_sl, sc_ref.proj_c[b_s], &q_cmp[b_s * cnt..(b_s + 1) * cnt]);
                                b_s += 1;
                            }
                            for i in 0..cnt {
                                sc_ref.k_u32[i] = f32_order_u32(sc_ref.ec2_f32[i]);
                                sc_ref.s_u16[i] = i as u16;
                            }
                            radix_sort_u32_idx(
                                &mut sc_ref.k_u32,
                                &mut sc_ref.s_u16,
                                &mut sc_ref.tmp_k,
                                &mut sc_ref.tmp_i,
                                cnt,
                            );
                            let mut dot_c2 = 0.0f64;
                            for ord_rk in 0..cnt {
                                dot_c2 += ((ord_rk as f32 - mean_ord) as f64)
                                    * (sc_ref.ret_cmp[sc_ref.s_u16[ord_rk] as usize] as f64);
                            }
                            (dot_c2 / norm_ord) as f32
                        } else {
                            f32::NAN
                        }
                    } else {
                        f32::NAN
                    };

                    *(p_ic10 as *mut f32).add(k * n_sub + si) = ic10;
                    if p_icc2 != 0 {
                        *(p_icc2 as *mut f32).add(k * n_sub + si) = icc2;
                    }
                }
            });
        });
    });
}

#[inline]
fn ir_upper_bound_pure(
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

#[no_mangle]
pub unsafe extern "C" fn sf_exhaustive_helper_scan_pure(
    ic_all_ptr: *const f32,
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
    sq_ic_ptr: *const f32,
    sq_fp_ptr: *const f32,
    sq_norm_sq: f64,
    weights_ptr: *const f32,
    n_weights: usize,
    intra_corr_max: f64,
    ir_ann_sqrt: f64,
    mu_floor: f64,
    objective_mode: i32,
    min_rel_gain_scan: f64,
    prefer_eq_rel: f64,
    top_k: usize,
    out_top_idx_ptr: *mut i32,
    out_top_score_ptr: *mut f32,
) -> usize {
    if m_total < 50 || win_end == 0 || top_k == 0 || n_weights == 0 {
        return 0;
    }
    let ic_all = std::slice::from_raw_parts(ic_all_ptr, m_total * n_eval_stride);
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
    let sq_ic = std::slice::from_raw_parts(sq_ic_ptr, win_end);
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
    let can_prune = ir_ann_sqrt >= 0.0 && (1.0 + prefer_eq_rel) > 0.0 && intra_corr_max >= 0.0;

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
                            let ic_row = &ic_all[m * n_eval_stride..m * n_eval_stride + win_end];
                            let mut tot_cnt = 0usize;
                            let mut tot_sum_s = 0.0f64;
                            let mut tot_sum_m = 0.0f64;
                            let mut tot_sq_s = 0.0f64;
                            let mut tot_sq_m = 0.0f64;
                            let mut tot_cross = 0.0f64;

                            for t in 0..win_end {
                                let a = sq_ic[t];
                                let b = ic_row[t];
                                if a.is_finite() && b.is_finite() {
                                    let af = a as f64;
                                    let bf = (b as f64) * sgn_f;
                                    tot_cnt += 1;
                                    tot_sum_s += af;
                                    tot_sum_m += bf;
                                    tot_sq_s += af * af;
                                    tot_sq_m += bf * bf;
                                    tot_cross += af * bf;
                                }
                            }

                            if tot_cnt < win_end / 2 {
                                continue;
                            }
                            let cf_tot = tot_cnt as f64;

                            let mu_base_all = (tot_sum_s * inv_base_norm) / cf_tot;
                            if mu_base_all <= 0.0 {
                                continue;
                            }
                            let base_sc_all = if objective_mode == 1 {
                                mu_base_all
                            } else {
                                let sq_b = tot_sq_s * (inv_base_norm * inv_base_norm);
                                let sd_b = ((sq_b / cf_tot) - mu_base_all * mu_base_all).max(0.0).sqrt().max(1e-6);
                                let ir_b = (mu_base_all / sd_b) * ir_ann_sqrt;
                                if objective_mode == 0 {
                                    ir_b
                                } else {
                                    (mu_base_all * ir_b).max(0.0).sqrt()
                                }
                            };
                            let min_target = base_sc_all * (1.0 + min_rel_gain_scan);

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

                                    let u_mu = (tot_sum_s + w_eff * tot_sum_m) / cf_tot;
                                    let mu_ub = if u_mu > 0.0 { u_mu * inv_max } else { u_mu * inv_min };
                                    if !mu_ub.is_finite() {
                                        best_eff_ub = f64::INFINITY;
                                        break;
                                    }
                                    if mu_ub <= mu_floor - 1e-7 {
                                        continue;
                                    }

                                    let sc_ub = if objective_mode == 1 {
                                        mu_ub
                                    } else {
                                        let u_q = tot_sq_s + w_eff * w_eff * tot_sq_m + 2.0 * w_eff * tot_cross;
                                        let ir_ub = ir_upper_bound_pure(u_mu, u_q, cf_tot, inv_min, inv_max, ir_ann_sqrt);
                                        if objective_mode == 0 {
                                            ir_ub
                                        } else if u_mu > 0.0 {
                                            (mu_ub * ir_ub).max(0.0).sqrt()
                                        } else {
                                            // Negative mu * negative ir can be positive when mu_floor < 0: never prune
                                            f64::INFINITY
                                        }
                                    };
                                    if !sc_ub.is_finite() {
                                        best_eff_ub = f64::INFINITY;
                                        break;
                                    }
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

                            // 3) Surviving candidate: AVX-512 SIMD fp_i8 dot + exact evaluation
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
                                let inv_cs_norm = 1.0 / denom_var_cs.sqrt();

                                let mu_all = ((tot_sum_s + w_eff * tot_sum_m) * inv_cs_norm) / cf_tot;
                                if mu_all <= mu_floor {
                                    continue;
                                }
                                let sc_all = if objective_mode == 1 {
                                    mu_all
                                } else {
                                    let sq_all = (tot_sq_s + w_eff * w_eff * tot_sq_m + 2.0 * w_eff * tot_cross)
                                        * (inv_cs_norm * inv_cs_norm);
                                    let sd_all = ((sq_all / cf_tot) - mu_all * mu_all).max(0.0).sqrt().max(1e-6);
                                    let ir_all = (mu_all / sd_all) * ir_ann_sqrt;
                                    if objective_mode == 0 {
                                        ir_all
                                    } else {
                                        (mu_all * ir_all).max(0.0).sqrt()
                                    }
                                };

                                if sc_all > min_target {
                                    let eff = if wi == 0 {
                                        sc_all
                                    } else {
                                        sc_all / (1.0 + prefer_eq_rel)
                                    };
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
            .reduce(Vec::new, |mut a, mut b| {
                a.append(&mut b);
                if a.len() > top_k * 2 {
                    a.sort_unstable_by(|x, y| {
                        y.0.partial_cmp(&x.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| x.1.cmp(&y.1))
                    });
                    a.truncate(top_k);
                }
                a
            })
    });

    let mut final_w = winners;
    final_w.sort_unstable_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    });
    let n_found = final_w.len().min(top_k);
    for i in 0..n_found {
        out_top_score[i] = final_w[i].0;
        out_top_idx[i] = final_w[i].1;
    }
    n_found
}

#[inline]
fn dot_f32_f32_f64_simd(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc0 = [0.0f64; 8];
    let mut acc1 = [0.0f64; 8];
    let ac = a[..n].chunks_exact(16);
    let bc = b[..n].chunks_exact(16);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        for j in 0..8 {
            acc0[j] += (x[j] as f64) * (y[j] as f64);
            acc1[j] += (x[j + 8] as f64) * (y[j + 8] as f64);
        }
    }
    let mut sum = 0.0f64;
    for j in 0..8 {
        sum += acc0[j] + acc1[j];
    }
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += (x as f64) * (y as f64);
    }
    sum
}

#[no_mangle]
pub unsafe extern "C" fn sf_filter_helper_cands(
    part_idx_ptr: *const i32,
    n_cands: usize,
    fp_i8_ptr: *const i8,
    fp_scale_ptr: *const f32,
    resid_scale_ptr: *const f32,
    col_sgn_ptr: *const i8,
    d_fp: usize,
    ic_all_ptr: *const f32,
    n_t: usize,
    sq_fp_ptr: *const f32,
    sq_norm_sq: f64,
    sq_ic_clean_ptr: *const f32,
    other_fps_ptr: *const f32,
    other_proxy_uics_ptr: *const f32,
    n_locked: usize,
    inter_max_corr: f64,
    inter_mean_corr: f64,
    proxy_uic_cap: f64,
    out_ok1_ptr: *mut u8,
    out_ok05_ptr: *mut u8,
) {
    if n_cands == 0 {
        return;
    }
    let part_idx = std::slice::from_raw_parts(part_idx_ptr, n_cands);
    let sq_fp = std::slice::from_raw_parts(sq_fp_ptr, d_fp);
    let sq_ic_clean = std::slice::from_raw_parts(sq_ic_clean_ptr, n_t);
    let out_ok1 = std::slice::from_raw_parts_mut(out_ok1_ptr, n_cands);
    let out_ok05 = std::slice::from_raw_parts_mut(out_ok05_ptr, n_cands);

    let p_fp_i8 = fp_i8_ptr as usize;
    let p_fp_sc = fp_scale_ptr as usize;
    let p_res_sc = resid_scale_ptr as usize;
    let p_col_sgn = col_sgn_ptr as usize;
    let p_ic_all = ic_all_ptr as usize;

    let other_fps = if n_locked > 0 && !other_fps_ptr.is_null() {
        std::slice::from_raw_parts(other_fps_ptr, n_locked * d_fp)
    } else {
        &[][..]
    };
    let other_uics = if n_locked > 0 && !other_proxy_uics_ptr.is_null() {
        std::slice::from_raw_parts(other_proxy_uics_ptr, n_locked * n_t)
    } else {
        &[][..]
    };

    let base_cs_dots: Vec<f64> = if !other_fps.is_empty() {
        (0..n_locked)
            .map(|l| {
                let row = &other_fps[l * d_fp..(l + 1) * d_fp];
                dot_f32_f32_f64_simd(row, sq_fp)
            })
            .collect()
    } else {
        Vec::new()
    };

    let n_locked_f = n_locked as f64;
    let check_mean = n_locked >= 5;

    pool().install(|| {
        out_ok1
            .par_iter_mut()
            .zip(out_ok05.par_iter_mut())
            .enumerate()
            .for_each(|(ci, (o1, o05))| {
                *o1 = 0;
                *o05 = 0;
                let m_c = part_idx[ci] as usize;
                let sgn_c = *(p_col_sgn as *const i8).add(m_c) as f64;
                let fp_sc_c = *(p_fp_sc as *const f32).add(m_c) as f64;
                let sig_c = *(p_res_sc as *const f32).add(m_c) as f64;
                if fp_sc_c <= 0.0 || sig_c <= 0.0 {
                    return;
                }

                let mut pass1 = true;
                let mut pass05 = true;

                // 1) Low-cost UIC check FIRST (~2 KB per vector vs 6 MB other_fps!) with reusable thread-local buffers
                if n_locked > 0 && !other_uics.is_empty() {
                    let ic_row = std::slice::from_raw_parts((p_ic_all as *const f32).add(m_c * n_t), n_t);
                    let w_signed = (sgn_c * sig_c) as f32;

                    SF_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        sc.ensure_filter(n_t);
                        let sc_ref = &mut *sc;
                        let comb = &mut sc_ref.filter_comb[..n_t];
                        let fin_mask = &mut sc_ref.filter_mask[..n_t];

                        let mut check_uic = |w_mult: f32| -> bool {
                            let mut sum_v = 0.0f64;
                            let mut cnt_v = 0usize;
                            for t in 0..n_t {
                                let a = sq_ic_clean[t];
                                let b = ic_row[t];
                                let fa = a.is_finite();
                                let fb = b.is_finite();
                                if fa || fb {
                                    let v = (if fa { a } else { 0.0 }) + w_mult * (if fb { b * w_signed } else { 0.0 });
                                    comb[t] = v;
                                    fin_mask[t] = 1;
                                    sum_v += v as f64;
                                    cnt_v += 1;
                                } else {
                                    comb[t] = 0.0;
                                    fin_mask[t] = 0;
                                }
                            }
                            if cnt_v < 10 {
                                return false;
                            }
                            let mean_v = (sum_v / (cnt_v as f64)) as f32;
                            let mut norm_sq = 0.0f64;
                            for t in 0..n_t {
                                if fin_mask[t] != 0 {
                                    let d = comb[t] - mean_v;
                                    comb[t] = d;
                                    norm_sq += (d as f64) * (d as f64);
                                } else {
                                    comb[t] = 0.0;
                                }
                            }
                            if norm_sq <= 1e-18 {
                                return false;
                            }
                            let inv_nm = (1.0 / norm_sq.sqrt()) as f32;
                            for t in 0..n_t {
                                comb[t] *= inv_nm;
                            }
                            // 4x l blocked + 16-wide SIMD dot against other_uics with early exit
                            let mut l = 0usize;
                            while l + 4 <= n_locked {
                                let (d0, d1, d2, d3) = dot4_f32_16w(
                                    comb,
                                    &other_uics[l * n_t..(l + 1) * n_t],
                                    &other_uics[(l + 1) * n_t..(l + 2) * n_t],
                                    &other_uics[(l + 2) * n_t..(l + 3) * n_t],
                                    &other_uics[(l + 3) * n_t..(l + 4) * n_t],
                                );
                                if (d0.abs() as f64) > proxy_uic_cap
                                    || (d1.abs() as f64) > proxy_uic_cap
                                    || (d2.abs() as f64) > proxy_uic_cap
                                    || (d3.abs() as f64) > proxy_uic_cap
                                {
                                    return false;
                                }
                                l += 4;
                            }
                            while l < n_locked {
                                let dot = dot1_f32_16w(comb, &other_uics[l * n_t..(l + 1) * n_t]);
                                if (dot.abs() as f64) > proxy_uic_cap {
                                    return false;
                                }
                                l += 1;
                            }
                            true
                        };

                        if !check_uic(1.0) {
                            pass1 = false;
                        }
                        if !check_uic(0.5) {
                            pass05 = false;
                        }
                    });

                    if !pass1 && !pass05 {
                        return;
                    }
                }

                // 2) Vectorized u_norm_sq & sq_dot_u on fp_row
                let fp_row = std::slice::from_raw_parts((p_fp_i8 as *const i8).add(m_c * d_fp), d_fp);
                let u_scale = sgn_c * fp_sc_c;
                let mut sq_i32_acc = [0i64; 16];
                let mut dot_acc0 = [0.0f64; 8];
                let mut dot_acc1 = [0.0f64; 8];
                let fp_c16 = fp_row.chunks_exact(16);
                let sq_c16 = sq_fp.chunks_exact(16);
                let fp_rem = fp_c16.remainder();
                let sq_rem = sq_c16.remainder();
                for (fc, sc) in fp_c16.zip(sq_c16) {
                    for j in 0..16 {
                        let fv = fc[j] as i64;
                        sq_i32_acc[j] += fv * fv;
                    }
                    for j in 0..8 {
                        dot_acc0[j] += (fc[j] as f64) * (sc[j] as f64);
                        dot_acc1[j] += (fc[j + 8] as f64) * (sc[j + 8] as f64);
                    }
                }
                let mut fp_sq_sum = 0i64;
                for j in 0..16 {
                    fp_sq_sum += sq_i32_acc[j];
                }
                let mut raw_sq_dot = 0.0f64;
                for j in 0..8 {
                    raw_sq_dot += dot_acc0[j] + dot_acc1[j];
                }
                for (&f, &s) in fp_rem.iter().zip(sq_rem.iter()) {
                    let fv = f as i64;
                    fp_sq_sum += fv * fv;
                    raw_sq_dot += (f as f64) * (s as f64);
                }
                let u_norm_sq = (fp_sq_sum as f64) * (u_scale * u_scale);
                let sq_dot_u = raw_sq_dot * u_scale;

                let nm1_sq = sq_norm_sq + sig_c * sig_c * u_norm_sq + 2.0 * sig_c * sq_dot_u;
                let nm05_sq = sq_norm_sq + 0.25 * sig_c * sig_c * u_norm_sq + 1.0 * sig_c * sq_dot_u;
                if nm1_sq <= 1e-16 || nm05_sq <= 1e-16 {
                    return;
                }
                let inv_nm1 = 1.0 / nm1_sq.sqrt();
                let inv_nm05 = 1.0 / nm05_sq.sqrt();

                // 3) 4x l blocked + 16-wide SIMD other_fps check with immediate early-exit
                if n_locked > 0 && !other_fps.is_empty() {
                    let mut sum1 = 0.0f64;
                    let mut sum05 = 0.0f64;

                    let mut l = 0usize;
                    while l + 4 <= n_locked {
                        let (od0, od1, od2, od3) = dot4_i8_f32_16w(
                            fp_row,
                            &other_fps[l * d_fp..(l + 1) * d_fp],
                            &other_fps[(l + 1) * d_fp..(l + 2) * d_fp],
                            &other_fps[(l + 2) * d_fp..(l + 3) * d_fp],
                            &other_fps[(l + 3) * d_fp..(l + 4) * d_fp],
                        );
                        let ods = [od0, od1, od2, od3];
                        for t_off in 0..4 {
                            let idx_l = l + t_off;
                            let odot_u = ods[t_off] * u_scale;
                            if pass1 {
                                let c1 = ((base_cs_dots[idx_l] + sig_c * odot_u) * inv_nm1).abs();
                                sum1 += c1;
                                if c1 > inter_max_corr || (check_mean && (sum1 / n_locked_f) > inter_mean_corr) {
                                    pass1 = false;
                                }
                            }
                            if pass05 {
                                let c05 = ((base_cs_dots[idx_l] + 0.5 * sig_c * odot_u) * inv_nm05).abs();
                                sum05 += c05;
                                if c05 > inter_max_corr || (check_mean && (sum05 / n_locked_f) > inter_mean_corr) {
                                    pass05 = false;
                                }
                            }
                        }
                        if !pass1 && !pass05 {
                            return;
                        }
                        l += 4;
                    }
                    while l < n_locked {
                        let orow = &other_fps[l * d_fp..(l + 1) * d_fp];
                        let odot_u = dot_i8_f32_simd(fp_row, orow) * u_scale;
                        if pass1 {
                            let c1 = ((base_cs_dots[l] + sig_c * odot_u) * inv_nm1).abs();
                            sum1 += c1;
                            if c1 > inter_max_corr || (check_mean && (sum1 / n_locked_f) > inter_mean_corr) {
                                pass1 = false;
                            }
                        }
                        if pass05 {
                            let c05 = ((base_cs_dots[l] + 0.5 * sig_c * odot_u) * inv_nm05).abs();
                            sum05 += c05;
                            if c05 > inter_max_corr || (check_mean && (sum05 / n_locked_f) > inter_mean_corr) {
                                pass05 = false;
                            }
                        }
                        if !pass1 && !pass05 {
                            return;
                        }
                        l += 1;
                    }
                }

                if pass1 {
                    *o1 = 1;
                }
                if pass05 {
                    *o05 = 1;
                }
            });
    });
}

#[no_mangle]
pub unsafe extern "C" fn sf_combine_squads_from_uniq(
    u_uniq_ptr: *const f32,
    l_uniq: usize,
    t_len: usize,
    n_stocks: usize,
    sq_offsets_ptr: *const i32,
    sq_u_idx_ptr: *const i32,
    sq_weights_ptr: *const f32,
    n_sq: usize,
    out_raw_k46_ptr: *mut f32,
) {
    if n_sq == 0 || t_len == 0 {
        return;
    }
    let tn = t_len * n_stocks;
    let nnz = (*sq_offsets_ptr.add(n_sq)) as usize;
    let u_uniq = std::slice::from_raw_parts(u_uniq_ptr, l_uniq * tn);
    let sq_offsets = std::slice::from_raw_parts(sq_offsets_ptr, n_sq + 1);
    let sq_u_idx = std::slice::from_raw_parts(sq_u_idx_ptr, nnz);
    let sq_weights = std::slice::from_raw_parts(sq_weights_ptr, nnz);
    let out_raw_k46 = std::slice::from_raw_parts_mut(out_raw_k46_ptr, (n_sq + 1) * tn);

    let (squad_part, comp_part) = out_raw_k46.split_at_mut(n_sq * tn);

    pool().install(|| {
        squad_part
            .par_chunks_mut(n_stocks)
            .enumerate()
            .for_each(|(row_id, out_row)| {
                let g = row_id / t_len;
                let t = row_id % t_len;
                let p0 = sq_offsets[g] as usize;
                let p1 = sq_offsets[g + 1] as usize;
                let m_len = p1 - p0;
                if m_len == 1 {
                    let ui = sq_u_idx[p0] as usize;
                    let src = &u_uniq[(ui * t_len + t) * n_stocks..(ui * t_len + t + 1) * n_stocks];
                    out_row.copy_from_slice(src);
                    return;
                }
                let min_need = (m_len + 1) / 2;
                for s in 0..n_stocks {
                    let mut acc = 0.0f32;
                    let mut w2 = 0.0f32;
                    let mut cnt = 0usize;
                    for p in p0..p1 {
                        let ui = sq_u_idx[p] as usize;
                        let v = u_uniq[(ui * t_len + t) * n_stocks + s];
                        if v.is_finite() {
                            let w = sq_weights[p];
                            acc += v * w;
                            w2 += w * w;
                            cnt += 1;
                        }
                    }
                    out_row[s] = if cnt >= min_need {
                        acc / w2.max(1e-6).sqrt()
                    } else {
                        f32::NAN
                    };
                }
            });

        comp_part
            .par_chunks_mut(n_stocks)
            .enumerate()
            .for_each(|(t, out_c_row)| {
                let min_c = n_sq / 2;
                for s in 0..n_stocks {
                    let mut csum = 0.0f32;
                    let mut ccnt = 0usize;
                    for g in 0..n_sq {
                        let v = squad_part[(g * t_len + t) * n_stocks + s];
                        if v.is_finite() {
                            csum += v;
                            ccnt += 1;
                        }
                    }
                    out_c_row[s] = if ccnt >= min_c {
                        csum / (ccnt as f32)
                    } else {
                        f32::NAN
                    };
                }
            });
    });
}

#[no_mangle]
pub unsafe extern "C" fn sf_neutralize_block(
    in_mats_ptr: *const f32,
    k_count: usize,
    t_len: usize,
    n_stocks: usize,
    tradable_ptr: *const u8,
    style_q_full_ptr: *const f32,
    n_basis: usize,
    out_mats_ptr: *mut f32,
) {
    if k_count == 0 || t_len == 0 || n_stocks == 0 {
        return;
    }
    let tn = t_len * n_stocks;
    let in_mats = std::slice::from_raw_parts(in_mats_ptr, k_count * tn);
    let tradable = std::slice::from_raw_parts(tradable_ptr, tn);
    let style_q_full = std::slice::from_raw_parts(style_q_full_ptr, t_len * n_basis * n_stocks);
    let p_out = out_mats_ptr as usize;

    // Outer parallel over dates `t in 0..t_len` (2,430 tasks compress style_q ONCE per day in L2!).
    // If `t_len < n_threads`, also split `k_count` into blocks so all 400 cores stay saturated.
    let n_threads = pool().current_num_threads().max(1);
    let n_kblocks = if t_len >= n_threads {
        1usize
    } else {
        ((n_threads + t_len - 1) / t_len).min(k_count).max(1)
    };
    let k_block = (k_count + n_kblocks - 1) / n_kblocks;
    let total_tasks = t_len * n_kblocks;

    pool().install(|| {
        (0..total_tasks).into_par_iter().for_each(|task_id| {
            let t = task_id / n_kblocks;
            let kb = task_id % n_kblocks;
            let k0 = kb * k_block;
            let k1 = (k0 + k_block).min(k_count);

            SF_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure(n_stocks, n_basis.max(1), 0);
                sc.ensure_compact(n_stocks, n_basis.max(1), false);
                let sc_ref = &mut *sc;

                let tr_row = &tradable[t * n_stocks..(t + 1) * n_stocks];
                let mut cnt = 0usize;
                for s in 0..n_stocks {
                    if tr_row[s] != 0 {
                        sc_ref.act_s[cnt] = s as u16;
                        cnt += 1;
                    }
                }
                if cnt < 50 {
                    for k in k0..k1 {
                        let out_row = std::slice::from_raw_parts_mut(
                            (p_out as *mut f32).add((k * t_len + t) * n_stocks),
                            n_stocks,
                        );
                        out_row.fill(f32::NAN);
                    }
                    return;
                }

                // Compress style_q ONCE for day `t` (~200 KB stays resident in L2 across all k in k0..k1!)
                let q_day = &style_q_full[t * n_basis * n_stocks..(t + 1) * n_basis * n_stocks];
                for b in 0..n_basis {
                    let q_src = &q_day[b * n_stocks..(b + 1) * n_stocks];
                    let q_dst = &mut sc_ref.q_cmp[b * cnt..(b + 1) * cnt];
                    for i in 0..cnt {
                        q_dst[i] = q_src[sc_ref.act_s[i] as usize];
                    }
                }

                let inv_cnt = 1.0f32 / (cnt as f32);
                let q_cmp = &sc_ref.q_cmp;

                for k in k0..k1 {
                    let in_row = &in_mats[(k * t_len + t) * n_stocks..(k * t_len + t + 1) * n_stocks];
                    let out_row = std::slice::from_raw_parts_mut(
                        (p_out as *mut f32).add((k * t_len + t) * n_stocks),
                        n_stocks,
                    );
                    out_row.fill(f32::NAN);

                    sc_ref.fin_buf.clear();
                    for i in 0..cnt {
                        let v = in_row[sc_ref.act_s[i] as usize];
                        if v.is_finite() {
                            let ku = f32_order_u32(v);
                            sc_ref.fin_buf.push(ku);
                            sc_ref.k_u32[i] = ku;
                        } else {
                            sc_ref.k_u32[i] = u32::MAX;
                        }
                        sc_ref.s_u16[i] = i as u16;
                    }
                    let n_fin = sc_ref.fin_buf.len();
                    if n_fin < 12 {
                        continue;
                    }
                    if n_fin < cnt {
                        let mid = n_fin / 2;
                        sc_ref.fin_buf.select_nth_unstable(mid);
                        let med_key = sc_ref.fin_buf[mid];
                        for i in 0..cnt {
                            if sc_ref.k_u32[i] == u32::MAX {
                                sc_ref.k_u32[i] = med_key;
                            }
                        }
                    }

                    // 1st 3-pass radix sort -> tie-averaged percentile rank
                    radix_sort_u32_idx(
                        &mut sc_ref.k_u32,
                        &mut sc_ref.s_u16,
                        &mut sc_ref.tmp_k,
                        &mut sc_ref.tmp_i,
                        cnt,
                    );
                    let mut i = 0usize;
                    while i < cnt {
                        let hi0 = sc_ref.k_u32[i];
                        let mut j = i + 1;
                        while j < cnt && sc_ref.k_u32[j] == hi0 {
                            j += 1;
                        }
                        let rk_pct = (0.5f32 * ((i + 1 + j) as f32)) * inv_cnt;
                        for p in i..j {
                            sc_ref.rk_f32[sc_ref.s_u16[p] as usize] = rk_pct;
                        }
                        i = j;
                    }

                    // 16-wide 4-way vectorized projection onto compact style_q
                    let rk_sl = &sc_ref.rk_f32[..cnt];
                    let mut b = 0usize;
                    while b + 4 <= n_basis {
                        let (d0, d1, d2, d3) = dot4_f32_16w(
                            rk_sl,
                            &q_cmp[b * cnt..(b + 1) * cnt],
                            &q_cmp[(b + 1) * cnt..(b + 2) * cnt],
                            &q_cmp[(b + 2) * cnt..(b + 3) * cnt],
                            &q_cmp[(b + 3) * cnt..(b + 4) * cnt],
                        );
                        sc_ref.proj_c[b] = d0;
                        sc_ref.proj_c[b + 1] = d1;
                        sc_ref.proj_c[b + 2] = d2;
                        sc_ref.proj_c[b + 3] = d3;
                        b += 4;
                    }
                    if b + 3 <= n_basis {
                        let (d0, d1, d2) = dot3_f32_16w(
                            rk_sl,
                            &q_cmp[b * cnt..(b + 1) * cnt],
                            &q_cmp[(b + 1) * cnt..(b + 2) * cnt],
                            &q_cmp[(b + 2) * cnt..(b + 3) * cnt],
                        );
                        sc_ref.proj_c[b] = d0;
                        sc_ref.proj_c[b + 1] = d1;
                        sc_ref.proj_c[b + 2] = d2;
                        b += 3;
                    }
                    while b < n_basis {
                        sc_ref.proj_c[b] = dot1_f32_16w(rk_sl, &q_cmp[b * cnt..(b + 1) * cnt]);
                        b += 1;
                    }

                    sc_ref.e10_f32[..cnt].copy_from_slice(&sc_ref.rk_f32[..cnt]);
                    let e_sl = &mut sc_ref.e10_f32[..cnt];
                    let mut bs = 0usize;
                    while bs + 4 <= n_basis {
                        sub4_f32_16w(
                            e_sl,
                            sc_ref.proj_c[bs],
                            sc_ref.proj_c[bs + 1],
                            sc_ref.proj_c[bs + 2],
                            sc_ref.proj_c[bs + 3],
                            &q_cmp[bs * cnt..(bs + 1) * cnt],
                            &q_cmp[(bs + 1) * cnt..(bs + 2) * cnt],
                            &q_cmp[(bs + 2) * cnt..(bs + 3) * cnt],
                            &q_cmp[(bs + 3) * cnt..(bs + 4) * cnt],
                        );
                        bs += 4;
                    }
                    if bs + 3 <= n_basis {
                        sub3_f32_16w(
                            e_sl,
                            sc_ref.proj_c[bs],
                            sc_ref.proj_c[bs + 1],
                            sc_ref.proj_c[bs + 2],
                            &q_cmp[bs * cnt..(bs + 1) * cnt],
                            &q_cmp[(bs + 1) * cnt..(bs + 2) * cnt],
                            &q_cmp[(bs + 2) * cnt..(bs + 3) * cnt],
                        );
                        bs += 3;
                    }
                    while bs < n_basis {
                        sub1_f32_16w(e_sl, sc_ref.proj_c[bs], &q_cmp[bs * cnt..(bs + 1) * cnt]);
                        bs += 1;
                    }

                    // 2nd 3-pass radix sort -> tie-averaged residual percentile rank scattered via act_s
                    for idx in 0..cnt {
                        sc_ref.k_u32[idx] = f32_order_u32(sc_ref.e10_f32[idx]);
                        sc_ref.s_u16[idx] = idx as u16;
                    }
                    radix_sort_u32_idx(
                        &mut sc_ref.k_u32,
                        &mut sc_ref.s_u16,
                        &mut sc_ref.tmp_k,
                        &mut sc_ref.tmp_i,
                        cnt,
                    );
                    let mut p0 = 0usize;
                    while p0 < cnt {
                        let hi0 = sc_ref.k_u32[p0];
                        let mut p1 = p0 + 1;
                        while p1 < cnt && sc_ref.k_u32[p1] == hi0 {
                            p1 += 1;
                        }
                        let res_pct = (0.5f32 * ((p0 + 1 + p1) as f32)) * inv_cnt;
                        for q in p0..p1 {
                            let s = sc_ref.act_s[sc_ref.s_u16[q] as usize] as usize;
                            out_row[s] = res_pct;
                        }
                        p0 = p1;
                    }
                }
            });
        });
    });
}

#[no_mangle]
pub unsafe extern "C" fn sf_fill_post_composite(
    k47_ptr: *mut f32,
    n_sq: usize,
    t_len: usize,
    n_stocks: usize,
) {
    let tn = t_len * n_stocks;
    let k47 = std::slice::from_raw_parts_mut(k47_ptr, (n_sq + 2) * tn);
    let (head, tail) = k47.split_at_mut((n_sq + 1) * tn);
    let src45 = &head[..n_sq * tn];
    let min_c = n_sq / 2;

    pool().install(|| {
        tail.par_chunks_mut(n_stocks)
            .enumerate()
            .for_each(|(t, dst_row)| {
                for s in 0..n_stocks {
                    let mut sum = 0.0f32;
                    let mut cnt = 0usize;
                    for g in 0..n_sq {
                        let v = src45[(g * t_len + t) * n_stocks + s];
                        if v.is_finite() {
                            sum += v;
                            cnt += 1;
                        }
                    }
                    dst_row[s] = if cnt >= min_c {
                        sum / (cnt as f32)
                    } else {
                        f32::NAN
                    };
                }
            });
    });
}

/// Stable 3-pass radix Spearman correlation (exact tie ordering to `legacy_spearman_corr_u64`).
/// Leaves `(k_u32[0..n], s_u16[0..n])` sorted by `y` on return when `n >= 10`!
#[inline]
fn spearman_corr_radix(
    x: &[f32],
    y: &[f32],
    k_u32: &mut [u32],
    s_u16: &mut [u16],
    tmp_k: &mut [u32],
    tmp_i: &mut [u16],
    rk_x: &mut [f64],
) -> f32 {
    let n = x.len();
    if n < 10 {
        return f32::NAN;
    }
    let nf = n as f64;
    let mean = 0.5 * (nf - 1.0);
    let denom = nf * (nf * nf - 1.0) / 12.0;
    if denom <= 1e-12 {
        return f32::NAN;
    }
    for i in 0..n {
        k_u32[i] = f32_order_u32(x[i]);
        s_u16[i] = i as u16;
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, n);
    for r in 0..n {
        rk_x[s_u16[r] as usize] = (r as f64) - mean;
    }
    for i in 0..n {
        k_u32[i] = f32_order_u32(y[i]);
        s_u16[i] = i as u16;
    }
    radix_sort_u32_idx(k_u32, s_u16, tmp_k, tmp_i, n);
    let mut dot = 0.0f64;
    for r in 0..n {
        dot += ((r as f64) - mean) * rk_x[s_u16[r] as usize];
    }
    (dot / denom) as f32
}

#[no_mangle]
pub unsafe extern "C" fn sf_eval_tail_v4_exact_backtest(
    factor_ptr: *const f32,
    k_count: usize,
    n_dates: usize,
    n_stocks: usize,
    ret_gap_ptr: *const f32,
    ret_sum_gap_ptr: *const f32,
    restrict_ptr: *const f32,
    eff_indices_ptr: *const i32,
    date_size: usize,
    gap: usize,
    portf_num: usize,
    out_top_ret_ptr: *mut f64,
    out_bot_ret_ptr: *mut f64,
    out_mkt_ew_ret_ptr: *mut f64,
    out_ratio_ptr: *mut f64,
    out_ic_every_gap_ptr: *mut f32,
    out_ic_daily_ptr: *mut f32,
) {
    if k_count == 0 || date_size == 0 || gap == 0 || n_dates == 0 || n_stocks == 0 {
        return;
    }
    let dn = n_dates * n_stocks;
    let factor = std::slice::from_raw_parts(factor_ptr, k_count * dn);
    let ret_gap = std::slice::from_raw_parts(ret_gap_ptr, dn);
    let ret_sum_gap = std::slice::from_raw_parts(ret_sum_gap_ptr, dn);
    let restrict = std::slice::from_raw_parts(restrict_ptr, dn);
    let eff_indices = std::slice::from_raw_parts(eff_indices_ptr, date_size);

    let ic_only = out_top_ret_ptr.is_null()
        && out_bot_ret_ptr.is_null()
        && out_mkt_ew_ret_ptr.is_null()
        && out_ratio_ptr.is_null();

    let p_top = out_top_ret_ptr as usize;
    let p_bot = out_bot_ret_ptr as usize;
    let p_mkt = out_mkt_ew_ret_ptr as usize;
    let p_rat = out_ratio_ptr as usize;
    let p_icg = out_ic_every_gap_ptr as usize;
    let p_icd = out_ic_daily_ptr as usize;

    let open_counts: Vec<usize> = if p_rat != 0 {
        pool().install(|| {
            (0..n_dates)
                .into_par_iter()
                .map(|d| {
                    let r_row = &restrict[d * n_stocks..(d + 1) * n_stocks];
                    let mut c = 0usize;
                    for &v in r_row {
                        if v.is_finite() && v == 0.0 {
                            c += 1;
                        }
                    }
                    c
                })
                .collect()
        })
    } else {
        Vec::new()
    };

    // 2D (ki, day_block) parallelism saturates all 400 cores even for small k_count
    let n_threads = pool().current_num_threads().max(1);
    let target_per_k = (n_threads * 2 + k_count - 1) / k_count;
    let day_block = ((date_size + target_per_k - 1) / target_per_k).clamp(4, 32);
    let n_dblocks = (date_size + day_block - 1) / day_block;
    let total_tasks = k_count * n_dblocks;

    pool().install(|| {
        (0..total_tasks).into_par_iter().for_each(|task_id| {
            let ki = task_id / n_dblocks;
            let db = task_id % n_dblocks;
            let t0 = db * day_block;
            let t1 = (t0 + day_block).min(date_size);
            let f_mat = &factor[ki * dn..(ki + 1) * dn];
            let out_base = ki * date_size;

            SF_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure_bt(n_stocks, portf_num.max(1));
                let sc_ref = &mut *sc;

                if ic_only {
                    // IC-only fast path: skips open_counts, 3rd sort, 10-decile loop, and non-rebalance filtered gather!
                    for local_t in t0..t1 {
                        if p_icg != 0 {
                            *(p_icg as *mut f32).add(out_base + local_t) = f32::NAN;
                        }
                        if p_icd != 0 {
                            *(p_icd as *mut f32).add(out_base + local_t) = f32::NAN;
                        }
                        let raw_eff_idx = eff_indices[local_t] as usize;
                        let sig_d = raw_eff_idx - 1;
                        let fut_d = sig_d + gap;

                        if p_icd != 0 && fut_d < n_dates {
                            sc_ref.bt_sig.clear();
                            sc_ref.bt_fut.clear();
                            let fs_row = &f_mat[sig_d * n_stocks..(sig_d + 1) * n_stocks];
                            let rs_row = &restrict[sig_d * n_stocks..(sig_d + 1) * n_stocks];
                            let rf_row = &ret_gap[fut_d * n_stocks..(fut_d + 1) * n_stocks];
                            let rsum_row = &ret_sum_gap[fut_d * n_stocks..(fut_d + 1) * n_stocks];
                            for s in 0..n_stocks {
                                let sv = fs_row[s];
                                let rv = rf_row[s];
                                let rsum_v = rsum_row[s];
                                let is_open = rs_row[s].is_finite() && rs_row[s] == 0.0;
                                if sv.is_finite() && rv.is_finite() && rsum_v.is_finite() && is_open {
                                    sc_ref.bt_sig.push(sv);
                                    sc_ref.bt_fut.push(rsum_v);
                                }
                            }
                            let icd = spearman_corr_radix(
                                &sc_ref.bt_fut,
                                &sc_ref.bt_sig,
                                &mut sc_ref.k_u32,
                                &mut sc_ref.s_u16,
                                &mut sc_ref.tmp_k,
                                &mut sc_ref.tmp_i,
                                &mut sc_ref.bt_rk,
                            );
                            *(p_icd as *mut f32).add(out_base + local_t) = icd;
                        }

                        if p_icg != 0 && (local_t + 1) % gap == 0 {
                            let rebal_t = (local_t / gap) * gap;
                            let held_sig_row = (eff_indices[rebal_t] as usize) - 1;
                            sc_ref.bt_sig.clear();
                            sc_ref.bt_fut.clear();
                            let h_sig_slice = &f_mat[held_sig_row * n_stocks..(held_sig_row + 1) * n_stocks];
                            let h_res_slice = &restrict[held_sig_row * n_stocks..(held_sig_row + 1) * n_stocks];
                            let cur_ret_slice = &ret_gap[raw_eff_idx * n_stocks..(raw_eff_idx + 1) * n_stocks];
                            let cur_rsum_slice = &ret_sum_gap[raw_eff_idx * n_stocks..(raw_eff_idx + 1) * n_stocks];
                            for s in 0..n_stocks {
                                let sv = h_sig_slice[s];
                                let rv = cur_ret_slice[s];
                                let is_open = h_res_slice[s].is_finite() && h_res_slice[s] == 0.0;
                                if sv.is_finite() && rv.is_finite() && is_open {
                                    sc_ref.bt_sig.push(sv);
                                    sc_ref.bt_fut.push(cur_rsum_slice[s]);
                                }
                            }
                            let icg = spearman_corr_radix(
                                &sc_ref.bt_fut,
                                &sc_ref.bt_sig,
                                &mut sc_ref.k_u32,
                                &mut sc_ref.s_u16,
                                &mut sc_ref.tmp_k,
                                &mut sc_ref.tmp_i,
                                &mut sc_ref.bt_rk,
                            );
                            *(p_icg as *mut f32).add(out_base + local_t) = icg;
                        }
                    }
                    return;
                }

                // Full exact backtest path (100% identical outputs, 3-pass radix sort, 2D parallel)
                for local_t in t0..t1 {
                    if p_top != 0 {
                        *(p_top as *mut f64).add(out_base + local_t) = 0.0;
                    }
                    if p_bot != 0 {
                        *(p_bot as *mut f64).add(out_base + local_t) = 0.0;
                    }
                    if p_mkt != 0 {
                        *(p_mkt as *mut f64).add(out_base + local_t) = 0.0;
                    }
                    if p_rat != 0 {
                        *(p_rat as *mut f64).add(out_base + local_t) = f64::NAN;
                    }
                    if p_icg != 0 {
                        *(p_icg as *mut f32).add(out_base + local_t) = f32::NAN;
                    }
                    if p_icd != 0 {
                        *(p_icd as *mut f32).add(out_base + local_t) = f32::NAN;
                    }

                    let raw_eff_idx = eff_indices[local_t] as usize;
                    let rebal_t = (local_t / gap) * gap;
                    let held_sig_row = (eff_indices[rebal_t] as usize) - 1;

                    let sig_d = raw_eff_idx - 1;
                    let fut_d = sig_d + gap;
                    if p_icd != 0 && fut_d < n_dates {
                        sc_ref.bt_sig.clear();
                        sc_ref.bt_fut.clear();
                        let fs_row = &f_mat[sig_d * n_stocks..(sig_d + 1) * n_stocks];
                        let rs_row = &restrict[sig_d * n_stocks..(sig_d + 1) * n_stocks];
                        let rf_row = &ret_gap[fut_d * n_stocks..(fut_d + 1) * n_stocks];
                        let rsum_row = &ret_sum_gap[fut_d * n_stocks..(fut_d + 1) * n_stocks];
                        for s in 0..n_stocks {
                            let sv = fs_row[s];
                            let rv = rf_row[s];
                            let rsum_v = rsum_row[s];
                            let is_open = rs_row[s].is_finite() && rs_row[s] == 0.0;
                            if sv.is_finite() && rv.is_finite() && rsum_v.is_finite() && is_open {
                                sc_ref.bt_sig.push(sv);
                                sc_ref.bt_fut.push(rsum_v);
                            }
                        }
                        let icd = spearman_corr_radix(
                            &sc_ref.bt_fut,
                            &sc_ref.bt_sig,
                            &mut sc_ref.k_u32,
                            &mut sc_ref.s_u16,
                            &mut sc_ref.tmp_k,
                            &mut sc_ref.tmp_i,
                            &mut sc_ref.bt_rk,
                        );
                        *(p_icd as *mut f32).add(out_base + local_t) = icd;
                    }

                    sc_ref.bt_sig.clear();
                    sc_ref.bt_ret.clear();
                    sc_ref.bt_fut.clear();
                    let h_sig_slice = &f_mat[held_sig_row * n_stocks..(held_sig_row + 1) * n_stocks];
                    let h_res_slice = &restrict[held_sig_row * n_stocks..(held_sig_row + 1) * n_stocks];
                    let cur_ret_slice = &ret_gap[raw_eff_idx * n_stocks..(raw_eff_idx + 1) * n_stocks];
                    let cur_rsum_slice = &ret_sum_gap[raw_eff_idx * n_stocks..(raw_eff_idx + 1) * n_stocks];

                    let mut mkt_sum = 0.0f64;
                    for s in 0..n_stocks {
                        let sv = h_sig_slice[s];
                        let rv = cur_ret_slice[s];
                        let is_open = h_res_slice[s].is_finite() && h_res_slice[s] == 0.0;
                        if sv.is_finite() && rv.is_finite() && is_open {
                            sc_ref.bt_sig.push(sv);
                            sc_ref.bt_ret.push(rv);
                            sc_ref.bt_fut.push(cur_rsum_slice[s]);
                            mkt_sum += rv as f64;
                        }
                    }

                    let stocks_num = sc_ref.bt_sig.len();
                    let mut sig_sorted = false;
                    if p_icg != 0 && (local_t + 1) % gap == 0 {
                        let icg = spearman_corr_radix(
                            &sc_ref.bt_fut,
                            &sc_ref.bt_sig,
                            &mut sc_ref.k_u32,
                            &mut sc_ref.s_u16,
                            &mut sc_ref.tmp_k,
                            &mut sc_ref.tmp_i,
                            &mut sc_ref.bt_rk,
                        );
                        *(p_icg as *mut f32).add(out_base + local_t) = icg;
                        if stocks_num >= 10 {
                            sig_sorted = true;
                        }
                    }

                    if portf_num == 0 || stocks_num < portf_num {
                        continue;
                    }
                    if p_mkt != 0 {
                        *(p_mkt as *mut f64).add(out_base + local_t) = mkt_sum / (stocks_num as f64);
                    }
                    if p_rat != 0 {
                        let valid_sym = open_counts[raw_eff_idx - 1];
                        if valid_sym > 0 {
                            *(p_rat as *mut f64).add(out_base + local_t) =
                                (stocks_num as f64) / (valid_sym as f64);
                        }
                    }

                    if p_top != 0 || p_bot != 0 {
                        if !sig_sorted {
                            for idx in 0..stocks_num {
                                sc_ref.k_u32[idx] = f32_order_u32(sc_ref.bt_sig[idx]);
                                sc_ref.s_u16[idx] = idx as u16;
                            }
                            radix_sort_u32_idx(
                                &mut sc_ref.k_u32,
                                &mut sc_ref.s_u16,
                                &mut sc_ref.tmp_k,
                                &mut sc_ref.tmp_i,
                                stocks_num,
                            );
                        }
                        let mut i = 0usize;
                        while i < stocks_num {
                            let hi0 = sc_ref.k_u32[i];
                            let mut j = i + 1;
                            while j < stocks_num && sc_ref.k_u32[j] == hi0 {
                                j += 1;
                            }
                            let avg_rk = 0.5 * ((i + 1 + j) as f64);
                            for p in i..j {
                                let orig_i = sc_ref.s_u16[p] as usize;
                                sc_ref.bt_rk[orig_i] = avg_rk;
                            }
                            i = j;
                        }

                        sc_ref.bt_gsum[..portf_num].fill(0.0);
                        sc_ref.bt_gcnt[..portf_num].fill(0);
                        let s_num_f = stocks_num as f64;
                        let p_num_f = portf_num as f64;
                        for idx in 0..stocks_num {
                            let pct = sc_ref.bt_rk[idx] / s_num_f;
                            let mut bucket = (pct * p_num_f).floor() as usize;
                            if bucket >= portf_num {
                                bucket = portf_num - 1;
                            }
                            sc_ref.bt_gsum[bucket] += sc_ref.bt_ret[idx] as f64;
                            sc_ref.bt_gcnt[bucket] += 1;
                        }
                        if p_top != 0 && sc_ref.bt_gcnt[portf_num - 1] > 0 {
                            *(p_top as *mut f64).add(out_base + local_t) =
                                sc_ref.bt_gsum[portf_num - 1] / (sc_ref.bt_gcnt[portf_num - 1] as f64);
                        }
                        if p_bot != 0 && sc_ref.bt_gcnt[0] > 0 {
                            *(p_bot as *mut f64).add(out_base + local_t) =
                                sc_ref.bt_gsum[0] / (sc_ref.bt_gcnt[0] as f64);
                        }
                    }
                }
            });
        });
    });
}
