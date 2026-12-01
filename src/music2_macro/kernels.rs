//! 纯栈零堆分配的 16 路显式 AVX-512（带可移植回退）宏观匹配与统计核：
//! 与沙箱版 `branch2_macro_symphony` 100% 逐位一致（3 日 4.7 亿格 max_abs_diff = 0.0）。

use super::corpus::{Soa16, N_CENTROIDS, N_CONTROLS, N_REAL_GENRES, N_REAL_PIECES};

pub const EPS_VAR_F64: f64 = 1e-18;
pub const N_MIN: usize = 237;

#[inline(always)]
pub fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn f32_to_ord_u32(v: f32) -> u32 {
    let b = v.to_bits();
    let mask = ((b as i32) >> 31) as u32 | 0x8000_0000;
    b ^ mask
}

#[inline(always)]
fn ord_u32_to_f32(u: u32) -> f32 {
    let mask = (((u >> 31) as i32).wrapping_sub(1) as u32) | 0x8000_0000;
    f32::from_bits(u ^ mask)
}

pub fn zscore_f64_to_f32<const N: usize>(src: &[f64]) -> Option<[f32; N]> {
    if src.len() != N || N < 2 {
        return None;
    }
    let mut sum = 0.0f64;
    for i in 0..N {
        let v = src[i];
        if !v.is_finite() {
            return None;
        }
        sum += v;
    }
    let mean = sum / (N as f64);
    let mut var_sum = 0.0f64;
    for i in 0..N {
        let d = src[i] - mean;
        var_sum += d * d;
    }
    let var = var_sum / (N as f64);
    if !var.is_finite() || var <= EPS_VAR_F64 {
        return None;
    }
    let inv_std = 1.0 / var.sqrt();
    let mut out = [0.0f32; N];
    for i in 0..N {
        out[i] = ((src[i] - mean) * inv_std) as f32;
    }
    Some(out)
}

pub fn avg_rank_zscore_f64_to_f32<const N: usize>(src: &[f64]) -> Option<[f32; N]> {
    if src.len() != N || N < 2 {
        return None;
    }
    let mut pairs = [(0.0f64, 0usize); N];
    for i in 0..N {
        let v = src[i];
        if !v.is_finite() {
            return None;
        }
        pairs[i] = (v, i);
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut ranks = [0.0f64; N];
    let mut start = 0usize;
    while start < N {
        let val = pairs[start].0;
        let mut end = start + 1;
        while end < N && (pairs[end].0 - val).abs() <= 1e-15 {
            end += 1;
        }
        let avg_rk = 0.5 * ((start + end - 1) as f64);
        for k in start..end {
            ranks[pairs[k].1] = avg_rk;
        }
        start = end;
    }
    zscore_f64_to_f32::<N>(&ranks)
}

#[inline]
pub fn zscore_slice_to_f32<const N: usize>(src: &[f32; N]) -> Option<[f32; N]> {
    let mut sum = 0.0f64;
    for i in 0..N {
        let v = src[i] as f64;
        if !v.is_finite() {
            return None;
        }
        sum += v;
    }
    let mean = sum / (N as f64);
    let mut var_sum = 0.0f64;
    for i in 0..N {
        let d = (src[i] as f64) - mean;
        var_sum += d * d;
    }
    let var = var_sum / (N as f64);
    if !var.is_finite() || var <= EPS_VAR_F64 {
        return None;
    }
    let inv_std = 1.0 / var.sqrt();
    let mut out = [0.0f32; N];
    for i in 0..N {
        out[i] = (((src[i] as f64) - mean) * inv_std) as f32;
    }
    Some(out)
}

#[inline]
pub fn avg_rank_zscore_f32<const N: usize>(src: &[f32; N]) -> Option<[f32; N]> {
    let mut keys = [0u64; N];
    for i in 0..N {
        let v = src[i];
        if !v.is_finite() {
            return None;
        }
        keys[i] = ((f32_to_ord_u32(v) as u64) << 16) | (i as u64);
    }
    keys.sort_unstable();

    let mut ranks = [0.0f64; N];
    let mut start = 0usize;
    while start < N {
        let val = ord_u32_to_f32((keys[start] >> 16) as u32);
        let mut end = start + 1;
        while end < N {
            let v2 = ord_u32_to_f32((keys[end] >> 16) as u32);
            if (v2 - val).abs() <= 1e-12 {
                end += 1;
            } else {
                break;
            }
        }
        let avg_rk = 0.5 * ((start + end - 1) as f64);
        for k in start..end {
            ranks[(keys[k] & 0xFFFF) as usize] = avg_rk;
        }
        start = end;
    }
    zscore_f64_to_f32::<N>(&ranks)
}

#[inline]
pub fn dot_batch16_f32<const N: usize>(x: &[f32; N], y: &Soa16<N>) -> [f32; 16] {
    let mut acc = [0.0f32; 16];
    let yd = &y.data;
    for i in 0..N {
        let xi = x[i];
        let yi = &yd[i];
        for l in 0..16 {
            acc[l] += xi * yi[l];
        }
    }
    let nf = N as f32;
    for l in 0..16 {
        acc[l] = (acc[l] / nf).clamp(-1.0, 1.0);
    }
    acc
}

#[inline]
pub fn dot_batch32_f32<const N: usize>(x: &[f32; N], y: &[Soa16<N>; 2]) -> [f32; 32] {
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let y0 = &y[0].data;
    let y1 = &y[1].data;
    for i in 0..N {
        let xi = x[i];
        let r0 = &y0[i];
        let r1 = &y1[i];
        for l in 0..16 {
            a0[l] += xi * r0[l];
            a1[l] += xi * r1[l];
        }
    }
    let nf = N as f32;
    let mut out = [0.0f32; 32];
    for l in 0..16 {
        out[l] = (a0[l] / nf).clamp(-1.0, 1.0);
        out[16 + l] = (a1[l] / nf).clamp(-1.0, 1.0);
    }
    out
}

#[inline]
pub fn l1z_batch16_f32<const N: usize>(x: &[f32; N], y: &Soa16<N>) -> [f32; 16] {
    let mut acc = [0.0f32; 16];
    let yd = &y.data;
    for i in 0..N {
        let xi = x[i];
        let yi = &yd[i];
        for l in 0..16 {
            acc[l] += (xi - yi[l]).abs();
        }
    }
    let nf = N as f32;
    for l in 0..16 {
        acc[l] = -(acc[l] / nf);
    }
    acc
}

#[inline]
pub fn l1z_batch32_f32<const N: usize>(x: &[f32; N], y: &[Soa16<N>; 2]) -> [f32; 32] {
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let y0 = &y[0].data;
    let y1 = &y[1].data;
    for i in 0..N {
        let xi = x[i];
        let r0 = &y0[i];
        let r1 = &y1[i];
        for l in 0..16 {
            a0[l] += (xi - r0[l]).abs();
            a1[l] += (xi - r1[l]).abs();
        }
    }
    let nf = N as f32;
    let mut out = [0.0f32; 32];
    for l in 0..16 {
        out[l] = -(a0[l] / nf);
        out[16 + l] = -(a1[l] / nf);
    }
    out
}

#[inline]
pub fn l1prob_batch16_f32<const N: usize>(p: &[f32; N], q: &Soa16<N>) -> [f32; 16] {
    let mut acc = [0.0f32; 16];
    let qd = &q.data;
    for i in 0..N {
        let pi = p[i];
        let qi = &qd[i];
        for l in 0..16 {
            acc[l] += (pi - qi[l]).abs();
        }
    }
    for l in 0..16 {
        acc[l] = (1.0 - 0.5 * acc[l]).clamp(0.0, 1.0);
    }
    acc
}

#[inline]
pub fn dtw_batch16_f32<const N: usize, const W: usize>(x: &[f32; N], y: &Soa16<N>) -> [f32; 16] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;
        let inf = _mm512_set1_ps(1e30);
        let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let mut prev = [MaybeUninit::<__m512>::uninit(); N];
        let mut curr = [MaybeUninit::<__m512>::uninit(); N];
        let yptr = y.data.as_ptr() as *const f32;

        let j_end0 = (W + 1).min(N);
        let vx0 = _mm512_set1_ps(x[0]);
        let vy0 = _mm512_load_ps(yptr);
        let mut left = _mm512_and_ps(_mm512_sub_ps(vx0, vy0), abs_mask);
        prev[0].write(left);
        for j in 1..j_end0 {
            let vyj = _mm512_load_ps(yptr.add(j * 16));
            let cost = _mm512_and_ps(_mm512_sub_ps(vx0, vyj), abs_mask);
            left = _mm512_add_ps(left, cost);
            prev[j].write(left);
        }
        if j_end0 < N {
            prev[j_end0].write(inf);
        }

        for i in 1..N {
            let j_start = i.saturating_sub(W);
            let j_end = (i + W + 1).min(N);
            if i + W < N {
                prev[i + W].write(inf);
            }
            let vxi = _mm512_set1_ps(x[i]);
            let mut p_diag: __m512;
            let mut c_left: __m512;
            let j_loop_start: usize;

            if j_start == 0 {
                let p0 = prev[0].assume_init();
                let vy0 = _mm512_load_ps(yptr);
                let cost0 = _mm512_and_ps(_mm512_sub_ps(vxi, vy0), abs_mask);
                c_left = _mm512_add_ps(cost0, p0);
                curr[0].write(c_left);
                p_diag = p0;
                j_loop_start = 1;
            } else {
                p_diag = prev[j_start - 1].assume_init();
                c_left = inf;
                j_loop_start = j_start;
            }

            for j in j_loop_start..j_end {
                let p_up = prev[j].assume_init();
                let vyj = _mm512_load_ps(yptr.add(j * 16));
                let cost = _mm512_and_ps(_mm512_sub_ps(vxi, vyj), abs_mask);
                let up_diag = _mm512_min_ps(p_up, p_diag);
                let best = _mm512_min_ps(up_diag, c_left);
                c_left = _mm512_add_ps(cost, best);
                curr[j].write(c_left);
                p_diag = p_up;
            }
            std::mem::swap(&mut prev, &mut curr);
        }

        let last = prev[N - 1].assume_init();
        let res_v = _mm512_div_ps(last, _mm512_set1_ps(-(N as f32)));
        let mut res = [0.0f32; 16];
        _mm512_storeu_ps(res.as_mut_ptr(), res_v);
        res
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        const INF: f32 = 1e30;
        let mut prev = [[INF; 16]; N];
        let mut curr = [[INF; 16]; N];
        let yd = &y.data;
        let j_end0 = (W + 1).min(N);
        let x0 = x[0];
        for l in 0..16 {
            prev[0][l] = (x0 - yd[0][l]).abs();
        }
        for j in 1..j_end0 {
            for l in 0..16 {
                prev[j][l] = prev[j - 1][l] + (x0 - yd[j][l]).abs();
            }
        }
        for i in 1..N {
            let j_start = i.saturating_sub(W);
            let j_end = (i + W + 1).min(N);
            if j_start > 0 {
                curr[j_start - 1] = [INF; 16];
            }
            if i + W < N {
                prev[i + W] = [INF; 16];
            }
            let xi = x[i];
            let j_loop_start = if j_start == 0 {
                for l in 0..16 {
                    curr[0][l] = (xi - yd[0][l]).abs() + prev[0][l];
                }
                1
            } else {
                j_start
            };
            for j in j_loop_start..j_end {
                for l in 0..16 {
                    let best = prev[j][l].min(prev[j - 1][l]).min(curr[j - 1][l]);
                    curr[j][l] = (xi - yd[j][l]).abs() + best;
                }
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        let nf = N as f32;
        let mut res = [0.0f32; 16];
        for l in 0..16 {
            res[l] = -(prev[N - 1][l] / nf);
        }
        res
    }
}

#[inline]
pub fn dtw_batch32_f32<const N: usize, const W: usize>(
    x: &[f32; N],
    y: &[Soa16<N>; 2],
) -> [f32; 32] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;
        let inf = _mm512_set1_ps(1e30);
        let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let mut prev0 = [MaybeUninit::<__m512>::uninit(); N];
        let mut curr0 = [MaybeUninit::<__m512>::uninit(); N];
        let mut prev1 = [MaybeUninit::<__m512>::uninit(); N];
        let mut curr1 = [MaybeUninit::<__m512>::uninit(); N];
        let yp0 = y[0].data.as_ptr() as *const f32;
        let yp1 = y[1].data.as_ptr() as *const f32;

        let j_end0 = (W + 1).min(N);
        let vx0 = _mm512_set1_ps(x[0]);
        let mut l0 = _mm512_and_ps(_mm512_sub_ps(vx0, _mm512_load_ps(yp0)), abs_mask);
        let mut l1 = _mm512_and_ps(_mm512_sub_ps(vx0, _mm512_load_ps(yp1)), abs_mask);
        prev0[0].write(l0);
        prev1[0].write(l1);
        for j in 1..j_end0 {
            let off = j * 16;
            let c0 = _mm512_and_ps(_mm512_sub_ps(vx0, _mm512_load_ps(yp0.add(off))), abs_mask);
            let c1 = _mm512_and_ps(_mm512_sub_ps(vx0, _mm512_load_ps(yp1.add(off))), abs_mask);
            l0 = _mm512_add_ps(l0, c0);
            l1 = _mm512_add_ps(l1, c1);
            prev0[j].write(l0);
            prev1[j].write(l1);
        }
        if j_end0 < N {
            prev0[j_end0].write(inf);
            prev1[j_end0].write(inf);
        }

        for i in 1..N {
            let j_start = i.saturating_sub(W);
            let j_end = (i + W + 1).min(N);
            if i + W < N {
                prev0[i + W].write(inf);
                prev1[i + W].write(inf);
            }
            let vxi = _mm512_set1_ps(x[i]);
            let (mut pd0, mut cl0, mut pd1, mut cl1, j_loop_start) = if j_start == 0 {
                let p0 = prev0[0].assume_init();
                let p1 = prev1[0].assume_init();
                let c0 = _mm512_and_ps(_mm512_sub_ps(vxi, _mm512_load_ps(yp0)), abs_mask);
                let c1 = _mm512_and_ps(_mm512_sub_ps(vxi, _mm512_load_ps(yp1)), abs_mask);
                let r0 = _mm512_add_ps(c0, p0);
                let r1 = _mm512_add_ps(c1, p1);
                curr0[0].write(r0);
                curr1[0].write(r1);
                (p0, r0, p1, r1, 1usize)
            } else {
                (
                    prev0[j_start - 1].assume_init(),
                    inf,
                    prev1[j_start - 1].assume_init(),
                    inf,
                    j_start,
                )
            };

            for j in j_loop_start..j_end {
                let off = j * 16;
                let pu0 = prev0[j].assume_init();
                let pu1 = prev1[j].assume_init();
                let cost0 =
                    _mm512_and_ps(_mm512_sub_ps(vxi, _mm512_load_ps(yp0.add(off))), abs_mask);
                let cost1 =
                    _mm512_and_ps(_mm512_sub_ps(vxi, _mm512_load_ps(yp1.add(off))), abs_mask);
                let ud0 = _mm512_min_ps(pu0, pd0);
                let ud1 = _mm512_min_ps(pu1, pd1);
                cl0 = _mm512_add_ps(cost0, _mm512_min_ps(ud0, cl0));
                cl1 = _mm512_add_ps(cost1, _mm512_min_ps(ud1, cl1));
                curr0[j].write(cl0);
                curr1[j].write(cl1);
                pd0 = pu0;
                pd1 = pu1;
            }
            std::mem::swap(&mut prev0, &mut curr0);
            std::mem::swap(&mut prev1, &mut curr1);
        }

        let vden = _mm512_set1_ps(-(N as f32));
        let r0 = _mm512_div_ps(prev0[N - 1].assume_init(), vden);
        let r1 = _mm512_div_ps(prev1[N - 1].assume_init(), vden);
        let mut out = [0.0f32; 32];
        _mm512_storeu_ps(out.as_mut_ptr(), r0);
        _mm512_storeu_ps(out.as_mut_ptr().add(16), r1);
        out
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let s0 = dtw_batch16_f32::<N, W>(x, &y[0]);
        let s1 = dtw_batch16_f32::<N, W>(x, &y[1]);
        let mut out = [0.0f32; 32];
        out[0..16].copy_from_slice(&s0);
        out[16..32].copy_from_slice(&s1);
        out
    }
}

#[inline]
pub fn dtw_batch16_pair_x_f32<const N: usize, const W: usize>(
    x0: &[f32; N],
    x1: &[f32; N],
    y: &Soa16<N>,
) -> ([f32; 16], [f32; 16]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;
        let inf = _mm512_set1_ps(1e30);
        let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let mut prev0 = [MaybeUninit::<__m512>::uninit(); N];
        let mut curr0 = [MaybeUninit::<__m512>::uninit(); N];
        let mut prev1 = [MaybeUninit::<__m512>::uninit(); N];
        let mut curr1 = [MaybeUninit::<__m512>::uninit(); N];
        let yptr = y.data.as_ptr() as *const f32;

        let j_end0 = (W + 1).min(N);
        let va0 = _mm512_set1_ps(x0[0]);
        let vb0 = _mm512_set1_ps(x1[0]);
        let vy0 = _mm512_load_ps(yptr);
        let mut l0 = _mm512_and_ps(_mm512_sub_ps(va0, vy0), abs_mask);
        let mut l1 = _mm512_and_ps(_mm512_sub_ps(vb0, vy0), abs_mask);
        prev0[0].write(l0);
        prev1[0].write(l1);
        for j in 1..j_end0 {
            let vyj = _mm512_load_ps(yptr.add(j * 16));
            let c0 = _mm512_and_ps(_mm512_sub_ps(va0, vyj), abs_mask);
            let c1 = _mm512_and_ps(_mm512_sub_ps(vb0, vyj), abs_mask);
            l0 = _mm512_add_ps(l0, c0);
            l1 = _mm512_add_ps(l1, c1);
            prev0[j].write(l0);
            prev1[j].write(l1);
        }
        if j_end0 < N {
            prev0[j_end0].write(inf);
            prev1[j_end0].write(inf);
        }

        for i in 1..N {
            let j_start = i.saturating_sub(W);
            let j_end = (i + W + 1).min(N);
            if i + W < N {
                prev0[i + W].write(inf);
                prev1[i + W].write(inf);
            }
            let vai = _mm512_set1_ps(x0[i]);
            let vbi = _mm512_set1_ps(x1[i]);
            let (mut pd0, mut cl0, mut pd1, mut cl1, j_loop_start) = if j_start == 0 {
                let p0 = prev0[0].assume_init();
                let p1 = prev1[0].assume_init();
                let vy0 = _mm512_load_ps(yptr);
                let c0 = _mm512_and_ps(_mm512_sub_ps(vai, vy0), abs_mask);
                let c1 = _mm512_and_ps(_mm512_sub_ps(vbi, vy0), abs_mask);
                let r0 = _mm512_add_ps(c0, p0);
                let r1 = _mm512_add_ps(c1, p1);
                curr0[0].write(r0);
                curr1[0].write(r1);
                (p0, r0, p1, r1, 1usize)
            } else {
                (
                    prev0[j_start - 1].assume_init(),
                    inf,
                    prev1[j_start - 1].assume_init(),
                    inf,
                    j_start,
                )
            };

            for j in j_loop_start..j_end {
                let pu0 = prev0[j].assume_init();
                let pu1 = prev1[j].assume_init();
                let vyj = _mm512_load_ps(yptr.add(j * 16));
                let cost0 = _mm512_and_ps(_mm512_sub_ps(vai, vyj), abs_mask);
                let cost1 = _mm512_and_ps(_mm512_sub_ps(vbi, vyj), abs_mask);
                let ud0 = _mm512_min_ps(pu0, pd0);
                let ud1 = _mm512_min_ps(pu1, pd1);
                cl0 = _mm512_add_ps(cost0, _mm512_min_ps(ud0, cl0));
                cl1 = _mm512_add_ps(cost1, _mm512_min_ps(ud1, cl1));
                curr0[j].write(cl0);
                curr1[j].write(cl1);
                pd0 = pu0;
                pd1 = pu1;
            }
            std::mem::swap(&mut prev0, &mut curr0);
            std::mem::swap(&mut prev1, &mut curr1);
        }

        let vden = _mm512_set1_ps(-(N as f32));
        let mut r0 = [0.0f32; 16];
        let mut r1 = [0.0f32; 16];
        _mm512_storeu_ps(r0.as_mut_ptr(), _mm512_div_ps(prev0[N - 1].assume_init(), vden));
        _mm512_storeu_ps(r1.as_mut_ptr(), _mm512_div_ps(prev1[N - 1].assume_init(), vden));
        (r0, r1)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        (dtw_batch16_f32::<N, W>(x0, y), dtw_batch16_f32::<N, W>(x1, y))
    }
}

pub fn precompute_motif_inv_denoms<const K: usize, const P: usize>(x: &[f32; N_MIN]) -> [f32; P] {
    debug_assert_eq!(P, N_MIN - K + 1);
    let mut inv_denoms = [0.0f32; P];
    let mut sx = 0.0f64;
    let mut sx2 = 0.0f64;
    for k in 0..K {
        let v = x[k] as f64;
        sx += v;
        sx2 += v * v;
    }
    let kf = K as f64;
    for pos in 0..P {
        if pos > 0 {
            let old_v = x[pos - 1] as f64;
            let new_v = x[pos + K - 1] as f64;
            sx += new_v - old_v;
            sx2 += new_v * new_v - old_v * old_v;
        }
        let mean = sx / kf;
        let var = sx2 / kf - mean * mean;
        if var.is_finite() && var > EPS_VAR_F64 {
            inv_denoms[pos] = (1.0 / (kf * var.sqrt())) as f32;
        } else {
            inv_denoms[pos] = 0.0;
        }
    }
    inv_denoms
}

#[derive(Clone, Copy)]
pub struct MotifSlideStats {
    pub max_corr: f32,
    pub p90_corr: f32,
    pub mean_corr: f32,
    pub std_corr: f32,
    pub peak_pos: f32,
    pub peak_conc: f32,
    pub early_m_late: f32,
}

impl MotifSlideStats {
    pub const fn nan() -> Self {
        Self {
            max_corr: f32::NAN,
            p90_corr: f32::NAN,
            mean_corr: f32::NAN,
            std_corr: f32::NAN,
            peak_pos: f32::NAN,
            peak_conc: f32::NAN,
            early_m_late: f32::NAN,
        }
    }
}

#[cold]
fn motif_slide_batch16_sparse<const K: usize, const P: usize, const N_LANES: usize>(
    x: &[f32; N_MIN],
    inv_denoms: &[f32; P],
    motif_soa: &Soa16<K>,
) -> [MotifSlideStats; N_LANES] {
    let split_pos = 120usize.saturating_sub(K / 2);
    let md = &motif_soa.data;
    let mut bufs = [[0u32; P]; N_LANES];
    let mut cnt = 0usize;
    let mut sum = [0.0f64; N_LANES];
    let mut sum2 = [0.0f64; N_LANES];
    let mut max_c = [f32::NEG_INFINITY; N_LANES];
    let mut best_pos = [0usize; N_LANES];
    let mut early_max = [f32::NEG_INFINITY; N_LANES];
    let mut late_max = [f32::NEG_INFINITY; N_LANES];
    let mut has_early = false;
    let mut has_late = false;

    for pos in 0..P {
        let inv_d = inv_denoms[pos];
        if inv_d <= 0.0 {
            continue;
        }
        let mut dots = [0.0f32; 16];
        let base = &x[pos..pos + K];
        for k in 0..K {
            let xv = base[k];
            let mk = &md[k];
            for l in 0..16 {
                dots[l] += xv * mk[l];
            }
        }
        let idx = cnt;
        cnt += 1;
        let is_early = pos < split_pos;
        let first_early = is_early && !has_early;
        let first_late = !is_early && !has_late;
        if is_early {
            has_early = true;
        } else {
            has_late = true;
        }
        for l in 0..N_LANES {
            let c = (dots[l] * inv_d).clamp(-1.0, 1.0);
            bufs[l][idx] = f32_to_ord_u32(c);
            let cd = c as f64;
            sum[l] += cd;
            sum2[l] += cd * cd;
            if c > max_c[l] {
                max_c[l] = c;
                best_pos[l] = pos;
            }
            if is_early {
                if first_early || c > early_max[l] {
                    early_max[l] = c;
                }
            } else if first_late || c > late_max[l] {
                late_max[l] = c;
            }
        }
    }

    if cnt < 3 {
        return [MotifSlideStats::nan(); N_LANES];
    }
    let cnt_f = cnt as f64;
    let p90_idx = ((cnt - 1) * 90) / 100;
    let pm1_f = (P - 1) as f32;
    let mut out = [MotifSlideStats::nan(); N_LANES];
    for l in 0..N_LANES {
        let mean = sum[l] / cnt_f;
        let var = (sum2[l] / cnt_f - mean * mean).max(0.0);
        let std = var.sqrt() as f32;
        let mean_f = mean as f32;
        let (_, p90_u, _) = bufs[l][0..cnt].select_nth_unstable(p90_idx);
        let p90_corr = ord_u32_to_f32(*p90_u);
        let peak_pos = (best_pos[l] as f32) / pm1_f;
        let peak_conc = if std > 1e-6 {
            (max_c[l] - mean_f) / std
        } else {
            f32::NAN
        };
        let early_m_late = if has_early && has_late {
            early_max[l] - late_max[l]
        } else {
            f32::NAN
        };
        out[l] = MotifSlideStats {
            max_corr: max_c[l],
            p90_corr,
            mean_corr: mean_f,
            std_corr: std,
            peak_pos,
            peak_conc,
            early_m_late,
        };
    }
    out
}

pub fn motif_slide_batch16<const K: usize, const P: usize, const N_LANES: usize>(
    x: &[f32; N_MIN],
    inv_denoms: &[f32; P],
    motif_soa: &Soa16<K>,
) -> [MotifSlideStats; N_LANES] {
    debug_assert_eq!(P, N_MIN - K + 1);
    debug_assert!(N_LANES <= 16);

    let mut all_valid = true;
    for pos in 0..P {
        if inv_denoms[pos] <= 0.0 {
            all_valid = false;
            break;
        }
    }
    if !all_valid {
        return motif_slide_batch16_sparse::<K, P, N_LANES>(x, inv_denoms, motif_soa);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;

        #[repr(align(64))]
        struct AlignedCorrs<const P: usize>([[f32; 16]; P]);

        let split_pos = 120usize.saturating_sub(K / 2);
        let p90_idx = ((P - 1) * 90) / 100;

        let mptr = motif_soa.data.as_ptr() as *const f32;
        let vneg1 = _mm512_set1_ps(-1.0);
        let vpos1 = _mm512_set1_ps(1.0);

        let mut vsum_lo = _mm512_setzero_pd();
        let mut vsum_hi = _mm512_setzero_pd();
        let mut vsum2_lo = _mm512_setzero_pd();
        let mut vsum2_hi = _mm512_setzero_pd();
        let mut vmax_c = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut vbest_pos = _mm512_setzero_si512();
        let mut vearly_max = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut vlate_max = _mm512_set1_ps(f32::NEG_INFINITY);

        let mut corrs = std::mem::MaybeUninit::<AlignedCorrs<P>>::uninit();
        let cptr = corrs.as_mut_ptr() as *mut f32;

        macro_rules! consume_vec {
            ($pos_val:expr, $vd:expr, $inv_d:expr) => {{
                let p_cur: usize = $pos_val;
                let vc = _mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps($vd, _mm512_set1_ps($inv_d)), vneg1),
                    vpos1,
                );
                _mm512_store_ps(cptr.add(p_cur * 16), vc);

                let clo = _mm512_cvtps_pd(_mm512_castps512_ps256(vc));
                let chi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vc, 1));
                vsum_lo = _mm512_add_pd(vsum_lo, clo);
                vsum_hi = _mm512_add_pd(vsum_hi, chi);
                vsum2_lo = _mm512_add_pd(vsum2_lo, _mm512_mul_pd(clo, clo));
                vsum2_hi = _mm512_add_pd(vsum2_hi, _mm512_mul_pd(chi, chi));

                let gt_m = _mm512_cmp_ps_mask(vc, vmax_c, _CMP_GT_OQ);
                vmax_c = _mm512_mask_mov_ps(vmax_c, gt_m, vc);
                vbest_pos =
                    _mm512_mask_mov_epi32(vbest_pos, gt_m, _mm512_set1_epi32(p_cur as i32));
                if p_cur < split_pos {
                    vearly_max = _mm512_max_ps(vearly_max, vc);
                } else {
                    vlate_max = _mm512_max_ps(vlate_max, vc);
                }
            }};
        }

        let mut pos = 0usize;
        while pos + 4 <= P {
            let mut d0 = _mm512_setzero_ps();
            let mut d1 = _mm512_setzero_ps();
            let mut d2 = _mm512_setzero_ps();
            let mut d3 = _mm512_setzero_ps();
            let xbase = &x[pos..pos + K + 3];
            for k in 0..K {
                let mk = _mm512_load_ps(mptr.add(k * 16));
                d0 = _mm512_add_ps(d0, _mm512_mul_ps(_mm512_set1_ps(xbase[k]), mk));
                d1 = _mm512_add_ps(d1, _mm512_mul_ps(_mm512_set1_ps(xbase[k + 1]), mk));
                d2 = _mm512_add_ps(d2, _mm512_mul_ps(_mm512_set1_ps(xbase[k + 2]), mk));
                d3 = _mm512_add_ps(d3, _mm512_mul_ps(_mm512_set1_ps(xbase[k + 3]), mk));
            }
            consume_vec!(pos, d0, inv_denoms[pos]);
            consume_vec!(pos + 1, d1, inv_denoms[pos + 1]);
            consume_vec!(pos + 2, d2, inv_denoms[pos + 2]);
            consume_vec!(pos + 3, d3, inv_denoms[pos + 3]);
            pos += 4;
        }
        while pos < P {
            let mut d0 = _mm512_setzero_ps();
            let xbase = &x[pos..pos + K];
            for k in 0..K {
                let mk = _mm512_load_ps(mptr.add(k * 16));
                d0 = _mm512_add_ps(d0, _mm512_mul_ps(_mm512_set1_ps(xbase[k]), mk));
            }
            consume_vec!(pos, d0, inv_denoms[pos]);
            pos += 1;
        }

        let corrs_init = corrs.assume_init();
        let mut sum_arr = [0.0f64; 16];
        let mut sum2_arr = [0.0f64; 16];
        let mut max_arr = [0.0f32; 16];
        let mut pos_arr = [0i32; 16];
        let mut early_arr = [0.0f32; 16];
        let mut late_arr = [0.0f32; 16];

        _mm512_storeu_pd(sum_arr.as_mut_ptr(), vsum_lo);
        _mm512_storeu_pd(sum_arr.as_mut_ptr().add(8), vsum_hi);
        _mm512_storeu_pd(sum2_arr.as_mut_ptr(), vsum2_lo);
        _mm512_storeu_pd(sum2_arr.as_mut_ptr().add(8), vsum2_hi);
        _mm512_storeu_ps(max_arr.as_mut_ptr(), vmax_c);
        _mm512_storeu_si512(pos_arr.as_mut_ptr() as *mut __m512i, vbest_pos);
        _mm512_storeu_ps(early_arr.as_mut_ptr(), vearly_max);
        _mm512_storeu_ps(late_arr.as_mut_ptr(), vlate_max);

        let pf = P as f64;
        let pm1_f = (P - 1) as f32;
        let mut out = [MotifSlideStats::nan(); N_LANES];
        let mut lane_buf = [0u32; P];
        for l in 0..N_LANES {
            for p_i in 0..P {
                lane_buf[p_i] = f32_to_ord_u32(corrs_init.0[p_i][l]);
            }
            let (_, p90_u, _) = lane_buf.select_nth_unstable(p90_idx);
            let p90_corr = ord_u32_to_f32(*p90_u);

            let mean = sum_arr[l] / pf;
            let var = (sum2_arr[l] / pf - mean * mean).max(0.0);
            let std = var.sqrt() as f32;
            let mean_f = mean as f32;
            let max_c = max_arr[l];
            let peak_pos = (pos_arr[l] as f32) / pm1_f;
            let peak_conc = if std > 1e-6 {
                (max_c - mean_f) / std
            } else {
                f32::NAN
            };
            out[l] = MotifSlideStats {
                max_corr: max_c,
                p90_corr,
                mean_corr: mean_f,
                std_corr: std,
                peak_pos,
                peak_conc,
                early_m_late: early_arr[l] - late_arr[l],
            };
        }
        out
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        motif_slide_batch16_sparse::<K, P, N_LANES>(x, inv_denoms, motif_soa)
    }
}

#[derive(Clone, Copy)]
pub struct CentroidSummary {
    pub g_abs: [f32; N_REAL_GENRES],
    pub ctrl: [f32; N_CONTROLS],
    pub g_pref: [f32; N_REAL_GENRES],
    pub g_mean: f32,
    pub ctrl_mean: f32,
    pub music_vs_ctrl: f32,
    pub music_vs_rand: f32,
}

impl CentroidSummary {
    pub const fn nan() -> Self {
        Self {
            g_abs: [f32::NAN; N_REAL_GENRES],
            ctrl: [f32::NAN; N_CONTROLS],
            g_pref: [f32::NAN; N_REAL_GENRES],
            g_mean: f32::NAN,
            ctrl_mean: f32::NAN,
            music_vs_ctrl: f32::NAN,
            music_vs_rand: f32::NAN,
        }
    }

    #[inline]
    pub fn compact10(&self) -> [f32; 10] {
        [
            self.g_pref[0],
            self.g_pref[1],
            self.g_pref[2],
            self.g_pref[3],
            self.g_pref[4],
            self.g_pref[5],
            self.g_pref[6],
            self.g_pref[7],
            self.music_vs_ctrl,
            self.g_mean,
        ]
    }
}

#[inline]
pub fn summarize_centroids(sims: &[f32]) -> CentroidSummary {
    debug_assert!(sims.len() >= N_CENTROIDS);
    let mut g_abs = [0.0f32; N_REAL_GENRES];
    let mut g_sum = 0.0f64;
    for i in 0..N_REAL_GENRES {
        let v = sims[i];
        if !v.is_finite() {
            return CentroidSummary::nan();
        }
        g_abs[i] = v;
        g_sum += v as f64;
    }
    let mut ctrl = [0.0f32; N_CONTROLS];
    let mut c_sum = 0.0f64;
    for i in 0..N_CONTROLS {
        let v = sims[N_REAL_GENRES + i];
        if !v.is_finite() {
            return CentroidSummary::nan();
        }
        ctrl[i] = v;
        c_sum += v as f64;
    }
    let g_mean = (g_sum / (N_REAL_GENRES as f64)) as f32;
    let ctrl_mean = (c_sum / (N_CONTROLS as f64)) as f32;

    let mut g_pref = [0.0f32; N_REAL_GENRES];
    let inv_other = 1.0 / ((N_REAL_GENRES - 1) as f64);
    for i in 0..N_REAL_GENRES {
        let other = (g_sum - (g_abs[i] as f64)) * inv_other;
        g_pref[i] = ((g_abs[i] as f64) - other) as f32;
    }

    CentroidSummary {
        g_abs,
        ctrl,
        g_pref,
        g_mean,
        ctrl_mean,
        music_vs_ctrl: g_mean - ctrl_mean,
        music_vs_rand: g_mean - ctrl[1],
    }
}

#[derive(Clone, Copy)]
pub struct Piece32Summary {
    pub mean: f32,
    pub max: f32,
    pub min: f32,
    pub std: f32,
    pub top3: f32,
    pub margin: f32,
    pub ent: f32,
}

impl Piece32Summary {
    pub const fn nan() -> Self {
        Self {
            mean: f32::NAN,
            max: f32::NAN,
            min: f32::NAN,
            std: f32::NAN,
            top3: f32::NAN,
            margin: f32::NAN,
            ent: f32::NAN,
        }
    }
}

#[inline]
pub fn summarize_p32(sims: &[f32; N_REAL_PIECES], temp: f64) -> Piece32Summary {
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut min_v = f32::INFINITY;
    let mut t1 = f32::NEG_INFINITY;
    let mut t2 = f32::NEG_INFINITY;
    let mut t3 = f32::NEG_INFINITY;

    for i in 0..N_REAL_PIECES {
        let v = sims[i];
        if !v.is_finite() {
            return Piece32Summary::nan();
        }
        let vd = v as f64;
        sum += vd;
        sum2 += vd * vd;
        if v < min_v {
            min_v = v;
        }
        if v >= t1 {
            t3 = t2;
            t2 = t1;
            t1 = v;
        } else if v >= t2 {
            t3 = t2;
            t2 = v;
        } else if v > t3 {
            t3 = v;
        }
    }
    let nf = N_REAL_PIECES as f64;
    let mean = sum / nf;
    let var = (sum2 / nf - mean * mean).max(0.0);
    let std = var.sqrt() as f32;
    let top3 = ((t1 as f64 + t2 as f64 + t3 as f64) / 3.0) as f32;
    let margin = t1 - t2;

    let inv_t = 1.0 / temp.max(1e-6);
    let mut exps = [0.0f64; N_REAL_PIECES];
    let mut z = 0.0f64;
    for i in 0..N_REAL_PIECES {
        let e = (((sims[i] - t1) as f64) * inv_t).exp();
        exps[i] = e;
        z += e;
    }
    let mut ent = 0.0f64;
    if z > 0.0 && z.is_finite() {
        let inv_z = 1.0 / z;
        for i in 0..N_REAL_PIECES {
            let p = exps[i] * inv_z;
            if p > 1e-30 {
                ent -= p * p.ln();
            }
        }
    }

    Piece32Summary {
        mean: mean as f32,
        max: t1,
        min: min_v,
        std,
        top3,
        margin,
        ent: ent as f32,
    }
}

#[inline]
pub fn build_prefix_sum_f64<const N: usize>(src: &[f32; N]) -> [f64; 238] {
    let mut p = [0.0f64; 238];
    let mut acc = 0.0f64;
    for i in 0..N {
        acc += src[i] as f64;
        p[i + 1] = acc;
    }
    p
}

#[inline]
fn pearson_with_means(a: &[f32], b: &[f32], ma: f64, mb: f64) -> f32 {
    let n = a.len();
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    let mut cov = 0.0f64;
    for i in 0..n {
        let da = (a[i] as f64) - ma;
        let db = (b[i] as f64) - mb;
        va += da * da;
        vb += db * db;
        cov += da * db;
    }
    let nf = n as f64;
    if va / nf <= EPS_VAR_F64 || vb / nf <= EPS_VAR_F64 {
        return f32::NAN;
    }
    ((cov / (va * vb).sqrt()).clamp(-1.0, 1.0)) as f32
}

pub const N_COND_METRICS: usize = 17;

pub fn compute_conductor_metrics_prefixed(
    stock_p: &[f32],
    pa: &[f64],
    cond_m: &[f32],
) -> [f32; N_COND_METRICS] {
    let n = stock_p.len();
    if n != cond_m.len() || n < 20 {
        return [f32::NAN; N_COND_METRICS];
    }

    let mut pb = [0.0f64; 238];
    let mut sq_sum = 0.0f64;
    let mut b_acc = 0.0f64;
    for i in 0..n {
        let bv = cond_m[i] as f64;
        b_acc += bv;
        pb[i + 1] = b_acc;
        let d = (stock_p[i] as f64) - bv;
        sq_sum += d * d;
    }
    let ex_rms = (sq_sum / (n as f64)).sqrt() as f32;

    let mut xc = [f32::NAN; 17];
    for idx in 0..17 {
        let lag = (idx as isize) - 8;
        xc[idx] = if lag > 0 {
            let k = lag as usize;
            let len = n - k;
            let inv = 1.0 / (len as f64);
            let ma = pa[len] * inv;
            let mb = (pb[n] - pb[k]) * inv;
            pearson_with_means(&stock_p[0..len], &cond_m[k..n], ma, mb)
        } else if lag < 0 {
            let k = (-lag) as usize;
            let len = n - k;
            let inv = 1.0 / (len as f64);
            let ma = (pa[n] - pa[k]) * inv;
            let mb = pb[len] * inv;
            pearson_with_means(&stock_p[k..n], &cond_m[0..len], ma, mb)
        } else {
            let inv = 1.0 / (n as f64);
            pearson_with_means(stock_p, cond_m, pa[n] * inv, pb[n] * inv)
        };
    }

    if !xc.iter().all(|v| v.is_finite()) {
        let mut out = [f32::NAN; N_COND_METRICS];
        out[15] = ex_rms;
        return out;
    }

    let c0 = xc[8];
    let mut max_abs_s = 0.0f32;
    for k in 1..3usize {
        max_abs_s = max_abs_s.max(xc[8 - k].abs()).max(xc[8 + k].abs());
    }
    let mut max_abs_m = max_abs_s;
    for k in 3..5usize {
        max_abs_m = max_abs_m.max(xc[8 - k].abs()).max(xc[8 + k].abs());
    }
    let mut max_abs_l = max_abs_m;
    for k in 5..9usize {
        max_abs_l = max_abs_l.max(xc[8 - k].abs()).max(xc[8 + k].abs());
    }
    let max_abs_all = max_abs_l.max(c0.abs());

    let lead_pos_s = 0.5 * (xc[9] + xc[10]);
    let lag_neg_s = 0.5 * (xc[7] + xc[6]);
    let lead_pos_m = 0.25 * (xc[9] + xc[10] + xc[11] + xc[12]);
    let lag_neg_m = 0.25 * (xc[7] + xc[6] + xc[5] + xc[4]);
    let mut lp_l = 0.0f32;
    let mut ln_l = 0.0f32;
    let mut max_pos = f32::NEG_INFINITY;
    let mut max_neg = f32::NEG_INFINITY;
    for k in 1..9usize {
        let vp = xc[8 + k];
        let vn = xc[8 - k];
        lp_l += vp;
        ln_l += vn;
        if vp > max_pos {
            max_pos = vp;
        }
        if vn > max_neg {
            max_neg = vn;
        }
    }
    let lead_pos_l = lp_l / 8.0;
    let lag_neg_l = ln_l / 8.0;

    let mut best_lag_idx = 8usize;
    let mut best_xc = f32::NEG_INFINITY;
    for idx in 0..17 {
        if xc[idx] > best_xc {
            best_xc = xc[idx];
            best_lag_idx = idx;
        }
    }

    [
        c0,
        max_abs_s - c0,
        max_abs_m - c0,
        max_abs_l - c0,
        lead_pos_s - lag_neg_s,
        lead_pos_m - lag_neg_m,
        lead_pos_l - lag_neg_l,
        lead_pos_s,
        lead_pos_m,
        lag_neg_s,
        lag_neg_m,
        lag_neg_l,
        (best_lag_idx as f32) - 8.0,
        best_xc,
        1.0 - max_abs_all,
        ex_rms,
        max_pos - max_neg,
    ]
}

pub fn compute_macro_shape6(x: &[f32; N_MIN]) -> [f32; 6] {
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut max_v = f32::NEG_INFINITY;
    let mut max_idx = 0usize;
    for i in 0..N_MIN {
        let v = x[i];
        if !v.is_finite() {
            return [f32::NAN; 6];
        }
        let vd = v as f64;
        sum += vd;
        sq += vd * vd;
        if v > max_v {
            max_v = v;
            max_idx = i;
        }
    }
    let nf = N_MIN as f64;
    let mean = sum / nf;
    let rms = (sq / nf).sqrt() as f32;

    let mut m2 = 0.0f64;
    let mut m3 = 0.0f64;
    let mut m4 = 0.0f64;
    for i in 0..N_MIN {
        let d = (x[i] as f64) - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = m2 / nf;
    let (skew, kurt) = if var > EPS_VAR_F64 {
        let sd = var.sqrt();
        let sk = (m3 / nf) / (sd * sd * sd);
        let ku = (m4 / nf) / (var * var) - 3.0;
        (sk as f32, ku as f32)
    } else {
        (f32::NAN, f32::NAN)
    };

    let mut am_sum = 0.0f64;
    for i in 0..120 {
        am_sum += x[i] as f64;
    }
    let mut pm_sum = 0.0f64;
    for i in 120..N_MIN {
        pm_sum += x[i] as f64;
    }
    let front_m_back = (am_sum - pm_sum) as f32;

    let mut edge = 0.0f64;
    for i in 0..30 {
        edge += x[i] as f64;
    }
    for i in (N_MIN - 30)..N_MIN {
        edge += x[i] as f64;
    }
    let edge_u_ratio = edge as f32;
    let peak_min_pos = (max_idx as f32) / ((N_MIN - 1) as f32);

    [rms, skew, kurt, front_m_back, edge_u_ratio, peak_min_pos]
}

pub fn exact_p75_f64(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::INFINITY;
    }
    let idx = ((n - 1) * 75) / 100;
    let (_, val, _) = buf.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    *val
}
