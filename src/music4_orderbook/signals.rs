//! High-performance signal processing, micro-rhythm extraction, AVX-512 8-lane SIMD DTW,
//! 48-wide batched sliding climax motifs with precomputed window stds, transposed Pearson/Spearman,
//! incremental 10-element `median_w10`, and prefix-sum `acf_16`.
//! Strict rules: zero heap allocation in hot loops, zero inclusive `0..=k` inner loops, exact f64 math.

use super::corpus::{
    PrepProb, PreparedCorpus, PreparedTarget, EPS_VAR, FFT_LEN, N_ALL_TARGETS, N_CENTROIDS,
    N_GENRES, N_PIECES, N_REAL_PIECES,
};

const SMOOTH_CLIP_LO: f64 = -3.0;
const SMOOTH_CLIP_HI: f64 = 3.0;
const MOTIF_THRESH: f64 = 0.35;

// ============================================================================
// Multi-Distance Distribution & Vector Similarities
// ============================================================================

/// Exact Jensen-Shannon similarity via precomputed H2(p), H2(q) (bit-exact on identical point masses).
#[inline]
pub fn js_sim<const K: usize>(a: &PrepProb<K>, b: &PrepProb<K>) -> f64 {
    let mut hm = 0.0;
    for i in 0..K {
        let m = 0.5 * (a.p[i] + b.p[i]);
        if m > EPS_VAR {
            hm -= m * m.log2();
        }
    }
    let jsd = (hm - 0.5 * (a.h2 + b.h2)).clamp(0.0, 1.0);
    1.0 - jsd.sqrt()
}

/// Cosine similarity for non-negative probability distributions in [0, 1].
#[inline]
pub fn cos_sim_prob<const K: usize>(a: &PrepProb<K>, b: &PrepProb<K>) -> f64 {
    let denom = a.norm * b.norm;
    if denom <= EPS_VAR {
        return 0.0;
    }
    let mut dot = 0.0;
    for i in 0..K {
        dot += a.p[i] * b.p[i];
    }
    (dot / denom).clamp(0.0, 1.0)
}

/// L1 (Total Variation) similarity for probability distributions: 1 - 0.5 * sum |p - q|.
#[inline]
pub fn l1_sim_prob<const K: usize>(a: &PrepProb<K>, b: &PrepProb<K>) -> f64 {
    let mut d = 0.0;
    for i in 0..K {
        d += (a.p[i] - b.p[i]).abs();
    }
    (1.0 - 0.5 * d).clamp(0.0, 1.0)
}

/// Exact 1D Wasserstein-1 (Earth Mover's Distance) similarity on ordered histograms.
#[inline]
pub fn w1_sim_prob<const K: usize>(a: &PrepProb<K>, b: &PrepProb<K>) -> f64 {
    let mut diff_sum = 0.0;
    let m = K - 1;
    for i in 0..m {
        diff_sum += (a.cdf[i] - b.cdf[i]).abs();
    }
    let w1 = diff_sum / (m as f64);
    (1.0 - w1).clamp(0.0, 1.0)
}

/// Signed cosine similarity mapped to [0, 1].
#[inline]
pub fn cos_sim01_arr<const K: usize>(a: &[f64; K], na: f64, b: &[f64; K], nb: f64) -> f64 {
    if na <= EPS_VAR && nb <= EPS_VAR {
        return 1.0;
    }
    if na <= EPS_VAR || nb <= EPS_VAR {
        return 0.5;
    }
    let mut dot = 0.0;
    for i in 0..K {
        dot += a[i] * b[i];
    }
    0.5 * ((dot / (na * nb)).clamp(-1.0, 1.0) + 1.0)
}

#[inline]
pub fn exp_l1_sim_arr<const K: usize>(a: &[f64; K], b: &[f64; K], scale: f64) -> f64 {
    let mut d = 0.0;
    for i in 0..K {
        d += (a[i] - b[i]).abs();
    }
    (-d / scale).exp()
}

#[inline]
pub fn rbf_sim_z8(a: &[f64; 8], b: &[f64; 8]) -> f64 {
    let mut d2 = 0.0;
    for i in 0..8 {
        let d = a[i] - b[i];
        d2 += d * d;
    }
    let scale = 8.0f64.sqrt() * 1.5;
    (-d2.sqrt() / scale).exp()
}

#[inline]
pub fn pearson_slice(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 || y.len() != n {
        return 0.0;
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    for i in 0..n {
        sx += x[i];
        sy += y[i];
    }
    let inv = 1.0 / (n as f64);
    let mx = sx * inv;
    let my = sy * inv;
    let mut vx = 0.0;
    let mut vy = 0.0;
    let mut cov = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        vx += dx * dx;
        vy += dy * dy;
        cov += dx * dy;
    }
    if vx <= EPS_VAR || vy <= EPS_VAR {
        return 0.0;
    }
    (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0)
}

pub fn zscore_pop_arr<const N: usize>(src: &[f64; N]) -> Option<[f64; N]> {
    let mut sum = 0.0;
    for i in 0..N {
        sum += src[i];
    }
    let mean = sum / (N as f64);
    let mut var = 0.0;
    for i in 0..N {
        let d = src[i] - mean;
        var += d * d;
    }
    let sd = (var / (N as f64)).sqrt();
    if sd <= EPS_VAR || !sd.is_finite() {
        return None;
    }
    let inv = 1.0 / sd;
    let mut out = [0.0f64; N];
    for i in 0..N {
        out[i] = (src[i] - mean) * inv;
    }
    Some(out)
}

pub fn normalize_l1_arr<const N: usize>(src: &[f64; N]) -> Option<[f64; N]> {
    let mut s = 0.0;
    for i in 0..N {
        if src[i].is_finite() && src[i] > 0.0 {
            s += src[i];
        }
    }
    if s <= 1e-12 || !s.is_finite() {
        return None;
    }
    let inv = 1.0 / s;
    let mut out = [0.0f64; N];
    for i in 0..N {
        let v = if src[i].is_finite() && src[i] > 0.0 {
            src[i]
        } else {
            0.0
        };
        out[i] = v * inv;
    }
    Some(out)
}

// ============================================================================
// Horizontal-SIMD Exact Sakoe-Chiba DTW (Explicit AVX-512 Dual-Chain 16-Lane,
// 8-Lane, and AVX2 4-Lane — Zero NaN-Check Overhead, Zero Dead Memset, Bit-Exact!)
// ============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
unsafe fn dtw_sim_lanes16_avx512<const N: usize>(
    x: &[f64; N],
    y0: &[[f64; 8]; N],
    y1: &[[f64; 8]; N],
    band: usize,
) -> ([f64; 8], [f64; 8]) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    let mut prev0: [MaybeUninit<__m512d>; N] = [MaybeUninit::uninit(); N];
    let mut curr0: [MaybeUninit<__m512d>; N] = [MaybeUninit::uninit(); N];
    let mut prev1: [MaybeUninit<__m512d>; N] = [MaybeUninit::uninit(); N];
    let mut curr1: [MaybeUninit<__m512d>; N] = [MaybeUninit::uninit(); N];

    let vinf = _mm512_set1_pd(f64::INFINITY);
    let j_end0 = (band + 1).min(N);
    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let vx0 = _mm512_set1_pd(x[0]);

    for j in 0..j_end0 {
        let d0 = _mm512_sub_pd(vx0, _mm512_loadu_pd(y0[j].as_ptr()));
        let d1 = _mm512_sub_pd(vx0, _mm512_loadu_pd(y1[j].as_ptr()));
        acc0 = _mm512_add_pd(acc0, _mm512_mul_pd(d0, d0));
        acc1 = _mm512_add_pd(acc1, _mm512_mul_pd(d1, d1));
        prev0[j].write(acc0);
        prev1[j].write(acc1);
    }
    if j_end0 < N {
        prev0[j_end0].write(vinf);
        prev1[j_end0].write(vinf);
    }

    for i in 1..N {
        let j_lo = i.saturating_sub(band);
        let j_hi = (i + band + 1).min(N);
        let vxi = _mm512_set1_pd(x[i]);

        let (mut cl0, mut cl1) = {
            let d0 = _mm512_sub_pd(vxi, _mm512_loadu_pd(y0[j_lo].as_ptr()));
            let d1 = _mm512_sub_pd(vxi, _mm512_loadu_pd(y1[j_lo].as_ptr()));
            let dd0 = _mm512_mul_pd(d0, d0);
            let dd1 = _mm512_mul_pd(d1, d1);
            if j_lo == 0 {
                let c0 = _mm512_add_pd(dd0, prev0[0].assume_init());
                let c1 = _mm512_add_pd(dd1, prev1[0].assume_init());
                curr0[0].write(c0);
                curr1[0].write(c1);
                (c0, c1)
            } else {
                let best0 = _mm512_min_pd(prev0[j_lo].assume_init(), prev0[j_lo - 1].assume_init());
                let best1 = _mm512_min_pd(prev1[j_lo].assume_init(), prev1[j_lo - 1].assume_init());
                let c0 = _mm512_add_pd(dd0, best0);
                let c1 = _mm512_add_pd(dd1, best1);
                curr0[j_lo].write(c0);
                curr1[j_lo].write(c1);
                (c0, c1)
            }
        };

        let mut pd0 = prev0[j_lo].assume_init();
        let mut pd1 = prev1[j_lo].assume_init();
        for j in (j_lo + 1)..j_hi {
            let pv0 = prev0[j].assume_init();
            let pv1 = prev1[j].assume_init();
            let up0 = _mm512_min_pd(pv0, pd0);
            let up1 = _mm512_min_pd(pv1, pd1);
            pd0 = pv0;
            pd1 = pv1;
            let d0 = _mm512_sub_pd(vxi, _mm512_loadu_pd(y0[j].as_ptr()));
            let d1 = _mm512_sub_pd(vxi, _mm512_loadu_pd(y1[j].as_ptr()));
            let dd0 = _mm512_mul_pd(d0, d0);
            let dd1 = _mm512_mul_pd(d1, d1);
            cl0 = _mm512_add_pd(dd0, _mm512_min_pd(up0, cl0));
            cl1 = _mm512_add_pd(dd1, _mm512_min_pd(up1, cl1));
            curr0[j].write(cl0);
            curr1[j].write(cl1);
        }
        if j_hi < N {
            curr0[j_hi].write(vinf);
            curr1[j_hi].write(vinf);
        }
        std::mem::swap(&mut prev0, &mut curr0);
        std::mem::swap(&mut prev1, &mut curr1);
    }

    let mut raw0 = [0.0f64; 8];
    let mut raw1 = [0.0f64; 8];
    _mm512_storeu_pd(raw0.as_mut_ptr(), prev0[N - 1].assume_init());
    _mm512_storeu_pd(raw1.as_mut_ptr(), prev1[N - 1].assume_init());
    let inv_n = 1.0 / (N as f64);
    let mut out0 = [0.0f64; 8];
    let mut out1 = [0.0f64; 8];
    for l in 0..8 {
        out0[l] = (-0.5 * (raw0[l] * inv_n).sqrt()).exp();
        out1[l] = (-0.5 * (raw1[l] * inv_n).sqrt()).exp();
    }
    (out0, out1)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
unsafe fn dtw_sim_lanes8_avx512<const N: usize>(
    x: &[f64; N],
    y: &[[f64; 8]; N],
    band: usize,
) -> [f64; 8] {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    let mut prev: [MaybeUninit<__m512d>; N] = [MaybeUninit::uninit(); N];
    let mut curr: [MaybeUninit<__m512d>; N] = [MaybeUninit::uninit(); N];

    let vinf = _mm512_set1_pd(f64::INFINITY);
    let j_end0 = (band + 1).min(N);
    let mut acc = _mm512_setzero_pd();
    let vx0 = _mm512_set1_pd(x[0]);

    for j in 0..j_end0 {
        let d = _mm512_sub_pd(vx0, _mm512_loadu_pd(y[j].as_ptr()));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(d, d));
        prev[j].write(acc);
    }
    if j_end0 < N {
        prev[j_end0].write(vinf);
    }

    for i in 1..N {
        let j_lo = i.saturating_sub(band);
        let j_hi = (i + band + 1).min(N);
        let vxi = _mm512_set1_pd(x[i]);

        let mut cl = {
            let d = _mm512_sub_pd(vxi, _mm512_loadu_pd(y[j_lo].as_ptr()));
            let dd = _mm512_mul_pd(d, d);
            let c = if j_lo == 0 {
                _mm512_add_pd(dd, prev[0].assume_init())
            } else {
                let best = _mm512_min_pd(prev[j_lo].assume_init(), prev[j_lo - 1].assume_init());
                _mm512_add_pd(dd, best)
            };
            curr[j_lo].write(c);
            c
        };

        let mut pd = prev[j_lo].assume_init();
        for j in (j_lo + 1)..j_hi {
            let pv = prev[j].assume_init();
            let up = _mm512_min_pd(pv, pd);
            pd = pv;
            let d = _mm512_sub_pd(vxi, _mm512_loadu_pd(y[j].as_ptr()));
            let dd = _mm512_mul_pd(d, d);
            cl = _mm512_add_pd(dd, _mm512_min_pd(up, cl));
            curr[j].write(cl);
        }
        if j_hi < N {
            curr[j_hi].write(vinf);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mut raw = [0.0f64; 8];
    _mm512_storeu_pd(raw.as_mut_ptr(), prev[N - 1].assume_init());
    let inv_n = 1.0 / (N as f64);
    let mut out = [0.0f64; 8];
    for l in 0..8 {
        out[l] = (-0.5 * (raw[l] * inv_n).sqrt()).exp();
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn dtw_sim_lanes4_avx2<const N: usize>(
    x: &[f64; N],
    y: &[[f64; 4]; N],
    band: usize,
) -> [f64; 4] {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    let mut prev: [MaybeUninit<__m256d>; N] = [MaybeUninit::uninit(); N];
    let mut curr: [MaybeUninit<__m256d>; N] = [MaybeUninit::uninit(); N];

    let vinf = _mm256_set1_pd(f64::INFINITY);
    let j_end0 = (band + 1).min(N);
    let mut acc = _mm256_setzero_pd();
    let vx0 = _mm256_set1_pd(x[0]);

    for j in 0..j_end0 {
        let d = _mm256_sub_pd(vx0, _mm256_loadu_pd(y[j].as_ptr()));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(d, d));
        prev[j].write(acc);
    }
    if j_end0 < N {
        prev[j_end0].write(vinf);
    }

    for i in 1..N {
        let j_lo = i.saturating_sub(band);
        let j_hi = (i + band + 1).min(N);
        let vxi = _mm256_set1_pd(x[i]);

        let mut cl = {
            let d = _mm256_sub_pd(vxi, _mm256_loadu_pd(y[j_lo].as_ptr()));
            let dd = _mm256_mul_pd(d, d);
            let c = if j_lo == 0 {
                _mm256_add_pd(dd, prev[0].assume_init())
            } else {
                let best = _mm256_min_pd(prev[j_lo].assume_init(), prev[j_lo - 1].assume_init());
                _mm256_add_pd(dd, best)
            };
            curr[j_lo].write(c);
            c
        };

        let mut pd = prev[j_lo].assume_init();
        for j in (j_lo + 1)..j_hi {
            let pv = prev[j].assume_init();
            let up = _mm256_min_pd(pv, pd);
            pd = pv;
            let d = _mm256_sub_pd(vxi, _mm256_loadu_pd(y[j].as_ptr()));
            let dd = _mm256_mul_pd(d, d);
            cl = _mm256_add_pd(dd, _mm256_min_pd(up, cl));
            curr[j].write(cl);
        }
        if j_hi < N {
            curr[j_hi].write(vinf);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mut raw = [0.0f64; 4];
    _mm256_storeu_pd(raw.as_mut_ptr(), prev[N - 1].assume_init());
    let inv_n = 1.0 / (N as f64);
    let mut out = [0.0f64; 4];
    for l in 0..4 {
        out[l] = (-0.5 * (raw[l] * inv_n).sqrt()).exp();
    }
    out
}

/// Portable scalar fallback for non-AVX-512 targets.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
pub fn dtw_sim_lanes<const N: usize, const LANES: usize>(
    x: &[f64; N],
    y: &[[f64; LANES]; N],
    band: usize,
) -> [f64; LANES] {
    let mut prev = [[f64::INFINITY; LANES]; N];
    let mut curr = [[f64::INFINITY; LANES]; N];

    let j_end0 = (band + 1).min(N);
    let mut acc = [0.0f64; LANES];
    let x0 = x[0];
    for j in 0..j_end0 {
        let yj = &y[j];
        for l in 0..LANES {
            let d = x0 - yj[l];
            acc[l] += d * d;
            prev[j][l] = acc[l];
        }
    }
    if j_end0 < N {
        prev[j_end0] = [f64::INFINITY; LANES];
    }

    for i in 1..N {
        let j_lo = i.saturating_sub(band);
        let j_hi = (i + band + 1).min(N);
        let xi = x[i];

        {
            let yj = &y[j_lo];
            if j_lo == 0 {
                let pv = &prev[0];
                let cv = &mut curr[0];
                for l in 0..LANES {
                    let d = xi - yj[l];
                    cv[l] = d * d + pv[l];
                }
            } else {
                let pv = &prev[j_lo];
                let pd = &prev[j_lo - 1];
                let cv = &mut curr[j_lo];
                for l in 0..LANES {
                    let d = xi - yj[l];
                    let best = pv[l].min(pd[l]);
                    cv[l] = d * d + best;
                }
            }
        }

        for j in (j_lo + 1)..j_hi {
            let yj = &y[j];
            let pv = &prev[j];
            let pd = &prev[j - 1];
            let cl = curr[j - 1];
            let cv = &mut curr[j];
            for l in 0..LANES {
                let d = xi - yj[l];
                let up = pv[l].min(pd[l]);
                cv[l] = d * d + up.min(cl[l]);
            }
        }
        if j_hi < N {
            curr[j_hi] = [f64::INFINITY; LANES];
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let inv_n = 1.0 / (N as f64);
    let mut out = [0.0f64; LANES];
    for l in 0..LANES {
        let rmse = (prev[N - 1][l] * inv_n).sqrt();
        out[l] = (-0.5 * rmse).exp();
    }
    out
}

/// Evaluate DTW across all 48 targets (36 pieces + 12 centroids) in 3 dual-chain 16-lane AVX-512 passes.
#[inline]
pub fn dtw_all48<const N: usize>(
    x: &[f64; N],
    t8_blocks: &[[[f64; 8]; N]; 6],
    band: usize,
) -> ([f64; N_PIECES], [f64; N_CENTROIDS]) {
    let mut all = [0.0f64; N_ALL_TARGETS];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        for pair in 0..3 {
            let b0 = pair * 2;
            let (r0, r1) = dtw_sim_lanes16_avx512::<N>(x, &t8_blocks[b0], &t8_blocks[b0 + 1], band);
            let base = b0 * 8;
            all[base..base + 8].copy_from_slice(&r0);
            all[base + 8..base + 16].copy_from_slice(&r1);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        for b in 0..6 {
            let res = dtw_sim_lanes::<N, 8>(x, &t8_blocks[b], band);
            all[b * 8..(b + 1) * 8].copy_from_slice(&res);
        }
    }
    let mut p = [0.0f64; N_PIECES];
    p.copy_from_slice(&all[0..N_PIECES]);
    let mut c = [0.0f64; N_CENTROIDS];
    c.copy_from_slice(&all[N_PIECES..N_ALL_TARGETS]);
    (p, c)
}

/// Evaluate DTW across 12 centroids (AVX-512 8-lane + AVX2 4-lane, zero wasted lanes).
#[inline]
pub fn dtw_cent12<const N: usize>(
    x: &[f64; N],
    c8: &[[f64; 8]; N],
    c4: &[[f64; 4]; N],
    band: usize,
) -> [f64; N_CENTROIDS] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    let (r8, r4) = unsafe {
        (
            dtw_sim_lanes8_avx512::<N>(x, c8, band),
            dtw_sim_lanes4_avx2::<N>(x, c4, band),
        )
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    let (r8, r4) = (
        dtw_sim_lanes::<N, 8>(x, c8, band),
        dtw_sim_lanes::<N, 4>(x, c4, band),
    );
    let mut out = [0.0f64; N_CENTROIDS];
    out[0..8].copy_from_slice(&r8);
    out[8..12].copy_from_slice(&r4);
    out
}

// ============================================================================
// Batched Transposed Pearson/Spearman & 4-Window Register-Blocked AVX-512 Motifs
// ============================================================================

#[inline]
pub fn dot_corr01_batch<const N: usize, const M: usize>(
    u: &[f64; N],
    u_ok: bool,
    v_t: &[[f64; M]; N],
    v_ok: &[bool; M],
) -> [f64; M] {
    if !u_ok {
        return [0.5; M];
    }
    let mut acc = [0.0f64; M];
    for i in 0..N {
        let ui = u[i];
        let row = &v_t[i];
        for t in 0..M {
            acc[t] += ui * row[t];
        }
    }
    let mut out = [0.5f64; M];
    for t in 0..M {
        if v_ok[t] {
            out[t] = 0.5 * (acc[t].clamp(-1.0, 1.0) + 1.0);
        }
    }
    out
}

/// Prefix sums on stack for any N <= 237 (zero heap allocations).
pub struct PrefixSq<const N: usize> {
    pub px: [f64; 238],
    pub px2: [f64; 238],
}

impl<const N: usize> PrefixSq<N> {
    #[inline]
    pub fn new(z: &[f64; N]) -> Self {
        let mut px = [0.0f64; 238];
        let mut px2 = [0.0f64; 238];
        let mut s = 0.0;
        let mut s2 = 0.0;
        for i in 0..N {
            let v = z[i];
            s += v;
            s2 += v * v;
            px[i + 1] = s;
            px2[i + 1] = s2;
        }
        Self { px, px2 }
    }
}

/// 4-window register-blocked AVX-512 sliding climax motif correlation across `M` targets (`M` multiple of 8 or 12)!
/// Loads `ym_t` 4x fewer times, saturates ZMM FMAs, and uses branchless `_mm512_max_pd` / `_mm512_min_pd`.
#[inline]
pub fn motif_max_corr01_batch<const N: usize, const L: usize, const M: usize>(
    z: &[f64; N],
    pre: &PrefixSq<N>,
    ym_t: &[[f64; M]; L],
    ym_ok: &[bool; M],
) -> [f64; M] {
    let inv_l = 1.0 / (L as f64);
    let n_win = N - L + 1;
    let mut inv_sds = [0.0f64; 238];
    for w in 0..n_win {
        let sx = pre.px[w + L] - pre.px[w];
        let sx2 = pre.px2[w + L] - pre.px2[w];
        let vx = sx2 - (sx * sx) * inv_l;
        if vx > EPS_VAR {
            inv_sds[w] = 1.0 / vx.sqrt();
        }
    }

    let mut best_r = [-1.0f64; M];

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let vneg1 = _mm512_set1_pd(-1.0);
        let vpos1 = _mm512_set1_pd(1.0);

        let mut t0 = 0usize;
        // 16-wide ZMMx2 tiles (for M=48 -> 3 tiles of 16)
        while t0 + 16 <= M {
            let mut b_a = vneg1;
            let mut b_b = vneg1;
            let mut w = 0usize;
            while w + 4 <= n_win {
                let mut a0 = _mm512_setzero_pd();
                let mut b0 = _mm512_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                let mut b1 = _mm512_setzero_pd();
                let mut a2 = _mm512_setzero_pd();
                let mut b2 = _mm512_setzero_pd();
                let mut a3 = _mm512_setzero_pd();
                let mut b3 = _mm512_setzero_pd();
                let zp = z.as_ptr().add(w);
                for j in 0..L {
                    let yp = ym_t[j].as_ptr().add(t0);
                    let ya = _mm512_loadu_pd(yp);
                    let yb = _mm512_loadu_pd(yp.add(8));
                    let z0 = _mm512_set1_pd(*zp.add(j));
                    let z1 = _mm512_set1_pd(*zp.add(j + 1));
                    let z2 = _mm512_set1_pd(*zp.add(j + 2));
                    let z3 = _mm512_set1_pd(*zp.add(j + 3));
                    a0 = _mm512_add_pd(a0, _mm512_mul_pd(z0, ya));
                    b0 = _mm512_add_pd(b0, _mm512_mul_pd(z0, yb));
                    a1 = _mm512_add_pd(a1, _mm512_mul_pd(z1, ya));
                    b1 = _mm512_add_pd(b1, _mm512_mul_pd(z1, yb));
                    a2 = _mm512_add_pd(a2, _mm512_mul_pd(z2, ya));
                    b2 = _mm512_add_pd(b2, _mm512_mul_pd(z2, yb));
                    a3 = _mm512_add_pd(a3, _mm512_mul_pd(z3, ya));
                    b3 = _mm512_add_pd(b3, _mm512_mul_pd(z3, yb));
                }
                let s0 = _mm512_set1_pd(inv_sds[w]);
                let s1 = _mm512_set1_pd(inv_sds[w + 1]);
                let s2 = _mm512_set1_pd(inv_sds[w + 2]);
                let s3 = _mm512_set1_pd(inv_sds[w + 3]);
                let r0a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a0, s0), vneg1), vpos1);
                let r1a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a1, s1), vneg1), vpos1);
                let r2a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a2, s2), vneg1), vpos1);
                let r3a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a3, s3), vneg1), vpos1);
                b_a = _mm512_max_pd(b_a, _mm512_max_pd(_mm512_max_pd(r0a, r1a), _mm512_max_pd(r2a, r3a)));

                let r0b = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(b0, s0), vneg1), vpos1);
                let r1b = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(b1, s1), vneg1), vpos1);
                let r2b = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(b2, s2), vneg1), vpos1);
                let r3b = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(b3, s3), vneg1), vpos1);
                b_b = _mm512_max_pd(b_b, _mm512_max_pd(_mm512_max_pd(r0b, r1b), _mm512_max_pd(r2b, r3b)));
                w += 4;
            }
            while w < n_win {
                let mut a0 = _mm512_setzero_pd();
                let mut b0 = _mm512_setzero_pd();
                let zp = z.as_ptr().add(w);
                for j in 0..L {
                    let yp = ym_t[j].as_ptr().add(t0);
                    let z0 = _mm512_set1_pd(*zp.add(j));
                    a0 = _mm512_add_pd(a0, _mm512_mul_pd(z0, _mm512_loadu_pd(yp)));
                    b0 = _mm512_add_pd(b0, _mm512_mul_pd(z0, _mm512_loadu_pd(yp.add(8))));
                }
                let s0 = _mm512_set1_pd(inv_sds[w]);
                let r0a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a0, s0), vneg1), vpos1);
                let r0b = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(b0, s0), vneg1), vpos1);
                b_a = _mm512_max_pd(b_a, r0a);
                b_b = _mm512_max_pd(b_b, r0b);
                w += 1;
            }
            _mm512_storeu_pd(best_r.as_mut_ptr().add(t0), b_a);
            _mm512_storeu_pd(best_r.as_mut_ptr().add(t0 + 8), b_b);
            t0 += 16;
        }
        // Remaining 12-wide tile (for M=12: 8-lane ZMM + 4-lane YMM fused!)
        if t0 + 12 == M {
            let vneg1_4 = _mm256_set1_pd(-1.0);
            let vpos1_4 = _mm256_set1_pd(1.0);
            let mut b_a = vneg1;
            let mut b_b = vneg1_4;
            let mut w = 0usize;
            while w + 4 <= n_win {
                let mut a0 = _mm512_setzero_pd();
                let mut b0 = _mm256_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                let mut b1 = _mm256_setzero_pd();
                let mut a2 = _mm512_setzero_pd();
                let mut b2 = _mm256_setzero_pd();
                let mut a3 = _mm512_setzero_pd();
                let mut b3 = _mm256_setzero_pd();
                let zp = z.as_ptr().add(w);
                for j in 0..L {
                    let yp = ym_t[j].as_ptr().add(t0);
                    let ya = _mm512_loadu_pd(yp);
                    let yb = _mm256_loadu_pd(yp.add(8));
                    let z0 = *zp.add(j);
                    let z1 = *zp.add(j + 1);
                    let z2 = *zp.add(j + 2);
                    let z3 = *zp.add(j + 3);
                    a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd(z0), ya));
                    b0 = _mm256_add_pd(b0, _mm256_mul_pd(_mm256_set1_pd(z0), yb));
                    a1 = _mm512_add_pd(a1, _mm512_mul_pd(_mm512_set1_pd(z1), ya));
                    b1 = _mm256_add_pd(b1, _mm256_mul_pd(_mm256_set1_pd(z1), yb));
                    a2 = _mm512_add_pd(a2, _mm512_mul_pd(_mm512_set1_pd(z2), ya));
                    b2 = _mm256_add_pd(b2, _mm256_mul_pd(_mm256_set1_pd(z2), yb));
                    a3 = _mm512_add_pd(a3, _mm512_mul_pd(_mm512_set1_pd(z3), ya));
                    b3 = _mm256_add_pd(b3, _mm256_mul_pd(_mm256_set1_pd(z3), yb));
                }
                let s0 = inv_sds[w];
                let s1 = inv_sds[w + 1];
                let s2 = inv_sds[w + 2];
                let s3 = inv_sds[w + 3];
                let r0a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a0, _mm512_set1_pd(s0)), vneg1), vpos1);
                let r1a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a1, _mm512_set1_pd(s1)), vneg1), vpos1);
                let r2a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a2, _mm512_set1_pd(s2)), vneg1), vpos1);
                let r3a = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a3, _mm512_set1_pd(s3)), vneg1), vpos1);
                b_a = _mm512_max_pd(b_a, _mm512_max_pd(_mm512_max_pd(r0a, r1a), _mm512_max_pd(r2a, r3a)));

                let r0b = _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(b0, _mm256_set1_pd(s0)), vneg1_4), vpos1_4);
                let r1b = _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(b1, _mm256_set1_pd(s1)), vneg1_4), vpos1_4);
                let r2b = _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(b2, _mm256_set1_pd(s2)), vneg1_4), vpos1_4);
                let r3b = _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(b3, _mm256_set1_pd(s3)), vneg1_4), vpos1_4);
                b_b = _mm256_max_pd(b_b, _mm256_max_pd(_mm256_max_pd(r0b, r1b), _mm256_max_pd(r2b, r3b)));
                w += 4;
            }
            while w < n_win {
                let mut a0 = _mm512_setzero_pd();
                let mut b0 = _mm256_setzero_pd();
                let zp = z.as_ptr().add(w);
                for j in 0..L {
                    let yp = ym_t[j].as_ptr().add(t0);
                    let z0 = *zp.add(j);
                    a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd(z0), _mm512_loadu_pd(yp)));
                    b0 = _mm256_add_pd(
                        b0,
                        _mm256_mul_pd(_mm256_set1_pd(z0), _mm256_loadu_pd(yp.add(8))),
                    );
                }
                let s0 = inv_sds[w];
                b_a = _mm512_max_pd(
                    b_a,
                    _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(a0, _mm512_set1_pd(s0)), vneg1), vpos1),
                );
                b_b = _mm256_max_pd(
                    b_b,
                    _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(b0, _mm256_set1_pd(s0)), vneg1_4), vpos1_4),
                );
                w += 1;
            }
            _mm512_storeu_pd(best_r.as_mut_ptr().add(t0), b_a);
            _mm256_storeu_pd(best_r.as_mut_ptr().add(t0 + 8), b_b);
            t0 += 12;
        }
        // Generic tail (if M not multiple of 16 or 12)
        if t0 < M {
            for w in 0..n_win {
                let inv_sd = inv_sds[w];
                let mut dots = [0.0f64; M];
                for j in 0..L {
                    let zv = z[w + j];
                    let row = &ym_t[j];
                    for t in t0..M {
                        dots[t] += zv * row[t];
                    }
                }
                for t in t0..M {
                    let r = (dots[t] * inv_sd).clamp(-1.0, 1.0);
                    if r > best_r[t] {
                        best_r[t] = r;
                    }
                }
            }
        }
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        for w in 0..n_win {
            let inv_sd = inv_sds[w];
            let mut dots = [0.0f64; M];
            let slice = &z[w..w + L];
            for j in 0..L {
                let zv = slice[j];
                let row = &ym_t[j];
                for t in 0..M {
                    dots[t] += zv * row[t];
                }
            }
            for t in 0..M {
                let r = (dots[t] * inv_sd).clamp(-1.0, 1.0);
                if r > best_r[t] {
                    best_r[t] = r;
                }
            }
        }
    }

    let mut out = [0.5f64; M];
    for t in 0..M {
        if ym_ok[t] {
            out[t] = 0.5 * (best_r[t] + 1.0);
        }
    }
    out
}

/// Shape diagnostics for a 64-beat standardized curve: (skew, kurt, peak_pos_01).
#[inline]
pub fn curve_shape_64(z64: &[f64; 64]) -> (f64, f64, f64) {
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for i in 0..64 {
        let v = z64[i];
        let v2 = v * v;
        m3 += v2 * v;
        m4 += v2 * v2;
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (m3 / 64.0, m4 / 64.0 - 3.0, (best_i as f64) / 63.0)
}

// ============================================================================
// Micro-Rhythm V2 Feature Extraction (Zero Alloc, Incremental Median10, Prefix ACF)
// ============================================================================

#[inline(always)]
fn bin_idx_16(v: f64, lo: f64, hi: f64, inv_w: f64) -> usize {
    let xc = v.clamp(lo, hi);
    (((xc - lo) * inv_w).floor() as isize).clamp(0, 15) as usize
}

#[inline]
fn counts_to_prob_16(counts: &[u64; 16], n: usize) -> PrepProb<16> {
    if n == 0 {
        return PrepProb::from_raw([0.0625; 16]);
    }
    let inv_n = 1.0 / (n as f64);
    let mut out = [0.0f64; 16];
    for i in 0..16 {
        out[i] = (counts[i] as f64) * inv_n;
    }
    PrepProb::from_raw(out)
}

/// Fused single-pass smooth-window histogram + PVI (zero intermediate Vec write/read!).
#[inline]
fn compute_smooth_win_fused(dt: &[f64], csum: &[f64], w: usize) -> Option<(PrepProb<16>, f64)> {
    let n = dt.len();
    if n < w + 3 {
        return None;
    }
    let l = n - w;
    let inv_w_win = 1.0 / (w as f64);
    let inv_bin = 16.0 / (SMOOTH_CLIP_HI - SMOOTH_CLIP_LO);
    let mut counts = [0u64; 16];
    let mut sum_abs = 0.0;
    for i in w..n {
        let loc_m = (csum[i] - csum[i - w]) * inv_w_win;
        let ui = (dt[i] / loc_m).log2();
        sum_abs += ui.abs();
        counts[bin_idx_16(ui, SMOOTH_CLIP_LO, SMOOTH_CLIP_HI, inv_bin)] += 1;
    }
    Some((counts_to_prob_16(&counts, l), sum_abs / (l as f64)))
}

/// Incremental 10-element sorted window for `median_w10`: removes `old`, inserts `new` in O(10) shifts!
/// Maintains the EXACT same 10 sorted floats as sorting `dt[i-10..i]` from scratch (bit-exact!).
#[inline]
fn compute_median_w10_fused(dt: &[f64]) -> (PrepProb<16>, f64) {
    let n = dt.len();
    let l10 = n - 10;
    let mut win = [0.0f64; 10];
    win.copy_from_slice(&dt[0..10]);
    for i in 1..10 {
        let key = win[i];
        let mut j = i;
        while j > 0 && win[j - 1] > key {
            win[j] = win[j - 1];
            j -= 1;
        }
        win[j] = key;
    }

    let inv_bin = 16.0 / (SMOOTH_CLIP_HI - SMOOTH_CLIP_LO);
    let mut counts = [0u64; 16];
    let mut sum_abs = 0.0;

    for i in 10..n {
        let med = 0.5 * (win[4] + win[5]);
        let dti = dt[i];
        let um = (dti / med).log2();
        sum_abs += um.abs();
        counts[bin_idx_16(um, SMOOTH_CLIP_LO, SMOOTH_CLIP_HI, inv_bin)] += 1;

        if i + 1 < n {
            // Replace dt[i - 10] with dti while preserving sorted order
            let old = dt[i - 10];
            if old != dti {
                let mut pos = 0usize;
                while pos < 9 && win[pos] != old {
                    pos += 1;
                }
                if dti > old {
                    while pos < 9 && win[pos + 1] < dti {
                        win[pos] = win[pos + 1];
                        pos += 1;
                    }
                    win[pos] = dti;
                } else {
                    while pos > 0 && win[pos - 1] > dti {
                        win[pos] = win[pos - 1];
                        pos -= 1;
                    }
                    win[pos] = dti;
                }
            }
        }
    }
    (counts_to_prob_16(&counts, l10), sum_abs / (l10 as f64))
}

pub struct MicroFeaturesV2 {
    pub smooth_w3: PrepProb<16>,
    pub smooth_w5: PrepProb<16>,
    pub smooth_w10: PrepProb<16>,
    pub smooth_w20: Option<PrepProb<16>>,
    pub smooth_w50: Option<PrepProb<16>>,
    pub median_w10: PrepProb<16>,
    pub raw_ratio: PrepProb<16>,
    pub motif_trans_9: PrepProb<9>,
    pub motif_trigram_27: PrepProb<27>,
    pub spec_bands_8: PrepProb<8>,
    pub spec_bands_16: PrepProb<16>,
    pub acf_16: [f64; 16],
    pub acf_norm: f64,
    pub ms_raw: [f64; 8],
    pub ms_z: [f64; 8],
    pub ms_z_norm: f64,
    pub pvi_w3: f64,
    pub pvi_w5: f64,
    pub pvi_w20: f64,
    pub med_pvi_w10: f64,
    pub med_ent_w10: f64,
    pub tg_ent: f64,
}

/// Extract full V2 micro-rhythm features reusing caller's `csum_buf` and `u_buf` (zero per-call allocs!).
/// When `is_full == false` (68 sub-segments per stock), skips unused `w3/w5/w20/w50/raw_ratio/mt9/sp8`
/// histograms completely (eliminates ~50% of sub-segment `log2` work with bit-exact 0.0 diff!).
pub fn extract_micro_v2(
    dt: &[f64],
    is_full: bool,
    want_w50: bool,
    corpus: &PreparedCorpus,
    csum: &mut Vec<f64>,
    u_buf: &mut Vec<f64>,
) -> Option<MicroFeaturesV2> {
    let n = dt.len();
    if n < 13 {
        return None;
    }

    csum.clear();
    csum.reserve(n + 1);
    csum.push(0.0f64);
    let mut run = 0.0;
    for i in 0..n {
        run += dt[i];
        csum.push(run);
    }

    let (smooth_w3, pvi_w3, smooth_w5, pvi_w5, smooth_w20, pvi_w20, smooth_w50) = if is_full {
        let (w3, p3) = compute_smooth_win_fused(dt, csum, 3)?;
        let (w5, p5) = compute_smooth_win_fused(dt, csum, 5)?;
        let (w20, p20) = match compute_smooth_win_fused(dt, csum, 20) {
            Some((h, p)) => (Some(h), p),
            None => (None, f64::NAN),
        };
        let w50 = if want_w50 {
            compute_smooth_win_fused(dt, csum, 50).map(|(h, _)| h)
        } else {
            None
        };
        (w3, p3, w5, p5, w20, p20, w50)
    } else {
        (
            PrepProb::empty(),
            f64::NAN,
            PrepProb::empty(),
            f64::NAN,
            None,
            f64::NAN,
            None,
        )
    };

    // Incremental 10-element sorted window median_w10
    let (median_w10, med_pvi_w10) = compute_median_w10_fused(dt);
    let med_ent_w10 = median_w10.h2;

    // W=10 fused with smooth_w10 histogram + u_buf fill + motif_trans_9 + motif_trigram_27!
    let l10 = n - 10;
    u_buf.clear();
    u_buf.reserve(l10);
    let inv_bin_smooth = 16.0 / (SMOOTH_CLIP_HI - SMOOTH_CLIP_LO);
    let mut w10_counts = [0u64; 16];
    let mut sum_u = 0.0;
    let mut sum_abs_u = 0.0;
    let mut trans = [0.0f64; 9];
    let mut trigrams = [0.0f64; 27];
    let state_of = |v: f64| -> usize {
        if v < -MOTIF_THRESH {
            0
        } else if v > MOTIF_THRESH {
            2
        } else {
            1
        }
    };
    let mut s0 = 0usize;
    let mut s1 = 0usize;

    for idx in 0..l10 {
        let i = idx + 10;
        let loc_m = (csum[i] - csum[idx]) * 0.1;
        let ui = (dt[i] / loc_m).log2();
        sum_u += ui;
        sum_abs_u += ui.abs();
        w10_counts[bin_idx_16(ui, SMOOTH_CLIP_LO, SMOOTH_CLIP_HI, inv_bin_smooth)] += 1;
        u_buf.push(ui);

        let cur_s = state_of(ui);
        if idx == 0 {
            s0 = cur_s;
        } else if idx == 1 {
            s1 = cur_s;
            if is_full {
                trans[s0 * 3 + s1] += 1.0;
            }
        } else {
            if is_full {
                trans[s1 * 3 + cur_s] += 1.0;
            }
            trigrams[9 * s0 + 3 * s1 + cur_s] += 1.0;
            s0 = s1;
            s1 = cur_s;
        }
    }
    let mean_u = sum_u / (l10 as f64);
    let smooth_pvi = sum_abs_u / (l10 as f64);
    let smooth_w10 = counts_to_prob_16(&w10_counts, l10);
    let rhythm_entropy = smooth_w10.h2;
    let motif_trans_9 = if is_full {
        PrepProb::from_raw(trans)
    } else {
        PrepProb::empty()
    };
    let motif_trigram_27 = PrepProb::from_raw(trigrams);
    let tg_ent = motif_trigram_27.h2;

    // Fused raw_ratio_hist_16 + npvi + cv_dt (zero raw_r Vec alloc!)
    let mut npvi_sum = 0.0;
    let mean_dt = run / (n as f64);
    let d0 = dt[0] - mean_dt;
    let mut var_dt = d0 * d0;
    let raw_ratio = if is_full {
        let mut raw_counts = [0u64; 16];
        for i in 1..n {
            let a = dt[i - 1];
            let b = dt[i];
            let denom = a + b;
            let r = b / denom;
            raw_counts[bin_idx_16(r, 0.0, 1.0, 16.0)] += 1;
            npvi_sum += 200.0 * (b - a).abs() / denom;
            let dd = b - mean_dt;
            var_dt += dd * dd;
        }
        counts_to_prob_16(&raw_counts, n - 1)
    } else {
        for i in 1..n {
            let a = dt[i - 1];
            let b = dt[i];
            let denom = a + b;
            npvi_sum += 200.0 * (b - a).abs() / denom;
            let dd = b - mean_dt;
            var_dt += dd * dd;
        }
        PrepProb::empty()
    };
    let npvi = npvi_sum / ((n - 1) as f64);
    let cv_dt = if mean_dt > EPS_VAR {
        (var_dt / (n as f64)).sqrt() / mean_dt
    } else {
        0.0
    };

    // 512-point exact Real-FFT power spectrum
    let mut sig = [0.0f64; FFT_LEN];
    if l10 >= FFT_LEN {
        let mut s512 = 0.0;
        for i in 0..FFT_LEN {
            let v = u_buf[i] - mean_u;
            sig[i] = v;
            s512 += v;
        }
        let m512 = s512 / (FFT_LEN as f64);
        for i in 0..FFT_LEN {
            sig[i] -= m512;
        }
    } else {
        for i in 0..l10 {
            sig[i] = u_buf[i] - mean_u;
        }
    }
    let power = corpus.fft.power_256(&sig);
    let mut tot_power = 0.0;
    for k in 0..256 {
        tot_power += power[k];
    }

    let (spec_bands_8, spec_bands_16, slope_all, slope_low, slope_high, spec_flat) =
        if tot_power <= EPS_VAR {
            (
                if is_full {
                    PrepProb::from_raw([0.125; 8])
                } else {
                    PrepProb::empty()
                },
                PrepProb::from_raw([0.0625; 16]),
                0.0,
                0.0,
                0.0,
                0.0,
            )
        } else {
            const R8: [(usize, usize); 8] = [
                (0, 1),
                (1, 3),
                (3, 7),
                (7, 15),
                (15, 31),
                (31, 63),
                (63, 127),
                (127, 256),
            ];
            const R16: [(usize, usize); 16] = [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 5),
                (5, 7),
                (7, 10),
                (10, 15),
                (15, 22),
                (22, 31),
                (31, 44),
                (44, 63),
                (63, 89),
                (89, 127),
                (127, 161),
                (161, 203),
                (203, 256),
            ];
            let inv_tot = 1.0 / tot_power;
            let sp8 = if is_full {
                let mut b8 = [0.0f64; 8];
                for b in 0..8 {
                    let (a, z) = R8[b];
                    let mut s = 0.0;
                    for k in a..z {
                        s += power[k];
                    }
                    b8[b] = s * inv_tot;
                }
                PrepProb::from_raw(b8)
            } else {
                PrepProb::empty()
            };
            let mut b16 = [0.0f64; 16];
            for b in 0..16 {
                let (a, z) = R16[b];
                let mut s = 0.0;
                for k in a..z {
                    s += power[k];
                }
                b16[b] = s * inv_tot;
            }
            let mut log10_p = [0.0f64; 256];
            let mut sum_ln_p = 0.0;
            let inv_ln10 = 1.0 / std::f64::consts::LN_10;
            for k in 0..256 {
                let lnp = power[k].max(EPS_VAR).ln();
                sum_ln_p += lnp;
                log10_p[k] = lnp * inv_ln10;
            }
            let sa = corpus.fft.slope_all.neg_slope(&log10_p);
            let sl = corpus.fft.slope_low.neg_slope(&log10_p);
            let sh = corpus.fft.slope_high.neg_slope(&log10_p);
            let geo_mean = (sum_ln_p / 256.0).exp();
            let arith_mean = tot_power / 256.0;
            let flat = (geo_mean / arith_mean).clamp(0.0, 1.0);
            (sp8, PrepProb::from_raw(b16), sa, sl, sh, flat)
        };

    // Exact two-pass acf_16 (numerically rock-solid, zero catastrophic cancellation on constant runs)
    let mut acf_16 = [0.0f64; 16];
    for lag in 1..17 {
        if l10 > lag + 1 {
            acf_16[lag - 1] = pearson_slice(&u_buf[0..l10 - lag], &u_buf[lag..l10]);
        }
    }
    let mut acf_n2 = 0.0;
    for i in 0..16 {
        acf_n2 += acf_16[i] * acf_16[i];
    }
    let acf_norm = acf_n2.sqrt();

    let ms_raw = [
        npvi,
        smooth_pvi,
        rhythm_entropy,
        cv_dt,
        slope_all,
        slope_low,
        slope_high,
        spec_flat,
    ];
    let mut ms_z = [0.0f64; 8];
    let mut msn2 = 0.0;
    for j in 0..8 {
        let z = (ms_raw[j] - corpus.ms_mean[j]) / corpus.ms_std[j];
        ms_z[j] = z;
        msn2 += z * z;
    }

    Some(MicroFeaturesV2 {
        smooth_w3,
        smooth_w5,
        smooth_w10,
        smooth_w20,
        smooth_w50,
        median_w10,
        raw_ratio,
        motif_trans_9,
        motif_trigram_27,
        spec_bands_8,
        spec_bands_16,
        acf_16,
        acf_norm,
        ms_raw,
        ms_z,
        ms_z_norm: msn2.sqrt(),
        pvi_w3,
        pvi_w5,
        pvi_w20,
        med_pvi_w10,
        med_ent_w10,
        tg_ent,
    })
}

// ============================================================================
// Pack Aggregators (Pack30, Pack28NoMet, Cent24, Cent14)
// ============================================================================

#[inline]
fn genre_hedges(g: &[f64; N_GENRES]) -> [f64; 6] {
    [
        g[0] - g[3],
        g[2] - g[5],
        g[6] - g[7],
        g[1] - g[4],
        g[0] - g[6],
        g[3] - g[6],
    ]
}

#[inline]
pub fn pack30_from_pieces(scores: &[f64; N_PIECES], corpus: &PreparedCorpus) -> [f64; 30] {
    let mut sum = 0.0;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut t1 = f64::NEG_INFINITY;
    let mut t2 = f64::NEG_INFINITY;
    let mut t3 = f64::NEG_INFINITY;
    for k in 0..N_REAL_PIECES {
        let v = scores[corpus.real_indices[k]];
        sum += v;
        if v > max_v {
            max_v = v;
        }
        if v < min_v {
            min_v = v;
        }
        if v > t1 {
            t3 = t2;
            t2 = t1;
            t1 = v;
        } else if v > t2 {
            t3 = t2;
            t2 = v;
        } else if v > t3 {
            t3 = v;
        }
    }
    let mean = sum / (N_REAL_PIECES as f64);
    let mut var = 0.0;
    for k in 0..N_REAL_PIECES {
        let d = scores[corpus.real_indices[k]] - mean;
        var += d * d;
    }
    let std = (var / (N_REAL_PIECES as f64)).sqrt();
    let top3 = (t1 + t2 + t3) * (1.0 / 3.0);

    let mut gmeans = [0.0f64; N_GENRES];
    let mut g1 = f64::NEG_INFINITY;
    let mut g2 = f64::NEG_INFINITY;
    for g in 0..N_GENRES {
        let idxs = corpus.genre_piece_indices[g];
        let gm = 0.25 * (scores[idxs[0]] + scores[idxs[1]] + scores[idxs[2]] + scores[idxs[3]]);
        gmeans[g] = gm;
        if gm > g1 {
            g2 = g1;
            g1 = gm;
        } else if gm > g2 {
            g2 = gm;
        }
    }
    let margin = g1 - g2;

    let mut wsum = 0.0;
    let mut ws = [0.0f64; N_GENRES];
    for g in 0..N_GENRES {
        let w = ((gmeans[g] - g1) * 20.0).exp();
        ws[g] = w;
        wsum += w;
    }
    let mut ent = 0.0;
    if wsum > EPS_VAR {
        let inv_w = 1.0 / wsum;
        for g in 0..N_GENRES {
            let p = ws[g] * inv_w;
            if p > EPS_VAR {
                ent -= p * p.log2();
            }
        }
    }

    let c_met = scores[corpus.ctrl_piece_idx[0]];
    let c_poi = scores[corpus.ctrl_piece_idx[1]];
    let c_bst = scores[corpus.ctrl_piece_idx[2]];
    let c_p3s = scores[corpus.ctrl_piece_idx[3]];

    let b_net = mean - 0.25 * (c_met + c_poi + c_bst + c_p3s);
    let b_p3s = mean - c_p3s;
    let b_bst = mean - c_bst;
    let b_poi = mean - c_poi;
    let b_met = mean - c_met;

    let mut out = [0.0f64; 30];
    out[0] = mean;
    out[1] = max_v;
    out[2] = min_v;
    out[3] = std;
    out[4] = top3;
    out[5] = margin;
    out[6] = ent.max(0.0);
    out[7] = c_met;
    out[8] = c_poi;
    out[9] = c_bst;
    out[10] = c_p3s;
    out[11] = b_net;
    out[12] = b_p3s;
    out[13] = b_bst;
    out[14] = b_poi;
    out[15] = b_met;
    for g in 0..N_GENRES {
        out[16 + g] = gmeans[g] - mean;
    }
    let hdgs = genre_hedges(&gmeans);
    for h in 0..6 {
        out[24 + h] = hdgs[h];
    }
    out
}

#[inline]
pub fn pack28_nomet_from_pieces(scores: &[f64; N_PIECES], corpus: &PreparedCorpus) -> [f64; 28] {
    let p30 = pack30_from_pieces(scores, corpus);
    let c_poi = p30[8];
    let c_bst = p30[9];
    let c_p3s = p30[10];
    let b_net3 = p30[0] - (c_poi + c_bst + c_p3s) * (1.0 / 3.0);
    let mut out = [0.0f64; 28];
    for i in 0..7 {
        out[i] = p30[i];
    }
    out[7] = c_poi;
    out[8] = c_bst;
    out[9] = c_p3s;
    out[10] = b_net3;
    out[11] = p30[12];
    out[12] = p30[13];
    out[13] = p30[14];
    for i in 0..14 {
        out[14 + i] = p30[16 + i];
    }
    out
}

#[inline]
pub fn cent24_from_centroids(cscores: &[f64; 12], corpus: &PreparedCorpus) -> [f64; 24] {
    let mut g_sum = 0.0;
    for g in 0..N_GENRES {
        g_sum += cscores[g];
    }
    let g_mean = g_sum / (N_GENRES as f64);
    let c_met = cscores[corpus.ctrl_cent_idx[0]];
    let c_poi = cscores[corpus.ctrl_cent_idx[1]];
    let c_bst = cscores[corpus.ctrl_cent_idx[2]];
    let c_p3s = cscores[corpus.ctrl_cent_idx[3]];

    let mut out = [0.0f64; 24];
    for g in 0..N_GENRES {
        out[g] = cscores[g];
        out[8 + g] = cscores[g] - g_mean;
    }
    out[16] = c_met;
    out[17] = c_poi;
    out[18] = c_bst;
    out[19] = c_p3s;
    out[20] = g_mean - 0.25 * (c_met + c_poi + c_bst + c_p3s);
    out[21] = g_mean - c_p3s;
    out[22] = g_mean - c_bst;
    out[23] = g_mean - c_poi;
    out
}

#[inline]
pub fn cent14_from_centroids(cscores: &[f64; 12], corpus: &PreparedCorpus) -> [f64; 14] {
    let mut g_sum = 0.0;
    for g in 0..N_GENRES {
        g_sum += cscores[g];
    }
    let g_mean = g_sum / (N_GENRES as f64);
    let c_met = cscores[corpus.ctrl_cent_idx[0]];
    let c_poi = cscores[corpus.ctrl_cent_idx[1]];
    let c_bst = cscores[corpus.ctrl_cent_idx[2]];
    let c_p3s = cscores[corpus.ctrl_cent_idx[3]];

    let mut out = [0.0f64; 14];
    for g in 0..N_GENRES {
        out[g] = cscores[g] - g_mean;
    }
    out[8] = c_met;
    out[9] = c_poi;
    out[10] = c_bst;
    out[11] = c_p3s;
    out[12] = g_mean - 0.25 * (c_met + c_poi + c_bst + c_p3s);
    out[13] = g_mean - c_p3s;
    out
}

#[inline]
pub fn cent_mean_max(cscores: &[f64; 12]) -> (f64, f64) {
    let mut s = 0.0;
    let mut mx = f64::NEG_INFINITY;
    for g in 0..N_GENRES {
        let v = cscores[g];
        s += v;
        if v > mx {
            mx = v;
        }
    }
    (s / (N_GENRES as f64), mx)
}

#[inline]
pub fn eval_pieces<F>(corpus: &PreparedCorpus, mut f: F) -> [f64; N_PIECES]
where
    F: FnMut(&PreparedTarget) -> f64,
{
    let mut out = [0.0f64; N_PIECES];
    for i in 0..N_PIECES {
        out[i] = f(&corpus.pieces[i]);
    }
    out
}

#[inline]
pub fn eval_centroids<F>(corpus: &PreparedCorpus, mut f: F) -> [f64; 12]
where
    F: FnMut(&PreparedTarget) -> f64,
{
    let mut out = [0.0f64; 12];
    for i in 0..12 {
        out[i] = f(&corpus.centroids[i]);
    }
    out
}
