use super::corpus::{
    build_cdf, center_vec, prob_log_and_entropy, vec_norm, CorpusV2Ref, DualVoiceRef, EPS_VAR,
    HEDGE_PAIRS, N_CENTROIDS, N_GENRES, N_HEDGES,
};

pub const SMOOTH_CLIP_LO: f64 = -3.0;
pub const SMOOTH_CLIP_HI: f64 = 3.0;
pub const N_UNIV: usize = 72;
pub const N_CROSS_BASE: usize = 59;
pub const N_CROSS_FULL: usize = 87;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SessionTier {
    Long,   // full, am, pm, midcore: 256 & 64 bins, 32 segs, w5/10/20
    Medium, // open30, ammid, amlate, pmopen30, pmmid, close42, edgeoc: 64 bins, 16 segs, w5/10/20
    Short,  // open15, close15: 64 bins, 16 segs, w5/10
}

pub struct DomScratch {
    pub dom_t: Vec<i64>,
    pub dom_s: Vec<u8>,
    pub dt_dom: Vec<f64>,
}

impl DomScratch {
    pub fn new() -> Self {
        Self {
            dom_t: Vec::with_capacity(16_384),
            dom_s: Vec::with_capacity(16_384),
            dt_dom: Vec::with_capacity(16_384),
        }
    }
}

/// Exact JSD similarity with zero-bin log2 skip (uses precomputed `p*log2(p)` and `q*log2(q)`).
#[inline(always)]
pub fn js_sim_skip_zero<const K: usize>(
    p: &[f64; K],
    plp: &[f64; K],
    hp: f64,
    q: &[f64; K],
    qlq: &[f64; K],
    hq: f64,
) -> f64 {
    let mut sum_s_log_s = 0.0f64;
    for i in 0..K {
        let pi = p[i];
        let qi = q[i];
        if pi <= 1e-18 {
            sum_s_log_s += qlq[i];
        } else if qi <= 1e-18 {
            sum_s_log_s += plp[i];
        } else {
            let s = pi + qi;
            sum_s_log_s += s * s.log2();
        }
    }
    let jsd = (1.0 + 0.5 * (-hp - hq - sum_s_log_s)).clamp(0.0, 1.0);
    1.0 - jsd.sqrt()
}

#[inline(always)]
pub fn cos_sim01_pre<const K: usize>(a: &[f64; K], na: f64, b: &[f64; K], nb: f64) -> f64 {
    if na <= EPS_VAR && nb <= EPS_VAR {
        return 1.0;
    }
    if na <= EPS_VAR || nb <= EPS_VAR {
        return 0.5;
    }
    let mut dot = 0.0f64;
    for i in 0..K {
        dot += a[i] * b[i];
    }
    let c = (dot / (na * nb)).clamp(-1.0, 1.0);
    0.5 * (c + 1.0)
}

#[inline(always)]
pub fn l1_sim<const K: usize>(p: &[f64; K], q: &[f64; K]) -> f64 {
    let mut d = 0.0f64;
    for i in 0..K {
        d += (p[i] - q[i]).abs();
    }
    (1.0 - 0.5 * d).clamp(0.0, 1.0)
}

#[inline(always)]
pub fn w1_sim_cdf<const K: usize>(cdf_p: &[f64; K], cdf_q: &[f64; K]) -> f64 {
    let mut d = 0.0f64;
    for i in 0..(K - 1) {
        d += (cdf_p[i] - cdf_q[i]).abs();
    }
    (1.0 - d / ((K - 1) as f64)).clamp(0.0, 1.0)
}

#[inline(always)]
pub fn pearson_pre_17(ac: &[f64; 17], an: f64, bc: &[f64; 17], bn: f64) -> f64 {
    if an <= EPS_VAR || bn <= EPS_VAR {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for i in 0..17 {
        dot += ac[i] * bc[i];
    }
    (dot / (an * bn)).clamp(-1.0, 1.0)
}

#[inline(always)]
pub fn rbf_sim_z<const D: usize>(a: &[f64; D], b: &[f64; D], inv_scale: f64) -> f64 {
    let mut s = 0.0f64;
    for i in 0..D {
        let d = a[i] - b[i];
        s += d * d;
    }
    (-s.sqrt() * inv_scale).exp()
}

/// Pre-centered O(N) prefix-sum + pure SIMD dot-product cross-correlation for lag -8..+8 (N <= 256).
#[inline]
pub fn compute_xcorr_17_slice(ea: &[f64], eb: &[f64]) -> [f64; 17] {
    let n = ea.len();
    debug_assert!(n <= 256 && n == eb.len() && n >= 16);

    let inv_n = 1.0 / (n as f64);
    let mut sa_tot = 0.0f64;
    let mut sb_tot = 0.0f64;
    for i in 0..n {
        sa_tot += ea[i];
        sb_tot += eb[i];
    }
    let ma = sa_tot * inv_n;
    let mb = sb_tot * inv_n;

    let mut a = [0.0f64; 256];
    let mut b = [0.0f64; 256];
    let mut pa = [0.0f64; 257];
    let mut pb = [0.0f64; 257];
    let mut qa = [0.0f64; 257];
    let mut qb = [0.0f64; 257];

    let (mut cpa, mut cpb, mut cqa, mut cqb) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let ai = ea[i] - ma;
        let bi = eb[i] - mb;
        a[i] = ai;
        b[i] = bi;
        cpa += ai;
        cpb += bi;
        cqa += ai * ai;
        cqb += bi * bi;
        pa[i + 1] = cpa;
        pb[i + 1] = cpb;
        qa[i + 1] = cqa;
        qb[i + 1] = cqb;
    }

    let mut out = [0.0f64; 17];
    for idx in 0..17 {
        let lag = (idx as isize) - 8;
        let (a_lo, b_lo, len) = if lag > 0 {
            let l = lag as usize;
            (0usize, l, n - l)
        } else if lag < 0 {
            let k = (-lag) as usize;
            (k, 0usize, n - k)
        } else {
            (0usize, 0usize, n)
        };
        let a_hi = a_lo + len;
        let b_hi = b_lo + len;
        let inv_l = 1.0 / (len as f64);

        let sum_a = pa[a_hi] - pa[a_lo];
        let sum_b = pb[b_hi] - pb[b_lo];
        let vx = (qa[a_hi] - qa[a_lo]) - sum_a * sum_a * inv_l;
        let vy = (qb[b_hi] - qb[b_lo]) - sum_b * sum_b * inv_l;

        if vx <= EPS_VAR || vy <= EPS_VAR {
            out[idx] = 0.0;
            continue;
        }
        let sa = &a[a_lo..a_hi];
        let sb = &b[b_lo..b_hi];
        let mut dot = 0.0f64;
        for i in 0..len {
            dot += sa[i] * sb[i];
        }
        let cov = dot - sum_a * sum_b * inv_l;
        out[idx] = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
    }
    out
}

#[inline]
fn finalize_cgap_hist(
    counts: &[f64; 12],
    cnt: usize,
) -> ([f64; 12], [f64; 12], f64, f64, [f64; 12], f64) {
    if cnt == 0 {
        let h = [1.0 / 12.0; 12];
        let (plp, ent) = prob_log_and_entropy(&h);
        return (h, plp, vec_norm(&h), ent, build_cdf(&h), f64::NAN);
    }
    let inv = 1.0 / (cnt as f64);
    let mut h = [0.0f64; 12];
    for b in 0..12 {
        h[b] = counts[b] * inv;
    }
    let (plp, ent) = prob_log_and_entropy(&h);
    (h, plp, vec_norm(&h), ent, build_cdf(&h), ent)
}

pub struct DualVoiceFeat {
    pub oib: f64,
    pub log_onsets: f64,
    pub dom_ratio_a: f64,
    pub alt_idx: f64,
    pub jt4: [f64; 4],
    pub jt4_plp: [f64; 4],
    pub jt4_norm: f64,
    pub jt4_ent: f64,
    pub dom_switch: f64,
    pub imb_std: f64,

    pub cg5: [f64; 12],
    pub cg5_plp: [f64; 12],
    pub cg5_norm: f64,
    pub cg5_ent_hist: f64,
    pub cg5_ent_obs: f64,
    pub cg5_cdf: [f64; 12],
    pub cg5_pvi: f64,
    pub cg5_mean: f64,

    pub cg10: [f64; 12],
    pub cg10_plp: [f64; 12],
    pub cg10_norm: f64,
    pub cg10_ent_hist: f64,
    pub cg10_ent_obs: f64,
    pub cg10_cdf: [f64; 12],
    pub cg10_pvi: f64,
    pub cg10_mean: f64,

    pub has_w20: bool,
    pub cg20: [f64; 12],
    pub cg20_plp: [f64; 12],
    pub cg20_norm: f64,
    pub cg20_ent_hist: f64,
    pub cg20_ent_obs: f64,
    pub cg20_cdf: [f64; 12],
    pub cg20_pvi: f64,
    pub cg20_mean: f64,

    pub has_xc256: bool,
    pub xc256: [f64; 17],
    pub xc256_norm: f64,
    pub xc256_c: [f64; 17],
    pub xc256_c_norm: f64,

    pub xc64: [f64; 17],
    pub xc64_norm: f64,
    pub xc64_c: [f64; 17],
    pub xc64_c_norm: f64,
}

pub fn extract_dual_voice_session(
    t_us: &[i64],
    va: &[f64],
    vb: &[f64],
    tier: SessionTier,
    scratch: &mut DomScratch,
) -> Option<DualVoiceFeat> {
    let m = t_us.len();
    let (min_onsets, min_dom, need_256, need_w20) = match tier {
        SessionTier::Long => (20usize, 12usize, true, true),
        SessionTier::Medium => (20usize, 12usize, false, true),
        SessionTier::Short => (10usize, 8usize, false, false),
    };
    if m < min_onsets {
        return None;
    }
    let t0 = t_us[0];
    let span = (t_us[m - 1] - t0) as f64;
    if span <= EPS_VAR {
        return None;
    }

    scratch.dom_t.clear();
    scratch.dom_s.clear();
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut cnt_a = 0usize;
    let mut cnt_b = 0usize;

    for k in 0..m {
        let a = va[k];
        let b = vb[k];
        sum_a += a;
        sum_b += b;
        if a > b {
            scratch.dom_t.push(t_us[k]);
            scratch.dom_s.push(0);
            cnt_a += 1;
        } else if b > a {
            scratch.dom_t.push(t_us[k]);
            scratch.dom_s.push(1);
            cnt_b += 1;
        }
    }
    let tot_ab = sum_a + sum_b;
    let q = scratch.dom_s.len();
    if tot_ab <= EPS_VAR || q < min_dom || cnt_a == 0 || cnt_b == 0 {
        return None;
    }

    let oib = (sum_a - sum_b) / tot_ab;
    let log_onsets = ((m as f64) + 1.0).ln();
    let dom_ratio_a = (cnt_a as f64) / (q as f64);

    let p_a = dom_ratio_a;
    let e_alt = 2.0 * p_a * (1.0 - p_a);
    let mut jt_cnt = [0.0f64; 4];
    let mut switches = 0usize;
    let dom_s = &scratch.dom_s;
    for j in 1..q {
        let prev = dom_s[j - 1] as usize;
        let cur = dom_s[j] as usize;
        jt_cnt[prev * 2 + cur] += 1.0;
        if prev != cur {
            switches += 1;
        }
    }
    let inv_qm1 = 1.0 / ((q - 1) as f64);
    let alt_idx = if e_alt > EPS_VAR {
        ((switches as f64) * inv_qm1) / e_alt
    } else {
        0.0
    };
    let jt4 = [
        jt_cnt[0] * inv_qm1,
        jt_cnt[1] * inv_qm1,
        jt_cnt[2] * inv_qm1,
        jt_cnt[3] * inv_qm1,
    ];
    let jt4_norm = vec_norm(&jt4);
    let (jt4_plp, jt4_ent) = prob_log_and_entropy(&jt4);

    let n_dt = q - 1;
    scratch.dt_dom.clear();
    let dom_t = &scratch.dom_t;
    for j in 0..n_dt {
        scratch.dt_dom.push(((dom_t[j + 1] - dom_t[j]) as f64) * 1e-6);
    }

    let inv_bin_w = 12.0 / (SMOOTH_CLIP_HI - SMOOTH_CLIP_LO);
    let mut h5 = [0.0f64; 12];
    let mut c5 = 0usize;
    let mut pvi5 = 0.0f64;
    let mut mean5 = 0.0f64;

    let mut h10 = [0.0f64; 12];
    let mut c10 = 0usize;
    let mut pvi10 = 0.0f64;
    let mut mean10 = 0.0f64;

    let mut h20 = [0.0f64; 12];
    let mut c20 = 0usize;
    let mut pvi20 = 0.0f64;
    let mut mean20 = 0.0f64;

    let mut sum5 = 0.0f64;
    let mut sum10 = 0.0f64;
    let mut sum20 = 0.0f64;
    let dt_dom = &scratch.dt_dom;

    for j in 0..n_dt {
        let dt_j = dt_dom[j];
        let is_sw = dom_s[j + 1] != dom_s[j];

        if is_sw && dt_j > EPS_VAR {
            if j >= 5 {
                let loc = sum5 * 0.2;
                if loc > EPS_VAR {
                    let u = (dt_j / loc).log2();
                    let uc = u.clamp(SMOOTH_CLIP_LO, SMOOTH_CLIP_HI);
                    let b = (((uc - SMOOTH_CLIP_LO) * inv_bin_w).floor() as isize).clamp(0, 11)
                        as usize;
                    h5[b] += 1.0;
                    c5 += 1;
                    pvi5 += u.abs();
                    mean5 += u;
                }
            }
            if j >= 10 {
                let loc = sum10 * 0.1;
                if loc > EPS_VAR {
                    let u = (dt_j / loc).log2();
                    let uc = u.clamp(SMOOTH_CLIP_LO, SMOOTH_CLIP_HI);
                    let b = (((uc - SMOOTH_CLIP_LO) * inv_bin_w).floor() as isize).clamp(0, 11)
                        as usize;
                    h10[b] += 1.0;
                    c10 += 1;
                    pvi10 += u.abs();
                    mean10 += u;
                }
            }
            if need_w20 && j >= 20 {
                let loc = sum20 * 0.05;
                if loc > EPS_VAR {
                    let u = (dt_j / loc).log2();
                    let uc = u.clamp(SMOOTH_CLIP_LO, SMOOTH_CLIP_HI);
                    let b = (((uc - SMOOTH_CLIP_LO) * inv_bin_w).floor() as isize).clamp(0, 11)
                        as usize;
                    h20[b] += 1.0;
                    c20 += 1;
                    pvi20 += u.abs();
                    mean20 += u;
                }
            }
        }

        sum5 += dt_j;
        if j >= 5 {
            sum5 -= dt_dom[j - 5];
        }
        sum10 += dt_j;
        if j >= 10 {
            sum10 -= dt_dom[j - 10];
        }
        if need_w20 {
            sum20 += dt_j;
            if j >= 20 {
                sum20 -= dt_dom[j - 20];
            }
        }
    }

    let (cg5, cg5_plp, cg5_norm, cg5_ent_hist, cg5_cdf, cg5_ent_obs) = finalize_cgap_hist(&h5, c5);
    let cg5_pvi = if c5 > 0 {
        pvi5 / (c5 as f64)
    } else {
        f64::NAN
    };
    let cg5_mean = if c5 > 0 {
        mean5 / (c5 as f64)
    } else {
        f64::NAN
    };

    let (cg10, cg10_plp, cg10_norm, cg10_ent_hist, cg10_cdf, cg10_ent_obs) =
        finalize_cgap_hist(&h10, c10);
    let cg10_pvi = if c10 > 0 {
        pvi10 / (c10 as f64)
    } else {
        f64::NAN
    };
    let cg10_mean = if c10 > 0 {
        mean10 / (c10 as f64)
    } else {
        f64::NAN
    };

    let (cg20, cg20_plp, cg20_norm, cg20_ent_hist, cg20_cdf, cg20_ent_obs) = if need_w20 {
        finalize_cgap_hist(&h20, c20)
    } else {
        let u = [1.0 / 12.0; 12];
        let (plp, ent) = prob_log_and_entropy(&u);
        (u, plp, vec_norm(&u), ent, build_cdf(&u), f64::NAN)
    };
    let cg20_pvi = if need_w20 && c20 > 0 {
        pvi20 / (c20 as f64)
    } else {
        f64::NAN
    };
    let cg20_mean = if need_w20 && c20 > 0 {
        mean20 / (c20 as f64)
    } else {
        f64::NAN
    };

    let (xc256, xc64, dom_switch, imb_std) = if need_256 {
        let mut ea256 = [0.0f64; 256];
        let mut eb256 = [0.0f64; 256];
        let scale = 256.0 / span;
        for k in 0..m {
            let idx = ((((t_us[k] - t0) as f64) * scale).floor() as isize).clamp(0, 255) as usize;
            ea256[idx] += va[k];
            eb256[idx] += vb[k];
        }
        let mut ea64 = [0.0f64; 64];
        let mut eb64 = [0.0f64; 64];
        for b in 0..64 {
            let base = b * 4;
            ea64[b] = ea256[base] + ea256[base + 1] + ea256[base + 2] + ea256[base + 3];
            eb64[b] = eb256[base] + eb256[base + 1] + eb256[base + 2] + eb256[base + 3];
        }
        let mut sa32 = [0.0f64; 32];
        let mut sb32 = [0.0f64; 32];
        for g in 0..32 {
            sa32[g] = ea64[g * 2] + ea64[g * 2 + 1];
            sb32[g] = eb64[g * 2] + eb64[g * 2 + 1];
        }
        let (ds, isd) = dominance_stats(&sa32, &sb32);
        (
            compute_xcorr_17_slice(&ea256, &eb256),
            compute_xcorr_17_slice(&ea64, &eb64),
            ds,
            isd,
        )
    } else {
        let mut ea64 = [0.0f64; 64];
        let mut eb64 = [0.0f64; 64];
        let scale = 64.0 / span;
        for k in 0..m {
            let idx = ((((t_us[k] - t0) as f64) * scale).floor() as isize).clamp(0, 63) as usize;
            ea64[idx] += va[k];
            eb64[idx] += vb[k];
        }
        let mut sa16 = [0.0f64; 16];
        let mut sb16 = [0.0f64; 16];
        for g in 0..16 {
            let base = g * 4;
            sa16[g] = ea64[base] + ea64[base + 1] + ea64[base + 2] + ea64[base + 3];
            sb16[g] = eb64[base] + eb64[base + 1] + eb64[base + 2] + eb64[base + 3];
        }
        let (ds, isd) = dominance_stats(&sa16, &sb16);
        let xc64 = compute_xcorr_17_slice(&ea64, &eb64);
        ([0.0f64; 17], xc64, ds, isd)
    };

    let (xc256_c, xc256_c_norm) = if need_256 {
        center_vec(&xc256)
    } else {
        ([0.0; 17], 0.0)
    };
    let (xc64_c, xc64_c_norm) = center_vec(&xc64);

    Some(DualVoiceFeat {
        oib,
        log_onsets,
        dom_ratio_a,
        alt_idx,
        jt4,
        jt4_plp,
        jt4_norm,
        jt4_ent,
        dom_switch,
        imb_std,
        cg5,
        cg5_plp,
        cg5_norm,
        cg5_ent_hist,
        cg5_ent_obs,
        cg5_cdf,
        cg5_pvi,
        cg5_mean,
        cg10,
        cg10_plp,
        cg10_norm,
        cg10_ent_hist,
        cg10_ent_obs,
        cg10_cdf,
        cg10_pvi,
        cg10_mean,
        has_w20: need_w20,
        cg20,
        cg20_plp,
        cg20_norm,
        cg20_ent_hist,
        cg20_ent_obs,
        cg20_cdf,
        cg20_pvi,
        cg20_mean,
        has_xc256: need_256,
        xc256,
        xc256_norm: if need_256 { vec_norm(&xc256) } else { 0.0 },
        xc256_c,
        xc256_c_norm,
        xc64,
        xc64_norm: vec_norm(&xc64),
        xc64_c,
        xc64_c_norm,
    })
}

#[inline]
fn dominance_stats(sa: &[f64], sb: &[f64]) -> (f64, f64) {
    let n = sa.len();
    let mut dom = [0i8; 32];
    let mut imb = [0.0f64; 32];
    let mut imb_sum = 0.0f64;
    for g in 0..n {
        let a = sa[g];
        let b = sb[g];
        dom[g] = if a > b {
            1
        } else if b > a {
            -1
        } else {
            0
        };
        let den = a + b;
        let v = if den > EPS_VAR { (a - b) / den } else { 0.0 };
        imb[g] = v;
        imb_sum += v;
    }
    let mut flips = 0usize;
    for g in 1..n {
        if dom[g] * dom[g - 1] == -1 {
            flips += 1;
        }
    }
    let dom_switch = (flips as f64) / ((n - 1) as f64);
    let mu = imb_sum / (n as f64);
    let mut var = 0.0f64;
    for g in 0..n {
        let d = imb[g] - mu;
        var += d * d;
    }
    (dom_switch, (var / (n as f64)).sqrt())
}

#[inline]
pub fn p32_aggregators(s32: &[f64; 32], piece_genres: &[usize]) -> [f64; 7] {
    let mut sum = 0.0f64;
    let mut mx = f64::NEG_INFINITY;
    let mut mn = f64::INFINITY;
    let (mut t1, mut t2, mut t3) = (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut g_sums = [0.0f64; N_GENRES];
    let mut g_cnts = [0u32; N_GENRES];

    for i in 0..32 {
        let v = s32[i];
        sum += v;
        if v > mx {
            mx = v;
        }
        if v < mn {
            mn = v;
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
        let g = piece_genres[i];
        g_sums[g] += v;
        g_cnts[g] += 1;
    }

    let mean = sum * (1.0 / 32.0);
    let mut var = 0.0f64;
    for i in 0..32 {
        let d = s32[i] - mean;
        var += d * d;
    }
    let std = (var * (1.0 / 32.0)).sqrt();
    let top3 = (t1 + t2 + t3) / 3.0;

    let mut b1 = f64::NEG_INFINITY;
    let mut b2 = f64::NEG_INFINITY;
    for g in 0..N_GENRES {
        let gm = g_sums[g] / (g_cnts[g] as f64);
        if gm >= b1 {
            b2 = b1;
            b1 = gm;
        } else if gm > b2 {
            b2 = gm;
        }
    }
    let margin = (b1 - b2).max(0.0);

    let mut w = [0.0f64; 32];
    let mut sw = 0.0f64;
    for i in 0..32 {
        let wi = ((s32[i] - mx) * 20.0).exp();
        w[i] = wi;
        sw += wi;
    }
    let mut ent = 0.0f64;
    if sw > EPS_VAR {
        let inv_sw = 1.0 / sw;
        for i in 0..32 {
            let p = w[i] * inv_sw;
            if p > 1e-18 {
                ent -= p * p.log2();
            }
        }
    }
    [mean, mx, mn, std, top3, margin, ent.max(0.0)]
}

#[inline(always)]
fn san(v: f64) -> f32 {
    if v.is_finite() {
        v as f32
    } else {
        f32::NAN
    }
}

pub struct FullMatchOut {
    pub univ: [f32; N_UNIV],
    pub w20_block: [f32; 8],
    pub jt_jsd: [f32; N_CENTROIDS],
    pub jt_cos: [f32; N_CENTROIDS],
    pub jt_l1: [f32; N_CENTROIDS],
    pub cg5_jsd: [f32; N_CENTROIDS],
    pub cg5_cos: [f32; N_CENTROIDS],
    pub cg5_w1: [f32; N_CENTROIDS],
    pub cg10_jsd: [f32; N_CENTROIDS],
    pub cg10_cos: [f32; N_CENTROIDS],
    pub cg10_w1: [f32; N_CENTROIDS],
    pub cg20_jsd: [f32; N_CENTROIDS],
    pub cg20_cos: [f32; N_CENTROIDS],
    pub cg20_w1: [f32; N_CENTROIDS],
    pub xc_pear: [f32; N_CENTROIDS],
    pub xc_cos: [f32; N_CENTROIDS],
    pub hedges_sim: [f32; N_HEDGES],
    pub hedges_zcore: [f32; N_HEDGES],
    pub hedges_cg10_w1: [f32; N_HEDGES],
    pub hedges_jt_jsd: [f32; N_HEDGES],
    pub hedges_xc_pear: [f32; N_HEDGES],
    pub dual_res_b64: [f32; 31],
}

/// Fused matching against 32 real pieces + 12 centroids.
/// `deep_mode`: 0 = none, 1 = sub-core 6 metrics, 2 = full 14 metrics.
pub fn eval_dual_voice_match(
    dv: &DualVoiceFeat,
    corpus: &CorpusV2Ref,
    use_b64_primary: bool,
    deep_mode: u8,
    need_dual_res: bool,
    need_pillar_hedges: bool,
    also_b64_univ: Option<&mut [f32; N_UNIV]>,
) -> FullMatchOut {
    let xc = if use_b64_primary {
        &dv.xc64
    } else {
        &dv.xc256
    };
    let xc_norm = if use_b64_primary {
        dv.xc64_norm
    } else {
        dv.xc256_norm
    };
    let xc_c = if use_b64_primary {
        &dv.xc64_c
    } else {
        &dv.xc256_c
    };
    let xc_c_norm = if use_b64_primary {
        dv.xc64_c_norm
    } else {
        dv.xc256_c_norm
    };

    let raw_sc = [dv.alt_idx, dv.dom_switch, dv.imb_std];
    let mut sc_z = [0.0f64; 3];
    for k in 0..3 {
        sc_z[k] = (raw_sc[k] - corpus.dv_scalar_mu[k]) * corpus.dv_scalar_inv_sd[k];
    }

    let raw_zc = [
        dv.alt_idx,
        dv.dom_switch,
        dv.imb_std,
        dv.jt4[0],
        dv.jt4[1],
        dv.jt4[2],
        dv.jt4[3],
        xc[8],
    ];
    let (zc_mu, zc_inv_sd) = if use_b64_primary {
        (&corpus.zcore_64_mu, &corpus.zcore_64_inv_sd)
    } else {
        (&corpus.zcore_256_mu, &corpus.zcore_256_inv_sd)
    };
    let mut zc_z = [0.0f64; 8];
    for k in 0..8 {
        zc_z[k] = (raw_zc[k] - zc_mu[k]) * zc_inv_sd[k];
    }
    let zc_norm = vec_norm(&zc_z);
    let inv_dv_scale = 1.0 / ((3.0f64).sqrt() * 1.5);

    let want_b64 = also_b64_univ.is_some();

    let sim_common = |r: &DualVoiceRef| -> (f64, f64, f64, f64, f64, f64) {
        let s_jt = js_sim_skip_zero(&dv.jt4, &dv.jt4_plp, dv.jt4_ent, &r.jt4, &r.jt4_qlq, r.jt4_ent);
        let s_cg5 =
            js_sim_skip_zero(&dv.cg5, &dv.cg5_plp, dv.cg5_ent_hist, &r.cg5, &r.cg5_qlq, r.cg5_ent);
        let s_cg10 = js_sim_skip_zero(
            &dv.cg10,
            &dv.cg10_plp,
            dv.cg10_ent_hist,
            &r.cg10,
            &r.cg10_qlq,
            r.cg10_ent,
        );
        let s_cg20 = if dv.has_w20 {
            js_sim_skip_zero(
                &dv.cg20,
                &dv.cg20_plp,
                dv.cg20_ent_hist,
                &r.cg20,
                &r.cg20_qlq,
                r.cg20_ent,
            )
        } else {
            0.5 * (s_cg5 + s_cg10)
        };
        let s_sc = rbf_sim_z(&sc_z, &r.dv_scalar_z, inv_dv_scale);
        let non_xc = if dv.has_w20 {
            0.20 * s_jt + 0.15 * s_cg5 + 0.20 * s_cg10 + 0.10 * s_cg20 + 0.15 * s_sc
        } else {
            0.20 * s_jt + 0.20 * s_cg5 + 0.25 * s_cg10 + 0.15 * s_sc
        };
        (non_xc, s_jt, s_cg5, s_cg10, s_cg20, s_sc)
    };

    let mut s32 = [0.0f64; 32];
    let mut s32_64 = [0.0f64; 32];
    let (mut p_jt, mut p_cg5, mut p_cg10, mut p_cg20, mut p_xc, mut p_xc_64, mut p_sc) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..32 {
        let r = &corpus.real_pieces[i];
        let (non_xc, s1, s2, s3, s4, s6) = sim_common(r);
        let (r_xc, r_xc_n) = if use_b64_primary {
            (&r.xc64, r.xc64_norm)
        } else {
            (&r.xc256, r.xc256_norm)
        };
        let s5 = cos_sim01_pre(xc, xc_norm, r_xc, r_xc_n);
        s32[i] = non_xc + 0.20 * s5;
        p_jt += s1;
        p_cg5 += s2;
        p_cg10 += s3;
        p_cg20 += s4;
        p_xc += s5;
        p_sc += s6;
        if want_b64 {
            let s5_64 = cos_sim01_pre(&dv.xc64, dv.xc64_norm, &r.xc64, r.xc64_norm);
            s32_64[i] = non_xc + 0.20 * s5_64;
            p_xc_64 += s5_64;
        }
    }
    let inv32 = 1.0 / 32.0;
    let p32 = p32_aggregators(&s32, &corpus.real_piece_genre);

    let mut c_sim = [0.0f64; N_CENTROIDS];
    let mut c_sim_64 = [0.0f64; N_CENTROIDS];
    let mut jt_jsd = [f32::NAN; N_CENTROIDS];
    let mut jt_cos = [f32::NAN; N_CENTROIDS];
    let mut jt_l1 = [f32::NAN; N_CENTROIDS];
    let mut cg5_jsd = [f32::NAN; N_CENTROIDS];
    let mut cg5_cos = [f32::NAN; N_CENTROIDS];
    let mut cg5_w1 = [f32::NAN; N_CENTROIDS];
    let mut cg10_jsd = [f32::NAN; N_CENTROIDS];
    let mut cg10_cos = [f32::NAN; N_CENTROIDS];
    let mut cg10_w1 = [f32::NAN; N_CENTROIDS];
    let mut cg20_jsd = [f32::NAN; N_CENTROIDS];
    let mut cg20_cos = [f32::NAN; N_CENTROIDS];
    let mut cg20_w1 = [f32::NAN; N_CENTROIDS];
    let mut xc_pear = [f32::NAN; N_CENTROIDS];
    let mut xc_cos = [f32::NAN; N_CENTROIDS];

    for c in 0..N_CENTROIDS {
        let r = &corpus.centroids[c];
        let (non_xc, s_jt, s_cg5, s_cg10, s_cg20, _) = sim_common(r);
        let (r_xc, r_xc_n) = if use_b64_primary {
            (&r.xc64, r.xc64_norm)
        } else {
            (&r.xc256, r.xc256_norm)
        };
        let s_xc = cos_sim01_pre(xc, xc_norm, r_xc, r_xc_n);
        c_sim[c] = non_xc + 0.20 * s_xc;
        if want_b64 {
            let s_xc64 = cos_sim01_pre(&dv.xc64, dv.xc64_norm, &r.xc64, r.xc64_norm);
            c_sim_64[c] = non_xc + 0.20 * s_xc64;
        }
        if deep_mode > 0 {
            jt_l1[c] = san(l1_sim(&dv.jt4, &r.jt4));
            cg5_w1[c] = san(w1_sim_cdf(&dv.cg5_cdf, &r.cg5_cdf));
            cg10_jsd[c] = san(s_cg10);
            cg10_w1[c] = san(w1_sim_cdf(&dv.cg10_cdf, &r.cg10_cdf));
            if dv.has_w20 {
                cg20_jsd[c] = san(s_cg20);
            }
            let (r_xc_c, r_xc_cn) = if use_b64_primary {
                (&r.xc64_c, r.xc64_c_norm)
            } else {
                (&r.xc256_c, r.xc256_c_norm)
            };
            xc_pear[c] = san(pearson_pre_17(xc_c, xc_c_norm, r_xc_c, r_xc_cn));

            if deep_mode >= 2 {
                jt_jsd[c] = san(s_jt);
                jt_cos[c] = san(cos_sim01_pre(&dv.jt4, dv.jt4_norm, &r.jt4, r.jt4_norm));
                cg5_jsd[c] = san(s_cg5);
                cg5_cos[c] = san(cos_sim01_pre(&dv.cg5, dv.cg5_norm, &r.cg5, r.cg5_norm));
                cg10_cos[c] = san(cos_sim01_pre(&dv.cg10, dv.cg10_norm, &r.cg10, r.cg10_norm));
                if dv.has_w20 {
                    cg20_cos[c] = san(cos_sim01_pre(&dv.cg20, dv.cg20_norm, &r.cg20, r.cg20_norm));
                    cg20_w1[c] = san(w1_sim_cdf(&dv.cg20_cdf, &r.cg20_cdf));
                }
                xc_cos[c] = san(s_xc);
            }
        }
    }

    let mut sum8 = 0.0f64;
    for g in 0..N_GENRES {
        sum8 += c_sim[g];
    }
    let mut prefs = [0.0f64; N_GENRES];
    let mut zcore_s = [0.0f64; N_GENRES];
    for g in 0..N_GENRES {
        prefs[g] = c_sim[g] - (sum8 - c_sim[g]) / 7.0;
        let r = &corpus.centroids[g];
        let (rz, rzn) = if use_b64_primary {
            (&r.zcore_64, r.zcore_64_norm)
        } else {
            (&r.zcore_256, r.zcore_256_norm)
        };
        zcore_s[g] = cos_sim01_pre(&zc_z, zc_norm, rz, rzn);
    }

    let real_mean = p32[0];
    let max_ctrl = c_sim[8].max(c_sim[9]).max(c_sim[10]).max(c_sim[11]);

    let xc_lag0 = xc[8];
    let pos_s = 0.5 * (xc[9] + xc[10]);
    let neg_s = 0.5 * (xc[6] + xc[7]);
    let pos_m = 0.25 * (xc[9] + xc[10] + xc[11] + xc[12]);
    let neg_m = 0.25 * (xc[4] + xc[5] + xc[6] + xc[7]);
    let mut pos_l = 0.0f64;
    let mut neg_l = 0.0f64;
    for k in 0..8 {
        neg_l += xc[k];
        pos_l += xc[9 + k];
    }
    pos_l *= 0.125;
    neg_l *= 0.125;
    let xc_peak_sharp = xc[8] - 0.5 * (xc[7] + xc[9]);

    let mut univ = [f32::NAN; N_UNIV];
    univ[0] = san(dv.oib);
    univ[1] = san(dv.oib.abs());
    univ[2] = san(dv.log_onsets);
    univ[3] = san(dv.dom_ratio_a);
    univ[4] = san(dv.alt_idx);
    univ[5] = san(dv.jt4[0]);
    univ[6] = san(dv.jt4[3]);
    univ[7] = san(dv.jt4[1] + dv.jt4[2]);
    univ[8] = san(dv.jt4[0] - dv.jt4[3]);
    univ[9] = san(dv.jt4_ent);
    univ[10] = san(dv.dom_switch);
    univ[11] = san(dv.imb_std);
    univ[12] = san(dv.cg5_ent_obs);
    univ[13] = san(dv.cg5_pvi);
    univ[14] = san(dv.cg5_mean);
    univ[15] = san(dv.cg10_ent_obs);
    univ[16] = san(dv.cg10_pvi);
    univ[17] = san(dv.cg10_mean);
    univ[18] = san(dv.cg10_ent_obs - dv.cg5_ent_obs);
    univ[19] = san(dv.cg10_pvi - dv.cg5_pvi);
    univ[20] = san(xc_lag0);
    univ[21] = san(pos_s - neg_s);
    univ[22] = san(pos_m - neg_m);
    univ[23] = san(pos_l - neg_l);
    univ[24] = san(xc_peak_sharp);
    univ[25] = san(pos_m);
    univ[26] = san(neg_m);

    for c in 0..N_CENTROIDS {
        univ[27 + c] = san(c_sim[c]);
    }
    for g in 0..N_GENRES {
        univ[39 + g] = san(prefs[g]);
        univ[47 + g] = san(zcore_s[g]);
    }
    univ[55] = san(real_mean - max_ctrl);
    univ[56] = san(real_mean - c_sim[8]);
    univ[57] = san(real_mean - c_sim[9]);
    univ[58] = san(real_mean - c_sim[10]);
    univ[59] = san(real_mean - c_sim[11]);
    for k in 0..7 {
        univ[60 + k] = san(p32[k]);
    }
    univ[67] = san(p_jt * inv32);
    univ[68] = san(p_cg5 * inv32);
    univ[69] = san(p_cg10 * inv32);
    univ[70] = san(p_xc * inv32);
    univ[71] = san(p_sc * inv32);

    if let Some(u64) = also_b64_univ {
        u64[0..20].copy_from_slice(&univ[0..20]);
        let x6 = &dv.xc64;
        let ps6 = 0.5 * (x6[9] + x6[10]);
        let ns6 = 0.5 * (x6[6] + x6[7]);
        let pm6 = 0.25 * (x6[9] + x6[10] + x6[11] + x6[12]);
        let nm6 = 0.25 * (x6[4] + x6[5] + x6[6] + x6[7]);
        let mut pl6 = 0.0f64;
        let mut nl6 = 0.0f64;
        for k in 0..8 {
            nl6 += x6[k];
            pl6 += x6[9 + k];
        }
        pl6 *= 0.125;
        nl6 *= 0.125;
        u64[20] = san(x6[8]);
        u64[21] = san(ps6 - ns6);
        u64[22] = san(pm6 - nm6);
        u64[23] = san(pl6 - nl6);
        u64[24] = san(x6[8] - 0.5 * (x6[7] + x6[9]));
        u64[25] = san(pm6);
        u64[26] = san(nm6);

        let mut sum8_64 = 0.0f64;
        for c in 0..N_CENTROIDS {
            u64[27 + c] = san(c_sim_64[c]);
        }
        for g in 0..N_GENRES {
            sum8_64 += c_sim_64[g];
        }
        let raw_zc64 = [
            dv.alt_idx,
            dv.dom_switch,
            dv.imb_std,
            dv.jt4[0],
            dv.jt4[1],
            dv.jt4[2],
            dv.jt4[3],
            x6[8],
        ];
        let mut zc64 = [0.0f64; 8];
        for k in 0..8 {
            zc64[k] = (raw_zc64[k] - corpus.zcore_64_mu[k]) * corpus.zcore_64_inv_sd[k];
        }
        let zc64_norm = vec_norm(&zc64);
        for g in 0..N_GENRES {
            u64[39 + g] = san(c_sim_64[g] - (sum8_64 - c_sim_64[g]) / 7.0);
            let r = &corpus.centroids[g];
            u64[47 + g] = san(cos_sim01_pre(&zc64, zc64_norm, &r.zcore_64, r.zcore_64_norm));
        }
        let p32_64 = p32_aggregators(&s32_64, &corpus.real_piece_genre);
        let rm64 = p32_64[0];
        let mc64 = c_sim_64[8]
            .max(c_sim_64[9])
            .max(c_sim_64[10])
            .max(c_sim_64[11]);
        u64[55] = san(rm64 - mc64);
        u64[56] = san(rm64 - c_sim_64[8]);
        u64[57] = san(rm64 - c_sim_64[9]);
        u64[58] = san(rm64 - c_sim_64[10]);
        u64[59] = san(rm64 - c_sim_64[11]);
        for k in 0..7 {
            u64[60 + k] = san(p32_64[k]);
        }
        u64[67] = univ[67];
        u64[68] = univ[68];
        u64[69] = univ[69];
        u64[70] = san(p_xc_64 * inv32);
        u64[71] = univ[71];
    }

    let mut w20_block = [f32::NAN; 8];
    if dv.has_w20 {
        w20_block[0] = san(dv.cg20_ent_obs);
        w20_block[1] = san(dv.cg20_pvi);
        w20_block[2] = san(dv.cg20_mean);
        w20_block[3] = san(dv.cg20_ent_obs - dv.cg5_ent_obs);
        w20_block[4] = san(dv.cg20_ent_obs - dv.cg10_ent_obs);
        w20_block[5] = san(dv.cg20_pvi - dv.cg5_pvi);
        w20_block[6] = san(dv.cg20_pvi - dv.cg10_pvi);
        w20_block[7] = san(p_cg20 * inv32);
    }

    let mut hedges_sim = [f32::NAN; N_HEDGES];
    let mut hedges_zcore = [f32::NAN; N_HEDGES];
    let mut hedges_cg10_w1 = [f32::NAN; N_HEDGES];
    let mut hedges_jt_jsd = [f32::NAN; N_HEDGES];
    let mut hedges_xc_pear = [f32::NAN; N_HEDGES];
    for h in 0..N_HEDGES {
        let (g1, g2) = HEDGE_PAIRS[h];
        hedges_sim[h] = san(c_sim[g1] - c_sim[g2]);
        hedges_zcore[h] = san(zcore_s[g1] - zcore_s[g2]);
        if need_pillar_hedges {
            hedges_cg10_w1[h] = cg10_w1[g1] - cg10_w1[g2];
            hedges_jt_jsd[h] = jt_jsd[g1] - jt_jsd[g2];
            hedges_xc_pear[h] = xc_pear[g1] - xc_pear[g2];
        }
    }

    let mut dual_res_b64 = [f32::NAN; 31];
    if need_dual_res && dv.has_xc256 {
        let x6 = &dv.xc64;
        let ps6 = 0.5 * (x6[9] + x6[10]);
        let ns6 = 0.5 * (x6[6] + x6[7]);
        let pm6 = 0.25 * (x6[9] + x6[10] + x6[11] + x6[12]);
        let nm6 = 0.25 * (x6[4] + x6[5] + x6[6] + x6[7]);
        let mut pl6 = 0.0f64;
        let mut nl6 = 0.0f64;
        for k in 0..8 {
            nl6 += x6[k];
            pl6 += x6[9 + k];
        }
        pl6 *= 0.125;
        nl6 *= 0.125;
        let sharp6 = x6[8] - 0.5 * (x6[7] + x6[9]);

        dual_res_b64[0] = san(x6[8]);
        dual_res_b64[1] = san(ps6 - ns6);
        dual_res_b64[2] = san(pm6 - nm6);
        dual_res_b64[3] = san(pl6 - nl6);
        dual_res_b64[4] = san(sharp6);
        dual_res_b64[5] = san(x6[8] - dv.xc256[8]);
        dual_res_b64[6] = san((pm6 - nm6) - (pos_m - neg_m));
        for c in 0..N_CENTROIDS {
            let r = &corpus.centroids[c];
            dual_res_b64[7 + c] = san(pearson_pre_17(
                &dv.xc64_c,
                dv.xc64_c_norm,
                &r.xc64_c,
                r.xc64_c_norm,
            ));
            dual_res_b64[19 + c] = san(cos_sim01_pre(x6, dv.xc64_norm, &r.xc64, r.xc64_norm));
        }
    }

    FullMatchOut {
        univ,
        w20_block,
        jt_jsd,
        jt_cos,
        jt_l1,
        cg5_jsd,
        cg5_cos,
        cg5_w1,
        cg10_jsd,
        cg10_cos,
        cg10_w1,
        cg20_jsd,
        cg20_cos,
        cg20_w1,
        xc_pear,
        xc_cos,
        hedges_sim,
        hedges_zcore,
        hedges_cg10_w1,
        hedges_jt_jsd,
        hedges_xc_pear,
        dual_res_b64,
    }
}

/// Evaluate cross-layer Orderbook-vs-Trade xcorr features (59 base + optional 28 hedges = 87).
pub fn eval_cross_layer_profile(
    p_ob: &[f64],
    p_tx: &[f64],
    use_b64: bool,
    corpus: &CorpusV2Ref,
    need_hedges: bool,
    out: &mut [f32],
) {
    let n = p_ob.len();
    debug_assert_eq!(n, p_tx.len());
    let xc = compute_xcorr_17_slice(p_ob, p_tx);
    let xc_norm = vec_norm(&xc);
    let (xc_c, xc_c_norm) = center_vec(&xc);

    let pos_s = 0.5 * (xc[9] + xc[10]);
    let neg_s = 0.5 * (xc[6] + xc[7]);
    let pos_m = 0.25 * (xc[9] + xc[10] + xc[11] + xc[12]);
    let neg_m = 0.25 * (xc[4] + xc[5] + xc[6] + xc[7]);
    let mut pos_l = 0.0f64;
    let mut neg_l = 0.0f64;
    let mut pos_e = 0.0f64;
    let mut neg_e = 0.0f64;
    for k in 0..8 {
        neg_l += xc[k];
        pos_l += xc[9 + k];
        if xc[k] > 0.0 {
            neg_e += xc[k];
        }
        if xc[9 + k] > 0.0 {
            pos_e += xc[9 + k];
        }
    }
    pos_l *= 0.125;
    neg_l *= 0.125;

    let mut best_idx = 8usize;
    let mut best_val = xc[8];
    let mut min_val = xc[8];
    let mut sq_sum = 0.0f64;
    for i in 0..17 {
        let v = xc[i];
        sq_sum += v * v;
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
        if v < min_val {
            min_val = v;
        }
    }
    let peak_lag = ((best_idx as f64) - 8.0) / 8.0;
    let peak_sharp = xc[8] - 0.5 * (xc[7] + xc[9]);
    let xc_energy = (sq_sum / 17.0).sqrt();
    let xc_pos_share = pos_e / (pos_e + neg_e + 1e-12);

    let n_seg = if n == 256 { 32usize } else { 16usize };
    let step = n / n_seg;
    let mut dom = [0i8; 32];
    for g in 0..n_seg {
        let mut sa = 0.0f64;
        let mut sb = 0.0f64;
        let base = g * step;
        for k in 0..step {
            sa += p_ob[base + k];
            sb += p_tx[base + k];
        }
        dom[g] = if sa > sb {
            1
        } else if sb > sa {
            -1
        } else {
            0
        };
    }
    let mut flips = 0usize;
    for g in 1..n_seg {
        if dom[g] * dom[g - 1] == -1 {
            flips += 1;
        }
    }
    let dom_switch_cross = (flips as f64) / ((n_seg - 1) as f64);

    out[0] = san(xc[8]);
    out[1] = san(pos_s - neg_s);
    out[2] = san(pos_m - neg_m);
    out[3] = san(pos_l - neg_l);
    out[4] = san(pos_s);
    out[5] = san(neg_s);
    out[6] = san(pos_m);
    out[7] = san(neg_m);
    out[8] = san(peak_lag);
    out[9] = san(best_val);
    out[10] = san(min_val);
    out[11] = san(peak_sharp);
    out[12] = san(xc_energy);
    out[13] = san(xc_pos_share);
    out[14] = san(dom_switch_cross);

    let mut c_cos = [0.0f64; N_CENTROIDS];
    for c in 0..N_CENTROIDS {
        let r = &corpus.centroids[c];
        let (r_xc, r_n, r_c, r_cn) = if use_b64 {
            (&r.xc64, r.xc64_norm, &r.xc64_c, r.xc64_c_norm)
        } else {
            (&r.xc256, r.xc256_norm, &r.xc256_c, r.xc256_c_norm)
        };
        let cs = cos_sim01_pre(&xc, xc_norm, r_xc, r_n);
        let pr = pearson_pre_17(&xc_c, xc_c_norm, r_c, r_cn);
        c_cos[c] = cs;
        out[15 + c] = san(cs);
        out[27 + c] = san(pr);
    }

    let mut sum8 = 0.0f64;
    for g in 0..N_GENRES {
        sum8 += c_cos[g];
    }
    for g in 0..N_GENRES {
        out[39 + g] = san(c_cos[g] - (sum8 - c_cos[g]) / 7.0);
    }

    let mut s32 = [0.0f64; 32];
    for i in 0..32 {
        let r = &corpus.real_pieces[i];
        let (r_xc, r_n) = if use_b64 {
            (&r.xc64, r.xc64_norm)
        } else {
            (&r.xc256, r.xc256_norm)
        };
        s32[i] = cos_sim01_pre(&xc, xc_norm, r_xc, r_n);
    }
    let p32 = p32_aggregators(&s32, &corpus.real_piece_genre);
    let real_mean = p32[0];
    let max_ctrl = c_cos[8].max(c_cos[9]).max(c_cos[10]).max(c_cos[11]);

    out[47] = san(real_mean - max_ctrl);
    out[48] = san(real_mean - c_cos[8]);
    out[49] = san(real_mean - c_cos[9]);
    out[50] = san(real_mean - c_cos[10]);
    out[51] = san(real_mean - c_cos[11]);

    for k in 0..7 {
        out[52 + k] = san(p32[k]);
    }

    if need_hedges {
        for h in 0..N_HEDGES {
            let (g1, g2) = HEDGE_PAIRS[h];
            out[59 + h] = san(c_cos[g1] - c_cos[g2]);
        }
    }
}
