//! Corpus V2 Loader & Precomputed Reference Tables (12 centroids + 32 real pieces)
//! Precomputes exact half-negative-entropies `0.5 * sum(q * ln(q))` and inverse norms
//! for 100% lossless, division-free JSD and Cosine matching.

use serde::Deserialize;
use std::collections::HashMap;

pub const EPS_VAR: f64 = 1e-18;
pub const N_REAL_GENRES: usize = 8;
pub const N_CENTROIDS: usize = 12;
pub const N_REAL_PIECES: usize = 32;

pub const CENTROID_KEYS: [&str; N_CENTROIDS] = [
    "baroque_polyphony",
    "classical_dramatic",
    "romantic_waltz_nocturne",
    "groove_syncopation",
    "chinese_traditional",
    "march_military",
    "chorale_adagio",
    "jig_dance_compound",
    "control_metronome",
    "control_random_poisson",
    "control_burst_cluster",
    "control_periodic_3s_pulse",
];

pub const CENTROID_SHORT: [&str; N_CENTROIDS] = [
    "bar", "cla", "rom", "gro", "chi", "mar", "cho", "jig", "met", "poi", "bst", "p3s",
];

#[derive(Deserialize)]
struct CorpusJson {
    pieces: Vec<PieceJson>,
    genre_centroids: HashMap<String, CentroidJson>,
}

#[derive(Deserialize)]
struct PieceJson {
    id: String,
    #[allow(dead_code)]
    genre: String,
    is_control: bool,
    features: FeaturesJson,
}

#[derive(Deserialize)]
struct CentroidJson {
    features: FeaturesJson,
}

#[derive(Deserialize)]
struct FeaturesJson {
    smooth_hist_w10: Vec<f64>,
    motif_trans_9: Vec<f64>,
    motif_trigram_27: Vec<f64>,
    spec_bands_8: Vec<f64>,
    spec_bands_16: Vec<f64>,
    joint_trans_4: Vec<f64>,
    cross_gap_hist_w5_12: Vec<f64>,
    voice_xcorr_17_b64: Vec<f64>,
}

#[derive(Clone)]
pub struct RefProfile {
    pub id: String,
    pub spec16: [f64; 16],
    pub spec16_inv_norm: f64,
    pub spec16_hne: f64, // 0.5 * sum(q * ln(q))
    pub spec8: [f64; 8],
    pub spec8_hne: f64,
    pub tri27: [f64; 27],
    pub tri27_inv_norm: f64,
    pub tri27_hne_bins: [f64; 27], // precomputed 0.5 * q[i] * ln(q[i]) for q[i] > 1e-30
    pub tri27_tfidf: [f64; 27],
    pub tri27_tfidf_inv_norm: f64,
    pub smooth16: [f64; 16],
    pub smooth16_hne: f64,
    pub motif9: [f64; 9],
    pub motif9_hne: f64,
    pub joint4: [f64; 4],
    pub joint4_hne: f64,
    pub cgap12: [f64; 12],
    pub cgap12_hne: f64,
    pub xcorr17: [f64; 17],
    pub xcorr17_inv_norm: f64,
}

pub struct CorpusV2 {
    pub centroids: Vec<RefProfile>,   // length 12 (8 real + 4 controls)
    pub real_pieces: Vec<RefProfile>, // length 32 (real pieces in corpus JSON order)
    pub tri_idf: [f64; 27],           // smooth IDF weights computed from 32 real pieces
}

fn to_arr<const N: usize>(v: &[f64], label: &str) -> Result<[f64; N], String> {
    if v.len() != N {
        return Err(format!("corpus field {label} len {} != {N}", v.len()));
    }
    let mut out = [0.0f64; N];
    out.copy_from_slice(v);
    Ok(out)
}

#[inline]
pub fn normalize_prob<const N: usize>(mut a: [f64; N]) -> [f64; N] {
    let mut s = 0.0f64;
    for i in 0..N {
        if !a[i].is_finite() || a[i] < 0.0 {
            a[i] = 0.0;
        }
        s += a[i];
    }
    if s > EPS_VAR {
        let inv = 1.0 / s;
        for i in 0..N {
            a[i] *= inv;
        }
    } else {
        let u = 1.0 / (N as f64);
        for i in 0..N {
            a[i] = u;
        }
    }
    a
}

#[inline(always)]
pub fn vec_norm<const N: usize>(a: &[f64; N]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..N {
        s += a[i] * a[i];
    }
    s.sqrt()
}

#[inline(always)]
pub fn inv_norm(n: f64) -> f64 {
    if n > EPS_VAR {
        1.0 / n
    } else {
        0.0
    }
}

/// Exact `0.5 * sum_{p_i > 1e-30} p_i * ln(p_i)` for algebraic JSD identity.
#[inline(always)]
pub fn half_neg_entropy<const N: usize>(p: &[f64; N]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..N {
        let v = p[i];
        if v > 1e-30 {
            s += v * v.ln();
        }
    }
    0.5 * s
}

fn build_profile(id: String, f: &FeaturesJson, tri_idf: &[f64; 27]) -> Result<RefProfile, String> {
    let spec16 = normalize_prob(to_arr::<16>(&f.spec_bands_16, "spec_bands_16")?);
    let spec16_inv_norm = inv_norm(vec_norm(&spec16));
    let spec16_hne = half_neg_entropy(&spec16);

    let spec8 = normalize_prob(to_arr::<8>(&f.spec_bands_8, "spec_bands_8")?);
    let spec8_hne = half_neg_entropy(&spec8);

    let tri27 = normalize_prob(to_arr::<27>(&f.motif_trigram_27, "motif_trigram_27")?);
    let tri27_inv_norm = inv_norm(vec_norm(&tri27));
    let mut tri27_hne_bins = [0.0f64; 27];
    for i in 0..27 {
        let q = tri27[i];
        if q > 1e-30 {
            tri27_hne_bins[i] = 0.5 * q * q.ln();
        }
    }

    let mut tri27_tfidf = [0.0f64; 27];
    for i in 0..27 {
        tri27_tfidf[i] = tri27[i] * tri_idf[i];
    }
    let tri27_tfidf_inv_norm = inv_norm(vec_norm(&tri27_tfidf));

    let smooth16 = normalize_prob(to_arr::<16>(&f.smooth_hist_w10, "smooth_hist_w10")?);
    let smooth16_hne = half_neg_entropy(&smooth16);

    let motif9 = normalize_prob(to_arr::<9>(&f.motif_trans_9, "motif_trans_9")?);
    let motif9_hne = half_neg_entropy(&motif9);

    let joint4 = normalize_prob(to_arr::<4>(&f.joint_trans_4, "joint_trans_4")?);
    let joint4_hne = half_neg_entropy(&joint4);

    let cgap12 = normalize_prob(to_arr::<12>(&f.cross_gap_hist_w5_12, "cross_gap_hist_w5_12")?);
    let cgap12_hne = half_neg_entropy(&cgap12);

    let xcorr17 = to_arr::<17>(&f.voice_xcorr_17_b64, "voice_xcorr_17_b64")?;
    let xcorr17_inv_norm = inv_norm(vec_norm(&xcorr17));

    Ok(RefProfile {
        id,
        spec16,
        spec16_inv_norm,
        spec16_hne,
        spec8,
        spec8_hne,
        tri27,
        tri27_inv_norm,
        tri27_hne_bins,
        tri27_tfidf,
        tri27_tfidf_inv_norm,
        smooth16,
        smooth16_hne,
        motif9,
        motif9_hne,
        joint4,
        joint4_hne,
        cgap12,
        cgap12_hne,
        xcorr17,
        xcorr17_inv_norm,
    })
}

pub fn parse_corpus_v2_str(text: &str) -> Result<CorpusV2, String> {
    let raw: CorpusJson = serde_json::from_str(text)
        .map_err(|e| format!("failed to parse embedded corpus_v2 JSON: {e}"))?;

    let real_raw: Vec<&PieceJson> = raw.pieces.iter().filter(|p| !p.is_control).collect();
    if real_raw.len() != N_REAL_PIECES {
        return Err(format!(
            "expected {N_REAL_PIECES} real pieces in corpus_v2, got {}",
            real_raw.len()
        ));
    }

    let mut mean_tri = [0.0f64; 27];
    for p in &real_raw {
        let t = normalize_prob(to_arr::<27>(&p.features.motif_trigram_27, "motif_trigram_27")?);
        for k in 0..27 {
            mean_tri[k] += t[k];
        }
    }
    let inv_n = 1.0 / (N_REAL_PIECES as f64);
    let mut tri_idf = [0.0f64; 27];
    for k in 0..27 {
        let avg = mean_tri[k] * inv_n;
        tri_idf[k] = (1.05f64 / (avg + 0.02)).ln().max(0.1);
    }

    let mut centroids = Vec::with_capacity(N_CENTROIDS);
    for key in CENTROID_KEYS {
        let c = raw
            .genre_centroids
            .get(key)
            .ok_or_else(|| format!("corpus missing centroid {key}"))?;
        centroids.push(build_profile(key.to_string(), &c.features, &tri_idf)?);
    }

    let mut real_pieces = Vec::with_capacity(N_REAL_PIECES);
    for p in real_raw {
        real_pieces.push(build_profile(p.id.clone(), &p.features, &tri_idf)?);
    }

    Ok(CorpusV2 {
        centroids,
        real_pieces,
        tri_idf,
    })
}

/// Exact algebraic JSD similarity using precomputed half-negative-entropies:
///   JSD(p, q) = 0.5*sum(p ln p) + 0.5*sum(q ln q) - sum(m ln m), m = 0.5*(p+q)
/// 100% mathematically identical (zero divisions, 1 ln() per non-zero bin instead of 2).
#[inline(always)]
pub fn jsd_sim_fast<const N: usize>(p: &[f64; N], p_hne: f64, q: &[f64; N], q_hne: f64) -> f64 {
    let mut m_ln_m = 0.0f64;
    for i in 0..N {
        let m = 0.5 * (p[i] + q[i]);
        if m > 1e-30 {
            m_ln_m += m * m.ln();
        }
    }
    let jsd = p_hne + q_hne - m_ln_m;
    let ratio = (jsd / std::f64::consts::LN_2).clamp(0.0, 1.0);
    1.0 - ratio.sqrt()
}

/// Exact algebraic JSD for 27-bin trigram distributions:
///   - Skips `.ln()` whenever `p[i] <= 1e-30` OR `q[i] <= 1e-30`
///   - Single in-order accumulator `jsd += 0.5 * pi * LN_2` / `0.5 * qi * LN_2` matches
///     classic KL-form `0.5 * pi * (pi / m).ln()` BIT-FOR-BIT on every disjoint bin!
///   - Overlapping bins compute `(p_hne_bins[i] + q_hne_bins[i]) - m * m.ln()` (1 `.ln()`, zero division!)
#[inline(always)]
pub fn jsd_sim_tri27(
    p: &[f64; 27],
    p_hne_bins: &[f64; 27],
    q: &[f64; 27],
    q_hne_bins: &[f64; 27],
) -> f64 {
    const LN_2: f64 = std::f64::consts::LN_2;
    let mut jsd = 0.0f64;
    for i in 0..27 {
        let pi = p[i];
        let qi = q[i];
        if pi <= 1e-30 {
            if qi > 1e-30 {
                jsd += 0.5 * qi * LN_2;
            }
        } else if qi <= 1e-30 {
            jsd += 0.5 * pi * LN_2;
        } else {
            let m = 0.5 * (pi + qi);
            jsd += (p_hne_bins[i] + q_hne_bins[i]) - m * m.ln();
        }
    }
    let ratio = (jsd / LN_2).clamp(0.0, 1.0);
    1.0 - ratio.sqrt()
}

#[inline(always)]
pub fn cos_sim_inv<const N: usize>(
    p: &[f64; N],
    p_inv_norm: f64,
    q: &[f64; N],
    q_inv_norm: f64,
) -> f64 {
    if p_inv_norm == 0.0 || q_inv_norm == 0.0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for i in 0..N {
        dot += p[i] * q[i];
    }
    (dot * p_inv_norm * q_inv_norm).clamp(-1.0, 1.0)
}

#[inline(always)]
pub fn l1_sim<const N: usize>(p: &[f64; N], q: &[f64; N]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..N {
        s += (p[i] - q[i]).abs();
    }
    (1.0 - 0.5 * s).clamp(0.0, 1.0)
}
