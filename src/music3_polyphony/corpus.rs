use serde::Deserialize;
use std::collections::HashMap;

pub const EPS_VAR: f64 = 1e-18;
pub const N_GENRES: usize = 8;
pub const N_CENTROIDS: usize = 12;
pub const N_HEDGES: usize = 28;

pub const GENRE_KEYS: [&str; N_GENRES] = [
    "baroque_polyphony",
    "classical_dramatic",
    "romantic_waltz_nocturne",
    "groove_syncopation",
    "chinese_traditional",
    "march_military",
    "chorale_adagio",
    "jig_dance_compound",
];

pub const GENRE_SHORT: [&str; N_GENRES] = [
    "baroque",
    "classical",
    "romantic",
    "groove",
    "chinese",
    "march",
    "chorale",
    "jig",
];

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
    "baroque",
    "classical",
    "romantic",
    "groove",
    "chinese",
    "march",
    "chorale",
    "jig",
    "metro",
    "poisson",
    "burst",
    "pulse3s",
];

/// All C(8, 2) = 28 pairwise real-genre hedge indices (g1 < g2).
pub const HEDGE_PAIRS: [(usize, usize); N_HEDGES] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 7),
    (2, 3),
    (2, 4),
    (2, 5),
    (2, 6),
    (2, 7),
    (3, 4),
    (3, 5),
    (3, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (4, 7),
    (5, 6),
    (5, 7),
    (6, 7),
];

#[derive(Deserialize)]
struct CorpusJson {
    pieces: Vec<CorpusPieceJson>,
    genre_centroids: HashMap<String, CorpusCentroidJson>,
}

#[derive(Deserialize)]
struct CorpusPieceJson {
    #[allow(dead_code)]
    id: String,
    genre: String,
    is_control: bool,
    features: CorpusFeatureJson,
}

#[derive(Deserialize)]
struct CorpusCentroidJson {
    features: CorpusFeatureJson,
}

#[derive(Deserialize)]
struct CorpusFeatureJson {
    alternation_index: f64,
    joint_trans_4: Vec<f64>,
    cross_gap_hist_w5_12: Vec<f64>,
    cross_gap_hist_12: Vec<f64>,
    cross_gap_hist_w20_12: Vec<f64>,
    voice_xcorr_17: Vec<f64>,
    voice_xcorr_17_b64: Vec<f64>,
    dominance_switch_rate: f64,
    voice_imbalance_std: f64,
}

#[derive(Clone)]
pub struct DualVoiceRef {
    pub jt4: [f64; 4],
    pub jt4_qlq: [f64; 4],
    pub jt4_norm: f64,
    pub jt4_ent: f64,

    pub cg5: [f64; 12],
    pub cg5_qlq: [f64; 12],
    pub cg5_norm: f64,
    pub cg5_ent: f64,
    pub cg5_cdf: [f64; 12],

    pub cg10: [f64; 12],
    pub cg10_qlq: [f64; 12],
    pub cg10_norm: f64,
    pub cg10_ent: f64,
    pub cg10_cdf: [f64; 12],

    pub cg20: [f64; 12],
    pub cg20_qlq: [f64; 12],
    pub cg20_norm: f64,
    pub cg20_ent: f64,
    pub cg20_cdf: [f64; 12],

    pub xc256: [f64; 17],
    pub xc256_norm: f64,
    pub xc256_c: [f64; 17],
    pub xc256_c_norm: f64,

    pub xc64: [f64; 17],
    pub xc64_norm: f64,
    pub xc64_c: [f64; 17],
    pub xc64_c_norm: f64,

    pub dv_scalar_z: [f64; 3],

    pub zcore_256: [f64; 8],
    pub zcore_256_norm: f64,
    pub zcore_64: [f64; 8],
    pub zcore_64_norm: f64,
}

pub struct CorpusV2Ref {
    pub real_pieces: Vec<DualVoiceRef>,
    pub real_piece_genre: Vec<usize>,
    pub centroids: [DualVoiceRef; N_CENTROIDS],
    pub dv_scalar_mu: [f64; 3],
    pub dv_scalar_inv_sd: [f64; 3],
    pub zcore_256_mu: [f64; 8],
    pub zcore_256_inv_sd: [f64; 8],
    pub zcore_64_mu: [f64; 8],
    pub zcore_64_inv_sd: [f64; 8],
}

fn to_arr<const N: usize>(v: &[f64], label: &str) -> Result<[f64; N], String> {
    if v.len() != N {
        return Err(format!("字段 {label} 长度 {} != {N}", v.len()));
    }
    let mut out = [0.0f64; N];
    out.copy_from_slice(v);
    Ok(out)
}

#[inline]
pub fn normalize_prob<const N: usize>(mut a: [f64; N]) -> [f64; N] {
    let mut s = 0.0f64;
    for i in 0..N {
        if a[i] < 0.0 || !a[i].is_finite() {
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

#[inline]
pub fn vec_norm<const N: usize>(a: &[f64; N]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..N {
        s += a[i] * a[i];
    }
    s.sqrt()
}

/// Simultaneously compute `[p_i * log2(p_i)]` and Shannon entropy `H(p) = max(0, -sum(p_i * log2(p_i)))`.
#[inline]
pub fn prob_log_and_entropy<const N: usize>(p: &[f64; N]) -> ([f64; N], f64) {
    let mut plp = [0.0f64; N];
    let mut h = 0.0f64;
    for i in 0..N {
        if p[i] > 1e-18 {
            let v = p[i] * p[i].log2();
            plp[i] = v;
            h -= v;
        }
    }
    (plp, h.max(0.0))
}

#[inline]
pub fn build_cdf<const N: usize>(p: &[f64; N]) -> [f64; N] {
    let mut c = [0.0f64; N];
    let mut acc = 0.0f64;
    for i in 0..N {
        acc += p[i];
        c[i] = acc;
    }
    c
}

#[inline]
pub fn center_vec<const N: usize>(a: &[f64; N]) -> ([f64; N], f64) {
    let mut s = 0.0f64;
    for i in 0..N {
        s += a[i];
    }
    let m = s / (N as f64);
    let mut out = [0.0f64; N];
    let mut sq = 0.0f64;
    for i in 0..N {
        let d = a[i] - m;
        out[i] = d;
        sq += d * d;
    }
    (out, sq.sqrt())
}

fn fit_mu_sd<const D: usize>(rows: &[[f64; D]]) -> ([f64; D], [f64; D], [f64; D]) {
    let n = rows.len() as f64;
    let mut mu = [0.0f64; D];
    for r in rows {
        for k in 0..D {
            mu[k] += r[k];
        }
    }
    for k in 0..D {
        mu[k] /= n;
    }
    let mut var = [0.0f64; D];
    for r in rows {
        for k in 0..D {
            let d = r[k] - mu[k];
            var[k] += d * d;
        }
    }
    let mut sd = [0.0f64; D];
    let mut inv_sd = [0.0f64; D];
    for k in 0..D {
        sd[k] = (var[k] / n).sqrt().max(1e-9);
        inv_sd[k] = 1.0 / sd[k];
    }
    (mu, sd, inv_sd)
}

fn raw_zcore(f: &CorpusFeatureJson, use_b64: bool) -> Result<[f64; 8], String> {
    let jt = to_arr::<4>(&f.joint_trans_4, "joint_trans_4")?;
    let xc = if use_b64 {
        to_arr::<17>(&f.voice_xcorr_17_b64, "voice_xcorr_17_b64")?
    } else {
        to_arr::<17>(&f.voice_xcorr_17, "voice_xcorr_17")?
    };
    Ok([
        f.alternation_index,
        f.dominance_switch_rate,
        f.voice_imbalance_std,
        jt[0],
        jt[1],
        jt[2],
        jt[3],
        xc[8],
    ])
}

/// 从内嵌字符串（`crate::music_common::CORPUS_V2_JSON`）解析 V2 曲库并预计算全套静态查找表。
pub fn parse_corpus_v2_str(text: &str) -> Result<CorpusV2Ref, String> {
    let raw: CorpusJson = serde_json::from_str(text)
        .map_err(|e| format!("解析内嵌曲库 V2 JSON 失败: {e}"))?;

    let mut real_dv_scalars: Vec<[f64; 3]> = Vec::new();
    let mut real_zcore_256: Vec<[f64; 8]> = Vec::new();
    let mut real_zcore_64: Vec<[f64; 8]> = Vec::new();

    for p in &raw.pieces {
        if !p.is_control {
            real_dv_scalars.push([
                p.features.alternation_index,
                p.features.dominance_switch_rate,
                p.features.voice_imbalance_std,
            ]);
            real_zcore_256.push(raw_zcore(&p.features, false)?);
            real_zcore_64.push(raw_zcore(&p.features, true)?);
        }
    }
    if real_dv_scalars.len() != 32 {
        return Err(format!(
            "曲库 V2 真实曲目数应为 32，实得 {}",
            real_dv_scalars.len()
        ));
    }

    let (dv_scalar_mu, dv_scalar_sd, dv_scalar_inv_sd) = fit_mu_sd(&real_dv_scalars);
    let (zcore_256_mu, zcore_256_sd, zcore_256_inv_sd) = fit_mu_sd(&real_zcore_256);
    let (zcore_64_mu, zcore_64_sd, zcore_64_inv_sd) = fit_mu_sd(&real_zcore_64);

    let build_ref = |f: &CorpusFeatureJson| -> Result<DualVoiceRef, String> {
        let jt4 = normalize_prob(to_arr::<4>(&f.joint_trans_4, "joint_trans_4")?);
        let cg5 = normalize_prob(to_arr::<12>(&f.cross_gap_hist_w5_12, "cross_gap_hist_w5_12")?);
        let cg10 = normalize_prob(to_arr::<12>(&f.cross_gap_hist_12, "cross_gap_hist_12")?);
        let cg20 = normalize_prob(to_arr::<12>(&f.cross_gap_hist_w20_12, "cross_gap_hist_w20_12")?);
        let xc256 = to_arr::<17>(&f.voice_xcorr_17, "voice_xcorr_17")?;
        let xc64 = to_arr::<17>(&f.voice_xcorr_17_b64, "voice_xcorr_17_b64")?;

        let (jt4_qlq, jt4_ent) = prob_log_and_entropy(&jt4);
        let (cg5_qlq, cg5_ent) = prob_log_and_entropy(&cg5);
        let (cg10_qlq, cg10_ent) = prob_log_and_entropy(&cg10);
        let (cg20_qlq, cg20_ent) = prob_log_and_entropy(&cg20);

        let (xc256_c, xc256_c_norm) = center_vec(&xc256);
        let (xc64_c, xc64_c_norm) = center_vec(&xc64);

        let raw_sc = [
            f.alternation_index,
            f.dominance_switch_rate,
            f.voice_imbalance_std,
        ];
        let mut sc_z = [0.0f64; 3];
        for k in 0..3 {
            sc_z[k] = (raw_sc[k] - dv_scalar_mu[k]) / dv_scalar_sd[k];
        }

        let r256 = raw_zcore(f, false)?;
        let mut z256 = [0.0f64; 8];
        for k in 0..8 {
            z256[k] = (r256[k] - zcore_256_mu[k]) / zcore_256_sd[k];
        }
        let r64 = raw_zcore(f, true)?;
        let mut z64 = [0.0f64; 8];
        for k in 0..8 {
            z64[k] = (r64[k] - zcore_64_mu[k]) / zcore_64_sd[k];
        }

        Ok(DualVoiceRef {
            jt4,
            jt4_qlq,
            jt4_norm: vec_norm(&jt4),
            jt4_ent,
            cg5,
            cg5_qlq,
            cg5_norm: vec_norm(&cg5),
            cg5_ent,
            cg5_cdf: build_cdf(&cg5),
            cg10,
            cg10_qlq,
            cg10_norm: vec_norm(&cg10),
            cg10_ent,
            cg10_cdf: build_cdf(&cg10),
            cg20,
            cg20_qlq,
            cg20_norm: vec_norm(&cg20),
            cg20_ent,
            cg20_cdf: build_cdf(&cg20),
            xc256,
            xc256_norm: vec_norm(&xc256),
            xc256_c,
            xc256_c_norm,
            xc64,
            xc64_norm: vec_norm(&xc64),
            xc64_c,
            xc64_c_norm,
            dv_scalar_z: sc_z,
            zcore_256: z256,
            zcore_256_norm: vec_norm(&z256),
            zcore_64: z64,
            zcore_64_norm: vec_norm(&z64),
        })
    };

    let mut real_pieces = Vec::with_capacity(32);
    let mut real_piece_genre = Vec::with_capacity(32);
    for p in &raw.pieces {
        if !p.is_control {
            let g_idx = GENRE_KEYS
                .iter()
                .position(|&k| k == p.genre)
                .ok_or_else(|| format!("未知流派 {}", p.genre))?;
            real_pieces.push(build_ref(&p.features)?);
            real_piece_genre.push(g_idx);
        }
    }

    let mut cent_vec = Vec::with_capacity(N_CENTROIDS);
    for key in CENTROID_KEYS {
        let c = raw
            .genre_centroids
            .get(key)
            .ok_or_else(|| format!("曲库 V2 缺少质心 {key}"))?;
        cent_vec.push(build_ref(&c.features)?);
    }
    let centroids: [DualVoiceRef; N_CENTROIDS] = cent_vec
        .try_into()
        .map_err(|_| "质心数组长度转换失败".to_string())?;

    Ok(CorpusV2Ref {
        real_pieces,
        real_piece_genre,
        centroids,
        dv_scalar_mu,
        dv_scalar_inv_sd,
        zcore_256_mu,
        zcore_256_inv_sd,
        zcore_64_mu,
        zcore_64_inv_sd,
    })
}
