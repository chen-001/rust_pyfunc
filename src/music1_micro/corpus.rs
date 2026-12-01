use serde::Deserialize;
use std::collections::HashMap;

pub const N_REAL_GENRES: usize = 8;
pub const N_CENTROIDS: usize = 12;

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
    "bar", "cls", "rom", "grv", "chn", "mar", "cho", "jig", "met", "poi", "brs", "p3s",
];

#[derive(Deserialize)]
struct CorpusJson {
    pieces: Vec<CorpusPieceJson>,
    genre_centroids: HashMap<String, CorpusCentroidJson>,
}

#[derive(Deserialize)]
struct CorpusPieceJson {
    id: String,
    genre: String,
    is_control: bool,
    features: CorpusFeaturesJson,
}

#[derive(Deserialize)]
struct CorpusCentroidJson {
    features: CorpusFeaturesJson,
}

#[derive(Deserialize)]
struct CorpusFeaturesJson {
    smooth_hist_w3: Vec<f64>,
    smooth_hist_w5: Vec<f64>,
    smooth_hist_w10: Vec<f64>,
    smooth_hist_w20: Vec<f64>,
    smooth_hist_w50: Vec<f64>,
    median_smooth_hist_w10: Vec<f64>,
    raw_ratio_hist_16: Vec<f64>,
    motif_trans_9: Vec<f64>,
    motif_trigram_27: Vec<f64>,
    spec_bands_8: Vec<f64>,
    spec_bands_16: Vec<f64>,
    acf_16: Vec<f64>,
    micro_scalars: MicroScalarsJson,
}

#[derive(Deserialize)]
struct MicroScalarsJson {
    npvi: f64,
    smooth_pvi: f64,
    rhythm_entropy: f64,
    cv_dt: f64,
    spectral_slope: f64,
    spectral_slope_low: f64,
    spectral_slope_high: f64,
    spectral_flatness: f64,
}

#[derive(Clone, Copy)]
pub struct DistPrecomp<const K: usize> {
    pub p: [f64; K],
    pub cdf: [f64; K],
    pub norm: f64,
    pub entropy: f64,
    pub z: [f64; K],
    pub z_norm: f64,
}

impl<const K: usize> DistPrecomp<K> {
    #[inline]
    pub fn zero() -> Self {
        Self {
            p: [0.0; K],
            cdf: [0.0; K],
            norm: 0.0,
            entropy: 0.0,
            z: [0.0; K],
            z_norm: 0.0,
        }
    }

    pub fn from_raw(p: [f64; K], mu: &[f64; K], sd: &[f64; K]) -> Self {
        let mut cdf = [0.0f64; K];
        let mut acc = 0.0f64;
        let mut norm2 = 0.0f64;
        let mut ent = 0.0f64;
        let mut z = [0.0f64; K];
        let mut z_norm2 = 0.0f64;
        for i in 0..K {
            let pi = p[i].max(0.0);
            acc += pi;
            cdf[i] = acc;
            norm2 += pi * pi;
            if pi > 0.0 {
                ent -= pi * pi.log2();
            }
            let zi = (pi - mu[i]) / sd[i];
            z[i] = zi;
            z_norm2 += zi * zi;
        }
        Self {
            p,
            cdf,
            norm: norm2.sqrt(),
            entropy: ent.max(0.0),
            z,
            z_norm: z_norm2.sqrt(),
        }
    }

    #[inline]
    pub fn from_raw_jsd_only(p: [f64; K]) -> Self {
        let mut ent = 0.0f64;
        for i in 0..K {
            let pi = p[i].max(0.0);
            if pi > 0.0 {
                ent -= pi * pi.log2();
            }
        }
        Self {
            p,
            cdf: [0.0; K],
            norm: 0.0,
            entropy: ent.max(0.0),
            z: [0.0; K],
            z_norm: 0.0,
        }
    }

    #[inline]
    pub fn from_raw_jsd_w1(p: [f64; K]) -> Self {
        let mut cdf = [0.0f64; K];
        let mut acc = 0.0f64;
        let mut ent = 0.0f64;
        for i in 0..K {
            let pi = p[i].max(0.0);
            acc += pi;
            cdf[i] = acc;
            if pi > 0.0 {
                ent -= pi * pi.log2();
            }
        }
        Self {
            p,
            cdf,
            norm: 0.0,
            entropy: ent.max(0.0),
            z: [0.0; K],
            z_norm: 0.0,
        }
    }

    #[inline]
    pub fn from_raw_jsd_z(p: [f64; K], mu: &[f64; K], sd: &[f64; K]) -> Self {
        let mut ent = 0.0f64;
        let mut z = [0.0f64; K];
        let mut z_norm2 = 0.0f64;
        for i in 0..K {
            let pi = p[i].max(0.0);
            if pi > 0.0 {
                ent -= pi * pi.log2();
            }
            let zi = (pi - mu[i]) / sd[i];
            z[i] = zi;
            z_norm2 += zi * zi;
        }
        Self {
            p,
            cdf: [0.0; K],
            norm: 0.0,
            entropy: ent.max(0.0),
            z,
            z_norm: z_norm2.sqrt(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct VecPrecomp<const K: usize> {
    pub v: [f64; K],
    pub z: [f64; K],
    pub z_norm: f64,
}

impl<const K: usize> VecPrecomp<K> {
    #[inline]
    pub fn from_raw(v: [f64; K], mu: &[f64; K], sd: &[f64; K]) -> Self {
        let mut z = [0.0f64; K];
        let mut z_norm2 = 0.0f64;
        for i in 0..K {
            let zi = (v[i] - mu[i]) / sd[i];
            z[i] = zi;
            z_norm2 += zi * zi;
        }
        Self {
            v,
            z,
            z_norm: z_norm2.sqrt(),
        }
    }
}

pub struct NormStat<const K: usize> {
    pub mu: [f64; K],
    pub sd: [f64; K],
}

pub struct CorpusNorm {
    pub w3: NormStat<16>,
    pub w5: NormStat<16>,
    pub w10: NormStat<16>,
    pub w20: NormStat<16>,
    pub w50: NormStat<16>,
    pub med10: NormStat<16>,
    pub raw16: NormStat<16>,
    pub m9: NormStat<9>,
    pub m27: NormStat<27>,
    pub sp8: NormStat<8>,
    pub sp16: NormStat<16>,
    pub acf16: NormStat<16>,
    pub ms8: NormStat<8>,
}

pub struct TargetProfile {
    #[allow(dead_code)]
    pub id: String,
    pub genre_idx: usize,
    #[allow(dead_code)]
    pub is_control: bool,
    pub w3: DistPrecomp<16>,
    pub w5: DistPrecomp<16>,
    pub w10: DistPrecomp<16>,
    pub w20: DistPrecomp<16>,
    pub w50: DistPrecomp<16>,
    pub med10: DistPrecomp<16>,
    pub raw16: DistPrecomp<16>,
    pub m9: DistPrecomp<9>,
    pub m27: DistPrecomp<27>,
    pub sp8: DistPrecomp<8>,
    pub sp16: DistPrecomp<16>,
    pub acf16: VecPrecomp<16>,
    pub ms8: VecPrecomp<8>,
}

pub struct CompiledCorpus {
    pub centroids: Vec<TargetProfile>,   // 12: 8 real + 4 control
    pub real_pieces: Vec<TargetProfile>, // 32 real pieces
    pub norm: CorpusNorm,
    pub ms_rbf_scale: f64,
}

fn to_arr<const N: usize>(v: &[f64], label: &str) -> Result<[f64; N], String> {
    if v.len() != N {
        return Err(format!("字段 {label} 长度 {} != {N}", v.len()));
    }
    let mut out = [0.0f64; N];
    out.copy_from_slice(v);
    Ok(out)
}

fn compute_norm<const N: usize>(rows: &[[f64; N]]) -> NormStat<N> {
    let mut mu = [0.0f64; N];
    let mut sd = [0.0f64; N];
    let nf = rows.len() as f64;
    for r in rows {
        for j in 0..N {
            mu[j] += r[j];
        }
    }
    for j in 0..N {
        mu[j] /= nf;
    }
    for r in rows {
        for j in 0..N {
            let d = r[j] - mu[j];
            sd[j] += d * d;
        }
    }
    for j in 0..N {
        sd[j] = (sd[j] / nf).sqrt().max(1e-9);
    }
    NormStat { mu, sd }
}

struct RawFeat {
    w3: [f64; 16],
    w5: [f64; 16],
    w10: [f64; 16],
    w20: [f64; 16],
    w50: [f64; 16],
    med10: [f64; 16],
    raw16: [f64; 16],
    m9: [f64; 9],
    m27: [f64; 27],
    sp8: [f64; 8],
    sp16: [f64; 16],
    acf16: [f64; 16],
    ms8: [f64; 8],
}

fn parse_raw_feat(f: &CorpusFeaturesJson) -> Result<RawFeat, String> {
    Ok(RawFeat {
        w3: to_arr::<16>(&f.smooth_hist_w3, "smooth_hist_w3")?,
        w5: to_arr::<16>(&f.smooth_hist_w5, "smooth_hist_w5")?,
        w10: to_arr::<16>(&f.smooth_hist_w10, "smooth_hist_w10")?,
        w20: to_arr::<16>(&f.smooth_hist_w20, "smooth_hist_w20")?,
        w50: to_arr::<16>(&f.smooth_hist_w50, "smooth_hist_w50")?,
        med10: to_arr::<16>(&f.median_smooth_hist_w10, "median_smooth_hist_w10")?,
        raw16: to_arr::<16>(&f.raw_ratio_hist_16, "raw_ratio_hist_16")?,
        m9: to_arr::<9>(&f.motif_trans_9, "motif_trans_9")?,
        m27: to_arr::<27>(&f.motif_trigram_27, "motif_trigram_27")?,
        sp8: to_arr::<8>(&f.spec_bands_8, "spec_bands_8")?,
        sp16: to_arr::<16>(&f.spec_bands_16, "spec_bands_16")?,
        acf16: to_arr::<16>(&f.acf_16, "acf_16")?,
        ms8: [
            f.micro_scalars.npvi,
            f.micro_scalars.smooth_pvi,
            f.micro_scalars.rhythm_entropy,
            f.micro_scalars.cv_dt,
            f.micro_scalars.spectral_slope,
            f.micro_scalars.spectral_slope_low,
            f.micro_scalars.spectral_slope_high,
            f.micro_scalars.spectral_flatness,
        ],
    })
}

fn compile_target(
    id: String,
    genre_idx: usize,
    is_control: bool,
    r: &RawFeat,
    norm: &CorpusNorm,
) -> TargetProfile {
    TargetProfile {
        id,
        genre_idx,
        is_control,
        w3: DistPrecomp::from_raw(r.w3, &norm.w3.mu, &norm.w3.sd),
        w5: DistPrecomp::from_raw(r.w5, &norm.w5.mu, &norm.w5.sd),
        w10: DistPrecomp::from_raw(r.w10, &norm.w10.mu, &norm.w10.sd),
        w20: DistPrecomp::from_raw(r.w20, &norm.w20.mu, &norm.w20.sd),
        w50: DistPrecomp::from_raw(r.w50, &norm.w50.mu, &norm.w50.sd),
        med10: DistPrecomp::from_raw(r.med10, &norm.med10.mu, &norm.med10.sd),
        raw16: DistPrecomp::from_raw(r.raw16, &norm.raw16.mu, &norm.raw16.sd),
        m9: DistPrecomp::from_raw(r.m9, &norm.m9.mu, &norm.m9.sd),
        m27: DistPrecomp::from_raw(r.m27, &norm.m27.mu, &norm.m27.sd),
        sp8: DistPrecomp::from_raw(r.sp8, &norm.sp8.mu, &norm.sp8.sd),
        sp16: DistPrecomp::from_raw(r.sp16, &norm.sp16.mu, &norm.sp16.sd),
        acf16: VecPrecomp::from_raw(r.acf16, &norm.acf16.mu, &norm.acf16.sd),
        ms8: VecPrecomp::from_raw(r.ms8, &norm.ms8.mu, &norm.ms8.sd),
    }
}

pub fn load_corpus_from_str(txt: &str) -> Result<CompiledCorpus, String> {
    let raw: CorpusJson =
        serde_json::from_str(txt).map_err(|e| format!("解析曲库 V2 JSON 失败: {e}"))?;

    let mut real_raw: Vec<(String, usize, RawFeat)> = Vec::new();
    let mut v_w3 = Vec::new();
    let mut v_w5 = Vec::new();
    let mut v_w10 = Vec::new();
    let mut v_w20 = Vec::new();
    let mut v_w50 = Vec::new();
    let mut v_med10 = Vec::new();
    let mut v_raw16 = Vec::new();
    let mut v_m9 = Vec::new();
    let mut v_m27 = Vec::new();
    let mut v_sp8 = Vec::new();
    let mut v_sp16 = Vec::new();
    let mut v_acf16 = Vec::new();
    let mut v_ms8 = Vec::new();

    for p in &raw.pieces {
        if p.is_control {
            continue;
        }
        let gidx = CENTROID_KEYS[0..N_REAL_GENRES]
            .iter()
            .position(|&k| k == p.genre)
            .ok_or_else(|| format!("真实曲目 {} 含有未知流派 {}", p.id, p.genre))?;
        let rf = parse_raw_feat(&p.features)?;
        v_w3.push(rf.w3);
        v_w5.push(rf.w5);
        v_w10.push(rf.w10);
        v_w20.push(rf.w20);
        v_w50.push(rf.w50);
        v_med10.push(rf.med10);
        v_raw16.push(rf.raw16);
        v_m9.push(rf.m9);
        v_m27.push(rf.m27);
        v_sp8.push(rf.sp8);
        v_sp16.push(rf.sp16);
        v_acf16.push(rf.acf16);
        v_ms8.push(rf.ms8);
        real_raw.push((p.id.clone(), gidx, rf));
    }

    if real_raw.len() != 32 {
        return Err(format!(
            "曲库 V2 真实曲目数期望 32，实际 {}",
            real_raw.len()
        ));
    }

    let norm = CorpusNorm {
        w3: compute_norm(&v_w3),
        w5: compute_norm(&v_w5),
        w10: compute_norm(&v_w10),
        w20: compute_norm(&v_w20),
        w50: compute_norm(&v_w50),
        med10: compute_norm(&v_med10),
        raw16: compute_norm(&v_raw16),
        m9: compute_norm(&v_m9),
        m27: compute_norm(&v_m27),
        sp8: compute_norm(&v_sp8),
        sp16: compute_norm(&v_sp16),
        acf16: compute_norm(&v_acf16),
        ms8: compute_norm(&v_ms8),
    };

    let real_pieces: Vec<TargetProfile> = real_raw
        .iter()
        .map(|(id, gidx, rf)| compile_target(id.clone(), *gidx, false, rf, &norm))
        .collect();

    let mut centroids = Vec::with_capacity(N_CENTROIDS);
    for (ci, &ckey) in CENTROID_KEYS.iter().enumerate() {
        let c = raw
            .genre_centroids
            .get(ckey)
            .ok_or_else(|| format!("曲库 V2 缺少质心 {ckey}"))?;
        let rf = parse_raw_feat(&c.features)?;
        centroids.push(compile_target(
            ckey.to_string(),
            ci,
            ci >= N_REAL_GENRES,
            &rf,
            &norm,
        ));
    }

    Ok(CompiledCorpus {
        centroids,
        real_pieces,
        norm,
        ms_rbf_scale: (8.0_f64).sqrt() * 1.5,
    })
}
