use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{Error, ErrorKind};
use std::sync::OnceLock;

pub const N_CENTROIDS: usize = 12;
pub const N_REAL_GENRES: usize = 8;

#[derive(Deserialize)]
struct CorpusJsonV2 {
    centroid_order: Vec<String>,
    real_genre_order: Vec<String>,
    genre_centroids: BTreeMap<String, CentroidJsonV2>,
}

#[derive(Deserialize)]
struct CentroidJsonV2 {
    features: CentroidFeaturesV2,
}

#[derive(Deserialize)]
struct CentroidFeaturesV2 {
    smooth_hist_w10: Vec<f64>,
    median_smooth_hist_w10: Vec<f64>,
    motif_trigram_27: Vec<f64>,
    motif_trans_9: Vec<f64>,
    cross_gap_hist_12: Vec<f64>,
    joint_trans_4: Vec<f64>,
    voice_xcorr_17_b64: Vec<f64>,
}

pub struct CentroidTemplates {
    pub smooth_w10: [[f64; 16]; N_CENTROIDS],
    pub median_w10: [[f64; 16]; N_CENTROIDS],
    pub motif_27: [[f64; 27]; N_CENTROIDS],
    pub motif_9: [[f64; 9]; N_CENTROIDS],
    pub cross_gap_12: [[f64; 12]; N_CENTROIDS],
    pub joint_trans_4: [[f64; 4]; N_CENTROIDS],
    pub xcorr_17_b64: [[f64; 17]; N_CENTROIDS],
    pub xcorr_17_b64_norm: [f64; N_CENTROIDS],
    pub idx_baroque: usize,
    pub idx_romantic: usize,
    pub idx_groove: usize,
    pub idx_march: usize,
    pub idx_chorale: usize,
}

fn copy_fixed<const N: usize>(src: &[f64], label: &str) -> Result<[f64; N], String> {
    if src.len() != N {
        return Err(format!("{label}: expected len {N}, got {}", src.len()));
    }
    let mut out = [0.0f64; N];
    for i in 0..N {
        if !src[i].is_finite() {
            return Err(format!("{label}[{i}] is non-finite"));
        }
        out[i] = src[i];
    }
    Ok(out)
}

fn parse_corpus_v2_str(text: &str) -> Result<CentroidTemplates, String> {
    let raw: CorpusJsonV2 = serde_json::from_str(text)
        .map_err(|e| format!("failed to parse embedded CORPUS_V2_JSON: {e}"))?;

    if raw.centroid_order.len() != N_CENTROIDS {
        return Err(format!(
            "expected {} centroids, got {}",
            N_CENTROIDS,
            raw.centroid_order.len()
        ));
    }
    if raw.real_genre_order.len() != N_REAL_GENRES {
        return Err(format!(
            "expected {} real genres, got {}",
            N_REAL_GENRES,
            raw.real_genre_order.len()
        ));
    }
    for i in 0..N_REAL_GENRES {
        if raw.centroid_order[i] != raw.real_genre_order[i] {
            return Err(format!(
                "centroid_order[{i}] ({}) != real_genre_order[{i}] ({})",
                raw.centroid_order[i], raw.real_genre_order[i]
            ));
        }
    }

    let find_idx = |name: &str| -> Result<usize, String> {
        raw.centroid_order
            .iter()
            .position(|x| x == name)
            .ok_or_else(|| format!("missing centroid {name} in corpus"))
    };

    let idx_baroque = find_idx("baroque_polyphony")?;
    let idx_romantic = find_idx("romantic_waltz_nocturne")?;
    let idx_groove = find_idx("groove_syncopation")?;
    let idx_march = find_idx("march_military")?;
    let idx_chorale = find_idx("chorale_adagio")?;

    let mut smooth_w10 = [[0.0f64; 16]; N_CENTROIDS];
    let mut median_w10 = [[0.0f64; 16]; N_CENTROIDS];
    let mut motif_27 = [[0.0f64; 27]; N_CENTROIDS];
    let mut motif_9 = [[0.0f64; 9]; N_CENTROIDS];
    let mut cross_gap_12 = [[0.0f64; 12]; N_CENTROIDS];
    let mut joint_trans_4 = [[0.0f64; 4]; N_CENTROIDS];
    let mut xcorr_17_b64 = [[0.0f64; 17]; N_CENTROIDS];
    let mut xcorr_17_b64_norm = [0.0f64; N_CENTROIDS];

    for (ci, key) in raw.centroid_order.iter().enumerate() {
        let c = raw
            .genre_centroids
            .get(key)
            .ok_or_else(|| format!("genre_centroids missing {key}"))?;
        let f = &c.features;
        smooth_w10[ci] = copy_fixed::<16>(&f.smooth_hist_w10, &format!("{key}.smooth_hist_w10"))?;
        median_w10[ci] = copy_fixed::<16>(
            &f.median_smooth_hist_w10,
            &format!("{key}.median_smooth_hist_w10"),
        )?;
        motif_27[ci] = copy_fixed::<27>(&f.motif_trigram_27, &format!("{key}.motif_trigram_27"))?;
        motif_9[ci] = copy_fixed::<9>(&f.motif_trans_9, &format!("{key}.motif_trans_9"))?;
        cross_gap_12[ci] =
            copy_fixed::<12>(&f.cross_gap_hist_12, &format!("{key}.cross_gap_hist_12"))?;
        joint_trans_4[ci] = copy_fixed::<4>(&f.joint_trans_4, &format!("{key}.joint_trans_4"))?;
        xcorr_17_b64[ci] =
            copy_fixed::<17>(&f.voice_xcorr_17_b64, &format!("{key}.voice_xcorr_17_b64"))?;
        let mut s2 = 0.0f64;
        for v in &xcorr_17_b64[ci] {
            s2 += v * v;
        }
        xcorr_17_b64_norm[ci] = s2.sqrt();
    }

    Ok(CentroidTemplates {
        smooth_w10,
        median_w10,
        motif_27,
        motif_9,
        cross_gap_12,
        joint_trans_4,
        xcorr_17_b64,
        xcorr_17_b64_norm,
        idx_baroque,
        idx_romantic,
        idx_groove,
        idx_march,
        idx_chorale,
    })
}

/// 进程内仅解析一次内嵌 V2 曲库 JSON（零磁盘 I/O，线程安全）。
pub fn get_corpus_v2() -> std::io::Result<&'static CentroidTemplates> {
    static CACHE: OnceLock<Result<CentroidTemplates, String>> = OnceLock::new();
    match CACHE.get_or_init(|| parse_corpus_v2_str(crate::music_common::CORPUS_V2_JSON)) {
        Ok(tpl) => Ok(tpl),
        Err(msg) => Err(Error::new(ErrorKind::InvalidData, msg.clone())),
    }
}

/// JSD similarity in [0, 1]: 1 - sqrt(JSD_nat(p, q) / ln(2))
#[inline]
pub fn jsd_sim<const N: usize>(p: &[f64; N], q: &[f64; N]) -> f64 {
    let mut jsd = 0.0f64;
    for i in 0..N {
        let pi = p[i];
        let qi = q[i];
        let m = 0.5 * (pi + qi);
        if m > 0.0 {
            if pi > 0.0 {
                jsd += 0.5 * pi * (pi / m).ln();
            }
            if qi > 0.0 {
                jsd += 0.5 * qi * (qi / m).ln();
            }
        }
    }
    let ratio = (jsd / std::f64::consts::LN_2).clamp(0.0, 1.0);
    1.0 - ratio.sqrt()
}

/// Cosine similarity in [-1, 1], mapped to 0.0 if either norm is 0.
#[inline]
pub fn cosine_sim_17(a: &[f64; 17], b: &[f64; 17], b_norm: f64) -> f64 {
    if b_norm <= 1e-12 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut a2 = 0.0f64;
    for i in 0..17 {
        dot += a[i] * b[i];
        a2 += a[i] * a[i];
    }
    let a_norm = a2.sqrt();
    if a_norm <= 1e-12 {
        return 0.0;
    }
    (dot / (a_norm * b_norm)).clamp(-1.0, 1.0)
}
