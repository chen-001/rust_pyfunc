//! 曲库 V2（内嵌 `crate::music_common::CORPUS_V2_JSON`）解析与 16 路 SoA 预处理：
//! 12 质心（8 真实流派 + 4 反面对照）+ 32 首真实名曲；
//! 零磁盘 IO，进程内仅由 `OnceLock` 初始化一次。

use super::kernels::{avg_rank_zscore_f64_to_f32, zscore_f64_to_f32};
use serde::Deserialize;
use std::collections::BTreeMap;

pub const N_REAL_GENRES: usize = 8;
pub const N_CONTROLS: usize = 4;
pub const N_CENTROIDS: usize = 12;
pub const N_REAL_PIECES: usize = 32;

pub const GENRE_SHORT: [&str; N_REAL_GENRES] = [
    "bar", "cla", "rom", "gro", "chi", "mar", "cho", "jig",
];

pub const CTRL_SHORT: [&str; N_CONTROLS] = [
    "metro", "poiss", "burst", "p3s",
];

#[derive(Deserialize)]
struct CorpusJsonV2 {
    real_genre_order: Vec<String>,
    centroid_order: Vec<String>,
    pieces: Vec<PieceJsonV2>,
    genre_centroids: BTreeMap<String, CentroidJsonV2>,
}

#[derive(Deserialize)]
struct PieceJsonV2 {
    id: String,
    genre: String,
    is_control: bool,
    features: MacroFeaturesJsonV2,
}

#[derive(Deserialize)]
struct CentroidJsonV2 {
    is_control: bool,
    features: MacroFeaturesJsonV2,
}

#[derive(Deserialize)]
struct MacroFeaturesJsonV2 {
    env_32_z: Vec<f64>,
    env_32_l1: Vec<f64>,
    env_64_z: Vec<f64>,
    env_64_l1: Vec<f64>,
    env_237_z: Vec<f64>,
    env_237_l1: Vec<f64>,
    motif_16_z: Vec<f64>,
    motif_32_z: Vec<f64>,
    motif_64_z: Vec<f64>,
}

#[derive(Clone)]
struct TargetEnv {
    env_32_z: [f32; 32],
    env_32_rk: [f32; 32],
    env_32_l1: [f32; 32],
    env_64_z: [f32; 64],
    env_64_rk: [f32; 64],
    env_64_l1: [f32; 64],
    env_237_z: [f32; 237],
    env_237_rk: [f32; 237],
    env_237_l1: [f32; 237],
    motif_16_z: [f32; 16],
    motif_32_z: [f32; 32],
    motif_64_z: [f32; 64],
}

/// 64 字节对齐的 16 路 SoA 曲库向量表（满载 AVX-512 512-bit 寄存器）
#[repr(align(64))]
pub struct Soa16<const N: usize> {
    pub data: [[f32; 16]; N],
}

impl<const N: usize> Soa16<N> {
    fn from_targets(
        targets: &[TargetEnv],
        start: usize,
        count: usize,
        get: impl Fn(&TargetEnv) -> &[f32; N],
    ) -> Self {
        let mut data = [[0.0f32; 16]; N];
        for lane in 0..count.min(16) {
            let src = get(&targets[start + lane]);
            for i in 0..N {
                data[i][lane] = src[i];
            }
        }
        Self { data }
    }
}

pub struct PreparedCorpusV2 {
    pub cent_32_z: Soa16<32>,
    pub cent_32_rk: Soa16<32>,
    pub cent_32_l1: Soa16<32>,
    pub cent_64_z: Soa16<64>,
    pub cent_64_rk: Soa16<64>,
    pub cent_64_l1: Soa16<64>,
    pub cent_237_z: Soa16<237>,
    pub cent_237_rk: Soa16<237>,
    pub cent_237_l1: Soa16<237>,
    pub cent_m16: Soa16<16>,
    pub cent_m32: Soa16<32>,
    pub cent_m64: Soa16<64>,

    pub p32_32_z: [Soa16<32>; 2],
    pub p32_32_rk: [Soa16<32>; 2],
    pub p32_64_z: [Soa16<64>; 2],
    pub p32_64_rk: [Soa16<64>; 2],
    pub p32_237_z: [Soa16<237>; 2],
    pub p32_237_rk: [Soa16<237>; 2],
    pub p32_m16: [Soa16<16>; 2],
    pub p32_m32: [Soa16<32>; 2],
    pub p32_m64: [Soa16<64>; 2],
}

fn to_prob_array<const N: usize>(src: &[f64], label: &str) -> Result<[f32; N], String> {
    if src.len() != N {
        return Err(format!("{label}: 期望长度 {N}, 实际 {}", src.len()));
    }
    let mut out = [0.0f32; N];
    let mut sum = 0.0f64;
    for i in 0..N {
        let v = src[i];
        if !v.is_finite() || v < -1e-12 {
            return Err(format!("{label}: 含非法值 {v}"));
        }
        let vc = v.max(0.0);
        sum += vc;
        out[i] = vc as f32;
    }
    if sum <= 1e-12 {
        return Err(format!("{label}: L1 总和为 0"));
    }
    let inv = (1.0 / sum) as f32;
    for i in 0..N {
        out[i] *= inv;
    }
    Ok(out)
}

fn prepare_target(feat: &MacroFeaturesJsonV2, label: &str) -> Result<TargetEnv, String> {
    let env_32_z = zscore_f64_to_f32::<32>(&feat.env_32_z)
        .ok_or_else(|| format!("{label}.env_32_z 标准化失败"))?;
    let env_32_rk = avg_rank_zscore_f64_to_f32::<32>(&feat.env_32_z)
        .ok_or_else(|| format!("{label}.env_32_rk 排名标准化失败"))?;
    let env_32_l1 = to_prob_array::<32>(&feat.env_32_l1, &format!("{label}.env_32_l1"))?;

    let env_64_z = zscore_f64_to_f32::<64>(&feat.env_64_z)
        .ok_or_else(|| format!("{label}.env_64_z 标准化失败"))?;
    let env_64_rk = avg_rank_zscore_f64_to_f32::<64>(&feat.env_64_z)
        .ok_or_else(|| format!("{label}.env_64_rk 排名标准化失败"))?;
    let env_64_l1 = to_prob_array::<64>(&feat.env_64_l1, &format!("{label}.env_64_l1"))?;

    let env_237_z = zscore_f64_to_f32::<237>(&feat.env_237_z)
        .ok_or_else(|| format!("{label}.env_237_z 标准化失败"))?;
    let env_237_rk = avg_rank_zscore_f64_to_f32::<237>(&feat.env_237_z)
        .ok_or_else(|| format!("{label}.env_237_rk 排名标准化失败"))?;
    let env_237_l1 = to_prob_array::<237>(&feat.env_237_l1, &format!("{label}.env_237_l1"))?;

    let motif_16_z = zscore_f64_to_f32::<16>(&feat.motif_16_z)
        .ok_or_else(|| format!("{label}.motif_16_z 标准化失败"))?;
    let motif_32_z = zscore_f64_to_f32::<32>(&feat.motif_32_z)
        .ok_or_else(|| format!("{label}.motif_32_z 标准化失败"))?;
    let motif_64_z = zscore_f64_to_f32::<64>(&feat.motif_64_z)
        .ok_or_else(|| format!("{label}.motif_64_z 标准化失败"))?;

    Ok(TargetEnv {
        env_32_z,
        env_32_rk,
        env_32_l1,
        env_64_z,
        env_64_rk,
        env_64_l1,
        env_237_z,
        env_237_rk,
        env_237_l1,
        motif_16_z,
        motif_32_z,
        motif_64_z,
    })
}

pub fn load_corpus_v2_from_str(text: &str) -> Result<PreparedCorpusV2, String> {
    let raw: CorpusJsonV2 = serde_json::from_str(text)
        .map_err(|e| format!("解析曲库 V2 JSON 失败: {e}"))?;

    let expected_real = [
        "baroque_polyphony",
        "classical_dramatic",
        "romantic_waltz_nocturne",
        "groove_syncopation",
        "chinese_traditional",
        "march_military",
        "chorale_adagio",
        "jig_dance_compound",
    ];
    let expected_ctrl = [
        "control_metronome",
        "control_random_poisson",
        "control_burst_cluster",
        "control_periodic_3s_pulse",
    ];

    if raw.real_genre_order.len() != N_REAL_GENRES {
        return Err(format!(
            "real_genre_order 长度异常: 期望 {}, 实际 {}",
            N_REAL_GENRES,
            raw.real_genre_order.len()
        ));
    }
    for i in 0..N_REAL_GENRES {
        if raw.real_genre_order[i] != expected_real[i] {
            return Err(format!(
                "real_genre_order[{i}] 顺序异常: 期望 {}, 实际 {}",
                expected_real[i], raw.real_genre_order[i]
            ));
        }
    }

    let mut cent_vec = Vec::with_capacity(N_CENTROIDS);
    for &key in expected_real.iter().chain(expected_ctrl.iter()) {
        let c = raw
            .genre_centroids
            .get(key)
            .ok_or_else(|| format!("缺少质心 {key}"))?;
        let is_expected_ctrl = key.starts_with("control_");
        if c.is_control != is_expected_ctrl {
            return Err(format!("质心 {key} is_control 标志异常"));
        }
        cent_vec.push(prepare_target(&c.features, &format!("centroid.{key}"))?);
    }
    if raw.centroid_order.len() != N_CENTROIDS {
        return Err(format!(
            "centroid_order 长度异常: 期望 {}, 实际 {}",
            N_CENTROIDS,
            raw.centroid_order.len()
        ));
    }

    let mut real_vec = Vec::with_capacity(N_REAL_PIECES);
    for p in &raw.pieces {
        if p.is_control {
            continue;
        }
        if !expected_real.iter().any(|&g| g == p.genre) {
            return Err(format!("未知真实曲目流派 {} (id={})", p.genre, p.id));
        }
        real_vec.push(prepare_target(&p.features, &format!("piece.{}", p.id))?);
    }
    if real_vec.len() != N_REAL_PIECES {
        return Err(format!(
            "真实曲目数异常: 期望 {}, 实际 {}",
            N_REAL_PIECES,
            real_vec.len()
        ));
    }

    Ok(PreparedCorpusV2 {
        cent_32_z: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_32_z),
        cent_32_rk: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_32_rk),
        cent_32_l1: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_32_l1),
        cent_64_z: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_64_z),
        cent_64_rk: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_64_rk),
        cent_64_l1: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_64_l1),
        cent_237_z: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_237_z),
        cent_237_rk: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_237_rk),
        cent_237_l1: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.env_237_l1),
        cent_m16: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.motif_16_z),
        cent_m32: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.motif_32_z),
        cent_m64: Soa16::from_targets(&cent_vec, 0, N_CENTROIDS, |t| &t.motif_64_z),
        p32_32_z: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.env_32_z),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.env_32_z),
        ],
        p32_32_rk: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.env_32_rk),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.env_32_rk),
        ],
        p32_64_z: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.env_64_z),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.env_64_z),
        ],
        p32_64_rk: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.env_64_rk),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.env_64_rk),
        ],
        p32_237_z: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.env_237_z),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.env_237_z),
        ],
        p32_237_rk: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.env_237_rk),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.env_237_rk),
        ],
        p32_m16: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.motif_16_z),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.motif_16_z),
        ],
        p32_m32: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.motif_32_z),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.motif_32_z),
        ],
        p32_m64: [
            Soa16::from_targets(&real_vec, 0, 16, |t| &t.motif_64_z),
            Soa16::from_targets(&real_vec, 16, 16, |t| &t.motif_64_z),
        ],
    })
}
