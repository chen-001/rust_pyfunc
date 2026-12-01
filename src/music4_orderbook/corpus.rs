#![allow(dead_code)]
//! Corpus V2 loader, precomputed reference targets (36 pieces + 12 centroids),
//! transposed AVX-512 target layouts (8-lane DTW, 48-wide motifs & Pearson/Spearman),
//! 256-point Real-FFT tables for exact 512-point power spectra, and OLS slope tables.

use serde::Deserialize;
use std::collections::HashMap;
use std::f64::consts::PI;

pub const N_GENRES: usize = 8;
pub const N_CONTROLS: usize = 4;
pub const N_CENTROIDS: usize = 12;
pub const N_REAL_PIECES: usize = 32;
pub const N_PIECES: usize = 36;
pub const N_ALL_TARGETS: usize = N_PIECES + N_CENTROIDS; // 48 = 6 * 8 exact!
pub const FFT_LEN: usize = 512;
pub const HALF_FFT: usize = 256;
pub const EPS_VAR: f64 = 1e-18;

pub const GENRE_SHORT: [&str; N_GENRES] = [
    "bar", "cls", "rom", "grv", "chn", "mrc", "chr", "jig",
];

pub const CONTROL_KEYS: [&str; N_CONTROLS] = [
    "control_metronome",
    "control_random_poisson",
    "control_burst_cluster",
    "control_periodic_3s_pulse",
];

pub const CONTROL_SHORT: [&str; N_CONTROLS] = ["met", "poi", "bst", "p3s"];

#[derive(Deserialize)]
struct CorpusV2Json {
    real_genre_order: Vec<String>,
    centroid_order: Vec<String>,
    pieces: Vec<PieceV2Json>,
    genre_centroids: HashMap<String, CentroidV2Json>,
}

#[derive(Deserialize)]
struct PieceV2Json {
    id: String,
    genre: String,
    is_control: bool,
    features: FeaturesV2Json,
}

#[derive(Deserialize)]
struct CentroidV2Json {
    features: FeaturesV2Json,
}

#[derive(Deserialize)]
struct FeaturesV2Json {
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
    micro_scalars: MicroScalarsV2Json,
    env_32_z: Vec<f64>,
    env_64_z: Vec<f64>,
    env_237_z: Vec<f64>,
    motif_16_z: Vec<f64>,
    motif_32_z: Vec<f64>,
    motif_64_z: Vec<f64>,
}

#[derive(Deserialize)]
struct MicroScalarsV2Json {
    npvi: f64,
    smooth_pvi: f64,
    rhythm_entropy: f64,
    cv_dt: f64,
    spectral_slope: f64,
    spectral_slope_low: f64,
    spectral_slope_high: f64,
    spectral_flatness: f64,
}

/// Precomputed probability distribution helper (values, entropy H2, L2 norm, inv_norm, CDF).
#[derive(Clone)]
pub struct PrepProb<const K: usize> {
    pub p: [f64; K],
    pub h2: f64,
    pub norm: f64,
    pub cdf: [f64; K],
}

impl<const K: usize> PrepProb<K> {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            p: [0.0; K],
            h2: 0.0,
            norm: 0.0,
            cdf: [0.0; K],
        }
    }

    pub fn from_raw(mut a: [f64; K]) -> Self {
        let mut s = 0.0;
        for i in 0..K {
            if a[i] < 0.0 || !a[i].is_finite() {
                a[i] = 0.0;
            }
            s += a[i];
        }
        if s > EPS_VAR {
            let inv = 1.0 / s;
            for i in 0..K {
                a[i] *= inv;
            }
        } else {
            let u = 1.0 / (K as f64);
            for i in 0..K {
                a[i] = u;
            }
        }
        let mut h2 = 0.0;
        let mut n2 = 0.0;
        let mut cdf = [0.0f64; K];
        let mut run = 0.0;
        for i in 0..K {
            let pi = a[i];
            if pi > EPS_VAR {
                h2 -= pi * pi.log2();
            }
            n2 += pi * pi;
            run += pi;
            cdf[i] = run;
        }
        Self {
            p: a,
            h2: h2.max(0.0),
            norm: n2.sqrt(),
            cdf,
        }
    }
}

/// Exact average-rank zero-mean unit-L2 vector for fixed-length arrays (cache-local value+index sort).
pub fn unit_rank_vec<const N: usize>(src: &[f64; N]) -> ([f64; N], bool) {
    let mut pairs = [(0.0f64, 0u16); N];
    for i in 0..N {
        pairs[i] = (src[i], i as u16);
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut ranks = [0.0f64; N];
    let mut i = 0usize;
    while i < N {
        let v = pairs[i].0;
        let mut j = i + 1;
        while j < N && pairs[j].0 == v {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for k in i..j {
            ranks[pairs[k].1 as usize] = avg_rank;
        }
        i = j;
    }

    let mean_r = 0.5 * ((N as f64) + 1.0);
    let mut norm2 = 0.0;
    for idx in 0..N {
        let d = ranks[idx] - mean_r;
        ranks[idx] = d;
        norm2 += d * d;
    }
    if norm2 <= EPS_VAR {
        return ([0.0; N], false);
    }
    let inv = 1.0 / norm2.sqrt();
    for idx in 0..N {
        ranks[idx] *= inv;
    }
    (ranks, true)
}

pub fn unit_center_vec<const N: usize>(src: &[f64; N]) -> ([f64; N], bool) {
    let mut sum = 0.0;
    for i in 0..N {
        sum += src[i];
    }
    let mean = sum / (N as f64);
    let mut out = [0.0f64; N];
    let mut norm2 = 0.0;
    for i in 0..N {
        let d = src[i] - mean;
        out[i] = d;
        norm2 += d * d;
    }
    if norm2 <= EPS_VAR {
        return ([0.0; N], false);
    }
    let inv = 1.0 / norm2.sqrt();
    for i in 0..N {
        out[i] *= inv;
    }
    (out, true)
}

pub struct PreparedTarget {
    pub id: String,
    pub genre_idx: Option<usize>,
    pub smooth_w3: PrepProb<16>,
    pub smooth_w5: PrepProb<16>,
    pub smooth_w10: PrepProb<16>,
    pub smooth_w20: PrepProb<16>,
    pub smooth_w50: PrepProb<16>,
    pub median_w10: PrepProb<16>,
    pub raw_ratio: PrepProb<16>,
    pub motif_trans_9: PrepProb<9>,
    pub motif_trigram_27: PrepProb<27>,
    pub spec_bands_8: PrepProb<8>,
    pub spec_bands_16: PrepProb<16>,
    pub acf_16: [f64; 16],
    pub acf_norm: f64,
    pub ms_z: [f64; 8],
    pub ms_z_norm: f64,
    pub env_32_z: [f64; 32],
    pub env_32_u: [f64; 32],
    pub env_32_u_ok: bool,
    pub env_32_ru: [f64; 32],
    pub env_32_ru_ok: bool,
    pub env_64_z: [f64; 64],
    pub env_64_u: [f64; 64],
    pub env_64_u_ok: bool,
    pub env_64_ru: [f64; 64],
    pub env_64_ru_ok: bool,
    pub env_237_u: [f64; 237],
    pub env_237_u_ok: bool,
    pub env_237_ru: [f64; 237],
    pub env_237_ru_ok: bool,
    pub motif_16_u: [f64; 16],
    pub motif_16_ok: bool,
    pub motif_32_u: [f64; 32],
    pub motif_32_ok: bool,
    pub motif_64_u: [f64; 64],
    pub motif_64_ok: bool,
}

pub struct SlopePre {
    pub start: usize,
    pub len: usize,
    pub lf_m: Vec<f64>,
    pub lf_den: f64,
}

impl SlopePre {
    fn new(k_start_1based: usize, k_end_1based_incl: usize) -> Self {
        let len = k_end_1based_incl - k_start_1based + 1;
        let mut lf = Vec::with_capacity(len);
        let mut s = 0.0;
        for idx in 0..len {
            let v = ((k_start_1based + idx) as f64).log10();
            lf.push(v);
            s += v;
        }
        let m = s / (len as f64);
        let mut lf_m = Vec::with_capacity(len);
        let mut den = 0.0;
        for idx in 0..len {
            let d = lf[idx] - m;
            lf_m.push(d);
            den += d * d;
        }
        Self {
            start: k_start_1based - 1,
            len,
            lf_m,
            lf_den: den,
        }
    }

    #[inline]
    pub fn neg_slope(&self, log_p: &[f64; 256]) -> f64 {
        let mut sum_lp = 0.0;
        for idx in 0..self.len {
            sum_lp += log_p[self.start + idx];
        }
        let mean_lp = sum_lp / (self.len as f64);
        let mut num = 0.0;
        for idx in 0..self.len {
            num += self.lf_m[idx] * (log_p[self.start + idx] - mean_lp);
        }
        -(num / self.lf_den)
    }
}

/// Exact 512-point Real-FFT via 256-point packed complex radix-2 FFT (>2x faster, ~1e-15 identical).
pub struct Fft512 {
    bitrev256: [usize; HALF_FFT],
    tw_re256: [[f64; HALF_FFT / 2]; 8],
    tw_im256: [[f64; HALF_FFT / 2]; 8],
    unpack_re: [f64; HALF_FFT / 2],
    unpack_im: [f64; HALF_FFT / 2],
    pub slope_all: SlopePre,
    pub slope_low: SlopePre,
    pub slope_high: SlopePre,
}

impl Fft512 {
    pub fn new() -> Self {
        let mut bitrev256 = [0usize; HALF_FFT];
        for i in 0..HALF_FFT {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..8 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev256[i] = r;
        }
        let mut tw_re256 = [[0.0f64; HALF_FFT / 2]; 8];
        let mut tw_im256 = [[0.0f64; HALF_FFT / 2]; 8];
        for stage in 0..8 {
            let half = 1usize << stage;
            let len = half << 1;
            let step = -2.0 * PI / (len as f64);
            for j in 0..half {
                let ang = step * (j as f64);
                tw_re256[stage][j] = ang.cos();
                tw_im256[stage][j] = ang.sin();
            }
        }
        let mut unpack_re = [0.0f64; HALF_FFT / 2];
        let mut unpack_im = [0.0f64; HALF_FFT / 2];
        let step512 = -2.0 * PI / (FFT_LEN as f64);
        for k in 0..(HALF_FFT / 2) {
            let ang = step512 * (k as f64);
            unpack_re[k] = ang.cos();
            unpack_im[k] = ang.sin();
        }
        Self {
            bitrev256,
            tw_re256,
            tw_im256,
            unpack_re,
            unpack_im,
            slope_all: SlopePre::new(1, 256),
            slope_low: SlopePre::new(1, 32),
            slope_high: SlopePre::new(33, 256),
        }
    }

    /// Exact positive-frequency power spectrum `S[k] = |FFT_512[k]|^2` for `k = 1..=256`.
    pub fn power_256(&self, sig: &[f64; FFT_LEN]) -> [f64; 256] {
        let mut re = [0.0f64; HALF_FFT];
        let mut im = [0.0f64; HALF_FFT];
        for i in 0..HALF_FFT {
            let r = self.bitrev256[i];
            re[r] = sig[2 * i];
            im[r] = sig[2 * i + 1];
        }
        for stage in 0..8 {
            let half = 1usize << stage;
            let len = half << 1;
            let w_re = &self.tw_re256[stage];
            let w_im = &self.tw_im256[stage];
            let mut base = 0usize;
            while base < HALF_FFT {
                for j in 0..half {
                    let u_idx = base + j;
                    let v_idx = u_idx + half;
                    let wr = w_re[j];
                    let wi = w_im[j];
                    let vr = re[v_idx];
                    let vi = im[v_idx];
                    let tr = wr * vr - wi * vi;
                    let ti = wr * vi + wi * vr;
                    let ur = re[u_idx];
                    let ui = im[u_idx];
                    re[u_idx] = ur + tr;
                    im[u_idx] = ui + ti;
                    re[v_idx] = ur - tr;
                    im[v_idx] = ui - ti;
                }
                base += len;
            }
        }

        let mut power = [0.0f64; 256];
        // Nyquist bin k = 256 -> power[255] = (Z[0].re - Z[0].im)^2
        let nyq = re[0] - im[0];
        power[255] = nyq * nyq;
        // Mid bin k = 128 -> power[127] = Z[128].re^2 + Z[128].im^2
        power[127] = re[128] * re[128] + im[128] * im[128];

        // Unpack symmetric pairs k in 1..128 and 256-k in 129..256
        for k in 1..128 {
            let rk = re[k];
            let ik = im[k];
            let rnk = re[HALF_FFT - k];
            let ink = im[HALF_FFT - k];

            let even_r = 0.5 * (rk + rnk);
            let even_i = 0.5 * (ik - ink);
            let odd_r = 0.5 * (ik + ink);
            let odd_i = 0.5 * (rnk - rk);

            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let tr = wr * odd_r - wi * odd_i;
            let ti = wr * odd_i + wi * odd_r;

            let xk_r = even_r + tr;
            let xk_i = even_i + ti;
            power[k - 1] = xk_r * xk_r + xk_i * xk_i;

            let xnk_r = even_r - tr;
            let xnk_i = ti - even_i;
            power[HALF_FFT - k - 1] = xnk_r * xnk_r + xnk_i * xnk_i;
        }
        power
    }
}

/// Transposed AVX-512-ready macro target matrices (all 48 = 36 pieces + 12 centroids).
pub struct MacroSimdBank {
    // 6 blocks x 8 lanes = 48 targets (0..36 pieces, 36..48 centroids)
    pub env64_all48_t8: [[[f64; 8]; 64]; 6],
    pub env32_all48_t8: [[[f64; 8]; 32]; 6],
    // 12 centroids split as 8 + 4 lanes (zero wasted lanes)
    pub env64_c8: [[f64; 8]; 64],
    pub env64_c4: [[f64; 4]; 64],
    pub env32_c8: [[f64; 8]; 32],
    pub env32_c4: [[f64; 4]; 32],
    // Transposed unit Pearson & Spearman envelopes for single-pass FMA dot products
    pub env237_u_all48_t: [[f64; N_ALL_TARGETS]; 237],
    pub env237_u_all48_ok: [bool; N_ALL_TARGETS],
    pub env237_ru_c12_t: [[f64; N_CENTROIDS]; 237],
    pub env237_ru_c12_ok: [bool; N_CENTROIDS],
    pub env64_u_all48_t: [[f64; N_ALL_TARGETS]; 64],
    pub env64_u_all48_ok: [bool; N_ALL_TARGETS],
    pub env64_ru_c12_t: [[f64; N_CENTROIDS]; 64],
    pub env64_ru_c12_ok: [bool; N_CENTROIDS],
    pub env32_u_c12_t: [[f64; N_CENTROIDS]; 32],
    pub env32_u_c12_ok: [bool; N_CENTROIDS],
    pub env32_ru_c12_t: [[f64; N_CENTROIDS]; 32],
    pub env32_ru_c12_ok: [bool; N_CENTROIDS],
    // Transposed sliding climax motifs
    pub motif32_all48_t: [[f64; N_ALL_TARGETS]; 32],
    pub motif32_all48_ok: [bool; N_ALL_TARGETS],
    pub motif16_all48_t: [[f64; N_ALL_TARGETS]; 16],
    pub motif16_all48_ok: [bool; N_ALL_TARGETS],
    pub motif16_c12_t: [[f64; N_CENTROIDS]; 16],
    pub motif16_c12_ok: [bool; N_CENTROIDS],
    pub motif64_c12_t: [[f64; N_CENTROIDS]; 64],
    pub motif64_c12_ok: [bool; N_CENTROIDS],
}

pub struct PreparedCorpus {
    pub pieces: Vec<PreparedTarget>,    // 36 pieces (32 real + 4 controls)
    pub centroids: Vec<PreparedTarget>, // 12 centroids (8 real + 4 controls)
    pub real_indices: [usize; N_REAL_PIECES],
    pub genre_piece_indices: [[usize; 4]; N_GENRES],
    pub ctrl_piece_idx: [usize; N_CONTROLS],
    pub ctrl_cent_idx: [usize; N_CONTROLS],
    pub ms_mean: [f64; 8],
    pub ms_std: [f64; 8],
    pub fft: Fft512,
    pub macro_simd: Box<MacroSimdBank>,
}

fn vec_to_arr<const N: usize>(v: &[f64], label: &str) -> [f64; N] {
    assert_eq!(v.len(), N, "corpus field {label} len mismatch");
    let mut out = [0.0f64; N];
    for i in 0..N {
        out[i] = v[i];
    }
    out
}

#[inline]
fn l2_norm_arr<const N: usize>(v: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        s += v[i] * v[i];
    }
    s.sqrt()
}

fn prepare_target(
    id: String,
    genre_idx: Option<usize>,
    f: &FeaturesV2Json,
    ms_mean: &[f64; 8],
    ms_std: &[f64; 8],
) -> PreparedTarget {
    let smooth_w3 = PrepProb::from_raw(vec_to_arr::<16>(&f.smooth_hist_w3, "smooth_w3"));
    let smooth_w5 = PrepProb::from_raw(vec_to_arr::<16>(&f.smooth_hist_w5, "smooth_w5"));
    let smooth_w10 = PrepProb::from_raw(vec_to_arr::<16>(&f.smooth_hist_w10, "smooth_w10"));
    let smooth_w20 = PrepProb::from_raw(vec_to_arr::<16>(&f.smooth_hist_w20, "smooth_w20"));
    let smooth_w50 = PrepProb::from_raw(vec_to_arr::<16>(&f.smooth_hist_w50, "smooth_w50"));
    let median_w10 = PrepProb::from_raw(vec_to_arr::<16>(&f.median_smooth_hist_w10, "median_w10"));
    let raw_ratio = PrepProb::from_raw(vec_to_arr::<16>(&f.raw_ratio_hist_16, "raw_ratio"));
    let motif_trans_9 = PrepProb::from_raw(vec_to_arr::<9>(&f.motif_trans_9, "motif_trans_9"));
    let motif_trigram_27 =
        PrepProb::from_raw(vec_to_arr::<27>(&f.motif_trigram_27, "motif_trigram_27"));
    let spec_bands_8 = PrepProb::from_raw(vec_to_arr::<8>(&f.spec_bands_8, "spec_bands_8"));
    let spec_bands_16 = PrepProb::from_raw(vec_to_arr::<16>(&f.spec_bands_16, "spec_bands_16"));
    let acf_16 = vec_to_arr::<16>(&f.acf_16, "acf_16");
    let acf_norm = l2_norm_arr(&acf_16);

    let ms_raw = [
        f.micro_scalars.npvi,
        f.micro_scalars.smooth_pvi,
        f.micro_scalars.rhythm_entropy,
        f.micro_scalars.cv_dt,
        f.micro_scalars.spectral_slope,
        f.micro_scalars.spectral_slope_low,
        f.micro_scalars.spectral_slope_high,
        f.micro_scalars.spectral_flatness,
    ];
    let mut ms_z = [0.0f64; 8];
    for j in 0..8 {
        ms_z[j] = (ms_raw[j] - ms_mean[j]) / ms_std[j];
    }
    let ms_z_norm = l2_norm_arr(&ms_z);

    let env_32_z = vec_to_arr::<32>(&f.env_32_z, "env_32_z");
    let (env_32_u, env_32_u_ok) = unit_center_vec(&env_32_z);
    let (env_32_ru, env_32_ru_ok) = unit_rank_vec(&env_32_z);

    let env_64_z = vec_to_arr::<64>(&f.env_64_z, "env_64_z");
    let (env_64_u, env_64_u_ok) = unit_center_vec(&env_64_z);
    let (env_64_ru, env_64_ru_ok) = unit_rank_vec(&env_64_z);

    let env_237_z = vec_to_arr::<237>(&f.env_237_z, "env_237_z");
    let (env_237_u, env_237_u_ok) = unit_center_vec(&env_237_z);
    let (env_237_ru, env_237_ru_ok) = unit_rank_vec(&env_237_z);

    let m16 = vec_to_arr::<16>(&f.motif_16_z, "motif_16_z");
    let (motif_16_u, motif_16_ok) = unit_center_vec(&m16);
    let m32 = vec_to_arr::<32>(&f.motif_32_z, "motif_32_z");
    let (motif_32_u, motif_32_ok) = unit_center_vec(&m32);
    let m64 = vec_to_arr::<64>(&f.motif_64_z, "motif_64_z");
    let (motif_64_u, motif_64_ok) = unit_center_vec(&m64);

    PreparedTarget {
        id,
        genre_idx,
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
        ms_z,
        ms_z_norm,
        env_32_z,
        env_32_u,
        env_32_u_ok,
        env_32_ru,
        env_32_ru_ok,
        env_64_z,
        env_64_u,
        env_64_u_ok,
        env_64_ru,
        env_64_ru_ok,
        env_237_u,
        env_237_u_ok,
        env_237_ru,
        env_237_ru_ok,
        motif_16_u,
        motif_16_ok,
        motif_32_u,
        motif_32_ok,
        motif_64_u,
        motif_64_ok,
    }
}

fn build_macro_simd_bank(pieces: &[PreparedTarget], centroids: &[PreparedTarget]) -> Box<MacroSimdBank> {
    // Allocate zeroed directly on heap (0 bytes stack frame — safe on 2 MiB Rayon worker stacks!).
    // SAFETY: MacroSimdBank contains solely nested arrays of `f64` and `bool`,
    // for which all-zero bits are valid (`0.0` and `false`).
    let mut bank: Box<MacroSimdBank> = unsafe {
        let layout = std::alloc::Layout::new::<MacroSimdBank>();
        let ptr = std::alloc::alloc_zeroed(layout) as *mut MacroSimdBank;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    };

    for t_idx in 0..N_ALL_TARGETS {
        let t = if t_idx < N_PIECES {
            &pieces[t_idx]
        } else {
            &centroids[t_idx - N_PIECES]
        };
        let blk = t_idx / 8;
        let lane = t_idx % 8;
        for i in 0..64 {
            bank.env64_all48_t8[blk][i][lane] = t.env_64_z[i];
            bank.env64_u_all48_t[i][t_idx] = t.env_64_u[i];
        }
        bank.env64_u_all48_ok[t_idx] = t.env_64_u_ok;
        for i in 0..32 {
            bank.env32_all48_t8[blk][i][lane] = t.env_32_z[i];
            bank.motif32_all48_t[i][t_idx] = t.motif_32_u[i];
        }
        bank.motif32_all48_ok[t_idx] = t.motif_32_ok;
        for i in 0..16 {
            bank.motif16_all48_t[i][t_idx] = t.motif_16_u[i];
        }
        bank.motif16_all48_ok[t_idx] = t.motif_16_ok;
        for i in 0..237 {
            bank.env237_u_all48_t[i][t_idx] = t.env_237_u[i];
        }
        bank.env237_u_all48_ok[t_idx] = t.env_237_u_ok;
    }

    for c in 0..N_CENTROIDS {
        let t = &centroids[c];
        if c < 8 {
            for i in 0..64 {
                bank.env64_c8[i][c] = t.env_64_z[i];
            }
            for i in 0..32 {
                bank.env32_c8[i][c] = t.env_32_z[i];
            }
        } else {
            let l = c - 8;
            for i in 0..64 {
                bank.env64_c4[i][l] = t.env_64_z[i];
            }
            for i in 0..32 {
                bank.env32_c4[i][l] = t.env_32_z[i];
            }
        }
        for i in 0..237 {
            bank.env237_ru_c12_t[i][c] = t.env_237_ru[i];
        }
        bank.env237_ru_c12_ok[c] = t.env_237_ru_ok;
        for i in 0..64 {
            bank.env64_ru_c12_t[i][c] = t.env_64_ru[i];
            bank.motif64_c12_t[i][c] = t.motif_64_u[i];
        }
        bank.env64_ru_c12_ok[c] = t.env_64_ru_ok;
        bank.motif64_c12_ok[c] = t.motif_64_ok;
        for i in 0..32 {
            bank.env32_u_c12_t[i][c] = t.env_32_u[i];
            bank.env32_ru_c12_t[i][c] = t.env_32_ru[i];
        }
        bank.env32_u_c12_ok[c] = t.env_32_u_ok;
        bank.env32_ru_c12_ok[c] = t.env_32_ru_ok;
        for i in 0..16 {
            bank.motif16_c12_t[i][c] = t.motif_16_u[i];
        }
        bank.motif16_c12_ok[c] = t.motif_16_ok;
    }

    bank
}

pub fn load_corpus_v2_from_str(text: &str) -> Result<PreparedCorpus, String> {
    let raw: CorpusV2Json =
        serde_json::from_str(text).map_err(|e| format!("解析曲库 V2 JSON 失败: {e}"))?;

    if raw.real_genre_order.len() != N_GENRES {
        return Err(format!(
            "曲库 real_genre_order 长度 {} != {}",
            raw.real_genre_order.len(),
            N_GENRES
        ));
    }
    if raw.pieces.len() != N_PIECES {
        return Err(format!(
            "曲库 pieces 数量 {} != {}",
            raw.pieces.len(),
            N_PIECES
        ));
    }
    if raw.centroid_order.len() != N_CENTROIDS {
        return Err(format!(
            "曲库 centroid_order 长度 {} != {}",
            raw.centroid_order.len(),
            N_CENTROIDS
        ));
    }

    let genre_map: HashMap<&str, usize> = raw
        .real_genre_order
        .iter()
        .enumerate()
        .map(|(i, g)| (g.as_str(), i))
        .collect();

    let mut ms_sum = [0.0f64; 8];
    let mut n_real = 0usize;
    for p in &raw.pieces {
        if !p.is_control {
            let m = &p.features.micro_scalars;
            let v = [
                m.npvi,
                m.smooth_pvi,
                m.rhythm_entropy,
                m.cv_dt,
                m.spectral_slope,
                m.spectral_slope_low,
                m.spectral_slope_high,
                m.spectral_flatness,
            ];
            for j in 0..8 {
                ms_sum[j] += v[j];
            }
            n_real += 1;
        }
    }
    if n_real != N_REAL_PIECES {
        return Err(format!("真实曲目数 {n_real} != {N_REAL_PIECES}"));
    }
    let mut ms_mean = [0.0f64; 8];
    for j in 0..8 {
        ms_mean[j] = ms_sum[j] / (n_real as f64);
    }
    let mut ms_var = [0.0f64; 8];
    for p in &raw.pieces {
        if !p.is_control {
            let m = &p.features.micro_scalars;
            let v = [
                m.npvi,
                m.smooth_pvi,
                m.rhythm_entropy,
                m.cv_dt,
                m.spectral_slope,
                m.spectral_slope_low,
                m.spectral_slope_high,
                m.spectral_flatness,
            ];
            for j in 0..8 {
                let d = v[j] - ms_mean[j];
                ms_var[j] += d * d;
            }
        }
    }
    let mut ms_std = [0.0f64; 8];
    for j in 0..8 {
        ms_std[j] = (ms_var[j] / (n_real as f64)).sqrt().max(1e-9);
    }

    let mut pieces = Vec::with_capacity(N_PIECES);
    let mut real_indices = [0usize; N_REAL_PIECES];
    let mut real_pos = 0usize;
    let mut genre_counts = [0usize; N_GENRES];
    let mut genre_piece_indices = [[0usize; 4]; N_GENRES];
    let mut ctrl_piece_idx = [usize::MAX; N_CONTROLS];

    for (idx, p) in raw.pieces.iter().enumerate() {
        let g_idx = if p.is_control {
            for ci in 0..N_CONTROLS {
                if p.id == CONTROL_KEYS[ci] {
                    ctrl_piece_idx[ci] = idx;
                }
            }
            None
        } else {
            let gi = *genre_map
                .get(p.genre.as_str())
                .ok_or_else(|| format!("未知流派 {}", p.genre))?;
            real_indices[real_pos] = idx;
            real_pos += 1;
            let slot = genre_counts[gi];
            if slot >= 4 {
                return Err(format!("流派 {} 超过 4 首曲目", p.genre));
            }
            genre_piece_indices[gi][slot] = idx;
            genre_counts[gi] += 1;
            Some(gi)
        };
        pieces.push(prepare_target(p.id.clone(), g_idx, &p.features, &ms_mean, &ms_std));
    }

    for ci in 0..N_CONTROLS {
        if ctrl_piece_idx[ci] == usize::MAX {
            return Err(format!("曲库 pieces 缺少对照组 {}", CONTROL_KEYS[ci]));
        }
    }
    for g in 0..N_GENRES {
        if genre_counts[g] != 4 {
            return Err(format!("流派索引 {g} 曲目数 {} != 4", genre_counts[g]));
        }
    }

    let mut centroids = Vec::with_capacity(N_CENTROIDS);
    let mut ctrl_cent_idx = [usize::MAX; N_CONTROLS];
    for (ci, ck) in raw.centroid_order.iter().enumerate() {
        let cobj = raw
            .genre_centroids
            .get(ck)
            .ok_or_else(|| format!("曲库缺少质心 {ck}"))?;
        let g_idx = genre_map.get(ck.as_str()).copied();
        for k in 0..N_CONTROLS {
            if ck == CONTROL_KEYS[k] {
                ctrl_cent_idx[k] = ci;
            }
        }
        centroids.push(prepare_target(ck.clone(), g_idx, &cobj.features, &ms_mean, &ms_std));
    }
    for k in 0..N_CONTROLS {
        if ctrl_cent_idx[k] == usize::MAX {
            return Err(format!("曲库 centroids 缺少对照组 {}", CONTROL_KEYS[k]));
        }
    }

    let macro_simd = build_macro_simd_bank(&pieces, &centroids);

    Ok(PreparedCorpus {
        pieces,
        centroids,
        real_indices,
        genre_piece_indices,
        ctrl_piece_idx,
        ctrl_cent_idx,
        ms_mean,
        ms_std,
        fft: Fft512::new(),
        macro_simd,
    })
}
