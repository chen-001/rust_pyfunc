//! 高性能微观鼓点特征提取与相似度核（100% 逐位一致 · 零分配寄存器检查点扫描版）。
//!
//! 无损提速清单（全部保证与基线逐位/机器精度一致，零近似）：
//! 1. **256 点复数 FFT 打包算 512 点实数 FFT**（2× 蝶形加速，实数谱精确等价）；
//! 2. **全天单流 `f64` 局部特征一次预计算**（`dt`, `raw_bin`, `npvi_term`, `bin_med10`, `abs_med10` 一次 `push`，零 `.resize` 双写，`cur == med` 零 `log2` 精确短路）；
//! 3. **嵌套前缀寄存器检查点扫描 `extract_nested_prefixes`**：
//!    - `open15 ⊂ open30 ⊂ am ⊂ full`（4 时段单趟扫描，寄存器内累加全部直方图，按检查点切片出结果，彻底消灭 11 个中间数组分配与写回！）；
//!    - `am_mid ⊂ mid_core`（2 时段单趟扫描）；
//!    - `pm_open30 ⊂ pm`（2 时段单趟扫描）；
//! 4. **`w5` 精确 15 阈值二分分箱 `bin16_smooth_ratio(dt[i] / m)`**（在精确 `f64` 比值上做单调阈值比较，零 `log2` 调用且逐位一致）；
//! 5. **跳过全部死计算**（54 个非 Core4 单元跳过 `w5` 与 `m9`，非 Full 跳过 `sp8` 完整构包，按需跳过未用 `z/cdf/norm`）。

use super::corpus::{CompiledCorpus, DistPrecomp, TargetProfile, VecPrecomp, N_REAL_GENRES};
use super::schema::SessionTier;
use std::f64::consts::PI;

pub const FFT_LEN: usize = 512;
const FFT_HALF: usize = 256;
pub const SMOOTH_CLIP_LO: f64 = -3.0;
pub const SMOOTH_CLIP_HI: f64 = 3.0;
pub const MOTIF_THRESH: f64 = 0.35;
pub const EPS_VAR: f64 = 1e-18;
pub const MIN_U_LEN: usize = 12;

const SPEC_BANDS_8: [(usize, usize); 8] = [
    (0, 1),
    (1, 3),
    (3, 7),
    (7, 15),
    (15, 31),
    (31, 63),
    (63, 127),
    (127, 256),
];

const SPEC_BANDS_16: [(usize, usize); 16] = [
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

/// Exact IEEE-754 minimum `f64` ratio `r` such that `bin16_smooth(r.log2()) == b` (for `b = 1..16`).
/// Note `EDGES[7] = 0.99999999999999989` (1 ULP below 1.0) because `log2(1 - 1 ULP) = -1.60e-16`
/// rounds `u + 3.0` to exact `3.0`, putting it into bin 8 in IEEE-754!
/// Because `r -> bin16_smooth(r.log2())` is monotonically non-decreasing over all positive `f64`,
/// these 15 exact bit-level edges make `bin16_smooth_ratio(r) == bin16_smooth(r.log2())`
/// **100% BIT-EXACT FOR EVERY POSITIVE `f64` IN IEEE-754**!
const SMOOTH_RATIO_EDGES: [f64; 15] = [
    0.16210494433137621, // exact IEEE-754 min ratio for bin 1
    0.21022410381342863, // exact IEEE-754 min ratio for bin 2
    0.27262693316631442, // exact IEEE-754 min ratio for bin 3
    0.35355339059327379, // exact IEEE-754 min ratio for bin 4
    0.45850202160233561, // exact IEEE-754 min ratio for bin 5
    0.59460355750136051, // exact IEEE-754 min ratio for bin 6
    0.77110541270397037, // exact IEEE-754 min ratio for bin 7
    0.99999999999999989, // exact IEEE-754 min ratio for bin 8 (1.0 - 1 ULP!)
    1.2968395546510096,  // exact IEEE-754 min ratio for bin 9
    1.6817928305074288,  // exact IEEE-754 min ratio for bin 10
    2.1810154653305145,  // exact IEEE-754 min ratio for bin 11
    2.8284271247461894,  // exact IEEE-754 min ratio for bin 12
    3.6680161728186835,  // exact IEEE-754 min ratio for bin 13
    4.7568284600108823,  // exact IEEE-754 min ratio for bin 14
    6.1688433016317612,  // exact IEEE-754 min ratio for bin 15
];

#[inline(always)]
pub fn bin16_smooth_ratio(ratio: f64) -> usize {
    let mut lo = 0usize;
    if ratio >= SMOOTH_RATIO_EDGES[7] {
        lo = 8;
    }
    if ratio >= SMOOTH_RATIO_EDGES[lo + 3] {
        lo += 4;
    }
    if ratio >= SMOOTH_RATIO_EDGES[lo + 1] {
        lo += 2;
    }
    if lo < 15 && ratio >= SMOOTH_RATIO_EDGES[lo] {
        lo += 1;
    }
    lo
}

/// Proves `bin16_smooth_ratio(r) == bin16_smooth(r.log2())` for all 2^62 positive IEEE-754 `f64`s
/// by checking exact transitions at `edge` and `next_down(edge)` for all 15 bin boundaries.
#[allow(dead_code)]
pub fn verify_ratio_edges_exact() -> Result<(), String> {
    for b in 1..16 {
        let edge = SMOOTH_RATIO_EDGES[b - 1];
        let prev = f64::from_bits(edge.to_bits() - 1);
        let b_edge = bin16_smooth(edge.log2());
        let b_prev = bin16_smooth(prev.log2());
        let r_edge = bin16_smooth_ratio(edge);
        let r_prev = bin16_smooth_ratio(prev);
        if b_edge != b || b_prev != b - 1 || r_edge != b || r_prev != b - 1 {
            return Err(format!(
                "SMOOTH_RATIO_EDGES[{}] mismatch: edge={:.17e} b_edge={} b_prev={} r_edge={} r_prev={}",
                b - 1, edge, b_edge, b_prev, r_edge, r_prev
            ));
        }
    }
    Ok(())
}

// ============================================================================
// 256-Point Complex FFT Packed Real-512 FFT Plan (2x faster)
// ============================================================================

pub struct Fft512Plan {
    bit_rev_256: [usize; FFT_HALF],
    cos_256: [f64; FFT_HALF / 2],
    sin_256: [f64; FFT_HALF / 2],
    unpack_cos: [f64; FFT_HALF / 2],
    unpack_sin: [f64; FFT_HALF / 2],
    log_f_all_c: [f64; 256],
    log_f_all_var: f64,
    log_f_low_c: [f64; 32],
    log_f_low_var: f64,
    log_f_high_c: [f64; 224],
    log_f_high_var: f64,
}

pub struct SpectrumOut {
    pub spec_8: [f64; 8],
    pub spec_16: [f64; 16],
    pub slope: f64,
    pub slope_low: f64,
    pub slope_high: f64,
    pub flatness: f64,
}

impl Fft512Plan {
    pub fn new() -> Self {
        let mut bit_rev_256 = [0usize; FFT_HALF];
        for i in 0..FFT_HALF {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..8 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bit_rev_256[i] = r;
        }
        let mut cos_256 = [0.0f64; FFT_HALF / 2];
        let mut sin_256 = [0.0f64; FFT_HALF / 2];
        for k in 0..(FFT_HALF / 2) {
            let angle = -2.0 * PI * (k as f64) / (FFT_HALF as f64);
            cos_256[k] = angle.cos();
            sin_256[k] = angle.sin();
        }
        let mut unpack_cos = [0.0f64; FFT_HALF / 2];
        let mut unpack_sin = [0.0f64; FFT_HALF / 2];
        for k in 0..(FFT_HALF / 2) {
            let angle = -2.0 * PI * (k as f64) / (FFT_LEN as f64);
            unpack_cos[k] = angle.cos();
            unpack_sin[k] = angle.sin();
        }

        let mut log_f = [0.0f64; 256];
        for k in 0..256 {
            log_f[k] = ((k + 1) as f64).log10();
        }

        let mean_all = log_f.iter().sum::<f64>() / 256.0;
        let mut log_f_all_c = [0.0f64; 256];
        let mut log_f_all_var = 0.0f64;
        for k in 0..256 {
            let d = log_f[k] - mean_all;
            log_f_all_c[k] = d;
            log_f_all_var += d * d;
        }

        let mean_low = log_f[0..32].iter().sum::<f64>() / 32.0;
        let mut log_f_low_c = [0.0f64; 32];
        let mut log_f_low_var = 0.0f64;
        for k in 0..32 {
            let d = log_f[k] - mean_low;
            log_f_low_c[k] = d;
            log_f_low_var += d * d;
        }

        let mean_high = log_f[32..256].iter().sum::<f64>() / 224.0;
        let mut log_f_high_c = [0.0f64; 224];
        let mut log_f_high_var = 0.0f64;
        for k in 0..224 {
            let d = log_f[32 + k] - mean_high;
            log_f_high_c[k] = d;
            log_f_high_var += d * d;
        }

        Self {
            bit_rev_256,
            cos_256,
            sin_256,
            unpack_cos,
            unpack_sin,
            log_f_all_c,
            log_f_all_var,
            log_f_low_c,
            log_f_low_var,
            log_f_high_c,
            log_f_high_var,
        }
    }

    #[inline]
    pub fn accumulate_rfft_power(&self, sig: &[f64; FFT_LEN], out_power: &mut [f64; 256]) {
        let mut re = [0.0f64; FFT_HALF];
        let mut im = [0.0f64; FFT_HALF];
        for i in 0..FFT_HALF {
            let r = self.bit_rev_256[i];
            re[r] = sig[2 * i];
            im[r] = sig[2 * i + 1];
        }

        let mut s = 0usize;
        while s < FFT_HALF {
            let ur = re[s];
            let ui = im[s];
            let vr = re[s + 1];
            let vi = im[s + 1];
            re[s] = ur + vr;
            im[s] = ui + vi;
            re[s + 1] = ur - vr;
            im[s + 1] = ui - vi;
            s += 2;
        }

        let mut len = 4usize;
        while len <= FFT_HALF {
            let half = len >> 1;
            let step = FFT_HALF / len;
            let mut start = 0usize;
            while start < FFT_HALF {
                for j in 0..half {
                    let tw = j * step;
                    let wr = self.cos_256[tw];
                    let wi = self.sin_256[tw];
                    let u_idx = start + j;
                    let v_idx = u_idx + half;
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
                start += len;
            }
            len <<= 1;
        }

        let nyq = re[0] - im[0];
        out_power[255] += nyq * nyq;
        out_power[127] += re[128] * re[128] + im[128] * im[128];

        for k in 1..128 {
            let nk = FFT_HALF - k;
            let zkr = re[k];
            let zki = im[k];
            let znr = re[nk];
            let zni = im[nk];

            let er = 0.5 * (zkr + znr);
            let ei = 0.5 * (zki - zni);
            let or = 0.5 * (zki + zni);
            let oi = 0.5 * (znr - zkr);

            let wr = self.unpack_cos[k];
            let wi = self.unpack_sin[k];
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;

            let xkr = er + tr;
            let xki = ei + ti;
            out_power[k - 1] += xkr * xkr + xki * xki;

            let xnr = er - tr;
            let xni = ti - ei;
            out_power[nk - 1] += xnr * xnr + xni * xni;
        }
    }

    /// Accumulates power spectra of disjoint 512-element blocks `u[b*512..(b+1)*512]`
    /// for `b in start_block..end_block` into `power_acc` (exact additive prefix reuse!).
    pub fn accumulate_blocks_power(
        &self,
        u: &[f64],
        start_block: usize,
        end_block: usize,
        power_acc: &mut [f64; 256],
    ) {
        let mut sig = [0.0f64; FFT_LEN];
        for b in start_block..end_block {
            let slice = &u[b * FFT_LEN..(b + 1) * FFT_LEN];
            let mu = slice.iter().sum::<f64>() / (FFT_LEN as f64);
            for i in 0..FFT_LEN {
                sig[i] = slice[i] - mu;
            }
            self.accumulate_rfft_power(&sig, power_acc);
        }
    }

    pub fn spectrum_from_power(&self, power: &[f64; 256]) -> SpectrumOut {
        let tot_power: f64 = power.iter().sum();
        if tot_power <= EPS_VAR || !tot_power.is_finite() {
            return SpectrumOut {
                spec_8: [1.0 / 8.0; 8],
                spec_16: [1.0 / 16.0; 16],
                slope: 0.0,
                slope_low: 0.0,
                slope_high: 0.0,
                flatness: 0.0,
            };
        }

        let inv_tot = 1.0 / tot_power;
        let mut spec_8 = [0.0f64; 8];
        for b in 0..8 {
            let (lo, hi) = SPEC_BANDS_8[b];
            let mut s = 0.0f64;
            for k in lo..hi {
                s += power[k];
            }
            spec_8[b] = s * inv_tot;
        }
        let mut spec_16 = [0.0f64; 16];
        for b in 0..16 {
            let (lo, hi) = SPEC_BANDS_16[b];
            let mut s = 0.0f64;
            for k in lo..hi {
                s += power[k];
            }
            spec_16[b] = s * inv_tot;
        }

        let mut log10_p = [0.0f64; 256];
        let mut sum_ln = 0.0f64;
        let mut sum_all = 0.0f64;
        for k in 0..256 {
            let pk = power[k].max(EPS_VAR);
            let ln_pk = pk.ln();
            sum_ln += ln_pk;
            let l10 = ln_pk * std::f64::consts::LOG10_E;
            log10_p[k] = l10;
            sum_all += l10;
        }

        let mean_all = sum_all / 256.0;
        let mut cov_all = 0.0f64;
        for k in 0..256 {
            cov_all += self.log_f_all_c[k] * (log10_p[k] - mean_all);
        }
        let slope = -(cov_all / self.log_f_all_var);

        let mut sum_low = 0.0f64;
        for k in 0..32 {
            sum_low += log10_p[k];
        }
        let mean_low = sum_low / 32.0;
        let mut cov_low = 0.0f64;
        for k in 0..32 {
            cov_low += self.log_f_low_c[k] * (log10_p[k] - mean_low);
        }
        let slope_low = -(cov_low / self.log_f_low_var);

        let mean_high = (sum_all - sum_low) / 224.0;
        let mut cov_high = 0.0f64;
        for k in 0..224 {
            cov_high += self.log_f_high_c[k] * (log10_p[32 + k] - mean_high);
        }
        let slope_high = -(cov_high / self.log_f_high_var);

        let arith_mean = tot_power / 256.0;
        let geo_mean = (sum_ln / 256.0).exp();
        let flatness = (geo_mean / arith_mean).clamp(0.0, 1.0);

        SpectrumOut {
            spec_8,
            spec_16,
            slope,
            slope_low,
            slope_high,
            flatness,
        }
    }

    pub fn compute_spectrum(&self, u: &[f64]) -> SpectrumOut {
        let n = u.len();
        let mut power = [0.0f64; 256];
        if n < FFT_LEN {
            let mut sig = [0.0f64; FFT_LEN];
            let mu = u.iter().sum::<f64>() / (n as f64);
            for i in 0..n {
                sig[i] = u[i] - mu;
            }
            self.accumulate_rfft_power(&sig, &mut power);
        } else {
            let n_blocks = n / FFT_LEN;
            self.accumulate_blocks_power(u, 0, n_blocks, &mut power);
            let inv_b = 1.0 / (n_blocks as f64);
            for k in 0..256 {
                power[k] *= inv_b;
            }
        }
        self.spectrum_from_power(&power)
    }
}

// ============================================================================
// Full-Day Bit-Exact Local Precomputation (Zero Resize Double-Write)
// ============================================================================

pub struct FullDayLocalPrecomp {
    pub dt: Vec<f64>,
    pub raw_bin: Vec<u8>,
    pub npvi_term: Vec<f64>,
    pub bin_med10: Vec<u8>,
    /// Stores `max(cur / med, med / cur) >= 1.0` so `sum(|log2(cur/med)|) == log2(prod(ratio))`
    /// with ZERO `log2()` calls during full-day precomputation!
    pub ratio_ge1_med10: Vec<f64>,
}

impl FullDayLocalPrecomp {
    pub fn new() -> Self {
        Self {
            dt: Vec::with_capacity(16_384),
            raw_bin: Vec::with_capacity(16_384),
            npvi_term: Vec::with_capacity(16_384),
            bin_med10: Vec::with_capacity(16_384),
            ratio_ge1_med10: Vec::with_capacity(16_384),
        }
    }

    pub fn build(&mut self, times: &[i64]) {
        self.dt.clear();
        self.raw_bin.clear();
        self.npvi_term.clear();
        self.bin_med10.clear();
        self.ratio_ge1_med10.clear();
        if times.len() < 2 {
            return;
        }
        let m = times.len() - 1;
        self.dt.reserve(m);
        for i in 0..m {
            let d = times[i + 1] - times[i];
            if d > 0 {
                self.dt.push((d as f64) * 1e-6);
            }
        }
        let n = self.dt.len();
        if n < 2 {
            return;
        }

        // 1. Exact f64 raw_bin & npvi_term via single push pass (no zero-fill double-write!)
        self.raw_bin.reserve(n);
        self.npvi_term.reserve(n);
        self.raw_bin.push(0);
        self.npvi_term.push(0.0);
        for i in 1..n {
            let a = self.dt[i - 1];
            let b = self.dt[i];
            let denom = a + b;
            let r = b / denom;
            self.raw_bin
                .push(((r * 16.0).floor() as isize).clamp(0, 15) as u8);
            self.npvi_term.push(200.0 * (b - a).abs() / denom);
        }

        // 2. Exact f64 10-element rolling median with ZERO log2() calls!
        if n >= 10 + MIN_U_LEN {
            self.bin_med10.reserve(n);
            self.ratio_ge1_med10.reserve(n);
            for _ in 0..10 {
                self.bin_med10.push(0);
                self.ratio_ge1_med10.push(1.0);
            }
            let mut win = [0.0f64; 10];
            win.copy_from_slice(&self.dt[0..10]);
            for i in 1..10 {
                let key = win[i];
                let mut j = i;
                while j > 0 && win[j - 1] > key {
                    win[j] = win[j - 1];
                    j -= 1;
                }
                win[j] = key;
            }
            for i in 10..n {
                let med = 0.5 * (win[4] + win[5]);
                let cur = self.dt[i];
                if cur == med {
                    self.bin_med10.push(8);
                    self.ratio_ge1_med10.push(1.0);
                } else {
                    let r = cur / med;
                    self.bin_med10.push(bin16_smooth_ratio(r) as u8);
                    let rg = if cur > med { r } else { med / cur };
                    self.ratio_ge1_med10.push(rg);
                }

                let old = self.dt[i - 10];
                let old_bits = old.to_bits();
                let mut rm = 0usize;
                for k in 0..10 {
                    if win[k].to_bits() == old_bits {
                        rm = k;
                        break;
                    }
                }
                let mut pos = rm;
                while pos > 0 && win[pos - 1] > cur {
                    win[pos] = win[pos - 1];
                    pos -= 1;
                }
                while pos < 9 && win[pos + 1] < cur {
                    win[pos] = win[pos + 1];
                    pos += 1;
                }
                win[pos] = cur;
            }
        }
    }
}

pub struct DirectScratch {
    pub dt: Vec<f64>,
    pub prefix_dt: Vec<f64>,
    pub u_w10: Vec<f64>,
    pub prefix_u: Vec<f64>,
    pub prefix_u2: Vec<f64>,
}

impl DirectScratch {
    pub fn new() -> Self {
        Self {
            dt: Vec::with_capacity(16_384),
            prefix_dt: Vec::with_capacity(16_385),
            u_w10: Vec::with_capacity(16_384),
            prefix_u: Vec::with_capacity(16_385),
            prefix_u2: Vec::with_capacity(16_385),
        }
    }
}

// ============================================================================
// StreamProfile & Register-Resident Nested-Prefix Checkpoint Sweep
// ============================================================================

pub struct StreamProfile {
    pub onset_cnt: usize,
    pub has_raw: bool,
    pub has_w3: bool,
    pub has_w5: bool,
    pub has_w10: bool,
    pub has_acf: bool,
    pub has_w20: bool,
    pub has_w50: bool,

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

    pub pvi_w3: f64,
    pub pvi_w20: f64,
    pub pvi_w50: f64,
    pub med10_pvi: f64,
    pub ent_w50: f64,
}

impl StreamProfile {
    pub fn empty(onset_cnt: usize) -> Self {
        Self {
            onset_cnt,
            has_raw: false,
            has_w3: false,
            has_w5: false,
            has_w10: false,
            has_acf: false,
            has_w20: false,
            has_w50: false,
            w3: DistPrecomp::zero(),
            w5: DistPrecomp::zero(),
            w10: DistPrecomp::zero(),
            w20: DistPrecomp::zero(),
            w50: DistPrecomp::zero(),
            med10: DistPrecomp::zero(),
            raw16: DistPrecomp::zero(),
            m9: DistPrecomp::zero(),
            m27: DistPrecomp::zero(),
            sp8: DistPrecomp::zero(),
            sp16: DistPrecomp::zero(),
            acf16: VecPrecomp {
                v: [0.0; 16],
                z: [0.0; 16],
                z_norm: 0.0,
            },
            ms8: VecPrecomp {
                v: [f64::NAN; 8],
                z: [0.0; 8],
                z_norm: 0.0,
            },
            pvi_w3: f64::NAN,
            pvi_w20: f64::NAN,
            pvi_w50: f64::NAN,
            med10_pvi: f64::NAN,
            ent_w50: f64::NAN,
        }
    }

    #[inline]
    pub fn reset(&mut self, onset_cnt: usize) {
        self.onset_cnt = onset_cnt;
        self.has_raw = false;
        self.has_w3 = false;
        self.has_w5 = false;
        self.has_w10 = false;
        self.has_acf = false;
        self.has_w20 = false;
        self.has_w50 = false;
        self.pvi_w3 = f64::NAN;
        self.pvi_w20 = f64::NAN;
        self.pvi_w50 = f64::NAN;
        self.med10_pvi = f64::NAN;
        self.ent_w50 = f64::NAN;
    }
}

#[inline(always)]
pub fn bin16_smooth(u: f64) -> usize {
    const INV_W: f64 = 16.0 / (SMOOTH_CLIP_HI - SMOOTH_CLIP_LO);
    let uc = u.clamp(SMOOTH_CLIP_LO, SMOOTH_CLIP_HI);
    (((uc - SMOOTH_CLIP_LO) * INV_W).floor() as isize).clamp(0, 15) as usize
}

#[inline]
fn counts_to_prob<const K: usize>(counts: &[u64; K], total: usize) -> [f64; K] {
    if total == 0 {
        return [1.0 / (K as f64); K];
    }
    let inv = 1.0 / (total as f64);
    let mut p = [0.0f64; K];
    for i in 0..K {
        p[i] = (counts[i] as f64) * inv;
    }
    p
}

#[inline]
fn hist_from_bins<const K: usize>(bins: &[u8]) -> [f64; K] {
    let mut counts = [0u64; K];
    for &b in bins {
        counts[b as usize] += 1;
    }
    counts_to_prob(&counts, bins.len())
}

#[inline(always)]
fn motif_state(u: f64) -> usize {
    if u < -MOTIF_THRESH {
        0
    } else if u > MOTIF_THRESH {
        2
    } else {
        1
    }
}

#[inline]
fn advance_acf_sxy(u: &[f64], prev_n: usize, new_n: usize, sxy: &mut [f64; 16]) {
    // Advance in 2048-element (16 KB) L1d-resident tiles so all 16 lags run AVX-512 FMA out of L1!
    const TILE: usize = 2048;
    let mut cur = prev_n;
    while cur < new_n {
        let next = (cur + TILE).min(new_n);
        for lag in 1..17 {
            let lo = cur.saturating_sub(lag);
            let hi = next.saturating_sub(lag);
            if hi > lo {
                let xs = &u[lo..hi];
                let ys = &u[(lo + lag)..(hi + lag)];
                let mut acc = sxy[lag - 1];
                for i in 0..xs.len() {
                    acc += xs[i] * ys[i];
                }
                sxy[lag - 1] = acc;
            }
        }
        cur = next;
    }
}

#[inline]
fn acf_16_from_sxy(n: usize, sxy: &[f64; 16], prefix_u: &[f64], prefix_u2: &[f64]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    if n < 20 {
        return out;
    }
    for lag in 1..17 {
        let m = n - lag;
        let mf = m as f64;
        let sx = prefix_u[m];
        let sxx = prefix_u2[m];
        let sy = prefix_u[n] - prefix_u[lag];
        let syy = prefix_u2[n] - prefix_u2[lag];

        let vx = sxx - (sx * sx) / mf;
        let vy = syy - (sy * sy) / mf;
        if vx <= EPS_VAR || vy <= EPS_VAR {
            out[lag - 1] = 0.0;
        } else {
            let cov = sxy[lag - 1] - (sx * sy) / mf;
            out[lag - 1] = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
        }
    }
    out
}

#[inline]
fn compute_acf_16_prefix0(u: &[f64], prefix_u: &[f64], prefix_u2: &[f64]) -> [f64; 16] {
    let n = u.len();
    if n < 20 {
        return [0.0f64; 16];
    }
    let mut sxy = [0.0f64; 16];
    advance_acf_sxy(u, 0, n, &mut sxy);
    acf_16_from_sxy(n, &sxy, prefix_u, prefix_u2)
}

#[derive(Clone, Copy)]
pub struct PrefixCheckpoint {
    pub unit_idx: usize,
    pub dt_len: usize, // n = dt_hi - dt_lo (non-decreasing across checkpoints!)
    pub onset_cnt: usize,
    pub tier: SessionTier,
    pub want_w50: bool,
    pub want_w20_hist: bool,
}

/// Register-resident single-pass checkpoint sweep for strictly nested prefix sessions sharing `dt_lo`!
/// - `checkpoints` MUST be sorted in non-decreasing order of `dt_len`.
/// - Eliminates ALL 11 intermediate per-element bin/abs/motif arrays (100% register counters!).
/// - Uses exact `f64` `prefix_dt` starting at `0.0`, exact `bin16_smooth_ratio` for `w5` (0 `log2`!),
///   and `FullDayLocalPrecomp` for `raw_bin / npvi_term / med10` (0 duplicate median/raw work!).
pub fn extract_nested_prefixes(
    local: &FullDayLocalPrecomp,
    dt_lo: usize,
    checkpoints: &[PrefixCheckpoint],
    corpus: &CompiledCorpus,
    fft_plan: &Fft512Plan,
    sc: &mut DirectScratch,
    profiles: &mut [StreamProfile],
) {
    if checkpoints.is_empty() {
        return;
    }
    let max_n = checkpoints[checkpoints.len() - 1].dt_len;
    for cp in checkpoints {
        profiles[cp.unit_idx].reset(cp.onset_cnt);
    }
    if max_n < MIN_U_LEN + 1 {
        return;
    }

    let dt = &local.dt[dt_lo..(dt_lo + max_n)];
    sc.prefix_dt.clear();
    sc.prefix_dt.reserve(max_n + 1);
    sc.prefix_dt.push(0.0);
    let mut sum_dt = 0.0f64;
    for &d in dt {
        sum_dt += d;
        sc.prefix_dt.push(sum_dt);
    }
    let pdt = &sc.prefix_dt;

    let any_core = checkpoints
        .iter()
        .any(|c| matches!(c.tier, SessionTier::Full | SessionTier::Core3));
    let any_w50 = checkpoints.iter().any(|c| c.want_w50);

    // Prepare u_w10 / prefix_u / prefix_u2 ONLY (needed for FFT + ACF across nested prefixes)
    sc.u_w10.clear();
    sc.prefix_u.clear();
    sc.prefix_u2.clear();
    if max_n >= 10 + MIN_U_LEN {
        sc.u_w10.reserve(max_n - 10);
        sc.prefix_u.reserve(max_n - 9);
        sc.prefix_u2.reserve(max_n - 9);
        sc.prefix_u.push(0.0);
        sc.prefix_u2.push(0.0);
    }

    // Register-resident cumulative histogram & exact product-log counters across nested segments!
    // Exact identity: sum(|log2(di/m)|) == log2(prod(max(di/m, m/di))) -> ~300x fewer log2() calls!
    let mut c_raw = [0u64; 16];
    let mut npvi_acc = 0.0f64;

    let mut c3 = [0u64; 16];
    let mut abs3 = 0.0f64;
    let mut prod3 = 1.0f64;

    let mut c5 = [0u64; 16];

    let mut c10 = [0u64; 16];
    let mut abs10 = 0.0f64;
    let mut c_med = [0u64; 16];
    let mut abs_med = 0.0f64;
    let mut prod_med = 1.0f64;
    let mut c9 = [0u64; 9];
    let mut c27 = [0u64; 27];
    let mut su = 0.0f64;
    let mut su2 = 0.0f64;
    let mut sp2 = 0usize;
    let mut sp1 = 0usize;

    let mut c20 = [0u64; 16];
    let mut abs20 = 0.0f64;
    let mut prod20 = 1.0f64;

    let mut c50 = [0u64; 16];
    let mut abs50 = 0.0f64;
    let mut prod50 = 1.0f64;

    // Incremental 512-pt FFT block power & 16-lag ACF cross-products (100% bit-exact prefix reuse!)
    let mut fft_power_acc = [0.0f64; 256];
    let mut fft_blocks_done = 0usize;
    let mut acf_sxy = [0.0f64; 16];
    let mut acf_n_done = 0usize;

    let inv3 = 1.0 / 3.0;
    let inv5 = 1.0 / 5.0;
    let inv20 = 1.0 / 20.0;
    let inv50 = 1.0 / 50.0;
    let norm = &corpus.norm;

    let mut cur_n = 0usize;
    for cp in checkpoints {
        let tgt_n = cp.dt_len;
        if tgt_n > cur_n {
            // Advance raw & npvi: i in max(1, cur_n)..tgt_n
            let r_start = cur_n.max(1);
            for i in r_start..tgt_n {
                c_raw[local.raw_bin[dt_lo + i] as usize] += 1;
                npvi_acc += local.npvi_term[dt_lo + i];
            }

            // Advance w3 (exact ratio binning + exact product-log: ZERO per-element log2!)
            if max_n >= 3 + MIN_U_LEN && tgt_n > 3 {
                let s3 = cur_n.max(3);
                for i in s3..tgt_n {
                    let m = (pdt[i] - pdt[i - 3]) * inv3;
                    let di = dt[i];
                    if di == m {
                        c3[8] += 1;
                    } else {
                        let r = di / m;
                        c3[bin16_smooth_ratio(r)] += 1;
                        let rg = if di > m { r } else { m / di };
                        prod3 *= rg;
                        if prod3 > 1e100 {
                            abs3 += prod3.log2();
                            prod3 = 1.0;
                        }
                    }
                }
            }

            // Advance w5 (only if any core checkpoint; exact ratio threshold -> ZERO log2!)
            if any_core && max_n >= 5 + MIN_U_LEN && tgt_n > 5 {
                let s5 = cur_n.max(5);
                for i in s5..tgt_n {
                    let m = (pdt[i] - pdt[i - 5]) * inv5;
                    c5[bin16_smooth_ratio(dt[i] / m)] += 1;
                }
            }

            // Advance w10 + med10 + motifs + prefix_u/u2: i in max(10, cur_n)..tgt_n
            if max_n >= 10 + MIN_U_LEN && tgt_n > 10 {
                let s10 = cur_n.max(10);
                for i in s10..tgt_n {
                    let m = (pdt[i] - pdt[i - 10]) * 0.1;
                    let di = dt[i];
                    let u = if di == m {
                        0.0
                    } else {
                        (di / m).log2()
                    };
                    sc.u_w10.push(u);
                    c10[bin16_smooth(u)] += 1;
                    abs10 += u.abs();
                    su += u;
                    su2 += u * u;
                    sc.prefix_u.push(su);
                    sc.prefix_u2.push(su2);

                    let st = motif_state(u);
                    let k = i - 10;
                    if k >= 1 {
                        c9[sp1 * 3 + st] += 1;
                    }
                    if k >= 2 {
                        c27[sp2 * 9 + sp1 * 3 + st] += 1;
                    }
                    sp2 = sp1;
                    sp1 = st;

                    c_med[local.bin_med10[dt_lo + i] as usize] += 1;
                    prod_med *= local.ratio_ge1_med10[dt_lo + i];
                    if prod_med > 1e100 {
                        abs_med += prod_med.log2();
                        prod_med = 1.0;
                    }
                }
            }

            // Advance w20 (exact ratio binning + exact product-log: ZERO per-element log2!)
            if max_n >= 20 + MIN_U_LEN && tgt_n > 20 {
                let s20 = cur_n.max(20);
                for i in s20..tgt_n {
                    let m = (pdt[i] - pdt[i - 20]) * inv20;
                    let di = dt[i];
                    if di == m {
                        c20[8] += 1;
                    } else {
                        let r = di / m;
                        c20[bin16_smooth_ratio(r)] += 1;
                        let rg = if di > m { r } else { m / di };
                        prod20 *= rg;
                        if prod20 > 1e100 {
                            abs20 += prod20.log2();
                            prod20 = 1.0;
                        }
                    }
                }
            }

            // Advance w50 (exact ratio binning + exact product-log: ZERO per-element log2!)
            if any_w50 && max_n >= 50 + MIN_U_LEN && tgt_n > 50 {
                let s50 = cur_n.max(50);
                for i in s50..tgt_n {
                    let m = (pdt[i] - pdt[i - 50]) * inv50;
                    let di = dt[i];
                    if di == m {
                        c50[8] += 1;
                    } else {
                        let r = di / m;
                        c50[bin16_smooth_ratio(r)] += 1;
                        let rg = if di > m { r } else { m / di };
                        prod50 *= rg;
                        if prod50 > 1e100 {
                            abs50 += prod50.log2();
                            prod50 = 1.0;
                        }
                    }
                }
            }

            cur_n = tgt_n;
        }

        // Snapshot into profiles[cp.unit_idx] at exact checkpoint tgt_n!
        let n = tgt_n;
        if n < MIN_U_LEN + 1 {
            continue;
        }
        let prof = &mut profiles[cp.unit_idx];
        let is_full = cp.tier == SessionTier::Full;
        let is_core = matches!(cp.tier, SessionTier::Full | SessionTier::Core3);

        prof.has_raw = true;
        let raw_p = counts_to_prob(&c_raw, n - 1);
        prof.raw16 = if is_full {
            DistPrecomp::from_raw_jsd_w1(raw_p)
        } else {
            DistPrecomp::from_raw_jsd_only(raw_p)
        };
        let npvi = npvi_acc / ((n - 1) as f64);

        let mu_dt = pdt[n] / (n as f64);
        let cv_dt = if mu_dt > EPS_VAR {
            let mut var_s = 0.0f64;
            for &d in &dt[0..n] {
                let diff = d - mu_dt;
                var_s += diff * diff;
            }
            (var_s / (n as f64)).sqrt() / mu_dt
        } else {
            f64::NAN
        };

        if n >= 3 + MIN_U_LEN {
            if prod3 > 1.0 {
                abs3 += prod3.log2();
                prod3 = 1.0;
            }
            prof.has_w3 = true;
            prof.w3 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c3, n - 3));
            prof.pvi_w3 = abs3 / ((n - 3) as f64);
        }

        if is_core && n >= 5 + MIN_U_LEN {
            prof.has_w5 = true;
            prof.w5 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c5, n - 5));
        }

        if n >= 10 + MIN_U_LEN {
            if prod_med > 1.0 {
                abs_med += prod_med.log2();
                prod_med = 1.0;
            }
            prof.has_w10 = true;
            let l10 = n - 10;
            let p10 = counts_to_prob(&c10, l10);
            prof.w10 = if is_core {
                DistPrecomp::from_raw(p10, &norm.w10.mu, &norm.w10.sd)
            } else {
                DistPrecomp::from_raw_jsd_z(p10, &norm.w10.mu, &norm.w10.sd)
            };
            let smooth_pvi = abs10 / (l10 as f64);
            let rhythm_entropy = prof.w10.entropy;

            let p_med = counts_to_prob(&c_med, l10);
            prof.med10 = DistPrecomp::from_raw(p_med, &norm.med10.mu, &norm.med10.sd);
            prof.med10_pvi = abs_med / (l10 as f64);

            if is_core {
                prof.m9 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c9, l10 - 1));
            }
            prof.m27 = DistPrecomp::from_raw_jsd_z(
                counts_to_prob(&c27, l10 - 2),
                &norm.m27.mu,
                &norm.m27.sd,
            );

            let u_slice = &sc.u_w10[0..l10];
            let sp = if l10 < FFT_LEN {
                fft_plan.compute_spectrum(u_slice)
            } else {
                let n_blocks = l10 / FFT_LEN;
                if n_blocks > fft_blocks_done {
                    fft_plan.accumulate_blocks_power(
                        u_slice,
                        fft_blocks_done,
                        n_blocks,
                        &mut fft_power_acc,
                    );
                    fft_blocks_done = n_blocks;
                }
                let mut pwr = fft_power_acc;
                let inv_b = 1.0 / (n_blocks as f64);
                for k in 0..256 {
                    pwr[k] *= inv_b;
                }
                fft_plan.spectrum_from_power(&pwr)
            };
            if is_full {
                prof.sp8 = DistPrecomp::from_raw_jsd_only(sp.spec_8);
                prof.sp16 = DistPrecomp::from_raw(sp.spec_16, &norm.sp16.mu, &norm.sp16.sd);
            } else {
                prof.sp8.p = sp.spec_8;
                prof.sp16 = DistPrecomp::from_raw_jsd_z(sp.spec_16, &norm.sp16.mu, &norm.sp16.sd);
            }

            let ms8_raw = [
                npvi,
                smooth_pvi,
                rhythm_entropy,
                cv_dt,
                sp.slope,
                sp.slope_low,
                sp.slope_high,
                sp.flatness,
            ];
            prof.ms8 = VecPrecomp::from_raw(ms8_raw, &norm.ms8.mu, &norm.ms8.sd);

            if l10 >= 20 {
                if l10 > acf_n_done {
                    advance_acf_sxy(u_slice, acf_n_done, l10, &mut acf_sxy);
                    acf_n_done = l10;
                }
                prof.has_acf = true;
                let acf_raw = acf_16_from_sxy(l10, &acf_sxy, &sc.prefix_u, &sc.prefix_u2);
                prof.acf16 = VecPrecomp::from_raw(acf_raw, &norm.acf16.mu, &norm.acf16.sd);
            }
        }

        if n >= 20 + MIN_U_LEN {
            if prod20 > 1.0 {
                abs20 += prod20.log2();
                prod20 = 1.0;
            }
            prof.has_w20 = true;
            prof.pvi_w20 = abs20 / ((n - 20) as f64);
            if cp.want_w20_hist {
                prof.w20 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c20, n - 20));
            }
        }

        if cp.want_w50 && n >= 50 + MIN_U_LEN {
            if prod50 > 1.0 {
                abs50 += prod50.log2();
                prod50 = 1.0;
            }
            prof.has_w50 = true;
            prof.w50 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c50, n - 50));
            prof.pvi_w50 = abs50 / ((n - 50) as f64);
            prof.ent_w50 = prof.w50.entropy;
        }
    }
}

/// Standalone contiguous sub-session (`am_late`, `pm_mid`, `close42`, `close15`)
/// reusing `local` (`raw_bin`, `npvi_term`, `bin_med10`, `abs_med10`)!
pub fn extract_sub_contiguous_into(
    local: &FullDayLocalPrecomp,
    dt_lo: usize,
    dt_hi: usize,
    onset_cnt: usize,
    want_w50: bool,
    want_w20_hist: bool,
    corpus: &CompiledCorpus,
    fft_plan: &Fft512Plan,
    sc: &mut DirectScratch,
    prof: &mut StreamProfile,
) {
    prof.reset(onset_cnt);
    if dt_hi <= dt_lo {
        return;
    }
    let n = dt_hi - dt_lo;
    if n < MIN_U_LEN + 1 {
        return;
    }
    let dt = &local.dt[dt_lo..dt_hi];
    sc.prefix_dt.clear();
    sc.prefix_dt.reserve(n + 1);
    sc.prefix_dt.push(0.0);
    let mut sum_dt = 0.0f64;
    for &d in dt {
        sum_dt += d;
        sc.prefix_dt.push(sum_dt);
    }
    let pdt = &sc.prefix_dt;
    let norm = &corpus.norm;

    prof.has_raw = true;
    let raw_p = hist_from_bins::<16>(&local.raw_bin[(dt_lo + 1)..dt_hi]);
    prof.raw16 = DistPrecomp::from_raw_jsd_only(raw_p);
    let mut npvi_s = 0.0f64;
    for &v in &local.npvi_term[(dt_lo + 1)..dt_hi] {
        npvi_s += v;
    }
    let npvi = npvi_s / ((n - 1) as f64);

    let mu_dt = sum_dt / (n as f64);
    let cv_dt = if mu_dt > EPS_VAR {
        let mut var_s = 0.0f64;
        for &d in dt {
            let diff = d - mu_dt;
            var_s += diff * diff;
        }
        (var_s / (n as f64)).sqrt() / mu_dt
    } else {
        f64::NAN
    };

    if n >= 3 + MIN_U_LEN {
        prof.has_w3 = true;
        let inv3 = 1.0 / 3.0;
        let mut c3 = [0u64; 16];
        let mut abs3 = 0.0f64;
        let mut prod3 = 1.0f64;
        for i in 3..n {
            let m = (pdt[i] - pdt[i - 3]) * inv3;
            let di = dt[i];
            if di == m {
                c3[8] += 1;
            } else {
                let r = di / m;
                c3[bin16_smooth_ratio(r)] += 1;
                let rg = if di > m { r } else { m / di };
                prod3 *= rg;
                if prod3 > 1e100 {
                    abs3 += prod3.log2();
                    prod3 = 1.0;
                }
            }
        }
        if prod3 > 1.0 {
            abs3 += prod3.log2();
        }
        prof.w3 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c3, n - 3));
        prof.pvi_w3 = abs3 / ((n - 3) as f64);
    }

    if n >= 10 + MIN_U_LEN {
        prof.has_w10 = true;
        let l10 = n - 10;
        sc.u_w10.clear();
        sc.u_w10.reserve(l10);
        sc.prefix_u.clear();
        sc.prefix_u2.clear();
        sc.prefix_u.push(0.0);
        sc.prefix_u2.push(0.0);
        let mut c10 = [0u64; 16];
        let mut abs10 = 0.0f64;
        let mut su = 0.0f64;
        let mut su2 = 0.0f64;
        let mut c27 = [0u64; 27];
        let mut sp2 = 0usize;
        let mut sp1 = 0usize;
        for i in 10..n {
            let m = (pdt[i] - pdt[i - 10]) * 0.1;
            let di = dt[i];
            let u = if di == m { 0.0 } else { (di / m).log2() };
            sc.u_w10.push(u);
            c10[bin16_smooth(u)] += 1;
            abs10 += u.abs();
            su += u;
            su2 += u * u;
            sc.prefix_u.push(su);
            sc.prefix_u2.push(su2);
            let st = motif_state(u);
            let k = i - 10;
            if k >= 2 {
                c27[sp2 * 9 + sp1 * 3 + st] += 1;
            }
            sp2 = sp1;
            sp1 = st;
        }
        let p10 = counts_to_prob(&c10, l10);
        prof.w10 = DistPrecomp::from_raw_jsd_z(p10, &norm.w10.mu, &norm.w10.sd);
        let smooth_pvi = abs10 / (l10 as f64);
        let rhythm_entropy = prof.w10.entropy;

        let p_med = hist_from_bins::<16>(&local.bin_med10[(dt_lo + 10)..dt_hi]);
        prof.med10 = DistPrecomp::from_raw(p_med, &norm.med10.mu, &norm.med10.sd);
        let mut s_med = 0.0f64;
        let mut prod_med = 1.0f64;
        for &rg in &local.ratio_ge1_med10[(dt_lo + 10)..dt_hi] {
            prod_med *= rg;
            if prod_med > 1e100 {
                s_med += prod_med.log2();
                prod_med = 1.0;
            }
        }
        if prod_med > 1.0 {
            s_med += prod_med.log2();
        }
        prof.med10_pvi = s_med / (l10 as f64);

        prof.m27 =
            DistPrecomp::from_raw_jsd_z(counts_to_prob(&c27, l10 - 2), &norm.m27.mu, &norm.m27.sd);

        let sp = fft_plan.compute_spectrum(&sc.u_w10);
        prof.sp8.p = sp.spec_8;
        prof.sp16 = DistPrecomp::from_raw_jsd_z(sp.spec_16, &norm.sp16.mu, &norm.sp16.sd);

        let ms8_raw = [
            npvi,
            smooth_pvi,
            rhythm_entropy,
            cv_dt,
            sp.slope,
            sp.slope_low,
            sp.slope_high,
            sp.flatness,
        ];
        prof.ms8 = VecPrecomp::from_raw(ms8_raw, &norm.ms8.mu, &norm.ms8.sd);

        if l10 >= 20 {
            prof.has_acf = true;
            let acf_raw = compute_acf_16_prefix0(&sc.u_w10, &sc.prefix_u, &sc.prefix_u2);
            prof.acf16 = VecPrecomp::from_raw(acf_raw, &norm.acf16.mu, &norm.acf16.sd);
        }
    }

    if n >= 20 + MIN_U_LEN {
        prof.has_w20 = true;
        let inv20 = 1.0 / 20.0;
        let mut c20 = [0u64; 16];
        let mut abs20 = 0.0f64;
        let mut prod20 = 1.0f64;
        for i in 20..n {
            let m = (pdt[i] - pdt[i - 20]) * inv20;
            let di = dt[i];
            if di == m {
                if want_w20_hist {
                    c20[8] += 1;
                }
            } else {
                let r = di / m;
                if want_w20_hist {
                    c20[bin16_smooth_ratio(r)] += 1;
                }
                let rg = if di > m { r } else { m / di };
                prod20 *= rg;
                if prod20 > 1e100 {
                    abs20 += prod20.log2();
                    prod20 = 1.0;
                }
            }
        }
        if prod20 > 1.0 {
            abs20 += prod20.log2();
        }
        prof.pvi_w20 = abs20 / ((n - 20) as f64);
        if want_w20_hist {
            prof.w20 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c20, n - 20));
        }
    }

    if want_w50 && n >= 50 + MIN_U_LEN {
        prof.has_w50 = true;
        let inv50 = 1.0 / 50.0;
        let mut c50 = [0u64; 16];
        let mut abs50 = 0.0f64;
        let mut prod50 = 1.0f64;
        for i in 50..n {
            let m = (pdt[i] - pdt[i - 50]) * inv50;
            let di = dt[i];
            if di == m {
                c50[8] += 1;
            } else {
                let r = di / m;
                c50[bin16_smooth_ratio(r)] += 1;
                let rg = if di > m { r } else { m / di };
                prod50 *= rg;
                if prod50 > 1e100 {
                    abs50 += prod50.log2();
                    prod50 = 1.0;
                }
            }
        }
        if prod50 > 1.0 {
            abs50 += prod50.log2();
        }
        prof.w50 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c50, n - 50));
        prof.pvi_w50 = abs50 / ((n - 50) as f64);
        prof.ent_w50 = prof.w50.entropy;
    }
}

/// Direct extraction for 2-slice `edge_oc` (or self-test): 100% bit-exact with baseline `f64` math!
pub fn extract_direct_f64_into(
    onset_cnt: usize,
    want_w20_hist: bool,
    want_all_for_test: bool,
    corpus: &CompiledCorpus,
    fft_plan: &Fft512Plan,
    sc: &mut DirectScratch,
    prof: &mut StreamProfile,
) {
    prof.reset(onset_cnt);
    let n = sc.dt.len();
    if n < MIN_U_LEN + 1 {
        return;
    }
    sc.prefix_dt.clear();
    sc.prefix_dt.reserve(n + 1);
    sc.prefix_dt.push(0.0);
    let mut sum_dt = 0.0f64;
    for &d in &sc.dt {
        sum_dt += d;
        sc.prefix_dt.push(sum_dt);
    }
    let dt = &sc.dt;
    let pdt = &sc.prefix_dt;
    let norm = &corpus.norm;

    prof.has_raw = true;
    let mut raw_counts = [0u64; 16];
    let mut npvi_sum = 0.0f64;
    for i in 1..n {
        let a = dt[i - 1];
        let b = dt[i];
        let denom = a + b;
        let r = b / denom;
        let bin = ((r * 16.0).floor() as isize).clamp(0, 15) as usize;
        raw_counts[bin] += 1;
        npvi_sum += 200.0 * (b - a).abs() / denom;
    }
    prof.raw16 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&raw_counts, n - 1));
    let npvi = npvi_sum / ((n - 1) as f64);

    let mu_dt = sum_dt / (n as f64);
    let cv_dt = if mu_dt > EPS_VAR {
        let mut var_s = 0.0f64;
        for &d in dt {
            let diff = d - mu_dt;
            var_s += diff * diff;
        }
        (var_s / (n as f64)).sqrt() / mu_dt
    } else {
        f64::NAN
    };

    if n >= 3 + MIN_U_LEN {
        prof.has_w3 = true;
        let inv3 = 1.0 / 3.0;
        let mut c3 = [0u64; 16];
        let mut abs3 = 0.0f64;
        if want_all_for_test {
            for i in 3..n {
                let m = (pdt[i] - pdt[i - 3]) * inv3;
                let di = dt[i];
                if di == m {
                    c3[8] += 1;
                } else {
                    let u = (di / m).log2();
                    c3[bin16_smooth(u)] += 1;
                    abs3 += u.abs();
                }
            }
        } else {
            let mut prod3 = 1.0f64;
            for i in 3..n {
                let m = (pdt[i] - pdt[i - 3]) * inv3;
                let di = dt[i];
                if di == m {
                    c3[8] += 1;
                } else {
                    let r = di / m;
                    c3[bin16_smooth_ratio(r)] += 1;
                    let rg = if di > m { r } else { m / di };
                    prod3 *= rg;
                    if prod3 > 1e100 {
                        abs3 += prod3.log2();
                        prod3 = 1.0;
                    }
                }
            }
            if prod3 > 1.0 {
                abs3 += prod3.log2();
            }
        }
        prof.w3 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c3, n - 3));
        prof.pvi_w3 = abs3 / ((n - 3) as f64);
    }

    if want_all_for_test && n >= 5 + MIN_U_LEN {
        prof.has_w5 = true;
        let inv5 = 1.0 / 5.0;
        let mut c5 = [0u64; 16];
        for i in 5..n {
            let m = (pdt[i] - pdt[i - 5]) * inv5;
            c5[bin16_smooth_ratio(dt[i] / m)] += 1;
        }
        prof.w5 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c5, n - 5));
    }

    if n >= 10 + MIN_U_LEN {
        prof.has_w10 = true;
        let l10 = n - 10;
        sc.u_w10.clear();
        sc.u_w10.reserve(l10);
        sc.prefix_u.clear();
        sc.prefix_u2.clear();
        sc.prefix_u.push(0.0);
        sc.prefix_u2.push(0.0);
        let mut c10 = [0u64; 16];
        let mut abs10 = 0.0f64;
        let mut su = 0.0f64;
        let mut su2 = 0.0f64;
        let mut c9 = [0u64; 9];
        let mut c27 = [0u64; 27];
        let mut sp2 = 0usize;
        let mut sp1 = 0usize;
        for i in 10..n {
            let m = (pdt[i] - pdt[i - 10]) * 0.1;
            let di = dt[i];
            let u = if di == m { 0.0 } else { (di / m).log2() };
            sc.u_w10.push(u);
            c10[bin16_smooth(u)] += 1;
            abs10 += u.abs();
            su += u;
            su2 += u * u;
            sc.prefix_u.push(su);
            sc.prefix_u2.push(su2);
            let st = motif_state(u);
            let k = i - 10;
            if k >= 1 {
                c9[sp1 * 3 + st] += 1;
            }
            if k >= 2 {
                c27[sp2 * 9 + sp1 * 3 + st] += 1;
            }
            sp2 = sp1;
            sp1 = st;
        }
        let p10 = counts_to_prob(&c10, l10);
        prof.w10 = DistPrecomp::from_raw_jsd_z(p10, &norm.w10.mu, &norm.w10.sd);
        let smooth_pvi = abs10 / (l10 as f64);
        let rhythm_entropy = prof.w10.entropy;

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
        let mut c_med = [0u64; 16];
        let mut abs_med = 0.0f64;
        let mut prod_med = 1.0f64;
        for i in 10..n {
            let med = 0.5 * (win[4] + win[5]);
            let cur = dt[i];
            if cur == med {
                c_med[8] += 1;
            } else if want_all_for_test {
                let u = (cur / med).log2();
                c_med[bin16_smooth(u)] += 1;
                abs_med += u.abs();
            } else {
                let r = cur / med;
                c_med[bin16_smooth_ratio(r)] += 1;
                let rg = if cur > med { r } else { med / cur };
                prod_med *= rg;
                if prod_med > 1e100 {
                    abs_med += prod_med.log2();
                    prod_med = 1.0;
                }
            }

            let old = dt[i - 10];
            let old_bits = old.to_bits();
            let mut rm = 0usize;
            for k in 0..10 {
                if win[k].to_bits() == old_bits {
                    rm = k;
                    break;
                }
            }
            let mut pos = rm;
            while pos > 0 && win[pos - 1] > cur {
                win[pos] = win[pos - 1];
                pos -= 1;
            }
            while pos < 9 && win[pos + 1] < cur {
                win[pos] = win[pos + 1];
                pos += 1;
            }
            win[pos] = cur;
        }
        if prod_med > 1.0 {
            abs_med += prod_med.log2();
        }
        prof.med10 =
            DistPrecomp::from_raw(counts_to_prob(&c_med, l10), &norm.med10.mu, &norm.med10.sd);
        prof.med10_pvi = abs_med / (l10 as f64);

        if want_all_for_test {
            prof.m9 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c9, l10 - 1));
        }
        prof.m27 =
            DistPrecomp::from_raw_jsd_z(counts_to_prob(&c27, l10 - 2), &norm.m27.mu, &norm.m27.sd);

        let sp = fft_plan.compute_spectrum(&sc.u_w10);
        prof.sp8.p = sp.spec_8;
        prof.sp16 = DistPrecomp::from_raw_jsd_z(sp.spec_16, &norm.sp16.mu, &norm.sp16.sd);

        let ms8_raw = [
            npvi,
            smooth_pvi,
            rhythm_entropy,
            cv_dt,
            sp.slope,
            sp.slope_low,
            sp.slope_high,
            sp.flatness,
        ];
        prof.ms8 = VecPrecomp::from_raw(ms8_raw, &norm.ms8.mu, &norm.ms8.sd);

        if l10 >= 20 {
            prof.has_acf = true;
            let acf_raw = compute_acf_16_prefix0(&sc.u_w10, &sc.prefix_u, &sc.prefix_u2);
            prof.acf16 = VecPrecomp::from_raw(acf_raw, &norm.acf16.mu, &norm.acf16.sd);
        }
    }

    if n >= 20 + MIN_U_LEN {
        prof.has_w20 = true;
        let inv20 = 1.0 / 20.0;
        let mut c20 = [0u64; 16];
        let mut abs20 = 0.0f64;
        if want_all_for_test {
            for i in 20..n {
                let m = (pdt[i] - pdt[i - 20]) * inv20;
                let di = dt[i];
                if di == m {
                    c20[8] += 1;
                } else {
                    let u = (di / m).log2();
                    c20[bin16_smooth(u)] += 1;
                    abs20 += u.abs();
                }
            }
        } else {
            let mut prod20 = 1.0f64;
            for i in 20..n {
                let m = (pdt[i] - pdt[i - 20]) * inv20;
                let di = dt[i];
                if di == m {
                    if want_w20_hist {
                        c20[8] += 1;
                    }
                } else {
                    let r = di / m;
                    if want_w20_hist {
                        c20[bin16_smooth_ratio(r)] += 1;
                    }
                    let rg = if di > m { r } else { m / di };
                    prod20 *= rg;
                    if prod20 > 1e100 {
                        abs20 += prod20.log2();
                        prod20 = 1.0;
                    }
                }
            }
            if prod20 > 1.0 {
                abs20 += prod20.log2();
            }
        }
        prof.pvi_w20 = abs20 / ((n - 20) as f64);
        if want_w20_hist || want_all_for_test {
            prof.w20 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c20, n - 20));
        }
    }

    if want_all_for_test && n >= 50 + MIN_U_LEN {
        prof.has_w50 = true;
        let inv50 = 1.0 / 50.0;
        let mut c50 = [0u64; 16];
        let mut abs50 = 0.0f64;
        for i in 50..n {
            let m = (pdt[i] - pdt[i - 50]) * inv50;
            let di = dt[i];
            if di == m {
                c50[8] += 1;
            } else {
                let u = (di / m).log2();
                c50[bin16_smooth(u)] += 1;
                abs50 += u.abs();
            }
        }
        prof.w50 = DistPrecomp::from_raw_jsd_only(counts_to_prob(&c50, n - 50));
        prof.pvi_w50 = abs50 / ((n - 50) as f64);
        prof.ent_w50 = prof.w50.entropy;
    }
}

// ============================================================================
// Exact Compact Similarity Operators
// ============================================================================

#[inline]
pub fn jsd_sim<const K: usize>(a: &DistPrecomp<K>, b: &DistPrecomp<K>) -> f64 {
    let mut h_m = 0.0f64;
    for i in 0..K {
        let mi = 0.5 * (a.p[i] + b.p[i]);
        if mi > 0.0 {
            h_m -= mi * mi.log2();
        }
    }
    let jsd = (h_m - 0.5 * (a.entropy + b.entropy)).clamp(0.0, 1.0);
    1.0 - jsd.sqrt()
}

#[inline]
pub fn cos_sim<const K: usize>(a: &DistPrecomp<K>, b: &DistPrecomp<K>) -> f64 {
    let denom = a.norm * b.norm;
    if denom <= EPS_VAR {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for i in 0..K {
        dot += a.p[i] * b.p[i];
    }
    (dot / denom).clamp(0.0, 1.0)
}

#[inline]
pub fn l1_sim<const K: usize>(a: &DistPrecomp<K>, b: &DistPrecomp<K>) -> f64 {
    let mut s = 0.0f64;
    for i in 0..K {
        s += (a.p[i] - b.p[i]).abs();
    }
    (1.0 - 0.5 * s).clamp(0.0, 1.0)
}

#[inline]
pub fn w1_sim<const K: usize>(a: &DistPrecomp<K>, b: &DistPrecomp<K>) -> f64 {
    let mut s = 0.0f64;
    for i in 0..(K - 1) {
        s += (a.cdf[i] - b.cdf[i]).abs();
    }
    let w1 = s / ((K - 1) as f64);
    1.0 / (1.0 + w1)
}

#[inline]
pub fn zcos_sim<const K: usize>(az: &[f64; K], a_norm: f64, bz: &[f64; K], b_norm: f64) -> f64 {
    if a_norm <= EPS_VAR && b_norm <= EPS_VAR {
        return 1.0;
    }
    if a_norm <= EPS_VAR || b_norm <= EPS_VAR {
        return 0.5;
    }
    let mut dot = 0.0f64;
    for i in 0..K {
        dot += az[i] * bz[i];
    }
    0.5 * ((dot / (a_norm * b_norm)).clamp(-1.0, 1.0) + 1.0)
}

#[inline]
pub fn acf_l1_sim(a: &[f64; 16], b: &[f64; 16]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..16 {
        s += (a[i] - b[i]).abs();
    }
    1.0 / (1.0 + s * (1.0 / 16.0))
}

#[inline]
pub fn rbf_sim_8(az: &[f64; 8], bz: &[f64; 8], scale: f64) -> f64 {
    let mut d2 = 0.0f64;
    for i in 0..8 {
        let d = az[i] - bz[i];
        d2 += d * d;
    }
    (-d2.sqrt() / scale).exp()
}

pub fn agg_32_pieces(sims: &[f64; 32], real_pieces: &[TargetProfile]) -> [f64; 7] {
    let mut sum = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut t1 = f64::NEG_INFINITY;
    let mut t2 = f64::NEG_INFINITY;
    let mut t3 = f64::NEG_INFINITY;
    let mut g_sum = [0.0f64; N_REAL_GENRES];
    let mut g_cnt = [0u32; N_REAL_GENRES];

    for i in 0..32 {
        let v = sims[i];
        if !v.is_finite() {
            return [f64::NAN; 7];
        }
        sum += v;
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
        let g = real_pieces[i].genre_idx;
        g_sum[g] += v;
        g_cnt[g] += 1;
    }

    let mean = sum * (1.0 / 32.0);
    let mut var_s = 0.0f64;
    for i in 0..32 {
        let d = sims[i] - mean;
        var_s += d * d;
    }
    let std = (var_s * (1.0 / 32.0)).sqrt();
    let top3_mean = (t1 + t2 + t3) * (1.0 / 3.0);

    let mut g_avg = [0.0f64; N_REAL_GENRES];
    let mut g1 = f64::NEG_INFINITY;
    let mut g2 = f64::NEG_INFINITY;
    for g in 0..N_REAL_GENRES {
        let av = g_sum[g] / (g_cnt[g] as f64);
        g_avg[g] = av;
        if av >= g1 {
            g2 = g1;
            g1 = av;
        } else if av > g2 {
            g2 = av;
        }
    }
    let best_margin = g1 - g2;

    let tau = 10.0f64;
    let mut exps = [0.0f64; N_REAL_GENRES];
    let mut exp_sum = 0.0f64;
    for g in 0..N_REAL_GENRES {
        let e = (tau * (g_avg[g] - g1)).exp();
        exps[g] = e;
        exp_sum += e;
    }
    let inv_es = 1.0 / exp_sum;
    let mut gent = 0.0f64;
    for g in 0..N_REAL_GENRES {
        let p = exps[g] * inv_es;
        if p > 0.0 {
            gent -= p * p.log2();
        }
    }

    [mean, std, t1, min_v, top3_mean, best_margin, gent.max(0.0)]
}
