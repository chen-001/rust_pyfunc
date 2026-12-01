//! High-Speed Pure-Rust Radix-2 FFT Plans + Event-Domain 16/8-Band Spectrum + A-Share Physical Clock Harmonics.
//! Optimizations (100% lossless f64 math):
//!   - Precomputed bitrev, twiddles, Hann windows, and harmonic peak/background bin ranges
//!   - Stage 0 (half_len=1) & Stage 1 (half_len=2) unrolled butterfly loops (zero trig multiplications)
//!   - Pre-scaled ln-domain OLS slope weights: single `.ln()` per bin feeds flatness + full/low/high slopes!
//!   - Dedicated `extract_seg_spec8_and_slope` for 48-segment 128-pt FFT

use super::corpus::EPS_VAR;
use std::f64::consts::{LN_10, PI};

const BANDS16_512: [(usize, usize); 16] = [
    (1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 11), (11, 16), (16, 23),
    (23, 32), (32, 45), (45, 64), (64, 90), (90, 128), (128, 162), (162, 204), (204, 257),
];
const BANDS16_256: [(usize, usize); 16] = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 10), (10, 13),
    (13, 17), (17, 22), (22, 30), (30, 41), (41, 56), (56, 75), (75, 99), (99, 129),
];
const BANDS16_128: [(usize, usize); 16] = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 10),
    (10, 12), (12, 15), (15, 19), (19, 24), (24, 31), (31, 40), (40, 51), (51, 65),
];

const BANDS8_512: [(usize, usize); 8] = [
    (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 257),
];
const BANDS8_256: [(usize, usize); 8] = [
    (1, 2), (2, 3), (3, 5), (5, 9), (9, 17), (17, 33), (33, 65), (65, 129),
];
const BANDS8_128: [(usize, usize); 8] = [
    (1, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 18), (18, 34), (34, 65),
];

pub const PHYS_PERIODS_1S: [f64; 10] = [
    3.0, 6.0, 10.0, 15.0, 30.0, 60.0, 180.0, 300.0, 900.0, 1800.0,
];
pub const PHYS_PERIOD_NAMES_1S: [&str; 10] = [
    "3s", "6s", "10s", "15s", "30s", "60s", "3m", "5m", "15m", "30m",
];
pub const PHYS_PERIODS_3S: [f64; 9] = [
    6.0, 10.0, 15.0, 30.0, 60.0, 180.0, 300.0, 900.0, 1800.0,
];
pub const PHYS_PERIOD_NAMES_3S: [&str; 9] = [
    "6s", "10s", "15s", "30s", "60s", "3m", "5m", "15m", "30m",
];

#[derive(Clone, Copy)]
pub struct HarmonicBinSpec {
    pub pk_lo: usize,
    pub pk_hi: usize,
    pub pk_cnt_f: f64,
    pub bg_lo: usize,
    pub bg_hi: usize,
    pub bg_cnt: usize,
    pub bg_cnt_f: f64,
}

fn build_harmonic_bins<const P: usize>(
    n: usize,
    dt_sec: f64,
    periods: &[f64; P],
) -> [HarmonicBinSpec; P] {
    let half = n / 2;
    let n_f = n as f64;
    let mut specs = [HarmonicBinSpec {
        pk_lo: 1,
        pk_hi: 2,
        pk_cnt_f: 1.0,
        bg_lo: 1,
        bg_hi: 2,
        bg_cnt: 0,
        bg_cnt_f: 1.0,
    }; P];
    for pi in 0..P {
        let k0 = ((n_f * dt_sec / periods[pi]).round() as usize).clamp(1, half);
        let hw = ((k0 as f64) * 0.015).round() as usize;
        let hw = if k0 <= 2 { 0 } else { hw.clamp(1, 32) };
        let pk_lo = k0.saturating_sub(hw).max(1);
        let pk_hi = (k0 + hw + 1).min(half + 1);
        let pk_cnt = (pk_hi - pk_lo).max(1);

        let bg_w = (hw.max(2) * 5).clamp(6, 160);
        let bg_lo = k0.saturating_sub(bg_w).max(1);
        let bg_hi = (k0 + bg_w + 1).min(half + 1);
        let bg_cnt = (pk_lo.saturating_sub(bg_lo)) + (bg_hi.saturating_sub(pk_hi));
        specs[pi] = HarmonicBinSpec {
            pk_lo,
            pk_hi,
            pk_cnt_f: pk_cnt as f64,
            bg_lo,
            bg_hi,
            bg_cnt,
            bg_cnt_f: bg_cnt.max(1) as f64,
        };
    }
    specs
}

pub struct Radix2Plan {
    pub n: usize,
    pub half: usize,
    pub inv_half: f64,
    pub bitrev: Vec<usize>,
    pub tw_re: Vec<f64>,
    pub tw_im: Vec<f64>,
    // Pre-scaled by 1/LN_10 so dot product with ln(S[k]) equals OLS slope on log10(S[k]) vs log10(k)!
    pub ols_full_ln: Vec<f64>,
    pub ols_low_ln: Vec<f64>,
    pub ols_high_ln: Vec<f64>,
    pub low_end: usize,
}

fn build_ols_weights_ln(k_start: usize, k_end: usize) -> Vec<f64> {
    let m = k_end.saturating_sub(k_start);
    if m < 2 {
        return vec![0.0; m];
    }
    let mut xs = Vec::with_capacity(m);
    let mut mean_x = 0.0f64;
    for k in k_start..k_end {
        let lx = (k as f64).log10();
        xs.push(lx);
        mean_x += lx;
    }
    mean_x /= m as f64;
    let mut denom = 0.0f64;
    for &lx in &xs {
        let d = lx - mean_x;
        denom += d * d;
    }
    if denom <= EPS_VAR {
        return vec![0.0; m];
    }
    let scale = 1.0 / (denom * LN_10);
    xs.into_iter().map(|lx| (lx - mean_x) * scale).collect()
}

impl Radix2Plan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 16);
        let bits = n.trailing_zeros();
        let mut bitrev = vec![0usize; n];
        for i in 0..n {
            bitrev[i] = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut tw_re = Vec::with_capacity(n);
        let mut tw_im = Vec::with_capacity(n);
        let mut half_len = 1usize;
        while half_len < n {
            let step = -PI / (half_len as f64);
            for j in 0..half_len {
                let ang = step * (j as f64);
                tw_re.push(ang.cos());
                tw_im.push(ang.sin());
            }
            half_len <<= 1;
        }
        let half = n / 2;
        let low_end = (n / 16 + 1).min(half + 1);
        let high_end = half + 1;
        let ols_full_ln = build_ols_weights_ln(1, high_end);
        let ols_low_ln = build_ols_weights_ln(1, low_end);
        let ols_high_ln = build_ols_weights_ln(low_end, high_end);
        Self {
            n,
            half,
            inv_half: 1.0 / (half as f64),
            bitrev,
            tw_re,
            tw_im,
            ols_full_ln,
            ols_low_ln,
            ols_high_ln,
            low_end,
        }
    }

    /// In-place complex Cooley-Tukey radix-2 FFT with Stage 0 (len=2) & Stage 1 (len=4) unrolled.
    #[inline]
    pub fn fft_in_place(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        // Stage 0: half_len = 1 (twiddle = 1 + 0i, zero muls)
        let mut base = 0usize;
        while base < n {
            let r0 = re[base];
            let i0 = im[base];
            let r1 = re[base + 1];
            let i1 = im[base + 1];
            re[base] = r0 + r1;
            im[base] = i0 + i1;
            re[base + 1] = r0 - r1;
            im[base + 1] = i0 - i1;
            base += 2;
        }

        // Stage 1: half_len = 2 (j=0: w=1 exact; j=1: hoisted twiddle (wr1, wi1) for 100% IEEE-754 bit-exact parity)
        let wr1 = self.tw_re[2];
        let wi1 = self.tw_im[2];
        base = 0;
        while base < n {
            let r0 = re[base];
            let i0 = im[base];
            let r2 = re[base + 2];
            let i2 = im[base + 2];
            re[base] = r0 + r2;
            im[base] = i0 + i2;
            re[base + 2] = r0 - r2;
            im[base + 2] = i0 - i2;

            let r1 = re[base + 1];
            let i1 = im[base + 1];
            let r3 = re[base + 3];
            let i3 = im[base + 3];
            let tr = wr1 * r3 - wi1 * i3;
            let ti = wr1 * i3 + wi1 * r3;
            re[base + 1] = r1 + tr;
            im[base + 1] = i1 + ti;
            re[base + 3] = r1 - tr;
            im[base + 3] = i1 - ti;
            base += 4;
        }

        // Remaining stages: half_len = 4, 8, ...
        let mut tw_off = 3usize; // skipped stage 0 (1) + stage 1 (2)
        let mut half_len = 4usize;
        while half_len < n {
            let len = half_len << 1;
            let wr_slice = &self.tw_re[tw_off..tw_off + half_len];
            let wi_slice = &self.tw_im[tw_off..tw_off + half_len];
            let mut b = 0usize;
            while b < n {
                for j in 0..half_len {
                    let u = b + j;
                    let v = u + half_len;
                    let wr = wr_slice[j];
                    let wi = wi_slice[j];
                    let rv = re[v];
                    let iv = im[v];
                    let tr = wr * rv - wi * iv;
                    let ti = wr * iv + wi * rv;
                    let ur = re[u];
                    let ui = im[u];
                    re[u] = ur + tr;
                    im[u] = ui + ti;
                    re[v] = ur - tr;
                    im[v] = ui - ti;
                }
                b += len;
            }
            tw_off += half_len;
            half_len = len;
        }
    }
}

pub struct FftBank {
    pub p128: Radix2Plan,
    pub p256: Radix2Plan,
    pub p512: Radix2Plan,
    pub p1024: Radix2Plan,
    pub p2048: Radix2Plan,
    pub p4096: Radix2Plan,
    pub p8192: Radix2Plan,
    pub p16384: Radix2Plan,
    pub hann_1s: [Vec<f64>; 5],
    pub hann_3s: [Vec<f64>; 5],
    pub bins_1s: [[HarmonicBinSpec; 10]; 5], // for N = 16384, 8192, 8192, 2048, 4096
    pub bins_3s: [[HarmonicBinSpec; 9]; 5],  // for N = 8192, 4096, 4096, 1024, 1024
}

fn make_hann(m: usize) -> Vec<f64> {
    let mut w = Vec::with_capacity(m);
    let denom = (m.saturating_sub(1)).max(1) as f64;
    for i in 0..m {
        w.push(0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos()));
    }
    w
}

impl FftBank {
    pub fn new() -> Self {
        Self {
            p128: Radix2Plan::new(128),
            p256: Radix2Plan::new(256),
            p512: Radix2Plan::new(512),
            p1024: Radix2Plan::new(1024),
            p2048: Radix2Plan::new(2048),
            p4096: Radix2Plan::new(4096),
            p8192: Radix2Plan::new(8192),
            p16384: Radix2Plan::new(16384),
            hann_1s: [
                make_hann(14220),
                make_hann(7200),
                make_hann(7020),
                make_hann(1800),
                make_hann(2520),
            ],
            hann_3s: [
                make_hann(4740),
                make_hann(2400),
                make_hann(2340),
                make_hann(600),
                make_hann(840),
            ],
            bins_1s: [
                build_harmonic_bins(16384, 1.0, &PHYS_PERIODS_1S),
                build_harmonic_bins(8192, 1.0, &PHYS_PERIODS_1S),
                build_harmonic_bins(8192, 1.0, &PHYS_PERIODS_1S),
                build_harmonic_bins(2048, 1.0, &PHYS_PERIODS_1S),
                build_harmonic_bins(4096, 1.0, &PHYS_PERIODS_1S),
            ],
            bins_3s: [
                build_harmonic_bins(8192, 3.0, &PHYS_PERIODS_3S),
                build_harmonic_bins(4096, 3.0, &PHYS_PERIODS_3S),
                build_harmonic_bins(4096, 3.0, &PHYS_PERIODS_3S),
                build_harmonic_bins(1024, 3.0, &PHYS_PERIODS_3S),
                build_harmonic_bins(1024, 3.0, &PHYS_PERIODS_3S),
            ],
        }
    }

    #[inline]
    pub fn plan_for(&self, n: usize) -> &Radix2Plan {
        match n {
            128 => &self.p128,
            256 => &self.p256,
            512 => &self.p512,
            1024 => &self.p1024,
            2048 => &self.p2048,
            4096 => &self.p4096,
            8192 => &self.p8192,
            16384 => &self.p16384,
            _ => unreachable!("unsupported FFT size {n}"),
        }
    }
}

pub struct FftScratch {
    pub re: Vec<f64>,
    pub im: Vec<f64>,
    pub pow_a: Vec<f64>,
    pub pow_b: Vec<f64>,
}

impl FftScratch {
    pub fn new() -> Self {
        Self {
            re: vec![0.0; 16384],
            im: vec![0.0; 16384],
            pow_a: vec![0.0; 8193],
            pow_b: vec![0.0; 8193],
        }
    }
}

#[derive(Clone, Copy)]
pub struct EventSpecOut {
    pub valid: bool,
    pub spec16: [f64; 16],
    pub spec16_inv_norm: f64,
    pub spec8: [f64; 8],
    pub slope: f64,
    pub slope_lo: f64,
    pub slope_hi: f64,
    pub slope_curv: f64,
    pub flatness: f64,
    pub centroid: f64,
    pub bw: f64,
    pub rolloff85: f64,
    pub low_hi_diff: f64,
}

impl EventSpecOut {
    pub const INVALID: Self = Self {
        valid: false,
        spec16: [0.0; 16],
        spec16_inv_norm: 0.0,
        spec8: [0.0; 8],
        slope: f64::NAN,
        slope_lo: f64::NAN,
        slope_hi: f64::NAN,
        slope_curv: f64::NAN,
        flatness: f64::NAN,
        centroid: f64::NAN,
        bw: f64::NAN,
        rolloff85: f64::NAN,
        low_hi_diff: f64::NAN,
    };
}

/// Adaptive 512/256/128-point radix-2 FFT on `u` sequence.
/// Single-pass `.ln()` computes flatness + full/low/high slopes simultaneously!
pub fn extract_event_spectrum(
    u: &[f64],
    bank: &FftBank,
    sc: &mut FftScratch,
) -> EventSpecOut {
    let l = u.len();
    if l < 8 {
        return EventSpecOut::INVALID;
    }
    let n = if l >= 384 {
        512
    } else if l >= 160 {
        256
    } else {
        128
    };
    let take = l.min(n);
    let mut sum = 0.0f64;
    for i in 0..take {
        sum += u[i];
    }
    let mean = sum / (take as f64);

    let re = &mut sc.re[..n];
    let im = &mut sc.im[..n];
    for i in 0..take {
        re[i] = u[i] - mean;
        im[i] = 0.0;
    }
    for i in take..n {
        re[i] = 0.0;
        im[i] = 0.0;
    }

    let plan = bank.plan_for(n);
    plan.fft_in_place(re, im);

    let half = plan.half;
    let low_end = plan.low_end;
    let mut p_tot = 0.0f64;
    let mut sum_ln = 0.0f64;
    let mut sl_full = 0.0f64;
    let mut sl_lo = 0.0f64;
    let mut sl_hi = 0.0f64;

    for k in 1..low_end {
        let p = re[k] * re[k] + im[k] * im[k];
        sc.pow_a[k] = p;
        p_tot += p;
        let lp = p.max(EPS_VAR).ln();
        sum_ln += lp;
        sl_full += plan.ols_full_ln[k - 1] * lp;
        sl_lo += plan.ols_low_ln[k - 1] * lp;
    }
    for k in low_end..half + 1 {
        let p = re[k] * re[k] + im[k] * im[k];
        sc.pow_a[k] = p;
        p_tot += p;
        let lp = p.max(EPS_VAR).ln();
        sum_ln += lp;
        sl_full += plan.ols_full_ln[k - 1] * lp;
        sl_hi += plan.ols_high_ln[k - low_end] * lp;
    }

    if p_tot <= EPS_VAR {
        let u16 = [1.0 / 16.0; 16];
        let u8 = [1.0 / 8.0; 8];
        return EventSpecOut {
            valid: true,
            spec16: u16,
            spec16_inv_norm: 4.0, // 1 / sqrt(1/16)
            spec8: u8,
            slope: 0.0,
            slope_lo: 0.0,
            slope_hi: 0.0,
            slope_curv: 0.0,
            flatness: 0.0,
            centroid: 0.5,
            bw: 0.288675,
            rolloff85: 0.85,
            low_hi_diff: 0.0,
        };
    }

    let (b16, b8) = match n {
        512 => (&BANDS16_512, &BANDS8_512),
        256 => (&BANDS16_256, &BANDS8_256),
        128 => (&BANDS16_128, &BANDS8_128),
        _ => unreachable!(),
    };

    let inv_tot = 1.0 / p_tot;
    let mut spec16 = [0.0f64; 16];
    let mut spec16_norm2 = 0.0f64;
    let mut low_half = 0.0f64;
    let mut high_half = 0.0f64;
    let mut cent = 0.0f64;
    for bi in 0..16 {
        let (lo, hi) = b16[bi];
        let mut s = 0.0f64;
        for k in lo..hi {
            s += sc.pow_a[k];
        }
        let v = s * inv_tot;
        spec16[bi] = v;
        spec16_norm2 += v * v;
        if bi < 8 {
            low_half += v;
        } else {
            high_half += v;
        }
        cent += ((bi as f64) / 15.0) * v;
    }
    let mut bw2 = 0.0f64;
    for bi in 0..16 {
        let d = (bi as f64) / 15.0 - cent;
        bw2 += d * d * spec16[bi];
    }

    let mut spec8 = [0.0f64; 8];
    for bi in 0..8 {
        let (lo, hi) = b8[bi];
        let mut s = 0.0f64;
        for k in lo..hi {
            s += sc.pow_a[k];
        }
        spec8[bi] = s * inv_tot;
    }

    let slope = -sl_full;
    let slope_lo = -sl_lo;
    let slope_hi = -sl_hi;

    let geo_mean = (sum_ln * plan.inv_half).exp();
    let arith_mean = p_tot * plan.inv_half;
    let flatness = (geo_mean / arith_mean).clamp(0.0, 1.0);

    let target85 = 0.85 * p_tot;
    let mut acc = 0.0f64;
    let mut roll_k = half;
    for k in 1..half + 1 {
        acc += sc.pow_a[k];
        if acc >= target85 {
            roll_k = k;
            break;
        }
    }
    let rolloff85 = (roll_k as f64) * plan.inv_half;
    let norm16 = spec16_norm2.sqrt();

    EventSpecOut {
        valid: true,
        spec16,
        spec16_inv_norm: if norm16 > EPS_VAR { 1.0 / norm16 } else { 0.0 },
        spec8,
        slope,
        slope_lo,
        slope_hi,
        slope_curv: slope_lo - slope_hi,
        flatness,
        centroid: cent,
        bw: bw2.sqrt(),
        rolloff85,
        low_hi_diff: low_half - high_half,
    }
}

/// Fast 128-pt segment spectrum for Module C `seg48`: computes ONLY `spec8` and `slope`!
/// Exact mathematical parity with `extract_event_spectrum(..., Some(128))`.
#[inline]
pub fn extract_seg_spec8_and_slope(
    u: &[f64],
    bank: &FftBank,
    sc: &mut FftScratch,
) -> ([f64; 8], f64) {
    let l = u.len();
    if l < 8 {
        return ([1.0 / 8.0; 8], f64::NAN);
    }
    let n = 128usize;
    let take = l.min(n);
    let mut sum = 0.0f64;
    for i in 0..take {
        sum += u[i];
    }
    let mean = sum / (take as f64);

    let re = &mut sc.re[..n];
    let im = &mut sc.im[..n];
    for i in 0..take {
        re[i] = u[i] - mean;
        im[i] = 0.0;
    }
    for i in take..n {
        re[i] = 0.0;
        im[i] = 0.0;
    }

    let plan = &bank.p128;
    plan.fft_in_place(re, im);

    let mut p_tot = 0.0f64;
    let mut sl_full = 0.0f64;
    for k in 1..65 {
        let p = re[k] * re[k] + im[k] * im[k];
        sc.pow_a[k] = p;
        p_tot += p;
        sl_full += plan.ols_full_ln[k - 1] * p.max(EPS_VAR).ln();
    }
    if p_tot <= EPS_VAR {
        return ([1.0 / 8.0; 8], 0.0);
    }
    let inv_tot = 1.0 / p_tot;
    let mut spec8 = [0.0f64; 8];
    for bi in 0..8 {
        let (lo, hi) = BANDS8_128[bi];
        let mut s = 0.0f64;
        for k in lo..hi {
            s += sc.pow_a[k];
        }
        spec8[bi] = s * inv_tot;
    }
    (spec8, -sl_full)
}

/// Fast paired real-to-power FFT: packs two real windowed series `a` and `b` of length `m`
/// into one complex radix-2 FFT of length `n >= m`.
pub fn fft_two_real_power(
    a: &[f64],
    b: &[f64],
    hann: &[f64],
    n: usize,
    bank: &FftBank,
    sc: &mut FftScratch,
) {
    let m = a.len();
    debug_assert_eq!(b.len(), m);
    debug_assert_eq!(hann.len(), m);

    let (mut sum_a, mut sum_b) = (0.0f64, 0.0f64);
    for i in 0..m {
        sum_a += a[i];
        sum_b += b[i];
    }
    let inv_m = 1.0 / (m as f64);
    let mean_a = sum_a * inv_m;
    let mean_b = sum_b * inv_m;

    let re = &mut sc.re[..n];
    let im = &mut sc.im[..n];
    for i in 0..m {
        let w = hann[i];
        re[i] = (a[i] - mean_a) * w;
        im[i] = (b[i] - mean_b) * w;
    }
    for i in m..n {
        re[i] = 0.0;
        im[i] = 0.0;
    }

    let plan = bank.plan_for(n);
    plan.fft_in_place(re, im);

    let half = plan.half;
    for k in 1..half {
        let nk = n - k;
        let zr_k = re[k];
        let zi_k = im[k];
        let zr_nk = re[nk];
        let zi_nk = im[nk];
        let ar = zr_k + zr_nk;
        let ai = zi_k - zi_nk;
        let br = zi_k + zi_nk;
        let bi = zr_nk - zr_k;
        sc.pow_a[k] = 0.25 * (ar * ar + ai * ai);
        sc.pow_b[k] = 0.25 * (br * br + bi * bi);
    }
    sc.pow_a[half] = re[half] * re[half];
    sc.pow_b[half] = im[half] * im[half];
}

#[derive(Clone, Copy)]
pub struct PhysHarmOut<const P: usize> {
    pub valid: bool,
    pub energy: [f64; P],
    pub snr: [f64; P],
    pub ratio_base: [f64; P],
    pub global: [f64; 8],
}

impl<const P: usize> PhysHarmOut<P> {
    pub const INVALID: Self = Self {
        valid: false,
        energy: [f64::NAN; P],
        snr: [f64::NAN; P],
        ratio_base: [f64::NAN; P],
        global: [f64::NAN; 8],
    };
}

/// Extract P characteristic physical clock harmonics using precomputed bin ranges and single-`ln` pass!
pub fn extract_phys_harmonics<const P: usize>(
    pow: &[f64],
    plan: &Radix2Plan,
    bins: &[HarmonicBinSpec; P],
    is_1s_grid: bool,
) -> PhysHarmOut<P> {
    let half = plan.half;
    let mut p_tot = 0.0f64;
    let mut sum_ln = 0.0f64;
    let mut sl = 0.0f64;
    let ols = &plan.ols_full_ln;
    for k in 1..half + 1 {
        let v = pow[k];
        p_tot += v;
        let lp = v.max(EPS_VAR).ln();
        sum_ln += lp;
        sl += ols[k - 1] * lp;
    }
    if p_tot <= EPS_VAR {
        return PhysHarmOut::INVALID;
    }

    let inv_tot = 1.0 / p_tot;
    let mean_pow = p_tot * plan.inv_half;
    let mut energy = [0.0f64; P];
    let mut snr = [0.0f64; P];

    for pi in 0..P {
        let sp = &bins[pi];
        let mut pk_sum = 0.0f64;
        for k in sp.pk_lo..sp.pk_hi {
            pk_sum += pow[k];
        }
        let pk_mean = pk_sum / sp.pk_cnt_f;

        let bg_mean = if sp.bg_cnt > 0 {
            let mut bg_sum = 0.0f64;
            for k in sp.bg_lo..sp.pk_lo {
                bg_sum += pow[k];
            }
            for k in sp.pk_hi..sp.bg_hi {
                bg_sum += pow[k];
            }
            bg_sum / sp.bg_cnt_f
        } else {
            mean_pow
        };

        energy[pi] = pk_sum * inv_tot;
        snr[pi] = ((pk_mean + 1e-18) / (bg_mean + 1e-18)).log10();
    }

    let mut ratio_base = [0.0f64; P];
    let inv_e0 = 1.0 / (energy[0] + 1e-12);
    for pi in 1..P {
        ratio_base[pi] = ((energy[pi] + 1e-12) * inv_e0).ln();
    }

    let mut h_sum = 0.0f64;
    let mut h_max = 0.0f64;
    for pi in 0..P {
        h_sum += energy[pi];
        if energy[pi] > h_max {
            h_max = energy[pi];
        }
    }
    let conc = h_sum.clamp(0.0, 1.0);
    let top_share = if h_sum > 1e-18 { h_max / h_sum } else { 0.0 };
    let mut hhi = 0.0f64;
    let mut ent = 0.0f64;
    if h_sum > 1e-18 {
        let inv_h = 1.0 / h_sum;
        for pi in 0..P {
            let p = energy[pi] * inv_h;
            hhi += p * p;
            if p > 1e-18 {
                ent -= p * p.log2();
            }
        }
    }

    let (short_e, long_e, mult3s) = if is_1s_grid {
        let s = energy[0] + energy[1] + energy[2] + energy[3];
        let l = energy[6] + energy[7] + energy[8] + energy[9];
        let m3 = energy[0] + energy[1] + energy[3] + energy[4] + energy[5];
        (s, l, m3)
    } else {
        let s = energy[0] + energy[1] + energy[2];
        let l = energy[5] + energy[6] + energy[7] + energy[8];
        let m3 = energy[0] + energy[2] + energy[3] + energy[4];
        (s, l, m3)
    };
    let short_vs_long = ((short_e + 1e-12) / (long_e + 1e-12)).ln();

    let phys_slope = -sl;
    let phys_flat = ((sum_ln * plan.inv_half).exp() / mean_pow).clamp(0.0, 1.0);

    PhysHarmOut {
        valid: true,
        energy,
        snr,
        ratio_base,
        global: [conc, top_share, hhi, ent.max(0.0), short_vs_long, mult3s, phys_slope, phys_flat],
    }
}
