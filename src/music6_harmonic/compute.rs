//! Per-Stock Feature Engine for Branch 6 (`branch6_motif_harmonic`):
//! Level 1–6 lossless optimizations:
//!   - Column-pruned AVX2 streaming CSV parsing (zero `Vec<TradeRecord>`/`Vec<MarketRecord>` alloc)
//!   - Zero per-stock heap allocations (all working buffers live in `WorkerScratch`)
//!   - Exact algebraic JSD (`0.5*H_p + 0.5*H_q - sum(m ln m)`), single-`ln` FFT slopes, unrolled FFT
//!   - Skip un-emitted window centroid/piece metrics
//!   - Exact O(10) rolling sorted median for `median_w10`
//!   - Direct write into `&mut [MaybeUninit<f32>]` output row (zero intermediate 500 MB copy!)

use super::corpus::{
    cos_sim_inv, half_neg_entropy, inv_norm, jsd_sim_fast, jsd_sim_tri27, l1_sim, normalize_prob,
    vec_norm, CorpusV2, EPS_VAR, N_CENTROIDS, N_REAL_GENRES, N_REAL_PIECES,
};
use super::fast_stream::{stream_parse_markets, stream_parse_trades, CompactMkt, CompactTrade};
use super::fft::{
    extract_event_spectrum, extract_phys_harmonics, extract_seg_spec8_and_slope,
    fft_two_real_power, EventSpecOut, FftBank, FftScratch, PhysHarmOut,
};
use super::schema::{
    DRIFTS_4, EVSPEC_XSTR, N_TRAJ, N_WINDOWS, PHYS_1S_XCH, PHYS_3S_XCH, PHYS_DRIFTS_4, TRI_XSTR,
    WINDOW_BOUNDS_US, WIN_3,
};
use crate::features_core;
use std::mem::MaybeUninit;

const SPAN_US: i64 = 14_220_000_000;
const ONSET_MERGE_US: i64 = 20_000;
const SMOOTH_W: usize = 10;
const MOTIF_THRESH: f64 = 0.35;

#[inline(always)]
fn clean_f32(v: f64) -> f32 {
    if v.is_finite() {
        let f = v as f32;
        if f.is_finite() {
            f
        } else {
            f32::NAN
        }
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn clean_f32_val(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn beat_state(u: f64) -> usize {
    if u < -MOTIF_THRESH {
        0 // S
    } else if u > MOTIF_THRESH {
        2 // L
    } else {
        1 // M
    }
}

pub struct StreamData {
    pub trades: Vec<CompactTrade>,
    pub markets: Vec<CompactMkt>,
    pub ts_txa: Vec<i64>,
    pub ts_txb: Vec<i64>,
    pub ts_txs: Vec<i64>,
    pub ts_txl: Vec<i64>,
    pub ts_obm: Vec<i64>,
    pub ts_obs: Vec<i64>,
    pub ts_obq: Vec<i64>,
    pub mk_mid: Vec<f64>,
    pub mk_relsp: Vec<f64>,
    pub mk_abssp: Vec<f64>,
    pub mk_ddepth5: Vec<f64>,
    pub mk_ofi: Vec<f64>,
    pub slot_mid: Vec<f64>,
    pub slot_sp: Vec<f64>,
    pub slot_dep: Vec<f64>,
    pub slot_ofi_sum: Vec<f64>,
    pub slot_has: Vec<bool>,
}

pub struct WorkBufs {
    pub fft_sc: FftScratch,
    pub fc_out16: Vec<f32>,
    pub fc_out32: Vec<f32>,
    pub dt_buf: Vec<f64>,
    pub u_buf: Vec<f64>,
    pub u_f32_buf: Vec<f32>,
    pub grid_1s: [Vec<f64>; 6],
    pub grid_3s: [Vec<f64>; 4],
    pub last_prc_1s: Vec<f64>,
    pub buy_raw_1s: Vec<f64>,
    pub sell_raw_1s: Vec<f64>,
    pub amt_raw_1s: Vec<f64>,
    pub tmp_u64: Vec<u64>,
    pub emit_buf: Vec<f32>,
    pub seg_onsets_t: Vec<i64>,
    pub seg_dv_t: Vec<i64>,
    pub seg_dv_side: Vec<u8>,
    pub seg_mid_step_t: Vec<i64>,
}

pub struct WorkerScratch {
    pub data: StreamData,
    pub work: WorkBufs,
    ev_cells: Vec<[EvSpecCell; N_WINDOWS]>,
    tri_cells: Vec<[TriCell; N_WINDOWS]>,
}

impl WorkerScratch {
    pub fn new() -> Self {
        Self {
            data: StreamData {
                trades: Vec::with_capacity(32768),
                markets: Vec::with_capacity(5000),
                ts_txa: Vec::with_capacity(16384),
                ts_txb: Vec::with_capacity(10240),
                ts_txs: Vec::with_capacity(10240),
                ts_txl: Vec::with_capacity(8192),
                ts_obm: Vec::with_capacity(2048),
                ts_obs: Vec::with_capacity(2048),
                ts_obq: Vec::with_capacity(2560),
                mk_mid: Vec::with_capacity(5000),
                mk_relsp: Vec::with_capacity(5000),
                mk_abssp: Vec::with_capacity(5000),
                mk_ddepth5: Vec::with_capacity(5000),
                mk_ofi: Vec::with_capacity(5000),
                slot_mid: vec![0.0; 4740],
                slot_sp: vec![0.0; 4740],
                slot_dep: vec![0.0; 4740],
                slot_ofi_sum: vec![0.0; 4740],
                slot_has: vec![false; 4740],
            },
            work: WorkBufs {
                fft_sc: FftScratch::new(),
                fc_out16: Vec::with_capacity(2200),
                fc_out32: Vec::with_capacity(2200),
                dt_buf: Vec::with_capacity(8192),
                u_buf: Vec::with_capacity(8192),
                u_f32_buf: Vec::with_capacity(512),
                grid_1s: [
                    vec![0.0; 14220],
                    vec![0.0; 14220],
                    vec![0.0; 14220],
                    vec![0.0; 14220],
                    vec![0.0; 14220],
                    vec![0.0; 14220],
                ],
                grid_3s: [
                    vec![0.0; 4740],
                    vec![0.0; 4740],
                    vec![0.0; 4740],
                    vec![0.0; 4740],
                ],
                last_prc_1s: vec![0.0; 14220],
                buy_raw_1s: vec![0.0; 14220],
                sell_raw_1s: vec![0.0; 14220],
                amt_raw_1s: vec![0.0; 14220],
                tmp_u64: Vec::with_capacity(16384),
                emit_buf: Vec::with_capacity(26000),
                seg_onsets_t: Vec::with_capacity(2048),
                seg_dv_t: Vec::with_capacity(2048),
                seg_dv_side: Vec::with_capacity(2048),
                seg_mid_step_t: Vec::with_capacity(512),
            },
            ev_cells: vec![[EvSpecCell::INVALID; N_WINDOWS]; 6],
            tri_cells: vec![[TriCell::INVALID; N_WINDOWS]; 6],
        }
    }
}

#[derive(Clone, Copy)]
struct EvSpecCell {
    valid: bool,
    phys: [f64; 9],
    spec16: [f64; 16],
    spec8: [f64; 8],
    j16: [f64; N_CENTROIDS],
    c16: [f64; N_CENTROIDS],
    l16: [f64; N_CENTROIDS],
    j8: [f64; N_CENTROIDS],
    prefs: [f64; N_REAL_GENRES],
    ctrls: [f64; 6],
    p32_agg: [f64; 5],
}

impl EvSpecCell {
    const INVALID: Self = Self {
        valid: false,
        phys: [f64::NAN; 9],
        spec16: [f64::NAN; 16],
        spec8: [f64::NAN; 8],
        j16: [f64::NAN; N_CENTROIDS],
        c16: [f64::NAN; N_CENTROIDS],
        l16: [f64::NAN; N_CENTROIDS],
        j8: [f64::NAN; N_CENTROIDS],
        prefs: [f64::NAN; N_REAL_GENRES],
        ctrls: [f64::NAN; 6],
        p32_agg: [f64::NAN; 5],
    };
}

#[derive(Clone, Copy)]
struct TriCell {
    valid: bool,
    tri27: [f64; 27],
    clusters: [f64; 10],
    info: [f64; 8],
    j27: [f64; N_CENTROIDS],
    tf27: [f64; N_CENTROIDS],
    c27: [f64; N_CENTROIDS],
    l27: [f64; N_CENTROIDS],
    tprefs: [f64; N_REAL_GENRES],
    jprefs: [f64; N_REAL_GENRES],
    hedges: [f64; 8],
    p32_agg: [f64; 5],
}

impl TriCell {
    const INVALID: Self = Self {
        valid: false,
        tri27: [f64::NAN; 27],
        clusters: [f64::NAN; 10],
        info: [f64::NAN; 8],
        j27: [f64::NAN; N_CENTROIDS],
        tf27: [f64::NAN; N_CENTROIDS],
        c27: [f64::NAN; N_CENTROIDS],
        l27: [f64::NAN; N_CENTROIDS],
        tprefs: [f64::NAN; N_REAL_GENRES],
        jprefs: [f64::NAN; N_REAL_GENRES],
        hedges: [f64::NAN; 8],
        p32_agg: [f64::NAN; 5],
    };
}

fn build_u_series(ts_us: &[i64], dt_buf: &mut Vec<f64>, u_buf: &mut Vec<f64>) -> usize {
    dt_buf.clear();
    u_buf.clear();
    if ts_us.len() <= SMOOTH_W + 1 {
        return 0;
    }
    for i in 1..ts_us.len() {
        let d = ts_us[i] - ts_us[i - 1];
        if d > 0 {
            dt_buf.push((d as f64) * 1e-6);
        }
    }
    let n = dt_buf.len();
    if n <= SMOOTH_W {
        return 0;
    }
    let mut win_sum = 0.0f64;
    for i in 0..SMOOTH_W {
        win_sum += dt_buf[i];
    }
    let inv_w = 1.0 / (SMOOTH_W as f64);
    for i in SMOOTH_W..n {
        let loc_m = win_sum * inv_w;
        if loc_m > EPS_VAR {
            u_buf.push((dt_buf[i] / loc_m).log2());
        }
        win_sum += dt_buf[i] - dt_buf[i - SMOOTH_W];
    }
    u_buf.len()
}

fn eval_evspec_cell(
    u: &[f64],
    bank: &FftBank,
    corpus: &CorpusV2,
    fft_sc: &mut FftScratch,
    need_c16_l16: bool,
    need_j8: bool,
    p32_jsd_out: Option<&mut [f64; N_REAL_PIECES]>,
    p32_cos_out: Option<&mut [f64; N_REAL_PIECES]>,
    p32_l1_out: Option<&mut [f64; N_REAL_PIECES]>,
) -> EvSpecCell {
    let sp: EventSpecOut = extract_event_spectrum(u, bank, fft_sc);
    if !sp.valid {
        return EvSpecCell::INVALID;
    }

    let sp16_hne = half_neg_entropy(&sp.spec16);
    let sp8_hne = if need_j8 {
        half_neg_entropy(&sp.spec8)
    } else {
        0.0
    };

    let mut j16 = [f64::NAN; N_CENTROIDS];
    let mut c16 = [f64::NAN; N_CENTROIDS];
    let mut l16 = [f64::NAN; N_CENTROIDS];
    let mut j8 = [f64::NAN; N_CENTROIDS];

    for c in 0..N_CENTROIDS {
        let ref_c = &corpus.centroids[c];
        j16[c] = jsd_sim_fast(&sp.spec16, sp16_hne, &ref_c.spec16, ref_c.spec16_hne);
        if need_c16_l16 {
            c16[c] = cos_sim_inv(&sp.spec16, sp.spec16_inv_norm, &ref_c.spec16, ref_c.spec16_inv_norm);
            l16[c] = l1_sim(&sp.spec16, &ref_c.spec16);
        }
        if need_j8 {
            j8[c] = jsd_sim_fast(&sp.spec8, sp8_hne, &ref_c.spec8, ref_c.spec8_hne);
        }
    }

    let mut real_sum = 0.0f64;
    let mut real_max = f64::NEG_INFINITY;
    for g in 0..N_REAL_GENRES {
        real_sum += j16[g];
        if j16[g] > real_max {
            real_max = j16[g];
        }
    }
    let real_mean = real_sum / (N_REAL_GENRES as f64);
    let mut prefs = [0.0f64; N_REAL_GENRES];
    for g in 0..N_REAL_GENRES {
        prefs[g] = j16[g] - real_mean;
    }
    let mut ctrl_max = f64::NEG_INFINITY;
    for c in N_REAL_GENRES..N_CENTROIDS {
        if j16[c] > ctrl_max {
            ctrl_max = j16[c];
        }
    }
    let ctrls = [
        real_mean,
        real_max,
        real_mean - ctrl_max,
        real_mean - j16[11],
        real_mean - j16[10],
        j16[10] - j16[11],
    ];

    let mut jsd_sum = 0.0f64;
    let mut jsd_sum2 = 0.0f64;
    let mut jsd_max = f64::NEG_INFINITY;
    let mut cos_sum = 0.0f64;
    let mut l1_sum = 0.0f64;
    let mut jsd_arr = [0.0f64; N_REAL_PIECES];
    let mut cos_arr = [0.0f64; N_REAL_PIECES];
    let mut l1_arr = [0.0f64; N_REAL_PIECES];
    let want_p32_arrs = p32_jsd_out.is_some();
    let want_l1_arr = p32_l1_out.is_some();

    for i in 0..N_REAL_PIECES {
        let rp = &corpus.real_pieces[i];
        let jv = jsd_sim_fast(&sp.spec16, sp16_hne, &rp.spec16, rp.spec16_hne);
        let cv = cos_sim_inv(&sp.spec16, sp.spec16_inv_norm, &rp.spec16, rp.spec16_inv_norm);
        let lv = l1_sim(&sp.spec16, &rp.spec16);
        if want_p32_arrs {
            jsd_arr[i] = jv;
            cos_arr[i] = cv;
        }
        if want_l1_arr {
            l1_arr[i] = lv;
        }
        jsd_sum += jv;
        jsd_sum2 += jv * jv;
        if jv > jsd_max {
            jsd_max = jv;
        }
        cos_sum += cv;
        l1_sum += lv;
    }
    if let Some(dst) = p32_jsd_out {
        *dst = jsd_arr;
    }
    if let Some(dst) = p32_cos_out {
        *dst = cos_arr;
    }
    if let Some(dst) = p32_l1_out {
        *dst = l1_arr;
    }
    let inv_p = 1.0 / (N_REAL_PIECES as f64);
    let jm = jsd_sum * inv_p;
    let jstd = (jsd_sum2 * inv_p - jm * jm).max(0.0).sqrt();

    EvSpecCell {
        valid: true,
        phys: [
            sp.slope,
            sp.slope_lo,
            sp.slope_hi,
            sp.slope_curv,
            sp.flatness,
            sp.centroid,
            sp.bw,
            sp.rolloff85,
            sp.low_hi_diff,
        ],
        spec16: sp.spec16,
        spec8: sp.spec8,
        j16,
        c16,
        l16,
        j8,
        prefs,
        ctrls,
        p32_agg: [jm, jsd_max, jstd, cos_sum * inv_p, l1_sum * inv_p],
    }
}

fn eval_tri_cell(
    u: &[f64],
    corpus: &CorpusV2,
    u_f32_buf: &mut Vec<f32>,
    need_c27_l27: bool,
    p32_jsd_out: Option<&mut [f64; N_REAL_PIECES]>,
    p32_tf_out: Option<&mut [f64; N_REAL_PIECES]>,
    p32_cos_out: Option<&mut [f64; N_REAL_PIECES]>,
    p32_l1_out: Option<&mut [f64; N_REAL_PIECES]>,
) -> TriCell {
    let l = u.len();
    if l < 3 {
        return TriCell::INVALID;
    }
    let mut cnt1 = [0u64; 3];
    let mut cnt2 = [0u64; 9];
    let mut cnt3 = [0u64; 27];

    let mut s0 = beat_state(u[0]);
    let mut s1 = beat_state(u[1]);
    cnt1[s0] += 1;
    cnt1[s1] += 1;
    cnt2[s0 * 3 + s1] += 1;
    for i in 2..l {
        let s2 = beat_state(u[i]);
        cnt1[s2] += 1;
        cnt2[s1 * 3 + s2] += 1;
        cnt3[s0 * 9 + s1 * 3 + s2] += 1;
        s0 = s1;
        s1 = s2;
    }

    let inv1 = 1.0 / (l as f64);
    let inv2 = 1.0 / ((l - 1) as f64);
    let inv3 = 1.0 / ((l - 2) as f64);

    let mut h_uni = 0.0f64;
    for k in 0..3 {
        let p = (cnt1[k] as f64) * inv1;
        if p > 1e-30 {
            h_uni -= p * p.log2();
        }
    }
    let mut h_bi = 0.0f64;
    for k in 0..9 {
        let p = (cnt2[k] as f64) * inv2;
        if p > 1e-30 {
            h_bi -= p * p.log2();
        }
    }
    let mut tri27 = [0.0f64; 27];
    let mut tri_hne_bins = [0.0f64; 27];
    let mut h_tri = 0.0f64;
    for k in 0..27 {
        let p = (cnt3[k] as f64) * inv3;
        tri27[k] = p;
        if p > 1e-30 {
            h_tri -= p * p.log2();
            tri_hne_bins[k] = 0.5 * p * p.ln();
        }
    }

    let h1_cond = (h_bi - h_uni).max(0.0);
    let h2_cond = (h_tri - h_bi).max(0.0);
    let pred_gain = h1_cond - h2_cond;

    let lz_u = if l >= 6 {
        u_f32_buf.clear();
        let take = l.min(512);
        for i in 0..take {
            u_f32_buf.push(u[i] as f32);
        }
        let v = features_core::lz_complexity_1d(u_f32_buf);
        if v.is_finite() {
            v as f64
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };
    let lz_ent_rat = if lz_u.is_finite() {
        lz_u / (h2_cond + 0.1)
    } else {
        f64::NAN
    };

    let knock = tri27[2] + tri27[0];
    let mech = tri27[13];
    let swing = tri27[20] + tri27[6];
    let ritard = tri27[5];
    let accel = tri27[21];
    let palin = tri27[0] + tri27[3] + tri27[6] + tri27[10] + tri27[13] + tri27[16] + tri27[20] + tri27[23] + tri27[26];
    let stop = tri27[8] + tri27[17];
    let dshort = tri27[1] + tri27[4];
    let clusters = [
        knock,
        mech,
        swing,
        ritard,
        accel,
        palin,
        stop,
        dshort,
        accel - ritard,
        swing - mech,
    ];

    let need_p32_cos = p32_cos_out.is_some();
    let tri_inv_norm = if need_c27_l27 || need_p32_cos {
        inv_norm(vec_norm(&tri27))
    } else {
        0.0
    };
    let mut tri_tf = [0.0f64; 27];
    for k in 0..27 {
        tri_tf[k] = tri27[k] * corpus.tri_idf[k];
    }
    let tri_tf_inv_norm = inv_norm(vec_norm(&tri_tf));

    let mut j27 = [f64::NAN; N_CENTROIDS];
    let mut tf27 = [f64::NAN; N_CENTROIDS];
    let mut c27 = [f64::NAN; N_CENTROIDS];
    let mut l27 = [f64::NAN; N_CENTROIDS];
    for c in 0..N_CENTROIDS {
        let rc = &corpus.centroids[c];
        j27[c] = jsd_sim_tri27(&tri27, &tri_hne_bins, &rc.tri27, &rc.tri27_hne_bins);
        tf27[c] = cos_sim_inv(&tri_tf, tri_tf_inv_norm, &rc.tri27_tfidf, rc.tri27_tfidf_inv_norm);
        if need_c27_l27 {
            c27[c] = cos_sim_inv(&tri27, tri_inv_norm, &rc.tri27, rc.tri27_inv_norm);
            l27[c] = l1_sim(&tri27, &rc.tri27);
        }
    }

    let mut j_real_sum = 0.0f64;
    let mut tf_real_sum = 0.0f64;
    for g in 0..N_REAL_GENRES {
        j_real_sum += j27[g];
        tf_real_sum += tf27[g];
    }
    let j_real_mean = j_real_sum / (N_REAL_GENRES as f64);
    let tf_real_mean = tf_real_sum / (N_REAL_GENRES as f64);

    let mut jprefs = [0.0f64; N_REAL_GENRES];
    let mut tprefs = [0.0f64; N_REAL_GENRES];
    for g in 0..N_REAL_GENRES {
        jprefs[g] = j27[g] - j_real_mean;
        tprefs[g] = tf27[g] - tf_real_mean;
    }

    let mut j_ctrl_max = f64::NEG_INFINITY;
    let mut tf_ctrl_max = f64::NEG_INFINITY;
    for c in N_REAL_GENRES..N_CENTROIDS {
        if j27[c] > j_ctrl_max {
            j_ctrl_max = j27[c];
        }
        if tf27[c] > tf_ctrl_max {
            tf_ctrl_max = tf27[c];
        }
    }
    let hedges = [
        j_real_mean,
        j_real_mean - j_ctrl_max,
        j_real_mean - j27[10],
        j_real_mean - j27[11],
        tf_real_mean,
        tf_real_mean - tf_ctrl_max,
        tprefs[3] - tprefs[0],
        tprefs[5] - tprefs[6],
    ];

    let mut p_jsd_sum = 0.0f64;
    let mut p_jsd_max = f64::NEG_INFINITY;
    let mut p_tf_sum = 0.0f64;
    let mut p_tf_max = f64::NEG_INFINITY;
    let mut p_l1_sum = 0.0f64;
    let mut arr_jsd = [0.0f64; N_REAL_PIECES];
    let mut arr_tf = [0.0f64; N_REAL_PIECES];
    let mut arr_cos = [0.0f64; N_REAL_PIECES];
    let mut arr_l1 = [0.0f64; N_REAL_PIECES];
    let want_jsd_tf = p32_jsd_out.is_some();
    let want_l1 = p32_l1_out.is_some();

    for i in 0..N_REAL_PIECES {
        let rp = &corpus.real_pieces[i];
        let jv = jsd_sim_tri27(&tri27, &tri_hne_bins, &rp.tri27, &rp.tri27_hne_bins);
        let tv = cos_sim_inv(&tri_tf, tri_tf_inv_norm, &rp.tri27_tfidf, rp.tri27_tfidf_inv_norm);
        let lv = l1_sim(&tri27, &rp.tri27);
        if want_jsd_tf {
            arr_jsd[i] = jv;
            arr_tf[i] = tv;
        }
        if need_p32_cos {
            arr_cos[i] = cos_sim_inv(&tri27, tri_inv_norm, &rp.tri27, rp.tri27_inv_norm);
        }
        if want_l1 {
            arr_l1[i] = lv;
        }
        p_jsd_sum += jv;
        if jv > p_jsd_max {
            p_jsd_max = jv;
        }
        p_tf_sum += tv;
        if tv > p_tf_max {
            p_tf_max = tv;
        }
        p_l1_sum += lv;
    }
    if let Some(dst) = p32_jsd_out {
        *dst = arr_jsd;
    }
    if let Some(dst) = p32_tf_out {
        *dst = arr_tf;
    }
    if let Some(dst) = p32_cos_out {
        *dst = arr_cos;
    }
    if let Some(dst) = p32_l1_out {
        *dst = arr_l1;
    }
    let inv_p = 1.0 / (N_REAL_PIECES as f64);

    TriCell {
        valid: true,
        tri27,
        clusters,
        info: [
            h_tri.max(0.0),
            h_bi.max(0.0),
            h_uni.max(0.0),
            h1_cond,
            h2_cond,
            pred_gain,
            lz_u,
            lz_ent_rat,
        ],
        j27,
        tf27,
        c27,
        l27,
        tprefs,
        jprefs,
        hedges,
        p32_agg: [p_jsd_sum * inv_p, p_jsd_max, p_tf_sum * inv_p, p_tf_max, p_l1_sum * inv_p],
    }
}

#[inline]
fn hist_16_u(u: &[f64]) -> [f64; 16] {
    let mut cnt = [0u64; 16];
    let inv_w = 16.0 / 6.0;
    for &v in u {
        let xc = v.clamp(-3.0, 3.0);
        let b = (((xc + 3.0) * inv_w).floor() as isize).clamp(0, 15) as usize;
        cnt[b] += 1;
    }
    let inv = 1.0 / (u.len().max(1) as f64);
    let mut out = [0.0f64; 16];
    for i in 0..16 {
        out[i] = (cnt[i] as f64) * inv;
    }
    out
}

#[inline]
fn hist_12_u(u: &[f64]) -> [f64; 12] {
    let mut cnt = [0u64; 12];
    let inv_w = 12.0 / 6.0;
    for &v in u {
        let xc = v.clamp(-3.0, 3.0);
        let b = (((xc + 3.0) * inv_w).floor() as isize).clamp(0, 11) as usize;
        cnt[b] += 1;
    }
    let inv = 1.0 / (u.len().max(1) as f64);
    let mut out = [0.0f64; 12];
    for i in 0..12 {
        out[i] = (cnt[i] as f64) * inv;
    }
    out
}

#[inline]
fn pearson_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let (mut sa, mut sb) = (0.0f64, 0.0f64);
    for i in 0..n {
        sa += a[i];
        sb += b[i];
    }
    let inv_n = 1.0 / (n as f64);
    let ma = sa * inv_n;
    let mb = sb * inv_n;
    let (mut cov, mut va, mut vb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va <= EPS_VAR || vb <= EPS_VAR {
        0.0
    } else {
        (cov / (va.sqrt() * vb.sqrt())).clamp(-1.0, 1.0)
    }
}

fn compute_segment_48(
    t_lo: i64,
    t_hi: i64,
    trades: &[CompactTrade],
    markets: &[CompactMkt],
    mk_mid: &[f64],
    mk_relsp: &[f64],
    mk_ofi: &[f64],
    mk_ddepth5: &[f64],
    big_thr: f64,
    day_tot_amt: f64,
    day_tot_cnt: f64,
    corpus: &CorpusV2,
    bank: &FftBank,
    work: &mut WorkBufs,
) -> [f32; N_TRAJ] {
    let mut row = [f32::NAN; N_TRAJ];
    let span = (t_hi - t_lo).max(1) as f64;
    let inv_span_32 = 32.0 / span;

    let n_tx = trades.len();
    let mut seg_amt = 0.0f64;
    let mut seg_buy_amt = 0.0f64;
    let mut seg_sell_amt = 0.0f64;
    let mut seg_big_amt = 0.0f64;
    let mut first_p = f64::NAN;
    let mut last_p = f64::NAN;
    let mut hi_p = f64::NEG_INFINITY;
    let mut lo_p = f64::INFINITY;

    let mut tx_bin_amt = [0.0f64; 32];
    let mut buy_bin = [0.0f64; 32];
    let mut sell_bin = [0.0f64; 32];

    work.seg_onsets_t.clear();
    work.seg_dv_t.clear();
    work.seg_dv_side.clear();

    let mut cl_t = i64::MIN;
    let mut cl_vb = 0.0f64;
    let mut cl_vs = 0.0f64;
    let mut has_cl = false;

    for i in 0..n_tx {
        let r = &trades[i];
        let t = r.rel_us;
        let tov = r.tov;
        seg_amt += tov;
        if r.flag == 66 {
            seg_buy_amt += tov;
        } else if r.flag == 83 {
            seg_sell_amt += tov;
        }
        if tov >= big_thr {
            seg_big_amt += tov;
        }
        if r.price > 0.0 {
            if first_p.is_nan() {
                first_p = r.price;
            }
            last_p = r.price;
            if r.price > hi_p {
                hi_p = r.price;
            }
            if r.price < lo_p {
                lo_p = r.price;
            }
        }
        let b = ((((t - t_lo) as f64) * inv_span_32).floor() as isize).clamp(0, 31) as usize;
        tx_bin_amt[b] += tov;
        if r.flag == 66 {
            buy_bin[b] += tov;
        } else if r.flag == 83 {
            sell_bin[b] += tov;
        }

        if !has_cl {
            has_cl = true;
            cl_t = t;
            cl_vb = if r.flag == 66 { tov } else { 0.0 };
            cl_vs = if r.flag == 83 { tov } else { 0.0 };
        } else if (t - cl_t) < ONSET_MERGE_US {
            if r.flag == 66 {
                cl_vb += tov;
            } else if r.flag == 83 {
                cl_vs += tov;
            }
        } else {
            work.seg_onsets_t.push(cl_t);
            if cl_vb > cl_vs {
                work.seg_dv_t.push(cl_t);
                work.seg_dv_side.push(0);
            } else if cl_vs > cl_vb {
                work.seg_dv_t.push(cl_t);
                work.seg_dv_side.push(1);
            }
            cl_t = t;
            cl_vb = if r.flag == 66 { tov } else { 0.0 };
            cl_vs = if r.flag == 83 { tov } else { 0.0 };
        }
    }
    if has_cl {
        work.seg_onsets_t.push(cl_t);
        if cl_vb > cl_vs {
            work.seg_dv_t.push(cl_t);
            work.seg_dv_side.push(0);
        } else if cl_vs > cl_vb {
            work.seg_dv_t.push(cl_t);
            work.seg_dv_side.push(1);
        }
    }

    row[40] = clean_f32(if day_tot_amt > EPS_VAR {
        seg_amt / day_tot_amt
    } else {
        0.0
    });
    row[41] = clean_f32(if day_tot_cnt > 0.0 {
        (n_tx as f64) / day_tot_cnt
    } else {
        0.0
    });
    if first_p.is_finite() && first_p > EPS_VAR && last_p.is_finite() && last_p > EPS_VAR {
        row[42] = clean_f32((last_p / first_p).ln());
        row[43] = clean_f32((hi_p - lo_p) / first_p);
    }
    row[44] = clean_f32((seg_buy_amt - seg_sell_amt) / (seg_buy_amt + seg_sell_amt + 1.0));
    row[45] = clean_f32(seg_big_amt / (seg_amt + 1.0));

    let l_u = build_u_series(&work.seg_onsets_t, &mut work.dt_buf, &mut work.u_buf);
    if l_u >= 4 {
        let n_dt = work.dt_buf.len();
        let mut sum_abs_u = 0.0f64;
        for i in 0..l_u {
            sum_abs_u += work.u_buf[i].abs();
        }
        let spvi = sum_abs_u / (l_u as f64);
        let h16 = hist_16_u(&work.u_buf);
        let h16_hne = half_neg_entropy(&h16);
        let ent = -2.0 * h16_hne * std::f64::consts::LOG2_E;

        // Exact O(10) rolling sorted median for median_w10 (100% bit-exact!)
        let mut sum_abs_um = 0.0f64;
        let mut med_cnt = 0usize;
        let mut sorted10 = [0.0f64; 10];
        sorted10.copy_from_slice(&work.dt_buf[0..10]);
        sorted10.sort_unstable_by(|a, b| a.total_cmp(b));
        for i in SMOOTH_W..n_dt {
            let med = 0.5 * (sorted10[4] + sorted10[5]);
            if med > EPS_VAR {
                sum_abs_um += (work.dt_buf[i] / med).log2().abs();
                med_cnt += 1;
            }
            if i + 1 < n_dt {
                let old = work.dt_buf[i - SMOOTH_W];
                let new_v = work.dt_buf[i];
                let mut pos = 0usize;
                while pos < 9 && sorted10[pos] != old {
                    pos += 1;
                }
                sorted10[pos] = new_v;
                while pos > 0 && sorted10[pos] < sorted10[pos - 1] {
                    sorted10.swap(pos, pos - 1);
                    pos -= 1;
                }
                while pos < 9 && sorted10[pos] > sorted10[pos + 1] {
                    sorted10.swap(pos, pos + 1);
                    pos += 1;
                }
            }
        }
        let mpvi = if med_cnt > 0 {
            sum_abs_um / (med_cnt as f64)
        } else {
            spvi
        };

        let mut npvi_s = 0.0f64;
        for i in 1..n_dt {
            let a = work.dt_buf[i - 1];
            let b = work.dt_buf[i];
            npvi_s += 200.0 * (b - a).abs() / (a + b + EPS_VAR);
        }
        let npvi = npvi_s / ((n_dt - 1).max(1) as f64);

        let mut m9 = [0.0f64; 9];
        let mut prev_st = beat_state(work.u_buf[0]);
        for i in 1..l_u {
            let cur_st = beat_state(work.u_buf[i]);
            m9[prev_st * 3 + cur_st] += 1.0;
            prev_st = cur_st;
        }
        let m9 = normalize_prob(m9);
        let m9_hne = half_neg_entropy(&m9);

        let (spec8, tx_slope) = extract_seg_spec8_and_slope(&work.u_buf, bank, &mut work.fft_sc);
        let spec8_hne = half_neg_entropy(&spec8);

        row[20] = clean_f32(spvi);
        row[21] = clean_f32(mpvi);
        row[22] = clean_f32(ent.max(0.0));
        row[23] = clean_f32(npvi);
        row[24] = clean_f32(tx_slope);

        let mut g_sum = 0.0f64;
        let mut g_sims = [0.0f64; N_CENTROIDS];
        for c in 0..N_CENTROIDS {
            let rc = &corpus.centroids[c];
            let s1 = jsd_sim_fast(&h16, h16_hne, &rc.smooth16, rc.smooth16_hne);
            let s2 = jsd_sim_fast(&m9, m9_hne, &rc.motif9, rc.motif9_hne);
            let s3 = jsd_sim_fast(&spec8, spec8_hne, &rc.spec8, rc.spec8_hne);
            let sim = (s1 + s2 + s3) / 3.0;
            g_sims[c] = sim;
            row[c] = clean_f32(sim);
            if c < N_REAL_GENRES {
                g_sum += sim;
            }
        }
        let g_mean = g_sum / (N_REAL_GENRES as f64);
        for g in 0..N_REAL_GENRES {
            row[32 + g] = clean_f32(g_sims[g] - g_mean);
        }
    }

    if work.seg_dv_side.len() >= 8 {
        let q = work.seg_dv_side.len();
        let mut jt = [0.0f64; 4];
        let mut cnt_a = 0usize;
        for i in 0..q {
            if work.seg_dv_side[i] == 0 {
                cnt_a += 1;
            }
            if i > 0 {
                jt[(work.seg_dv_side[i - 1] as usize) * 2 + (work.seg_dv_side[i] as usize)] += 1.0;
            }
        }
        let jt4 = normalize_prob(jt);
        let jt4_hne = half_neg_entropy(&jt4);
        let pa = (cnt_a as f64) / (q as f64);
        let pb = 1.0 - pa;
        let sw = jt4[1] + jt4[2];
        let alt = if 2.0 * pa * pb > 1e-9 {
            sw / (2.0 * pa * pb)
        } else {
            0.0
        };
        row[25] = clean_f32(alt);

        work.dt_buf.clear();
        for i in 1..q {
            let d = work.seg_dv_t[i] - work.seg_dv_t[i - 1];
            if d > 0 {
                work.dt_buf.push((d as f64) * 1e-6);
            }
        }
        let cgap12 = if work.dt_buf.len() >= 7 {
            work.u_buf.clear();
            let mut ws = 0.0f64;
            for i in 0..5 {
                ws += work.dt_buf[i];
            }
            for i in 5..work.dt_buf.len() {
                let m5 = ws * 0.2;
                if m5 > EPS_VAR {
                    work.u_buf.push((work.dt_buf[i] / m5).log2());
                }
                ws += work.dt_buf[i] - work.dt_buf[i - 5];
            }
            if !work.u_buf.is_empty() {
                hist_12_u(&work.u_buf)
            } else {
                [1.0 / 12.0; 12]
            }
        } else {
            [1.0 / 12.0; 12]
        };
        let cgap12_hne = half_neg_entropy(&cgap12);

        let mut xcorr17 = [0.0f64; 17];
        for lag_i in 0..17 {
            let lag = (lag_i as isize) - 8;
            xcorr17[lag_i] = if lag >= 0 {
                let d = lag as usize;
                pearson_slice(&buy_bin[0..32 - d], &sell_bin[d..32])
            } else {
                let d = (-lag) as usize;
                pearson_slice(&buy_bin[d..32], &sell_bin[0..32 - d])
            };
        }
        let xcorr_inv_norm = inv_norm(vec_norm(&xcorr17));

        for g in 0..N_REAL_GENRES {
            let rc = &corpus.centroids[g];
            let s1 = jsd_sim_fast(&jt4, jt4_hne, &rc.joint4, rc.joint4_hne);
            let s2 = jsd_sim_fast(&cgap12, cgap12_hne, &rc.cgap12, rc.cgap12_hne);
            let s3 = 0.5 * (1.0 + cos_sim_inv(&xcorr17, xcorr_inv_norm, &rc.xcorr17, rc.xcorr17_inv_norm));
            row[12 + g] = clean_f32((s1 + s2 + s3) / 3.0);
        }
    }

    let n_mk = markets.len();
    if n_mk >= 4 {
        work.seg_mid_step_t.clear();
        let mut ob_bin_dchg = [0.0f64; 32];
        let mut sp_sum = 0.0f64;
        let mut sp_sum2 = 0.0f64;
        let mut ofi_abs_sum = 0.0f64;
        let mut ob_sw = 0usize;
        let mut ob_pos = 0usize;
        let mut ob_neg = 0usize;
        let mut prev_sign = 0i8;
        let mut prev_mid = mk_mid[0];

        for i in 0..n_mk {
            let t = markets[i].rel_us;
            let sp = mk_relsp[i];
            let ofi = mk_ofi[i];
            sp_sum += sp;
            sp_sum2 += sp * sp;
            ofi_abs_sum += ofi.abs();
            if i > 0 && (mk_mid[i] - prev_mid).abs() > 1e-9 {
                work.seg_mid_step_t.push(t);
            }
            prev_mid = mk_mid[i];
            let sgn = if ofi > 1e-9 {
                1i8
            } else if ofi < -1e-9 {
                -1i8
            } else {
                0i8
            };
            if sgn != 0 {
                if sgn > 0 {
                    ob_pos += 1;
                } else {
                    ob_neg += 1;
                }
                if prev_sign != 0 && sgn != prev_sign {
                    ob_sw += 1;
                }
                prev_sign = sgn;
            }
            let b = ((((t - t_lo) as f64) * inv_span_32).floor() as isize).clamp(0, 31) as usize;
            ob_bin_dchg[b] += mk_ddepth5[i];
        }

        let inv_mk = 1.0 / (n_mk as f64);
        let sp_mean = sp_sum * inv_mk;
        let sp_std = (sp_sum2 * inv_mk - sp_mean * sp_mean).max(0.0).sqrt();
        let ob_tot_dir = ob_pos + ob_neg;
        let ob_alt = if ob_tot_dir >= 4 && ob_pos > 0 && ob_neg > 0 {
            let pa = (ob_pos as f64) / (ob_tot_dir as f64);
            let pb = 1.0 - pa;
            let sw_rate = (ob_sw as f64) / ((ob_tot_dir - 1) as f64);
            sw_rate / (2.0 * pa * pb)
        } else {
            0.0
        };

        row[28] = clean_f32(ob_alt);
        row[29] = clean_f32(sp_mean);
        row[30] = clean_f32(sp_std);
        row[31] = clean_f32(ofi_abs_sum * inv_mk);
        row[46] = clean_f32((work.seg_mid_step_t.len() as f64) * inv_mk);

        if work.seg_mid_step_t.len() >= 5 {
            work.dt_buf.clear();
            let mut dt_sum = 0.0f64;
            for i in 1..work.seg_mid_step_t.len() {
                let d = work.seg_mid_step_t[i] - work.seg_mid_step_t[i - 1];
                if d > 0 {
                    let df = (d as f64) * 1e-6;
                    work.dt_buf.push(df);
                    dt_sum += df;
                }
            }
            if work.dt_buf.len() >= 4 && dt_sum > EPS_VAR {
                let m_dt = dt_sum / (work.dt_buf.len() as f64);
                let inv_m_dt = 1.0 / m_dt;
                let mut abs_sum = 0.0f64;
                let mut cnt8 = [0u64; 8];
                let inv_w8 = 8.0 / 6.0;
                for &d in &work.dt_buf {
                    let u = (d * inv_m_dt).log2();
                    abs_sum += u.abs();
                    let b = (((u.clamp(-3.0, 3.0) + 3.0) * inv_w8).floor() as isize).clamp(0, 7) as usize;
                    cnt8[b] += 1;
                }
                let inv_d = 1.0 / (work.dt_buf.len() as f64);
                let mut h8 = 0.0f64;
                for k in 0..8 {
                    let p = (cnt8[k] as f64) * inv_d;
                    if p > 1e-30 {
                        h8 -= p * p.log2();
                    }
                }
                row[26] = clean_f32(abs_sum * inv_d);
                row[27] = clean_f32(h8.max(0.0));
            }
        }

        let mut a32 = [0.0f64; 32];
        let mut b32 = [0.0f64; 32];
        for k in 0..32 {
            a32[k] = tx_bin_amt[k].ln_1p();
            b32[k] = ob_bin_dchg[k].ln_1p();
        }
        row[47] = clean_f32(pearson_slice(&a32, &b32));
    }

    row
}

fn col_pos_features(col: &[f32]) -> [f32; 4] {
    let n = col.len();
    let half = n / 2;
    let mut first_v = f32::NAN;
    let mut last_v = f32::NAN;
    let (mut am_s, mut am_n) = (0.0f64, 0usize);
    let (mut pm_s, mut pm_n) = (0.0f64, 0usize);
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = usize::MAX;
    let mut worst_v = f32::INFINITY;
    let mut worst_i = usize::MAX;

    for i in 0..n {
        let v = col[i];
        if v.is_finite() {
            if first_v.is_nan() {
                first_v = v;
            }
            last_v = v;
            if i < half {
                am_s += v as f64;
                am_n += 1;
            } else {
                pm_s += v as f64;
                pm_n += 1;
            }
            if v > best_v {
                best_v = v;
                best_i = i;
            }
            if v < worst_v {
                worst_v = v;
                worst_i = i;
            }
        }
    }
    let fl_diff = if first_v.is_finite() && last_v.is_finite() && (am_n + pm_n) >= 2 {
        clean_f32_val(last_v - first_v)
    } else {
        f32::NAN
    };
    let ampm_diff = if am_n > 0 && pm_n > 0 {
        clean_f32(pm_s / (pm_n as f64) - am_s / (am_n as f64))
    } else {
        f32::NAN
    };
    let denom = (n.saturating_sub(1)).max(1) as f64;
    let peak_pos = if best_i != usize::MAX && (am_n + pm_n) >= 2 {
        clean_f32((best_i as f64) / denom)
    } else {
        f32::NAN
    };
    let trough_pos = if worst_i != usize::MAX && (am_n + pm_n) >= 2 {
        clean_f32((worst_i as f64) / denom)
    } else {
        f32::NAN
    };
    [fl_diff, ampm_diff, peak_pos, trough_pos]
}

fn mask_sparse_fc_cols(col_major: &[f32], n_rows: usize, min_valid: usize, fc_out: &mut [f32]) {
    let n_pairs = N_TRAJ * (N_TRAJ - 1) / 2;
    let off_corr = 18 * N_TRAJ;
    let off_lz = off_corr + n_pairs;
    let off_ent = off_lz + N_TRAJ;
    let off_maxr = off_ent + N_TRAJ;
    for j in 0..N_TRAJ {
        let col = &col_major[j * n_rows..(j + 1) * n_rows];
        let mut cnt = 0usize;
        for &v in col {
            if v.is_finite() {
                cnt += 1;
            }
        }
        if cnt < min_valid {
            for g in [13usize, 14, 15] {
                fc_out[g * N_TRAJ + j] = f32::NAN;
            }
            fc_out[off_lz + j] = f32::NAN;
            fc_out[off_ent + j] = f32::NAN;
            fc_out[off_maxr + j] = f32::NAN;
        }
    }
    for v in fc_out.iter_mut() {
        if !v.is_finite() {
            *v = f32::NAN;
        }
    }
}

/// Computes stock base factors directly into `out_row[..n_base_expected]` (`MaybeUninit<f32>`),
/// eliminating intermediate per-stock Vec allocation and 500 MB matrix copy!
/// Returns `daily_turnover`.
pub fn compute_stock_into_uninit(
    code: &str,
    date: i64,
    corpus: &CorpusV2,
    bank: &FftBank,
    out_row: &mut [MaybeUninit<f32>],
    sc: &mut WorkerScratch,
) -> f64 {
    let data = &mut sc.data;
    let work = &mut sc.work;
    let ev_cells = sc.ev_cells.as_mut_slice();
    let tri_cells = sc.tri_cells.as_mut_slice();

    // ========================================================================
    // Phase 1: Column-pruned streaming CSV load + prep + seg48
    // ========================================================================
    stream_parse_trades(code, date, &mut data.trades);
    stream_parse_markets(code, date, &mut data.markets);

    let n_tx = data.trades.len();
    let n_mk = data.markets.len();

    work.tmp_u64.clear();
    let mut daily_turnover = 0.0f64;
    for r in &data.trades {
        daily_turnover += r.tov;
        work.tmp_u64.push(r.tov.to_bits());
    }
    let big_thr = if work.tmp_u64.len() >= 4 {
        let p75_idx = ((work.tmp_u64.len() - 1) * 3) / 4;
        work.tmp_u64.select_nth_unstable(p75_idx);
        f64::from_bits(work.tmp_u64[p75_idx])
    } else {
        f64::INFINITY
    };

    data.ts_txa.clear();
    data.ts_txb.clear();
    data.ts_txs.clear();
    data.ts_txl.clear();
    for c in 0..6 {
        work.grid_1s[c].fill(0.0);
    }
    work.last_prc_1s.fill(0.0);
    work.buy_raw_1s.fill(0.0);
    work.sell_raw_1s.fill(0.0);
    work.amt_raw_1s.fill(0.0);

    let mut last_a = i64::MIN;
    let mut last_b = i64::MIN;
    let mut last_s = i64::MIN;
    let mut last_l = i64::MIN;
    let mut cur_sec = 0usize;
    let mut next_sec_us = 1_000_000i64;

    for r in &data.trades {
        let t = r.rel_us;
        let tov = r.tov;
        if data.ts_txa.is_empty() || (t - last_a) >= ONSET_MERGE_US {
            data.ts_txa.push(t);
            last_a = t;
        }
        if r.flag == 66 {
            if data.ts_txb.is_empty() || (t - last_b) >= ONSET_MERGE_US {
                data.ts_txb.push(t);
                last_b = t;
            }
        } else if r.flag == 83 {
            if data.ts_txs.is_empty() || (t - last_s) >= ONSET_MERGE_US {
                data.ts_txs.push(t);
                last_s = t;
            }
        }
        if tov >= big_thr {
            if data.ts_txl.is_empty() || (t - last_l) >= ONSET_MERGE_US {
                data.ts_txl.push(t);
                last_l = t;
            }
        }
        if t >= next_sec_us {
            if t < next_sec_us + 1_000_000 {
                cur_sec += 1;
            } else {
                cur_sec = ((t as u64) / 1_000_000).min(14_219) as usize;
            }
            next_sec_us = if cur_sec < 14_219 {
                ((cur_sec + 1) as i64) * 1_000_000
            } else {
                i64::MAX
            };
        }
        let sec = cur_sec;
        work.grid_1s[0][sec] += 1.0;
        work.amt_raw_1s[sec] += tov;
        if r.flag == 66 {
            work.buy_raw_1s[sec] += tov;
        } else if r.flag == 83 {
            work.sell_raw_1s[sec] += tov;
        }
        work.last_prc_1s[sec] = r.price;
    }

    let mut cur_p = 0.0f64;
    for sec in 0..14_220 {
        let a_raw = work.amt_raw_1s[sec];
        let b_raw = work.buy_raw_1s[sec];
        let s_raw = work.sell_raw_1s[sec];
        work.grid_1s[1][sec] = if a_raw > 0.0 { a_raw.ln_1p() } else { 0.0 };
        work.grid_1s[2][sec] = if b_raw > 0.0 { b_raw.ln_1p() } else { 0.0 };
        work.grid_1s[3][sec] = if s_raw > 0.0 { s_raw.ln_1p() } else { 0.0 };
        work.grid_1s[4][sec] = if (b_raw + s_raw) > EPS_VAR {
            (b_raw - s_raw) / (b_raw + s_raw + 1.0)
        } else {
            0.0
        };
        let p = work.last_prc_1s[sec];
        if p > 0.0 {
            if cur_p > 0.0 {
                work.grid_1s[5][sec] = (p / cur_p).ln().abs();
            }
            cur_p = p;
        }
    }

    data.mk_mid.clear();
    data.mk_relsp.clear();
    data.mk_abssp.clear();
    data.mk_ddepth5.clear();
    data.mk_ofi.clear();
    data.ts_obm.clear();
    data.ts_obs.clear();
    data.ts_obq.clear();

    for c in 0..4 {
        work.grid_3s[c].fill(0.0);
    }

    if n_mk > 0 {
        data.slot_mid.fill(0.0);
        data.slot_sp.fill(0.0);
        data.slot_dep.fill(0.0);
        data.slot_ofi_sum.fill(0.0);
        data.slot_has.fill(false);

        work.tmp_u64.clear();
        let mut cur_slot = 0usize;
        let mut next_slot_us = 3_000_000i64;
        for i in 0..n_mk {
            let m = &data.markets[i];
            let t = m.rel_us;
            let a1 = m.ask_prc1;
            let b1 = m.bid_prc1;
            let mid = 0.5 * (a1 + b1);
            let asp = (a1 - b1).max(0.0);
            let rsp = if mid > EPS_VAR { asp / mid } else { 0.0 };
            let d5 = m.depth5;
            let (dd5, ofi) = if i == 0 {
                (0.0, 0.0)
            } else {
                let pm = &data.markets[i - 1];
                let dd = (d5 - pm.depth5).abs();
                let db = if b1 > pm.bid_prc1 + 1e-9 {
                    m.bid_vol1
                } else if b1 < pm.bid_prc1 - 1e-9 {
                    -pm.bid_vol1
                } else {
                    m.bid_vol1 - pm.bid_vol1
                };
                let da = if a1 < pm.ask_prc1 - 1e-9 {
                    m.ask_vol1
                } else if a1 > pm.ask_prc1 + 1e-9 {
                    -pm.ask_vol1
                } else {
                    m.ask_vol1 - pm.ask_vol1
                };
                let denom = m.bid_vol1 + m.ask_vol1 + pm.bid_vol1 + pm.ask_vol1 + 1.0;
                (dd, (db - da) / denom)
            };

            data.mk_mid.push(mid);
            data.mk_relsp.push(rsp);
            data.mk_abssp.push(asp);
            data.mk_ddepth5.push(dd5);
            data.mk_ofi.push(ofi);

            if i > 0 {
                work.tmp_u64.push(dd5.to_bits());
                if (mid - data.mk_mid[i - 1]).abs() > 1e-9 {
                    if data.ts_obm.last().copied().unwrap_or(i64::MIN) < t {
                        data.ts_obm.push(t);
                    }
                }
                if (rsp > data.mk_relsp[i - 1] + 1e-9)
                    || ((asp - data.mk_abssp[i - 1]).abs() > 1e-9)
                {
                    if data.ts_obs.last().copied().unwrap_or(i64::MIN) < t {
                        data.ts_obs.push(t);
                    }
                }
            }

            if t >= next_slot_us {
                if t < next_slot_us + 3_000_000 {
                    cur_slot += 1;
                } else {
                    cur_slot = ((t as u64) / 3_000_000).min(4739) as usize;
                }
                next_slot_us = if cur_slot < 4739 {
                    ((cur_slot + 1) as i64) * 3_000_000
                } else {
                    i64::MAX
                };
            }
            let slot = cur_slot;
            data.slot_mid[slot] = mid;
            data.slot_sp[slot] = rsp;
            data.slot_dep[slot] = d5;
            data.slot_ofi_sum[slot] += ofi;
            data.slot_has[slot] = true;
        }

        if work.tmp_u64.len() >= 10 {
            let p60_idx = ((work.tmp_u64.len() * 60) / 100).min(work.tmp_u64.len() - 1);
            work.tmp_u64.select_nth_unstable(p60_idx);
            let d5_thr = f64::from_bits(work.tmp_u64[p60_idx]);
            for i in 1..n_mk {
                if data.mk_ddepth5[i] > d5_thr {
                    let t = data.markets[i].rel_us;
                    if data.ts_obq.last().copied().unwrap_or(i64::MIN) < t {
                        data.ts_obq.push(t);
                    }
                }
            }
        }

        let mut prev_m = 0.0f64;
        let mut prev_sp = 0.0f64;
        let mut prev_d_ln1p = 0.0f64;
        for slot in 0..4740 {
            if data.slot_has[slot] {
                let m = data.slot_mid[slot];
                let sp = data.slot_sp[slot];
                let d_ln1p = data.slot_dep[slot].ln_1p();
                if prev_m > EPS_VAR {
                    work.grid_3s[0][slot] = (m - prev_m).abs() / prev_m;
                    work.grid_3s[2][slot] = (d_ln1p - prev_d_ln1p).abs();
                }
                work.grid_3s[1][slot] = sp;
                work.grid_3s[3][slot] = data.slot_ofi_sum[slot];
                prev_m = m;
                prev_sp = sp;
                prev_d_ln1p = d_ln1p;
            } else {
                work.grid_3s[1][slot] = prev_sp;
            }
        }
    }

    let mut mat32_cm = [f32::NAN; 32 * N_TRAJ];
    let mut mat16_cm = [f32::NAN; 16 * N_TRAJ];
    let day_tot_cnt = n_tx as f64;

    let mut b_tx_idx = [0usize; 33];
    let mut b_mk_idx = [0usize; 33];
    for b in 0..33 {
        let bound = (b as i64) * SPAN_US / 32;
        b_tx_idx[b] = data.trades.partition_point(|r| r.rel_us < bound);
        b_mk_idx[b] = data.markets.partition_point(|m| m.rel_us < bound);
    }
    b_tx_idx[32] = n_tx;
    b_mk_idx[32] = n_mk;

    for b in 0..32 {
        let t_lo = (b as i64) * SPAN_US / 32;
        let t_hi = ((b + 1) as i64) * SPAN_US / 32;
        let tl = b_tx_idx[b];
        let tr = b_tx_idx[b + 1];
        let ml = b_mk_idx[b];
        let mr = b_mk_idx[b + 1];
        let row = compute_segment_48(
            t_lo,
            t_hi,
            &data.trades[tl..tr],
            &data.markets[ml..mr],
            &data.mk_mid[ml..mr],
            &data.mk_relsp[ml..mr],
            &data.mk_ofi[ml..mr],
            &data.mk_ddepth5[ml..mr],
            big_thr,
            daily_turnover,
            day_tot_cnt,
            corpus,
            bank,
            work,
        );
        for c in 0..N_TRAJ {
            mat32_cm[c * 32 + b] = row[c];
        }
    }

    for m in 0..16 {
        let t_lo = (m as i64) * SPAN_US / 16;
        let t_hi = ((m + 1) as i64) * SPAN_US / 16;
        let tl = b_tx_idx[2 * m];
        let tr = b_tx_idx[2 * m + 2];
        let ml = b_mk_idx[2 * m];
        let mr = b_mk_idx[2 * m + 2];
        let row = compute_segment_48(
            t_lo,
            t_hi,
            &data.trades[tl..tr],
            &data.markets[ml..mr],
            &data.mk_mid[ml..mr],
            &data.mk_relsp[ml..mr],
            &data.mk_ofi[ml..mr],
            &data.mk_ddepth5[ml..mr],
            big_thr,
            daily_turnover,
            day_tot_cnt,
            corpus,
            bank,
            work,
        );
        for c in 0..N_TRAJ {
            mat16_cm[c * 16 + m] = row[c];
        }
    }

    data.trades.clear();
    data.markets.clear();

    // ========================================================================
    // Phase 2: Modules A1 & B (skip un-emitted window centroid/piece metrics)
    // ========================================================================
    let streams_a: [&[i64]; 6] = [
        &data.ts_txa,
        &data.ts_txb,
        &data.ts_txs,
        &data.ts_txl,
        &data.ts_obm,
        &data.ts_obq,
    ];
    let streams_b: [&[i64]; 6] = [
        &data.ts_txa,
        &data.ts_txb,
        &data.ts_txs,
        &data.ts_txl,
        &data.ts_obm,
        &data.ts_obs,
    ];

    for row in ev_cells.iter_mut() {
        row.fill(EvSpecCell::INVALID);
    }
    let mut ev_full_pjsd = [[f64::NAN; N_REAL_PIECES]; 6];
    let mut ev_full_pcos = [[f64::NAN; N_REAL_PIECES]; 6];
    let mut ev_full_pl1_txa = [f64::NAN; N_REAL_PIECES];
    let mut ev_full_pl1_obm = [f64::NAN; N_REAL_PIECES];

    for row in tri_cells.iter_mut() {
        row.fill(TriCell::INVALID);
    }
    let mut tri_full_pjsd = [[f64::NAN; N_REAL_PIECES]; 6];
    let mut tri_full_ptf = [[f64::NAN; N_REAL_PIECES]; 6];
    let mut tri_full_pcos_txa = [f64::NAN; N_REAL_PIECES];
    let mut tri_full_pl1_txa = [f64::NAN; N_REAL_PIECES];
    let mut tri_full_pcos_obm = [f64::NAN; N_REAL_PIECES];
    let mut tri_full_pl1_obm = [f64::NAN; N_REAL_PIECES];

    for s_idx in 0..5 {
        let ts = streams_a[s_idx];
        for w_idx in 0..N_WINDOWS {
            let (lo, hi) = WINDOW_BOUNDS_US[w_idx];
            let il = ts.partition_point(|&t| t < lo);
            let ir = ts.partition_point(|&t| t < hi);
            let l_u = build_u_series(&ts[il..ir], &mut work.dt_buf, &mut work.u_buf);
            let in_fap = matches!(w_idx, 0 | 1 | 2);
            let in_w5 = matches!(w_idx, 0 | 1 | 2 | 4 | 12);
            if l_u >= 8 {
                let p_l1 = if w_idx == 0 && s_idx == 0 {
                    Some(&mut ev_full_pl1_txa)
                } else if w_idx == 0 && s_idx == 4 {
                    Some(&mut ev_full_pl1_obm)
                } else {
                    None
                };
                ev_cells[s_idx][w_idx] = if w_idx == 0 {
                    eval_evspec_cell(
                        &work.u_buf,
                        bank,
                        corpus,
                        &mut work.fft_sc,
                        true,
                        true,
                        Some(&mut ev_full_pjsd[s_idx]),
                        Some(&mut ev_full_pcos[s_idx]),
                        p_l1,
                    )
                } else {
                    eval_evspec_cell(
                        &work.u_buf,
                        bank,
                        corpus,
                        &mut work.fft_sc,
                        in_fap,
                        in_w5,
                        None,
                        None,
                        None,
                    )
                };
            }
            if l_u >= 3 {
                let (p_cos, p_l1) = if w_idx == 0 && s_idx == 0 {
                    (Some(&mut tri_full_pcos_txa), Some(&mut tri_full_pl1_txa))
                } else if w_idx == 0 && s_idx == 4 {
                    (Some(&mut tri_full_pcos_obm), Some(&mut tri_full_pl1_obm))
                } else {
                    (None, None)
                };
                tri_cells[s_idx][w_idx] = if w_idx == 0 {
                    eval_tri_cell(
                        &work.u_buf,
                        corpus,
                        &mut work.u_f32_buf,
                        true,
                        Some(&mut tri_full_pjsd[s_idx]),
                        Some(&mut tri_full_ptf[s_idx]),
                        p_cos,
                        p_l1,
                    )
                } else {
                    eval_tri_cell(
                        &work.u_buf,
                        corpus,
                        &mut work.u_f32_buf,
                        in_fap,
                        None,
                        None,
                        None,
                        None,
                    )
                };
            }
        }
    }
    // Stream 5 for A1: obq
    {
        let ts = streams_a[5];
        for w_idx in 0..N_WINDOWS {
            let (lo, hi) = WINDOW_BOUNDS_US[w_idx];
            let il = ts.partition_point(|&t| t < lo);
            let ir = ts.partition_point(|&t| t < hi);
            let l_u = build_u_series(&ts[il..ir], &mut work.dt_buf, &mut work.u_buf);
            let in_fap = matches!(w_idx, 0 | 1 | 2);
            let in_w5 = matches!(w_idx, 0 | 1 | 2 | 4 | 12);
            if l_u >= 8 {
                ev_cells[5][w_idx] = if w_idx == 0 {
                    eval_evspec_cell(
                        &work.u_buf,
                        bank,
                        corpus,
                        &mut work.fft_sc,
                        true,
                        true,
                        Some(&mut ev_full_pjsd[5]),
                        Some(&mut ev_full_pcos[5]),
                        None,
                    )
                } else {
                    eval_evspec_cell(
                        &work.u_buf,
                        bank,
                        corpus,
                        &mut work.fft_sc,
                        in_fap,
                        in_w5,
                        None,
                        None,
                        None,
                    )
                };
            }
        }
    }
    // Stream 5 for B: obs
    {
        let ts = streams_b[5];
        for w_idx in 0..N_WINDOWS {
            let (lo, hi) = WINDOW_BOUNDS_US[w_idx];
            let il = ts.partition_point(|&t| t < lo);
            let ir = ts.partition_point(|&t| t < hi);
            let l_u = build_u_series(&ts[il..ir], &mut work.dt_buf, &mut work.u_buf);
            let in_fap = matches!(w_idx, 0 | 1 | 2);
            if l_u >= 3 {
                tri_cells[5][w_idx] = if w_idx == 0 {
                    eval_tri_cell(
                        &work.u_buf,
                        corpus,
                        &mut work.u_f32_buf,
                        true,
                        Some(&mut tri_full_pjsd[5]),
                        Some(&mut tri_full_ptf[5]),
                        None,
                        None,
                    )
                } else {
                    eval_tri_cell(
                        &work.u_buf,
                        corpus,
                        &mut work.u_f32_buf,
                        in_fap,
                        None,
                        None,
                        None,
                        None,
                    )
                };
            }
        }
    }

    // ========================================================================
    // Phase 3: Module A2 (A-Share Physical Clock Harmonics, precomputed bins + single-ln)
    // ========================================================================
    const P1S_WINS: [(usize, usize, usize); 5] = [
        (0, 14220, 16384),
        (0, 7200, 8192),
        (7200, 14220, 8192),
        (0, 1800, 2048),
        (11700, 14220, 4096),
    ];
    let mut phys1s = [[PhysHarmOut::<10>::INVALID; 5]; 6];
    if n_tx >= 20 {
        for w_idx in 0..5 {
            let (lo, hi, n_fft) = P1S_WINS[w_idx];
            let hann = &bank.hann_1s[w_idx];
            let plan = bank.plan_for(n_fft);
            let bins = &bank.bins_1s[w_idx];
            for pair in 0..3 {
                let c0 = pair * 2;
                let c1 = pair * 2 + 1;
                fft_two_real_power(
                    &work.grid_1s[c0][lo..hi],
                    &work.grid_1s[c1][lo..hi],
                    hann,
                    n_fft,
                    bank,
                    &mut work.fft_sc,
                );
                phys1s[c0][w_idx] = extract_phys_harmonics(&work.fft_sc.pow_a, plan, bins, true);
                phys1s[c1][w_idx] = extract_phys_harmonics(&work.fft_sc.pow_b, plan, bins, true);
            }
        }
    }

    const P3S_WINS: [(usize, usize, usize); 5] = [
        (0, 4740, 8192),
        (0, 2400, 4096),
        (2400, 4740, 4096),
        (0, 600, 1024),
        (3900, 4740, 1024),
    ];
    let mut phys3s = [[PhysHarmOut::<9>::INVALID; 5]; 4];
    if n_mk >= 20 {
        for w_idx in 0..5 {
            let (lo, hi, n_fft) = P3S_WINS[w_idx];
            let hann = &bank.hann_3s[w_idx];
            let plan = bank.plan_for(n_fft);
            let bins = &bank.bins_3s[w_idx];
            for pair in 0..2 {
                let c0 = pair * 2;
                let c1 = pair * 2 + 1;
                fft_two_real_power(
                    &work.grid_3s[c0][lo..hi],
                    &work.grid_3s[c1][lo..hi],
                    hann,
                    n_fft,
                    bank,
                    &mut work.fft_sc,
                );
                phys3s[c0][w_idx] = extract_phys_harmonics(&work.fft_sc.pow_a, plan, bins, false);
                phys3s[c1][w_idx] = extract_phys_harmonics(&work.fft_sc.pow_b, plan, bins, false);
            }
        }
    }

    // ========================================================================
    // Phase 4: Module C via features_core::with_tls_scratch + extract_features_col_major_f32
    // ========================================================================
    features_core::with_tls_scratch(|fc_sc| {
        features_core::extract_features_col_major_f32(
            &mat16_cm,
            16,
            N_TRAJ,
            false,
            true,
            fc_sc,
            &mut work.fc_out16,
        );
        mask_sparse_fc_cols(&mat16_cm, 16, 4, &mut work.fc_out16);

        features_core::extract_features_col_major_f32(
            &mat32_cm,
            32,
            N_TRAJ,
            false,
            true,
            fc_sc,
            &mut work.fc_out32,
        );
        mask_sparse_fc_cols(&mat32_cm, 32, 6, &mut work.fc_out32);
    });

    let mut pos16 = [[f32::NAN; 4]; N_TRAJ];
    let mut pos32 = [[f32::NAN; 4]; N_TRAJ];
    for t in 0..N_TRAJ {
        pos16[t] = col_pos_features(&mat16_cm[t * 16..(t + 1) * 16]);
        pos32[t] = col_pos_features(&mat32_cm[t * 32..(t + 1) * 32]);
    }

    // ========================================================================
    // Phase 5: Emit into L2-hot `work.emit_buf`, then single burst copy into `out_row[..n_base]`
    // ========================================================================
    if work.emit_buf.len() != out_row.len() {
        work.emit_buf.resize(out_row.len(), 0.0);
    }
    let emit_slice = work.emit_buf.as_mut_slice();
    let mut cur = 0usize;
    macro_rules! emit {
        ($v:expr) => {{
            emit_slice[cur] = $v;
            cur += 1;
        }};
    }

    // ---- Module A1 (evspec_*) ----
    for s_idx in 0..6 {
        for w_idx in 0..N_WINDOWS {
            let cell = &ev_cells[s_idx][w_idx];
            let in_w3 = matches!(w_idx, 0 | 4 | 12);
            let in_fap = matches!(w_idx, 0 | 1 | 2);
            let in_w5 = matches!(w_idx, 0 | 1 | 2 | 4 | 12);

            for k in 0..9 {
                emit!(clean_f32(cell.phys[k]));
            }
            if in_w3 {
                for b in 0..16 {
                    emit!(clean_f32(cell.spec16[b]));
                }
            } else {
                for b in 0..8 {
                    emit!(clean_f32(cell.spec8[b]));
                }
            }
            for c in 0..N_CENTROIDS {
                emit!(clean_f32(cell.j16[c]));
            }
            if in_fap {
                for c in 0..N_CENTROIDS {
                    emit!(clean_f32(cell.c16[c]));
                }
                for c in 0..N_CENTROIDS {
                    emit!(clean_f32(cell.l16[c]));
                }
            }
            if in_w5 {
                for c in 0..N_CENTROIDS {
                    emit!(clean_f32(cell.j8[c]));
                }
            }
            for g in 0..N_REAL_GENRES {
                emit!(clean_f32(cell.prefs[g]));
            }
            for k in 0..6 {
                emit!(clean_f32(cell.ctrls[k]));
            }
            if w_idx == 0 {
                for i in 0..N_REAL_PIECES {
                    emit!(clean_f32(ev_full_pjsd[s_idx][i]));
                }
                for i in 0..N_REAL_PIECES {
                    emit!(clean_f32(ev_full_pcos[s_idx][i]));
                }
                if s_idx == 0 {
                    for i in 0..N_REAL_PIECES {
                        emit!(clean_f32(ev_full_pl1_txa[i]));
                    }
                } else if s_idx == 4 {
                    for i in 0..N_REAL_PIECES {
                        emit!(clean_f32(ev_full_pl1_obm[i]));
                    }
                }
            }
            for k in 0..5 {
                emit!(clean_f32(cell.p32_agg[k]));
            }
        }
    }
    for s_idx in 0..6 {
        for &(_, w_hi, w_lo) in &DRIFTS_4 {
            let a = &ev_cells[s_idx][w_hi];
            let b = &ev_cells[s_idx][w_lo];
            let ok = a.valid && b.valid;
            for k in 0..9 {
                emit!(if ok { clean_f32(a.phys[k] - b.phys[k]) } else { f32::NAN });
            }
            for c in 0..N_CENTROIDS {
                emit!(if ok { clean_f32(a.j16[c] - b.j16[c]) } else { f32::NAN });
            }
            for g in 0..N_REAL_GENRES {
                emit!(if ok { clean_f32(a.prefs[g] - b.prefs[g]) } else { f32::NAN });
            }
            for k in 0..4 {
                emit!(if ok { clean_f32(a.ctrls[k] - b.ctrls[k]) } else { f32::NAN });
            }
        }
    }
    for &(_, sa, sb) in &EVSPEC_XSTR {
        for &w_idx in &WIN_3 {
            let a = &ev_cells[sa][w_idx];
            let b = &ev_cells[sb][w_idx];
            let ok = a.valid && b.valid;
            for k in 0..9 {
                emit!(if ok { clean_f32(a.phys[k] - b.phys[k]) } else { f32::NAN });
            }
            for c in 0..N_CENTROIDS {
                emit!(if ok { clean_f32(a.j16[c] - b.j16[c]) } else { f32::NAN });
            }
            for g in 0..N_REAL_GENRES {
                emit!(if ok { clean_f32(a.prefs[g] - b.prefs[g]) } else { f32::NAN });
            }
            for k in 2..5 {
                emit!(if ok { clean_f32(a.ctrls[k] - b.ctrls[k]) } else { f32::NAN });
            }
        }
    }

    // ---- Module A2 (phys_*) ----
    for ch in 0..6 {
        for w in 0..5 {
            let r = &phys1s[ch][w];
            for p in 0..10 {
                emit!(clean_f32(r.energy[p]));
            }
            for p in 0..10 {
                emit!(clean_f32(r.snr[p]));
            }
            for p in 1..10 {
                emit!(clean_f32(r.ratio_base[p]));
            }
            for g in 0..8 {
                emit!(clean_f32(r.global[g]));
            }
        }
    }
    for ch in 0..4 {
        for w in 0..5 {
            let r = &phys3s[ch][w];
            for p in 0..9 {
                emit!(clean_f32(r.energy[p]));
            }
            for p in 0..9 {
                emit!(clean_f32(r.snr[p]));
            }
            for p in 1..9 {
                emit!(clean_f32(r.ratio_base[p]));
            }
            for g in 0..8 {
                emit!(clean_f32(r.global[g]));
            }
        }
    }
    for ch in 0..6 {
        for &(_, w_hi, w_lo) in &PHYS_DRIFTS_4 {
            let a = &phys1s[ch][w_hi];
            let b = &phys1s[ch][w_lo];
            let ok = a.valid && b.valid;
            for p in 0..10 {
                emit!(if ok { clean_f32(a.energy[p] - b.energy[p]) } else { f32::NAN });
            }
            for p in 0..10 {
                emit!(if ok { clean_f32(a.snr[p] - b.snr[p]) } else { f32::NAN });
            }
            for g in 0..6 {
                emit!(if ok { clean_f32(a.global[g] - b.global[g]) } else { f32::NAN });
            }
        }
    }
    for ch in 0..4 {
        for &(_, w_hi, w_lo) in &PHYS_DRIFTS_4 {
            let a = &phys3s[ch][w_hi];
            let b = &phys3s[ch][w_lo];
            let ok = a.valid && b.valid;
            for p in 0..9 {
                emit!(if ok { clean_f32(a.energy[p] - b.energy[p]) } else { f32::NAN });
            }
            for p in 0..9 {
                emit!(if ok { clean_f32(a.snr[p] - b.snr[p]) } else { f32::NAN });
            }
            for g in 0..6 {
                emit!(if ok { clean_f32(a.global[g] - b.global[g]) } else { f32::NAN });
            }
        }
    }
    for &(_, ca, cb) in &PHYS_1S_XCH {
        for &wi in &[0usize, 3, 4] {
            let a = &phys1s[ca][wi];
            let b = &phys1s[cb][wi];
            let ok = a.valid && b.valid;
            for p in 0..10 {
                emit!(if ok { clean_f32(a.energy[p] - b.energy[p]) } else { f32::NAN });
            }
            for p in 0..10 {
                emit!(if ok { clean_f32(a.snr[p] - b.snr[p]) } else { f32::NAN });
            }
            for &gi in &[0usize, 4, 5, 6] {
                emit!(if ok { clean_f32(a.global[gi] - b.global[gi]) } else { f32::NAN });
            }
        }
    }
    for &(_, ca, cb) in &PHYS_3S_XCH {
        for &wi in &[0usize, 3, 4] {
            let a = &phys3s[ca][wi];
            let b = &phys3s[cb][wi];
            let ok = a.valid && b.valid;
            for p in 0..9 {
                emit!(if ok { clean_f32(a.energy[p] - b.energy[p]) } else { f32::NAN });
            }
            for p in 0..9 {
                emit!(if ok { clean_f32(a.snr[p] - b.snr[p]) } else { f32::NAN });
            }
            for &gi in &[0usize, 4, 5, 6] {
                emit!(if ok { clean_f32(a.global[gi] - b.global[gi]) } else { f32::NAN });
            }
        }
    }

    // ---- Module B (tri_*) ----
    for s_idx in 0..6 {
        for w_idx in 0..N_WINDOWS {
            let cell = &tri_cells[s_idx][w_idx];
            let in_w3 = matches!(w_idx, 0 | 4 | 12);
            let in_fap = matches!(w_idx, 0 | 1 | 2);
            let in_w5 = matches!(w_idx, 0 | 1 | 2 | 4 | 12);

            if in_w3 {
                for t in 0..27 {
                    emit!(clean_f32(cell.tri27[t]));
                }
            }
            for k in 0..10 {
                emit!(clean_f32(cell.clusters[k]));
            }
            for k in 0..8 {
                emit!(clean_f32(cell.info[k]));
            }
            for c in 0..N_CENTROIDS {
                emit!(clean_f32(cell.j27[c]));
            }
            for c in 0..N_CENTROIDS {
                emit!(clean_f32(cell.tf27[c]));
            }
            if in_fap {
                for c in 0..N_CENTROIDS {
                    emit!(clean_f32(cell.c27[c]));
                }
                for c in 0..N_CENTROIDS {
                    emit!(clean_f32(cell.l27[c]));
                }
            }
            for g in 0..N_REAL_GENRES {
                emit!(clean_f32(cell.tprefs[g]));
            }
            if in_w5 {
                for g in 0..N_REAL_GENRES {
                    emit!(clean_f32(cell.jprefs[g]));
                }
            }
            for k in 0..8 {
                emit!(clean_f32(cell.hedges[k]));
            }
            if w_idx == 0 {
                for i in 0..N_REAL_PIECES {
                    emit!(clean_f32(tri_full_pjsd[s_idx][i]));
                }
                for i in 0..N_REAL_PIECES {
                    emit!(clean_f32(tri_full_ptf[s_idx][i]));
                }
                if s_idx == 0 {
                    for i in 0..N_REAL_PIECES {
                        emit!(clean_f32(tri_full_pcos_txa[i]));
                    }
                    for i in 0..N_REAL_PIECES {
                        emit!(clean_f32(tri_full_pl1_txa[i]));
                    }
                } else if s_idx == 4 {
                    for i in 0..N_REAL_PIECES {
                        emit!(clean_f32(tri_full_pcos_obm[i]));
                    }
                    for i in 0..N_REAL_PIECES {
                        emit!(clean_f32(tri_full_pl1_obm[i]));
                    }
                }
            }
            for k in 0..5 {
                emit!(clean_f32(cell.p32_agg[k]));
            }
        }
    }
    for s_idx in 0..6 {
        for &(_, w_hi, w_lo) in &DRIFTS_4 {
            let a = &tri_cells[s_idx][w_hi];
            let b = &tri_cells[s_idx][w_lo];
            let ok = a.valid && b.valid;
            for k in 0..10 {
                emit!(if ok { clean_f32(a.clusters[k] - b.clusters[k]) } else { f32::NAN });
            }
            for k in 0..8 {
                emit!(if ok { clean_f32(a.info[k] - b.info[k]) } else { f32::NAN });
            }
            for c in 0..N_CENTROIDS {
                emit!(if ok { clean_f32(a.tf27[c] - b.tf27[c]) } else { f32::NAN });
            }
            for g in 0..N_REAL_GENRES {
                emit!(if ok { clean_f32(a.tprefs[g] - b.tprefs[g]) } else { f32::NAN });
            }
            for &hi in &[1usize, 5, 6, 7] {
                emit!(if ok { clean_f32(a.hedges[hi] - b.hedges[hi]) } else { f32::NAN });
            }
        }
    }
    for &(_, sa, sb) in &TRI_XSTR {
        for &w_idx in &WIN_3 {
            let a = &tri_cells[sa][w_idx];
            let b = &tri_cells[sb][w_idx];
            let ok = a.valid && b.valid;
            for k in 0..10 {
                emit!(if ok { clean_f32(a.clusters[k] - b.clusters[k]) } else { f32::NAN });
            }
            for k in 0..8 {
                emit!(if ok { clean_f32(a.info[k] - b.info[k]) } else { f32::NAN });
            }
            for c in 0..N_CENTROIDS {
                emit!(if ok { clean_f32(a.tf27[c] - b.tf27[c]) } else { f32::NAN });
            }
            for g in 0..N_REAL_GENRES {
                emit!(if ok { clean_f32(a.tprefs[g] - b.tprefs[g]) } else { f32::NAN });
            }
        }
    }

    // ---- Module C (mov16_*, mov32_*, movd_*) ----
    for &v in &work.fc_out16 {
        emit!(v);
    }
    for pi in 0..4 {
        for t in 0..N_TRAJ {
            emit!(pos16[t][pi]);
        }
    }
    for &v in &work.fc_out32 {
        emit!(v);
    }
    for pi in 0..4 {
        for t in 0..N_TRAJ {
            emit!(pos32[t][pi]);
        }
    }
    for k in 0..work.fc_out16.len() {
        let a = work.fc_out32[k];
        let b = work.fc_out16[k];
        emit!(if a.is_finite() && b.is_finite() {
            clean_f32_val(a - b)
        } else {
            f32::NAN
        });
    }
    for &pi in &[1usize, 2] {
        for t in 0..N_TRAJ {
            let a = pos32[t][pi];
            let b = pos16[t][pi];
            emit!(if a.is_finite() && b.is_finite() {
                clean_f32_val(a - b)
            } else {
                f32::NAN
            });
        }
    }

    assert_eq!(
        cur,
        out_row.len(),
        "base factor count mismatch: emitted {} != expected {}",
        cur,
        out_row.len()
    );
    unsafe {
        std::ptr::copy_nonoverlapping(
            emit_slice.as_ptr() as *const MaybeUninit<f32>,
            out_row.as_mut_ptr(),
            cur,
        );
    }

    daily_turnover
}
