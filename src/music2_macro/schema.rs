//! 锁步（Lockstep）因子 Schema 与逐股全量 31,009 因子 16 路 SoA SIMD 合成引擎。

use super::corpus::{
    PreparedCorpusV2, Soa16, CTRL_SHORT, GENRE_SHORT, N_CENTROIDS, N_CONTROLS, N_REAL_GENRES,
    N_REAL_PIECES,
};
use super::kernels::{
    avg_rank_zscore_f32, build_prefix_sum_f64, compute_conductor_metrics_prefixed,
    compute_macro_shape6, dot_batch16_f32, dot_batch32_f32, dtw_batch16_f32,
    dtw_batch16_pair_x_f32, dtw_batch32_f32, l1prob_batch16_f32, l1z_batch16_f32, l1z_batch32_f32,
    motif_slide_batch16, precompute_motif_inv_denoms, sanitize_f32, summarize_centroids,
    summarize_p32, zscore_slice_to_f32, CentroidSummary, Piece32Summary, N_COND_METRICS, N_MIN,
};
use super::profile::{
    CrossSectionBg, StockProfile, BG_NAMES, CURVE_NAMES, N_BGS, N_CURVES, N_WIN32, N_WIN64,
    WIN32_NAMES, WIN64_NAMES,
};
use std::mem::MaybeUninit;

pub const OFFSET_M1_END: usize = 9_954;
pub const OFFSET_M2_END: usize = 15_981;
pub const OFFSET_M3_END: usize = 19_551;
pub const OFFSET_M4_END: usize = 26_319;
pub const TOTAL_FACTORS: usize = 31_009;

const COMPACT10_SUFFIX: [&str; 10] = [
    "p_bar", "p_cla", "p_rom", "p_gro", "p_chi", "p_mar", "p_cho", "p_jig", "aes_ctrl", "g_mean",
];

const COND_METRIC_NAMES: [&str; N_COND_METRICS] = [
    "unison", "sync_s", "sync_m", "sync_l", "lead_s", "lead_m", "lead_l", "lpos_s", "lpos_m",
    "lneg_s", "lneg_m", "lneg_l", "best_lag", "best_xc", "solo", "ex_rms", "xc_asym",
];

const COND_DIV10_IDX: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 12, 14, 15];
const COND_DIV6_IDX: [usize; 6] = [0, 2, 5, 12, 14, 15];

const SHAPE6_NAMES: [&str; 6] = ["rms", "skew", "kurt", "am_m_pm", "edge_u", "pk_pos"];

const P32_7_NAMES: [&str; 7] = [
    "p32_mean",
    "p32_max",
    "p32_min",
    "p32_std",
    "p32_top3",
    "p32_mgn",
    "p32_ent",
];

const NONNEG_CURVES: [usize; 6] = [0, 1, 2, 3, 4, 6];
const SPEAR_BGS: [usize; 4] = [0, 1, 2, 4];
const L1Z_BGS: [usize; 4] = [0, 1, 2, 3];
const MOTIF_BGS: [usize; 4] = [0, 1, 2, 3];
const MOTIF_P32_CURVES: [usize; 3] = [0, 2, 5];
const SHAPE_BGS: [usize; 4] = [0, 1, 2, 4];

fn push_full29_names(out: &mut Vec<String>, prefix: &str) {
    for g in GENRE_SHORT {
        out.push(format!("{prefix}_g_{g}"));
    }
    for c in CTRL_SHORT {
        out.push(format!("{prefix}_c_{c}"));
    }
    for g in GENRE_SHORT {
        out.push(format!("{prefix}_p_{g}"));
    }
    out.push(format!("{prefix}_aes_ctrl"));
    out.push(format!("{prefix}_aes_rand"));
    for s in P32_7_NAMES {
        out.push(format!("{prefix}_{s}"));
    }
}

fn push_mid16_names(out: &mut Vec<String>, prefix: &str) {
    for g in GENRE_SHORT {
        out.push(format!("{prefix}_p_{g}"));
    }
    for c in CTRL_SHORT {
        out.push(format!("{prefix}_c_{c}"));
    }
    out.push(format!("{prefix}_aes_ctrl"));
    out.push(format!("{prefix}_p32_mean"));
    out.push(format!("{prefix}_p32_max"));
    out.push(format!("{prefix}_p32_ent"));
}

fn push_compact10_names(out: &mut Vec<String>, prefix: &str) {
    for s in COMPACT10_SUFFIX {
        out.push(format!("{prefix}_{s}"));
    }
}

fn push_cent22_names(out: &mut Vec<String>, prefix: &str) {
    for g in GENRE_SHORT {
        out.push(format!("{prefix}_g_{g}"));
    }
    for c in CTRL_SHORT {
        out.push(format!("{prefix}_c_{c}"));
    }
    for g in GENRE_SHORT {
        out.push(format!("{prefix}_p_{g}"));
    }
    out.push(format!("{prefix}_aes_ctrl"));
    out.push(format!("{prefix}_aes_rand"));
}

pub fn build_factor_names() -> Vec<String> {
    let mut out = Vec::with_capacity(TOTAL_FACTORS);

    // MODULE 1 (9,954)
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for bg in 0..N_BGS {
            push_full29_names(&mut out, &format!("m1_pearmaj_{cn}_full237_{}", BG_NAMES[bg]));
        }
        for bg in 0..N_BGS {
            push_full29_names(&mut out, &format!("m1_pearmaj_{cn}_full64_{}", BG_NAMES[bg]));
        }
        for w in 1..N_WIN64 {
            let wn = WIN64_NAMES[w];
            for bg in 0..N_BGS {
                push_mid16_names(&mut out, &format!("m1_pearmaj_{cn}_{wn}_{}", BG_NAMES[bg]));
            }
        }
    }
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for w in 0..N_WIN32 {
            let wn = WIN32_NAMES[w];
            for bg in 0..N_BGS {
                let pfx = format!("m1_pearfin_{cn}_{wn}_{}", BG_NAMES[bg]);
                push_compact10_names(&mut out, &pfx);
                out.push(format!("{pfx}_c_burst"));
            }
        }
    }
    let spear_wins = ["full237", "full64", "am64", "pm64", "close42"];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for wn in spear_wins {
            for &bg in &SPEAR_BGS {
                let pfx = format!("m1_spear_{cn}_{wn}_{}", BG_NAMES[bg]);
                for g in GENRE_SHORT {
                    out.push(format!("{pfx}_p_{g}"));
                }
                out.push(format!("{pfx}_aes_ctrl"));
                out.push(format!("{pfx}_p32_mean"));
                out.push(format!("{pfx}_p32_ent"));
            }
        }
    }
    let l1z_wins = ["full237", "full64", "full32", "open30"];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for wn in l1z_wins {
            for &bg in &L1Z_BGS {
                let pfx = format!("m1_l1z_{cn}_{wn}_{}", BG_NAMES[bg]);
                for g in GENRE_SHORT {
                    out.push(format!("{pfx}_p_{g}"));
                }
                out.push(format!("{pfx}_aes_ctrl"));
                out.push(format!("{pfx}_p32_mean"));
            }
        }
    }
    let l1p_wins = ["full237", "full64", "full32", "am64"];
    for &c in &NONNEG_CURVES {
        let cn = CURVE_NAMES[c];
        for wn in l1p_wins {
            let pfx = format!("m1_l1prob_{cn}_{wn}_raw");
            for g in GENRE_SHORT {
                out.push(format!("{pfx}_g_{g}"));
            }
            for ct in CTRL_SHORT {
                out.push(format!("{pfx}_c_{ct}"));
            }
            for g in GENRE_SHORT {
                out.push(format!("{pfx}_p_{g}"));
            }
            out.push(format!("{pfx}_aes_ctrl"));
        }
    }
    assert_eq!(out.len(), OFFSET_M1_END, "M1 列数断言失败");

    // MODULE 2 (6,027)
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for bg in 0..N_BGS {
            push_full29_names(&mut out, &format!("m2_dtw64w8_{cn}_full64_{}", BG_NAMES[bg]));
        }
        for w in 1..N_WIN64 {
            let wn = WIN64_NAMES[w];
            for bg in 0..N_BGS {
                let pfx = format!("m2_dtw64w8_{cn}_{wn}_{}", BG_NAMES[bg]);
                push_compact10_names(&mut out, &pfx);
                out.push(format!("{pfx}_c_metro"));
            }
        }
    }
    let dtw64bw_specs: [(usize, &[usize]); 4] = [
        (0, &[0, 1, 2]),
        (1, &[0, 1]),
        (2, &[0, 1]),
        (3, &[0, 1]),
    ];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for &(w, bgs) in &dtw64bw_specs {
            let wn = WIN64_NAMES[w];
            for &bg in bgs {
                let bn = BG_NAMES[bg];
                push_compact10_names(&mut out, &format!("m2_dtw64bw_{cn}_{wn}_{bn}_w4"));
                push_compact10_names(&mut out, &format!("m2_dtw64bw_{cn}_{wn}_{bn}_w16"));
                out.push(format!("m2_dtw64bw_{cn}_{wn}_{bn}_warp_gmean"));
                out.push(format!("m2_dtw64bw_{cn}_{wn}_{bn}_warp_aes"));
                out.push(format!("m2_dtw64bw_{cn}_{wn}_{bn}_warp_metro"));
            }
        }
    }
    let dtw32w4_specs: [(usize, &[usize]); 8] = [
        (0, &[0, 1, 2, 4]),
        (1, &[0, 1, 2, 4]),
        (2, &[0, 1]),
        (3, &[0, 1]),
        (4, &[0, 1]),
        (5, &[0, 1]),
        (6, &[0, 1, 2, 4]),
        (7, &[0, 1, 2, 4]),
    ];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for &(w, bgs) in &dtw32w4_specs {
            let wn = WIN32_NAMES[w];
            for &bg in bgs {
                push_compact10_names(
                    &mut out,
                    &format!("m2_dtw32w4_{cn}_{wn}_{}", BG_NAMES[bg]),
                );
            }
        }
    }
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for w in 0..N_WIN32 {
            let wn = WIN32_NAMES[w];
            let pfx = format!("m2_dtw32w8_{cn}_{wn}_exmkt");
            push_compact10_names(&mut out, &pfx);
            out.push(format!("{pfx}_warp_gmean"));
            out.push(format!("{pfx}_warp_aes"));
            out.push(format!("{pfx}_warp_burst"));
        }
    }
    assert_eq!(out.len(), OFFSET_M2_END, "M2 列数断言失败");

    // MODULE 3 (3,570)
    let diff3_names = ["exmkt_m_raw", "exind_m_exmkt", "exliq10_m_exmkt"];
    let pear_diff_wins = ["full237", "full64", "open30", "close42", "mid64"];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for dn in diff3_names {
            for wn in pear_diff_wins {
                push_compact10_names(&mut out, &format!("m3_bgdiff_pear_{dn}_{cn}_{wn}"));
            }
        }
        for dn in diff3_names {
            for wn in ["full64", "mid64"] {
                push_compact10_names(&mut out, &format!("m3_bgdiff_dtw64_{dn}_{cn}_{wn}"));
            }
        }
        for wn in ["full237", "full64"] {
            push_compact10_names(
                &mut out,
                &format!("m3_bgdiff_pear_exliq5_m_exmkt_{cn}_{wn}"),
            );
        }
    }
    let drift_names = ["pm_m_am", "close_m_open", "mid_m_edge", "pmmid_m_ammid"];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for dn in drift_names {
            for bg in 0..N_BGS {
                push_compact10_names(
                    &mut out,
                    &format!("m3_drift_pear_{dn}_{cn}_{}", BG_NAMES[bg]),
                );
            }
        }
        for dn in drift_names {
            for bg in [0usize, 1usize] {
                push_compact10_names(
                    &mut out,
                    &format!("m3_drift_dtw_{dn}_{cn}_{}", BG_NAMES[bg]),
                );
            }
        }
    }
    assert_eq!(out.len(), OFFSET_M3_END, "M3 列数断言失败");

    // MODULE 4 (6,768)
    let k_lens = [16usize, 32, 64];
    for &k in &k_lens {
        for c in 0..N_CURVES {
            let cn = CURVE_NAMES[c];
            for &bg in &MOTIF_BGS {
                let bn = BG_NAMES[bg];
                push_cent22_names(&mut out, &format!("m4_motmax_k{k}_{cn}_{bn}"));
                let pfx_p90 = format!("m4_motp90_k{k}_{cn}_{bn}");
                if bg != 3 {
                    push_compact10_names(&mut out, &pfx_p90);
                } else {
                    for s in ["g_mean", "c_mean", "aes_ctrl", "c_metro", "c_burst"] {
                        out.push(format!("{pfx_p90}_{s}"));
                    }
                }
                let pfx_pos = format!("m4_motpos_k{k}_{cn}_{bn}");
                if bg != 3 {
                    for g in GENRE_SHORT {
                        out.push(format!("{pfx_pos}_g_{g}"));
                    }
                    out.push(format!("{pfx_pos}_g_mean"));
                    out.push(format!("{pfx_pos}_aes_ctrl"));
                } else {
                    for s in ["g_mean", "c_mean", "aes_ctrl", "c_metro", "c_burst"] {
                        out.push(format!("{pfx_pos}_{s}"));
                    }
                }
                let pfx_conc = format!("m4_motconc_k{k}_{cn}_{bn}");
                if bg != 3 {
                    push_compact10_names(&mut out, &pfx_conc);
                } else {
                    for s in ["g_mean", "c_mean", "aes_ctrl", "c_metro", "c_burst"] {
                        out.push(format!("{pfx_conc}_{s}"));
                    }
                }
                let pfx_el = format!("m4_motel_k{k}_{cn}_{bn}");
                if bg != 3 {
                    push_compact10_names(&mut out, &pfx_el);
                } else {
                    for s in ["g_mean", "c_mean", "aes_ctrl", "c_metro", "c_burst"] {
                        out.push(format!("{pfx_el}_{s}"));
                    }
                }
                let pfx_ms = format!("m4_motms_k{k}_{cn}_{bn}");
                for s in [
                    "mean_gmean",
                    "mean_aes",
                    "mean_burst",
                    "std_gmean",
                    "std_aes",
                    "std_metro",
                ] {
                    out.push(format!("{pfx_ms}_{s}"));
                }
            }
            for dn in ["exmkt_m_raw", "exind_m_exmkt"] {
                let pfx = format!("m4_motdiff_k{k}_{dn}_{cn}");
                for s in [
                    "max_gmean",
                    "max_aes",
                    "p90_gmean",
                    "pos_gmean",
                    "conc_gmean",
                    "el_gmean",
                ] {
                    out.push(format!("{pfx}_{s}"));
                }
            }
        }
        for &c in &MOTIF_P32_CURVES {
            let cn = CURVE_NAMES[c];
            for &bg in &MOTIF_BGS {
                let bn = BG_NAMES[bg];
                let pfx = format!("m4_motp32_k{k}_{cn}_{bn}");
                for st in ["max", "p90", "conc", "el"] {
                    for ag in P32_7_NAMES {
                        out.push(format!("{pfx}_{st}_{ag}"));
                    }
                }
                for st in ["mean", "std", "pos"] {
                    out.push(format!("{pfx}_{st}_p32_mean"));
                    out.push(format!("{pfx}_{st}_p32_std"));
                }
            }
        }
    }
    assert_eq!(out.len(), OFFSET_M4_END, "M4 列数断言失败");

    // MODULE 5 (4,690)
    let cond_core_wins = ["full237", "am64", "pm64", "open30", "close42", "mid64"];
    let tier_pfx = ["m5_cmkt", "m5_cind", "m5_cliq5", "m5_cliq10"];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for t in 0..4usize {
            let tp = tier_pfx[t];
            for wn in cond_core_wins {
                for mn in COND_METRIC_NAMES {
                    out.push(format!("{tp}_{cn}_{wn}_{mn}"));
                }
            }
            if t < 2 {
                for mn in COND_METRIC_NAMES {
                    out.push(format!("{tp}_{cn}_full64_{mn}"));
                }
            }
        }
    }
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for wn in cond_core_wins {
            for &idx in &COND_DIV10_IDX {
                out.push(format!(
                    "m5_cdiv_ind_m_mkt_{cn}_{wn}_{}",
                    COND_METRIC_NAMES[idx]
                ));
            }
            for &idx in &COND_DIV10_IDX {
                out.push(format!(
                    "m5_cdiv_liq10_m_mkt_{cn}_{wn}_{}",
                    COND_METRIC_NAMES[idx]
                ));
            }
            for &idx in &COND_DIV6_IDX {
                out.push(format!(
                    "m5_cdiv_ind_m_liq5_{cn}_{wn}_{}",
                    COND_METRIC_NAMES[idx]
                ));
            }
        }
    }
    let tier_short = ["mkt", "ind", "liq5", "liq10"];
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for t in 0..4usize {
            let ts = tier_short[t];
            for dn in ["pm_m_am", "close_m_open"] {
                for &idx in &COND_DIV6_IDX {
                    out.push(format!(
                        "m5_cdrift_{ts}_{dn}_{cn}_{}",
                        COND_METRIC_NAMES[idx]
                    ));
                }
            }
        }
    }
    for c in 0..N_CURVES {
        let cn = CURVE_NAMES[c];
        for &bg in &SHAPE_BGS {
            let bn = BG_NAMES[bg];
            for sn in SHAPE6_NAMES {
                out.push(format!("m5_shape_{bn}_{cn}_{sn}"));
            }
        }
    }

    assert_eq!(out.len(), TOTAL_FACTORS, "总因子列数断言失败");
    out
}

struct UninitRowWriter<'a> {
    buf: &'a mut [MaybeUninit<f32>],
    pos: usize,
}

impl<'a> UninitRowWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [MaybeUninit<f32>]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline(always)]
    fn push(&mut self, v: f32) {
        self.buf[self.pos].write(sanitize_f32(v));
        self.pos += 1;
    }

    #[inline]
    fn push_nans(&mut self, n: usize) {
        let end = self.pos + n;
        for i in self.pos..end {
            self.buf[i].write(f32::NAN);
        }
        self.pos = end;
    }

    #[inline]
    fn push_full29(&mut self, cs: &CentroidSummary, p32: &Piece32Summary) {
        for i in 0..N_REAL_GENRES {
            self.push(cs.g_abs[i]);
        }
        for i in 0..N_CONTROLS {
            self.push(cs.ctrl[i]);
        }
        for i in 0..N_REAL_GENRES {
            self.push(cs.g_pref[i]);
        }
        self.push(cs.music_vs_ctrl);
        self.push(cs.music_vs_rand);
        self.push(p32.mean);
        self.push(p32.max);
        self.push(p32.min);
        self.push(p32.std);
        self.push(p32.top3);
        self.push(p32.margin);
        self.push(p32.ent);
    }

    #[inline]
    fn push_mid16(&mut self, cs: &CentroidSummary, p32: &Piece32Summary) {
        for i in 0..N_REAL_GENRES {
            self.push(cs.g_pref[i]);
        }
        for i in 0..N_CONTROLS {
            self.push(cs.ctrl[i]);
        }
        self.push(cs.music_vs_ctrl);
        self.push(p32.mean);
        self.push(p32.max);
        self.push(p32.ent);
    }

    #[inline]
    fn push_compact10(&mut self, arr: &[f32; 10]) {
        for i in 0..10 {
            self.push(arr[i]);
        }
    }

    #[inline]
    fn push_cent22(&mut self, cs: &CentroidSummary) {
        for i in 0..N_REAL_GENRES {
            self.push(cs.g_abs[i]);
        }
        for i in 0..N_CONTROLS {
            self.push(cs.ctrl[i]);
        }
        for i in 0..N_REAL_GENRES {
            self.push(cs.g_pref[i]);
        }
        self.push(cs.music_vs_ctrl);
        self.push(cs.music_vs_rand);
    }

    #[inline]
    fn push_diff10(&mut self, a: &[f32; 10], b: &[f32; 10]) {
        for i in 0..10 {
            self.push(a[i] - b[i]);
        }
    }
}

pub struct StockScratch {
    z237: [[[f32; N_MIN]; N_BGS]; N_CURVES],
    ok_z237: [[bool; N_BGS]; N_CURVES],
    ex237: [[[f32; N_MIN]; N_BGS]; N_CURVES],
    ok_ex237: [[bool; N_BGS]; N_CURVES],

    z64: [[[[f32; 64]; N_BGS]; N_WIN64]; N_CURVES],
    ok_z64: [[[bool; N_BGS]; N_WIN64]; N_CURVES],

    z32: [[[[f32; 32]; N_BGS]; N_WIN32]; N_CURVES],
    ok_z32: [[[bool; N_BGS]; N_WIN32]; N_CURVES],

    pear237_c10: [[[f32; 10]; N_BGS]; N_CURVES],
    pear64_c10: [[[[f32; 10]; N_BGS]; N_WIN64]; N_CURVES],
    pear32_c10: [[[[f32; 10]; N_BGS]; N_WIN32]; N_CURVES],

    dtw64w8_c10: [[[[f32; 10]; N_BGS]; N_WIN64]; N_CURVES],
    dtw32w4_c10: [[[[f32; 10]; N_BGS]; N_WIN32]; N_CURVES],
    dtw32w4_burst: [[[f32; N_BGS]; N_WIN32]; N_CURVES],

    cond_core: [[[[f32; N_COND_METRICS]; 4]; 6]; N_CURVES],
}

impl StockScratch {
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self {
            z237: [[[0.0; N_MIN]; N_BGS]; N_CURVES],
            ok_z237: [[false; N_BGS]; N_CURVES],
            ex237: [[[0.0; N_MIN]; N_BGS]; N_CURVES],
            ok_ex237: [[false; N_BGS]; N_CURVES],
            z64: [[[[0.0; 64]; N_BGS]; N_WIN64]; N_CURVES],
            ok_z64: [[[false; N_BGS]; N_WIN64]; N_CURVES],
            z32: [[[[0.0; 32]; N_BGS]; N_WIN32]; N_CURVES],
            ok_z32: [[[false; N_BGS]; N_WIN32]; N_CURVES],
            pear237_c10: [[[f32::NAN; 10]; N_BGS]; N_CURVES],
            pear64_c10: [[[[f32::NAN; 10]; N_BGS]; N_WIN64]; N_CURVES],
            pear32_c10: [[[[f32::NAN; 10]; N_BGS]; N_WIN32]; N_CURVES],
            dtw64w8_c10: [[[[f32::NAN; 10]; N_BGS]; N_WIN64]; N_CURVES],
            dtw32w4_c10: [[[[f32::NAN; 10]; N_BGS]; N_WIN32]; N_CURVES],
            dtw32w4_burst: [[[f32::NAN; N_BGS]; N_WIN32]; N_CURVES],
            cond_core: [[[[f32::NAN; N_COND_METRICS]; 4]; 6]; N_CURVES],
        })
    }
}

#[inline]
fn eval_dot_cent<const N: usize>(x: &[f32; N], y_soa: &Soa16<N>) -> CentroidSummary {
    let sims = dot_batch16_f32(x, y_soa);
    summarize_centroids(&sims[..N_CENTROIDS])
}

#[inline]
fn eval_dot_p32<const N: usize>(x: &[f32; N], y_soa: &[Soa16<N>; 2]) -> Piece32Summary {
    let sims = dot_batch32_f32(x, y_soa);
    summarize_p32(&sims, 0.10)
}

#[inline]
fn eval_l1z_cent<const N: usize>(x: &[f32; N], y_soa: &Soa16<N>) -> CentroidSummary {
    let sims = l1z_batch16_f32(x, y_soa);
    summarize_centroids(&sims[..N_CENTROIDS])
}

#[inline]
fn eval_l1z_p32<const N: usize>(x: &[f32; N], y_soa: &[Soa16<N>; 2]) -> Piece32Summary {
    let sims = l1z_batch32_f32(x, y_soa);
    summarize_p32(&sims, 0.10)
}

#[inline]
fn eval_dtw_cent<const N: usize, const W: usize>(x: &[f32; N], y_soa: &Soa16<N>) -> CentroidSummary {
    let sims = dtw_batch16_f32::<N, W>(x, y_soa);
    summarize_centroids(&sims[..N_CENTROIDS])
}

#[inline]
fn eval_dtw_p32<const N: usize, const W: usize>(
    x: &[f32; N],
    y_soa: &[Soa16<N>; 2],
) -> Piece32Summary {
    let sims = dtw_batch32_f32::<N, W>(x, y_soa);
    summarize_p32(&sims, 0.10)
}

#[inline]
fn eval_dtw_cent_pair<const N: usize, const W: usize>(
    x0: &[f32; N],
    x1: &[f32; N],
    y_soa: &Soa16<N>,
) -> (CentroidSummary, CentroidSummary) {
    let (s0, s1) = dtw_batch16_pair_x_f32::<N, W>(x0, x1, y_soa);
    (
        summarize_centroids(&s0[..N_CENTROIDS]),
        summarize_centroids(&s1[..N_CENTROIDS]),
    )
}

fn run_motif_k_centroids<const K: usize, const P: usize>(
    x: &[f32; N_MIN],
    inv_denoms: &[f32; P],
    motif_soa: &Soa16<K>,
) -> [CentroidSummary; 7] {
    let all12 = motif_slide_batch16::<K, P, N_CENTROIDS>(x, inv_denoms, motif_soa);
    let mut s_max = [0.0f32; N_CENTROIDS];
    let mut s_p90 = [0.0f32; N_CENTROIDS];
    let mut s_mean = [0.0f32; N_CENTROIDS];
    let mut s_std = [0.0f32; N_CENTROIDS];
    let mut s_pos = [0.0f32; N_CENTROIDS];
    let mut s_conc = [0.0f32; N_CENTROIDS];
    let mut s_el = [0.0f32; N_CENTROIDS];
    for i in 0..N_CENTROIDS {
        let st = all12[i];
        s_max[i] = st.max_corr;
        s_p90[i] = st.p90_corr;
        s_mean[i] = st.mean_corr;
        s_std[i] = st.std_corr;
        s_pos[i] = st.peak_pos;
        s_conc[i] = st.peak_conc;
        s_el[i] = st.early_m_late;
    }
    [
        summarize_centroids(&s_max),
        summarize_centroids(&s_p90),
        summarize_centroids(&s_mean),
        summarize_centroids(&s_std),
        summarize_centroids(&s_pos),
        summarize_centroids(&s_conc),
        summarize_centroids(&s_el),
    ]
}

fn run_motif_k_p32<const K: usize, const P: usize>(
    x: &[f32; N_MIN],
    inv_denoms: &[f32; P],
    motif_soa: &[Soa16<K>; 2],
) -> [Piece32Summary; 7] {
    let b0 = motif_slide_batch16::<K, P, 16>(x, inv_denoms, &motif_soa[0]);
    let b1 = motif_slide_batch16::<K, P, 16>(x, inv_denoms, &motif_soa[1]);

    let mut s_max = [0.0f32; N_REAL_PIECES];
    let mut s_p90 = [0.0f32; N_REAL_PIECES];
    let mut s_mean = [0.0f32; N_REAL_PIECES];
    let mut s_std = [0.0f32; N_REAL_PIECES];
    let mut s_pos = [0.0f32; N_REAL_PIECES];
    let mut s_conc = [0.0f32; N_REAL_PIECES];
    let mut s_el = [0.0f32; N_REAL_PIECES];

    for i in 0..16 {
        let st0 = b0[i];
        s_max[i] = st0.max_corr;
        s_p90[i] = st0.p90_corr;
        s_mean[i] = st0.mean_corr;
        s_std[i] = st0.std_corr;
        s_pos[i] = st0.peak_pos;
        s_conc[i] = st0.peak_conc;
        s_el[i] = st0.early_m_late;

        let st1 = b1[i];
        let j = 16 + i;
        s_max[j] = st1.max_corr;
        s_p90[j] = st1.p90_corr;
        s_mean[j] = st1.mean_corr;
        s_std[j] = st1.std_corr;
        s_pos[j] = st1.peak_pos;
        s_conc[j] = st1.peak_conc;
        s_el[j] = st1.early_m_late;
    }

    [
        summarize_p32(&s_max, 0.10),
        summarize_p32(&s_p90, 0.10),
        summarize_p32(&s_mean, 0.10),
        summarize_p32(&s_std, 0.10),
        summarize_p32(&s_pos, 0.10),
        summarize_p32(&s_conc, 0.50),
        summarize_p32(&s_el, 0.10),
    ]
}

pub fn compute_stock_row_uninit(
    prof: &StockProfile,
    bg_all: &CrossSectionBg,
    corpus: &PreparedCorpusV2,
    sc: &mut StockScratch,
    out_row: &mut [MaybeUninit<f32>],
) {
    debug_assert_eq!(out_row.len(), TOTAL_FACTORS);

    if !prof.has_any {
        for slot in out_row.iter_mut() {
            slot.write(f32::NAN);
        }
        return;
    }

    let ind = prof.ind_id;
    let l5 = prof.liq5;
    let l10 = prof.liq10;

    for c in 0..N_CURVES {
        for bg in 0..N_BGS {
            sc.ok_z237[c][bg] = false;
            sc.ok_ex237[c][bg] = false;
            sc.pear237_c10[c][bg] = [f32::NAN; 10];
            if prof.ok237[c] {
                if let Some(ex) = bg_all.bg237[c].excess_curve(bg, &prof.p237[c], ind, l5, l10) {
                    sc.ex237[c][bg] = ex;
                    sc.ok_ex237[c][bg] = true;
                    if let Some(z) = zscore_slice_to_f32(&ex) {
                        sc.z237[c][bg] = z;
                        sc.ok_z237[c][bg] = true;
                    }
                }
            }
        }
        for w in 0..N_WIN64 {
            for bg in 0..N_BGS {
                sc.ok_z64[c][w][bg] = false;
                sc.pear64_c10[c][w][bg] = [f32::NAN; 10];
                sc.dtw64w8_c10[c][w][bg] = [f32::NAN; 10];
                if prof.ok64[c][w] {
                    if let Some(ex) =
                        bg_all.bg64[c][w].excess_curve(bg, &prof.p64[c][w], ind, l5, l10)
                    {
                        if let Some(z) = zscore_slice_to_f32(&ex) {
                            sc.z64[c][w][bg] = z;
                            sc.ok_z64[c][w][bg] = true;
                        }
                    }
                }
            }
        }
        for w in 0..N_WIN32 {
            for bg in 0..N_BGS {
                sc.ok_z32[c][w][bg] = false;
                sc.pear32_c10[c][w][bg] = [f32::NAN; 10];
                sc.dtw32w4_c10[c][w][bg] = [f32::NAN; 10];
                sc.dtw32w4_burst[c][w][bg] = f32::NAN;
                if prof.ok32[c][w] {
                    if let Some(ex) =
                        bg_all.bg32[c][w].excess_curve(bg, &prof.p32[c][w], ind, l5, l10)
                    {
                        if let Some(z) = zscore_slice_to_f32(&ex) {
                            sc.z32[c][w][bg] = z;
                            sc.ok_z32[c][w][bg] = true;
                        }
                    }
                }
            }
        }
    }

    let mut wr = UninitRowWriter::new(out_row);

    // ======================== MODULE 1 (9,954) ========================
    for c in 0..N_CURVES {
        for bg in 0..N_BGS {
            if sc.ok_z237[c][bg] {
                let cs = eval_dot_cent(&sc.z237[c][bg], &corpus.cent_237_z);
                let p32 = eval_dot_p32(&sc.z237[c][bg], &corpus.p32_237_z);
                sc.pear237_c10[c][bg] = cs.compact10();
                wr.push_full29(&cs, &p32);
            } else {
                wr.push_nans(29);
            }
        }
        for bg in 0..N_BGS {
            if sc.ok_z64[c][0][bg] {
                let cs = eval_dot_cent(&sc.z64[c][0][bg], &corpus.cent_64_z);
                let p32 = eval_dot_p32(&sc.z64[c][0][bg], &corpus.p32_64_z);
                sc.pear64_c10[c][0][bg] = cs.compact10();
                wr.push_full29(&cs, &p32);
            } else {
                wr.push_nans(29);
            }
        }
        for w in 1..N_WIN64 {
            for bg in 0..N_BGS {
                if sc.ok_z64[c][w][bg] {
                    let cs = eval_dot_cent(&sc.z64[c][w][bg], &corpus.cent_64_z);
                    let p32 = eval_dot_p32(&sc.z64[c][w][bg], &corpus.p32_64_z);
                    sc.pear64_c10[c][w][bg] = cs.compact10();
                    wr.push_mid16(&cs, &p32);
                } else {
                    wr.push_nans(16);
                }
            }
        }
    }

    for c in 0..N_CURVES {
        for w in 0..N_WIN32 {
            for bg in 0..N_BGS {
                if sc.ok_z32[c][w][bg] {
                    let cs = eval_dot_cent(&sc.z32[c][w][bg], &corpus.cent_32_z);
                    let c10 = cs.compact10();
                    sc.pear32_c10[c][w][bg] = c10;
                    wr.push_compact10(&c10);
                    wr.push(cs.ctrl[2]);
                } else {
                    wr.push_nans(11);
                }
            }
        }
    }

    for c in 0..N_CURVES {
        for &bg in &SPEAR_BGS {
            if sc.ok_z237[c][bg] {
                if let Some(rk) = avg_rank_zscore_f32(&sc.z237[c][bg]) {
                    let cs = eval_dot_cent(&rk, &corpus.cent_237_rk);
                    let p32 = eval_dot_p32(&rk, &corpus.p32_237_rk);
                    for i in 0..N_REAL_GENRES {
                        wr.push(cs.g_pref[i]);
                    }
                    wr.push(cs.music_vs_ctrl);
                    wr.push(p32.mean);
                    wr.push(p32.ent);
                } else {
                    wr.push_nans(11);
                }
            } else {
                wr.push_nans(11);
            }
        }
        for w64 in [0usize, 1, 2] {
            for &bg in &SPEAR_BGS {
                if sc.ok_z64[c][w64][bg] {
                    if let Some(rk) = avg_rank_zscore_f32(&sc.z64[c][w64][bg]) {
                        let cs = eval_dot_cent(&rk, &corpus.cent_64_rk);
                        let p32 = eval_dot_p32(&rk, &corpus.p32_64_rk);
                        for i in 0..N_REAL_GENRES {
                            wr.push(cs.g_pref[i]);
                        }
                        wr.push(cs.music_vs_ctrl);
                        wr.push(p32.mean);
                        wr.push(p32.ent);
                    } else {
                        wr.push_nans(11);
                    }
                } else {
                    wr.push_nans(11);
                }
            }
        }
        for &bg in &SPEAR_BGS {
            if sc.ok_z32[c][6][bg] {
                if let Some(rk) = avg_rank_zscore_f32(&sc.z32[c][6][bg]) {
                    let cs = eval_dot_cent(&rk, &corpus.cent_32_rk);
                    let p32 = eval_dot_p32(&rk, &corpus.p32_32_rk);
                    for i in 0..N_REAL_GENRES {
                        wr.push(cs.g_pref[i]);
                    }
                    wr.push(cs.music_vs_ctrl);
                    wr.push(p32.mean);
                    wr.push(p32.ent);
                } else {
                    wr.push_nans(11);
                }
            } else {
                wr.push_nans(11);
            }
        }
    }

    for c in 0..N_CURVES {
        for &bg in &L1Z_BGS {
            if sc.ok_z237[c][bg] {
                let cs = eval_l1z_cent(&sc.z237[c][bg], &corpus.cent_237_z);
                let p32 = eval_l1z_p32(&sc.z237[c][bg], &corpus.p32_237_z);
                for i in 0..N_REAL_GENRES {
                    wr.push(cs.g_pref[i]);
                }
                wr.push(cs.music_vs_ctrl);
                wr.push(p32.mean);
            } else {
                wr.push_nans(10);
            }
        }
        for &bg in &L1Z_BGS {
            if sc.ok_z64[c][0][bg] {
                let cs = eval_l1z_cent(&sc.z64[c][0][bg], &corpus.cent_64_z);
                let p32 = eval_l1z_p32(&sc.z64[c][0][bg], &corpus.p32_64_z);
                for i in 0..N_REAL_GENRES {
                    wr.push(cs.g_pref[i]);
                }
                wr.push(cs.music_vs_ctrl);
                wr.push(p32.mean);
            } else {
                wr.push_nans(10);
            }
        }
        for w32 in [0usize, 1] {
            for &bg in &L1Z_BGS {
                if sc.ok_z32[c][w32][bg] {
                    let cs = eval_l1z_cent(&sc.z32[c][w32][bg], &corpus.cent_32_z);
                    let p32 = eval_l1z_p32(&sc.z32[c][w32][bg], &corpus.p32_32_z);
                    for i in 0..N_REAL_GENRES {
                        wr.push(cs.g_pref[i]);
                    }
                    wr.push(cs.music_vs_ctrl);
                    wr.push(p32.mean);
                } else {
                    wr.push_nans(10);
                }
            }
        }
    }

    for &c in &NONNEG_CURVES {
        if prof.ok237[c] {
            let sims = l1prob_batch16_f32(&prof.p237[c], &corpus.cent_237_l1);
            let cs = summarize_centroids(&sims[..N_CENTROIDS]);
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_abs[i]);
            }
            for i in 0..N_CONTROLS {
                wr.push(cs.ctrl[i]);
            }
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_pref[i]);
            }
            wr.push(cs.music_vs_ctrl);
        } else {
            wr.push_nans(21);
        }
        if prof.ok64[c][0] {
            let sims = l1prob_batch16_f32(&prof.p64[c][0], &corpus.cent_64_l1);
            let cs = summarize_centroids(&sims[..N_CENTROIDS]);
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_abs[i]);
            }
            for i in 0..N_CONTROLS {
                wr.push(cs.ctrl[i]);
            }
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_pref[i]);
            }
            wr.push(cs.music_vs_ctrl);
        } else {
            wr.push_nans(21);
        }
        if prof.ok32[c][0] {
            let sims = l1prob_batch16_f32(&prof.p32[c][0], &corpus.cent_32_l1);
            let cs = summarize_centroids(&sims[..N_CENTROIDS]);
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_abs[i]);
            }
            for i in 0..N_CONTROLS {
                wr.push(cs.ctrl[i]);
            }
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_pref[i]);
            }
            wr.push(cs.music_vs_ctrl);
        } else {
            wr.push_nans(21);
        }
        if prof.ok64[c][1] {
            let sims = l1prob_batch16_f32(&prof.p64[c][1], &corpus.cent_64_l1);
            let cs = summarize_centroids(&sims[..N_CENTROIDS]);
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_abs[i]);
            }
            for i in 0..N_CONTROLS {
                wr.push(cs.ctrl[i]);
            }
            for i in 0..N_REAL_GENRES {
                wr.push(cs.g_pref[i]);
            }
            wr.push(cs.music_vs_ctrl);
        } else {
            wr.push_nans(21);
        }
    }
    debug_assert_eq!(wr.pos, OFFSET_M1_END);

    // ======================== MODULE 2 (6,027) ========================
    for c in 0..N_CURVES {
        let mut full64_cs = [CentroidSummary::nan(); N_BGS];
        if sc.ok_z64[c][0][0] && sc.ok_z64[c][0][1] {
            let (a, b) = eval_dtw_cent_pair::<64, 8>(
                &sc.z64[c][0][0],
                &sc.z64[c][0][1],
                &corpus.cent_64_z,
            );
            full64_cs[0] = a;
            full64_cs[1] = b;
        } else {
            if sc.ok_z64[c][0][0] {
                full64_cs[0] = eval_dtw_cent::<64, 8>(&sc.z64[c][0][0], &corpus.cent_64_z);
            }
            if sc.ok_z64[c][0][1] {
                full64_cs[1] = eval_dtw_cent::<64, 8>(&sc.z64[c][0][1], &corpus.cent_64_z);
            }
        }
        if sc.ok_z64[c][0][2] && sc.ok_z64[c][0][3] {
            let (a, b) = eval_dtw_cent_pair::<64, 8>(
                &sc.z64[c][0][2],
                &sc.z64[c][0][3],
                &corpus.cent_64_z,
            );
            full64_cs[2] = a;
            full64_cs[3] = b;
        } else {
            if sc.ok_z64[c][0][2] {
                full64_cs[2] = eval_dtw_cent::<64, 8>(&sc.z64[c][0][2], &corpus.cent_64_z);
            }
            if sc.ok_z64[c][0][3] {
                full64_cs[3] = eval_dtw_cent::<64, 8>(&sc.z64[c][0][3], &corpus.cent_64_z);
            }
        }
        if sc.ok_z64[c][0][4] {
            full64_cs[4] = eval_dtw_cent::<64, 8>(&sc.z64[c][0][4], &corpus.cent_64_z);
        }
        for bg in 0..N_BGS {
            if sc.ok_z64[c][0][bg] {
                let cs = &full64_cs[bg];
                let p32 = eval_dtw_p32::<64, 8>(&sc.z64[c][0][bg], &corpus.p32_64_z);
                sc.dtw64w8_c10[c][0][bg] = cs.compact10();
                wr.push_full29(cs, &p32);
            } else {
                wr.push_nans(29);
            }
        }
        for w in 1..N_WIN64 {
            let mut cs_w = [CentroidSummary::nan(); N_BGS];
            for &(b0, b1) in &[(0usize, 1usize), (2usize, 3usize)] {
                if sc.ok_z64[c][w][b0] && sc.ok_z64[c][w][b1] {
                    let (a, b) = eval_dtw_cent_pair::<64, 8>(
                        &sc.z64[c][w][b0],
                        &sc.z64[c][w][b1],
                        &corpus.cent_64_z,
                    );
                    cs_w[b0] = a;
                    cs_w[b1] = b;
                } else {
                    if sc.ok_z64[c][w][b0] {
                        cs_w[b0] = eval_dtw_cent::<64, 8>(&sc.z64[c][w][b0], &corpus.cent_64_z);
                    }
                    if sc.ok_z64[c][w][b1] {
                        cs_w[b1] = eval_dtw_cent::<64, 8>(&sc.z64[c][w][b1], &corpus.cent_64_z);
                    }
                }
            }
            if sc.ok_z64[c][w][4] {
                cs_w[4] = eval_dtw_cent::<64, 8>(&sc.z64[c][w][4], &corpus.cent_64_z);
            }
            for bg in 0..N_BGS {
                if sc.ok_z64[c][w][bg] {
                    let cs = &cs_w[bg];
                    let c10 = cs.compact10();
                    sc.dtw64w8_c10[c][w][bg] = c10;
                    wr.push_compact10(&c10);
                    wr.push(cs.ctrl[0]);
                } else {
                    wr.push_nans(11);
                }
            }
        }
    }

    let dtw64bw_specs: [(usize, &[usize]); 4] = [
        (0, &[0, 1, 2]),
        (1, &[0, 1]),
        (2, &[0, 1]),
        (3, &[0, 1]),
    ];
    for c in 0..N_CURVES {
        for &(w, bgs) in &dtw64bw_specs {
            let mut cs4_arr = [CentroidSummary::nan(); 3];
            let mut cs16_arr = [CentroidSummary::nan(); 3];
            if sc.ok_z64[c][w][0] && sc.ok_z64[c][w][1] {
                let (a4, b4) = eval_dtw_cent_pair::<64, 4>(
                    &sc.z64[c][w][0],
                    &sc.z64[c][w][1],
                    &corpus.cent_64_z,
                );
                let (a16, b16) = eval_dtw_cent_pair::<64, 16>(
                    &sc.z64[c][w][0],
                    &sc.z64[c][w][1],
                    &corpus.cent_64_z,
                );
                cs4_arr[0] = a4;
                cs4_arr[1] = b4;
                cs16_arr[0] = a16;
                cs16_arr[1] = b16;
            } else {
                for bg in [0usize, 1usize] {
                    if sc.ok_z64[c][w][bg] {
                        cs4_arr[bg] = eval_dtw_cent::<64, 4>(&sc.z64[c][w][bg], &corpus.cent_64_z);
                        cs16_arr[bg] =
                            eval_dtw_cent::<64, 16>(&sc.z64[c][w][bg], &corpus.cent_64_z);
                    }
                }
            }
            if bgs.len() == 3 && sc.ok_z64[c][w][2] {
                cs4_arr[2] = eval_dtw_cent::<64, 4>(&sc.z64[c][w][2], &corpus.cent_64_z);
                cs16_arr[2] = eval_dtw_cent::<64, 16>(&sc.z64[c][w][2], &corpus.cent_64_z);
            }
            for &bg in bgs {
                if sc.ok_z64[c][w][bg] {
                    let cs4 = &cs4_arr[bg];
                    let cs16 = &cs16_arr[bg];
                    wr.push_compact10(&cs4.compact10());
                    wr.push_compact10(&cs16.compact10());
                    wr.push(cs16.g_mean - cs4.g_mean);
                    wr.push(cs16.music_vs_ctrl - cs4.music_vs_ctrl);
                    wr.push(cs16.ctrl[0] - cs4.ctrl[0]);
                } else {
                    wr.push_nans(23);
                }
            }
        }
    }

    let dtw32w4_specs: [(usize, &[usize]); 8] = [
        (0, &[0, 1, 2, 4]),
        (1, &[0, 1, 2, 4]),
        (2, &[0, 1]),
        (3, &[0, 1]),
        (4, &[0, 1]),
        (5, &[0, 1]),
        (6, &[0, 1, 2, 4]),
        (7, &[0, 1, 2, 4]),
    ];
    for c in 0..N_CURVES {
        for &(w, bgs) in &dtw32w4_specs {
            let mut cs_map = [CentroidSummary::nan(); N_BGS];
            if sc.ok_z32[c][w][0] && sc.ok_z32[c][w][1] {
                let (a, b) = eval_dtw_cent_pair::<32, 4>(
                    &sc.z32[c][w][0],
                    &sc.z32[c][w][1],
                    &corpus.cent_32_z,
                );
                cs_map[0] = a;
                cs_map[1] = b;
            } else {
                for bg in [0usize, 1usize] {
                    if sc.ok_z32[c][w][bg] {
                        cs_map[bg] = eval_dtw_cent::<32, 4>(&sc.z32[c][w][bg], &corpus.cent_32_z);
                    }
                }
            }
            if bgs.len() == 4 {
                if sc.ok_z32[c][w][2] && sc.ok_z32[c][w][4] {
                    let (a, b) = eval_dtw_cent_pair::<32, 4>(
                        &sc.z32[c][w][2],
                        &sc.z32[c][w][4],
                        &corpus.cent_32_z,
                    );
                    cs_map[2] = a;
                    cs_map[4] = b;
                } else {
                    for bg in [2usize, 4usize] {
                        if sc.ok_z32[c][w][bg] {
                            cs_map[bg] =
                                eval_dtw_cent::<32, 4>(&sc.z32[c][w][bg], &corpus.cent_32_z);
                        }
                    }
                }
            }
            for &bg in bgs {
                if sc.ok_z32[c][w][bg] {
                    let cs = &cs_map[bg];
                    let c10 = cs.compact10();
                    sc.dtw32w4_c10[c][w][bg] = c10;
                    sc.dtw32w4_burst[c][w][bg] = cs.ctrl[2];
                    wr.push_compact10(&c10);
                } else {
                    wr.push_nans(10);
                }
            }
        }
    }

    for c in 0..N_CURVES {
        for pair_idx in 0..4usize {
            let w0 = pair_idx * 2;
            let w1 = w0 + 1;
            let (cs0, cs1) = if sc.ok_z32[c][w0][1] && sc.ok_z32[c][w1][1] {
                eval_dtw_cent_pair::<32, 8>(
                    &sc.z32[c][w0][1],
                    &sc.z32[c][w1][1],
                    &corpus.cent_32_z,
                )
            } else {
                let a = if sc.ok_z32[c][w0][1] {
                    eval_dtw_cent::<32, 8>(&sc.z32[c][w0][1], &corpus.cent_32_z)
                } else {
                    CentroidSummary::nan()
                };
                let b = if sc.ok_z32[c][w1][1] {
                    eval_dtw_cent::<32, 8>(&sc.z32[c][w1][1], &corpus.cent_32_z)
                } else {
                    CentroidSummary::nan()
                };
                (a, b)
            };
            for (w, cs8) in [(w0, cs0), (w1, cs1)] {
                if sc.ok_z32[c][w][1] {
                    let c10_8 = cs8.compact10();
                    let c10_4 = sc.dtw32w4_c10[c][w][1];
                    wr.push_compact10(&c10_8);
                    wr.push(c10_8[9] - c10_4[9]);
                    wr.push(c10_8[8] - c10_4[8]);
                    wr.push(cs8.ctrl[2] - sc.dtw32w4_burst[c][w][1]);
                } else {
                    wr.push_nans(13);
                }
            }
        }
    }
    debug_assert_eq!(wr.pos, OFFSET_M2_END);

    // ======================== MODULE 3 (3,570) ========================
    let diff3_pairs: [(usize, usize); 3] = [(1, 0), (2, 1), (4, 1)];
    for c in 0..N_CURVES {
        for &(a, b) in &diff3_pairs {
            wr.push_diff10(&sc.pear237_c10[c][a], &sc.pear237_c10[c][b]);
            wr.push_diff10(&sc.pear64_c10[c][0][a], &sc.pear64_c10[c][0][b]);
            wr.push_diff10(&sc.pear32_c10[c][1][a], &sc.pear32_c10[c][1][b]);
            wr.push_diff10(&sc.pear32_c10[c][6][a], &sc.pear32_c10[c][6][b]);
            wr.push_diff10(&sc.pear64_c10[c][3][a], &sc.pear64_c10[c][3][b]);
        }
        for &(a, b) in &diff3_pairs {
            wr.push_diff10(&sc.dtw64w8_c10[c][0][a], &sc.dtw64w8_c10[c][0][b]);
            wr.push_diff10(&sc.dtw64w8_c10[c][3][a], &sc.dtw64w8_c10[c][3][b]);
        }
        wr.push_diff10(&sc.pear237_c10[c][3], &sc.pear237_c10[c][1]);
        wr.push_diff10(&sc.pear64_c10[c][0][3], &sc.pear64_c10[c][0][1]);
    }

    for c in 0..N_CURVES {
        for bg in 0..N_BGS {
            wr.push_diff10(&sc.pear64_c10[c][2][bg], &sc.pear64_c10[c][1][bg]);
        }
        for bg in 0..N_BGS {
            wr.push_diff10(&sc.pear32_c10[c][6][bg], &sc.pear32_c10[c][1][bg]);
        }
        for bg in 0..N_BGS {
            wr.push_diff10(&sc.pear64_c10[c][3][bg], &sc.pear32_c10[c][7][bg]);
        }
        for bg in 0..N_BGS {
            wr.push_diff10(&sc.pear32_c10[c][5][bg], &sc.pear32_c10[c][2][bg]);
        }
        for bg in [0usize, 1usize] {
            wr.push_diff10(&sc.dtw64w8_c10[c][2][bg], &sc.dtw64w8_c10[c][1][bg]);
        }
        for bg in [0usize, 1usize] {
            wr.push_diff10(&sc.dtw32w4_c10[c][6][bg], &sc.dtw32w4_c10[c][1][bg]);
        }
        for bg in [0usize, 1usize] {
            wr.push_diff10(&sc.dtw64w8_c10[c][3][bg], &sc.dtw32w4_c10[c][7][bg]);
        }
        for bg in [0usize, 1usize] {
            wr.push_diff10(&sc.dtw32w4_c10[c][5][bg], &sc.dtw32w4_c10[c][2][bg]);
        }
    }
    debug_assert_eq!(wr.pos, OFFSET_M3_END);

    // ======================== MODULE 4 (6,768) ========================
    macro_rules! run_motif_block {
        ($K:expr, $P:expr, $cent_field:ident, $p32_field:ident) => {{
            let mut inv_d_all = [[[0.0f32; $P]; 4]; N_CURVES];
            for c in 0..N_CURVES {
                let mut diff_cache = [[f32::NAN; 6]; 4];
                for (bi, &bg) in MOTIF_BGS.iter().enumerate() {
                    if sc.ok_z237[c][bg] {
                        let inv_d = precompute_motif_inv_denoms::<$K, $P>(&sc.z237[c][bg]);
                        inv_d_all[c][bi] = inv_d;
                        let stats7 = run_motif_k_centroids::<$K, $P>(
                            &sc.z237[c][bg],
                            &inv_d,
                            &corpus.$cent_field,
                        );
                        let cs_max = &stats7[0];
                        let cs_p90 = &stats7[1];
                        let cs_mean = &stats7[2];
                        let cs_std = &stats7[3];
                        let cs_pos = &stats7[4];
                        let cs_conc = &stats7[5];
                        let cs_el = &stats7[6];

                        diff_cache[bi] = [
                            cs_max.g_mean,
                            cs_max.music_vs_ctrl,
                            cs_p90.g_mean,
                            cs_pos.g_mean,
                            cs_conc.g_mean,
                            cs_el.g_mean,
                        ];

                        wr.push_cent22(cs_max);
                        if bg != 3 {
                            wr.push_compact10(&cs_p90.compact10());
                        } else {
                            wr.push(cs_p90.g_mean);
                            wr.push(cs_p90.ctrl_mean);
                            wr.push(cs_p90.music_vs_ctrl);
                            wr.push(cs_p90.ctrl[0]);
                            wr.push(cs_p90.ctrl[2]);
                        }
                        if bg != 3 {
                            for i in 0..N_REAL_GENRES {
                                wr.push(cs_pos.g_abs[i]);
                            }
                            wr.push(cs_pos.g_mean);
                            wr.push(cs_pos.music_vs_ctrl);
                        } else {
                            wr.push(cs_pos.g_mean);
                            wr.push(cs_pos.ctrl_mean);
                            wr.push(cs_pos.music_vs_ctrl);
                            wr.push(cs_pos.ctrl[0]);
                            wr.push(cs_pos.ctrl[2]);
                        }
                        if bg != 3 {
                            wr.push_compact10(&cs_conc.compact10());
                        } else {
                            wr.push(cs_conc.g_mean);
                            wr.push(cs_conc.ctrl_mean);
                            wr.push(cs_conc.music_vs_ctrl);
                            wr.push(cs_conc.ctrl[0]);
                            wr.push(cs_conc.ctrl[2]);
                        }
                        if bg != 3 {
                            wr.push_compact10(&cs_el.compact10());
                        } else {
                            wr.push(cs_el.g_mean);
                            wr.push(cs_el.ctrl_mean);
                            wr.push(cs_el.music_vs_ctrl);
                            wr.push(cs_el.ctrl[0]);
                            wr.push(cs_el.ctrl[2]);
                        }
                        wr.push(cs_mean.g_mean);
                        wr.push(cs_mean.music_vs_ctrl);
                        wr.push(cs_mean.ctrl[2]);
                        wr.push(cs_std.g_mean);
                        wr.push(cs_std.music_vs_ctrl);
                        wr.push(cs_std.ctrl[0]);
                    } else {
                        let n_drop = if bg != 3 { 22 + 10 * 4 + 6 } else { 22 + 5 * 4 + 6 };
                        wr.push_nans(n_drop);
                    }
                }
                for (a, b) in [(1usize, 0usize), (2usize, 1usize)] {
                    for j in 0..6 {
                        wr.push(diff_cache[a][j] - diff_cache[b][j]);
                    }
                }
            }
            for &c in &MOTIF_P32_CURVES {
                for (bi, &bg) in MOTIF_BGS.iter().enumerate() {
                    if sc.ok_z237[c][bg] {
                        let p32_7 = run_motif_k_p32::<$K, $P>(
                            &sc.z237[c][bg],
                            &inv_d_all[c][bi],
                            &corpus.$p32_field,
                        );
                        for idx in [0usize, 1, 5, 6] {
                            let s = &p32_7[idx];
                            wr.push(s.mean);
                            wr.push(s.max);
                            wr.push(s.min);
                            wr.push(s.std);
                            wr.push(s.top3);
                            wr.push(s.margin);
                            wr.push(s.ent);
                        }
                        for idx in [2usize, 3, 4] {
                            let s = &p32_7[idx];
                            wr.push(s.mean);
                            wr.push(s.std);
                        }
                    } else {
                        wr.push_nans(34);
                    }
                }
            }
        }};
    }

    run_motif_block!(16, 222, cent_m16, p32_m16);
    run_motif_block!(32, 206, cent_m32, p32_m32);
    run_motif_block!(64, 174, cent_m64, p32_m64);
    debug_assert_eq!(wr.pos, OFFSET_M4_END);

    // ======================== MODULE 5 (4,690) ========================
    for c in 0..N_CURVES {
        let pa_237 = if prof.ok237[c] {
            build_prefix_sum_f64(&prof.p237[c])
        } else {
            [0.0; 238]
        };
        let pa_am64 = if prof.ok64[c][1] {
            build_prefix_sum_f64(&prof.p64[c][1])
        } else {
            [0.0; 238]
        };
        let pa_pm64 = if prof.ok64[c][2] {
            build_prefix_sum_f64(&prof.p64[c][2])
        } else {
            [0.0; 238]
        };
        let pa_open30 = if prof.ok32[c][1] {
            build_prefix_sum_f64(&prof.p32[c][1])
        } else {
            [0.0; 238]
        };
        let pa_close42 = if prof.ok32[c][6] {
            build_prefix_sum_f64(&prof.p32[c][6])
        } else {
            [0.0; 238]
        };
        let pa_mid64 = if prof.ok64[c][3] {
            build_prefix_sum_f64(&prof.p64[c][3])
        } else {
            [0.0; 238]
        };
        let pa_full64 = if prof.ok64[c][0] {
            build_prefix_sum_f64(&prof.p64[c][0])
        } else {
            [0.0; 238]
        };

        for t in 0..4usize {
            let m0 = if prof.ok237[c] {
                if let Some(cond) =
                    bg_all.bg237[c].loo_conductor(t, &prof.p237[c], ind, l5, l10, 3)
                {
                    compute_conductor_metrics_prefixed(&prof.p237[c], &pa_237, &cond)
                } else {
                    [f32::NAN; N_COND_METRICS]
                }
            } else {
                [f32::NAN; N_COND_METRICS]
            };
            sc.cond_core[c][0][t] = m0;
            for j in 0..N_COND_METRICS {
                wr.push(m0[j]);
            }

            let m1 = if prof.ok64[c][1] {
                if let Some(cond) =
                    bg_all.bg64[c][1].loo_conductor(t, &prof.p64[c][1], ind, l5, l10, 3)
                {
                    compute_conductor_metrics_prefixed(&prof.p64[c][1], &pa_am64, &cond)
                } else {
                    [f32::NAN; N_COND_METRICS]
                }
            } else {
                [f32::NAN; N_COND_METRICS]
            };
            sc.cond_core[c][1][t] = m1;
            for j in 0..N_COND_METRICS {
                wr.push(m1[j]);
            }

            let m2 = if prof.ok64[c][2] {
                if let Some(cond) =
                    bg_all.bg64[c][2].loo_conductor(t, &prof.p64[c][2], ind, l5, l10, 3)
                {
                    compute_conductor_metrics_prefixed(&prof.p64[c][2], &pa_pm64, &cond)
                } else {
                    [f32::NAN; N_COND_METRICS]
                }
            } else {
                [f32::NAN; N_COND_METRICS]
            };
            sc.cond_core[c][2][t] = m2;
            for j in 0..N_COND_METRICS {
                wr.push(m2[j]);
            }

            let m3 = if prof.ok32[c][1] {
                if let Some(cond) =
                    bg_all.bg32[c][1].loo_conductor(t, &prof.p32[c][1], ind, l5, l10, 3)
                {
                    compute_conductor_metrics_prefixed(&prof.p32[c][1], &pa_open30, &cond)
                } else {
                    [f32::NAN; N_COND_METRICS]
                }
            } else {
                [f32::NAN; N_COND_METRICS]
            };
            sc.cond_core[c][3][t] = m3;
            for j in 0..N_COND_METRICS {
                wr.push(m3[j]);
            }

            let m4 = if prof.ok32[c][6] {
                if let Some(cond) =
                    bg_all.bg32[c][6].loo_conductor(t, &prof.p32[c][6], ind, l5, l10, 3)
                {
                    compute_conductor_metrics_prefixed(&prof.p32[c][6], &pa_close42, &cond)
                } else {
                    [f32::NAN; N_COND_METRICS]
                }
            } else {
                [f32::NAN; N_COND_METRICS]
            };
            sc.cond_core[c][4][t] = m4;
            for j in 0..N_COND_METRICS {
                wr.push(m4[j]);
            }

            let m5 = if prof.ok64[c][3] {
                if let Some(cond) =
                    bg_all.bg64[c][3].loo_conductor(t, &prof.p64[c][3], ind, l5, l10, 3)
                {
                    compute_conductor_metrics_prefixed(&prof.p64[c][3], &pa_mid64, &cond)
                } else {
                    [f32::NAN; N_COND_METRICS]
                }
            } else {
                [f32::NAN; N_COND_METRICS]
            };
            sc.cond_core[c][5][t] = m5;
            for j in 0..N_COND_METRICS {
                wr.push(m5[j]);
            }

            if t < 2 {
                let mf = if prof.ok64[c][0] {
                    if let Some(cond) =
                        bg_all.bg64[c][0].loo_conductor(t, &prof.p64[c][0], ind, l5, l10, 3)
                    {
                        compute_conductor_metrics_prefixed(&prof.p64[c][0], &pa_full64, &cond)
                    } else {
                        [f32::NAN; N_COND_METRICS]
                    }
                } else {
                    [f32::NAN; N_COND_METRICS]
                };
                for j in 0..N_COND_METRICS {
                    wr.push(mf[j]);
                }
            }
        }
    }

    for c in 0..N_CURVES {
        for cw in 0..6usize {
            let mmkt = &sc.cond_core[c][cw][0];
            let mind = &sc.cond_core[c][cw][1];
            let mliq5 = &sc.cond_core[c][cw][2];
            let mliq10 = &sc.cond_core[c][cw][3];
            for &idx in &COND_DIV10_IDX {
                wr.push(mind[idx] - mmkt[idx]);
            }
            for &idx in &COND_DIV10_IDX {
                wr.push(mliq10[idx] - mmkt[idx]);
            }
            for &idx in &COND_DIV6_IDX {
                wr.push(mind[idx] - mliq5[idx]);
            }
        }
    }

    for c in 0..N_CURVES {
        for t in 0..4usize {
            let mam = &sc.cond_core[c][1][t];
            let mpm = &sc.cond_core[c][2][t];
            let mop = &sc.cond_core[c][3][t];
            let mcl = &sc.cond_core[c][4][t];
            for &idx in &COND_DIV6_IDX {
                wr.push(mpm[idx] - mam[idx]);
            }
            for &idx in &COND_DIV6_IDX {
                wr.push(mcl[idx] - mop[idx]);
            }
        }
    }

    for c in 0..N_CURVES {
        for &bg in &SHAPE_BGS {
            if sc.ok_ex237[c][bg] {
                let sh = compute_macro_shape6(&sc.ex237[c][bg]);
                for j in 0..6 {
                    wr.push(sh[j]);
                }
            } else {
                wr.push_nans(6);
            }
        }
    }

    assert_eq!(wr.pos, TOTAL_FACTORS, "逐股写出列数与总因子数不符");
}
