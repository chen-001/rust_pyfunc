//! Single Source of Truth for all ~30,000 factor names, module structure, and CS-standardization indices.

use super::corpus::{CorpusV2, CENTROID_SHORT, N_CENTROIDS, N_REAL_GENRES};
use super::fft::{PHYS_PERIOD_NAMES_1S, PHYS_PERIOD_NAMES_3S};
use std::collections::HashSet;

pub const N_WINDOWS: usize = 13;
pub const WINDOW_NAMES: [&str; N_WINDOWS] = [
    "full", "am", "pm", "o15", "o30", "am1", "am2", "midam", "prenoon", "pmo30", "pm1", "pmmid",
    "tail42",
];
// Continuous auction relative microsecond bounds [lo, hi) in [0, 14_220_000_000]
pub const WINDOW_BOUNDS_US: [(i64, i64); N_WINDOWS] = [
    (0, 14_220_000_000),              // 0: full (237m)
    (0, 7_200_000_000),               // 1: am (120m)
    (7_200_000_000, 14_220_000_000),  // 2: pm (117m)
    (0, 900_000_000),                 // 3: o15 (15m)
    (0, 1_800_000_000),               // 4: o30 (30m)
    (0, 3_600_000_000),               // 5: am1 (60m)
    (3_600_000_000, 7_200_000_000),   // 6: am2 (60m)
    (1_800_000_000, 5_400_000_000),   // 7: midam (60m)
    (5_400_000_000, 7_200_000_000),   // 8: prenoon (30m)
    (7_200_000_000, 9_000_000_000),   // 9: pmo30 (30m)
    (7_200_000_000, 10_800_000_000),  // 10: pm1 (60m)
    (9_000_000_000, 12_600_000_000),  // 11: pmmid (60m)
    (11_700_000_000, 14_220_000_000), // 12: tail42 (42m)
];

// Core window subset
pub const WIN_3: [usize; 3] = [0, 4, 12]; // full, o30, tail42

// 4 cross-window drifts: (name, w_hi, w_lo) => val[w_hi] - val[w_lo]
pub const DRIFTS_4: [(&str, usize, usize); 4] = [
    ("pm_m_am", 2, 1),
    ("tail_m_o30", 12, 4),
    ("am2_m_am1", 6, 5),
    ("pmmid_m_pmo30", 11, 9),
];

// Module A1 streams (6)
pub const EVSPEC_STREAMS: [&str; 6] = ["txa", "txb", "txs", "txl", "obm", "obq"];
pub const EVSPEC_XSTR: [(&str, usize, usize); 4] = [
    ("txb_m_txs", 1, 2),
    ("txl_m_txa", 3, 0),
    ("obm_m_txa", 4, 0),
    ("obq_m_obm", 5, 4),
];
pub const EVSPEC_PHYS_NAMES: [&str; 9] = [
    "slope", "slope_lo", "slope_hi", "slope_curv", "flatness", "centroid", "bw", "rolloff85",
    "low_hi_diff",
];
pub const EVSPEC_CTRL_NAMES: [&str; 6] = [
    "real_mean", "real_max", "net_ctrl", "vs_p3s", "vs_burst", "burst_m_p3s",
];
pub const EVSPEC_P32_AGG_NAMES: [&str; 5] = [
    "p32_jsd_mean", "p32_jsd_max", "p32_jsd_std", "p32_cos_mean", "p32_l1_mean",
];

// Module A2 physical clock channels & windows
pub const PHYS_WIN_NAMES: [&str; 5] = ["full", "am", "pm", "o30", "tail42"];
pub const PHYS_1S_CHS: [&str; 6] = ["tcnt", "tamt", "tbamt", "tsamt", "toib", "tret"];
pub const PHYS_3S_CHS: [&str; 4] = ["omid", "osp", "odep", "oofi"];
pub const PHYS_GLOBAL_NAMES: [&str; 8] = [
    "conc", "top_share", "hhi", "ent", "short_vs_long", "mult3s", "pslope", "pflat",
];
pub const PHYS_DRIFTS_4: [(&str, usize, usize); 4] = [
    ("pm_m_am", 2, 1),
    ("tail_m_o30", 4, 3),
    ("tail_m_full", 4, 0),
    ("o30_m_full", 3, 0),
];
pub const PHYS_1S_XCH: [(&str, usize, usize); 4] = [
    ("tbamt_m_tsamt", 2, 3),
    ("tamt_m_tcnt", 1, 0),
    ("toib_m_tamt", 4, 1),
    ("tret_m_tamt", 5, 1),
];
pub const PHYS_3S_XCH: [(&str, usize, usize); 2] = [("omid_m_osp", 0, 1), ("odep_m_oofi", 2, 3)];

// Module B streams & motif names
pub const TRI_STREAMS: [&str; 6] = ["txa", "txb", "txs", "txl", "obm", "obs"];
pub const TRI_XSTR: [(&str, usize, usize); 4] = [
    ("txb_m_txs", 1, 2),
    ("txl_m_txa", 3, 0),
    ("obm_m_txa", 4, 0),
    ("obs_m_obm", 5, 4),
];
pub const TRIGRAM_27_NAMES: [&str; 27] = [
    "SSS", "SSM", "SSL", "SMS", "SMM", "SML", "SLS", "SLM", "SLL",
    "MSS", "MSM", "MSL", "MMS", "MMM", "MML", "MLS", "MLM", "MLL",
    "LSS", "LSM", "LSL", "LMS", "LMM", "LML", "LLS", "LLM", "LLL",
];
pub const TRI_CLUSTER_NAMES: [&str; 10] = [
    "knock", "mech", "swing", "ritard", "accel", "palin", "stop", "dshort",
    "acc_m_rit", "swg_m_mch",
];
pub const TRI_INFO_NAMES: [&str; 8] = [
    "h_tri", "h_bi", "h_uni", "h1_cond", "h2_cond", "pred_gain", "lz_u", "lz_ent_rat",
];
pub const TRI_HEDGE_NAMES: [&str; 8] = [
    "jsd_real_mean", "jsd_net_ctrl", "jsd_vs_burst", "jsd_vs_p3s",
    "tfidf_real_mean", "tfidf_net_ctrl", "h_gro_bar", "h_mar_cho",
];
pub const TRI_P32_AGG_NAMES: [&str; 5] = [
    "p32_jsd_mean", "p32_jsd_max", "p32_tfidf_mean", "p32_tfidf_max", "p32_l1_mean",
];

// Module C: 48 movement/bar trajectories
pub const N_TRAJ: usize = 48;
pub const TRAJ_NAMES: [&str; N_TRAJ] = [
    // 0..8: 8 real genres micro sim
    "g_bar", "g_cla", "g_rom", "g_gro", "g_chi", "g_mar", "g_cho", "g_jig",
    // 8..12: 4 controls micro sim
    "c_met", "c_poi", "c_bst", "c_p3s",
    // 12..20: 8 real genres dual-voice sim
    "dv_bar", "dv_cla", "dv_rom", "dv_gro", "dv_chi", "dv_mar", "dv_cho", "dv_jig",
    // 20..26: 6 native tx rhythm
    "tx_spvi", "tx_mpvi", "tx_ent", "tx_npvi", "tx_slope", "tx_alt",
    // 26..32: 6 native ob rhythm
    "ob_mpvi", "ob_ment", "ob_alt", "ob_spmn", "ob_spst", "ob_ofi",
    // 32..40: 8 de-baselined genre prefs
    "p_bar", "p_cla", "p_rom", "p_gro", "p_chi", "p_mar", "p_cho", "p_jig",
    // 40..48: 8 trading volume/price state
    "st_amt", "st_cnt", "st_ret", "st_amp", "st_oib", "st_big", "st_mchg", "st_xlag0",
];

// Exact 18 leading + 3 trailing unary feature suffixes matching features_core::extract_features_col_major_f32(with_threshold_counts=false, with_curvature=true)
pub const FC_UNARY_HEAD: [&str; 18] = [
    "mean", "median", "std", "skew", "kurt", "p5", "p25", "p75", "p95", "iqr", "cv",
    "ac1", "ac1_abs", "trend", "curv", "quad", "pdiff", "pratio",
];
pub const FC_UNARY_TAIL: [&str; 3] = ["lz", "ent1d", "maxrp"];
pub const MOV_POS_NAMES: [&str; 4] = ["fl_diff", "ampm_diff", "peak_pos", "trough_pos"];

pub struct Schema {
    pub names: Vec<String>,
    pub n_base: usize,
    pub n_cs_src: usize,
    pub n_total: usize,
    pub cs_source_indices: Vec<usize>,
}

impl Schema {
    pub fn build(corpus: &CorpusV2) -> Self {
        let mut names = Vec::with_capacity(32_000);
        let mut cs_source_indices = Vec::with_capacity(2_500);

        let mut push = |name: String, is_cs_core: bool| {
            let idx = names.len();
            names.push(name);
            if is_cs_core {
                cs_source_indices.push(idx);
            }
        };

        // ====================================================================
        // Module A1: Event-Domain 16/8-Band 1/f Spectral Rhythm (evspec_*)
        // ====================================================================
        for s_idx in 0..6 {
            let sn = EVSPEC_STREAMS[s_idx];
            for w_idx in 0..N_WINDOWS {
                let wn = WINDOW_NAMES[w_idx];
                let in_w3 = matches!(w_idx, 0 | 4 | 12);
                let in_fap = matches!(w_idx, 0 | 1 | 2);
                let in_w5 = matches!(w_idx, 0 | 1 | 2 | 4 | 12);

                // 1) 9 spectral physics scalars
                for pn in EVSPEC_PHYS_NAMES {
                    push(format!("evspec_{sn}_{wn}_{pn}"), in_w3);
                }
                // 2) Raw spec_bands_16 (w3) or spec_bands_8 (other 10 windows)
                if in_w3 {
                    for b in 0..16 {
                        push(format!("evspec_{sn}_{wn}_b16_{b:02}"), false);
                    }
                } else {
                    for b in 0..8 {
                        push(format!("evspec_{sn}_{wn}_b8_{b}"), false);
                    }
                }
                // 3) 12 centroids JSD16 (all 13 windows)
                for c in 0..N_CENTROIDS {
                    let cs = CENTROID_SHORT[c];
                    push(format!("evspec_{sn}_{wn}_j16_{cs}"), false);
                }
                // 4) 12 centroids Cos16 & L1-16 (full, am, pm)
                if in_fap {
                    for c in 0..N_CENTROIDS {
                        push(format!("evspec_{sn}_{wn}_c16_{}", CENTROID_SHORT[c]), false);
                    }
                    for c in 0..N_CENTROIDS {
                        push(format!("evspec_{sn}_{wn}_l16_{}", CENTROID_SHORT[c]), false);
                    }
                }
                // 5) 12 centroids JSD8 (w5)
                if in_w5 {
                    for c in 0..N_CENTROIDS {
                        push(format!("evspec_{sn}_{wn}_j8_{}", CENTROID_SHORT[c]), false);
                    }
                }
                // 6) 8 de-baselined genre prefs (JSD16)
                for g in 0..N_REAL_GENRES {
                    push(format!("evspec_{sn}_{wn}_pref_{}", CENTROID_SHORT[g]), in_w3);
                }
                // 7) 6 control contrasts
                for cn in EVSPEC_CTRL_NAMES {
                    push(format!("evspec_{sn}_{wn}_{cn}"), in_w3);
                }
                // 8) 32 real pieces (full only: JSD16 & Cos16 all 6 streams; L1-16 on txa & obm)
                if w_idx == 0 {
                    for p in &corpus.real_pieces {
                        push(format!("evspec_{sn}_full_pjsd_{}", p.id), false);
                    }
                    for p in &corpus.real_pieces {
                        push(format!("evspec_{sn}_full_pcos_{}", p.id), false);
                    }
                    if s_idx == 0 || s_idx == 4 {
                        for p in &corpus.real_pieces {
                            push(format!("evspec_{sn}_full_pl1_{}", p.id), false);
                        }
                    }
                }
                // 9) 5 piece-32 summary aggs (all 13 windows)
                for an in EVSPEC_P32_AGG_NAMES {
                    push(format!("evspec_{sn}_{wn}_{an}"), false);
                }
            }
        }
        // A1 Drifts: 6 streams × 4 drifts × (9 physics + 12 JSD16 + 8 prefs + 4 contrasts = 33)
        for s_idx in 0..6 {
            let sn = EVSPEC_STREAMS[s_idx];
            for (d_idx, &(dn, _, _)) in DRIFTS_4.iter().enumerate() {
                let key_d = d_idx < 2; // pm_m_am, tail_m_o30
                for pn in EVSPEC_PHYS_NAMES {
                    push(format!("evspec_drift_{sn}_{dn}_{pn}"), key_d);
                }
                for c in 0..N_CENTROIDS {
                    push(format!("evspec_drift_{sn}_{dn}_j16_{}", CENTROID_SHORT[c]), false);
                }
                for g in 0..N_REAL_GENRES {
                    push(format!("evspec_drift_{sn}_{dn}_pref_{}", CENTROID_SHORT[g]), false);
                }
                for cn in &EVSPEC_CTRL_NAMES[0..4] {
                    push(format!("evspec_drift_{sn}_{dn}_{cn}"), key_d);
                }
            }
        }
        // A1 Cross-stream contrasts: 4 pairs × 3 windows (full, o30, tail42) × 32
        for &(xn, _, _) in &EVSPEC_XSTR {
            for &w_idx in &WIN_3 {
                let wn = WINDOW_NAMES[w_idx];
                for pn in EVSPEC_PHYS_NAMES {
                    push(format!("evspec_xstr_{xn}_{wn}_{pn}"), false);
                }
                for c in 0..N_CENTROIDS {
                    push(format!("evspec_xstr_{xn}_{wn}_j16_{}", CENTROID_SHORT[c]), false);
                }
                for g in 0..N_REAL_GENRES {
                    push(format!("evspec_xstr_{xn}_{wn}_pref_{}", CENTROID_SHORT[g]), false);
                }
                for cn in &EVSPEC_CTRL_NAMES[2..5] {
                    push(format!("evspec_xstr_{xn}_{wn}_{cn}"), false);
                }
            }
        }

        // ====================================================================
        // Module A2: A-Share Physical Clock Harmonics (phys_*)
        // ====================================================================
        // 1s trade grids: 6 channels × 5 windows
        for ch_idx in 0..6 {
            let ch = PHYS_1S_CHS[ch_idx];
            for w_idx in 0..5 {
                let wn = PHYS_WIN_NAMES[w_idx];
                let core_w = w_idx == 0 || w_idx == 4; // full, tail42
                for p in 0..10 {
                    let core_p = core_w && matches!(p, 0 | 1 | 3 | 5 | 7 | 9); // 3s,6s,15s,60s,5m,30m
                    push(format!("phys_{ch}_{wn}_e_{}", PHYS_PERIOD_NAMES_1S[p]), core_p);
                }
                for p in 0..10 {
                    let core_p = core_w && matches!(p, 0 | 1 | 3 | 5 | 7 | 9);
                    push(format!("phys_{ch}_{wn}_snr_{}", PHYS_PERIOD_NAMES_1S[p]), core_p);
                }
                for p in 1..10 {
                    push(format!("phys_{ch}_{wn}_r3s_{}", PHYS_PERIOD_NAMES_1S[p]), false);
                }
                for (gi, gn) in PHYS_GLOBAL_NAMES.iter().enumerate() {
                    let core_g = (w_idx == 0 || w_idx == 3 || w_idx == 4) && gi < 7;
                    push(format!("phys_{ch}_{wn}_{gn}"), core_g);
                }
            }
        }
        // 3s orderbook grids: 4 channels × 5 windows
        for ch_idx in 0..4 {
            let ch = PHYS_3S_CHS[ch_idx];
            for w_idx in 0..5 {
                let wn = PHYS_WIN_NAMES[w_idx];
                let core_w = w_idx == 0 || w_idx == 4;
                for p in 0..9 {
                    let core_p = core_w && matches!(p, 0 | 2 | 4 | 6 | 8); // 6s,15s,60s,5m,30m
                    push(format!("phys_{ch}_{wn}_e_{}", PHYS_PERIOD_NAMES_3S[p]), core_p);
                }
                for p in 0..9 {
                    let core_p = core_w && matches!(p, 0 | 2 | 4 | 6 | 8);
                    push(format!("phys_{ch}_{wn}_snr_{}", PHYS_PERIOD_NAMES_3S[p]), core_p);
                }
                for p in 1..9 {
                    push(format!("phys_{ch}_{wn}_r6s_{}", PHYS_PERIOD_NAMES_3S[p]), false);
                }
                for (gi, gn) in PHYS_GLOBAL_NAMES.iter().enumerate() {
                    let core_g = core_w && gi < 6;
                    push(format!("phys_{ch}_{wn}_{gn}"), core_g);
                }
            }
        }
        // Physical clock drifts (4 drifts × 6 trade + 4 ob)
        for ch_idx in 0..6 {
            let ch = PHYS_1S_CHS[ch_idx];
            for (d_idx, &(dn, _, _)) in PHYS_DRIFTS_4.iter().enumerate() {
                let key_d = d_idx < 2 && ch_idx < 4;
                for p in 0..10 {
                    push(
                        format!("phys_drift_{ch}_{dn}_e_{}", PHYS_PERIOD_NAMES_1S[p]),
                        key_d && matches!(p, 0 | 3 | 5 | 7),
                    );
                }
                for p in 0..10 {
                    push(
                        format!("phys_drift_{ch}_{dn}_snr_{}", PHYS_PERIOD_NAMES_1S[p]),
                        key_d && matches!(p, 0 | 3 | 5 | 7),
                    );
                }
                for gi in 0..6 {
                    push(
                        format!("phys_drift_{ch}_{dn}_{}", PHYS_GLOBAL_NAMES[gi]),
                        key_d && (gi == 4 || gi == 5),
                    );
                }
            }
        }
        for ch_idx in 0..4 {
            let ch = PHYS_3S_CHS[ch_idx];
            for &(dn, _, _) in &PHYS_DRIFTS_4 {
                for p in 0..9 {
                    push(format!("phys_drift_{ch}_{dn}_e_{}", PHYS_PERIOD_NAMES_3S[p]), false);
                }
                for p in 0..9 {
                    push(format!("phys_drift_{ch}_{dn}_snr_{}", PHYS_PERIOD_NAMES_3S[p]), false);
                }
                for gi in 0..6 {
                    push(format!("phys_drift_{ch}_{dn}_{}", PHYS_GLOBAL_NAMES[gi]), false);
                }
            }
        }
        // Physical clock cross-channel contrasts (full, o30, tail42)
        for &(xn, _, _) in &PHYS_1S_XCH {
            for &wi in &[0usize, 3, 4] {
                let wn = PHYS_WIN_NAMES[wi];
                for p in 0..10 {
                    push(format!("phys_xch_{xn}_{wn}_e_{}", PHYS_PERIOD_NAMES_1S[p]), false);
                }
                for p in 0..10 {
                    push(format!("phys_xch_{xn}_{wn}_snr_{}", PHYS_PERIOD_NAMES_1S[p]), false);
                }
                for gi in &[0usize, 4, 5, 6] {
                    push(format!("phys_xch_{xn}_{wn}_{}", PHYS_GLOBAL_NAMES[*gi]), false);
                }
            }
        }
        for &(xn, _, _) in &PHYS_3S_XCH {
            for &wi in &[0usize, 3, 4] {
                let wn = PHYS_WIN_NAMES[wi];
                for p in 0..9 {
                    push(format!("phys_xch_{xn}_{wn}_e_{}", PHYS_PERIOD_NAMES_3S[p]), false);
                }
                for p in 0..9 {
                    push(format!("phys_xch_{xn}_{wn}_snr_{}", PHYS_PERIOD_NAMES_3S[p]), false);
                }
                for gi in &[0usize, 4, 5, 6] {
                    push(format!("phys_xch_{xn}_{wn}_{}", PHYS_GLOBAL_NAMES[*gi]), false);
                }
            }
        }

        // ====================================================================
        // Module B: 27-Trigram Motif Bag-of-Words & Beat Info Theory (tri_*)
        // ====================================================================
        for s_idx in 0..6 {
            let sn = TRI_STREAMS[s_idx];
            for w_idx in 0..N_WINDOWS {
                let wn = WINDOW_NAMES[w_idx];
                let in_w3 = matches!(w_idx, 0 | 4 | 12);
                let in_fap = matches!(w_idx, 0 | 1 | 2);
                let in_w5 = matches!(w_idx, 0 | 1 | 2 | 4 | 12);
                let core_w = w_idx == 0 || w_idx == 12; // full, tail42

                // 1) 27 individual trigrams on w3
                if in_w3 {
                    for t in 0..27 {
                        push(format!("tri_{sn}_{wn}_m_{}", TRIGRAM_27_NAMES[t]), false);
                    }
                }
                // 2) 10 classic motif clusters + hedges (all 13 windows)
                for cn in TRI_CLUSTER_NAMES {
                    push(format!("tri_{sn}_{wn}_cl_{cn}"), core_w);
                }
                // 3) 8 info-theory metrics (all 13 windows)
                for inf in TRI_INFO_NAMES {
                    push(format!("tri_{sn}_{wn}_inf_{inf}"), in_w3);
                }
                // 4) 12 centroids JSD27 & TF-IDF Cos27 (all 13 windows)
                for c in 0..N_CENTROIDS {
                    push(format!("tri_{sn}_{wn}_j27_{}", CENTROID_SHORT[c]), false);
                }
                for c in 0..N_CENTROIDS {
                    push(format!("tri_{sn}_{wn}_tf_{}", CENTROID_SHORT[c]), false);
                }
                // 5) 12 centroids raw Cos27 & L1-27 (full, am, pm)
                if in_fap {
                    for c in 0..N_CENTROIDS {
                        push(format!("tri_{sn}_{wn}_c27_{}", CENTROID_SHORT[c]), false);
                    }
                    for c in 0..N_CENTROIDS {
                        push(format!("tri_{sn}_{wn}_l27_{}", CENTROID_SHORT[c]), false);
                    }
                }
                // 6) 8 de-baselined genre prefs on TF-IDF27 (all 13 windows)
                for g in 0..N_REAL_GENRES {
                    push(format!("tri_{sn}_{wn}_tpref_{}", CENTROID_SHORT[g]), core_w);
                }
                // 7) 8 de-baselined genre prefs on JSD27 (w5)
                if in_w5 {
                    for g in 0..N_REAL_GENRES {
                        push(format!("tri_{sn}_{wn}_jpref_{}", CENTROID_SHORT[g]), false);
                    }
                }
                // 8) 8 hedges & control contrasts (all 13 windows)
                for hn in TRI_HEDGE_NAMES {
                    push(format!("tri_{sn}_{wn}_{hn}"), core_w);
                }
                // 9) 32 real pieces (full only: JSD27 & TF-IDF all 6 streams; Cos27 & L1 on txa & obm)
                if w_idx == 0 {
                    for p in &corpus.real_pieces {
                        push(format!("tri_{sn}_full_pjsd_{}", p.id), false);
                    }
                    for p in &corpus.real_pieces {
                        push(format!("tri_{sn}_full_ptf_{}", p.id), false);
                    }
                    if s_idx == 0 || s_idx == 4 {
                        for p in &corpus.real_pieces {
                            push(format!("tri_{sn}_full_pcos_{}", p.id), false);
                        }
                        for p in &corpus.real_pieces {
                            push(format!("tri_{sn}_full_pl1_{}", p.id), false);
                        }
                    }
                }
                // 10) 5 piece-32 summary aggs (all 13 windows)
                for an in TRI_P32_AGG_NAMES {
                    push(format!("tri_{sn}_{wn}_{an}"), false);
                }
            }
        }
        // Module B Drifts: 6 streams × 4 drifts × (10 clusters + 8 info + 12 TF-IDF + 8 tpref + 4 hedges = 42)
        for s_idx in 0..6 {
            let sn = TRI_STREAMS[s_idx];
            for (d_idx, &(dn, _, _)) in DRIFTS_4.iter().enumerate() {
                let key_d = d_idx < 2;
                for cn in TRI_CLUSTER_NAMES {
                    push(format!("tri_drift_{sn}_{dn}_cl_{cn}"), false);
                }
                for inf in TRI_INFO_NAMES {
                    push(format!("tri_drift_{sn}_{dn}_inf_{inf}"), key_d);
                }
                for c in 0..N_CENTROIDS {
                    push(format!("tri_drift_{sn}_{dn}_tf_{}", CENTROID_SHORT[c]), false);
                }
                for g in 0..N_REAL_GENRES {
                    push(format!("tri_drift_{sn}_{dn}_tpref_{}", CENTROID_SHORT[g]), false);
                }
                for hn in &[TRI_HEDGE_NAMES[1], TRI_HEDGE_NAMES[5], TRI_HEDGE_NAMES[6], TRI_HEDGE_NAMES[7]] {
                    push(format!("tri_drift_{sn}_{dn}_{hn}"), key_d);
                }
            }
        }
        // Module B Cross-stream contrasts: 4 pairs × 3 windows (full, o30, tail42) × 38
        for &(xn, _, _) in &TRI_XSTR {
            for &w_idx in &WIN_3 {
                let wn = WINDOW_NAMES[w_idx];
                for cn in TRI_CLUSTER_NAMES {
                    push(format!("tri_xstr_{xn}_{wn}_cl_{cn}"), false);
                }
                for inf in TRI_INFO_NAMES {
                    push(format!("tri_xstr_{xn}_{wn}_inf_{inf}"), false);
                }
                for c in 0..N_CENTROIDS {
                    push(format!("tri_xstr_{xn}_{wn}_tf_{}", CENTROID_SHORT[c]), false);
                }
                for g in 0..N_REAL_GENRES {
                    push(format!("tri_xstr_{xn}_{wn}_tpref_{}", CENTROID_SHORT[g]), false);
                }
            }
        }

        // ====================================================================
        // Module C: 16-Movement & 32-Bar Trajectories × features_core + Co-Movement
        // ====================================================================
        // Helper closure for one scale (mov16 or mov32) matching extract_features_col_major_f32 EXACTLY
        for &(prefix, cs_mode) in &[("mov16", 1u8), ("mov32", 2u8)] {
            // 18 head unary groups × 48
            for (gi, sfx) in FC_UNARY_HEAD.iter().enumerate() {
                let is_core_stat = if cs_mode == 1 {
                    // mean(0), std(2), trend(13), curv(14), quad(15)
                    matches!(gi, 0 | 2 | 13 | 14 | 15)
                } else {
                    // mov32: trend(13), curv(14)
                    matches!(gi, 13 | 14)
                };
                for t in 0..N_TRAJ {
                    push(format!("{prefix}_unary_{}_{sfx}", TRAJ_NAMES[t]), is_core_stat);
                }
            }
            // 1,128 upper-triangular pairwise correlations
            for i in 0..N_TRAJ {
                for j in (i + 1)..N_TRAJ {
                    // CS-standardize key music-vs-trading-state co-movements on mov16:
                    // genre prefs (32..40) & controls (8..12) × trading states (40..48) = 96 pairs
                    let is_core_corr = cs_mode == 1
                        && j >= 40
                        && ((i >= 32 && i < 40) || (i >= 8 && i < 12));
                    push(
                        format!("{prefix}_corr_{}__{}", TRAJ_NAMES[i], TRAJ_NAMES[j]),
                        is_core_corr,
                    );
                }
            }
            // 3 tail unary groups × 48 (lz, ent1d, maxrp)
            for (gi, sfx) in FC_UNARY_TAIL.iter().enumerate() {
                let is_core_stat = if cs_mode == 1 {
                    gi == 0 || gi == 2 // lz, maxrp
                } else {
                    gi == 0 // mov32 lz
                };
                for t in 0..N_TRAJ {
                    push(format!("{prefix}_unary_{}_{sfx}", TRAJ_NAMES[t]), is_core_stat);
                }
            }
            // 4 extra movement/bar position features × 48
            for (pi, pn) in MOV_POS_NAMES.iter().enumerate() {
                let is_core_pos = cs_mode == 1 && (pi == 1 || pi == 2); // ampm_diff, peak_pos
                for t in 0..N_TRAJ {
                    push(format!("{prefix}_pos_{}_{pn}", TRAJ_NAMES[t]), is_core_pos);
                }
            }
        }
        // movd = mov32 - mov16: 18 head unary + 1128 corr + 3 tail unary + 2 pos (ampm_diff, peak_pos)
        for (gi, sfx) in FC_UNARY_HEAD.iter().enumerate() {
            let is_core = gi == 2 || gi == 13; // std diff, trend diff
            for t in 0..N_TRAJ {
                push(format!("movd_unary_{}_{sfx}", TRAJ_NAMES[t]), is_core);
            }
        }
        for i in 0..N_TRAJ {
            for j in (i + 1)..N_TRAJ {
                push(format!("movd_corr_{}__{}", TRAJ_NAMES[i], TRAJ_NAMES[j]), false);
            }
        }
        for sfx in FC_UNARY_TAIL {
            for t in 0..N_TRAJ {
                push(format!("movd_unary_{}_{sfx}", TRAJ_NAMES[t]), false);
            }
        }
        for pn in &[MOV_POS_NAMES[1], MOV_POS_NAMES[2]] {
            for t in 0..N_TRAJ {
                push(format!("movd_pos_{}_{pn}", TRAJ_NAMES[t]), false);
            }
        }

        let n_base = names.len();
        let n_cs_src = cs_source_indices.len();

        // ====================================================================
        // Module D: 3 Cross-Sectional Standardizations (xsm, xsi, xsa)
        // ====================================================================
        let src_names: Vec<String> = cs_source_indices
            .iter()
            .map(|&idx| names[idx].clone())
            .collect();
        for scope in ["xsm", "xsi", "xsa"] {
            for base_name in &src_names {
                names.push(format!("{scope}_{base_name}"));
            }
        }

        let n_total = names.len();

        // Hard compile/startup sanity checks: uniqueness & budget
        let uniq: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
        assert_eq!(uniq.len(), n_total, "duplicate factor names detected!");
        assert!(
            (26_000..=33_000).contains(&n_total),
            "n_total={n_total} outside [26000, 33000] (n_base={n_base}, n_cs_src={n_cs_src})"
        );

        Self {
            names,
            n_base,
            n_cs_src,
            n_total,
            cs_source_indices,
        }
    }
}
