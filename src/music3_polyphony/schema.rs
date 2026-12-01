use super::corpus::{CENTROID_SHORT, GENRE_SHORT, HEDGE_PAIRS, N_CENTROIDS, N_HEDGES};
use super::polyphony::{SessionTier, N_CROSS_BASE, N_CROSS_FULL, N_UNIV};
use std::collections::HashSet;

pub const N_CHANNELS: usize = 8;
pub const N_SESSIONS: usize = 13;
pub const N_DRIFTS: usize = 4;
pub const N_CROSS_MODES: usize = 4;
pub const N_MIRROR_PAIRS: usize = 7;

pub const PER_CH_COLS: usize = 2448;
pub const N_PER_STOCK_COLS: usize = N_CHANNELS * PER_CH_COLS; // 19,584
pub const N_CROSS_COLS: usize = 3404;
pub const N_MIRROR_COLS: usize = 5592;
pub const N_ZSCALE_COLS: usize = 3192;
pub const N_TOTAL_COLS: usize = N_PER_STOCK_COLS + N_CROSS_COLS + N_MIRROR_COLS + N_ZSCALE_COLS; // 31,772

pub const CHANNEL_NAMES: [&str; N_CHANNELS] = [
    "txbsamt",
    "txbscnt",
    "txbigsml",
    "txupdn",
    "obl5abs",
    "obl1abs",
    "obtotadd",
    "obtotsub",
];

pub const SESSION_NAMES: [&str; N_SESSIONS] = [
    "full",
    "am",
    "pm",
    "open15",
    "open30",
    "ammid",
    "amlate",
    "pmopen30",
    "pmmid",
    "close42",
    "close15",
    "midcore",
    "edgeoc",
];

pub const SESSION_TIERS: [SessionTier; N_SESSIONS] = [
    SessionTier::Long,   // 0: full
    SessionTier::Long,   // 1: am
    SessionTier::Long,   // 2: pm
    SessionTier::Short,  // 3: open15
    SessionTier::Medium, // 4: open30
    SessionTier::Medium, // 5: ammid
    SessionTier::Medium, // 6: amlate
    SessionTier::Medium, // 7: pmopen30
    SessionTier::Medium, // 8: pmmid
    SessionTier::Medium, // 9: close42
    SessionTier::Short,  // 10: close15
    SessionTier::Long,   // 11: midcore
    SessionTier::Medium, // 12: edgeoc
];

pub const DRIFT_NAMES: [&str; N_DRIFTS] = [
    "pm_m_am",
    "c42_m_o30",
    "mid_m_edge",
    "c15_m_o15",
];

pub const CORE_SESS_IDX: [usize; 6] = [0, 1, 2, 4, 9, 11];
pub const SUB_CORE_SESS_IDX: [usize; 5] = [1, 2, 4, 9, 11];

pub const CROSS_MODE_NAMES: [&str; N_CROSS_MODES] = ["raw", "exmkt", "exind", "exliq5"];
pub const CROSS_PRIM_VIEWS: [&str; 4] = ["full256", "full64", "am64", "pm64"];
pub const CROSS_SEC_VIEWS: [&str; 4] = ["open30", "close42", "midcore", "edgeoc"];
pub const CROSS_DRIFT_NAMES: [&str; 3] = ["pm_m_am", "c42_m_o30", "mid_m_edge"];
pub const CROSS_MDELTA_VIEWS: [&str; 3] = ["full256", "am64", "pm64"];
pub const CROSS_MDELTA_NAMES: [&str; 3] = ["exmkt_m_raw", "exind_m_exmkt", "exliq5_m_exmkt"];

pub const MIRROR_PAIRS: [(&str, usize, usize); N_MIRROR_PAIRS] = [
    ("bsamt2obl5", 0, 4),
    ("bsamt2obl1", 0, 5),
    ("bsamt2obadd", 0, 6),
    ("obadd2obsub", 6, 7),
    ("big2bsamt", 2, 0),
    ("ud2bsamt", 3, 0),
    ("bsamt2bscnt", 0, 1),
];

pub const UNIV_FEAT_NAMES: [&str; N_UNIV] = [
    "oib",
    "abs_oib",
    "log_onsets",
    "dom_ratio_a",
    "alt_idx",
    "jt_aa",
    "jt_bb",
    "jt_switch",
    "jt_persist_asym",
    "jt_ent",
    "dom_switch",
    "imb_std",
    "cg5_ent",
    "cg5_pvi",
    "cg5_mean",
    "cg10_ent",
    "cg10_pvi",
    "cg10_mean",
    "cg10m5_ent",
    "cg10m5_pvi",
    "xc_lag0",
    "xc_asym_s",
    "xc_asym_m",
    "xc_asym_l",
    "xc_peak_sharp",
    "xc_pos_m",
    "xc_neg_m",
    "sim_baroque",
    "sim_classical",
    "sim_romantic",
    "sim_groove",
    "sim_chinese",
    "sim_march",
    "sim_chorale",
    "sim_jig",
    "sim_metro",
    "sim_poisson",
    "sim_burst",
    "sim_pulse3s",
    "pref_baroque",
    "pref_classical",
    "pref_romantic",
    "pref_groove",
    "pref_chinese",
    "pref_march",
    "pref_chorale",
    "pref_jig",
    "zcore_baroque",
    "zcore_classical",
    "zcore_romantic",
    "zcore_groove",
    "zcore_chinese",
    "zcore_march",
    "zcore_chorale",
    "zcore_jig",
    "music_net",
    "music_vs_metro",
    "music_vs_poisson",
    "music_vs_burst",
    "music_vs_pulse3s",
    "p32_mean",
    "p32_max",
    "p32_min",
    "p32_std",
    "p32_top3",
    "p32_margin",
    "p32_ent",
    "pil_jt_jsd",
    "pil_cg5_jsd",
    "pil_cg10_jsd",
    "pil_xc_cos",
    "pil_sc_rbf",
];

pub const W20_FEAT_NAMES: [&str; 8] = [
    "cg20_ent",
    "cg20_pvi",
    "cg20_mean",
    "cg20m5_ent",
    "cg20m10_ent",
    "cg20m5_pvi",
    "cg20m10_pvi",
    "pil_cg20_jsd",
];

pub const DUAL_RES_NATIVE_NAMES: [&str; 7] = [
    "xc64_lag0",
    "xc64_asym_s",
    "xc64_asym_m",
    "xc64_asym_l",
    "xc64_peak_sharp",
    "xc64_m256_lag0",
    "xc64_m256_asym_m",
];

pub const CROSS_BASE_NAMES: [&str; N_CROSS_BASE] = [
    "lag0",
    "ob_leads_tx_s",
    "ob_leads_tx_m",
    "ob_leads_tx_l",
    "pos_s",
    "neg_s",
    "pos_m",
    "neg_m",
    "peak_lag",
    "peak_val",
    "trough_val",
    "peak_sharp",
    "xc_energy",
    "xc_pos_share",
    "dom_switch_cross",
    "cos_baroque",
    "cos_classical",
    "cos_romantic",
    "cos_groove",
    "cos_chinese",
    "cos_march",
    "cos_chorale",
    "cos_jig",
    "cos_metro",
    "cos_poisson",
    "cos_burst",
    "cos_pulse3s",
    "pear_baroque",
    "pear_classical",
    "pear_romantic",
    "pear_groove",
    "pear_chinese",
    "pear_march",
    "pear_chorale",
    "pear_jig",
    "pear_metro",
    "pear_poisson",
    "pear_burst",
    "pear_pulse3s",
    "pref_baroque",
    "pref_classical",
    "pref_romantic",
    "pref_groove",
    "pref_chinese",
    "pref_march",
    "pref_chorale",
    "pref_jig",
    "music_net",
    "music_vs_metro",
    "music_vs_poisson",
    "music_vs_burst",
    "music_vs_pulse3s",
    "p32_mean",
    "p32_max",
    "p32_min",
    "p32_std",
    "p32_top3",
    "p32_margin",
    "p32_ent",
];

pub const MDELTA_IDX: [usize; 40] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    39, 40, 41, 42, 43, 44, 45, 46,
    47, 48, 49, 50, 51,
];

pub const MIR_FOCUSED_48: [usize; 48] = [
    0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 20, 21, 22, 24,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    47, 48, 49, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 59,
    60, 61, 66,
];

pub const MIR_SHORT_24: [usize; 24] = [
    4, 7, 10, 11, 12, 15, 16, 20, 22,
    27, 30, 35, 36, 37, 38,
    39, 42,
    47, 50,
    55, 56,
    60, 61, 66,
];

pub const MIR_CONSENSUS_32: [usize; 32] = [
    4, 7, 9, 10, 11, 12, 15, 16, 20, 22,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    47, 50, 52, 53, 54,
    55, 56, 57,
    60, 66,
];

pub const ZSCALE_CH_24: [usize; 24] = [
    4, 7, 10, 11, 12, 13, 15, 16, 20, 22, 24,
    27, 30, 32, 33, 34, 35, 36, 37,
    42, 50, 55, 56, 66,
];
pub const ZSCALE_CH_6: [usize; 6] = [4, 15, 20, 35, 50, 55];

pub const ZSCALE_CROSS_12: [usize; 12] = [0, 1, 2, 8, 11, 15, 18, 23, 24, 25, 47, 52];

pub const ZSCALE_MIR_20: [usize; 20] = [
    4, 7, 10, 11, 12, 15, 16, 20, 22,
    27, 30, 35, 36, 37,
    42, 47, 50, 55, 56, 66,
];
pub const ZSCALE_MIR_4: [usize; 4] = [4, 15, 50, 55];

pub const OFF_UNIV: usize = 0;
pub const OFF_UNIV_DRIFT: usize = 936;
pub const OFF_DEEP_FULL: usize = 1224;
pub const OFF_DEEP_SUB: usize = 1400;
pub const OFF_DUAL_RES: usize = 1800;
pub const OFF_HEDGE_CORE: usize = 1900;
pub const OFF_HEDGE_PIL_FULL: usize = 2236;
pub const OFF_DEEP_DRIFT: usize = 2320;

#[inline]
pub fn ch_univ_col(ch: usize, sess: usize, feat: usize) -> usize {
    ch * PER_CH_COLS + OFF_UNIV + sess * N_UNIV + feat
}

#[inline]
pub fn ch_drift_col(ch: usize, drift: usize, feat: usize) -> usize {
    ch * PER_CH_COLS + OFF_UNIV_DRIFT + drift * N_UNIV + feat
}

#[inline]
pub fn ch_hedge_core_col(ch: usize, core_idx: usize, is_zcore: bool, h: usize) -> usize {
    ch * PER_CH_COLS
        + OFF_HEDGE_CORE
        + core_idx * (2 * N_HEDGES)
        + if is_zcore { N_HEDGES } else { 0 }
        + h
}

#[inline]
pub fn cross_prim_offset(mode: usize, view: usize) -> usize {
    N_PER_STOCK_COLS + (mode * 4 + view) * N_CROSS_FULL
}

#[inline]
pub fn cross_sec_offset(mode: usize, view: usize) -> usize {
    N_PER_STOCK_COLS + 1392 + (mode * 4 + view) * N_CROSS_BASE
}

#[inline]
pub fn cross_mdelta_offset(view_idx: usize, delta_idx: usize) -> usize {
    N_PER_STOCK_COLS + 1392 + 944 + (view_idx * 3 + delta_idx) * 40
}

#[inline]
pub fn cross_drift_offset(mode: usize, drift_idx: usize) -> usize {
    N_PER_STOCK_COLS + 1392 + 944 + 360 + (mode * 3 + drift_idx) * N_CROSS_BASE
}

#[derive(Clone, Copy)]
pub struct MirrorRecipe {
    pub dst_col: usize,
    pub src_a: usize,
    pub src_b: usize,
    pub is_consensus: bool,
}

#[derive(Clone, Copy)]
pub struct ZScaleRecipe {
    pub src_col: usize,
    pub dst_mkt: usize,
    pub dst_ind: usize,
    pub dst_liq5: usize,
}

pub struct Schema {
    pub names: Vec<String>,
    pub mirror_recipes: Vec<MirrorRecipe>,
    pub zscale_recipes: Vec<ZScaleRecipe>,
}

fn hedge_tag(h: usize) -> String {
    let (g1, g2) = HEDGE_PAIRS[h];
    format!("{}_vs_{}", GENRE_SHORT[g1], GENRE_SHORT[g2])
}

pub fn build_schema() -> Schema {
    let mut names = Vec::with_capacity(N_TOTAL_COLS);

    for ch in 0..N_CHANNELS {
        let chn = CHANNEL_NAMES[ch];
        for s in 0..N_SESSIONS {
            let sn = SESSION_NAMES[s];
            for f in 0..N_UNIV {
                names.push(format!("{chn}_univ_{sn}_{}", UNIV_FEAT_NAMES[f]));
            }
        }
        for d in 0..N_DRIFTS {
            let dn = DRIFT_NAMES[d];
            for f in 0..N_UNIV {
                names.push(format!("{chn}_drift_{dn}_{}", UNIV_FEAT_NAMES[f]));
            }
        }
        for k in 0..8 {
            names.push(format!("{chn}_deep_full_{}", W20_FEAT_NAMES[k]));
        }
        for tag in [
            "jt_jsd", "jt_cos", "jt_l1", "cg5_jsd", "cg5_cos", "cg5_w1", "cg10_jsd", "cg10_cos",
            "cg10_w1", "cg20_jsd", "cg20_cos", "cg20_w1", "xc_pear", "xc_cos",
        ] {
            for c in 0..N_CENTROIDS {
                names.push(format!("{chn}_deep_full_{tag}_{}", CENTROID_SHORT[c]));
            }
        }
        for &s in &SUB_CORE_SESS_IDX {
            let sn = SESSION_NAMES[s];
            for k in 0..8 {
                names.push(format!("{chn}_deep_{sn}_{}", W20_FEAT_NAMES[k]));
            }
            for tag in ["jt_l1", "cg5_w1", "cg10_jsd", "cg10_w1", "cg20_jsd", "xc_pear"] {
                for c in 0..N_CENTROIDS {
                    names.push(format!("{chn}_deep_{sn}_{tag}_{}", CENTROID_SHORT[c]));
                }
            }
        }
        for &s in &[0usize, 1, 2] {
            let sn = SESSION_NAMES[s];
            for k in 0..7 {
                names.push(format!("{chn}_deep_{sn}_{}", DUAL_RES_NATIVE_NAMES[k]));
            }
            for c in 0..N_CENTROIDS {
                names.push(format!("{chn}_deep_{sn}_xc64_pear_{}", CENTROID_SHORT[c]));
            }
            for c in 0..N_CENTROIDS {
                names.push(format!("{chn}_deep_{sn}_xc64_cos_{}", CENTROID_SHORT[c]));
            }
        }
        for k in 0..7 {
            names.push(format!("{chn}_deep_midcore_{}", DUAL_RES_NATIVE_NAMES[k]));
        }
        for &s in &CORE_SESS_IDX {
            let sn = SESSION_NAMES[s];
            for h in 0..N_HEDGES {
                names.push(format!("{chn}_hedge_{sn}_sim_{}", hedge_tag(h)));
            }
            for h in 0..N_HEDGES {
                names.push(format!("{chn}_hedge_{sn}_zcore_{}", hedge_tag(h)));
            }
        }
        for ptag in ["cg10w1", "jtjsd", "xcpear"] {
            for h in 0..N_HEDGES {
                names.push(format!("{chn}_hedge_full_{ptag}_{}", hedge_tag(h)));
            }
        }
        for d in 0..2 {
            let dn = DRIFT_NAMES[d];
            for k in 0..8 {
                names.push(format!("{chn}_drift_{dn}_{}", W20_FEAT_NAMES[k]));
            }
            for h in 0..N_HEDGES {
                names.push(format!("{chn}_drift_{dn}_hsim_{}", hedge_tag(h)));
            }
            for h in 0..N_HEDGES {
                names.push(format!("{chn}_drift_{dn}_hzc_{}", hedge_tag(h)));
            }
        }
    }
    assert_eq!(names.len(), N_PER_STOCK_COLS);

    for m in 0..N_CROSS_MODES {
        let mn = CROSS_MODE_NAMES[m];
        for v in 0..4 {
            let vn = CROSS_PRIM_VIEWS[v];
            for k in 0..N_CROSS_BASE {
                names.push(format!("cross_{mn}_{vn}_{}", CROSS_BASE_NAMES[k]));
            }
            for h in 0..N_HEDGES {
                names.push(format!("cross_{mn}_{vn}_hcos_{}", hedge_tag(h)));
            }
        }
    }
    for m in 0..N_CROSS_MODES {
        let mn = CROSS_MODE_NAMES[m];
        for v in 0..4 {
            let vn = CROSS_SEC_VIEWS[v];
            for k in 0..N_CROSS_BASE {
                names.push(format!("cross_{mn}_{vn}_{}", CROSS_BASE_NAMES[k]));
            }
        }
    }
    for v in 0..3 {
        let vn = CROSS_MDELTA_VIEWS[v];
        for d in 0..3 {
            let dn = CROSS_MDELTA_NAMES[d];
            for &fi in &MDELTA_IDX {
                names.push(format!("cross_mdelta_{vn}_{dn}_{}", CROSS_BASE_NAMES[fi]));
            }
        }
    }
    for m in 0..N_CROSS_MODES {
        let mn = CROSS_MODE_NAMES[m];
        for d in 0..3 {
            let dn = CROSS_DRIFT_NAMES[d];
            for k in 0..N_CROSS_BASE {
                names.push(format!("cross_drift_{mn}_{dn}_{}", CROSS_BASE_NAMES[k]));
            }
        }
    }
    assert_eq!(names.len(), N_PER_STOCK_COLS + N_CROSS_COLS);

    let mut mirror_recipes = Vec::with_capacity(N_MIRROR_COLS);
    let mut mir_main_col = [[[usize::MAX; N_UNIV]; 4]; N_MIRROR_PAIRS];
    let mut mir_sec_start = [[0usize; 5]; N_MIRROR_PAIRS];

    for p in 0..N_MIRROR_PAIRS {
        let (pname, ch_a, ch_b) = MIRROR_PAIRS[p];
        let same_onsets = ch_a <= 2 && ch_b <= 2;

        for (vi, &(is_drift, s_or_d, vtag)) in [
            (false, 0usize, "full"),
            (false, 1, "am"),
            (false, 2, "pm"),
            (true, 0, "pm_m_am"),
        ]
        .iter()
        .enumerate()
        {
            for f in 0..N_UNIV {
                if same_onsets && f == 2 {
                    continue;
                }
                let dst = names.len();
                mir_main_col[p][vi][f] = dst;
                let (sa, sb) = if is_drift {
                    (ch_drift_col(ch_a, s_or_d, f), ch_drift_col(ch_b, s_or_d, f))
                } else {
                    (ch_univ_col(ch_a, s_or_d, f), ch_univ_col(ch_b, s_or_d, f))
                };
                names.push(format!("mir_{pname}_{vtag}_{}", UNIV_FEAT_NAMES[f]));
                mirror_recipes.push(MirrorRecipe {
                    dst_col: dst,
                    src_a: sa,
                    src_b: sb,
                    is_consensus: false,
                });
            }
        }

        for (vi, &(is_drift, s_or_d, vtag)) in [
            (false, 4usize, "open30"),
            (false, 9, "close42"),
            (false, 11, "midcore"),
            (false, 12, "edgeoc"),
            (true, 1, "c42_m_o30"),
        ]
        .iter()
        .enumerate()
        {
            mir_sec_start[p][vi] = names.len();
            for &f in &MIR_FOCUSED_48 {
                let dst = names.len();
                let (sa, sb) = if is_drift {
                    (ch_drift_col(ch_a, s_or_d, f), ch_drift_col(ch_b, s_or_d, f))
                } else {
                    (ch_univ_col(ch_a, s_or_d, f), ch_univ_col(ch_b, s_or_d, f))
                };
                names.push(format!("mir_{pname}_{vtag}_{}", UNIV_FEAT_NAMES[f]));
                mirror_recipes.push(MirrorRecipe {
                    dst_col: dst,
                    src_a: sa,
                    src_b: sb,
                    is_consensus: false,
                });
            }
        }

        for &(is_drift, s_or_d, vtag) in &[
            (false, 3usize, "open15"),
            (false, 10, "close15"),
            (true, 3, "c15_m_o15"),
        ] {
            for &f in &MIR_SHORT_24 {
                let dst = names.len();
                let (sa, sb) = if is_drift {
                    (ch_drift_col(ch_a, s_or_d, f), ch_drift_col(ch_b, s_or_d, f))
                } else {
                    (ch_univ_col(ch_a, s_or_d, f), ch_univ_col(ch_b, s_or_d, f))
                };
                names.push(format!("mir_{pname}_{vtag}_{}", UNIV_FEAT_NAMES[f]));
                mirror_recipes.push(MirrorRecipe {
                    dst_col: dst,
                    src_a: sa,
                    src_b: sb,
                    is_consensus: false,
                });
            }
        }

        for core_idx in 0..3 {
            let sn = SESSION_NAMES[CORE_SESS_IDX[core_idx]];
            for h in 0..N_HEDGES {
                let dst = names.len();
                names.push(format!("mir_{pname}_{sn}_hsim_{}", hedge_tag(h)));
                mirror_recipes.push(MirrorRecipe {
                    dst_col: dst,
                    src_a: ch_hedge_core_col(ch_a, core_idx, false, h),
                    src_b: ch_hedge_core_col(ch_b, core_idx, false, h),
                    is_consensus: false,
                });
            }
            for h in 0..N_HEDGES {
                let dst = names.len();
                names.push(format!("mir_{pname}_{sn}_hzc_{}", hedge_tag(h)));
                mirror_recipes.push(MirrorRecipe {
                    dst_col: dst,
                    src_a: ch_hedge_core_col(ch_a, core_idx, true, h),
                    src_b: ch_hedge_core_col(ch_b, core_idx, true, h),
                    is_consensus: false,
                });
            }
        }

        for &f in &MIR_CONSENSUS_32 {
            let dst = names.len();
            names.push(format!("mir_consensus_{pname}_full_{}", UNIV_FEAT_NAMES[f]));
            mirror_recipes.push(MirrorRecipe {
                dst_col: dst,
                src_a: ch_univ_col(ch_a, 0, f),
                src_b: ch_univ_col(ch_b, 0, f),
                is_consensus: true,
            });
        }
    }
    assert_eq!(mirror_recipes.len(), N_MIRROR_COLS);
    assert_eq!(names.len(), N_PER_STOCK_COLS + N_CROSS_COLS + N_MIRROR_COLS);

    let mut z_sources: Vec<usize> = Vec::with_capacity(1064);

    for ch in 0..N_CHANNELS {
        for &f in &ZSCALE_CH_24 {
            z_sources.push(ch_univ_col(ch, 0, f));
            z_sources.push(ch_drift_col(ch, 0, f));
        }
    }
    for ch in 0..N_CHANNELS {
        for &s in &[1usize, 2, 4, 9] {
            for &f in &ZSCALE_CH_6 {
                z_sources.push(ch_univ_col(ch, s, f));
            }
        }
    }
    for m in 0..N_CROSS_MODES {
        let base_full = cross_prim_offset(m, 0);
        let base_drift = cross_drift_offset(m, 0);
        for &f in &ZSCALE_CROSS_12 {
            z_sources.push(base_full + f);
            z_sources.push(base_drift + f);
        }
    }
    for p in 0..N_MIRROR_PAIRS {
        for &f in &ZSCALE_MIR_20 {
            let c_full = mir_main_col[p][0][f];
            let c_drift = mir_main_col[p][3][f];
            assert_ne!(c_full, usize::MAX);
            assert_ne!(c_drift, usize::MAX);
            z_sources.push(c_full);
            z_sources.push(c_drift);
        }
    }
    for p in 0..N_MIRROR_PAIRS {
        for &f in &ZSCALE_MIR_4 {
            z_sources.push(mir_main_col[p][1][f]);
            z_sources.push(mir_main_col[p][2][f]);
            let pos48 = MIR_FOCUSED_48
                .iter()
                .position(|&x| x == f)
                .expect("ZSCALE_MIR_4 must be subset of MIR_FOCUSED_48");
            z_sources.push(mir_sec_start[p][0] + pos48);
            z_sources.push(mir_sec_start[p][1] + pos48);
        }
    }
    assert_eq!(z_sources.len(), 1064);

    let mut zscale_recipes = Vec::with_capacity(z_sources.len());
    for &src_col in &z_sources {
        let base_name = names[src_col].clone();
        let dst_mkt = names.len();
        names.push(format!("zscale_mkt_{base_name}"));
        let dst_ind = names.len();
        names.push(format!("zscale_ind_{base_name}"));
        let dst_liq5 = names.len();
        names.push(format!("zscale_liq5_{base_name}"));
        zscale_recipes.push(ZScaleRecipe {
            src_col,
            dst_mkt,
            dst_ind,
            dst_liq5,
        });
    }

    assert_eq!(names.len(), N_TOTAL_COLS);

    let uniq: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
    assert_eq!(
        uniq.len(),
        names.len(),
        "Schema 包含重复因子名！unique={} != total={}",
        uniq.len(),
        names.len()
    );

    Schema {
        names,
        mirror_recipes,
        zscale_recipes,
    }
}
