//! Single-source-of-truth factor schema, Stage 1 micro synthesis, Stage 2 cross-sectional
//! background curves (`raw / ex_mkt / ex_ind / ex_liq5`), Stage 3 macro synthesis & asymmetries,
//! and Stage 4 cross-dimension syntheses + 3-scale cross-sectional standardization (`z_mkt / z_ind / z_liq5`).

use super::corpus::{
    unit_center_vec, unit_rank_vec, PreparedCorpus, N_ALL_TARGETS, N_CENTROIDS, N_GENRES, N_PIECES,
    N_REAL_PIECES,
};
use super::orderbook::{
    extract_seg_dt, extract_stock_orderbook_into, ObScratch, StockMacroRaw, DRIFT_NAMES,
    DRIFT_PAIRS, MACRO_STREAM_NAMES, MICRO_STREAM_NAMES, NAT_METRIC_NAMES, N_DRIFTS,
    N_MACRO_STREAMS, N_MICRO_STREAMS, N_NAT_METRICS, N_SEGS, N_SUB_MACRO_SEGS, SEG_NAMES,
    SUB_MACRO_DRIFT_PAIRS, SUB_MACRO_SEG_NAMES,
};
use super::signals::{
    cent14_from_centroids, cent24_from_centroids, cent_mean_max, cos_sim01_arr, cos_sim_prob,
    curve_shape_64, dot_corr01_batch, dtw_all48, dtw_cent12, eval_centroids, eval_pieces,
    exp_l1_sim_arr, extract_micro_v2, js_sim, l1_sim_prob, motif_max_corr01_batch,
    pack28_nomet_from_pieces, pack30_from_pieces, pearson_slice, rbf_sim_z8, w1_sim_prob,
    zscore_pop_arr, MicroFeaturesV2, PrefixSq,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

#[derive(Default)]
pub struct Stage1Profile {
    pub disk_read_ns: AtomicU64,
    pub parse_ns: AtomicU64,
    pub micro_synth_ns: AtomicU64,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Default)]
pub struct DayTimings {
    pub s1_sec: f64,
    pub s1_read_eff: f64,
    pub s1_parse_eff: f64,
    pub s1_mic_eff: f64,
    pub s2_sec: f64,
    pub s3_sec: f64,
    pub s4_sec: f64,
}

#[inline]
pub fn clean_f32(v: f64) -> f32 {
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

// ============================================================================
// Pack Field Name Tables
// ============================================================================

const PACK30_SUFFIX: [&str; 30] = [
    "mean", "max", "min", "std", "top3", "margin", "ent", "c_met", "c_poi", "c_bst", "c_p3s",
    "b_net", "b_p3s", "b_bst", "b_poi", "b_met", "p_bar", "p_cls", "p_rom", "p_grv", "p_chn",
    "p_mrc", "p_chr", "p_jig", "h_bg", "h_rm", "h_cj", "h_cc", "h_bc", "h_gc",
];

const PACK28_NOMET_SUFFIX: [&str; 28] = [
    "mean", "max", "min", "std", "top3", "margin", "ent", "c_poi", "c_bst", "c_p3s", "b_net",
    "b_p3s", "b_bst", "b_poi", "p_bar", "p_cls", "p_rom", "p_grv", "p_chn", "p_mrc", "p_chr",
    "p_jig", "h_bg", "h_rm", "h_cj", "h_cc", "h_bc", "h_gc",
];

const CENT24_SUFFIX: [&str; 24] = [
    "cr_bar", "cr_cls", "cr_rom", "cr_grv", "cr_chn", "cr_mrc", "cr_chr", "cr_jig", "cp_bar",
    "cp_cls", "cp_rom", "cp_grv", "cp_chn", "cp_mrc", "cp_chr", "cp_jig", "cc_met", "cc_poi",
    "cc_bst", "cc_p3s", "cb_net", "cb_p3s", "cb_bst", "cb_poi",
];

const CENT14_SUFFIX: [&str; 14] = [
    "cp_bar", "cp_cls", "cp_rom", "cp_grv", "cp_chn", "cp_mrc", "cp_chr", "cp_jig", "cc_met",
    "cc_poi", "cc_bst", "cc_p3s", "cb_net", "cb_p3s",
];

const MICRO_NAT30_SUFFIX: [&str; 30] = [
    "npvi", "spvi", "ent", "cv", "sslp", "sslp_l", "sslp_h", "sflat", "scurv", "mpvi", "ment",
    "pvi3", "pvi5", "pvi20", "w20w3_pvi", "w20w3_ctr", "medm_ctr", "acf1", "acf2", "acf3", "acf4",
    "acf3v24", "acf8", "mt_stay", "mt_osc", "tg_ent", "tg_lvl", "tg_osc", "tg_bst", "raw_eq",
];

const SUB_NAT10_SUFFIX: [&str; 10] = [
    "npvi", "spvi", "ent", "cv", "sslp", "scurv", "sflat", "mpvi", "acf1", "tg_ent",
];

/// 13 core indices inside Pack30 used for cross-window diffs and cross-dim syntheses:
/// mean(0), max(1), b_net(11), b_p3s(12), b_bst(13), p_bar..p_jig(16..24)
const CORE13_IN_PACK30: [usize; 13] = [0, 1, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23];

/// 13 xdim indices inside Pack30: mean(0), b_net(11), b_p3s(12), b_bst(13), b_poi(14), p_bar..p_jig(16..24)
const XDIM13_IN_PACK30: [usize; 13] = [0, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23];

/// Dense micro streams: midall(0), bid1(3), ask1(4)
const DENSE_MICRO_SUBSEGS: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const DENSE_MICRO_DRIFTS: [usize; 4] = [0, 1, 2, 3];

/// Sparse directional/spread micro streams: midup(1), middn(2), spw(5), spn(6)
const SPARSE_MICRO_SUBSEGS: [usize; 8] = [1, 2, 4, 5, 8, 9, 11, 12];
const SPARSE_MICRO_DRIFTS: [usize; 3] = [0, 1, 2];

#[inline]
fn is_dense_micro(stream_idx: usize) -> bool {
    stream_idx == 0 || stream_idx == 3 || stream_idx == 4
}

const FULL_MICRO_BASE_LEN: usize = 839;
const FULL_MICRO_W50_LEN: usize = 57;
const SUB_MICRO_LEN: usize = 72;

// Key offsets inside a `full` micro block (839 cols):
// 0..30: nat30
// 30..60: comp_p30, 60..84: comp_c24
// 84..114: mwcomp_p30
// 114..158: w3 (p30 + w1_c14)
// 158..202: w5 (p30 + w1_c14)
// 202..274: w10 (p30 + cos_c14 + l1_c14 + w1_c14)
// 274..318: w20 (p30 + w1_c14)
// 318..414: med10 (p30 + cos_c14 + l1_c14 + w1_c14 + js_c24)
// 414..458: raw16 (p30 + w1_c14)
// 458..502: mt9 (p30 + l1_c14)
// 502..584: tg27 (p30 + cos_c14 + l1_c14 + js_c24)
// 584..628: sp8 (p30 + w1_c14)
// 628..700: sp16 (p30 + cos_c14 + l1_c14 + w1_c14)
// 700..742: acf16 (cos_p28 + l1_c14)
// 742..800: sc8 (rbf_p30 + cos_c14 + l1_c14)
// 800..839: xwin diffs (3 * 13)
const OFF_FULL_COMP_P30: usize = 30;
const OFF_FULL_MED10_P30: usize = 318;
const OFF_FULL_TG27_P30: usize = 502;
const OFF_FULL_SP16_P30: usize = 628;

// 150 key offsets inside full micro block for directional asymmetries:
// nat30(0..30) + comp_p30(30..60) + med10_p30(318..348) + tg27_p30(502..532) + sp16_p30(628..658)
const ASYM_MICRO_FULL_RANGES: [(usize, usize); 5] = [
    (0, 30),
    (OFF_FULL_COMP_P30, OFF_FULL_COMP_P30 + 30),
    (OFF_FULL_MED10_P30, OFF_FULL_MED10_P30 + 30),
    (OFF_FULL_TG27_P30, OFF_FULL_TG27_P30 + 30),
    (OFF_FULL_SP16_P30, OFF_FULL_SP16_P30 + 30),
];

// 24 key offsets inside SubMicro72 (0..10 nat10, 10..40 comp_p30, 40..54 med10_c14, 54..68 tg27_c14, 68..72 sp16_4):
// 6 nat (0,1,2,3,4,9) + 18 comp_p30 (mean=10,max=11,c_met=17..c_p3s=20,b_net=21..b_poi=24,p_bar=26..p_jig=33)
const ASYM_SUB_IDX24: [usize; 24] = [
    0, 1, 2, 3, 4, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33,
];

const BG_NAMES: [&str; 4] = ["raw", "exmkt", "exind", "exliq"];
const MACRO_FULL_BG_LEN: usize = 286;
const MACRO_SUB_PERSP_LEN: usize = 20;

// Key offsets inside MACRO_FULL_BG_LEN (286):
// 0..6: 6 shape/bg diagnostics
// 6..36: mcomp_p30, 36..60: mcomp_c24
// 60..90: dtw64w8_p30
// 90..106: dtw64w4 (c14 + mean, max)
// 106..122: dtw32w4 (c14 + mean, max)
// 122..152: c237p_p30
// 152..170: c237s (c14 + mean, max, std, b_poi)
// 170..184: c64p_c14
// 184..198: c64s_c14
// 198..212: c32p_c14
// 212..226: c32s_c14
// 226..256: m32_p30
// 256..272: m16 (c14 + mean, max)
// 272..278: m64 (6)
// 278..286: op_contrasts (8)
const OFF_MAC_MCOMP_P30: usize = 6;
const OFF_MAC_DTW64W8_P30: usize = 60;
const OFF_MAC_C237P_P30: usize = 122;
const OFF_MAC_M32_P30: usize = 226;

// 46 key offsets inside MACRO_FULL_BG_LEN for asym_ofi:
// mcomp_p30 (6..36) + dtw64w8 (mean=60,b_net=71,b_p3s=72,b_bst=73) + c237p (122,133,134,135)
// + m32 (226,237,238,239) + m16 (mean=270,max=271,cb_net=268,cb_p3s=269)
const ASYM_OFI_IDX46: [usize; 46] = [
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 60, 71, 72, 73, 122, 133, 134, 135, 226, 237, 238, 239, 270, 271, 268, 269,
];

// 24 key offsets inside MACRO_FULL_BG_LEN for asym_bg:
// mcomp_p30: mean(6),max(7),std(9),top3(10),margin(11),ent(12),
// c_met(13),c_poi(14),c_bst(15),c_p3s(16),b_net(17),b_p3s(18),b_bst(19),b_poi(20),b_met(21),
// p_bar..p_jig(22..30), + dtw64w8_mean(60) -> 6+4+5+8+1 = 24
const ASYM_BG_IDX24: [usize; 24] = [
    6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 60,
];

// 10 key offsets inside MACRO_SUB_PERSP_LEN (20: 0..14 c14, 14..20 [dtw_m, dtw_b, c32p_m, c32s_m, m16_m, m16_b]):
// cb_net(12), cb_p3s(13), cc_p3s(11), cc_bst(10), cp_bar(0), cp_rom(2), cp_grv(3), cp_chr(6), dtw_m(14), m16_m(18)
const ASYM_SUB_MAC_IDX10: [usize; 10] = [12, 13, 11, 10, 0, 2, 3, 6, 14, 18];

// ============================================================================
// FactorSchema: Exact Deterministic Column Layout & Name Registry
// ============================================================================

pub struct FactorSchema {
    pub names: Vec<String>,
    pub n_stage1: usize,
    pub n_stage3: usize,
    pub n_total: usize,
    // Exact base offsets for Stage 1 blocks
    pub micro_full_off: [usize; N_MICRO_STREAMS],
    pub micro_seg_off: [[Option<usize>; N_SEGS]; N_MICRO_STREAMS],
    pub micro_drf_off: [[Option<usize>; N_DRIFTS]; N_MICRO_STREAMS],
    // Exact base offsets (in global factor index) for Stage 3 macro blocks
    pub macro_full_off: [[usize; 4]; N_MACRO_STREAMS],
    pub macro_sub_exmkt_off: [[usize; 12]; N_MACRO_STREAMS], // 8 sub-segs + 4 drifts
    pub macro_sub_exind_off: [[usize; 9]; N_MACRO_STREAMS],  // 6 sub-segs + 3 drifts
    // Stage 4 offsets & source index lists
    pub off_asym_xdim: usize,
    pub xdim_src_base: [usize; 6], // 6 flagship pillar Pack30 base indices
    pub off_csz_mkt: usize,
    pub off_csz_ind: usize,
    pub off_csz_liq: usize,
    pub csz_src_cols: Vec<usize>,
}

fn push_pack(names: &mut Vec<String>, prefix: &str, suffixes: &[&str]) {
    for &s in suffixes {
        names.push(format!("{prefix}_{s}"));
    }
}

pub fn build_schema() -> FactorSchema {
    let mut names: Vec<String> = Vec::with_capacity(32_000);

    // ---- 1. Part A: nat (510 cols) ----
    for s in 0..N_SEGS {
        let seg = SEG_NAMES[s];
        for m in 0..N_NAT_METRICS {
            names.push(format!("nat_seg_{seg}_{}", NAT_METRIC_NAMES[m]));
        }
    }
    for d in 0..N_DRIFTS {
        let drf = DRIFT_NAMES[d];
        for m in 0..N_NAT_METRICS {
            names.push(format!("nat_drf_{drf}_{}", NAT_METRIC_NAMES[m]));
        }
    }
    assert_eq!(names.len(), 510);

    // ---- 2. Part B: 7 Micro Event Streams (12,668 cols) ----
    let mut micro_full_off = [0usize; N_MICRO_STREAMS];
    let mut micro_seg_off = [[None; N_SEGS]; N_MICRO_STREAMS];
    let mut micro_drf_off = [[None; N_DRIFTS]; N_MICRO_STREAMS];

    for st in 0..N_MICRO_STREAMS {
        let sname = MICRO_STREAM_NAMES[st];
        let dense = is_dense_micro(st);

        // Full deep suite
        let foff = names.len();
        micro_full_off[st] = foff;
        push_pack(&mut names, &format!("{sname}_full_nat"), &MICRO_NAT30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_comp"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_compc"), &CENT24_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_mw"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w3js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w3w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w5js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w5w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w10js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w10cos"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w10l1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w10w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w20js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_w20w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_med10js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_med10cos"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_med10l1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_med10w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_med10c24"), &CENT24_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_raw16js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_raw16w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_mt9js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_mt9l1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_tg27js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_tg27cos"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_tg27l1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_tg27c24"), &CENT24_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sp8js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sp8w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sp16js"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sp16cos"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sp16l1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sp16w1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_acfcos"), &PACK28_NOMET_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_acfl1"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sc8rbf"), &PACK30_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sc8cos"), &CENT14_SUFFIX);
        push_pack(&mut names, &format!("{sname}_full_sc8l1"), &CENT14_SUFFIX);
        for dtag in ["w20mw3", "medmw10", "w10mraw"] {
            for &ci in &CORE13_IN_PACK30 {
                names.push(format!("{sname}_full_{dtag}_{}", PACK30_SUFFIX[ci]));
            }
        }
        assert_eq!(names.len() - foff, FULL_MICRO_BASE_LEN);

        if dense {
            push_pack(&mut names, &format!("{sname}_full_w50js"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{sname}_full_w50w1"), &CENT14_SUFFIX);
            for &ci in &CORE13_IN_PACK30 {
                names.push(format!("{sname}_full_w50mw3_{}", PACK30_SUFFIX[ci]));
            }
            assert_eq!(names.len() - foff, FULL_MICRO_BASE_LEN + FULL_MICRO_W50_LEN);
        }

        // Sub-segments
        let sub_slice: &[usize] = if dense {
            &DENSE_MICRO_SUBSEGS
        } else {
            &SPARSE_MICRO_SUBSEGS
        };
        for &seg_id in sub_slice {
            let soff = names.len();
            micro_seg_off[st][seg_id] = Some(soff);
            let seg = SEG_NAMES[seg_id];
            push_pack(&mut names, &format!("{sname}_seg_{seg}_n"), &SUB_NAT10_SUFFIX);
            push_pack(&mut names, &format!("{sname}_seg_{seg}_cp"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{sname}_seg_{seg}_md"), &CENT14_SUFFIX);
            push_pack(&mut names, &format!("{sname}_seg_{seg}_tg"), &CENT14_SUFFIX);
            for suf in ["mean", "b_net", "b_p3s", "b_bst"] {
                names.push(format!("{sname}_seg_{seg}_s16_{suf}"));
            }
            assert_eq!(names.len() - soff, SUB_MICRO_LEN);
        }

        // Drifts
        let drf_slice: &[usize] = if dense {
            &DENSE_MICRO_DRIFTS
        } else {
            &SPARSE_MICRO_DRIFTS
        };
        for &drf_id in drf_slice {
            let doff = names.len();
            micro_drf_off[st][drf_id] = Some(doff);
            let drf = DRIFT_NAMES[drf_id];
            push_pack(&mut names, &format!("{sname}_drf_{drf}_n"), &SUB_NAT10_SUFFIX);
            push_pack(&mut names, &format!("{sname}_drf_{drf}_cp"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{sname}_drf_{drf}_md"), &CENT14_SUFFIX);
            push_pack(&mut names, &format!("{sname}_drf_{drf}_tg"), &CENT14_SUFFIX);
            for suf in ["mean", "b_net", "b_p3s", "b_bst"] {
                names.push(format!("{sname}_drf_{drf}_s16_{suf}"));
            }
            assert_eq!(names.len() - doff, SUB_MICRO_LEN);
        }
    }

    // ---- 3. Micro Asymmetries (asym_dir 828 + asym_sp 414 = 1,242 cols) ----
    let micro_asym_specs: [(&str, usize, usize); 3] = [
        ("asym_dir_ud", 1, 2), // midup - middn
        ("asym_dir_ba", 3, 4), // bid1 - ask1
        ("asym_sp_wn", 5, 6),  // spw - spn
    ];
    for &(tag, st_a, _st_b) in &micro_asym_specs {
        let base_a = micro_full_off[st_a];
        for &(r0, r1) in &ASYM_MICRO_FULL_RANGES {
            for idx in r0..r1 {
                let src_n = names[base_a + idx].clone();
                let tail = src_n
                    .split_once("_full_")
                    .map(|(_, t)| t)
                    .unwrap_or(&src_n);
                names.push(format!("{tag}_full_{tail}"));
            }
        }
        // 8 medium-long sub-segs + 3 drifts (shared by both dense & sparse!)
        for &seg_id in &SPARSE_MICRO_SUBSEGS {
            let base_s = micro_seg_off[st_a][seg_id].unwrap();
            let seg = SEG_NAMES[seg_id];
            for &rel in &ASYM_SUB_IDX24 {
                let src_n = names[base_s + rel].clone();
                let needle = format!("_seg_{seg}_");
                let tail = src_n.split_once(&needle).map(|(_, t)| t).unwrap_or(&src_n);
                names.push(format!("{tag}_{seg}_{tail}"));
            }
        }
        for &drf_id in &SPARSE_MICRO_DRIFTS {
            let base_d = micro_drf_off[st_a][drf_id].unwrap();
            let drf = DRIFT_NAMES[drf_id];
            for &rel in &ASYM_SUB_IDX24 {
                let src_n = names[base_d + rel].clone();
                let needle = format!("_drf_{drf}_");
                let tail = src_n.split_once(&needle).map(|(_, t)| t).unwrap_or(&src_n);
                names.push(format!("{tag}_{drf}_{tail}"));
            }
        }
    }

    let n_stage1 = names.len();
    assert_eq!(n_stage1, 510 + 12_668 + 1_242);

    // ---- 4. Part C: 8 Macro Breathing & Spread Streams (12,512 cols) ----
    let mut macro_full_off = [[0usize; 4]; N_MACRO_STREAMS];
    let mut macro_sub_exmkt_off = [[0usize; 12]; N_MACRO_STREAMS];
    let mut macro_sub_exind_off = [[0usize; 9]; N_MACRO_STREAMS];

    for m in 0..N_MACRO_STREAMS {
        let mname = MACRO_STREAM_NAMES[m];
        for bg in 0..4 {
            let bg_tag = BG_NAMES[bg];
            let boff = names.len();
            macro_full_off[m][bg] = boff;
            let pfx = format!("{mname}_{bg_tag}");
            if bg == 0 {
                for s in ["am_sh", "o30_sh", "c42_sh", "skew64", "kurt64", "peak64"] {
                    names.push(format!("{pfx}_shp_{s}"));
                }
            } else {
                for s in ["bgc64", "bgc237", "exl2", "skew64", "kurt64", "peak64"] {
                    names.push(format!("{pfx}_shp_{s}"));
                }
            }
            push_pack(&mut names, &format!("{pfx}_mc"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_mcc"), &CENT24_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_d64w8"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_d64w4"), &CENT14_SUFFIX);
            names.push(format!("{pfx}_d64w4_mean"));
            names.push(format!("{pfx}_d64w4_max"));
            push_pack(&mut names, &format!("{pfx}_d32w4"), &CENT14_SUFFIX);
            names.push(format!("{pfx}_d32w4_mean"));
            names.push(format!("{pfx}_d32w4_max"));
            push_pack(&mut names, &format!("{pfx}_c237p"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_c237s"), &CENT14_SUFFIX);
            for s in ["mean", "max", "std", "b_poi"] {
                names.push(format!("{pfx}_c237s_{s}"));
            }
            push_pack(&mut names, &format!("{pfx}_c64p"), &CENT14_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_c64s"), &CENT14_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_c32p"), &CENT14_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_c32s"), &CENT14_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_m32"), &PACK30_SUFFIX);
            push_pack(&mut names, &format!("{pfx}_m16"), &CENT14_SUFFIX);
            names.push(format!("{pfx}_m16_mean"));
            names.push(format!("{pfx}_m16_max"));
            for s in ["mean", "max", "b_net", "b_p3s", "b_bst", "b_poi"] {
                names.push(format!("{pfx}_m64_{s}"));
            }
            for s in [
                "w8mw4_m", "w8mw4_b", "pms237_m", "pms237_b", "m16m32_m", "m16m32_b", "dtwmc64_m",
                "dtwmc64_b",
            ] {
                names.push(format!("{pfx}_ctr_{s}"));
            }
            assert_eq!(names.len() - boff, MACRO_FULL_BG_LEN);
        }

        // Sub-segment macro: exmkt (8 sub-segs + 4 drifts = 12)
        for p in 0..12 {
            let soff = names.len();
            macro_sub_exmkt_off[m][p] = soff;
            let ptag = if p < 8 {
                SUB_MACRO_SEG_NAMES[p]
            } else {
                DRIFT_NAMES[p - 8]
            };
            push_pack(&mut names, &format!("{mname}_sub_mkt_{ptag}"), &CENT14_SUFFIX);
            for s in ["dtw_m", "dtw_b", "c32p_m", "c32s_m", "m16_m", "m16_b"] {
                names.push(format!("{mname}_sub_mkt_{ptag}_{s}"));
            }
            assert_eq!(names.len() - soff, MACRO_SUB_PERSP_LEN);
        }

        // Sub-segment macro: exind (6 sub-segs + 3 drifts = 9)
        for p in 0..9 {
            let soff = names.len();
            macro_sub_exind_off[m][p] = soff;
            let ptag = if p < 6 {
                SUB_MACRO_SEG_NAMES[p]
            } else {
                DRIFT_NAMES[p - 6]
            };
            push_pack(&mut names, &format!("{mname}_sub_ind_{ptag}"), &CENT14_SUFFIX);
            for s in ["dtw_m", "dtw_b", "c32p_m", "c32s_m", "m16_m", "m16_b"] {
                names.push(format!("{mname}_sub_ind_{ptag}_{s}"));
            }
            assert_eq!(names.len() - soff, MACRO_SUB_PERSP_LEN);
        }
    }

    // ---- 5. Macro Asymmetries (asym_ofi 732 + asym_br 480 + asym_bg 768 = 1,980 cols) ----
    // asym_ofi full (3 pairs x 4 bg x 46 = 552)
    let ofi_pairs: [(&str, usize, usize); 3] = [("1v5", 1, 3), ("1v10", 1, 4), ("3v10", 2, 4)];
    for &(ptag, ma, _mb) in &ofi_pairs {
        for bg in 0..4 {
            let bg_tag = BG_NAMES[bg];
            let base_a = macro_full_off[ma][bg];
            for &rel in &ASYM_OFI_IDX46 {
                let src_n = names[base_a + rel].clone();
                let needle = format!("_{bg_tag}_");
                let tail = src_n.split_once(&needle).map(|(_, t)| t).unwrap_or(&src_n);
                names.push(format!("asym_ofi_{ptag}_{bg_tag}_{tail}"));
            }
        }
    }
    // asym_ofi sub exmkt (2 pairs x 9 perspectives x 10 = 180)
    // perspectives in macro_sub_exmkt_off: 0..6 (am,pm,o30,c42,core,edge) + 8..11 (dpm,dc42,dcor)
    let sub9_idx: [usize; 9] = [0, 1, 2, 3, 4, 5, 8, 9, 10];
    for &(ptag, ma, _mb) in &[("1v5", 1usize, 3usize), ("1v10", 1usize, 4usize)] {
        for &p in &sub9_idx {
            let base_p = macro_sub_exmkt_off[ma][p];
            let seg_tag = if p < 8 {
                SUB_MACRO_SEG_NAMES[p]
            } else {
                DRIFT_NAMES[p - 8]
            };
            for &rel in &ASYM_SUB_MAC_IDX10 {
                let src_n = names[base_p + rel].clone();
                let needle = format!("_sub_mkt_{seg_tag}_");
                let tail = src_n.split_once(&needle).map(|(_, t)| t).unwrap_or(&src_n);
                names.push(format!("asym_ofi_{ptag}_s_{seg_tag}_{tail}"));
            }
        }
    }

    // asym_br (4 pairs x 4 bg x 30 = 480)
    let br_pairs: [(&str, usize, usize); 4] = [
        ("b5vbt", 5, 6),
        ("o5vb5", 3, 5),
        ("bsvo5", 7, 3),
        ("spvbt", 0, 6),
    ];
    for &(ptag, _ma, _mb) in &br_pairs {
        for bg in 0..4 {
            let bg_tag = BG_NAMES[bg];
            push_pack(&mut names, &format!("asym_br_{ptag}_{bg_tag}"), &PACK30_SUFFIX);
        }
    }

    // asym_bg (8 streams x 4 bg-scale diffs x 24 = 768)
    let bg_diff_specs: [(&str, usize, usize); 4] = [
        ("indmmkt", 2, 1),
        ("liqmmkt", 3, 1),
        ("indmliq", 2, 3),
        ("mktmraw", 1, 0),
    ];
    for m in 0..N_MACRO_STREAMS {
        let mname = MACRO_STREAM_NAMES[m];
        for &(dtag, bga, _bgb) in &bg_diff_specs {
            let base_a = macro_full_off[m][bga];
            let needle = format!("_{}_", BG_NAMES[bga]);
            for &rel in &ASYM_BG_IDX24 {
                let src_n = names[base_a + rel].clone();
                let tail = src_n.split_once(&needle).map(|(_, t)| t).unwrap_or(&src_n);
                names.push(format!("asym_bg_{mname}_{dtag}_{tail}"));
            }
        }
    }

    let n_stage3 = names.len() - n_stage1;
    assert_eq!(n_stage3, 12_512 + 1_980);

    // ---- 6. Stage 4a: asym_xdim (130 cols) ----
    let off_asym_xdim = names.len();
    let xdim_src_base = [
        micro_full_off[0] + OFF_FULL_COMP_P30,    // midall full comp Pack30
        micro_full_off[5] + OFF_FULL_COMP_P30,    // spw full comp Pack30
        macro_full_off[0][1] + OFF_MAC_MCOMP_P30, // spenv exmkt mcomp Pack30
        macro_full_off[6][1] + OFF_MAC_MCOMP_P30, // brtot exmkt mcomp Pack30
        macro_full_off[1][1] + OFF_MAC_MCOMP_P30, // ofi1 exmkt mcomp Pack30
        macro_full_off[7][1] + OFF_MAC_MCOMP_P30, // bslope exmkt mcomp Pack30
    ];
    let xdim_ops = [
        "all6", "mic2", "mac4", "micmmac", "midmsp", "spmbr", "o1msp", "bsmsp", "spwmsp", "xstd",
    ];
    for &op in &xdim_ops {
        for &ci in &XDIM13_IN_PACK30 {
            names.push(format!("asym_xdim_{op}_{}", PACK30_SUFFIX[ci]));
        }
    }

    // ---- 7. Stage 4b: csz (3-scale CS z-score on ~600 diverse core columns -> 1,800 cols) ----
    let mut csz_src_cols: Vec<usize> = Vec::with_capacity(640);
    // 7a. nat full + dpm + dc42 key baselines (36 cols)
    let nat_pick = [0, 3, 6, 7, 9, 10, 13, 15, 16, 20, 24, 29];
    for &m in &nat_pick {
        csz_src_cols.push(m); // full (seg 0)
        csz_src_cols.push(N_SEGS * N_NAT_METRICS + m); // dpm (drift 0)
        csz_src_cols.push((N_SEGS + 1) * N_NAT_METRICS + m); // dc42 (drift 1)
    }
    // 7b. 7 Micro streams core pillars (7 x 36 = 252 cols)
    // From full: comp (mean, b_net, b_p3s, b_bst, b_poi, p_bar, p_rom, p_grv, p_chr, h_bg, h_rm) [11]
    //          + med10 (mean, b_net, b_p3s, p_bar, p_rom, p_grv) [6]
    //          + tg27 (mean, b_net, b_p3s, p_bar, p_grv) [5]
    //          + sp16 (mean, b_net, b_p3s, p_chr) [4]
    //          + nat (npvi, spvi, ent, sslp, scurv, sflat) [6]
    //          + dpm & dc42 comp (mean, b_net) [4]
    // Total = 36 per micro stream -> 252 cols
    for st in 0..N_MICRO_STREAMS {
        let f = micro_full_off[st];
        for &o in &[0, 11, 12, 13, 14, 16, 18, 19, 22, 24, 25] {
            csz_src_cols.push(f + OFF_FULL_COMP_P30 + o);
        }
        for &o in &[0, 11, 12, 16, 18, 19] {
            csz_src_cols.push(f + OFF_FULL_MED10_P30 + o);
        }
        for &o in &[0, 11, 12, 16, 19] {
            csz_src_cols.push(f + OFF_FULL_TG27_P30 + o);
        }
        for &o in &[0, 11, 12, 22] {
            csz_src_cols.push(f + OFF_FULL_SP16_P30 + o);
        }
        for &o in &[0, 1, 2, 4, 8, 7] {
            csz_src_cols.push(f + o);
        }
        let dpm = micro_drf_off[st][0].unwrap();
        let dc42 = micro_drf_off[st][1].unwrap();
        csz_src_cols.push(dpm + 10); // comp mean
        csz_src_cols.push(dpm + 21); // comp b_net
        csz_src_cols.push(dc42 + 10);
        csz_src_cols.push(dc42 + 21);
    }
    // 7c. 8 Macro streams core pillars (8 x 30 = 240 cols)
    // For each macro stream:
    //   exmkt: mcomp(mean,max,b_net,b_p3s,b_bst,b_poi,p_bar,p_rom,p_grv,p_chr) [10]
    //        + dtw64w8(mean,b_net,b_p3s) [3] + c237p(mean,b_net,b_poi) [3] + m32(mean,b_net) [2] + bgc64(0) [1] = 19
    //   exind: mcomp(mean,b_net,b_p3s,b_poi,p_bar,p_grv) [6]
    //   exliq: mcomp(mean,b_net,b_p3s) [3]
    //   sub exmkt dpm & dc42 cb_net [2]
    // Total = 30 per macro stream -> 240 cols
    for m in 0..N_MACRO_STREAMS {
        let em = macro_full_off[m][1];
        for &o in &[0, 1, 11, 12, 13, 14, 16, 18, 19, 22] {
            csz_src_cols.push(em + OFF_MAC_MCOMP_P30 + o);
        }
        for &o in &[0, 11, 12] {
            csz_src_cols.push(em + OFF_MAC_DTW64W8_P30 + o);
        }
        for &o in &[0, 11, 14] {
            csz_src_cols.push(em + OFF_MAC_C237P_P30 + o);
        }
        for &o in &[0, 11] {
            csz_src_cols.push(em + OFF_MAC_M32_P30 + o);
        }
        csz_src_cols.push(em); // bgc64

        let ei = macro_full_off[m][2];
        for &o in &[0, 11, 12, 14, 16, 19] {
            csz_src_cols.push(ei + OFF_MAC_MCOMP_P30 + o);
        }
        let el = macro_full_off[m][3];
        for &o in &[0, 11, 12] {
            csz_src_cols.push(el + OFF_MAC_MCOMP_P30 + o);
        }
        csz_src_cols.push(macro_sub_exmkt_off[m][8] + 12); // dpm cb_net
        csz_src_cols.push(macro_sub_exmkt_off[m][9] + 12); // dc42 cb_net
    }
    // 7d. Asymmetry highlights (72 cols -> total 36 + 252 + 240 + 72 = 600 cols!)
    // Pick key columns from asym_dir, asym_sp, asym_ofi, asym_br, asym_bg, asym_xdim by scanning exact names
    let asym_targets = [
        "asym_dir_ud_full_comp_mean",
        "asym_dir_ud_full_comp_b_net",
        "asym_dir_ud_full_comp_b_p3s",
        "asym_dir_ud_full_comp_b_bst",
        "asym_dir_ud_full_med10js_mean",
        "asym_dir_ud_full_med10js_b_net",
        "asym_dir_ud_full_tg27js_mean",
        "asym_dir_ud_full_sp16js_mean",
        "asym_dir_ud_full_nat_npvi",
        "asym_dir_ud_full_nat_sslp",
        "asym_dir_ud_dpm_cp_mean",
        "asym_dir_ud_dc42_cp_mean",
        "asym_dir_ba_full_comp_mean",
        "asym_dir_ba_full_comp_b_net",
        "asym_dir_ba_full_comp_b_p3s",
        "asym_dir_ba_full_med10js_mean",
        "asym_dir_ba_full_tg27js_mean",
        "asym_dir_ba_full_sp16js_mean",
        "asym_dir_ba_full_nat_npvi",
        "asym_dir_ba_dpm_cp_mean",
        "asym_sp_wn_full_comp_mean",
        "asym_sp_wn_full_comp_b_net",
        "asym_sp_wn_full_comp_b_p3s",
        "asym_sp_wn_full_comp_b_bst",
        "asym_sp_wn_full_med10js_mean",
        "asym_sp_wn_full_med10js_b_net",
        "asym_sp_wn_full_tg27js_mean",
        "asym_sp_wn_full_sp16js_mean",
        "asym_sp_wn_full_nat_npvi",
        "asym_sp_wn_full_nat_ent",
        "asym_sp_wn_dpm_cp_mean",
        "asym_sp_wn_dc42_cp_mean",
        "asym_ofi_1v5_exmkt_mc_mean",
        "asym_ofi_1v5_exmkt_mc_b_net",
        "asym_ofi_1v5_exmkt_mc_b_p3s",
        "asym_ofi_1v5_exmkt_d64w8_mean",
        "asym_ofi_1v5_exind_mc_mean",
        "asym_ofi_1v5_exind_mc_b_net",
        "asym_ofi_1v10_exmkt_mc_mean",
        "asym_ofi_1v10_exmkt_mc_b_net",
        "asym_ofi_1v10_exmkt_mc_b_p3s",
        "asym_ofi_1v10_exmkt_d64w8_mean",
        "asym_ofi_1v10_exind_mc_mean",
        "asym_ofi_1v10_exind_mc_b_net",
        "asym_ofi_3v10_exmkt_mc_mean",
        "asym_ofi_3v10_exmkt_mc_b_net",
        "asym_br_b5vbt_exmkt_mean",
        "asym_br_b5vbt_exmkt_b_net",
        "asym_br_o5vb5_exmkt_mean",
        "asym_br_o5vb5_exmkt_b_net",
        "asym_br_bsvo5_exmkt_mean",
        "asym_br_bsvo5_exmkt_b_net",
        "asym_br_spvbt_exmkt_mean",
        "asym_br_spvbt_exmkt_b_net",
        "asym_bg_spenv_indmmkt_mc_mean",
        "asym_bg_spenv_indmmkt_mc_b_net",
        "asym_bg_spenv_liqmmkt_mc_mean",
        "asym_bg_spenv_liqmmkt_mc_b_net",
        "asym_bg_spenv_mktmraw_mc_mean",
        "asym_bg_ofi1_indmmkt_mc_mean",
        "asym_bg_ofi1_liqmmkt_mc_mean",
        "asym_bg_brtot_indmmkt_mc_mean",
        "asym_bg_brtot_liqmmkt_mc_mean",
        "asym_bg_bslope_indmmkt_mc_mean",
        "asym_xdim_all6_mean",
        "asym_xdim_all6_b_net",
        "asym_xdim_all6_b_p3s",
        "asym_xdim_micmmac_b_net",
        "asym_xdim_midmsp_b_net",
        "asym_xdim_spmbr_b_net",
        "asym_xdim_o1msp_b_net",
        "asym_xdim_xstd_b_net",
    ];
    let name_to_idx: std::collections::HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    for &t in &asym_targets {
        let idx = *name_to_idx
            .get(t)
            .unwrap_or_else(|| panic!("csz target not found in schema: {t}"));
        csz_src_cols.push(idx);
    }
    assert_eq!(csz_src_cols.len(), 600);

    let off_csz_mkt = names.len();
    for &src_i in &csz_src_cols {
        let s = names[src_i].clone();
        names.push(format!("csz_mkt_{s}"));
    }
    let off_csz_ind = names.len();
    for &src_i in &csz_src_cols {
        let s = names[src_i].clone();
        names.push(format!("csz_ind_{s}"));
    }
    let off_csz_liq = names.len();
    for &src_i in &csz_src_cols {
        let s = names[src_i].clone();
        names.push(format!("csz_liq_{s}"));
    }

    // Verify 100% unique names and clean prefix counts!
    let mut uniq = HashSet::with_capacity(names.len());
    for n in &names {
        assert!(uniq.insert(n.as_str()), "duplicate factor name: {n}");
    }

    let n_total = names.len();
    FactorSchema {
        names,
        n_stage1,
        n_stage3,
        n_total,
        micro_full_off,
        micro_seg_off,
        micro_drf_off,
        macro_full_off,
        macro_sub_exmkt_off,
        macro_sub_exind_off,
        off_asym_xdim,
        xdim_src_base,
        off_csz_mkt,
        off_csz_ind,
        off_csz_liq,
        csz_src_cols,
    }
}

// ============================================================================
// Stage 1: Per-Stock Micro & Native Synthesis (Zero Cross-Stock Dependency)
// ============================================================================

#[inline]
fn write_slice_f32(dst: &mut [f32], cur: &mut usize, vals: &[f64]) {
    let end = *cur + vals.len();
    for i in 0..vals.len() {
        dst[*cur + i] = clean_f32(vals[i]);
    }
    *cur = end;
}

#[inline]
fn write_nan_n(dst: &mut [f32], cur: &mut usize, n: usize) {
    for i in 0..n {
        dst[*cur + i] = f32::NAN;
    }
    *cur += n;
}

#[inline(never)]
fn fill_micro_full_block(
    mf_opt: Option<&MicroFeaturesV2>,
    dense: bool,
    corpus: &PreparedCorpus,
    dst: &mut [f32],
    cur: &mut usize,
) {
    let block_len = if dense {
        FULL_MICRO_BASE_LEN + FULL_MICRO_W50_LEN
    } else {
        FULL_MICRO_BASE_LEN
    };
    let Some(mf) = mf_opt else {
        write_nan_n(dst, cur, block_len);
        return;
    };

    // 1. 30 native micro scalars
    let w3_ctr = mf.smooth_w3.p[7] + mf.smooth_w3.p[8];
    let w10_ctr = mf.smooth_w10.p[7] + mf.smooth_w10.p[8];
    let med_ctr = mf.median_w10.p[7] + mf.median_w10.p[8];
    let w20_ctr = mf
        .smooth_w20
        .as_ref()
        .map(|h| h.p[7] + h.p[8])
        .unwrap_or(f64::NAN);
    let nat30 = [
        mf.ms_raw[0],
        mf.ms_raw[1],
        mf.ms_raw[2],
        mf.ms_raw[3],
        mf.ms_raw[4],
        mf.ms_raw[5],
        mf.ms_raw[6],
        mf.ms_raw[7],
        mf.ms_raw[5] - mf.ms_raw[6],
        mf.med_pvi_w10,
        mf.med_ent_w10,
        mf.pvi_w3,
        mf.pvi_w5,
        mf.pvi_w20,
        if mf.pvi_w20.is_finite() {
            mf.pvi_w20 - mf.pvi_w3
        } else {
            f64::NAN
        },
        if w20_ctr.is_finite() {
            w20_ctr - w3_ctr
        } else {
            f64::NAN
        },
        med_ctr - w10_ctr,
        mf.acf_16[0],
        mf.acf_16[1],
        mf.acf_16[2],
        mf.acf_16[3],
        mf.acf_16[2] - 0.5 * (mf.acf_16[1] + mf.acf_16[3]),
        mf.acf_16[7],
        mf.motif_trans_9.p[4],
        mf.motif_trans_9.p[2] + mf.motif_trans_9.p[6],
        mf.tg_ent,
        mf.motif_trigram_27.p[13],
        mf.motif_trigram_27.p[2]
            + mf.motif_trigram_27.p[6]
            + mf.motif_trigram_27.p[18]
            + mf.motif_trigram_27.p[20],
        mf.motif_trigram_27.p[0] + mf.motif_trigram_27.p[2],
        mf.raw_ratio.p[7] + mf.raw_ratio.p[8],
    ];
    write_slice_f32(dst, cur, &nat30);

    // 2. Compute each core piece & centroid pillar ONCE, then derive comp & mwcomp with zero duplication!
    let p_w3 = eval_pieces(corpus, |t| js_sim(&mf.smooth_w3, &t.smooth_w3));
    let p_w5 = eval_pieces(corpus, |t| js_sim(&mf.smooth_w5, &t.smooth_w5));
    let p_w10 = eval_pieces(corpus, |t| js_sim(&mf.smooth_w10, &t.smooth_w10));
    let p_med = eval_pieces(corpus, |t| js_sim(&mf.median_w10, &t.median_w10));
    let p_raw = eval_pieces(corpus, |t| js_sim(&mf.raw_ratio, &t.raw_ratio));
    let p_tg = eval_pieces(corpus, |t| js_sim(&mf.motif_trigram_27, &t.motif_trigram_27));
    let p_sp16 = eval_pieces(corpus, |t| js_sim(&mf.spec_bands_16, &t.spec_bands_16));
    let p_acf = eval_pieces(corpus, |t| {
        cos_sim01_arr(&mf.acf_16, mf.acf_norm, &t.acf_16, t.acf_norm)
    });
    let p_sc8 = eval_pieces(corpus, |t| rbf_sim_z8(&mf.ms_z, &t.ms_z));

    let mut p_comp = [0.0f64; N_PIECES];
    let mut p_mw = [0.0f64; N_PIECES];
    for i in 0..N_PIECES {
        p_comp[i] =
            (p_w10[i] + p_med[i] + p_tg[i] + p_sp16[i] + p_acf[i] + p_sc8[i]) * (1.0 / 6.0);
        p_mw[i] = 0.2 * (p_w3[i] + p_w5[i] + p_w10[i] + p_med[i] + p_raw[i]);
    }

    let mut c_medjs = [0.0f64; N_CENTROIDS];
    let mut c_tgjs = [0.0f64; N_CENTROIDS];
    let mut c_comp = [0.0f64; N_CENTROIDS];
    for i in 0..N_CENTROIDS {
        let t = &corpus.centroids[i];
        let s1 = js_sim(&mf.smooth_w10, &t.smooth_w10);
        let s2 = js_sim(&mf.median_w10, &t.median_w10);
        let s3 = js_sim(&mf.motif_trigram_27, &t.motif_trigram_27);
        let s4 = js_sim(&mf.spec_bands_16, &t.spec_bands_16);
        let s5 = cos_sim01_arr(&mf.acf_16, mf.acf_norm, &t.acf_16, t.acf_norm);
        let s6 = rbf_sim_z8(&mf.ms_z, &t.ms_z);
        c_medjs[i] = s2;
        c_tgjs[i] = s3;
        c_comp[i] = (s1 + s2 + s3 + s4 + s5 + s6) * (1.0 / 6.0);
    }

    // Write comp (Pack30 + Cent24)
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_comp, corpus));
    write_slice_f32(dst, cur, &cent24_from_centroids(&c_comp, corpus));

    // 3. mwcomp (Pack30)
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_mw, corpus));

    // 4. w3 (js Pack30 + w1 Cent14)
    let p30_w3 = pack30_from_pieces(&p_w3, corpus);
    write_slice_f32(dst, cur, &p30_w3);
    let c_w3w1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.smooth_w3, &t.smooth_w3));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_w3w1, corpus));

    // 5. w5 (js Pack30 + w1 Cent14)
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_w5, corpus));
    let c_w5w1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.smooth_w5, &t.smooth_w5));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_w5w1, corpus));

    // 6. w10 (js Pack30 + cos/l1/w1 Cent14)
    let p30_w10 = pack30_from_pieces(&p_w10, corpus);
    write_slice_f32(dst, cur, &p30_w10);
    let c_w10cos = eval_centroids(corpus, |t| cos_sim_prob(&mf.smooth_w10, &t.smooth_w10));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_w10cos, corpus));
    let c_w10l1 = eval_centroids(corpus, |t| l1_sim_prob(&mf.smooth_w10, &t.smooth_w10));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_w10l1, corpus));
    let c_w10w1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.smooth_w10, &t.smooth_w10));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_w10w1, corpus));

    // 7. w20 (js Pack30 + w1 Cent14)
    let p30_w20_opt = if let Some(h20) = &mf.smooth_w20 {
        let p_w20 = eval_pieces(corpus, |t| js_sim(h20, &t.smooth_w20));
        let p30 = pack30_from_pieces(&p_w20, corpus);
        write_slice_f32(dst, cur, &p30);
        let c_w20w1 = eval_centroids(corpus, |t| w1_sim_prob(h20, &t.smooth_w20));
        write_slice_f32(dst, cur, &cent14_from_centroids(&c_w20w1, corpus));
        Some(p30)
    } else {
        write_nan_n(dst, cur, 44);
        None
    };

    // 8. med10 (js Pack30 + cos/l1/w1 Cent14 + js Cent24 — reuses p_med & c_medjs!)
    let p30_med = pack30_from_pieces(&p_med, corpus);
    write_slice_f32(dst, cur, &p30_med);
    let c_medcos = eval_centroids(corpus, |t| cos_sim_prob(&mf.median_w10, &t.median_w10));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_medcos, corpus));
    let c_medl1 = eval_centroids(corpus, |t| l1_sim_prob(&mf.median_w10, &t.median_w10));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_medl1, corpus));
    let c_medw1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.median_w10, &t.median_w10));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_medw1, corpus));
    write_slice_f32(dst, cur, &cent24_from_centroids(&c_medjs, corpus));

    // 9. raw16 (js Pack30 + w1 Cent14 — reuses p_raw!)
    let p30_raw = pack30_from_pieces(&p_raw, corpus);
    write_slice_f32(dst, cur, &p30_raw);
    let c_raww1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.raw_ratio, &t.raw_ratio));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_raww1, corpus));

    // 10. mt9 (js Pack30 + l1 Cent14)
    let p_mt9 = eval_pieces(corpus, |t| js_sim(&mf.motif_trans_9, &t.motif_trans_9));
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_mt9, corpus));
    let c_mt9l1 = eval_centroids(corpus, |t| l1_sim_prob(&mf.motif_trans_9, &t.motif_trans_9));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_mt9l1, corpus));

    // 11. tg27 (js Pack30 + cos/l1 Cent14 + js Cent24 — reuses p_tg & c_tgjs!)
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_tg, corpus));
    let c_tgcos = eval_centroids(corpus, |t| cos_sim_prob(&mf.motif_trigram_27, &t.motif_trigram_27));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_tgcos, corpus));
    let c_tgl1 = eval_centroids(corpus, |t| l1_sim_prob(&mf.motif_trigram_27, &t.motif_trigram_27));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_tgl1, corpus));
    write_slice_f32(dst, cur, &cent24_from_centroids(&c_tgjs, corpus));

    // 12. sp8 (js Pack30 + w1 Cent14)
    let p_sp8 = eval_pieces(corpus, |t| js_sim(&mf.spec_bands_8, &t.spec_bands_8));
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_sp8, corpus));
    let c_sp8w1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.spec_bands_8, &t.spec_bands_8));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_sp8w1, corpus));

    // 13. sp16 (js Pack30 + cos/l1/w1 Cent14 — reuses p_sp16!)
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_sp16, corpus));
    let c_sp16cos = eval_centroids(corpus, |t| cos_sim_prob(&mf.spec_bands_16, &t.spec_bands_16));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_sp16cos, corpus));
    let c_sp16l1 = eval_centroids(corpus, |t| l1_sim_prob(&mf.spec_bands_16, &t.spec_bands_16));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_sp16l1, corpus));
    let c_sp16w1 = eval_centroids(corpus, |t| w1_sim_prob(&mf.spec_bands_16, &t.spec_bands_16));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_sp16w1, corpus));

    // 14. acf16 (cos Pack28NoMet + l1 Cent14 — reuses p_acf!)
    write_slice_f32(dst, cur, &pack28_nomet_from_pieces(&p_acf, corpus));
    let c_acfl1 = eval_centroids(corpus, |t| exp_l1_sim_arr(&mf.acf_16, &t.acf_16, 4.0));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_acfl1, corpus));

    // 15. sc8 (rbf Pack30 + cos/l1 Cent14 — reuses p_sc8!)
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_sc8, corpus));
    let c_sc8cos = eval_centroids(corpus, |t| {
        cos_sim01_arr(&mf.ms_z, mf.ms_z_norm, &t.ms_z, t.ms_z_norm)
    });
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_sc8cos, corpus));
    let c_sc8l1 = eval_centroids(corpus, |t| exp_l1_sim_arr(&mf.ms_z, &t.ms_z, 12.0));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_sc8l1, corpus));

    // 16. Cross-window diffs: w20-w3, med10-w10, w10-raw16 (3 * 13 = 39)
    if let Some(p30_w20) = &p30_w20_opt {
        for &ci in &CORE13_IN_PACK30 {
            dst[*cur] = clean_f32(p30_w20[ci] - p30_w3[ci]);
            *cur += 1;
        }
    } else {
        write_nan_n(dst, cur, 13);
    }
    for &ci in &CORE13_IN_PACK30 {
        dst[*cur] = clean_f32(p30_med[ci] - p30_w10[ci]);
        *cur += 1;
    }
    for &ci in &CORE13_IN_PACK30 {
        dst[*cur] = clean_f32(p30_w10[ci] - p30_raw[ci]);
        *cur += 1;
    }

    // 17. Optional w50 on dense streams (57 cols)
    if dense {
        if let Some(h50) = &mf.smooth_w50 {
            let p_w50 = eval_pieces(corpus, |t| js_sim(h50, &t.smooth_w50));
            let p30_w50 = pack30_from_pieces(&p_w50, corpus);
            write_slice_f32(dst, cur, &p30_w50);
            let c_w50w1 = eval_centroids(corpus, |t| w1_sim_prob(h50, &t.smooth_w50));
            write_slice_f32(dst, cur, &cent14_from_centroids(&c_w50w1, corpus));
            for &ci in &CORE13_IN_PACK30 {
                dst[*cur] = clean_f32(p30_w50[ci] - p30_w3[ci]);
                *cur += 1;
            }
        } else {
            write_nan_n(dst, cur, FULL_MICRO_W50_LEN);
        }
    }
}

fn fill_sub_micro_72(
    mf_opt: Option<&MicroFeaturesV2>,
    corpus: &PreparedCorpus,
    dst: &mut [f32],
    cur: &mut usize,
) {
    let Some(mf) = mf_opt else {
        write_nan_n(dst, cur, SUB_MICRO_LEN);
        return;
    };
    let nat10 = [
        mf.ms_raw[0],
        mf.ms_raw[1],
        mf.ms_raw[2],
        mf.ms_raw[3],
        mf.ms_raw[4],
        mf.ms_raw[5] - mf.ms_raw[6],
        mf.ms_raw[7],
        mf.med_pvi_w10,
        mf.acf_16[0],
        mf.tg_ent,
    ];
    write_slice_f32(dst, cur, &nat10);

    // Fused single 36-piece loop: computes p_comp AND saves p_s16 (eliminates duplicate sp16 loop!)
    let mut p_comp = [0.0f64; N_PIECES];
    let mut p_s16 = [0.0f64; N_PIECES];
    for i in 0..N_PIECES {
        let t = &corpus.pieces[i];
        let s1 = js_sim(&mf.smooth_w10, &t.smooth_w10);
        let s2 = js_sim(&mf.median_w10, &t.median_w10);
        let s3 = js_sim(&mf.motif_trigram_27, &t.motif_trigram_27);
        let s4 = js_sim(&mf.spec_bands_16, &t.spec_bands_16);
        let s5 = cos_sim01_arr(&mf.acf_16, mf.acf_norm, &t.acf_16, t.acf_norm);
        let s6 = rbf_sim_z8(&mf.ms_z, &t.ms_z);
        p_s16[i] = s4;
        p_comp[i] = (s1 + s2 + s3 + s4 + s5 + s6) * (1.0 / 6.0);
    }
    write_slice_f32(dst, cur, &pack30_from_pieces(&p_comp, corpus));

    // Fused 12-centroid loop for median_w10 and motif_trigram_27
    let mut c_med = [0.0f64; N_CENTROIDS];
    let mut c_tg = [0.0f64; N_CENTROIDS];
    for i in 0..N_CENTROIDS {
        let t = &corpus.centroids[i];
        c_med[i] = js_sim(&mf.median_w10, &t.median_w10);
        c_tg[i] = js_sim(&mf.motif_trigram_27, &t.motif_trigram_27);
    }
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_med, corpus));
    write_slice_f32(dst, cur, &cent14_from_centroids(&c_tg, corpus));

    // Direct 4-stat extraction for p_s16 (exact match with pack30_from_pieces indices [0,11,12,13])
    let mut sum_s16 = 0.0;
    for k in 0..N_REAL_PIECES {
        sum_s16 += p_s16[corpus.real_indices[k]];
    }
    let mean_s16 = sum_s16 / (N_REAL_PIECES as f64);
    let c_met = p_s16[corpus.ctrl_piece_idx[0]];
    let c_poi = p_s16[corpus.ctrl_piece_idx[1]];
    let c_bst = p_s16[corpus.ctrl_piece_idx[2]];
    let c_p3s = p_s16[corpus.ctrl_piece_idx[3]];
    let b_net = mean_s16 - 0.25 * (c_met + c_poi + c_bst + c_p3s);
    let s4 = [mean_s16, b_net, mean_s16 - c_p3s, mean_s16 - c_bst];
    write_slice_f32(dst, cur, &s4);
}

#[inline]
fn diff_f32(a: f32, b: f32) -> f32 {
    if a.is_finite() && b.is_finite() {
        let d = a - b;
        if d.is_finite() {
            d
        } else {
            f32::NAN
        }
    } else {
        f32::NAN
    }
}

pub struct Stage1Interim {
    pub code: String,
    pub liq_score: f64,
    pub stage1_vals: Vec<f32>,
    pub macro_raw: Box<StockMacroRaw>,
}

#[inline(never)]
pub fn run_stage1_stock(
    code: &str,
    date: i64,
    corpus: &PreparedCorpus,
    schema: &FactorSchema,
    prof: &Stage1Profile,
    sc: &mut ObScratch,
) -> Option<Stage1Interim> {
    let mut vals = vec![f32::NAN; schema.n_stage1];
    let nat_len = (N_SEGS + N_DRIFTS) * N_NAT_METRICS;
    let hdr = extract_stock_orderbook_into(code, date, sc, &mut vals[0..nat_len])?;
    prof.disk_read_ns
        .fetch_add(hdr.disk_read_ns, AtomicOrdering::Relaxed);
    prof.parse_ns
        .fetch_add(hdr.parse_ns, AtomicOrdering::Relaxed);
    let t_mic = Instant::now();
    let mut cur = nat_len;

    // 2. 7 Micro Event Streams
    for st in 0..N_MICRO_STREAMS {
        let dense = is_dense_micro(st);

        // Full (seg 0)
        debug_assert_eq!(cur, schema.micro_full_off[st]);
        extract_seg_dt(&sc.events[st], 0, &mut sc.dt_buf);
        let mf_full =
            extract_micro_v2(&sc.dt_buf, true, dense, corpus, &mut sc.csum_buf, &mut sc.u_buf);
        fill_micro_full_block(mf_full.as_ref(), dense, corpus, &mut vals, &mut cur);

        // Sub-segments (is_full = false skips unused w3/w5/w20/w50/raw_ratio/mt9/sp8!)
        let sub_slice: &[usize] = if dense {
            &DENSE_MICRO_SUBSEGS
        } else {
            &SPARSE_MICRO_SUBSEGS
        };
        for &seg_id in sub_slice {
            debug_assert_eq!(cur, schema.micro_seg_off[st][seg_id].unwrap());
            extract_seg_dt(&sc.events[st], seg_id, &mut sc.dt_buf);
            let mf_sub = extract_micro_v2(
                &sc.dt_buf,
                false,
                false,
                corpus,
                &mut sc.csum_buf,
                &mut sc.u_buf,
            );
            fill_sub_micro_72(mf_sub.as_ref(), corpus, &mut vals, &mut cur);
        }

        // Drifts (subtract already computed sub-segment slices!)
        let drf_slice: &[usize] = if dense {
            &DENSE_MICRO_DRIFTS
        } else {
            &SPARSE_MICRO_DRIFTS
        };
        for &drf_id in drf_slice {
            debug_assert_eq!(cur, schema.micro_drf_off[st][drf_id].unwrap());
            let (sa, sb) = DRIFT_PAIRS[drf_id];
            let oa = schema.micro_seg_off[st][sa].unwrap();
            let ob_off = schema.micro_seg_off[st][sb].unwrap();
            for j in 0..SUB_MICRO_LEN {
                vals[cur + j] = diff_f32(vals[oa + j], vals[ob_off + j]);
            }
            cur += SUB_MICRO_LEN;
        }
    }

    // 3. Micro Asymmetries: midup-middn (1,2), bid1-ask1 (3,4), spw-spn (5,6)
    for &(st_a, st_b) in &[(1usize, 2usize), (3, 4), (5, 6)] {
        let fa = schema.micro_full_off[st_a];
        let fb = schema.micro_full_off[st_b];
        for &(r0, r1) in &ASYM_MICRO_FULL_RANGES {
            for rel in r0..r1 {
                vals[cur] = diff_f32(vals[fa + rel], vals[fb + rel]);
                cur += 1;
            }
        }
        for &seg_id in &SPARSE_MICRO_SUBSEGS {
            let sa = schema.micro_seg_off[st_a][seg_id].unwrap();
            let sb = schema.micro_seg_off[st_b][seg_id].unwrap();
            for &rel in &ASYM_SUB_IDX24 {
                vals[cur] = diff_f32(vals[sa + rel], vals[sb + rel]);
                cur += 1;
            }
        }
        for &drf_id in &SPARSE_MICRO_DRIFTS {
            let da = schema.micro_drf_off[st_a][drf_id].unwrap();
            let db = schema.micro_drf_off[st_b][drf_id].unwrap();
            for &rel in &ASYM_SUB_IDX24 {
                vals[cur] = diff_f32(vals[da + rel], vals[db + rel]);
                cur += 1;
            }
        }
    }
    assert_eq!(cur, schema.n_stage1);
    prof.micro_synth_ns
        .fetch_add(t_mic.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);

    Some(Stage1Interim {
        code: code.to_string(),
        liq_score: hdr.liq_score,
        stage1_vals: vals,
        macro_raw: hdr.macro_raw,
    })
}

// ============================================================================
// Stage 2: Deterministic Cross-Sectional Background Curves (mkt / ind / liq5)
// ============================================================================

pub struct BgCurveBank {
    pub ind_ids: Vec<u8>,
    pub liq_buckets: Vec<u8>,
    // Full-day market, industry(32), liq(5) curves per macro stream (large banks on heap: < 25 KB stack!)
    pub mkt32: [[f64; 32]; N_MACRO_STREAMS],
    pub mkt64: [[f64; 64]; N_MACRO_STREAMS],
    pub mkt237: [[f64; 237]; N_MACRO_STREAMS],
    pub mkt_cnt: [usize; N_MACRO_STREAMS],

    pub ind32: Vec<[f64; 32]>,   // len = N_MACRO_STREAMS * 32, idx = m * 32 + ind
    pub ind64: Vec<[f64; 64]>,   // len = N_MACRO_STREAMS * 32
    pub ind237: Vec<[f64; 237]>, // len = N_MACRO_STREAMS * 32
    pub ind_cnt: [[usize; 32]; N_MACRO_STREAMS],

    pub liq32: Vec<[f64; 32]>,   // len = N_MACRO_STREAMS * 5, idx = m * 5 + lq
    pub liq64: Vec<[f64; 64]>,   // len = N_MACRO_STREAMS * 5
    pub liq237: Vec<[f64; 237]>, // len = N_MACRO_STREAMS * 5
    pub liq_cnt: [[usize; 5]; N_MACRO_STREAMS],

    // Sub-segment 32-beat market & industry curves
    pub sub_mkt32: Vec<[f64; 32]>, // len = N_MACRO_STREAMS * N_SUB_MACRO_SEGS, idx = m * N_SUB_MACRO_SEGS + s
    pub sub_mkt_cnt: [[usize; N_SUB_MACRO_SEGS]; N_MACRO_STREAMS],
    pub sub_ind32: Vec<[f64; 32]>, // len = N_MACRO_STREAMS * N_SUB_MACRO_SEGS * 32, idx = (m * N_SUB_MACRO_SEGS + s) * 32 + ind
    pub sub_ind_cnt: Vec<usize>,   // len = N_MACRO_STREAMS * N_SUB_MACRO_SEGS * 32
}

fn add_arr<const N: usize>(acc: &mut [f64; N], x: &[f64; N]) {
    for i in 0..N {
        acc[i] += x[i];
    }
}

fn div_arr<const N: usize>(acc: &mut [f64; N], cnt: usize) {
    if cnt > 0 {
        let inv = 1.0 / (cnt as f64);
        for i in 0..N {
            acc[i] *= inv;
        }
    }
}

#[inline(never)]
pub fn build_bg_curve_bank(
    stocks: &[Stage1Interim],
    ind_map: &std::collections::HashMap<String, u8>,
) -> Box<BgCurveBank> {
    let n = stocks.len();
    let mut ind_ids = vec![0u8; n];
    for i in 0..n {
        let id = ind_map.get(&stocks[i].code).copied().unwrap_or(0);
        ind_ids[i] = if id <= 31 { id } else { 0 };
    }

    // Deterministic 5-quintile liquidity assignment sorted by (liq_score, code)
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        stocks[a]
            .liq_score
            .total_cmp(&stocks[b].liq_score)
            .then_with(|| stocks[a].code.cmp(&stocks[b].code))
    });
    let mut liq_buckets = vec![0u8; n];
    for (rank, &idx) in order.iter().enumerate() {
        let q = ((rank * 5) / n.max(1)).min(4) as u8;
        liq_buckets[idx] = q;
    }

    let mut mkt32 = [[0.0f64; 32]; N_MACRO_STREAMS];
    let mut mkt64 = [[0.0f64; 64]; N_MACRO_STREAMS];
    let mut mkt237 = [[0.0f64; 237]; N_MACRO_STREAMS];
    let mut mkt_cnt = [0usize; N_MACRO_STREAMS];

    let mut ind32 = vec![[0.0f64; 32]; N_MACRO_STREAMS * 32];
    let mut ind64 = vec![[0.0f64; 64]; N_MACRO_STREAMS * 32];
    let mut ind237 = vec![[0.0f64; 237]; N_MACRO_STREAMS * 32];
    let mut ind_cnt = [[0usize; 32]; N_MACRO_STREAMS];

    let mut liq32 = vec![[0.0f64; 32]; N_MACRO_STREAMS * 5];
    let mut liq64 = vec![[0.0f64; 64]; N_MACRO_STREAMS * 5];
    let mut liq237 = vec![[0.0f64; 237]; N_MACRO_STREAMS * 5];
    let mut liq_cnt = [[0usize; 5]; N_MACRO_STREAMS];

    let mut sub_mkt32 = vec![[0.0f64; 32]; N_MACRO_STREAMS * N_SUB_MACRO_SEGS];
    let mut sub_mkt_cnt = [[0usize; N_SUB_MACRO_SEGS]; N_MACRO_STREAMS];
    let mut sub_ind32 = vec![[0.0f64; 32]; N_MACRO_STREAMS * N_SUB_MACRO_SEGS * 32];
    let mut sub_ind_cnt = vec![0usize; N_MACRO_STREAMS * N_SUB_MACRO_SEGS * 32];

    // Strictly sequential over lexicographically sorted stocks -> bit-exact deterministic!
    for i in 0..n {
        let st = &stocks[i];
        let ind = ind_ids[i] as usize;
        let lq = liq_buckets[i] as usize;
        for m in 0..N_MACRO_STREAMS {
            if let (Some(p32), Some(p64), Some(p237)) =
                (&st.macro_raw.p32[m], &st.macro_raw.p64[m], &st.macro_raw.p237[m])
            {
                add_arr(&mut mkt32[m], p32);
                add_arr(&mut mkt64[m], p64);
                add_arr(&mut mkt237[m], p237);
                mkt_cnt[m] += 1;

                if ind > 0 {
                    let iidx = m * 32 + ind;
                    add_arr(&mut ind32[iidx], p32);
                    add_arr(&mut ind64[iidx], p64);
                    add_arr(&mut ind237[iidx], p237);
                    ind_cnt[m][ind] += 1;
                }

                let lidx = m * 5 + lq;
                add_arr(&mut liq32[lidx], p32);
                add_arr(&mut liq64[lidx], p64);
                add_arr(&mut liq237[lidx], p237);
                liq_cnt[m][lq] += 1;
            }
            for s in 0..N_SUB_MACRO_SEGS {
                if let Some(sp) = &st.macro_raw.sub32[m][s] {
                    let sm_idx = m * N_SUB_MACRO_SEGS + s;
                    add_arr(&mut sub_mkt32[sm_idx], sp);
                    sub_mkt_cnt[m][s] += 1;
                    if ind > 0 && s < 6 {
                        let si_idx = sm_idx * 32 + ind;
                        add_arr(&mut sub_ind32[si_idx], sp);
                        sub_ind_cnt[si_idx] += 1;
                    }
                }
            }
        }
    }

    for m in 0..N_MACRO_STREAMS {
        div_arr(&mut mkt32[m], mkt_cnt[m]);
        div_arr(&mut mkt64[m], mkt_cnt[m]);
        div_arr(&mut mkt237[m], mkt_cnt[m]);
        for ind in 1..32 {
            let iidx = m * 32 + ind;
            let c = ind_cnt[m][ind];
            div_arr(&mut ind32[iidx], c);
            div_arr(&mut ind64[iidx], c);
            div_arr(&mut ind237[iidx], c);
        }
        for lq in 0..5 {
            let lidx = m * 5 + lq;
            let c = liq_cnt[m][lq];
            div_arr(&mut liq32[lidx], c);
            div_arr(&mut liq64[lidx], c);
            div_arr(&mut liq237[lidx], c);
        }
        for s in 0..N_SUB_MACRO_SEGS {
            let sm_idx = m * N_SUB_MACRO_SEGS + s;
            div_arr(&mut sub_mkt32[sm_idx], sub_mkt_cnt[m][s]);
            if s < 6 {
                for ind in 1..32 {
                    let si_idx = sm_idx * 32 + ind;
                    div_arr(&mut sub_ind32[si_idx], sub_ind_cnt[si_idx]);
                }
            }
        }
    }

    Box::new(BgCurveBank {
        ind_ids,
        liq_buckets,
        mkt32,
        mkt64,
        mkt237,
        mkt_cnt,
        ind32,
        ind64,
        ind237,
        ind_cnt,
        liq32,
        liq64,
        liq237,
        liq_cnt,
        sub_mkt32,
        sub_mkt_cnt,
        sub_ind32,
        sub_ind_cnt,
    })
}

// ============================================================================
// Stage 3: Parallel Per-Stock Macro Matching & Macro Asymmetries -> vals_flat
// ============================================================================

fn sub_arr<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0f64; N];
    for i in 0..N {
        out[i] = a[i] - b[i];
    }
    out
}

#[inline]
fn split_48(all: &[f64; N_ALL_TARGETS]) -> ([f64; N_PIECES], [f64; N_CENTROIDS]) {
    let mut p = [0.0f64; N_PIECES];
    p.copy_from_slice(&all[0..N_PIECES]);
    let mut c = [0.0f64; N_CENTROIDS];
    c.copy_from_slice(&all[N_PIECES..N_ALL_TARGETS]);
    (p, c)
}

#[inline(never)]
fn fill_macro_full_bg_block(
    p32: &[f64; 32],
    p64: &[f64; 64],
    p237: &[f64; 237],
    bg32: Option<&[f64; 32]>,
    bg64: Option<&[f64; 64]>,
    bg237: Option<&[f64; 237]>,
    corpus: &PreparedCorpus,
    row: &mut [f32],
    cur: &mut usize,
) {
    let (c32, c64, c237, shp0, shp1, shp2) = match (bg32, bg64, bg237) {
        (Some(b32), Some(b64), Some(b237)) => {
            let ex32 = sub_arr(p32, b32);
            let ex64 = sub_arr(p64, b64);
            let ex237 = sub_arr(p237, b237);
            let bgc64 = pearson_slice(p64, b64);
            let bgc237 = pearson_slice(p237, b237);
            let mut l2 = 0.0;
            for i in 0..64 {
                l2 += ex64[i] * ex64[i];
            }
            (ex32, ex64, ex237, bgc64, bgc237, l2.sqrt())
        }
        _ => {
            let mut am_sh = 0.0;
            for i in 0..120 {
                am_sh += p237[i];
            }
            let mut o30_sh = 0.0;
            for i in 0..30 {
                o30_sh += p237[i];
            }
            let mut c42_sh = 0.0;
            for i in 195..237 {
                c42_sh += p237[i];
            }
            (*p32, *p64, *p237, am_sh, o30_sh, c42_sh)
        }
    };

    let (Some(z32), Some(z64), Some(z237)) =
        (zscore_pop_arr(&c32), zscore_pop_arr(&c64), zscore_pop_arr(&c237))
    else {
        write_nan_n(row, cur, MACRO_FULL_BG_LEN);
        return;
    };

    let (skew64, kurt64, peak64) = curve_shape_64(&z64);
    write_slice_f32(row, cur, &[shp0, shp1, shp2, skew64, kurt64, peak64]);

    let ms = &corpus.macro_simd;

    // 1. Horizontal-SIMD 8-lane / 4-lane Sakoe-Chiba DTW across all 48 targets (bit-exact!)
    let (p_d64w8, c_d64w8) = dtw_all48::<64>(&z64, &ms.env64_all48_t8, 8);
    let c_d64w4 = dtw_cent12::<64>(&z64, &ms.env64_c8, &ms.env64_c4, 4);
    let (p_d32w4, c_d32w4) = dtw_all48::<32>(&z32, &ms.env32_all48_t8, 4);

    // 2. Unit-centered & average-rank vectors + batched FMA Pearson/Spearman
    let (u237, u237_ok) = unit_center_vec(&z237);
    let (ru237, ru237_ok) = unit_rank_vec(&z237);
    let (u64, u64_ok) = unit_center_vec(&z64);
    let (ru64, ru64_ok) = unit_rank_vec(&z64);
    let (u32, u32_ok) = unit_center_vec(&z32);
    let (ru32, ru32_ok) = unit_rank_vec(&z32);

    let (p_c237p, c_c237p) = split_48(&dot_corr01_batch::<237, N_ALL_TARGETS>(
        &u237,
        u237_ok,
        &ms.env237_u_all48_t,
        &ms.env237_u_all48_ok,
    ));
    let c_c237s = dot_corr01_batch::<237, N_CENTROIDS>(
        &ru237,
        ru237_ok,
        &ms.env237_ru_c12_t,
        &ms.env237_ru_c12_ok,
    );
    let (p_c64p, c_c64p) = split_48(&dot_corr01_batch::<64, N_ALL_TARGETS>(
        &u64,
        u64_ok,
        &ms.env64_u_all48_t,
        &ms.env64_u_all48_ok,
    ));
    let c_c64s = dot_corr01_batch::<64, N_CENTROIDS>(
        &ru64,
        ru64_ok,
        &ms.env64_ru_c12_t,
        &ms.env64_ru_c12_ok,
    );
    let c_c32p = dot_corr01_batch::<32, N_CENTROIDS>(
        &u32,
        u32_ok,
        &ms.env32_u_c12_t,
        &ms.env32_u_c12_ok,
    );
    let c_c32s = dot_corr01_batch::<32, N_CENTROIDS>(
        &ru32,
        ru32_ok,
        &ms.env32_ru_c12_t,
        &ms.env32_ru_c12_ok,
    );

    // 3. 48-wide & 12-wide batched sliding climax motifs with single-pass prefix std
    let pre237 = PrefixSq::<237>::new(&z237);
    let (p_m32, c_m32) = split_48(&motif_max_corr01_batch::<237, 32, N_ALL_TARGETS>(
        &z237,
        &pre237,
        &ms.motif32_all48_t,
        &ms.motif32_all48_ok,
    ));
    let (p_m16, c_m16) = split_48(&motif_max_corr01_batch::<237, 16, N_ALL_TARGETS>(
        &z237,
        &pre237,
        &ms.motif16_all48_t,
        &ms.motif16_all48_ok,
    ));
    let c_m64 = motif_max_corr01_batch::<237, 64, N_CENTROIDS>(
        &z237,
        &pre237,
        &ms.motif64_c12_t,
        &ms.motif64_c12_ok,
    );

    let mut p_mcomp = [0.0f64; N_PIECES];
    for i in 0..N_PIECES {
        p_mcomp[i] =
            (p_d64w8[i] + p_d32w4[i] + p_c237p[i] + p_c64p[i] + p_m32[i] + p_m16[i]) * (1.0 / 6.0);
    }
    let mut c_mcomp = [0.0f64; N_CENTROIDS];
    for i in 0..N_CENTROIDS {
        c_mcomp[i] =
            (c_d64w8[i] + c_d32w4[i] + c_c237p[i] + c_c64p[i] + c_m32[i] + c_m16[i]) * (1.0 / 6.0);
    }

    // Write exact 280 matched columns (6 + 280 = 286)
    write_slice_f32(row, cur, &pack30_from_pieces(&p_mcomp, corpus));
    write_slice_f32(row, cur, &cent24_from_centroids(&c_mcomp, corpus));

    let p30_d8 = pack30_from_pieces(&p_d64w8, corpus);
    write_slice_f32(row, cur, &p30_d8);

    let c14_d4 = cent14_from_centroids(&c_d64w4, corpus);
    let (d4_m, d4_x) = cent_mean_max(&c_d64w4);
    write_slice_f32(row, cur, &c14_d4);
    write_slice_f32(row, cur, &[d4_m, d4_x]);

    let c14_d32 = cent14_from_centroids(&c_d32w4, corpus);
    let (d32_m, d32_x) = cent_mean_max(&c_d32w4);
    write_slice_f32(row, cur, &c14_d32);
    write_slice_f32(row, cur, &[d32_m, d32_x]);

    let p30_c237p = pack30_from_pieces(&p_c237p, corpus);
    write_slice_f32(row, cur, &p30_c237p);

    let c14_c237s = cent14_from_centroids(&c_c237s, corpus);
    let (c237s_m, c237s_x) = cent_mean_max(&c_c237s);
    let mut c237s_v = 0.0;
    for g in 0..N_GENRES {
        let d = c_c237s[g] - c237s_m;
        c237s_v += d * d;
    }
    let c237s_std = (c237s_v / (N_GENRES as f64)).sqrt();
    let c237s_bpoi = c237s_m - c_c237s[corpus.ctrl_cent_idx[1]];
    write_slice_f32(row, cur, &c14_c237s);
    write_slice_f32(row, cur, &[c237s_m, c237s_x, c237s_std, c237s_bpoi]);

    let c14_c64p = cent14_from_centroids(&c_c64p, corpus);
    write_slice_f32(row, cur, &c14_c64p);
    write_slice_f32(row, cur, &cent14_from_centroids(&c_c64s, corpus));
    write_slice_f32(row, cur, &cent14_from_centroids(&c_c32p, corpus));
    write_slice_f32(row, cur, &cent14_from_centroids(&c_c32s, corpus));

    let p30_m32 = pack30_from_pieces(&p_m32, corpus);
    write_slice_f32(row, cur, &p30_m32);

    let c14_m16 = cent14_from_centroids(&c_m16, corpus);
    let (m16_m, m16_x) = cent_mean_max(&c_m16);
    write_slice_f32(row, cur, &c14_m16);
    write_slice_f32(row, cur, &[m16_m, m16_x]);

    let (m64_m, m64_x) = cent_mean_max(&c_m64);
    let c14_m64 = cent14_from_centroids(&c_m64, corpus);
    let m64_bbst = m64_m - c_m64[corpus.ctrl_cent_idx[2]];
    let m64_bpoi = m64_m - c_m64[corpus.ctrl_cent_idx[1]];
    write_slice_f32(
        row,
        cur,
        &[m64_m, m64_x, c14_m64[12], c14_m64[13], m64_bbst, m64_bpoi],
    );

    // 8 operator contrasts (centroid-consistent so differences are exact!)
    let (d8_cm, _) = cent_mean_max(&c_d64w8);
    let c14_d8 = cent14_from_centroids(&c_d64w8, corpus);
    let (cp237_cm, _) = cent_mean_max(&c_c237p);
    let c14_cp237 = cent14_from_centroids(&c_c237p, corpus);
    let (m32_cm, _) = cent_mean_max(&c_m32);
    let c14_m32 = cent14_from_centroids(&c_m32, corpus);
    let (cp64_cm, _) = cent_mean_max(&c_c64p);
    write_slice_f32(
        row,
        cur,
        &[
            d8_cm - d4_m,
            c14_d8[12] - c14_d4[12],
            cp237_cm - c237s_m,
            c14_cp237[12] - c14_c237s[12],
            m16_m - m32_cm,
            c14_m16[12] - c14_m32[12],
            d8_cm - cp64_cm,
            c14_d8[12] - c14_c64p[12],
        ],
    );
}

#[inline(never)]
fn fill_macro_sub32_block(
    p32_opt: Option<&[f64; 32]>,
    bg32: &[f64; 32],
    bg_valid: bool,
    corpus: &PreparedCorpus,
    row: &mut [f32],
    cur: &mut usize,
) {
    let Some(p32) = p32_opt else {
        write_nan_n(row, cur, MACRO_SUB_PERSP_LEN);
        return;
    };
    if !bg_valid {
        write_nan_n(row, cur, MACRO_SUB_PERSP_LEN);
        return;
    }
    let ex = sub_arr(p32, bg32);
    let Some(z32) = zscore_pop_arr(&ex) else {
        write_nan_n(row, cur, MACRO_SUB_PERSP_LEN);
        return;
    };

    let ms = &corpus.macro_simd;
    let c_dtw = dtw_cent12::<32>(&z32, &ms.env32_c8, &ms.env32_c4, 4);
    let (u32, u32_ok) = unit_center_vec(&z32);
    let (ru32, ru32_ok) = unit_rank_vec(&z32);
    let c_cp = dot_corr01_batch::<32, N_CENTROIDS>(
        &u32,
        u32_ok,
        &ms.env32_u_c12_t,
        &ms.env32_u_c12_ok,
    );
    let c_cs = dot_corr01_batch::<32, N_CENTROIDS>(
        &ru32,
        ru32_ok,
        &ms.env32_ru_c12_t,
        &ms.env32_ru_c12_ok,
    );
    let pre32 = PrefixSq::<32>::new(&z32);
    let c_m16 = motif_max_corr01_batch::<32, 16, N_CENTROIDS>(
        &z32,
        &pre32,
        &ms.motif16_c12_t,
        &ms.motif16_c12_ok,
    );

    let mut c_comp = [0.0f64; N_CENTROIDS];
    for i in 0..N_CENTROIDS {
        c_comp[i] = 0.25 * (c_dtw[i] + c_cp[i] + c_cs[i] + c_m16[i]);
    }

    let c14_comp = cent14_from_centroids(&c_comp, corpus);
    let (dtw_m, _) = cent_mean_max(&c_dtw);
    let dtw_b = cent14_from_centroids(&c_dtw, corpus)[12];
    let (cp_m, _) = cent_mean_max(&c_cp);
    let (cs_m, _) = cent_mean_max(&c_cs);
    let (m16_m, _) = cent_mean_max(&c_m16);
    let m16_b = cent14_from_centroids(&c_m16, corpus)[12];

    write_slice_f32(row, cur, &c14_comp);
    write_slice_f32(row, cur, &[dtw_m, dtw_b, cp_m, cs_m, m16_m, m16_b]);
}

pub fn run_stage3_all_stocks(
    stocks: &[Stage1Interim],
    bank: &BgCurveBank,
    corpus: &PreparedCorpus,
    schema: &FactorSchema,
) -> Vec<f32> {
    let n_stocks = stocks.len();
    let n_factors = schema.n_total;
    let total_len = n_stocks * n_factors;
    // Parallel first-touch page-faulting via MaybeUninit (eliminates single-threaded 630MB fill!)
    let mut vals_flat: Vec<f32> = Vec::with_capacity(total_len);
    let uninit_all: &mut [MaybeUninit<f32>] = &mut vals_flat.spare_capacity_mut()[0..total_len];

    uninit_all
        .par_chunks_mut(n_factors)
        .enumerate()
        .for_each(|(si, row_uninit)| {
            let st = &stocks[si];
            let n_s1 = schema.n_stage1;
            // Initialize every slot in parallel (0..n_s1 copied, n_s1..n_factors NaN), then safe &mut [f32]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    st.stage1_vals.as_ptr(),
                    row_uninit.as_mut_ptr() as *mut f32,
                    n_s1,
                );
            }
            for slot in &mut row_uninit[n_s1..n_factors] {
                slot.write(f32::NAN);
            }
            let row: &mut [f32] =
                unsafe { std::slice::from_raw_parts_mut(row_uninit.as_mut_ptr() as *mut f32, n_factors) };

            let mut cur = n_s1;
            let ind = bank.ind_ids[si] as usize;
            let lq = bank.liq_buckets[si] as usize;

            // 1. 8 Macro streams x (4 full-day bg modes + 12 exmkt sub + 9 exind sub)
            for m in 0..N_MACRO_STREAMS {
                let full_opt = match (
                    &st.macro_raw.p32[m],
                    &st.macro_raw.p64[m],
                    &st.macro_raw.p237[m],
                ) {
                    (Some(a), Some(b), Some(c)) => Some((a, b, c)),
                    _ => None,
                };
                let mkt_ok = bank.mkt_cnt[m] >= 2;

                for bg in 0..4 {
                    debug_assert_eq!(cur, schema.macro_full_off[m][bg]);
                    if let Some((p32, p64, p237)) = full_opt {
                        match bg {
                            0 => fill_macro_full_bg_block(
                                p32, p64, p237, None, None, None, corpus, row, &mut cur,
                            ),
                            1 => {
                                if mkt_ok {
                                    fill_macro_full_bg_block(
                                        p32,
                                        p64,
                                        p237,
                                        Some(&bank.mkt32[m]),
                                        Some(&bank.mkt64[m]),
                                        Some(&bank.mkt237[m]),
                                        corpus,
                                        row,
                                        &mut cur,
                                    );
                                } else {
                                    write_nan_n(row, &mut cur, MACRO_FULL_BG_LEN);
                                }
                            }
                            2 => {
                                if ind > 0 && bank.ind_cnt[m][ind] >= 3 {
                                    let iidx = m * 32 + ind;
                                    fill_macro_full_bg_block(
                                        p32,
                                        p64,
                                        p237,
                                        Some(&bank.ind32[iidx]),
                                        Some(&bank.ind64[iidx]),
                                        Some(&bank.ind237[iidx]),
                                        corpus,
                                        row,
                                        &mut cur,
                                    );
                                } else {
                                    // Exact fallback to exmkt already computed at bg == 1
                                    let off_mkt = schema.macro_full_off[m][1];
                                    row.copy_within(off_mkt..off_mkt + MACRO_FULL_BG_LEN, cur);
                                    cur += MACRO_FULL_BG_LEN;
                                }
                            }
                            3 => {
                                if bank.liq_cnt[m][lq] >= 3 {
                                    let lidx = m * 5 + lq;
                                    fill_macro_full_bg_block(
                                        p32,
                                        p64,
                                        p237,
                                        Some(&bank.liq32[lidx]),
                                        Some(&bank.liq64[lidx]),
                                        Some(&bank.liq237[lidx]),
                                        corpus,
                                        row,
                                        &mut cur,
                                    );
                                } else {
                                    let off_mkt = schema.macro_full_off[m][1];
                                    row.copy_within(off_mkt..off_mkt + MACRO_FULL_BG_LEN, cur);
                                    cur += MACRO_FULL_BG_LEN;
                                }
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        write_nan_n(row, &mut cur, MACRO_FULL_BG_LEN);
                    }
                }

                // Sub-segment macro: exmkt (8 sub-segs + 4 drifts)
                for s in 0..N_SUB_MACRO_SEGS {
                    debug_assert_eq!(cur, schema.macro_sub_exmkt_off[m][s]);
                    let sm_idx = m * N_SUB_MACRO_SEGS + s;
                    fill_macro_sub32_block(
                        st.macro_raw.sub32[m][s].as_ref(),
                        &bank.sub_mkt32[sm_idx],
                        bank.sub_mkt_cnt[m][s] >= 2,
                        corpus,
                        row,
                        &mut cur,
                    );
                }
                for d in 0..4 {
                    debug_assert_eq!(cur, schema.macro_sub_exmkt_off[m][8 + d]);
                    let (sa, sb) = SUB_MACRO_DRIFT_PAIRS[d];
                    let oa = schema.macro_sub_exmkt_off[m][sa];
                    let ob = schema.macro_sub_exmkt_off[m][sb];
                    for j in 0..MACRO_SUB_PERSP_LEN {
                        row[cur + j] = diff_f32(row[oa + j], row[ob + j]);
                    }
                    cur += MACRO_SUB_PERSP_LEN;
                }

                // Sub-segment macro: exind (6 sub-segs + 3 drifts)
                for s in 0..6 {
                    debug_assert_eq!(cur, schema.macro_sub_exind_off[m][s]);
                    let si_idx = (m * N_SUB_MACRO_SEGS + s) * 32 + ind;
                    if ind > 0 && bank.sub_ind_cnt[si_idx] >= 3 {
                        fill_macro_sub32_block(
                            st.macro_raw.sub32[m][s].as_ref(),
                            &bank.sub_ind32[si_idx],
                            true,
                            corpus,
                            row,
                            &mut cur,
                        );
                    } else {
                        let off_sm = schema.macro_sub_exmkt_off[m][s];
                        row.copy_within(off_sm..off_sm + MACRO_SUB_PERSP_LEN, cur);
                        cur += MACRO_SUB_PERSP_LEN;
                    }
                }
                for d in 0..3 {
                    debug_assert_eq!(cur, schema.macro_sub_exind_off[m][6 + d]);
                    let (sa, sb) = SUB_MACRO_DRIFT_PAIRS[d];
                    let oa = schema.macro_sub_exind_off[m][sa];
                    let ob = schema.macro_sub_exind_off[m][sb];
                    for j in 0..MACRO_SUB_PERSP_LEN {
                        row[cur + j] = diff_f32(row[oa + j], row[ob + j]);
                    }
                    cur += MACRO_SUB_PERSP_LEN;
                }
            }

            // 2. Macro Asymmetries: asym_ofi, asym_br, asym_bg
            for &(ma, mb) in &[(1usize, 3usize), (1, 4), (2, 4)] {
                for bg in 0..4 {
                    let oa = schema.macro_full_off[ma][bg];
                    let ob = schema.macro_full_off[mb][bg];
                    for &rel in &ASYM_OFI_IDX46 {
                        row[cur] = diff_f32(row[oa + rel], row[ob + rel]);
                        cur += 1;
                    }
                }
            }
            let sub9_idx: [usize; 9] = [0, 1, 2, 3, 4, 5, 8, 9, 10];
            for &(ma, mb) in &[(1usize, 3usize), (1, 4)] {
                for &p in &sub9_idx {
                    let oa = schema.macro_sub_exmkt_off[ma][p];
                    let ob = schema.macro_sub_exmkt_off[mb][p];
                    for &rel in &ASYM_SUB_MAC_IDX10 {
                        row[cur] = diff_f32(row[oa + rel], row[ob + rel]);
                        cur += 1;
                    }
                }
            }

            for &(ma, mb) in &[(5usize, 6usize), (3, 5), (7, 3), (0, 6)] {
                for bg in 0..4 {
                    let oa = schema.macro_full_off[ma][bg] + OFF_MAC_MCOMP_P30;
                    let ob = schema.macro_full_off[mb][bg] + OFF_MAC_MCOMP_P30;
                    for rel in 0..30 {
                        row[cur] = diff_f32(row[oa + rel], row[ob + rel]);
                        cur += 1;
                    }
                }
            }

            for m in 0..N_MACRO_STREAMS {
                for &(bga, bgb) in &[(2usize, 1usize), (3, 1), (2, 3), (1, 0)] {
                    let oa = schema.macro_full_off[m][bga];
                    let ob = schema.macro_full_off[m][bgb];
                    for &rel in &ASYM_BG_IDX24 {
                        row[cur] = diff_f32(row[oa + rel], row[ob + rel]);
                        cur += 1;
                    }
                }
            }

            assert_eq!(cur, schema.n_stage1 + schema.n_stage3);
        });

    unsafe {
        vals_flat.set_len(total_len);
    }
    vals_flat
}

// ============================================================================
// Stage 4: Cross-Dimension Z-Syntheses (asym_xdim) + Parallel 3-Scale CS Z-Scores
// ============================================================================

fn cs_zscore_mkt_col_cached(
    vals_flat: &[f32],
    n_stocks: usize,
    n_factors: usize,
    col: usize,
    col_buf: &mut Vec<f32>,
) -> Vec<f32> {
    col_buf.clear();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n_stocks {
        let v = vals_flat[i * n_factors + col];
        col_buf.push(v);
        if v.is_finite() {
            sum += v as f64;
            cnt += 1;
        }
    }
    let mut out = vec![f32::NAN; n_stocks];
    if cnt < 2 {
        return out;
    }
    let mean = sum / (cnt as f64);
    let mut var = 0.0f64;
    for i in 0..n_stocks {
        let v = col_buf[i];
        if v.is_finite() {
            let d = (v as f64) - mean;
            var += d * d;
        }
    }
    let sd = (var / (cnt as f64)).sqrt();
    if sd <= 1e-12 || !sd.is_finite() {
        return out;
    }
    let inv = 1.0 / sd;
    for i in 0..n_stocks {
        let v = col_buf[i];
        if v.is_finite() {
            out[i] = clean_f32(((v as f64) - mean) * inv);
        }
    }
    out
}

fn cs_zscore_3scale_col_cached(
    vals_flat: &[f32],
    n_stocks: usize,
    n_factors: usize,
    col: usize,
    ind_ids: &[u8],
    liq_buckets: &[u8],
    col_buf: &mut Vec<f32>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    // Single strided gather into L1-resident col_buf; passes 2 & 3 stay 100% in L1!
    col_buf.clear();
    let mut m_sum = 0.0f64;
    let mut m_cnt = 0usize;
    let mut ind_sum = [0.0f64; 32];
    let mut ind_cnt = [0usize; 32];
    let mut liq_sum = [0.0f64; 5];
    let mut liq_cnt = [0usize; 5];

    for i in 0..n_stocks {
        let v = vals_flat[i * n_factors + col];
        col_buf.push(v);
        if v.is_finite() {
            let vf = v as f64;
            m_sum += vf;
            m_cnt += 1;
            let id = ind_ids[i] as usize;
            if id > 0 && id < 32 {
                ind_sum[id] += vf;
                ind_cnt[id] += 1;
            }
            let lq = liq_buckets[i] as usize;
            liq_sum[lq] += vf;
            liq_cnt[lq] += 1;
        }
    }

    let mut out_mkt = vec![f32::NAN; n_stocks];
    let mut out_ind = vec![f32::NAN; n_stocks];
    let mut out_liq = vec![f32::NAN; n_stocks];
    if m_cnt < 2 {
        return (out_mkt, out_ind, out_liq);
    }

    let m_mean = m_sum / (m_cnt as f64);
    let mut ind_mean = [0.0f64; 32];
    for g in 1..32 {
        if ind_cnt[g] > 0 {
            ind_mean[g] = ind_sum[g] / (ind_cnt[g] as f64);
        }
    }
    let mut liq_mean = [0.0f64; 5];
    for g in 0..5 {
        if liq_cnt[g] > 0 {
            liq_mean[g] = liq_sum[g] / (liq_cnt[g] as f64);
        }
    }

    let mut m_var = 0.0f64;
    let mut ind_var = [0.0f64; 32];
    let mut liq_var = [0.0f64; 5];

    for i in 0..n_stocks {
        let v = col_buf[i];
        if v.is_finite() {
            let vf = v as f64;
            let dm = vf - m_mean;
            m_var += dm * dm;
            let id = ind_ids[i] as usize;
            if id > 0 && id < 32 {
                let di = vf - ind_mean[id];
                ind_var[id] += di * di;
            }
            let lq = liq_buckets[i] as usize;
            let dl = vf - liq_mean[lq];
            liq_var[lq] += dl * dl;
        }
    }

    let m_sd = (m_var / (m_cnt as f64)).sqrt();
    let m_ok = m_sd > 1e-12 && m_sd.is_finite();
    let m_inv = if m_ok { 1.0 / m_sd } else { 0.0 };

    let mut ind_inv = [0.0f64; 32];
    let mut ind_ok = [false; 32];
    for g in 1..32 {
        if ind_cnt[g] >= 3 {
            let sd = (ind_var[g] / (ind_cnt[g] as f64)).sqrt();
            if sd > 1e-12 && sd.is_finite() {
                ind_ok[g] = true;
                ind_inv[g] = 1.0 / sd;
            }
        }
    }

    let mut liq_inv = [0.0f64; 5];
    let mut liq_ok = [false; 5];
    for g in 0..5 {
        if liq_cnt[g] >= 3 {
            let sd = (liq_var[g] / (liq_cnt[g] as f64)).sqrt();
            if sd > 1e-12 && sd.is_finite() {
                liq_ok[g] = true;
                liq_inv[g] = 1.0 / sd;
            }
        }
    }

    for i in 0..n_stocks {
        let v = col_buf[i];
        if !v.is_finite() {
            continue;
        }
        let vf = v as f64;
        let zm = if m_ok {
            clean_f32((vf - m_mean) * m_inv)
        } else {
            f32::NAN
        };
        out_mkt[i] = zm;

        let id = ind_ids[i] as usize;
        out_ind[i] = if id > 0 && id < 32 && ind_ok[id] {
            clean_f32((vf - ind_mean[id]) * ind_inv[id])
        } else {
            zm
        };

        let lq = liq_buckets[i] as usize;
        out_liq[i] = if liq_ok[lq] {
            clean_f32((vf - liq_mean[lq]) * liq_inv[lq])
        } else {
            zm
        };
    }

    (out_mkt, out_ind, out_liq)
}

pub fn run_stage4_cross_section(
    vals_flat: &mut [f32],
    n_stocks: usize,
    bank: &BgCurveBank,
    schema: &FactorSchema,
) {
    let n_factors = schema.n_total;
    // Touch features_core to verify mounted shared Rust core linkage
    let _ = crate::features_core::col_mean(&[]);

    // 4a. asym_xdim (130 cols): parallel z-score of 6 pillars x 13 metrics, then synthesize 10 ops
    let mut xdim_cols = Vec::with_capacity(13 * 6);
    for &ci in &XDIM13_IN_PACK30 {
        for p in 0..6 {
            xdim_cols.push(schema.xdim_src_base[p] + ci);
        }
    }
    let z_pillars_flat: Vec<Vec<f32>> = xdim_cols
        .par_iter()
        .map_init(
            || Vec::with_capacity(n_stocks),
            |buf, &col| cs_zscore_mkt_col_cached(vals_flat, n_stocks, n_factors, col, buf),
        )
        .collect();

    let off_xd = schema.off_asym_xdim;
    vals_flat
        .par_chunks_mut(n_factors)
        .enumerate()
        .for_each(|(si, row)| {
            for m in 0..13 {
                let zp = &z_pillars_flat[m * 6..(m + 1) * 6];
                let z = [
                    zp[0][si] as f64, // midall
                    zp[1][si] as f64, // spw
                    zp[2][si] as f64, // spenv
                    zp[3][si] as f64, // brtot
                    zp[4][si] as f64, // ofi1
                    zp[5][si] as f64, // bslope
                ];
                let avg_idx = |idxs: &[usize], min_ok: usize| -> f64 {
                    let mut s = 0.0;
                    let mut c = 0usize;
                    for &k in idxs {
                        if z[k].is_finite() {
                            s += z[k];
                            c += 1;
                        }
                    }
                    if c >= min_ok {
                        s / (c as f64)
                    } else {
                        f64::NAN
                    }
                };
                let all6 = avg_idx(&[0, 1, 2, 3, 4, 5], 4);
                let mic2 = avg_idx(&[0, 1], 1);
                let mac4 = avg_idx(&[2, 3, 4, 5], 3);
                let micmmac = if mic2.is_finite() && mac4.is_finite() {
                    mic2 - mac4
                } else {
                    f64::NAN
                };
                let d_pair = |a: usize, b: usize| -> f64 {
                    if z[a].is_finite() && z[b].is_finite() {
                        z[a] - z[b]
                    } else {
                        f64::NAN
                    }
                };
                let xstd = {
                    let mut s = 0.0;
                    let mut c = 0usize;
                    for k in 0..6 {
                        if z[k].is_finite() {
                            s += z[k];
                            c += 1;
                        }
                    }
                    if c >= 4 {
                        let mu = s / (c as f64);
                        let mut v = 0.0;
                        for k in 0..6 {
                            if z[k].is_finite() {
                                let d = z[k] - mu;
                                v += d * d;
                            }
                        }
                        (v / (c as f64)).sqrt()
                    } else {
                        f64::NAN
                    }
                };

                let ops = [
                    all6,
                    mic2,
                    mac4,
                    micmmac,
                    d_pair(0, 2), // mid - spenv
                    d_pair(2, 3), // spenv - brtot
                    d_pair(4, 2), // ofi1 - spenv
                    d_pair(5, 2), // bslope - spenv
                    d_pair(1, 2), // spw - spenv
                    xstd,
                ];
                for op_i in 0..10 {
                    row[off_xd + op_i * 13 + m] = clean_f32(ops[op_i]);
                }
            }
        });

    // 4b. Parallel 3-scale CS standardization across 600 core columns -> 1,800 columns
    let csz_cols = &schema.csz_src_cols;
    let csz_results: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = csz_cols
        .par_iter()
        .map_init(
            || Vec::with_capacity(n_stocks),
            |buf, &src_col| {
                cs_zscore_3scale_col_cached(
                    vals_flat,
                    n_stocks,
                    n_factors,
                    src_col,
                    &bank.ind_ids,
                    &bank.liq_buckets,
                    buf,
                )
            },
        )
        .collect();

    let off_m = schema.off_csz_mkt;
    let off_i = schema.off_csz_ind;
    let off_l = schema.off_csz_liq;
    let n_csz = csz_cols.len();

    vals_flat
        .par_chunks_mut(n_factors)
        .enumerate()
        .for_each(|(si, row)| {
            for k in 0..n_csz {
                let (ref vm, ref vi, ref vl) = csz_results[k];
                row[off_m + k] = vm[si];
                row[off_i + k] = vi[si];
                row[off_l + k] = vl[si];
            }
        });
}

// ============================================================================
// CLI-Free Library Entry Boundary (Ready for Direct `src/` Migration)
// ============================================================================

/// Returns the deterministic 30,842-column factor name registry for `branch4_orderbook_breath`.
#[allow(dead_code)]
pub fn branch4_factor_names() -> Vec<String> {
    build_schema().names
}

/// Pure, CLI-free full-day cross-sectional engine for `branch4_orderbook_breath`.
/// Input `codes` MUST be lexicographically sorted whitelisted stock codes; `ind_map` may be empty
/// or partial (unmapped codes fall back cleanly to market background / market z-score without panic).
/// Returns `(valid_codes, row_major_vals_flat, stage_timings)`.
pub fn compute_branch4_day(
    date: i64,
    codes: &[String],
    corpus: &PreparedCorpus,
    ind_map: &HashMap<String, u8>,
    schema: &FactorSchema,
) -> Result<(Vec<String>, Vec<f32>, DayTimings), String> {
    let active_threads = rayon::current_num_threads().max(1);

    // Stage 1: parallel per-stock AVX2 streaming market_data + nat + 7 micro streams + asymmetries
    let t_s1 = Instant::now();
    let prof = Stage1Profile::default();
    let interims: Vec<Option<Stage1Interim>> = codes
        .par_iter()
        .with_max_len(1)
        .map_init(ObScratch::new, |sc, code| {
            run_stage1_stock(code, date, corpus, schema, &prof, sc)
        })
        .collect();
    let stocks: Vec<Stage1Interim> = interims.into_iter().flatten().collect();
    if stocks.is_empty() {
        return Err(format!("日期 {date} 无任何有效盘口股票"));
    }
    let s1_sec = t_s1.elapsed().as_secs_f64();
    let inv_t = 1.0 / (1e9 * (active_threads as f64));
    let s1_read_eff = (prof.disk_read_ns.load(AtomicOrdering::Relaxed) as f64) * inv_t;
    let s1_parse_eff = (prof.parse_ns.load(AtomicOrdering::Relaxed) as f64) * inv_t;
    let s1_mic_eff = (prof.micro_synth_ns.load(AtomicOrdering::Relaxed) as f64) * inv_t;

    // Stage 2: deterministic cross-sectional background curves (mkt / ind / liq5)
    let t_s2 = Instant::now();
    let bank = build_bg_curve_bank(&stocks, ind_map);
    let s2_sec = t_s2.elapsed().as_secs_f64();

    // Stage 3: parallel per-stock SIMD macro matching + macro asymmetries
    let t_s3 = Instant::now();
    let mut vals_flat = run_stage3_all_stocks(&stocks, &bank, corpus, schema);
    let out_codes: Vec<String> = stocks.into_iter().map(|s| s.code).collect();
    let s3_sec = t_s3.elapsed().as_secs_f64();

    // Stage 4: asym_xdim + 3-scale parallel CS standardization (z_mkt / z_ind / z_liq5)
    let t_s4 = Instant::now();
    run_stage4_cross_section(&mut vals_flat, out_codes.len(), &bank, schema);
    let s4_sec = t_s4.elapsed().as_secs_f64();

    Ok((
        out_codes,
        vals_flat,
        DayTimings {
            s1_sec,
            s1_read_eff,
            s1_parse_eff,
            s1_mic_eff,
            s2_sec,
            s3_sec,
            s4_sec,
        },
    ))
}
