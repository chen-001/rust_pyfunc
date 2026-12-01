use super::corpus::CentroidTemplates;
use super::extract::{
    extract_stock_streaming, ExtractScratch, StockRawData, N_BEAT, N_CORE_PROFILES, N_DNA, N_MIN,
    N_PROFILES, PROFILE_NAMES,
};
use crate::features_core::{batch_corr_upper_row_major_f32, f32_sort_key};
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;

pub const N_SPACES: usize = 16;
pub const N_SCALES: usize = 15;

pub const SPACE_NAMES: [&str; N_SPACES] = [
    "amtfull",  // 0: ex_amt_237[0..237]
    "amtam",    // 1: ex_amt_237[0..120]
    "amtpm",    // 2: ex_amt_237[120..237]
    "amto30",   // 3: ex_amt_237[0..30]
    "amtc42",   // 4: ex_amt_237[195..237]
    "retfull",  // 5: ex_ret_237[0..237]
    "retam",    // 6: ex_ret_237[0..120]
    "retpm",    // 7: ex_ret_237[120..237]
    "reto30",   // 8: ex_ret_237[0..30]
    "retc42",   // 9: ex_ret_237[195..237]
    "netbuy64", // 10: ex_netbuy_64
    "ofi64",    // 11: ex_ofi_64
    "spread64", // 12: ex_spread_64
    "volamp64", // 13: ex_volamp_64
    "cnt64",    // 14: ex_cnt_64
    "musicdna", // 15: 84-dim cross-sectionally standardized music DNA
];

pub const SCALE_NAMES: [&str; N_SCALES] = [
    "k5",      // 0
    "k15",     // 1
    "k50",     // 2
    "k150",    // 3
    "k500",    // 4
    "k1500",   // 5
    "all",     // 6
    "bot15",   // 7
    "bot50",   // 8
    "bot150",  // 9
    "sindall", // 10
    "sind10",  // 11
    "dind15",  // 12
    "dind50",  // 13
    "dind150", // 14
];

const SUBSET_SCALE_IDX: [usize; 13] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14];
const INDF_SCALE_IDX: [usize; 9] = [0, 1, 2, 3, 4, 5, 7, 8, 9];
const CGAP_SCALE_IDX: [usize; 10] = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14];

const KDIFF_STRUCT_PAIRS: [(&str, usize, usize, bool); 10] = [
    ("k5mk50", 0, 2, false),
    ("k15mk150", 1, 3, false),
    ("k15mk500", 1, 4, false),
    ("k50mall", 2, 6, false),
    ("k150mk1500", 3, 5, false),
    ("t50pb50", 2, 8, true),
    ("t15pb15", 1, 7, true),
    ("sindmd50", 10, 13, false),
    ("s10md15", 11, 12, false),
    ("d15md150", 12, 14, false),
];

const KDIFF_PROF_SUB_PAIRS: [(&str, usize, usize); 6] = [
    ("k5mk50", 0, 2),
    ("k15mk150", 1, 3),
    ("k15mk500", 1, 4),
    ("k150mk1500", 3, 5),
    ("s10md15", 9, 10),
    ("d15md150", 10, 12),
];

const DRIFT_PAIRS: [(&str, usize, usize); 6] = [
    ("amtpmam", 2, 1),
    ("amtco", 4, 3),
    ("retpmam", 7, 6),
    ("retco", 9, 8),
    ("dnaret", 15, 5),
    ("ofinb", 11, 10),
];
const DRIFT_SUB_SCALES: [usize; 7] = [0, 1, 2, 3, 7, 9, 11];

const REWIRE_PAIRS: [(&str, usize, usize); 9] = [
    ("amtpmam", 1, 2),
    ("amtco", 3, 4),
    ("retpmam", 6, 7),
    ("retco", 8, 9),
    ("amtret", 0, 5),
    ("dnaret", 15, 5),
    ("dnaamt", 15, 0),
    ("ofinb", 11, 10),
    ("ofispd", 11, 12),
];

const LAG_SCALE_NAMES: [&str; 7] = ["k5", "k15", "k50", "k150", "k500", "sind10", "dind50"];
const COND_SPACES: [usize; 4] = [0, 5, 10, 15];

pub const PER_SPACE_STRUCT: usize = 60 + 8 + 9 + 10; // 87
pub const PER_SPACE_PROF_SUB: usize = 13 * N_PROFILES * 4; // 1248
pub const PER_SPACE_PROF_ALL: usize = N_PROFILES * 4; // 96
pub const PER_SPACE_PROF_SIND: usize = N_PROFILES * 3; // 72
pub const PER_SPACE_KDIFF: usize = 10 * 4 + N_CORE_PROFILES * (6 * 2 + 4); // 232
pub const PER_SPACE_TOTAL: usize = PER_SPACE_STRUCT
    + PER_SPACE_PROF_SUB
    + PER_SPACE_PROF_ALL
    + PER_SPACE_PROF_SIND
    + PER_SPACE_KDIFF; // 1735

pub const OFF_SPACES: usize = 0;
pub const OFF_INDBASE: usize = N_SPACES * PER_SPACE_TOTAL; // 27760
pub const LEN_INDBASE: usize = N_PROFILES * 4; // 96
pub const OFF_DRIFT: usize = OFF_INDBASE + LEN_INDBASE; // 27856
pub const LEN_DRIFT: usize = 6 * 7 * (2 + N_CORE_PROFILES * 2); // 1092
pub const OFF_REWIRE: usize = OFF_DRIFT + LEN_DRIFT; // 28948
pub const LEN_REWIRE: usize = 9 * (5 * 3 + 1); // 144
pub const OFF_LAG: usize = OFF_REWIRE + LEN_REWIRE; // 29092
pub const PER_LAG_LEN: usize = 7 * (27 + 27 + 16) + 2 * (8 + N_CORE_PROFILES) + 4 * 3; // 542
pub const LEN_LAG: usize = 2 * PER_LAG_LEN; // 1084
pub const OFF_COND: usize = OFF_LAG + LEN_LAG; // 30176
pub const LEN_COND: usize = 4 * 7 * 6; // 168
pub const TOTAL_FACTORS: usize = OFF_COND + LEN_COND; // 30344

#[inline(always)]
fn sanitize(v: f64) -> f32 {
    let f = v as f32;
    if f.is_finite() { f } else { f32::NAN }
}

/// Bit-for-bit order-isomorphic packing of (descending finite f32, ascending u16) into a single u64.
#[inline(always)]
fn pack_desc_key(s: f32, j: u16) -> u64 {
    (((!f32_sort_key(s)) as u64) << 16) | (j as u64)
}

#[inline(always)]
fn unpack_sim_idx(key: u64) -> (f32, u16) {
    let k = !(key >> 16) as u32;
    let bits = if (k >> 31) != 0 {
        k & 0x7FFF_FFFF
    } else {
        !k
    };
    (f32::from_bits(bits), (key & 0xFFFF) as u16)
}

#[inline(always)]
fn unpack_sim(key: u64) -> f32 {
    let k = !(key >> 16) as u32;
    let bits = if (k >> 31) != 0 {
        k & 0x7FFF_FFFF
    } else {
        !k
    };
    f32::from_bits(bits)
}

#[inline(always)]
fn unpack_idx(key: u64) -> u16 {
    (key & 0xFFFF) as u16
}

pub fn build_factor_names() -> Vec<String> {
    let mut names = Vec::with_capacity(TOTAL_FACTORS);

    for &sp in &SPACE_NAMES {
        for &sc in &SCALE_NAMES {
            names.push(format!("struct_{sp}_{sc}_simm"));
            names.push(format!("struct_{sp}_{sc}_sims"));
            names.push(format!("struct_{sp}_{sc}_simk"));
            names.push(format!("struct_{sp}_{sc}_simiqr"));
        }
        for &sc in &["all", "sindall"] {
            names.push(format!("struct_{sp}_{sc}_posf"));
            names.push(format!("struct_{sp}_{sc}_smax"));
            names.push(format!("struct_{sp}_{sc}_smin"));
            names.push(format!("struct_{sp}_{sc}_sskew"));
        }
        for &si in &INDF_SCALE_IDX {
            names.push(format!("struct_{sp}_{}_indf", SCALE_NAMES[si]));
        }
        for &si in &CGAP_SCALE_IDX {
            names.push(format!("struct_{sp}_{}_cgap", SCALE_NAMES[si]));
        }

        for &si in &SUBSET_SCALE_IDX {
            let sc = SCALE_NAMES[si];
            for &pr in &PROFILE_NAMES {
                names.push(format!("ens_{sp}_{sc}_{pr}_pm"));
                names.push(format!("ens_{sp}_{sc}_{pr}_smp"));
                names.push(format!("ens_{sp}_{sc}_{pr}_pz"));
                names.push(format!("ens_{sp}_{sc}_{pr}_pstd"));
            }
        }
        for &pr in &PROFILE_NAMES {
            names.push(format!("ens_{sp}_all_{pr}_posw"));
            names.push(format!("ens_{sp}_all_{pr}_sposw"));
            names.push(format!("ens_{sp}_all_{pr}_covz"));
            names.push(format!("ens_{sp}_all_{pr}_pmn"));
        }
        for &pr in &PROFILE_NAMES {
            names.push(format!("ens_{sp}_sindall_{pr}_indw"));
            names.push(format!("ens_{sp}_sindall_{pr}_sindw"));
            names.push(format!("ens_{sp}_sindall_{pr}_icovz"));
        }

        for &(pname, _, _, _) in &KDIFF_STRUCT_PAIRS {
            names.push(format!("kdiff_{sp}_{pname}_simm"));
            names.push(format!("kdiff_{sp}_{pname}_sims"));
            names.push(format!("kdiff_{sp}_{pname}_simk"));
            names.push(format!("kdiff_{sp}_{pname}_simiqr"));
        }
        for p in 0..N_CORE_PROFILES {
            let pr = PROFILE_NAMES[p];
            for &(pname, _, _) in &KDIFF_PROF_SUB_PAIRS {
                names.push(format!("kdiff_{sp}_{pname}_{pr}_dpm"));
                names.push(format!("kdiff_{sp}_{pname}_{pr}_dpz"));
            }
            for &cname in &["k50mall", "sindmd50", "t50mb50", "t15mb15"] {
                names.push(format!("kdiff_{sp}_{cname}_{pr}_dpm"));
            }
        }
    }
    assert_eq!(names.len(), OFF_INDBASE);

    for &pr in &PROFILE_NAMES {
        names.push(format!("indbase_all_{pr}_pm"));
        names.push(format!("indbase_all_{pr}_smp"));
        names.push(format!("indbase_all_{pr}_pz"));
        names.push(format!("indbase_all_{pr}_pstd"));
    }
    assert_eq!(names.len(), OFF_DRIFT);

    for &(dname, _, _) in &DRIFT_PAIRS {
        for &sub_i in &DRIFT_SUB_SCALES {
            let sc = SCALE_NAMES[SUBSET_SCALE_IDX[sub_i]];
            names.push(format!("drift_{dname}_{sc}_simm"));
            names.push(format!("drift_{dname}_{sc}_sims"));
            for p in 0..N_CORE_PROFILES {
                let pr = PROFILE_NAMES[p];
                names.push(format!("drift_{dname}_{sc}_{pr}_dpm"));
                names.push(format!("drift_{dname}_{sc}_{pr}_dpz"));
            }
        }
    }
    assert_eq!(names.len(), OFF_REWIRE);

    for &(rname, _, _) in &REWIRE_PAIRS {
        for &sc in &["k15", "k50", "k150", "k500", "dind50"] {
            names.push(format!("rewire_{rname}_{sc}_jacc"));
            names.push(format!("rewire_{rname}_{sc}_csimab"));
            names.push(format!("rewire_{rname}_{sc}_csimba"));
        }
        names.push(format!("rewire_{rname}_all_rcorr"));
    }
    assert_eq!(names.len(), OFF_LAG);

    for &lsp in &["amt64", "ret64"] {
        for &sc in &LAG_SCALE_NAMES {
            names.push(format!("lag_{lsp}_{sc}_leadm"));
            names.push(format!("lag_{lsp}_{sc}_leads"));
            names.push(format!("lag_{lsp}_{sc}_leadk"));
            for p in 0..N_CORE_PROFILES {
                let pr = PROFILE_NAMES[p];
                names.push(format!("lag_{lsp}_{sc}_{pr}_lpm"));
                names.push(format!("lag_{lsp}_{sc}_{pr}_lsmp"));
            }
            names.push(format!("lag_{lsp}_{sc}_follm"));
            names.push(format!("lag_{lsp}_{sc}_folls"));
            names.push(format!("lag_{lsp}_{sc}_follk"));
            for p in 0..N_CORE_PROFILES {
                let pr = PROFILE_NAMES[p];
                names.push(format!("lag_{lsp}_{sc}_{pr}_fpm"));
                names.push(format!("lag_{lsp}_{sc}_{pr}_fsmp"));
            }
            names.push(format!("lag_{lsp}_{sc}_ntop"));
            names.push(format!("lag_{lsp}_{sc}_nbot"));
            names.push(format!("lag_{lsp}_{sc}_nasym"));
            names.push(format!("lag_{lsp}_{sc}_lmfm"));
            for p in 0..N_CORE_PROFILES {
                let pr = PROFILE_NAMES[p];
                names.push(format!("lag_{lsp}_{sc}_{pr}_lmfpm"));
            }
        }
        for &sc in &["all", "sindall"] {
            for &m in &[
                "netm", "nets", "netpf", "leadm", "follm", "leadpf", "follpf", "lmfpf",
            ] {
                names.push(format!("lag_{lsp}_{sc}_{m}"));
            }
            for p in 0..N_CORE_PROFILES {
                names.push(format!("lag_{lsp}_{sc}_{}_ncovz", PROFILE_NAMES[p]));
            }
        }
        for &dname in &["k5mk50", "k15mk150", "k50mall", "s10md50"] {
            names.push(format!("lag_{lsp}_{dname}_dlm"));
            names.push(format!("lag_{lsp}_{dname}_dfm"));
            names.push(format!("lag_{lsp}_{dname}_dnasym"));
        }
    }
    assert_eq!(names.len(), OFF_COND);

    for &sp_idx in &COND_SPACES {
        let sp = SPACE_NAMES[sp_idx];
        for &sc in &LAG_SCALE_NAMES {
            for &m in &["amtl", "amtf", "amtnet", "retl", "retf", "retnet"] {
                names.push(format!("cond_{sp}_{sc}_{m}"));
            }
        }
    }
    assert_eq!(names.len(), TOTAL_FACTORS);

    names
}

/// Core computation entry point (uses active Rayon pool directly, zero String name alloc overhead).
pub fn compute_branch5_day(
    date: i64,
    codes: &[String],
    corpus: &CentroidTemplates,
    ind_map: &HashMap<String, u8>,
) -> Vec<f32> {
    let ind_ids: Vec<u8> = codes
        .iter()
        .map(|c| ind_map.get(c).copied().unwrap_or(0))
        .collect();

    let date_str = date.to_string();
    let date_bytes = date_str.as_bytes();
    let stocks: Vec<StockRawData> = codes
        .par_iter()
        .map_init(ExtractScratch::new, |sc, code| {
            extract_stock_streaming(code, date, date_bytes, corpus, sc)
        })
        .collect();

    compute_all_factors(&stocks, &ind_ids)
}

#[inline]
fn check_col_nonzero_var(vals: &[f32]) -> bool {
    let n = vals.len();
    if n < 2 {
        return false;
    }
    let mut sum = 0.0f64;
    for &v in vals {
        if !v.is_finite() {
            return false;
        }
        sum += v as f64;
    }
    let mean = sum / (n as f64);
    let mut ss = 0.0f64;
    for &v in vals {
        let d = (v as f64) - mean;
        ss += d * d;
    }
    ss > 1e-12
}

struct ComputedSpaceCorr {
    valid_orig: Vec<usize>,
    orig_to_valid: Vec<usize>,
    upper: Vec<f32>,
}

fn compute_demeaned_space_corr<'a, F>(
    n_stocks: usize,
    n_rows: usize,
    get_vec: F,
) -> ComputedSpaceCorr
where
    F: Fn(usize) -> Option<&'a [f32]>,
{
    let mut mean = [0.0f64; N_MIN];
    let mut cnt = 0usize;
    for i in 0..n_stocks {
        if let Some(v) = get_vec(i) {
            cnt += 1;
            for r in 0..n_rows {
                mean[r] += v[r] as f64;
            }
        }
    }
    if cnt > 0 {
        let inv = 1.0 / (cnt as f64);
        for r in 0..n_rows {
            mean[r] *= inv;
        }
    }

    let mut valid_orig = Vec::with_capacity(cnt);
    let mut orig_to_valid = vec![usize::MAX; n_stocks];
    let mut tmp = [0.0f32; N_MIN];
    for i in 0..n_stocks {
        if let Some(v) = get_vec(i) {
            for r in 0..n_rows {
                tmp[r] = ((v[r] as f64) - mean[r]) as f32;
            }
            if check_col_nonzero_var(&tmp[..n_rows]) {
                let vid = valid_orig.len();
                valid_orig.push(i);
                orig_to_valid[i] = vid;
            }
        }
    }

    let m = valid_orig.len();
    let n_pairs = m.saturating_mul(m.saturating_sub(1)) / 2;
    let mut upper = vec![0.0f32; n_pairs];
    if m >= 2 {
        let mut row_major = vec![0.0f32; n_rows * m];
        for (vid, &orig_i) in valid_orig.iter().enumerate() {
            let v = get_vec(orig_i).unwrap();
            for r in 0..n_rows {
                row_major[r * m + vid] = ((v[r] as f64) - mean[r]) as f32;
            }
        }
        batch_corr_upper_row_major_f32(&row_major, n_rows, m, &mut upper);
    }

    ComputedSpaceCorr {
        valid_orig,
        orig_to_valid,
        upper,
    }
}

fn compute_music_dna_space_corr(stocks: &[StockRawData]) -> ComputedSpaceCorr {
    let n = stocks.len();
    let mut mu = [0.0f64; N_DNA];
    let mut sd = [0.0f64; N_DNA];
    let mut cnt = [0usize; N_DNA];

    for st in stocks {
        for ch in 0..7 {
            if st.dna_ch_valid[ch] {
                for c in 0..12 {
                    let d = ch * 12 + c;
                    let v = st.dna_raw[d] as f64;
                    if v.is_finite() {
                        mu[d] += v;
                        cnt[d] += 1;
                    }
                }
            }
        }
    }
    for d in 0..N_DNA {
        if cnt[d] > 0 {
            mu[d] /= cnt[d] as f64;
        }
    }
    for st in stocks {
        for ch in 0..7 {
            if st.dna_ch_valid[ch] {
                for c in 0..12 {
                    let d = ch * 12 + c;
                    let v = st.dna_raw[d] as f64;
                    if v.is_finite() {
                        let diff = v - mu[d];
                        sd[d] += diff * diff;
                    }
                }
            }
        }
    }
    for d in 0..N_DNA {
        if cnt[d] >= 2 {
            sd[d] = (sd[d] / (cnt[d] as f64)).sqrt();
        }
    }

    let mut valid_orig = Vec::with_capacity(n);
    let mut orig_to_valid = vec![usize::MAX; n];
    let mut cols: Vec<[f32; N_DNA]> = Vec::with_capacity(n);

    for (i, st) in stocks.iter().enumerate() {
        let n_ch_ok = st.dna_ch_valid.iter().filter(|&&b| b).count();
        if n_ch_ok < 4 {
            continue;
        }
        let mut vec_z = [0.0f32; N_DNA];
        for ch in 0..7 {
            if st.dna_ch_valid[ch] {
                for c in 0..12 {
                    let d = ch * 12 + c;
                    let v = st.dna_raw[d] as f64;
                    if v.is_finite() && sd[d] > 1e-12 {
                        vec_z[d] = ((v - mu[d]) / sd[d]) as f32;
                    }
                }
            }
        }
        if check_col_nonzero_var(&vec_z) {
            let vid = valid_orig.len();
            valid_orig.push(i);
            orig_to_valid[i] = vid;
            cols.push(vec_z);
        }
    }

    let m = valid_orig.len();
    let n_pairs = m.saturating_mul(m.saturating_sub(1)) / 2;
    let mut upper = vec![0.0f32; n_pairs];
    if m >= 2 {
        let mut row_major = vec![0.0f32; N_DNA * m];
        for (vid, col) in cols.iter().enumerate() {
            for r in 0..N_DNA {
                row_major[r * m + vid] = col[r];
            }
        }
        batch_corr_upper_row_major_f32(&row_major, N_DNA, m, &mut upper);
    }

    ComputedSpaceCorr {
        valid_orig,
        orig_to_valid,
        upper,
    }
}

fn compute_single_space_corr(sp: usize, stocks: &[StockRawData]) -> ComputedSpaceCorr {
    let n = stocks.len();
    match sp {
        0 => compute_demeaned_space_corr(n, N_MIN, |i| {
            if stocks[i].has_amt { Some(&stocks[i].amt_237[..]) } else { None }
        }),
        1 => compute_demeaned_space_corr(n, 120, |i| {
            if stocks[i].has_amt { Some(&stocks[i].amt_237[0..120]) } else { None }
        }),
        2 => compute_demeaned_space_corr(n, 117, |i| {
            if stocks[i].has_amt { Some(&stocks[i].amt_237[120..237]) } else { None }
        }),
        3 => compute_demeaned_space_corr(n, 30, |i| {
            if stocks[i].has_amt { Some(&stocks[i].amt_237[0..30]) } else { None }
        }),
        4 => compute_demeaned_space_corr(n, 42, |i| {
            if stocks[i].has_amt { Some(&stocks[i].amt_237[195..237]) } else { None }
        }),
        5 => compute_demeaned_space_corr(n, N_MIN, |i| {
            if stocks[i].has_ret { Some(&stocks[i].ret_237[..]) } else { None }
        }),
        6 => compute_demeaned_space_corr(n, 120, |i| {
            if stocks[i].has_ret { Some(&stocks[i].ret_237[0..120]) } else { None }
        }),
        7 => compute_demeaned_space_corr(n, 117, |i| {
            if stocks[i].has_ret { Some(&stocks[i].ret_237[120..237]) } else { None }
        }),
        8 => compute_demeaned_space_corr(n, 30, |i| {
            if stocks[i].has_ret { Some(&stocks[i].ret_237[0..30]) } else { None }
        }),
        9 => compute_demeaned_space_corr(n, 42, |i| {
            if stocks[i].has_ret { Some(&stocks[i].ret_237[195..237]) } else { None }
        }),
        10 => compute_demeaned_space_corr(n, N_BEAT, |i| {
            if stocks[i].has_netbuy { Some(&stocks[i].netbuy_64[..]) } else { None }
        }),
        11 => compute_demeaned_space_corr(n, N_BEAT, |i| {
            if stocks[i].has_ofi { Some(&stocks[i].ofi_64[..]) } else { None }
        }),
        12 => compute_demeaned_space_corr(n, N_BEAT, |i| {
            if stocks[i].has_spread { Some(&stocks[i].spread_64[..]) } else { None }
        }),
        13 => compute_demeaned_space_corr(n, N_BEAT, |i| {
            if stocks[i].has_volamp { Some(&stocks[i].volamp_64[..]) } else { None }
        }),
        14 => compute_demeaned_space_corr(n, N_BEAT, |i| {
            if stocks[i].has_cnt { Some(&stocks[i].cnt_64[..]) } else { None }
        }),
        15 => compute_music_dna_space_corr(stocks),
        _ => unreachable!(),
    }
}

fn expand_upper_to_full_into(corr: &ComputedSpaceCorr, buf: &mut Vec<f32>) {
    let m = corr.valid_orig.len();
    let needed = m * m;
    if buf.len() < needed {
        buf.resize(needed, 0.0f32);
    }
    if m == 0 {
        return;
    }
    if m == 1 {
        buf[0] = 1.0;
        return;
    }
    let full = &mut buf[..needed];
    let upper = &corr.upper;
    const STRIP: usize = 32;

    full.par_chunks_mut(STRIP * m).enumerate().for_each(|(blk, strip)| {
        let r0 = blk * STRIP;
        let nr = strip.len() / m;

        for a in 0..nr {
            let vi = r0 + a;
            let row = &mut strip[a * m..(a + 1) * m];
            row[vi] = 1.0;
            let len = m - vi - 1;
            if len > 0 {
                let base = vi * (2 * m - vi - 1) / 2;
                row[vi + 1..m].copy_from_slice(&upper[base..base + len]);
            }
        }

        for c in 0..r0 {
            let base = c * (2 * m - c - 1) / 2 + (r0 - c - 1);
            let src = &upper[base..base + nr];
            for a in 0..nr {
                strip[a * m + c] = src[a];
            }
        }
        for c_off in 0..nr {
            let c = r0 + c_off;
            let rem = nr - c_off - 1;
            if rem > 0 {
                let base = c * (2 * m - c - 1) / 2;
                let src = &upper[base..base + rem];
                for d in 0..rem {
                    strip[(c_off + 1 + d) * m + c] = src[d];
                }
            }
        }
    });
}

#[derive(Clone, Copy)]
struct StructStats {
    mean: f64,
    std: f64,
    kth: f64,
    iqr: f64,
    pos_frac: f64,
    smax: f64,
    smin: f64,
    skew: f64,
    same_ind_frac: f64,
    core_gap: f64,
}

impl Default for StructStats {
    fn default() -> Self {
        Self {
            mean: f64::NAN,
            std: f64::NAN,
            kth: f64::NAN,
            iqr: f64::NAN,
            pos_frac: f64::NAN,
            smax: f64::NAN,
            smin: f64::NAN,
            skew: f64::NAN,
            same_ind_frac: f64::NAN,
            core_gap: f64::NAN,
        }
    }
}

#[inline]
fn calc_struct_stats_keys(
    slice: &[u64],
    self_ind: u8,
    ind_ids: &[u8],
    is_full_or_sind: bool,
    is_bot: bool,
) -> StructStats {
    let m = slice.len();
    if m == 0 {
        return StructStats::default();
    }
    let mut sum = 0.0f64;
    let mut pos = 0usize;
    let mut same_ind = 0usize;
    for &key in slice {
        let (s, j) = unpack_sim_idx(key);
        let sf = s as f64;
        sum += sf;
        if sf > 0.0 {
            pos += 1;
        }
        if self_ind != 0 && ind_ids[j as usize] == self_ind {
            same_ind += 1;
        }
    }
    let mean = sum / (m as f64);
    let mut m2 = 0.0f64;
    let mut m3 = 0.0f64;
    for &key in slice {
        let d = (unpack_sim(key) as f64) - mean;
        let d2 = d * d;
        m2 += d2;
        if is_full_or_sind {
            m3 += d2 * d;
        }
    }
    let std = if m >= 2 {
        (m2 / (m as f64)).max(0.0).sqrt()
    } else {
        f64::NAN
    };
    let skew = if is_full_or_sind && m >= 3 && std > 1e-12 {
        (m3 / (m as f64)) / (std * std * std)
    } else {
        f64::NAN
    };
    let kth = if is_full_or_sind {
        if m % 2 == 1 {
            unpack_sim(slice[m / 2]) as f64
        } else {
            0.5 * (unpack_sim(slice[m / 2 - 1]) as f64 + unpack_sim(slice[m / 2]) as f64)
        }
    } else {
        unpack_sim(slice[m - 1]) as f64
    };
    let s_first = unpack_sim(slice[0]) as f64;
    let s_last = unpack_sim(slice[m - 1]) as f64;
    let iqr = if m >= 4 {
        let a = unpack_sim(slice[m / 4]) as f64;
        let b = unpack_sim(slice[(3 * m) / 4]) as f64;
        if is_bot { b - a } else { a - b }
    } else if m >= 2 {
        (s_first - s_last).abs()
    } else {
        f64::NAN
    };
    let smax = if is_bot { s_last } else { s_first };
    let smin = if is_bot { s_first } else { s_last };
    let core_gap = if !is_full_or_sind && !is_bot && m >= 2 {
        s_first - s_last
    } else if !is_full_or_sind && !is_bot && m == 1 {
        0.0
    } else {
        f64::NAN
    };
    StructStats {
        mean,
        std,
        kth,
        iqr,
        pos_frac: (pos as f64) / (m as f64),
        smax,
        smin,
        skew,
        same_ind_frac: if self_ind != 0 {
            (same_ind as f64) / (m as f64)
        } else {
            f64::NAN
        },
        core_gap,
    }
}

struct ProfAcc {
    sum: [f64; N_PROFILES],
    sum2: [f64; N_PROFILES],
    cnt: [u32; N_PROFILES],
}

impl ProfAcc {
    #[inline(always)]
    fn new() -> Self {
        Self {
            sum: [0.0; N_PROFILES],
            sum2: [0.0; N_PROFILES],
            cnt: [0; N_PROFILES],
        }
    }
    #[inline(always)]
    fn reset(&mut self) {
        self.sum = [0.0; N_PROFILES];
        self.sum2 = [0.0; N_PROFILES];
        self.cnt = [0; N_PROFILES];
    }
    #[inline(always)]
    fn add(&mut self, p_shift: &[f64; N_PROFILES]) {
        for p in 0..N_PROFILES {
            let v = p_shift[p];
            if v.is_finite() {
                self.sum[p] += v;
                self.sum2[p] += v * v;
                self.cnt[p] += 1;
            }
        }
    }
    #[inline]
    fn emit_to(
        &self,
        self_shift: &[f64; N_PROFILES],
        prof_mean: &[f64; N_PROFILES],
        dst: &mut [f32],
    ) {
        for p in 0..N_PROFILES {
            let c = self.cnt[p];
            let base = p * 4;
            if c == 0 {
                dst[base] = f32::NAN;
                dst[base + 1] = f32::NAN;
                dst[base + 2] = f32::NAN;
                dst[base + 3] = f32::NAN;
            } else {
                let cf = c as f64;
                let ms = self.sum[p] / cf;
                let pm = prof_mean[p] + ms;
                let sv = self_shift[p];
                let smp = if sv.is_finite() { sv - ms } else { f64::NAN };
                dst[base] = sanitize(pm);
                dst[base + 1] = sanitize(smp);
                if c >= 3 {
                    let var = (self.sum2[p] / cf - ms * ms).max(0.0);
                    let sd = var.sqrt();
                    dst[base + 3] = sanitize(sd);
                    if sd > 1e-8 && smp.is_finite() {
                        dst[base + 2] = sanitize(smp / sd);
                    } else {
                        dst[base + 2] = f32::NAN;
                    }
                } else {
                    dst[base + 2] = f32::NAN;
                    dst[base + 3] = f32::NAN;
                }
            }
        }
    }
}

#[derive(Default, Clone)]
struct SavedPeers {
    top500: Vec<u16>,
    sind10: Vec<u16>,
    dind50: Vec<u16>,
}

struct SpaceScratch {
    peers: Vec<u64>,
    sind_peers: Vec<u64>,
    dind_peers: Vec<u64>,
    bot_asc: Vec<u64>,
}

impl SpaceScratch {
    fn new() -> Self {
        Self {
            peers: Vec::with_capacity(6_000),
            sind_peers: Vec::with_capacity(700),
            dind_peers: Vec::with_capacity(160),
            bot_asc: Vec::with_capacity(160),
        }
    }
}

struct LagScratch {
    lead_peers: Vec<u64>,
    foll_peers: Vec<u64>,
    net_peers: Vec<u64>,
    lead_sind: Vec<u64>,
    lead_dind: Vec<u64>,
    foll_sind: Vec<u64>,
    foll_dind: Vec<u64>,
    net_sind: Vec<u64>,
    net_dind: Vec<u64>,
}

impl LagScratch {
    fn new() -> Self {
        Self {
            lead_peers: Vec::with_capacity(6_000),
            foll_peers: Vec::with_capacity(6_000),
            net_peers: Vec::with_capacity(6_000),
            lead_sind: Vec::with_capacity(700),
            lead_dind: Vec::with_capacity(64),
            foll_sind: Vec::with_capacity(700),
            foll_dind: Vec::with_capacity(64),
            net_sind: Vec::with_capacity(700),
            net_dind: Vec::with_capacity(6_000),
        }
    }
}

fn build_lag64_vectors(
    stocks: &[StockRawData],
    is_amt: bool,
) -> (Vec<usize>, Vec<usize>, Vec<[f32; 64]>, Vec<[f32; 64]>) {
    let n = stocks.len();
    let mut mean = [0.0f64; N_BEAT];
    let mut cnt = 0usize;
    for st in stocks {
        let ok = if is_amt { st.has_amt } else { st.has_ret };
        if ok {
            let v = if is_amt { &st.amt_64 } else { &st.ret_64 };
            cnt += 1;
            for b in 0..N_BEAT {
                mean[b] += v[b] as f64;
            }
        }
    }
    if cnt > 0 {
        let inv = 1.0 / (cnt as f64);
        for m in &mut mean {
            *m *= inv;
        }
    }

    let mut valid_orig = Vec::with_capacity(cnt);
    let mut orig_to_valid = vec![usize::MAX; n];
    let mut early_vecs: Vec<[f32; 64]> = Vec::with_capacity(cnt);
    let mut late_vecs: Vec<[f32; 64]> = Vec::with_capacity(cnt);

    for (i, st) in stocks.iter().enumerate() {
        let ok = if is_amt { st.has_amt } else { st.has_ret };
        if !ok {
            continue;
        }
        let raw = if is_amt { &st.amt_64 } else { &st.ret_64 };
        let mut ex = [0.0f64; N_BEAT];
        for b in 0..N_BEAT {
            ex[b] = (raw[b] as f64) - mean[b];
        }
        let mut m_e = 0.0f64;
        let mut m_l = 0.0f64;
        for t in 0..63 {
            m_e += ex[t];
            m_l += ex[t + 1];
        }
        m_e /= 63.0;
        m_l /= 63.0;
        let mut ss_e = 0.0f64;
        let mut ss_l = 0.0f64;
        for t in 0..63 {
            let de = ex[t] - m_e;
            let dl = ex[t + 1] - m_l;
            ss_e += de * de;
            ss_l += dl * dl;
        }
        if ss_e <= 1e-12 || ss_l <= 1e-12 {
            continue;
        }
        let inv_e = 1.0 / ss_e.sqrt();
        let inv_l = 1.0 / ss_l.sqrt();
        let mut ve = [0.0f32; 64];
        let mut vl = [0.0f32; 64];
        for t in 0..63 {
            ve[t] = ((ex[t] - m_e) * inv_e) as f32;
            vl[t] = ((ex[t + 1] - m_l) * inv_l) as f32;
        }
        let vid = valid_orig.len();
        valid_orig.push(i);
        orig_to_valid[i] = vid;
        early_vecs.push(ve);
        late_vecs.push(vl);
    }

    (valid_orig, orig_to_valid, early_vecs, late_vecs)
}

fn compute_lag_matrix(early: &[[f32; 64]], late: &[[f32; 64]]) -> Vec<f32> {
    let m = early.len();
    let total = m * m;
    if m < 2 {
        return vec![0.0f32; total];
    }
    let mut uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total);
    // SAFETY: Every element [0..m*m) is written by the par_chunks_mut loop below.
    unsafe {
        uninit.set_len(total);
    }
    uninit.par_chunks_mut(m * 4).enumerate().for_each(|(blk, chunk)| {
        let i0 = blk * 4;
        let ib = (m - i0).min(4);
        match ib {
            4 => {
                let e0 = &early[i0];
                let e1 = &early[i0 + 1];
                let e2 = &early[i0 + 2];
                let e3 = &early[i0 + 3];
                let (r0, rest) = chunk.split_at_mut(m);
                let (r1, rest) = rest.split_at_mut(m);
                let (r2, r3) = rest.split_at_mut(m);
                for j in 0..m {
                    let lj = &late[j];
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;
                    for t in 0..64 {
                        let lv = lj[t];
                        s0 += e0[t] * lv;
                        s1 += e1[t] * lv;
                        s2 += e2[t] * lv;
                        s3 += e3[t] * lv;
                    }
                    r0[j].write(s0.clamp(-1.0, 1.0));
                    r1[j].write(s1.clamp(-1.0, 1.0));
                    r2[j].write(s2.clamp(-1.0, 1.0));
                    r3[j].write(s3.clamp(-1.0, 1.0));
                }
            }
            _ => {
                for a in 0..ib {
                    let ea = &early[i0 + a];
                    let ra = &mut chunk[a * m..(a + 1) * m];
                    for j in 0..m {
                        let lj = &late[j];
                        let mut s = 0.0f32;
                        for t in 0..64 {
                            s += ea[t] * lj[t];
                        }
                        ra[j].write(s.clamp(-1.0, 1.0));
                    }
                }
            }
        }
    });
    let ptr = uninit.as_mut_ptr() as *mut f32;
    let cap = uninit.capacity();
    std::mem::forget(uninit);
    unsafe { Vec::from_raw_parts(ptr, total, cap) }
}

fn transpose_square_f32(src: &[f32], m: usize) -> Vec<f32> {
    let total = m * m;
    if m == 0 {
        return Vec::new();
    }
    let mut uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total);
    // SAFETY: Every element [0..m*m) is written by the tiled par_chunks_mut loop below.
    unsafe {
        uninit.set_len(total);
    }
    const TILE: usize = 32;
    uninit.par_chunks_mut(TILE * m).enumerate().for_each(|(blk, strip)| {
        let i0 = blk * TILE;
        let nr = strip.len() / m;
        let mut j0 = 0usize;
        while j0 < m {
            let nc = (m - j0).min(TILE);
            for j in j0..j0 + nc {
                let src_row = &src[j * m + i0..j * m + i0 + nr];
                for a in 0..nr {
                    strip[a * m + j].write(src_row[a]);
                }
            }
            j0 += TILE;
        }
    });
    let ptr = uninit.as_mut_ptr() as *mut f32;
    let cap = uninit.capacity();
    std::mem::forget(uninit);
    unsafe { Vec::from_raw_parts(ptr, total, cap) }
}

#[inline]
fn compute_lag_subset_block_keys(
    slice: &[u64],
    self_shift: &[f64; N_PROFILES],
    prof_mean: &[f64; N_PROFILES],
    prof_shift: &[[f64; N_PROFILES]],
    dst: &mut [f32],
    pmean_out: &mut [f64; N_CORE_PROFILES],
) -> f64 {
    let m = slice.len();
    if m == 0 {
        dst.fill(f32::NAN);
        pmean_out.fill(f64::NAN);
        return f64::NAN;
    }
    let mut sum_s = 0.0f64;
    for &k in slice {
        sum_s += unpack_sim(k) as f64;
    }
    let mean_s = sum_s / (m as f64);
    let mut m2 = 0.0f64;
    for &k in slice {
        let d = (unpack_sim(k) as f64) - mean_s;
        m2 += d * d;
    }
    let std_s = if m >= 2 {
        (m2 / (m as f64)).max(0.0).sqrt()
    } else {
        f64::NAN
    };
    let kth_s = unpack_sim(slice[m - 1]) as f64;
    dst[0] = sanitize(mean_s);
    dst[1] = sanitize(std_s);
    dst[2] = sanitize(kth_s);

    let mut psum = [0.0f64; N_CORE_PROFILES];
    let mut pcnt = [0u32; N_CORE_PROFILES];
    for &k in slice {
        let ps = &prof_shift[unpack_idx(k) as usize];
        for p in 0..N_CORE_PROFILES {
            let v = ps[p];
            if v.is_finite() {
                psum[p] += v;
                pcnt[p] += 1;
            }
        }
    }
    for p in 0..N_CORE_PROFILES {
        let off = 3 + p * 2;
        if pcnt[p] > 0 {
            let ms = psum[p] / (pcnt[p] as f64);
            let pm = prof_mean[p] + ms;
            let smp = if self_shift[p].is_finite() {
                self_shift[p] - ms
            } else {
                f64::NAN
            };
            pmean_out[p] = pm;
            dst[off] = sanitize(pm);
            dst[off + 1] = sanitize(smp);
        } else {
            pmean_out[p] = f64::NAN;
            dst[off] = f32::NAN;
            dst[off + 1] = f32::NAN;
        }
    }
    mean_s
}

pub fn compute_all_factors(stocks: &[StockRawData], ind_ids: &[u8]) -> Vec<f32> {
    let n = stocks.len();
    if n == 0 {
        return Vec::new();
    }

    let total_elems = n * TOTAL_FACTORS;
    let mut uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total_elems);
    // SAFETY: Every slot is initialized to f32::NAN in parallel right below before casting to Vec<f32>.
    unsafe {
        uninit.set_len(total_elems);
    }
    uninit.par_chunks_mut(65_536).for_each(|ch| {
        for slot in ch.iter_mut() {
            slot.write(f32::NAN);
        }
    });
    let ptr = uninit.as_mut_ptr() as *mut f32;
    let cap = uninit.capacity();
    std::mem::forget(uninit);
    let mut vals_flat = unsafe { Vec::from_raw_parts(ptr, total_elems, cap) };

    // Step 1: Cross-sectional standardization of 24 stock profiles (deterministic sequential)
    let mut prof_mean = [0.0f64; N_PROFILES];
    let mut prof_std = [0.0f64; N_PROFILES];
    let mut prof_cnt = [0usize; N_PROFILES];
    for st in stocks {
        for p in 0..N_PROFILES {
            let v = st.profile[p];
            if v.is_finite() {
                prof_mean[p] += v;
                prof_cnt[p] += 1;
            }
        }
    }
    for p in 0..N_PROFILES {
        if prof_cnt[p] > 0 {
            prof_mean[p] /= prof_cnt[p] as f64;
        }
    }
    for st in stocks {
        for p in 0..N_PROFILES {
            let v = st.profile[p];
            if v.is_finite() {
                let d = v - prof_mean[p];
                prof_std[p] += d * d;
            }
        }
    }
    for p in 0..N_PROFILES {
        if prof_cnt[p] >= 2 {
            prof_std[p] = (prof_std[p] / (prof_cnt[p] as f64)).sqrt();
        }
    }

    let mut prof_shift = vec![[f64::NAN; N_PROFILES]; n];
    let mut prof_z = vec![[f32::NAN; N_PROFILES]; n];
    for i in 0..n {
        for p in 0..N_PROFILES {
            let v = stocks[i].profile[p];
            if v.is_finite() {
                let sh = v - prof_mean[p];
                prof_shift[i][p] = sh;
                if prof_std[p] > 1e-12 {
                    prof_z[i][p] = (sh / prof_std[p]) as f32;
                }
            }
        }
    }

    // Step 2: Standalone unweighted industry baseline (96 cols at OFF_INDBASE)
    {
        let mut ind_members: Vec<Vec<usize>> = vec![Vec::new(); 32];
        for i in 0..n {
            let id = ind_ids[i] as usize;
            if id > 0 && id < 32 {
                ind_members[id].push(i);
            }
        }
        vals_flat
            .par_chunks_mut(TOTAL_FACTORS)
            .enumerate()
            .for_each(|(i, row_out)| {
                let id = ind_ids[i] as usize;
                let dst = &mut row_out[OFF_INDBASE..OFF_INDBASE + LEN_INDBASE];
                if id == 0 || id >= 32 || ind_members[id].len() < 2 {
                    dst.fill(f32::NAN);
                    return;
                }
                let mut acc = ProfAcc::new();
                for &j in &ind_members[id] {
                    if j != i {
                        acc.add(&prof_shift[j]);
                    }
                }
                acc.emit_to(&prof_shift[i], &prof_mean, dst);
            });
    }

    // Step 3: Build & compute ALL 16 correlation matrices IN PARALLEL via features_core
    const SCHED_ORDER: [usize; N_SPACES] = [0, 5, 1, 2, 6, 7, 15, 10, 11, 12, 13, 14, 4, 9, 3, 8];
    let mut tagged_corrs: Vec<(usize, ComputedSpaceCorr)> = SCHED_ORDER
        .into_par_iter()
        .map(|sp| (sp, compute_single_space_corr(sp, stocks)))
        .collect();
    tagged_corrs.sort_by_key(|&(sp, _)| sp);
    let space_corrs: Vec<ComputedSpaceCorr> = tagged_corrs.into_iter().map(|(_, c)| c).collect();

    // Step 4: Expand into ONE reusable buffer -> parallel per-stock packed-u64 sort + single prefix scan
    let mut saved_peers: Vec<Vec<SavedPeers>> = vec![Vec::new(); N_SPACES];
    let mut full_buf_a: Vec<f32> = Vec::with_capacity(n * n);

    for sp in 0..N_SPACES {
        let corr = &space_corrs[sp];
        let m = corr.valid_orig.len();
        let sp_base = OFF_SPACES + sp * PER_SPACE_TOTAL;

        let need_save = REWIRE_PAIRS.iter().any(|&(_, a, b)| a == sp || b == sp)
            || COND_SPACES.contains(&sp);
        let mut sp_saved = if need_save {
            vec![SavedPeers::default(); n]
        } else {
            Vec::new()
        };

        if m < 2 {
            if need_save {
                saved_peers[sp] = sp_saved;
            }
            continue;
        }

        expand_upper_to_full_into(corr, &mut full_buf_a);
        let full_mat = &full_buf_a[..m * m];
        let valid_orig = &corr.valid_orig;
        let orig_to_valid = &corr.orig_to_valid;

        if need_save {
            vals_flat
                .par_chunks_mut(TOTAL_FACTORS)
                .zip(sp_saved.par_iter_mut())
                .enumerate()
                .for_each_init(SpaceScratch::new, |sc, (i, (row_out, sav))| {
                    process_stock_in_space(
                        i,
                        orig_to_valid[i],
                        m,
                        full_mat,
                        valid_orig,
                        ind_ids,
                        &prof_mean,
                        &prof_shift,
                        &prof_z,
                        sc,
                        &mut row_out[sp_base..sp_base + PER_SPACE_TOTAL],
                        Some(sav),
                    );
                });
            saved_peers[sp] = sp_saved;
        } else {
            vals_flat
                .par_chunks_mut(TOTAL_FACTORS)
                .enumerate()
                .for_each_init(SpaceScratch::new, |sc, (i, row_out)| {
                    process_stock_in_space(
                        i,
                        orig_to_valid[i],
                        m,
                        full_mat,
                        valid_orig,
                        ind_ids,
                        &prof_mean,
                        &prof_shift,
                        &prof_z,
                        sc,
                        &mut row_out[sp_base..sp_base + PER_SPACE_TOTAL],
                        None,
                    );
                });
        }
    }

    // Step 5: Block 3B-1 Cross-Time / Cross-Space Drift
    vals_flat
        .par_chunks_mut(TOTAL_FACTORS)
        .for_each(|row_out| {
            let mut cur = OFF_DRIFT;
            for &(_, sp_a, sp_b) in &DRIFT_PAIRS {
                let base_a = OFF_SPACES + sp_a * PER_SPACE_TOTAL;
                let base_b = OFF_SPACES + sp_b * PER_SPACE_TOTAL;
                for &sub_i in &DRIFT_SUB_SCALES {
                    let sc_idx = SUBSET_SCALE_IDX[sub_i];
                    let sm_a = row_out[base_a + sc_idx * 4];
                    let sm_b = row_out[base_b + sc_idx * 4];
                    let ss_a = row_out[base_a + sc_idx * 4 + 1];
                    let ss_b = row_out[base_b + sc_idx * 4 + 1];
                    row_out[cur] = sanitize((sm_a as f64) - (sm_b as f64));
                    row_out[cur + 1] = sanitize((ss_a as f64) - (ss_b as f64));
                    cur += 2;

                    let pbase_a = base_a + PER_SPACE_STRUCT + sub_i * N_PROFILES * 4;
                    let pbase_b = base_b + PER_SPACE_STRUCT + sub_i * N_PROFILES * 4;
                    for p in 0..N_CORE_PROFILES {
                        let pm_a = row_out[pbase_a + p * 4];
                        let pm_b = row_out[pbase_b + p * 4];
                        let pz_a = row_out[pbase_a + p * 4 + 2];
                        let pz_b = row_out[pbase_b + p * 4 + 2];
                        row_out[cur] = sanitize((pm_a as f64) - (pm_b as f64));
                        row_out[cur + 1] = sanitize((pz_a as f64) - (pz_b as f64));
                        cur += 2;
                    }
                }
            }
            debug_assert_eq!(cur, OFF_REWIRE);
        });

    // Step 6: Block 3B-2 Membership Jaccard Rewiring (reuse full_buf_a holding sp=15 from Step 4!)
    let mut full_buf_b: Vec<f32> = Vec::with_capacity(n * n);
    let mut cached_a: usize = if space_corrs[N_SPACES - 1].valid_orig.len() >= 2 {
        N_SPACES - 1
    } else {
        usize::MAX
    };
    let mut cached_b: usize = usize::MAX;
    const REWIRE_ORDER: [usize; 9] = [5, 4, 6, 0, 1, 2, 3, 7, 8];

    for &pair_idx in &REWIRE_ORDER {
        let (_, sp_a, sp_b) = REWIRE_PAIRS[pair_idx];
        let ca = &space_corrs[sp_a];
        let cb = &space_corrs[sp_b];
        let ma = ca.valid_orig.len();
        let mb = cb.valid_orig.len();
        let pair_off = OFF_REWIRE + pair_idx * 16;
        if ma < 2 || mb < 2 {
            continue;
        }
        let (full_a_ref, full_b_ref): (&[f32], &[f32]) = if cached_a == sp_a && cached_b == sp_b {
            (&full_buf_a[..ma * ma], &full_buf_b[..mb * mb])
        } else if cached_a == sp_b && cached_b == sp_a {
            (&full_buf_b[..ma * ma], &full_buf_a[..mb * mb])
        } else if cached_a == sp_a {
            expand_upper_to_full_into(cb, &mut full_buf_b);
            cached_b = sp_b;
            (&full_buf_a[..ma * ma], &full_buf_b[..mb * mb])
        } else if cached_b == sp_b {
            expand_upper_to_full_into(ca, &mut full_buf_a);
            cached_a = sp_a;
            (&full_buf_a[..ma * ma], &full_buf_b[..mb * mb])
        } else if cached_a == sp_b {
            expand_upper_to_full_into(ca, &mut full_buf_b);
            cached_b = sp_a;
            (&full_buf_b[..ma * ma], &full_buf_a[..mb * mb])
        } else if cached_b == sp_a {
            expand_upper_to_full_into(cb, &mut full_buf_a);
            cached_a = sp_b;
            (&full_buf_b[..ma * ma], &full_buf_a[..mb * mb])
        } else {
            expand_upper_to_full_into(ca, &mut full_buf_a);
            expand_upper_to_full_into(cb, &mut full_buf_b);
            cached_a = sp_a;
            cached_b = sp_b;
            (&full_buf_a[..ma * ma], &full_buf_b[..mb * mb])
        };

        let mut common_ab: Vec<(u32, u32)> = Vec::with_capacity(ma.min(mb));
        for j in 0..n {
            let ja = ca.orig_to_valid[j];
            let jb = cb.orig_to_valid[j];
            if ja != usize::MAX && jb != usize::MAX {
                common_ab.push((ja as u32, jb as u32));
            }
        }

        let sav_a = &saved_peers[sp_a];
        let sav_b = &saved_peers[sp_b];

        vals_flat
            .par_chunks_mut(TOTAL_FACTORS)
            .enumerate()
            .for_each_init(|| vec![0u8; n], |mark, (i, row_out)| {
                let va = ca.orig_to_valid[i];
                let vb = cb.orig_to_valid[i];
                let dst = &mut row_out[pair_off..pair_off + 16];
                if va == usize::MAX || vb == usize::MAX {
                    dst.fill(f32::NAN);
                    return;
                }
                let row_a = &full_a_ref[va * ma..(va + 1) * ma];
                let row_b = &full_b_ref[vb * mb..(vb + 1) * mb];
                let sa = &sav_a[i];
                let sb = &sav_b[i];

                let ks = [15usize, 50, 150, 500];
                for (si, &k) in ks.iter().enumerate() {
                    let la = &sa.top500[..k.min(sa.top500.len())];
                    let lb = &sb.top500[..k.min(sb.top500.len())];
                    write_rewire_triplet(
                        la,
                        lb,
                        mark,
                        row_a,
                        row_b,
                        &ca.orig_to_valid,
                        &cb.orig_to_valid,
                        &mut dst[si * 3..si * 3 + 3],
                    );
                }
                write_rewire_triplet(
                    &sa.dind50,
                    &sb.dind50,
                    mark,
                    row_a,
                    row_b,
                    &ca.orig_to_valid,
                    &cb.orig_to_valid,
                    &mut dst[12..15],
                );

                let va32 = va as u32;
                let mut sum_x = 0.0f64;
                let mut sum_y = 0.0f64;
                let mut cnt = 0usize;
                for &(ja, jb) in &common_ab {
                    if ja == va32 {
                        continue;
                    }
                    let xa = row_a[ja as usize] as f64;
                    let xb = row_b[jb as usize] as f64;
                    if xa.is_finite() && xb.is_finite() {
                        sum_x += xa;
                        sum_y += xb;
                        cnt += 1;
                    }
                }
                if cnt >= 5 {
                    let inv = 1.0 / (cnt as f64);
                    let mx = sum_x * inv;
                    let my = sum_y * inv;
                    let mut num = 0.0f64;
                    let mut vx = 0.0f64;
                    let mut vy = 0.0f64;
                    for &(ja, jb) in &common_ab {
                        if ja == va32 {
                            continue;
                        }
                        let xa = row_a[ja as usize] as f64;
                        let xb = row_b[jb as usize] as f64;
                        if xa.is_finite() && xb.is_finite() {
                            let dx = xa - mx;
                            let dy = xb - my;
                            num += dx * dy;
                            vx += dx * dx;
                            vy += dy * dy;
                        }
                    }
                    let den = (vx * vy).sqrt();
                    dst[15] = if den > 1e-12 {
                        sanitize((num / den).clamp(-1.0, 1.0))
                    } else {
                        f32::NAN
                    };
                } else {
                    dst[15] = f32::NAN;
                }
            });
    }

    drop(full_buf_a);
    drop(full_buf_b);
    drop(space_corrs);

    // Step 7: Block 4A (2 Lagged Lead-Lag Spaces) + Block 4B (Conductor in Ensembles)
    let ((amt_vorig, amt_o2v, amt_e, amt_l), (ret_vorig, ret_o2v, ret_e, ret_l)) = rayon::join(
        || build_lag64_vectors(stocks, true),
        || build_lag64_vectors(stocks, false),
    );
    let lag_amt_mat = compute_lag_matrix(&amt_e, &amt_l);
    let foll_amt_mat = transpose_square_f32(&lag_amt_mat, amt_vorig.len());
    let lag_ret_mat = compute_lag_matrix(&ret_e, &ret_l);
    let foll_ret_mat = transpose_square_f32(&lag_ret_mat, ret_vorig.len());

    for (lag_idx, (vorig, o2v, lmat, fmat)) in [
        (&amt_vorig, &amt_o2v, &lag_amt_mat, &foll_amt_mat),
        (&ret_vorig, &ret_o2v, &lag_ret_mat, &foll_ret_mat),
    ]
    .iter()
    .enumerate()
    {
        let m = vorig.len();
        let base_off = OFF_LAG + lag_idx * PER_LAG_LEN;
        if m < 2 {
            continue;
        }
        vals_flat
            .par_chunks_mut(TOTAL_FACTORS)
            .enumerate()
            .for_each_init(LagScratch::new, |sc, (i, row_out)| {
                let vi = o2v[i];
                let dst = &mut row_out[base_off..base_off + PER_LAG_LEN];
                if vi == usize::MAX {
                    dst.fill(f32::NAN);
                    return;
                }
                let lrow = &lmat[vi * m..(vi + 1) * m];
                let frow = &fmat[vi * m..(vi + 1) * m];
                let self_ind = ind_ids[i];

                sc.lead_peers.clear();
                sc.foll_peers.clear();
                sc.net_peers.clear();

                for vj in 0..m {
                    if vj == vi {
                        continue;
                    }
                    let orig_j = vorig[vj] as u16;
                    let lv = lrow[vj];
                    let fv = frow[vj];
                    if lv.is_finite() && fv.is_finite() {
                        sc.lead_peers.push(pack_desc_key(lv, orig_j));
                        sc.foll_peers.push(pack_desc_key(fv, orig_j));
                        sc.net_peers.push(pack_desc_key(lv - fv, orig_j));
                    }
                }
                if sc.lead_peers.is_empty() {
                    dst.fill(f32::NAN);
                    return;
                }
                sc.lead_peers.sort_unstable();
                sc.foll_peers.sort_unstable();
                sc.net_peers.sort_unstable();

                sc.lead_sind.clear();
                sc.lead_dind.clear();
                sc.foll_sind.clear();
                sc.foll_dind.clear();
                sc.net_sind.clear();
                sc.net_dind.clear();
                if self_ind != 0 {
                    for &p in &sc.lead_peers {
                        if ind_ids[unpack_idx(p) as usize] == self_ind {
                            sc.lead_sind.push(p);
                        } else if sc.lead_dind.len() < 50 {
                            sc.lead_dind.push(p);
                        }
                    }
                    for &p in &sc.foll_peers {
                        if ind_ids[unpack_idx(p) as usize] == self_ind {
                            sc.foll_sind.push(p);
                        } else if sc.foll_dind.len() < 50 {
                            sc.foll_dind.push(p);
                        }
                    }
                    for &p in &sc.net_peers {
                        if ind_ids[unpack_idx(p) as usize] == self_ind {
                            sc.net_sind.push(p);
                        } else {
                            sc.net_dind.push(p);
                        }
                    }
                }

                let mut lm_arr = [f64::NAN; 7];
                let mut fm_arr = [f64::NAN; 7];
                let mut nasym_arr = [f64::NAN; 7];

                let ks = [5usize, 15, 50, 150, 500];
                let mut cur = 0usize;
                for s_idx in 0..7 {
                    let (l_sl, f_sl, n_top_sl, n_bot_sl): (&[u64], &[u64], &[u64], &[u64]) =
                        if s_idx < 5 {
                            let k = ks[s_idx];
                            let ke_l = k.min(sc.lead_peers.len());
                            let ke_f = k.min(sc.foll_peers.len());
                            let ke_n = k.min(sc.net_peers.len());
                            let nl = sc.net_peers.len();
                            (
                                &sc.lead_peers[..ke_l],
                                &sc.foll_peers[..ke_f],
                                &sc.net_peers[..ke_n],
                                &sc.net_peers[nl - ke_n..nl],
                            )
                        } else if s_idx == 5 {
                            let ke_l = 10.min(sc.lead_sind.len());
                            let ke_f = 10.min(sc.foll_sind.len());
                            let ke_n = 10.min(sc.net_sind.len());
                            let nl = sc.net_sind.len();
                            (
                                &sc.lead_sind[..ke_l],
                                &sc.foll_sind[..ke_f],
                                &sc.net_sind[..ke_n],
                                &sc.net_sind[nl - ke_n..nl],
                            )
                        } else {
                            let ke_l = 50.min(sc.lead_dind.len());
                            let ke_f = 50.min(sc.foll_dind.len());
                            let ke_n = 50.min(sc.net_dind.len());
                            let nl = sc.net_dind.len();
                            (
                                &sc.lead_dind[..ke_l],
                                &sc.foll_dind[..ke_f],
                                &sc.net_dind[..ke_n],
                                &sc.net_dind[nl - ke_n..nl],
                            )
                        };

                    let mut lpm_buf = [f64::NAN; N_CORE_PROFILES];
                    let mut fpm_buf = [f64::NAN; N_CORE_PROFILES];
                    let lm = compute_lag_subset_block_keys(
                        l_sl,
                        &prof_shift[i],
                        &prof_mean,
                        &prof_shift,
                        &mut dst[cur..cur + 27],
                        &mut lpm_buf,
                    );
                    cur += 27;
                    let fm = compute_lag_subset_block_keys(
                        f_sl,
                        &prof_shift[i],
                        &prof_mean,
                        &prof_shift,
                        &mut dst[cur..cur + 27],
                        &mut fpm_buf,
                    );
                    cur += 27;

                    let ntop = if n_top_sl.is_empty() {
                        f64::NAN
                    } else {
                        n_top_sl.iter().map(|&x| unpack_sim(x) as f64).sum::<f64>()
                            / (n_top_sl.len() as f64)
                    };
                    let nbot = if n_bot_sl.is_empty() {
                        f64::NAN
                    } else {
                        n_bot_sl.iter().map(|&x| unpack_sim(x) as f64).sum::<f64>()
                            / (n_bot_sl.len() as f64)
                    };
                    let nasym = ntop + nbot;
                    let lmfm = lm - fm;

                    dst[cur] = sanitize(ntop);
                    dst[cur + 1] = sanitize(nbot);
                    dst[cur + 2] = sanitize(nasym);
                    dst[cur + 3] = sanitize(lmfm);
                    cur += 4;
                    for p in 0..N_CORE_PROFILES {
                        dst[cur + p] = sanitize(lpm_buf[p] - fpm_buf[p]);
                    }
                    cur += N_CORE_PROFILES;

                    lm_arr[s_idx] = lm;
                    fm_arr[s_idx] = fm;
                    nasym_arr[s_idx] = nasym;
                }

                let mut all_lm = f64::NAN;
                let mut all_fm = f64::NAN;
                let mut all_netm = f64::NAN;
                for (is_sind, sl_l, sl_f, sl_n) in [
                    (false, &sc.lead_peers[..], &sc.foll_peers[..], &sc.net_peers[..]),
                    (true, &sc.lead_sind[..], &sc.foll_sind[..], &sc.net_sind[..]),
                ] {
                    if sl_n.is_empty() {
                        dst[cur..cur + 20].fill(f32::NAN);
                        cur += 20;
                        continue;
                    }
                    let cnt = sl_n.len() as f64;
                    let mut n_sum = 0.0f64;
                    let mut n_pos = 0usize;
                    for &k in sl_n {
                        let nv = unpack_sim(k);
                        n_sum += nv as f64;
                        if nv > 0.0 {
                            n_pos += 1;
                        }
                    }
                    let nm = n_sum / cnt;
                    let mut nm2 = 0.0f64;
                    for &k in sl_n {
                        let d = (unpack_sim(k) as f64) - nm;
                        nm2 += d * d;
                    }
                    let ns = if sl_n.len() >= 2 {
                        (nm2 / cnt).max(0.0).sqrt()
                    } else {
                        f64::NAN
                    };

                    let mut l_sum = 0.0f64;
                    let mut l_pos = 0usize;
                    for &k in sl_l {
                        let lv = unpack_sim(k);
                        l_sum += lv as f64;
                        if lv > 0.0 {
                            l_pos += 1;
                        }
                    }
                    let mut f_sum = 0.0f64;
                    let mut f_pos = 0usize;
                    for &k in sl_f {
                        let fv = unpack_sim(k);
                        f_sum += fv as f64;
                        if fv > 0.0 {
                            f_pos += 1;
                        }
                    }
                    let lm = l_sum / cnt;
                    let fm = f_sum / cnt;
                    let lpf = (l_pos as f64) / cnt;
                    let fpf = (f_pos as f64) / cnt;

                    if !is_sind {
                        all_lm = lm;
                        all_fm = fm;
                        all_netm = nm;
                    }

                    dst[cur] = sanitize(nm);
                    dst[cur + 1] = sanitize(ns);
                    dst[cur + 2] = sanitize((n_pos as f64) / cnt);
                    dst[cur + 3] = sanitize(lm);
                    dst[cur + 4] = sanitize(fm);
                    dst[cur + 5] = sanitize(lpf);
                    dst[cur + 6] = sanitize(fpf);
                    dst[cur + 7] = sanitize(lpf - fpf);
                    cur += 8;

                    let mut cov = [0.0f64; N_CORE_PROFILES];
                    let mut ccnt = [0u32; N_CORE_PROFILES];
                    for &k in sl_n {
                        let (nv, j) = unpack_sim_idx(k);
                        let dn = (nv as f64) - nm;
                        let pz = &prof_z[j as usize];
                        for p in 0..N_CORE_PROFILES {
                            let zv = pz[p];
                            if zv.is_finite() {
                                cov[p] += dn * (zv as f64);
                                ccnt[p] += 1;
                            }
                        }
                    }
                    for p in 0..N_CORE_PROFILES {
                        dst[cur + p] = if ccnt[p] >= 3 {
                            sanitize(cov[p] / (ccnt[p] as f64))
                        } else {
                            f32::NAN
                        };
                    }
                    cur += N_CORE_PROFILES;
                }

                let diffs = [
                    (lm_arr[0] - lm_arr[2], fm_arr[0] - fm_arr[2], nasym_arr[0] - nasym_arr[2]),
                    (lm_arr[1] - lm_arr[3], fm_arr[1] - fm_arr[3], nasym_arr[1] - nasym_arr[3]),
                    (lm_arr[2] - all_lm, fm_arr[2] - all_fm, nasym_arr[2] - all_netm),
                    (lm_arr[5] - lm_arr[6], fm_arr[5] - fm_arr[6], nasym_arr[5] - nasym_arr[6]),
                ];
                for &(dl, df, dn) in &diffs {
                    dst[cur] = sanitize(dl);
                    dst[cur + 1] = sanitize(df);
                    dst[cur + 2] = sanitize(dn);
                    cur += 3;
                }
                debug_assert_eq!(cur, PER_LAG_LEN);
            });
    }

    // Block 4B: Conductor role inside 4 flagship contemporaneous ensembles
    {
        let ma = amt_vorig.len();
        let mr = ret_vorig.len();
        vals_flat
            .par_chunks_mut(TOTAL_FACTORS)
            .enumerate()
            .for_each(|(i, row_out)| {
                let va = amt_o2v[i];
                let vr = ret_o2v[i];
                let mut cur = OFF_COND;
                let ks = [5usize, 15, 50, 150, 500];
                for &sp_idx in &COND_SPACES {
                    let sav = &saved_peers[sp_idx][i];
                    for s_idx in 0..7 {
                        let peers: &[u16] = if s_idx < 5 {
                            let k = ks[s_idx];
                            &sav.top500[..k.min(sav.top500.len())]
                        } else if s_idx == 5 {
                            &sav.sind10
                        } else {
                            &sav.dind50
                        };

                        let (al, af, an) = eval_lag_on_peers(
                            va,
                            ma,
                            &amt_o2v,
                            &lag_amt_mat,
                            &foll_amt_mat,
                            peers,
                        );
                        let (rl, rf, rn) = eval_lag_on_peers(
                            vr,
                            mr,
                            &ret_o2v,
                            &lag_ret_mat,
                            &foll_ret_mat,
                            peers,
                        );
                        row_out[cur] = sanitize(al);
                        row_out[cur + 1] = sanitize(af);
                        row_out[cur + 2] = sanitize(an);
                        row_out[cur + 3] = sanitize(rl);
                        row_out[cur + 4] = sanitize(rf);
                        row_out[cur + 5] = sanitize(rn);
                        cur += 6;
                    }
                }
                debug_assert_eq!(cur, TOTAL_FACTORS);
            });
    }

    vals_flat
}

#[inline]
fn eval_lag_on_peers(
    vi: usize,
    m: usize,
    o2v: &[usize],
    lmat: &[f32],
    fmat: &[f32],
    peers: &[u16],
) -> (f64, f64, f64) {
    if vi == usize::MAX || m < 2 || peers.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let lrow = &lmat[vi * m..(vi + 1) * m];
    let frow = &fmat[vi * m..(vi + 1) * m];
    let mut sl = 0.0f64;
    let mut sf = 0.0f64;
    let mut cnt = 0usize;
    for &j in peers {
        let vj = o2v[j as usize];
        if vj != usize::MAX && vj != vi {
            let lv = lrow[vj] as f64;
            let fv = frow[vj] as f64;
            if lv.is_finite() && fv.is_finite() {
                sl += lv;
                sf += fv;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        (f64::NAN, f64::NAN, f64::NAN)
    } else {
        let inv = 1.0 / (cnt as f64);
        let ml = sl * inv;
        let mf = sf * inv;
        (ml, mf, ml - mf)
    }
}

#[inline]
fn write_rewire_triplet(
    la: &[u16],
    lb: &[u16],
    mark: &mut [u8],
    row_a: &[f32],
    row_b: &[f32],
    o2v_a: &[usize],
    o2v_b: &[usize],
    dst: &mut [f32],
) {
    if la.is_empty() || lb.is_empty() {
        dst[0] = f32::NAN;
        dst[1] = f32::NAN;
        dst[2] = f32::NAN;
        return;
    }
    for &j in la {
        mark[j as usize] = 1;
    }
    let mut inter = 0usize;
    for &j in lb {
        if mark[j as usize] == 1 {
            inter += 1;
        }
    }
    for &j in la {
        mark[j as usize] = 0;
    }
    let union = la.len() + lb.len() - inter;
    let jacc = if union > 0 {
        (inter as f64) / (union as f64)
    } else {
        f64::NAN
    };

    let mut s_ab = 0.0f64;
    let mut c_ab = 0usize;
    for &j in la {
        let jb = o2v_b[j as usize];
        if jb != usize::MAX {
            let v = row_b[jb] as f64;
            if v.is_finite() {
                s_ab += v;
                c_ab += 1;
            }
        }
    }
    let mut s_ba = 0.0f64;
    let mut c_ba = 0usize;
    for &j in lb {
        let ja = o2v_a[j as usize];
        if ja != usize::MAX {
            let v = row_a[ja] as f64;
            if v.is_finite() {
                s_ba += v;
                c_ba += 1;
            }
        }
    }
    dst[0] = sanitize(jacc);
    dst[1] = if c_ab > 0 {
        sanitize(s_ab / (c_ab as f64))
    } else {
        f32::NAN
    };
    dst[2] = if c_ba > 0 {
        sanitize(s_ba / (c_ba as f64))
    } else {
        f32::NAN
    };
}

#[allow(clippy::too_many_arguments)]
fn process_stock_in_space(
    orig_i: usize,
    vi: usize,
    m: usize,
    full_mat: &[f32],
    valid_orig: &[usize],
    ind_ids: &[u8],
    prof_mean: &[f64; N_PROFILES],
    prof_shift: &[[f64; N_PROFILES]],
    prof_z: &[[f32; N_PROFILES]],
    sc: &mut SpaceScratch,
    sp_out: &mut [f32],
    save_out: Option<&mut SavedPeers>,
) {
    if vi == usize::MAX {
        sp_out.fill(f32::NAN);
        return;
    }

    let sim_row = &full_mat[vi * m..(vi + 1) * m];
    sc.peers.clear();
    for vj in 0..m {
        if vj == vi {
            continue;
        }
        let s = sim_row[vj];
        if s.is_finite() {
            sc.peers.push(pack_desc_key(s, valid_orig[vj] as u16));
        }
    }
    let np = sc.peers.len();
    if np == 0 {
        sp_out.fill(f32::NAN);
        return;
    }

    sc.peers.sort_unstable();

    let self_ind = ind_ids[orig_i];
    let self_shift = &prof_shift[orig_i];

    sc.sind_peers.clear();
    sc.dind_peers.clear();
    if self_ind != 0 {
        for &p in &sc.peers {
            if ind_ids[unpack_idx(p) as usize] == self_ind {
                sc.sind_peers.push(p);
            } else if sc.dind_peers.len() < 150 {
                sc.dind_peers.push(p);
            }
        }
    }

    if let Some(sav) = save_out {
        let tlen = 500.min(np);
        sav.top500 = sc.peers[..tlen].iter().map(|&x| unpack_idx(x)).collect();
        let slen = 10.min(sc.sind_peers.len());
        sav.sind10 = sc.sind_peers[..slen].iter().map(|&x| unpack_idx(x)).collect();
        let dlen = 50.min(sc.dind_peers.len());
        sav.dind50 = sc.dind_peers[..dlen].iter().map(|&x| unpack_idx(x)).collect();
    }

    let mut st_arr = [StructStats::default(); N_SCALES];
    let top_ks = [5usize, 15, 50, 150, 500, 1500];
    for (idx, &k) in top_ks.iter().enumerate() {
        let ke = k.min(np);
        st_arr[idx] = calc_struct_stats_keys(&sc.peers[..ke], self_ind, ind_ids, false, false);
    }
    st_arr[6] = calc_struct_stats_keys(&sc.peers, self_ind, ind_ids, true, false);

    let bot_ks = [15usize, 50, 150];
    let max_bot = 150.min(np);
    sc.bot_asc.clear();
    for r in 0..max_bot {
        sc.bot_asc.push(sc.peers[np - 1 - r]);
    }
    for (bi, &k) in bot_ks.iter().enumerate() {
        let ke = k.min(np);
        st_arr[7 + bi] = calc_struct_stats_keys(&sc.bot_asc[..ke], self_ind, ind_ids, false, true);
    }

    if !sc.sind_peers.is_empty() {
        st_arr[10] = calc_struct_stats_keys(&sc.sind_peers, self_ind, ind_ids, true, false);
        let ke = 10.min(sc.sind_peers.len());
        st_arr[11] = calc_struct_stats_keys(&sc.sind_peers[..ke], self_ind, ind_ids, false, false);
    }
    let dind_ks = [15usize, 50, 150];
    if !sc.dind_peers.is_empty() {
        for (di, &k) in dind_ks.iter().enumerate() {
            let ke = k.min(sc.dind_peers.len());
            st_arr[12 + di] =
                calc_struct_stats_keys(&sc.dind_peers[..ke], self_ind, ind_ids, false, false);
        }
    }

    let mut cur = 0usize;
    for s_idx in 0..N_SCALES {
        let s = &st_arr[s_idx];
        sp_out[cur] = sanitize(s.mean);
        sp_out[cur + 1] = sanitize(s.std);
        sp_out[cur + 2] = sanitize(s.kth);
        sp_out[cur + 3] = sanitize(s.iqr);
        cur += 4;
    }
    for &s_idx in &[6usize, 10usize] {
        let s = &st_arr[s_idx];
        sp_out[cur] = sanitize(s.pos_frac);
        sp_out[cur + 1] = sanitize(s.smax);
        sp_out[cur + 2] = sanitize(s.smin);
        sp_out[cur + 3] = sanitize(s.skew);
        cur += 4;
    }
    for &si in &INDF_SCALE_IDX {
        sp_out[cur] = sanitize(st_arr[si].same_ind_frac);
        cur += 1;
    }
    for &si in &CGAP_SCALE_IDX {
        sp_out[cur] = sanitize(st_arr[si].core_gap);
        cur += 1;
    }
    debug_assert_eq!(cur, PER_SPACE_STRUCT);

    let prof_sub_base = cur;

    let mut acc = ProfAcc::new();
    let max_top = 1500.min(np);
    let top_eff = [
        5.min(np),
        15.min(np),
        50.min(np),
        150.min(np),
        500.min(np),
        1500.min(np),
    ];
    let mut emitted_top = [false; 6];
    for r in 0..max_top {
        acc.add(&prof_shift[unpack_idx(sc.peers[r]) as usize]);
        let cnt = r + 1;
        for ti in 0..6 {
            if !emitted_top[ti] && cnt == top_eff[ti] {
                let off = prof_sub_base + ti * N_PROFILES * 4;
                acc.emit_to(self_shift, prof_mean, &mut sp_out[off..off + N_PROFILES * 4]);
                emitted_top[ti] = true;
            }
        }
    }

    acc.reset();
    let bot_eff = [15.min(np), 50.min(np), 150.min(np)];
    let mut emitted_bot = [false; 3];
    for r in 0..max_bot {
        acc.add(&prof_shift[unpack_idx(sc.bot_asc[r]) as usize]);
        let cnt = r + 1;
        for bi in 0..3 {
            if !emitted_bot[bi] && cnt == bot_eff[bi] {
                let off = prof_sub_base + (6 + bi) * N_PROFILES * 4;
                acc.emit_to(self_shift, prof_mean, &mut sp_out[off..off + N_PROFILES * 4]);
                emitted_bot[bi] = true;
            }
        }
    }

    {
        let off = prof_sub_base + 9 * N_PROFILES * 4;
        if sc.sind_peers.is_empty() {
            sp_out[off..off + N_PROFILES * 4].fill(f32::NAN);
        } else {
            acc.reset();
            let ke = 10.min(sc.sind_peers.len());
            for r in 0..ke {
                acc.add(&prof_shift[unpack_idx(sc.sind_peers[r]) as usize]);
            }
            acc.emit_to(self_shift, prof_mean, &mut sp_out[off..off + N_PROFILES * 4]);
        }
    }

    {
        let nd = sc.dind_peers.len();
        if nd == 0 {
            let off = prof_sub_base + 10 * N_PROFILES * 4;
            sp_out[off..off + 3 * N_PROFILES * 4].fill(f32::NAN);
        } else {
            acc.reset();
            let deff = [15.min(nd), 50.min(nd), 150.min(nd)];
            let mut em = [false; 3];
            for r in 0..nd {
                acc.add(&prof_shift[unpack_idx(sc.dind_peers[r]) as usize]);
                let cnt = r + 1;
                for di in 0..3 {
                    if !em[di] && cnt == deff[di] {
                        let off = prof_sub_base + (10 + di) * N_PROFILES * 4;
                        acc.emit_to(self_shift, prof_mean, &mut sp_out[off..off + N_PROFILES * 4]);
                        em[di] = true;
                    }
                }
            }
        }
    }

    let prof_all_base = prof_sub_base + PER_SPACE_PROF_SUB;
    {
        let mut pw_num = [0.0f64; N_PROFILES];
        let mut pw_den = [0.0f64; N_PROFILES];
        let mut nw_num = [0.0f64; N_PROFILES];
        let mut nw_den = [0.0f64; N_PROFILES];
        let mut cov_sum = [0.0f64; N_PROFILES];
        let mut cov_cnt = [0u32; N_PROFILES];
        let all_sim_mean = st_arr[6].mean;

        let pos_end = sc.peers.partition_point(|&k| unpack_sim(k) > 0.0);
        let neg_start = pos_end + sc.peers[pos_end..].partition_point(|&k| unpack_sim(k) >= 0.0);

        for &key in &sc.peers[..pos_end] {
            let (s, j) = unpack_sim_idx(key);
            let sf = s as f64;
            let ds = sf - all_sim_mean;
            let ps = &prof_shift[j as usize];
            let pz = &prof_z[j as usize];
            for p in 0..N_PROFILES {
                let v = ps[p];
                if v.is_finite() {
                    pw_num[p] += sf * v;
                    pw_den[p] += sf;
                }
                let zv = pz[p];
                if zv.is_finite() {
                    cov_sum[p] += ds * (zv as f64);
                    cov_cnt[p] += 1;
                }
            }
        }
        for &key in &sc.peers[pos_end..neg_start] {
            let (s, j) = unpack_sim_idx(key);
            let ds = (s as f64) - all_sim_mean;
            let pz = &prof_z[j as usize];
            for p in 0..N_PROFILES {
                let zv = pz[p];
                if zv.is_finite() {
                    cov_sum[p] += ds * (zv as f64);
                    cov_cnt[p] += 1;
                }
            }
        }
        for &key in &sc.peers[neg_start..] {
            let (s, j) = unpack_sim_idx(key);
            let sf = s as f64;
            let w = -sf;
            let ds = sf - all_sim_mean;
            let ps = &prof_shift[j as usize];
            let pz = &prof_z[j as usize];
            for p in 0..N_PROFILES {
                let v = ps[p];
                if v.is_finite() {
                    nw_num[p] += w * v;
                    nw_den[p] += w;
                }
                let zv = pz[p];
                if zv.is_finite() {
                    cov_sum[p] += ds * (zv as f64);
                    cov_cnt[p] += 1;
                }
            }
        }
        for p in 0..N_PROFILES {
            let off = prof_all_base + p * 4;
            let posw_s = if pw_den[p] > 1e-12 {
                pw_num[p] / pw_den[p]
            } else {
                f64::NAN
            };
            let negw_s = if nw_den[p] > 1e-12 {
                nw_num[p] / nw_den[p]
            } else {
                f64::NAN
            };
            let posw = prof_mean[p] + posw_s;
            let sposw = if self_shift[p].is_finite() && posw_s.is_finite() {
                self_shift[p] - posw_s
            } else {
                f64::NAN
            };
            let covz = if cov_cnt[p] >= 3 {
                cov_sum[p] / (cov_cnt[p] as f64)
            } else {
                f64::NAN
            };
            let pmn = posw_s - negw_s;
            sp_out[off] = sanitize(posw);
            sp_out[off + 1] = sanitize(sposw);
            sp_out[off + 2] = sanitize(covz);
            sp_out[off + 3] = sanitize(pmn);
        }
    }

    let prof_sind_base = prof_all_base + PER_SPACE_PROF_ALL;
    {
        if sc.sind_peers.is_empty() {
            sp_out[prof_sind_base..prof_sind_base + PER_SPACE_PROF_SIND].fill(f32::NAN);
        } else {
            let max_s = unpack_sim(sc.sind_peers[0]) as f64;
            let mean_s = st_arr[10].mean;
            let mut w_num = [0.0f64; N_PROFILES];
            let mut w_den = [0.0f64; N_PROFILES];
            let mut icov = [0.0f64; N_PROFILES];
            let mut icnt = [0u32; N_PROFILES];
            for &key in &sc.sind_peers {
                let (s, j) = unpack_sim_idx(key);
                let sf = s as f64;
                let w = (3.0 * (sf - max_s)).exp();
                let ds = sf - mean_s;
                let ps = &prof_shift[j as usize];
                let pz = &prof_z[j as usize];
                for p in 0..N_PROFILES {
                    let v = ps[p];
                    if v.is_finite() {
                        w_num[p] += w * v;
                        w_den[p] += w;
                    }
                    let zv = pz[p];
                    if zv.is_finite() {
                        icov[p] += ds * (zv as f64);
                        icnt[p] += 1;
                    }
                }
            }
            for p in 0..N_PROFILES {
                let off = prof_sind_base + p * 3;
                let indw_s = if w_den[p] > 1e-12 {
                    w_num[p] / w_den[p]
                } else {
                    f64::NAN
                };
                let indw = prof_mean[p] + indw_s;
                let sindw = if self_shift[p].is_finite() && indw_s.is_finite() {
                    self_shift[p] - indw_s
                } else {
                    f64::NAN
                };
                let covz = if icnt[p] >= 3 {
                    icov[p] / (icnt[p] as f64)
                } else {
                    f64::NAN
                };
                sp_out[off] = sanitize(indw);
                sp_out[off + 1] = sanitize(sindw);
                sp_out[off + 2] = sanitize(covz);
            }
        }
    }

    let mut kcur = prof_sind_base + PER_SPACE_PROF_SIND;
    for &(_, ia, ib, add_for_loc) in &KDIFF_STRUCT_PAIRS {
        let sa = &st_arr[ia];
        let sb = &st_arr[ib];
        sp_out[kcur] = sanitize(if add_for_loc { sa.mean + sb.mean } else { sa.mean - sb.mean });
        sp_out[kcur + 1] = sanitize(sa.std - sb.std);
        sp_out[kcur + 2] = sanitize(if add_for_loc { sa.kth + sb.kth } else { sa.kth - sb.kth });
        sp_out[kcur + 3] = sanitize(sa.iqr - sb.iqr);
        kcur += 4;
    }

    for p in 0..N_CORE_PROFILES {
        for &(_, sub_a, sub_b) in &KDIFF_PROF_SUB_PAIRS {
            let oa = prof_sub_base + sub_a * N_PROFILES * 4 + p * 4;
            let ob = prof_sub_base + sub_b * N_PROFILES * 4 + p * 4;
            sp_out[kcur] = sanitize((sp_out[oa] as f64) - (sp_out[ob] as f64));
            sp_out[kcur + 1] = sanitize((sp_out[oa + 2] as f64) - (sp_out[ob + 2] as f64));
            kcur += 2;
        }
        let pm_k15 = sp_out[prof_sub_base + 1 * N_PROFILES * 4 + p * 4] as f64;
        let pm_k50 = sp_out[prof_sub_base + 2 * N_PROFILES * 4 + p * 4] as f64;
        let pm_b15 = sp_out[prof_sub_base + 6 * N_PROFILES * 4 + p * 4] as f64;
        let pm_b50 = sp_out[prof_sub_base + 7 * N_PROFILES * 4 + p * 4] as f64;
        let pm_d50 = sp_out[prof_sub_base + 11 * N_PROFILES * 4 + p * 4] as f64;
        let posw_all = sp_out[prof_all_base + p * 4] as f64;
        let indw_sind = sp_out[prof_sind_base + p * 3] as f64;

        sp_out[kcur] = sanitize(pm_k50 - posw_all);
        sp_out[kcur + 1] = sanitize(indw_sind - pm_d50);
        sp_out[kcur + 2] = sanitize(pm_k50 - pm_b50);
        sp_out[kcur + 3] = sanitize(pm_k15 - pm_b15);
        kcur += 4;
    }
    debug_assert_eq!(kcur, PER_SPACE_TOTAL);
}
