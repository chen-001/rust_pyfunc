use super::corpus::{CENTROID_SHORT, N_CENTROIDS, N_REAL_GENRES};
use std::collections::HashSet;

// ============================================================================
// 13 Sessions, 7 Streams, 82 (Session, Stream) Units
// ============================================================================

pub const N_SESSIONS: usize = 13;
pub const N_PRIMARY_STREAMS: usize = 6;
pub const N_ALL_STREAMS: usize = 7;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SessionTier {
    Full,   // full
    Core3,  // am, pm, mid_core
    Long4,  // am_mid, am_late, pm_mid, close42
    Short5, // open15, open30, pm_open30, close15, edge_oc
}

#[derive(Clone, Copy)]
pub struct SessionDef {
    #[allow(dead_code)]
    pub id: usize,
    pub name: &'static str,
    pub tier: SessionTier,
    pub want_w50: bool,
    // 1-second bin ranges inside counts_1s[0..14220]
    pub sec_r1: (usize, usize),
    pub sec_r2: Option<(usize, usize)>,
}

pub const SESS_FULL: usize = 0;
pub const SESS_AM: usize = 1;
pub const SESS_PM: usize = 2;
pub const SESS_MID_CORE: usize = 3;
pub const SESS_AM_MID: usize = 4;
pub const SESS_AM_LATE: usize = 5;
pub const SESS_PM_MID: usize = 6;
pub const SESS_CLOSE42: usize = 7;
pub const SESS_OPEN15: usize = 8;
pub const SESS_OPEN30: usize = 9;
pub const SESS_PM_OPEN30: usize = 10;
pub const SESS_CLOSE15: usize = 11;
pub const SESS_EDGE_OC: usize = 12;

pub const SESSIONS: [SessionDef; N_SESSIONS] = [
    SessionDef {
        id: SESS_FULL,
        name: "full",
        tier: SessionTier::Full,
        want_w50: true,
        sec_r1: (0, 14220),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_AM,
        name: "am",
        tier: SessionTier::Core3,
        want_w50: true,
        sec_r1: (0, 7200),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_PM,
        name: "pm",
        tier: SessionTier::Core3,
        want_w50: true,
        sec_r1: (7200, 14220),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_MID_CORE,
        name: "midcore",
        tier: SessionTier::Core3,
        want_w50: true,
        sec_r1: (1800, 12420),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_AM_MID,
        name: "ammid",
        tier: SessionTier::Long4,
        want_w50: true,
        sec_r1: (1800, 4500),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_AM_LATE,
        name: "amlate",
        tier: SessionTier::Long4,
        want_w50: true,
        sec_r1: (4500, 7200),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_PM_MID,
        name: "pmmid",
        tier: SessionTier::Long4,
        want_w50: true,
        sec_r1: (9000, 11700),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_CLOSE42,
        name: "close42",
        tier: SessionTier::Long4,
        want_w50: true,
        sec_r1: (11700, 14220),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_OPEN15,
        name: "open15",
        tier: SessionTier::Short5,
        want_w50: false,
        sec_r1: (0, 900),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_OPEN30,
        name: "open30",
        tier: SessionTier::Short5,
        want_w50: false,
        sec_r1: (0, 1800),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_PM_OPEN30,
        name: "pmopen30",
        tier: SessionTier::Short5,
        want_w50: false,
        sec_r1: (7200, 9000),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_CLOSE15,
        name: "close15",
        tier: SessionTier::Short5,
        want_w50: false,
        sec_r1: (13320, 14220),
        sec_r2: None,
    },
    SessionDef {
        id: SESS_EDGE_OC,
        name: "edgeoc",
        tier: SessionTier::Short5,
        want_w50: false,
        sec_r1: (0, 1800),
        sec_r2: Some((12420, 14220)),
    },
];

pub const STRM_ALL: usize = 0;
pub const STRM_BUY: usize = 1;
pub const STRM_SELL: usize = 2;
pub const STRM_BIG75: usize = 3;
pub const STRM_BIG90: usize = 4;
pub const STRM_PXCHG: usize = 5;
pub const STRM_ALL200: usize = 6;

pub const STREAM_NAMES: [&str; N_ALL_STREAMS] = [
    "all", "buy", "sell", "big75", "big90", "pxchg", "all200",
];

#[derive(Clone, Copy)]
pub struct UnitSpec {
    pub sess: usize,
    pub strm: usize,
    pub tier: SessionTier,
    pub want_w50: bool,
}

/// Returns all 82 active (session, stream) units in fixed canonical order:
/// 13 sessions x 6 primary streams (78) + 4 core sessions x all200 (4) = 82.
pub fn build_units() -> Vec<UnitSpec> {
    let mut out = Vec::with_capacity(82);
    for s in 0..N_SESSIONS {
        let sd = SESSIONS[s];
        let n_strm = match sd.tier {
            SessionTier::Full | SessionTier::Core3 => N_ALL_STREAMS,
            SessionTier::Long4 | SessionTier::Short5 => N_PRIMARY_STREAMS,
        };
        for st in 0..n_strm {
            out.push(UnitSpec {
                sess: s,
                strm: st,
                tier: sd.tier,
                want_w50: sd.want_w50,
            });
        }
    }
    assert_eq!(out.len(), 82);
    out
}

/// Fast lookup (sess, strm) -> index in units[0..82]
pub fn build_unit_index(units: &[UnitSpec]) -> [[Option<usize>; N_ALL_STREAMS]; N_SESSIONS] {
    let mut tbl = [[None; N_ALL_STREAMS]; N_SESSIONS];
    for (idx, u) in units.iter().enumerate() {
        tbl[u.sess][u.strm] = Some(idx);
    }
    tbl
}

// ============================================================================
// Profile Kinds for Module 1 (Centroid Matching)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ProfKind {
    Med10Jsd,
    Med10Cos,
    Med10L1,
    Med10W1,
    Med10Zcos,
    W10Jsd,
    W10Cos,
    W10L1,
    W10W1,
    W3Jsd,
    W5Jsd,
    W20Jsd,
    W50Jsd,
    RawJsd,
    RawW1,
    M27Jsd,
    M27L1,
    M27Zcos,
    M9Jsd,
    Sp16Jsd,
    Sp16W1,
    Sp8Jsd,
    AcfL1,
    Ms8Rbf,
    CompV2,
    ZcompV2,
}

impl ProfKind {
    pub fn prefix(self) -> &'static str {
        match self {
            ProfKind::Med10Jsd => "m1_med10_jsd",
            ProfKind::Med10Cos => "m1_med10_cos",
            ProfKind::Med10L1 => "m1_med10_l1",
            ProfKind::Med10W1 => "m1_med10_w1",
            ProfKind::Med10Zcos => "m1_med10_zcos",
            ProfKind::W10Jsd => "m1_w10_jsd",
            ProfKind::W10Cos => "m1_w10_cos",
            ProfKind::W10L1 => "m1_w10_l1",
            ProfKind::W10W1 => "m1_w10_w1",
            ProfKind::W3Jsd => "m1_w3_jsd",
            ProfKind::W5Jsd => "m1_w5_jsd",
            ProfKind::W20Jsd => "m1_w20_jsd",
            ProfKind::W50Jsd => "m1_w50_jsd",
            ProfKind::RawJsd => "m1_raw_jsd",
            ProfKind::RawW1 => "m1_raw_w1",
            ProfKind::M27Jsd => "m1_m27_jsd",
            ProfKind::M27L1 => "m1_m27_l1",
            ProfKind::M27Zcos => "m1_m27_zcos",
            ProfKind::M9Jsd => "m1_m9_jsd",
            ProfKind::Sp16Jsd => "m1_sp16_jsd",
            ProfKind::Sp16W1 => "m1_sp16_w1",
            ProfKind::Sp8Jsd => "m1_sp8_jsd",
            ProfKind::AcfL1 => "m1_acf_l1",
            ProfKind::Ms8Rbf => "m1_ms8_rbf",
            ProfKind::CompV2 => "m1_comp",
            ProfKind::ZcompV2 => "m1_zcomp",
        }
    }
}

// 26 profiles on Full x 7 streams
pub const PROFILES_FULL: &[ProfKind] = &[
    ProfKind::Med10Jsd,
    ProfKind::Med10Cos,
    ProfKind::Med10L1,
    ProfKind::Med10W1,
    ProfKind::Med10Zcos,
    ProfKind::W10Jsd,
    ProfKind::W10Cos,
    ProfKind::W10L1,
    ProfKind::W10W1,
    ProfKind::W3Jsd,
    ProfKind::W5Jsd,
    ProfKind::W20Jsd,
    ProfKind::W50Jsd,
    ProfKind::RawJsd,
    ProfKind::RawW1,
    ProfKind::M27Jsd,
    ProfKind::M27L1,
    ProfKind::M27Zcos,
    ProfKind::M9Jsd,
    ProfKind::Sp16Jsd,
    ProfKind::Sp16W1,
    ProfKind::Sp8Jsd,
    ProfKind::AcfL1,
    ProfKind::Ms8Rbf,
    ProfKind::CompV2,
    ProfKind::ZcompV2,
];

// 18 profiles on Core3 (am, pm, mid_core) x 7 streams
pub const PROFILES_CORE3: &[ProfKind] = &[
    ProfKind::Med10Jsd,
    ProfKind::Med10Cos,
    ProfKind::Med10L1,
    ProfKind::Med10W1,
    ProfKind::W10Jsd,
    ProfKind::W10W1,
    ProfKind::W3Jsd,
    ProfKind::W5Jsd,
    ProfKind::W20Jsd,
    ProfKind::W50Jsd,
    ProfKind::RawJsd,
    ProfKind::M27Jsd,
    ProfKind::M9Jsd,
    ProfKind::Sp16Jsd,
    ProfKind::AcfL1,
    ProfKind::Ms8Rbf,
    ProfKind::CompV2,
    ProfKind::ZcompV2,
];

// 10 profiles on Long4 (am_mid, am_late, pm_mid, close42) x 6 streams
pub const PROFILES_LONG4: &[ProfKind] = &[
    ProfKind::Med10Jsd,
    ProfKind::Med10W1,
    ProfKind::W10Jsd,
    ProfKind::W3Jsd,
    ProfKind::W20Jsd,
    ProfKind::W50Jsd,
    ProfKind::M27Jsd,
    ProfKind::Sp16Jsd,
    ProfKind::CompV2,
    ProfKind::ZcompV2,
];

// 7 profiles on Short5 (open15, open30, pm_open30, close15, edge_oc) x 6 streams
pub const PROFILES_SHORT5: &[ProfKind] = &[
    ProfKind::Med10Jsd,
    ProfKind::Med10W1,
    ProfKind::W10Jsd,
    ProfKind::W3Jsd,
    ProfKind::M27Jsd,
    ProfKind::CompV2,
    ProfKind::ZcompV2,
];

pub fn profiles_for_tier(tier: SessionTier) -> &'static [ProfKind] {
    match tier {
        SessionTier::Full => PROFILES_FULL,
        SessionTier::Core3 => PROFILES_CORE3,
        SessionTier::Long4 => PROFILES_LONG4,
        SessionTier::Short5 => PROFILES_SHORT5,
    }
}

// ============================================================================
// Module 2 specs: Preferences, Hedges, Beauty Net, 32-Piece Aggs
// ============================================================================

pub const HEDGE_PAIRS: [(&str, usize, usize); 6] = [
    ("rom_bar", 2, 0), // romantic - baroque
    ("chn_grv", 4, 3), // chinese - groove
    ("cho_jig", 6, 7), // chorale - jig
    ("mar_cls", 5, 1), // march - classical
    ("rom_mar", 2, 5), // romantic - march
    ("bar_cho", 0, 6), // baroque - chorale
];

pub const BEAUTY_NAMES: [&str; 6] = [
    "realmean", "vsmet", "vspoi", "vsbrs", "vsp3s", "netmax",
];

pub const P32_STAT_NAMES: [&str; 7] = [
    "mean", "std", "max", "min", "top3", "margin", "gent",
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum M2Repr {
    Comp,
    Zcomp,
    Med10Jsd,
    M27Jsd,
    Med10W1,
    W10Jsd,
    Sp16Jsd,
    AcfL1,
}

impl M2Repr {
    pub fn tag(self) -> &'static str {
        match self {
            M2Repr::Comp => "comp",
            M2Repr::Zcomp => "zcomp",
            M2Repr::Med10Jsd => "med10j",
            M2Repr::M27Jsd => "m27j",
            M2Repr::Med10W1 => "med10w",
            M2Repr::W10Jsd => "w10j",
            M2Repr::Sp16Jsd => "sp16j",
            M2Repr::AcfL1 => "acfl1",
        }
    }
}

pub const PREF_REPRS_CORE: &[M2Repr] = &[
    M2Repr::Comp,
    M2Repr::Zcomp,
    M2Repr::Med10Jsd,
    M2Repr::M27Jsd,
];
pub const PREF_REPRS_OTHER: &[M2Repr] = &[M2Repr::Comp, M2Repr::Med10Jsd];

pub const HEDGE_REPRS_CORE: &[M2Repr] = &[M2Repr::Comp, M2Repr::Zcomp, M2Repr::Med10Jsd];
pub const HEDGE_REPRS_OTHER: &[M2Repr] = &[M2Repr::Comp];

pub const BEAUTY_REPRS_CORE: &[M2Repr] = &[
    M2Repr::Comp,
    M2Repr::Zcomp,
    M2Repr::Med10Jsd,
    M2Repr::M27Jsd,
];
pub const BEAUTY_REPRS_OTHER: &[M2Repr] = &[M2Repr::Comp];

pub const P32_REPRS_FULL: &[M2Repr] = &[
    M2Repr::Med10Jsd,
    M2Repr::Med10W1,
    M2Repr::M27Jsd,
    M2Repr::Comp,
    M2Repr::W10Jsd,
    M2Repr::Sp16Jsd,
    M2Repr::AcfL1,
];
pub const P32_REPRS_CORE3: &[M2Repr] = &[
    M2Repr::Med10Jsd,
    M2Repr::Med10W1,
    M2Repr::M27Jsd,
    M2Repr::Comp,
];
pub const P32_REPRS_OTHER: &[M2Repr] = &[M2Repr::Comp];

// ============================================================================
// Module 3: Native Microstructure Scalars
// ============================================================================

pub const NATIVE_SCALAR_NAMES: [&str; 18] = [
    "npvi",
    "smooth_pvi",
    "rhythm_ent",
    "cv_dt",
    "spec_slope",
    "slope_low",
    "slope_high",
    "spec_flat",
    "slope_curv",
    "spec_low_rat",
    "med10_pvi",
    "med10_ent",
    "w3_pvi",
    "w20_pvi",
    "raw_ent",
    "m27_ent",
    "acf1",
    "log_cnt",
];

pub const SESS_EXTRA_NAMES: [&str; 5] = [
    "fano1s",
    "buy_share",
    "big75_amt_sh",
    "big90_amt_sh",
    "pxchg_share",
];

// ============================================================================
// Module 4: 4 Cross-Session Drifts
// ============================================================================

#[derive(Clone, Copy)]
pub struct DriftPair {
    pub prefix: &'static str,
    pub sess_b: usize,
    pub sess_a: usize,
}

pub const DRIFT_PAIRS: [DriftPair; 4] = [
    DriftPair {
        prefix: "m4_dpmam",
        sess_b: SESS_PM,
        sess_a: SESS_AM,
    },
    DriftPair {
        prefix: "m4_dclop",
        sess_b: SESS_CLOSE42,
        sess_a: SESS_OPEN30,
    },
    DriftPair {
        prefix: "m4_dmidoc",
        sess_b: SESS_MID_CORE,
        sess_a: SESS_EDGE_OC,
    },
    DriftPair {
        prefix: "m4_dcl15op15",
        sess_b: SESS_CLOSE15,
        sess_a: SESS_OPEN15,
    },
];

pub const DRIFT_BEAUTY_IDXS: [usize; 4] = [0, 1, 3, 5]; // realmean, vsmet, vsbrs, netmax
pub const DRIFT_NATIVE_IDXS: [usize; 6] = [0, 1, 10, 2, 4, 17]; // npvi, smooth_pvi, med10_pvi, rhythm_ent, spec_slope, log_cnt

// ============================================================================
// Module 5: Direction, Accent, Window & Merge-Window Differentials
// ============================================================================

#[derive(Clone, Copy)]
pub struct StreamDiffSpec {
    pub prefix: &'static str,
    pub strm_b: usize,
    pub strm_a: usize,
}

pub const STREAM_DIFFS: [StreamDiffSpec; 4] = [
    StreamDiffSpec {
        prefix: "m5_sbs",
        strm_b: STRM_BUY,
        strm_a: STRM_SELL,
    },
    StreamDiffSpec {
        prefix: "m5_sb75",
        strm_b: STRM_BIG75,
        strm_a: STRM_ALL,
    },
    StreamDiffSpec {
        prefix: "m5_sb90",
        strm_b: STRM_BIG90,
        strm_a: STRM_ALL,
    },
    StreamDiffSpec {
        prefix: "m5_spx",
        strm_b: STRM_PXCHG,
        strm_a: STRM_ALL,
    },
];

/// Determines which units emit smoothing-window diffs (med10-w10, w20-w3, and w50-w3 if long).
/// Core4 x 6 primary streams (24) + Long4 x {all, big75} (8) + Short5 x {all, big75} (10) = 42 units.
pub fn unit_has_win_diff(u: UnitSpec) -> bool {
    if u.strm == STRM_ALL200 {
        return false;
    }
    match u.tier {
        SessionTier::Full | SessionTier::Core3 => true,
        SessionTier::Long4 | SessionTier::Short5 => u.strm == STRM_ALL || u.strm == STRM_BIG75,
    }
}

pub fn unit_has_w50_diff(u: UnitSpec) -> bool {
    u.want_w50 && unit_has_win_diff(u)
}

// ============================================================================
// Curated Core Tagging for Module 6 (3-Scale Cross-Sectional Z-Score)
// Target: ~2,827 base columns -> 3 x 2,827 = 8,481 CS columns
// ============================================================================

pub fn cs_tag_m1(u: UnitSpec, pk: ProfKind) -> bool {
    match u.tier {
        SessionTier::Full => matches!(
            pk,
            ProfKind::CompV2
                | ProfKind::ZcompV2
                | ProfKind::Med10Jsd
                | ProfKind::Med10W1
                | ProfKind::M27Jsd
                | ProfKind::Sp16Jsd
        ),
        SessionTier::Core3 => {
            matches!(u.strm, STRM_ALL | STRM_BUY | STRM_SELL | STRM_BIG75)
                && matches!(pk, ProfKind::CompV2 | ProfKind::Med10Jsd)
        }
        SessionTier::Long4 => {
            u.sess == SESS_CLOSE42
                && matches!(u.strm, STRM_ALL | STRM_BIG75)
                && pk == ProfKind::CompV2
        }
        SessionTier::Short5 => {
            matches!(
                u.sess,
                SESS_OPEN15 | SESS_OPEN30 | SESS_CLOSE15 | SESS_EDGE_OC
            ) && matches!(u.strm, STRM_ALL | STRM_BIG75)
                && pk == ProfKind::CompV2
        }
    }
}

pub fn cs_tag_m2_pref(u: UnitSpec, r: M2Repr) -> bool {
    matches!(u.tier, SessionTier::Full | SessionTier::Core3)
        && u.strm < N_PRIMARY_STREAMS
        && matches!(r, M2Repr::Comp | M2Repr::Med10Jsd)
}

pub fn cs_tag_m2_hedge(u: UnitSpec, r: M2Repr) -> bool {
    matches!(u.tier, SessionTier::Full | SessionTier::Core3)
        && u.strm < N_PRIMARY_STREAMS
        && r == M2Repr::Comp
}

pub fn cs_tag_m2_beauty(u: UnitSpec, r: M2Repr) -> bool {
    matches!(u.tier, SessionTier::Full | SessionTier::Core3)
        && u.strm < N_PRIMARY_STREAMS
        && matches!(r, M2Repr::Comp | M2Repr::Med10Jsd)
}

pub fn cs_tag_m2_p32(u: UnitSpec, r: M2Repr) -> bool {
    matches!(u.tier, SessionTier::Full | SessionTier::Core3)
        && matches!(u.strm, STRM_ALL | STRM_BUY | STRM_SELL | STRM_BIG75)
        && matches!(r, M2Repr::Comp | M2Repr::Med10Jsd)
}

pub fn cs_tag_m3_native(u: UnitSpec) -> bool {
    matches!(u.tier, SessionTier::Full | SessionTier::Core3)
        && matches!(u.strm, STRM_ALL | STRM_BUY | STRM_SELL | STRM_BIG75)
}

pub fn cs_tag_m4_drift(strm: usize) -> bool {
    strm == STRM_ALL || strm == STRM_BIG75
}

pub fn cs_tag_m5_sdiff(sess: usize) -> bool {
    sess == SESS_FULL || sess == SESS_AM || sess == SESS_PM
}

pub fn cs_tag_m5_wdiff(u: UnitSpec) -> bool {
    u.sess == SESS_FULL && (u.strm == STRM_ALL || u.strm == STRM_BIG75)
}

// ============================================================================
// Single-Source-of-Truth FactorSchema
// ============================================================================

pub struct FactorSchema {
    pub units: Vec<UnitSpec>,
    pub unit_idx: [[Option<usize>; N_ALL_STREAMS]; N_SESSIONS],
    pub names: Vec<String>,
    pub n_base: usize,
    pub cs_src_indices: Vec<usize>,
    pub n_total: usize,
}

pub fn build_schema() -> FactorSchema {
    let units = build_units();
    let unit_idx = build_unit_index(&units);

    let mut names: Vec<String> = Vec::with_capacity(32_000);
    let mut cs_src_indices: Vec<usize> = Vec::with_capacity(3_000);

    let mut add = |name: String, tag_cs: bool| {
        let idx = names.len();
        names.push(name);
        if tag_cs {
            cs_src_indices.push(idx);
        }
    };

    // ---- Module 1: Multi-Scale Centroid Matching ----
    for &u in &units {
        let sname = SESSIONS[u.sess].name;
        let tname = STREAM_NAMES[u.strm];
        for &pk in profiles_for_tier(u.tier) {
            let tag = cs_tag_m1(u, pk);
            let pfx = pk.prefix();
            for c in 0..N_CENTROIDS {
                add(format!("{pfx}_{sname}_{tname}_{}", CENTROID_SHORT[c]), tag);
            }
        }
    }

    // ---- Module 2: Preferences, Hedges, Beauty Net, 32-Piece Aggregations ----
    for &u in &units {
        let sname = SESSIONS[u.sess].name;
        let tname = STREAM_NAMES[u.strm];
        let is_core = matches!(u.tier, SessionTier::Full | SessionTier::Core3);

        // 2a. 8 de-baselined preferences
        let pref_reprs = if is_core {
            PREF_REPRS_CORE
        } else {
            PREF_REPRS_OTHER
        };
        for &r in pref_reprs {
            let tag = cs_tag_m2_pref(u, r);
            for g in 0..N_REAL_GENRES {
                add(
                    format!("m2_pref_{}_{sname}_{tname}_{}", r.tag(), CENTROID_SHORT[g]),
                    tag,
                );
            }
        }

        // 2b. 6 genre hedges
        let hedge_reprs = if is_core {
            HEDGE_REPRS_CORE
        } else {
            HEDGE_REPRS_OTHER
        };
        for &r in hedge_reprs {
            let tag = cs_tag_m2_hedge(u, r);
            for &(hname, _, _) in &HEDGE_PAIRS {
                add(format!("m2_hedge_{}_{sname}_{tname}_{hname}", r.tag()), tag);
            }
        }

        // 2c. 6 beauty net scores
        let beauty_reprs = if is_core {
            BEAUTY_REPRS_CORE
        } else {
            BEAUTY_REPRS_OTHER
        };
        for &r in beauty_reprs {
            let tag = cs_tag_m2_beauty(u, r);
            for &bname in &BEAUTY_NAMES {
                add(format!("m2_beauty_{}_{sname}_{tname}_{bname}", r.tag()), tag);
            }
        }

        // 2d. 32 real pieces 7-stat aggregations
        let p32_reprs = match u.tier {
            SessionTier::Full => P32_REPRS_FULL,
            SessionTier::Core3 => P32_REPRS_CORE3,
            SessionTier::Long4 | SessionTier::Short5 => P32_REPRS_OTHER,
        };
        for &r in p32_reprs {
            let tag = cs_tag_m2_p32(u, r);
            for &stname in &P32_STAT_NAMES {
                add(format!("m2_p32_{}_{sname}_{tname}_{stname}", r.tag()), tag);
            }
        }
    }

    // ---- Module 3: Native Microstructure & Rhythm Scalars ----
    for &u in &units {
        let sname = SESSIONS[u.sess].name;
        let tname = STREAM_NAMES[u.strm];
        let tag = cs_tag_m3_native(u);
        for &sc in &NATIVE_SCALAR_NAMES {
            add(format!("m3_native_{sname}_{tname}_{sc}"), tag);
        }
        if u.want_w50 {
            add(format!("m3_native_{sname}_{tname}_w50_pvi"), false);
            add(format!("m3_native_{sname}_{tname}_w50_ent"), false);
        }
    }
    for s in 0..N_SESSIONS {
        let sname = SESSIONS[s].name;
        for &ename in &SESS_EXTRA_NAMES {
            add(format!("m3_sess_{sname}_{ename}"), true);
        }
    }

    // ---- Module 4: 4 Cross-Session Drifts ----
    for dp in &DRIFT_PAIRS {
        for strm in 0..N_PRIMARY_STREAMS {
            let tname = STREAM_NAMES[strm];
            let tag = cs_tag_m4_drift(strm);
            for c in 0..N_CENTROIDS {
                add(format!("{}_{tname}_comp_{}", dp.prefix, CENTROID_SHORT[c]), tag);
            }
            for c in 0..N_CENTROIDS {
                add(
                    format!("{}_{tname}_med10j_{}", dp.prefix, CENTROID_SHORT[c]),
                    false,
                );
            }
            for g in 0..N_REAL_GENRES {
                add(
                    format!("{}_{tname}_pref_{}", dp.prefix, CENTROID_SHORT[g]),
                    tag,
                );
            }
            for &bi in &DRIFT_BEAUTY_IDXS {
                add(
                    format!("{}_{tname}_bty_{}", dp.prefix, BEAUTY_NAMES[bi]),
                    tag,
                );
            }
            for &ni in &DRIFT_NATIVE_IDXS {
                add(
                    format!("{}_{tname}_{}", dp.prefix, NATIVE_SCALAR_NAMES[ni]),
                    tag,
                );
            }
        }
        add(format!("{}_all_fano1s", dp.prefix), true);
    }

    // ---- Module 5: Direction, Accent, Window & Merge-Window Differentials ----
    // 5a. Stream diffs across all 13 sessions
    for s in 0..N_SESSIONS {
        let sname = SESSIONS[s].name;
        let tag_s = cs_tag_m5_sdiff(s);
        for sd in &STREAM_DIFFS {
            for c in 0..N_CENTROIDS {
                add(
                    format!("{}_{sname}_comp_{}", sd.prefix, CENTROID_SHORT[c]),
                    tag_s,
                );
            }
            for g in 0..N_REAL_GENRES {
                add(
                    format!("{}_{sname}_pref_{}", sd.prefix, CENTROID_SHORT[g]),
                    false,
                );
            }
            add(format!("{}_{sname}_bty_netmax", sd.prefix), tag_s);
            add(format!("{}_{sname}_npvi", sd.prefix), tag_s);
            add(format!("{}_{sname}_med10_pvi", sd.prefix), tag_s);
            add(format!("{}_{sname}_rhythm_ent", sd.prefix), tag_s);
        }
    }

    // 5b. Smoothing-window diffs: med10 - w10, w20 - w3, w50 - w3
    for &u in &units {
        if !unit_has_win_diff(u) {
            continue;
        }
        let sname = SESSIONS[u.sess].name;
        let tname = STREAM_NAMES[u.strm];
        let tag_w = cs_tag_m5_wdiff(u);
        for c in 0..N_CENTROIDS {
            add(
                format!("m5_wmed10_{sname}_{tname}_{}", CENTROID_SHORT[c]),
                tag_w,
            );
        }
        for c in 0..N_CENTROIDS {
            add(
                format!("m5_w20m3_{sname}_{tname}_{}", CENTROID_SHORT[c]),
                tag_w,
            );
        }
        if unit_has_w50_diff(u) {
            for c in 0..N_CENTROIDS {
                add(
                    format!("m5_w50m3_{sname}_{tname}_{}", CENTROID_SHORT[c]),
                    tag_w,
                );
            }
        }
    }

    // 5c. Merge-window diffs (all200 - all) on Core4
    for s in [SESS_FULL, SESS_AM, SESS_PM, SESS_MID_CORE] {
        let sname = SESSIONS[s].name;
        let tag_m = s == SESS_FULL;
        for c in 0..N_CENTROIDS {
            add(format!("m5_m200_{sname}_med10j_{}", CENTROID_SHORT[c]), false);
        }
        for c in 0..N_CENTROIDS {
            add(format!("m5_m200_{sname}_w10j_{}", CENTROID_SHORT[c]), false);
        }
        for c in 0..N_CENTROIDS {
            add(format!("m5_m200_{sname}_comp_{}", CENTROID_SHORT[c]), tag_m);
        }
        for &ni in &DRIFT_NATIVE_IDXS {
            add(format!("m5_m200_{sname}_{}", NATIVE_SCALAR_NAMES[ni]), tag_m);
        }
    }

    let n_base = names.len();

    // ---- Module 6: 3 Cross-Sectional Standardizations (mkt, ind, liq5) ----
    let cs_orig_names: Vec<String> = cs_src_indices.iter().map(|&i| names[i].clone()).collect();
    for orig in &cs_orig_names {
        names.push(format!("m6_mkt_{orig}"));
    }
    for orig in &cs_orig_names {
        names.push(format!("m6_ind_{orig}"));
    }
    for orig in &cs_orig_names {
        names.push(format!("m6_liq5_{orig}"));
    }

    let n_total = names.len();

    // Assert zero duplicate factor names at construction time
    let mut uniq = HashSet::with_capacity(n_total);
    for nm in &names {
        assert!(uniq.insert(nm.as_str()), "重复因子名: {nm}");
    }

    FactorSchema {
        units,
        unit_idx,
        names,
        n_base,
        cs_src_indices,
        n_total,
    }
}
