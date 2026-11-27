//! 霍夫曼系列四：搭树“抱团解剖学”与临界台阶突变（凝聚轨迹、多空混绑与翻转敏感度系列）。
//! 由沙箱 `sandbox_huff4_merge` 极限压速版无损同步（37,044 列），与沙箱逐位一致（bit-exact）。
//! 仅依赖当日逐笔成交与十档盘口数据（不依赖撤单记录，不依赖历史交易日，不读日频 h5）。
//!
//! 关键工程设计：
//! 1. 统一委托 `crate::fast_csv_reader::{with_transaction_csv_lines, with_market_csv_lines}` 做 256 KiB 分块流式读取
//!    （自带 `POSIX_FADV_SEQUENTIAL` + `memchr` + `POSIX_FADV_DONTNEED` 页缓存释放），零整文件堆分配；
//! 2. LPT 按文件大小降序动态调度 + 每线程连续 `WorkerArena` slab + `StockTlsScratch` 堆化复用，确保 worker 2MB 栈绝对安全；
//! 3. `evaluate_tree_traj10` 双队列 O(K) 单趟滚动轨迹求值 + `build_huffman_codes_only<NEED_MASK>` 两队列 O(K) 微扰建树；
//! 4. Stage 3a 84 路并行 + Stage 3b SoA 向量化 OLS + Stage 4 并行 16×16 分块转置直出 `Vec<f32>`。

pub mod reader;

use crate::features_core::{extract_features_col_major_f32, with_tls_scratch};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

// ============================================================================
// Pure byte-level Level2 CSV field parsers (zero I/O, bit-exact with fast_csv_reader.rs)
// ============================================================================
mod streaming_l2 {
    const AFTERNOON_START_SEC: i64 = 13 * 3600;
    const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60;
    const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60;
    const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60;
    const SHIFT_US: i64 = 90 * 60 * 1_000_000;
    const OFFSET_US: i64 = 8 * 3600 * 1_000_000;

    const POW10: [f64; 16] = [
        1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];

    #[inline(always)]
    fn normalize_symbol_digits(bytes: &[u8]) -> Option<&[u8]> {
        let mut s = bytes;
        while let [b' ', rest @ ..] = s {
            s = rest;
        }
        while let [rest @ .., b' '] = s {
            s = rest;
        }
        if let Some(dot) = s.iter().position(|&b| b == b'.') {
            if !s[dot + 1..].iter().all(|&b| b == b'0') {
                return None;
            }
            s = &s[..dot];
        }
        if s.is_empty() || !s.iter().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let first_nonzero = s.iter().position(|&b| b != b'0').unwrap_or(s.len() - 1);
        Some(&s[first_nonzero..])
    }

    #[inline(always)]
    pub fn symbol_matches(field: &[u8], code_bytes: &[u8], code_norm: Option<&[u8]>) -> bool {
        if field == code_bytes {
            return true;
        }
        match (normalize_symbol_digits(field), code_norm) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    }

    #[inline(always)]
    pub fn norm_code(code_bytes: &[u8]) -> Option<&[u8]> {
        normalize_symbol_digits(code_bytes)
    }

    #[inline(always)]
    pub fn parse_i64_fast(bytes: &[u8]) -> i64 {
        let len = bytes.len();
        if len == 0 {
            return 0;
        }
        let mut i = 0usize;
        while i < len && bytes[i] == b' ' {
            i += 1;
        }
        let mut neg = false;
        if i < len && (bytes[i] == b'-' || bytes[i] == b'+') {
            neg = bytes[i] == b'-';
            i += 1;
        }
        let mut val: i64 = 0;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            val = val * 10 + d as i64;
            i += 1;
        }
        if neg {
            -val
        } else {
            val
        }
    }

    #[cold]
    fn parse_f64_slow(bytes: &[u8]) -> f64 {
        let mut has_dot = false;
        let mut has_exp = false;
        let mut all_digits = true;
        for (i, &c) in bytes.iter().enumerate() {
            if c == b'.' {
                has_dot = true;
                continue;
            }
            if c == b'e' || c == b'E' {
                has_exp = true;
                continue;
            }
            if c == b'-' || c == b'+' {
                if i != 0 && bytes[i - 1] != b'e' && bytes[i - 1] != b'E' {
                    all_digits = false;
                    break;
                }
                continue;
            }
            if !c.is_ascii_digit() {
                all_digits = false;
                break;
            }
        }
        if all_digits && !has_exp {
            if !has_dot {
                return parse_i64_fast(bytes) as f64;
            }
            let mut i = 0;
            let mut neg = false;
            if i < bytes.len() && bytes[i] == b'-' {
                neg = true;
                i += 1;
            } else if i < bytes.len() && bytes[i] == b'+' {
                i += 1;
            }
            let mut int_part = 0.0f64;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                int_part = int_part * 10.0 + (bytes[i] - b'0') as f64;
                i += 1;
            }
            let mut frac = 0.0f64;
            let mut scale = 1.0f64;
            if i < bytes.len() && bytes[i] == b'.' {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    frac = frac * 10.0 + (bytes[i] - b'0') as f64;
                    scale *= 10.0;
                    i += 1;
                }
            }
            let r = int_part + frac / scale;
            return if neg { -r } else { r };
        }
        std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(f64::NAN)
    }

    /// Single-pass bit-exact f64 parser matching fast_csv_reader::parse_f64_fast.
    #[inline(always)]
    pub fn parse_f64_onepass(bytes: &[u8]) -> f64 {
        let len = bytes.len();
        if len == 0 {
            return 0.0;
        }
        let mut i = 0usize;
        let b0 = bytes[0];
        let neg = b0 == b'-';
        if neg || b0 == b'+' {
            i = 1;
        }
        let mut int_u: u64 = 0;
        let start_int = i;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            int_u = int_u * 10 + d as u64;
            i += 1;
        }
        let n_int = i - start_int;
        if i == len && n_int <= 15 {
            if n_int == 0 {
                return 0.0;
            }
            let v = int_u as f64;
            return if neg { -v } else { v };
        }
        if i < len && bytes[i] == b'.' && n_int <= 15 {
            i += 1;
            let mut frac_u: u64 = 0;
            let start_frac = i;
            while i < len {
                let d = bytes[i].wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                frac_u = frac_u * 10 + d as u64;
                i += 1;
            }
            let n_frac = i - start_frac;
            if i == len && n_frac <= 15 {
                let mut v = if n_frac == 0 || frac_u == 0 {
                    int_u as f64
                } else {
                    (int_u as f64) + (frac_u as f64) / POW10[n_frac]
                };
                if neg {
                    v = -v;
                }
                return v;
            }
        }
        parse_f64_slow(bytes)
    }

    /// Scan next comma-separated field starting at `*pos` and advance `*pos` past comma (or to `len`).
    #[inline(always)]
    pub fn next_field<'a>(line: &'a [u8], pos: &mut usize) -> &'a [u8] {
        let len = line.len();
        let start = *pos;
        if start >= len {
            return &[];
        }
        let mut i = start;
        while i < len && line[i] != b',' {
            i += 1;
        }
        *pos = if i < len { i + 1 } else { len };
        &line[start..i]
    }

    /// Fast-path 16-digit exchtime field parser: only advances `*pos` by 17 if all 16 bytes are ASCII digits followed by `,`.
    #[inline(always)]
    pub fn next_exchtime_fast(line: &[u8], pos: &mut usize) -> i64 {
        let p = *pos;
        if p + 16 < line.len() && line[p + 16] == b',' {
            let a: &[u8; 8] = line[p..p + 8].try_into().unwrap();
            let b: &[u8; 8] = line[p + 8..p + 16].try_into().unwrap();
            if let (Some(hi), Some(lo)) = (parse_8_digits_swar(a), parse_8_digits_swar(b)) {
                *pos = p + 17;
                return (hi * 100_000_000 + lo) as i64;
            }
        }
        let f = next_field(line, pos);
        parse_i64_fast(f)
    }

    /// Skip `count` comma-separated fields starting at `*pos`.
    #[inline(always)]
    pub fn skip_fields(line: &[u8], pos: &mut usize, count: usize) {
        let len = line.len();
        let mut i = *pos;
        let mut rem = count;
        while rem > 0 && i < len {
            if line[i] == b',' {
                rem -= 1;
            }
            i += 1;
        }
        *pos = i;
    }

    #[inline(always)]
    pub fn parse_8_digits_swar(chunk: &[u8; 8]) -> Option<u64> {
        let val = u64::from_le_bytes(*chunk);
        let lo = val.wrapping_sub(0x3030_3030_3030_3030);
        let hi = val.wrapping_add(0x4646_4646_4646_4646);
        if ((lo | hi) & 0x8080_8080_8080_8080) != 0 {
            return None;
        }
        let v = (lo * 10 + (lo >> 8)) & 0x00ff_00ff_00ff_00ff;
        let v = (v * 100 + (v >> 16)) & 0x0000_ffff_0000_ffff;
        let v = (v * 10000 + (v >> 32)) & 0x0000_0000_ffff_ffff;
        Some(v)
    }

    #[derive(Default)]
    pub struct TimeWindowCache {
        initialized: bool,
        day_lo: i64,
        day_hi: i64,
        am_lo: i64,
        am_hi: i64,
        pm_lo: i64,
        pm_hi: i64,
    }

    impl TimeWindowCache {
        #[inline(always)]
        pub fn adjust(&mut self, exchtime_us: i64) -> Option<i64> {
            if exchtime_us == 0 {
                return None;
            }
            if !self.initialized && exchtime_us > 0 {
                let day_start_us =
                    ((exchtime_us + OFFSET_US).div_euclid(86_400_000_000)) * 86_400_000_000
                        - OFFSET_US;
                self.day_lo = day_start_us;
                self.day_hi = day_start_us + 86_400_000_000;
                self.am_lo = day_start_us + MORNING_START_SEC * 1_000_000;
                self.am_hi = day_start_us + (MORNING_END_SEC + 1) * 1_000_000;
                self.pm_lo = day_start_us + AFTERNOON_START_SEC * 1_000_000;
                self.pm_hi = day_start_us + (AFTERNOON_END_SEC + 1) * 1_000_000;
                self.initialized = true;
            }
            if self.initialized && exchtime_us >= self.day_lo && exchtime_us < self.day_hi {
                if exchtime_us >= self.am_lo && exchtime_us < self.am_hi {
                    return Some(exchtime_us + OFFSET_US);
                }
                if exchtime_us >= self.pm_lo && exchtime_us < self.pm_hi {
                    return Some(exchtime_us + (OFFSET_US - SHIFT_US));
                }
                return None;
            }
            adjust_exchtime_us(exchtime_us)
        }
    }

    /// Fast-path match for `symbol,datetime,date,` prefix; returns byte offset of `time` column (col 3).
    #[inline(always)]
    pub fn match_prefix_to_col3(
        line: &[u8],
        code_bytes: &[u8],
        code_norm: Option<&[u8]>,
        date: i64,
        date_bytes: &[u8],
    ) -> Option<usize> {
        let len = line.len();
        if code_bytes.len() == 6
            && date_bytes.len() == 8
            && len > 40
            && &line[0..6] == code_bytes
            && line[6] == b','
        {
            if line[30] == b',' && &line[31..39] == date_bytes && line[39] == b',' {
                return Some(40);
            }
            if line[26] == b',' && &line[27..35] == date_bytes && line[35] == b',' {
                return Some(36);
            }
        }
        let mut pos = 0usize;
        let f0 = next_field(line, &mut pos);
        if !symbol_matches(f0, code_bytes, code_norm) {
            return None;
        }
        skip_fields(line, &mut pos, 1);
        let f2 = next_field(line, &mut pos);
        if f2 != date_bytes && parse_i64_fast(f2) != date {
            return None;
        }
        Some(pos)
    }

    #[inline(always)]
    pub fn adjust_exchtime_us(exchtime_us: i64) -> Option<i64> {
        if exchtime_us == 0 {
            return None;
        }
        let total_us = exchtime_us + OFFSET_US;
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        if (AFTERNOON_START_SEC..=AFTERNOON_END_SEC).contains(&day_offset) {
            Some(total_us - SHIFT_US)
        } else if (MORNING_START_SEC..=MORNING_END_SEC).contains(&day_offset) {
            Some(total_us)
        } else {
            None
        }
    }
}

const EPS_SMOOTH: f64 = 1e-9;

const N_SPECS: usize = 12;
const N_STATIC_PERIODS: usize = 7; // fullday + 6 intraday slices
const N_STATIC_SLICES: usize = 9; // 7 periods + d_tail_open + d_pm_am
const N_TREE_METRICS: usize = 44;
const N_LD_METRICS: usize = 9;
const N_TRAJ_KEYS: usize = 10;
const N_BARS_5M: usize = 48;
const N_BARS_15M: usize = 16;

// 10 trajectories -> extract_features_col_major_f32:
// w5m: (19 + 2 + 2) * 10 + 45 = 275, plus 4 * 10 = 40 regime extremes = 315
const N_W5M_FEATS_CORE: usize = 275;
const N_W5M_EXTREMES: usize = 40;
const N_W5M_PER_SPEC: usize = N_W5M_FEATS_CORE + N_W5M_EXTREMES; // 315
// w15m: (19 + 2) * 10 + 45 = 255
const N_W15M_PER_SPEC: usize = 255;

const N_BASE_STATIC: usize = N_SPECS * N_STATIC_SLICES * N_TREE_METRICS; // 12 * 9 * 44 = 4752
const N_BASE_LD: usize = N_SPECS * N_STATIC_PERIODS * N_LD_METRICS; // 12 * 7 * 9 = 756
const N_BASE_W5M: usize = N_SPECS * N_W5M_PER_SPEC; // 12 * 315 = 3780
const N_BASE_W15M: usize = N_SPECS * N_W15M_PER_SPEC; // 12 * 255 = 3060
const N_BASE_TOTAL: usize = N_BASE_STATIC + N_BASE_LD + N_BASE_W5M + N_BASE_W15M; // 12348
const N_CS_MODES: usize = 3; // raw, zscore, actres

pub const N_FACTORS: usize = N_BASE_TOTAL * N_CS_MODES; // 37044
const _: () = assert!(N_FACTORS == 37044);

#[derive(Clone, Copy)]
struct SpecMeta {
    dim: &'static str,
    param: &'static str,
    k: usize,
    is_ob: bool,
}

const SPECS: [SpecMeta; N_SPECS] = [
    SpecMeta { dim: "T_act16", param: "cnt", k: 16, is_ob: false },
    SpecMeta { dim: "T_act16", param: "amt", k: 16, is_ob: false },
    SpecMeta { dim: "T_act24", param: "cnt", k: 24, is_ob: false },
    SpecMeta { dim: "T_act24", param: "amt", k: 24, is_ob: false },
    SpecMeta { dim: "T_act32", param: "cnt", k: 32, is_ob: false },
    SpecMeta { dim: "T_act32", param: "amt", k: 32, is_ob: false },
    SpecMeta { dim: "T_act48", param: "cnt", k: 48, is_ob: false },
    SpecMeta { dim: "T_act48", param: "amt", k: 48, is_ob: false },
    SpecMeta { dim: "M_ob22", param: "vol", k: 22, is_ob: true },
    SpecMeta { dim: "M_ob22", param: "act", k: 22, is_ob: true },
    SpecMeta { dim: "M_ob32", param: "vol", k: 32, is_ob: true },
    SpecMeta { dim: "M_ob32", param: "chg", k: 32, is_ob: true },
];

const STATIC_PERIOD_NAMES: [&str; N_STATIC_SLICES] = [
    "fullday",
    "open30",
    "morn60",
    "prebrk30",
    "aftopen30",
    "aftmid60",
    "tail27",
    "d_tail_open",
    "d_pm_am",
];

// (logic, view) for the 44 single-tree metrics
const TREE_METRIC_DEFS: [(&str, &str); N_TREE_METRICS] = [
    // Logic A: dir (8)
    ("LA_camp", "dir_pure_share"),
    ("LA_camp", "dir_clash_share"),
    ("LA_camp", "dir_first_mix"),
    ("LA_camp", "dir_showdown"),
    ("LA_camp", "dir_step_gap"),
    ("LA_camp", "dir_wstep_gap"),
    ("LA_camp", "dir_pur_auc"),
    ("LA_camp", "dir_pur_top2"),
    // Logic A: sz (4)
    ("LA_camp", "sz_pure_share"),
    ("LA_camp", "sz_first_mix"),
    ("LA_camp", "sz_step_gap"),
    ("LA_camp", "sz_pur_top2"),
    // Logic A: agg (4)
    ("LA_camp", "agg_pure_share"),
    ("LA_camp", "agg_first_mix"),
    ("LA_camp", "agg_step_gap"),
    ("LA_camp", "agg_pur_top2"),
    // Logic B: wcurve (5)
    ("LB_geom", "wcurve_wm_auc"),
    ("LB_geom", "wcurve_wm_half"),
    ("LB_geom", "wcurve_wm_maxjump"),
    ("LB_geom", "wcurve_wm_jumppos"),
    ("LB_geom", "wcurve_wm_concav"),
    // Logic B: sibling (3)
    ("LB_geom", "sibling_sib_wmean"),
    ("LB_geom", "sibling_sib_max"),
    ("LB_geom", "sibling_sib_top3"),
    // Logic B: topo (4)
    ("LB_geom", "topo_sackin"),
    ("LB_geom", "topo_colless"),
    ("LB_geom", "topo_leapfrog"),
    ("LB_geom", "topo_kraft_excess"),
    // Logic C: margin (7)
    ("LC_flip", "margin_min_act"),
    ("LC_flip", "margin_wmean"),
    ("LC_flip", "margin_rel_wmean"),
    ("LC_flip", "margin_top5_mean"),
    ("LC_flip", "margin_top3_min"),
    ("LC_flip", "margin_near2bp"),
    ("LC_flip", "margin_ins_gap"),
    // Logic C: pbull (6)
    ("LC_flip", "pbull_b05_rate"),
    ("LC_flip", "pbull_b05_wl1"),
    ("LC_flip", "pbull_b10_rate"),
    ("LC_flip", "pbull_b10_wl1"),
    ("LC_flip", "pbull_b20_rate"),
    ("LC_flip", "pbull_b20_topflip"),
    // Logic C: pking (3)
    ("LC_flip", "pking_k10_rate"),
    ("LC_flip", "pking_k10_wl1"),
    ("LC_flip", "pking_k10_topflip"),
];

// Indices inside TREE_METRIC_DEFS for the 10 key rolling trajectories
const TRAJ_KEY_INDICES: [usize; N_TRAJ_KEYS] = [
    0,  // dir_pure_share (LA)
    2,  // dir_first_mix (LA)
    4,  // dir_step_gap (LA)
    7,  // dir_pur_top2 (LA)
    16, // wcurve_wm_auc (LB)
    21, // sibling_sib_wmean (LB)
    25, // topo_colless (LB)
    29, // margin_wmean (LC)
    30, // margin_rel_wmean (LC)
    31, // margin_top5_mean (LC)
];

const TRAJ_SHORT_TAGS: [&str; N_TRAJ_KEYS] = [
    "dirpure",
    "firstmix",
    "stepgap",
    "purtop2",
    "wmauc",
    "sibimb",
    "colless",
    "mrgwmean",
    "mrgrel",
    "mrgtop5",
];

const LD_METRIC_VIEWS: [&str; N_LD_METRICS] = [
    "mktdev_wm_l1",
    "mktdev_wm_signed",
    "mktdev_wm_maxdev",
    "actgrp_wm_l1",
    "actgrp_wm_signed",
    "actgrp_wm_topres",
    "actgrp_pur_res",
    "actgrp_mrg_res",
    "actgrp_code_l1",
];

const CS_SUFFIXES: [&str; N_CS_MODES] = ["raw", "zscore", "actres"];

/// Return the 3 natural camp tags (dir, sz, agg) in {-1, +1} for each initial leaf of spec `spec_idx`.
fn leaf_tags_for_spec(spec_idx: usize) -> ([i8; 48], [i8; 48], [i8; 48]) {
    let mut t_dir = [0i8; 48];
    let mut t_sz = [0i8; 48];
    let mut t_agg = [0i8; 48];
    let spec = SPECS[spec_idx];
    match spec.dim {
        "T_act16" => {
            // leaf = dir(2)*8 + imp2(2)*4 + sz2(2)*2 + urg2(2)
            for d in 0..2 {
                for imp in 0..2 {
                    for sz in 0..2 {
                        for urg in 0..2 {
                            let idx = d * 8 + imp * 4 + sz * 2 + urg;
                            t_dir[idx] = if d == 1 { 1 } else { -1 };
                            t_sz[idx] = if sz == 1 { 1 } else { -1 };
                            t_agg[idx] = if urg == 1 { 1 } else { -1 };
                        }
                    }
                }
            }
        }
        "T_act24" => {
            // leaf = dir(2)*12 + imp3(3)*4 + sz2(2)*2 + urg2(2)
            for d in 0..2 {
                for imp in 0..3 {
                    for sz in 0..2 {
                        for urg in 0..2 {
                            let idx = d * 12 + imp * 4 + sz * 2 + urg;
                            t_dir[idx] = if d == 1 { 1 } else { -1 };
                            t_sz[idx] = if sz == 1 { 1 } else { -1 };
                            t_agg[idx] = if urg == 1 { 1 } else { -1 };
                        }
                    }
                }
            }
        }
        "T_act32" => {
            // leaf = dir(2)*16 + imp2(2)*8 + sz4(4)*2 + urg2(2)
            for d in 0..2 {
                for imp in 0..2 {
                    for sz in 0..4 {
                        for urg in 0..2 {
                            let idx = d * 16 + imp * 8 + sz * 2 + urg;
                            t_dir[idx] = if d == 1 { 1 } else { -1 };
                            t_sz[idx] = if sz >= 2 { 1 } else { -1 };
                            t_agg[idx] = if urg == 1 { 1 } else { -1 };
                        }
                    }
                }
            }
        }
        "T_act48" => {
            // leaf = dir(2)*24 + imp3(3)*8 + sz4(4)*2 + urg2(2)
            for d in 0..2 {
                for imp in 0..3 {
                    for sz in 0..4 {
                        for urg in 0..2 {
                            let idx = d * 24 + imp * 8 + sz * 2 + urg;
                            t_dir[idx] = if d == 1 { 1 } else { -1 };
                            t_sz[idx] = if sz >= 2 { 1 } else { -1 };
                            t_agg[idx] = if urg == 1 { 1 } else { -1 };
                        }
                    }
                }
            }
        }
        "M_ob22" => {
            // 0..11 Ask (-1), 11..22 Bid (+1)
            for side in 0..2 {
                for lv in 0..11 {
                    let idx = side * 11 + lv;
                    t_dir[idx] = if side == 1 { 1 } else { -1 };
                    t_agg[idx] = if lv < 3 { 1 } else { -1 };
                    t_sz[idx] = if lv >= 5 { 1 } else { -1 };
                }
            }
        }
        "M_ob32" => {
            // side(2)*16 + zone(4)*4 + dyn4(4)
            for side in 0..2 {
                for zone in 0..4 {
                    for dn in 0..4 {
                        let idx = side * 16 + zone * 4 + dn;
                        t_dir[idx] = if side == 1 { 1 } else { -1 };
                        t_sz[idx] = if zone >= 2 { 1 } else { -1 };
                        t_agg[idx] = if dn < 2 { 1 } else { -1 };
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    (t_dir, t_sz, t_agg)
}

/// Core stack-allocated Huffman Tree topology & trajectory result (~3 KB, zero heap allocation).
#[derive(Clone, Copy)]
struct HuffmanBuild {
    k: usize,
    probs: [f64; 48],
    code_len: [u8; 48],
    root_left_mask: u64, // bitmask of leaves in root's left child
    wm: [f64; 48],       // W_0 .. W_{K-2} (steps 1..K-1)
    sib_imb: [f64; 48],  // |w_L - w_R| / (w_L + w_R)
    delta_m: [f64; 48],  // w(u_3) - w(u_2) for m = 0..K-3, 0 at K-2
    u2_w: [f64; 48],     // w(u_2) at step m
    ins_gap: [f64; 48],  // nearest neighbor distance on insertion
    leapfrog: [f64; 48], // ins_pos / (rem_len)
    u1_arr: [u8; 48],
    u2_arr: [u8; 48],
    colless_sum: u32,
    sackin_sum: u32,
}

#[inline]
fn node_less(w_a: f64, id_a: u8, w_b: f64, id_b: u8) -> bool {
    match w_a.partial_cmp(&w_b) {
        Some(std::cmp::Ordering::Less) => true,
        Some(std::cmp::Ordering::Greater) => false,
        _ => id_a < id_b,
    }
}

/// Exact deterministic stack-based Huffman tree builder for K <= 48.
/// `raw_weights[0..k]` must have positive sum; applies EPS_SMOOTH to ensure all K leaves participate.
#[inline]
fn build_huffman_exact(raw_weights: &[f64], k: usize, already_normalized: bool) -> HuffmanBuild {
    let mut probs = [0.0f64; 48];
    if already_normalized {
        probs[..k].copy_from_slice(&raw_weights[..k]);
    } else {
        let mut tot = 0.0f64;
        for &w in &raw_weights[..k] {
            tot += w.max(0.0);
        }
        let scale = (1.0 - (k as f64) * EPS_SMOOTH) / tot.max(1e-30);
        for i in 0..k {
            probs[i] = raw_weights[i].max(0.0) * scale + EPS_SMOOTH;
        }
    }

    let mut act_w = [0.0f64; 48];
    let mut act_min = [0u8; 48];
    let mut act_id = [0u8; 48];
    let mut left_ch = [u8::MAX; 96];
    let mut right_ch = [u8::MAX; 96];
    let mut leaf_cnt = [0u8; 96];
    let mut leaf_mask = [0u64; 96];

    for i in 0..k {
        act_w[i] = probs[i];
        act_min[i] = i as u8;
        act_id[i] = i as u8;
        leaf_cnt[i] = 1;
        leaf_mask[i] = 1u64 << i;
    }

    // Insertion sort on initial K <= 48 leaves (parallel L1 arrays, zero indirect lookup)
    for i in 1..k {
        let cw = act_w[i];
        let cid = act_id[i];
        let mut j = i;
        while j > 0 && node_less(cw, cid, act_w[j - 1], act_min[j - 1]) {
            act_w[j] = act_w[j - 1];
            act_min[j] = act_min[j - 1];
            act_id[j] = act_id[j - 1];
            j -= 1;
        }
        act_w[j] = cw;
        act_min[j] = cid;
        act_id[j] = cid;
    }

    let mut wm = [0.0f64; 48];
    let mut sib_imb = [0.0f64; 48];
    let mut delta_m = [0.0f64; 48];
    let mut u2_w = [0.0f64; 48];
    let mut ins_gap = [0.0f64; 48];
    let mut leapfrog = [0.0f64; 48];
    let mut u1_arr = [0u8; 48];
    let mut u2_arr = [0u8; 48];
    let mut colless_sum = 0u32;

    let n_steps = k - 1;
    for m in 0..n_steps {
        let u1 = act_id[m] as usize;
        let u2 = act_id[m + 1] as usize;
        u1_arr[m] = u1 as u8;
        u2_arr[m] = u2 as u8;

        let w1 = act_w[m];
        let w2 = act_w[m + 1];
        let min1 = act_min[m];
        let min2 = act_min[m + 1];
        let w_sum = w1 + w2;
        wm[m] = w_sum;
        u2_w[m] = w2;
        sib_imb[m] = (w2 - w1).abs() / (w_sum + 1e-30);

        if m + 2 < k {
            delta_m[m] = (act_w[m + 2] - w2).max(0.0);
        }

        let p = k + m;
        let p_min = min1.min(min2);
        left_ch[p] = u1 as u8;
        right_ch[p] = u2 as u8;
        leaf_cnt[p] = leaf_cnt[u1] + leaf_cnt[u2];
        leaf_mask[p] = leaf_mask[u1] | leaf_mask[u2];
        colless_sum += (leaf_cnt[u1] as i32 - leaf_cnt[u2] as i32).unsigned_abs();

        let rem = k - (m + 2);
        if rem == 0 {
            act_w[m + 1] = w_sum;
            act_min[m + 1] = p_min;
            act_id[m + 1] = p as u8;
            ins_gap[m] = 0.0;
            leapfrog[m] = 0.0;
        } else {
            // Binary search in parallel L1 arrays act_w[m+2..k]
            let base = m + 2;
            let mut lo = 0usize;
            let mut hi = rem;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if node_less(act_w[base + mid], act_min[base + mid], w_sum, p_min) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let pos = lo;

            let mut min_gap = f64::INFINITY;
            if pos > 0 {
                min_gap = min_gap.min((w_sum - act_w[base + pos - 1]).abs());
            }
            if pos < rem {
                min_gap = min_gap.min((act_w[base + pos] - w_sum).abs());
            }
            ins_gap[m] = if min_gap.is_finite() { min_gap } else { 0.0 };
            leapfrog[m] = (pos as f64) / (rem as f64);

            if pos > 0 {
                act_w.copy_within(base..base + pos, m + 1);
                act_min.copy_within(base..base + pos, m + 1);
                act_id.copy_within(base..base + pos, m + 1);
            }
            act_w[m + 1 + pos] = w_sum;
            act_min[m + 1 + pos] = p_min;
            act_id[m + 1 + pos] = p as u8;
        }
    }

    // Compute exact integer code lengths from root = 2*k - 2 downwards in reverse merge order
    let root = 2 * k - 2;
    let mut depth = [0u8; 96];
    for rev in 0..n_steps {
        let p = root - rev;
        let d = depth[p] + 1;
        depth[left_ch[p] as usize] = d;
        depth[right_ch[p] as usize] = d;
    }
    let mut code_len = [0u8; 48];
    let mut sackin_sum = 0u32;
    for i in 0..k {
        code_len[i] = depth[i];
        sackin_sum += depth[i] as u32;
    }
    let root_left_mask = leaf_mask[left_ch[root] as usize];

    HuffmanBuild {
        k,
        probs,
        code_len,
        root_left_mask,
        wm,
        sib_imb,
        delta_m,
        u2_w,
        ins_gap,
        leapfrog,
        u1_arr,
        u2_arr,
        colless_sum,
        sackin_sum,
    }
}

/// Fast O(K) two-queue lightweight Huffman builder returning ONLY (code_len, root_left_mask) for perturbation checks.
#[inline]
fn build_huffman_codes_only<const NEED_MASK: bool>(probs: &[f64; 48], k: usize) -> ([u8; 48], u64) {
    let mut q1_w = [0.0f64; 48];
    let mut q1_id = [0u8; 48];
    for i in 0..k {
        q1_w[i] = probs[i];
        q1_id[i] = i as u8;
    }
    // Insertion sort on initial K <= 48 leaves (parallel L1 arrays)
    for i in 1..k {
        let cw = q1_w[i];
        let cid = q1_id[i];
        let mut j = i;
        while j > 0 && node_less(cw, cid, q1_w[j - 1], q1_id[j - 1]) {
            q1_w[j] = q1_w[j - 1];
            q1_id[j] = q1_id[j - 1];
            j -= 1;
        }
        q1_w[j] = cw;
        q1_id[j] = cid;
    }

    let mut q2_w = [0.0f64; 48];
    let mut q2_min = [0u8; 48];
    let mut q2_node = [0u8; 48];
    let mut left_ch = [u8::MAX; 96];
    let mut right_ch = [u8::MAX; 96];
    let mut leaf_mask = [0u64; 96];
    if NEED_MASK {
        for (i, slot) in leaf_mask.iter_mut().enumerate().take(k) {
            *slot = 1u64 << i;
        }
    }

    let mut q1_h = 0usize;
    let mut q2_h = 0usize;
    let mut q2_t = 0usize;
    let n_steps = k - 1;

    for m in 0..n_steps {
        let (u1, w1, min1) = if q1_h < k
            && (q2_h == q2_t || node_less(q1_w[q1_h], q1_id[q1_h], q2_w[q2_h], q2_min[q2_h]))
        {
            let id = q1_id[q1_h];
            let wv = q1_w[q1_h];
            q1_h += 1;
            (id as usize, wv, id)
        } else {
            let n = q2_node[q2_h] as usize;
            let wv = q2_w[q2_h];
            let mn = q2_min[q2_h];
            q2_h += 1;
            (n, wv, mn)
        };

        let (u2, w2, min2) = if q1_h < k
            && (q2_h == q2_t || node_less(q1_w[q1_h], q1_id[q1_h], q2_w[q2_h], q2_min[q2_h]))
        {
            let id = q1_id[q1_h];
            let wv = q1_w[q1_h];
            q1_h += 1;
            (id as usize, wv, id)
        } else {
            let n = q2_node[q2_h] as usize;
            let wv = q2_w[q2_h];
            let mn = q2_min[q2_h];
            q2_h += 1;
            (n, wv, mn)
        };

        let w_sum = w1 + w2;
        let p = k + m;
        let p_min = min1.min(min2);
        left_ch[p] = u1 as u8;
        right_ch[p] = u2 as u8;
        if NEED_MASK {
            leaf_mask[p] = leaf_mask[u1] | leaf_mask[u2];
        }

        // Maintain exact sorted order in q2[q2_h..q2_t] even under equal-weight ties
        let mut ins = q2_t;
        while ins > q2_h && node_less(w_sum, p_min, q2_w[ins - 1], q2_min[ins - 1]) {
            q2_w[ins] = q2_w[ins - 1];
            q2_min[ins] = q2_min[ins - 1];
            q2_node[ins] = q2_node[ins - 1];
            ins -= 1;
        }
        q2_w[ins] = w_sum;
        q2_min[ins] = p_min;
        q2_node[ins] = p as u8;
        q2_t += 1;
    }

    let root = 2 * k - 2;
    let mut depth = [0u8; 96];
    for rev in 0..n_steps {
        let p = root - rev;
        let d = depth[p] + 1;
        depth[left_ch[p] as usize] = d;
        depth[right_ch[p] as usize] = d;
    }
    let mut code_len = [0u8; 48];
    code_len[..k].copy_from_slice(&depth[..k]);
    let mask = if NEED_MASK {
        leaf_mask[left_ch[root] as usize]
    } else {
        0
    };
    (code_len, mask)
}

/// Ultra-fast single-pass O(K) two-queue Huffman evaluator computing ONLY the 10 rolling trajectory metrics
/// (`TRAJ_KEY_INDICES`), bit-exact with `evaluate_tree_full` while skipping 4 perturbation rebuilds,
/// sz/agg camp passes, depth/code_len, leaf_mask, ins_gap, leapfrog, and shannon log2.
#[inline]
fn evaluate_tree_traj10(raw_weights: &[f64], k: usize, tags_dir: &[i8; 48]) -> [f32; N_TRAJ_KEYS] {
    let mut tot = 0.0f64;
    for &w in &raw_weights[..k] {
        tot += w.max(0.0);
    }
    let scale = (1.0 - (k as f64) * EPS_SMOOTH) / tot.max(1e-30);

    let mut q1_w = [0.0f64; 48];
    let mut q1_id = [0u8; 48];
    for i in 0..k {
        q1_w[i] = raw_weights[i].max(0.0) * scale + EPS_SMOOTH;
        q1_id[i] = i as u8;
    }
    // Insertion sort on initial K <= 48 leaves
    for i in 1..k {
        let cw = q1_w[i];
        let cid = q1_id[i];
        let mut j = i;
        while j > 0 && node_less(cw, cid, q1_w[j - 1], q1_id[j - 1]) {
            q1_w[j] = q1_w[j - 1];
            q1_id[j] = q1_id[j - 1];
            j -= 1;
        }
        q1_w[j] = cw;
        q1_id[j] = cid;
    }

    let mut q2_w = [0.0f64; 48];
    let mut q2_min = [0u8; 48];
    let mut q2_lcnt = [0u8; 48];
    let mut q2_pure = [0i8; 48];
    let mut q2_wpos = [0.0f64; 48];
    let mut q2_wneg = [0.0f64; 48];

    let n_steps = k - 1;
    let nf = n_steps as f64;
    let n_comp = k - 2;
    let c5_start = n_comp.saturating_sub(5);
    let active_thr = 2.0 * (k as f64) * EPS_SMOOTH;

    let mut q1_h = 0usize;
    let mut q2_h = 0usize;
    let mut q2_t = 0usize;

    let mut pure_merges = 0usize;
    let mut first_mix_step = n_steps;
    let mut found_first_mix = false;
    let mut s_pos_u32 = 0u32;
    let mut n_pos = 0usize;
    let mut s_neg_u32 = 0u32;
    let mut n_neg = 0usize;

    let mut wm_sum = 0.0f64;
    let mut sib_wsum = 0.0f64;
    let mut colless_sum = 0u32;
    let mut mrg_wsum = 0.0f64;
    let mut rel_wsum = 0.0f64;
    let mut comp_wtot = 0.0f64;
    let mut top5_sum = 0.0f64;
    let mut dir_pur_top2 = 0.0f64;

    for m in 0..n_steps {
        let step1 = (m + 1) as u32;

        // Pop u1
        let (w1, min1, lcnt1, c1, wp1, wn1) = if q1_h < k
            && (q2_h == q2_t || node_less(q1_w[q1_h], q1_id[q1_h], q2_w[q2_h], q2_min[q2_h]))
        {
            let id = q1_id[q1_h];
            let wv = q1_w[q1_h];
            q1_h += 1;
            let tg = tags_dir[id as usize];
            if tg > 0 {
                s_pos_u32 += step1;
                n_pos += 1;
                (wv, id, 1u8, tg, wv, 0.0)
            } else {
                s_neg_u32 += step1;
                n_neg += 1;
                (wv, id, 1u8, tg, 0.0, wv)
            }
        } else {
            let i2 = q2_h;
            q2_h += 1;
            (
                q2_w[i2],
                q2_min[i2],
                q2_lcnt[i2],
                q2_pure[i2],
                q2_wpos[i2],
                q2_wneg[i2],
            )
        };

        // Pop u2
        let (w2, min2, lcnt2, c2, wp2, wn2) = if q1_h < k
            && (q2_h == q2_t || node_less(q1_w[q1_h], q1_id[q1_h], q2_w[q2_h], q2_min[q2_h]))
        {
            let id = q1_id[q1_h];
            let wv = q1_w[q1_h];
            q1_h += 1;
            let tg = tags_dir[id as usize];
            if tg > 0 {
                s_pos_u32 += step1;
                n_pos += 1;
                (wv, id, 1u8, tg, wv, 0.0)
            } else {
                s_neg_u32 += step1;
                n_neg += 1;
                (wv, id, 1u8, tg, 0.0, wv)
            }
        } else {
            let i2 = q2_h;
            q2_h += 1;
            (
                q2_w[i2],
                q2_min[i2],
                q2_lcnt[i2],
                q2_pure[i2],
                q2_wpos[i2],
                q2_wneg[i2],
            )
        };

        let w_sum = w1 + w2;
        wm_sum += w_sum;
        let sib_imb = (w2 - w1).abs() / (w_sum + 1e-30);
        sib_wsum += w_sum * sib_imb;
        colless_sum += (lcnt1 as i32 - lcnt2 as i32).unsigned_abs();

        let wp_p = wp1 + wp2;
        let wn_p = wn1 + wn2;
        let pure_p = if c1 != 0 && c1 == c2 {
            pure_merges += 1;
            c1
        } else {
            if !found_first_mix && (wp_p + wn_p) > active_thr {
                first_mix_step = m + 1;
                found_first_mix = true;
            }
            0
        };

        if m < n_comp {
            // Peek u3 from Q1/Q2 heads before pushing p
            let w3 = if q1_h < k
                && (q2_h == q2_t || node_less(q1_w[q1_h], q1_id[q1_h], q2_w[q2_h], q2_min[q2_h]))
            {
                q1_w[q1_h]
            } else {
                q2_w[q2_h]
            };
            let dm = (w3 - w2).max(0.0);
            mrg_wsum += w_sum * dm;
            rel_wsum += w_sum * (dm / (w2 + 1e-6)).min(10.0);
            comp_wtot += w_sum;
            if m >= c5_start {
                top5_sum += dm;
            }

            // Push merged node into Q2 maintaining exact sorted order
            let p_min = min1.min(min2);
            let p_lcnt = lcnt1 + lcnt2;
            let mut ins = q2_t;
            while ins > q2_h && node_less(w_sum, p_min, q2_w[ins - 1], q2_min[ins - 1]) {
                q2_w[ins] = q2_w[ins - 1];
                q2_min[ins] = q2_min[ins - 1];
                q2_lcnt[ins] = q2_lcnt[ins - 1];
                q2_pure[ins] = q2_pure[ins - 1];
                q2_wpos[ins] = q2_wpos[ins - 1];
                q2_wneg[ins] = q2_wneg[ins - 1];
                ins -= 1;
            }
            q2_w[ins] = w_sum;
            q2_min[ins] = p_min;
            q2_lcnt[ins] = p_lcnt;
            q2_pure[ins] = pure_p;
            q2_wpos[ins] = wp_p;
            q2_wneg[ins] = wn_p;
            q2_t += 1;
        } else {
            // Final root merge step (m == n_steps - 1): compute dir_pur_top2 directly!
            let wl = wp1 + wn1;
            let wr = wp2 + wn2;
            let pur_l = (wp1 - wn1).abs() / (wl + 1e-30);
            let pur_r = (wp2 - wn2).abs() / (wr + 1e-30);
            dir_pur_top2 = wl * pur_l + wr * pur_r;
        }
    }

    let d_pure = (pure_merges as f64) / nf;
    let d_fmix = (first_mix_step as f64) / nf;
    let d_sgap =
        ((s_pos_u32 as f64 / (n_pos.max(1) as f64)) - (s_neg_u32 as f64 / (n_neg.max(1) as f64)))
            / nf;
    let wm_auc = wm_sum / nf;
    let sib_wmean = sib_wsum / wm_sum.max(1e-30);
    let colless_max = ((k - 1) * (k - 2)) / 2;
    let colless_norm = (colless_sum as f64) / (colless_max.max(1) as f64);
    let mrg_wmean = mrg_wsum / comp_wtot.max(1e-30);
    let mrg_rel_wmean = rel_wsum / comp_wtot.max(1e-30);
    let mrg_top5_mean = top5_sum / ((n_comp - c5_start).max(1) as f64);

    [
        d_pure as f32,
        d_fmix as f32,
        d_sgap as f32,
        dir_pur_top2 as f32,
        wm_auc as f32,
        sib_wmean as f32,
        colless_norm as f32,
        mrg_wmean as f32,
        mrg_rel_wmean as f32,
        mrg_top5_mean as f32,
    ]
}

/// Evaluate camp dynamics on a single binary camp tag array `tags[0..k]` in {-1, +1}.
/// Returns: (pure_share, clash_share, first_mix, showdown, step_gap, wstep_gap, pur_auc, pur_top2, pur_curve[48])
#[inline]
fn eval_camp_axis(
    hb: &HuffmanBuild,
    tags: &[i8; 48],
) -> (f64, f64, f64, f64, f64, f64, f64, f64, [f64; 48]) {
    let k = hb.k;
    let n_steps = k - 1;
    let nf = n_steps as f64;
    let active_thr = 2.0 * (k as f64) * EPS_SMOOTH;

    let mut pure = [0i8; 96];
    let mut w_pos = [0.0f64; 96];
    let mut w_neg = [0.0f64; 96];
    let mut first_step_leaf = [0usize; 48];

    for i in 0..k {
        pure[i] = tags[i];
        if tags[i] > 0 {
            w_pos[i] = hb.probs[i];
        } else {
            w_neg[i] = hb.probs[i];
        }
    }

    let mut pure_merges = 0usize;
    let mut clash_merges = 0usize;
    let mut first_mix_step = n_steps; // 1-indexed
    let mut found_first_mix = false;
    let mut last_extinct_pos = 1usize;
    let mut last_extinct_neg = 1usize;
    let mut pur_auc_sum = 0.0f64;
    let mut pur_curve = [0.0f64; 48];

    for m in 0..n_steps {
        let step1 = m + 1;
        let u1 = hb.u1_arr[m] as usize;
        let u2 = hb.u2_arr[m] as usize;
        if u1 < k && first_step_leaf[u1] == 0 {
            first_step_leaf[u1] = step1;
        }
        if u2 < k && first_step_leaf[u2] == 0 {
            first_step_leaf[u2] = step1;
        }

        let c1 = pure[u1];
        let c2 = pure[u2];
        let p = k + m;
        w_pos[p] = w_pos[u1] + w_pos[u2];
        w_neg[p] = w_neg[u1] + w_neg[u2];

        if c1 != 0 && c1 == c2 {
            pure[p] = c1;
            pure_merges += 1;
        } else {
            pure[p] = 0;
            if c1 * c2 == -1 {
                clash_merges += 1;
            }
            if !found_first_mix && (w_pos[p] + w_neg[p]) > active_thr {
                first_mix_step = step1;
                found_first_mix = true;
            }
            if c1 == 1 || c2 == 1 {
                last_extinct_pos = step1;
            }
            if c1 == -1 || c2 == -1 {
                last_extinct_neg = step1;
            }
        }

        let wp = w_pos[p] + w_neg[p];
        let node_pur = (w_pos[p] - w_neg[p]).abs() / (wp + 1e-30);
        pur_curve[m] = node_pur;
        if m + 1 < n_steps {
            pur_auc_sum += node_pur;
        }
    }

    let pure_share = (pure_merges as f64) / nf;
    let clash_share = (clash_merges as f64) / nf;
    let first_mix = (first_mix_step as f64) / nf;
    let showdown = (last_extinct_pos.min(last_extinct_neg) as f64) / nf;

    let (mut s_pos, mut n_pos, mut s_neg, mut n_neg) = (0.0f64, 0usize, 0.0f64, 0usize);
    let (mut ws_pos, mut wt_pos, mut ws_neg, mut wt_neg) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..k {
        let st = first_step_leaf[i] as f64;
        if tags[i] > 0 {
            s_pos += st;
            n_pos += 1;
            ws_pos += hb.probs[i] * st;
            wt_pos += hb.probs[i];
        } else {
            s_neg += st;
            n_neg += 1;
            ws_neg += hb.probs[i] * st;
            wt_neg += hb.probs[i];
        }
    }
    let step_gap = ((s_pos / (n_pos.max(1) as f64)) - (s_neg / (n_neg.max(1) as f64))) / nf;
    let wstep_gap = ((ws_pos / wt_pos.max(1e-30)) - (ws_neg / wt_neg.max(1e-30))) / nf;

    let pur_auc = pur_auc_sum / ((n_steps - 1).max(1) as f64);

    // Root's two children weighted camp purity
    let root_m = n_steps - 1;
    let lc = hb.u1_arr[root_m] as usize;
    let rc = hb.u2_arr[root_m] as usize;
    let wl = w_pos[lc] + w_neg[lc];
    let wr = w_pos[rc] + w_neg[rc];
    let pur_l = (w_pos[lc] - w_neg[lc]).abs() / (wl + 1e-30);
    let pur_r = (w_pos[rc] - w_neg[rc]).abs() / (wr + 1e-30);
    let pur_top2 = wl * pur_l + wr * pur_r;

    (
        pure_share,
        clash_share,
        first_mix,
        showdown,
        step_gap,
        wstep_gap,
        pur_auc,
        pur_top2,
        pur_curve,
    )
}

/// Lightweight camp evaluator for `sz` and `agg` axes (only computes the 4 used metrics:
/// pure_share, first_mix, step_gap, pur_top2; skips 47 FP divisions per tree).
#[inline]
fn eval_camp_axis_light(hb: &HuffmanBuild, tags: &[i8; 48]) -> (f64, f64, f64, f64) {
    let k = hb.k;
    let n_steps = k - 1;
    let nf = n_steps as f64;
    let active_thr = 2.0 * (k as f64) * EPS_SMOOTH;

    let mut pure = [0i8; 96];
    let mut w_pos = [0.0f64; 96];
    let mut w_neg = [0.0f64; 96];
    let mut first_step_leaf = [0u32; 48];

    for i in 0..k {
        pure[i] = tags[i];
        if tags[i] > 0 {
            w_pos[i] = hb.probs[i];
        } else {
            w_neg[i] = hb.probs[i];
        }
    }

    let mut pure_merges = 0usize;
    let mut first_mix_step = n_steps;
    let mut found_first_mix = false;

    for m in 0..n_steps {
        let step1 = (m + 1) as u32;
        let u1 = hb.u1_arr[m] as usize;
        let u2 = hb.u2_arr[m] as usize;
        if u1 < k && first_step_leaf[u1] == 0 {
            first_step_leaf[u1] = step1;
        }
        if u2 < k && first_step_leaf[u2] == 0 {
            first_step_leaf[u2] = step1;
        }

        let c1 = pure[u1];
        let c2 = pure[u2];
        let p = k + m;
        w_pos[p] = w_pos[u1] + w_pos[u2];
        w_neg[p] = w_neg[u1] + w_neg[u2];

        if c1 != 0 && c1 == c2 {
            pure[p] = c1;
            pure_merges += 1;
        } else {
            pure[p] = 0;
            if !found_first_mix && (w_pos[p] + w_neg[p]) > active_thr {
                first_mix_step = m + 1;
                found_first_mix = true;
            }
        }
    }

    let (mut s_pos, mut n_pos, mut s_neg, mut n_neg) = (0u32, 0usize, 0u32, 0usize);
    for i in 0..k {
        if tags[i] > 0 {
            s_pos += first_step_leaf[i];
            n_pos += 1;
        } else {
            s_neg += first_step_leaf[i];
            n_neg += 1;
        }
    }
    let step_gap =
        ((s_pos as f64 / (n_pos.max(1) as f64)) - (s_neg as f64 / (n_neg.max(1) as f64))) / nf;

    let root_m = n_steps - 1;
    let lc = hb.u1_arr[root_m] as usize;
    let rc = hb.u2_arr[root_m] as usize;
    let wl = w_pos[lc] + w_neg[lc];
    let wr = w_pos[rc] + w_neg[rc];
    let pur_l = (w_pos[lc] - w_neg[lc]).abs() / (wl + 1e-30);
    let pur_r = (w_pos[rc] - w_neg[rc]).abs() / (wr + 1e-30);
    let pur_top2 = wl * pur_l + wr * pur_r;

    (
        (pure_merges as f64) / nf,
        (first_mix_step as f64) / nf,
        step_gap,
        pur_top2,
    )
}

#[inline]
fn eval_perturbation<const NEED_MASK: bool>(
    base: &HuffmanBuild,
    pert_probs: &[f64; 48],
) -> (f64, f64, f64) {
    let k = base.k;
    let (cl_new, mask_new) = build_huffman_codes_only::<NEED_MASK>(pert_probs, k);
    let mut n_diff = 0usize;
    let mut wl1 = 0.0f64;
    for i in 0..k {
        let dl = (cl_new[i] as i32 - base.code_len[i] as i32).unsigned_abs();
        if dl > 0 {
            n_diff += 1;
            wl1 += base.probs[i] * (dl as f64);
        }
    }
    let top_flip = if NEED_MASK {
        let full_mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
        let d1 = (base.root_left_mask ^ mask_new).count_ones() as usize;
        let d2 = (base.root_left_mask ^ (mask_new ^ full_mask)).count_ones() as usize;
        (d1.min(d2) as f64) / (k as f64)
    } else {
        0.0
    };
    ((n_diff as f64) / (k as f64), wl1, top_flip)
}

struct FullTreeEval {
    metrics: [f32; N_TREE_METRICS],
    hb: HuffmanBuild,
    dir_pur_curve: [f64; 48],
}

fn evaluate_tree_full(
    raw_weights: &[f64],
    spec_idx: usize,
    tags_dir: &[i8; 48],
    tags_sz: &[i8; 48],
    tags_agg: &[i8; 48],
) -> FullTreeEval {
    let k = SPECS[spec_idx].k;
    let hb = build_huffman_exact(raw_weights, k, false);
    let n_steps = k - 1;
    let nf = n_steps as f64;
    let active_thr = 2.0 * (k as f64) * EPS_SMOOTH;

    // Shannon entropy + expected code length fused in single pass
    let mut raw_tot = 0.0f64;
    for &w in &raw_weights[..k] {
        raw_tot += w.max(0.0);
    }
    let (mut shannon, mut exp_len) = (0.0f64, 0.0f64);
    if raw_tot > 0.0 {
        for i in 0..k {
            let p = raw_weights[i].max(0.0) / raw_tot;
            if p > 0.0 {
                shannon -= p * p.log2();
            }
            exp_len += p * (hb.code_len[i] as f64);
        }
    } else {
        for i in 0..k {
            exp_len += hb.probs[i] * (hb.code_len[i] as f64);
        }
    }

    // Logic A
    let (d_pure, d_clash, d_fmix, d_show, d_sgap, d_wsgap, d_pauc, d_ptop2, dir_pur_curve) =
        eval_camp_axis(&hb, tags_dir);
    let (s_pure, s_fmix, s_sgap, s_ptop2) = eval_camp_axis_light(&hb, tags_sz);
    let (a_pure, a_fmix, a_sgap, a_ptop2) = eval_camp_axis_light(&hb, tags_agg);

    // Logic B: wcurve + sibling + topo
    let half_steps = n_steps / 2;
    let mut wm_sum = 0.0f64;
    let mut wm_half_sum = 0.0f64;
    let mut max_jump = 0.0f64;
    let mut max_jump_idx = 0usize;
    let mut concav_sum = 0.0f64;
    let mut prev_w = 0.0f64;

    let mut sib_wsum = 0.0f64;
    let mut sib_max = 0.0f64;
    let mut leap_sum = 0.0f64;

    for m in 0..n_steps {
        let w_cur = hb.wm[m];
        wm_sum += w_cur;
        if m < half_steps {
            wm_half_sum += w_cur;
        }
        let jmp = w_cur - prev_w;
        // Interior merge steps (exclude final root merge W_{K-1} == 1.0 which trivially dominates)
        if m + 1 < n_steps && jmp > max_jump {
            max_jump = jmp;
            max_jump_idx = m + 1;
        }
        prev_w = w_cur;
        let diag = ((m + 1) as f64) / nf;
        concav_sum += diag - w_cur;

        sib_wsum += w_cur * hb.sib_imb[m];
        if w_cur > active_thr && hb.sib_imb[m] > sib_max {
            sib_max = hb.sib_imb[m];
        }
        if m + 1 < n_steps {
            leap_sum += hb.leapfrog[m];
        }
    }
    let wm_auc = wm_sum / nf;
    let wm_half = wm_half_sum / wm_sum.max(1e-30);
    let wm_jumppos = (max_jump_idx as f64) / ((n_steps - 1).max(1) as f64);
    let wm_concav = concav_sum / nf;
    let sib_wmean = sib_wsum / wm_sum.max(1e-30);

    let top3_start = n_steps.saturating_sub(3);
    let mut sib_top3_sum = 0.0f64;
    for m in top3_start..n_steps {
        sib_top3_sum += hb.sib_imb[m];
    }
    let sib_top3 = sib_top3_sum / ((n_steps - top3_start).max(1) as f64);

    // Normalized Sackin & Colless
    let lg = (k as f64).log2().floor() as u32;
    let s_min = (k as u32) * lg + 2 * ((k as u32) - (1u32 << lg));
    let s_max = ((k * (k + 1)) / 2 - 1) as u32;
    let sackin_norm = ((hb.sackin_sum.saturating_sub(s_min)) as f64)
        / ((s_max.saturating_sub(s_min)).max(1) as f64);
    let colless_max = ((k - 1) * (k - 2)) / 2;
    let colless_norm = (hb.colless_sum as f64) / (colless_max.max(1) as f64);
    let leapfrog_mean = leap_sum / ((n_steps - 1).max(1) as f64);
    let kraft_excess = (exp_len - shannon).max(0.0);

    // Logic C: Analytical margins (competitive steps m = 0 .. n_steps - 1, i.e. 0 .. k - 2)
    let n_comp = k - 2;
    let mut min_act = f64::INFINITY;
    let mut mrg_wsum = 0.0f64;
    let mut rel_wsum = 0.0f64;
    let mut comp_wtot = 0.0f64;
    let mut near2bp_cnt = 0usize;
    let mut act_comp_cnt = 0usize;
    let mut ins_wsum = 0.0f64;

    for m in 0..n_comp {
        let dm = hb.delta_m[m];
        let wm_cur = hb.wm[m];
        mrg_wsum += wm_cur * dm;
        rel_wsum += wm_cur * (dm / (hb.u2_w[m] + 1e-6)).min(10.0);
        ins_wsum += wm_cur * hb.ins_gap[m];
        comp_wtot += wm_cur;
        if hb.u2_w[m] > active_thr {
            act_comp_cnt += 1;
            if dm < min_act {
                min_act = dm;
            }
            if dm < 0.002 {
                near2bp_cnt += 1;
            }
        }
    }
    if !min_act.is_finite() {
        min_act = 0.0;
    }
    let mrg_wmean = mrg_wsum / comp_wtot.max(1e-30);
    let mrg_rel_wmean = rel_wsum / comp_wtot.max(1e-30);
    let ins_gap_wmean = ins_wsum / comp_wtot.max(1e-30);
    let near2bp_rate = if act_comp_cnt > 0 {
        (near2bp_cnt as f64) / (act_comp_cnt as f64)
    } else {
        0.0
    };

    let c5_start = n_comp.saturating_sub(5);
    let mut top5_sum = 0.0f64;
    for m in c5_start..n_comp {
        top5_sum += hb.delta_m[m];
    }
    let mrg_top5_mean = top5_sum / ((n_comp - c5_start).max(1) as f64);

    let c3_start = n_comp.saturating_sub(3);
    let mut mrg_top3_min = f64::INFINITY;
    for m in c3_start..n_comp {
        if hb.delta_m[m] < mrg_top3_min {
            mrg_top3_min = hb.delta_m[m];
        }
    }
    if !mrg_top3_min.is_finite() {
        mrg_top3_min = 0.0;
    }

    // Logic C: Deterministic perturbations (+0.5%, +1.0%, +2.0% bull shift; -1.0% king trim)
    let mut sum_pos = 0.0f64;
    let mut sum_neg = 0.0f64;
    let mut king_idx = 0usize;
    for i in 0..k {
        if tags_dir[i] > 0 {
            sum_pos += hb.probs[i];
        } else {
            sum_neg += hb.probs[i];
        }
        if hb.probs[i] > hb.probs[king_idx] {
            king_idx = i;
        }
    }

    let make_bull_shift = |eta: f64| -> [f64; 48] {
        let mut out = [0.0f64; 48];
        let delta = eta.min(0.5 * sum_neg);
        let scale_p = if sum_pos > 1e-12 {
            (sum_pos + delta) / sum_pos
        } else {
            1.0
        };
        let scale_n = if sum_neg > 1e-12 {
            (sum_neg - delta) / sum_neg
        } else {
            1.0
        };
        for i in 0..k {
            out[i] = if tags_dir[i] > 0 {
                hb.probs[i] * scale_p
            } else {
                (hb.probs[i] * scale_n).max(EPS_SMOOTH * 0.5)
            };
        }
        out
    };

    let (b05_rate, b05_wl1, _) = eval_perturbation::<false>(&hb, &make_bull_shift(0.005));
    let (b10_rate, b10_wl1, _) = eval_perturbation::<false>(&hb, &make_bull_shift(0.010));
    let (b20_rate, _, b20_topflip) = eval_perturbation::<true>(&hb, &make_bull_shift(0.020));

    let mut king_probs = hb.probs;
    let k_w = hb.probs[king_idx];
    let k_trim = (0.010f64).min(0.5 * k_w);
    let rest_w = (1.0 - k_w).max(1e-12);
    king_probs[king_idx] = (k_w - k_trim).max(EPS_SMOOTH);
    let rest_scale = (rest_w + k_trim) / rest_w;
    for (i, slot) in king_probs.iter_mut().enumerate().take(k) {
        if i != king_idx {
            *slot *= rest_scale;
        }
    }
    let (k10_rate, k10_wl1, k10_topflip) = eval_perturbation::<true>(&hb, &king_probs);

    let vals_f64: [f64; N_TREE_METRICS] = [
        d_pure,
        d_clash,
        d_fmix,
        d_show,
        d_sgap,
        d_wsgap,
        d_pauc,
        d_ptop2,
        s_pure,
        s_fmix,
        s_sgap,
        s_ptop2,
        a_pure,
        a_fmix,
        a_sgap,
        a_ptop2,
        wm_auc,
        wm_half,
        max_jump,
        wm_jumppos,
        wm_concav,
        sib_wmean,
        sib_max,
        sib_top3,
        sackin_norm,
        colless_norm,
        leapfrog_mean,
        kraft_excess,
        min_act,
        mrg_wmean,
        mrg_rel_wmean,
        mrg_top5_mean,
        mrg_top3_min,
        near2bp_rate,
        ins_gap_wmean,
        b05_rate,
        b05_wl1,
        b10_rate,
        b10_wl1,
        b20_rate,
        b20_topflip,
        k10_rate,
        k10_wl1,
        k10_topflip,
    ];
    let mut metrics = [0.0f32; N_TREE_METRICS];
    for i in 0..N_TREE_METRICS {
        metrics[i] = vals_f64[i] as f32;
    }

    FullTreeEval {
        metrics,
        hb,
        dir_pur_curve,
    }
}

/// 生成全部 37,044 个七段式结构化因子名 `<logic>__<dim>__<view>__<param>__<period>__<stat>__<cs>`。
pub fn huff4_merge_names() -> Vec<String> {
    let mut base_names: Vec<(String, String, String, String, String, String)> =
        Vec::with_capacity(N_BASE_TOTAL);

    // Block 1: Static periods & contrasts (4,752)
    for sp in &SPECS {
        for &pname in &STATIC_PERIOD_NAMES {
            for &(logic, view) in &TREE_METRIC_DEFS {
                base_names.push((
                    logic.to_string(),
                    sp.dim.to_string(),
                    view.to_string(),
                    sp.param.to_string(),
                    pname.to_string(),
                    "static".to_string(),
                ));
            }
        }
    }

    // Block 2: Logic D cross-sectional benchmark deviations (756)
    for sp in &SPECS {
        for &pname in &STATIC_PERIOD_NAMES[..N_STATIC_PERIODS] {
            for &ld_view in &LD_METRIC_VIEWS {
                base_names.push((
                    "LD_csdev".to_string(),
                    sp.dim.to_string(),
                    ld_view.to_string(),
                    sp.param.to_string(),
                    pname.to_string(),
                    "static".to_string(),
                ));
            }
        }
    }

    fn push_stat_group(
        out: &mut Vec<(String, String, String, String, String, String)>,
        sp: &SpecMeta,
        period_tag: &str,
        stat_tag: &str,
    ) {
        for &ti in &TRAJ_KEY_INDICES {
            let (logic, view) = TREE_METRIC_DEFS[ti];
            out.push((
                logic.to_string(),
                sp.dim.to_string(),
                view.to_string(),
                sp.param.to_string(),
                period_tag.to_string(),
                stat_tag.to_string(),
            ));
        }
    }

    // Helper for extract_features_col_major_f32 order
    let push_rolling_block =
        |out: &mut Vec<(String, String, String, String, String, String)>,
         sp: &SpecMeta,
         period_tag: &str,
         with_thr: bool,
         with_ext: bool| {
            for st in [
                "mean", "median", "std", "skew", "kurt", "p5", "p25", "p75", "p95", "iqr", "cv",
                "ac1", "ac1abs", "trend", "curv", "quad", "pdiff", "pratio",
            ] {
                push_stat_group(out, sp, period_tag, st);
            }
            if with_thr {
                push_stat_group(out, sp, period_tag, "abvp90");
                push_stat_group(out, sp, period_tag, "blwp10");
            }
            // Pairwise upper triangle correlations (45)
            for i in 0..N_TRAJ_KEYS {
                for j in (i + 1)..N_TRAJ_KEYS {
                    let (li, _) = TREE_METRIC_DEFS[TRAJ_KEY_INDICES[i]];
                    let (lj, _) = TREE_METRIC_DEFS[TRAJ_KEY_INDICES[j]];
                    let logic = if li == "LC_flip" || lj == "LC_flip" {
                        "LC_flip"
                    } else if li == "LB_geom" || lj == "LB_geom" {
                        "LB_geom"
                    } else {
                        "LA_camp"
                    };
                    let view = format!("cotraj_{}_{}", TRAJ_SHORT_TAGS[i], TRAJ_SHORT_TAGS[j]);
                    out.push((
                        logic.to_string(),
                        sp.dim.to_string(),
                        view,
                        sp.param.to_string(),
                        period_tag.to_string(),
                        "corr".to_string(),
                    ));
                }
            }
            for st in ["lz", "ent1d", "maxrng"] {
                push_stat_group(out, sp, period_tag, st);
            }
            if with_ext {
                for st in ["maxall", "open6mean", "hivolmean", "tail6max"] {
                    push_stat_group(out, sp, period_tag, st);
                }
            }
        };

    // Block 3a: w5m (3,780)
    for sp in &SPECS {
        push_rolling_block(&mut base_names, sp, "w5m", true, true);
    }
    // Block 3b: w15m (3,060)
    for sp in &SPECS {
        push_rolling_block(&mut base_names, sp, "w15m", false, false);
    }

    assert_eq!(base_names.len(), N_BASE_TOTAL);

    let mut full_names = Vec::with_capacity(N_FACTORS);
    for &cs in &CS_SUFFIXES {
        for (l, d, v, pm, pd, st) in &base_names {
            full_names.push(format!("{l}__{d}__{v}__{pm}__{pd}__{st}__{cs}"));
        }
    }
    assert_eq!(full_names.len(), N_FACTORS);
    full_names
}

const TOTAL_K: usize = 348; // 16*2 + 24*2 + 32*2 + 48*2 + 22*2 + 32*2
const TOTAL_STEPS: usize = 336; // TOTAL_K - 12
const TOTAL_COMP: usize = 324; // TOTAL_K - 24
const SPEC_K_OFF: [usize; N_SPECS] = [0, 16, 32, 56, 80, 112, 144, 192, 240, 262, 284, 316];
const SPEC_S_OFF: [usize; N_SPECS] = [0, 15, 30, 53, 76, 107, 138, 185, 232, 253, 274, 305];
const SPEC_C_OFF: [usize; N_SPECS] = [0, 14, 28, 50, 72, 102, 132, 178, 224, 244, 264, 294];

const STRIDE_RAW: usize = TOTAL_K * N_STATIC_PERIODS; // 2436
const STRIDE_WM: usize = TOTAL_STEPS * N_STATIC_PERIODS; // 2352
const STRIDE_MRG: usize = TOTAL_COMP * N_STATIC_PERIODS; // 2268

/// Compact per-stock metadata (~136 bytes, zero heap arrays inside)
struct StockMeta {
    code: String,
    n_trades: usize,
    total_turnover: f64,
    vol_5m: f64,
    valid_static: [[bool; N_STATIC_PERIODS]; N_SPECS],
}

/// Per-worker contiguous slab arena eliminating all per-stock Box/Vec heap allocations
struct WorkerArena {
    canon_idxs: Vec<usize>,
    metas: Vec<StockMeta>,
    base_slab: Vec<f32>,
    raw_slab: Vec<f64>,
    wm_slab: Vec<f64>,
    pur_slab: Vec<f64>,
    mrg_slab: Vec<f64>,
    cl_slab: Vec<u8>,
}

impl WorkerArena {
    fn with_stock_capacity(cap: usize) -> Self {
        Self {
            canon_idxs: Vec::with_capacity(cap),
            metas: Vec::with_capacity(cap),
            base_slab: Vec::with_capacity(cap * N_BASE_TOTAL),
            raw_slab: Vec::with_capacity(cap * STRIDE_RAW),
            wm_slab: Vec::with_capacity(cap * STRIDE_WM),
            pur_slab: Vec::with_capacity(cap * STRIDE_WM),
            mrg_slab: Vec::with_capacity(cap * STRIDE_MRG),
            cl_slab: Vec::with_capacity(cap * STRIDE_RAW),
        }
    }

    #[inline(always)]
    fn base_slice(&self, local_idx: usize) -> &[f32] {
        let o = local_idx * N_BASE_TOTAL;
        &self.base_slab[o..o + N_BASE_TOTAL]
    }

    #[inline(always)]
    fn base_slice_mut(&mut self, local_idx: usize) -> &mut [f32] {
        let o = local_idx * N_BASE_TOTAL;
        &mut self.base_slab[o..o + N_BASE_TOTAL]
    }

    #[inline(always)]
    fn raw_hist(&self, local_idx: usize, spec_idx: usize, p_idx: usize) -> &[f64] {
        let k = SPECS[spec_idx].k;
        let o = local_idx * STRIDE_RAW + p_idx * TOTAL_K + SPEC_K_OFF[spec_idx];
        &self.raw_slab[o..o + k]
    }

    #[inline(always)]
    fn wm(&self, local_idx: usize, spec_idx: usize, p_idx: usize) -> &[f64] {
        let ns = SPECS[spec_idx].k - 1;
        let o = local_idx * STRIDE_WM + p_idx * TOTAL_STEPS + SPEC_S_OFF[spec_idx];
        &self.wm_slab[o..o + ns]
    }

    #[inline(always)]
    fn pur(&self, local_idx: usize, spec_idx: usize, p_idx: usize) -> &[f64] {
        let ns = SPECS[spec_idx].k - 1;
        let o = local_idx * STRIDE_WM + p_idx * TOTAL_STEPS + SPEC_S_OFF[spec_idx];
        &self.pur_slab[o..o + ns]
    }

    #[inline(always)]
    fn mrg(&self, local_idx: usize, spec_idx: usize, p_idx: usize) -> &[f64] {
        let nc = SPECS[spec_idx].k - 2;
        let o = local_idx * STRIDE_MRG + p_idx * TOTAL_COMP + SPEC_C_OFF[spec_idx];
        &self.mrg_slab[o..o + nc]
    }

    #[inline(always)]
    fn cl(&self, local_idx: usize, spec_idx: usize, p_idx: usize) -> &[u8] {
        let k = SPECS[spec_idx].k;
        let o = local_idx * STRIDE_RAW + p_idx * TOTAL_K + SPEC_K_OFF[spec_idx];
        &self.cl_slab[o..o + k]
    }
}

const fn make_map_48_to_32() -> [u8; 48] {
    let mut m = [0u8; 48];
    let mut d = 0;
    while d < 2 {
        let mut imp3 = 0;
        while imp3 < 3 {
            let imp2 = if imp3 == 1 { 0 } else { 1 };
            let mut sz4 = 0;
            while sz4 < 4 {
                let mut urg = 0;
                while urg < 2 {
                    m[d * 24 + imp3 * 8 + sz4 * 2 + urg] =
                        (d * 16 + imp2 * 8 + sz4 * 2 + urg) as u8;
                    urg += 1;
                }
                sz4 += 1;
            }
            imp3 += 1;
        }
        d += 1;
    }
    m
}

const fn make_map_48_to_24() -> [u8; 48] {
    let mut m = [0u8; 48];
    let mut d = 0;
    while d < 2 {
        let mut imp3 = 0;
        while imp3 < 3 {
            let mut sz4 = 0;
            while sz4 < 4 {
                let sz2 = if sz4 >= 2 { 1 } else { 0 };
                let mut urg = 0;
                while urg < 2 {
                    m[d * 24 + imp3 * 8 + sz4 * 2 + urg] =
                        (d * 12 + imp3 * 4 + sz2 * 2 + urg) as u8;
                    urg += 1;
                }
                sz4 += 1;
            }
            imp3 += 1;
        }
        d += 1;
    }
    m
}

const fn make_map_48_to_16() -> [u8; 48] {
    let mut m = [0u8; 48];
    let mut d = 0;
    while d < 2 {
        let mut imp3 = 0;
        while imp3 < 3 {
            let imp2 = if imp3 == 1 { 0 } else { 1 };
            let mut sz4 = 0;
            while sz4 < 4 {
                let sz2 = if sz4 >= 2 { 1 } else { 0 };
                let mut urg = 0;
                while urg < 2 {
                    m[d * 24 + imp3 * 8 + sz4 * 2 + urg] =
                        (d * 8 + imp2 * 4 + sz2 * 2 + urg) as u8;
                    urg += 1;
                }
                sz4 += 1;
            }
            imp3 += 1;
        }
        d += 1;
    }
    m
}

const MAP_48_TO_32: [u8; 48] = make_map_48_to_32();
const MAP_48_TO_24: [u8; 48] = make_map_48_to_24();
const MAP_48_TO_16: [u8; 48] = make_map_48_to_16();

#[inline]
fn project_t48_to_spec(h48: &[f64; 48], spec_idx: usize, out: &mut [f64; 48]) {
    match spec_idx {
        6 | 7 => {
            *out = *h48;
        }
        4 | 5 => {
            out[..32].fill(0.0);
            for src in 0..48 {
                out[MAP_48_TO_32[src] as usize] += h48[src];
            }
        }
        2 | 3 => {
            out[..24].fill(0.0);
            for src in 0..48 {
                out[MAP_48_TO_24[src] as usize] += h48[src];
            }
        }
        0 | 1 => {
            out[..16].fill(0.0);
            for src in 0..48 {
                out[MAP_48_TO_16[src] as usize] += h48[src];
            }
        }
        _ => unreachable!(),
    }
}

#[inline]
fn quartiles_u64_bits(vals: &mut [u64]) -> (f64, f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mid = n / 2;
    vals.select_nth_unstable(mid);
    let q50 = f64::from_bits(vals[mid]);
    let q25 = if mid > 0 {
        let i25 = n / 4;
        vals[..mid].select_nth_unstable(i25);
        f64::from_bits(vals[i25])
    } else {
        q50
    };
    let q75 = if mid + 1 < n {
        let i75_rel = (3 * n) / 4 - (mid + 1);
        vals[mid + 1..].select_nth_unstable(i75_rel);
        f64::from_bits(vals[mid + 1 + i75_rel])
    } else {
        q50
    };
    (q25, q50, q75)
}

#[inline]
fn quartiles_f64(vals: &mut [f64]) -> (f64, f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, cmp);
    let q50 = vals[mid];
    let q25 = if mid > 0 {
        let i25 = n / 4;
        vals[..mid].select_nth_unstable_by(i25, cmp);
        vals[i25]
    } else {
        q50
    };
    let q75 = if mid + 1 < n {
        let i75_rel = (3 * n) / 4 - (mid + 1);
        vals[mid + 1..].select_nth_unstable_by(i75_rel, cmp);
        vals[mid + 1 + i75_rel]
    } else {
        q50
    };
    (q25, q50, q75)
}

/// Thread-local scratch with ALL large arrays directly heap-allocated (`Box<[T]>`),
/// keeping `size_of::<StockTlsScratch>()` at ~312 bytes so 2MB worker stacks never overflow.
struct StockTlsScratch {
    keys: Vec<u16>,
    tovs: Vec<f64>,
    tov_bits: Vec<u64>,
    tov_f64: Vec<f64>,
    urgs: Vec<i64>,
    urg_work: Vec<i64>,
    feat_out: Vec<f32>,
    bar_t48_cnt: Box<[[f64; 48]]>,
    bar_t48_amt: Box<[[f64; 48]]>,
    bar_ob22_vol: Box<[[f64; 48]]>,
    bar_ob22_act: Box<[[f64; 48]]>,
    bar_ob32_vol: Box<[[f64; 48]]>,
    bar_ob32_chg: Box<[[f64; 48]]>,
    proj_bars: Box<[[f64; 48]]>,
    cnt_u32: Box<[u32]>,
    amt_flat: Box<[f64]>,
}

impl StockTlsScratch {
    fn new() -> Self {
        Self {
            keys: Vec::with_capacity(65536),
            tovs: Vec::with_capacity(65536),
            tov_bits: Vec::with_capacity(65536),
            tov_f64: Vec::new(),
            urgs: Vec::with_capacity(65536),
            urg_work: Vec::with_capacity(65536),
            feat_out: Vec::with_capacity(320),
            bar_t48_cnt: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            bar_t48_amt: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            bar_ob22_vol: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            bar_ob22_act: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            bar_ob32_vol: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            bar_ob32_chg: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            proj_bars: vec![[0.0f64; 48]; N_BARS_5M].into_boxed_slice(),
            cnt_u32: vec![0u32; N_BARS_5M * 48].into_boxed_slice(),
            amt_flat: vec![0.0f64; N_BARS_5M * 48].into_boxed_slice(),
        }
    }
}

thread_local! {
    static STOCK_TLS: std::cell::RefCell<StockTlsScratch> =
        std::cell::RefCell::new(StockTlsScratch::new());
}

#[inline]
fn median_i64(vals: &mut [i64]) -> i64 {
    let n = vals.len();
    if n == 0 {
        return 0;
    }
    let mid = n / 2;
    vals.select_nth_unstable(mid);
    vals[mid]
}

fn compute_per_stock_into(
    canon_idx: usize,
    code: &str,
    date: i64,
    date_bytes: &[u8],
    all_tags: &[([i8; 48], [i8; 48], [i8; 48]); N_SPECS],
    arena: &mut WorkerArena,
) -> bool {
    let code_bytes = code.as_bytes();
    let code_norm = streaming_l2::norm_code(code_bytes);

    STOCK_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let tls: &mut StockTlsScratch = &mut guard;

        let mut bar_trd_num = [0usize; N_BARS_5M];
        let mut bar_trd_amt = [0.0f64; N_BARS_5M];
        let mut bar_open_px = [f64::NAN; N_BARS_5M];
        let mut bar_close_px = [f64::NAN; N_BARS_5M];
        let mut bar_snap_num = [0usize; N_BARS_5M];

        let mut n_trades = 0usize;
        let mut n_snaps = 0usize;
        let mut total_turnover = 0.0f64;
        let mut last_mkt_turnover = 0.0f64;

        tls.keys.clear();
        tls.tovs.clear();
        tls.tov_bits.clear();
        tls.urgs.clear();

        // --- 1. Stream & column-prune transaction CSV via canonical crate::fast_csv_reader ---
        let mut all_nonneg_finite = true;
        let mut trd_day_base_us = 0i64;
        let mut trd_tw = streaming_l2::TimeWindowCache::default();
        let mut cur_b5 = 0usize;
        let mut cur_b5_lo = i64::MAX;
        let mut cur_b5_hi = i64::MIN;
        let mut prev_px = 0.0f64;
        let mut last_dir = 1usize;

        let _ = reader::with_transaction_csv_lines(code, date, |line| {
            if line.is_empty() {
                return;
            }
            let mut pos = match streaming_l2::match_prefix_to_col3(
                line,
                code_bytes,
                code_norm,
                date,
                date_bytes,
            ) {
                Some(p) => p,
                None => return,
            };
            streaming_l2::skip_fields(line, &mut pos, 1); // time
            let exchtime_us = streaming_l2::next_exchtime_fast(line, &mut pos);
            let final_us = match trd_tw.adjust(exchtime_us) {
                Some(u) => u,
                None => return,
            };
            streaming_l2::skip_fields(line, &mut pos, 2); // localtime, index
            let f7 = streaming_l2::next_field(line, &mut pos); // price
            let f8 = streaming_l2::next_field(line, &mut pos); // volume
            let f9 = streaming_l2::next_field(line, &mut pos); // turnover
            let f10 = streaming_l2::next_field(line, &mut pos); // flag
            let flag = match f10 {
                b"32" => return,
                b"66" => 66,
                b"83" => 83,
                b"" => 0,
                other => {
                    let v = streaming_l2::parse_i64_fast(other) as i32;
                    if v == 32 {
                        return;
                    }
                    v
                }
            };

            if n_trades == 0 {
                trd_day_base_us = (final_us / 86_400_000_000) * 86_400_000_000 + 34_200_000_000;
            }
            n_trades += 1;

            let price = streaming_l2::parse_f64_onepass(f7);
            if !(price > 0.0) {
                return;
            }
            let volume = streaming_l2::parse_f64_onepass(f8);
            if !(volume > 0.0) {
                return;
            }
            let tv = streaming_l2::parse_f64_onepass(f9);

            streaming_l2::skip_fields(line, &mut pos, 2); // order_type, func_code
            let f13 = streaming_l2::next_field(line, &mut pos); // ask_order
            let f14 = streaming_l2::next_field(line, &mut pos); // bid_order
            let ask_order = streaming_l2::parse_i64_fast(f13);
            let bid_order = streaming_l2::parse_i64_fast(f14);

            total_turnover += tv;
            let b5 = if final_us >= cur_b5_lo && final_us < cur_b5_hi {
                cur_b5
            } else {
                let cont_us = (final_us - trd_day_base_us).max(0) as u64;
                let b = ((cont_us / 300_000_000) as usize).min(N_BARS_5M - 1);
                cur_b5 = b;
                cur_b5_lo = if b == 0 {
                    i64::MIN
                } else {
                    trd_day_base_us + (b as i64) * 300_000_000
                };
                cur_b5_hi = if b == N_BARS_5M - 1 {
                    i64::MAX
                } else {
                    trd_day_base_us + ((b + 1) as i64) * 300_000_000
                };
                b
            };

            if bar_open_px[b5].is_nan() {
                bar_open_px[b5] = price;
            }
            bar_close_px[b5] = price;
            bar_trd_num[b5] += 1;
            bar_trd_amt[b5] += tv;

            let dir_idx = if flag == 66 {
                1usize
            } else if flag == 83 {
                0usize
            } else if prev_px > 0.0 && price > prev_px + 1e-6 {
                1usize
            } else if prev_px > 0.0 && price < prev_px - 1e-6 {
                0usize
            } else {
                last_dir
            };
            last_dir = dir_idx;

            let imp3 = if prev_px <= 0.0 {
                1usize
            } else {
                let s_dp = if dir_idx == 1 {
                    price - prev_px
                } else {
                    prev_px - price
                };
                if s_dp > 1e-6 {
                    0usize
                } else if s_dp < -1e-6 {
                    2usize
                } else {
                    1usize
                }
            };
            prev_px = price;

            if !(tv >= 0.0 && tv.is_finite()) {
                all_nonneg_finite = false;
            }
            tls.keys.push((b5 * 6 + dir_idx * 3 + imp3) as u16);
            tls.tovs.push(tv);
            tls.tov_bits.push(tv.to_bits());
            tls.urgs.push((bid_order - ask_order).abs());
        });

        // Finish trade quartiles & branchless 48-leaf histogram accumulation
        if n_trades >= 10 {
            let n_valid_trd = tls.keys.len();
            tls.cnt_u32.fill(0);
            tls.amt_flat.fill(0.0);
            if n_valid_trd > 0 {
                let (q25, q50, q75) = if all_nonneg_finite {
                    quartiles_u64_bits(&mut tls.tov_bits)
                } else {
                    tls.tov_f64.clear();
                    tls.tov_f64.extend_from_slice(&tls.tovs);
                    quartiles_f64(&mut tls.tov_f64)
                };
                tls.urg_work.clear();
                tls.urg_work.extend_from_slice(&tls.urgs);
                let u50 = median_i64(&mut tls.urg_work);

                let keys = &tls.keys[..n_valid_trd];
                let tovs = &tls.tovs[..n_valid_trd];
                let urgs = &tls.urgs[..n_valid_trd];
                for i in 0..n_valid_trd {
                    let tv = tovs[i];
                    let sz4 = (tv > q25) as usize + (tv > q50) as usize + (tv > q75) as usize;
                    let urg2 = (urgs[i] > u50) as usize;
                    let slot = ((keys[i] as usize) << 3) | (sz4 << 1) | urg2;
                    tls.cnt_u32[slot] += 1;
                    tls.amt_flat[slot] += tv;
                }
            }
            for b in 0..N_BARS_5M {
                let base = b * 48;
                for j in 0..48 {
                    tls.bar_t48_cnt[b][j] = tls.cnt_u32[base + j] as f64;
                    tls.bar_t48_amt[b][j] = tls.amt_flat[base + j];
                }
            }
        } else {
            total_turnover = 0.0;
            bar_trd_num.fill(0);
            bar_trd_amt.fill(0.0);
            bar_open_px.fill(f64::NAN);
            bar_close_px.fill(f64::NAN);
            for b in 0..N_BARS_5M {
                tls.bar_t48_cnt[b].fill(0.0);
                tls.bar_t48_amt[b].fill(0.0);
            }
        }

        // --- 2. Stream & column-prune market CSV via canonical crate::fast_csv_reader ---
        for b in 0..N_BARS_5M {
            tls.bar_ob22_vol[b][..22].fill(0.0);
            tls.bar_ob22_act[b][..22].fill(0.0);
            tls.bar_ob32_vol[b][..32].fill(0.0);
            tls.bar_ob32_chg[b][..32].fill(0.0);
        }
        let mut mkt_day_base_us = 0i64;
        let mut mkt_tw = streaming_l2::TimeWindowCache::default();
        let mut mkt_b5 = 0usize;
        let mut mkt_b5_lo = i64::MAX;
        let mut mkt_b5_hi = i64::MIN;
        let mut prev_tov = 0.0f64;
        let mut prev_ap1 = 0.0f64;
        let mut prev_bp1 = 0.0f64;
        let mut prev_av1 = 0.0f64;
        let mut prev_bv1 = 0.0f64;
        let mut prev_az = [0.0f64; 4];
        let mut prev_bz = [0.0f64; 4];

        let _ = reader::with_market_csv_lines(code, date, |line| {
            if line.is_empty() {
                return;
            }
            let mut pos = match streaming_l2::match_prefix_to_col3(
                line,
                code_bytes,
                code_norm,
                date,
                date_bytes,
            ) {
                Some(p) => p,
                None => return,
            };
            streaming_l2::skip_fields(line, &mut pos, 1); // time
            let exchtime_us = streaming_l2::next_exchtime_fast(line, &mut pos);
            let final_us = match mkt_tw.adjust(exchtime_us) {
                Some(u) => u,
                None => return,
            };

            // Skip cols 5..=14 (10 fields: localtime..volume)
            streaming_l2::skip_fields(line, &mut pos, 10);
            let f15 = streaming_l2::next_field(line, &mut pos); // turnover
            streaming_l2::skip_fields(line, &mut pos, 3); // num_trades, weighted_ask_prc, weighted_bid_prc
            let f19 = streaming_l2::next_field(line, &mut pos); // total_ask_vol
            let f20 = streaming_l2::next_field(line, &mut pos); // total_bid_vol
            let f21 = streaming_l2::next_field(line, &mut pos); // ask_prc1
            let f22 = streaming_l2::next_field(line, &mut pos); // ask_vol1
            let f23 = streaming_l2::next_field(line, &mut pos); // bid_prc1
            let f24 = streaming_l2::next_field(line, &mut pos); // bid_vol1

            let ap1 = streaming_l2::parse_f64_onepass(f21);
            if ap1 == 0.0 {
                return;
            }
            let bp1 = streaming_l2::parse_f64_onepass(f23);
            if bp1 == 0.0 {
                return;
            }

            let turnover = streaming_l2::parse_f64_onepass(f15);
            let total_ask_vol = streaming_l2::parse_f64_onepass(f19);
            let total_bid_vol = streaming_l2::parse_f64_onepass(f20);

            let mut ask_vols = [0.0f64; 10];
            let mut bid_vols = [0.0f64; 10];
            ask_vols[0] = streaming_l2::parse_f64_onepass(f22);
            bid_vols[0] = streaming_l2::parse_f64_onepass(f24);
            for lv in 1..10 {
                streaming_l2::skip_fields(line, &mut pos, 1); // ask_prc[lv]
                ask_vols[lv] =
                    streaming_l2::parse_f64_onepass(streaming_l2::next_field(line, &mut pos));
                streaming_l2::skip_fields(line, &mut pos, 1); // bid_prc[lv]
                bid_vols[lv] =
                    streaming_l2::parse_f64_onepass(streaming_l2::next_field(line, &mut pos));
            }

            let si = n_snaps;
            n_snaps += 1;
            last_mkt_turnover = turnover;
            if si == 0 {
                mkt_day_base_us = (final_us / 86_400_000_000) * 86_400_000_000 + 34_200_000_000;
            }
            let b5 = if final_us >= mkt_b5_lo && final_us < mkt_b5_hi {
                mkt_b5
            } else {
                let cont_us = (final_us - mkt_day_base_us).max(0) as u64;
                let b = ((cont_us / 300_000_000) as usize).min(N_BARS_5M - 1);
                mkt_b5 = b;
                mkt_b5_lo = if b == 0 {
                    i64::MIN
                } else {
                    mkt_day_base_us + (b as i64) * 300_000_000
                };
                mkt_b5_hi = if b == N_BARS_5M - 1 {
                    i64::MAX
                } else {
                    mkt_day_base_us + ((b + 1) as i64) * 300_000_000
                };
                b
            };
            bar_snap_num[b5] += 1;

            let dtov = if si == 0 {
                0.0
            } else {
                (turnover - prev_tov).max(0.0)
            };
            prev_tov = turnover;
            let act_w = if dtov == 0.0 {
                1.0
            } else {
                1.0 + (dtov / 1000.0).ln_1p()
            };

            let mut sum_a10 = 0.0f64;
            let mut sum_b10 = 0.0f64;
            let dst_v = &mut tls.bar_ob22_vol[b5];
            let dst_a = &mut tls.bar_ob22_act[b5];
            for lv in 0..10 {
                let av = ask_vols[lv].max(0.0);
                let bv = bid_vols[lv].max(0.0);
                sum_a10 += av;
                sum_b10 += bv;
                dst_v[lv] += av;
                dst_a[lv] += av * act_w;
                dst_v[11 + lv] += bv;
                dst_a[11 + lv] += bv * act_w;
            }
            let beyond_a = (total_ask_vol - sum_a10).max(0.0);
            let beyond_b = (total_bid_vol - sum_b10).max(0.0);
            dst_v[10] += beyond_a;
            dst_a[10] += beyond_a * act_w;
            dst_v[21] += beyond_b;
            dst_a[21] += beyond_b * act_w;

            let mut az2 = 0.0f64;
            let mut bz2 = 0.0f64;
            for lv in 3..10 {
                az2 += ask_vols[lv].max(0.0);
                bz2 += bid_vols[lv].max(0.0);
            }
            let az = [
                ask_vols[0].max(0.0),
                (ask_vols[1] + ask_vols[2]).max(0.0),
                az2,
                beyond_a,
            ];
            let bz = [
                bid_vols[0].max(0.0),
                (bid_vols[1] + bid_vols[2]).max(0.0),
                bz2,
                beyond_b,
            ];

            let (dyn_a, dyn_b) = if si == 0 {
                (2usize, 2usize)
            } else {
                let da = if ap1 < prev_ap1 - 1e-6 {
                    0
                } else if (ap1 - prev_ap1).abs() <= 1e-6 && ask_vols[0] > prev_av1 + 1e-6 {
                    1
                } else if (ap1 - prev_ap1).abs() <= 1e-6 && (ask_vols[0] - prev_av1).abs() <= 1e-6 {
                    2
                } else {
                    3
                };
                let db = if bp1 > prev_bp1 + 1e-6 {
                    0
                } else if (bp1 - prev_bp1).abs() <= 1e-6 && bid_vols[0] > prev_bv1 + 1e-6 {
                    1
                } else if (bp1 - prev_bp1).abs() <= 1e-6 && (bid_vols[0] - prev_bv1).abs() <= 1e-6 {
                    2
                } else {
                    3
                };
                (da, db)
            };

            let ob32_v = &mut tls.bar_ob32_vol[b5];
            let ob32_c = &mut tls.bar_ob32_chg[b5];
            for z in 0..4 {
                let idx_a = z * 4 + dyn_a;
                let idx_b = 16 + z * 4 + dyn_b;
                ob32_v[idx_a] += az[z];
                ob32_v[idx_b] += bz[z];
                let chg_a = if si == 0 {
                    0.01 * az[z]
                } else {
                    (az[z] - prev_az[z]).abs() + 0.01 * az[z]
                };
                let chg_b = if si == 0 {
                    0.01 * bz[z]
                } else {
                    (bz[z] - prev_bz[z]).abs() + 0.01 * bz[z]
                };
                ob32_c[idx_a] += chg_a;
                ob32_c[idx_b] += chg_b;
            }
            prev_ap1 = ap1;
            prev_bp1 = bp1;
            prev_av1 = ask_vols[0];
            prev_bv1 = bid_vols[0];
            prev_az = az;
            prev_bz = bz;
        });

        if n_trades < 10 && n_snaps < 5 {
            return false;
        }

        if n_snaps < 5 {
            for b in 0..N_BARS_5M {
                tls.bar_ob22_vol[b][..22].fill(0.0);
                tls.bar_ob22_act[b][..22].fill(0.0);
                tls.bar_ob32_vol[b][..32].fill(0.0);
                tls.bar_ob32_chg[b][..32].fill(0.0);
            }
            bar_snap_num = [0usize; N_BARS_5M];
        } else if n_trades < 10 {
            total_turnover = last_mkt_turnover.max(0.0);
        }

        // Compute 5m return volatility
        let mut rets_5m = [0.0f64; N_BARS_5M];
        let mut n_ret = 0usize;
        let mut prev_close = f64::NAN;
        for b in 0..N_BARS_5M {
            let c = bar_close_px[b];
            if c.is_finite() && c > 0.0 {
                if prev_close.is_finite() && prev_close > 0.0 {
                    rets_5m[n_ret] = (c / prev_close).ln();
                    n_ret += 1;
                } else if bar_open_px[b].is_finite() && bar_open_px[b] > 0.0 {
                    rets_5m[n_ret] = (c / bar_open_px[b]).ln();
                    n_ret += 1;
                }
                prev_close = c;
            }
        }
        let vol_5m = if n_ret >= 2 {
            let m = rets_5m[..n_ret].iter().sum::<f64>() / (n_ret as f64);
            let v = rets_5m[..n_ret]
                .iter()
                .map(|&r| (r - m) * (r - m))
                .sum::<f64>()
                / ((n_ret - 1) as f64);
            v.sqrt()
        } else {
            f64::NAN
        };

        // Identify Top-8 high-activity/volatility 5m bars
        let mut bar_rank_idx: [usize; N_BARS_5M] = core::array::from_fn(|i| i);
        bar_rank_idx.sort_unstable_by(|&a, &b| {
            bar_trd_amt[b]
                .partial_cmp(&bar_trd_amt[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut is_hivol_bar = [false; N_BARS_5M];
        for &bi in &bar_rank_idx[..8] {
            if bar_trd_amt[bi] > 0.0 || bar_snap_num[bi] >= 3 {
                is_hivol_bar[bi] = true;
            }
        }

        // Allocate slot IN-PLACE inside worker's pre-allocated contiguous slab (ZERO Box/Vec malloc)
        let base_start = arena.base_slab.len();
        arena.base_slab.resize(base_start + N_BASE_TOTAL, f32::NAN);
        let raw_start = arena.raw_slab.len();
        arena.raw_slab.resize(raw_start + STRIDE_RAW, 0.0);
        let wm_start = arena.wm_slab.len();
        arena.wm_slab.resize(wm_start + STRIDE_WM, 0.0);
        let pur_start = arena.pur_slab.len();
        arena.pur_slab.resize(pur_start + STRIDE_WM, 0.0);
        let mrg_start = arena.mrg_slab.len();
        arena.mrg_slab.resize(mrg_start + STRIDE_MRG, 0.0);
        let cl_start = arena.cl_slab.len();
        arena.cl_slab.resize(cl_start + STRIDE_RAW, 0u8);

        let base_vals = &mut arena.base_slab[base_start..base_start + N_BASE_TOTAL];
        let raw_dst = &mut arena.raw_slab[raw_start..raw_start + STRIDE_RAW];
        let wm_dst = &mut arena.wm_slab[wm_start..wm_start + STRIDE_WM];
        let pur_dst = &mut arena.pur_slab[pur_start..pur_start + STRIDE_WM];
        let mrg_dst = &mut arena.mrg_slab[mrg_start..mrg_start + STRIDE_MRG];
        let cl_dst = &mut arena.cl_slab[cl_start..cl_start + STRIDE_RAW];

        let mut valid_static = [[false; N_STATIC_PERIODS]; N_SPECS];

        const PERIOD_RANGES: [(usize, usize); N_STATIC_PERIODS] = [
            (0, 48),
            (0, 6),
            (6, 18),
            (18, 24),
            (24, 30),
            (30, 42),
            (42, 48),
        ];

        with_tls_scratch(|sc| {
            for spec_idx in 0..N_SPECS {
                let spec = SPECS[spec_idx];
                let k = spec.k;
                let n_steps = k - 1;
                let n_comp = k - 2;
                let (ref t_dir, ref t_sz, ref t_agg) = all_tags[spec_idx];
                let min_events_static = if spec.is_ob { 5usize } else { 10usize };
                let min_events_bar = if spec.is_ob { 3usize } else { 5usize };

                let (bars_ref, ev_ref): (&[[f64; 48]], &[usize; N_BARS_5M]) = match spec_idx {
                    0 | 2 | 4 => {
                        for b in 0..N_BARS_5M {
                            project_t48_to_spec(
                                &tls.bar_t48_cnt[b],
                                spec_idx,
                                &mut tls.proj_bars[b],
                            );
                        }
                        (&tls.proj_bars[..], &bar_trd_num)
                    }
                    1 | 3 | 5 => {
                        for b in 0..N_BARS_5M {
                            project_t48_to_spec(
                                &tls.bar_t48_amt[b],
                                spec_idx,
                                &mut tls.proj_bars[b],
                            );
                        }
                        (&tls.proj_bars[..], &bar_trd_num)
                    }
                    6 => (&tls.bar_t48_cnt[..], &bar_trd_num),
                    7 => (&tls.bar_t48_amt[..], &bar_trd_num),
                    8 => (&tls.bar_ob22_vol[..], &bar_snap_num),
                    9 => (&tls.bar_ob22_act[..], &bar_snap_num),
                    10 => (&tls.bar_ob32_vol[..], &bar_snap_num),
                    11 => (&tls.bar_ob32_chg[..], &bar_snap_num),
                    _ => unreachable!(),
                };

                // --- 1. Static Periods + Contrasts ---
                let mut static_evals: [Option<[f32; N_TREE_METRICS]>; N_STATIC_PERIODS] =
                    [None; N_STATIC_PERIODS];
                for p_idx in 0..N_STATIC_PERIODS {
                    let (b0, b1) = PERIOD_RANGES[p_idx];
                    let mut sum_h = [0.0f64; 48];
                    let mut n_ev = 0usize;
                    for b in b0..b1 {
                        n_ev += ev_ref[b];
                        let src = &bars_ref[b];
                        for j in 0..k {
                            sum_h[j] += src[j];
                        }
                    }
                    let tot_w: f64 = sum_h[..k].iter().sum();
                    if n_ev >= min_events_static && tot_w > 0.0 {
                        let ev = evaluate_tree_full(&sum_h[..k], spec_idx, t_dir, t_sz, t_agg);
                        static_evals[p_idx] = Some(ev.metrics);
                        valid_static[spec_idx][p_idx] = true;

                        let k_off = p_idx * TOTAL_K + SPEC_K_OFF[spec_idx];
                        let s_off = p_idx * TOTAL_STEPS + SPEC_S_OFF[spec_idx];
                        let c_off = p_idx * TOTAL_COMP + SPEC_C_OFF[spec_idx];
                        raw_dst[k_off..k_off + k].copy_from_slice(&sum_h[..k]);
                        wm_dst[s_off..s_off + n_steps].copy_from_slice(&ev.hb.wm[..n_steps]);
                        pur_dst[s_off..s_off + n_steps]
                            .copy_from_slice(&ev.dir_pur_curve[..n_steps]);
                        mrg_dst[c_off..c_off + n_comp].copy_from_slice(&ev.hb.delta_m[..n_comp]);
                        cl_dst[k_off..k_off + k].copy_from_slice(&ev.hb.code_len[..k]);

                        let base_off = (spec_idx * N_STATIC_SLICES + p_idx) * N_TREE_METRICS;
                        base_vals[base_off..base_off + N_TREE_METRICS]
                            .copy_from_slice(&ev.metrics);
                    }
                }

                // Contrast slice 7: d_tail_open = tail27 (6) - open30 (1)
                if let (Some(m_tail), Some(m_open)) = (static_evals[6], static_evals[1]) {
                    let off = (spec_idx * N_STATIC_SLICES + 7) * N_TREE_METRICS;
                    for j in 0..N_TREE_METRICS {
                        base_vals[off + j] = m_tail[j] - m_open[j];
                    }
                }

                // Contrast slice 8: d_pm_am = afternoon(24..48) - morning(0..24)
                {
                    let mut h_am = [0.0f64; 48];
                    let mut h_pm = [0.0f64; 48];
                    let (mut ev_am, mut ev_pm) = (0usize, 0usize);
                    for b in 0..24 {
                        ev_am += ev_ref[b];
                        let src = &bars_ref[b];
                        for j in 0..k {
                            h_am[j] += src[j];
                        }
                    }
                    for b in 24..48 {
                        ev_pm += ev_ref[b];
                        let src = &bars_ref[b];
                        for j in 0..k {
                            h_pm[j] += src[j];
                        }
                    }
                    let tot_am: f64 = h_am[..k].iter().sum();
                    let tot_pm: f64 = h_pm[..k].iter().sum();
                    if ev_am >= min_events_static
                        && ev_pm >= min_events_static
                        && tot_am > 0.0
                        && tot_pm > 0.0
                    {
                        let res_am = evaluate_tree_full(&h_am[..k], spec_idx, t_dir, t_sz, t_agg);
                        let res_pm = evaluate_tree_full(&h_pm[..k], spec_idx, t_dir, t_sz, t_agg);
                        let off = (spec_idx * N_STATIC_SLICES + 8) * N_TREE_METRICS;
                        for j in 0..N_TREE_METRICS {
                            base_vals[off + j] = res_pm.metrics[j] - res_am.metrics[j];
                        }
                    }
                }

                // --- 2. Rolling 5-minute bars (48 rows × 10 trajectories, column-major) ---
                let mut col_5m = [f32::NAN; N_TRAJ_KEYS * N_BARS_5M];
                let mut valid_5m_bars = 0usize;
                for b in 0..N_BARS_5M {
                    let n_ev = ev_ref[b];
                    if n_ev >= min_events_bar {
                        let bh = &bars_ref[b][..k];
                        let tot_w: f64 = bh.iter().sum();
                        if tot_w > 0.0 {
                            valid_5m_bars += 1;
                            let tj = evaluate_tree_traj10(bh, k, t_dir);
                            for c in 0..N_TRAJ_KEYS {
                                col_5m[c * N_BARS_5M + b] = tj[c];
                            }
                        }
                    }
                }
                if valid_5m_bars >= 4 {
                    extract_features_col_major_f32(
                        &col_5m,
                        N_BARS_5M,
                        N_TRAJ_KEYS,
                        true,
                        true,
                        sc,
                        &mut tls.feat_out,
                    );
                    let w5_off = N_BASE_STATIC + N_BASE_LD + spec_idx * N_W5M_PER_SPEC;
                    base_vals[w5_off..w5_off + N_W5M_FEATS_CORE].copy_from_slice(&tls.feat_out);

                    let ext_off = w5_off + N_W5M_FEATS_CORE;
                    for c in 0..N_TRAJ_KEYS {
                        let slice = &col_5m[c * N_BARS_5M..(c + 1) * N_BARS_5M];
                        let mut mx = f32::NEG_INFINITY;
                        let mut op6_sum = 0.0f32;
                        let mut op6_n = 0usize;
                        let mut hv_sum = 0.0f32;
                        let mut hv_n = 0usize;
                        let mut t6_mx = f32::NEG_INFINITY;
                        for b in 0..N_BARS_5M {
                            let v = slice[b];
                            if v.is_finite() {
                                if v > mx {
                                    mx = v;
                                }
                                if b < 6 {
                                    op6_sum += v;
                                    op6_n += 1;
                                }
                                if is_hivol_bar[b] {
                                    hv_sum += v;
                                    hv_n += 1;
                                }
                                if b >= 42 && v > t6_mx {
                                    t6_mx = v;
                                }
                            }
                        }
                        base_vals[ext_off + c] = if mx.is_finite() { mx } else { f32::NAN };
                        base_vals[ext_off + N_TRAJ_KEYS + c] = if op6_n > 0 {
                            op6_sum / (op6_n as f32)
                        } else {
                            f32::NAN
                        };
                        base_vals[ext_off + 2 * N_TRAJ_KEYS + c] = if hv_n > 0 {
                            hv_sum / (hv_n as f32)
                        } else {
                            f32::NAN
                        };
                        base_vals[ext_off + 3 * N_TRAJ_KEYS + c] =
                            if t6_mx.is_finite() { t6_mx } else { f32::NAN };
                    }
                }

                // --- 3. Rolling 15-minute bars (16 rows × 10 trajectories, column-major) ---
                let mut col_15m = [f32::NAN; N_TRAJ_KEYS * N_BARS_15M];
                let mut valid_15m_bars = 0usize;
                for b15 in 0..N_BARS_15M {
                    let b0 = b15 * 3;
                    let n_ev = ev_ref[b0] + ev_ref[b0 + 1] + ev_ref[b0 + 2];
                    if n_ev >= min_events_bar {
                        let mut h15 = [0.0f64; 48];
                        let s0 = &bars_ref[b0];
                        let s1 = &bars_ref[b0 + 1];
                        let s2 = &bars_ref[b0 + 2];
                        let mut tot_w = 0.0f64;
                        for j in 0..k {
                            let v = (s0[j] + s1[j]) + s2[j];
                            h15[j] = v;
                            tot_w += v;
                        }
                        if tot_w > 0.0 {
                            valid_15m_bars += 1;
                            let tj = evaluate_tree_traj10(&h15[..k], k, t_dir);
                            for c in 0..N_TRAJ_KEYS {
                                col_15m[c * N_BARS_15M + b15] = tj[c];
                            }
                        }
                    }
                }
                if valid_15m_bars >= 4 {
                    extract_features_col_major_f32(
                        &col_15m,
                        N_BARS_15M,
                        N_TRAJ_KEYS,
                        false,
                        true,
                        sc,
                        &mut tls.feat_out,
                    );
                    let w15_off =
                        N_BASE_STATIC + N_BASE_LD + N_BASE_W5M + spec_idx * N_W15M_PER_SPEC;
                    base_vals[w15_off..w15_off + N_W15M_PER_SPEC].copy_from_slice(&tls.feat_out);
                }
            }
        });

        arena.canon_idxs.push(canon_idx);
        arena.metas.push(StockMeta {
            code: code.to_string(),
            n_trades,
            total_turnover,
            vol_5m,
            valid_static,
        });
        true
    })
}

/// Solve 4x4 linear system A x = b with partial pivoting.
fn solve4_f64(mut a: [[f64; 5]; 4]) -> Option<[f64; 4]> {
    for i in 0..4 {
        let mut piv = i;
        let mut max_v = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > max_v {
                max_v = row[i].abs();
                piv = r;
            }
        }
        if max_v < 1e-14 {
            return None;
        }
        if piv != i {
            a.swap(i, piv);
        }
        let inv = 1.0 / a[i][i];
        for c in i..5 {
            a[i][c] *= inv;
        }
        for r in 0..4 {
            if r != i {
                let f = a[r][i];
                if f != 0.0 {
                    for c in i..5 {
                        a[r][c] -= f * a[i][c];
                    }
                }
            }
        }
    }
    Some([a[0][4], a[1][4], a[2][4], a[3][4]])
}

/// 严格按 `symbol_map.csv` 白名单枚举当日逐笔/盘口候选股票（升序），并查询文件字节长度供 LPT 调度。
/// 白名单缺失、空表或含非法代码时立即返回 `Err`，绝不静默退化。
fn candidate_codes_with_sizes(date: i64) -> std::io::Result<Vec<(String, u64)>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    crate::genedp_common::load_symbol_whitelist(&sym_map)
        .map_err(crate::genedp_common::invalid)?;
    let trd = crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction");
    let mkt = crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data");
    let codes: Vec<String> = match (trd, mkt) {
        (Ok((tc, _, _)), Ok((mc, _, _))) => {
            let mut set = BTreeSet::new();
            set.extend(tc);
            set.extend(mc);
            set.into_iter().collect()
        }
        (Ok((tc, _, _)), Err(_)) => tc,
        (Err(_), Ok((mc, _, _))) => mc,
        (Err(e1), Err(e2)) => {
            return Err(crate::genedp_common::invalid(format!(
                "日期 {date} 的 Level2 目录读取失败: transaction=({e1}); market_data=({e2})"
            )));
        }
    };
    let sized: Vec<(String, u64)> = codes
        .into_par_iter()
        .map(|code| {
            let sz = reader::transaction_csv_file_size(&code, date)
                .saturating_add(reader::market_csv_file_size(&code, date));
            (code, sz)
        })
        .collect();
    Ok(sized)
}

/// 核心唯一真相源：读当日全市场原始逐笔与盘口数据 → 逐股搭树解剖与日内轨迹 → 逻辑 D 横截面基准偏离 →
/// 全市场 Z-score 与活跃度中性残差（`actres`）。
/// 返回 `(股票代码, 行优先展平的因子值)`，每股 `N_FACTORS`（37,044）列。使用当前 rayon 线程池并行。
pub fn compute_huff4_merge_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let all_tags: [([i8; 48], [i8; 48], [i8; 48]); N_SPECS] =
        core::array::from_fn(leaf_tags_for_spec);
    let date_str = date.to_string();
    let date_bytes = date_str.as_bytes();

    let codes = candidate_codes_with_sizes(date)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 当日无有效白名单股票文件"
        )));
    }

    // Stage 1+2: Parallel per-stock streaming & tree anatomy with LPT largest-first scheduling + WorkerArena
    let n_threads = rayon::current_num_threads().max(1);
    let n_cand = codes.len();
    let mut work_order: Vec<usize> = (0..n_cand).collect();
    work_order.sort_unstable_by(|&a, &b| codes[b].1.cmp(&codes[a].1).then_with(|| a.cmp(&b)));
    let next_work = AtomicUsize::new(0);
    let cap_per_worker = (n_cand / n_threads + 96).min(n_cand.max(1));

    let mut arenas: Vec<WorkerArena> = (0..n_threads)
        .into_par_iter()
        .map(|_| {
            if next_work.load(Ordering::Relaxed) >= n_cand {
                return WorkerArena::with_stock_capacity(0);
            }
            let mut arena = WorkerArena::with_stock_capacity(cap_per_worker);
            loop {
                let w = next_work.fetch_add(1, Ordering::Relaxed);
                if w >= n_cand {
                    break;
                }
                let canon_idx = work_order[w];
                compute_per_stock_into(
                    canon_idx,
                    &codes[canon_idx].0,
                    date,
                    date_bytes,
                    &all_tags,
                    &mut arena,
                );
            }
            arena
        })
        .collect();

    // Build canonical valid-stock index map -> (worker_id, local_idx) without copying slab data
    let mut canon_entries: Vec<(usize, usize, usize)> = Vec::with_capacity(n_cand);
    for (wid, a) in arenas.iter().enumerate() {
        for (li, &cidx) in a.canon_idxs.iter().enumerate() {
            canon_entries.push((cidx, wid, li));
        }
    }
    canon_entries.sort_unstable_by_key(|&(cidx, _, _)| cidx);
    let loc: Vec<(usize, usize)> = canon_entries
        .into_iter()
        .map(|(_, wid, li)| (wid, li))
        .collect();
    let n_valid = loc.len();
    if n_valid < 2 {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 有效股票数不足 2 只（实际 {n_valid} 只）"
        )));
    }
    let mut rev_valid_idx: Vec<Vec<usize>> = arenas
        .iter()
        .map(|a| vec![0usize; a.metas.len()])
        .collect();
    for (vi, &(wid, li)) in loc.iter().enumerate() {
        rev_valid_idx[wid][li] = vi;
    }

    // Stage 3a: Logic D — Cross-Sectional Market Confluence Tree & Activity-Decile Peer Curves
    let mut order_by_trd: Vec<usize> = (0..n_valid).collect();
    order_by_trd.sort_unstable_by(|&a, &b| {
        let (wa, la) = loc[a];
        let (wb, lb) = loc[b];
        arenas[wa].metas[la]
            .n_trades
            .cmp(&arenas[wb].metas[lb].n_trades)
            .then_with(|| arenas[wa].metas[la].code.cmp(&arenas[wb].metas[lb].code))
    });
    let mut trd_decile = vec![0usize; n_valid];
    for (rank, &si) in order_by_trd.iter().enumerate() {
        trd_decile[si] = (rank * 10) / n_valid;
    }

    // Parallelize all 84 independent (spec_idx, p_idx) cross-sectional pairs
    let ld_results: Vec<(usize, usize, Option<Vec<[f32; N_LD_METRICS]>>)> =
        (0..(N_SPECS * N_STATIC_PERIODS))
            .into_par_iter()
            .map(|sp_id| {
                let spec_idx = sp_id / N_STATIC_PERIODS;
                let p_idx = sp_id % N_STATIC_PERIODS;
                let k = SPECS[spec_idx].k;
                let n_steps = k - 1;
                let nf = n_steps as f64;
                let n_comp = k - 2;

                let mut mkt_hist = [0.0f64; 48];
                let mut mkt_cnt = 0usize;

                let mut grp_wm = [[0.0f64; 48]; 10];
                let mut grp_pur = [[0.0f64; 48]; 10];
                let mut grp_mrg = [[0.0f64; 48]; 10];
                let mut grp_cl = [[0.0f64; 48]; 10];
                let mut grp_n = [0usize; 10];

                for i in 0..n_valid {
                    let (wid, li) = loc[i];
                    let ar = &arenas[wid];
                    if ar.metas[li].valid_static[spec_idx][p_idx] {
                        mkt_cnt += 1;
                        let rh = ar.raw_hist(li, spec_idx, p_idx);
                        let tot: f64 = rh.iter().sum();
                        if tot > 0.0 {
                            for j in 0..k {
                                mkt_hist[j] += rh[j] / tot;
                            }
                        }
                        let g = trd_decile[i];
                        grp_n[g] += 1;
                        let swm = ar.wm(li, spec_idx, p_idx);
                        let spur = ar.pur(li, spec_idx, p_idx);
                        let smrg = ar.mrg(li, spec_idx, p_idx);
                        let scl = ar.cl(li, spec_idx, p_idx);
                        for m in 0..n_steps {
                            grp_wm[g][m] += swm[m];
                            grp_pur[g][m] += spur[m];
                        }
                        for m in 0..n_comp {
                            grp_mrg[g][m] += smrg[m];
                        }
                        for j in 0..k {
                            grp_cl[g][j] += scl[j] as f64;
                        }
                    }
                }
                if mkt_cnt < 5 {
                    return (spec_idx, p_idx, None);
                }

                let mkt_hb = build_huffman_exact(&mkt_hist[..k], k, false);

                for g in 0..10 {
                    if grp_n[g] > 0 {
                        let inv = 1.0 / (grp_n[g] as f64);
                        for m in 0..n_steps {
                            grp_wm[g][m] *= inv;
                            grp_pur[g][m] *= inv;
                        }
                        for m in 0..n_comp {
                            grp_mrg[g][m] *= inv;
                        }
                        for j in 0..k {
                            grp_cl[g][j] *= inv;
                        }
                    }
                }

                let top_q_start = (3 * n_steps) / 4;
                let inv_nf = 1.0 / nf;
                let inv_top = 1.0 / ((n_steps - top_q_start).max(1) as f64);
                let inv_pur = 1.0 / ((n_steps - 1).max(1) as f64);
                let inv_comp = 1.0 / (n_comp.max(1) as f64);
                let inv_k = 1.0 / (k as f64);
                let mut per_stock_ld = vec![[f32::NAN; N_LD_METRICS]; n_valid];

                for i in 0..n_valid {
                    let (wid, li) = loc[i];
                    let ar = &arenas[wid];
                    if !ar.metas[li].valid_static[spec_idx][p_idx] {
                        continue;
                    }
                    let g = trd_decile[i];
                    let swm = ar.wm(li, spec_idx, p_idx);
                    let spur = ar.pur(li, spec_idx, p_idx);
                    let smrg = ar.mrg(li, spec_idx, p_idx);
                    let scl = ar.cl(li, spec_idx, p_idx);

                    let (mut l1_mkt, mut sgn_mkt, mut max_mkt) = (0.0f64, 0.0f64, 0.0f64);
                    let (mut l1_grp, mut sgn_grp, mut top_grp) = (0.0f64, 0.0f64, 0.0f64);
                    let mut pur_res = 0.0f64;
                    let mut mrg_res = 0.0f64;

                    for m in 0..n_steps {
                        let dm = swm[m] - mkt_hb.wm[m];
                        let adm = dm.abs();
                        l1_mkt += adm;
                        sgn_mkt += dm;
                        if adm > max_mkt {
                            max_mkt = adm;
                        }

                        let dg = swm[m] - grp_wm[g][m];
                        l1_grp += dg.abs();
                        sgn_grp += dg;
                        if m >= top_q_start {
                            top_grp += dg;
                        }
                        if m + 1 < n_steps {
                            pur_res += spur[m] - grp_pur[g][m];
                        }
                        if m < n_comp {
                            mrg_res += smrg[m] - grp_mrg[g][m];
                        }
                    }

                    let mut cl_l1 = 0.0f64;
                    for j in 0..k {
                        cl_l1 += ((scl[j] as f64) - grp_cl[g][j]).abs();
                    }

                    per_stock_ld[i] = [
                        (l1_mkt * inv_nf) as f32,
                        (sgn_mkt * inv_nf) as f32,
                        max_mkt as f32,
                        (l1_grp * inv_nf) as f32,
                        (sgn_grp * inv_nf) as f32,
                        (top_grp * inv_top) as f32,
                        (pur_res * inv_pur) as f32,
                        (mrg_res * inv_comp) as f32,
                        (cl_l1 * inv_k) as f32,
                    ];
                }
                (spec_idx, p_idx, Some(per_stock_ld))
            })
            .collect();

    // Write LD outputs back into worker arenas in parallel and release static slabs immediately
    arenas.par_iter_mut().enumerate().for_each(|(wid, ar)| {
        let map = &rev_valid_idx[wid];
        let n_loc = ar.metas.len();
        for li in 0..n_loc {
            let vi = map[li];
            let valid_st = ar.metas[li].valid_static;
            let base = ar.base_slice_mut(li);
            for (spec_idx, p_idx, ld_opt) in &ld_results {
                if let Some(ref vec_ld) = ld_opt {
                    if valid_st[*spec_idx][*p_idx] {
                        let ld_base_off =
                            N_BASE_STATIC + (*spec_idx * N_STATIC_PERIODS + *p_idx) * N_LD_METRICS;
                        base[ld_base_off..ld_base_off + N_LD_METRICS].copy_from_slice(&vec_ld[vi]);
                    }
                }
            }
        }
        ar.raw_slab = Vec::new();
        ar.wm_slab = Vec::new();
        ar.pur_slab = Vec::new();
        ar.mrg_slab = Vec::new();
        ar.cl_slab = Vec::new();
    });
    drop(ld_results);

    // Stage 3b: Cross-Sectional Z-score & Activity-Neutral Residual (`actres`)
    // Regressors X = [1.0, ln(1 + n_trades), ln(1 + turnover), vol_5m]
    let mut valid_vols: Vec<f64> = loc
        .iter()
        .map(|&(wid, li)| arenas[wid].metas[li].vol_5m)
        .filter(|v| v.is_finite())
        .collect();
    let med_vol = if valid_vols.is_empty() {
        0.0
    } else {
        let mid = valid_vols.len() / 2;
        valid_vols.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        valid_vols[mid]
    };

    // Store X and Q in SoA layout for sequential AVX-512 vectorization
    let mut x_cols = [
        vec![1.0f64; n_valid],
        vec![0.0f64; n_valid],
        vec![0.0f64; n_valid],
        vec![0.0f64; n_valid],
    ];
    for (i, &(wid, li)) in loc.iter().enumerate() {
        let m = &arenas[wid].metas[li];
        x_cols[1][i] = (1.0 + m.n_trades as f64).ln();
        x_cols[2][i] = (1.0 + m.total_turnover.max(0.0)).ln();
        x_cols[3][i] = if m.vol_5m.is_finite() {
            m.vol_5m
        } else {
            med_vol
        };
    }

    // Precompute orthonormal basis Q (4 x n_valid) via Modified Gram-Schmidt for fast no-NaN OLS
    let mut q_cols = [
        vec![0.0f64; n_valid],
        vec![0.0f64; n_valid],
        vec![0.0f64; n_valid],
        vec![0.0f64; n_valid],
    ];
    let mut q_valid_cols = 0usize;
    for x_col in &x_cols {
        q_cols[q_valid_cols].copy_from_slice(x_col);
        for prev in 0..q_valid_cols {
            let mut dot = 0.0f64;
            for i in 0..n_valid {
                dot += q_cols[prev][i] * q_cols[q_valid_cols][i];
            }
            for i in 0..n_valid {
                q_cols[q_valid_cols][i] -= dot * q_cols[prev][i];
            }
        }
        let mut norm2 = 0.0f64;
        for i in 0..n_valid {
            let v = q_cols[q_valid_cols][i];
            norm2 += v * v;
        }
        let norm = norm2.sqrt();
        if norm > 1e-10 {
            let inv = 1.0 / norm;
            for i in 0..n_valid {
                q_cols[q_valid_cols][i] *= inv;
            }
            q_valid_cols += 1;
        }
    }

    // Parallel cache-blocked transpose of raw values from arenas -> SoA raw_col[c * n_valid + i]
    const BLK_C: usize = 64;
    let mut raw_col = vec![0.0f32; N_BASE_TOTAL * n_valid];
    raw_col
        .par_chunks_mut(BLK_C * n_valid)
        .enumerate()
        .for_each(|(blk, dst)| {
            let c0 = blk * BLK_C;
            let c1 = (c0 + BLK_C).min(N_BASE_TOTAL);
            let nc = c1 - c0;
            for (i, &(wid, li)) in loc.iter().enumerate() {
                let src = &arenas[wid].base_slice(li)[c0..c1];
                for dc in 0..nc {
                    dst[dc * n_valid + i] = src[dc];
                }
            }
        });

    // Compute zscore and actres in parallel into flat column-major buffers (calloc lazy zero-pages)
    let mut z_flat = vec![0.0f32; N_BASE_TOTAL * n_valid];
    let mut r_flat = vec![0.0f32; N_BASE_TOTAL * n_valid];

    let q0 = &q_cols[0][..];
    let q1 = &q_cols[1][..];
    let q2 = &q_cols[2][..];
    let q3 = &q_cols[3][..];
    let x0 = &x_cols[0][..];
    let x1 = &x_cols[1][..];
    let x2 = &x_cols[2][..];
    let x3 = &x_cols[3][..];

    raw_col
        .par_chunks(n_valid)
        .zip(z_flat.par_chunks_mut(n_valid))
        .zip(r_flat.par_chunks_mut(n_valid))
        .for_each_init(
            || vec![f64::NAN; n_valid],
            |res_f64, ((col, z_col), r_col)| {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for &v in col {
                    if v.is_finite() {
                        sum += v as f64;
                        cnt += 1;
                    }
                }
                if cnt < 10 {
                    z_col.fill(f32::NAN);
                    r_col.fill(f32::NAN);
                    return;
                }
                let mean = sum / (cnt as f64);
                let mut var_sum = 0.0f64;
                for &v in col {
                    if v.is_finite() {
                        let d = (v as f64) - mean;
                        var_sum += d * d;
                    }
                }
                let std = (var_sum / (cnt as f64)).sqrt();
                if std > 1e-12 {
                    let inv_s = 1.0 / std;
                    for i in 0..n_valid {
                        let v = col[i];
                        z_col[i] = if v.is_finite() {
                            (((v as f64) - mean) * inv_s) as f32
                        } else {
                            f32::NAN
                        };
                    }
                } else {
                    z_col.fill(f32::NAN);
                }

                // Activity-neutral OLS residual
                let mut r_sum = 0.0f64;
                let mut r_cnt = 0usize;
                if cnt == n_valid {
                    // Fast orthonormal projection path (sequential SoA, AVX-512 friendly)
                    let mut p0 = 0.0f64;
                    let mut p1 = 0.0f64;
                    let mut p2 = 0.0f64;
                    let mut p3 = 0.0f64;
                    if q_valid_cols == 4 {
                        for i in 0..n_valid {
                            let y = col[i] as f64;
                            p0 += q0[i] * y;
                            p1 += q1[i] * y;
                            p2 += q2[i] * y;
                            p3 += q3[i] * y;
                        }
                        for i in 0..n_valid {
                            let hat = ((p0 * q0[i] + p1 * q1[i]) + p2 * q2[i]) + p3 * q3[i];
                            let rv = (col[i] as f64) - hat;
                            res_f64[i] = rv;
                            if rv.is_finite() {
                                r_sum += rv;
                                r_cnt += 1;
                            }
                        }
                    } else {
                        let mut proj = [0.0f64; 4];
                        for k in 0..q_valid_cols {
                            let qk = &q_cols[k];
                            let mut d = 0.0f64;
                            for i in 0..n_valid {
                                d += qk[i] * (col[i] as f64);
                            }
                            proj[k] = d;
                        }
                        for i in 0..n_valid {
                            let mut hat = 0.0f64;
                            for k in 0..q_valid_cols {
                                hat += proj[k] * q_cols[k][i];
                            }
                            let rv = (col[i] as f64) - hat;
                            res_f64[i] = rv;
                            if rv.is_finite() {
                                r_sum += rv;
                                r_cnt += 1;
                            }
                        }
                    }
                } else {
                    res_f64.fill(f64::NAN);
                    let mut aug = [[0.0f64; 5]; 4];
                    for i in 0..n_valid {
                        let v = col[i];
                        if v.is_finite() {
                            let y = v as f64;
                            let xr = [x0[i], x1[i], x2[i], x3[i]];
                            aug[0][0] += xr[0] * xr[0];
                            aug[0][1] += xr[0] * xr[1];
                            aug[0][2] += xr[0] * xr[2];
                            aug[0][3] += xr[0] * xr[3];
                            aug[0][4] += xr[0] * y;
                            aug[1][1] += xr[1] * xr[1];
                            aug[1][2] += xr[1] * xr[2];
                            aug[1][3] += xr[1] * xr[3];
                            aug[1][4] += xr[1] * y;
                            aug[2][2] += xr[2] * xr[2];
                            aug[2][3] += xr[2] * xr[3];
                            aug[2][4] += xr[2] * y;
                            aug[3][3] += xr[3] * xr[3];
                            aug[3][4] += xr[3] * y;
                        }
                    }
                    for r in 0..4 {
                        for c in 0..r {
                            aug[r][c] = aug[c][r];
                        }
                        if r > 0 {
                            aug[r][r] += 1e-9;
                        }
                    }
                    if let Some(beta) = solve4_f64(aug) {
                        for i in 0..n_valid {
                            let v = col[i];
                            if v.is_finite() {
                                let hat = beta[0] * x0[i]
                                    + beta[1] * x1[i]
                                    + beta[2] * x2[i]
                                    + beta[3] * x3[i];
                                let rv = (v as f64) - hat;
                                res_f64[i] = rv;
                                if rv.is_finite() {
                                    r_sum += rv;
                                    r_cnt += 1;
                                }
                            }
                        }
                    }
                }

                // Standardize residual
                if r_cnt >= 10 {
                    let rm = r_sum / (r_cnt as f64);
                    let mut rv2 = 0.0f64;
                    for &rv in res_f64.iter() {
                        if rv.is_finite() {
                            let d = rv - rm;
                            rv2 += d * d;
                        }
                    }
                    let rstd = (rv2 / (r_cnt as f64)).sqrt();
                    if rstd > 1e-12 {
                        let inv_r = 1.0 / rstd;
                        for i in 0..n_valid {
                            let rv = res_f64[i];
                            r_col[i] = if rv.is_finite() {
                                ((rv - rm) * inv_r) as f32
                            } else {
                                f32::NAN
                            };
                        }
                    } else {
                        r_col.fill(f32::NAN);
                    }
                } else {
                    r_col.fill(f32::NAN);
                }
            },
        );
    drop(raw_col);

    // Stage 4: Assemble row-major flattened output [n_valid x N_FACTORS] via parallel 16x16 tiled transpose
    const THREAD_ROWS: usize = 16;
    let out_codes: Vec<String> = loc
        .iter()
        .map(|&(wid, li)| arenas[wid].metas[li].code.clone())
        .collect();
    let mut mat = vec![0.0f32; n_valid * N_FACTORS];
    mat.par_chunks_mut(THREAD_ROWS * N_FACTORS)
        .enumerate()
        .for_each(|(chunk_idx, sub)| {
            let ra = chunk_idx * THREAD_ROWS;
            let rlen = sub.len() / N_FACTORS;
            // 1. Copy raw block (contiguous memcpy per row)
            for dr in 0..rlen {
                let (wid, li) = loc[ra + dr];
                let row_off = dr * N_FACTORS;
                sub[row_off..row_off + N_BASE_TOTAL].copy_from_slice(arenas[wid].base_slice(li));
            }
            // 2. 16x16 tiled transpose for zscore block
            let mut tile = [[0.0f32; 16]; 16];
            let mut j0 = 0usize;
            while j0 < N_BASE_TOTAL {
                let jc = (N_BASE_TOTAL - j0).min(16);
                for dj in 0..jc {
                    let col_slice =
                        &z_flat[(j0 + dj) * n_valid + ra..(j0 + dj) * n_valid + ra + rlen];
                    for dr in 0..rlen {
                        tile[dr][dj] = col_slice[dr];
                    }
                }
                for dr in 0..rlen {
                    let dst_off = dr * N_FACTORS + N_BASE_TOTAL + j0;
                    sub[dst_off..dst_off + jc].copy_from_slice(&tile[dr][..jc]);
                }
                j0 += 16;
            }
            // 3. 16x16 tiled transpose for actres block
            let mut j0 = 0usize;
            while j0 < N_BASE_TOTAL {
                let jc = (N_BASE_TOTAL - j0).min(16);
                for dj in 0..jc {
                    let col_slice =
                        &r_flat[(j0 + dj) * n_valid + ra..(j0 + dj) * n_valid + ra + rlen];
                    for dr in 0..rlen {
                        tile[dr][dj] = col_slice[dr];
                    }
                }
                for dr in 0..rlen {
                    let dst_off = dr * N_FACTORS + 2 * N_BASE_TOTAL + j0;
                    sub[dst_off..dst_off + jc].copy_from_slice(&tile[dr][..jc]);
                }
                j0 += 16;
            }
        });

    Ok((out_codes, mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 展平因子值)`，每股 `N_FACTORS`（37,044）列。
#[pyfunction]
pub fn py_huff4_merge(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_huff4_merge_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_huff4_merge_names() -> Vec<String> {
    huff4_merge_names()
}
