//! 纯核心计算引擎 `music1_micro::engine`（零 CLI / 零全局副作用）。
//!
//! 唯一核心入口：
//!   `compute_branch1_day(date, codes, corpus, fft_plan, schema, industry_map)`
//! - 100% 逐位一致无损复用（寄存器检查点嵌套前缀扫描 + 全天局部 `FullDayLocalPrecomp`）
//! - 精确 IEEE-754 位级 15 阈值 `bin16_smooth_ratio` + 对数积恒等式
//! - 零冗余 `CompV2`/`ZcompV2`/`P32` 匹配 + L1 局部 `row_buf` 整行突发回写
//! - `Vec<MaybeUninit<f32>>` 并行首触初始化（无 `SYS_mbind` / 无全局内存策略副作用）

use super::corpus::{CompiledCorpus, N_CENTROIDS, N_REAL_GENRES};
use super::cross_section::{assign_liq5_buckets, fill_module6_cross_section_uninit};
use super::dsp::{
    acf_l1_sim, agg_32_pieces, cos_sim, extract_direct_f64_into, extract_nested_prefixes,
    extract_sub_contiguous_into, jsd_sim, l1_sim, rbf_sim_8, w1_sim, zcos_sim, DirectScratch,
    Fft512Plan, FullDayLocalPrecomp, PrefixCheckpoint, StreamProfile,
};
use super::schema::{
    profiles_for_tier, unit_has_w50_diff, unit_has_win_diff, FactorSchema, M2Repr, ProfKind,
    SessionTier, BEAUTY_REPRS_CORE, BEAUTY_REPRS_OTHER, DRIFT_BEAUTY_IDXS, DRIFT_NATIVE_IDXS,
    DRIFT_PAIRS, HEDGE_PAIRS, HEDGE_REPRS_CORE, HEDGE_REPRS_OTHER, N_PRIMARY_STREAMS, N_SESSIONS,
    PREF_REPRS_CORE, PREF_REPRS_OTHER, SESSIONS, SESS_AM, SESS_AM_LATE, SESS_AM_MID, SESS_CLOSE15,
    SESS_CLOSE42, SESS_EDGE_OC, SESS_FULL, SESS_MID_CORE, SESS_OPEN15, SESS_OPEN30, SESS_PM,
    SESS_PM_MID, SESS_PM_OPEN30, STREAM_DIFFS, STRM_ALL, STRM_ALL200,
};
use super::stream_parser::{read_and_stream_trade, OnsetStream, ParsedStockBuf, CONT_AUCTION_SECS};
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;

/// Parallel first-touch (stride 1024 f32 = 4096 bytes) on `Vec<MaybeUninit<f32>>`
/// using the current Rayon pool (no syscalls, no NUMA policy side effects).
fn prepopulate_par(buf: &mut [MaybeUninit<f32>]) {
    let bytes = buf.len() * std::mem::size_of::<MaybeUninit<f32>>();
    if bytes < 4 * 1024 * 1024 {
        return;
    }
    buf.par_chunks_mut(1024 * 1024).for_each(|chunk| {
        let mut i = 0usize;
        let n = chunk.len();
        while i < n {
            chunk[i].write(0.0);
            i += 1024;
        }
        if n > 0 {
            chunk[n - 1].write(0.0);
        }
    });
}

/// 线程私有复用工作缓冲（所有子结构均按需复用，单日结束即 Drop 释放）
struct WorkerScratch {
    pbuf: ParsedStockBuf,
    local_pre: FullDayLocalPrecomp,
    dir_sc: DirectScratch,
    profiles: Vec<StreamProfile>,
    caches: Vec<UnitCache>,
    row_buf: Vec<f32>,
}

impl WorkerScratch {
    fn new(n_base: usize) -> Self {
        let mut profiles = Vec::with_capacity(82);
        for _ in 0..82 {
            profiles.push(StreamProfile::empty(0));
        }
        Self {
            pbuf: ParsedStockBuf::new(),
            local_pre: FullDayLocalPrecomp::new(),
            dir_sc: DirectScratch::new(),
            profiles,
            caches: Vec::with_capacity(82),
            row_buf: vec![f32::NAN; n_base],
        }
    }
}

// ============================================================================
// Session Slicing & 1s Fano Helpers
// ============================================================================

#[inline]
fn session_ranges(secs: &[u32], sess: usize) -> ((usize, usize), Option<(usize, usize)>) {
    let n = secs.len();
    if n == 0 {
        return ((0, 0), None);
    }
    let ge = |v: u32| secs.partition_point(|&s| s < v);
    let gt = |v: u32| secs.partition_point(|&s| s <= v);
    match sess {
        SESS_FULL => ((0, n), None),
        SESS_AM => ((0, gt(41_400)), None),
        SESS_PM => ((ge(46_800), n), None),
        SESS_MID_CORE => ((ge(36_000), ge(52_020)), None),
        SESS_AM_MID => ((ge(36_000), ge(38_700)), None),
        SESS_AM_LATE => ((ge(38_700), gt(41_400)), None),
        SESS_PM_MID => ((ge(48_600), ge(51_300)), None),
        SESS_CLOSE42 => ((ge(51_300), gt(53_820)), None),
        SESS_OPEN15 => ((ge(34_200), ge(35_100)), None),
        SESS_OPEN30 => ((ge(34_200), ge(36_000)), None),
        SESS_PM_OPEN30 => ((ge(46_800), ge(48_600)), None),
        SESS_CLOSE15 => ((ge(52_920), gt(53_820)), None),
        SESS_EDGE_OC => ((ge(34_200), ge(36_000)), Some((ge(52_020), gt(53_820)))),
        _ => ((0, 0), None),
    }
}

#[inline]
fn sum_range(amts: &[f64], r1: (usize, usize), r2: Option<(usize, usize)>) -> f64 {
    let mut s = 0.0f64;
    for &v in &amts[r1.0..r1.1] {
        s += v;
    }
    if let Some((a, b)) = r2 {
        for &v in &amts[a..b] {
            s += v;
        }
    }
    s
}

#[inline]
fn count_range(r1: (usize, usize), r2: Option<(usize, usize)>) -> usize {
    (r1.1 - r1.0) + r2.map_or(0, |(a, b)| b - a)
}

fn fill_dt_f64_from_ranges(
    times: &[i64],
    r1: (usize, usize),
    r2: Option<(usize, usize)>,
    out_dt: &mut Vec<f64>,
) {
    out_dt.clear();
    if r1.1 > r1.0 + 1 {
        for i in (r1.0 + 1)..r1.1 {
            let d = times[i] - times[i - 1];
            if d > 0 {
                out_dt.push((d as f64) * 1e-6);
            }
        }
    }
    if let Some((a, b)) = r2 {
        if b > a + 1 {
            for i in (a + 1)..b {
                let d = times[i] - times[i - 1];
                if d > 0 {
                    out_dt.push((d as f64) * 1e-6);
                }
            }
        }
    }
}

fn compute_session_fano(counts_1s: &[u32; CONT_AUCTION_SECS], sess: usize) -> f64 {
    let sd = SESSIONS[sess];
    let mut n_bins = sd.sec_r1.1 - sd.sec_r1.0;
    let mut total = 0u64;
    for &c in &counts_1s[sd.sec_r1.0..sd.sec_r1.1] {
        total += c as u64;
    }
    if let Some((a, b)) = sd.sec_r2 {
        n_bins += b - a;
        for &c in &counts_1s[a..b] {
            total += c as u64;
        }
    }
    if total == 0 || n_bins == 0 {
        return f64::NAN;
    }
    let nf = n_bins as f64;
    let mean = (total as f64) / nf;
    let mut var_s = 0.0f64;
    for &c in &counts_1s[sd.sec_r1.0..sd.sec_r1.1] {
        let d = (c as f64) - mean;
        var_s += d * d;
    }
    if let Some((a, b)) = sd.sec_r2 {
        for &c in &counts_1s[a..b] {
            let d = (c as f64) - mean;
            var_s += d * d;
        }
    }
    (var_s / nf) / mean
}

// ============================================================================
// Cached Per-Unit Summary & Zero-Redundancy Matching Helpers
// ============================================================================

struct UnitCache {
    comp: [f64; N_CENTROIDS],
    zcomp: [f64; N_CENTROIDS],
    med10_jsd: [f64; N_CENTROIDS],
    med10_w1: [f64; N_CENTROIDS],
    w10_jsd: [f64; N_CENTROIDS],
    w3_jsd: [f64; N_CENTROIDS],
    w20_jsd: [f64; N_CENTROIDS],
    w50_jsd: [f64; N_CENTROIDS],
    m27_jsd: [f64; N_CENTROIDS],
    pref_comp: [f64; N_REAL_GENRES],
    beauty_comp: [f64; 6],
    native: [f64; 18],
    w50_pvi: f64,
    w50_ent: f64,
}

impl UnitCache {
    fn empty() -> Self {
        Self {
            comp: [f64::NAN; N_CENTROIDS],
            zcomp: [f64::NAN; N_CENTROIDS],
            med10_jsd: [f64::NAN; N_CENTROIDS],
            med10_w1: [f64::NAN; N_CENTROIDS],
            w10_jsd: [f64::NAN; N_CENTROIDS],
            w3_jsd: [f64::NAN; N_CENTROIDS],
            w20_jsd: [f64::NAN; N_CENTROIDS],
            w50_jsd: [f64::NAN; N_CENTROIDS],
            m27_jsd: [f64::NAN; N_CENTROIDS],
            pref_comp: [f64::NAN; N_REAL_GENRES],
            beauty_comp: [f64::NAN; 6],
            native: [f64::NAN; 18],
            w50_pvi: f64::NAN,
            w50_ent: f64::NAN,
        }
    }
}

#[inline]
fn eval_prof_centroid(
    prof: &StreamProfile,
    pk: ProfKind,
    corpus: &CompiledCorpus,
    c: usize,
) -> f64 {
    let tgt = &corpus.centroids[c];
    match pk {
        ProfKind::Med10Jsd => {
            if prof.has_w10 {
                jsd_sim(&prof.med10, &tgt.med10)
            } else {
                f64::NAN
            }
        }
        ProfKind::Med10Cos => {
            if prof.has_w10 {
                cos_sim(&prof.med10, &tgt.med10)
            } else {
                f64::NAN
            }
        }
        ProfKind::Med10L1 => {
            if prof.has_w10 {
                l1_sim(&prof.med10, &tgt.med10)
            } else {
                f64::NAN
            }
        }
        ProfKind::Med10W1 => {
            if prof.has_w10 {
                w1_sim(&prof.med10, &tgt.med10)
            } else {
                f64::NAN
            }
        }
        ProfKind::Med10Zcos => {
            if prof.has_w10 {
                zcos_sim(&prof.med10.z, prof.med10.z_norm, &tgt.med10.z, tgt.med10.z_norm)
            } else {
                f64::NAN
            }
        }
        ProfKind::W10Jsd => {
            if prof.has_w10 {
                jsd_sim(&prof.w10, &tgt.w10)
            } else {
                f64::NAN
            }
        }
        ProfKind::W10Cos => {
            if prof.has_w10 {
                cos_sim(&prof.w10, &tgt.w10)
            } else {
                f64::NAN
            }
        }
        ProfKind::W10L1 => {
            if prof.has_w10 {
                l1_sim(&prof.w10, &tgt.w10)
            } else {
                f64::NAN
            }
        }
        ProfKind::W10W1 => {
            if prof.has_w10 {
                w1_sim(&prof.w10, &tgt.w10)
            } else {
                f64::NAN
            }
        }
        ProfKind::W3Jsd => {
            if prof.has_w3 {
                jsd_sim(&prof.w3, &tgt.w3)
            } else {
                f64::NAN
            }
        }
        ProfKind::W5Jsd => {
            if prof.has_w5 {
                jsd_sim(&prof.w5, &tgt.w5)
            } else {
                f64::NAN
            }
        }
        ProfKind::W20Jsd => {
            if prof.has_w20 {
                jsd_sim(&prof.w20, &tgt.w20)
            } else {
                f64::NAN
            }
        }
        ProfKind::W50Jsd => {
            if prof.has_w50 {
                jsd_sim(&prof.w50, &tgt.w50)
            } else {
                f64::NAN
            }
        }
        ProfKind::RawJsd => {
            if prof.has_raw {
                jsd_sim(&prof.raw16, &tgt.raw16)
            } else {
                f64::NAN
            }
        }
        ProfKind::RawW1 => {
            if prof.has_raw {
                w1_sim(&prof.raw16, &tgt.raw16)
            } else {
                f64::NAN
            }
        }
        ProfKind::M27Jsd => {
            if prof.has_w10 {
                jsd_sim(&prof.m27, &tgt.m27)
            } else {
                f64::NAN
            }
        }
        ProfKind::M27L1 => {
            if prof.has_w10 {
                l1_sim(&prof.m27, &tgt.m27)
            } else {
                f64::NAN
            }
        }
        ProfKind::M27Zcos => {
            if prof.has_w10 {
                zcos_sim(&prof.m27.z, prof.m27.z_norm, &tgt.m27.z, tgt.m27.z_norm)
            } else {
                f64::NAN
            }
        }
        ProfKind::M9Jsd => {
            if prof.has_w10 {
                jsd_sim(&prof.m9, &tgt.m9)
            } else {
                f64::NAN
            }
        }
        ProfKind::Sp16Jsd => {
            if prof.has_w10 {
                jsd_sim(&prof.sp16, &tgt.sp16)
            } else {
                f64::NAN
            }
        }
        ProfKind::Sp16W1 => {
            if prof.has_w10 {
                w1_sim(&prof.sp16, &tgt.sp16)
            } else {
                f64::NAN
            }
        }
        ProfKind::Sp8Jsd => {
            if prof.has_w10 {
                jsd_sim(&prof.sp8, &tgt.sp8)
            } else {
                f64::NAN
            }
        }
        ProfKind::AcfL1 => {
            if prof.has_acf {
                acf_l1_sim(&prof.acf16.v, &tgt.acf16.v)
            } else {
                f64::NAN
            }
        }
        ProfKind::Ms8Rbf => {
            if prof.has_w10 {
                rbf_sim_8(&prof.ms8.z, &tgt.ms8.z, corpus.ms_rbf_scale)
            } else {
                f64::NAN
            }
        }
        ProfKind::CompV2 | ProfKind::ZcompV2 => unreachable!("handled via zero-redundancy reuse"),
    }
}

#[inline]
fn prefs_from_12(sims: &[f64; N_CENTROIDS]) -> [f64; N_REAL_GENRES] {
    let mut sum8 = 0.0f64;
    for g in 0..N_REAL_GENRES {
        if !sims[g].is_finite() {
            return [f64::NAN; N_REAL_GENRES];
        }
        sum8 += sims[g];
    }
    let mut out = [0.0f64; N_REAL_GENRES];
    let inv7 = 1.0 / 7.0;
    for g in 0..N_REAL_GENRES {
        let other = (sum8 - sims[g]) * inv7;
        out[g] = sims[g] - other;
    }
    out
}

#[inline]
fn beauty_from_12(sims: &[f64; N_CENTROIDS]) -> [f64; 6] {
    let mut sum8 = 0.0f64;
    for g in 0..N_REAL_GENRES {
        if !sims[g].is_finite() {
            return [f64::NAN; 6];
        }
        sum8 += sims[g];
    }
    for c in N_REAL_GENRES..N_CENTROIDS {
        if !sims[c].is_finite() {
            return [f64::NAN; 6];
        }
    }
    let rm = sum8 * (1.0 / 8.0);
    let c0 = sims[8];
    let c1 = sims[9];
    let c2 = sims[10];
    let c3 = sims[11];
    let max_c = c0.max(c1).max(c2).max(c3);
    [rm, rm - c0, rm - c1, rm - c2, rm - c3, rm - max_c]
}

#[inline]
fn repr_centroids<'a>(uc: &'a UnitCache, r: M2Repr) -> &'a [f64; N_CENTROIDS] {
    match r {
        M2Repr::Comp => &uc.comp,
        M2Repr::Zcomp => &uc.zcomp,
        M2Repr::Med10Jsd => &uc.med10_jsd,
        M2Repr::M27Jsd => &uc.m27_jsd,
        M2Repr::Med10W1 => &uc.med10_w1,
        M2Repr::W10Jsd => &uc.w10_jsd,
        _ => &uc.comp,
    }
}

#[inline(always)]
fn to_clean_f32(v: f64) -> f32 {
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

struct RowWriter<'a> {
    dst: &'a mut [f32],
    pos: usize,
}

impl<'a> RowWriter<'a> {
    #[inline]
    fn new(dst: &'a mut [f32]) -> Self {
        Self { dst, pos: 0 }
    }
    #[inline(always)]
    fn push(&mut self, v: f64) {
        self.dst[self.pos] = to_clean_f32(v);
        self.pos += 1;
    }
    #[inline(always)]
    fn push_slice(&mut self, vs: &[f64]) {
        for &v in vs {
            self.dst[self.pos] = to_clean_f32(v);
            self.pos += 1;
        }
    }
    #[inline(always)]
    fn push_nans(&mut self, count: usize) {
        for _ in 0..count {
            self.dst[self.pos] = f32::NAN;
            self.pos += 1;
        }
    }
}

fn emit_p32_for_unit(
    prof: &StreamProfile,
    tier: SessionTier,
    corpus: &CompiledCorpus,
    w: &mut RowWriter<'_>,
) {
    let rp = &corpus.real_pieces;
    let ms_scale = corpus.ms_rbf_scale;
    match tier {
        SessionTier::Full => {
            if !prof.has_w10 {
                w.push_nans(49);
                return;
            }
            let mut s_med10j = [0.0f64; 32];
            let mut s_med10w = [0.0f64; 32];
            let mut s_m27j = [0.0f64; 32];
            let mut s_w10j = [0.0f64; 32];
            let mut s_sp16j = [0.0f64; 32];
            let mut s_acfl1 = [0.0f64; 32];
            let mut s_comp = [0.0f64; 32];
            let has_acf = prof.has_acf;
            let inv_k = if has_acf { 1.0 / 6.0 } else { 1.0 / 5.0 };
            for p in 0..32 {
                let tgt = &rp[p];
                let mj = jsd_sim(&prof.med10, &tgt.med10);
                let mw = w1_sim(&prof.med10, &tgt.med10);
                let m27 = jsd_sim(&prof.m27, &tgt.m27);
                let w10 = jsd_sim(&prof.w10, &tgt.w10);
                let sp16 = jsd_sim(&prof.sp16, &tgt.sp16);
                let ms8 = rbf_sim_8(&prof.ms8.z, &tgt.ms8.z, ms_scale);
                s_med10j[p] = mj;
                s_med10w[p] = mw;
                s_m27j[p] = m27;
                s_w10j[p] = w10;
                s_sp16j[p] = sp16;
                if has_acf {
                    let acf = acf_l1_sim(&prof.acf16.v, &tgt.acf16.v);
                    s_acfl1[p] = acf;
                    s_comp[p] = (mj + w10 + m27 + sp16 + ms8 + acf) * inv_k;
                } else {
                    s_comp[p] = (mj + w10 + m27 + sp16 + ms8) * inv_k;
                }
            }
            w.push_slice(&agg_32_pieces(&s_med10j, rp));
            w.push_slice(&agg_32_pieces(&s_med10w, rp));
            w.push_slice(&agg_32_pieces(&s_m27j, rp));
            w.push_slice(&agg_32_pieces(&s_comp, rp));
            w.push_slice(&agg_32_pieces(&s_w10j, rp));
            w.push_slice(&agg_32_pieces(&s_sp16j, rp));
            if has_acf {
                w.push_slice(&agg_32_pieces(&s_acfl1, rp));
            } else {
                w.push_nans(7);
            }
        }
        SessionTier::Core3 => {
            if !prof.has_w10 {
                w.push_nans(28);
                return;
            }
            let mut s_med10j = [0.0f64; 32];
            let mut s_med10w = [0.0f64; 32];
            let mut s_m27j = [0.0f64; 32];
            let mut s_comp = [0.0f64; 32];
            let has_acf = prof.has_acf;
            let inv_k = if has_acf { 1.0 / 6.0 } else { 1.0 / 5.0 };
            for p in 0..32 {
                let tgt = &rp[p];
                let mj = jsd_sim(&prof.med10, &tgt.med10);
                let mw = w1_sim(&prof.med10, &tgt.med10);
                let m27 = jsd_sim(&prof.m27, &tgt.m27);
                let w10 = jsd_sim(&prof.w10, &tgt.w10);
                let sp16 = jsd_sim(&prof.sp16, &tgt.sp16);
                let ms8 = rbf_sim_8(&prof.ms8.z, &tgt.ms8.z, ms_scale);
                s_med10j[p] = mj;
                s_med10w[p] = mw;
                s_m27j[p] = m27;
                if has_acf {
                    let acf = acf_l1_sim(&prof.acf16.v, &tgt.acf16.v);
                    s_comp[p] = (mj + w10 + m27 + sp16 + ms8 + acf) * inv_k;
                } else {
                    s_comp[p] = (mj + w10 + m27 + sp16 + ms8) * inv_k;
                }
            }
            w.push_slice(&agg_32_pieces(&s_med10j, rp));
            w.push_slice(&agg_32_pieces(&s_med10w, rp));
            w.push_slice(&agg_32_pieces(&s_m27j, rp));
            w.push_slice(&agg_32_pieces(&s_comp, rp));
        }
        SessionTier::Long4 | SessionTier::Short5 => {
            if !prof.has_w10 {
                w.push_nans(7);
                return;
            }
            let mut s_comp = [0.0f64; 32];
            let has_acf = prof.has_acf;
            let inv_k = if has_acf { 1.0 / 6.0 } else { 1.0 / 5.0 };
            for p in 0..32 {
                let tgt = &rp[p];
                let mj = jsd_sim(&prof.med10, &tgt.med10);
                let w10 = jsd_sim(&prof.w10, &tgt.w10);
                let m27 = jsd_sim(&prof.m27, &tgt.m27);
                let sp16 = jsd_sim(&prof.sp16, &tgt.sp16);
                let ms8 = rbf_sim_8(&prof.ms8.z, &tgt.ms8.z, ms_scale);
                if has_acf {
                    let acf = acf_l1_sim(&prof.acf16.v, &tgt.acf16.v);
                    s_comp[p] = (mj + w10 + m27 + sp16 + ms8 + acf) * inv_k;
                } else {
                    s_comp[p] = (mj + w10 + m27 + sp16 + ms8) * inv_k;
                }
            }
            w.push_slice(&agg_32_pieces(&s_comp, rp));
        }
    }
}

/// Computes Modules 1..5 into L1-resident `sc.row_buf[0..n_base]`, then copies once into `row_out`.
fn compute_stock_base_into_uninit(
    sc: &mut WorkerScratch,
    corpus: &CompiledCorpus,
    fft_plan: &Fft512Plan,
    schema: &FactorSchema,
    row_out: &mut [MaybeUninit<f32>],
) -> Option<f64> {
    if !sc.pbuf.has_any_trade {
        return None;
    }

    for strm in 0..7 {
        let st: &OnsetStream = match strm {
            0 => &sc.pbuf.s_all,
            1 => &sc.pbuf.s_buy,
            2 => &sc.pbuf.s_sell,
            3 => &sc.pbuf.s_big75,
            4 => &sc.pbuf.s_big90,
            5 => &sc.pbuf.s_px,
            _ => &sc.pbuf.s_200,
        };
        sc.local_pre.build(&st.times);
        let n_dt_full = sc.local_pre.dt.len();

        let empty_cp = PrefixCheckpoint {
            unit_idx: 0,
            dt_len: 0,
            onset_cnt: 0,
            tier: SessionTier::Short5,
            want_w50: false,
            want_w20_hist: false,
        };

        // Group 1 (dt_lo = 0): OPEN15 ⊂ OPEN30 ⊂ AM ⊂ FULL (register-resident 1-pass sweep!)
        {
            let mut cps = [empty_cp; 4];
            let mut n_cp = 0usize;
            for sess in [SESS_OPEN15, SESS_OPEN30, SESS_AM, SESS_FULL] {
                if let Some(u_idx) = schema.unit_idx[sess][strm] {
                    let u = schema.units[u_idx];
                    let (r1, _) = session_ranges(&st.secs, sess);
                    let dt_hi = r1.1.saturating_sub(1).min(n_dt_full);
                    let want_w20_hist = matches!(
                        u.tier,
                        SessionTier::Full | SessionTier::Core3 | SessionTier::Long4
                    ) || unit_has_win_diff(u);
                    cps[n_cp] = PrefixCheckpoint {
                        unit_idx: u_idx,
                        dt_len: dt_hi,
                        onset_cnt: r1.1 - r1.0,
                        tier: u.tier,
                        want_w50: u.want_w50,
                        want_w20_hist,
                    };
                    n_cp += 1;
                }
            }
            extract_nested_prefixes(
                &sc.local_pre,
                0,
                &cps[..n_cp],
                corpus,
                fft_plan,
                &mut sc.dir_sc,
                &mut sc.profiles,
            );
        }

        // Group 2 (dt_lo = midcore_start): AM_MID ⊂ MID_CORE
        {
            let (r_mid, _) = session_ranges(&st.secs, SESS_MID_CORE);
            let mid_dt_lo = r_mid.0;
            let mut cps = [empty_cp; 2];
            let mut n_cp = 0usize;
            for sess in [SESS_AM_MID, SESS_MID_CORE] {
                if let Some(u_idx) = schema.unit_idx[sess][strm] {
                    let u = schema.units[u_idx];
                    let (r1, _) = session_ranges(&st.secs, sess);
                    let dt_hi = r1.1.saturating_sub(1).min(n_dt_full);
                    let want_w20_hist = matches!(
                        u.tier,
                        SessionTier::Full | SessionTier::Core3 | SessionTier::Long4
                    ) || unit_has_win_diff(u);
                    cps[n_cp] = PrefixCheckpoint {
                        unit_idx: u_idx,
                        dt_len: dt_hi.saturating_sub(mid_dt_lo),
                        onset_cnt: r1.1 - r1.0,
                        tier: u.tier,
                        want_w50: u.want_w50,
                        want_w20_hist,
                    };
                    n_cp += 1;
                }
            }
            extract_nested_prefixes(
                &sc.local_pre,
                mid_dt_lo,
                &cps[..n_cp],
                corpus,
                fft_plan,
                &mut sc.dir_sc,
                &mut sc.profiles,
            );
        }

        // Group 3 (dt_lo = pm_start): PM_OPEN30 ⊂ PM
        {
            let (r_pm, _) = session_ranges(&st.secs, SESS_PM);
            let pm_dt_lo = r_pm.0;
            let mut cps = [empty_cp; 2];
            let mut n_cp = 0usize;
            for sess in [SESS_PM_OPEN30, SESS_PM] {
                if let Some(u_idx) = schema.unit_idx[sess][strm] {
                    let u = schema.units[u_idx];
                    let (r1, _) = session_ranges(&st.secs, sess);
                    let dt_hi = r1.1.saturating_sub(1).min(n_dt_full);
                    let want_w20_hist = matches!(
                        u.tier,
                        SessionTier::Full | SessionTier::Core3 | SessionTier::Long4
                    ) || unit_has_win_diff(u);
                    cps[n_cp] = PrefixCheckpoint {
                        unit_idx: u_idx,
                        dt_len: dt_hi.saturating_sub(pm_dt_lo),
                        onset_cnt: r1.1 - r1.0,
                        tier: u.tier,
                        want_w50: u.want_w50,
                        want_w20_hist,
                    };
                    n_cp += 1;
                }
            }
            extract_nested_prefixes(
                &sc.local_pre,
                pm_dt_lo,
                &cps[..n_cp],
                corpus,
                fft_plan,
                &mut sc.dir_sc,
                &mut sc.profiles,
            );
        }

        // Remaining 4 standalone contiguous sub-sessions (reuse local raw/npvi/med10!)
        for sess in [SESS_AM_LATE, SESS_PM_MID, SESS_CLOSE42, SESS_CLOSE15] {
            if let Some(u_idx) = schema.unit_idx[sess][strm] {
                let u = schema.units[u_idx];
                let (r1, _) = session_ranges(&st.secs, sess);
                let dt_lo = r1.0;
                let dt_hi = r1.1.saturating_sub(1).min(n_dt_full);
                let want_w20_hist = matches!(
                    u.tier,
                    SessionTier::Full | SessionTier::Core3 | SessionTier::Long4
                ) || unit_has_win_diff(u);
                extract_sub_contiguous_into(
                    &sc.local_pre,
                    dt_lo,
                    dt_hi,
                    r1.1 - r1.0,
                    u.want_w50,
                    want_w20_hist,
                    corpus,
                    fft_plan,
                    &mut sc.dir_sc,
                    &mut sc.profiles[u_idx],
                );
            }
        }

        // Non-contiguous 2-slice session: EDGE_OC
        if let Some(u_idx) = schema.unit_idx[SESS_EDGE_OC][strm] {
            let u = schema.units[u_idx];
            let (r1, r2) = session_ranges(&st.secs, SESS_EDGE_OC);
            let ocnt = count_range(r1, r2);
            let want_w20_hist = unit_has_win_diff(u);
            fill_dt_f64_from_ranges(&st.times, r1, r2, &mut sc.dir_sc.dt);
            extract_direct_f64_into(
                ocnt,
                want_w20_hist,
                false,
                corpus,
                fft_plan,
                &mut sc.dir_sc,
                &mut sc.profiles[u_idx],
            );
        }
    }

    // Session-level extra stats
    let mut sess_extra = [[f64::NAN; 5]; N_SESSIONS];
    let counts_1s = &sc.pbuf.counts_1s;
    let s_all = &sc.pbuf.s_all;
    let s_buy = &sc.pbuf.s_buy;
    let s_big75 = &sc.pbuf.s_big75;
    let s_big90 = &sc.pbuf.s_big90;
    let s_px = &sc.pbuf.s_px;

    for s in 0..N_SESSIONS {
        let fano = compute_session_fano(counts_1s, s);
        let (ra1, ra2) = session_ranges(&s_all.secs, s);
        let all_cnt = count_range(ra1, ra2);
        let all_amt = sum_range(&s_all.amts, ra1, ra2);

        let (rb1, rb2) = session_ranges(&s_buy.secs, s);
        let buy_cnt = count_range(rb1, rb2);

        let (r75_1, r75_2) = session_ranges(&s_big75.secs, s);
        let b75_amt = sum_range(&s_big75.amts, r75_1, r75_2);

        let (r90_1, r90_2) = session_ranges(&s_big90.secs, s);
        let b90_amt = sum_range(&s_big90.amts, r90_1, r90_2);

        let (rpx1, rpx2) = session_ranges(&s_px.secs, s);
        let px_cnt = count_range(rpx1, rpx2);

        let buy_sh = if all_cnt > 0 {
            (buy_cnt as f64) / (all_cnt as f64)
        } else {
            f64::NAN
        };
        let b75_sh = if all_amt > 0.0 {
            b75_amt / all_amt
        } else {
            f64::NAN
        };
        let b90_sh = if all_amt > 0.0 {
            b90_amt / all_amt
        } else {
            f64::NAN
        };
        let px_sh = if all_cnt > 0 {
            (px_cnt as f64) / (all_cnt as f64)
        } else {
            f64::NAN
        };
        sess_extra[s] = [fano, buy_sh, b75_sh, b90_sh, px_sh];
    }

    // 2. Emit Modules 1..5 into L1/L2-cached `sc.row_buf`
    let mut w = RowWriter::new(&mut sc.row_buf);
    sc.caches.clear();

    for (u_idx, &u) in schema.units.iter().enumerate() {
        let prof = &sc.profiles[u_idx];
        let mut uc = UnitCache::empty();

        let log_cnt = ((prof.onset_cnt as f64) + 1.0).ln();
        if prof.has_w10 {
            let ms = &prof.ms8.v;
            let slope_curv = ms[5] - ms[6];
            let spec_low_rat = prof.sp8.p[0] + prof.sp8.p[1] + prof.sp8.p[2];
            let acf1 = if prof.has_acf {
                prof.acf16.v[0]
            } else {
                f64::NAN
            };
            uc.native = [
                ms[0],
                ms[1],
                ms[2],
                ms[3],
                ms[4],
                ms[5],
                ms[6],
                ms[7],
                slope_curv,
                spec_low_rat,
                prof.med10_pvi,
                prof.med10.entropy,
                prof.pvi_w3,
                prof.pvi_w20,
                prof.raw16.entropy,
                prof.m27.entropy,
                acf1,
                log_cnt,
            ];
        } else {
            uc.native[12] = prof.pvi_w3;
            uc.native[13] = prof.pvi_w20;
            if prof.has_raw {
                uc.native[14] = prof.raw16.entropy;
            }
            uc.native[17] = log_cnt;
        }
        if prof.has_w50 {
            uc.w50_pvi = prof.pvi_w50;
            uc.w50_ent = prof.ent_w50;
        }

        let mut has_sp16 = false;
        let mut sp16_jsd = [f64::NAN; N_CENTROIDS];
        let mut has_acf_s = false;
        let mut acf_l1 = [f64::NAN; N_CENTROIDS];
        let mut has_ms8_s = false;
        let mut ms8_rbf = [f64::NAN; N_CENTROIDS];
        let mut has_med10_zc = false;
        let mut med10_zcos = [f64::NAN; N_CENTROIDS];
        let mut has_m27_zc = false;
        let mut m27_zcos = [f64::NAN; N_CENTROIDS];

        let mut filled_w20 = false;
        let mut filled_w50 = false;

        for &pk in profiles_for_tier(u.tier) {
            let mut vals = [f64::NAN; N_CENTROIDS];
            match pk {
                ProfKind::CompV2 => {
                    if prof.has_w10 {
                        let inv_k = if prof.has_acf { 1.0 / 6.0 } else { 1.0 / 5.0 };
                        for c in 0..N_CENTROIDS {
                            let tgt = &corpus.centroids[c];
                            let s_med = uc.med10_jsd[c];
                            let s_w10 = uc.w10_jsd[c];
                            let s_m27 = uc.m27_jsd[c];
                            let s_sp16 = if has_sp16 {
                                sp16_jsd[c]
                            } else {
                                jsd_sim(&prof.sp16, &tgt.sp16)
                            };
                            let s_ms8 = if has_ms8_s {
                                ms8_rbf[c]
                            } else {
                                rbf_sim_8(&prof.ms8.z, &tgt.ms8.z, corpus.ms_rbf_scale)
                            };
                            vals[c] = if prof.has_acf {
                                let s_acf = if has_acf_s {
                                    acf_l1[c]
                                } else {
                                    acf_l1_sim(&prof.acf16.v, &tgt.acf16.v)
                                };
                                (s_med + s_w10 + s_m27 + s_sp16 + s_ms8 + s_acf) * inv_k
                            } else {
                                (s_med + s_w10 + s_m27 + s_sp16 + s_ms8) * inv_k
                            };
                        }
                    }
                    uc.comp = vals;
                }
                ProfKind::ZcompV2 => {
                    if prof.has_w10 {
                        let inv_k = if prof.has_acf { 1.0 / 6.0 } else { 1.0 / 5.0 };
                        for c in 0..N_CENTROIDS {
                            let tgt = &corpus.centroids[c];
                            let s_med = if has_med10_zc {
                                med10_zcos[c]
                            } else {
                                zcos_sim(
                                    &prof.med10.z,
                                    prof.med10.z_norm,
                                    &tgt.med10.z,
                                    tgt.med10.z_norm,
                                )
                            };
                            let s_w10 = zcos_sim(
                                &prof.w10.z,
                                prof.w10.z_norm,
                                &tgt.w10.z,
                                tgt.w10.z_norm,
                            );
                            let s_m27 = if has_m27_zc {
                                m27_zcos[c]
                            } else {
                                zcos_sim(
                                    &prof.m27.z,
                                    prof.m27.z_norm,
                                    &tgt.m27.z,
                                    tgt.m27.z_norm,
                                )
                            };
                            let s_sp16 = zcos_sim(
                                &prof.sp16.z,
                                prof.sp16.z_norm,
                                &tgt.sp16.z,
                                tgt.sp16.z_norm,
                            );
                            let s_ms8 = zcos_sim(
                                &prof.ms8.z,
                                prof.ms8.z_norm,
                                &tgt.ms8.z,
                                tgt.ms8.z_norm,
                            );
                            vals[c] = if prof.has_acf {
                                let s_acf = zcos_sim(
                                    &prof.acf16.z,
                                    prof.acf16.z_norm,
                                    &tgt.acf16.z,
                                    tgt.acf16.z_norm,
                                );
                                (s_med + s_w10 + s_m27 + s_sp16 + s_ms8 + s_acf) * inv_k
                            } else {
                                (s_med + s_w10 + s_m27 + s_sp16 + s_ms8) * inv_k
                            };
                        }
                    }
                    uc.zcomp = vals;
                }
                _ => {
                    for c in 0..N_CENTROIDS {
                        vals[c] = eval_prof_centroid(prof, pk, corpus, c);
                    }
                    match pk {
                        ProfKind::Med10Jsd => uc.med10_jsd = vals,
                        ProfKind::Med10W1 => uc.med10_w1 = vals,
                        ProfKind::Med10Zcos => {
                            med10_zcos = vals;
                            has_med10_zc = true;
                        }
                        ProfKind::W10Jsd => uc.w10_jsd = vals,
                        ProfKind::W3Jsd => uc.w3_jsd = vals,
                        ProfKind::W20Jsd => {
                            uc.w20_jsd = vals;
                            filled_w20 = true;
                        }
                        ProfKind::W50Jsd => {
                            uc.w50_jsd = vals;
                            filled_w50 = true;
                        }
                        ProfKind::M27Jsd => uc.m27_jsd = vals,
                        ProfKind::M27Zcos => {
                            m27_zcos = vals;
                            has_m27_zc = true;
                        }
                        ProfKind::Sp16Jsd => {
                            sp16_jsd = vals;
                            has_sp16 = true;
                        }
                        ProfKind::AcfL1 => {
                            acf_l1 = vals;
                            has_acf_s = true;
                        }
                        ProfKind::Ms8Rbf => {
                            ms8_rbf = vals;
                            has_ms8_s = true;
                        }
                        _ => {}
                    }
                }
            }
            w.push_slice(&vals);
        }

        if !filled_w20 && unit_has_win_diff(u) && prof.has_w20 {
            for c in 0..N_CENTROIDS {
                uc.w20_jsd[c] = jsd_sim(&prof.w20, &corpus.centroids[c].w20);
            }
        }
        if !filled_w50 && unit_has_w50_diff(u) && prof.has_w50 {
            for c in 0..N_CENTROIDS {
                uc.w50_jsd[c] = jsd_sim(&prof.w50, &corpus.centroids[c].w50);
            }
        }
        uc.pref_comp = prefs_from_12(&uc.comp);
        uc.beauty_comp = beauty_from_12(&uc.comp);
        sc.caches.push(uc);
    }

    // ---- Module 2 ----
    for (u_idx, &u) in schema.units.iter().enumerate() {
        let prof = &sc.profiles[u_idx];
        let uc = &sc.caches[u_idx];
        let is_core = matches!(u.tier, SessionTier::Full | SessionTier::Core3);

        let pref_reprs = if is_core {
            PREF_REPRS_CORE
        } else {
            PREF_REPRS_OTHER
        };
        for &r in pref_reprs {
            if r == M2Repr::Comp {
                w.push_slice(&uc.pref_comp);
            } else {
                let p = prefs_from_12(repr_centroids(uc, r));
                w.push_slice(&p);
            }
        }

        let hedge_reprs = if is_core {
            HEDGE_REPRS_CORE
        } else {
            HEDGE_REPRS_OTHER
        };
        for &r in hedge_reprs {
            let sims = repr_centroids(uc, r);
            for &(_, ga, gb) in &HEDGE_PAIRS {
                w.push(sims[ga] - sims[gb]);
            }
        }

        let beauty_reprs = if is_core {
            BEAUTY_REPRS_CORE
        } else {
            BEAUTY_REPRS_OTHER
        };
        for &r in beauty_reprs {
            if r == M2Repr::Comp {
                w.push_slice(&uc.beauty_comp);
            } else {
                let b = beauty_from_12(repr_centroids(uc, r));
                w.push_slice(&b);
            }
        }

        emit_p32_for_unit(prof, u.tier, corpus, &mut w);
    }

    // ---- Module 3 ----
    for (u_idx, &u) in schema.units.iter().enumerate() {
        let uc = &sc.caches[u_idx];
        w.push_slice(&uc.native);
        if u.want_w50 {
            w.push(uc.w50_pvi);
            w.push(uc.w50_ent);
        }
    }
    for s in 0..N_SESSIONS {
        w.push_slice(&sess_extra[s]);
    }

    // ---- Module 4 ----
    for dp in &DRIFT_PAIRS {
        for strm in 0..N_PRIMARY_STREAMS {
            let ib = schema.unit_idx[dp.sess_b][strm].unwrap();
            let ia = schema.unit_idx[dp.sess_a][strm].unwrap();
            let cb = &sc.caches[ib];
            let ca = &sc.caches[ia];
            for c in 0..N_CENTROIDS {
                w.push(cb.comp[c] - ca.comp[c]);
            }
            for c in 0..N_CENTROIDS {
                w.push(cb.med10_jsd[c] - ca.med10_jsd[c]);
            }
            for g in 0..N_REAL_GENRES {
                w.push(cb.pref_comp[g] - ca.pref_comp[g]);
            }
            for &bi in &DRIFT_BEAUTY_IDXS {
                w.push(cb.beauty_comp[bi] - ca.beauty_comp[bi]);
            }
            for &ni in &DRIFT_NATIVE_IDXS {
                w.push(cb.native[ni] - ca.native[ni]);
            }
        }
        w.push(sess_extra[dp.sess_b][0] - sess_extra[dp.sess_a][0]);
    }

    // ---- Module 5 ----
    for s in 0..N_SESSIONS {
        for sd in &STREAM_DIFFS {
            let ib = schema.unit_idx[s][sd.strm_b].unwrap();
            let ia = schema.unit_idx[s][sd.strm_a].unwrap();
            let cb = &sc.caches[ib];
            let ca = &sc.caches[ia];
            for c in 0..N_CENTROIDS {
                w.push(cb.comp[c] - ca.comp[c]);
            }
            for g in 0..N_REAL_GENRES {
                w.push(cb.pref_comp[g] - ca.pref_comp[g]);
            }
            w.push(cb.beauty_comp[5] - ca.beauty_comp[5]);
            w.push(cb.native[0] - ca.native[0]);
            w.push(cb.native[10] - ca.native[10]);
            w.push(cb.native[2] - ca.native[2]);
        }
    }

    for (u_idx, &u) in schema.units.iter().enumerate() {
        if !unit_has_win_diff(u) {
            continue;
        }
        let uc = &sc.caches[u_idx];
        for c in 0..N_CENTROIDS {
            w.push(uc.med10_jsd[c] - uc.w10_jsd[c]);
        }
        for c in 0..N_CENTROIDS {
            w.push(uc.w20_jsd[c] - uc.w3_jsd[c]);
        }
        if unit_has_w50_diff(u) {
            for c in 0..N_CENTROIDS {
                w.push(uc.w50_jsd[c] - uc.w3_jsd[c]);
            }
        }
    }

    for s in [SESS_FULL, SESS_AM, SESS_PM, SESS_MID_CORE] {
        let ib = schema.unit_idx[s][STRM_ALL200].unwrap();
        let ia = schema.unit_idx[s][STRM_ALL].unwrap();
        let cb = &sc.caches[ib];
        let ca = &sc.caches[ia];
        for c in 0..N_CENTROIDS {
            w.push(cb.med10_jsd[c] - ca.med10_jsd[c]);
        }
        for c in 0..N_CENTROIDS {
            w.push(cb.w10_jsd[c] - ca.w10_jsd[c]);
        }
        for c in 0..N_CENTROIDS {
            w.push(cb.comp[c] - ca.comp[c]);
        }
        for &ni in &DRIFT_NATIVE_IDXS {
            w.push(cb.native[ni] - ca.native[ni]);
        }
    }

    assert_eq!(
        w.pos, schema.n_base,
        "内部错误: 写入列数 {} != schema.n_base {}",
        w.pos, schema.n_base
    );

    // Copy L1-cached row_buf into output matrix once (burst memcpy)
    unsafe {
        std::ptr::copy_nonoverlapping(
            sc.row_buf.as_ptr(),
            row_out.as_mut_ptr() as *mut f32,
            schema.n_base,
        );
    }

    Some(sc.pbuf.total_turnover)
}

// ============================================================================
// Pure Core Day Computation Entry (Zero CLI / Zero Global Side Effects)
// ============================================================================

pub fn compute_branch1_day(
    date: i64,
    codes: &[String],
    corpus: &CompiledCorpus,
    fft_plan: &Fft512Plan,
    schema: &FactorSchema,
    industry_map: &HashMap<String, u8>,
) -> Result<(Vec<String>, Vec<f32>), String> {
    if codes.is_empty() {
        return Err("当日候选股票列表为空".to_string());
    }
    let n_cand = codes.len();
    let n_total = schema.n_total;
    let n_base = schema.n_base;
    let date_str = date.to_string();
    let date_bytes = date_str.as_bytes();

    // Allocate ONE MaybeUninit<f32> matrix + parallel first-touch pre-fault (zero global side effects).
    let mut vals_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(n_cand * n_total);
    // SAFETY: MaybeUninit<f32> has no validity invariant; Stage 1 writes [0..n_base) and Stage 2 writes [n_base..n_total).
    unsafe {
        vals_uninit.set_len(n_cand * n_total);
    }
    prepopulate_par(&mut vals_uninit);

    let mut stock_meta: Vec<Option<f64>> = vec![None; n_cand];

    vals_uninit
        .par_chunks_exact_mut(n_total)
        .zip(codes.par_iter())
        .zip(stock_meta.par_iter_mut())
        .with_max_len(1)
        .for_each_init(
            || WorkerScratch::new(n_base),
            |sc, ((row_out, code), meta_slot)| {
                if read_and_stream_trade(code, date, date_bytes, &mut sc.pbuf).is_err() {
                    return;
                }
                if !sc.pbuf.has_any_trade {
                    return;
                }
                if let Some(turn) = compute_stock_base_into_uninit(
                    sc,
                    corpus,
                    fft_plan,
                    schema,
                    &mut row_out[0..n_base],
                ) {
                    *meta_slot = Some(turn);
                }
            },
        );

    // Collect valid stocks deterministically in sorted code order; compact in-place ONLY if any stock was empty
    let mut valid_codes: Vec<String> = Vec::with_capacity(n_cand);
    let mut turnovers: Vec<f64> = Vec::with_capacity(n_cand);
    let mut industries: Vec<u8> = Vec::with_capacity(n_cand);

    let mut dst_row_idx = 0usize;
    for src_row_idx in 0..n_cand {
        if let Some(turn) = stock_meta[src_row_idx] {
            if dst_row_idx != src_row_idx {
                let src_start = src_row_idx * n_total;
                let dst_start = dst_row_idx * n_total;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        vals_uninit.as_ptr().add(src_start),
                        vals_uninit.as_mut_ptr().add(dst_start),
                        n_base,
                    );
                }
            }
            let code = &codes[src_row_idx];
            valid_codes.push(code.clone());
            turnovers.push(turn);
            industries.push(industry_map.get(code).copied().unwrap_or(0));
            dst_row_idx += 1;
        }
    }

    let n_valid = valid_codes.len();
    if n_valid == 0 {
        return Err(format!("当日有效逐笔股票数为 0: date={date}"));
    }
    vals_uninit.truncate(n_valid * n_total);

    // Module 6: 3-scale parallel cross-sectional z-score (initializes [n_base..n_total) completely)
    let liq5 = assign_liq5_buckets(&turnovers);
    fill_module6_cross_section_uninit(
        &mut vals_uninit,
        n_valid,
        n_total,
        n_base,
        &schema.cs_src_indices,
        &industries,
        &liq5,
    );

    let vals_flat: Vec<f32> = unsafe {
        let ptr = vals_uninit.as_mut_ptr() as *mut f32;
        let len = vals_uninit.len();
        let cap = vals_uninit.capacity();
        std::mem::forget(vals_uninit);
        Vec::from_raw_parts(ptr, len, cap)
    };

    Ok((valid_codes, vals_flat))
}
