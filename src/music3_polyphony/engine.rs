//! 纯核心单日横截面计算引擎（无 CLI / 文件打开依赖，直接复用当前 rayon 线程池）。

use super::corpus::{CorpusV2Ref, EPS_VAR, N_CENTROIDS, N_HEDGES};
use super::polyphony::{
    eval_cross_layer_profile, eval_dual_voice_match, extract_dual_voice_session, DomScratch,
    N_CROSS_BASE, N_CROSS_FULL, N_UNIV,
};
use super::schema::{
    cross_drift_offset, cross_mdelta_offset, cross_prim_offset, cross_sec_offset, Schema,
    CORE_SESS_IDX, MDELTA_IDX, N_CROSS_COLS, N_CROSS_MODES, N_MIRROR_COLS, N_PER_STOCK_COLS,
    N_SESSIONS, N_TOTAL_COLS, OFF_DEEP_DRIFT, OFF_DEEP_FULL, OFF_DEEP_SUB, OFF_DUAL_RES,
    OFF_HEDGE_CORE, OFF_HEDGE_PIL_FULL, OFF_UNIV, OFF_UNIV_DRIFT, PER_CH_COLS, SESSION_TIERS,
    SUB_CORE_SESS_IDX,
};
use super::streaming_reader::{
    has_pos_var, stream_market_csv, stream_transaction_csv, CompactMktSnap, CompactTxEv,
    CrossProfiles, ProfileBuilder, US_11700, US_13320, US_14220, US_1800, US_5400, US_7200,
    US_900, US_9000, US_EDGE_GAP,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

const ONSET_MERGE_EPS_US: i64 = 20_000; // 20 ms

pub struct StockTask {
    pub code: String,
    pub has_tx: bool,
    pub has_mkt: bool,
    pub est_bytes: u64,
}

struct EdgeScratch {
    t: Vec<i64>,
    va: Vec<f64>,
    vb: Vec<f64>,
}

impl EdgeScratch {
    fn new() -> Self {
        Self {
            t: Vec::with_capacity(8_192),
            va: Vec::with_capacity(8_192),
            vb: Vec::with_capacity(8_192),
        }
    }
}

struct StockScratch {
    tx_evs: Vec<CompactTxEv>,
    amts: Vec<f64>,
    t_on: Vec<i64>,
    buy_amt: Vec<f64>,
    sell_amt: Vec<f64>,
    buy_cnt: Vec<f64>,
    sell_cnt: Vec<f64>,
    big_amt: Vec<f64>,
    small_amt: Vec<f64>,
    ud_t: Vec<i64>,
    ud_up: Vec<f64>,
    ud_dn: Vec<f64>,

    mk_snaps: Vec<CompactMktSnap>,
    l5_t: Vec<i64>,
    l5_a: Vec<f64>,
    l5_b: Vec<f64>,
    l1_t: Vec<i64>,
    l1_a: Vec<f64>,
    l1_b: Vec<f64>,
    add_t: Vec<i64>,
    add_a: Vec<f64>,
    add_b: Vec<f64>,
    sub_t: Vec<i64>,
    sub_a: Vec<f64>,
    sub_b: Vec<f64>,
    c_t: Vec<i64>,
    c_a: Vec<f64>,
    c_b: Vec<f64>,

    dom: DomScratch,
    edge: EdgeScratch,
}

impl StockScratch {
    fn new() -> Self {
        Self {
            tx_evs: Vec::with_capacity(65_536),
            amts: Vec::with_capacity(65_536),
            t_on: Vec::with_capacity(32_768),
            buy_amt: Vec::with_capacity(32_768),
            sell_amt: Vec::with_capacity(32_768),
            buy_cnt: Vec::with_capacity(32_768),
            sell_cnt: Vec::with_capacity(32_768),
            big_amt: Vec::with_capacity(32_768),
            small_amt: Vec::with_capacity(32_768),
            ud_t: Vec::with_capacity(16_384),
            ud_up: Vec::with_capacity(16_384),
            ud_dn: Vec::with_capacity(16_384),
            mk_snaps: Vec::with_capacity(8_192),
            l5_t: Vec::with_capacity(8_192),
            l5_a: Vec::with_capacity(8_192),
            l5_b: Vec::with_capacity(8_192),
            l1_t: Vec::with_capacity(8_192),
            l1_a: Vec::with_capacity(8_192),
            l1_b: Vec::with_capacity(8_192),
            add_t: Vec::with_capacity(8_192),
            add_a: Vec::with_capacity(8_192),
            add_b: Vec::with_capacity(8_192),
            sub_t: Vec::with_capacity(8_192),
            sub_a: Vec::with_capacity(8_192),
            sub_b: Vec::with_capacity(8_192),
            c_t: Vec::with_capacity(8_192),
            c_a: Vec::with_capacity(8_192),
            c_b: Vec::with_capacity(8_192),
            dom: DomScratch::new(),
            edge: EdgeScratch::new(),
        }
    }
}

#[inline]
fn session_bounds(sess: usize) -> (i64, i64) {
    match sess {
        0 => (0, US_14220 + 1),
        1 => (0, US_7200),
        2 => (US_7200, US_14220 + 1),
        3 => (0, US_900),
        4 => (0, US_1800),
        5 => (US_1800, US_5400),
        6 => (US_5400, US_7200),
        7 => (US_7200, US_9000),
        8 => (US_9000, US_11700),
        9 => (US_11700, US_14220 + 1),
        10 => (US_13320, US_14220 + 1),
        11 => (US_1800, US_11700),
        _ => (0, 0),
    }
}

fn fill_channel_cols(
    ch: usize,
    t_rel: &[i64],
    va: &[f64],
    vb: &[f64],
    corpus: &CorpusV2Ref,
    dom_scratch: &mut DomScratch,
    edge_scratch: &mut EdgeScratch,
    row_local: &mut [f32],
) {
    if t_rel.is_empty() {
        return;
    }
    let ch_base = ch * PER_CH_COLS;

    let mut univ_all: [Option<[f32; N_UNIV]>; N_SESSIONS] = [None; N_SESSIONS];
    let mut midcore_univ_b64: Option<[f32; N_UNIV]> = None;

    let mut w20_core: [Option<[f32; 8]>; 6] = [None; 6];
    let mut hsim_core: [Option<[f32; N_HEDGES]>; 6] = [None; 6];
    let mut hzc_core: [Option<[f32; N_HEDGES]>; 6] = [None; 6];

    for sess in 0..N_SESSIONS {
        let tier = SESSION_TIERS[sess];
        let (ts, aslice, bslice): (&[i64], &[f64], &[f64]) = if sess == 12 {
            edge_scratch.t.clear();
            edge_scratch.va.clear();
            edge_scratch.vb.clear();
            let o30_end = t_rel.partition_point(|&t| t < US_1800);
            let c42_start = t_rel.partition_point(|&t| t < US_11700);
            for k in 0..o30_end {
                edge_scratch.t.push(t_rel[k]);
                edge_scratch.va.push(va[k]);
                edge_scratch.vb.push(vb[k]);
            }
            for k in c42_start..t_rel.len() {
                edge_scratch.t.push(t_rel[k] - US_EDGE_GAP);
                edge_scratch.va.push(va[k]);
                edge_scratch.vb.push(vb[k]);
            }
            (&edge_scratch.t, &edge_scratch.va, &edge_scratch.vb)
        } else {
            let (lo_us, hi_us) = session_bounds(sess);
            let i0 = t_rel.partition_point(|&t| t < lo_us);
            let i1 = t_rel.partition_point(|&t| t < hi_us);
            (&t_rel[i0..i1], &va[i0..i1], &vb[i0..i1])
        };

        let dv = match extract_dual_voice_session(ts, aslice, bslice, tier, dom_scratch) {
            Some(x) => x,
            None => continue,
        };

        let is_core_pos = CORE_SESS_IDX.iter().position(|&x| x == sess);
        let is_sub_core_pos = SUB_CORE_SESS_IDX.iter().position(|&x| x == sess);
        let use_b64_primary = !dv.has_xc256;
        let deep_mode: u8 = if sess == 0 {
            2
        } else if is_sub_core_pos.is_some() {
            1
        } else {
            0
        };
        let need_dual_res = sess == 0 || sess == 1 || sess == 2 || sess == 11;
        let need_pillar_hedges = sess == 0;

        let mut mid64_buf = [f32::NAN; N_UNIV];
        let mr = eval_dual_voice_match(
            &dv,
            corpus,
            use_b64_primary,
            deep_mode,
            need_dual_res,
            need_pillar_hedges,
            if sess == 11 {
                Some(&mut mid64_buf)
            } else {
                None
            },
        );
        if sess == 11 {
            midcore_univ_b64 = Some(mid64_buf);
        }

        let u_off = ch_base + OFF_UNIV + sess * N_UNIV;
        row_local[u_off..(u_off + N_UNIV)].copy_from_slice(&mr.univ);
        univ_all[sess] = Some(mr.univ);

        if sess == 0 {
            let mut p = ch_base + OFF_DEEP_FULL;
            row_local[p..(p + 8)].copy_from_slice(&mr.w20_block);
            p += 8;
            for arr in [
                &mr.jt_jsd,
                &mr.jt_cos,
                &mr.jt_l1,
                &mr.cg5_jsd,
                &mr.cg5_cos,
                &mr.cg5_w1,
                &mr.cg10_jsd,
                &mr.cg10_cos,
                &mr.cg10_w1,
                &mr.cg20_jsd,
                &mr.cg20_cos,
                &mr.cg20_w1,
                &mr.xc_pear,
                &mr.xc_cos,
            ] {
                row_local[p..(p + N_CENTROIDS)].copy_from_slice(arr);
                p += N_CENTROIDS;
            }
            let mut hp = ch_base + OFF_HEDGE_PIL_FULL;
            row_local[hp..(hp + N_HEDGES)].copy_from_slice(&mr.hedges_cg10_w1);
            hp += N_HEDGES;
            row_local[hp..(hp + N_HEDGES)].copy_from_slice(&mr.hedges_jt_jsd);
            hp += N_HEDGES;
            row_local[hp..(hp + N_HEDGES)].copy_from_slice(&mr.hedges_xc_pear);
        }

        if let Some(sub_i) = is_sub_core_pos {
            let mut p = ch_base + OFF_DEEP_SUB + sub_i * 80;
            row_local[p..(p + 8)].copy_from_slice(&mr.w20_block);
            p += 8;
            for arr in [
                &mr.jt_l1,
                &mr.cg5_w1,
                &mr.cg10_jsd,
                &mr.cg10_w1,
                &mr.cg20_jsd,
                &mr.xc_pear,
            ] {
                row_local[p..(p + N_CENTROIDS)].copy_from_slice(arr);
                p += N_CENTROIDS;
            }
        }

        if sess == 0 || sess == 1 || sess == 2 {
            let p = ch_base + OFF_DUAL_RES + sess * 31;
            row_local[p..(p + 31)].copy_from_slice(&mr.dual_res_b64);
        } else if sess == 11 {
            let p = ch_base + OFF_DUAL_RES + 93;
            row_local[p..(p + 7)].copy_from_slice(&mr.dual_res_b64[0..7]);
        }

        if let Some(ci) = is_core_pos {
            let p = ch_base + OFF_HEDGE_CORE + ci * (2 * N_HEDGES);
            row_local[p..(p + N_HEDGES)].copy_from_slice(&mr.hedges_sim);
            row_local[(p + N_HEDGES)..(p + 2 * N_HEDGES)].copy_from_slice(&mr.hedges_zcore);
            w20_core[ci] = Some(mr.w20_block);
            hsim_core[ci] = Some(mr.hedges_sim);
            hzc_core[ci] = Some(mr.hedges_zcore);
        }
    }

    let drift_pairs: [(Option<&[f32; N_UNIV]>, Option<&[f32; N_UNIV]>); 4] = [
        (univ_all[2].as_ref(), univ_all[1].as_ref()),
        (univ_all[9].as_ref(), univ_all[4].as_ref()),
        (midcore_univ_b64.as_ref(), univ_all[12].as_ref()),
        (univ_all[10].as_ref(), univ_all[3].as_ref()),
    ];
    for (d, &(hi_opt, lo_opt)) in drift_pairs.iter().enumerate() {
        if let (Some(hi), Some(lo)) = (hi_opt, lo_opt) {
            let off = ch_base + OFF_UNIV_DRIFT + d * N_UNIV;
            for k in 0..N_UNIV {
                let v = hi[k] - lo[k];
                row_local[off + k] = if v.is_finite() { v } else { f32::NAN };
            }
        }
    }

    for (d, &(hi_ci, lo_ci)) in [(2usize, 1usize), (4usize, 3usize)].iter().enumerate() {
        let mut p = ch_base + OFF_DEEP_DRIFT + d * 64;
        if let (Some(hi), Some(lo)) = (w20_core[hi_ci].as_ref(), w20_core[lo_ci].as_ref()) {
            for k in 0..8 {
                let v = hi[k] - lo[k];
                row_local[p + k] = if v.is_finite() { v } else { f32::NAN };
            }
        }
        p += 8;
        if let (Some(hi), Some(lo)) = (hsim_core[hi_ci].as_ref(), hsim_core[lo_ci].as_ref()) {
            for h in 0..N_HEDGES {
                let v = hi[h] - lo[h];
                row_local[p + h] = if v.is_finite() { v } else { f32::NAN };
            }
        }
        p += N_HEDGES;
        if let (Some(hi), Some(lo)) = (hzc_core[hi_ci].as_ref(), hzc_core[lo_ci].as_ref()) {
            for h in 0..N_HEDGES {
                let v = hi[h] - lo[h];
                row_local[p + h] = if v.is_finite() { v } else { f32::NAN };
            }
        }
    }
}

fn consolidate_20ms_into(
    ev_t: &[i64],
    ev_va: &[f64],
    ev_vb: &[f64],
    t_on: &mut Vec<i64>,
    va_on: &mut Vec<f64>,
    vb_on: &mut Vec<f64>,
) {
    t_on.clear();
    va_on.clear();
    vb_on.clear();
    let n = ev_t.len();
    if n == 0 {
        return;
    }
    let mut cur_t = ev_t[0];
    let mut cur_a = ev_va[0];
    let mut cur_b = ev_vb[0];
    for k in 1..n {
        if ev_t[k] - cur_t < ONSET_MERGE_EPS_US {
            cur_a += ev_va[k];
            cur_b += ev_vb[k];
        } else {
            t_on.push(cur_t);
            va_on.push(cur_a);
            vb_on.push(cur_b);
            cur_t = ev_t[k];
            cur_a = ev_va[k];
            cur_b = ev_vb[k];
        }
    }
    t_on.push(cur_t);
    va_on.push(cur_a);
    vb_on.push(cur_b);
}

struct StockMeta {
    tot_tx_amt: f64,
    prof_tx: CrossProfiles,
    prof_ob: CrossProfiles,
}

fn process_stock_streaming(
    task: &StockTask,
    date: i64,
    corpus: &CorpusV2Ref,
    sc: &mut StockScratch,
    row_uninit: &mut [MaybeUninit<f32>],
) -> StockMeta {
    for slot in row_uninit.iter_mut() {
        slot.write(f32::NAN);
    }
    // SAFETY: all N_PER_STOCK_COLS elements were just initialized above.
    let row_local: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(row_uninit.as_mut_ptr() as *mut f32, row_uninit.len()) };

    // 1. Streaming Transaction
    let (tot_tx_amt, prof_tx) = if task.has_tx {
        match stream_transaction_csv(&task.code, date, &mut sc.tx_evs) {
            Ok((sorted, tot_amt, prof_tx)) => {
                if !sc.tx_evs.is_empty() && tot_amt > EPS_VAR {
                    if !sorted {
                        sc.tx_evs.sort_by_key(|x| x.rel_us);
                    }
                    sc.amts.clear();
                    for ev in &sc.tx_evs {
                        sc.amts.push(ev.turnover);
                    }
                    let p75 = if sc.amts.len() == 1 {
                        sc.amts[0]
                    } else {
                        let idx = ((sc.amts.len() * 3) / 4).min(sc.amts.len() - 1);
                        let (_, r, _) = sc.amts.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
                        *r
                    };
                    let any_strictly_below = sc.tx_evs.iter().any(|x| x.turnover < p75);

                    sc.t_on.clear();
                    sc.buy_amt.clear();
                    sc.sell_amt.clear();
                    sc.buy_cnt.clear();
                    sc.sell_cnt.clear();
                    sc.big_amt.clear();
                    sc.small_amt.clear();
                    sc.ud_t.clear();
                    sc.ud_up.clear();
                    sc.ud_dn.clear();

                    let mut cur_t = sc.tx_evs[0].rel_us;
                    let (mut c_ba, mut c_sa, mut c_bc, mut c_sc, mut c_big, mut c_sml) =
                        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

                    let mut prev_p = sc.tx_evs[0].price;
                    let mut has_ud = false;
                    let mut ud_cur_t = 0i64;
                    let mut ud_cur_u = 0.0f64;
                    let mut ud_cur_d = 0.0f64;

                    for k in 0..sc.tx_evs.len() {
                        let ev = sc.tx_evs[k];
                        let t = ev.rel_us;
                        let amt = ev.turnover;
                        let side = ev.side;
                        let is_big = if any_strictly_below {
                            amt >= p75
                        } else {
                            amt > p75
                        };

                        if t - cur_t < ONSET_MERGE_EPS_US {
                            if side == 0 {
                                c_ba += amt;
                                c_bc += 1.0;
                            } else {
                                c_sa += amt;
                                c_sc += 1.0;
                            }
                            if is_big {
                                c_big += amt;
                            } else {
                                c_sml += amt;
                            }
                        } else {
                            sc.t_on.push(cur_t);
                            sc.buy_amt.push(c_ba);
                            sc.sell_amt.push(c_sa);
                            sc.buy_cnt.push(c_bc);
                            sc.sell_cnt.push(c_sc);
                            sc.big_amt.push(c_big);
                            sc.small_amt.push(c_sml);

                            cur_t = t;
                            c_ba = if side == 0 { amt } else { 0.0 };
                            c_sa = if side == 1 { amt } else { 0.0 };
                            c_bc = if side == 0 { 1.0 } else { 0.0 };
                            c_sc = if side == 1 { 1.0 } else { 0.0 };
                            c_big = if is_big { amt } else { 0.0 };
                            c_sml = if !is_big { amt } else { 0.0 };
                        }

                        if k > 0 {
                            let prc = ev.price;
                            let dir = if prc > prev_p {
                                1i8
                            } else if prc < prev_p {
                                -1i8
                            } else {
                                0i8
                            };
                            if dir != 0 {
                                prev_p = prc;
                                if !has_ud {
                                    has_ud = true;
                                    ud_cur_t = t;
                                    ud_cur_u = if dir > 0 { amt } else { 0.0 };
                                    ud_cur_d = if dir < 0 { amt } else { 0.0 };
                                } else if t - ud_cur_t < ONSET_MERGE_EPS_US {
                                    if dir > 0 {
                                        ud_cur_u += amt;
                                    } else {
                                        ud_cur_d += amt;
                                    }
                                } else {
                                    sc.ud_t.push(ud_cur_t);
                                    sc.ud_up.push(ud_cur_u);
                                    sc.ud_dn.push(ud_cur_d);
                                    ud_cur_t = t;
                                    ud_cur_u = if dir > 0 { amt } else { 0.0 };
                                    ud_cur_d = if dir < 0 { amt } else { 0.0 };
                                }
                            }
                        }
                    }
                    sc.t_on.push(cur_t);
                    sc.buy_amt.push(c_ba);
                    sc.sell_amt.push(c_sa);
                    sc.buy_cnt.push(c_bc);
                    sc.sell_cnt.push(c_sc);
                    sc.big_amt.push(c_big);
                    sc.small_amt.push(c_sml);
                    if has_ud {
                        sc.ud_t.push(ud_cur_t);
                        sc.ud_up.push(ud_cur_u);
                        sc.ud_dn.push(ud_cur_d);
                    }

                    fill_channel_cols(
                        0,
                        &sc.t_on,
                        &sc.buy_amt,
                        &sc.sell_amt,
                        corpus,
                        &mut sc.dom,
                        &mut sc.edge,
                        row_local,
                    );
                    fill_channel_cols(
                        1,
                        &sc.t_on,
                        &sc.buy_cnt,
                        &sc.sell_cnt,
                        corpus,
                        &mut sc.dom,
                        &mut sc.edge,
                        row_local,
                    );
                    fill_channel_cols(
                        2,
                        &sc.t_on,
                        &sc.big_amt,
                        &sc.small_amt,
                        corpus,
                        &mut sc.dom,
                        &mut sc.edge,
                        row_local,
                    );
                    fill_channel_cols(
                        3,
                        &sc.ud_t,
                        &sc.ud_up,
                        &sc.ud_dn,
                        corpus,
                        &mut sc.dom,
                        &mut sc.edge,
                        row_local,
                    );
                }
                (tot_amt, prof_tx)
            }
            Err(_) => (0.0, CrossProfiles::default()),
        }
    } else {
        (0.0, CrossProfiles::default())
    };

    // 2. Streaming Market Data
    let prof_ob = if task.has_mkt {
        match stream_market_csv(&task.code, date, &mut sc.mk_snaps) {
            Ok(sorted) => {
                if sc.mk_snaps.len() >= 2 {
                    if !sorted {
                        sc.mk_snaps.sort_by_key(|x| x.rel_us);
                    }
                    let mut w = 0usize;
                    for r in 0..sc.mk_snaps.len() {
                        let item = sc.mk_snaps[r];
                        if w > 0 && sc.mk_snaps[w - 1].rel_us == item.rel_us {
                            sc.mk_snaps[w - 1] = item;
                        } else {
                            sc.mk_snaps[w] = item;
                            w += 1;
                        }
                    }
                    sc.mk_snaps.truncate(w);

                    if sc.mk_snaps.len() >= 2 {
                        sc.l5_t.clear();
                        sc.l5_a.clear();
                        sc.l5_b.clear();
                        sc.l1_t.clear();
                        sc.l1_a.clear();
                        sc.l1_b.clear();
                        sc.add_t.clear();
                        sc.add_a.clear();
                        sc.add_b.clear();
                        sc.sub_t.clear();
                        sc.sub_a.clear();
                        sc.sub_b.clear();
                        let mut pb = ProfileBuilder::new();

                        for k in 1..sc.mk_snaps.len() {
                            let cur = sc.mk_snaps[k];
                            let prv = sc.mk_snaps[k - 1];
                            let tk = cur.rel_us;

                            let db5 = (cur.bd5 - prv.bd5).abs();
                            let da5 = (cur.ad5 - prv.ad5).abs();
                            if db5 + da5 > EPS_VAR {
                                sc.l5_t.push(tk);
                                sc.l5_a.push(db5);
                                sc.l5_b.push(da5);
                                pb.add(tk, db5 + da5);
                            }

                            let db1 = (cur.bd1 - prv.bd1).abs();
                            let da1 = (cur.ad1 - prv.ad1).abs();
                            if db1 + da1 > EPS_VAR {
                                sc.l1_t.push(tk);
                                sc.l1_a.push(db1);
                                sc.l1_b.push(da1);
                            }

                            let dtb = cur.tbid - prv.tbid;
                            let dta = cur.task - prv.task;
                            let add_b_v = dtb.max(0.0);
                            let add_a_v = dta.max(0.0);
                            if add_b_v + add_a_v > EPS_VAR {
                                sc.add_t.push(tk);
                                sc.add_a.push(add_b_v);
                                sc.add_b.push(add_a_v);
                            }
                            let sub_b_v = (-dtb).max(0.0);
                            let sub_a_v = (-dta).max(0.0);
                            if sub_b_v + sub_a_v > EPS_VAR {
                                sc.sub_t.push(tk);
                                sc.sub_a.push(sub_b_v);
                                sc.sub_b.push(sub_a_v);
                            }
                        }

                        let p_ob = pb.finish();

                        consolidate_20ms_into(
                            &sc.l5_t,
                            &sc.l5_a,
                            &sc.l5_b,
                            &mut sc.c_t,
                            &mut sc.c_a,
                            &mut sc.c_b,
                        );
                        fill_channel_cols(
                            4,
                            &sc.c_t,
                            &sc.c_a,
                            &sc.c_b,
                            corpus,
                            &mut sc.dom,
                            &mut sc.edge,
                            row_local,
                        );

                        consolidate_20ms_into(
                            &sc.l1_t,
                            &sc.l1_a,
                            &sc.l1_b,
                            &mut sc.c_t,
                            &mut sc.c_a,
                            &mut sc.c_b,
                        );
                        fill_channel_cols(
                            5,
                            &sc.c_t,
                            &sc.c_a,
                            &sc.c_b,
                            corpus,
                            &mut sc.dom,
                            &mut sc.edge,
                            row_local,
                        );

                        consolidate_20ms_into(
                            &sc.add_t,
                            &sc.add_a,
                            &sc.add_b,
                            &mut sc.c_t,
                            &mut sc.c_a,
                            &mut sc.c_b,
                        );
                        fill_channel_cols(
                            6,
                            &sc.c_t,
                            &sc.c_a,
                            &sc.c_b,
                            corpus,
                            &mut sc.dom,
                            &mut sc.edge,
                            row_local,
                        );

                        consolidate_20ms_into(
                            &sc.sub_t,
                            &sc.sub_a,
                            &sc.sub_b,
                            &mut sc.c_t,
                            &mut sc.c_a,
                            &mut sc.c_b,
                        );
                        fill_channel_cols(
                            7,
                            &sc.c_t,
                            &sc.c_a,
                            &sc.c_b,
                            corpus,
                            &mut sc.dom,
                            &mut sc.edge,
                            row_local,
                        );

                        p_ob
                    } else {
                        CrossProfiles::default()
                    }
                } else {
                    CrossProfiles::default()
                }
            }
            Err(_) => CrossProfiles::default(),
        }
    } else {
        CrossProfiles::default()
    };

    StockMeta {
        tot_tx_amt,
        prof_tx,
        prof_ob,
    }
}

struct BgMean<const N: usize> {
    mkt: [f64; N],
    mkt_cnt: usize,
    ind: Vec<[f64; N]>,
    ind_cnt: [usize; 32],
    liq: Vec<[f64; N]>,
    liq_cnt: [usize; 5],
}

impl<const N: usize> BgMean<N> {
    fn new() -> Self {
        Self {
            mkt: [0.0; N],
            mkt_cnt: 0,
            ind: vec![[0.0; N]; 32],
            ind_cnt: [0; 32],
            liq: vec![[0.0; N]; 5],
            liq_cnt: [0; 5],
        }
    }

    fn add(&mut self, p: &[f64; N], ind: u8, liq: u8) {
        for b in 0..N {
            self.mkt[b] += p[b];
        }
        self.mkt_cnt += 1;
        let iu = ind as usize;
        if iu > 0 && iu < 32 {
            for b in 0..N {
                self.ind[iu][b] += p[b];
            }
            self.ind_cnt[iu] += 1;
        }
        let lu = liq as usize;
        if lu < 5 {
            for b in 0..N {
                self.liq[lu][b] += p[b];
            }
            self.liq_cnt[lu] += 1;
        }
    }

    fn finalize(&mut self) {
        if self.mkt_cnt > 0 {
            let inv = 1.0 / (self.mkt_cnt as f64);
            for b in 0..N {
                self.mkt[b] *= inv;
            }
        }
        for iu in 1..32 {
            if self.ind_cnt[iu] > 0 {
                let inv = 1.0 / (self.ind_cnt[iu] as f64);
                for b in 0..N {
                    self.ind[iu][b] *= inv;
                }
            }
        }
        for lu in 0..5 {
            if self.liq_cnt[lu] > 0 {
                let inv = 1.0 / (self.liq_cnt[lu] as f64);
                for b in 0..N {
                    self.liq[lu][b] *= inv;
                }
            }
        }
    }

    #[inline]
    fn bg_for_mode(&self, mode: usize, ind: u8, liq: u8) -> Option<&[f64; N]> {
        match mode {
            1 => {
                if self.mkt_cnt >= 2 {
                    Some(&self.mkt)
                } else {
                    None
                }
            }
            2 => {
                let iu = ind as usize;
                if iu > 0 && iu < 32 && self.ind_cnt[iu] >= 3 {
                    Some(&self.ind[iu])
                } else if self.mkt_cnt >= 2 {
                    Some(&self.mkt)
                } else {
                    None
                }
            }
            3 => {
                let lu = liq as usize;
                if lu < 5 && self.liq_cnt[lu] >= 3 {
                    Some(&self.liq[lu])
                } else if self.mkt_cnt >= 2 {
                    Some(&self.mkt)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[inline]
fn downsample_256_to_64(p: &[f64; 256]) -> [f64; 64] {
    let mut out = [0.0f64; 64];
    for b in 0..64 {
        let base = b * 4;
        out[b] = p[base] + p[base + 1] + p[base + 2] + p[base + 3];
    }
    out
}

fn compute_module3_flat(
    metas: &[StockMeta],
    ind_of_stock: &[u8],
    liq5_of_stock: &[u8],
    corpus: &CorpusV2Ref,
) -> Vec<f32> {
    let n = metas.len();

    let mut bg_ob_256 = BgMean::<256>::new();
    let mut bg_tx_256 = BgMean::<256>::new();
    let mut bg_ob_sub: Vec<BgMean<64>> = (0..6).map(|_| BgMean::<64>::new()).collect();
    let mut bg_tx_sub: Vec<BgMean<64>> = (0..6).map(|_| BgMean::<64>::new()).collect();

    for i in 0..n {
        let ind = ind_of_stock[i];
        let liq = liq5_of_stock[i];
        if let Some(ref p) = metas[i].prof_ob.full256 {
            bg_ob_256.add(p, ind, liq);
        }
        if let Some(ref p) = metas[i].prof_tx.full256 {
            bg_tx_256.add(p, ind, liq);
        }
        for s in 0..6 {
            if let Some(ref p) = metas[i].prof_ob.sub64[s] {
                bg_ob_sub[s].add(p, ind, liq);
            }
            if let Some(ref p) = metas[i].prof_tx.sub64[s] {
                bg_tx_sub[s].add(p, ind, liq);
            }
        }
    }
    bg_ob_256.finalize();
    bg_tx_256.finalize();
    for s in 0..6 {
        bg_ob_sub[s].finalize();
        bg_tx_sub[s].finalize();
    }

    let total = n * N_CROSS_COLS;
    let mut uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total);
    // SAFETY: MaybeUninit<f32> has no validity invariant; every element is written below.
    unsafe {
        uninit.set_len(total);
    }

    uninit
        .par_chunks_mut(N_CROSS_COLS)
        .enumerate()
        .for_each(|(i, row_u)| {
            for slot in row_u.iter_mut() {
                slot.write(f32::NAN);
            }
            let row: &mut [f32] =
                unsafe { std::slice::from_raw_parts_mut(row_u.as_mut_ptr() as *mut f32, N_CROSS_COLS) };

            let ind = ind_of_stock[i];
            let liq = liq5_of_stock[i];
            let pob = &metas[i].prof_ob;
            let ptx = &metas[i].prof_tx;

            if let (Some(ref ob256), Some(ref tx256)) = (&pob.full256, &ptx.full256) {
                for m in 0..N_CROSS_MODES {
                    let mut a256 = *ob256;
                    let mut b256 = *tx256;
                    let valid = if m == 0 {
                        true
                    } else if let (Some(bg_a), Some(bg_b)) = (
                        bg_ob_256.bg_for_mode(m, ind, liq),
                        bg_tx_256.bg_for_mode(m, ind, liq),
                    ) {
                        for b in 0..256 {
                            a256[b] -= bg_a[b];
                            b256[b] -= bg_b[b];
                        }
                        has_pos_var(&a256) && has_pos_var(&b256)
                    } else {
                        false
                    };
                    if valid {
                        let off0 = cross_prim_offset(m, 0) - N_PER_STOCK_COLS;
                        eval_cross_layer_profile(
                            &a256,
                            &b256,
                            false,
                            corpus,
                            true,
                            &mut row[off0..(off0 + N_CROSS_FULL)],
                        );
                        let a64 = downsample_256_to_64(&a256);
                        let b64 = downsample_256_to_64(&b256);
                        if has_pos_var(&a64) && has_pos_var(&b64) {
                            let off1 = cross_prim_offset(m, 1) - N_PER_STOCK_COLS;
                            eval_cross_layer_profile(
                                &a64,
                                &b64,
                                true,
                                corpus,
                                true,
                                &mut row[off1..(off1 + N_CROSS_FULL)],
                            );
                        }
                    }
                }
            }

            for s in 0..6 {
                if let (Some(ref ob64), Some(ref tx64)) = (&pob.sub64[s], &ptx.sub64[s]) {
                    let is_prim = s < 2;
                    for m in 0..N_CROSS_MODES {
                        let mut a64 = *ob64;
                        let mut b64 = *tx64;
                        let valid = if m == 0 {
                            true
                        } else if let (Some(bg_a), Some(bg_b)) = (
                            bg_ob_sub[s].bg_for_mode(m, ind, liq),
                            bg_tx_sub[s].bg_for_mode(m, ind, liq),
                        ) {
                            for b in 0..64 {
                                a64[b] -= bg_a[b];
                                b64[b] -= bg_b[b];
                            }
                            has_pos_var(&a64) && has_pos_var(&b64)
                        } else {
                            false
                        };
                        if valid {
                            if is_prim {
                                let off = cross_prim_offset(m, s + 2) - N_PER_STOCK_COLS;
                                eval_cross_layer_profile(
                                    &a64,
                                    &b64,
                                    true,
                                    corpus,
                                    true,
                                    &mut row[off..(off + N_CROSS_FULL)],
                                );
                            } else {
                                let off = cross_sec_offset(m, s - 2) - N_PER_STOCK_COLS;
                                eval_cross_layer_profile(
                                    &a64,
                                    &b64,
                                    true,
                                    corpus,
                                    false,
                                    &mut row[off..(off + N_CROSS_BASE)],
                                );
                            }
                        }
                    }
                }
            }

            let prim_v = [0usize, 2, 3];
            let mode_pairs = [(1usize, 0usize), (2, 1), (3, 1)];
            for (vi, &pv) in prim_v.iter().enumerate() {
                for (di, &(m_hi, m_lo)) in mode_pairs.iter().enumerate() {
                    let off_hi = cross_prim_offset(m_hi, pv) - N_PER_STOCK_COLS;
                    let off_lo = cross_prim_offset(m_lo, pv) - N_PER_STOCK_COLS;
                    let off_dst = cross_mdelta_offset(vi, di) - N_PER_STOCK_COLS;
                    for (k, &fi) in MDELTA_IDX.iter().enumerate() {
                        let v = row[off_hi + fi] - row[off_lo + fi];
                        row[off_dst + k] = if v.is_finite() { v } else { f32::NAN };
                    }
                }
            }

            for m in 0..N_CROSS_MODES {
                let d_pairs = [
                    (
                        cross_prim_offset(m, 3) - N_PER_STOCK_COLS,
                        cross_prim_offset(m, 2) - N_PER_STOCK_COLS,
                    ),
                    (
                        cross_sec_offset(m, 1) - N_PER_STOCK_COLS,
                        cross_sec_offset(m, 0) - N_PER_STOCK_COLS,
                    ),
                    (
                        cross_sec_offset(m, 2) - N_PER_STOCK_COLS,
                        cross_sec_offset(m, 3) - N_PER_STOCK_COLS,
                    ),
                ];
                for (di, &(off_hi, off_lo)) in d_pairs.iter().enumerate() {
                    let off_dst = cross_drift_offset(m, di) - N_PER_STOCK_COLS;
                    for k in 0..N_CROSS_BASE {
                        let v = row[off_hi + k] - row[off_lo + k];
                        row[off_dst + k] = if v.is_finite() { v } else { f32::NAN };
                    }
                }
            }
        });

    unsafe_assume_init_vec(uninit)
}

#[inline]
fn unsafe_assume_init_vec(mut v: Vec<MaybeUninit<f32>>) -> Vec<f32> {
    let ptr = v.as_mut_ptr() as *mut f32;
    let len = v.len();
    let cap = v.capacity();
    std::mem::forget(v);
    // SAFETY: caller guarantees every element in 0..len has been initialized.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[inline]
fn zscore_f32_to_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    let n = src.len();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n {
        let v = src[i] as f64;
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt < 2 {
        for i in 0..n {
            dst[i].write(f32::NAN);
        }
        return;
    }
    let mu = sum / (cnt as f64);
    let mut var = 0.0f64;
    for i in 0..n {
        let v = src[i] as f64;
        if v.is_finite() {
            let d = v - mu;
            var += d * d;
        }
    }
    let sd = (var / (cnt as f64)).sqrt();
    if !sd.is_finite() || sd <= 1e-12 {
        for i in 0..n {
            dst[i].write(f32::NAN);
        }
        return;
    }
    let inv = 1.0 / sd;
    for i in 0..n {
        let v = src[i] as f64;
        if v.is_finite() {
            let z = ((v - mu) * inv) as f32;
            dst[i].write(if z.is_finite() { z } else { f32::NAN });
        } else {
            dst[i].write(f32::NAN);
        }
    }
}

fn zscore_3scales_uninit(
    src: &[f32],
    ind_of_stock: &[u8],
    liq5_of_stock: &[u8],
    dst_mkt: &mut [MaybeUninit<f32>],
    dst_ind: &mut [MaybeUninit<f32>],
    dst_liq: &mut [MaybeUninit<f32>],
) {
    let n = src.len();
    zscore_f32_to_uninit(src, dst_mkt);
    // SAFETY: dst_mkt was fully initialized above.
    let mkt_ref: &[f32] =
        unsafe { std::slice::from_raw_parts(dst_mkt.as_ptr() as *const f32, n) };

    let mut ind_sum = [0.0f64; 32];
    let mut ind_cnt = [0usize; 32];
    for i in 0..n {
        let v = src[i] as f64;
        let iu = ind_of_stock[i] as usize;
        if v.is_finite() && iu > 0 && iu < 32 {
            ind_sum[iu] += v;
            ind_cnt[iu] += 1;
        }
    }
    let mut ind_mu = [0.0f64; 32];
    for g in 1..32 {
        if ind_cnt[g] >= 2 {
            ind_mu[g] = ind_sum[g] / (ind_cnt[g] as f64);
        }
    }
    let mut ind_var = [0.0f64; 32];
    for i in 0..n {
        let v = src[i] as f64;
        let iu = ind_of_stock[i] as usize;
        if v.is_finite() && iu > 0 && iu < 32 && ind_cnt[iu] >= 2 {
            let d = v - ind_mu[iu];
            ind_var[iu] += d * d;
        }
    }
    let mut ind_inv = [0.0f64; 32];
    for g in 1..32 {
        if ind_cnt[g] >= 2 {
            let sd = (ind_var[g] / (ind_cnt[g] as f64)).sqrt();
            if sd.is_finite() && sd > 1e-12 {
                ind_inv[g] = 1.0 / sd;
            }
        }
    }
    for i in 0..n {
        let v = src[i] as f64;
        if !v.is_finite() {
            dst_ind[i].write(f32::NAN);
            continue;
        }
        let iu = ind_of_stock[i] as usize;
        if iu > 0 && iu < 32 && ind_inv[iu] > 0.0 {
            let z = ((v - ind_mu[iu]) * ind_inv[iu]) as f32;
            dst_ind[i].write(if z.is_finite() { z } else { f32::NAN });
        } else {
            dst_ind[i].write(mkt_ref[i]);
        }
    }

    let mut liq_sum = [0.0f64; 5];
    let mut liq_cnt = [0usize; 5];
    for i in 0..n {
        let v = src[i] as f64;
        let lu = liq5_of_stock[i] as usize;
        if v.is_finite() && lu < 5 {
            liq_sum[lu] += v;
            liq_cnt[lu] += 1;
        }
    }
    let mut liq_mu = [0.0f64; 5];
    for b in 0..5 {
        if liq_cnt[b] >= 2 {
            liq_mu[b] = liq_sum[b] / (liq_cnt[b] as f64);
        }
    }
    let mut liq_var = [0.0f64; 5];
    for i in 0..n {
        let v = src[i] as f64;
        let lu = liq5_of_stock[i] as usize;
        if v.is_finite() && lu < 5 && liq_cnt[lu] >= 2 {
            let d = v - liq_mu[lu];
            liq_var[lu] += d * d;
        }
    }
    let mut liq_inv = [0.0f64; 5];
    for b in 0..5 {
        if liq_cnt[b] >= 2 {
            let sd = (liq_var[b] / (liq_cnt[b] as f64)).sqrt();
            if sd.is_finite() && sd > 1e-12 {
                liq_inv[b] = 1.0 / sd;
            }
        }
    }
    for i in 0..n {
        let v = src[i] as f64;
        if !v.is_finite() {
            dst_liq[i].write(f32::NAN);
            continue;
        }
        let lu = liq5_of_stock[i] as usize;
        if lu < 5 && liq_inv[lu] > 0.0 {
            let z = ((v - liq_mu[lu]) * liq_inv[lu]) as f32;
            dst_liq[i].write(if z.is_finite() { z } else { f32::NAN });
        } else {
            dst_liq[i].write(mkt_ref[i]);
        }
    }
}

fn assign_liq5_buckets(metas: &[StockMeta], codes: &[String]) -> Vec<u8> {
    let n = metas.len();
    let mut valid: Vec<(f64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let a = metas[i].tot_tx_amt;
        if a > 0.0 && a.is_finite() {
            valid.push((a, i));
        }
    }
    valid.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| codes[x.1].cmp(&codes[y.1])));
    let mut out = vec![255u8; n];
    let m = valid.len();
    if m > 0 {
        for (rank, &(_, idx)) in valid.iter().enumerate() {
            let b = ((rank * 5) / m).min(4) as u8;
            out[idx] = b;
        }
    }
    out
}

fn transpose_row_to_col_tiled(
    src_row_major: &[f32],
    n_rows: usize,
    n_cols: usize,
    dst_col_uninit: &mut [MaybeUninit<f32>],
) {
    const TILE: usize = 64;
    dst_col_uninit
        .par_chunks_mut(TILE * n_rows)
        .enumerate()
        .for_each(|(cb, dst_blk)| {
            let c0 = cb * TILE;
            let cw = (n_cols - c0).min(TILE);
            let mut tile = [[f32::NAN; TILE]; TILE];

            let mut r0 = 0usize;
            while r0 < n_rows {
                let rh = (n_rows - r0).min(TILE);
                for dr in 0..rh {
                    let srow = &src_row_major[((r0 + dr) * n_cols + c0)..((r0 + dr) * n_cols + c0 + cw)];
                    for dc in 0..cw {
                        let v = srow[dc];
                        tile[dc][dr] = if v.is_finite() { v } else { f32::NAN };
                    }
                }
                for dc in 0..cw {
                    let dcol = &mut dst_blk[(dc * n_rows + r0)..(dc * n_rows + r0 + rh)];
                    for dr in 0..rh {
                        dcol[dr].write(tile[dc][dr]);
                    }
                }
                r0 += TILE;
            }
        });
}

fn transpose_col_to_row_tiled(col_major: &[f32], n_rows: usize, n_cols: usize) -> Vec<f32> {
    const TILE: usize = 64;
    let total = n_rows * n_cols;
    let mut row_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total);
    // SAFETY: MaybeUninit<f32> has no validity invariant; every element is written below.
    unsafe {
        row_uninit.set_len(total);
    }

    row_uninit
        .par_chunks_mut(TILE * n_cols)
        .enumerate()
        .for_each(|(rb, dst_blk)| {
            let r0 = rb * TILE;
            let rh = (n_rows - r0).min(TILE);
            let mut tile = [[f32::NAN; TILE]; TILE];

            let mut c0 = 0usize;
            while c0 < n_cols {
                let cw = (n_cols - c0).min(TILE);
                for dc in 0..cw {
                    let scol = &col_major[((c0 + dc) * n_rows + r0)..((c0 + dc) * n_rows + r0 + rh)];
                    for dr in 0..rh {
                        tile[dr][dc] = scol[dr];
                    }
                }
                for dr in 0..rh {
                    let drow = &mut dst_blk[(dr * n_cols + c0)..(dr * n_cols + c0 + cw)];
                    for dc in 0..cw {
                        drow[dc].write(tile[dr][dc]);
                    }
                }
                c0 += TILE;
            }
        });

    unsafe_assume_init_vec(row_uninit)
}

/// 纯核心单日横截面计算入口（直接复用当前 rayon 线程池）。
pub fn compute_branch3_day(
    date: i64,
    tasks: &[StockTask],
    corpus: &CorpusV2Ref,
    ind_map: &HashMap<String, u8>,
    schema: &Schema,
) -> (Vec<String>, Vec<f32>) {
    let n_stocks = tasks.len();
    if n_stocks == 0 {
        return (Vec::new(), Vec::new());
    }
    let threads = rayon::current_num_threads().max(1);

    // 1. Phase A: LPT atomic work queue + worker-owned StockScratch (automatically dropped after Phase A)
    let mut per_stock_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(n_stocks * N_PER_STOCK_COLS);
    unsafe {
        per_stock_uninit.set_len(n_stocks * N_PER_STOCK_COLS);
    }

    let mut metas_uninit: Vec<MaybeUninit<StockMeta>> = Vec::with_capacity(n_stocks);
    unsafe {
        metas_uninit.set_len(n_stocks);
    }

    let mut exec_order: Vec<usize> = (0..n_stocks).collect();
    exec_order.sort_unstable_by(|&a, &b| {
        tasks[b]
            .est_bytes
            .cmp(&tasks[a].est_bytes)
            .then_with(|| a.cmp(&b))
    });

    let cursor = AtomicUsize::new(0);
    let ps_base_addr = per_stock_uninit.as_mut_ptr() as usize;
    let meta_base_addr = metas_uninit.as_mut_ptr() as usize;
    let n_workers = threads.min(n_stocks.max(1));

    (0..n_workers).into_par_iter().for_each(|_| {
        let mut sc = StockScratch::new();
        loop {
            let job = cursor.fetch_add(1, Ordering::Relaxed);
            if job >= n_stocks {
                break;
            }
            let idx = exec_order[job];
            let row_u: &mut [MaybeUninit<f32>] = unsafe {
                let ptr = (ps_base_addr as *mut MaybeUninit<f32>).add(idx * N_PER_STOCK_COLS);
                std::slice::from_raw_parts_mut(ptr, N_PER_STOCK_COLS)
            };
            let meta = process_stock_streaming(&tasks[idx], date, corpus, &mut sc, row_u);
            unsafe {
                let mptr = (meta_base_addr as *mut MaybeUninit<StockMeta>).add(idx);
                (*mptr).write(meta);
            }
        }
    });

    let per_stock_mat = unsafe_assume_init_vec(per_stock_uninit);
    let metas: Vec<StockMeta> = {
        let ptr = metas_uninit.as_mut_ptr() as *mut StockMeta;
        let len = metas_uninit.len();
        let cap = metas_uninit.capacity();
        std::mem::forget(metas_uninit);
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    };

    let codes: Vec<String> = tasks.iter().map(|t| t.code.clone()).collect();

    // 2. Phase B: Module 3 (cross_ob_tx x 4 background modes)
    let ind_of_stock: Vec<u8> = codes
        .iter()
        .map(|c| ind_map.get(c).copied().unwrap_or(0))
        .collect();
    let liq5_of_stock = assign_liq5_buckets(&metas, &codes);
    let cross_mat = compute_module3_flat(&metas, &ind_of_stock, &liq5_of_stock, corpus);
    drop(metas);

    // 3. Phase C: Column-major tiled assembly + Module 4 (Mirror) + Module 5 (3-Scale Z)
    let n_base_cols = N_PER_STOCK_COLS + N_CROSS_COLS; // 22,988
    let mut col_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(N_TOTAL_COLS * n_stocks);
    unsafe {
        col_uninit.set_len(N_TOTAL_COLS * n_stocks);
    }

    let (base_u, rest_u) = col_uninit.split_at_mut(n_base_cols * n_stocks);
    let (ps_col_u, cr_col_u) = base_u.split_at_mut(N_PER_STOCK_COLS * n_stocks);
    transpose_row_to_col_tiled(&per_stock_mat, n_stocks, N_PER_STOCK_COLS, ps_col_u);
    transpose_row_to_col_tiled(&cross_mat, n_stocks, N_CROSS_COLS, cr_col_u);
    drop(per_stock_mat);
    drop(cross_mat);

    let base_cols: &[f32] =
        unsafe { std::slice::from_raw_parts(base_u.as_ptr() as *const f32, base_u.len()) };

    // Module 4: Mirror Divergence Engine (5,592 cols)
    let mut uniq_src: Vec<usize> = Vec::with_capacity(schema.mirror_recipes.len());
    for r in &schema.mirror_recipes {
        uniq_src.push(r.src_a);
        uniq_src.push(r.src_b);
    }
    uniq_src.sort_unstable();
    uniq_src.dedup();
    let mut col_to_zidx = vec![usize::MAX; n_base_cols];
    for (zi, &c) in uniq_src.iter().enumerate() {
        col_to_zidx[c] = zi;
    }

    let mut z_cache_u: Vec<MaybeUninit<f32>> = Vec::with_capacity(uniq_src.len() * n_stocks);
    unsafe {
        z_cache_u.set_len(uniq_src.len() * n_stocks);
    }
    z_cache_u
        .par_chunks_mut(n_stocks)
        .enumerate()
        .for_each(|(zi, dst)| {
            let c = uniq_src[zi];
            let src = &base_cols[(c * n_stocks)..((c + 1) * n_stocks)];
            zscore_f32_to_uninit(src, dst);
        });
    let z_cache = unsafe_assume_init_vec(z_cache_u);

    let (mir_u, zscale_u) = rest_u.split_at_mut(N_MIRROR_COLS * n_stocks);
    mir_u
        .par_chunks_mut(n_stocks)
        .enumerate()
        .for_each(|(mi, dst)| {
            let rec = schema.mirror_recipes[mi];
            debug_assert_eq!(rec.dst_col, n_base_cols + mi);
            let za_idx = col_to_zidx[rec.src_a];
            let zb_idx = col_to_zidx[rec.src_b];
            let za = &z_cache[(za_idx * n_stocks)..((za_idx + 1) * n_stocks)];
            let zb = &z_cache[(zb_idx * n_stocks)..((zb_idx + 1) * n_stocks)];
            if rec.is_consensus {
                for i in 0..n_stocks {
                    let v = 0.5 * (za[i] + zb[i]);
                    dst[i].write(if v.is_finite() { v } else { f32::NAN });
                }
            } else {
                for i in 0..n_stocks {
                    let v = za[i] - zb[i];
                    dst[i].write(if v.is_finite() { v } else { f32::NAN });
                }
            }
        });
    drop(z_cache);

    // Module 5: 3-Scale Cross-Sectional Standardization (1,064 x 3 = 3,192 cols)
    let mir_cols: &[f32] =
        unsafe { std::slice::from_raw_parts(mir_u.as_ptr() as *const f32, mir_u.len()) };

    let zscale_base_col = n_base_cols + N_MIRROR_COLS;
    zscale_u
        .par_chunks_mut(3 * n_stocks)
        .enumerate()
        .for_each(|(ri, dst3)| {
            let rec = schema.zscale_recipes[ri];
            debug_assert_eq!(rec.dst_mkt, zscale_base_col + ri * 3);
            debug_assert_eq!(rec.dst_ind, zscale_base_col + ri * 3 + 1);
            debug_assert_eq!(rec.dst_liq5, zscale_base_col + ri * 3 + 2);
            let src = if rec.src_col < n_base_cols {
                &base_cols[(rec.src_col * n_stocks)..((rec.src_col + 1) * n_stocks)]
            } else {
                let mc = rec.src_col - n_base_cols;
                &mir_cols[(mc * n_stocks)..((mc + 1) * n_stocks)]
            };
            let (d_mkt, rest) = dst3.split_at_mut(n_stocks);
            let (d_ind, d_liq) = rest.split_at_mut(n_stocks);
            zscore_3scales_uninit(src, &ind_of_stock, &liq5_of_stock, d_mkt, d_ind, d_liq);
        });

    let col_buf = unsafe_assume_init_vec(col_uninit);

    // 4. Phase D: 64x64 L1-tiled parallel transpose col-major -> row-major
    let vals_row_major = transpose_col_to_row_tiled(&col_buf, n_stocks, N_TOTAL_COLS);
    drop(col_buf);

    (codes, vals_row_major)
}
