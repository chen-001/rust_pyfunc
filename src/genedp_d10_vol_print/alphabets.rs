//! 第 1 层：多维度单量指纹字母表与多时钟序列编码（20 条独立序列 × 3 个连续竞价时段）。
//! 严格遵守撤单命名与可用性红线：仅依赖撤单（flag==32）的序列名含 `cxl`，其余序列绝不含 `cxl`。

use super::reader::TradeRecord;
use crate::features_core::sort_non_nan_f32;
use std::cell::RefCell;

pub const DAY_START_SEC: i64 = 9 * 3600 + 30 * 60;
pub const DAY_LEN_SEC: i64 = 14_220; // 09:30-11:30 (7200s) + 13:00-14:57 (7020s)
pub const N_WIN: usize = 3;
pub const WINDOWS: [(&str, i64, i64, usize); N_WIN] = [
    ("full", 0, 14_220, 20),
    ("pm", 7_200, 14_220, 14),
    ("tail30", 12_420, 14_220, 10),
];

pub const SH_CXL_START: i64 = 20211105;
pub const SZ_CXL_START: i64 = 20160104;

#[inline]
pub fn cxl_available(code: &str, date: i64) -> bool {
    match code.as_bytes().first() {
        Some(b'6') => date >= SH_CXL_START,
        Some(b'0') | Some(b'3') => date >= SZ_CXL_START,
        _ => false,
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    // Family A: 绝对手数与零股/尾数指纹
    LotRound12,
    LotAgg12,
    LotOddTail10,
    LotSpecial10,
    // Family B: 单笔成交绝对金额档位指纹
    AmtAbs12,
    AmtAgg12,
    AmtFine14,
    AmtRound10,
    // Family C: 个股自身分位数与中位倍数相对单量指纹
    QtlVol12,
    QtlAggAmt12,
    QtlExcessMed12,
    // Family D: 分方向、母单聚合与撤单流
    BuyAmt12,
    SellAmt12,
    SignAmt12,
    ParentAmt12,
    CxlVol12,
    CxlMixDir12,
    // Family E: 15s / 30s / 60s 时间窗单量形态字母
    Bar15AmtShape,
    Bar30SizeFlow,
    Bar60BaskShape,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct StreamSpec {
    pub name: &'static str,
    pub family: &'static str,
    pub kind: StreamKind,
    pub cxl: bool,
    pub ordered_tiers: bool,
    pub is_bar: bool,
    pub bar_sec: u16,
}

pub const N_STREAMS: usize = 20;
pub const CORE_POOL_STREAMS: [usize; 8] = [0, 1, 4, 5, 8, 11, 12, 15];

pub const SPECS: [StreamSpec; N_STREAMS] = [
    StreamSpec { name: "lot_round12",    family: "A_lot",  kind: StreamKind::LotRound12,    cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "lot_agg12",      family: "A_lot",  kind: StreamKind::LotAgg12,      cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "lot_oddtail10",  family: "A_lot",  kind: StreamKind::LotOddTail10,  cxl: false, ordered_tiers: false, is_bar: false, bar_sec: 0 },
    StreamSpec { name: "lot_special10",  family: "A_lot",  kind: StreamKind::LotSpecial10,  cxl: false, ordered_tiers: false, is_bar: false, bar_sec: 0 },
    StreamSpec { name: "amt_abs12",      family: "B_amt",  kind: StreamKind::AmtAbs12,      cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "amt_agg12",      family: "B_amt",  kind: StreamKind::AmtAgg12,      cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "amt_fine14",     family: "B_amt",  kind: StreamKind::AmtFine14,     cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "amt_round10",    family: "B_amt",  kind: StreamKind::AmtRound10,    cxl: false, ordered_tiers: false, is_bar: false, bar_sec: 0 },
    StreamSpec { name: "qtl_vol12",      family: "C_qtl",  kind: StreamKind::QtlVol12,      cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "qtl_agg_amt12",  family: "C_qtl",  kind: StreamKind::QtlAggAmt12,  cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "qtl_exmed12",    family: "C_qtl",  kind: StreamKind::QtlExcessMed12,cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "buy_amt12",      family: "D_dir",  kind: StreamKind::BuyAmt12,      cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "sell_amt12",     family: "D_dir",  kind: StreamKind::SellAmt12,     cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "sign_amt12",     family: "D_dir",  kind: StreamKind::SignAmt12,     cxl: false, ordered_tiers: false, is_bar: false, bar_sec: 0 },
    StreamSpec { name: "parent_amt12",   family: "D_dir",  kind: StreamKind::ParentAmt12,   cxl: false, ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "cxl_vol12",      family: "D_cxl",  kind: StreamKind::CxlVol12,      cxl: true,  ordered_tiers: true,  is_bar: false, bar_sec: 0 },
    StreamSpec { name: "cxl_mix_dir12",  family: "D_cxl",  kind: StreamKind::CxlMixDir12,   cxl: true,  ordered_tiers: false, is_bar: false, bar_sec: 0 },
    StreamSpec { name: "bar15_amtshape", family: "E_bar",  kind: StreamKind::Bar15AmtShape, cxl: false, ordered_tiers: false, is_bar: true,  bar_sec: 15 },
    StreamSpec { name: "bar30_sizeflow", family: "E_bar",  kind: StreamKind::Bar30SizeFlow, cxl: false, ordered_tiers: false, is_bar: true,  bar_sec: 30 },
    StreamSpec { name: "bar60_baskshape",family: "E_bar",  kind: StreamKind::Bar60BaskShape,cxl: false, ordered_tiers: false, is_bar: true,  bar_sec: 60 },
];

pub fn verify_spec_invariants() {
    for sp in &SPECS {
        assert_eq!(
            sp.cxl,
            sp.name.contains("cxl"),
            "撤单命名红线违反: {} (cxl={})",
            sp.name,
            sp.cxl
        );
    }
}

/// 零拷贝紧凑单序列视图：指向 `StockPrepared` 平坦缓冲中的连续切片。
#[derive(Clone, Copy)]
pub struct Seq10<'a> {
    pub letters: &'a [u8],
    pub t_sec: &'a [u16],
    pub amt_k: &'a [f32],
    pub dir: &'a [i8],
    pub total_amt_k: f64,
    pub salient_amt_k: f64,
}

#[derive(Clone, Copy, Default)]
pub struct SeqMeta {
    pub start: u32,
    pub len: u32, // 0 表示 None
    pub total_amt_k: f64,
    pub salient_amt_k: f64,
}

/// 单股单时段的基础行情汇总（严格由窗口内 Level2 算出，零前视）
#[derive(Clone, Copy, Default)]
pub struct WinStat {
    pub n_trade: f32,
    pub win_ret: f32,
    pub win_imb: f32,
}

/// 单股全天 3 时段编码产物（单股仅 4 个平坦 Vec，彻底消除每只股票 240 次小堆分配与释放碎片）
pub struct StockPrepared {
    pub win_stat: [WinStat; N_WIN],
    pub letters: Vec<u8>,
    pub t_sec: Vec<u16>,
    pub amt_k: Vec<f32>,
    pub dir: Vec<i8>,
    pub meta: [[SeqMeta; N_WIN]; N_STREAMS],
}

impl StockPrepared {
    #[inline]
    pub fn seq(&self, s: usize, w: usize) -> Option<Seq10<'_>> {
        let m = self.meta[s][w];
        if m.len == 0 {
            return None;
        }
        let a = m.start as usize;
        let b = a + m.len as usize;
        Some(Seq10 {
            letters: &self.letters[a..b],
            t_sec: &self.t_sec[a..b],
            amt_k: &self.amt_k[a..b],
            dir: &self.dir[a..b],
            total_amt_k: m.total_amt_k,
            salient_amt_k: m.salient_amt_k,
        })
    }
}

#[derive(Clone, Copy)]
struct AggEv {
    t_us: i64,
    t_s: u16,
    vol: f64,
    amt: f64,
    dir: i8, // +1 buy, -1 sell
    oid: i64,
}

const SCRATCH_SHRINK_THRESHOLD: usize = 131_072;
const SCRATCH_RETAIN_CAP: usize = 65_536;

#[inline]
fn shrink_vec_if_huge<T>(v: &mut Vec<T>) {
    v.clear();
    if v.capacity() > SCRATCH_SHRINK_THRESHOLD {
        v.shrink_to(SCRATCH_RETAIN_CAP);
    }
}

#[derive(Default)]
struct PrepScratch {
    trades: Vec<AggEv>,
    cancels: Vec<AggEv>,
    agg_tr: Vec<AggEv>,
    scratch_sorted: Vec<f32>,
    scratch_radix: Vec<f32>,
    tmp_vals: Vec<f32>,
    ord_buf: Vec<(i64, i8, i64, u16, f64)>,
    parents: Vec<(i64, i64, u16, i8, f64)>,
    l0: Vec<u8>,
    l1: Vec<u8>,
    l2: Vec<u8>,
    idx_b: Vec<u32>,
    idx_s: Vec<u32>,
    mix_t: Vec<u16>,
    mix_a: Vec<f32>,
    mix_d: Vec<i8>,
}

impl PrepScratch {
    /// 防止极少数超大活跃股把常驻 worker 线程 TLS 撑大后长期不回落，普通股票零开销。
    #[inline]
    fn shrink_oversized(&mut self) {
        shrink_vec_if_huge(&mut self.trades);
        shrink_vec_if_huge(&mut self.cancels);
        shrink_vec_if_huge(&mut self.agg_tr);
        shrink_vec_if_huge(&mut self.scratch_sorted);
        shrink_vec_if_huge(&mut self.scratch_radix);
        shrink_vec_if_huge(&mut self.tmp_vals);
        shrink_vec_if_huge(&mut self.ord_buf);
        shrink_vec_if_huge(&mut self.parents);
        shrink_vec_if_huge(&mut self.l0);
        shrink_vec_if_huge(&mut self.l1);
        shrink_vec_if_huge(&mut self.l2);
        shrink_vec_if_huge(&mut self.idx_b);
        shrink_vec_if_huge(&mut self.idx_s);
        shrink_vec_if_huge(&mut self.mix_t);
        shrink_vec_if_huge(&mut self.mix_a);
        shrink_vec_if_huge(&mut self.mix_d);
    }
}

thread_local! {
    static PREP_SCRATCH: RefCell<PrepScratch> = RefCell::new(PrepScratch::default());
}

#[inline]
fn encode_lot12(vol: f64) -> u8 {
    let lots_f = vol / 100.0;
    let lots = lots_f.round() as i64;
    let is_odd = (vol - (lots as f64) * 100.0).abs() > 0.5;
    if is_odd {
        if vol < 500.0 { 2 } else { 8 }
    } else if lots <= 1 {
        1
    } else if lots == 2 {
        3
    } else if lots <= 4 {
        4
    } else if lots == 5 {
        5
    } else if lots <= 9 {
        6
    } else if lots == 10 {
        7
    } else if lots <= 19 {
        9
    } else if lots <= 29 {
        10
    } else if lots <= 49 {
        11
    } else {
        12
    }
}

#[inline]
fn encode_lot_oddtail(vol: f64) -> u8 {
    let lots = (vol / 100.0).round() as i64;
    let is_odd = (vol - (lots as f64) * 100.0).abs() > 0.5;
    if is_odd {
        return if vol < 1000.0 { 2 } else { 3 };
    }
    if lots <= 1 {
        1
    } else if lots >= 100 {
        12
    } else if lots <= 4 {
        4
    } else if lots == 5 {
        5
    } else {
        match (lots.rem_euclid(10)) as u8 {
            0 => 6,
            5 => 7,
            1 | 9 => 8,
            2 | 3 => 9,
            6 | 8 => 10,
            _ => 11,
        }
    }
}

#[inline]
fn encode_lot_special(vol: f64) -> u8 {
    let lots = (vol / 100.0).round() as i64;
    match lots {
        0 | 1 => 1,
        2 => 2,
        3 => 3,
        5 => 4,
        8 => 5,
        10 => 6,
        15 => 7,
        20 => 8,
        30 => 9,
        50 => 10,
        x if x < 20 => 11,
        _ => 12,
    }
}

#[inline]
fn encode_amt12(amt: f64) -> u8 {
    if amt < 5_000.0 {
        1
    } else if amt < 10_000.0 {
        2
    } else if amt < 20_000.0 {
        3
    } else if amt < 35_000.0 {
        4
    } else if amt < 55_000.0 {
        5
    } else if amt < 85_000.0 {
        6
    } else if amt < 125_000.0 {
        7
    } else if amt < 175_000.0 {
        8
    } else if amt < 240_000.0 {
        9
    } else if amt < 380_000.0 {
        10
    } else if amt < 650_000.0 {
        11
    } else {
        12
    }
}

#[inline]
fn encode_amt_fine14(amt: f64) -> u8 {
    const CUTS: [f64; 13] = [
        4_000.0, 6_000.0, 9_000.0, 14_000.0, 21_000.0, 32_000.0, 48_000.0,
        72_000.0, 108_000.0, 162_000.0, 243_000.0, 365_000.0, 550_000.0,
    ];
    let mut k = 1u8;
    for c in CUTS {
        if amt >= c {
            k += 1;
        } else {
            break;
        }
    }
    k
}

#[inline]
fn encode_amt_round10(amt: f64) -> u8 {
    const TARGETS: [(f64, f64, u8); 9] = [
        (10_000.0, 0.09, 2),
        (20_000.0, 0.09, 3),
        (30_000.0, 0.09, 4),
        (50_000.0, 0.09, 5),
        (100_000.0, 0.09, 6),
        (150_000.0, 0.09, 7),
        (200_000.0, 0.09, 8),
        (300_000.0, 0.10, 9),
        (500_000.0, 0.10, 10),
    ];
    if amt >= 900_000.0 {
        return 11;
    }
    for (tgt, tol, sym) in TARGETS {
        if (amt - tgt).abs() <= tgt * tol {
            return sym;
        }
    }
    if amt < 20_000.0 { 1 } else { 12 }
}

fn quantile_cuts_11(vals: &[f32], scratch_sorted: &mut Vec<f32>, scratch_radix: &mut Vec<f32>) -> [f32; 11] {
    scratch_sorted.clear();
    scratch_sorted.extend(vals.iter().copied().filter(|v| v.is_finite()));
    sort_non_nan_f32(scratch_sorted, scratch_radix);
    let n = scratch_sorted.len();
    if n == 0 {
        return [0.0; 11];
    }
    const QS: [f32; 11] = [0.25, 0.45, 0.60, 0.70, 0.78, 0.84, 0.89, 0.93, 0.96, 0.98, 0.992];
    let mut cuts = [0.0f32; 11];
    for idx in 0..11 {
        let pos = ((QS[idx] * (n - 1) as f32).round() as usize).min(n - 1);
        cuts[idx] = scratch_sorted[pos];
    }
    cuts
}

#[inline]
fn bucket_by_cuts11(v: f32, cuts: &[f32; 11]) -> u8 {
    let mut b = 1u8;
    for c in cuts {
        if v > *c {
            b += 1;
        } else {
            break;
        }
    }
    b
}

/// 对超高频活跃股，若单窗口事件超过 MAX_EV (4096)，保留全部非平凡机构单（letter >= 2）并按固定步长保留夹杂散户单，
/// 既保证全天上午+下午完整时间覆盖、不丢任何大单骨架，又让散户空位比例真实保留！
const MAX_EV_KEEP: usize = 4_096;

#[inline]
fn emit_downsampled<F>(
    out: &mut StockPrepared,
    s_idx: usize,
    w: usize,
    letters: &[u8],
    min_len: usize,
    total_amt_k: f64,
    salient_amt_k: f64,
    mut get_fields: F,
) where
    F: FnMut(usize) -> (u16, f32, i8),
{
    let n = letters.len();
    if n < min_len {
        return;
    }
    let start = out.letters.len() as u32;
    if n <= MAX_EV_KEEP {
        out.letters.extend_from_slice(letters);
        out.t_sec.reserve(n);
        out.amt_k.reserve(n);
        out.dir.reserve(n);
        for i in 0..n {
            let (ts, ak, dr) = get_fields(i);
            out.t_sec.push(ts);
            out.amt_k.push(ak);
            out.dir.push(dr);
        }
    } else {
        let mut n_salient = 0usize;
        for &l in letters {
            n_salient += (l >= 2) as usize;
        }
        if n_salient <= MAX_EV_KEEP * 3 / 4 {
            let budget_triv = MAX_EV_KEEP.saturating_sub(n_salient).max(1);
            let n_triv = n.saturating_sub(n_salient).max(1);
            let stride = (n_triv + budget_triv - 1) / budget_triv;
            let mut triv_seen = 0usize;
            for i in 0..n {
                let l = letters[i];
                let keep = if l >= 2 {
                    true
                } else {
                    let ok = triv_seen % stride == 0;
                    triv_seen += 1;
                    ok
                };
                if keep {
                    let (ts, ak, dr) = get_fields(i);
                    out.letters.push(l);
                    out.t_sec.push(ts);
                    out.amt_k.push(ak);
                    out.dir.push(dr);
                }
            }
        } else {
            let stride = (n + MAX_EV_KEEP - 1) / MAX_EV_KEEP;
            let mut i = 0usize;
            while i < n {
                let (ts, ak, dr) = get_fields(i);
                out.letters.push(letters[i]);
                out.t_sec.push(ts);
                out.amt_k.push(ak);
                out.dir.push(dr);
                i += stride;
            }
        }
    }
    let len = (out.letters.len() as u32) - start;
    out.meta[s_idx][w] = SeqMeta {
        start,
        len,
        total_amt_k,
        salient_amt_k,
    };
}

pub fn prepare_stock(
    code: &str,
    date: i64,
    mut all_rows: Vec<TradeRecord>,
    reuse: Option<StockPrepared>,
) -> Option<StockPrepared> {
    if all_rows.is_empty() {
        return None;
    }
    if !all_rows.windows(2).all(|w| w[0].time_us <= w[1].time_us) {
        all_rows.sort_by_key(|r| r.time_us);
    }
    let cxl_ok = cxl_available(code, date);
    let t0_open_us = DAY_START_SEC * 1_000_000;

    PREP_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.trades.clear();
        sc.cancels.clear();

        for r in &all_rows {
            if r.volume <= 0.0 {
                continue;
            }
            let rel_us = r.time_us.rem_euclid(86_400_000_000) - t0_open_us;
            if rel_us < 0 || rel_us >= DAY_LEN_SEC * 1_000_000 {
                continue;
            }
            let t_s = (rel_us / 1_000_000) as u16;
            match r.flag {
                66 | 83 => {
                    if r.turnover <= 0.0 {
                        continue;
                    }
                    let (dir, oid) = if r.flag == 66 { (1i8, r.bid_order) } else { (-1i8, r.ask_order) };
                    sc.trades.push(AggEv { t_us: rel_us, t_s, vol: r.volume, amt: r.turnover, dir, oid });
                }
                32 if cxl_ok => {
                    let (dir, oid) = if r.bid_order > 0 { (1i8, r.bid_order) } else { (-1i8, r.ask_order) };
                    if oid > 0 {
                        sc.cancels.push(AggEv { t_us: rel_us, t_s, vol: r.volume, amt: r.volume * 0.001, dir, oid });
                    }
                }
                _ => {}
            }
        }
        // 尽早释放 all_rows，让同一线程后续复用这块堆内存
        drop(all_rows);

        if sc.trades.len() < WINDOWS[0].3 {
            sc.shrink_oversized();
            return None;
        }

        // 优先复用前一日 StockPrepared 的 4 个平坦 Vec，彻底消除次日堆分配与缺页中断
        let est_cap = (sc.trades.len().min(MAX_EV_KEEP) * 28).clamp(4096, 160_000);
        let mut out = if let Some(mut old) = reuse {
            old.win_stat = [WinStat::default(); N_WIN];
            old.letters.clear();
            old.t_sec.clear();
            old.amt_k.clear();
            old.dir.clear();
            old.meta = [[SeqMeta::default(); N_WIN]; N_STREAMS];
            old
        } else {
            StockPrepared {
                win_stat: [WinStat::default(); N_WIN],
                letters: Vec::with_capacity(est_cap),
                t_sec: Vec::with_capacity(est_cap),
                amt_k: Vec::with_capacity(est_cap),
                dir: Vec::with_capacity(est_cap),
                meta: [[SeqMeta::default(); N_WIN]; N_STREAMS],
            }
        };

        {
            let PrepScratch {
                ref trades,
                ref cancels,
                ref mut agg_tr,
                ref mut scratch_sorted,
                ref mut scratch_radix,
                ref mut tmp_vals,
                ref mut ord_buf,
                ref mut parents,
                ref mut l0,
                ref mut l1,
                ref mut l2,
                ref mut idx_b,
                ref mut idx_s,
                ref mut mix_t,
                ref mut mix_a,
                ref mut mix_d,
            } = *sc;

            for w in 0..N_WIN {
                let (_, w_lo_s, w_hi_s, min_ev) = WINDOWS[w];
                let lo_us = w_lo_s * 1_000_000;
                let hi_us = w_hi_s * 1_000_000;

                let ta = trades.partition_point(|e| e.t_us < lo_us);
                let tb = trades.partition_point(|e| e.t_us < hi_us);
                let tr = &trades[ta..tb.max(ta)];

                if tr.is_empty() {
                    out.win_stat[w] = WinStat {
                        n_trade: 0.0,
                        win_ret: f32::NAN,
                        win_imb: f32::NAN,
                    };
                    continue;
                }

                let (mut tot_amt, mut buy_amt, mut sell_amt) = (0.0f64, 0.0f64, 0.0f64);
                for e in tr {
                    tot_amt += e.amt;
                    if e.dir > 0 { buy_amt += e.amt; } else { sell_amt += e.amt; }
                }
                let first_px = tr.first().map(|e| e.amt / e.vol.max(1.0)).unwrap_or(f64::NAN);
                let last_px = tr.last().map(|e| e.amt / e.vol.max(1.0)).unwrap_or(f64::NAN);
                let win_ret = if tr.len() >= 2 && first_px > 0.0 && last_px > 0.0 {
                    ((last_px - first_px) / first_px) as f32
                } else {
                    f32::NAN
                };
                let win_imb = if tot_amt > 0.0 {
                    ((buy_amt - sell_amt) / tot_amt) as f32
                } else {
                    f32::NAN
                };
                out.win_stat[w] = WinStat {
                    n_trade: tr.len() as f32,
                    win_ret,
                    win_imb,
                };

                if tr.len() < min_ev {
                    continue;
                }
                let tot_amt_k = tot_amt * 0.001;

                // 构造主攻单吃单合并序列 agg_tr（连续相同方向与委托单号合并）
                agg_tr.clear();
                for &e in tr {
                    if let Some(last) = agg_tr.last_mut() {
                        if last.dir == e.dir && last.oid > 0 && last.oid == e.oid {
                            last.vol += e.vol;
                            last.amt += e.amt;
                            continue;
                        }
                    }
                    agg_tr.push(e);
                }

                // 0: lot_round12, 3: lot_special10, 4: amt_abs12 (all from raw `tr`, single pass)
                {
                    l0.clear();
                    l1.clear();
                    l2.clear();
                    l0.reserve(tr.len());
                    l1.reserve(tr.len());
                    l2.reserve(tr.len());
                    let (mut sal0, mut sal3, mut sal4) = (0.0f64, 0.0f64, 0.0f64);
                    for e in tr {
                        let ak = (e.amt * 0.001) as f32;
                        let a0 = encode_lot12(e.vol);
                        let a3 = encode_lot_special(e.vol);
                        let a4 = encode_amt12(e.amt);
                        if a0 >= 5 { sal0 += ak as f64; }
                        if a3 >= 4 { sal3 += ak as f64; }
                        if a4 >= 5 { sal4 += ak as f64; }
                        l0.push(a0);
                        l1.push(a3);
                        l2.push(a4);
                    }
                    emit_downsampled(&mut out, 0, w, l0, min_ev, tot_amt_k, sal0, |i| {
                        let e = &tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                    emit_downsampled(&mut out, 3, w, l1, min_ev, tot_amt_k, sal3, |i| {
                        let e = &tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                    emit_downsampled(&mut out, 4, w, l2, min_ev, tot_amt_k, sal4, |i| {
                        let e = &tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                }

                // 1: lot_agg12, 2: lot_oddtail10 (from agg_tr)
                if agg_tr.len() >= min_ev {
                    l0.clear();
                    l1.clear();
                    l0.reserve(agg_tr.len());
                    l1.reserve(agg_tr.len());
                    let (mut sal1, mut sal2) = (0.0f64, 0.0f64);
                    for e in agg_tr.iter() {
                        let ak = (e.amt * 0.001) as f32;
                        let a1 = encode_lot12(e.vol);
                        let a2 = encode_lot_oddtail(e.vol);
                        if a1 >= 5 { sal1 += ak as f64; }
                        if a2 >= 5 { sal2 += ak as f64; }
                        l0.push(a1);
                        l1.push(a2);
                    }
                    emit_downsampled(&mut out, 1, w, l0, min_ev, tot_amt_k, sal1, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                    emit_downsampled(&mut out, 2, w, l1, min_ev, tot_amt_k, sal2, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                }

                // 5: amt_agg12 + 6: amt_fine14 + 7: amt_round10 (from agg_tr)
                if agg_tr.len() >= min_ev {
                    l0.clear();
                    l1.clear();
                    l2.clear();
                    l0.reserve(agg_tr.len());
                    l1.reserve(agg_tr.len());
                    l2.reserve(agg_tr.len());
                    let (mut sal5, mut sal6, mut sal7) = (0.0f64, 0.0f64, 0.0f64);
                    for e in agg_tr.iter() {
                        let ak = (e.amt * 0.001) as f32;
                        let a5 = encode_amt12(e.amt);
                        let a6 = encode_amt_fine14(e.amt);
                        let a7 = encode_amt_round10(e.amt);
                        if a5 >= 5 { sal5 += ak as f64; }
                        if a6 >= 6 { sal6 += ak as f64; }
                        if a7 >= 5 && a7 <= 11 { sal7 += ak as f64; }
                        l0.push(a5);
                        l1.push(a6);
                        l2.push(a7);
                    }
                    emit_downsampled(&mut out, 5, w, l0, min_ev, tot_amt_k, sal5, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                    emit_downsampled(&mut out, 6, w, l1, min_ev, tot_amt_k, sal6, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                    emit_downsampled(&mut out, 7, w, l2, min_ev, tot_amt_k, sal7, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                }

                // 8: qtl_vol12 (raw)
                {
                    tmp_vals.clear();
                    tmp_vals.extend(tr.iter().map(|e| e.vol as f32));
                    let cuts = quantile_cuts_11(tmp_vals, scratch_sorted, scratch_radix);
                    l0.clear();
                    l0.reserve(tr.len());
                    let mut sal8 = 0.0f64;
                    for e in tr {
                        let l = bucket_by_cuts11(e.vol as f32, &cuts);
                        let ak = (e.amt * 0.001) as f32;
                        if l >= 7 { sal8 += ak as f64; }
                        l0.push(l);
                    }
                    emit_downsampled(&mut out, 8, w, l0, min_ev, tot_amt_k, sal8, |i| {
                        let e = &tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                }

                // 9: qtl_agg_amt12 + 10: qtl_exmed12
                if agg_tr.len() >= min_ev {
                    tmp_vals.clear();
                    tmp_vals.extend(agg_tr.iter().map(|e| e.amt as f32));
                    let cuts = quantile_cuts_11(tmp_vals, scratch_sorted, scratch_radix);
                    let med = if scratch_sorted.is_empty() { 10_000.0 } else { scratch_sorted[scratch_sorted.len() / 2].max(100.0) };
                    const MULT_CUTS: [f32; 11] = [0.5, 1.0, 1.5, 2.2, 3.2, 4.8, 7.0, 10.0, 15.0, 25.0, 45.0];
                    l0.clear();
                    l1.clear();
                    l0.reserve(agg_tr.len());
                    l1.reserve(agg_tr.len());
                    let (mut sal9, mut sal10) = (0.0f64, 0.0f64);
                    for e in agg_tr.iter() {
                        let ak = (e.amt * 0.001) as f32;
                        let a9 = bucket_by_cuts11(e.amt as f32, &cuts);
                        let a10 = bucket_by_cuts11((e.amt as f32) / med, &MULT_CUTS);
                        if a9 >= 7 { sal9 += ak as f64; }
                        if a10 >= 6 { sal10 += ak as f64; }
                        l0.push(a9);
                        l1.push(a10);
                    }
                    emit_downsampled(&mut out, 9, w, l0, min_ev, tot_amt_k, sal9, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                    emit_downsampled(&mut out, 10, w, l1, min_ev, tot_amt_k, sal10, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                }

                // 11: buy_amt12 + 12: sell_amt12 + 13: sign_amt12
                {
                    l0.clear();
                    l1.clear();
                    l2.clear();
                    idx_b.clear();
                    idx_s.clear();
                    l2.reserve(agg_tr.len());
                    let (mut sal_b, mut sal_s, mut sal_sgn) = (0.0f64, 0.0f64, 0.0f64);
                    for (pos, e) in agg_tr.iter().enumerate() {
                        let ak = (e.amt * 0.001) as f32;
                        let la = encode_amt12(e.amt);
                        if e.dir > 0 {
                            if la >= 5 { sal_b += ak as f64; }
                            l0.push(la);
                            idx_b.push(pos as u32);
                        } else {
                            if la >= 5 { sal_s += ak as f64; }
                            l1.push(la);
                            idx_s.push(pos as u32);
                        }
                        let ls = if e.amt < 15_000.0 {
                            if e.dir > 0 { 1 } else { 2 }
                        } else {
                            let tier = if e.amt < 40_000.0 { 0 } else if e.amt < 90_000.0 { 1 } else if e.amt < 180_000.0 { 2 } else if e.amt < 400_000.0 { 3 } else { 4 };
                            if e.dir > 0 { 3 + tier } else { 8 + tier }
                        };
                        if ls >= 5 && ls != 8 && ls != 9 { sal_sgn += ak as f64; }
                        l2.push(ls);
                    }
                    let min_half = (min_ev / 2).max(8);
                    emit_downsampled(&mut out, 11, w, l0, min_half, buy_amt * 0.001, sal_b, |i| {
                        let e = &agg_tr[idx_b[i] as usize]; (e.t_s, (e.amt * 0.001) as f32, 1i8)
                    });
                    emit_downsampled(&mut out, 12, w, l1, min_half, sell_amt * 0.001, sal_s, |i| {
                        let e = &agg_tr[idx_s[i] as usize]; (e.t_s, (e.amt * 0.001) as f32, -1i8)
                    });
                    emit_downsampled(&mut out, 13, w, l2, min_ev, tot_amt_k, sal_sgn, |i| {
                        let e = &agg_tr[i]; (e.t_s, (e.amt * 0.001) as f32, e.dir)
                    });
                }

                // 14: parent_amt12 (确定性按委托单号聚合母单，不走 HashMap)
                {
                    ord_buf.clear();
                    for e in tr {
                        if e.oid > 0 {
                            ord_buf.push((e.oid, e.dir, e.t_us, e.t_s, e.amt));
                        }
                    }
                    ord_buf.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                    parents.clear();
                    let mut i = 0;
                    while i < ord_buf.len() {
                        let (oid, dir, first_us, first_s, mut sum_amt) = ord_buf[i];
                        let mut j = i + 1;
                        while j < ord_buf.len() && ord_buf[j].0 == oid && ord_buf[j].1 == dir {
                            sum_amt += ord_buf[j].4;
                            j += 1;
                        }
                        parents.push((first_us, oid, first_s, dir, sum_amt));
                        i = j;
                    }
                    parents.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    let min_half = (min_ev / 2).max(8);
                    if parents.len() >= min_half {
                        l0.clear();
                        l0.reserve(parents.len());
                        let mut sal14 = 0.0f64;
                        for &(_, _, _, _, pamt) in parents.iter() {
                            let l = if pamt < 10_000.0 { 1 }
                                else if pamt < 20_000.0 { 2 }
                                else if pamt < 40_000.0 { 3 }
                                else if pamt < 70_000.0 { 4 }
                                else if pamt < 110_000.0 { 5 }
                                else if pamt < 170_000.0 { 6 }
                                else if pamt < 260_000.0 { 7 }
                                else if pamt < 400_000.0 { 8 }
                                else if pamt < 650_000.0 { 9 }
                                else if pamt < 1_000_000.0 { 10 }
                                else if pamt < 1_800_000.0 { 11 }
                                else { 12 };
                            let ak = (pamt * 0.001) as f32;
                            if l >= 5 { sal14 += ak as f64; }
                            l0.push(l);
                        }
                        emit_downsampled(&mut out, 14, w, l0, min_half, tot_amt_k, sal14, |idx| {
                            let (_, _, ts, dir, pamt) = parents[idx];
                            (ts, (pamt * 0.001) as f32, dir)
                        });
                    }
                }

                // 15: cxl_vol12 + 16: cxl_mix_dir12 (仅当 cxl_ok 为真时构造)
                if cxl_ok {
                    let ca = cancels.partition_point(|e| e.t_us < lo_us);
                    let cb = cancels.partition_point(|e| e.t_us < hi_us);
                    let cx = &cancels[ca..cb.max(ca)];
                    let min_half = (min_ev / 2).max(8);
                    if cx.len() >= min_half {
                        let mut cxl_tot = 0.0f64;
                        let mut sal15 = 0.0f64;
                        l0.clear();
                        l0.reserve(cx.len());
                        for e in cx {
                            cxl_tot += e.amt;
                            let l = encode_lot12(e.vol);
                            let ak = e.amt as f32;
                            if l >= 5 { sal15 += ak as f64; }
                            l0.push(l);
                        }
                        emit_downsampled(&mut out, 15, w, l0, min_half, cxl_tot, sal15, |i| {
                            let e = &cx[i]; (e.t_s, e.amt as f32, e.dir)
                        });
                    }
                    if agg_tr.len() + cx.len() >= min_ev {
                        let mix_len = agg_tr.len() + cx.len();
                        l0.clear(); mix_t.clear(); mix_a.clear(); mix_d.clear();
                        l0.reserve(mix_len); mix_t.reserve(mix_len); mix_a.reserve(mix_len); mix_d.reserve(mix_len);
                        let mut sal16 = 0.0f64;
                        let (mut it, mut ic) = (0usize, 0usize);
                        while it < agg_tr.len() || ic < cx.len() {
                            let take_tr = if ic >= cx.len() {
                                true
                            } else if it >= agg_tr.len() {
                                false
                            } else {
                                agg_tr[it].t_us <= cx[ic].t_us
                            };
                            if take_tr {
                                let e = agg_tr[it];
                                it += 1;
                                let l = if e.amt < 15_000.0 {
                                    1
                                } else {
                                    let tier = if e.amt < 60_000.0 { 0 } else if e.amt < 200_000.0 { 1 } else { 2 };
                                    if e.dir > 0 { 3 + tier } else { 6 + tier }
                                };
                                let ak = (e.amt * 0.001) as f32;
                                if l >= 4 && l != 6 { sal16 += ak as f64; }
                                l0.push(l); mix_t.push(e.t_s); mix_a.push(ak); mix_d.push(e.dir);
                            } else {
                                let e = cx[ic];
                                ic += 1;
                                let lots = (e.vol / 100.0).round() as i64;
                                let l = if lots <= 1 {
                                    2
                                } else if e.dir > 0 {
                                    if lots < 10 { 9 } else { 10 }
                                } else if lots < 10 {
                                    11
                                } else {
                                    12
                                };
                                l0.push(l); mix_t.push(e.t_s); mix_a.push(0.0); mix_d.push(e.dir);
                            }
                        }
                        emit_downsampled(&mut out, 16, w, l0, min_ev, tot_amt_k, sal16, |i| {
                            (mix_t[i], mix_a[i], mix_d[i])
                        });
                    }
                }

                // 17..20: 时间格单量形态序列 (15s / 30s / 60s)，单遍扫描 + 栈数组零堆分配
                {
                    const MAX_B15: usize = (DAY_LEN_SEC / 15) as usize; // 948
                    const MAX_B30: usize = (DAY_LEN_SEC / 30) as usize; // 474
                    const MAX_B60: usize = (DAY_LEN_SEC / 60) as usize; // 237

                    let n15 = ((w_hi_s - w_lo_s) / 15) as usize;
                    let n30 = ((w_hi_s - w_lo_s) / 30) as usize;
                    let n60 = ((w_hi_s - w_lo_s) / 60) as usize;

                    let mut amt15 = [0.0f64; MAX_B15];
                    let mut buy15 = [0.0f64; MAX_B15];
                    let mut cnt15 = [0u32; MAX_B15];

                    let mut amt30 = [0.0f64; MAX_B30];
                    let mut buy30 = [0.0f64; MAX_B30];
                    let mut cnt30 = [0u32; MAX_B30];
                    let mut max30 = [0.0f64; MAX_B30];

                    let mut amt60 = [0.0f64; MAX_B60];
                    let mut buy60 = [0.0f64; MAX_B60];
                    let mut cnt60 = [0u32; MAX_B60];
                    let mut pkg60 = [0u32; MAX_B60];

                    for e in agg_tr.iter() {
                        let bi15 = (((e.t_s as i64 - w_lo_s) / 15) as usize).min(n15 - 1);
                        let bi30 = bi15 >> 1;
                        let bi60 = bi15 >> 2;
                        let a = e.amt;
                        let is_buy = e.dir > 0;
                        amt15[bi15] += a;
                        cnt15[bi15] += 1;
                        amt30[bi30] += a;
                        cnt30[bi30] += 1;
                        if a > max30[bi30] { max30[bi30] = a; }
                        amt60[bi60] += a;
                        cnt60[bi60] += 1;
                        if a >= 50_000.0 { pkg60[bi60] += 1; }
                        if is_buy {
                            buy15[bi15] += a;
                            buy30[bi30] += a;
                            buy60[bi60] += a;
                        }
                    }

                    // 17: bar15_amtshape
                    {
                        scratch_sorted.clear();
                        for bi in 0..n15 {
                            if amt15[bi] > 0.0 {
                                scratch_sorted.push(amt15[bi] as f32);
                            }
                        }
                        if scratch_sorted.len() >= 8 {
                            sort_non_nan_f32(scratch_sorted, scratch_radix);
                            let med_bar = (scratch_sorted[scratch_sorted.len() / 2] as f64).max(1_000.0);
                            let start = out.letters.len() as u32;
                            let mut sal = 0.0f64;
                            for bi in 0..n15 {
                                let ts = (w_lo_s + (bi as i64) * 15) as u16;
                                if cnt15[bi] == 0 {
                                    out.letters.push(0); out.t_sec.push(ts); out.amt_k.push(0.0); out.dir.push(0);
                                    continue;
                                }
                                let tot = amt15[bi];
                                let imb = (2.0 * buy15[bi] - tot) / tot;
                                let d_state: u8 = if imb < -0.20 { 0 } else if imb > 0.20 { 2 } else { 1 };
                                let d_sign: i8 = if imb > 0.05 { 1 } else if imb < -0.05 { -1 } else { 0 };
                                let r = tot / med_bar;
                                let st: u8 = if r < 0.8 { 0 } else if r < 1.8 { 1 } else if r < 3.5 { 2 } else { 3 };
                                let l = 1 + st * 3 + d_state;
                                let ak = (tot * 0.001) as f32;
                                if l >= 7 { sal += ak as f64; }
                                out.letters.push(l); out.t_sec.push(ts); out.amt_k.push(ak); out.dir.push(d_sign);
                            }
                            out.meta[17][w] = SeqMeta { start, len: n15 as u32, total_amt_k: tot_amt_k, salient_amt_k: sal };
                        }
                    }

                    // 18: bar30_sizeflow
                    {
                        let mut ne = 0usize;
                        for bi in 0..n30 {
                            if amt30[bi] > 0.0 { ne += 1; }
                        }
                        if ne >= 8 {
                            let start = out.letters.len() as u32;
                            let mut sal = 0.0f64;
                            for bi in 0..n30 {
                                let ts = (w_lo_s + (bi as i64) * 30) as u16;
                                if cnt30[bi] == 0 {
                                    out.letters.push(0); out.t_sec.push(ts); out.amt_k.push(0.0); out.dir.push(0);
                                    continue;
                                }
                                let tot = amt30[bi];
                                let imb = (2.0 * buy30[bi] - tot) / tot;
                                let d_sign: i8 = if imb > 0.05 { 1 } else if imb < -0.05 { -1 } else { 0 };
                                let mn = tot / (cnt30[bi] as f64);
                                let mt: u8 = if mn < 15_000.0 { 0 } else if mn < 40_000.0 { 1 } else if mn < 100_000.0 { 2 } else { 3 };
                                let conc = max30[bi] / tot;
                                let ct: u8 = if conc < 0.28 { 0 } else if conc < 0.58 { 1 } else { 2 };
                                let l = 1 + mt * 3 + ct;
                                let ak = (tot * 0.001) as f32;
                                if l >= 7 { sal += ak as f64; }
                                out.letters.push(l); out.t_sec.push(ts); out.amt_k.push(ak); out.dir.push(d_sign);
                            }
                            out.meta[18][w] = SeqMeta { start, len: n30 as u32, total_amt_k: tot_amt_k, salient_amt_k: sal };
                        }
                    }

                    // 19: bar60_baskshape
                    {
                        let mut ne = 0usize;
                        for bi in 0..n60 {
                            if amt60[bi] > 0.0 { ne += 1; }
                        }
                        if ne >= 8 {
                            let start = out.letters.len() as u32;
                            let mut sal = 0.0f64;
                            for bi in 0..n60 {
                                let ts = (w_lo_s + (bi as i64) * 60) as u16;
                                if cnt60[bi] == 0 {
                                    out.letters.push(0); out.t_sec.push(ts); out.amt_k.push(0.0); out.dir.push(0);
                                    continue;
                                }
                                let tot = amt60[bi];
                                let imb = (2.0 * buy60[bi] - tot) / tot;
                                let d_state: u8 = if imb < -0.20 { 0 } else if imb > 0.20 { 2 } else { 1 };
                                let d_sign: i8 = if imb > 0.05 { 1 } else if imb < -0.05 { -1 } else { 0 };
                                let pk = pkg60[bi];
                                let pt: u8 = if pk == 0 { 0 } else if pk <= 2 { 1 } else if pk <= 5 { 2 } else { 3 };
                                let l = 1 + pt * 3 + d_state;
                                let ak = (tot * 0.001) as f32;
                                if l >= 7 { sal += ak as f64; }
                                out.letters.push(l); out.t_sec.push(ts); out.amt_k.push(ak); out.dir.push(d_sign);
                            }
                            out.meta[19][w] = SeqMeta { start, len: n60 as u32, total_amt_k: tot_amt_k, salient_amt_k: sal };
                        }
                    }
                }
            }
        }

        sc.shrink_oversized();
        Some(out)
    })
}
