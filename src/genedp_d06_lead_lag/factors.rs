//! 方向 6「领先滞后（跨股票局部动态规划对齐）」全量因子计算与合成核心（全部在 Rust 内压成每股一个值）。
//!
//! 因子体系精确分解（合计 36,984 列）：
//! - 基础时段（3 个：all 全天 / pm 下午 / tail 尾盘半小时），每时段 4,680 列：
//!   1) 支柱 A1（个股 vs 5 大参照锚点 mkt/ind/ldr/cap/trn）：42 条行为序列流 × 5 锚点 × 20 指标 = 4,200 列
//!   2) 支柱 A2（个股 vs 全市场 Top-12 高活跃领航股）：24 条时间钟序列流（15s/30s/60s × 8 字母表）× 8 指标 = 192 列
//!   3) 支柱 B（同行业全量两两带状 DP 比对网络）：16 条时间钟序列流（30s/60s × 8 字母表）× 18 指标 = 288 列
//!   → 3 个基础时段合计 N_RAW = 3 × 4,680 = 14,040 列
//! - 时段差层（3 种：pm_minus_all / tail_minus_all / tail_minus_pm）：3 × 4,680 = 14,040 列
//! - 横截面组内排名/超额与跨日差层：
//!   每时段精选 742 个核心领先滞后特征（支柱 A1 210×3=630 + 支柱 A2 24×2=48 + 支柱 B 16×4=64），3 时段共 2,226 列；
//!   分别做 4 种变换：申万行业内百分位排名 `ind_rank`、同流通市值档超额 `cap_ex`、同换手率档超额 `turn_ex`、较前一日跨日差 `chg1d`
//!   → 4 × 2,226 = 8,904 列
//! - 总计 N_FACTORS = 14,040 + 14,040 + 8,904 = 36,984 列。

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
use super::align::{
    align_batch32_same_a_local_packed, align_batch32_same_a_semi_packed, align_batch32_var_a_local,
    align_batch32_var_a_semi, align_batch32_var_a_semi_ops, has_avx512, pack_seqs32,
    rigid_shift_batch32_same_a_packed_b8, rigid_shift_batch32_var_a_packed_b8, FastWork32,
};
use super::align::{
    align_scalar, align_scalar_semi_stats, build_score_table_3x3, score_overlap_fast, Aln,
    LocalOrigin, Mode, RigidRes, SemiStats, Work, OP_D, OP_X, OP_Y, SIZE,
};
use super::letters::{
    aggregate_time_bars, build_base5s, build_event_clock_bars, cxl_ok_single, encode_stream_ex,
    mark_big_orders, precompute_log_ages, stream_specs_for_win, BarNorms, Bars, GroupAccum,
    StreamSpec, N_BASE5, N_STREAMS, OPEN_US, SEC_US, TIME_GRAINS, WINDOWS,
};
use super::reader::{read_market_fast, read_trade_fast_inner, TradeRecord};
use rayon::prelude::*;
use std::cell::RefCell;

pub const N_ANCHORS: usize = 5;
pub const ANCHOR_NAMES: [&str; N_ANCHORS] = ["mkt", "ind", "ldr", "cap", "trn"];

pub const N_ANC_METRICS: usize = 20;
pub const ANC_METRIC_NAMES: [&str; N_ANC_METRICS] = [
    "sg_b8_score",
    "sg_b8_lead_mean",
    "sg_b8_lead_abs",
    "sg_b8_lead_pos_ratio",
    "sg_b8_lead_slope",
    "sg_b8_gap_asym",
    "sg_b8_lead_vw",
    "sg_b8_lead_hivol",
    "sg_b8_dp_gain_zero",
    "sg_b8_dp_gain_rigid",
    "sg_t8_score",
    "sg_t8_lead_mean",
    "sg_b3_score",
    "sg_b3_lead_mean",
    "sg_b16_score",
    "sg_b16_lead_mean",
    "sw_b8_score",
    "sw_b8_lead_offset",
    "rigid_best_lag",
    "xcorr_asym",
];

pub const TOP_K: usize = 12;
pub const TOPK_STREAM_START: usize = 8; // t2, t3, t4 共 24 条时间钟序列 (8..32)
pub const N_TOPK_STREAMS: usize = 24;
pub const N_TOPK_METRICS: usize = 8;
pub const TOPK_METRIC_NAMES: [&str; N_TOPK_METRICS] = [
    "topk_lead_mean",
    "topk_lead_max",
    "topk_win_rate",
    "topk_follow_strength",
    "topk_score_mean",
    "topk_score_max",
    "topk_gap_asym_mean",
    "topk_sw_lead_mean",
];

pub const PAIR_STREAM_START: usize = 16; // t3(30s), t4(60s) 共 16 条时间钟序列 (16..32)
pub const N_PAIR_STREAMS: usize = 16;
pub const N_PAIR_METRICS: usize = 18;
pub const PAIR_METRIC_NAMES: [&str; N_PAIR_METRICS] = [
    "ind_pair_lead_mean",
    "ind_pair_lead_top_mean",
    "ind_pair_lead_wscore",
    "ind_pair_lead_wcap",
    "ind_pair_win_ratio",
    "ind_pair_strong_lead_ratio",
    "ind_pair_out_strength",
    "ind_pair_in_strength",
    "ind_pair_out_in_asym",
    "ind_pair_max_lead_score",
    "ind_pair_max_follow_score",
    "ind_pair_gap_asym_mean",
    "ind_pair_slope_mean",
    "ind_pair_sw_lead_mean",
    "ind_pair_dp_gain_mean",
    "ind_pair_rigid_lead_mean",
    "ind_pair_rigid_lead_top_mean",
    "ind_pair_rigid_max_lead_score",
];

pub const OFF_A1: usize = 0;
pub const LEN_A1: usize = N_STREAMS * N_ANCHORS * N_ANC_METRICS; // 4200
pub const OFF_A2: usize = OFF_A1 + LEN_A1;
pub const LEN_A2: usize = N_TOPK_STREAMS * N_TOPK_METRICS; // 192
pub const OFF_B: usize = OFF_A2 + LEN_A2;
pub const LEN_B: usize = N_PAIR_STREAMS * N_PAIR_METRICS; // 288
pub const PER_WIN: usize = LEN_A1 + LEN_A2 + LEN_B; // 4680
pub const N_RAW: usize = 3 * PER_WIN; // 14040
pub const N_DIFF: usize = 3 * PER_WIN; // 14040

pub const KEY_A1_SUB: [usize; 3] = [1, 5, 9]; // sg_b8_lead_mean, sg_b8_gap_asym, sg_b8_dp_gain_rigid
pub const KEY_A2_SUB: [usize; 2] = [0, 3]; // topk_lead_mean, topk_follow_strength
pub const KEY_B_SUB: [usize; 4] = [0, 4, 8, 14]; // ind_pair_lead_mean, win_ratio, out_in_asym, dp_gain_mean
pub const KEY_PER_WIN: usize = N_STREAMS * N_ANCHORS * KEY_A1_SUB.len()
    + N_TOPK_STREAMS * KEY_A2_SUB.len()
    + N_PAIR_STREAMS * KEY_B_SUB.len(); // 742
pub const N_KEYS: usize = 3 * KEY_PER_WIN; // 2226
pub const N_TRANSFORMS: usize = 4; // ind_rank, cap_ex, turn_ex, chg1d
pub const N_FACTORS: usize = N_RAW + N_DIFF + N_TRANSFORMS * N_KEYS; // 36,984

const MAX_SCORE_PER_CELL: f64 = 4.0;
const OPEN_LOOSE: i32 = 3;
const EXT_LOOSE: i32 = 1;
const OPEN_TIGHT: i32 = 8;
const EXT_TIGHT: i32 = 2;

/// 生成单时段内 742 个关键特征的局部偏移号
pub fn key_offsets_in_win() -> Vec<usize> {
    let mut v = Vec::with_capacity(KEY_PER_WIN);
    for s in 0..N_STREAMS {
        for a in 0..N_ANCHORS {
            let base = OFF_A1 + (s * N_ANCHORS + a) * N_ANC_METRICS;
            for &k in &KEY_A1_SUB {
                v.push(base + k);
            }
        }
    }
    for ts in 0..N_TOPK_STREAMS {
        let base = OFF_A2 + ts * N_TOPK_METRICS;
        for &k in &KEY_A2_SUB {
            v.push(base + k);
        }
    }
    for ps in 0..N_PAIR_STREAMS {
        let base = OFF_B + ps * N_PAIR_METRICS;
        for &k in &KEY_B_SUB {
            v.push(base + k);
        }
    }
    debug_assert_eq!(v.len(), KEY_PER_WIN);
    v
}

/// 生成全部 36,984 个因子的确定性名称列表（与沙箱顺序 100% 一致）
pub fn factor_names() -> Vec<String> {
    let specs0 = stream_specs_for_win(0);
    let mut names = Vec::with_capacity(N_FACTORS);

    for &(wname, _, _) in &WINDOWS {
        for s in 0..N_STREAMS {
            let stag = specs0[s].tag;
            for aname in ANCHOR_NAMES {
                for mname in ANC_METRIC_NAMES {
                    names.push(format!("d06_{wname}_{stag}_{aname}_{mname}"));
                }
            }
        }
        for ts in 0..N_TOPK_STREAMS {
            let stag = specs0[TOPK_STREAM_START + ts].tag;
            for mname in TOPK_METRIC_NAMES {
                names.push(format!("d06_{wname}_{stag}_{mname}"));
            }
        }
        for ps in 0..N_PAIR_STREAMS {
            let stag = specs0[PAIR_STREAM_START + ps].tag;
            for mname in PAIR_METRIC_NAMES {
                names.push(format!("d06_{wname}_{stag}_{mname}"));
            }
        }
    }
    assert_eq!(names.len(), N_RAW);

    for dtag in ["pm_minus_all", "tail_minus_all", "tail_minus_pm"] {
        for c in 0..PER_WIN {
            // names[c] starts with "d06_all_"
            let suffix = &names[c]["d06_all_".len()..];
            names.push(format!("d06_{dtag}_{suffix}"));
        }
    }
    assert_eq!(names.len(), N_RAW + N_DIFF);

    let koffs = key_offsets_in_win();
    for ttag in ["ind_rank", "cap_ex", "turn_ex", "chg1d"] {
        for wi in 0..3 {
            for &ko in &koffs {
                let raw_nm = &names[wi * PER_WIN + ko];
                names.push(format!("{raw_nm}_{ttag}"));
            }
        }
    }
    assert_eq!(names.len(), N_FACTORS);
    names
}

/// 标记每一列是否为依赖撤单的 cxl 列（名称含 "cxl"）
pub fn is_cxl_column_mask(names: &[String]) -> Vec<bool> {
    names.iter().map(|s| s.contains("cxl")).collect()
}

/// 单只股票在一个时段内的预编码数据
#[derive(Clone)]
pub struct StockWinPrep {
    pub valid: bool,
    pub turnover_win: f64,
    pub bars: [Bars; 6],          // t1, t2, t3, t4, v1, e1
    pub bar_norms: [BarNorms; 6], // 每个时钟的归一化分母标量（只算一次，供全部群体累加与 LOO 复用）
    pub seqs: Vec<Vec<u8>>,       // 42 条字母序列
    pub sigs: Vec<Vec<f32>>,      // 42 条连续信号序列
    pub stream_ok: [bool; N_STREAMS],
}

impl Default for StockWinPrep {
    fn default() -> Self {
        Self {
            valid: false,
            turnover_win: 0.0,
            bars: Default::default(),
            bar_norms: [BarNorms::default(); 6],
            seqs: Vec::new(),
            sigs: Vec::new(),
            stream_ok: [false; N_STREAMS],
        }
    }
}

/// 单只股票全天准备结果
#[derive(Clone, Default)]
pub struct StockDayPrep {
    pub has_trades: bool,
    pub cxl_ok: bool,
    pub wins: [StockWinPrep; 3],
}

fn split_trades_cancels(mut raw: Vec<TradeRecord>) -> (Vec<TradeRecord>, Vec<TradeRecord>) {
    if !raw.windows(2).all(|w| w[0].time_us <= w[1].time_us) {
        raw.sort_by_key(|t| t.time_us);
    }
    let mut ca = Vec::new();
    let mut w = 0usize;
    for r in 0..raw.len() {
        let rec = raw[r];
        if rec.flag == 32 {
            ca.push(rec);
        } else if rec.turnover > 0.0 && (rec.flag == 66 || rec.flag == 83) {
            raw[w] = rec;
            w += 1;
        }
    }
    raw.truncate(w);
    (raw, ca)
}

fn slice_time_range<T>(v: &[T], lo: i64, hi: i64, tm: impl Fn(&T) -> i64) -> (usize, usize) {
    let a = v.partition_point(|x| tm(x) < lo);
    let b = v.partition_point(|x| tm(x) <= hi);
    (a, b.max(a))
}

fn prepare_stock_day(code: &str, date: i64, need_sig: bool) -> StockDayPrep {
    let cxl_ok = cxl_ok_single(code, date);
    let mut out = StockDayPrep {
        cxl_ok,
        ..StockDayPrep::default()
    };
    // 非 cxl_ok 股票（如北交所或撤单起始日前的沪市）不解析撤单行，完全不影响任何输出列
    let Ok(raw_td) = read_trade_fast_inner(code, date, cxl_ok, true) else {
        return out;
    };
    let mkt = read_market_fast(code, date).unwrap_or_default();
    let (trades, cancels) = split_trades_cancels(raw_td);
    if trades.len() < 20 {
        return out;
    }
    out.has_trades = true;

    let t0_us = trades[0].time_us;
    let day_us = t0_us - t0_us.rem_euclid(86_400 * SEC_US);
    let mut big_flags = Vec::new();
    let mut scratch = Vec::new();
    let mut qbuf = Vec::new();
    let mut tmp = Vec::new();

    mark_big_orders(&trades, &mut big_flags, &mut scratch, &mut qbuf);
    let log_ages = precompute_log_ages(&trades);
    let cells5 = build_base5s(&trades, &big_flags, &log_ages, &cancels, &mkt, day_us);

    let mut win_big = Vec::new();
    let mut dummy_sig = Vec::new();
    for wi in 0..3 {
        let (_, start5, start_sec) = WINDOWS[wi];
        let specs = stream_specs_for_win(wi);
        let lo_us = day_us + OPEN_US + start_sec * SEC_US;
        let hi_us = day_us + OPEN_US + (N_BASE5 as i64) * 5 * SEC_US;
        let (ra, rb) = slice_time_range(&trades, lo_us, hi_us, |t| t.time_us);
        let tr_win = &trades[ra..rb];
        if tr_win.len() < 10 {
            continue;
        }
        let la_win = &log_ages[ra..rb];
        let wp = &mut out.wins[wi];
        wp.valid = true;
        wp.turnover_win = tr_win.iter().map(|t| t.turnover).sum();
        wp.seqs = vec![Vec::new(); N_STREAMS];
        wp.sigs = if need_sig {
            vec![Vec::new(); N_STREAMS]
        } else {
            Vec::new()
        };
        for gi in 0..4 {
            wp.bars[gi] = aggregate_time_bars(&cells5, start5, TIME_GRAINS[gi].2);
        }
        let l_ev = wp.bars[2].len; // 与 t3 格数对齐
        let win_big_slice: &[bool] = if ra == 0 && rb == trades.len() {
            &big_flags
        } else {
            mark_big_orders(tr_win, &mut win_big, &mut scratch, &mut qbuf);
            &win_big
        };
        wp.bars[4] = build_event_clock_bars(tr_win, win_big_slice, la_win, l_ev, true);
        wp.bars[5] = build_event_clock_bars(tr_win, win_big_slice, la_win, l_ev, false);
        for ci in 0..6 {
            wp.bar_norms[ci] = BarNorms::from_bars(&wp.bars[ci]);
        }

        for (si, sp) in specs.iter().enumerate() {
            let b = &wp.bars[sp.clock_idx];
            let min_act = (b.len / 20).max(6);
            let sig_dst = if need_sig {
                &mut wp.sigs[si]
            } else {
                &mut dummy_sig
            };
            let nz = encode_stream_ex(
                b,
                sp.alpha,
                &mut wp.seqs[si],
                sig_dst,
                &mut qbuf,
                &mut tmp,
                need_sig,
            );
            wp.stream_ok[si] = nz >= min_act && (!sp.is_cxl || out.cxl_ok);
        }
    }
    out
}

/// 固定平移对照计算：返回 (零错位得分 ug_score, [-band..=band] 最大刚性平移得分 rigid_best_score, 最优刚性平移格数 best_k)
#[inline]
pub fn rigid_shift_stats(a: &[u8], b: &[u8], tbl: &[i32; SIZE * SIZE], band: usize) -> (f64, f64, f64) {
    let n = a.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let ug = score_overlap_fast(a, b, tbl);
    let mut best_sc = ug;
    let mut best_k = 0i32;
    let bmax = band.min(n.saturating_sub(1)) as i32;
    // 先检查对称偏移 +d 与 -d（k > 0 表示 A[i] 对齐 B[i+k]，即 A 领先 B k 格，与 DP 正号一致）
    for d in 1..(bmax + 1) {
        let du = d as usize;
        let len = n - du;
        let sc_pos = score_overlap_fast(&a[..len], &b[du..], tbl);
        let sc_neg = score_overlap_fast(&a[du..], &b[..len], tbl);
        // 半全局免首尾空位罚分口径下，刚性平移直接在重叠段计分
        if sc_pos > best_sc && sc_pos >= sc_neg {
            best_sc = sc_pos;
            best_k = d;
        } else if sc_neg > best_sc {
            best_sc = sc_neg;
            best_k = -d;
        }
    }
    (ug as f64, best_sc as f64, best_k as f64)
}

/// 连续信号滞后互相关不对称度：mean_{k=1..5} corr(a[t], b[t+k]) - mean_{k=1..5} corr(a[t+k], b[t])
#[inline]
pub fn lag_xcorr_asym(sa: &[f32], sb: &[f32]) -> f32 {
    let n = sa.len();
    if n < 12 {
        return f32::NAN;
    }
    let kmax = 5usize.min(n / 4).max(1);
    let corr_slice = |x: &[f32], y: &[f32]| -> Option<f64> {
        let m = x.len() as f64;
        let (mut sx, mut sy) = (0.0f64, 0.0f64);
        for i in 0..x.len() {
            sx += x[i] as f64;
            sy += y[i] as f64;
        }
        let mx = sx / m;
        let my = sy / m;
        let (mut cov, mut vx, mut vy) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..x.len() {
            let dx = (x[i] as f64) - mx;
            let dy = (y[i] as f64) - my;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        if vx > 1e-12 && vy > 1e-12 {
            Some(cov / (vx * vy).sqrt())
        } else {
            None
        }
    };
    let (mut pos_s, mut pos_n, mut neg_s, mut neg_n) = (0.0, 0.0, 0.0, 0.0);
    for k in 1..(kmax + 1) {
        if let Some(c) = corr_slice(&sa[..(n - k)], &sb[k..]) {
            pos_s += c;
            pos_n += 1.0;
        }
        if let Some(c) = corr_slice(&sa[k..], &sb[..(n - k)]) {
            neg_s += c;
            neg_n += 1.0;
        }
    }
    if pos_n > 0.0 && neg_n > 0.0 {
        ((pos_s / pos_n) - (neg_s / neg_n)) as f32
    } else {
        f32::NAN
    }
}

/// 从半全局比对路径提取完整特征（写入 out10：score, lead_mean, lead_abs, lead_pos_ratio, lead_slope, gap_asym, lead_vw, lead_hivol, dp_gain_zero, dp_gain_rigid）
#[allow(clippy::too_many_arguments)]
fn extract_semi_full(
    a: &[u8],
    b: &[u8],
    vol_a: &[f64],
    hivol_thr: f64,
    ops: &[u8],
    aln: &Aln,
    unit_scale: f64,
    ug_score: f64,
    rigid_best_score: f64,
    out10: &mut [f32],
) {
    let nf = a.len() as f64;
    let denom = MAX_SCORE_PER_CELL * nf;
    let sc = aln.score as f64;
    out10[0] = (sc / denom) as f32;
    out10[8] = ((sc - ug_score) / denom) as f32;
    out10[9] = ((sc - rigid_best_score) / denom) as f32;

    let (mut i, mut j) = (aln.i0, aln.j0);
    let (mut lead_s, mut lead_abs_s, mut lead_pos_n, mut pair_n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut sx, mut sxx, mut sxy, mut syy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut vw_s, mut vw_w) = (0.0f64, 0.0f64);
    let (mut hv_s, mut hv_n) = (0.0f64, 0.0f64);
    let (mut nx, mut ny) = (0.0f64, 0.0f64);

    for &op in ops {
        match op {
            OP_D => {
                if a[i] != 0 && b[j] != 0 {
                    let dl = (j as f64) - (i as f64);
                    let pos_x = (i as f64) / nf;
                    lead_s += dl;
                    lead_abs_s += dl.abs();
                    if dl > 0.0 {
                        lead_pos_n += 1.0;
                    }
                    pair_n += 1.0;
                    sx += pos_x;
                    sxx += pos_x * pos_x;
                    sxy += pos_x * dl;
                    syy += dl * dl;
                    let w = vol_a[i];
                    if w > 0.0 {
                        vw_s += w * dl;
                        vw_w += w;
                    }
                    if w >= hivol_thr && hivol_thr > 0.0 {
                        hv_s += dl;
                        hv_n += 1.0;
                    }
                }
                i += 1;
                j += 1;
            }
            OP_X => {
                if a[i] != 0 {
                    nx += 1.0;
                }
                i += 1;
            }
            _ => {
                debug_assert_eq!(op, OP_Y);
                if b[j] != 0 {
                    ny += 1.0;
                }
                j += 1;
            }
        }
    }

    // 计入首端免罚跳过的初始错位步数，使全程平移领先同样体现在空位偏向中
    let init_diff = (aln.j0 as isize) - (aln.i0 as isize);
    let gy = ny + (init_diff.max(0) as f64);
    let gx = nx + ((-init_diff).max(0) as f64);
    out10[5] = if gy + gx > 0.0 {
        ((gy - gx) / (gy + gx)) as f32
    } else {
        0.0
    };

    if pair_n >= 3.0 {
        let mean_dl = lead_s / pair_n;
        out10[1] = (mean_dl * unit_scale) as f32;
        out10[2] = ((lead_abs_s / pair_n) * unit_scale) as f32;
        out10[3] = (lead_pos_n / pair_n) as f32;
        let mx = sx / pair_n;
        let vx = (sxx / pair_n - mx * mx).max(0.0);
        let vy = (syy / pair_n - mean_dl * mean_dl).max(0.0);
        let cov = sxy / pair_n - mx * mean_dl;
        out10[4] = if vx > 1e-12 && vy > 1e-12 {
            (cov / (vx * vy).sqrt()) as f32
        } else {
            0.0
        };
        if vw_w > 0.0 {
            out10[6] = ((vw_s / vw_w) * unit_scale) as f32;
        }
        if hv_n >= 1.0 {
            out10[7] = ((hv_s / hv_n) * unit_scale) as f32;
        }
    }
}

#[inline]
fn semi_stats_to_brief<const NEED_SLOPE: bool, const NEED_GAP: bool>(
    st: &SemiStats,
    n: usize,
    unit_scale: f64,
) -> (f32, f32, f32, f32) {
    let nf = n as f64;
    let sc_norm = (st.score as f64 / (MAX_SCORE_PER_CELL * nf)) as f32;
    let gasym = if NEED_GAP {
        let init_diff = (st.j0 as isize) - (st.i0 as isize);
        let gy = (st.ny as f64) + (init_diff.max(0) as f64);
        let gx = (st.nx as f64) + ((-init_diff).max(0) as f64);
        if gy + gx > 0.0 {
            ((gy - gx) / (gy + gx)) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    if st.pn >= 3 {
        let pn = st.pn as f64;
        let mdl = (st.ls as f64) / pn;
        let slope = if NEED_SLOPE {
            let inv_nf = 1.0 / nf;
            let mx = (st.si as f64 / pn) * inv_nf;
            let vx = ((st.sii as f64 / pn) * (inv_nf * inv_nf) - mx * mx).max(0.0);
            let vy = (st.sdldl as f64 / pn - mdl * mdl).max(0.0);
            let cov = (st.sidl as f64 / pn) * inv_nf - mx * mdl;
            if vx > 1e-12 && vy > 1e-12 {
                (cov / (vx * vy).sqrt()) as f32
            } else {
                0.0
            }
        } else {
            0.0
        };
        (sc_norm, (mdl * unit_scale) as f32, gasym, slope)
    } else {
        (sc_norm, f32::NAN, gasym, f32::NAN)
    }
}

const A12_BLK: usize = 4;

/// 单只股票的 LOO 专属锚点缓存（仅存 4 个 LOO 槽：0=ind, 1=ldr_loo, 2=cap, 3=trn；mkt 与共享 ldr 零拷贝直借）
struct StockLooCache {
    seqs: Vec<Vec<u8>>,  // 4 * N_STREAMS
    sigs: Vec<Vec<f32>>, // 4 * N_STREAMS
    ok: [bool; N_ANCHORS * N_STREAMS],
    ldr_is_loo: bool,
    hivol_thrs: [f64; 6],
}

impl Default for StockLooCache {
    fn default() -> Self {
        Self {
            seqs: Vec::new(),
            sigs: Vec::new(),
            ok: [false; N_ANCHORS * N_STREAMS],
            ldr_is_loo: false,
            hivol_thrs: [0.0; 6],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PairEdge {
    sc: f64,
    ld: f64,
    ga: f64,
    slp: f64,
    sw_ld: f64,
    dp_gain: f64,
    rigid_sc: f64,
    rigid_ld: f64,
    w_cap: f64,
}

struct ThreadScratch {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    fw: FastWork32,
    sw: Work,
    ops32: Vec<Vec<u8>>, // 32 个复用的回溯 ops 缓冲
    sops_fb: Vec<u8>,
    lbars: [Bars; 6],
    qbuf: Vec<f64>,
    tmp: Vec<f64>,
    loo: [StockLooCache; A12_BLK],
    pairs_sa: Vec<(usize, usize, usize)>,
    tasks_tk: Vec<(usize, usize, usize)>,
    semi_tk: Vec<SemiStats>,
    loc_tk: Vec<LocalOrigin>,
    peers_v: Vec<usize>,
    eds: Vec<PairEdge>,
}

impl Default for ThreadScratch {
    fn default() -> Self {
        Self {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ))]
            fw: FastWork32::default(),
            sw: Work::default(),
            ops32: vec![Vec::new(); 32],
            sops_fb: Vec::new(),
            lbars: Default::default(),
            qbuf: Vec::new(),
            tmp: Vec::new(),
            loo: Default::default(),
            pairs_sa: Vec::new(),
            tasks_tk: Vec::new(),
            semi_tk: Vec::new(),
            loc_tk: Vec::new(),
            peers_v: Vec::new(),
            eds: Vec::new(),
        }
    }
}

thread_local! {
    static WORKER_SCRATCH: RefCell<Option<Box<ThreadScratch>>> = const { RefCell::new(None) };
}

#[inline]
fn with_thread_scratch<R>(f: impl FnOnce(&mut ThreadScratch) -> R) -> R {
    WORKER_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let ts = guard.get_or_insert_with(|| Box::new(ThreadScratch::default()));
        f(ts)
    })
}

/// 释放当前调用线程及活动 rayon 线程池中所有工作线程持有的 DP/LOO 临时工作区，避免长生命周期 worker 滞留大内存。
pub fn release_worker_scratch() {
    WORKER_SCRATCH.with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = None;
        }
    });
    rayon::broadcast(|_| {
        WORKER_SCRATCH.with(|cell| {
            if let Ok(mut g) = cell.try_borrow_mut() {
                *g = None;
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn encode_loo_into(
    cache: &mut StockLooCache,
    lbars: &mut [Bars; 6],
    qbuf: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    wp: &StockWinPrep,
    u_cxl_ok: bool,
    specs: &[StreamSpec],
    anc_id: usize,
    loo_slot: usize,
    parent_accs: &[GroupAccum],
    min_peers: usize,
    need_sig: bool,
) {
    if parent_accs[0].stock_cnt <= min_peers {
        return;
    }
    for ci in 0..6 {
        parent_accs[ci].loo_to_bars(&wp.bars[ci], wp.bar_norms[ci], u_cxl_ok, &mut lbars[ci]);
    }
    for (si, sp) in specs.iter().enumerate() {
        let b = &lbars[sp.clock_idx];
        let dst_buf = loo_slot * N_STREAMS + si;
        let nz = encode_stream_ex(
            b,
            sp.alpha,
            &mut cache.seqs[dst_buf],
            &mut cache.sigs[dst_buf],
            qbuf,
            tmp,
            need_sig,
        );
        cache.ok[anc_id * N_STREAMS + si] = nz >= (b.len / 20).max(6);
    }
}

/// 单日原始+组内特征计算结果（不含跨日差 chg1d，供当日与前一日共用）
pub struct SingleDayOutput {
    pub raw_mat: Vec<f32>, // nrow * N_RAW
    pub ind_g: Vec<i32>,   // 1..=31 or -1
    pub cap_g: Vec<i32>,   // 0..10 or -1
    pub trn_g: Vec<i32>,   // 0..10 or -1
    pub cxl_ok: Vec<bool>,
}

pub fn deciles_deterministic(v: &[f64]) -> Vec<i32> {
    let mut idx: Vec<usize> = (0..v.len())
        .filter(|&i| v[i].is_finite() && v[i] > 0.0)
        .collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut g = vec![-1i32; v.len()];
    let n = idx.len();
    for (r, &i) in idx.iter().enumerate() {
        g[i] = ((r * 10) / n.max(1)).min(9) as i32;
    }
    g
}

fn p75_non_zero(vol: &[f64], buf: &mut Vec<f64>) -> f64 {
    buf.clear();
    for &x in vol {
        if x > 0.0 && x.is_finite() {
            buf.push(x);
        }
    }
    if buf.is_empty() {
        return 0.0;
    }
    let q = (buf.len() * 3 / 4).min(buf.len() - 1);
    let (_, v, _) = buf.select_nth_unstable_by(q, |a, b| a.total_cmp(b));
    *v
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
const OPEN_LOOSE32: [i16; 32] = [OPEN_LOOSE as i16; 32];
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
const EXT_LOOSE32: [i16; 32] = [EXT_LOOSE as i16; 32];
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
const OPEN_TIGHT32: [i16; 32] = [OPEN_TIGHT as i16; 32];
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
const EXT_TIGHT32: [i16; 32] = [EXT_TIGHT as i16; 32];

/// 计算单日全市场 3 个基础时段（每股 N_RAW = 14,040 列），keys_only=true 时仅计算 chg1d 所需的 sg_b8 核心列
pub fn compute_single_day_raw(
    date: i64,
    codes: &[String],
    ind_raw: &[f64],
    cap_raw: &[f64],
    trn_raw: &[f64],
    keys_only: bool,
) -> SingleDayOutput {
    let n_stocks = codes.len();
    let tbl = build_score_table_3x3();

    let ind_g: Vec<i32> = ind_raw
        .iter()
        .map(|&v| {
            if v.is_finite() && (1.0..=31.0).contains(&v) {
                v as i32
            } else {
                -1
            }
        })
        .collect();
    let cap_g = deciles_deterministic(cap_raw);
    let trn_g = deciles_deterministic(trn_raw);
    let log_cap: Vec<f64> = cap_raw
        .iter()
        .map(|&v| if v.is_finite() && v > 0.0 { v.ln().max(1.0) } else { 1.0 })
        .collect();

    let need_sig = !keys_only;

    // 1. 并行读取全市场 Level2 并预构建 3 时段 × 6 时钟 Bars + 42 条行为流（8 股顺序块兼顾目录局部性与消除长尾不均衡）
    let preps: Vec<StockDayPrep> = codes
        .par_iter()
        .with_max_len(8)
        .map(|c| prepare_stock_day(c, date, need_sig))
        .collect();

    let mut raw_mat = vec![f32::NAN; n_stocks * N_RAW];

    // 预建行业成员表（升序下标，100% 确定性）
    let mut ind_members: Vec<Vec<usize>> = vec![Vec::new(); 32];
    for i in 0..n_stocks {
        let g = ind_g[i];
        if (1..=31).contains(&g) && preps[i].has_trades {
            ind_members[g as usize].push(i);
        }
    }

    // 每个行业选流通市值前 3 大龙头下标
    let mut ind_top3: Vec<Vec<usize>> = vec![Vec::new(); 32];
    for g in 1..32usize {
        let mut cands: Vec<usize> = ind_members[g]
            .iter()
            .copied()
            .filter(|&i| cap_raw[i].is_finite() && cap_raw[i] > 0.0)
            .collect();
        cands.sort_by(|&a, &b| cap_raw[b].total_cmp(&cap_raw[a]).then(a.cmp(&b)));
        cands.truncate(3);
        ind_top3[g] = cands;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    let use_avx512 = has_avx512();

    // 2. 逐时段执行三大跨股票参照与配对引擎
    for wi in 0..3usize {
        let specs = stream_specs_for_win(wi);
        let w_off = wi * PER_WIN;

        // 每个时钟桶的长度
        let mut clock_lens = [0usize; 6];
        clock_lens[0] = (N_BASE5 - WINDOWS[wi].1) / TIME_GRAINS[0].2;
        clock_lens[1] = (N_BASE5 - WINDOWS[wi].1) / TIME_GRAINS[1].2;
        clock_lens[2] = (N_BASE5 - WINDOWS[wi].1) / TIME_GRAINS[2].2;
        clock_lens[3] = (N_BASE5 - WINDOWS[wi].1) / TIME_GRAINS[3].2;
        clock_lens[4] = clock_lens[2];
        clock_lens[5] = clock_lens[2];

        // 2.1 并行构建群体累加器：mkt(1), ind(32), ldr(32), cap(10), trn(10) × 6 时钟桶
        // 每个群体内部严格按股票下标 0..n_stocks 升序累加，保证浮点求和顺序 100% 逐位一致
        let mut valid_all: Vec<usize> = Vec::with_capacity(n_stocks);
        let mut valid_ind: Vec<Vec<usize>> = vec![Vec::new(); 32];
        let mut valid_cap: Vec<Vec<usize>> = vec![Vec::new(); 10];
        let mut valid_trn: Vec<Vec<usize>> = vec![Vec::new(); 10];
        for i in 0..n_stocks {
            if !preps[i].wins[wi].valid {
                continue;
            }
            valid_all.push(i);
            if ind_g[i] >= 1 {
                valid_ind[ind_g[i] as usize].push(i);
            }
            if cap_g[i] >= 0 {
                valid_cap[cap_g[i] as usize].push(i);
            }
            if trn_g[i] >= 0 {
                valid_trn[trn_g[i] as usize].push(i);
            }
        }
        let valid_ldr: Vec<Vec<usize>> = (0..32usize)
            .map(|g| {
                if g == 0 {
                    Vec::new()
                } else {
                    ind_top3[g]
                        .iter()
                        .copied()
                        .filter(|&li| preps[li].wins[wi].valid)
                        .collect()
                }
            })
            .collect();

        let build_acc_for = |members: &[usize], ci: usize, l: usize| -> GroupAccum {
            let mut acc = GroupAccum::with_len(l);
            for &i in members {
                let wp = &preps[i].wins[wi];
                acc.add_pos_range(&wp.bars[ci], wp.bar_norms[ci], preps[i].cxl_ok, 0, l);
            }
            acc
        };

        // mkt_acc 按格子块（每块 64 格）并行，严格保序合并，充分利用多核
        let mut mkt_tasks: Vec<(usize, usize, usize)> = Vec::new();
        for ci in 0..6usize {
            let l = clock_lens[ci];
            let mut lo = 0usize;
            while lo < l {
                let hi = (lo + 64).min(l);
                mkt_tasks.push((ci, lo, hi));
                lo = hi;
            }
        }
        let mkt_chunks: Vec<(usize, GroupAccum)> = mkt_tasks
            .par_iter()
            .map(|&(ci, lo, hi)| {
                let mut acc = GroupAccum::with_len(hi - lo);
                for &i in &valid_all {
                    let wp = &preps[i].wins[wi];
                    acc.add_pos_range(&wp.bars[ci], wp.bar_norms[ci], preps[i].cxl_ok, lo, hi);
                }
                (ci, acc)
            })
            .collect();
        let mut mkt_acc: Vec<GroupAccum> = Vec::with_capacity(6);
        for ci in 0..6usize {
            let parts: Vec<GroupAccum> = mkt_chunks
                .iter()
                .filter(|(c, _)| *c == ci)
                .map(|(_, a)| a.clone())
                .collect();
            mkt_acc.push(GroupAccum::concat_chunks(&parts));
        }

        // ind(32*6) + ldr(32*6) + cap(10*6) + trn(10*6) 共 504 个完全独立任务并行累加
        let ind_flat: Vec<GroupAccum> = (0..(32 * 6))
            .into_par_iter()
            .map(|idx| {
                let g = idx / 6;
                let ci = idx % 6;
                build_acc_for(&valid_ind[g], ci, clock_lens[ci])
            })
            .collect();
        let mut ind_acc: Vec<Vec<GroupAccum>> = (0..32).map(|_| Vec::with_capacity(6)).collect();
        for (idx, a) in ind_flat.into_iter().enumerate() {
            ind_acc[idx / 6].push(a);
        }

        let ldr_flat: Vec<GroupAccum> = (0..(32 * 6))
            .into_par_iter()
            .map(|idx| {
                let g = idx / 6;
                let ci = idx % 6;
                build_acc_for(&valid_ldr[g], ci, clock_lens[ci])
            })
            .collect();
        let mut ldr_acc: Vec<Vec<GroupAccum>> = (0..32).map(|_| Vec::with_capacity(6)).collect();
        for (idx, a) in ldr_flat.into_iter().enumerate() {
            ldr_acc[idx / 6].push(a);
        }

        let cap_flat: Vec<GroupAccum> = (0..(10 * 6))
            .into_par_iter()
            .map(|idx| {
                let g = idx / 6;
                let ci = idx % 6;
                build_acc_for(&valid_cap[g], ci, clock_lens[ci])
            })
            .collect();
        let mut cap_acc: Vec<Vec<GroupAccum>> = (0..10).map(|_| Vec::with_capacity(6)).collect();
        for (idx, a) in cap_flat.into_iter().enumerate() {
            cap_acc[idx / 6].push(a);
        }

        let trn_flat: Vec<GroupAccum> = (0..(10 * 6))
            .into_par_iter()
            .map(|idx| {
                let g = idx / 6;
                let ci = idx % 6;
                build_acc_for(&valid_trn[g], ci, clock_lens[ci])
            })
            .collect();
        let mut trn_acc: Vec<Vec<GroupAccum>> = (0..10).map(|_| Vec::with_capacity(6)).collect();
        for (idx, a) in trn_flat.into_iter().enumerate() {
            trn_acc[idx / 6].push(a);
        }

        // 预编码不随个股变化的共享锚点（mkt，以及非 Top-3 个股直接复用的 ldr[g]）并行执行
        let mkt_bars: Vec<Bars> = (0..6usize)
            .into_par_iter()
            .map(|ci| {
                let mut b = Bars::default();
                mkt_acc[ci].to_bars(&mut b);
                b
            })
            .collect();
        let mkt_encoded: Vec<(Vec<u8>, Vec<f32>, bool)> = specs
            .par_iter()
            .map(|sp| {
                let b = &mkt_bars[sp.clock_idx];
                let (mut seq, mut sig, mut qbuf, mut tmp) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let nz = encode_stream_ex(
                    b,
                    sp.alpha,
                    &mut seq,
                    &mut sig,
                    &mut qbuf,
                    &mut tmp,
                    need_sig,
                );
                let ok = nz >= (b.len / 20).max(6)
                    && (!sp.is_cxl || mkt_acc[sp.clock_idx].cxl_cnt.iter().any(|&c| c >= 5));
                (seq, sig, ok)
            })
            .collect();
        let mut mkt_seqs = Vec::with_capacity(N_STREAMS);
        let mut mkt_sigs = Vec::with_capacity(N_STREAMS);
        let mut mkt_ok = [false; N_STREAMS];
        for (si, (sq, sg, ok)) in mkt_encoded.into_iter().enumerate() {
            mkt_seqs.push(sq);
            mkt_sigs.push(sg);
            mkt_ok[si] = ok;
        }

        let ldr_encoded: Vec<(Vec<Vec<u8>>, Vec<Vec<f32>>, [bool; N_STREAMS])> = (0..32usize)
            .into_par_iter()
            .map(|g| {
                let mut seqs = vec![Vec::new(); N_STREAMS];
                let mut sigs = vec![Vec::new(); N_STREAMS];
                let mut oks = [false; N_STREAMS];
                if g == 0 || ldr_acc[g][0].stock_cnt == 0 {
                    return (seqs, sigs, oks);
                }
                let mut lbars = vec![Bars::default(); 6];
                for ci in 0..6 {
                    ldr_acc[g][ci].to_bars(&mut lbars[ci]);
                }
                let (mut qbuf, mut tmp) = (Vec::new(), Vec::new());
                for (si, sp) in specs.iter().enumerate() {
                    let b = &lbars[sp.clock_idx];
                    let nz = encode_stream_ex(
                        b,
                        sp.alpha,
                        &mut seqs[si],
                        &mut sigs[si],
                        &mut qbuf,
                        &mut tmp,
                        need_sig,
                    );
                    oks[si] = nz >= (b.len / 20).max(6)
                        && (!sp.is_cxl || ldr_acc[g][sp.clock_idx].cxl_cnt.iter().any(|&c| c >= 1));
                }
                (seqs, sigs, oks)
            })
            .collect();
        let mut ldr_shared_seqs: Vec<Vec<Vec<u8>>> = Vec::with_capacity(32);
        let mut ldr_shared_sigs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(32);
        let mut ldr_shared_ok: Vec<[bool; N_STREAMS]> = Vec::with_capacity(32);
        for (sq, sg, ok) in ldr_encoded {
            ldr_shared_seqs.push(sq);
            ldr_shared_sigs.push(sg);
            ldr_shared_ok.push(ok);
        }

        // 选出该时段成交额最高的 Top-12 高活跃领航股
        let mut topk_idx: Vec<usize> = (0..n_stocks)
            .filter(|&i| preps[i].wins[wi].valid && preps[i].wins[wi].turnover_win > 0.0)
            .collect();
        topk_idx.sort_by(|&a, &b| {
            preps[b].wins[wi]
                .turnover_win
                .total_cmp(&preps[a].wins[wi].turnover_win)
                .then(a.cmp(&b))
        });
        topk_idx.truncate(TOP_K);

        // 2.2 并行计算全市场每股的【支柱 A1（5 大锚点）】+【支柱 A2（Top-12 领航股）】
        // 每块打包 A12_BLK=4 只股票凑满 32 车道，mkt/ldr_shared 零拷贝借用
        raw_mat
            .par_chunks_mut(A12_BLK * N_RAW)
            .enumerate()
            .for_each(|(blk_idx, chunk_rows)| {
                with_thread_scratch(|ts| {
                    let u_start = blk_idx * A12_BLK;
                    let n_blk = chunk_rows.len() / N_RAW;

                    let mut valid_k = [false; A12_BLK];
                    let mut any_valid = false;
                    for k in 0..n_blk {
                        let u = u_start + k;
                        let wp = &preps[u].wins[wi];
                        if !wp.valid {
                            continue;
                        }
                        valid_k[k] = true;
                        any_valid = true;
                        let cache = &mut ts.loo[k];
                        if cache.seqs.len() < 4 * N_STREAMS {
                            cache.seqs.resize_with(4 * N_STREAMS, Vec::new);
                            cache.sigs.resize_with(4 * N_STREAMS, Vec::new);
                        }
                        cache.ok.fill(false);
                        cache.ldr_is_loo = false;

                        // Anchor 0: mkt（零拷贝直接借用）
                        cache.ok[..N_STREAMS].copy_from_slice(&mkt_ok);
                        let ig = ind_g[u];
                        if ig >= 1 {
                            let g = ig as usize;
                            encode_loo_into(
                                cache,
                                &mut ts.lbars,
                                &mut ts.qbuf,
                                &mut ts.tmp,
                                wp,
                                preps[u].cxl_ok,
                                &specs,
                                1,
                                0,
                                &ind_acc[g],
                                5,
                                need_sig,
                            );
                            if ind_top3[g].contains(&u) {
                                cache.ldr_is_loo = true;
                                encode_loo_into(
                                    cache,
                                    &mut ts.lbars,
                                    &mut ts.qbuf,
                                    &mut ts.tmp,
                                    wp,
                                    preps[u].cxl_ok,
                                    &specs,
                                    2,
                                    1,
                                    &ldr_acc[g],
                                    1,
                                    need_sig,
                                );
                            } else {
                                cache.ok[(2 * N_STREAMS)..(3 * N_STREAMS)]
                                    .copy_from_slice(&ldr_shared_ok[g]);
                            }
                        }
                        if cap_g[u] >= 0 {
                            encode_loo_into(
                                cache,
                                &mut ts.lbars,
                                &mut ts.qbuf,
                                &mut ts.tmp,
                                wp,
                                preps[u].cxl_ok,
                                &specs,
                                3,
                                2,
                                &cap_acc[cap_g[u] as usize],
                                5,
                                need_sig,
                            );
                        }
                        if trn_g[u] >= 0 {
                            encode_loo_into(
                                cache,
                                &mut ts.lbars,
                                &mut ts.qbuf,
                                &mut ts.tmp,
                                wp,
                                preps[u].cxl_ok,
                                &specs,
                                4,
                                3,
                                &trn_acc[trn_g[u] as usize],
                                5,
                                need_sig,
                            );
                        }
                        if !keys_only {
                            for ci in 0..6 {
                                cache.hivol_thrs[ci] =
                                    p75_non_zero(&wp.bars[ci].vol, &mut ts.qbuf);
                            }
                        }
                    }
                    if !any_valid {
                        return;
                    }

                    // 辅助访问：按 (k, si, anc) 零拷贝获取锚点序列与连续信号切片
                    #[allow(clippy::too_many_arguments)]
                    #[inline]
                    fn get_anc_seq<'a>(
                        loo: &'a [StockLooCache; A12_BLK],
                        mkt_seqs: &'a [Vec<u8>],
                        ldr_shared_seqs: &'a [Vec<Vec<u8>>],
                        ind_g: &[i32],
                        u_start: usize,
                        k: usize,
                        si: usize,
                        anc: usize,
                    ) -> &'a [u8] {
                        match anc {
                            0 => mkt_seqs[si].as_slice(),
                            1 => loo[k].seqs[si].as_slice(),
                            2 => {
                                if loo[k].ldr_is_loo {
                                    loo[k].seqs[N_STREAMS + si].as_slice()
                                } else {
                                    ldr_shared_seqs[ind_g[u_start + k] as usize][si].as_slice()
                                }
                            }
                            3 => loo[k].seqs[2 * N_STREAMS + si].as_slice(),
                            _ => loo[k].seqs[3 * N_STREAMS + si].as_slice(),
                        }
                    }
                    #[allow(clippy::too_many_arguments)]
                    #[inline]
                    fn get_anc_sig<'a>(
                        loo: &'a [StockLooCache; A12_BLK],
                        mkt_sigs: &'a [Vec<f32>],
                        ldr_shared_sigs: &'a [Vec<Vec<f32>>],
                        ind_g: &[i32],
                        u_start: usize,
                        k: usize,
                        si: usize,
                        anc: usize,
                    ) -> &'a [f32] {
                        match anc {
                            0 => mkt_sigs[si].as_slice(),
                            1 => loo[k].sigs[si].as_slice(),
                            2 => {
                                if loo[k].ldr_is_loo {
                                    loo[k].sigs[N_STREAMS + si].as_slice()
                                } else {
                                    ldr_shared_sigs[ind_g[u_start + k] as usize][si].as_slice()
                                }
                            }
                            3 => loo[k].sigs[2 * N_STREAMS + si].as_slice(),
                            _ => loo[k].sigs[3 * N_STREAMS + si].as_slice(),
                        }
                    }

                    // (b) 支柱 A1：按序列等长组 [t1], [t2], [t3+v1+e1], [t4] 跨 A12_BLK 股满批执行
                    let len_groups: [&[usize]; 4] = [
                        &[0, 1, 2, 3, 4, 5, 6, 7],
                        &[8, 9, 10, 11, 12, 13, 14, 15],
                        &[
                            16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                        ],
                        &[24, 25, 26, 27, 28, 29, 30, 31],
                    ];
                    let mut pairs_sa = std::mem::take(&mut ts.pairs_sa);
                    let mut sops_fb = std::mem::take(&mut ts.sops_fb);

                    for grp in len_groups {
                        pairs_sa.clear();
                        for k in 0..n_blk {
                            if !valid_k[k] {
                                continue;
                            }
                            let wp = &preps[u_start + k].wins[wi];
                            for &si in grp {
                                if !wp.stream_ok[si] {
                                    continue;
                                }
                                for anc in 0..N_ANCHORS {
                                    if ts.loo[k].ok[anc * N_STREAMS + si] {
                                        pairs_sa.push((k, si, anc));
                                    }
                                }
                            }
                        }
                        if pairs_sa.is_empty() {
                            continue;
                        }

                        let mut s = 0usize;
                        while s < pairs_sa.len() {
                            let e = (s + 32).min(pairs_sa.len());
                            let np = e - s;
                            let mut a_refs = [&[][..]; 32];
                            let mut b_refs = [&[][..]; 32];
                            for m in 0..np {
                                let (k, si, anc) = pairs_sa[s + m];
                                a_refs[m] = preps[u_start + k].wins[wi].seqs[si].as_slice();
                                b_refs[m] = get_anc_seq(
                                    &ts.loo,
                                    &mkt_seqs,
                                    &ldr_shared_seqs,
                                    &ind_g,
                                    u_start,
                                    k,
                                    si,
                                    anc,
                                );
                            }

                            let n_seq = a_refs[0].len();
                            #[cfg(all(
                                target_arch = "x86_64",
                                target_feature = "avx512f",
                                target_feature = "avx512bw",
                                target_feature = "avx512vl"
                            ))]
                            if use_avx512 {
                                pack_seqs32(&a_refs[..np], n_seq, &mut ts.fw.a_packed);
                                pack_seqs32(&b_refs[..np], n_seq, &mut ts.fw.b_packed);
                            }

                            if keys_only {
                                // 仅需 KEY_A1_SUB = [1, 5, 9]：sg_b8_lead_mean, sg_b8_gap_asym, sg_b8_dp_gain_rigid
                                let (st_arr, rig_arr): ([SemiStats; 32], [RigidRes; 32]) = {
                                    #[cfg(all(
                                        target_arch = "x86_64",
                                        target_feature = "avx512f",
                                        target_feature = "avx512bw",
                                        target_feature = "avx512vl"
                                    ))]
                                    if use_avx512 {
                                        unsafe {
                                            let sm = align_batch32_var_a_semi::<false, true, false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                &OPEN_LOOSE32,
                                                &EXT_LOOSE32,
                                                8,
                                                &mut ts.fw,
                                            );
                                            let rg = rigid_shift_batch32_var_a_packed_b8(
                                                n_seq, np, &ts.fw,
                                            );
                                            (sm, rg)
                                        }
                                    } else {
                                        let mut arr = [SemiStats::default(); 32];
                                        let mut rg = [RigidRes::default(); 32];
                                        for m in 0..np {
                                            arr[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            let (ug, rb, rk) =
                                                rigid_shift_stats(a_refs[m], b_refs[m], &tbl, 8);
                                            rg[m] = RigidRes {
                                                ug: ug as i32,
                                                best_sc: rb as i32,
                                                best_k: rk as i32,
                                            };
                                        }
                                        (arr, rg)
                                    }
                                    #[cfg(not(all(
                                        target_arch = "x86_64",
                                        target_feature = "avx512f",
                                        target_feature = "avx512bw",
                                        target_feature = "avx512vl"
                                    )))]
                                    {
                                        let mut arr = [SemiStats::default(); 32];
                                        let mut rg = [RigidRes::default(); 32];
                                        for m in 0..np {
                                            arr[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            let (ug, rb, rk) =
                                                rigid_shift_stats(a_refs[m], b_refs[m], &tbl, 8);
                                            rg[m] = RigidRes {
                                                ug: ug as i32,
                                                best_sc: rb as i32,
                                                best_k: rk as i32,
                                            };
                                        }
                                        (arr, rg)
                                    }
                                };
                                for m in 0..np {
                                    let (k, si, anc) = pairs_sa[s + m];
                                    let sp = &specs[si];
                                    let rbest = rig_arr[m].best_sc as f64;
                                    let (_, ld, ga, _) = semi_stats_to_brief::<false, true>(
                                        &st_arr[m],
                                        n_seq,
                                        sp.unit_scale,
                                    );
                                    let denom = MAX_SCORE_PER_CELL * (n_seq as f64);
                                    let row = &mut chunk_rows
                                        [(k * N_RAW + w_off)..(k * N_RAW + w_off + PER_WIN)];
                                    let slot = &mut row
                                        [OFF_A1 + (si * N_ANCHORS + anc) * N_ANC_METRICS..]
                                        [..N_ANC_METRICS];
                                    slot[1] = ld;
                                    slot[5] = ga;
                                    slot[9] = ((st_arr[m].score as f64 - rbest) / denom) as f32;
                                }
                            } else {
                                // 一次打包 a_packed/b_packed，连续复用给 5 个 DP 内核 + 32 路单趟刚性平移
                                let (aln_b8, st_t8, loc_b8, st_b3, st_b16, rig_arr): (
                                    [Aln; 32],
                                    [SemiStats; 32],
                                    [LocalOrigin; 32],
                                    [SemiStats; 32],
                                    [SemiStats; 32],
                                    [RigidRes; 32],
                                ) = {
                                    #[cfg(all(
                                        target_arch = "x86_64",
                                        target_feature = "avx512f",
                                        target_feature = "avx512bw",
                                        target_feature = "avx512vl"
                                    ))]
                                    if use_avx512 {
                                        unsafe {
                                            let a8 = align_batch32_var_a_semi_ops::<false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.fw,
                                                &mut ts.ops32[..np],
                                            );
                                            let t8 = align_batch32_var_a_semi::<false, false, false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                &OPEN_TIGHT32,
                                                &EXT_TIGHT32,
                                                8,
                                                &mut ts.fw,
                                            );
                                            let l8 = align_batch32_var_a_local::<false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.fw,
                                            );
                                            let b3 = align_batch32_var_a_semi::<false, false, false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                &OPEN_LOOSE32,
                                                &EXT_LOOSE32,
                                                3,
                                                &mut ts.fw,
                                            );
                                            let b16 =
                                                align_batch32_var_a_semi::<false, false, false>(
                                                    &a_refs[..np],
                                                    &b_refs[..np],
                                                    &OPEN_LOOSE32,
                                                    &EXT_LOOSE32,
                                                    16,
                                                    &mut ts.fw,
                                                );
                                            let rg = rigid_shift_batch32_var_a_packed_b8(
                                                n_seq, np, &ts.fw,
                                            );
                                            (a8, t8, l8, b3, b16, rg)
                                        }
                                    } else {
                                        let mut a8 = [Aln::default(); 32];
                                        let mut t8 = [SemiStats::default(); 32];
                                        let mut l8 = [LocalOrigin::default(); 32];
                                        let mut b3 = [SemiStats::default(); 32];
                                        let mut b16 = [SemiStats::default(); 32];
                                        let mut rg = [RigidRes::default(); 32];
                                        for m in 0..np {
                                            a8[m] = align_scalar(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                Mode::Semi,
                                                &mut ts.sw,
                                                &mut ts.ops32[m],
                                            );
                                            t8[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_TIGHT,
                                                EXT_TIGHT,
                                                8,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            let r = align_scalar(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                Mode::Local,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            l8[m] = LocalOrigin {
                                                score: r.score,
                                                i0: r.i0,
                                                j0: r.j0,
                                            };
                                            b3[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                3,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            b16[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                16,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            let (ug, rb, rk) =
                                                rigid_shift_stats(a_refs[m], b_refs[m], &tbl, 8);
                                            rg[m] = RigidRes {
                                                ug: ug as i32,
                                                best_sc: rb as i32,
                                                best_k: rk as i32,
                                            };
                                        }
                                        (a8, t8, l8, b3, b16, rg)
                                    }
                                    #[cfg(not(all(
                                        target_arch = "x86_64",
                                        target_feature = "avx512f",
                                        target_feature = "avx512bw",
                                        target_feature = "avx512vl"
                                    )))]
                                    {
                                        let mut a8 = [Aln::default(); 32];
                                        let mut t8 = [SemiStats::default(); 32];
                                        let mut l8 = [LocalOrigin::default(); 32];
                                        let mut b3 = [SemiStats::default(); 32];
                                        let mut b16 = [SemiStats::default(); 32];
                                        let mut rg = [RigidRes::default(); 32];
                                        for m in 0..np {
                                            a8[m] = align_scalar(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                Mode::Semi,
                                                &mut ts.sw,
                                                &mut ts.ops32[m],
                                            );
                                            t8[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_TIGHT,
                                                EXT_TIGHT,
                                                8,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            let r = align_scalar(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                Mode::Local,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            l8[m] = LocalOrigin {
                                                score: r.score,
                                                i0: r.i0,
                                                j0: r.j0,
                                            };
                                            b3[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                3,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            b16[m] = align_scalar_semi_stats(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                16,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            let (ug, rb, rk) =
                                                rigid_shift_stats(a_refs[m], b_refs[m], &tbl, 8);
                                            rg[m] = RigidRes {
                                                ug: ug as i32,
                                                best_sc: rb as i32,
                                                best_k: rk as i32,
                                            };
                                        }
                                        (a8, t8, l8, b3, b16, rg)
                                    }
                                };

                                for m in 0..np {
                                    let (k, si, anc) = pairs_sa[s + m];
                                    let wp = &preps[u_start + k].wins[wi];
                                    let sp = &specs[si];
                                    let a = a_refs[m];
                                    let b = b_refs[m];
                                    let n = a.len();
                                    let nf = n as f64;
                                    let ug = rig_arr[m].ug as f64;
                                    let rbest = rig_arr[m].best_sc as f64;
                                    let rlag = rig_arr[m].best_k as f64;
                                    let row = &mut chunk_rows
                                        [(k * N_RAW + w_off)..(k * N_RAW + w_off + PER_WIN)];
                                    let slot = &mut row
                                        [OFF_A1 + (si * N_ANCHORS + anc) * N_ANC_METRICS..]
                                        [..N_ANC_METRICS];

                                    extract_semi_full(
                                        a,
                                        b,
                                        &wp.bars[sp.clock_idx].vol,
                                        ts.loo[k].hivol_thrs[sp.clock_idx],
                                        &ts.ops32[m],
                                        &aln_b8[m],
                                        sp.unit_scale,
                                        ug,
                                        rbest,
                                        &mut slot[0..10],
                                    );
                                    let (st_sc, st_ld, _, _) =
                                        semi_stats_to_brief::<false, false>(&st_t8[m], n, sp.unit_scale);
                                    slot[10] = st_sc;
                                    slot[11] = st_ld;
                                    let (sc3, ld3, _, _) =
                                        semi_stats_to_brief::<false, false>(&st_b3[m], n, sp.unit_scale);
                                    slot[12] = sc3;
                                    slot[13] = ld3;
                                    let (sc16, ld16, _, _) =
                                        semi_stats_to_brief::<false, false>(&st_b16[m], n, sp.unit_scale);
                                    slot[14] = sc16;
                                    slot[15] = ld16;

                                    let r_sw = &loc_b8[m];
                                    slot[16] = (r_sw.score as f64 / (MAX_SCORE_PER_CELL * nf)) as f32;
                                    slot[17] =
                                        (((r_sw.j0 as f64) - (r_sw.i0 as f64)) * sp.unit_scale) as f32;
                                    slot[18] = (rlag * sp.unit_scale) as f32;
                                    slot[19] = lag_xcorr_asym(
                                        &wp.sigs[si],
                                        get_anc_sig(
                                            &ts.loo,
                                            &mkt_sigs,
                                            &ldr_shared_sigs,
                                            &ind_g,
                                            u_start,
                                            k,
                                            si,
                                            anc,
                                        ),
                                    );
                                }
                            }
                            s = e;
                        }
                    }

                    // (c) 支柱 A2：与全市场 Top-12 高活跃领航股逐一比对（跨 A12_BLK 股凑满 32 车道，纯 Semi + 纯 Local 零 ops）
                    if !topk_idx.is_empty() {
                        let mut tasks_tk = std::mem::take(&mut ts.tasks_tk);
                        let mut semi_tk = std::mem::take(&mut ts.semi_tk);
                        let mut loc_tk = std::mem::take(&mut ts.loc_tk);

                        for gi_off in 0..3usize {
                            let s_base = TOPK_STREAM_START + gi_off * 8;
                            tasks_tk.clear();
                            for k in 0..n_blk {
                                if !valid_k[k] {
                                    continue;
                                }
                                let u = u_start + k;
                                let wp = &preps[u].wins[wi];
                                for al in 0..8usize {
                                    let si = s_base + al;
                                    if !wp.stream_ok[si] {
                                        continue;
                                    }
                                    for &v in &topk_idx {
                                        if v != u && preps[v].wins[wi].stream_ok[si] {
                                            tasks_tk.push((k, al, v));
                                        }
                                    }
                                }
                            }
                            if tasks_tk.is_empty() {
                                continue;
                            }
                            semi_tk.clear();
                            loc_tk.clear();
                            let mut s = 0usize;
                            while s < tasks_tk.len() {
                                let e = (s + 32).min(tasks_tk.len());
                                let np = e - s;
                                let mut a_refs = [&[][..]; 32];
                                let mut b_refs = [&[][..]; 32];
                                for m in 0..np {
                                    let (k, al, v) = tasks_tk[s + m];
                                    let si = s_base + al;
                                    a_refs[m] = preps[u_start + k].wins[wi].seqs[si].as_slice();
                                    b_refs[m] = preps[v].wins[wi].seqs[si].as_slice();
                                }
                                #[cfg(all(
                                    target_arch = "x86_64",
                                    target_feature = "avx512f",
                                    target_feature = "avx512bw",
                                    target_feature = "avx512vl"
                                ))]
                                if use_avx512 {
                                    unsafe {
                                        let n_tk = a_refs[0].len();
                                        pack_seqs32(&a_refs[..np], n_tk, &mut ts.fw.a_packed);
                                        pack_seqs32(&b_refs[..np], n_tk, &mut ts.fw.b_packed);
                                        let sm = if keys_only {
                                            align_batch32_var_a_semi::<false, false, false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                &OPEN_LOOSE32,
                                                &EXT_LOOSE32,
                                                8,
                                                &mut ts.fw,
                                            )
                                        } else {
                                            align_batch32_var_a_semi::<false, true, false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                &OPEN_LOOSE32,
                                                &EXT_LOOSE32,
                                                8,
                                                &mut ts.fw,
                                            )
                                        };
                                        semi_tk.extend_from_slice(&sm[..np]);
                                        if !keys_only {
                                            let lc = align_batch32_var_a_local::<false>(
                                                &a_refs[..np],
                                                &b_refs[..np],
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.fw,
                                            );
                                            loc_tk.extend_from_slice(&lc[..np]);
                                        }
                                    }
                                } else {
                                    for m in 0..np {
                                        semi_tk.push(align_scalar_semi_stats(
                                            a_refs[m],
                                            b_refs[m],
                                            &tbl,
                                            OPEN_LOOSE,
                                            EXT_LOOSE,
                                            8,
                                            &mut ts.sw,
                                            &mut sops_fb,
                                        ));
                                        if !keys_only {
                                            let r = align_scalar(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                Mode::Local,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            loc_tk.push(LocalOrigin {
                                                score: r.score,
                                                i0: r.i0,
                                                j0: r.j0,
                                            });
                                        }
                                    }
                                }
                                #[cfg(not(all(
                                    target_arch = "x86_64",
                                    target_feature = "avx512f",
                                    target_feature = "avx512bw",
                                    target_feature = "avx512vl"
                                )))]
                                {
                                    for m in 0..np {
                                        semi_tk.push(align_scalar_semi_stats(
                                            a_refs[m],
                                            b_refs[m],
                                            &tbl,
                                            OPEN_LOOSE,
                                            EXT_LOOSE,
                                            8,
                                            &mut ts.sw,
                                            &mut sops_fb,
                                        ));
                                        if !keys_only {
                                            let r = align_scalar(
                                                a_refs[m],
                                                b_refs[m],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                Mode::Local,
                                                &mut ts.sw,
                                                &mut sops_fb,
                                            );
                                            loc_tk.push(LocalOrigin {
                                                score: r.score,
                                                i0: r.i0,
                                                j0: r.j0,
                                            });
                                        }
                                    }
                                }
                                s = e;
                            }

                            // 严格按 (k, al) 顺序汇总结果写回各股票行
                            let mut cur = 0usize;
                            for k in 0..n_blk {
                                if !valid_k[k] {
                                    continue;
                                }
                                let row = &mut chunk_rows
                                    [(k * N_RAW + w_off)..(k * N_RAW + w_off + PER_WIN)];
                                for al in 0..8usize {
                                    let si = s_base + al;
                                    let sp = &specs[si];
                                    let n = preps[u_start + k].wins[wi].seqs[si].len();
                                    let (mut ls, mut lmax, mut win_c, mut fol_s, mut fol_n) =
                                        (0.0f64, f64::NEG_INFINITY, 0.0f64, 0.0f64, 0.0f64);
                                    let (mut sc_s, mut sc_max, mut ga_s, mut sw_s, mut cnt) =
                                        (0.0f64, f64::NEG_INFINITY, 0.0f64, 0.0f64, 0.0f64);
                                    while cur < tasks_tk.len()
                                        && tasks_tk[cur].0 == k
                                        && tasks_tk[cur].1 == al
                                    {
                                        let (sc, ld, ga, _) = if keys_only {
                                            semi_stats_to_brief::<false, false>(
                                                &semi_tk[cur],
                                                n,
                                                sp.unit_scale,
                                            )
                                        } else {
                                            semi_stats_to_brief::<false, true>(
                                                &semi_tk[cur],
                                                n,
                                                sp.unit_scale,
                                            )
                                        };
                                        let sw_ld = if keys_only {
                                            0.0
                                        } else {
                                            let sw_r = &loc_tk[cur];
                                            ((sw_r.j0 as f64) - (sw_r.i0 as f64)) * sp.unit_scale
                                        };
                                        if ld.is_finite() {
                                            let ldf = ld as f64;
                                            let scf = sc as f64;
                                            ls += ldf;
                                            if ldf > lmax {
                                                lmax = ldf;
                                            }
                                            if ldf > 0.0 {
                                                win_c += 1.0;
                                            } else if ldf < 0.0 {
                                                fol_s += scf.max(0.0);
                                                fol_n += 1.0;
                                            }
                                            sc_s += scf;
                                            if scf > sc_max {
                                                sc_max = scf;
                                            }
                                            ga_s += ga as f64;
                                            sw_s += sw_ld;
                                            cnt += 1.0;
                                        }
                                        cur += 1;
                                    }
                                    if cnt >= 1.0 {
                                        let ts_idx = gi_off * 8 + al;
                                        let slot = &mut row[OFF_A2 + ts_idx * N_TOPK_METRICS..]
                                            [..N_TOPK_METRICS];
                                        slot[0] = (ls / cnt) as f32;
                                        slot[1] = lmax as f32;
                                        slot[2] = (win_c / cnt) as f32;
                                        slot[3] = if fol_n > 0.0 {
                                            (fol_s / fol_n) as f32
                                        } else {
                                            0.0
                                        };
                                        slot[4] = (sc_s / cnt) as f32;
                                        slot[5] = sc_max as f32;
                                        slot[6] = (ga_s / cnt) as f32;
                                        slot[7] = (sw_s / cnt) as f32;
                                    }
                                }
                            }
                        }
                        ts.tasks_tk = tasks_tk;
                        ts.semi_tk = semi_tk;
                        ts.loc_tk = loc_tk;
                    }
                    ts.pairs_sa = pairs_sa;
                    ts.sops_fb = sops_fb;
                });
            });

        // 2.3 并行计算【支柱 B：同行业内部全量两两带状 DP 比对网络（100% 行业内无抽样两两比对）】
        raw_mat
            .par_chunks_mut(N_RAW)
            .enumerate()
            .with_max_len(4)
            .for_each(|(u, row_all)| {
                with_thread_scratch(|ts| {
                    let wp = &preps[u].wins[wi];
                    let ig = ind_g[u];
                    if !wp.valid || ig < 1 {
                        return;
                    }
                    let members = &ind_members[ig as usize];
                    if members.len() < 6 {
                        return;
                    }
                    let row = &mut row_all[w_off..(w_off + PER_WIN)];

                    let mut eds = std::mem::take(&mut ts.eds);
                    let mut peers_v = std::mem::take(&mut ts.peers_v);
                    let mut sops_fallback = std::mem::take(&mut ts.sops_fb);

                    // 对 t3(30s) 和 t4(60s) 两个粒度 × 8 个字母表分别与同行业全部其他成员比对
                    // 外层固定字母表 al：同批 32 条对手共享同一条 A 序列，一次打包 b_packed 复用给 Semi + RigidShift + Local
                    for gi_pair in 0..2usize {
                        let s_base = PAIR_STREAM_START + gi_pair * 8;
                        for al in 0..8usize {
                            let si = s_base + al;
                            if !wp.stream_ok[si] {
                                continue;
                            }
                            peers_v.clear();
                            for &v in members {
                                if v != u
                                    && preps[v].wins[wi].valid
                                    && preps[v].wins[wi].stream_ok[si]
                                {
                                    peers_v.push(v);
                                }
                            }
                            if peers_v.len() < 4 {
                                continue;
                            }

                            let sp = &specs[si];
                            let a = &wp.seqs[si];
                            let n = a.len();
                            let nf = n as f64;
                            let denom = MAX_SCORE_PER_CELL * nf;
                            let dt = sp.unit_scale;
                            eds.clear();

                            let mut s = 0usize;
                            while s < peers_v.len() {
                                let e = (s + 32).min(peers_v.len());
                                let np = e - s;
                                let mut b_refs = [a.as_slice(); 32];
                                for k in 0..np {
                                    b_refs[k] = preps[peers_v[s + k]].wins[wi].seqs[si].as_slice();
                                }

                                let (semi_arr, rig_arr, loc_arr): (
                                    [SemiStats; 32],
                                    [RigidRes; 32],
                                    [LocalOrigin; 32],
                                ) = {
                                    #[cfg(all(
                                        target_arch = "x86_64",
                                        target_feature = "avx512f",
                                        target_feature = "avx512bw",
                                        target_feature = "avx512vl"
                                    ))]
                                    if use_avx512 {
                                        unsafe {
                                            pack_seqs32(&b_refs[..np], n, &mut ts.fw.b_packed);
                                            let sm = if keys_only {
                                                align_batch32_same_a_semi_packed::<false, false>(
                                                    a,
                                                    &b_refs[..np],
                                                    OPEN_LOOSE,
                                                    EXT_LOOSE,
                                                    8,
                                                    &mut ts.fw,
                                                )
                                            } else {
                                                align_batch32_same_a_semi_packed::<true, true>(
                                                    a,
                                                    &b_refs[..np],
                                                    OPEN_LOOSE,
                                                    EXT_LOOSE,
                                                    8,
                                                    &mut ts.fw,
                                                )
                                            };
                                            let rg = rigid_shift_batch32_same_a_packed_b8(
                                                a, np, &ts.fw,
                                            );
                                            let lc = if keys_only {
                                                [LocalOrigin::default(); 32]
                                            } else {
                                                align_batch32_same_a_local_packed(
                                                    a,
                                                    np,
                                                    OPEN_LOOSE,
                                                    EXT_LOOSE,
                                                    8,
                                                    &mut ts.fw,
                                                )
                                            };
                                            (sm, rg, lc)
                                        }
                                    } else {
                                        let mut sm = [SemiStats::default(); 32];
                                        let mut rg = [RigidRes::default(); 32];
                                        let mut lc = [LocalOrigin::default(); 32];
                                        for k in 0..np {
                                            sm[k] = align_scalar_semi_stats(
                                                a,
                                                b_refs[k],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.sw,
                                                &mut sops_fallback,
                                            );
                                            let (ug, rb, rk) =
                                                rigid_shift_stats(a, b_refs[k], &tbl, 8);
                                            rg[k] = RigidRes {
                                                ug: ug as i32,
                                                best_sc: rb as i32,
                                                best_k: rk as i32,
                                            };
                                            if !keys_only {
                                                let lr = align_scalar(
                                                    a,
                                                    b_refs[k],
                                                    &tbl,
                                                    OPEN_LOOSE,
                                                    EXT_LOOSE,
                                                    8,
                                                    Mode::Local,
                                                    &mut ts.sw,
                                                    &mut sops_fallback,
                                                );
                                                lc[k] = LocalOrigin {
                                                    score: lr.score,
                                                    i0: lr.i0,
                                                    j0: lr.j0,
                                                };
                                            }
                                        }
                                        (sm, rg, lc)
                                    }
                                    #[cfg(not(all(
                                        target_arch = "x86_64",
                                        target_feature = "avx512f",
                                        target_feature = "avx512bw",
                                        target_feature = "avx512vl"
                                    )))]
                                    {
                                        let mut sm = [SemiStats::default(); 32];
                                        let mut rg = [RigidRes::default(); 32];
                                        let mut lc = [LocalOrigin::default(); 32];
                                        for k in 0..np {
                                            sm[k] = align_scalar_semi_stats(
                                                a,
                                                b_refs[k],
                                                &tbl,
                                                OPEN_LOOSE,
                                                EXT_LOOSE,
                                                8,
                                                &mut ts.sw,
                                                &mut sops_fallback,
                                            );
                                            let (ug, rb, rk) =
                                                rigid_shift_stats(a, b_refs[k], &tbl, 8);
                                            rg[k] = RigidRes {
                                                ug: ug as i32,
                                                best_sc: rb as i32,
                                                best_k: rk as i32,
                                            };
                                            if !keys_only {
                                                let lr = align_scalar(
                                                    a,
                                                    b_refs[k],
                                                    &tbl,
                                                    OPEN_LOOSE,
                                                    EXT_LOOSE,
                                                    8,
                                                    Mode::Local,
                                                    &mut ts.sw,
                                                    &mut sops_fallback,
                                                );
                                                lc[k] = LocalOrigin {
                                                    score: lr.score,
                                                    i0: lr.i0,
                                                    j0: lr.j0,
                                                };
                                            }
                                        }
                                        (sm, rg, lc)
                                    }
                                };

                                for k in 0..np {
                                    let v = peers_v[s + k];
                                    let (sc, ld, ga, slp) = if keys_only {
                                        semi_stats_to_brief::<false, false>(&semi_arr[k], n, dt)
                                    } else {
                                        semi_stats_to_brief::<true, true>(&semi_arr[k], n, dt)
                                    };
                                    if !ld.is_finite() {
                                        continue;
                                    }
                                    let rbest = rig_arr[k].best_sc as f64;
                                    let rlag = rig_arr[k].best_k as f64;
                                    let r_norm = rbest / denom;
                                    let dp_gain = (semi_arr[k].score as f64 - rbest) / denom;
                                    let sw_ld = if keys_only {
                                        0.0
                                    } else {
                                        ((loc_arr[k].j0 as f64) - (loc_arr[k].i0 as f64)) * dt
                                    };
                                    eds.push(PairEdge {
                                        sc: sc as f64,
                                        ld: ld as f64,
                                        ga: ga as f64,
                                        slp: if slp.is_finite() { slp as f64 } else { 0.0 },
                                        sw_ld,
                                        dp_gain,
                                        rigid_sc: r_norm,
                                        rigid_ld: rlag * dt,
                                        w_cap: log_cap[v],
                                    });
                                }
                                s = e;
                            }

                            if eds.len() < 4 {
                                continue;
                            }
                            let m = eds.len() as f64;
                            let ps_idx = gi_pair * 8 + al;
                            let slot =
                                &mut row[OFF_B + ps_idx * N_PAIR_METRICS..][..N_PAIR_METRICS];

                            if keys_only {
                                // 仅需 KEY_B_SUB = [0, 4, 8, 14]：免去分位数选择与冗余累加，结果逐位相等
                                let (mut ld_sum, mut win_c, mut out_s, mut in_s, mut gain_sum) =
                                    (0.0, 0.0, 0.0, 0.0, 0.0);
                                for e in &eds {
                                    ld_sum += e.ld;
                                    gain_sum += e.dp_gain;
                                    let pos_sc = e.sc.max(0.0);
                                    if e.ld > 0.0 {
                                        win_c += 1.0;
                                        out_s += pos_sc * e.ld;
                                    } else if e.ld < 0.0 {
                                        in_s += pos_sc * (-e.ld);
                                    }
                                }
                                slot[0] = (ld_sum / m) as f32;
                                slot[4] = (win_c / m) as f32;
                                let out_m = out_s / m;
                                let in_m = in_s / m;
                                slot[8] = if out_m + in_m > 1e-9 {
                                    ((out_m - in_m) / (out_m + in_m)) as f32
                                } else {
                                    0.0
                                };
                                slot[14] = (gain_sum / m) as f32;
                                continue;
                            }

                            // 求比对得分的中位数与 P75（前 25% 高共振入选集合阈值）
                            ts.qbuf.clear();
                            ts.qbuf.extend(eds.iter().map(|e| e.sc));
                            let q75_idx = (ts.qbuf.len() * 3 / 4).min(ts.qbuf.len() - 1);
                            let (_, thr75_ref, _) =
                                ts.qbuf.select_nth_unstable_by(q75_idx, |x, y| x.total_cmp(y));
                            let thr75 = *thr75_ref;
                            let q50_idx = (ts.qbuf.len() / 2).min(q75_idx);
                            let sub50 = &mut ts.qbuf[..(q75_idx + 1)];
                            let (_, thr50_ref, _) =
                                sub50.select_nth_unstable_by(q50_idx, |x, y| x.total_cmp(y));
                            let thr50 = *thr50_ref;

                            let (mut ld_sum, mut top_ld_sum, mut top_rld_sum, mut top_n) =
                                (0.0, 0.0, 0.0, 0.0);
                            let (mut ws_sum, mut ws_w, mut wc_sum, mut wc_w) = (0.0, 0.0, 0.0, 0.0);
                            let (mut win_c, mut strong_c, mut out_s, mut in_s) =
                                (0.0, 0.0, 0.0, 0.0);
                            let (mut max_lead_sc, mut max_fol_sc, mut r_max_lead_sc) =
                                (0.0f64, 0.0f64, 0.0f64);
                            let (mut ga_sum, mut slp_sum, mut sw_sum, mut gain_sum, mut rld_sum) =
                                (0.0, 0.0, 0.0, 0.0, 0.0);

                            for e in &eds {
                                ld_sum += e.ld;
                                rld_sum += e.rigid_ld;
                                ga_sum += e.ga;
                                slp_sum += e.slp;
                                sw_sum += e.sw_ld;
                                gain_sum += e.dp_gain;
                                if e.sc >= thr75 {
                                    top_ld_sum += e.ld;
                                    top_rld_sum += e.rigid_ld;
                                    top_n += 1.0;
                                }
                                let pos_sc = e.sc.max(0.0);
                                ws_sum += pos_sc * e.ld;
                                ws_w += pos_sc;
                                wc_sum += e.w_cap * e.ld;
                                wc_w += e.w_cap;

                                if e.ld > 0.0 {
                                    win_c += 1.0;
                                    out_s += pos_sc * e.ld;
                                    if e.sc > max_lead_sc {
                                        max_lead_sc = e.sc;
                                    }
                                    if e.ld >= dt && e.sc >= thr50 {
                                        strong_c += 1.0;
                                    }
                                } else if e.ld < 0.0 {
                                    in_s += pos_sc * (-e.ld);
                                    if e.sc > max_fol_sc {
                                        max_fol_sc = e.sc;
                                    }
                                }
                                if e.rigid_ld > 0.0 && e.rigid_sc > r_max_lead_sc {
                                    r_max_lead_sc = e.rigid_sc;
                                }
                            }

                            slot[0] = (ld_sum / m) as f32;
                            slot[1] = if top_n > 0.0 {
                                (top_ld_sum / top_n) as f32
                            } else {
                                (ld_sum / m) as f32
                            };
                            slot[2] = if ws_w > 1e-9 {
                                (ws_sum / ws_w) as f32
                            } else {
                                (ld_sum / m) as f32
                            };
                            slot[3] = if wc_w > 1e-9 {
                                (wc_sum / wc_w) as f32
                            } else {
                                (ld_sum / m) as f32
                            };
                            slot[4] = (win_c / m) as f32;
                            slot[5] = (strong_c / m) as f32;
                            let out_m = out_s / m;
                            let in_m = in_s / m;
                            slot[6] = out_m as f32;
                            slot[7] = in_m as f32;
                            slot[8] = if out_m + in_m > 1e-9 {
                                ((out_m - in_m) / (out_m + in_m)) as f32
                            } else {
                                0.0
                            };
                            slot[9] = max_lead_sc as f32;
                            slot[10] = max_fol_sc as f32;
                            slot[11] = (ga_sum / m) as f32;
                            slot[12] = (slp_sum / m) as f32;
                            slot[13] = (sw_sum / m) as f32;
                            slot[14] = (gain_sum / m) as f32;
                            slot[15] = (rld_sum / m) as f32;
                            slot[16] = if top_n > 0.0 {
                                (top_rld_sum / top_n) as f32
                            } else {
                                (rld_sum / m) as f32
                            };
                            slot[17] = r_max_lead_sc as f32;
                        }
                    }
                    ts.eds = eds;
                    ts.peers_v = peers_v;
                    ts.sops_fb = sops_fallback;
                });
            });
    }

    let cxl_ok: Vec<bool> = preps.iter().map(|p| p.cxl_ok).collect();

    SingleDayOutput {
        raw_mat,
        ind_g,
        cap_g,
        trn_g,
        cxl_ok,
    }
}

/// 组内百分位排名 [0, 1]（组内有效值 ≥ 5 才算，平局取平均秩，严格确定性）
fn group_pct_rank(col: &[f32], group: &[i32], max_g: usize, out: &mut [f32]) {
    out.fill(f32::NAN);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_g];
    for (i, &v) in col.iter().enumerate() {
        let g = group[i];
        if g >= 0 && (g as usize) < max_g && v.is_finite() {
            buckets[g as usize].push(i);
        }
    }
    for idx in buckets.iter_mut() {
        if idx.len() < 5 {
            continue;
        }
        idx.sort_by(|&a, &b| col[a].total_cmp(&col[b]).then(a.cmp(&b)));
        let denom = (idx.len() - 1) as f64;
        let mut p = 0usize;
        while p < idx.len() {
            let mut q = p;
            while q + 1 < idx.len() && col[idx[q + 1]] == col[idx[p]] {
                q += 1;
            }
            let avg_r = ((p + q) as f64 * 0.5) / denom;
            for k in p..(q + 1) {
                out[idx[k]] = avg_r as f32;
            }
            p = q + 1;
        }
    }
}

/// 组内去均值超额（组内有效值 ≥ 5 才算）
fn group_demean(col: &[f32], group: &[i32], max_g: usize, out: &mut [f32]) {
    let mut sum = vec![0.0f64; max_g];
    let mut cnt = vec![0usize; max_g];
    for (i, &v) in col.iter().enumerate() {
        let g = group[i];
        if g >= 0 && (g as usize) < max_g && v.is_finite() {
            sum[g as usize] += v as f64;
            cnt[g as usize] += 1;
        }
    }
    for (i, &v) in col.iter().enumerate() {
        let g = group[i];
        out[i] = if g >= 0 && (g as usize) < max_g && v.is_finite() && cnt[g as usize] >= 5 {
            (v as f64 - sum[g as usize] / (cnt[g as usize] as f64)) as f32
        } else {
            f32::NAN
        };
    }
}

/// 生成全部 3 个时段共 N_KEYS = 2,226 个关键特征在 `raw_mat` 中的列偏移
pub fn all_key_raw_cols() -> Vec<usize> {
    let koffs = key_offsets_in_win();
    let mut key_raw_cols = Vec::with_capacity(N_KEYS);
    for wi in 0..3 {
        for &ko in &koffs {
            key_raw_cols.push(wi * PER_WIN + ko);
        }
    }
    debug_assert_eq!(key_raw_cols.len(), N_KEYS);
    key_raw_cols
}

/// 供下一交易日计算 `chg1d` 跨日差复用的最小前日快照（仅保留 `N_KEYS = 2,226` 关键列与 `cxl_ok`）。
/// 单日全市场（5,500 股）约占 46.9 MiB，仅为完整 `SingleDayOutput`（~295 MiB）的 16%。
pub struct PrevDaySummary {
    pub codes: Vec<String>,
    pub cxl_ok: Vec<bool>,
    pub key_mat: Vec<f32>, // nrow * N_KEYS，按 all_key_raw_cols() 顺序行主序扁平存储
}

impl PrevDaySummary {
    pub fn from_single_day(codes: Vec<String>, day: &SingleDayOutput) -> Self {
        let nrow = codes.len();
        debug_assert_eq!(day.cxl_ok.len(), nrow);
        debug_assert_eq!(day.raw_mat.len(), nrow * N_RAW);
        let key_raw_cols = all_key_raw_cols();
        let mut key_mat = vec![f32::NAN; nrow * N_KEYS];
        key_mat
            .par_chunks_mut(N_KEYS)
            .enumerate()
            .for_each(|(i, dst)| {
                let src = &day.raw_mat[(i * N_RAW)..((i + 1) * N_RAW)];
                for (ki, &rc) in key_raw_cols.iter().enumerate() {
                    dst[ki] = src[rc];
                }
            });
        Self {
            codes,
            cxl_ok: day.cxl_ok.clone(),
            key_mat,
        }
    }
}

/// 组装最终完整 36,984 列因子矩阵（含 3 基础时段 + 3 时段差 + 3 组内变换 + 跨日差 chg1d）
pub fn assemble_full_factors(
    today_codes: &[String],
    today: &SingleDayOutput,
    prev: &PrevDaySummary,
    cxl_col_mask: &[bool],
) -> Vec<f32> {
    let nrow = today_codes.len();
    let mut mat = vec![f32::NAN; nrow * N_FACTORS];

    // 建立 prev 代码到行号的排序二分查找表（不用无序遍历 HashMap）
    let mut prev_sorted: Vec<(&str, usize)> = prev
        .codes
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    prev_sorted.sort_by(|a, b| a.0.cmp(b.0));
    let prev_row_of: Vec<Option<usize>> = today_codes
        .iter()
        .map(|c| {
            prev_sorted
                .binary_search_by(|probe| probe.0.cmp(c.as_str()))
                .ok()
                .map(|k| prev_sorted[k].1)
        })
        .collect();

    let key_raw_cols = all_key_raw_cols();

    // 1. 填充 N_RAW (0..14040)、3 种时段差 (14040..28080) 以及 chg1d 跨日差
    let off_chg1d = N_RAW + N_DIFF + 3 * N_KEYS;
    mat.par_chunks_mut(N_FACTORS)
        .enumerate()
        .for_each(|(i, row)| {
            let traw = &today.raw_mat[(i * N_RAW)..((i + 1) * N_RAW)];
            row[..N_RAW].copy_from_slice(traw);

            let mut o = N_RAW;
            for (wa, wb) in [(1usize, 0usize), (2, 0), (2, 1)] {
                for c in 0..PER_WIN {
                    row[o] = traw[wa * PER_WIN + c] - traw[wb * PER_WIN + c];
                    o += 1;
                }
            }

            if let Some(pi) = prev_row_of[i] {
                let pkey = &prev.key_mat[(pi * N_KEYS)..((pi + 1) * N_KEYS)];
                for (ki, &rc) in key_raw_cols.iter().enumerate() {
                    if cxl_col_mask[off_chg1d + ki] && !(today.cxl_ok[i] && prev.cxl_ok[pi]) {
                        row[off_chg1d + ki] = f32::NAN;
                    } else {
                        row[off_chg1d + ki] = traw[rc] - pkey[ki];
                    }
                }
            }
        });

    // 2. 并行按列计算 ind_rank, cap_ex, turn_ex（共 3 * N_KEYS 列）
    let trans_cols: Vec<Vec<f32>> = (0..(3 * N_KEYS))
        .into_par_iter()
        .map(|q| {
            let t_kind = q / N_KEYS;
            let rc = key_raw_cols[q % N_KEYS];
            let col: Vec<f32> = (0..nrow).map(|i| today.raw_mat[i * N_RAW + rc]).collect();
            let mut out = vec![f32::NAN; nrow];
            match t_kind {
                0 => group_pct_rank(&col, &today.ind_g, 32, &mut out),
                1 => group_demean(&col, &today.cap_g, 10, &mut out),
                _ => group_demean(&col, &today.trn_g, 10, &mut out),
            }
            out
        })
        .collect();

    let base_trans = N_RAW + N_DIFF;
    mat.par_chunks_mut(N_FACTORS)
        .enumerate()
        .for_each(|(i, row)| {
            for q in 0..(3 * N_KEYS) {
                row[base_trans + q] = trans_cols[q][i];
            }
            // 双重撤单安全门禁：若当日不具备撤单数据，强制所有含 cxl 列为 NaN
            if !today.cxl_ok[i] {
                for (c, &is_c) in cxl_col_mask.iter().enumerate() {
                    if is_c {
                        row[c] = f32::NAN;
                    }
                }
            }
        });

    mat
}
