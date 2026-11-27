//! 多序列比对（Iterative Profile MSA）核心引擎：
//! 1. 第 0 轮构建固定时间格不对齐初始剖面 P^(0)（同时提供朴素横截面对照）；
//! 2. 第 1 轮与第 2 轮通过 16 路 AVX-512/AVX2 跨股 SIMD 带状仿射空位 Profile DP 将组内所有股票对齐至群体剖面，消除微小时间差后重估精炼共识剖面 P*；
//! 3. 基于位点有效行为香农熵识别严格保守区（前 20%）、宽泛保守区（前 40%）与高分歧可变区（后 40%）；
//! 4. 在单条序列流上一次性提取 134 个确定性因子（5 群体剖面×16 特征 + 2 行业剖面×19 参数特征 + 4 分组剖面×4 群体凝聚度）。

use rayon::prelude::*;
use std::cell::RefCell;

const MAX_RETAIN_TR_CAP: usize = 949 * 33;
const MAX_RETAIN_OPS_CAP: usize = 2048;

thread_local! {
    static TL_BATCH_WORK: RefCell<MsaBatchWork> = RefCell::new(MsaBatchWork::default());
}

/// 在叶子计算中安全复用线程局部 `MsaBatchWork`（严格每 OS 线程仅一份，单线程常驻 ~512 KB，超限自动缩容）。
#[inline]
pub fn with_batch_work<R>(f: impl FnOnce(&mut MsaBatchWork) -> R) -> R {
    TL_BATCH_WORK.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let res = f(&mut guard);
            guard.shrink_if_oversized();
            res
        } else {
            let mut tmp = MsaBatchWork::default();
            f(&mut tmp)
        }
    })
}

pub const ALPHA_CARD: usize = 10; // 0=静默格, 1..=9=二维(3×3)非静默行为字母
pub const SCALE: i32 = 256;
pub const MAX_SYM_SCORE: f64 = 4.0;
const NEG_INF: i32 = -500_000_000;

pub const OP_D: u8 = 0; // 个股位点 i 与剖面位点 j 对齐
pub const OP_X: u8 = 1; // 个股位点 i 私有插入（剖面不推进）
pub const OP_Y: u8 = 2; // 剖面位点 j 缺失空位（个股不推进）

pub const ZONE_MID: u8 = 0;
pub const ZONE_CONS40: u8 = 1; // 位于前 40%（含前 20%）
pub const ZONE_CONS20: u8 = 3; // 位掩码：bit0=CONS40, bit1=CONS20
pub const ZONE_VAR40: u8 = 4; // bit2=后 40% 可变区

pub const N_PROFILES: usize = 5;
pub const PROF_NAMES: [&str; N_PROFILES] = ["ind_eq", "ind_vw", "mkt_eq", "cap_eq", "turn_eq"];

pub const N_CORE_FEATS: usize = 16;
pub const CORE_FEAT_NAMES: [&str; N_CORE_FEATS] = [
    "cons20_dev",        // 0: 严格保守区(前20%)偏离分
    "cons40_dev",        // 1: 宽泛保守区(前40%)偏离分
    "cons20_rev",        // 2: 严格保守区反向逆行率
    "cons40_rev",        // 3: 宽泛保守区反向逆行率
    "var40_lead",        // 4: 可变区正向领跑度
    "cons_var_gap",      // 5: 保守区顺应度减可变区顺应度差
    "lag_mean",          // 6: 相对群体共识的平均超前(<0)/滞后(>0)偏移
    "lag_cons20",        // 7: 严格保守区局部超前/滞后偏移
    "lag_std",           // 8: 日内节奏伸缩波动标准差
    "priv_ins",          // 9: 私有插入片段(别人安静它独动)活跃格占比
    "priv_ins_vw",       // 10: 成交量加权的私有插入占比
    "comm_del",          // 11: 共有片段缺失(大家齐动它缺席)占比
    "aln_score",         // 12: 全局多序列对齐契合分
    "ug_cons40_dev",     // 13: 固定时间格不对齐朴素保守区偏离分
    "msa_gain_score",    // 14: 允许错位的全局对齐契合增益
    "msa_gain_cons_dev", // 15: 允许错位的保守区偏离纠偏量
];

/// 用于组内百分比排名的 8 个核心个体特征在 16 个核心特征中的下标
pub const RANK_SUB8_IDX: [usize; 8] = [0, 1, 2, 4, 6, 7, 9, 11];

pub const PARAM_SUB6_NAMES: [&str; 6] = [
    "cons20_dev",
    "cons40_dev",
    "cons20_rev",
    "lag_mean",
    "priv_ins",
    "msa_gain_score",
];
pub const PARAM_TAGS: [&str; 3] = ["strict", "narrow", "wide"];
pub const N_PARAM_FEATS_PER_IND: usize = 3 * 6 + 1; // 19 (含 ls_diff)

pub const N_GRP_COH_FEATS: usize = 4;
pub const GRP_COH_NAMES: [&str; N_GRP_COH_FEATS] = [
    "grp_cons_mean",   // 所在群体全时段平均有效保守度
    "grp_cons20_lvl",  // 所在群体前20%保守区平均凝聚强度
    "grp_longest_dom", // 所在群体连续保守块最长跨度占比
    "grp_msa_gain",    // 所在群体两轮对齐相比未对齐的信息凝聚增益
];

/// 单条序列流总列数 = 5×16 + 2×19 + 4×4 = 80 + 38 + 16 = 134
pub const N_FEATS_PER_STREAM: usize =
    N_PROFILES * N_CORE_FEATS + 2 * N_PARAM_FEATS_PER_IND + 4 * N_GRP_COH_FEATS;

/// 构建 10×10 符号替换计分矩阵
pub const fn score_matrix() -> [[i32; ALPHA_CARD]; ALPHA_CARD] {
    let mut m = [[-2i32; ALPHA_CARD]; ALPHA_CARD];
    m[0][0] = 1;
    let mut x = 1usize;
    while x < ALPHA_CARD {
        let ax = (x - 1) / 3;
        let bx = (x - 1) % 3;
        let mut y = 1usize;
        while y < ALPHA_CARD {
            let ay = (y - 1) / 3;
            let by = (y - 1) % 3;
            m[x][y] = if x == y {
                4
            } else if ax == ay {
                2 // 极性方向一致、强度差一两档
            } else if (ax as i32 - ay as i32).abs() == 2 {
                -3 // 极性完全相反（0 对 2）重罚
            } else if bx == by {
                1 // 相邻中性过渡且同强度
            } else {
                -2
            };
            y += 1;
        }
        x += 1;
    }
    m
}

pub static SYM_TBL: [[i32; ALPHA_CARD]; ALPHA_CARD] = score_matrix();

#[derive(Clone)]
pub struct Profile {
    pub len: usize,
    pub pssm: Vec<[i32; ALPHA_CARD]>,
    pub max_pssm: Vec<i32>,
    pub dom_polar: Vec<u8>, // 0=正向主导, 1=中性/混合, 2=负向主导
    pub zone: Vec<u8>,      // ZONE_CONS20 / ZONE_CONS40 / ZONE_VAR40 位掩码
    pub coh_mean: f64,
    pub coh_cons20: f64,
    pub longest_dom_frac: f64,
}

impl Profile {
    pub fn from_counts(counts: &[[f64; ALPHA_CARD]], gaps: &[f64], total_w: f64) -> Self {
        let l = counts.len();
        let mut pssm = vec![[0i32; ALPHA_CARD]; l];
        let mut max_pssm = vec![0i32; l];
        let mut dom_polar = vec![1u8; l];
        let mut cons_score = vec![0.0f64; l];

        let log2_9 = (9.0f64).log2();
        let inv_tot = if total_w > 0.0 { 1.0 / total_w } else { 0.0 };

        for j in 0..l {
            let mut prob_j = [0.0f64; ALPHA_CARD];
            let row_sum: f64 = counts[j].iter().sum();
            if row_sum > 0.0 {
                let inv = 1.0 / row_sum;
                for c in 0..ALPHA_CARD {
                    prob_j[c] = counts[j][c] * inv;
                }
            } else {
                prob_j[0] = 1.0;
            }
            let gap_rate_j = (gaps[j] * inv_tot).clamp(0.0, 1.0);

            let mut best_s = i32::MIN;
            for x in 0..ALPHA_CARD {
                let mut es = 0.0f64;
                for c in 0..ALPHA_CARD {
                    es += prob_j[c] * (SYM_TBL[x][c] as f64);
                }
                let scaled = (es * SCALE as f64).round() as i32;
                pssm[j][x] = scaled;
                if scaled > best_s {
                    best_s = scaled;
                }
            }
            max_pssm[j] = best_s;

            // 非静默活跃行为保守度与主导极性
            let act_sum: f64 = prob_j[1..ALPHA_CARD].iter().sum();
            let eff_act = act_sum * (1.0 - gap_rate_j);
            if act_sum > 1e-9 {
                let inv_act = 1.0 / act_sum;
                let mut h_act = 0.0f64;
                let mut pol = [0.0f64; 3];
                for c in 1..ALPHA_CARD {
                    let q = prob_j[c] * inv_act;
                    if q > 1e-12 {
                        h_act -= q * q.log2();
                    }
                    pol[(c - 1) / 3] += q;
                }
                let unif = (1.0 - h_act / log2_9).clamp(0.0, 1.0);
                cons_score[j] = eff_act * unif;
                if pol[0] >= 0.45 && pol[0] > pol[2] {
                    dom_polar[j] = 0;
                } else if pol[2] >= 0.45 && pol[2] > pol[0] {
                    dom_polar[j] = 2;
                } else {
                    dom_polar[j] = 1;
                }
            }
        }

        // 按 cons_score 降序划分前 20% 严格保守区、前 40% 宽泛保守区、后 40% 可变区
        let mut order: Vec<usize> = (0..l).collect();
        order.sort_by(|&a, &b| cons_score[b].total_cmp(&cons_score[a]).then(a.cmp(&b)));
        let n20 = (l / 5).max(1);
        let n40 = (l * 2 / 5).max(2).min(l);
        let v_start = l.saturating_sub(n40);

        let mut zone = vec![ZONE_MID; l];
        let mut sum20 = 0.0f64;
        for (rk, &j) in order.iter().enumerate() {
            if rk < n20 {
                zone[j] |= ZONE_CONS20;
                sum20 += cons_score[j];
            } else if rk < n40 {
                zone[j] |= ZONE_CONS40;
            }
            if rk >= v_start {
                zone[j] |= ZONE_VAR40;
            }
        }

        let coh_mean = if l > 0 {
            cons_score.iter().sum::<f64>() / l as f64
        } else {
            0.0
        };
        let coh_cons20 = sum20 / n20 as f64;

        // 连续属于前 40% 保守区的最长片段跨度占比
        let mut cur_run = 0usize;
        let mut max_run = 0usize;
        for j in 0..l {
            if (zone[j] & ZONE_CONS40) != 0 {
                cur_run += 1;
                if cur_run > max_run {
                    max_run = cur_run;
                }
            } else {
                cur_run = 0;
            }
        }
        let longest_dom_frac = if l > 0 { max_run as f64 / l as f64 } else { 0.0 };

        Self {
            len: l,
            pssm,
            max_pssm,
            dom_polar,
            zone,
            coh_mean,
            coh_cons20,
            longest_dom_frac,
        }
    }
}

pub const BATCH_LANES: usize = 16;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct V16([i32; BATCH_LANES]);

#[repr(align(16))]
#[derive(Clone, Copy)]
struct U16([u8; BATCH_LANES]);

/// 线程局部复用的 16 路跨股 SIMD 带状动态规划缓冲（64 字节对齐，零内层分配）。
pub struct MsaBatchWork {
    h_prev: Vec<V16>,
    h_cur: Vec<V16>,
    x_prev: Vec<V16>,
    x_cur: Vec<V16>,
    tr: Vec<U16>,
    pub ops: Vec<u8>,
}

impl Default for MsaBatchWork {
    fn default() -> Self {
        Self {
            h_prev: Vec::with_capacity(64),
            h_cur: Vec::with_capacity(64),
            x_prev: Vec::with_capacity(64),
            x_cur: Vec::with_capacity(64),
            tr: Vec::with_capacity(MAX_RETAIN_TR_CAP),
            ops: Vec::with_capacity(1024),
        }
    }
}

impl MsaBatchWork {
    #[inline]
    fn shrink_if_oversized(&mut self) {
        if self.tr.capacity() > MAX_RETAIN_TR_CAP * 2 {
            self.tr.clear();
            self.tr.shrink_to(MAX_RETAIN_TR_CAP);
        }
        if self.ops.capacity() > MAX_RETAIN_OPS_CAP * 2 {
            self.ops.clear();
            self.ops.shrink_to(MAX_RETAIN_OPS_CAP);
        }
    }
}

/// 16 只股票同时对齐到同一个 `Profile` 的跨股 SIMD 带状仿射空位全局 DP 填表核心。
/// 16 通道完全独立无行内依赖，纯半开区间 `0..16` 无分支算术触发 AVX-512/AVX2 向量化，
/// 数值与标量版 100% 逐位一致。
#[inline]
pub fn align_batch16_fill(
    seqs: &[&[u8]; BATCH_LANES],
    prof: &Profile,
    open_raw: i32,
    ext_raw: i32,
    band: usize,
    w: &mut MsaBatchWork,
) -> [i32; BATCH_LANES] {
    let n = prof.len;
    let open = open_raw * SCALE;
    let ext = ext_raw * SCALE;
    let width = 2 * band + 1;
    let row_len = width + 2;
    let neg_inf = V16([NEG_INF; BATCH_LANES]);

    w.h_prev.clear();
    w.h_prev.resize(row_len, neg_inf);
    w.h_cur.clear();
    w.h_cur.resize(row_len, neg_inf);
    w.x_prev.clear();
    w.x_prev.resize(row_len, neg_inf);
    w.x_cur.clear();
    w.x_cur.resize(row_len, neg_inf);

    let need_tr = (n + 1) * width;
    if w.tr.len() < need_tr {
        w.tr.resize(need_tr, U16([0u8; BATCH_LANES]));
    }
    w.tr[band] = U16([0u8; BATCH_LANES]);

    w.h_prev[band + 1] = V16([0; BATCH_LANES]);
    let j0_end = band.min(n) + 1;
    for j in 1..j0_end {
        let p = band + 1 + j;
        let v = -(open + (j as i32 - 1) * ext);
        w.h_prev[p] = V16([v; BATCH_LANES]);
        let code = 3u8 | if j > 1 { 8u8 } else { 0u8 };
        w.tr[p - 1] = U16([code; BATCH_LANES]);
    }

    let pssm = &prof.pssm;

    for i in 1..(n + 1) {
        let base = i * width;
        let jhi = n.min(i + band);

        let mut ai = [0usize; BATCH_LANES];
        for k in 0..BATCH_LANES {
            ai[k] = seqs[k][i - 1] as usize;
        }

        let (j_start, mut h_left) = if i <= band {
            let p0 = band + 1 - i;
            let v = -(open + (i as i32 - 1) * ext);
            let vv = V16([v; BATCH_LANES]);
            w.h_cur[p0] = vv;
            w.x_cur[p0] = vv;
            let code = 2u8 | if i > 1 { 4u8 } else { 0u8 };
            w.tr[base + p0 - 1] = U16([code; BATCH_LANES]);
            (1usize, vv.0)
        } else {
            (i - band, [NEG_INF; BATCH_LANES])
        };

        let mut y_left = [NEG_INF; BATCH_LANES];
        let h_prev_s = &w.h_prev[..row_len];
        let x_prev_s = &w.x_prev[..row_len];
        let h_cur_s = &mut w.h_cur[..row_len];
        let x_cur_s = &mut w.x_cur[..row_len];
        let tr_row = &mut w.tr[base..base + width];

        for j in j_start..(jhi + 1) {
            let p = j + band + 1 - i;
            let pssm_j = &pssm[j - 1];
            let mut pv = [0i32; BATCH_LANES];
            for k in 0..BATCH_LANES {
                pv[k] = pssm_j[ai[k]];
            }
            let hd = h_prev_s[p].0;
            let hu = h_prev_s[p + 1].0;
            let xu = x_prev_s[p + 1].0;

            let mut h_out = [0i32; BATCH_LANES];
            let mut x_out = [0i32; BATCH_LANES];
            let mut y_out = [0i32; BATCH_LANES];
            let mut tr_out = [0u8; BATCH_LANES];

            for k in 0..BATCH_LANES {
                let x1 = hu[k] - open;
                let x2 = xu[k] - ext;
                let x_gt = x2 > x1;
                let xv = if x_gt { x2 } else { x1 };
                let xc = if x_gt { 4u8 } else { 0u8 };

                let y1 = h_left[k] - open;
                let y2 = y_left[k] - ext;
                let y_gt = y2 > y1;
                let yv = if y_gt { y2 } else { y1 };
                let yc = if y_gt { 8u8 } else { 0u8 };

                let dd = hd[k] + pv[k];
                let is_d = dd >= xv && dd >= yv;
                let is_x = !is_d && xv >= yv;
                let h = if is_d {
                    dd
                } else if is_x {
                    xv
                } else {
                    yv
                };
                let op = if is_d {
                    1u8
                } else if is_x {
                    2u8
                } else {
                    3u8
                };

                h_out[k] = h;
                x_out[k] = xv;
                y_out[k] = yv;
                tr_out[k] = op | xc | yc;
            }

            h_cur_s[p] = V16(h_out);
            x_cur_s[p] = V16(x_out);
            h_left = h_out;
            y_left = y_out;
            tr_row[p - 1] = U16(tr_out);
        }

        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }

    w.h_prev[band + 1].0
}

/// 精炼阶段专用反向回溯：边从 (n,n) 回到 (0,0) 边直接累加 `counts[j]` 与 `gaps[j]`，零 ops 缓冲开销。
#[allow(clippy::too_many_arguments)]
#[inline]
fn traceback_lane_refine(
    lane: usize,
    seq: &[u8],
    weight: f64,
    n: usize,
    band: usize,
    tr: &[U16],
    counts: &mut [[f64; ALPHA_CARD]],
    gaps: &mut [f64],
) {
    let width = 2 * band + 1;
    let (mut i, mut j) = (n, n);
    let mut state = 0u8;
    while i > 0 || j > 0 {
        let p = j + band + 1 - i;
        let t = tr[i * width + p - 1].0[lane];
        match state {
            0 => match t & 3 {
                0 => break,
                1 => {
                    i -= 1;
                    j -= 1;
                    counts[j][seq[i] as usize] += weight;
                }
                2 => {
                    state = if (t & 4) != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    state = if (t & 8) != 0 { 2 } else { 0 };
                    j -= 1;
                    gaps[j] += weight;
                }
            },
            1 => {
                state = if (t & 4) != 0 { 1 } else { 0 };
                i -= 1;
            }
            _ => {
                state = if (t & 8) != 0 { 2 } else { 0 };
                j -= 1;
                gaps[j] += weight;
            }
        }
    }
}

/// 提取阶段专用回溯：将第 `lane` 通道的最优路径还原正序写入 `w.ops`。
#[inline]
pub fn traceback_lane_ops(lane: usize, n: usize, band: usize, w: &mut MsaBatchWork) {
    let width = 2 * band + 1;
    w.ops.clear();
    let (mut i, mut j) = (n, n);
    let mut state = 0u8;
    while i > 0 || j > 0 {
        let p = j + band + 1 - i;
        let t = w.tr[i * width + p - 1].0[lane];
        match state {
            0 => match t & 3 {
                0 => break,
                1 => {
                    w.ops.push(OP_D);
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    w.ops.push(OP_X);
                    state = if (t & 4) != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    w.ops.push(OP_Y);
                    state = if (t & 8) != 0 { 2 } else { 0 };
                    j -= 1;
                }
            },
            1 => {
                w.ops.push(OP_X);
                state = if (t & 4) != 0 { 1 } else { 0 };
                i -= 1;
            }
            _ => {
                w.ops.push(OP_Y);
                state = if (t & 8) != 0 { 2 } else { 0 };
                j -= 1;
            }
        }
    }
    w.ops.reverse();
}

/// 第 0 轮：不对齐直接逐位构建初始剖面 P^(0)（按组员下标严格升序累加，保证 100% 确定性）。
pub fn build_initial_profile(
    members: &[(usize, f64)], // (stock_idx, weight)
    seqs: &[Option<&[u8]>],
    l: usize,
) -> Option<Profile> {
    if members.len() < 5 {
        return None;
    }
    let mut counts = vec![[0.0f64; ALPHA_CARD]; l];
    let gaps = vec![0.0f64; l];
    let mut total_w = 0.0f64;
    for &(idx, w) in members {
        if let Some(s) = seqs[idx] {
            total_w += w;
            for j in 0..l {
                counts[j][s[j] as usize] += w;
            }
        }
    }
    if total_w <= 0.0 {
        return None;
    }
    Some(Profile::from_counts(&counts, &gaps, total_w))
}

#[allow(clippy::too_many_arguments)]
fn refine_chunk_into(
    chunk: &[(&[u8], f64)],
    cur_prof: &Profile,
    l: usize,
    open_raw: i32,
    ext_raw: i32,
    band: usize,
    bw: &mut MsaBatchWork,
    counts: &mut [[f64; ALPHA_CARD]],
    gaps: &mut [f64],
    total_w: &mut f64,
) {
    let mut off = 0usize;
    let m = chunk.len();
    while off < m {
        let cnt = (m - off).min(BATCH_LANES);
        let first_s = chunk[off].0;
        let mut batch_seqs = [first_s; BATCH_LANES];
        for k in 0..cnt {
            batch_seqs[k] = chunk[off + k].0;
        }
        let _ = align_batch16_fill(&batch_seqs, cur_prof, open_raw, ext_raw, band, bw);
        for k in 0..cnt {
            let (s, weight) = chunk[off + k];
            *total_w += weight;
            traceback_lane_refine(k, s, weight, l, band, &bw.tr, counts, gaps);
        }
        off += cnt;
    }
}

/// 对组内成员执行两轮迭代带状 Profile DP 对齐，返回 (未对齐剖面 P^(0), 精炼共识剖面 P^(2))。
/// 当 `parallel_chunks` 为真（等权整数权重组且规模较大）时按固定 256 股分块并行对齐并按固定块序合并，
/// 与串行版本 100% 逐位一致且线程数无关。
pub fn refine_group_profile_2rounds_fast(
    members: &[(usize, f64)],
    seqs: &[Option<&[u8]>],
    l: usize,
    open_raw: i32,
    ext_raw: i32,
    band: usize,
    parallel_chunks: bool,
) -> Option<(Profile, Profile)> {
    let p0 = build_initial_profile(members, seqs, l)?;
    let valid: Vec<(&[u8], f64)> = members
        .iter()
        .filter_map(|&(idx, w)| seqs[idx].map(|s| (s, w)))
        .collect();
    let mut cur_prof = p0.clone();

    const PAR_CHUNK: usize = 256;
    let use_par = parallel_chunks && valid.len() >= PAR_CHUNK * 2;

    for _round in 0..2 {
        let mut counts = vec![[0.0f64; ALPHA_CARD]; l];
        let mut gaps = vec![0.0f64; l];
        let mut total_w = 0.0f64;

        if use_par {
            let partials: Vec<(Vec<[f64; ALPHA_CARD]>, Vec<f64>, f64)> = valid
                .par_chunks(PAR_CHUNK)
                .map(|ch| {
                    let mut c = vec![[0.0f64; ALPHA_CARD]; l];
                    let mut g = vec![0.0f64; l];
                    let mut tw = 0.0f64;
                    with_batch_work(|tbw| {
                        refine_chunk_into(
                            ch, &cur_prof, l, open_raw, ext_raw, band, tbw, &mut c, &mut g, &mut tw,
                        );
                    });
                    (c, g, tw)
                })
                .collect();
            for (c, g, tw) in partials {
                total_w += tw;
                for j in 0..l {
                    for a in 0..ALPHA_CARD {
                        counts[j][a] += c[j][a];
                    }
                    gaps[j] += g[j];
                }
            }
        } else {
            with_batch_work(|bw| {
                refine_chunk_into(
                    &valid,
                    &cur_prof,
                    l,
                    open_raw,
                    ext_raw,
                    band,
                    bw,
                    &mut counts,
                    &mut gaps,
                    &mut total_w,
                );
            });
        }
        cur_prof = Profile::from_counts(&counts, &gaps, total_w);
    }

    Some((p0, cur_prof))
}

/// 预计算的固定时间格不对齐对照量（供同一剖面下标准+3组参数对齐共享，避免重复计算 4 遍）。
#[derive(Clone, Copy)]
pub struct UgPrecomp {
    pub ug_norm: f64,
    pub ug_c40_dev: f64,
    pub active_cnt: f64,
    pub tot_vol: f64,
}

#[inline]
pub fn precompute_ug(seq: &[u8], vols: &[f64], p0: &Profile) -> UgPrecomp {
    let l = seq.len();
    let lf = l as f64;
    let norm_denom = MAX_SYM_SCORE * (SCALE as f64) * lf;
    const INV_MS: f64 = 1.0 / (MAX_SYM_SCORE * SCALE as f64);

    let mut ug_score_scaled = 0i64;
    let (mut ug_c40_dev_sum, mut ug_c40_n) = (0.0f64, 0.0f64);
    let mut active_cnt = 0.0f64;
    for j in 0..l {
        let x = seq[j] as usize;
        if x != 0 {
            active_cnt += 1.0;
        }
        let s0 = p0.pssm[j][x];
        ug_score_scaled += s0 as i64;
        if (p0.zone[j] & ZONE_CONS40) != 0 {
            let dev = (p0.max_pssm[j] - s0) as f64 * INV_MS;
            ug_c40_dev_sum += dev;
            ug_c40_n += 1.0;
        }
    }
    let ug_c40_dev = if ug_c40_n > 0.0 {
        ug_c40_dev_sum / ug_c40_n
    } else {
        f64::NAN
    };
    let tot_vol: f64 = vols.iter().sum();
    UgPrecomp {
        ug_norm: (ug_score_scaled as f64) / norm_denom,
        ug_c40_dev,
        active_cnt,
        tot_vol,
    }
}

/// 从个股序列对精炼剖面 P* 的比对路径中提取 16 个核心统计量（复用预计算 `ug`）。
pub fn extract_core_16_with_ug(
    seq: &[u8],
    vols: &[f64],
    ug: &UgPrecomp,
    p_star: &Profile,
    aln_score_scaled: i32,
    ops: &[u8],
    out: &mut [f32; N_CORE_FEATS],
) {
    let l = seq.len();
    let lf = l as f64;
    let norm_denom = MAX_SYM_SCORE * (SCALE as f64) * lf;
    const INV_MS: f64 = 1.0 / (MAX_SYM_SCORE * SCALE as f64);

    let (mut i, mut j) = (0usize, 0usize);
    let (mut c20_dev_s, mut c20_rev_s, mut c20_n) = (0.0f64, 0.0f64, 0.0f64);
    let (mut c40_dev_s, mut c40_rev_s, mut c40_n) = (0.0f64, 0.0f64, 0.0f64);
    let (mut c40_fit_s, mut v40_fit_s, mut v40_lead_s, mut v40_n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut lag_s, mut lag_s2, mut lag_n) = (0.0f64, 0.0f64, 0.0f64);
    let (mut lag_c20_s, mut lag_c20_n) = (0.0f64, 0.0f64);
    let (mut priv_ins_n, mut priv_ins_v) = (0.0f64, 0.0f64);
    let mut comm_del_n = 0.0f64;

    for &op in ops {
        match op {
            OP_D => {
                let x = seq[i] as usize;
                let z = p_star.zone[j];
                let s_val = p_star.pssm[j][x];
                let dev = (p_star.max_pssm[j] - s_val) as f64 * INV_MS;
                let fit = s_val as f64 * INV_MS;

                let dom = p_star.dom_polar[j];
                let is_rev = if x != 0 && (dom == 0 || dom == 2) {
                    let ax = ((x - 1) / 3) as u8;
                    (dom == 0 && ax == 2) || (dom == 2 && ax == 0)
                } else {
                    false
                };

                let lag = (i as f64 - j as f64) / lf;
                if x != 0 {
                    lag_s += lag;
                    lag_s2 += lag * lag;
                    lag_n += 1.0;
                }

                if (z & ZONE_CONS40) != 0 {
                    c40_dev_s += dev;
                    if is_rev {
                        c40_rev_s += 1.0;
                    }
                    c40_fit_s += fit;
                    c40_n += 1.0;
                    if x == 0 {
                        comm_del_n += 1.0;
                    }
                }
                if z == ZONE_CONS20 {
                    c20_dev_s += dev;
                    if is_rev {
                        c20_rev_s += 1.0;
                    }
                    c20_n += 1.0;
                    if x != 0 {
                        lag_c20_s += lag;
                        lag_c20_n += 1.0;
                    }
                }
                if (z & ZONE_VAR40) != 0 {
                    v40_fit_s += fit;
                    if x != 0 && ((x - 1) / 3) == 0 {
                        let strength = (((x - 1) % 3) + 1) as f64 / 3.0;
                        v40_lead_s += strength;
                    }
                    v40_n += 1.0;
                }
                i += 1;
                j += 1;
            }
            OP_X => {
                if seq[i] != 0 {
                    priv_ins_n += 1.0;
                    priv_ins_v += vols[i];
                }
                i += 1;
            }
            _ => {
                let z = p_star.zone[j];
                let gap_dev = (p_star.max_pssm[j] - p_star.pssm[j][0]) as f64 * INV_MS;
                if (z & ZONE_CONS40) != 0 {
                    c40_dev_s += gap_dev;
                    c40_fit_s -= 0.5;
                    c40_n += 1.0;
                    comm_del_n += 1.0;
                }
                if z == ZONE_CONS20 {
                    c20_dev_s += gap_dev;
                    c20_n += 1.0;
                }
                if (z & ZONE_VAR40) != 0 {
                    v40_fit_s -= 0.5;
                    v40_n += 1.0;
                }
                j += 1;
            }
        }
    }

    let c20_dev = if c20_n > 0.0 {
        c20_dev_s / c20_n
    } else {
        f64::NAN
    };
    let c40_dev = if c40_n > 0.0 {
        c40_dev_s / c40_n
    } else {
        f64::NAN
    };
    out[0] = c20_dev as f32;
    out[1] = c40_dev as f32;
    out[2] = if c20_n > 0.0 {
        (c20_rev_s / c20_n) as f32
    } else {
        f32::NAN
    };
    out[3] = if c40_n > 0.0 {
        (c40_rev_s / c40_n) as f32
    } else {
        f32::NAN
    };
    out[4] = if v40_n > 0.0 {
        (v40_lead_s / v40_n) as f32
    } else {
        f32::NAN
    };
    out[5] = if c40_n > 0.0 && v40_n > 0.0 {
        (c40_fit_s / c40_n - v40_fit_s / v40_n) as f32
    } else {
        f32::NAN
    };

    if lag_n >= 3.0 {
        let lm = lag_s / lag_n;
        let lvar = (lag_s2 / lag_n - lm * lm).max(0.0);
        out[6] = lm as f32;
        out[8] = lvar.sqrt() as f32;
    } else {
        out[6] = f32::NAN;
        out[8] = f32::NAN;
    }
    out[7] = if lag_c20_n >= 1.0 {
        (lag_c20_s / lag_c20_n) as f32
    } else {
        out[6]
    };

    out[9] = if ug.active_cnt > 0.0 {
        (priv_ins_n / ug.active_cnt) as f32
    } else {
        f32::NAN
    };
    out[10] = if ug.tot_vol > 0.0 {
        (priv_ins_v / ug.tot_vol) as f32
    } else {
        0.0
    };
    out[11] = if c40_n > 0.0 {
        (comm_del_n / c40_n) as f32
    } else {
        f32::NAN
    };

    let aln_norm = (aln_score_scaled as f64) / norm_denom;
    out[12] = aln_norm as f32;
    out[13] = ug.ug_c40_dev as f32;
    out[14] = (aln_norm - ug.ug_norm) as f32;
    out[15] = (ug.ug_c40_dev - c40_dev) as f32;
}

/// 行业多参数对齐（strict / narrow / wide）专用精简提取：仅计算 PARAM_SUB6 的 6 个特征并复用预计算 ug。
#[inline]
pub fn extract_param_sub6_with_ug(
    seq: &[u8],
    ug: &UgPrecomp,
    p_star: &Profile,
    aln_score_scaled: i32,
    ops: &[u8],
    out: &mut [f32; 6],
) {
    let l = seq.len();
    let lf = l as f64;
    let norm_denom = MAX_SYM_SCORE * (SCALE as f64) * lf;
    const INV_MS: f64 = 1.0 / (MAX_SYM_SCORE * SCALE as f64);

    let (mut i, mut j) = (0usize, 0usize);
    let (mut c20_dev_s, mut c20_rev_s, mut c20_n) = (0.0f64, 0.0f64, 0.0f64);
    let (mut c40_dev_s, mut c40_n) = (0.0f64, 0.0f64);
    let (mut lag_s, mut lag_n) = (0.0f64, 0.0f64);
    let mut priv_ins_n = 0.0f64;

    for &op in ops {
        match op {
            OP_D => {
                let x = seq[i] as usize;
                let z = p_star.zone[j];
                if x != 0 {
                    lag_s += (i as f64 - j as f64) / lf;
                    lag_n += 1.0;
                }
                if (z & ZONE_CONS40) != 0 {
                    let s_val = p_star.pssm[j][x];
                    let dev = (p_star.max_pssm[j] - s_val) as f64 * INV_MS;
                    c40_dev_s += dev;
                    c40_n += 1.0;
                    if z == ZONE_CONS20 {
                        c20_dev_s += dev;
                        let dom = p_star.dom_polar[j];
                        if x != 0 && (dom == 0 || dom == 2) {
                            let ax = ((x - 1) / 3) as u8;
                            if (dom == 0 && ax == 2) || (dom == 2 && ax == 0) {
                                c20_rev_s += 1.0;
                            }
                        }
                        c20_n += 1.0;
                    }
                }
                i += 1;
                j += 1;
            }
            OP_X => {
                if seq[i] != 0 {
                    priv_ins_n += 1.0;
                }
                i += 1;
            }
            _ => {
                let z = p_star.zone[j];
                if (z & ZONE_CONS40) != 0 {
                    let gap_dev = (p_star.max_pssm[j] - p_star.pssm[j][0]) as f64 * INV_MS;
                    c40_dev_s += gap_dev;
                    c40_n += 1.0;
                    if z == ZONE_CONS20 {
                        c20_dev_s += gap_dev;
                        c20_n += 1.0;
                    }
                }
                j += 1;
            }
        }
    }

    out[0] = if c20_n > 0.0 {
        (c20_dev_s / c20_n) as f32
    } else {
        f32::NAN
    };
    out[1] = if c40_n > 0.0 {
        (c40_dev_s / c40_n) as f32
    } else {
        f32::NAN
    };
    out[2] = if c20_n > 0.0 {
        (c20_rev_s / c20_n) as f32
    } else {
        f32::NAN
    };
    out[3] = if lag_n >= 3.0 {
        (lag_s / lag_n) as f32
    } else {
        f32::NAN
    };
    out[4] = if ug.active_cnt > 0.0 {
        (priv_ins_n / ug.active_cnt) as f32
    } else {
        f32::NAN
    };
    let aln_norm = (aln_score_scaled as f64) / norm_denom;
    out[5] = (aln_norm - ug.ug_norm) as f32;
}
