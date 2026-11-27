//! 16 股 × 4/3 档 κ 并行 AVX-512VL (16×i16) + 标量回退带状仿射空位 Kimura 动态规划引擎与特征提取器。
//!
//! 对同一对序列 `(A, B)` 一次性并行求解 4 档（或 d1_ 专用 3 档）转换/颠换惩罚梯度 `κ ∈ {1, 2, 4, 8}`：
//! - 相同非静默字母：`+16`
//! - 转换（同阵营环内不同档位替换）：`[-4, +4, +9, +12]`（相对匹配的损失 Δ_Ti = [20, 12, 7, 4]）
//! - 颠换（跨阵营环多空叛变替换）：`[-4, -8, -12, -16]`（相对匹配的损失 Δ_Tv = [20, 24, 28, 32]）
//!   损失比 Δ_Tv / Δ_Ti 精确等于 `[1, 2, 4, 8]`！
//! - 静默对静默：`+3`；静默对非静默：`-6`
//! - 仿射空位罚分：`open = 12`, `ext = 4`

pub const MAX_SYM: usize = 13; // 0..=12
pub const OP_D: u8 = 0; // 对齐替换/匹配 (i++, j++)
pub const OP_X: u8 = 1; // A 插入 (i++)
pub const OP_Y: u8 = 2; // B 缺失 (j++)

const NEG_INF: i32 = -500_000_000;
const GAP_OPEN: i32 = 12;
const GAP_EXT: i32 = 4;
const S_MATCH: i32 = 16;
const S_TI: [i32; 4] = [-4, 4, 9, 12];
const S_TV: [i32; 4] = [-4, -8, -12, -16];
const S_SILENT_BOTH: i32 = 3;
const S_SILENT_ONE: i32 = -6;

pub const N_UNIT_FEATS: usize = 56;
pub const KAPPA_TAGS: [&str; 4] = ["k1", "k2", "k4", "k8"];
pub const CORE10_NAMES: [&str; 10] = [
    "score_ex",
    "ti_rate",
    "tv_rate",
    "titv_adj",
    "k2p_dist",
    "ti_up_dn",
    "tv_asym",
    "dnds_omega",
    "vw_titv",
    "gap_rate",
];
pub const EXTRA16_NAMES: [&str; 16] = [
    "k4_titv_raw",
    "k4_mismatch_tot",
    "k4_bull_ti_up",
    "k4_bear_ti_up",
    "k4_ds_excess",
    "k4_dn_excess",
    "k4_hipx_tv_burst",
    "k4_hivol_tv_burst",
    "k4_ti_cluster",
    "k4_tv_isol",
    "ksens_path_shift",
    "ksens_tv_drop",
    "ksens_ti_gain",
    "ksens_gap_slope",
    "ksens_lag_shift",
    "dp_titv_gain",
];

pub fn unit_feat_names() -> Vec<String> {
    let mut v = Vec::with_capacity(N_UNIT_FEATS);
    for kt in &KAPPA_TAGS {
        for cn in &CORE10_NAMES {
            v.push(format!("{kt}_{cn}"));
        }
    }
    for en in &EXTRA16_NAMES {
        v.push((*en).to_string());
    }
    debug_assert_eq!(v.len(), N_UNIT_FEATS);
    v
}

/// 突变配对类别编码（预计算查表，内层 O(1) 无分支）
pub const REL_SILENT: u8 = 0;
pub const REL_ID: u8 = 1;
pub const REL_TI_BULL_UP: u8 = 2;
pub const REL_TI_BULL_DN: u8 = 3;
pub const REL_TI_BEAR_UP: u8 = 4;
pub const REL_TI_BEAR_DN: u8 = 5;
pub const REL_TV_B2S: u8 = 6; // B 为多头(0环) -> A 叛变为卖方(1环)：多翻空颠换
pub const REL_TV_S2B: u8 = 7; // B 为空头(1环) -> A 反转为买方(0环)：空翻多颠换

#[derive(Clone)]
pub struct AlphaSpec {
    pub k: usize, // 8 或 12
    pub rel: [[u8; MAX_SYM]; MAX_SYM],
    pub scores: [[[i32; 4]; MAX_SYM]; MAX_SYM],
}

impl AlphaSpec {
    pub fn new(k: usize) -> Self {
        let half = k / 2;
        let mut rel = [[REL_SILENT; MAX_SYM]; MAX_SYM];
        let mut scores = [[[0i32; 4]; MAX_SYM]; MAX_SYM];
        for x in 0..=k {
            for y in 0..=k {
                if x == 0 && y == 0 {
                    scores[x][y] = [S_SILENT_BOTH; 4];
                    rel[x][y] = REL_SILENT;
                } else if x == 0 || y == 0 {
                    scores[x][y] = [S_SILENT_ONE; 4];
                    rel[x][y] = REL_SILENT;
                } else if x == y {
                    scores[x][y] = [S_MATCH; 4];
                    rel[x][y] = REL_ID;
                } else {
                    let rx = (x - 1) / half; // 0=多/正环, 1=空/逆环
                    let ry = (y - 1) / half;
                    let kx = (x - 1) % half;
                    let ky = (y - 1) % half;
                    if rx == ry {
                        scores[x][y] = S_TI;
                        rel[x][y] = if rx == 0 {
                            if kx > ky {
                                REL_TI_BULL_UP
                            } else {
                                REL_TI_BULL_DN
                            }
                        } else if kx > ky {
                            REL_TI_BEAR_UP
                        } else {
                            REL_TI_BEAR_DN
                        };
                    } else {
                        scores[x][y] = S_TV;
                        // y 是前态/基准(B), x 是后态/当前(A)
                        rel[x][y] = if ry == 0 { REL_TV_B2S } else { REL_TV_S2B };
                    }
                }
            }
        }
        Self { k, rel, scores }
    }
}

#[derive(Default)]
pub struct DpScratch {
    h_prev: Vec<[i32; 4]>,
    h_cur: Vec<[i32; 4]>,
    x_prev: Vec<[i32; 4]>,
    x_cur: Vec<[i32; 4]>,
    tr: Vec<[u8; 4]>,
    pub ops: [Vec<u8>; 4],
}

#[inline]
fn center(i: usize, n: usize, m: usize) -> usize {
    if n == m || n == 0 {
        i.min(m)
    } else {
        ((i as u64 * m as u64) / (n as u64)) as usize
    }
}

/// 4 车道标量对照版带状全局仿射空位对齐（同时求 κ = 1, 2, 4, 8 的最优得分与路径）
pub fn align_kimura_k4(
    a: &[u8],
    b: &[u8],
    spec: &AlphaSpec,
    band: usize,
    ws: &mut DpScratch,
) -> [i32; 4] {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        for k in 0..4 {
            ws.ops[k].clear();
        }
        return [0; 4];
    }
    let width = 2 * band + 1;
    let row_len = width + 2;
    for buf in [&mut ws.h_prev, &mut ws.h_cur, &mut ws.x_prev, &mut ws.x_cur] {
        buf.clear();
        buf.resize(row_len, [NEG_INF; 4]);
    }
    ws.tr.clear();
    ws.tr.resize((n + 1) * width, [0u8; 4]);

    ws.h_prev[band + 1] = [0; 4];
    let j0_end = band.min(m) + 1;
    for j in 1..j0_end {
        let p = band + 1 + j;
        let v = -(GAP_OPEN + (j as i32 - 1) * GAP_EXT);
        ws.h_prev[p] = [v; 4];
        let tb = 3u8 | if j > 1 { 8u8 } else { 0u8 };
        ws.tr[p - 1] = [tb; 4];
    }

    let neg4 = [NEG_INF; 4];
    for i in 1..(n + 1) {
        let base = i * width;
        let ci = center(i, n, m);
        let cp = center(i - 1, n, m);
        let d = ci - cp;
        let mut y_left = neg4;
        ws.h_cur.fill(neg4);
        ws.x_cur.fill(neg4);

        let jlo = ci.saturating_sub(band);
        let jhi_excl = m.min(ci + band) + 1;
        let s_row = &spec.scores[a[i - 1] as usize];

        for j in jlo..jhi_excl {
            let p = j + band + 1 - ci;
            if j == 0 {
                let v = -(GAP_OPEN + (i as i32 - 1) * GAP_EXT);
                ws.h_cur[p] = [v; 4];
                ws.x_cur[p] = [v; 4];
                let tb = 2u8 | if i > 1 { 4u8 } else { 0u8 };
                ws.tr[base + p - 1] = [tb; 4];
                continue;
            }
            let pu = p + d;
            let (hu, xu) = if pu <= width {
                (ws.h_prev[pu], ws.x_prev[pu])
            } else {
                (neg4, neg4)
            };
            let pd = p + d - 1;
            let hd = if pd <= width { ws.h_prev[pd] } else { neg4 };
            let hl = ws.h_cur[p - 1];
            let sub = s_row[b[j - 1] as usize];

            let mut hn = [0i32; 4];
            let mut xn = [0i32; 4];
            let mut trn = [0u8; 4];
            for k in 0..4 {
                let x1 = hu[k] - GAP_OPEN;
                let x2 = xu[k] - GAP_EXT;
                let xc = x2 > x1;
                let xv = if xc { x2 } else { x1 };

                let y1 = hl[k] - GAP_OPEN;
                let y2 = y_left[k] - GAP_EXT;
                let yc = y2 > y1;
                let yv = if yc { y2 } else { y1 };

                let dd = hd[k] + sub[k];
                let (h, op) = if dd >= xv && dd >= yv {
                    (dd, 1u8)
                } else if xv >= yv {
                    (xv, 2u8)
                } else {
                    (yv, 3u8)
                };
                hn[k] = h;
                xn[k] = xv;
                y_left[k] = yv;
                trn[k] = op | (if xc { 4u8 } else { 0u8 }) | (if yc { 8u8 } else { 0u8 });
            }
            ws.h_cur[p] = hn;
            ws.x_cur[p] = xn;
            ws.tr[base + p - 1] = trn;
        }
        std::mem::swap(&mut ws.h_prev, &mut ws.h_cur);
        std::mem::swap(&mut ws.x_prev, &mut ws.x_cur);
    }

    let end_p = m + band + 1 - center(n, n, m);
    let scores = ws.h_prev[end_p];
    for k in 0..4 {
        ws.ops[k].clear();
        let (mut i, mut j, mut state) = (n, m, 0u8);
        while i > 0 || j > 0 {
            let p = j + band + 1 - center(i, n, m);
            let t = ws.tr[i * width + p - 1][k];
            match state {
                0 => match t & 3 {
                    1 => {
                        ws.ops[k].push(OP_D);
                        i -= 1;
                        j -= 1;
                    }
                    2 => {
                        ws.ops[k].push(OP_X);
                        state = if t & 4 != 0 { 1 } else { 0 };
                        i -= 1;
                    }
                    3 => {
                        ws.ops[k].push(OP_Y);
                        state = if t & 8 != 0 { 2 } else { 0 };
                        j -= 1;
                    }
                    _ => break,
                },
                1 => {
                    ws.ops[k].push(OP_X);
                    state = if t & 4 != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    ws.ops[k].push(OP_Y);
                    state = if t & 8 != 0 { 2 } else { 0 };
                    j -= 1;
                }
            }
        }
        ws.ops[k].reverse();
    }
    scores
}

/// 解析背景期望：由两序列实际非静默字母分布与“密码子-价格跳档表型”联合分布精确给出（O(K^2)，零打乱模拟）
#[derive(Clone, Copy, Default)]
pub struct NullExpect {
    pub e_score_per_step: [f64; 4],
    pub e_ti: f64,
    pub e_tv: f64,
    pub e_ti_up: f64,
    pub e_ti_dn: f64,
    pub e_tv_b2s: f64,
    pub e_tv_s2b: f64,
    pub e_syn: f64,
    pub e_nonsyn: f64,
    pub valid: bool,
}

pub fn analytic_null_expect(
    a: &[u8],
    pa: &[u8],
    b: &[u8],
    pb: &[u8],
    spec: &AlphaSpec,
) -> NullExpect {
    let mut out = NullExpect::default();
    let k = spec.k;
    let mut ca = [0u32; MAX_SYM];
    let mut cb = [0u32; MAX_SYM];
    let mut cap = [[0u32; 4]; MAX_SYM];
    let mut cbp = [[0u32; 4]; MAX_SYM];
    let (mut na, mut nb, mut nap, mut nbp) = (0u32, 0u32, 0u32, 0u32);

    for idx in 0..a.len() {
        let x = a[idx] as usize;
        ca[x] += 1;
        if x > 0 {
            na += 1;
            let p = pa[idx] as usize;
            if p >= 1 && p <= 3 {
                cap[x][p] += 1;
                nap += 1;
            }
        }
    }
    for idx in 0..b.len() {
        let y = b[idx] as usize;
        cb[y] += 1;
        if y > 0 {
            nb += 1;
            let q = pb[idx] as usize;
            if q >= 1 && q <= 3 {
                cbp[y][q] += 1;
                nbp += 1;
            }
        }
    }
    if na < 8 || nb < 8 {
        return out;
    }

    let tot_all = (a.len() * b.len()) as f64;
    for x in 0..(k + 1) {
        let cax = ca[x] as f64;
        for y in 0..(k + 1) {
            let w_all = cax * (cb[y] as f64) / tot_all;
            for ki in 0..4 {
                out.e_score_per_step[ki] += w_all * (spec.scores[x][y][ki] as f64);
            }
        }
    }

    let denom_nz = (na as f64) * (nb as f64);
    for x in 1..(k + 1) {
        let cax = ca[x] as f64;
        for y in 1..(k + 1) {
            let pxy = (cax * (cb[y] as f64)) / denom_nz;
            match spec.rel[x][y] {
                REL_TI_BULL_UP | REL_TI_BEAR_UP => {
                    out.e_ti += pxy;
                    out.e_ti_up += pxy;
                }
                REL_TI_BULL_DN | REL_TI_BEAR_DN => {
                    out.e_ti += pxy;
                    out.e_ti_dn += pxy;
                }
                REL_TV_B2S => {
                    out.e_tv += pxy;
                    out.e_tv_b2s += pxy;
                }
                REL_TV_S2B => {
                    out.e_tv += pxy;
                    out.e_tv_s2b += pxy;
                }
                _ => {}
            }
        }
    }

    if nap >= 8 && nbp >= 8 {
        let denom_p = (nap as f64) * (nbp as f64);
        for x in 1..(k + 1) {
            for y in 1..(k + 1) {
                if x == y {
                    continue;
                }
                for p in 1..4 {
                    let cap_xp = cap[x][p] as f64;
                    for q in 1..4 {
                        let w = (cap_xp * (cbp[y][q] as f64)) / denom_p;
                        if p == q {
                            out.e_syn += w;
                        } else {
                            out.e_nonsyn += w;
                        }
                    }
                }
            }
        }
    }
    out.valid = true;
    out
}

#[derive(Default, Clone, Copy)]
pub struct PathCounts {
    pub score_sum: f64,
    pub e_score_sum: f64,
    pub n_ref_len: f64,
    pub gap_steps: f64,
    pub total_steps: f64,
    pub pairs: f64,
    pub id: f64,
    pub ti_bull_up: f64,
    pub ti_bull_dn: f64,
    pub ti_bear_up: f64,
    pub ti_bear_dn: f64,
    pub tv_b2s: f64,
    pub tv_s2b: f64,
    pub syn: f64,
    pub nonsyn: f64,
    pub pheno_pairs: f64,
    pub vw_ti: f64,
    pub vw_tv: f64,
    pub vw_tot: f64,
    pub lag_sum: f64,
    pub lag_n: f64,
    // 局部爆发与簇结构（主要供 k4 使用）
    pub hipx_tv: f64,
    pub hipx_n: f64,
    pub lopx_tv: f64,
    pub lopx_n: f64,
    pub hivol_tv: f64,
    pub hivol_n: f64,
    pub lovol_tv: f64,
    pub lovol_n: f64,
    pub ti_run_sum: f64,
    pub ti_run_cnt: f64,
    pub tv_isolated: f64,
}

#[allow(dead_code, clippy::too_many_arguments)]
pub fn accumulate_path_counts(
    a: &[u8],
    pa: &[u8],
    va: &[f64],
    hipx_a: &[u8],
    hivol_a: &[u8],
    b: &[u8],
    pb: &[u8],
    vb: &[f64],
    ops: &[u8],
    score: i32,
    e_step: f64,
    spec: &AlphaSpec,
    acc: &mut PathCounts,
) {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return;
    }
    let nf = n as f64;
    let mf = m as f64;
    acc.score_sum += score as f64;
    acc.e_score_sum += e_step * (n.min(m) as f64);
    acc.n_ref_len += nf;
    acc.total_steps += ops.len() as f64;

    let (mut i, mut j) = (0usize, 0usize);
    let mut cur_non_tv_run = 0.0f64;
    let mut prev_is_tv = false;
    let mut prev_prev_is_tv = false;
    let mut seen_nz = 0usize;

    for &op in ops {
        match op {
            OP_D => {
                let x = a[i] as usize;
                let y = b[j] as usize;
                if x > 0 && y > 0 {
                    acc.pairs += 1.0;
                    let w = 0.5 * (va[i] + vb[j]);
                    acc.vw_tot += w;
                    let lag = (i as f64) / nf - (j as f64) / mf;
                    acc.lag_sum += lag;
                    acc.lag_n += 1.0;

                    let r = spec.rel[x][y];
                    let is_tv = matches!(r, REL_TV_B2S | REL_TV_S2B);
                    match r {
                        REL_ID => acc.id += 1.0,
                        REL_TI_BULL_UP => {
                            acc.ti_bull_up += 1.0;
                            acc.vw_ti += w;
                        }
                        REL_TI_BULL_DN => {
                            acc.ti_bull_dn += 1.0;
                            acc.vw_ti += w;
                        }
                        REL_TI_BEAR_UP => {
                            acc.ti_bear_up += 1.0;
                            acc.vw_ti += w;
                        }
                        REL_TI_BEAR_DN => {
                            acc.ti_bear_dn += 1.0;
                            acc.vw_ti += w;
                        }
                        REL_TV_B2S => {
                            acc.tv_b2s += 1.0;
                            acc.vw_tv += w;
                        }
                        REL_TV_S2B => {
                            acc.tv_s2b += 1.0;
                            acc.vw_tv += w;
                        }
                        _ => {}
                    }

                    let (px, py) = (pa[i], pb[j]);
                    if px >= 1 && px <= 3 && py >= 1 && py <= 3 {
                        acc.pheno_pairs += 1.0;
                        if x != y {
                            if px == py {
                                acc.syn += 1.0;
                            } else {
                                acc.nonsyn += 1.0;
                            }
                        }
                    }

                    let tv_val = if is_tv { 1.0 } else { 0.0 };
                    if hipx_a[i] != 0 {
                        acc.hipx_tv += tv_val;
                        acc.hipx_n += 1.0;
                    } else {
                        acc.lopx_tv += tv_val;
                        acc.lopx_n += 1.0;
                    }
                    if hivol_a[i] != 0 {
                        acc.hivol_tv += tv_val;
                        acc.hivol_n += 1.0;
                    } else {
                        acc.lovol_tv += tv_val;
                        acc.lovol_n += 1.0;
                    }

                    if !is_tv {
                        cur_non_tv_run += 1.0;
                    } else if cur_non_tv_run > 0.0 {
                        acc.ti_run_sum += cur_non_tv_run;
                        acc.ti_run_cnt += 1.0;
                        cur_non_tv_run = 0.0;
                    }
                    if seen_nz >= 1 && prev_is_tv && !prev_prev_is_tv && !is_tv {
                        acc.tv_isolated += 1.0;
                    }
                    prev_prev_is_tv = prev_is_tv;
                    prev_is_tv = is_tv;
                    seen_nz += 1;
                }
                i += 1;
                j += 1;
            }
            OP_X => {
                acc.gap_steps += 1.0;
                i += 1;
            }
            _ => {
                acc.gap_steps += 1.0;
                j += 1;
            }
        }
    }
    if cur_non_tv_run > 0.0 {
        acc.ti_run_sum += cur_non_tv_run;
        acc.ti_run_cnt += 1.0;
    }
    if seen_nz >= 1 && prev_is_tv && !prev_prev_is_tv {
        acc.tv_isolated += 1.0;
    }
}

/// 线性双指针计算两条对齐路径（如 κ=1 与 κ=8）的配对集合 (i, j) 重合与剧变度（零堆分配）
pub fn path_pair_intersection_union(ops1: &[u8], ops8: &[u8]) -> (usize, usize) {
    let (mut p1, mut i1, mut j1) = (0usize, 0usize, 0usize);
    let (mut p8, mut i8, mut j8) = (0usize, 0usize, 0usize);

    let next_d = |ops: &[u8], p: &mut usize, i: &mut usize, j: &mut usize| -> Option<(usize, usize)> {
        while *p < ops.len() {
            let op = ops[*p];
            *p += 1;
            match op {
                OP_D => {
                    let pair = (*i, *j);
                    *i += 1;
                    *j += 1;
                    return Some(pair);
                }
                OP_X => *i += 1,
                _ => *j += 1,
            }
        }
        None
    };

    let mut cur1 = next_d(ops1, &mut p1, &mut i1, &mut j1);
    let mut cur8 = next_d(ops8, &mut p8, &mut i8, &mut j8);
    let (mut inter, mut n1, mut n8) = (0usize, 0usize, 0usize);
    while let (Some(a), Some(b)) = (cur1, cur8) {
        if a == b {
            inter += 1;
            n1 += 1;
            n8 += 1;
            cur1 = next_d(ops1, &mut p1, &mut i1, &mut j1);
            cur8 = next_d(ops8, &mut p8, &mut i8, &mut j8);
        } else if a < b {
            n1 += 1;
            cur1 = next_d(ops1, &mut p1, &mut i1, &mut j1);
        } else {
            n8 += 1;
            cur8 = next_d(ops8, &mut p8, &mut i8, &mut j8);
        }
    }
    while cur1.is_some() {
        n1 += 1;
        cur1 = next_d(ops1, &mut p1, &mut i1, &mut j1);
    }
    while cur8.is_some() {
        n8 += 1;
        cur8 = next_d(ops8, &mut p8, &mut i8, &mut j8);
    }
    let union = n1 + n8 - inter;
    (inter, union)
}

/// 固定时刻无错位对照（按相对位置线性映射 j = i*m/n，用于计算动态规划弹性对齐增益）
pub fn ungapped_titv_adj(a: &[u8], b: &[u8], spec: &AlphaSpec, ne: &NullExpect) -> f64 {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 || !ne.valid {
        return f64::NAN;
    }
    let (mut pairs, mut ti, mut tv) = (0.0f64, 0.0f64, 0.0f64);
    if n == m {
        for i in 0..n {
            let (x, y) = (a[i] as usize, b[i] as usize);
            if x > 0 && y > 0 {
                pairs += 1.0;
                match spec.rel[x][y] {
                    REL_TI_BULL_UP | REL_TI_BULL_DN | REL_TI_BEAR_UP | REL_TI_BEAR_DN => ti += 1.0,
                    REL_TV_B2S | REL_TV_S2B => tv += 1.0,
                    _ => {}
                }
            }
        }
    } else {
        for i in 0..n {
            let j = ((i * m) / n).min(m - 1);
            let (x, y) = (a[i] as usize, b[j] as usize);
            if x > 0 && y > 0 {
                pairs += 1.0;
                match spec.rel[x][y] {
                    REL_TI_BULL_UP | REL_TI_BULL_DN | REL_TI_BEAR_UP | REL_TI_BEAR_DN => ti += 1.0,
                    REL_TV_B2S | REL_TV_S2B => tv += 1.0,
                    _ => {}
                }
            }
        }
    }
    if pairs < 8.0 {
        return f64::NAN;
    }
    let eps = 0.005;
    let p_ti = ti / pairs;
    let p_tv = tv / pairs;
    let r_ti = (p_ti + eps) / (ne.e_ti + eps);
    let r_tv = (p_tv + eps) / (ne.e_tv + eps);
    (r_ti / r_tv).ln()
}

pub fn finalize_unit_features(
    pcs: &[PathCounts; 4],
    ne: &NullExpect,
    inter_k1_k8: usize,
    union_k1_k8: usize,
    ug_titv: f64,
    out: &mut [f32],
) {
    out.fill(f32::NAN);
    if !ne.valid || pcs[2].pairs < 8.0 {
        return;
    }
    let eps = 0.005f64;

    let mut k_titv_adj = [f64::NAN; 4];
    let mut k_ti_rate = [f64::NAN; 4];
    let mut k_tv_rate = [f64::NAN; 4];
    let mut k_gap_rate = [f64::NAN; 4];
    let mut k_lag_mean = [0.0f64; 4];

    for ki in 0..4 {
        let pc = &pcs[ki];
        if pc.pairs < 8.0 || pc.n_ref_len <= 0.0 {
            continue;
        }
        let base = ki * 10;
        let ti = pc.ti_bull_up + pc.ti_bull_dn + pc.ti_bear_up + pc.ti_bear_dn;
        let tv = pc.tv_b2s + pc.tv_s2b;
        let p_ti = ti / pc.pairs;
        let p_tv = tv / pc.pairs;

        // 0: score_ex
        out[base] = ((pc.score_sum - pc.e_score_sum) / (16.0 * pc.n_ref_len)) as f32;
        // 1: ti_rate, 2: tv_rate
        out[base + 1] = p_ti as f32;
        out[base + 2] = p_tv as f32;
        // 3: titv_adj (扣解析随机频率期望的对数转换/颠换优势比)
        let r_ti = (p_ti + eps) / (ne.e_ti + eps);
        let r_tv = (p_tv + eps) / (ne.e_tv + eps);
        let titv_adj = (r_ti / r_tv).ln();
        out[base + 3] = titv_adj as f32;

        // 4: Kimura 双参数演化距离 K2P = -0.5 * ln( max(1 - 2P - Q, 0.01) * sqrt(max(1 - 2Q, 0.01)) )
        let w1 = (1.0 - 2.0 * p_ti - p_tv).max(0.01);
        let w2 = (1.0 - 2.0 * p_tv).max(0.01);
        out[base + 4] = (-0.5 * (w1 * w2.sqrt()).ln()) as f32;

        // 5: ti_up_dn (加码转换率 - 衰竭转换率，扣解析频率期望差)
        let p_up = (pc.ti_bull_up + pc.ti_bear_up) / pc.pairs;
        let p_dn = (pc.ti_bull_dn + pc.ti_bear_dn) / pc.pairs;
        out[base + 5] = ((p_up - p_dn) - (ne.e_ti_up - ne.e_ti_dn)) as f32;

        // 6: tv_asym (多翻空颠换相对空翻多颠换的不对称度，扣频率偏斜)
        let p_b2s = pc.tv_b2s / pc.pairs;
        let p_s2b = pc.tv_s2b / pc.pairs;
        let n_b2s = (p_b2s + eps) / (ne.e_tv_b2s + eps);
        let n_s2b = (p_s2b + eps) / (ne.e_tv_s2b + eps);
        out[base + 6] = ((n_b2s - n_s2b) / (n_b2s + n_s2b)) as f32;

        // 7: dnds_omega (金融版 dN/dS 价格跳档选择压力对数比)
        if pc.pheno_pairs >= 8.0 {
            let p_syn = pc.syn / pc.pheno_pairs;
            let p_non = pc.nonsyn / pc.pheno_pairs;
            let ds = (p_syn + eps) / (ne.e_syn + eps);
            let dn = (p_non + eps) / (ne.e_nonsyn + eps);
            out[base + 7] = (dn / ds).ln() as f32;
        }

        // 8: vw_titv (成交量加权净转换倾差)
        if pc.vw_tot > 0.0 {
            out[base + 8] = (((pc.vw_ti - pc.vw_tv) / pc.vw_tot) - (ne.e_ti - ne.e_tv)) as f32;
        }

        // 9: gap_rate
        let gr = if pc.total_steps > 0.0 {
            pc.gap_steps / pc.total_steps
        } else {
            0.0
        };
        out[base + 9] = gr as f32;

        k_titv_adj[ki] = titv_adj;
        k_ti_rate[ki] = p_ti;
        k_tv_rate[ki] = p_tv;
        k_gap_rate[ki] = gr;
        k_lag_mean[ki] = if pc.lag_n > 0.0 {
            pc.lag_sum / pc.lag_n
        } else {
            0.0
        };
    }

    // B 组 16 个细化拆解与 κ 敏感度特征（基于 κ=4 基准与 κ=1 vs κ=8 对比）
    let pc4 = &pcs[2];
    let ti4 = pc4.ti_bull_up + pc4.ti_bull_dn + pc4.ti_bear_up + pc4.ti_bear_dn;
    let tv4 = pc4.tv_b2s + pc4.tv_s2b;
    let p_ti4 = ti4 / pc4.pairs;
    let p_tv4 = tv4 / pc4.pairs;

    // 40: k4_titv_raw (未扣背景字母偏斜的原始转换颠换对数比)
    out[40] = ((p_ti4 + eps) / (p_tv4 + eps)).ln() as f32;
    // 41: k4_mismatch_tot (不分转换颠换的总错配率 P + Q)
    out[41] = (p_ti4 + p_tv4) as f32;
    // 42: k4_bull_ti_up (多头阵营净加码转换率)
    out[42] = ((pc4.ti_bull_up - pc4.ti_bull_dn) / pc4.pairs) as f32;
    // 43: k4_bear_ti_up (空头阵营净加码转换率)
    out[43] = ((pc4.ti_bear_up - pc4.ti_bear_dn) / pc4.pairs) as f32;
    // 44, 45: 同义静默替换超额率 & 非同义冲击替换超额率
    if pc4.pheno_pairs >= 8.0 {
        out[44] = ((pc4.syn / pc4.pheno_pairs) - ne.e_syn) as f32;
        out[45] = ((pc4.nonsyn / pc4.pheno_pairs) - ne.e_nonsyn) as f32;
    }
    // 46: 高价区局部颠换爆发度
    if pc4.hipx_n >= 3.0 && pc4.lopx_n >= 3.0 {
        out[46] = ((pc4.hipx_tv / pc4.hipx_n) - (pc4.lopx_tv / pc4.lopx_n)) as f32;
    }
    // 47: 高波动/放量区局部颠换爆发度
    if pc4.hivol_n >= 3.0 && pc4.lovol_n >= 3.0 {
        out[47] = ((pc4.hivol_tv / pc4.hivol_n) - (pc4.lovol_tv / pc4.lovol_n)) as f32;
    }
    // 48: 连续同阵营簇相对长度
    if pc4.ti_run_cnt > 0.0 && pc4.n_ref_len > 0.0 {
        out[48] = ((pc4.ti_run_sum / pc4.ti_run_cnt) / pc4.n_ref_len) as f32;
    }
    // 49: 颠换孤立度（偶发单点颠换占全部颠换比例；带平滑防 0/0）
    out[49] = ((pc4.tv_isolated + 0.5) / (tv4 + 1.0)) as f32;

    // 50..55: κ=1 -> κ=8 路径剧变敏感度与 DP 弹性增益
    if union_k1_k8 > 0 {
        out[50] = (1.0 - (inter_k1_k8 as f64) / (union_k1_k8 as f64)) as f32;
    }
    if k_tv_rate[0].is_finite() && k_tv_rate[3].is_finite() {
        out[51] = (k_tv_rate[0] - k_tv_rate[3]) as f32;
        out[52] = (k_ti_rate[3] - k_ti_rate[0]) as f32;
        out[53] = (k_gap_rate[3] - k_gap_rate[0]) as f32;
        out[54] = (k_lag_mean[3] - k_lag_mean[0]).abs() as f32;
    }
    if k_titv_adj[2].is_finite() && ug_titv.is_finite() {
        out[55] = (k_titv_adj[2] - ug_titv) as f32;
    }
}

/// 比对单对序列 (a, b) 并输出 56 个单元特征（标量对照版）
#[allow(dead_code, clippy::too_many_arguments)]
pub fn compute_pair_unit(
    a: &[u8],
    pa: &[u8],
    va: &[f64],
    hipx_a: &[u8],
    hivol_a: &[u8],
    b: &[u8],
    pb: &[u8],
    vb: &[f64],
    spec: &AlphaSpec,
    ws: &mut DpScratch,
    out: &mut [f32],
) {
    let ne = analytic_null_expect(a, pa, b, pb, spec);
    if !ne.valid {
        out.fill(f32::NAN);
        return;
    }
    let band = (a.len().max(b.len()) / 8).clamp(6, 48);
    let scores = align_kimura_k4(a, b, spec, band, ws);
    let mut pcs = [PathCounts::default(); 4];
    for ki in 0..4 {
        accumulate_path_counts(
            a,
            pa,
            va,
            hipx_a,
            hivol_a,
            b,
            pb,
            vb,
            &ws.ops[ki],
            scores[ki],
            ne.e_score_per_step[ki],
            spec,
            &mut pcs[ki],
        );
    }
    let (inter, union) = path_pair_intersection_union(&ws.ops[0], &ws.ops[3]);
    let ug_titv = ungapped_titv_adj(a, b, spec, &ne);
    finalize_unit_features(&pcs, &ne, inter, union, ug_titv, out);
}

/// 场景 4：日内相邻战术片段递进自对齐（标量对照版）
#[allow(dead_code)]
pub fn compute_adjacent_segments_unit(
    seq: &[u8],
    pheno: &[u8],
    vol: &[f64],
    hipx: &[u8],
    hivol: &[u8],
    spec: &AlphaSpec,
    ws: &mut DpScratch,
    out: &mut [f32],
) {
    let l = seq.len();
    let seg_len = if l >= 300 {
        30
    } else if l >= 180 {
        20
    } else {
        15
    };
    let n_segs = l / seg_len;
    if n_segs < 4 {
        out.fill(f32::NAN);
        return;
    }
    let a_all = &seq[seg_len..(n_segs * seg_len)];
    let pa_all = &pheno[seg_len..(n_segs * seg_len)];
    let b_all = &seq[0..((n_segs - 1) * seg_len)];
    let pb_all = &pheno[0..((n_segs - 1) * seg_len)];
    let ne = analytic_null_expect(a_all, pa_all, b_all, pb_all, spec);
    if !ne.valid {
        out.fill(f32::NAN);
        return;
    }

    let band = (seg_len / 5).clamp(3, 8);
    let mut pcs = [PathCounts::default(); 4];
    let (mut inter_tot, mut union_tot) = (0usize, 0usize);
    for s in 1..n_segs {
        let r_prev = ((s - 1) * seg_len)..(s * seg_len);
        let r_cur = (s * seg_len)..((s + 1) * seg_len);
        let scores = align_kimura_k4(&seq[r_cur.clone()], &seq[r_prev.clone()], spec, band, ws);
        for ki in 0..4 {
            accumulate_path_counts(
                &seq[r_cur.clone()],
                &pheno[r_cur.clone()],
                &vol[r_cur.clone()],
                &hipx[r_cur.clone()],
                &hivol[r_cur.clone()],
                &seq[r_prev.clone()],
                &pheno[r_prev.clone()],
                &vol[r_prev.clone()],
                &ws.ops[ki],
                scores[ki],
                ne.e_score_per_step[ki],
                spec,
                &mut pcs[ki],
            );
        }
        let (inter, union) = path_pair_intersection_union(&ws.ops[0], &ws.ops[3]);
        inter_tot += inter;
        union_tot += union;
    }
    let ug_titv = ungapped_titv_adj(a_all, b_all, spec, &ne);
    finalize_unit_features(&pcs, &ne, inter_tot, union_tot, ug_titv, out);
}

// ============================================================================
// 16 股 × 4/3 档 κ 并行 AVX-512VL (16×i16) 批量带状仿射空位 Kimura DP 引擎
// ============================================================================

const NEG_INF_16: i16 = -20_000;
const GAP_OPEN_16: i16 = 12;
const GAP_EXT_16: i16 = 4;
const S_MATCH_16: i16 = 16;
const S_TI_16: [i16; 4] = [-4, 4, 9, 12];
const S_TV_16: [i16; 4] = [-4, -8, -12, -16];
const S_SILENT_BOTH_16: i16 = 3;
const S_SILENT_ONE_16: i16 = -6;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct Lane16([i16; 16]);

impl Default for Lane16 {
    #[inline]
    fn default() -> Self {
        Self([NEG_INF_16; 16])
    }
}

pub struct BatchDpScratch {
    a_pack: Vec<[u8; 16]>,
    b_pack: Vec<[u8; 16]>,
    h_prev: [Vec<Lane16>; 4],
    h_cur: [Vec<Lane16>; 4],
    x_prev: [Vec<Lane16>; 4],
    x_cur: [Vec<Lane16>; 4],
    /// 每格 1 个 u64 存 16 只股票的 4 个 16-bit 掩码：[m_not_d, m_is_y, m_xc, m_yc]
    tr: [Vec<u64>; 4],
    ops: [Vec<u8>; 4],
}

impl Default for BatchDpScratch {
    fn default() -> Self {
        Self {
            a_pack: Vec::with_capacity(512),
            b_pack: Vec::with_capacity(512),
            h_prev: std::array::from_fn(|_| Vec::with_capacity(128)),
            h_cur: std::array::from_fn(|_| Vec::with_capacity(128)),
            x_prev: std::array::from_fn(|_| Vec::with_capacity(128)),
            x_cur: std::array::from_fn(|_| Vec::with_capacity(128)),
            tr: std::array::from_fn(|_| Vec::with_capacity(48_000)),
            ops: std::array::from_fn(|_| Vec::with_capacity(1024)),
        }
    }
}

#[inline]
fn pack_tr_masks(m_not_d: u16, m_is_y: u16, m_xc: u16, m_yc: u16) -> u64 {
    (m_not_d as u64)
        | ((m_is_y as u64) << 16)
        | ((m_xc as u64) << 32)
        | ((m_yc as u64) << 48)
}

#[inline]
fn encode_ring_lut(k: usize) -> [u8; 16] {
    let half = (k / 2) as u8;
    let mut lut = [0u8; 16];
    let mut x = 1u8;
    while (x as usize) <= k {
        lut[x as usize] = if x <= half { x } else { 0x80 | x };
        x += 1;
    }
    lut
}

fn pack_16_seqs(
    seqs: &[&[u8]],
    active_mask: u16,
    len: usize,
    lut: &[u8; 16],
    dst: &mut Vec<[u8; 16]>,
) {
    dst.clear();
    dst.resize(len, [0u8; 16]);
    for lane in 0..seqs.len() {
        if (active_mask & (1u16 << lane)) == 0 {
            continue;
        }
        let s = seqs[lane];
        for i in 0..len {
            dst[i][lane] = lut[s[i] as usize];
        }
    }
}

/// 回溯单只股票 `lane` 在某 κ 下的最优对齐操作序列（与原 `align_kimura_k4` 逐位一致）
fn traceback_lane(tr_k: &[u64], n: usize, m: usize, band: usize, lane: usize, ops: &mut Vec<u8>) {
    ops.clear();
    let width = 2 * band + 1;
    let shift_not_d = lane;
    let shift_is_y = 16 + lane;
    let shift_xc = 32 + lane;
    let shift_yc = 48 + lane;
    let (mut i, mut j, mut state) = (n, m, 0u8);
    if n == m {
        while i > 0 || j > 0 {
            let p = j + band + 1 - i;
            let packed = unsafe { *tr_k.get_unchecked(i * width + p - 1) };
            match state {
                0 => {
                    if ((packed >> shift_not_d) & 1) == 0 {
                        ops.push(OP_D);
                        i -= 1;
                        j -= 1;
                    } else if ((packed >> shift_is_y) & 1) == 0 {
                        ops.push(OP_X);
                        state = if ((packed >> shift_xc) & 1) != 0 { 1 } else { 0 };
                        i -= 1;
                    } else {
                        ops.push(OP_Y);
                        state = if ((packed >> shift_yc) & 1) != 0 { 2 } else { 0 };
                        j -= 1;
                    }
                }
                1 => {
                    ops.push(OP_X);
                    state = if ((packed >> shift_xc) & 1) != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    ops.push(OP_Y);
                    state = if ((packed >> shift_yc) & 1) != 0 { 2 } else { 0 };
                    j -= 1;
                }
            }
        }
    } else {
        while i > 0 || j > 0 {
            let p = j + band + 1 - center(i, n, m);
            let packed = unsafe { *tr_k.get_unchecked(i * width + p - 1) };
            match state {
                0 => {
                    if ((packed >> shift_not_d) & 1) == 0 {
                        ops.push(OP_D);
                        i -= 1;
                        j -= 1;
                    } else if ((packed >> shift_is_y) & 1) == 0 {
                        ops.push(OP_X);
                        state = if ((packed >> shift_xc) & 1) != 0 { 1 } else { 0 };
                        i -= 1;
                    } else {
                        ops.push(OP_Y);
                        state = if ((packed >> shift_yc) & 1) != 0 { 2 } else { 0 };
                        j -= 1;
                    }
                }
                1 => {
                    ops.push(OP_X);
                    state = if ((packed >> shift_xc) & 1) != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    ops.push(OP_Y);
                    state = if ((packed >> shift_yc) & 1) != 0 { 2 } else { 0 };
                    j -= 1;
                }
            }
        }
    }
    ops.reverse();
}

/// 16 股 × (4 或 3) κ AVX-512VL 锁步带状仿射空位 Kimura DP 核心。
/// `RUN_K2 = true` 计算全部 4 个 κ (k1, k2, k4, k8)；
/// `RUN_K2 = false` 仅计算 d1_ 所需的 3 个 κ (k1, k4, k8)，直接省掉 25% 昨日 DP。
fn align_kimura_16_core<const RUN_K2: bool>(
    n: usize,
    m: usize,
    band: usize,
    ws: &mut BatchDpScratch,
) -> [[i32; 16]; 4] {
    let mut scores_out = [[0i32; 16]; 4];
    if n == 0 || m == 0 {
        return scores_out;
    }
    let width = 2 * band + 1;
    let row_len = width + 4; // 索引 0 为左哨兵，width+1..width+3 为右哨兵（覆盖 d <= 2）
    let tr_len = (n + 1) * width;
    let neg_lane = Lane16([NEG_INF_16; 16]);

    let active_ks: &[usize] = if RUN_K2 { &[0, 1, 2, 3] } else { &[0, 2, 3] };
    for &ki in active_ks {
        ws.h_prev[ki].clear();
        ws.h_prev[ki].resize(row_len, neg_lane);
        ws.h_cur[ki].clear();
        ws.h_cur[ki].resize(row_len, neg_lane);
        ws.x_prev[ki].clear();
        ws.x_prev[ki].resize(row_len, neg_lane);
        ws.x_cur[ki].clear();
        ws.x_cur[ki].resize(row_len, neg_lane);
        ws.tr[ki].clear();
        ws.tr[ki].resize(tr_len, 0u64);

        ws.h_prev[ki][band + 1] = Lane16([0; 16]);
        let j0_end = band.min(m) + 1;
        for j in 1..j0_end {
            let p = band + 1 + j;
            let v = -(GAP_OPEN_16 + (j as i16 - 1) * GAP_EXT_16);
            ws.h_prev[ki][p] = Lane16([v; 16]);
            ws.tr[ki][p - 1] = pack_tr_masks(0xFFFF, 0xFFFF, 0, if j > 1 { 0xFFFF } else { 0 });
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use std::arch::x86_64::*;

        let zero128 = _mm_setzero_si128();
        let v_neg = _mm256_set1_epi16(NEG_INF_16);
        let v_gap_open = _mm256_set1_epi16(GAP_OPEN_16);
        let v_gap_ext = _mm256_set1_epi16(GAP_EXT_16);
        let v_match = _mm256_set1_epi16(S_MATCH_16);
        let v_sil1 = _mm256_set1_epi16(S_SILENT_ONE_16);
        let v_sil2 = _mm256_set1_epi16(S_SILENT_BOTH_16);
        let v_ti0 = _mm256_set1_epi16(S_TI_16[0]);
        let v_ti1 = _mm256_set1_epi16(S_TI_16[1]);
        let v_tv1 = _mm256_set1_epi16(S_TV_16[1]);
        let v_ti2 = _mm256_set1_epi16(S_TI_16[2]);
        let v_tv2 = _mm256_set1_epi16(S_TV_16[2]);
        let v_ti3 = _mm256_set1_epi16(S_TI_16[3]);
        let v_tv3 = _mm256_set1_epi16(S_TV_16[3]);

        macro_rules! step_kappa {
            (
                $sub:expr,
                $hp:expr, $xp:expr, $hc:expr, $xc:expr, $tr:expr,
                $p:expr, $pu:expr, $pd:expr, $base:expr,
                $hl:ident, $yl:ident
            ) => {{
                let hu = _mm256_load_si256($hp.add($pu) as *const __m256i);
                let xu = _mm256_load_si256($xp.add($pu) as *const __m256i);
                let hd = _mm256_load_si256($hp.add($pd) as *const __m256i);

                let x1 = _mm256_sub_epi16(hu, v_gap_open);
                let x2 = _mm256_sub_epi16(xu, v_gap_ext);
                let m_xc = _mm256_cmpgt_epi16_mask(x2, x1);
                let xv = _mm256_max_epi16(x1, x2);

                let y1 = _mm256_sub_epi16($hl, v_gap_open);
                let y2 = _mm256_sub_epi16($yl, v_gap_ext);
                let m_yc = _mm256_cmpgt_epi16_mask(y2, y1);
                let yv = _mm256_max_epi16(y1, y2);

                let dd = _mm256_add_epi16(hd, $sub);
                let xy_max = _mm256_max_epi16(xv, yv);
                let h = _mm256_max_epi16(dd, xy_max);

                let m_not_d = _mm256_cmpgt_epi16_mask(xy_max, dd);
                let m_y_gt_x = _mm256_cmpgt_epi16_mask(yv, xv);
                let m_is_y = m_not_d & m_y_gt_x;

                _mm256_store_si256($hc.add($p) as *mut __m256i, h);
                _mm256_store_si256($xc.add($p) as *mut __m256i, xv);
                *$tr.add($base + $p - 1) = pack_tr_masks(m_not_d, m_is_y, m_xc, m_yc);
                $hl = h;
                $yl = yv;
            }};
        }

        let a_ptr = ws.a_pack.as_ptr();
        let b_ptr = ws.b_pack.as_ptr();

        for i in 1..(n + 1) {
            let base = i * width;
            let (ci, d) = if n == m {
                (i, 1usize)
            } else {
                let ci = center(i, n, m);
                let cp = center(i - 1, n, m);
                (ci, ci - cp)
            };
            let jlo = ci.saturating_sub(band);
            let jhi_excl = m.min(ci + band) + 1;
            let p_lo = jlo + band + 1 - ci;
            let p_hi_excl = jhi_excl + band + 1 - ci;

            // 仅重置本行左右两侧未被覆盖的哨兵区间（通常仅 2~4 个槽位）
            for &ki in active_ks {
                let hc = ws.h_cur[ki].as_mut_ptr();
                let xc = ws.x_cur[ki].as_mut_ptr();
                for p in 0..p_lo {
                    _mm256_store_si256(hc.add(p) as *mut __m256i, v_neg);
                    _mm256_store_si256(xc.add(p) as *mut __m256i, v_neg);
                }
                for p in p_hi_excl..row_len {
                    _mm256_store_si256(hc.add(p) as *mut __m256i, v_neg);
                    _mm256_store_si256(xc.add(p) as *mut __m256i, v_neg);
                }
            }

            let (mut hl0, mut hl1, mut hl2, mut hl3);
            let (mut yl0, mut yl1, mut yl2, mut yl3) = (v_neg, v_neg, v_neg, v_neg);
            let (j_start, mut p_cur);
            if jlo == 0 {
                let p0 = p_lo;
                let v = -(GAP_OPEN_16 + (i as i16 - 1) * GAP_EXT_16);
                let vv = _mm256_set1_epi16(v);
                let tb0 = pack_tr_masks(0xFFFF, 0, if i > 1 { 0xFFFF } else { 0 }, 0);
                for &ki in active_ks {
                    _mm256_store_si256(ws.h_cur[ki].as_mut_ptr().add(p0) as *mut __m256i, vv);
                    _mm256_store_si256(ws.x_cur[ki].as_mut_ptr().add(p0) as *mut __m256i, vv);
                    *ws.tr[ki].as_mut_ptr().add(base + p0 - 1) = tb0;
                }
                hl0 = vv;
                hl1 = vv;
                hl2 = vv;
                hl3 = vv;
                j_start = 1;
                p_cur = p0 + 1;
            } else {
                hl0 = v_neg;
                hl1 = v_neg;
                hl2 = v_neg;
                hl3 = v_neg;
                j_start = jlo;
                p_cur = p_lo;
            }

            let va = _mm_loadu_si128(a_ptr.add(i - 1) as *const __m128i);
            let m_az = _mm_movemask_epi8(_mm_cmpeq_epi8(va, zero128)) as u16;

            let hp0 = ws.h_prev[0].as_ptr();
            let xp0 = ws.x_prev[0].as_ptr();
            let hc0 = ws.h_cur[0].as_mut_ptr();
            let xc0 = ws.x_cur[0].as_mut_ptr();
            let tr0 = ws.tr[0].as_mut_ptr();

            let hp1 = ws.h_prev[1].as_ptr();
            let xp1 = ws.x_prev[1].as_ptr();
            let hc1 = ws.h_cur[1].as_mut_ptr();
            let xc1 = ws.x_cur[1].as_mut_ptr();
            let tr1 = ws.tr[1].as_mut_ptr();

            let hp2 = ws.h_prev[2].as_ptr();
            let xp2 = ws.x_prev[2].as_ptr();
            let hc2 = ws.h_cur[2].as_mut_ptr();
            let xc2 = ws.x_cur[2].as_mut_ptr();
            let tr2 = ws.tr[2].as_mut_ptr();

            let hp3 = ws.h_prev[3].as_ptr();
            let xp3 = ws.x_prev[3].as_ptr();
            let hc3 = ws.h_cur[3].as_mut_ptr();
            let xc3 = ws.x_cur[3].as_mut_ptr();
            let tr3 = ws.tr[3].as_mut_ptr();

            for j in j_start..jhi_excl {
                let vb = _mm_loadu_si128(b_ptr.add(j - 1) as *const __m128i);
                let m_eq = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u16;
                let m_bz = _mm_movemask_epi8(_mm_cmpeq_epi8(vb, zero128)) as u16;
                let m_xr = _mm_movemask_epi8(_mm_xor_si128(va, vb)) as u16;

                let m_both0 = m_az & m_bz;
                let m_one0 = m_az ^ m_bz;
                let m_nz = !(m_az | m_bz);
                let m_id = m_eq & m_nz;
                let m_tv = m_xr & m_nz;
                let m_fixed = m_id | m_one0 | m_both0;

                let v_fixed = _mm256_mask_mov_epi16(
                    _mm256_mask_mov_epi16(v_match, m_one0, v_sil1),
                    m_both0,
                    v_sil2,
                );

                // 4 条（或 3 条）完全独立的 κ 递推链交错执行，充分隐藏循环携带依赖延迟
                let sub0 = _mm256_mask_mov_epi16(v_ti0, m_fixed, v_fixed);
                let sub2 = _mm256_mask_mov_epi16(
                    _mm256_mask_mov_epi16(v_ti2, m_tv, v_tv2),
                    m_fixed,
                    v_fixed,
                );
                let sub3 = _mm256_mask_mov_epi16(
                    _mm256_mask_mov_epi16(v_ti3, m_tv, v_tv3),
                    m_fixed,
                    v_fixed,
                );

                let pu = p_cur + d;
                let pd = pu - 1;

                step_kappa!(sub0, hp0, xp0, hc0, xc0, tr0, p_cur, pu, pd, base, hl0, yl0);
                if RUN_K2 {
                    let sub1 = _mm256_mask_mov_epi16(
                        _mm256_mask_mov_epi16(v_ti1, m_tv, v_tv1),
                        m_fixed,
                        v_fixed,
                    );
                    step_kappa!(sub1, hp1, xp1, hc1, xc1, tr1, p_cur, pu, pd, base, hl1, yl1);
                }
                step_kappa!(sub2, hp2, xp2, hc2, xc2, tr2, p_cur, pu, pd, base, hl2, yl2);
                step_kappa!(sub3, hp3, xp3, hc3, xc3, tr3, p_cur, pu, pd, base, hl3, yl3);

                p_cur += 1;
            }

            for &ki in active_ks {
                std::mem::swap(&mut ws.h_prev[ki], &mut ws.h_cur[ki]);
                std::mem::swap(&mut ws.x_prev[ki], &mut ws.x_cur[ki]);
            }
        }
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512bw"
    )))]
    {
        for i in 1..(n + 1) {
            let base = i * width;
            let ci = center(i, n, m);
            let cp = center(i - 1, n, m);
            let d = ci - cp;
            let jlo = ci.saturating_sub(band);
            let jhi_excl = m.min(ci + band) + 1;
            for &ki in active_ks {
                ws.h_cur[ki].fill(neg_lane);
                ws.x_cur[ki].fill(neg_lane);
                let mut yl = [NEG_INF_16; 16];
                for j in jlo..jhi_excl {
                    let p = j + band + 1 - ci;
                    if j == 0 {
                        let v = -(GAP_OPEN_16 + (i as i16 - 1) * GAP_EXT_16);
                        ws.h_cur[ki][p] = Lane16([v; 16]);
                        ws.x_cur[ki][p] = Lane16([v; 16]);
                        ws.tr[ki][base + p - 1] =
                            pack_tr_masks(0xFFFF, 0, if i > 1 { 0xFFFF } else { 0 }, 0);
                        continue;
                    }
                    let pu = p + d;
                    let pd = pu - 1;
                    let hu = ws.h_prev[ki][pu].0;
                    let xu = ws.x_prev[ki][pu].0;
                    let hd = ws.h_prev[ki][pd].0;
                    let hl = ws.h_cur[ki][p - 1].0;
                    let av = ws.a_pack[i - 1];
                    let bv = ws.b_pack[j - 1];
                    let (mut m_not_d, mut m_is_y, mut m_xc, mut m_yc) = (0u16, 0u16, 0u16, 0u16);
                    let mut hn = [0i16; 16];
                    let mut xn = [0i16; 16];
                    for l in 0..16 {
                        let (a, b) = (av[l], bv[l]);
                        let sub = if a == 0 && b == 0 {
                            S_SILENT_BOTH_16
                        } else if a == 0 || b == 0 {
                            S_SILENT_ONE_16
                        } else if a == b {
                            S_MATCH_16
                        } else if ((a ^ b) & 0x80) != 0 {
                            S_TV_16[ki]
                        } else {
                            S_TI_16[ki]
                        };
                        let x1 = hu[l] - GAP_OPEN_16;
                        let x2 = xu[l] - GAP_EXT_16;
                        let xc = x2 > x1;
                        let xv = if xc { x2 } else { x1 };
                        let y1 = hl[l] - GAP_OPEN_16;
                        let y2 = yl[l] - GAP_EXT_16;
                        let yc = y2 > y1;
                        let yv = if yc { y2 } else { y1 };
                        let dd = hd[l] + sub;
                        let (h, not_d, is_y) = if dd >= xv && dd >= yv {
                            (dd, false, false)
                        } else if xv >= yv {
                            (xv, true, false)
                        } else {
                            (yv, true, true)
                        };
                        hn[l] = h;
                        xn[l] = xv;
                        yl[l] = yv;
                        let bit = 1u16 << l;
                        if not_d {
                            m_not_d |= bit;
                        }
                        if is_y {
                            m_is_y |= bit;
                        }
                        if xc {
                            m_xc |= bit;
                        }
                        if yc {
                            m_yc |= bit;
                        }
                    }
                    ws.h_cur[ki][p] = Lane16(hn);
                    ws.x_cur[ki][p] = Lane16(xn);
                    ws.tr[ki][base + p - 1] = pack_tr_masks(m_not_d, m_is_y, m_xc, m_yc);
                }
                std::mem::swap(&mut ws.h_prev[ki], &mut ws.h_cur[ki]);
                std::mem::swap(&mut ws.x_prev[ki], &mut ws.x_cur[ki]);
            }
        }
    }

    let end_p = m + band + 1 - center(n, n, m);
    for &ki in active_ks {
        let s = ws.h_prev[ki][end_p].0;
        for l in 0..16 {
            scores_out[ki][l] = s[l] as i32;
        }
    }
    scores_out
}

const VW_BUCKET: [usize; 8] = [0, 0, 1, 1, 1, 1, 2, 2];

/// 按 κ 角色编译期特化的无分支路径统计（内部整数数组计数 + 无分支加权归桶，100% 逐位一致）
#[allow(clippy::too_many_arguments)]
fn accumulate_path_counts_spec<const IS_K4: bool, const NEED_LAG: bool>(
    a: &[u8],
    pa: &[u8],
    va: &[f64],
    hipx_a: &[u8],
    hivol_a: &[u8],
    b: &[u8],
    pb: &[u8],
    vb: &[f64],
    ops: &[u8],
    score: i32,
    e_step: f64,
    spec: &AlphaSpec,
    acc: &mut PathCounts,
) {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return;
    }
    let nf = n as f64;
    let mf = m as f64;
    acc.score_sum += score as f64;
    acc.e_score_sum += e_step * (n.min(m) as f64);
    acc.n_ref_len += nf;
    acc.total_steps += ops.len() as f64;

    let (mut i, mut j) = (0usize, 0usize);
    let mut pairs = 0u32;
    let mut gap_steps = 0u32;
    let mut rel_cnt = [0u32; 8];
    let mut pheno_pairs = 0u32;
    let mut syn = 0u32;
    let mut nonsyn = 0u32;
    let mut vw_tot = acc.vw_tot;
    let mut vw_bucket = [0.0f64, acc.vw_ti, acc.vw_tv];
    let mut lag_sum = acc.lag_sum;

    let mut px_tv = [0u32; 2];
    let mut px_n = [0u32; 2];
    let mut vol_tv = [0u32; 2];
    let mut vol_n = [0u32; 2];
    let mut ti_run_sum = 0u32;
    let mut ti_run_cnt = 0u32;
    let mut tv_isolated = 0u32;
    let mut cur_non_tv_run = 0u32;
    let mut prev_is_tv = false;
    let mut prev_prev_is_tv = false;
    let mut seen_nz = 0usize;

    for &op in ops {
        if op == OP_D {
            let x = unsafe { *a.get_unchecked(i) } as usize;
            let y = unsafe { *b.get_unchecked(j) } as usize;
            if x > 0 && y > 0 {
                pairs += 1;
                let w = 0.5 * (unsafe { *va.get_unchecked(i) } + unsafe { *vb.get_unchecked(j) });
                vw_tot += w;
                if NEED_LAG {
                    lag_sum += (i as f64) / nf - (j as f64) / mf;
                }

                let r = spec.rel[x][y] as usize;
                rel_cnt[r] += 1;
                vw_bucket[VW_BUCKET[r]] += w;

                let px = unsafe { *pa.get_unchecked(i) };
                let py = unsafe { *pb.get_unchecked(j) };
                if px != 0 && py != 0 && px <= 3 && py <= 3 {
                    pheno_pairs += 1;
                    let is_mut = (x != y) as u32;
                    let same_p = (px == py) as u32;
                    syn += is_mut & same_p;
                    nonsyn += is_mut & (1 - same_p);
                }

                if IS_K4 {
                    let is_tv = r >= REL_TV_B2S as usize;
                    let tv_u = is_tv as u32;
                    let hpx = (unsafe { *hipx_a.get_unchecked(i) } != 0) as usize;
                    px_tv[hpx] += tv_u;
                    px_n[hpx] += 1;
                    let hvl = (unsafe { *hivol_a.get_unchecked(i) } != 0) as usize;
                    vol_tv[hvl] += tv_u;
                    vol_n[hvl] += 1;

                    if !is_tv {
                        cur_non_tv_run += 1;
                    } else if cur_non_tv_run > 0 {
                        ti_run_sum += cur_non_tv_run;
                        ti_run_cnt += 1;
                        cur_non_tv_run = 0;
                    }
                    tv_isolated += ((seen_nz >= 1) & prev_is_tv & !prev_prev_is_tv & !is_tv) as u32;
                    prev_prev_is_tv = prev_is_tv;
                    prev_is_tv = is_tv;
                    seen_nz += 1;
                }
            }
            i += 1;
            j += 1;
        } else {
            gap_steps += 1;
            if op == OP_X {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    if IS_K4 {
        if cur_non_tv_run > 0 {
            ti_run_sum += cur_non_tv_run;
            ti_run_cnt += 1;
        }
        if seen_nz >= 1 && prev_is_tv && !prev_prev_is_tv {
            tv_isolated += 1;
        }
        acc.hipx_tv += px_tv[1] as f64;
        acc.hipx_n += px_n[1] as f64;
        acc.lopx_tv += px_tv[0] as f64;
        acc.lopx_n += px_n[0] as f64;
        acc.hivol_tv += vol_tv[1] as f64;
        acc.hivol_n += vol_n[1] as f64;
        acc.lovol_tv += vol_tv[0] as f64;
        acc.lovol_n += vol_n[0] as f64;
        acc.ti_run_sum += ti_run_sum as f64;
        acc.ti_run_cnt += ti_run_cnt as f64;
        acc.tv_isolated += tv_isolated as f64;
    }

    acc.pairs += pairs as f64;
    acc.gap_steps += gap_steps as f64;
    acc.id += rel_cnt[REL_ID as usize] as f64;
    acc.ti_bull_up += rel_cnt[REL_TI_BULL_UP as usize] as f64;
    acc.ti_bull_dn += rel_cnt[REL_TI_BULL_DN as usize] as f64;
    acc.ti_bear_up += rel_cnt[REL_TI_BEAR_UP as usize] as f64;
    acc.ti_bear_dn += rel_cnt[REL_TI_BEAR_DN as usize] as f64;
    acc.tv_b2s += rel_cnt[REL_TV_B2S as usize] as f64;
    acc.tv_s2b += rel_cnt[REL_TV_S2B as usize] as f64;
    acc.pheno_pairs += pheno_pairs as f64;
    acc.syn += syn as f64;
    acc.nonsyn += nonsyn as f64;
    acc.vw_tot = vw_tot;
    acc.vw_ti = vw_bucket[1];
    acc.vw_tv = vw_bucket[2];
    if NEED_LAG {
        acc.lag_sum = lag_sum;
        acc.lag_n += pairs as f64;
    }
}

/// 专供 d1_ 中 k1/k8 的轻量路径统计：仅累加 pairs、tv 与 n_ref_len（用于特征 51: ksens_tv_drop）
#[inline]
fn accumulate_d1_k18_tv(a: &[u8], b: &[u8], ops: &[u8], spec: &AlphaSpec, acc: &mut PathCounts) {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return;
    }
    acc.n_ref_len += n as f64;
    let (mut i, mut j) = (0usize, 0usize);
    for &op in ops {
        match op {
            OP_D => {
                let x = a[i] as usize;
                let y = b[j] as usize;
                if x > 0 && y > 0 {
                    acc.pairs += 1.0;
                    let r = spec.rel[x][y];
                    if matches!(r, REL_TV_B2S | REL_TV_S2B) {
                        acc.tv_b2s += 1.0;
                    }
                }
                i += 1;
                j += 1;
            }
            OP_X => i += 1,
            _ => j += 1,
        }
    }
}

/// 专供 d1_ 场景：只计算 D1_16_IDX 用到的 16 项特征（无需 k2），并填入对应下标
#[allow(clippy::too_many_arguments)]
fn finalize_d1_only_features(
    pc0: &PathCounts,
    pc4: &PathCounts,
    pc3: &PathCounts,
    ne: &NullExpect,
    inter_k1_k8: usize,
    union_k1_k8: usize,
    ug_titv: f64,
    out: &mut [f32; N_UNIT_FEATS],
) {
    out.fill(f32::NAN);
    if !ne.valid || pc4.pairs < 8.0 || pc4.n_ref_len <= 0.0 {
        return;
    }
    let eps = 0.005f64;
    let ti4 = pc4.ti_bull_up + pc4.ti_bull_dn + pc4.ti_bear_up + pc4.ti_bear_dn;
    let tv4 = pc4.tv_b2s + pc4.tv_s2b;
    let p_ti4 = ti4 / pc4.pairs;
    let p_tv4 = tv4 / pc4.pairs;

    // 20..28: k4 核心项
    out[20] = ((pc4.score_sum - pc4.e_score_sum) / (16.0 * pc4.n_ref_len)) as f32;
    out[21] = p_ti4 as f32;
    out[22] = p_tv4 as f32;
    let r_ti = (p_ti4 + eps) / (ne.e_ti + eps);
    let r_tv = (p_tv4 + eps) / (ne.e_tv + eps);
    let titv_adj4 = (r_ti / r_tv).ln();
    out[23] = titv_adj4 as f32;

    let w1 = (1.0 - 2.0 * p_ti4 - p_tv4).max(0.01);
    let w2 = (1.0 - 2.0 * p_tv4).max(0.01);
    out[24] = (-0.5 * (w1 * w2.sqrt()).ln()) as f32;

    let p_up = (pc4.ti_bull_up + pc4.ti_bear_up) / pc4.pairs;
    let p_dn = (pc4.ti_bull_dn + pc4.ti_bear_dn) / pc4.pairs;
    out[25] = ((p_up - p_dn) - (ne.e_ti_up - ne.e_ti_dn)) as f32;

    let p_b2s = pc4.tv_b2s / pc4.pairs;
    let p_s2b = pc4.tv_s2b / pc4.pairs;
    let n_b2s = (p_b2s + eps) / (ne.e_tv_b2s + eps);
    let n_s2b = (p_s2b + eps) / (ne.e_tv_s2b + eps);
    out[26] = ((n_b2s - n_s2b) / (n_b2s + n_s2b)) as f32;

    if pc4.pheno_pairs >= 8.0 {
        let p_syn = pc4.syn / pc4.pheno_pairs;
        let p_non = pc4.nonsyn / pc4.pheno_pairs;
        let ds = (p_syn + eps) / (ne.e_syn + eps);
        let dn = (p_non + eps) / (ne.e_nonsyn + eps);
        out[27] = (dn / ds).ln() as f32;
    }
    if pc4.vw_tot > 0.0 {
        out[28] = (((pc4.vw_ti - pc4.vw_tv) / pc4.vw_tot) - (ne.e_ti - ne.e_tv)) as f32;
    }

    // 42, 43, 46, 48
    out[42] = ((pc4.ti_bull_up - pc4.ti_bull_dn) / pc4.pairs) as f32;
    out[43] = ((pc4.ti_bear_up - pc4.ti_bear_dn) / pc4.pairs) as f32;
    if pc4.hipx_n >= 3.0 && pc4.lopx_n >= 3.0 {
        out[46] = ((pc4.hipx_tv / pc4.hipx_n) - (pc4.lopx_tv / pc4.lopx_n)) as f32;
    }
    if pc4.ti_run_cnt > 0.0 && pc4.n_ref_len > 0.0 {
        out[48] = ((pc4.ti_run_sum / pc4.ti_run_cnt) / pc4.n_ref_len) as f32;
    }

    // 50, 51, 55
    if union_k1_k8 > 0 {
        out[50] = (1.0 - (inter_k1_k8 as f64) / (union_k1_k8 as f64)) as f32;
    }
    if pc0.pairs >= 8.0 && pc0.n_ref_len > 0.0 && pc3.pairs >= 8.0 && pc3.n_ref_len > 0.0 {
        let k1_tv = (pc0.tv_b2s + pc0.tv_s2b) / pc0.pairs;
        let k8_tv = (pc3.tv_b2s + pc3.tv_s2b) / pc3.pairs;
        out[51] = (k1_tv - k8_tv) as f32;
    }
    if titv_adj4.is_finite() && ug_titv.is_finite() {
        out[55] = (titv_adj4 - ug_titv) as f32;
    }
}

pub struct PairInput<'a> {
    pub a: &'a [u8],
    pub pa: &'a [u8],
    pub va: &'a [f64],
    pub hipx_a: &'a [u8],
    pub hivol_a: &'a [u8],
    pub b: &'a [u8],
    pub pb: &'a [u8],
    pub vb: &'a [f64],
}

/// 16 股锁步批量比对单对序列 (a, b) 并写入各股 56 个单元特征
pub fn compute_pair_batch16(
    inputs: &[Option<PairInput<'_>>],
    n: usize,
    m: usize,
    spec: &AlphaSpec,
    ws: &mut BatchDpScratch,
    mut write_out: impl FnMut(usize, &[f32; N_UNIT_FEATS]),
) {
    let batch_len = inputs.len();
    debug_assert!(batch_len <= 16);
    let mut nes = [NullExpect::default(); 16];
    let mut active_mask = 0u16;
    let mut a_seqs: [&[u8]; 16] = [&[]; 16];
    let mut b_seqs: [&[u8]; 16] = [&[]; 16];

    for lane in 0..batch_len {
        if let Some(inp) = &inputs[lane] {
            let ne = analytic_null_expect(inp.a, inp.pa, inp.b, inp.pb, spec);
            if ne.valid {
                nes[lane] = ne;
                a_seqs[lane] = inp.a;
                b_seqs[lane] = inp.b;
                active_mask |= 1u16 << lane;
            }
        }
    }
    if active_mask == 0 {
        return;
    }

    let lut = encode_ring_lut(spec.k);
    pack_16_seqs(&a_seqs[..batch_len], active_mask, n, &lut, &mut ws.a_pack);
    pack_16_seqs(&b_seqs[..batch_len], active_mask, m, &lut, &mut ws.b_pack);

    let band = (n.max(m) / 8).clamp(6, 48);
    let scores = align_kimura_16_core::<true>(n, m, band, ws);
    let mut feat_buf = [f32::NAN; N_UNIT_FEATS];

    for lane in 0..batch_len {
        if (active_mask & (1u16 << lane)) == 0 {
            continue;
        }
        let inp = inputs[lane].as_ref().unwrap();
        let ne = &nes[lane];
        for ki in 0..4 {
            traceback_lane(&ws.tr[ki], n, m, band, lane, &mut ws.ops[ki]);
        }
        let mut pcs = [PathCounts::default(); 4];
        accumulate_path_counts_spec::<false, true>(
            inp.a,
            inp.pa,
            inp.va,
            inp.hipx_a,
            inp.hivol_a,
            inp.b,
            inp.pb,
            inp.vb,
            &ws.ops[0],
            scores[0][lane],
            ne.e_score_per_step[0],
            spec,
            &mut pcs[0],
        );
        accumulate_path_counts_spec::<false, false>(
            inp.a,
            inp.pa,
            inp.va,
            inp.hipx_a,
            inp.hivol_a,
            inp.b,
            inp.pb,
            inp.vb,
            &ws.ops[1],
            scores[1][lane],
            ne.e_score_per_step[1],
            spec,
            &mut pcs[1],
        );
        accumulate_path_counts_spec::<true, false>(
            inp.a,
            inp.pa,
            inp.va,
            inp.hipx_a,
            inp.hivol_a,
            inp.b,
            inp.pb,
            inp.vb,
            &ws.ops[2],
            scores[2][lane],
            ne.e_score_per_step[2],
            spec,
            &mut pcs[2],
        );
        accumulate_path_counts_spec::<false, true>(
            inp.a,
            inp.pa,
            inp.va,
            inp.hipx_a,
            inp.hivol_a,
            inp.b,
            inp.pb,
            inp.vb,
            &ws.ops[3],
            scores[3][lane],
            ne.e_score_per_step[3],
            spec,
            &mut pcs[3],
        );
        let (inter, union) = path_pair_intersection_union(&ws.ops[0], &ws.ops[3]);
        let ug_titv = ungapped_titv_adj(inp.a, inp.b, spec, ne);
        finalize_unit_features(&pcs, ne, inter, union, ug_titv, &mut feat_buf);
        write_out(lane, &feat_buf);
    }
}

/// 16 股锁步批量比对 d1_ 单对序列（仅计算 3 个 κ: k1, k4, k8，省掉 25% DP 与无效路径统计）
pub fn compute_d1_pair_batch16(
    inputs: &[Option<PairInput<'_>>],
    n: usize,
    m: usize,
    spec: &AlphaSpec,
    ws: &mut BatchDpScratch,
    mut write_out: impl FnMut(usize, &[f32; N_UNIT_FEATS]),
) {
    let batch_len = inputs.len();
    debug_assert!(batch_len <= 16);
    let mut nes = [NullExpect::default(); 16];
    let mut active_mask = 0u16;
    let mut a_seqs: [&[u8]; 16] = [&[]; 16];
    let mut b_seqs: [&[u8]; 16] = [&[]; 16];

    for lane in 0..batch_len {
        if let Some(inp) = &inputs[lane] {
            let ne = analytic_null_expect(inp.a, inp.pa, inp.b, inp.pb, spec);
            if ne.valid {
                nes[lane] = ne;
                a_seqs[lane] = inp.a;
                b_seqs[lane] = inp.b;
                active_mask |= 1u16 << lane;
            }
        }
    }
    if active_mask == 0 {
        return;
    }

    let lut = encode_ring_lut(spec.k);
    pack_16_seqs(&a_seqs[..batch_len], active_mask, n, &lut, &mut ws.a_pack);
    pack_16_seqs(&b_seqs[..batch_len], active_mask, m, &lut, &mut ws.b_pack);

    let band = (n.max(m) / 8).clamp(6, 48);
    let scores = align_kimura_16_core::<false>(n, m, band, ws);
    let mut feat_buf = [f32::NAN; N_UNIT_FEATS];

    for lane in 0..batch_len {
        if (active_mask & (1u16 << lane)) == 0 {
            continue;
        }
        let inp = inputs[lane].as_ref().unwrap();
        let ne = &nes[lane];
        traceback_lane(&ws.tr[0], n, m, band, lane, &mut ws.ops[0]);
        traceback_lane(&ws.tr[2], n, m, band, lane, &mut ws.ops[2]);
        traceback_lane(&ws.tr[3], n, m, band, lane, &mut ws.ops[3]);

        let mut pc0 = PathCounts::default();
        let mut pc4 = PathCounts::default();
        let mut pc3 = PathCounts::default();
        accumulate_d1_k18_tv(inp.a, inp.b, &ws.ops[0], spec, &mut pc0);
        accumulate_path_counts_spec::<true, false>(
            inp.a,
            inp.pa,
            inp.va,
            inp.hipx_a,
            inp.hivol_a,
            inp.b,
            inp.pb,
            inp.vb,
            &ws.ops[2],
            scores[2][lane],
            ne.e_score_per_step[2],
            spec,
            &mut pc4,
        );
        accumulate_d1_k18_tv(inp.a, inp.b, &ws.ops[3], spec, &mut pc3);

        let (inter, union) = path_pair_intersection_union(&ws.ops[0], &ws.ops[3]);
        let ug_titv = ungapped_titv_adj(inp.a, inp.b, spec, ne);
        finalize_d1_only_features(&pc0, &pc4, &pc3, ne, inter, union, ug_titv, &mut feat_buf);
        write_out(lane, &feat_buf);
    }
}

pub struct SeqInput<'a> {
    pub seq: &'a [u8],
    pub pheno: &'a [u8],
    pub vol: &'a [f64],
    pub hipx: &'a [u8],
    pub hivol: &'a [u8],
}

/// 16 股锁步批量场景 4：日内相邻战术片段递进自对齐
pub fn compute_adjacent_segments_batch16<const RUN_K2: bool>(
    inputs: &[Option<SeqInput<'_>>],
    l: usize,
    spec: &AlphaSpec,
    ws: &mut BatchDpScratch,
    mut write_out: impl FnMut(usize, &[f32; N_UNIT_FEATS]),
) {
    let batch_len = inputs.len();
    debug_assert!(batch_len <= 16);
    let seg_len = if l >= 300 {
        30
    } else if l >= 180 {
        20
    } else {
        15
    };
    let n_segs = l / seg_len;
    if n_segs < 4 {
        return;
    }

    let mut nes = [NullExpect::default(); 16];
    let mut active_mask = 0u16;
    for lane in 0..batch_len {
        if let Some(inp) = &inputs[lane] {
            let a_all = &inp.seq[seg_len..(n_segs * seg_len)];
            let pa_all = &inp.pheno[seg_len..(n_segs * seg_len)];
            let b_all = &inp.seq[0..((n_segs - 1) * seg_len)];
            let pb_all = &inp.pheno[0..((n_segs - 1) * seg_len)];
            let ne = analytic_null_expect(a_all, pa_all, b_all, pb_all, spec);
            if ne.valid {
                nes[lane] = ne;
                active_mask |= 1u16 << lane;
            }
        }
    }
    if active_mask == 0 {
        return;
    }

    let band = (seg_len / 5).clamp(3, 8);
    let lut = encode_ring_lut(spec.k);
    let mut pcs_all = [[PathCounts::default(); 4]; 16];
    let mut inter_tot = [0usize; 16];
    let mut union_tot = [0usize; 16];
    let mut a_seqs: [&[u8]; 16] = [&[]; 16];
    let mut b_seqs: [&[u8]; 16] = [&[]; 16];

    for s in 1..n_segs {
        let r_prev = ((s - 1) * seg_len)..(s * seg_len);
        let r_cur = (s * seg_len)..((s + 1) * seg_len);
        for lane in 0..batch_len {
            if (active_mask & (1u16 << lane)) != 0 {
                let inp = inputs[lane].as_ref().unwrap();
                a_seqs[lane] = &inp.seq[r_cur.clone()];
                b_seqs[lane] = &inp.seq[r_prev.clone()];
            }
        }
        pack_16_seqs(
            &a_seqs[..batch_len],
            active_mask,
            seg_len,
            &lut,
            &mut ws.a_pack,
        );
        pack_16_seqs(
            &b_seqs[..batch_len],
            active_mask,
            seg_len,
            &lut,
            &mut ws.b_pack,
        );

        let scores = align_kimura_16_core::<RUN_K2>(seg_len, seg_len, band, ws);

        for lane in 0..batch_len {
            if (active_mask & (1u16 << lane)) == 0 {
                continue;
            }
            let inp = inputs[lane].as_ref().unwrap();
            let ne = &nes[lane];
            let sa = &inp.seq[r_cur.clone()];
            let pa = &inp.pheno[r_cur.clone()];
            let va = &inp.vol[r_cur.clone()];
            let hipx = &inp.hipx[r_cur.clone()];
            let hivol = &inp.hivol[r_cur.clone()];
            let sb = &inp.seq[r_prev.clone()];
            let pb = &inp.pheno[r_prev.clone()];
            let vb = &inp.vol[r_prev.clone()];

            if RUN_K2 {
                for ki in 0..4 {
                    traceback_lane(&ws.tr[ki], seg_len, seg_len, band, lane, &mut ws.ops[ki]);
                }
                accumulate_path_counts_spec::<false, true>(
                    sa,
                    pa,
                    va,
                    hipx,
                    hivol,
                    sb,
                    pb,
                    vb,
                    &ws.ops[0],
                    scores[0][lane],
                    ne.e_score_per_step[0],
                    spec,
                    &mut pcs_all[lane][0],
                );
                accumulate_path_counts_spec::<false, false>(
                    sa,
                    pa,
                    va,
                    hipx,
                    hivol,
                    sb,
                    pb,
                    vb,
                    &ws.ops[1],
                    scores[1][lane],
                    ne.e_score_per_step[1],
                    spec,
                    &mut pcs_all[lane][1],
                );
                accumulate_path_counts_spec::<true, false>(
                    sa,
                    pa,
                    va,
                    hipx,
                    hivol,
                    sb,
                    pb,
                    vb,
                    &ws.ops[2],
                    scores[2][lane],
                    ne.e_score_per_step[2],
                    spec,
                    &mut pcs_all[lane][2],
                );
                accumulate_path_counts_spec::<false, true>(
                    sa,
                    pa,
                    va,
                    hipx,
                    hivol,
                    sb,
                    pb,
                    vb,
                    &ws.ops[3],
                    scores[3][lane],
                    ne.e_score_per_step[3],
                    spec,
                    &mut pcs_all[lane][3],
                );
            } else {
                traceback_lane(&ws.tr[0], seg_len, seg_len, band, lane, &mut ws.ops[0]);
                traceback_lane(&ws.tr[2], seg_len, seg_len, band, lane, &mut ws.ops[2]);
                traceback_lane(&ws.tr[3], seg_len, seg_len, band, lane, &mut ws.ops[3]);
                accumulate_d1_k18_tv(sa, sb, &ws.ops[0], spec, &mut pcs_all[lane][0]);
                accumulate_path_counts_spec::<true, false>(
                    sa,
                    pa,
                    va,
                    hipx,
                    hivol,
                    sb,
                    pb,
                    vb,
                    &ws.ops[2],
                    scores[2][lane],
                    ne.e_score_per_step[2],
                    spec,
                    &mut pcs_all[lane][2],
                );
                accumulate_d1_k18_tv(sa, sb, &ws.ops[3], spec, &mut pcs_all[lane][3]);
            }
            let (inter, union) = path_pair_intersection_union(&ws.ops[0], &ws.ops[3]);
            inter_tot[lane] += inter;
            union_tot[lane] += union;
        }
    }

    let mut feat_buf = [f32::NAN; N_UNIT_FEATS];
    for lane in 0..batch_len {
        if (active_mask & (1u16 << lane)) == 0 {
            continue;
        }
        let inp = inputs[lane].as_ref().unwrap();
        let a_all = &inp.seq[seg_len..(n_segs * seg_len)];
        let b_all = &inp.seq[0..((n_segs - 1) * seg_len)];
        let ug_titv = ungapped_titv_adj(a_all, b_all, spec, &nes[lane]);
        if RUN_K2 {
            finalize_unit_features(
                &pcs_all[lane],
                &nes[lane],
                inter_tot[lane],
                union_tot[lane],
                ug_titv,
                &mut feat_buf,
            );
        } else {
            finalize_d1_only_features(
                &pcs_all[lane][0],
                &pcs_all[lane][2],
                &pcs_all[lane][3],
                &nes[lane],
                inter_tot[lane],
                union_tot[lane],
                ug_titv,
                &mut feat_buf,
            );
        }
        write_out(lane, &feat_buf);
    }
}
