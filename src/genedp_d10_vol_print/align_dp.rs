//! 第 2 & 3 层：BLAST 稀有单量指纹种子索引 + 三档容错带状 Smith-Waterman 局部动态规划 + 机构篮子网络特征合成。
//! 优化实现（严格 100% 逐位等价）：
//!   1. Layer A 与 Layer B 共享一次 `SubMat` 与平坦 CSR `SliceSeeds`（消除 3× 重复建表与提种子）；
//!   2. 4096 桶计数排序 CSR 倒排表 + 线程复用 scratch（消除百万次堆分配与零填充）；
//!   3. Layer B 池内 O(1) 局部下标查表 + 仅对 touched 局部选择 Top-16（消除百万次二分查找与全排序）；
//!   4. 单次稀疏背景期望计算 + 查表 `ln/sqrt`（消除 3× 重复直方图与 7950 万次 `ln`）；
//!   5. 16 路 AVX2 批并行带状 Smith-Waterman（`aln_l` 用双 `__m256i` 打包 `(sx,sy)`+`(mc,gc)` 无分支逐位精确；`aln_t` 与 `aln_u` 纯分数核）。

use super::alphabets::{Seq10, StreamSpec, WinStat};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const N_FEATS: usize = 24;
pub const FEAT_NAMES: [&str; N_FEATS] = [
    "bask_width_log",
    "bask_width_tight",
    "bask_hub_deg",
    "max_ex_score",
    "top5_ex_score",
    "mean_ex_score",
    "dp_gain_max",
    "gap_rescue_rate",
    "cov_amt_ratio",
    "cov_cnt_ratio",
    "bs_bask_asym",
    "bs_peer_net",
    "same_ind_shr",
    "same_idx_shr",
    "same_cap_shr",
    "ind_ent_norm",
    "peer_ret_diff",
    "peer_imb_diff",
    "sync_60s_shr",
    "sync_lag_med",
    "sync_abs_dt",
    "base_exact_score",
    "base_exact_width",
    "base_big_share",
];

pub const N_POOL_FEATS: usize = 12;
pub const POOL_FEAT_NAMES: [&str; N_POOL_FEATS] = [
    "pool_max_ex",
    "pool_mean_ex",
    "pool_top5_ex",
    "pool_width_shr",
    "pool_cov_amt",
    "pool_bs_asym",
    "pool_ret_diff",
    "pool_sync_shr",
    "pool_dp_gain",
    "pool_lead_lag",
    "pool_centrality",
    "pool_exact_base",
];

const ALPHA_CAP: usize = 16;
const N_SEED_BUCKETS: usize = 4096; // 16^3 固定数组索引
const MAX_SLICE: usize = 64;
const TOP_K_MARKET: usize = 24;
const TOP_K_POOL: usize = 16;
const SIG_EX_THRES: f32 = 1.15;

#[derive(Clone, Copy)]
pub struct SubMat {
    pub s: [[i16; ALPHA_CAP]; ALPHA_CAP],
    pub self_info: [i16; ALPHA_CAP],
    pub self_info_i8: [i8; ALPHA_CAP],
    pub adj_info_i8: [i8; ALPHA_CAP],
    pub ordered_tiers: bool,
    pub trivial_sym: u8,
    pub pos_pairs: [(u8, u8, f32); 48],
    pub n_pos_pairs: usize,
    pub sqrt_tab: [f32; MAX_SLICE + 1],
    pub ln_eff_loose: [f32; MAX_SLICE + 1],
    pub ln_eff_tight: [f32; MAX_SLICE + 1],
    pub ln_eff_exact: [f32; MAX_SLICE + 1],
}

pub fn build_sub_mat(seqs: &[Option<Seq10<'_>>], spec: &StreamSpec) -> SubMat {
    let mut cnt = [0u64; ALPHA_CAP];
    let mut tot = 0u64;
    for so in seqs {
        if let Some(seq) = so {
            for &l in seq.letters {
                let idx = (l as usize) & 15;
                if idx > 0 {
                    cnt[idx] += 1;
                    tot += 1;
                }
            }
        }
    }
    let tot_f = (tot.max(1)) as f64;
    let mut self_info = [0i16; ALPHA_CAP];
    let mut self_info_i8 = [0i8; ALPHA_CAP];
    let mut best_c = 0u64;
    let mut trivial_sym = 1u8;
    for a in 1..ALPHA_CAP {
        if cnt[a] > best_c {
            best_c = cnt[a];
            trivial_sym = a as u8;
        }
        let p = ((cnt[a] as f64) / tot_f).clamp(1e-5, 0.92);
        let sc = (2.5 * (1.0 / p).log2()).round().clamp(2.0, 14.0) as i16;
        self_info[a] = sc;
        self_info_i8[a] = sc as i8;
    }
    if (best_c as f64) / tot_f < 0.18 {
        trivial_sym = 255; // 无单一主导底噪字母时不跳过
    }

    let mut adj_info_i8 = [0i8; ALPHA_CAP];
    if spec.ordered_tiers {
        for mn in 2..(ALPHA_CAP - 1) {
            adj_info_i8[mn] = ((self_info[mn].min(self_info[mn + 1]) / 3).max(1)) as i8;
        }
    }

    let mut s = [[-4i16; ALPHA_CAP]; ALPHA_CAP];
    let mut pos_pairs = [(0u8, 0u8, 0.0f32); 48];
    let mut n_pos_pairs = 0usize;
    s[0][0] = 0;
    for a in 1..ALPHA_CAP {
        s[0][a] = -2;
        s[a][0] = -2;
        for b in 1..ALPHA_CAP {
            let v = if a == b {
                self_info[a]
            } else if spec.ordered_tiers && a >= 2 && b >= 2 && a.abs_diff(b) == 1 {
                (self_info[a].min(self_info[b]) / 3).max(1)
            } else {
                -4
            };
            s[a][b] = v;
            if v > 0 {
                pos_pairs[n_pos_pairs] = (a as u8, b as u8, v as f32);
                n_pos_pairs += 1;
            }
        }
    }

    let band_l = if spec.is_bar { 8usize } else { 14usize };
    let band_t = if spec.is_bar { 3usize } else { 5usize };
    let mut sqrt_tab = [0.0f32; MAX_SLICE + 1];
    let mut ln_eff_loose = [0.0f32; MAX_SLICE + 1];
    let mut ln_eff_tight = [0.0f32; MAX_SLICE + 1];
    let mut ln_eff_exact = [0.0f32; MAX_SLICE + 1];
    for k in 0..(MAX_SLICE + 1) {
        sqrt_tab[k] = (k as f32).sqrt();
        ln_eff_loose[k] = ((k * (2 * band_l + 1)).max(4) as f32).ln();
        ln_eff_tight[k] = ((k * (2 * band_t + 1)).max(4) as f32).ln();
        ln_eff_exact[k] = ((k * 5).max(4) as f32).ln();
    }

    SubMat {
        s,
        self_info,
        self_info_i8,
        adj_info_i8,
        ordered_tiers: spec.ordered_tiers,
        trivial_sym,
        pos_pairs,
        n_pos_pairs,
        sqrt_tab,
        ln_eff_loose,
        ln_eff_tight,
        ln_eff_exact,
    }
}

#[derive(Clone, Copy)]
struct SeedHit {
    stock: u16,
    pos: u16,
    t_sec: u16,
}

#[derive(Clone, Copy)]
pub struct MySeed {
    pub key: u16,
    pub pos: u16,
    pub t_sec: u16,
    pub info: i16,
    pub amt_sum: f32,
}

/// 单个 `(s, w)` 切片的预计算计分矩阵与平坦 CSR 种子表，供 Layer A 与 3 个 Layer B 同伴池直接共享。
pub struct SliceSeeds {
    pub mat: SubMat,
    pub seeds_flat: Vec<MySeed>,
    pub seed_off: Vec<u32>, // 长度 m + 1
}

impl SliceSeeds {
    #[inline]
    pub fn stock_seeds(&self, i: usize) -> &[MySeed] {
        let a = self.seed_off[i] as usize;
        let b = self.seed_off[i + 1] as usize;
        &self.seeds_flat[a..b]
    }
}

fn extract_stock_seeds_into(
    seq: &Seq10<'_>,
    mat: &SubMat,
    is_bar: bool,
    sal: &mut Vec<usize>,
    raw_seeds: &mut Vec<MySeed>,
    out_flat: &mut Vec<MySeed>,
) {
    let n = seq.letters.len();
    if n < 4 {
        return;
    }
    sal.clear();
    let triv = mat.trivial_sym;
    for i in 0..n {
        let l = seq.letters[i];
        if l != 0 && l != triv {
            sal.push(i);
        }
    }
    if sal.len() < 3 {
        return;
    }
    let max_span = if is_bar { 6usize } else { 12usize };
    let max_dt = if is_bar { 360u16 } else { 240u16 };
    raw_seeds.clear();
    let slen = sal.len();
    for k in 0..(slen - 2) {
        let (p0, p1, p2) = (sal[k], sal[k + 1], sal[k + 2]);
        if p2 - p0 > max_span {
            continue;
        }
        if seq.t_sec[p2].saturating_sub(seq.t_sec[p0]) > max_dt {
            continue;
        }
        let (a0, a1, a2) = (
            (seq.letters[p0] & 15) as usize,
            (seq.letters[p1] & 15) as usize,
            (seq.letters[p2] & 15) as usize,
        );
        let info = mat.self_info[a0] + mat.self_info[a1] + mat.self_info[a2];
        if info < 12 {
            continue;
        }
        let key = ((a0 << 8) | (a1 << 4) | a2) as u16;
        let amt_sum = seq.amt_k[p0] + seq.amt_k[p1] + seq.amt_k[p2];
        raw_seeds.push(MySeed { key, pos: p0 as u16, t_sec: seq.t_sec[p0], info, amt_sum });
    }
    let cmp_seed = |a: &MySeed, b: &MySeed| {
        b.info
            .cmp(&a.info)
            .then_with(|| b.amt_sum.total_cmp(&a.amt_sum))
            .then_with(|| a.pos.cmp(&b.pos))
    };
    let mut chosen_pos = [0u16; 40];
    let mut n_chosen = 0usize;

    let mut pick_from = |slice: &[MySeed], out_flat: &mut Vec<MySeed>| -> usize {
        for &sd in slice {
            let mut too_close = false;
            for c in 0..n_chosen {
                if chosen_pos[c].abs_diff(sd.pos) < 3 {
                    too_close = true;
                    break;
                }
            }
            if too_close {
                continue;
            }
            chosen_pos[n_chosen] = sd.pos;
            n_chosen += 1;
            out_flat.push(sd);
            if n_chosen >= 40 {
                break;
            }
        }
        n_chosen
    };

    if raw_seeds.len() <= 256 {
        raw_seeds.sort_unstable_by(cmp_seed);
        let _ = pick_from(raw_seeds, out_flat);
    } else {
        let mut info_cnt = [0u32; 48];
        for sd in raw_seeds.iter() {
            let idx = (sd.info as usize).min(47);
            info_cnt[idx] += 1;
        }
        let mut acc = 0u32;
        let mut cut_info = 12i16;
        for lv in (12..48).rev() {
            acc += info_cnt[lv];
            if acc >= 256 {
                cut_info = lv as i16;
                break;
            }
        }
        let mut split = 0usize;
        for i in 0..raw_seeds.len() {
            if raw_seeds[i].info >= cut_info {
                raw_seeds.swap(split, i);
                split += 1;
            }
        }
        raw_seeds[..split].sort_unstable_by(cmp_seed);
        let picked = pick_from(&raw_seeds[..split], out_flat);
        if picked < 40 && split < raw_seeds.len() {
            raw_seeds[split..].sort_unstable_by(cmp_seed);
            let _ = pick_from(&raw_seeds[split..], out_flat);
        }
    }
}

pub fn build_slice_seeds(seqs: &[Option<Seq10<'_>>], spec: &StreamSpec) -> SliceSeeds {
    let m = seqs.len();
    let mat = build_sub_mat(seqs, spec);
    let mut seeds_flat: Vec<MySeed> = Vec::with_capacity(m * 32);
    let mut seed_off: Vec<u32> = Vec::with_capacity(m + 1);
    let mut sal: Vec<usize> = Vec::with_capacity(4096);
    let mut raw_seeds: Vec<MySeed> = Vec::with_capacity(4096);
    seed_off.push(0);
    for i in 0..m {
        if let Some(ref sq) = seqs[i] {
            extract_stock_seeds_into(sq, &mat, spec.is_bar, &mut sal, &mut raw_seeds, &mut seeds_flat);
        }
        seed_off.push(seeds_flat.len() as u32);
    }
    SliceSeeds { mat, seeds_flat, seed_off }
}

#[derive(Clone, Copy, Default)]
pub struct LocalAln {
    pub score: i16,
    pub x0: u8,
    pub x1: u8,
    pub y0: u8,
    pub y1: u8,
    pub matches: u8,
    pub gaps: u8,
}

/// 标量回退：零堆分配单遍带状仿射空位 Smith-Waterman 局部对齐核（用于极少数非标准尺寸边缘对）
#[inline]
pub fn banded_sw_local(
    a: &[u8],
    b: &[u8],
    mat: &SubMat,
    center_off: isize,
    band: isize,
    gap_open: i16,
    gap_ext: i16,
) -> LocalAln {
    let n = a.len().min(MAX_SLICE);
    let m = b.len().min(MAX_SLICE);
    if n == 0 || m == 0 {
        return LocalAln::default();
    }
    const NEG_INF: i16 = -16_000;
    let mut h = [0i16; MAX_SLICE + 1];
    let mut e = [NEG_INF; MAX_SLICE + 1];
    let mut sx = [0u8; MAX_SLICE + 1];
    let mut sy = [0u8; MAX_SLICE + 1];
    let mut mc = [0u8; MAX_SLICE + 1];
    let mut gc = [0u8; MAX_SLICE + 1];
    let mut ex_sx = [0u8; MAX_SLICE + 1];
    let mut ex_sy = [0u8; MAX_SLICE + 1];
    let mut ex_mc = [0u8; MAX_SLICE + 1];
    let mut ex_gc = [0u8; MAX_SLICE + 1];

    for j in 0..(m + 1) {
        sy[j] = j as u8;
    }

    let mut best = LocalAln::default();

    for i in 1..(n + 1) {
        let y_lo_i = (i as isize + center_off - band).max(1);
        let y_hi_i = (i as isize + center_off + band).min(m as isize);
        if y_lo_i > y_hi_i {
            continue;
        }
        let y_lo = y_lo_i as usize;
        let y_hi = y_hi_i as usize;
        let mut h_diag = if y_lo == 1 { 0 } else { h[y_lo - 1] };
        let mut sx_diag = if y_lo == 1 { (i - 1) as u8 } else { sx[y_lo - 1] };
        let mut sy_diag = if y_lo == 1 { 0u8 } else { sy[y_lo - 1] };
        let mut mc_diag = if y_lo == 1 { 0u8 } else { mc[y_lo - 1] };
        let mut gc_diag = if y_lo == 1 { 0u8 } else { gc[y_lo - 1] };

        if y_lo > 1 {
            h[y_lo - 1] = 0;
            e[y_lo - 1] = NEG_INF;
        }

        let mut f_val = NEG_INF;
        let (mut f_sx, mut f_sy, mut f_mc, mut f_gc) = (0u8, 0u8, 0u8, 0u8);
        let sym_a = (a[i - 1] & 15) as usize;
        let s_row = &mat.s[sym_a];

        for j in y_lo..(y_hi + 1) {
            let h_up = h[j];
            let sx_up = sx[j];
            let sy_up = sy[j];
            let mc_up = mc[j];
            let gc_up = gc[j];

            let open_e = h_up.saturating_sub(gap_open);
            let ext_e = e[j].saturating_sub(gap_ext);
            if open_e >= ext_e {
                e[j] = open_e;
                ex_sx[j] = sx_up;
                ex_sy[j] = sy_up;
                ex_mc[j] = mc_up;
                ex_gc[j] = gc_up.saturating_add(1);
            } else {
                e[j] = ext_e;
                ex_gc[j] = ex_gc[j].saturating_add(1);
            }

            let open_f = h[j - 1].saturating_sub(gap_open);
            let ext_f = f_val.saturating_sub(gap_ext);
            if open_f >= ext_f {
                f_val = open_f;
                f_sx = sx[j - 1];
                f_sy = sy[j - 1];
                f_mc = mc[j - 1];
                f_gc = gc[j - 1].saturating_add(1);
            } else {
                f_val = ext_f;
                f_gc = f_gc.saturating_add(1);
            }

            let sym_b = (b[j - 1] & 15) as usize;
            let sub = s_row[sym_b];
            let diag_sc = h_diag + sub;

            let mut cur_h = 0i16;
            let mut cur_sx = i as u8;
            let mut cur_sy = j as u8;
            let mut cur_mc = 0u8;
            let mut cur_gc = 0u8;

            if diag_sc > cur_h {
                cur_h = diag_sc;
                if h_diag == 0 {
                    cur_sx = (i - 1) as u8;
                    cur_sy = (j - 1) as u8;
                    cur_mc = if sub > 0 { 1 } else { 0 };
                    cur_gc = 0;
                } else {
                    cur_sx = sx_diag;
                    cur_sy = sy_diag;
                    cur_mc = mc_diag + if sub > 0 { 1 } else { 0 };
                    cur_gc = gc_diag;
                }
            }
            if e[j] > cur_h {
                cur_h = e[j];
                cur_sx = ex_sx[j];
                cur_sy = ex_sy[j];
                cur_mc = ex_mc[j];
                cur_gc = ex_gc[j];
            }
            if f_val > cur_h {
                cur_h = f_val;
                cur_sx = f_sx;
                cur_sy = f_sy;
                cur_mc = f_mc;
                cur_gc = f_gc;
            }

            h_diag = h_up;
            sx_diag = sx_up;
            sy_diag = sy_up;
            mc_diag = mc_up;
            gc_diag = gc_up;

            h[j] = cur_h;
            sx[j] = cur_sx;
            sy[j] = cur_sy;
            mc[j] = cur_mc;
            gc[j] = cur_gc;

            if cur_h > best.score {
                best = LocalAln {
                    score: cur_h,
                    x0: cur_sx,
                    x1: i as u8,
                    y0: cur_sy,
                    y1: j as u8,
                    matches: cur_mc,
                    gaps: cur_gc,
                };
            }
        }
        if y_hi < m {
            h[y_hi + 1] = 0;
            e[y_hi + 1] = NEG_INF;
        }
    }
    best
}

/// 标量纯分数带状 Smith-Waterman（供 `aln_t` 标量回退使用，免跟踪坐标/空位元数据）
#[inline]
fn banded_sw_score_only(
    a: &[u8],
    b: &[u8],
    mat: &SubMat,
    center_off: isize,
    band: isize,
    gap_open: i16,
    gap_ext: i16,
) -> i16 {
    let n = a.len().min(MAX_SLICE);
    let m = b.len().min(MAX_SLICE);
    if n == 0 || m == 0 {
        return 0;
    }
    const NEG_INF: i16 = -16_000;
    let mut h = [0i16; MAX_SLICE + 1];
    let mut e = [NEG_INF; MAX_SLICE + 1];
    let mut best = 0i16;

    for i in 1..(n + 1) {
        let y_lo_i = (i as isize + center_off - band).max(1);
        let y_hi_i = (i as isize + center_off + band).min(m as isize);
        if y_lo_i > y_hi_i {
            continue;
        }
        let y_lo = y_lo_i as usize;
        let y_hi = y_hi_i as usize;
        let mut h_diag = if y_lo == 1 { 0 } else { h[y_lo - 1] };
        if y_lo > 1 {
            h[y_lo - 1] = 0;
            e[y_lo - 1] = NEG_INF;
        }
        let mut h_left = 0i16;
        let mut f_val = NEG_INF;
        let s_row = &mat.s[(a[i - 1] & 15) as usize];

        for j in y_lo..(y_hi + 1) {
            let h_up = h[j];
            let new_e = h_up.saturating_sub(gap_open).max(e[j].saturating_sub(gap_ext));
            e[j] = new_e;
            f_val = h_left.saturating_sub(gap_open).max(f_val.saturating_sub(gap_ext));
            let diag_sc = h_diag + s_row[(b[j - 1] & 15) as usize];
            let cur_h = 0i16.max(diag_sc).max(new_e).max(f_val);
            h_diag = h_up;
            h_left = cur_h;
            h[j] = cur_h;
            if cur_h > best {
                best = cur_h;
            }
        }
        if y_hi < m {
            h[y_hi + 1] = 0;
            e[y_hi + 1] = NEG_INF;
        }
    }
    best
}

/// 朴素零空位精确子串匹配（仅需最高分，免跟踪坐标）
#[inline]
fn exact_ungapped_score(a: &[u8], b: &[u8], mat: &SubMat, center_off: isize) -> i16 {
    let n = a.len().min(MAX_SLICE);
    let m = b.len().min(MAX_SLICE);
    let mut best = 0i16;
    for off in (center_off - 2)..(center_off + 3) {
        let i_start = if off < 0 { (-off) as usize } else { 0 };
        let mut cur_sc = 0i16;
        for i in i_start..n {
            let j_isize = i as isize + off;
            if j_isize < 0 || j_isize >= m as isize {
                break;
            }
            let j = j_isize as usize;
            let sa = a[i] & 15;
            let sb = b[j] & 15;
            if sa != 0 && sa == sb {
                cur_sc += mat.self_info[sa as usize];
                if cur_sc > best {
                    best = cur_sc;
                }
            } else {
                cur_sc = 0;
            }
        }
    }
    best
}

/// AVX2 16 路同步计算 16 对相同 `(n, m, center_off)` 切片的 `aln_l` + `aln_t.score` + `aln_u.score`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sw_batch_x16_avx2(
    a_t: &[[u8; 16]; MAX_SLICE],
    b_t: &[[u8; 16]; MAX_SLICE],
    n: usize,
    m: usize,
    center_off: isize,
    band_loose: isize,
    band_tight: isize,
    mat: &SubMat,
    out_l: &mut [LocalAln; 16],
    out_t: &mut [i16; 16],
    out_u: &mut [i16; 16],
) {
    const NEG_INF: i16 = -16_000;
    let v_zero128 = _mm_setzero_si128();
    let v_one128 = _mm_set1_epi8(1);
    let v_m4_128 = _mm_set1_epi8(-4);
    let v_m2_128 = _mm_set1_epi8(-2);
    let v_self_lut = _mm_loadu_si128(mat.self_info_i8.as_ptr() as *const __m128i);
    let v_adj_lut = _mm_loadu_si128(mat.adj_info_i8.as_ptr() as *const __m128i);
    let ordered = mat.ordered_tiers;

    let v_zero = _mm256_setzero_si256();
    let v_neg_inf = _mm256_set1_epi16(NEG_INF);
    let v_mc_one = _mm256_set1_epi16(1);
    let v_gc_one = _mm256_set1_epi16(0x0100u16 as i16);

    // 1. Loose banded SW with full metadata (sx, sy, mc, gc) — bit-exact tie-breaking
    {
        let v_go = _mm256_set1_epi16(2);
        let v_ge = _mm256_set1_epi16(1);
        let mut h = [v_zero; MAX_SLICE + 1];
        let mut e = [v_neg_inf; MAX_SLICE + 1];
        let mut sxy = [v_zero; MAX_SLICE + 1];
        let mut mgc = [v_zero; MAX_SLICE + 1];
        let mut ex_sxy = [v_zero; MAX_SLICE + 1];
        let mut ex_mgc = [v_zero; MAX_SLICE + 1];
        for j in 0..(m + 1) {
            sxy[j] = _mm256_set1_epi16(((j as u16) << 8) as i16);
        }

        let mut best_sc = v_zero;
        let mut best_sxy = v_zero;
        let mut best_mgc = v_zero;
        let mut best_exy = v_zero;

        for i in 1..(n + 1) {
            let y_lo_i = (i as isize + center_off - band_loose).max(1);
            let y_hi_i = (i as isize + center_off + band_loose).min(m as isize);
            if y_lo_i > y_hi_i {
                continue;
            }
            let y_lo = y_lo_i as usize;
            let y_hi = y_hi_i as usize;

            let (mut h_diag, mut sxy_diag, mut mgc_diag) = if y_lo == 1 {
                (v_zero, _mm256_set1_epi16((i - 1) as i16), v_zero)
            } else {
                let hd = h[y_lo - 1];
                let sd = sxy[y_lo - 1];
                let md = mgc[y_lo - 1];
                h[y_lo - 1] = v_zero;
                e[y_lo - 1] = v_neg_inf;
                (hd, sd, md)
            };

            let mut h_left = h[y_lo - 1];
            let mut sxy_left = sxy[y_lo - 1];
            let mut mgc_left = mgc[y_lo - 1];
            let mut f_val = v_neg_inf;
            let mut f_sxy = v_zero;
            let mut f_mgc = v_zero;

            let va = _mm_loadu_si128(a_t[i - 1].as_ptr() as *const __m128i);
            let a_zero = _mm_cmpeq_epi8(va, v_zero128);
            let self_sc = _mm_shuffle_epi8(v_self_lut, va);
            let i_u16 = i as u16;
            let im1_u16 = (i - 1) as u16;

            for j in y_lo..(y_hi + 1) {
                let h_up = h[j];
                let sxy_up = sxy[j];
                let mgc_up = mgc[j];

                // E[i, j]: open_e >= ext_e -> pick open_e, else ext_e
                let open_e = _mm256_subs_epi16(h_up, v_go);
                let ext_e = _mm256_subs_epi16(e[j], v_ge);
                let pick_ext_e = _mm256_cmpgt_epi16(ext_e, open_e);
                let new_e = _mm256_blendv_epi8(open_e, ext_e, pick_ext_e);
                let new_esxy = _mm256_blendv_epi8(sxy_up, ex_sxy[j], pick_ext_e);
                let new_emgc = _mm256_adds_epu8(
                    _mm256_blendv_epi8(mgc_up, ex_mgc[j], pick_ext_e),
                    v_gc_one,
                );
                e[j] = new_e;
                ex_sxy[j] = new_esxy;
                ex_mgc[j] = new_emgc;

                // F[i, j]: open_f >= ext_f -> pick open_f, else ext_f
                let open_f = _mm256_subs_epi16(h_left, v_go);
                let ext_f = _mm256_subs_epi16(f_val, v_ge);
                let pick_ext_f = _mm256_cmpgt_epi16(ext_f, open_f);
                f_val = _mm256_blendv_epi8(open_f, ext_f, pick_ext_f);
                f_sxy = _mm256_blendv_epi8(sxy_left, f_sxy, pick_ext_f);
                f_mgc = _mm256_adds_epu8(
                    _mm256_blendv_epi8(mgc_left, f_mgc, pick_ext_f),
                    v_gc_one,
                );

                // Substitution score for 16 lanes in registers (vpshufb)
                let vb = _mm_loadu_si128(b_t[j - 1].as_ptr() as *const __m128i);
                let eq = _mm_cmpeq_epi8(va, vb);
                let any_zero = _mm_or_si128(a_zero, _mm_cmpeq_epi8(vb, v_zero128));
                let mut sub8 = _mm_blendv_epi8(v_m4_128, v_m2_128, any_zero);
                if ordered {
                    let mn = _mm_min_epu8(va, vb);
                    let mx = _mm_max_epu8(va, vb);
                    let diff1 = _mm_cmpeq_epi8(_mm_sub_epi8(mx, mn), v_one128);
                    let ge2 = _mm_cmpgt_epi8(mn, v_one128);
                    let is_adj = _mm_and_si128(diff1, ge2);
                    let adj_sc = _mm_shuffle_epi8(v_adj_lut, mn);
                    sub8 = _mm_blendv_epi8(sub8, adj_sc, is_adj);
                }
                sub8 = _mm_blendv_epi8(sub8, self_sc, eq);
                let sub16 = _mm256_cvtepi8_epi16(sub8);

                // Diag state
                let diag_sc = _mm256_add_epi16(h_diag, sub16);
                let diag_zero = _mm256_cmpeq_epi16(h_diag, v_zero);
                let mc_inc = _mm256_and_si256(_mm256_cmpgt_epi16(sub16, v_zero), v_mc_one);
                let d_sxy0 = _mm256_set1_epi16(((((j - 1) as u16) << 8) | im1_u16) as i16);
                let d_sxy = _mm256_blendv_epi8(sxy_diag, d_sxy0, diag_zero);
                let d_mgc = _mm256_blendv_epi8(_mm256_adds_epu8(mgc_diag, mc_inc), mc_inc, diag_zero);

                // 0 vs Diag vs E vs F (strict > tie-breaking)
                let m_diag = _mm256_cmpgt_epi16(diag_sc, v_zero);
                let cur_ij = _mm256_set1_epi16((((j as u16) << 8) | i_u16) as i16);
                let mut cur_h = _mm256_and_si256(diag_sc, m_diag);
                let mut cur_sxy = _mm256_blendv_epi8(cur_ij, d_sxy, m_diag);
                let mut cur_mgc = _mm256_and_si256(d_mgc, m_diag);

                let m_e = _mm256_cmpgt_epi16(new_e, cur_h);
                cur_h = _mm256_blendv_epi8(cur_h, new_e, m_e);
                cur_sxy = _mm256_blendv_epi8(cur_sxy, new_esxy, m_e);
                cur_mgc = _mm256_blendv_epi8(cur_mgc, new_emgc, m_e);

                let m_f = _mm256_cmpgt_epi16(f_val, cur_h);
                cur_h = _mm256_blendv_epi8(cur_h, f_val, m_f);
                cur_sxy = _mm256_blendv_epi8(cur_sxy, f_sxy, m_f);
                cur_mgc = _mm256_blendv_epi8(cur_mgc, f_mgc, m_f);

                h_diag = h_up;
                sxy_diag = sxy_up;
                mgc_diag = mgc_up;
                h_left = cur_h;
                sxy_left = cur_sxy;
                mgc_left = cur_mgc;

                h[j] = cur_h;
                sxy[j] = cur_sxy;
                mgc[j] = cur_mgc;

                let m_best = _mm256_cmpgt_epi16(cur_h, best_sc);
                best_sc = _mm256_blendv_epi8(best_sc, cur_h, m_best);
                best_sxy = _mm256_blendv_epi8(best_sxy, cur_sxy, m_best);
                best_mgc = _mm256_blendv_epi8(best_mgc, cur_mgc, m_best);
                best_exy = _mm256_blendv_epi8(best_exy, cur_ij, m_best);
            }
            if y_hi < m {
                h[y_hi + 1] = v_zero;
                e[y_hi + 1] = v_neg_inf;
            }
        }

        let mut sc_arr = [0i16; 16];
        let mut sxy_arr = [0u16; 16];
        let mut mgc_arr = [0u16; 16];
        let mut exy_arr = [0u16; 16];
        _mm256_storeu_si256(sc_arr.as_mut_ptr() as *mut __m256i, best_sc);
        _mm256_storeu_si256(sxy_arr.as_mut_ptr() as *mut __m256i, best_sxy);
        _mm256_storeu_si256(mgc_arr.as_mut_ptr() as *mut __m256i, best_mgc);
        _mm256_storeu_si256(exy_arr.as_mut_ptr() as *mut __m256i, best_exy);
        for k in 0..16 {
            out_l[k] = LocalAln {
                score: sc_arr[k],
                x0: (sxy_arr[k] & 0xFF) as u8,
                y0: (sxy_arr[k] >> 8) as u8,
                x1: (exy_arr[k] & 0xFF) as u8,
                y1: (exy_arr[k] >> 8) as u8,
                matches: (mgc_arr[k] & 0xFF) as u8,
                gaps: (mgc_arr[k] >> 8) as u8,
            };
        }
    }

    // 2. Tight banded SW (score-only! Ultra-compact 16-lane AVX2)
    {
        let v_go = _mm256_set1_epi16(5);
        let v_ge = _mm256_set1_epi16(3);
        let mut h = [v_zero; MAX_SLICE + 1];
        let mut e = [v_neg_inf; MAX_SLICE + 1];
        let mut best_sc = v_zero;

        for i in 1..(n + 1) {
            let y_lo_i = (i as isize + center_off - band_tight).max(1);
            let y_hi_i = (i as isize + center_off + band_tight).min(m as isize);
            if y_lo_i > y_hi_i {
                continue;
            }
            let y_lo = y_lo_i as usize;
            let y_hi = y_hi_i as usize;

            let mut h_diag = if y_lo == 1 {
                v_zero
            } else {
                let hd = h[y_lo - 1];
                h[y_lo - 1] = v_zero;
                e[y_lo - 1] = v_neg_inf;
                hd
            };
            let mut h_left = v_zero;
            let mut f_val = v_neg_inf;

            let va = _mm_loadu_si128(a_t[i - 1].as_ptr() as *const __m128i);
            let a_zero = _mm_cmpeq_epi8(va, v_zero128);
            let self_sc = _mm_shuffle_epi8(v_self_lut, va);

            for j in y_lo..(y_hi + 1) {
                let h_up = h[j];
                let new_e = _mm256_max_epi16(_mm256_subs_epi16(h_up, v_go), _mm256_subs_epi16(e[j], v_ge));
                e[j] = new_e;
                f_val = _mm256_max_epi16(_mm256_subs_epi16(h_left, v_go), _mm256_subs_epi16(f_val, v_ge));

                let vb = _mm_loadu_si128(b_t[j - 1].as_ptr() as *const __m128i);
                let eq = _mm_cmpeq_epi8(va, vb);
                let any_zero = _mm_or_si128(a_zero, _mm_cmpeq_epi8(vb, v_zero128));
                let mut sub8 = _mm_blendv_epi8(v_m4_128, v_m2_128, any_zero);
                if ordered {
                    let mn = _mm_min_epu8(va, vb);
                    let mx = _mm_max_epu8(va, vb);
                    let is_adj = _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_sub_epi8(mx, mn), v_one128),
                        _mm_cmpgt_epi8(mn, v_one128),
                    );
                    sub8 = _mm_blendv_epi8(sub8, _mm_shuffle_epi8(v_adj_lut, mn), is_adj);
                }
                sub8 = _mm_blendv_epi8(sub8, self_sc, eq);
                let diag_sc = _mm256_add_epi16(h_diag, _mm256_cvtepi8_epi16(sub8));

                let cur_h = _mm256_max_epi16(
                    _mm256_max_epi16(v_zero, diag_sc),
                    _mm256_max_epi16(new_e, f_val),
                );
                h_diag = h_up;
                h_left = cur_h;
                h[j] = cur_h;
                best_sc = _mm256_max_epi16(best_sc, cur_h);
            }
            if y_hi < m {
                h[y_hi + 1] = v_zero;
                e[y_hi + 1] = v_neg_inf;
            }
        }
        _mm256_storeu_si256(out_t.as_mut_ptr() as *mut __m256i, best_sc);
    }

    // 3. Exact ungapped local (score-only, 16-lane AVX2)
    {
        let mut best_u = v_zero;
        for off in (center_off - 2)..(center_off + 3) {
            let i_start = if off < 0 { (-off) as usize } else { 0 };
            let mut cur_sc = v_zero;
            for i in i_start..n {
                let j_isize = i as isize + off;
                if j_isize < 0 || j_isize >= m as isize {
                    break;
                }
                let j = j_isize as usize;
                let va = _mm_loadu_si128(a_t[i].as_ptr() as *const __m128i);
                let vb = _mm_loadu_si128(b_t[j].as_ptr() as *const __m128i);
                let eq = _mm_cmpeq_epi8(va, vb);
                let nz = _mm_andnot_si128(_mm_cmpeq_epi8(va, v_zero128), eq);
                let sc8 = _mm_and_si128(_mm_shuffle_epi8(v_self_lut, va), nz);
                let nz16 = _mm256_cvtepi8_epi16(nz); // 0xFFFF where match else 0
                let sc16 = _mm256_cvtepi8_epi16(sc8);
                cur_sc = _mm256_and_si256(_mm256_add_epi16(cur_sc, sc16), nz16);
                best_u = _mm256_max_epi16(best_u, cur_sc);
            }
        }
        _mm256_storeu_si256(out_u.as_mut_ptr() as *mut __m256i, best_u);
    }
}

/// 单次扫描 + 稀疏正对表 + 查表计算全部 3 个 band 的解析背景期望（逐位等价于原 3 次调用）
#[inline]
fn analytical_bg_expected_all3(a: &[u8], b: &[u8], mat: &SubMat) -> (f32, f32, f32) {
    if a.is_empty() || b.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut fa = [0u16; ALPHA_CAP];
    let mut fb = [0u16; ALPHA_CAP];
    let (mut na, mut nb) = (0u16, 0u16);
    for &x in a {
        let k = (x & 15) as usize;
        if k > 0 {
            fa[k] += 1;
            na += 1;
        }
    }
    for &y in b {
        let k = (y & 15) as usize;
        if k > 0 {
            fb[k] += 1;
            nb += 1;
        }
    }
    if na == 0 || nb == 0 {
        return (0.0, 0.0, 0.0);
    }
    let denom = (na as f32) * (nb as f32);
    let (mut mu, mut m2) = (0.0f32, 0.0f32);
    for idx in 0..mat.n_pos_pairs {
        let (x, y, ps) = mat.pos_pairs[idx];
        let fx = fa[x as usize];
        let fy = fb[y as usize];
        if fx != 0 && fy != 0 {
            let p = ((fx as f32) * (fy as f32)) / denom;
            mu += p * ps;
            m2 += p * ps * ps;
        }
    }
    let var = (m2 - mu * mu).max(0.25);
    let sigma = var.sqrt();
    let kmin = (na.min(nb) as usize).min(MAX_SLICE);
    let base = mu * mat.sqrt_tab[kmin] * 1.45;
    (
        base + sigma * mat.ln_eff_loose[kmin] * 0.95,
        base + sigma * mat.ln_eff_tight[kmin] * 0.95,
        base + sigma * mat.ln_eff_exact[kmin] * 0.95,
    )
}

#[derive(Clone, Copy, Default)]
struct PairEval {
    peer: u16,
    ex_loose: f32,
    ex_tight: f32,
    ex_exact: f32,
    dp_gain: f32,
    gap_rate: f32,
    i0: u16,
    i1: u16,
    dt_sec: i32,
    peer_net_dir: f32,
}

#[inline]
fn finish_pair_eval(
    si: &Seq10<'_>,
    sj: &Seq10<'_>,
    s_i: usize,
    e_i: usize,
    s_j: usize,
    e_j: usize,
    peer: u16,
    mat: &SubMat,
    aln_l: LocalAln,
    score_t: i16,
    score_u: i16,
) -> PairEval {
    let ni = si.letters.len();
    let mj = sj.letters.len();
    let sub_a = &si.letters[s_i..e_i];
    let sub_b = &sj.letters[s_j..e_j];

    let (bg_l, bg_t, bg_u) = analytical_bg_expected_all3(sub_a, sub_b, mat);

    let scale = 10.0f32;
    let ex_loose = (aln_l.score as f32 - bg_l) / scale;
    let ex_tight = (score_t as f32 - bg_t) / scale;
    let ex_exact = (score_u as f32 - bg_u) / scale;

    let gx0 = (s_i + aln_l.x0 as usize).min(ni.saturating_sub(1));
    let gx1 = (s_i + aln_l.x1 as usize).min(ni);
    let gy0 = (s_j + aln_l.y0 as usize).min(mj.saturating_sub(1));
    let gy1 = (s_j + aln_l.y1 as usize).min(mj);

    let span_steps = (aln_l.matches as f32 + aln_l.gaps as f32).max(1.0);
    let gap_rate = (aln_l.gaps as f32) / span_steps;
    let dt_sec = (si.t_sec[gx0] as i32) - (sj.t_sec[gy0] as i32);

    let (mut p_buy, mut p_sell) = (0.0f32, 0.0f32);
    for idx in gy0..gy1.max(gy0) {
        if sj.dir[idx] > 0 {
            p_buy += sj.amt_k[idx];
        } else if sj.dir[idx] < 0 {
            p_sell += sj.amt_k[idx];
        }
    }
    let peer_net_dir = if p_buy + p_sell > 0.0 {
        (p_buy - p_sell) / (p_buy + p_sell)
    } else {
        0.0
    };

    PairEval {
        peer,
        ex_loose,
        ex_tight,
        ex_exact,
        dp_gain: ((aln_l.score - score_u) as f32) / scale,
        gap_rate,
        i0: gx0 as u16,
        i1: gx1 as u16,
        dt_sec,
        peer_net_dir,
    }
}

#[inline]
fn eval_pair_scalar(
    si: &Seq10<'_>,
    sj: &Seq10<'_>,
    s_i: usize,
    e_i: usize,
    s_j: usize,
    e_j: usize,
    center_off: isize,
    peer: u16,
    mat: &SubMat,
    band_loose: isize,
    band_tight: isize,
) -> PairEval {
    let sub_a = &si.letters[s_i..e_i];
    let sub_b = &sj.letters[s_j..e_j];
    let aln_l = banded_sw_local(sub_a, sub_b, mat, center_off, band_loose, 2, 1);
    let score_t = banded_sw_score_only(sub_a, sub_b, mat, center_off, band_tight, 5, 3);
    let score_u = exact_ungapped_score(sub_a, sub_b, mat, center_off);
    finish_pair_eval(si, sj, s_i, e_i, s_j, e_j, peer, mat, aln_l, score_t, score_u)
}

#[derive(Clone, Copy, Default)]
struct CandAnchor {
    peer: u16,
    s_i: u16,
    e_i: u16,
    s_j: u16,
    e_j: u16,
    off: i16,
    valid: bool,
}

/// 批量评估一只股票的 `<= 24` 个候选同伴：相同 `(n, m, center_off)` 走 16 路 AVX2 批核，其余边缘对走标量回退。
fn eval_pairs_batched(
    si: &Seq10<'_>,
    seqs: &[Option<Seq10<'_>>],
    cands: &[(u16, u16, u16)], // (peer_u16, anchor_i, anchor_j)
    mat: &SubMat,
    is_bar: bool,
) -> Vec<PairEval> {
    let k_tot = cands.len();
    if k_tot == 0 {
        return Vec::new();
    }
    let ni = si.letters.len();
    let band_loose = if is_bar { 8isize } else { 14isize };
    let band_tight = if is_bar { 3isize } else { 5isize };
    const HALF_L: usize = 24;
    const HALF_R: usize = 36;

    let mut prep = [CandAnchor::default(); TOP_K_MARKET];
    let mut n_valid = 0usize;
    for idx in 0..k_tot {
        let (peer, pi_u16, pj_u16) = cands[idx];
        let j = peer as usize;
        let Some(sj) = seqs[j] else { continue };
        let mj = sj.letters.len();
        if ni == 0 || mj == 0 {
            prep[n_valid] = CandAnchor { peer, s_i: 0, e_i: 0, s_j: 0, e_j: 0, off: 0, valid: false };
            n_valid += 1;
            continue;
        }
        let pos_i = pi_u16 as usize;
        let pos_j = pj_u16 as usize;
        let s_i = pos_i.saturating_sub(HALF_L);
        let e_i = (s_i + HALF_L + HALF_R).min(ni);
        let s_j = pos_j.saturating_sub(HALF_L);
        let e_j = (s_j + HALF_L + HALF_R).min(mj);
        let off = ((pos_j - s_j) as isize - (pos_i - s_i) as isize) as i16;
        prep[n_valid] = CandAnchor {
            peer,
            s_i: s_i as u16,
            e_i: e_i as u16,
            s_j: s_j as u16,
            e_j: e_j as u16,
            off,
            valid: true,
        };
        n_valid += 1;
    }

    let mut res = vec![PairEval::default(); n_valid];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    if !use_avx2 || n_valid < 2 {
        for idx in 0..n_valid {
            let ca = prep[idx];
            if !ca.valid {
                continue;
            }
            let sj = seqs[ca.peer as usize].unwrap();
            res[idx] = eval_pair_scalar(
                si,
                &sj,
                ca.s_i as usize,
                ca.e_i as usize,
                ca.s_j as usize,
                ca.e_j as usize,
                ca.off as isize,
                ca.peer,
                mat,
                band_loose,
                band_tight,
            );
        }
        return res;
    }

    // 选出最常见形状 `(n, m, off)` 做 16 路 SIMD 批处理（绝大多数情形是 `(60, 60, 0)` 或短窗 `(n_bars, n_bars, 0)`）
    let mut done = [false; TOP_K_MARKET];
    let mut std_idx = [0usize; TOP_K_MARKET];
    let mut n_std = 0usize;

    // 统计是否多数为 `(60, 60, 0)`，否则取首个有效对的形状作为主批形状
    let mut mode_n = 60usize;
    let mut mode_m = 60usize;
    let mut mode_off = 0i16;
    if ni < 60 {
        for idx in 0..n_valid {
            if prep[idx].valid {
                mode_n = (prep[idx].e_i - prep[idx].s_i) as usize;
                mode_m = (prep[idx].e_j - prep[idx].s_j) as usize;
                mode_off = prep[idx].off;
                break;
            }
        }
    }
    for idx in 0..n_valid {
        let ca = prep[idx];
        if ca.valid
            && (ca.e_i - ca.s_i) as usize == mode_n
            && (ca.e_j - ca.s_j) as usize == mode_m
            && ca.off == mode_off
        {
            std_idx[n_std] = idx;
            n_std += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if n_std >= 2 && mode_n > 0 && mode_m > 0 && mode_n <= MAX_SLICE && mode_m <= MAX_SLICE {
        let mut a_t = [[0u8; 16]; MAX_SLICE];
        let mut b_t = [[0u8; 16]; MAX_SLICE];
        let mut out_l = [LocalAln::default(); 16];
        let mut out_t = [0i16; 16];
        let mut out_u = [0i16; 16];

        let mut offset = 0usize;
        while offset < n_std {
            let chunk = (n_std - offset).min(16);
            if chunk == 1 {
                break; // 剩余单个走标量
            }
            for lane in 0..chunk {
                let ca = prep[std_idx[offset + lane]];
                let sa = &si.letters[ca.s_i as usize..ca.e_i as usize];
                let sj = seqs[ca.peer as usize].unwrap();
                let sb = &sj.letters[ca.s_j as usize..ca.e_j as usize];
                for t in 0..mode_n {
                    a_t[t][lane] = sa[t] & 15;
                }
                for t in 0..mode_m {
                    b_t[t][lane] = sb[t] & 15;
                }
            }
            // 空余通道填 0（安全无越界，结果不读取）
            for lane in chunk..16 {
                for t in 0..mode_n {
                    a_t[t][lane] = 0;
                }
                for t in 0..mode_m {
                    b_t[t][lane] = 0;
                }
            }
            unsafe {
                sw_batch_x16_avx2(
                    &a_t,
                    &b_t,
                    mode_n,
                    mode_m,
                    mode_off as isize,
                    band_loose,
                    band_tight,
                    mat,
                    &mut out_l,
                    &mut out_t,
                    &mut out_u,
                );
            }
            for lane in 0..chunk {
                let idx = std_idx[offset + lane];
                let ca = prep[idx];
                let sj = seqs[ca.peer as usize].unwrap();
                res[idx] = finish_pair_eval(
                    si,
                    &sj,
                    ca.s_i as usize,
                    ca.e_i as usize,
                    ca.s_j as usize,
                    ca.e_j as usize,
                    ca.peer,
                    mat,
                    out_l[lane],
                    out_t[lane],
                    out_u[lane],
                );
                done[idx] = true;
            }
            offset += chunk;
        }
    }

    for idx in 0..n_valid {
        if done[idx] || !prep[idx].valid {
            continue;
        }
        let ca = prep[idx];
        let sj = seqs[ca.peer as usize].unwrap();
        res[idx] = eval_pair_scalar(
            si,
            &sj,
            ca.s_i as usize,
            ca.e_i as usize,
            ca.s_j as usize,
            ca.e_j as usize,
            ca.off as isize,
            ca.peer,
            mat,
            band_loose,
            band_tight,
        );
    }
    res
}

/// 截面辅助元信息（前一日市值分档、申万一级行业、宽基成分组、各组市场基准占比）
pub struct CrossMeta {
    pub ind: Vec<i16>,       // 1..=31, -1 为缺失
    pub idx_tier: Vec<i16>,  // 0:CSI300, 1:CSI500/A500, 2:CSI1000, 3:CSI2000, 4:其他
    pub idx_mask: Vec<u8>,   // bit0:300, bit1:500, bit2:1000, bit3:2000, bit4:A500
    pub cap_decile: Vec<i16>,// 0..10, -1 为缺失
    pub cap_bin20: Vec<i16>, // 0..20, -1 为缺失
    pub ind_share: [f32; 32],
    pub idx_share: [f32; 5],
}

struct MarketScratch {
    cand_w: Vec<f32>,
    best_w: Vec<f32>,
    anchor_i: Vec<u16>,
    anchor_j: Vec<u16>,
    touched: Vec<u16>,
}

impl MarketScratch {
    fn new(m: usize) -> Self {
        Self {
            cand_w: vec![0.0f32; m],
            best_w: vec![0.0f32; m],
            anchor_i: vec![0u16; m],
            anchor_j: vec![0u16; m],
            touched: Vec::with_capacity(512),
        }
    }
}

/// 计算单个 (序列 s, 时段 w) 在全市场上的 24 个特征列（返回 m × 24 展平数组及可选共享种子表）
pub fn compute_slice_market(
    seqs: &[Option<Seq10<'_>>],
    wstats: &[WinStat],
    meta: &CrossMeta,
    spec: &StreamSpec,
    win_len_sec: f32,
    keep_seeds: bool,
) -> (Vec<f32>, Option<SliceSeeds>) {
    let m = seqs.len();
    let mut out = vec![f32::NAN; m * N_FEATS];
    let valid_stocks: Vec<usize> = (0..m).filter(|&i| seqs[i].is_some()).collect();
    if valid_stocks.len() < 8 {
        let kept = if keep_seeds { Some(build_slice_seeds(seqs, spec)) } else { None };
        return (out, kept);
    }

    let slice_seeds = build_slice_seeds(seqs, spec);
    let mat = &slice_seeds.mat;

    // 1. 平坦 4096 桶 CSR 计数排序倒排表（单次堆分配，取代 4096 个 Vec）
    let mut counts = [0u32; N_SEED_BUCKETS];
    let mut total_hits = 0usize;
    for &i in &valid_stocks {
        for sd in slice_seeds.stock_seeds(i) {
            counts[sd.key as usize] += 1;
            total_hits += 1;
        }
    }
    let mut bkt_off = [0u32; N_SEED_BUCKETS + 1];
    let mut acc = 0u32;
    for k in 0..N_SEED_BUCKETS {
        bkt_off[k] = acc;
        acc += counts[k];
    }
    bkt_off[N_SEED_BUCKETS] = acc;

    let mut bkt_hits = vec![SeedHit { stock: 0, pos: 0, t_sec: 0 }; total_hits];
    let mut write_pos = [0u32; N_SEED_BUCKETS];
    write_pos.copy_from_slice(&bkt_off[..N_SEED_BUCKETS]);
    for &i in &valid_stocks {
        let st = i as u16;
        for sd in slice_seeds.stock_seeds(i) {
            let k = sd.key as usize;
            let p = write_pos[k] as usize;
            bkt_hits[p] = SeedHit { stock: st, pos: sd.pos, t_sec: sd.t_sec };
            write_pos[k] = (p + 1) as u32;
        }
    }

    let mut idf = [0.0f32; N_SEED_BUCKETS];
    let mut df_cnt = [0u16; N_SEED_BUCKETS];
    let max_df = (valid_stocks.len() / 6).max(120) as u16;
    let mut seen_stamp = vec![0u16; m];
    for k in 0..N_SEED_BUCKETS {
        let lo = bkt_off[k] as usize;
        let hi = bkt_off[k + 1] as usize;
        if lo == hi {
            continue;
        }
        let bkt = &mut bkt_hits[lo..hi];
        bkt.sort_unstable_by(|a, b| {
            a.t_sec.cmp(&b.t_sec).then(a.stock.cmp(&b.stock)).then(a.pos.cmp(&b.pos))
        });
        let stamp = (k + 1) as u16;
        let mut df = 0u16;
        for h in bkt.iter() {
            let s_idx = h.stock as usize;
            if seen_stamp[s_idx] != stamp {
                seen_stamp[s_idx] = stamp;
                df += 1;
            }
        }
        df_cnt[k] = df;
        if df >= 2 && df <= max_df {
            idf[k] = ((valid_stocks.len() as f32 + 1.0) / (df as f32 + 1.0)).ln();
        }
    }

    // 活跃度排序表：为种子稀少股票补充相近活跃度对照候选，确保全市场覆盖连续平滑
    let mut act_order = valid_stocks.clone();
    act_order.sort_unstable_by(|&a, &b| {
        wstats[a]
            .n_trade
            .total_cmp(&wstats[b].n_trade)
            .then_with(|| a.cmp(&b))
    });
    let mut act_rank_pos = vec![0usize; m];
    for (pos, &idx) in act_order.iter().enumerate() {
        act_rank_pos[idx] = pos;
    }

    // 2. 并行对每只有效股票做 BLAST 种子召回 + Top-K 16 路 AVX2 批并行动态规划对齐
    let evals_per_stock: Vec<Vec<PairEval>> = (0..m)
        .into_par_iter()
        .map_init(
            || MarketScratch::new(m),
            |sc, i| {
                let Some(si) = seqs[i] else { return Vec::new() };
                for sd in slice_seeds.stock_seeds(i) {
                    let k = sd.key as usize;
                    let w_idf = idf[k];
                    if w_idf <= 0.0 {
                        continue;
                    }
                    let lo_b = bkt_off[k] as usize;
                    let hi_b = bkt_off[k + 1] as usize;
                    let bkt = &bkt_hits[lo_b..hi_b];

                    // 同步时间窗扫描 (±180s)
                    let lo_t = sd.t_sec.saturating_sub(180);
                    let hi_t = sd.t_sec.saturating_add(180);
                    let p_lo = bkt.partition_point(|h| h.t_sec < lo_t);
                    let p_hi = bkt.partition_point(|h| h.t_sec <= hi_t);
                    let span = p_hi.saturating_sub(p_lo);
                    let step = if span > 48 { span / 48 } else { 1 };
                    let mut idx = p_lo;
                    let w_hit_sync = w_idf * 1.5;
                    while idx < p_hi {
                        let h = bkt[idx];
                        let j = h.stock as usize;
                        if j != i {
                            if sc.cand_w[j] == 0.0 {
                                sc.touched.push(h.stock);
                            }
                            sc.cand_w[j] += w_hit_sync;
                            if w_hit_sync > sc.best_w[j] {
                                sc.best_w[j] = w_hit_sync;
                                sc.anchor_i[j] = sd.pos;
                                sc.anchor_j[j] = h.pos;
                            }
                        }
                        idx += step;
                    }
                    // 高特异稀有种子跨时段轮动扫描
                    if df_cnt[k] <= 64 {
                        for h in bkt {
                            let j = h.stock as usize;
                            if j != i {
                                if sc.cand_w[j] == 0.0 {
                                    sc.touched.push(h.stock);
                                }
                                sc.cand_w[j] += w_idf;
                                if w_idf > sc.best_w[j] {
                                    sc.best_w[j] = w_idf;
                                    sc.anchor_i[j] = sd.pos;
                                    sc.anchor_j[j] = h.pos;
                                }
                            }
                        }
                    }
                }

                let cmp = |&a: &u16, &b: &u16| {
                    sc.cand_w[b as usize]
                        .total_cmp(&sc.cand_w[a as usize])
                        .then_with(|| a.cmp(&b))
                };
                if sc.touched.len() > TOP_K_MARKET {
                    sc.touched.select_nth_unstable_by(TOP_K_MARKET, cmp);
                    sc.touched[..TOP_K_MARKET].sort_unstable_by(cmp);
                } else {
                    sc.touched.sort_unstable_by(cmp);
                }

                let mut top_cands = [(0u16, 0u16, 0u16); TOP_K_MARKET];
                let mut n_top = sc.touched.len().min(TOP_K_MARKET);
                for pos in 0..n_top {
                    let ju16 = sc.touched[pos];
                    let j = ju16 as usize;
                    top_cands[pos] = (ju16, sc.anchor_i[j], sc.anchor_j[j]);
                }

                // 仅清零 touched 槽位，O(|touched|) 归零供下只股票零分配复用
                for &ju16 in &sc.touched {
                    let j = ju16 as usize;
                    sc.cand_w[j] = 0.0;
                    sc.best_w[j] = 0.0;
                }
                sc.touched.clear();

                // 若种子候选不足 8 只，按相近活跃度确定性补齐至最多 8 只
                if n_top < 8 {
                    let rp = act_rank_pos[i];
                    let pi_mid = (si.letters.len() / 2) as u16;
                    for delta in 1..20usize {
                        if n_top >= 8 {
                            break;
                        }
                        for cand_rp in [rp.wrapping_sub(delta), rp + delta] {
                            if cand_rp < act_order.len() {
                                let j = act_order[cand_rp];
                                let ju16 = j as u16;
                                if j != i && !top_cands[..n_top].iter().any(|x| x.0 == ju16) {
                                    let pj_mid = seqs[j].map(|s| (s.letters.len() / 2) as u16).unwrap_or(0);
                                    top_cands[n_top] = (ju16, pi_mid, pj_mid);
                                    n_top += 1;
                                    if n_top >= 8 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                eval_pairs_batched(&si, seqs, &top_cands[..n_top], mat, spec.is_bar)
            },
        )
        .collect();

    // 3. 构建对称化的显著机构篮子网络度数（供二阶篮子枢纽度 bask_hub_deg 计算）
    let mut sig_deg = vec![0u16; m];
    for i in 0..m {
        let mut c = 0u16;
        for ev in &evals_per_stock[i] {
            if ev.ex_loose >= SIG_EX_THRES {
                c = c.saturating_add(1);
            }
        }
        sig_deg[i] = c;
    }

    // 4. 在 Rust 内直接降维合成为每股 24 个特征（栈数组 + 位图零堆分配）
    out.par_chunks_mut(N_FEATS).enumerate().for_each(|(i, row)| {
        let Some(si) = seqs[i] else { return };
        let evs = &evals_per_stock[i];
        if evs.is_empty() {
            return;
        }
        let k_ev = evs.len();
        let mut sorted_loose = [PairEval::default(); TOP_K_MARKET];
        sorted_loose[..k_ev].copy_from_slice(evs);
        let sl = &mut sorted_loose[..k_ev];
        sl.sort_unstable_by(|a, b| {
            b.ex_loose.total_cmp(&a.ex_loose).then_with(|| a.peer.cmp(&b.peer))
        });

        let mut sorted_exact = [0.0f32; TOP_K_MARKET];
        for idx in 0..k_ev {
            sorted_exact[idx] = evs[idx].ex_exact;
        }
        let se = &mut sorted_exact[..k_ev];
        se.sort_unstable_by(|a, b| b.total_cmp(a));

        let deg_loose = sl.iter().filter(|x| x.ex_loose >= SIG_EX_THRES).count();
        let deg_tight = sl.iter().filter(|x| x.ex_tight >= SIG_EX_THRES).count();
        let deg_exact = sl.iter().filter(|x| x.ex_exact >= SIG_EX_THRES).count();

        row[0] = (1.0 + deg_loose as f32).ln();
        row[1] = (1.0 + deg_tight as f32).ln();

        let top_n = k_ev.min(5);
        row[3] = sl[0].ex_loose;
        row[4] = sl[..top_n].iter().map(|x| x.ex_loose).sum::<f32>() / (top_n as f32);
        row[5] = sl.iter().map(|x| x.ex_loose).sum::<f32>() / (k_ev as f32);
        row[6] = sl.iter().map(|x| x.dp_gain).fold(f32::NEG_INFINITY, f32::max);

        let active_set: &[PairEval] = if deg_loose > 0 {
            &sl[..deg_loose]
        } else {
            &sl[..k_ev.min(5)]
        };

        let mut w_sum = 0.0f32;
        let mut hub_acc = 0.0f32;
        let mut gap_acc = 0.0f32;
        let mut peer_bs_acc = 0.0f32;
        let mut same_ind_w = 0.0f32;
        let mut valid_ind_w = 0.0f32;
        let mut same_idx_w = 0.0f32;
        let mut same_cap_w = 0.0f32;
        let mut valid_cap_w = 0.0f32;
        let mut ind_w_bins = [0.0f32; 32];
        let mut ret_peer_acc = 0.0f32;
        let mut ret_peer_w = 0.0f32;
        let mut imb_peer_acc = 0.0f32;
        let mut imb_peer_w = 0.0f32;
        let mut sync60_w = 0.0f32;
        let mut lag_acc = 0.0f32;
        let mut abs_dt_acc = 0.0f32;

        // 栈位图统计显著篮子覆盖的本股成交额与买卖金额（n_len <= 4096 零堆分配）
        let n_len = si.letters.len();
        let (mut cov_amt, mut cov_cnt, mut cov_buy, mut cov_sell) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        if deg_loose > 0 {
            if n_len <= 4096 {
                let mut bits = [0u64; 64];
                for x in &sl[..deg_loose] {
                    let a = (x.i0 as usize).min(n_len);
                    let b = (x.i1 as usize).min(n_len);
                    for p in a..b.max(a) {
                        bits[p >> 6] |= 1u64 << (p & 63);
                    }
                }
                let n_words = (n_len + 63) >> 6;
                for w_i in 0..n_words {
                    let mut mask = bits[w_i];
                    let base = w_i << 6;
                    while mask != 0 {
                        let tz = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let p = base + tz;
                        cov_cnt += 1;
                        let ak = si.amt_k[p] as f64;
                        cov_amt += ak;
                        if si.dir[p] > 0 { cov_buy += ak; } else if si.dir[p] < 0 { cov_sell += ak; }
                    }
                }
            } else {
                let mut covered = vec![false; n_len];
                for x in &sl[..deg_loose] {
                    let a = (x.i0 as usize).min(n_len);
                    let b = (x.i1 as usize).min(n_len);
                    for p in a..b.max(a) {
                        covered[p] = true;
                    }
                }
                for p in 0..n_len {
                    if covered[p] {
                        cov_cnt += 1;
                        let ak = si.amt_k[p] as f64;
                        cov_amt += ak;
                        if si.dir[p] > 0 { cov_buy += ak; } else if si.dir[p] < 0 { cov_sell += ak; }
                    }
                }
            }
        }
        if cov_buy + cov_sell == 0.0 {
            for x in &sl[..k_ev.min(3)] {
                let a = (x.i0 as usize).min(n_len);
                let b = (x.i1 as usize).min(n_len);
                for p in a..b.max(a) {
                    let ak = si.amt_k[p] as f64;
                    if si.dir[p] > 0 { cov_buy += ak; } else if si.dir[p] < 0 { cov_sell += ak; }
                }
            }
        }

        let my_ind = meta.ind[i];
        let my_idx = meta.idx_tier[i];
        let my_mask = meta.idx_mask[i];
        let my_cap = meta.cap_decile[i];

        for x in active_set {
            let j = x.peer as usize;
            let w = (x.ex_loose.max(0.05)) + 0.1;
            w_sum += w;
            hub_acc += w * (1.0 + sig_deg[j] as f32).ln();
            gap_acc += w * x.gap_rate;
            peer_bs_acc += w * x.peer_net_dir;

            let pj_ind = meta.ind[j];
            if my_ind >= 1 && my_ind <= 31 && pj_ind >= 1 && pj_ind <= 31 {
                valid_ind_w += w;
                if my_ind == pj_ind {
                    same_ind_w += w;
                }
                ind_w_bins[pj_ind as usize] += w;
            }

            let same_broad = if my_mask != 0 && meta.idx_mask[j] != 0 {
                (my_mask & meta.idx_mask[j]) != 0
            } else {
                my_idx == meta.idx_tier[j]
            };
            if same_broad {
                same_idx_w += w;
            }

            if my_cap >= 0 && meta.cap_decile[j] >= 0 {
                valid_cap_w += w;
                if (my_cap - meta.cap_decile[j]).abs() <= 1 {
                    same_cap_w += w;
                }
            }

            let rj = wstats[j].win_ret;
            if rj.is_finite() {
                ret_peer_acc += w * rj;
                ret_peer_w += w;
            }
            let imbj = wstats[j].win_imb;
            if imbj.is_finite() {
                imb_peer_acc += w * imbj;
                imb_peer_w += w;
            }

            if x.dt_sec.abs() <= 60 {
                sync60_w += w;
            }
            lag_acc += w * ((x.dt_sec as f32) / win_len_sec);
            abs_dt_acc += w * (1.0 + x.dt_sec.unsigned_abs() as f32).ln();
        }

        let inv_w = 1.0 / w_sum.max(1e-6);
        row[2] = hub_acc * inv_w;
        row[7] = gap_acc * inv_w;
        row[8] = if si.total_amt_k > 0.0 { (cov_amt / si.total_amt_k).clamp(0.0, 1.0) as f32 } else { 0.0 };
        row[9] = (cov_cnt as f32) / (n_len.max(1) as f32);
        row[10] = if cov_buy + cov_sell > 0.0 {
            ((cov_buy - cov_sell) / (cov_buy + cov_sell)) as f32
        } else {
            0.0
        };
        row[11] = peer_bs_acc * inv_w;

        if valid_ind_w > 0.0 && my_ind >= 1 && my_ind <= 31 {
            row[12] = (same_ind_w / valid_ind_w) - meta.ind_share[my_ind as usize];
            let mut ent = 0.0f32;
            for b in 1..32 {
                if ind_w_bins[b] > 0.0 {
                    let p = ind_w_bins[b] / valid_ind_w;
                    ent -= p * p.ln();
                }
            }
            row[15] = ent / (31.0f32).ln();
        }
        let base_idx_shr = if my_idx >= 0 && (my_idx as usize) < 5 { meta.idx_share[my_idx as usize] } else { 0.2 };
        row[13] = (same_idx_w * inv_w) - base_idx_shr;
        if valid_cap_w > 0.0 {
            row[14] = same_cap_w / valid_cap_w;
        }
        if ret_peer_w > 0.0 && wstats[i].win_ret.is_finite() {
            row[16] = (ret_peer_acc / ret_peer_w) - wstats[i].win_ret;
        }
        if imb_peer_w > 0.0 && wstats[i].win_imb.is_finite() {
            row[17] = (imb_peer_acc / imb_peer_w) - wstats[i].win_imb;
        }
        row[18] = sync60_w * inv_w;
        row[19] = lag_acc * inv_w;
        row[20] = abs_dt_acc * inv_w;

        let top_ex_n = k_ev.min(5);
        row[21] = se[..top_ex_n].iter().sum::<f32>() / (top_ex_n as f32);
        row[22] = (1.0 + deg_exact as f32).ln();
        row[23] = if si.total_amt_k > 0.0 {
            (si.salient_amt_k / si.total_amt_k).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
    });

    (out, if keep_seeds { Some(slice_seeds) } else { None })
}

struct PoolIndex {
    raw_len: usize,
    valid_members: Vec<u16>,
    bkt_off: Vec<u32>,             // 长度 N_SEED_BUCKETS + 1
    hits: Vec<(u16, u16, u16)>,    // (local_idx, pos, t_sec)
}

struct PoolScratch {
    scores: Vec<f32>,
    anc_i: Vec<u16>,
    anc_j: Vec<u16>,
    touched: Vec<u16>,
    touched_flag: Vec<u8>,
    fallback: Vec<(u16, f32, u16, u16)>,
}

impl PoolScratch {
    fn new(max_pool: usize) -> Self {
        Self {
            scores: vec![0.0f32; max_pool],
            anc_i: vec![0u16; max_pool],
            anc_j: vec![0u16; max_pool],
            touched: Vec::with_capacity(256),
            touched_flag: vec![0u8; max_pool],
            fallback: Vec::with_capacity(max_pool),
        }
    }
}

/// 第 2B 层：同伴池内（同申万行业 / 同宽基指数池 / 同市值分档）密集动态规划比对，每股输出 12 个特征
/// 直接复用 Layer A 的 `SliceSeeds`，并以 O(1) 池内局部数组与 CSR 倒排表彻底取代二分查找与全量排序。
pub fn compute_slice_pool(
    seqs: &[Option<Seq10<'_>>],
    wstats: &[WinStat],
    pool_groups: &[Vec<usize>],
    stock_pool_id: &[i16],
    spec: &StreamSpec,
    win_len_sec: f32,
    slice_seeds: &SliceSeeds,
) -> Vec<f32> {
    let m = seqs.len();
    let mut out = vec![f32::NAN; m * N_POOL_FEATS];
    let mat = &slice_seeds.mat;

    // 预建各池平坦 CSR 倒排表与 global->local 映射（各池严格互斥）
    let mut global_to_local = vec![u16::MAX; m];
    let mut pool_indices: Vec<PoolIndex> = Vec::with_capacity(pool_groups.len());
    let mut max_pool_valid = 1usize;

    for members in pool_groups {
        let mut valid_members: Vec<u16> = Vec::with_capacity(members.len());
        for &j in members {
            if seqs[j].is_some() {
                let loc = valid_members.len() as u16;
                global_to_local[j] = loc;
                valid_members.push(j as u16);
            }
        }
        max_pool_valid = max_pool_valid.max(valid_members.len());

        let mut counts = [0u32; N_SEED_BUCKETS];
        let mut tot = 0usize;
        for &ju16 in &valid_members {
            for sd in slice_seeds.stock_seeds(ju16 as usize) {
                counts[sd.key as usize] += 1;
                tot += 1;
            }
        }
        let mut bkt_off = vec![0u32; N_SEED_BUCKETS + 1];
        let mut acc = 0u32;
        for k in 0..N_SEED_BUCKETS {
            bkt_off[k] = acc;
            acc += counts[k];
        }
        bkt_off[N_SEED_BUCKETS] = acc;

        let mut hits = vec![(0u16, 0u16, 0u16); tot];
        let mut wpos = [0u32; N_SEED_BUCKETS];
        wpos.copy_from_slice(&bkt_off[..N_SEED_BUCKETS]);
        for (loc, &ju16) in valid_members.iter().enumerate() {
            let loc_u16 = loc as u16;
            for sd in slice_seeds.stock_seeds(ju16 as usize) {
                let k = sd.key as usize;
                let p = wpos[k] as usize;
                hits[p] = (loc_u16, sd.pos, sd.t_sec);
                wpos[k] = (p + 1) as u32;
            }
        }
        // 桶内按 `(local_idx, pos, t_sec)` 排序，因 valid_members 随全局股票号严格递增，顺序与原 `(key, stock, pos, t_sec)` 100% 一致
        for k in 0..N_SEED_BUCKETS {
            let lo = bkt_off[k] as usize;
            let hi = bkt_off[k + 1] as usize;
            if hi - lo > 1 {
                hits[lo..hi].sort_unstable();
            }
        }
        pool_indices.push(PoolIndex {
            raw_len: members.len(),
            valid_members,
            bkt_off,
            hits,
        });
    }

    let pool_evals: Vec<Vec<PairEval>> = (0..m)
        .into_par_iter()
        .map_init(
            || PoolScratch::new(max_pool_valid),
            |sc, i| {
                let pid = stock_pool_id[i];
                if pid < 0 || (pid as usize) >= pool_indices.len() {
                    return Vec::new();
                }
                let Some(si) = seqs[i] else { return Vec::new() };
                let pi_info = &pool_indices[pid as usize];
                if pi_info.raw_len < 3 || pi_info.valid_members.len() <= 1 {
                    return Vec::new();
                }
                let my_loc = global_to_local[i];
                let raw_len = pi_info.raw_len;
                let max_cnt = (raw_len / 2).max(16);
                let pi_mid = (si.letters.len() / 2) as u16;
                let my_nt = wstats[i].n_trade;

                for sd in slice_seeds.stock_seeds(i) {
                    let k = sd.key as usize;
                    let lo = pi_info.bkt_off[k] as usize;
                    let hi = pi_info.bkt_off[k + 1] as usize;
                    let cnt = hi - lo;
                    if cnt >= 2 && cnt <= max_cnt {
                        let w = ((raw_len as f32 + 1.0) / (cnt as f32 + 1.0)).ln();
                        for &(loc, pj, tj) in &pi_info.hits[lo..hi] {
                            if loc != my_loc {
                                let bonus = if sd.t_sec.abs_diff(tj) <= 180 { 1.5 * w } else { w };
                                let lu = loc as usize;
                                if sc.touched_flag[lu] == 0 {
                                    sc.touched_flag[lu] = 1;
                                    sc.touched.push(loc);
                                    sc.anc_i[lu] = pi_mid;
                                    let j = pi_info.valid_members[lu] as usize;
                                    sc.anc_j[lu] = (seqs[j].unwrap().letters.len() / 2) as u16;
                                }
                                let prev_sc = sc.scores[lu];
                                if bonus > prev_sc {
                                    sc.anc_i[lu] = sd.pos;
                                    sc.anc_j[lu] = pj;
                                }
                                sc.scores[lu] = prev_sc + bonus;
                            }
                        }
                    }
                }

                let mut top_cands = [(0u16, 0u16, 0u16); TOP_K_POOL];
                let n_top: usize;

                // 当 raw_len > 32 时，max_cnt = raw_len / 2 < raw_len，故所有 w > ln(2) > 0，touched 中每个元素必有 score > 0
                if raw_len > 32 && sc.touched.len() >= TOP_K_POOL {
                    let vmem = &pi_info.valid_members;
                    let cmp = |&la: &u16, &lb: &u16| {
                        let sa = sc.scores[la as usize];
                        let sb = sc.scores[lb as usize];
                        sb.total_cmp(&sa)
                            .then_with(|| {
                                let ja = vmem[la as usize] as usize;
                                let jb = vmem[lb as usize] as usize;
                                let da = (wstats[ja].n_trade - my_nt).abs();
                                let db = (wstats[jb].n_trade - my_nt).abs();
                                da.total_cmp(&db)
                            })
                            .then_with(|| vmem[la as usize].cmp(&vmem[lb as usize]))
                    };
                    if sc.touched.len() > TOP_K_POOL {
                        sc.touched.select_nth_unstable_by(TOP_K_POOL, cmp);
                        sc.touched[..TOP_K_POOL].sort_unstable_by(cmp);
                    } else {
                        sc.touched.sort_unstable_by(cmp);
                    }
                    n_top = TOP_K_POOL;
                    for pos in 0..n_top {
                        let loc = sc.touched[pos] as usize;
                        top_cands[pos] = (vmem[loc], sc.anc_i[loc], sc.anc_j[loc]);
                    }
                } else {
                    // 小池（<=32）或 touched < 16 回退：精确全池成员排序取 Top-16，保持 100% 逐位一致
                    sc.fallback.clear();
                    for (loc, &ju16) in pi_info.valid_members.iter().enumerate() {
                        if loc as u16 == my_loc {
                            continue;
                        }
                        if sc.touched_flag[loc] != 0 {
                            sc.fallback.push((ju16, sc.scores[loc], sc.anc_i[loc], sc.anc_j[loc]));
                        } else {
                            let pj_mid = (seqs[ju16 as usize].unwrap().letters.len() / 2) as u16;
                            sc.fallback.push((ju16, 0.0, pi_mid, pj_mid));
                        }
                    }
                    let cmp_fb = |a: &(u16, f32, u16, u16), b: &(u16, f32, u16, u16)| {
                        b.1.total_cmp(&a.1)
                            .then_with(|| {
                                let da = (wstats[a.0 as usize].n_trade - my_nt).abs();
                                let db = (wstats[b.0 as usize].n_trade - my_nt).abs();
                                da.total_cmp(&db)
                            })
                            .then_with(|| a.0.cmp(&b.0))
                    };
                    if sc.fallback.len() > TOP_K_POOL {
                        sc.fallback.select_nth_unstable_by(TOP_K_POOL, cmp_fb);
                        sc.fallback[..TOP_K_POOL].sort_unstable_by(cmp_fb);
                    } else {
                        sc.fallback.sort_unstable_by(cmp_fb);
                    }
                    n_top = sc.fallback.len().min(TOP_K_POOL);
                    for pos in 0..n_top {
                        let (ju16, _, ai, aj) = sc.fallback[pos];
                        top_cands[pos] = (ju16, ai, aj);
                    }
                }

                for &loc in &sc.touched {
                    let lu = loc as usize;
                    sc.scores[lu] = 0.0;
                    sc.touched_flag[lu] = 0;
                }
                sc.touched.clear();

                eval_pairs_batched(&si, seqs, &top_cands[..n_top], mat, spec.is_bar)
            },
        )
        .collect();

    // 池内显著连接度（用于池内中心度 pool_centrality）
    let mut p_deg = vec![0u16; m];
    for i in 0..m {
        p_deg[i] = pool_evals[i].iter().filter(|x| x.ex_loose >= 1.0).count() as u16;
    }

    out.par_chunks_mut(N_POOL_FEATS).enumerate().for_each(|(i, row)| {
        let Some(si) = seqs[i] else { return };
        let evs = &pool_evals[i];
        if evs.is_empty() {
            return;
        }
        let k_ev = evs.len();
        let mut s_ev_arr = [PairEval::default(); TOP_K_POOL];
        s_ev_arr[..k_ev].copy_from_slice(evs);
        let s_ev = &mut s_ev_arr[..k_ev];
        s_ev.sort_unstable_by(|a, b| b.ex_loose.total_cmp(&a.ex_loose).then_with(|| a.peer.cmp(&b.peer)));
        let top_n = k_ev.min(5);
        let sig_n = s_ev.iter().filter(|x| x.ex_loose >= 1.0).count();

        row[0] = s_ev[0].ex_loose;
        row[1] = s_ev.iter().map(|x| x.ex_loose).sum::<f32>() / (k_ev as f32);
        row[2] = s_ev[..top_n].iter().map(|x| x.ex_loose).sum::<f32>() / (top_n as f32);
        row[3] = (sig_n as f32) / (k_ev as f32);

        let n_len = si.letters.len();
        let (mut c_amt, mut c_buy, mut c_sell) = (0.0f64, 0.0f64, 0.0f64);
        if sig_n > 0 {
            if n_len <= 4096 {
                let mut bits = [0u64; 64];
                for x in &s_ev[..sig_n] {
                    let a = (x.i0 as usize).min(n_len);
                    let b = (x.i1 as usize).min(n_len);
                    for p in a..b.max(a) {
                        bits[p >> 6] |= 1u64 << (p & 63);
                    }
                }
                let n_words = (n_len + 63) >> 6;
                for w_i in 0..n_words {
                    let mut mask = bits[w_i];
                    let base = w_i << 6;
                    while mask != 0 {
                        let tz = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let p = base + tz;
                        let ak = si.amt_k[p] as f64;
                        c_amt += ak;
                        if si.dir[p] > 0 { c_buy += ak; } else if si.dir[p] < 0 { c_sell += ak; }
                    }
                }
            } else {
                let mut cov = vec![false; n_len];
                for x in &s_ev[..sig_n] {
                    let a = (x.i0 as usize).min(n_len);
                    let b = (x.i1 as usize).min(n_len);
                    for p in a..b.max(a) {
                        cov[p] = true;
                    }
                }
                for p in 0..n_len {
                    if cov[p] {
                        let ak = si.amt_k[p] as f64;
                        c_amt += ak;
                        if si.dir[p] > 0 { c_buy += ak; } else if si.dir[p] < 0 { c_sell += ak; }
                    }
                }
            }
        }
        row[4] = if si.total_amt_k > 0.0 { (c_amt / si.total_amt_k).clamp(0.0, 1.0) as f32 } else { 0.0 };
        row[5] = if c_buy + c_sell > 0.0 { ((c_buy - c_sell) / (c_buy + c_sell)) as f32 } else { 0.0 };

        let active = if sig_n > 0 { &s_ev[..sig_n] } else { &s_ev[..top_n] };
        let (mut w_sum, mut ret_acc, mut ret_w, mut sync_w, mut lag_acc, mut cent_acc) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for x in active {
            let j = x.peer as usize;
            let w = x.ex_loose.max(0.05) + 0.1;
            w_sum += w;
            if wstats[j].win_ret.is_finite() {
                ret_acc += w * wstats[j].win_ret;
                ret_w += w;
            }
            if x.dt_sec.abs() <= 60 {
                sync_w += w;
            }
            lag_acc += w * ((x.dt_sec as f32) / win_len_sec);
            cent_acc += w * (p_deg[j] as f32) / (k_ev as f32);
        }
        let inv_w = 1.0 / w_sum.max(1e-6);
        if ret_w > 0.0 && wstats[i].win_ret.is_finite() {
            row[6] = (ret_acc / ret_w) - wstats[i].win_ret;
        }
        row[7] = sync_w * inv_w;
        row[8] = s_ev.iter().map(|x| x.dp_gain).fold(f32::NEG_INFINITY, f32::max);
        row[9] = lag_acc * inv_w;
        row[10] = cent_acc * inv_w;
        row[11] = s_ev.iter().map(|x| x.ex_exact).fold(f32::NEG_INFINITY, f32::max);
    });

    out
}
