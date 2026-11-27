//! 高性能序列动态规划比对距离与候选近邻筛选引擎。
//! 1. 32 路 `i16` 无分支 SIMD 批量带状仿射空位动态规划（适配 AMD EPYC AVX-512，无需回溯矩阵）。
//! 2. 零错位固定时刻对齐距离（`ug`）与传统连续序列皮尔逊相关距离（`corr`）。
//! 3. 30 锚点精确 DP 坐标 + 18 维 k-mer 转移频率联合筛选候选近邻 + 精确 DP 精化。

use super::letters::EncodedSeq;
use crate::features_core;
use rayon::prelude::*;

const NEG_INF: i16 = -20_000;

/// 3x3 组合字母（0=静默，1..=9=两属性）的配对计分表（10x10）：
/// 完全相同非静默 +4；同属一维属性 +1；两格均静默 +1；其余 -2。
pub const fn score_lut() -> [[i16; 10]; 10] {
    let mut tbl = [[-2i16; 10]; 10];
    tbl[0][0] = 1;
    let mut x = 1usize;
    while x <= 9 {
        let ax = (x - 1) / 3;
        let bx = (x - 1) % 3;
        let mut y = 1usize;
        while y <= 9 {
            let ay = (y - 1) / 3;
            let by = (y - 1) % 3;
            tbl[x][y] = if x == y {
                4
            } else if ax == ay || bx == by {
                1
            } else {
                -2
            };
            y += 1;
        }
        x += 1;
    }
    tbl
}

pub const SCORE_TBL: [[i16; 10]; 10] = score_lut();

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
const fn score_lut_i8_16() -> [[i8; 16]; 10] {
    let mut out = [[0i8; 16]; 10];
    let mut x = 0usize;
    while x < 10 {
        let mut y = 0usize;
        while y < 10 {
            out[x][y] = SCORE_TBL[x][y] as i8;
            y += 1;
        }
        x += 1;
    }
    out
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
const fn score_flat_lo() -> [i8; 64] {
    let mut out = [0i8; 64];
    let mut idx = 0usize;
    while idx < 64 {
        out[idx] = SCORE_TBL[idx / 10][idx % 10] as i8;
        idx += 1;
    }
    out
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
const fn score_flat_hi() -> [i8; 64] {
    let mut out = [0i8; 64];
    let mut idx = 64usize;
    while idx < 100 {
        out[idx - 64] = SCORE_TBL[idx / 10][idx % 10] as i8;
        idx += 1;
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
const SCORE_TBL_I8_16: [[i8; 16]; 10] = score_lut_i8_16();
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
const SCORE_FLAT_LO: [i8; 64] = score_flat_lo();
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
const SCORE_FLAT_HI: [i8; 64] = score_flat_hi();
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
const MUL10_U8: [u8; 10] = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90];

/// 将一组等长序列按 32 条一块打包为 `[chunk][pos][lane]`，供 1-vs-32 AVX-512 `vpshufb` 极速查表复用
pub struct PackedSeqs32 {
    pub seq_len: usize,
    pub n_chunks: usize,
    pub data: Vec<[u8; 32]>, // len = n_chunks * seq_len
}

impl PackedSeqs32 {
    pub fn build(seqs: &[&EncodedSeq]) -> Self {
        let n_seqs = seqs.len();
        if n_seqs == 0 {
            return Self {
                seq_len: 0,
                n_chunks: 0,
                data: Vec::new(),
            };
        }
        let seq_len = seqs[0].seq.len();
        let n_chunks = (n_seqs + 31) / 32;
        let mut data = vec![[0u8; 32]; n_chunks * seq_len];
        for c in 0..n_chunks {
            let base = c * 32;
            let take = (n_seqs - base).min(32);
            let out_blk = &mut data[c * seq_len..(c + 1) * seq_len];
            for lane in 0..take {
                let s = &seqs[base + lane].seq;
                for pos in 0..seq_len {
                    out_blk[pos][lane] = s[pos];
                }
            }
        }
        Self {
            seq_len,
            n_chunks,
            data,
        }
    }

    #[inline]
    pub fn chunk_slice(&self, c: usize) -> &[[u8; 32]] {
        &self.data[c * self.seq_len..(c + 1) * self.seq_len]
    }
}

#[derive(Default)]
pub struct DpStateBuf32 {
    h_prev: Vec<[i16; 32]>,
    h_cur: Vec<[i16; 32]>,
    x_prev: Vec<[i16; 32]>,
    x_cur: Vec<[i16; 32]>,
}

/// 1 条查询序列 `sa` 同时对 32 条已打包目标序列 `packed_b` 的带状 Gotoh 全局比对（AVX-512BW 极速查表版）
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
pub fn banded_dp_1x32_packed(
    sa: &[u8],
    packed_b: &[[u8; 32]],
    open: i16,
    ext: i16,
    band: usize,
    buf: &mut DpStateBuf32,
    out_scores: &mut [i32; 32],
) {
    use std::arch::x86_64::*;
    let n = sa.len();
    if n == 0 {
        *out_scores = [0; 32];
        return;
    }
    let bnd = band.min(n);
    let width = 2 * bnd + 1;
    let row_len = width + 3; // 0 和 width+1, width+2 恒为 NEG_INF 哨兵

    let neg = [NEG_INF; 32];
    buf.h_prev.clear();
    buf.h_prev.resize(row_len, neg);
    buf.h_cur.clear();
    buf.h_cur.resize(row_len, neg);
    buf.x_prev.clear();
    buf.x_prev.resize(row_len, neg);
    buf.x_cur.clear();
    buf.x_cur.resize(row_len, neg);

    buf.h_prev[bnd + 1] = [0i16; 32];
    for j in 1..=bnd {
        let v = -(open + (j as i16 - 1) * ext);
        buf.h_prev[bnd + 1 + j] = [v; 32];
    }

    unsafe {
        let v_neg = _mm512_set1_epi16(NEG_INF);
        let v_open = _mm512_set1_epi16(open);
        let v_ext = _mm512_set1_epi16(ext);

        for i in 1..=n {
            let jlo = i.saturating_sub(bnd);
            let jhi = n.min(i + bnd);
            let lut128 = _mm_loadu_si128(
                SCORE_TBL_I8_16[sa[i - 1] as usize].as_ptr() as *const __m128i,
            );
            let lut256 = _mm256_broadcastsi128_si256(lut128);

            let hp_ptr = buf.h_prev.as_ptr() as *const i16;
            let xp_ptr = buf.x_prev.as_ptr() as *const i16;
            let hc_ptr = buf.h_cur.as_mut_ptr() as *mut i16;
            let xc_ptr = buf.x_cur.as_mut_ptr() as *mut i16;

            let p_lo = jlo + bnd + 1 - i;
            let p_hi = jhi + bnd + 1 - i;

            let (mut hm1, j_start) = if jlo == 0 {
                let v = _mm512_set1_epi16(-(open + (i as i16 - 1) * ext));
                _mm512_storeu_si512(hc_ptr.add(p_lo * 32) as *mut __m512i, v);
                _mm512_storeu_si512(xc_ptr.add(p_lo * 32) as *mut __m512i, v);
                (v, 1usize)
            } else {
                (v_neg, jlo)
            };
            let mut y_left = v_neg;

            let mut p = j_start + bnd + 1 - i;
            for j in j_start..(jhi + 1) {
                let hu = _mm512_loadu_si512(hp_ptr.add((p + 1) * 32) as *const __m512i);
                let xu = _mm512_loadu_si512(xp_ptr.add((p + 1) * 32) as *const __m512i);
                let hd = _mm512_loadu_si512(hp_ptr.add(p * 32) as *const __m512i);

                let b_vec = _mm256_loadu_si256(packed_b.as_ptr().add(j - 1) as *const __m256i);
                let sub8 = _mm256_shuffle_epi8(lut256, b_vec);
                let sub16 = _mm512_cvtepi8_epi16(sub8);

                let xv = _mm512_max_epi16(
                    _mm512_sub_epi16(hu, v_open),
                    _mm512_sub_epi16(xu, v_ext),
                );
                let yv = _mm512_max_epi16(
                    _mm512_sub_epi16(hm1, v_open),
                    _mm512_sub_epi16(y_left, v_ext),
                );
                let dd = _mm512_add_epi16(hd, sub16);
                let h = _mm512_max_epi16(_mm512_max_epi16(dd, xv), yv);

                _mm512_storeu_si512(hc_ptr.add(p * 32) as *mut __m512i, h);
                _mm512_storeu_si512(xc_ptr.add(p * 32) as *mut __m512i, xv);
                hm1 = h;
                y_left = yv;
                p += 1;
            }
            // 仅刷新紧邻有效区间的 1 格哨兵，免除整行 fill(neg)
            _mm512_storeu_si512(hc_ptr.add((p_hi + 1) * 32) as *mut __m512i, v_neg);
            _mm512_storeu_si512(xc_ptr.add((p_hi + 1) * 32) as *mut __m512i, v_neg);
            if p_lo > 0 {
                _mm512_storeu_si512(hc_ptr.add((p_lo - 1) * 32) as *mut __m512i, v_neg);
                _mm512_storeu_si512(xc_ptr.add((p_lo - 1) * 32) as *mut __m512i, v_neg);
            }

            std::mem::swap(&mut buf.h_prev, &mut buf.h_cur);
            std::mem::swap(&mut buf.x_prev, &mut buf.x_cur);
        }
    }

    let center = &buf.h_prev[bnd + 1];
    for k in 0..32 {
        out_scores[k] = center[k] as i32;
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512bw")))]
pub fn banded_dp_1x32_packed(
    sa: &[u8],
    packed_b: &[[u8; 32]],
    open: i16,
    ext: i16,
    band: usize,
    buf: &mut DpStateBuf32,
    out_scores: &mut [i32; 32],
) {
    let n = sa.len();
    if n == 0 {
        *out_scores = [0; 32];
        return;
    }
    let bnd = band.min(n);
    let width = 2 * bnd + 1;
    let row_len = width + 3;
    let neg = [NEG_INF; 32];
    buf.h_prev.clear();
    buf.h_prev.resize(row_len, neg);
    buf.h_cur.clear();
    buf.h_cur.resize(row_len, neg);
    buf.x_prev.clear();
    buf.x_prev.resize(row_len, neg);
    buf.x_cur.clear();
    buf.x_cur.resize(row_len, neg);
    buf.h_prev[bnd + 1] = [0i16; 32];
    for j in 1..=bnd {
        buf.h_prev[bnd + 1 + j] = [-(open + (j as i16 - 1) * ext); 32];
    }
    for i in 1..=n {
        let jlo = i.saturating_sub(bnd);
        let jhi = n.min(i + bnd);
        let row_tbl = &SCORE_TBL[sa[i - 1] as usize];
        let p_lo = jlo + bnd + 1 - i;
        let p_hi = jhi + bnd + 1 - i;
        let (mut hm1, j_start) = if jlo == 0 {
            let v = [-(open + (i as i16 - 1) * ext); 32];
            buf.h_cur[p_lo] = v;
            buf.x_cur[p_lo] = v;
            (v, 1usize)
        } else {
            (neg, jlo)
        };
        let mut y_left = neg;
        let mut p = j_start + bnd + 1 - i;
        for j in j_start..(jhi + 1) {
            let hu = buf.h_prev[p + 1];
            let xu = buf.x_prev[p + 1];
            let hd = buf.h_prev[p];
            let bj = packed_b[j - 1];
            let mut hc = [0i16; 32];
            let mut xc = [0i16; 32];
            let mut yl = [0i16; 32];
            for k in 0..32 {
                let sub = row_tbl[bj[k] as usize];
                let xv = (hu[k] - open).max(xu[k] - ext);
                let yv = (hm1[k] - open).max(y_left[k] - ext);
                let h = (hd[k] + sub).max(xv).max(yv);
                hc[k] = h;
                xc[k] = xv;
                yl[k] = yv;
            }
            buf.h_cur[p] = hc;
            buf.x_cur[p] = xc;
            hm1 = hc;
            y_left = yl;
            p += 1;
        }
        buf.h_cur[p_hi + 1] = neg;
        buf.x_cur[p_hi + 1] = neg;
        if p_lo > 0 {
            buf.h_cur[p_lo - 1] = neg;
            buf.x_cur[p_lo - 1] = neg;
        }
        std::mem::swap(&mut buf.h_prev, &mut buf.h_cur);
        std::mem::swap(&mut buf.x_prev, &mut buf.x_cur);
    }
    for k in 0..32 {
        out_scores[k] = buf.h_prev[bnd + 1][k] as i32;
    }
}

/// 标量基准实现（等长序列 n == m，带状 Gotoh 仿射空位全局比对，用于验证与尾块处理）
#[cfg(test)]
pub fn banded_dp_score_scalar(a: &[u8], b: &[u8], open: i16, ext: i16, band: usize) -> i32 {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    if n == 0 {
        return 0;
    }
    let bnd = band.min(n);
    let width = 2 * bnd + 1;
    let row_len = width + 2;
    let mut h_prev = vec![NEG_INF; row_len];
    let mut h_cur = vec![NEG_INF; row_len];
    let mut x_prev = vec![NEG_INF; row_len];
    let mut x_cur = vec![NEG_INF; row_len];

    h_prev[bnd + 1] = 0;
    for j in 1..=bnd {
        h_prev[bnd + 1 + j] = -(open + (j as i16 - 1) * ext);
    }

    for i in 1..=n {
        h_cur.fill(NEG_INF);
        x_cur.fill(NEG_INF);
        let jlo = i.saturating_sub(bnd);
        let jhi = n.min(i + bnd);
        let mut y_left = NEG_INF;
        let row_tbl = &SCORE_TBL[a[i - 1] as usize];
        for j in jlo..=jhi {
            let p = j + bnd + 1 - i;
            if j == 0 {
                let v = -(open + (i as i16 - 1) * ext);
                h_cur[p] = v;
                x_cur[p] = v;
                continue;
            }
            let pu = p + 1;
            let hu = if pu <= width { h_prev[pu] } else { NEG_INF };
            let xu = if pu <= width { x_prev[pu] } else { NEG_INF };
            let hd = h_prev[p];
            let xv = (hu - open).max(xu - ext);
            let yv = (h_cur[p - 1] - open).max(y_left - ext);
            let dd = hd + row_tbl[b[j - 1] as usize];
            let h = dd.max(xv).max(yv);
            h_cur[p] = h;
            x_cur[p] = xv;
            y_left = yv;
        }
        std::mem::swap(&mut h_prev, &mut h_cur);
        std::mem::swap(&mut x_prev, &mut x_cur);
    }
    h_prev[bnd + 1] as i32
}

#[derive(Default)]
pub struct DpScratch32 {
    pa10: Vec<[u8; 32]>,
    pb: Vec<[u8; 32]>,
    h_prev: Vec<[i16; 32]>,
    h_cur: Vec<[i16; 32]>,
    x_prev: Vec<[i16; 32]>,
    x_cur: Vec<[i16; 32]>,
}

/// 32 路 AVX-512VBMI 无分支批量带状 DP：复用缓冲零热路径堆分配，保证与标量 100% 逐位一致。
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
pub fn banded_dp_scores_32_reuse(
    pairs: &[(&[u8], &[u8])],
    open: i16,
    ext: i16,
    band: usize,
    sc: &mut DpScratch32,
    out_scores: &mut [i32],
) {
    use std::arch::x86_64::*;
    const L: usize = 32;
    let np = pairs.len();
    debug_assert!(np >= 1 && np <= L);
    let n = pairs[0].0.len();
    if n == 0 {
        for x in out_scores.iter_mut().take(np) {
            *x = 0;
        }
        return;
    }
    let bnd = band.min(n);
    let width = 2 * bnd + 1;
    let row_len = width + 3;

    sc.pa10.resize(n, [0u8; L]);
    sc.pb.resize(n, [0u8; L]);
    for lane in 0..L {
        let (sa, sb) = pairs[if lane < np { lane } else { 0 }];
        for i in 0..n {
            sc.pa10[i][lane] = MUL10_U8[sa[i] as usize];
            sc.pb[i][lane] = sb[i];
        }
    }

    let neg = [NEG_INF; L];
    sc.h_prev.clear();
    sc.h_prev.resize(row_len, neg);
    sc.h_cur.clear();
    sc.h_cur.resize(row_len, neg);
    sc.x_prev.clear();
    sc.x_prev.resize(row_len, neg);
    sc.x_cur.clear();
    sc.x_cur.resize(row_len, neg);

    sc.h_prev[bnd + 1] = [0i16; L];
    for j in 1..=bnd {
        let v = -(open + (j as i16 - 1) * ext);
        sc.h_prev[bnd + 1 + j] = [v; L];
    }

    unsafe {
        let v_neg = _mm512_set1_epi16(NEG_INF);
        let v_open = _mm512_set1_epi16(open);
        let v_ext = _mm512_set1_epi16(ext);
        let lut_lo = _mm512_loadu_si512(SCORE_FLAT_LO.as_ptr() as *const __m512i);
        let lut_hi = _mm512_loadu_si512(SCORE_FLAT_HI.as_ptr() as *const __m512i);
        let pa_ptr = sc.pa10.as_ptr();
        let pb_ptr = sc.pb.as_ptr();

        for i in 1..=n {
            let jlo = i.saturating_sub(bnd);
            let jhi = n.min(i + bnd);
            let a10_vec = _mm256_loadu_si256(pa_ptr.add(i - 1) as *const __m256i);

            let hp_ptr = sc.h_prev.as_ptr() as *const i16;
            let xp_ptr = sc.x_prev.as_ptr() as *const i16;
            let hc_ptr = sc.h_cur.as_mut_ptr() as *mut i16;
            let xc_ptr = sc.x_cur.as_mut_ptr() as *mut i16;

            let p_lo = jlo + bnd + 1 - i;
            let p_hi = jhi + bnd + 1 - i;

            let (mut hm1, j_start) = if jlo == 0 {
                let v = _mm512_set1_epi16(-(open + (i as i16 - 1) * ext));
                _mm512_storeu_si512(hc_ptr.add(p_lo * 32) as *mut __m512i, v);
                _mm512_storeu_si512(xc_ptr.add(p_lo * 32) as *mut __m512i, v);
                (v, 1usize)
            } else {
                (v_neg, jlo)
            };
            let mut y_left = v_neg;

            let mut p = j_start + bnd + 1 - i;
            for j in j_start..(jhi + 1) {
                let hu = _mm512_loadu_si512(hp_ptr.add((p + 1) * 32) as *const __m512i);
                let xu = _mm512_loadu_si512(xp_ptr.add((p + 1) * 32) as *const __m512i);
                let hd = _mm512_loadu_si512(hp_ptr.add(p * 32) as *const __m512i);

                let b_vec = _mm256_loadu_si256(pb_ptr.add(j - 1) as *const __m256i);
                let idx256 = _mm256_add_epi8(a10_vec, b_vec);
                let idx512 = _mm512_castsi256_si512(idx256);
                let sub512 = _mm512_permutex2var_epi8(lut_lo, idx512, lut_hi);
                let sub16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(sub512));

                let xv = _mm512_max_epi16(
                    _mm512_sub_epi16(hu, v_open),
                    _mm512_sub_epi16(xu, v_ext),
                );
                let yv = _mm512_max_epi16(
                    _mm512_sub_epi16(hm1, v_open),
                    _mm512_sub_epi16(y_left, v_ext),
                );
                let dd = _mm512_add_epi16(hd, sub16);
                let h = _mm512_max_epi16(_mm512_max_epi16(dd, xv), yv);

                _mm512_storeu_si512(hc_ptr.add(p * 32) as *mut __m512i, h);
                _mm512_storeu_si512(xc_ptr.add(p * 32) as *mut __m512i, xv);
                hm1 = h;
                y_left = yv;
                p += 1;
            }
            _mm512_storeu_si512(hc_ptr.add((p_hi + 1) * 32) as *mut __m512i, v_neg);
            _mm512_storeu_si512(xc_ptr.add((p_hi + 1) * 32) as *mut __m512i, v_neg);
            if p_lo > 0 {
                _mm512_storeu_si512(hc_ptr.add((p_lo - 1) * 32) as *mut __m512i, v_neg);
                _mm512_storeu_si512(xc_ptr.add((p_lo - 1) * 32) as *mut __m512i, v_neg);
            }

            std::mem::swap(&mut sc.h_prev, &mut sc.h_cur);
            std::mem::swap(&mut sc.x_prev, &mut sc.x_cur);
        }
    }

    let center_scores = &sc.h_prev[bnd + 1];
    for k in 0..np {
        out_scores[k] = center_scores[k] as i32;
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
)))]
pub fn banded_dp_scores_32_reuse(
    pairs: &[(&[u8], &[u8])],
    open: i16,
    ext: i16,
    band: usize,
    sc: &mut DpScratch32,
    out_scores: &mut [i32],
) {
    const L: usize = 32;
    let np = pairs.len();
    debug_assert!(np >= 1 && np <= L);
    let n = pairs[0].0.len();
    if n == 0 {
        for x in out_scores.iter_mut().take(np) {
            *x = 0;
        }
        return;
    }
    let bnd = band.min(n);
    let width = 2 * bnd + 1;
    let row_len = width + 3;

    sc.pa10.resize(n, [0u8; L]);
    sc.pb.resize(n, [0u8; L]);
    for lane in 0..L {
        let (sa, sb) = pairs[if lane < np { lane } else { 0 }];
        for i in 0..n {
            sc.pa10[i][lane] = sa[i];
            sc.pb[i][lane] = sb[i];
        }
    }
    let neg = [NEG_INF; L];
    sc.h_prev.clear();
    sc.h_prev.resize(row_len, neg);
    sc.h_cur.clear();
    sc.h_cur.resize(row_len, neg);
    sc.x_prev.clear();
    sc.x_prev.resize(row_len, neg);
    sc.x_cur.clear();
    sc.x_cur.resize(row_len, neg);
    sc.h_prev[bnd + 1] = [0i16; L];
    for j in 1..=bnd {
        sc.h_prev[bnd + 1 + j] = [-(open + (j as i16 - 1) * ext); L];
    }
    for i in 1..=n {
        let jlo = i.saturating_sub(bnd);
        let jhi = n.min(i + bnd);
        let p_lo = jlo + bnd + 1 - i;
        let p_hi = jhi + bnd + 1 - i;
        let ai = sc.pa10[i - 1];
        let (mut hm1, j_start) = if jlo == 0 {
            let v = [-(open + (i as i16 - 1) * ext); L];
            sc.h_cur[p_lo] = v;
            sc.x_cur[p_lo] = v;
            (v, 1usize)
        } else {
            (neg, jlo)
        };
        let mut y_left = neg;
        let mut p = j_start + bnd + 1 - i;
        for j in j_start..(jhi + 1) {
            let hu = sc.h_prev[p + 1];
            let xu = sc.x_prev[p + 1];
            let hd = sc.h_prev[p];
            let bj = sc.pb[j - 1];
            let mut hc_out = [0i16; L];
            let mut xc_out = [0i16; L];
            let mut yl_out = [0i16; L];
            for k in 0..L {
                let sub = SCORE_TBL[ai[k] as usize][bj[k] as usize];
                let xv = (hu[k] - open).max(xu[k] - ext);
                let yv = (hm1[k] - open).max(y_left[k] - ext);
                let h = (hd[k] + sub).max(xv).max(yv);
                hc_out[k] = h;
                xc_out[k] = xv;
                yl_out[k] = yv;
            }
            sc.h_cur[p] = hc_out;
            sc.x_cur[p] = xc_out;
            hm1 = hc_out;
            y_left = yl_out;
            p += 1;
        }
        sc.h_cur[p_hi + 1] = neg;
        sc.x_cur[p_hi + 1] = neg;
        if p_lo > 0 {
            sc.h_cur[p_lo - 1] = neg;
            sc.x_cur[p_lo - 1] = neg;
        }
        std::mem::swap(&mut sc.h_prev, &mut sc.h_cur);
        std::mem::swap(&mut sc.x_prev, &mut sc.x_cur);
    }
    let center_scores = &sc.h_prev[bnd + 1];
    for k in 0..np {
        out_scores[k] = center_scores[k] as i32;
    }
}

#[cfg(test)]
pub fn banded_dp_scores_32(
    pairs: &[(&[u8], &[u8])],
    open: i16,
    ext: i16,
    band: usize,
    out_scores: &mut [i32],
) {
    let mut sc = DpScratch32::default();
    banded_dp_scores_32_reuse(pairs, open, ext, band, &mut sc, out_scores);
}

/// 零错位固定时刻对齐得分（不允许空位伸缩，逐格直接查计分表相加）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
#[inline]
pub fn ungapped_score(a: &[u8], b: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut s = 0i32;
    let mut i = 0usize;
    unsafe {
        let lut_lo = _mm512_loadu_si512(SCORE_FLAT_LO.as_ptr() as *const __m512i);
        let lut_hi = _mm512_loadu_si512(SCORE_FLAT_HI.as_ptr() as *const __m512i);
        let mut acc16 = _mm512_setzero_si512();
        while i + 32 <= n {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // va * 10 = (va << 3) + (va << 1)
            let va2 = _mm256_add_epi8(va, va);
            let va4 = _mm256_add_epi8(va2, va2);
            let va8 = _mm256_add_epi8(va4, va4);
            let idx256 = _mm256_add_epi8(_mm256_add_epi8(va8, va2), vb);
            let sub512 = _mm512_permutex2var_epi8(lut_lo, _mm512_castsi256_si512(idx256), lut_hi);
            let sub16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(sub512));
            acc16 = _mm512_add_epi16(acc16, sub16);
            i += 32;
        }
        let mut tmp = [0i16; 32];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc16);
        for &v in &tmp {
            s += v as i32;
        }
    }
    while i < n {
        s += SCORE_TBL[a[i] as usize][b[i] as usize] as i32;
        i += 1;
    }
    s
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
)))]
#[inline]
pub fn ungapped_score(a: &[u8], b: &[u8]) -> i32 {
    let mut s = 0i32;
    for i in 0..a.len() {
        s += SCORE_TBL[a[i] as usize][b[i] as usize] as i32;
    }
    s
}

#[inline]
pub fn score_to_dist(score: i32, self_a: f32, self_b: f32) -> f64 {
    let denom = ((self_a as f64) * (self_b as f64)).sqrt().max(1.0);
    let sim = (score as f64) / denom;
    (1.0 - sim).clamp(0.0, 1.5)
}

/// 批量计算给定无向边列表 `(u, v)`（下标指向 `seqs`）的精确 DP 距离
pub fn compute_edges_dp_dist(
    seqs: &[&EncodedSeq],
    edges: &[(usize, usize)],
    open: i16,
    ext: i16,
    band: usize,
) -> Vec<f64> {
    let n_edges = edges.len();
    let mut dists = vec![0.0f64; n_edges];
    if n_edges == 0 {
        return dists;
    }
    const CHUNK: usize = 512;
    let run_chunk = |sub_edges: &[(usize, usize)], out_chunk: &mut [f64]| {
        let mut batch_pairs: Vec<(&[u8], &[u8])> = Vec::with_capacity(32);
        let mut scores = [0i32; 32];
        let mut scratch = DpScratch32::default();
        let mut pos = 0usize;
        while pos < sub_edges.len() {
            let take = (sub_edges.len() - pos).min(32);
            batch_pairs.clear();
            for &(u, v) in &sub_edges[pos..pos + take] {
                batch_pairs.push((&seqs[u].seq, &seqs[v].seq));
            }
            banded_dp_scores_32_reuse(&batch_pairs, open, ext, band, &mut scratch, &mut scores);
            for k in 0..take {
                let (u, v) = sub_edges[pos + k];
                out_chunk[pos + k] =
                    score_to_dist(scores[k], seqs[u].self_max, seqs[v].self_max);
            }
            pos += take;
        }
    };
    if n_edges <= CHUNK {
        run_chunk(edges, &mut dists);
    } else {
        dists
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let base = ci * CHUNK;
                run_chunk(&edges[base..base + out_chunk.len()], out_chunk);
            });
    }
    dists
}

/// 利用预打包 `PackedSeqs32` 计算全部股票到全部锚点的精确 DP 距离矩阵（扁平 `m * na`，1-vs-32 AVX-512 零重复打包）
pub fn compute_anchor_dp_matrix(
    seqs: &[&EncodedSeq],
    packed: &PackedSeqs32,
    anchors: &[usize],
    open: i16,
    ext: i16,
    band: usize,
) -> Vec<f64> {
    let m = seqs.len();
    let na = anchors.len();
    if m == 0 || na == 0 {
        return Vec::new();
    }
    let n_chunks = packed.n_chunks;
    // 每个任务为 (anchor_idx, chunk_idx)，高度并行且彻底消除跨线程写冲突
    let per_anchor: Vec<Vec<f64>> = (0..na)
        .into_par_iter()
        .map(|ai| {
            let a = anchors[ai];
            let sa = &seqs[a].seq;
            let self_a = seqs[a].self_max;
            let mut col = vec![0.0f64; m];
            let mut buf = DpStateBuf32::default();
            let mut scores = [0i32; 32];
            for c in 0..n_chunks {
                let base = c * 32;
                let take = (m - base).min(32);
                banded_dp_1x32_packed(
                    sa,
                    packed.chunk_slice(c),
                    open,
                    ext,
                    band,
                    &mut buf,
                    &mut scores,
                );
                for lane in 0..take {
                    let u = base + lane;
                    col[u] = if u == a {
                        0.0
                    } else {
                        score_to_dist(scores[lane], self_a, seqs[u].self_max)
                    };
                }
            }
            col
        })
        .collect();

    let mut flat = vec![0.0f64; m * na];
    for ai in 0..na {
        let col = &per_anchor[ai];
        for u in 0..m {
            flat[u * na + ai] = col[u];
        }
    }
    flat
}

/// 利用预打包 `PackedSeqs32` 与锚点矩阵批量计算边列表 `edges` 的精确 DP 距离：
/// 所有锚点边 O(1) 复用/查表，仅对非锚点边调用通用 32-way AVX-512VBMI 核！
#[allow(clippy::too_many_arguments)]
pub fn compute_edges_dp_dist_with_anchors(
    seqs: &[&EncodedSeq],
    packed: &PackedSeqs32,
    anchors: &[usize],
    precomputed_anchor_mat: Option<&[f64]>,
    edges: &[(usize, usize)],
    open: i16,
    ext: i16,
    band: usize,
) -> Vec<f64> {
    let m = seqs.len();
    let na = anchors.len();
    let owned_anc;
    let anc_mat: &[f64] = if let Some(pre) = precomputed_anchor_mat {
        pre
    } else {
        owned_anc = compute_anchor_dp_matrix(seqs, packed, anchors, open, ext, band);
        &owned_anc
    };

    let mut anchor_pos = vec![usize::MAX; m];
    for (ai, &a) in anchors.iter().enumerate() {
        anchor_pos[a] = ai;
    }

    let mut dists = vec![0.0f64; edges.len()];
    let mut missing_edges = Vec::with_capacity(edges.len() / 2);
    let mut missing_idx = Vec::with_capacity(edges.len() / 2);

    for (idx, &(u, v)) in edges.iter().enumerate() {
        let pu = anchor_pos[u];
        if pu != usize::MAX {
            dists[idx] = anc_mat[v * na + pu];
        } else {
            let pv = anchor_pos[v];
            if pv != usize::MAX {
                dists[idx] = anc_mat[u * na + pv];
            } else {
                missing_edges.push((u, v));
                missing_idx.push(idx);
            }
        }
    }

    if !missing_edges.is_empty() {
        let miss_d = compute_edges_dp_dist(seqs, &missing_edges, open, ext, band);
        for (k, &orig_idx) in missing_idx.iter().enumerate() {
            dists[orig_idx] = miss_d[k];
        }
    }
    dists
}

/// 行业内全配对上三角精确 DP 距离（按 `for u in 0..k { for v in (u+1)..k }` 顺序返回）：
/// 一次性打包 `PackedSeqs32` 并 100% 走 1-vs-32 AVX-512 `vpshufb` 查表核，零重复打包！
pub fn compute_dense_dp_upper_dist(
    seqs: &[&EncodedSeq],
    packed: &PackedSeqs32,
    open: i16,
    ext: i16,
    band: usize,
) -> Vec<f64> {
    let k = seqs.len();
    if k <= 1 {
        return Vec::new();
    }
    let total = k * (k - 1) / 2;
    let n_chunks = packed.n_chunks;

    let compute_row = |u: usize, buf: &mut DpStateBuf32, scores: &mut [i32; 32], dst: &mut [f64]| {
        let sa = &seqs[u].seq;
        let self_u = seqs[u].self_max;
        let first_c = (u + 1) / 32;
        let mut out_pos = 0usize;
        for c in first_c..n_chunks {
            let base = c * 32;
            let take = (k - base).min(32);
            banded_dp_1x32_packed(
                sa,
                packed.chunk_slice(c),
                open,
                ext,
                band,
                buf,
                scores,
            );
            let lane_start = (u + 1).saturating_sub(base);
            for lane in lane_start..take {
                let v = base + lane;
                dst[out_pos] = score_to_dist(scores[lane], self_u, seqs[v].self_max);
                out_pos += 1;
            }
        }
    };

    if k < 160 {
        let mut out = vec![0.0f64; total];
        let mut buf = DpStateBuf32::default();
        let mut scores = [0i32; 32];
        let mut off = 0usize;
        for u in 0..(k - 1) {
            let row_len = k - 1 - u;
            compute_row(u, &mut buf, &mut scores, &mut out[off..off + row_len]);
            off += row_len;
        }
        out
    } else {
        const ROW_BLK: usize = 8;
        let n_blks = (k - 1 + ROW_BLK - 1) / ROW_BLK;
        let blocks: Vec<Vec<f64>> = (0..n_blks)
            .into_par_iter()
            .map(|bi| {
                let u_start = bi * ROW_BLK;
                let u_end = (u_start + ROW_BLK).min(k - 1);
                let mut blk_len = 0usize;
                for u in u_start..u_end {
                    blk_len += k - 1 - u;
                }
                let mut blk = vec![0.0f64; blk_len];
                let mut buf = DpStateBuf32::default();
                let mut scores = [0i32; 32];
                let mut off = 0usize;
                for u in u_start..u_end {
                    let row_len = k - 1 - u;
                    compute_row(u, &mut buf, &mut scores, &mut blk[off..off + row_len]);
                    off += row_len;
                }
                blk
            })
            .collect();
        let mut out = Vec::with_capacity(total);
        for b in blocks {
            out.extend_from_slice(&b);
        }
        out
    }
}

/// 批量计算给定无向边列表的零错位固定时刻距离 `ug`
pub fn compute_edges_ug_dist(seqs: &[&EncodedSeq], edges: &[(usize, usize)]) -> Vec<f64> {
    let n = edges.len();
    let mut out = vec![0.0f64; n];
    const CHUNK: usize = 2048;
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * CHUNK;
            for (k, &(u, v)) in edges[base..base + dst.len()].iter().enumerate() {
                let sc = ungapped_score(&seqs[u].seq, &seqs[v].seq);
                dst[k] = score_to_dist(sc, seqs[u].self_max, seqs[v].self_max);
            }
        });
    out
}

/// 批量计算给定无向边列表的皮尔逊相关距离 `1 - corr`（平坦连续布局 + 4 路独立累加掩盖 FP 延迟，100% 逐位一致）
pub fn compute_edges_corr_dist(seqs: &[&EncodedSeq], edges: &[(usize, usize)]) -> Vec<f64> {
    let m = seqs.len();
    if m == 0 || edges.is_empty() {
        return Vec::new();
    }
    let l = seqs[0].cont.len();
    // 预标准化每条连续序列到单一平坦内存块，消除 5000+ 小 Vec 指针追逐
    let mut normed_flat = vec![0.0f32; m * l];
    normed_flat
        .par_chunks_mut(l)
        .enumerate()
        .for_each(|(u, dst)| {
            let cont = &seqs[u].cont;
            let lf = l as f64;
            let mut sum = 0.0f64;
            for &v in cont {
                sum += v as f64;
            }
            let mean = sum / lf;
            let mut var = 0.0f64;
            for &v in cont {
                let d = v as f64 - mean;
                var += d * d;
            }
            let inv_std = if var > 1e-18 {
                1.0 / var.sqrt()
            } else {
                0.0
            };
            for i in 0..l {
                dst[i] = ((cont[i] as f64 - mean) * inv_std) as f32;
            }
        });

    let n = edges.len();
    let mut out = vec![0.0f64; n];
    const CHUNK: usize = 2048;
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * CHUNK;
            let sub = &edges[base..base + dst.len()];
            let mut k = 0usize;
            while k + 4 <= sub.len() {
                let (u0, v0) = sub[k];
                let (u1, v1) = sub[k + 1];
                let (u2, v2) = sub[k + 2];
                let (u3, v3) = sub[k + 3];
                let a0 = &normed_flat[u0 * l..(u0 + 1) * l];
                let b0 = &normed_flat[v0 * l..(v0 + 1) * l];
                let a1 = &normed_flat[u1 * l..(u1 + 1) * l];
                let b1 = &normed_flat[v1 * l..(v1 + 1) * l];
                let a2 = &normed_flat[u2 * l..(u2 + 1) * l];
                let b2 = &normed_flat[v2 * l..(v2 + 1) * l];
                let a3 = &normed_flat[u3 * l..(u3 + 1) * l];
                let b3 = &normed_flat[v3 * l..(v3 + 1) * l];
                let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for i in 0..l {
                    d0 += a0[i] * b0[i];
                    d1 += a1[i] * b1[i];
                    d2 += a2[i] * b2[i];
                    d3 += a3[i] * b3[i];
                }
                dst[k] = (1.0 - (d0 as f64)).clamp(0.0, 2.0);
                dst[k + 1] = (1.0 - (d1 as f64)).clamp(0.0, 2.0);
                dst[k + 2] = (1.0 - (d2 as f64)).clamp(0.0, 2.0);
                dst[k + 3] = (1.0 - (d3 as f64)).clamp(0.0, 2.0);
                k += 4;
            }
            while k < sub.len() {
                let (u, v) = sub[k];
                let a = &normed_flat[u * l..(u + 1) * l];
                let b = &normed_flat[v * l..(v + 1) * l];
                let mut dot = 0.0f32;
                for i in 0..l {
                    dot += a[i] * b[i];
                }
                dst[k] = (1.0 - (dot as f64)).clamp(0.0, 2.0);
                k += 1;
            }
        });
    out
}

/// 精确全矩阵皮尔逊相关距离（小规模如行业内 m <= 600，直接调公共核 batch_corr_upper_row_major_f32）
pub fn compute_dense_corr_matrix(seqs: &[&EncodedSeq]) -> Vec<f64> {
    let m = seqs.len();
    if m <= 1 {
        return vec![0.0; m * m];
    }
    let l = seqs[0].cont.len();
    // row_major: 行=时间步 t (0..l)，列=股票 u (0..m)
    let mut row_major = vec![0.0f32; l * m];
    for t in 0..l {
        let row_off = t * m;
        for u in 0..m {
            row_major[row_off + u] = seqs[u].cont[t];
        }
    }
    let mut upper = vec![0.0f32; m * (m - 1) / 2];
    features_core::batch_corr_upper_row_major_f32(&row_major, l, m, &mut upper);
    let mut mat = vec![0.0f64; m * m];
    let mut idx = 0usize;
    for u in 0..m {
        for v in (u + 1)..m {
            let r = upper[idx];
            let d = if r.is_finite() {
                (1.0 - r as f64).clamp(0.0, 2.0)
            } else {
                1.0
            };
            mat[u * m + v] = d;
            mat[v * m + u] = d;
            idx += 1;
        }
    }
    mat
}

/// 确定性选取最多 target_anchors 个全市场锚点（每个申万一级行业取昨日市值最大的有效股 + 等距补齐）
pub fn select_market_anchors(
    n_valid: usize,
    industries: &[i32],
    log_caps: &[f64],
    target_anchors: usize,
) -> Vec<usize> {
    if n_valid <= target_anchors {
        return (0..n_valid).collect();
    }
    let mut chosen = Vec::with_capacity(target_anchors);
    let mut used = vec![false; n_valid];

    // 1..=31 每个申万一级行业挑昨日市值最大的有效股（平局取下标最小）
    for ind_id in 1..=31 {
        let mut best: Option<(f64, usize)> = None;
        for u in 0..n_valid {
            if industries[u] == ind_id {
                let cap = if log_caps[u].is_finite() {
                    log_caps[u]
                } else {
                    -1e9
                };
                match best {
                    None => best = Some((cap, u)),
                    Some((bcap, _)) if cap > bcap => best = Some((cap, u)),
                    _ => {}
                }
            }
        }
        if let Some((_, u)) = best {
            if chosen.len() < target_anchors && !used[u] {
                used[u] = true;
                chosen.push(u);
            }
        }
    }
    // 若不足 target_anchors，按等距下标补足
    if chosen.len() < target_anchors {
        let need = target_anchors - chosen.len();
        for k in 0..need {
            let mut pos = (k * n_valid) / need.max(1);
            while pos < n_valid && used[pos] {
                pos += 1;
            }
            if pos >= n_valid {
                pos = 0;
                while pos < n_valid && used[pos] {
                    pos += 1;
                }
            }
            if pos < n_valid && !used[pos] {
                used[pos] = true;
                chosen.push(pos);
            }
        }
    }
    chosen.sort_unstable();
    chosen
}

/// 全市场候选无向边构建：
/// 1) 每只股票对全部锚点做精确带状 DP，获得 M 维锚点演化距离剖面（1-vs-32 AVX-512 极速算一次，后续直接复用免重算）；
/// 2) 结合 18 维 k-mer 转移剖面标准化成 (M + 18) 维嵌入，计算全市场余弦相似度筛每只股票 Top-K 候选近邻；
/// 3) 并入所有“节点-锚点”与“锚点-锚点”边，排序去重返回确定性无向边列表 `(u, v)` (u < v) 及扁平锚点距离矩阵 (`m * na`)。
pub fn screen_full_market_candidates(
    seqs: &[&EncodedSeq],
    packed: &PackedSeqs32,
    anchors: &[usize],
    open_ref: i16,
    ext_ref: i16,
    band_ref: usize,
    top_k: usize,
) -> (Vec<(usize, usize)>, Vec<f64>) {
    let m = seqs.len();
    let na = anchors.len();
    if m <= 1 {
        return (Vec::new(), Vec::new());
    }

    // 1. 计算所有节点到 na 个锚点的精确 DP 距离（1-vs-32 AVX-512）
    let node_anchor_dists =
        compute_anchor_dp_matrix(seqs, packed, anchors, open_ref, ext_ref, band_ref);

    // 2. 构造 (na + 18) 维列标准化特征并 L2 归一化每行，用于快速全市场 Top-K 近邻检索
    let dim = na + 18;
    let mut feat = vec![0.0f32; m * dim];
    for u in 0..m {
        for ai in 0..na {
            feat[u * dim + ai] = (-node_anchor_dists[u * na + ai]) as f32;
        }
        for k in 0..18 {
            feat[u * dim + na + k] = seqs[u].kmer_prof[k];
        }
    }
    // 按列 z-score
    for d in 0..dim {
        let mut sum = 0.0f64;
        for u in 0..m {
            sum += feat[u * dim + d] as f64;
        }
        let mean = sum / (m as f64);
        let mut var = 0.0f64;
        for u in 0..m {
            let diff = feat[u * dim + d] as f64 - mean;
            var += diff * diff;
        }
        let inv_std = if var > 1e-12 {
            ((m as f64) / var).sqrt()
        } else {
            0.0
        };
        for u in 0..m {
            feat[u * dim + d] = ((feat[u * dim + d] as f64 - mean) * inv_std) as f32;
        }
    }
    // 按行归一化为单位向量
    for u in 0..m {
        let row = &mut feat[u * dim..(u + 1) * dim];
        let mut norm2 = 0.0f32;
        for &v in row.iter() {
            norm2 += v * v;
        }
        let inv = if norm2 > 1e-12 {
            1.0 / norm2.sqrt()
        } else {
            0.0
        };
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    // 3. 极速全市场 Top-K 余弦检索：列转置 + 4x16 跨 v 寄存器分块（沿 d 顺序加乘 100% 逐位一致）+ 24-heap SIMD 过滤
    let k_eff = top_k.min(m.saturating_sub(1));
    let m_pad = (m + 15) & !15;
    let mut feat_t = vec![0.0f32; dim * m_pad];
    for d in 0..dim {
        let dst = &mut feat_t[d * m_pad..d * m_pad + m];
        for u in 0..m {
            dst[u] = feat[u * dim + d];
        }
    }

    #[inline]
    fn heap_is_worse(a: (f32, usize), b: (f32, usize)) -> bool {
        // 堆顶为最差：dot 更小，或 dot 相等且 v 更大
        match a.0.total_cmp(&b.0) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Greater => false,
            std::cmp::Ordering::Equal => a.1 > b.1,
        }
    }

    #[inline]
    fn sift_down(heap: &mut [(f32, usize)], mut i: usize) {
        let len = heap.len();
        loop {
            let l = 2 * i + 1;
            if l >= len {
                break;
            }
            let r = l + 1;
            let mut worst = l;
            if r < len && heap_is_worse(heap[r], heap[l]) {
                worst = r;
            }
            if heap_is_worse(heap[worst], heap[i]) {
                heap.swap(i, worst);
                i = worst;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn extract_topk_from_dots(
        u: usize,
        dots: &mut [f32],
        m: usize,
        k_eff: usize,
        heap: &mut Vec<(f32, usize)>,
        out_edges: &mut Vec<(usize, usize)>,
    ) {
        if k_eff == 0 {
            return;
        }
        dots[u] = f32::NEG_INFINITY;
        for v in m..dots.len() {
            dots[v] = f32::NEG_INFINITY;
        }
        heap.clear();
        let mut v = 0usize;
        while heap.len() < k_eff && v < m {
            if v != u {
                heap.push((dots[v], v));
            }
            v += 1;
        }
        for i in (0..(heap.len() / 2)).rev() {
            sift_down(heap, i);
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            use std::arch::x86_64::*;
            // 先处理对齐到 16 的头部
            let v_aligned = (v + 15) & !15;
            let v_head_end = v_aligned.min(m);
            while v < v_head_end {
                let d = dots[v];
                if heap_is_worse(heap[0], (d, v)) {
                    heap[0] = (d, v);
                    sift_down(heap, 0);
                }
                v += 1;
            }
            let mut thr = heap[0].0;
            let mut v_thr = _mm512_set1_ps(if thr == 0.0 { -1e-38f32 } else { thr });
            let mut vb = v;
            while vb < m {
                let vd = _mm512_loadu_ps(dots.as_ptr().add(vb));
                let mut mask = _mm512_cmp_ps_mask(vd, v_thr, _CMP_GT_OQ);
                if mask != 0 {
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let vv = vb + lane;
                        let d = *dots.get_unchecked(vv);
                        if heap_is_worse(heap[0], (d, vv)) {
                            heap[0] = (d, vv);
                            sift_down(heap, 0);
                            thr = heap[0].0;
                            v_thr = _mm512_set1_ps(if thr == 0.0 { -1e-38f32 } else { thr });
                        }
                    }
                }
                vb += 16;
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            while v < m {
                let d = dots[v];
                if heap_is_worse(heap[0], (d, v)) {
                    heap[0] = (d, v);
                    sift_down(heap, 0);
                }
                v += 1;
            }
        }

        for &(_, nb) in heap.iter() {
            out_edges.push(if u < nb { (u, nb) } else { (nb, u) });
        }
    }

    const U_BLOCK: usize = 32;
    let n_ublks = (m + U_BLOCK - 1) / U_BLOCK;
    let per_blk_edges: Vec<Vec<(usize, usize)>> = (0..n_ublks)
        .into_par_iter()
        .map(|bi| {
            let u_start = bi * U_BLOCK;
            let u_end = (u_start + U_BLOCK).min(m);
            let mut out_edges = Vec::with_capacity((u_end - u_start) * k_eff);
            let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k_eff);
            let mut dots0 = vec![0.0f32; m_pad];
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            let mut dots1 = vec![0.0f32; m_pad];
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            let mut dots2 = vec![0.0f32; m_pad];
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            let mut dots3 = vec![0.0f32; m_pad];

            let mut u = u_start;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            unsafe {
                use std::arch::x86_64::*;
                let ft_ptr = feat_t.as_ptr();
                while u + 4 <= u_end {
                    let ru0 = &feat[u * dim..(u + 1) * dim];
                    let ru1 = &feat[(u + 1) * dim..(u + 2) * dim];
                    let ru2 = &feat[(u + 2) * dim..(u + 3) * dim];
                    let ru3 = &feat[(u + 3) * dim..(u + 4) * dim];
                    let mut vb = 0usize;
                    while vb < m_pad {
                        let mut acc0 = _mm512_setzero_ps();
                        let mut acc1 = _mm512_setzero_ps();
                        let mut acc2 = _mm512_setzero_ps();
                        let mut acc3 = _mm512_setzero_ps();
                        for d in 0..dim {
                            let bv = _mm512_loadu_ps(ft_ptr.add(d * m_pad + vb));
                            let a0 = _mm512_set1_ps(*ru0.get_unchecked(d));
                            let a1 = _mm512_set1_ps(*ru1.get_unchecked(d));
                            let a2 = _mm512_set1_ps(*ru2.get_unchecked(d));
                            let a3 = _mm512_set1_ps(*ru3.get_unchecked(d));
                            acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(a0, bv));
                            acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(a1, bv));
                            acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(a2, bv));
                            acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(a3, bv));
                        }
                        _mm512_storeu_ps(dots0.as_mut_ptr().add(vb), acc0);
                        _mm512_storeu_ps(dots1.as_mut_ptr().add(vb), acc1);
                        _mm512_storeu_ps(dots2.as_mut_ptr().add(vb), acc2);
                        _mm512_storeu_ps(dots3.as_mut_ptr().add(vb), acc3);
                        vb += 16;
                    }
                    extract_topk_from_dots(u, &mut dots0, m, k_eff, &mut heap, &mut out_edges);
                    extract_topk_from_dots(u + 1, &mut dots1, m, k_eff, &mut heap, &mut out_edges);
                    extract_topk_from_dots(u + 2, &mut dots2, m, k_eff, &mut heap, &mut out_edges);
                    extract_topk_from_dots(u + 3, &mut dots3, m, k_eff, &mut heap, &mut out_edges);
                    u += 4;
                }
                while u < u_end {
                    let ru0 = &feat[u * dim..(u + 1) * dim];
                    let mut vb = 0usize;
                    while vb < m_pad {
                        let mut acc0 = _mm512_setzero_ps();
                        for d in 0..dim {
                            let bv = _mm512_loadu_ps(ft_ptr.add(d * m_pad + vb));
                            let a0 = _mm512_set1_ps(*ru0.get_unchecked(d));
                            acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(a0, bv));
                        }
                        _mm512_storeu_ps(dots0.as_mut_ptr().add(vb), acc0);
                        vb += 16;
                    }
                    extract_topk_from_dots(u, &mut dots0, m, k_eff, &mut heap, &mut out_edges);
                    u += 1;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
            {
                while u < u_end {
                    let ru = &feat[u * dim..(u + 1) * dim];
                    dots0[..m].fill(0.0);
                    for d in 0..dim {
                        let a = ru[d];
                        let ft = &feat_t[d * m_pad..d * m_pad + m];
                        for v in 0..m {
                            dots0[v] += a * ft[v];
                        }
                    }
                    extract_topk_from_dots(u, &mut dots0, m, k_eff, &mut heap, &mut out_edges);
                    u += 1;
                }
            }
            out_edges
        })
        .collect();

    let mut all_edges = Vec::with_capacity(m * (na + k_eff));
    for u in 0..m {
        for &a in anchors {
            if u != a {
                all_edges.push(if u < a { (u, a) } else { (a, u) });
            }
        }
    }
    for list in per_blk_edges {
        all_edges.extend(list);
    }
    all_edges.sort_unstable();
    all_edges.dedup();
    (all_edges, node_anchor_dists)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simd32_matches_scalar_exact() {
        let mut pairs_owned = Vec::new();
        for k in 0..32usize {
            let mut a = Vec::with_capacity(95);
            let mut b = Vec::with_capacity(95);
            for i in 0..95usize {
                a.push(((i * 7 + k * 3) % 10) as u8);
                b.push(((i * 5 + k * 11 + 2) % 10) as u8);
            }
            pairs_owned.push((a, b));
        }
        let refs: Vec<(&[u8], &[u8])> = pairs_owned
            .iter()
            .map(|(a, b)| (a.as_slice(), b.as_slice()))
            .collect();
        for &(op, ex, bnd) in &[(3i16, 1i16, 10usize), (3, 1, 8), (7, 2, 5), (7, 2, 4), (3, 1, 0)] {
            let mut batch_out = [0i32; 32];
            banded_dp_scores_32(&refs, op, ex, bnd, &mut batch_out);
            for k in 0..32 {
                let sc = banded_dp_score_scalar(&pairs_owned[k].0, &pairs_owned[k].1, op, ex, bnd);
                assert_eq!(batch_out[k], sc, "32-way mismatch at lane {k}");
                let sc_rev =
                    banded_dp_score_scalar(&pairs_owned[k].1, &pairs_owned[k].0, op, ex, bnd);
                assert_eq!(sc, sc_rev, "symmetry mismatch at lane {k}");
            }

            // 校验 1-vs-32 打包查表核与标量逐位一致
            let encs: Vec<EncodedSeq> = pairs_owned
                .iter()
                .map(|(_, b)| EncodedSeq {
                    valid: true,
                    seq: b.clone(),
                    self_max: 100.0,
                    cont: vec![],
                    kmer_prof: [0.0; 18],
                })
                .collect();
            let erefs: Vec<&EncodedSeq> = encs.iter().collect();
            let packed = PackedSeqs32::build(&erefs);
            let mut buf = DpStateBuf32::default();
            let mut out1x32 = [0i32; 32];
            banded_dp_1x32_packed(
                &pairs_owned[0].0,
                packed.chunk_slice(0),
                op,
                ex,
                bnd,
                &mut buf,
                &mut out1x32,
            );
            for k in 0..32 {
                let sc = banded_dp_score_scalar(&pairs_owned[0].0, &pairs_owned[k].1, op, ex, bnd);
                assert_eq!(out1x32[k], sc, "1x32 mismatch at lane {k}");
            }
        }
    }
}
