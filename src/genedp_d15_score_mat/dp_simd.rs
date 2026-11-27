//! 8 车道 AVX2 + 16 车道 AVX-512 双任务融合带状仿射空位动态规划核（严格零内层分支、零全表清零、零浮点位掩码回溯）。
//!
//! - 一次扫描序列对 `(a, b)` 同时在 8 张计分表 `[fixed, mkt_b45, mkt_b62, mkt_b80, ind_b62, self_hist, pam5, sup_up]` 上完成全局带状对齐与回溯；
//! - 当同流的 `d2d` 与 `vsind` 均存在（同长度 `l`、同 `a` 序列、同 `band`、同 8 张表）时，
//!   在支持 AVX-512F+BW+VL 的 CPU 上用 512-bit 16 车道单趟同步完成两个任务（低 8 车道 = `d2d`，高 8 车道 = `vsind`），
//!   吞吐翻倍且每个格子的分数与平局打破规则与标量原版 100% 逐位一致；
//! - 在非 AVX-512 / 非 AVX2 目标上自动回退至安全等价的 8 车道 AVX2 或纯标量实现。

use super::letters::K_STATES;
use super::matrices::{quantize_mat, Mat9, SCALE_INT};

pub const N_LANES: usize = 8;
pub const BAND_DEFAULT: usize = 24;
const NEG_INF: i32 = -500_000_000;

pub const GAP_OPEN: i32 = 135;
pub const GAP_EXT: i32 = 45;

// 回溯位掩码标志（预计算在 81 字节 LUT 中，彻底消除回溯循环内的浮点比较）
const FLG_PAIR: u8 = 1; // ux != 0 || vy != 0
const FLG_SAME: u8 = 2; // ux == vy && ux != 0
const FLG_SOFT: u8 = 4; // ux != vy && (ux != 0 || vy != 0) && s_val > 0.15
const FLG_HARD: u8 = 8; // (ux != 0 || vy != 0) && s_val < -0.50
const FLG_BOTH: u8 = 16; // ux != 0 && vy != 0

#[repr(align(64))]
#[derive(Clone)]
pub struct PackedTables8 {
    pub lut: [[i32; N_LANES]; K_STATES * K_STATES],
    pub flags: [[u8; K_STATES * K_STATES]; N_LANES],
}

impl PackedTables8 {
    #[inline]
    fn compute_flags_for_mat(m: &Mat9) -> [u8; K_STATES * K_STATES] {
        let mut fl = [0u8; K_STATES * K_STATES];
        for ux in 0..K_STATES {
            for vy in 0..K_STATES {
                let mut f = 0u8;
                if ux != 0 || vy != 0 {
                    f |= FLG_PAIR;
                    let s_val = m[ux][vy];
                    if ux == vy {
                        f |= FLG_SAME;
                    } else if s_val > 0.15 {
                        f |= FLG_SOFT;
                    }
                    if s_val < -0.50 {
                        f |= FLG_HARD;
                    }
                    if ux != 0 && vy != 0 {
                        f |= FLG_BOTH;
                    }
                }
                fl[ux * K_STATES + vy] = f;
            }
        }
        fl
    }

    pub fn from_mats(mats: &[&Mat9; N_LANES]) -> Self {
        let mut lut = [[0i32; N_LANES]; K_STATES * K_STATES];
        let mut flags = [[0u8; K_STATES * K_STATES]; N_LANES];
        for lane in 0..N_LANES {
            let q = quantize_mat(mats[lane]);
            for x in 0..K_STATES {
                for y in 0..K_STATES {
                    lut[x * K_STATES + y][lane] = q[x][y];
                }
            }
            flags[lane] = Self::compute_flags_for_mat(mats[lane]);
        }
        Self { lut, flags }
    }

    /// 预打包 7 条全市场/行业共享车道（除第 5 车道 `self_hist` 外），每股仅需填第 5 车道
    pub fn from_shared_7(
        fixed: &Mat9,
        mkt_b45: &Mat9,
        mkt_b62: &Mat9,
        mkt_b80: &Mat9,
        ind_b62: &Mat9,
        pam5: &Mat9,
        sup_up: &Mat9,
    ) -> Self {
        let dummy = ind_b62;
        Self::from_mats(&[
            fixed, mkt_b45, mkt_b62, mkt_b80, ind_b62, dummy, pam5, sup_up,
        ])
    }

    /// 仅覆写第 5 号车道 (`self_hist_mat`)，省去其余 7 张表的重复量化与标志构建
    #[inline]
    pub fn set_lane5(&mut self, self_hist_mat: &Mat9) {
        let mut fl = [0u8; K_STATES * K_STATES];
        for x in 0..K_STATES {
            for y in 0..K_STATES {
                let idx = x * K_STATES + y;
                let s_val = self_hist_mat[x][y];
                self.lut[idx][5] = (s_val * SCALE_INT).round() as i32;
                let mut f = 0u8;
                if x != 0 || y != 0 {
                    f |= FLG_PAIR;
                    if x == y {
                        f |= FLG_SAME;
                    } else if s_val > 0.15 {
                        f |= FLG_SOFT;
                    }
                    if s_val < -0.50 {
                        f |= FLG_HARD;
                    }
                    if x != 0 && y != 0 {
                        f |= FLG_BOTH;
                    }
                }
                fl[idx] = f;
            }
        }
        self.flags[5] = fl;
    }
}

/// 每线程 DP 复用的临时工作缓冲（通过 `rayon::for_each_init` 生命周期管理，计算结束即释放，无 TLS 常驻占用）。
#[derive(Default)]
pub struct SimdDpWork {
    h_prev: Vec<[i32; N_LANES]>,
    h_cur: Vec<[i32; N_LANES]>,
    x_prev: Vec<[i32; N_LANES]>,
    x_cur: Vec<[i32; N_LANES]>,
    tr: Vec<[u8; N_LANES]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    h_prev16: Vec<[i32; 16]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    h_cur16: Vec<[i32; 16]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    x_prev16: Vec<[i32; 16]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    x_cur16: Vec<[i32; 16]>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    tr16: Vec<[u8; 16]>,
}

#[derive(Clone, Copy, Default)]
pub struct LaneAlnStats {
    pub norm_score: f64,
    pub id_rate: f64,
    pub soft_equiv_rate: f64,
    pub hard_clash_rate: f64,
    pub dp_flex_gain: f64,
    pub gap_rate: f64,
    pub lag_mean: f64,
    pub ins_del_asym: f64,
}

#[inline(always)]
fn center(i: usize, n: usize, m: usize) -> usize {
    if n == m {
        i
    } else {
        (i * m) / n.max(1)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn traceback_lane_from_stride<const STRIDE: usize>(
    tr_flat: &[[u8; STRIDE]],
    lane_off: usize,
    a: &[u8],
    b: &[u8],
    band: usize,
    width: usize,
    score_i: i32,
    ungapped_i: i32,
    denom: f64,
    flags_lane: &[u8; K_STATES * K_STATES],
) -> LaneAlnStats {
    let n = a.len();
    let m = b.len();
    let norm_score = score_i as f64 / denom;
    let dp_flex_gain = (score_i - ungapped_i) as f64 / denom;

    let mut i = n;
    let mut j = m;
    let mut state = 0u8;
    let mut pairs = 0u32;
    let mut same = 0u32;
    let mut soft_eq = 0u32;
    let mut hard_cl = 0u32;
    let mut ins_n = 0u32;
    let mut del_n = 0u32;
    let mut lag_cnt = 0u32;
    let mut steps = 0u32;

    if n == m {
        let nf = n as f64;
        let mut lag_sum = 0.0f64;
        while i > 0 || j > 0 {
            let p = j + band + 1 - i;
            let tb = unsafe { tr_flat.get_unchecked(i * width + p - 1)[lane_off] };
            steps += 1;
            match state {
                0 => match tb & 3 {
                    0 => break,
                    1 => {
                        let ux = unsafe { *a.get_unchecked(i - 1) } as usize;
                        let vy = unsafe { *b.get_unchecked(j - 1) } as usize;
                        let fl = unsafe { *flags_lane.get_unchecked(ux * K_STATES + vy) };
                        if fl != 0 {
                            pairs += 1;
                            same += ((fl & FLG_SAME) != 0) as u32;
                            soft_eq += ((fl & FLG_SOFT) != 0) as u32;
                            hard_cl += ((fl & FLG_HARD) != 0) as u32;
                            if (fl & FLG_BOTH) != 0 {
                                lag_sum += (i as f64) / nf - (j as f64) / nf;
                                lag_cnt += 1;
                            }
                        }
                        i -= 1;
                        j -= 1;
                    }
                    2 => {
                        ins_n += (unsafe { *a.get_unchecked(i - 1) } != 0) as u32;
                        state = if tb & 4 != 0 { 1 } else { 0 };
                        i -= 1;
                    }
                    _ => {
                        del_n += (unsafe { *b.get_unchecked(j - 1) } != 0) as u32;
                        state = if tb & 8 != 0 { 2 } else { 0 };
                        j -= 1;
                    }
                },
                1 => {
                    ins_n += (unsafe { *a.get_unchecked(i - 1) } != 0) as u32;
                    state = if tb & 4 != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    del_n += (unsafe { *b.get_unchecked(j - 1) } != 0) as u32;
                    state = if tb & 8 != 0 { 2 } else { 0 };
                    j -= 1;
                }
            }
        }
        let gap_tot = ins_n + del_n;
        return LaneAlnStats {
            norm_score,
            id_rate: if pairs > 0 {
                (same as f64) / (pairs as f64)
            } else {
                0.0
            },
            soft_equiv_rate: if pairs > 0 {
                (soft_eq as f64) / (pairs as f64)
            } else {
                0.0
            },
            hard_clash_rate: if pairs > 0 {
                (hard_cl as f64) / (pairs as f64)
            } else {
                0.0
            },
            dp_flex_gain,
            gap_rate: if steps > 0 {
                (gap_tot as f64) / (steps as f64)
            } else {
                0.0
            },
            lag_mean: if lag_cnt >= 3 {
                lag_sum / (lag_cnt as f64)
            } else {
                0.0
            },
            ins_del_asym: if gap_tot > 0 {
                ((ins_n as i32 - del_n as i32) as f64) / (gap_tot as f64)
            } else {
                0.0
            },
        };
    }

    let nf = n as f64;
    let mf = m as f64;
    let mut lag_sum = 0.0f64;
    while i > 0 || j > 0 {
        let p = j + band + 1 - center(i, n, m);
        let tb = unsafe { tr_flat.get_unchecked(i * width + p - 1)[lane_off] };
        steps += 1;
        match state {
            0 => match tb & 3 {
                0 => break,
                1 => {
                    let ux = unsafe { *a.get_unchecked(i - 1) } as usize;
                    let vy = unsafe { *b.get_unchecked(j - 1) } as usize;
                    let fl = unsafe { *flags_lane.get_unchecked(ux * K_STATES + vy) };
                    if fl != 0 {
                        pairs += 1;
                        same += ((fl & FLG_SAME) != 0) as u32;
                        soft_eq += ((fl & FLG_SOFT) != 0) as u32;
                        hard_cl += ((fl & FLG_HARD) != 0) as u32;
                        if (fl & FLG_BOTH) != 0 {
                            lag_sum += (i as f64) / nf - (j as f64) / mf;
                            lag_cnt += 1;
                        }
                    }
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    ins_n += (unsafe { *a.get_unchecked(i - 1) } != 0) as u32;
                    state = if tb & 4 != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    del_n += (unsafe { *b.get_unchecked(j - 1) } != 0) as u32;
                    state = if tb & 8 != 0 { 2 } else { 0 };
                    j -= 1;
                }
            },
            1 => {
                ins_n += (unsafe { *a.get_unchecked(i - 1) } != 0) as u32;
                state = if tb & 4 != 0 { 1 } else { 0 };
                i -= 1;
            }
            _ => {
                del_n += (unsafe { *b.get_unchecked(j - 1) } != 0) as u32;
                state = if tb & 8 != 0 { 2 } else { 0 };
                j -= 1;
            }
        }
    }
    let inv_pairs = if pairs > 0 { 1.0 / (pairs as f64) } else { 0.0 };
    let gap_tot = ins_n + del_n;
    LaneAlnStats {
        norm_score,
        id_rate: (same as f64) * inv_pairs,
        soft_equiv_rate: (soft_eq as f64) * inv_pairs,
        hard_clash_rate: (hard_cl as f64) * inv_pairs,
        dp_flex_gain,
        gap_rate: if steps > 0 {
            (gap_tot as f64) / (steps as f64)
        } else {
            0.0
        },
        lag_mean: if lag_cnt >= 3 {
            lag_sum / (lag_cnt as f64)
        } else {
            0.0
        },
        ins_del_asym: if gap_tot > 0 {
            ((ins_n as i32 - del_n as i32) as f64) / (gap_tot as f64)
        } else {
            0.0
        },
    }
}

/// 8 车道预打包带状全局仿射空位 DP（显式 AVX2 内环 + 标量回退 + 零内层分支 + 零全表清零）
pub fn align_8_packed_banded(
    a: &[u8],
    b: &[u8],
    packed: &PackedTables8,
    band: usize,
    w: &mut SimdDpWork,
) -> [LaneAlnStats; N_LANES] {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return [LaneAlnStats::default(); N_LANES];
    }
    let width = 2 * band + 1;
    let row_len = width + 4; // 含左侧 [0] 与右侧 [width+1..width+4] 哨兵，消灭内层边界分支

    w.h_prev.resize(row_len, [NEG_INF; N_LANES]);
    w.h_cur.resize(row_len, [NEG_INF; N_LANES]);
    w.x_prev.resize(row_len, [NEG_INF; N_LANES]);
    w.x_cur.resize(row_len, [NEG_INF; N_LANES]);
    w.h_prev[..row_len].fill([NEG_INF; N_LANES]);
    w.x_prev[..row_len].fill([NEG_INF; N_LANES]);

    let need_tr = (n + 1) * width;
    if w.tr.len() < need_tr {
        w.tr.resize(need_tr, [0u8; N_LANES]);
    }
    w.tr[band] = [0u8; N_LANES];

    w.h_prev[band + 1] = [0; N_LANES];
    let j0_end = band.min(m) + 1;
    for j in 1..j0_end {
        let p = band + 1 + j;
        let v = -(GAP_OPEN + (j as i32 - 1) * GAP_EXT);
        w.h_prev[p] = [v; N_LANES];
        let tb = 3u8 | if j > 1 { 8u8 } else { 0u8 };
        w.tr[p - 1] = [tb; N_LANES];
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        dp_core_8_avx2(a, b, &packed.lut, band, width, row_len, w);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        dp_core_8_scalar(a, b, &packed.lut, band, width, row_len, w);
    }

    let min_nm = n.min(m);
    let mut ungapped = [0i32; N_LANES];
    for idx in 0..min_nm {
        let sc = packed.lut[(a[idx] as usize) * K_STATES + (b[idx] as usize)];
        for lane in 0..N_LANES {
            ungapped[lane] += sc[lane];
        }
    }
    if n != m {
        let diff = n.abs_diff(m) as i32;
        let pen = GAP_OPEN + (diff - 1) * GAP_EXT;
        for lane in 0..N_LANES {
            ungapped[lane] -= pen;
        }
    }

    let end_p = m + band + 1 - center(n, n, m);
    let end_scores = w.h_prev[end_p];
    let denom = ((n.max(m) as f64) * SCALE_INT).max(1.0);

    let mut out = [LaneAlnStats::default(); N_LANES];
    for lane in 0..N_LANES {
        out[lane] = traceback_lane_from_stride(
            &w.tr,
            lane,
            a,
            b,
            band,
            width,
            end_scores[lane],
            ungapped[lane],
            denom,
            &packed.flags[lane],
        );
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
unsafe fn dp_core_8_avx2(
    a: &[u8],
    b: &[u8],
    lut: &[[i32; N_LANES]; K_STATES * K_STATES],
    band: usize,
    width: usize,
    row_len: usize,
    w: &mut SimdDpWork,
) {
    use std::arch::x86_64::*;
    let n = a.len();
    let m = b.len();
    let v_neg_inf = _mm256_set1_epi32(NEG_INF);
    let v_gap_open = _mm256_set1_epi32(GAP_OPEN);
    let v_gap_ext = _mm256_set1_epi32(GAP_EXT);
    let v1 = _mm256_set1_epi32(1);
    let v2 = _mm256_set1_epi32(2);
    let v4 = _mm256_set1_epi32(4);
    let v8 = _mm256_set1_epi32(8);

    for i in 1..(n + 1) {
        let base = i * width;
        let ci = center(i, n, m);
        let cp = center(i - 1, n, m);
        let d = ci - cp;
        let jlo = ci.saturating_sub(band);
        let jhi_excl = m.min(ci + band) + 1;
        let ai_base = (*a.get_unchecked(i - 1) as usize) * K_STATES;

        let h_prev_ptr = w.h_prev.as_ptr();
        let x_prev_ptr = w.x_prev.as_ptr();
        let h_cur_ptr = w.h_cur.as_mut_ptr();
        let x_cur_ptr = w.x_cur.as_mut_ptr();
        let tr_ptr = w.tr.as_mut_ptr();

        // 仅填充当前行边界哨兵（比整行清零更少写，且确保外侧全部为 NEG_INF）
        let p_first = jlo + band + 1 - ci;
        let p_after = jhi_excl + band + 1 - ci;
        for k in 0..p_first {
            _mm256_storeu_si256(h_cur_ptr.add(k) as *mut __m256i, v_neg_inf);
            _mm256_storeu_si256(x_cur_ptr.add(k) as *mut __m256i, v_neg_inf);
        }
        for k in p_after..row_len {
            _mm256_storeu_si256(h_cur_ptr.add(k) as *mut __m256i, v_neg_inf);
            _mm256_storeu_si256(x_cur_ptr.add(k) as *mut __m256i, v_neg_inf);
        }

        let mut y_left = v_neg_inf;
        let mut h_left = v_neg_inf;
        let j_start = if jlo == 0 {
            let p0 = band + 1 - ci;
            let v = -(GAP_OPEN + (i as i32 - 1) * GAP_EXT);
            let vv = _mm256_set1_epi32(v);
            _mm256_storeu_si256(h_cur_ptr.add(p0) as *mut __m256i, vv);
            _mm256_storeu_si256(x_cur_ptr.add(p0) as *mut __m256i, vv);
            let tb = 2u8 | if i > 1 { 4u8 } else { 0u8 };
            *tr_ptr.add(base + p0 - 1) = [tb; N_LANES];
            h_left = vv;
            1
        } else {
            jlo
        };

        let mut p = j_start + band + 1 - ci;
        let mut hd = _mm256_loadu_si256(h_prev_ptr.add(p + d - 1) as *const __m256i);
        for j in j_start..jhi_excl {
            let pu = p + d;
            let hu = _mm256_loadu_si256(h_prev_ptr.add(pu) as *const __m256i);
            let xu = _mm256_loadu_si256(x_prev_ptr.add(pu) as *const __m256i);
            let bj = *b.get_unchecked(j - 1) as usize;
            let ps = _mm256_loadu_si256(lut.as_ptr().add(ai_base + bj) as *const __m256i);

            let x1 = _mm256_sub_epi32(hu, v_gap_open);
            let x2 = _mm256_sub_epi32(xu, v_gap_ext);
            let x_gt = _mm256_cmpgt_epi32(x2, x1);
            let xv = _mm256_max_epi32(x1, x2);
            let xc = _mm256_and_si256(x_gt, v4);

            let y1 = _mm256_sub_epi32(h_left, v_gap_open);
            let y2 = _mm256_sub_epi32(y_left, v_gap_ext);
            let y_gt = _mm256_cmpgt_epi32(y2, y1);
            let yv = _mm256_max_epi32(y1, y2);
            let yc = _mm256_and_si256(y_gt, v8);

            let dd = _mm256_add_epi32(hd, ps);
            let max_xy = _mm256_max_epi32(xv, yv);
            let hv = _mm256_max_epi32(dd, max_xy);

            let yv_gt_xv = _mm256_cmpgt_epi32(yv, xv);
            let op_xy = _mm256_sub_epi32(v2, yv_gt_xv);
            let xy_gt_dd = _mm256_cmpgt_epi32(max_xy, dd);
            let op = _mm256_blendv_epi8(v1, op_xy, xy_gt_dd);
            let tb32 = _mm256_or_si256(op, _mm256_or_si256(xc, yc));

            _mm256_storeu_si256(h_cur_ptr.add(p) as *mut __m256i, hv);
            _mm256_storeu_si256(x_cur_ptr.add(p) as *mut __m256i, xv);
            h_left = hv;
            y_left = yv;
            hd = hu;

            #[cfg(all(target_feature = "avx512vl", target_feature = "avx512bw"))]
            {
                let packed8 = _mm256_cvtepi32_epi8(tb32);
                _mm_storel_epi64(tr_ptr.add(base + p - 1) as *mut __m128i, packed8);
            }
            #[cfg(not(all(target_feature = "avx512vl", target_feature = "avx512bw")))]
            {
                let lo = _mm256_castsi256_si128(tb32);
                let hi = _mm256_extracti128_si256(tb32, 1);
                let p16 = _mm_packus_epi32(lo, hi);
                let p8 = _mm_packus_epi16(p16, p16);
                _mm_storel_epi64(tr_ptr.add(base + p - 1) as *mut __m128i, p8);
            }
            p += 1;
        }
        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn dp_core_8_scalar(
    a: &[u8],
    b: &[u8],
    lut: &[[i32; N_LANES]; K_STATES * K_STATES],
    band: usize,
    width: usize,
    row_len: usize,
    w: &mut SimdDpWork,
) {
    let n = a.len();
    let m = b.len();
    for i in 1..(n + 1) {
        let base = i * width;
        let ci = center(i, n, m);
        let cp = center(i - 1, n, m);
        let d = ci - cp;
        let mut y_left = [NEG_INF; N_LANES];
        w.h_cur[..row_len].fill([NEG_INF; N_LANES]);
        w.x_cur[..row_len].fill([NEG_INF; N_LANES]);

        let jlo = ci.saturating_sub(band);
        let jhi_excl = m.min(ci + band) + 1;
        let ai_base = (a[i - 1] as usize) * K_STATES;
        let j_start = if jlo == 0 {
            let p0 = band + 1 - ci;
            let v = -(GAP_OPEN + (i as i32 - 1) * GAP_EXT);
            w.h_cur[p0] = [v; N_LANES];
            w.x_cur[p0] = [v; N_LANES];
            let tb = 2u8 | if i > 1 { 4u8 } else { 0u8 };
            w.tr[base + p0 - 1] = [tb; N_LANES];
            1
        } else {
            jlo
        };
        for j in j_start..jhi_excl {
            let p = j + band + 1 - ci;
            let pu = p + d;
            let pd = pu - 1;
            let hu = w.h_prev[pu];
            let xu = w.x_prev[pu];
            let hd = w.h_prev[pd];
            let ps = lut[ai_base + (b[j - 1] as usize)];
            let h_left = w.h_cur[p - 1];
            let mut hc = [0i32; N_LANES];
            let mut xc = [0i32; N_LANES];
            let mut tb = [0u8; N_LANES];
            for lane in 0..N_LANES {
                let x1 = hu[lane] - GAP_OPEN;
                let x2 = xu[lane] - GAP_EXT;
                let xv = if x2 > x1 { x2 } else { x1 };
                let xbit = if x2 > x1 { 4u8 } else { 0u8 };
                let y1 = h_left[lane] - GAP_OPEN;
                let y2 = y_left[lane] - GAP_EXT;
                let yv = if y2 > y1 { y2 } else { y1 };
                let ybit = if y2 > y1 { 8u8 } else { 0u8 };
                let dd = hd[lane] + ps[lane];
                let (hv, op) = if dd >= xv && dd >= yv {
                    (dd, 1u8)
                } else if xv >= yv {
                    (xv, 2u8)
                } else {
                    (yv, 3u8)
                };
                hc[lane] = hv;
                xc[lane] = xv;
                y_left[lane] = yv;
                tb[lane] = op | xbit | ybit;
            }
            w.h_cur[p] = hc;
            w.x_cur[p] = xc;
            w.tr[base + p - 1] = tb;
        }
        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }
}

/// 16 车道 AVX-512 双任务同步带状 DP：`a` 同时与等长 `b0` (`d2d`)、`b1` (`vsind`) 在 8 张表上对齐！
/// 若 CPU 不支持 AVX-512 或长度不等则自动退化为两次 `align_8_packed_banded`。
pub fn align_8_dual_same_len(
    a: &[u8],
    b0: &[u8],
    b1: &[u8],
    packed: &PackedTables8,
    band: usize,
    w: &mut SimdDpWork,
) -> ([LaneAlnStats; N_LANES], [LaneAlnStats; N_LANES]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    {
        if a.len() == b0.len() && a.len() == b1.len() && !a.is_empty() {
            return unsafe { align_16_dual_avx512_inner(a, b0, b1, packed, band, w) };
        }
    }
    let r0 = align_8_packed_banded(a, b0, packed, band, w);
    let r1 = align_8_packed_banded(a, b1, packed, band, w);
    (r0, r1)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
unsafe fn align_16_dual_avx512_inner(
    a: &[u8],
    b0: &[u8],
    b1: &[u8],
    packed: &PackedTables8,
    band: usize,
    w: &mut SimdDpWork,
) -> ([LaneAlnStats; N_LANES], [LaneAlnStats; N_LANES]) {
    use std::arch::x86_64::*;
    let n = a.len();
    let width = 2 * band + 1;
    let row_len = width + 4;

    w.h_prev16.resize(row_len, [NEG_INF; 16]);
    w.h_cur16.resize(row_len, [NEG_INF; 16]);
    w.x_prev16.resize(row_len, [NEG_INF; 16]);
    w.x_cur16.resize(row_len, [NEG_INF; 16]);
    w.h_prev16[..row_len].fill([NEG_INF; 16]);
    w.x_prev16[..row_len].fill([NEG_INF; 16]);

    let need_tr = (n + 1) * width;
    if w.tr16.len() < need_tr {
        w.tr16.resize(need_tr, [0u8; 16]);
    }
    w.tr16[band] = [0u8; 16];

    w.h_prev16[band + 1] = [0; 16];
    let j0_end = band.min(n) + 1;
    for j in 1..j0_end {
        let p = band + 1 + j;
        let v = -(GAP_OPEN + (j as i32 - 1) * GAP_EXT);
        w.h_prev16[p] = [v; 16];
        let tb = 3u8 | if j > 1 { 8u8 } else { 0u8 };
        w.tr16[p - 1] = [tb; 16];
    }

    let v_neg_inf = _mm512_set1_epi32(NEG_INF);
    let v_gap_open = _mm512_set1_epi32(GAP_OPEN);
    let v_gap_ext = _mm512_set1_epi32(GAP_EXT);
    let v1 = _mm512_set1_epi32(1);
    let v2 = _mm512_set1_epi32(2);
    let v3 = _mm512_set1_epi32(3);
    let v4 = _mm512_set1_epi32(4);
    let v8 = _mm512_set1_epi32(8);
    let lut_ptr = packed.lut.as_ptr();

    // n == m => ci == i, d == 1 恒成立！
    for i in 1..(n + 1) {
        let base = i * width;
        let jlo = i.saturating_sub(band);
        let jhi_excl = n.min(i + band) + 1;
        let ai_base = (*a.get_unchecked(i - 1) as usize) * K_STATES;

        let h_prev_ptr = w.h_prev16.as_ptr();
        let x_prev_ptr = w.x_prev16.as_ptr();
        let h_cur_ptr = w.h_cur16.as_mut_ptr();
        let x_cur_ptr = w.x_cur16.as_mut_ptr();
        let tr_ptr = w.tr16.as_mut_ptr();

        let p_first = jlo + band + 1 - i;
        let p_after = jhi_excl + band + 1 - i;
        for k in 0..p_first {
            _mm512_storeu_si512(h_cur_ptr.add(k) as *mut __m512i, v_neg_inf);
            _mm512_storeu_si512(x_cur_ptr.add(k) as *mut __m512i, v_neg_inf);
        }
        for k in p_after..row_len {
            _mm512_storeu_si512(h_cur_ptr.add(k) as *mut __m512i, v_neg_inf);
            _mm512_storeu_si512(x_cur_ptr.add(k) as *mut __m512i, v_neg_inf);
        }

        let mut y_left = v_neg_inf;
        let mut h_left = v_neg_inf;
        let j_start = if jlo == 0 {
            let p0 = band + 1 - i;
            let v = -(GAP_OPEN + (i as i32 - 1) * GAP_EXT);
            let vv = _mm512_set1_epi32(v);
            _mm512_storeu_si512(h_cur_ptr.add(p0) as *mut __m512i, vv);
            _mm512_storeu_si512(x_cur_ptr.add(p0) as *mut __m512i, vv);
            let tb = 2u8 | if i > 1 { 4u8 } else { 0u8 };
            *tr_ptr.add(base + p0 - 1) = [tb; 16];
            h_left = vv;
            1
        } else {
            jlo
        };

        let mut p = j_start + band + 1 - i;
        let mut hd = _mm512_loadu_si512(h_prev_ptr.add(p) as *const __m512i);
        for j in j_start..jhi_excl {
            let hu = _mm512_loadu_si512(h_prev_ptr.add(p + 1) as *const __m512i);
            let xu = _mm512_loadu_si512(x_prev_ptr.add(p + 1) as *const __m512i);

            let b0j = *b0.get_unchecked(j - 1) as usize;
            let b1j = *b1.get_unchecked(j - 1) as usize;
            let sc0 = _mm256_loadu_si256(lut_ptr.add(ai_base + b0j) as *const __m256i);
            let sc1 = _mm256_loadu_si256(lut_ptr.add(ai_base + b1j) as *const __m256i);
            let ps = _mm512_inserti64x4(_mm512_castsi256_si512(sc0), sc1, 1);

            let x1 = _mm512_sub_epi32(hu, v_gap_open);
            let x2 = _mm512_sub_epi32(xu, v_gap_ext);
            let mx = _mm512_cmpgt_epi32_mask(x2, x1);
            let xv = _mm512_max_epi32(x1, x2);

            let y1 = _mm512_sub_epi32(h_left, v_gap_open);
            let y2 = _mm512_sub_epi32(y_left, v_gap_ext);
            let my = _mm512_cmpgt_epi32_mask(y2, y1);
            let yv = _mm512_max_epi32(y1, y2);

            let dd = _mm512_add_epi32(hd, ps);
            let max_xy = _mm512_max_epi32(xv, yv);
            let hv = _mm512_max_epi32(dd, max_xy);

            let m_ygt = _mm512_cmpgt_epi32_mask(yv, xv);
            let op_xy = _mm512_mask_mov_epi32(v2, m_ygt, v3);
            let m_xygt = _mm512_cmpgt_epi32_mask(max_xy, dd);
            let mut tb32 = _mm512_mask_mov_epi32(v1, m_xygt, op_xy);
            tb32 = _mm512_mask_or_epi32(tb32, mx, tb32, v4);
            tb32 = _mm512_mask_or_epi32(tb32, my, tb32, v8);

            _mm512_storeu_si512(h_cur_ptr.add(p) as *mut __m512i, hv);
            _mm512_storeu_si512(x_cur_ptr.add(p) as *mut __m512i, xv);
            h_left = hv;
            y_left = yv;
            hd = hu;

            let packed16 = _mm512_cvtepi32_epi8(tb32);
            _mm_storeu_si128(tr_ptr.add(base + p - 1) as *mut __m128i, packed16);
            p += 1;
        }
        std::mem::swap(&mut w.h_prev16, &mut w.h_cur16);
        std::mem::swap(&mut w.x_prev16, &mut w.x_cur16);
    }

    let mut ungapped0 = [0i32; N_LANES];
    let mut ungapped1 = [0i32; N_LANES];
    for idx in 0..n {
        let ab = (*a.get_unchecked(idx) as usize) * K_STATES;
        let sc0 = &packed.lut[ab + (*b0.get_unchecked(idx) as usize)];
        let sc1 = &packed.lut[ab + (*b1.get_unchecked(idx) as usize)];
        for lane in 0..N_LANES {
            ungapped0[lane] += sc0[lane];
            ungapped1[lane] += sc1[lane];
        }
    }

    let end_scores = w.h_prev16[band + 1];
    let denom = ((n as f64) * SCALE_INT).max(1.0);

    let mut out0 = [LaneAlnStats::default(); N_LANES];
    let mut out1 = [LaneAlnStats::default(); N_LANES];
    for lane in 0..N_LANES {
        out0[lane] = traceback_lane_from_stride(
            &w.tr16,
            lane,
            a,
            b0,
            band,
            width,
            end_scores[lane],
            ungapped0[lane],
            denom,
            &packed.flags[lane],
        );
        out1[lane] = traceback_lane_from_stride(
            &w.tr16,
            lane + 8,
            a,
            b1,
            band,
            width,
            end_scores[lane + 8],
            ungapped1[lane],
            denom,
            &packed.flags[lane],
        );
    }
    (out0, out1)
}
