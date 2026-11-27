//! 高性能仿射空位 Smith-Waterman 局部动态规划、非重叠外源岛检测、
//! 3-mer 定长数组倒排种子索引与解析零假设极值修正。
//! 严格遵守四条性能原则：内层半开区间 `0..m` 自动向量化、线程缓冲复用零分配、729 桶定长数组替代 HashMap。

use super::letters::{EncodedStream, ALPHA_CAP};

pub const OPEN_LOOSE: i16 = 5;
pub const EXT_LOOSE: i16 = 2;
pub const OPEN_TIGHT: i16 = 9;
pub const EXT_TIGHT: i16 = 4;
pub const MAX_MATCH_SCORE: f64 = 6.0;

/// 计分表（严格亚临界局部比对相区 Subcritical Karlin-Altschul Regime）：
/// 完全相同 +6，单属性相同 -1，双属性均异 -6，任意一侧静默(0) -5。
/// 配合空位罚分 (5, 2) 保证带空位随机漂移严格为负，杜绝局部比对拉长为全段，精准锚定真实局部外源基因岛。
pub const SCORE_MAT: [[i16; ALPHA_CAP]; ALPHA_CAP] = build_score_mat();

/// 每行 16 字节的 i8 分值查表，供 `pshufb` / `vpshufb` 单指令查表使用
#[allow(dead_code)]
pub const SCORE_MAT_I8: [[i8; 16]; ALPHA_CAP] = build_score_mat_i8();

const fn build_score_mat_i8() -> [[i8; 16]; ALPHA_CAP] {
    let mut m = [[0i8; 16]; ALPHA_CAP];
    let mut x = 0;
    while x < ALPHA_CAP {
        let mut y = 0;
        while y < ALPHA_CAP {
            m[x][y] = SCORE_MAT[x][y] as i8;
            y += 1;
        }
        x += 1;
    }
    m
}

/// 字母属性打包表：0 -> 0x00, x in 1..=9 -> ((ax+1)<<4) | (bx+1)
/// 用于反对角线 AVX-512 零查表纯位运算算分
#[allow(dead_code)]
const ENC_ATTR: [u8; 16] = [
    0x00, 0x11, 0x12, 0x13, 0x21, 0x22, 0x23, 0x31, 0x32, 0x33, 0, 0, 0, 0, 0, 0,
];

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Align32I16(pub [i16; 32]);

impl Default for Align32I16 {
    fn default() -> Self {
        Self([0; 32])
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Align32U8(pub [u8; 32]);

impl Default for Align32U8 {
    fn default() -> Self {
        Self([0; 32])
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Align8I16(pub [i16; 8]);

impl Default for Align8I16 {
    fn default() -> Self {
        Self([0; 8])
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Align8U8(pub [u8; 8]);

impl Default for Align8U8 {
    fn default() -> Self {
        Self([0; 8])
    }
}

const fn build_score_mat() -> [[i16; ALPHA_CAP]; ALPHA_CAP] {
    let mut m = [[-5i16; ALPHA_CAP]; ALPHA_CAP];
    let mut x = 1;
    while x < ALPHA_CAP {
        let mut y = 1;
        while y < ALPHA_CAP {
            let (ax, bx) = ((x - 1) / 3, (x - 1) % 3);
            let (ay, by) = ((y - 1) / 3, (y - 1) % 3);
            m[x][y] = if x == y {
                6
            } else if ax == ay || bx == by {
                -1
            } else {
                -6
            };
            y += 1;
        }
        x += 1;
    }
    m
}

#[derive(Clone, Copy, Default, Debug)]
pub struct LocalAln {
    pub score: i16,
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub j1: usize,
    pub matches: usize,
    pub aligned_pairs: usize,
    pub gaps: usize,
}

#[allow(dead_code)]
#[derive(Default)]
pub struct SwScratch {
    pub h_prev: Vec<i16>,
    pub h_cur: Vec<i16>,
    pub x_prev: Vec<i16>,
    pub x_cur: Vec<i16>,
    pub tr: Vec<u8>,
    pub mask_a: Vec<bool>,
    pub ops: Vec<u8>,
    // 16 车道 SIMD 批量评分缓冲
    pub b_cols16: Vec<[u8; 16]>,
    pub bh_prev16: Vec<[i16; 16]>,
    pub bh_cur16: Vec<[i16; 16]>,
    pub bx_prev16: Vec<[i16; 16]>,
    pub bx_cur16: Vec<[i16; 16]>,
    // 32 车道 AVX-512 批量评分缓冲（原地 2 数组，L1/L2 减半）
    pub b_cols32: Vec<Align32U8>,
    pub bh32: Vec<Align32I16>,
    pub bx32: Vec<Align32I16>,
    // 8 车道 SSE/AVX 批量评分缓冲（TIGHT 模式 4 条序列一次完成）
    pub b_cols8: Vec<Align8U8>,
    pub bh8: Vec<Align8I16>,
    pub bx8: Vec<Align8I16>,
    // 反对角线 AVX-512 精确回溯缓冲
    pub diag_a_enc: Vec<u8>,
    pub diag_b_rev_enc: Vec<u8>,
    pub diag_mask_u8: Vec<u8>,
    pub diag_h0: Vec<i16>,
    pub diag_h1: Vec<i16>,
    pub diag_h2: Vec<i16>,
    pub diag_x0: Vec<i16>,
    pub diag_x1: Vec<i16>,
    pub diag_y0: Vec<i16>,
    pub diag_y1: Vec<i16>,
    pub diag_tr_off: Vec<usize>,
}

/// 32 车道 AVX-512 局部 Smith-Waterman 纯分值核（`vpshufb` 查表 + 原地 2 数组，bs.len() <= 32）
#[inline]
pub fn sw_score_batch32(
    a: &[u8],
    bs: &[&[u8]],
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
) -> [i16; 32] {
    let np = bs.len();
    if np == 0 || a.is_empty() || bs[0].is_empty() {
        return [0i16; 32];
    }
    debug_assert!(np <= 32);
    let m = bs[0].len();
    sc.b_cols32.clear();
    sc.b_cols32.resize(m, Align32U8([0u8; 32]));
    let mut ptrs = [bs[0].as_ptr(); 32];
    for k in 0..np {
        debug_assert_eq!(bs[k].len(), m);
        ptrs[k] = bs[k].as_ptr();
    }
    for j in 0..m {
        let dst = &mut sc.b_cols32[j].0;
        for k in 0..32 {
            dst[k] = unsafe { *ptrs[k].add(j) };
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    unsafe {
        return sw_score_batch32_avx512(a, m, open_pen, ext_pen, sc);
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512bw")))]
    {
        let n = a.len();
        let neg = Align32I16([-16_000i16; 32]);
        let zero = Align32I16([0i16; 32]);
        sc.bh32.clear();
        sc.bh32.resize(m + 1, zero);
        sc.bx32.clear();
        sc.bx32.resize(m + 1, neg);
        let mut best = [0i16; 32];
        for i in 0..n {
            let row_scores = &SCORE_MAT[a[i] as usize];
            let mut hp_j = [0i16; 32];
            let mut h_left = [0i16; 32];
            let mut y_left = [-16_000i16; 32];
            for j in 0..m {
                let b_col = &sc.b_cols32[j].0;
                let hp_j1 = sc.bh32[j + 1].0;
                let xp_j1 = sc.bx32[j + 1].0;
                let mut h_new = [0i16; 32];
                let mut x_new = [0i16; 32];
                for k in 0..32 {
                    let s = row_scores[b_col[k] as usize];
                    let dd = hp_j[k] + s;
                    let xv = (xp_j1[k] - ext_pen).max(hp_j1[k] - open_pen);
                    let yv = (y_left[k] - ext_pen).max(h_left[k] - open_pen);
                    let h = dd.max(xv).max(yv).max(0);
                    h_new[k] = h;
                    x_new[k] = xv;
                    y_left[k] = yv;
                    if h > best[k] {
                        best[k] = h;
                    }
                }
                sc.bh32[j + 1].0 = h_new;
                sc.bx32[j + 1].0 = x_new;
                hp_j = hp_j1;
                h_left = h_new;
            }
        }
        best
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn sw_score_batch32_avx512(
    a: &[u8],
    m: usize,
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
) -> [i16; 32] {
    use std::arch::x86_64::*;
    let n = a.len();
    let v_zero = _mm512_setzero_si512();
    let v_open = _mm512_set1_epi16(open_pen);
    let v_ext = _mm512_set1_epi16(ext_pen);

    sc.bh32.clear();
    sc.bh32.resize(m + 1, Align32I16([0; 32]));
    sc.bx32.clear();
    sc.bx32.resize(m + 1, Align32I16([0; 32]));

    let bh_ptr = sc.bh32.as_mut_ptr() as *mut __m512i;
    let bx_ptr = sc.bx32.as_mut_ptr() as *mut __m512i;
    let bc_ptr = sc.b_cols32.as_ptr() as *const __m256i;

    let mut v_best0 = v_zero;
    let mut v_best1 = v_zero;

    let mut i = 0usize;
    if m >= 2 {
        // 数学等价无损化简：
        // 1. x, y 用无符号饱和减法 subs_epu16 钳位 >= 0（负空位分永不可能贡献正 H），省去 max(..., 0) 与 v_neg；
        // 2. h_mo = subs_epu16(h, v_open) 算一次同时复用于同行 yv 与下一行 xv；
        // 3. 局部最优极值必由对角匹配 dd 取得，v_best = max(v_best, dd) 脱离 h 关键路径。
        macro_rules! sw_step512_fast {
            ($lut:expr, $bidx:expr, $hp:expr, $htop_mo:expr, $xtop:expr, $hl_mo:expr, $yl:expr, $vbest:expr) => {{
                let s = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8($lut, $bidx));
                let dd = _mm512_add_epi16($hp, s);
                $vbest = _mm512_max_epi16($vbest, dd);
                let xv = _mm512_max_epu16(_mm512_subs_epu16($xtop, v_ext), $htop_mo);
                let yv = _mm512_max_epu16(_mm512_subs_epu16($yl, v_ext), $hl_mo);
                let h = _mm512_max_epi16(_mm512_max_epi16(dd, xv), yv);
                let h_mo = _mm512_subs_epu16(h, v_open);
                (h, h_mo, xv, yv)
            }};
        }

        // 2 行错位波前 (Row0@s, Row1@s-1)：仅 ~24 个活跃 zmm 寄存器零栈溢出，两条独立依赖链打满 Zen 4 向量管线
        while i + 2 <= n {
            let lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                SCORE_MAT_I8[*a.get_unchecked(i) as usize].as_ptr() as *const __m128i,
            ));
            let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                SCORE_MAT_I8[*a.get_unchecked(i + 1) as usize].as_ptr() as *const __m128i,
            ));

            // Prologue s = 0 (Row 0 @ j=0)
            let mut b1 = _mm256_load_si256(bc_ptr.add(0));
            let hp_top0 = _mm512_load_si512(bh_ptr.add(1));
            let xp_top0 = _mm512_load_si512(bx_ptr.add(1));
            let htop0_mo = _mm512_subs_epu16(hp_top0, v_open);
            let (mut hl0, mut hl0_mo, mut xv0, mut yl0) =
                sw_step512_fast!(lut0, b1, v_zero, htop0_mo, xp_top0, v_zero, v_zero, v_best0);
            let mut hp0 = hp_top0;
            let mut hp1 = v_zero;
            let mut hl1_mo = v_zero;
            let mut yl1 = v_zero;

            // Steady state: Row 0 @ s, Row 1 @ s-1（100% 无行间依赖）
            for s in 1..m {
                let b0 = _mm256_load_si256(bc_ptr.add(s));
                let hp_top = _mm512_load_si512(bh_ptr.add(s + 1));
                let xp_top = _mm512_load_si512(bx_ptr.add(s + 1));
                let htop_mo = _mm512_subs_epu16(hp_top, v_open);

                let (nh0, nh0_mo, nx0, ny0) =
                    sw_step512_fast!(lut0, b0, hp0, htop_mo, xp_top, hl0_mo, yl0, v_best0);
                let (nh1, nh1_mo, nx1, ny1) =
                    sw_step512_fast!(lut1, b1, hp1, hl0_mo, xv0, hl1_mo, yl1, v_best1);

                _mm512_store_si512(bh_ptr.add(s), nh1);
                _mm512_store_si512(bx_ptr.add(s), nx1);

                hp0 = hp_top;
                hp1 = hl0;
                hl0 = nh0;
                hl0_mo = nh0_mo;
                xv0 = nx0;
                yl0 = ny0;
                hl1_mo = nh1_mo;
                yl1 = ny1;
                b1 = b0;
            }

            // Epilogue s = m (Row 1 @ m-1)
            let (nh1, _nh1_mo, nx1, _ny1) =
                sw_step512_fast!(lut1, b1, hp1, hl0_mo, xv0, hl1_mo, yl1, v_best1);
            _mm512_store_si512(bh_ptr.add(m), nh1);
            _mm512_store_si512(bx_ptr.add(m), nx1);

            i += 2;
        }
    }

    let mut v_best = _mm512_max_epi16(v_best0, v_best1);
    while i < n {
        let row_i8 = &SCORE_MAT_I8[*a.get_unchecked(i) as usize];
        let lut128 = _mm_loadu_si128(row_i8.as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);

        let mut hp_j = v_zero;
        let mut h_left_mo = v_zero;
        let mut y_left = v_zero;

        for j in 0..m {
            let b_idx = _mm256_load_si256(bc_ptr.add(j));
            let s_vec = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(lut256, b_idx));

            let hp_j1 = _mm512_load_si512(bh_ptr.add(j + 1));
            let xp_j1 = _mm512_load_si512(bx_ptr.add(j + 1));

            let dd = _mm512_add_epi16(hp_j, s_vec);
            v_best = _mm512_max_epi16(v_best, dd);
            let xv = _mm512_max_epu16(_mm512_subs_epu16(xp_j1, v_ext), _mm512_subs_epu16(hp_j1, v_open));
            let yv = _mm512_max_epu16(_mm512_subs_epu16(y_left, v_ext), h_left_mo);
            let h = _mm512_max_epi16(_mm512_max_epi16(dd, xv), yv);

            _mm512_store_si512(bh_ptr.add(j + 1), h);
            _mm512_store_si512(bx_ptr.add(j + 1), xv);

            hp_j = hp_j1;
            h_left_mo = _mm512_subs_epu16(h, v_open);
            y_left = yv;
        }
        i += 1;
    }
    let mut out = Align32I16([0; 32]);
    _mm512_store_si512(out.0.as_mut_ptr() as *mut __m512i, v_best);
    out.0
}

/// 8 车道 128-bit SSE/AVX 局部 Smith-Waterman 纯分值核（专用于 TIGHT 模式 <=8 条序列批量评分）
#[inline]
pub fn sw_score_batch8(
    a: &[u8],
    bs: &[&[u8]],
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
) -> [i16; 8] {
    let np = bs.len();
    if np == 0 || a.is_empty() || bs[0].is_empty() {
        return [0i16; 8];
    }
    debug_assert!(np <= 8);
    let m = bs[0].len();
    sc.b_cols8.clear();
    sc.b_cols8.resize(m, Align8U8([0u8; 8]));
    for k in 0..8 {
        let b = bs[if k < np { k } else { 0 }];
        debug_assert_eq!(b.len(), m);
        for j in 0..m {
            sc.b_cols8[j].0[k] = b[j];
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    unsafe {
        return sw_score_batch8_sse(a, m, open_pen, ext_pen, sc);
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse4.1")))]
    {
        let n = a.len();
        sc.bh8.clear();
        sc.bh8.resize(m + 1, Align8I16([0; 8]));
        sc.bx8.clear();
        sc.bx8.resize(m + 1, Align8I16([-16_000; 8]));
        let mut best = [0i16; 8];
        for i in 0..n {
            let row_scores = &SCORE_MAT[a[i] as usize];
            let mut hp_j = [0i16; 8];
            let mut h_left = [0i16; 8];
            let mut y_left = [-16_000i16; 8];
            for j in 0..m {
                let b_col = &sc.b_cols8[j].0;
                let hp_j1 = sc.bh8[j + 1].0;
                let xp_j1 = sc.bx8[j + 1].0;
                let mut h_new = [0i16; 8];
                let mut x_new = [0i16; 8];
                for k in 0..8 {
                    let s = row_scores[b_col[k] as usize];
                    let dd = hp_j[k] + s;
                    let xv = (xp_j1[k] - ext_pen).max(hp_j1[k] - open_pen);
                    let yv = (y_left[k] - ext_pen).max(h_left[k] - open_pen);
                    let h = dd.max(xv).max(yv).max(0);
                    h_new[k] = h;
                    x_new[k] = xv;
                    y_left[k] = yv;
                    if h > best[k] {
                        best[k] = h;
                    }
                }
                sc.bh8[j + 1].0 = h_new;
                sc.bx8[j + 1].0 = x_new;
                hp_j = hp_j1;
                h_left = h_new;
            }
        }
        best
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sw_score_batch8_sse(
    a: &[u8],
    m: usize,
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
) -> [i16; 8] {
    use std::arch::x86_64::*;
    let n = a.len();
    let v_zero = _mm_setzero_si128();
    let v_open = _mm_set1_epi16(open_pen);
    let v_ext = _mm_set1_epi16(ext_pen);

    sc.bh8.clear();
    sc.bh8.resize(m + 1, Align8I16([0; 8]));
    sc.bx8.clear();
    sc.bx8.resize(m + 1, Align8I16([0; 8]));

    let bh_ptr = sc.bh8.as_mut_ptr() as *mut __m128i;
    let bx_ptr = sc.bx8.as_mut_ptr() as *mut __m128i;
    let bc_ptr = sc.b_cols8.as_ptr();

    let mut v_best0 = v_zero;
    let mut v_best1 = v_zero;

    let mut i = 0usize;
    if m >= 2 {
        macro_rules! sw_step128_fast {
            ($lut:expr, $bidx:expr, $hp:expr, $htop_mo:expr, $xtop:expr, $hl_mo:expr, $yl:expr, $vbest:expr) => {{
                let s = _mm_cvtepi8_epi16(_mm_shuffle_epi8($lut, $bidx));
                let dd = _mm_add_epi16($hp, s);
                $vbest = _mm_max_epi16($vbest, dd);
                let xv = _mm_max_epu16(_mm_subs_epu16($xtop, v_ext), $htop_mo);
                let yv = _mm_max_epu16(_mm_subs_epu16($yl, v_ext), $hl_mo);
                let h = _mm_max_epi16(_mm_max_epi16(dd, xv), yv);
                let h_mo = _mm_subs_epu16(h, v_open);
                (h, h_mo, xv, yv)
            }};
        }

        while i + 2 <= n {
            let lut0 = _mm_loadu_si128(SCORE_MAT_I8[*a.get_unchecked(i) as usize].as_ptr() as *const __m128i);
            let lut1 = _mm_loadu_si128(SCORE_MAT_I8[*a.get_unchecked(i + 1) as usize].as_ptr() as *const __m128i);

            let mut b1 = _mm_loadl_epi64((*bc_ptr.add(0)).0.as_ptr() as *const __m128i);
            let hp_top0 = _mm_load_si128(bh_ptr.add(1));
            let xp_top0 = _mm_load_si128(bx_ptr.add(1));
            let htop0_mo = _mm_subs_epu16(hp_top0, v_open);
            let (mut hl0, mut hl0_mo, mut xv0, mut yl0) =
                sw_step128_fast!(lut0, b1, v_zero, htop0_mo, xp_top0, v_zero, v_zero, v_best0);
            let mut hp0 = hp_top0;
            let mut hp1 = v_zero;
            let mut hl1_mo = v_zero;
            let mut yl1 = v_zero;

            for s in 1..m {
                let b0 = _mm_loadl_epi64((*bc_ptr.add(s)).0.as_ptr() as *const __m128i);
                let hp_top = _mm_load_si128(bh_ptr.add(s + 1));
                let xp_top = _mm_load_si128(bx_ptr.add(s + 1));
                let htop_mo = _mm_subs_epu16(hp_top, v_open);

                let (nh0, nh0_mo, nx0, ny0) =
                    sw_step128_fast!(lut0, b0, hp0, htop_mo, xp_top, hl0_mo, yl0, v_best0);
                let (nh1, nh1_mo, nx1, ny1) =
                    sw_step128_fast!(lut1, b1, hp1, hl0_mo, xv0, hl1_mo, yl1, v_best1);

                _mm_store_si128(bh_ptr.add(s), nh1);
                _mm_store_si128(bx_ptr.add(s), nx1);

                hp0 = hp_top;
                hp1 = hl0;
                hl0 = nh0;
                hl0_mo = nh0_mo;
                xv0 = nx0;
                yl0 = ny0;
                hl1_mo = nh1_mo;
                yl1 = ny1;
                b1 = b0;
            }

            let (nh1, _nh1_mo, nx1, _ny1) =
                sw_step128_fast!(lut1, b1, hp1, hl0_mo, xv0, hl1_mo, yl1, v_best1);
            _mm_store_si128(bh_ptr.add(m), nh1);
            _mm_store_si128(bx_ptr.add(m), nx1);

            i += 2;
        }
    }

    let mut v_best = _mm_max_epi16(v_best0, v_best1);
    while i < n {
        let row_i8 = &SCORE_MAT_I8[*a.get_unchecked(i) as usize];
        let lut128 = _mm_loadu_si128(row_i8.as_ptr() as *const __m128i);

        let mut hp_j = v_zero;
        let mut h_left_mo = v_zero;
        let mut y_left = v_zero;

        for j in 0..m {
            let b_idx = _mm_loadl_epi64((*bc_ptr.add(j)).0.as_ptr() as *const __m128i);
            let s_vec = _mm_cvtepi8_epi16(_mm_shuffle_epi8(lut128, b_idx));

            let hp_j1 = _mm_load_si128(bh_ptr.add(j + 1));
            let xp_j1 = _mm_load_si128(bx_ptr.add(j + 1));

            let dd = _mm_add_epi16(hp_j, s_vec);
            v_best = _mm_max_epi16(v_best, dd);
            let xv = _mm_max_epu16(_mm_subs_epu16(xp_j1, v_ext), _mm_subs_epu16(hp_j1, v_open));
            let yv = _mm_max_epu16(_mm_subs_epu16(y_left, v_ext), h_left_mo);
            let h = _mm_max_epi16(_mm_max_epi16(dd, xv), yv);

            _mm_store_si128(bh_ptr.add(j + 1), h);
            _mm_store_si128(bx_ptr.add(j + 1), xv);

            hp_j = hp_j1;
            h_left_mo = _mm_subs_epu16(h, v_open);
            y_left = yv;
        }
        i += 1;
    }
    let mut out = Align8I16([0; 8]);
    _mm_store_si128(out.0.as_mut_ptr() as *mut __m128i, v_best);
    out.0
}

/// 16 车道并行局部 Smith-Waterman 纯分值核（所有 bs[k] 长度均等于 m，bs.len() <= 16）。
#[allow(dead_code)]
#[inline]
pub fn sw_score_batch16(
    a: &[u8],
    bs: &[&[u8]],
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
) -> [i16; 16] {
    let np = bs.len();
    if np == 0 || a.is_empty() || bs[0].is_empty() {
        return [0i16; 16];
    }
    debug_assert!(np <= 16);
    let (n, m) = (a.len(), bs[0].len());
    sc.b_cols16.clear();
    sc.b_cols16.resize(m, [0u8; 16]);
    for k in 0..16 {
        let b = bs[if k < np { k } else { 0 }];
        debug_assert_eq!(b.len(), m);
        for j in 0..m {
            sc.b_cols16[j][k] = b[j];
        }
    }

    let neg = [-16_000i16; 16];
    let zero = [0i16; 16];
    sc.bh_prev16.clear();
    sc.bh_prev16.resize(m + 1, zero);
    sc.bh_cur16.clear();
    sc.bh_cur16.resize(m + 1, zero);
    sc.bx_prev16.clear();
    sc.bx_prev16.resize(m + 1, neg);
    sc.bx_cur16.clear();
    sc.bx_cur16.resize(m + 1, neg);

    let mut best = [0i16; 16];
    for i in 0..n {
        let row_scores = &SCORE_MAT[a[i] as usize];
        sc.bh_cur16[0] = zero;
        sc.bx_cur16[0] = neg;
        let mut y_left = neg;

        for j in 0..m {
            let b_col = &sc.b_cols16[j];
            let mut s_vec = [0i16; 16];
            for k in 0..16 {
                s_vec[k] = row_scores[b_col[k] as usize];
            }
            let hp_j = sc.bh_prev16[j];
            let hp_j1 = sc.bh_prev16[j + 1];
            let xp_j1 = sc.bx_prev16[j + 1];
            let hc_j = sc.bh_cur16[j];
            let mut hc_next = [0i16; 16];
            let mut xc_next = [0i16; 16];
            for k in 0..16 {
                let dd = hp_j[k] + s_vec[k];
                let x1 = hp_j1[k] - open_pen;
                let x2 = xp_j1[k] - ext_pen;
                let xv = x2.max(x1);
                let y1 = hc_j[k] - open_pen;
                let y2 = y_left[k] - ext_pen;
                let yv = y2.max(y1);
                let h = dd.max(xv).max(yv).max(0);
                hc_next[k] = h;
                xc_next[k] = xv;
                y_left[k] = yv;
                if h > best[k] {
                    best[k] = h;
                }
            }
            sc.bh_cur16[j + 1] = hc_next;
            sc.bx_cur16[j + 1] = xc_next;
        }
        std::mem::swap(&mut sc.bh_prev16, &mut sc.bh_cur16);
        std::mem::swap(&mut sc.bx_prev16, &mut sc.bx_cur16);
    }
    best
}

/// 极速纯分值局部 Smith-Waterman（无回溯表写入，内层半开区间 `0..m` 无分支自动 SIMD 向量化）
/// 返回 `(best_score, end_i, end_j)`
#[allow(dead_code)]
#[inline]
pub fn sw_score_only(
    a: &[u8],
    b: &[u8],
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
) -> (i16, usize, usize) {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return (0, 0, 0);
    }
    let neg: i16 = -16_000;
    sc.h_prev.clear();
    sc.h_prev.resize(m + 1, 0);
    sc.h_cur.clear();
    sc.h_cur.resize(m + 1, 0);
    sc.x_prev.clear();
    sc.x_prev.resize(m + 1, neg);
    sc.x_cur.clear();
    sc.x_cur.resize(m + 1, neg);

    let mut best: i16 = 0;
    let mut bi: usize = 0;
    let mut bj: usize = 0;

    for i in 0..n {
        let row_scores = &SCORE_MAT[a[i] as usize];
        sc.h_cur[0] = 0;
        sc.x_cur[0] = neg;
        let mut y_left: i16 = neg;
        let mut row_best: i16 = 0;
        let mut row_bj: usize = 0;

        // 半开区间 0..m，利于编译器生成 AVX2/AVX-512 向量指令
        for j in 0..m {
            let s = row_scores[b[j] as usize];
            let dd = sc.h_prev[j] + s;
            let x1 = sc.h_prev[j + 1] - open_pen;
            let x2 = sc.x_prev[j + 1] - ext_pen;
            let xv = if x2 > x1 { x2 } else { x1 };
            let y1 = sc.h_cur[j] - open_pen;
            let y2 = y_left - ext_pen;
            let yv = if y2 > y1 { y2 } else { y1 };

            let mut h = dd;
            if xv > h {
                h = xv;
            }
            if yv > h {
                h = yv;
            }
            if h < 0 {
                h = 0;
            }
            sc.h_cur[j + 1] = h;
            sc.x_cur[j + 1] = xv;
            y_left = yv;
            if h > row_best {
                row_best = h;
                row_bj = j + 1;
            }
        }
        if row_best > best {
            best = row_best;
            bi = i + 1;
            bj = row_bj;
        }
        std::mem::swap(&mut sc.h_prev, &mut sc.h_cur);
        std::mem::swap(&mut sc.x_prev, &mut sc.x_cur);
    }
    (best, bi, bj)
}

/// 带精确路径回溯的局部 Smith-Waterman（支持 mask_a 屏蔽已提取的主岛以提取次优非重叠岛，即 Waterman-Eggert 算法）
pub fn sw_local_trace(
    a: &[u8],
    b: &[u8],
    masked_a: Option<&[bool]>,
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
    keep_ops: bool,
) -> LocalAln {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw", target_feature = "avx512vl"))]
    unsafe {
        return if masked_a.is_some() {
            sw_local_trace_avx512::<true>(a, b, masked_a, open_pen, ext_pen, sc, keep_ops)
        } else {
            sw_local_trace_avx512::<false>(a, b, None, open_pen, ext_pen, sc, keep_ops)
        };
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512bw", target_feature = "avx512vl")))]
    {
        sw_local_trace_scalar(a, b, masked_a, open_pen, ext_pen, sc, keep_ops)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw", target_feature = "avx512vl"))]
#[target_feature(enable = "avx512bw,avx512vl,avx512f,avx2")]
unsafe fn sw_local_trace_avx512<const HAS_MASK: bool>(
    a: &[u8],
    b: &[u8],
    masked_a: Option<&[bool]>,
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
    keep_ops: bool,
) -> LocalAln {
    use std::arch::x86_64::*;
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        if keep_ops {
            sc.ops.clear();
        }
        return LocalAln::default();
    }

    const PAD: usize = 32;
    const NEG: i16 = -16_000;

    // 1) 预处理属性打包序列与反转序列（零查表纯位运算算分）
    sc.diag_a_enc.resize(n + 32, 0);
    for i in 0..n {
        *sc.diag_a_enc.get_unchecked_mut(i) = *ENC_ATTR.get_unchecked(*a.get_unchecked(i) as usize);
    }
    for i in n..n + 32 {
        *sc.diag_a_enc.get_unchecked_mut(i) = 0;
    }

    sc.diag_b_rev_enc.resize(m + 64, 0);
    for k in 0..PAD {
        *sc.diag_b_rev_enc.get_unchecked_mut(k) = 0;
    }
    for k in 0..m {
        *sc.diag_b_rev_enc.get_unchecked_mut(PAD + k) =
            *ENC_ATTR.get_unchecked(*b.get_unchecked(m - 1 - k) as usize);
    }
    for k in PAD + m..m + 64 {
        *sc.diag_b_rev_enc.get_unchecked_mut(k) = 0;
    }

    if HAS_MASK {
        let mk = masked_a.unwrap_unchecked();
        sc.diag_mask_u8.resize(n + 32, 0);
        for i in 0..n {
            *sc.diag_mask_u8.get_unchecked_mut(i) = if *mk.get_unchecked(i) { 1 } else { 0 };
        }
        for i in n..n + 32 {
            *sc.diag_mask_u8.get_unchecked_mut(i) = 0;
        }
    }

    let buf_len = n + 34;
    sc.diag_h0.clear();
    sc.diag_h0.resize(buf_len, 0);
    sc.diag_h1.clear();
    sc.diag_h1.resize(buf_len, 0);
    sc.diag_h2.clear();
    sc.diag_h2.resize(buf_len, 0);
    sc.diag_x0.clear();
    sc.diag_x0.resize(buf_len, NEG);
    sc.diag_x1.clear();
    sc.diag_x1.resize(buf_len, NEG);
    sc.diag_y0.clear();
    sc.diag_y0.resize(buf_len, NEG);
    sc.diag_y1.clear();
    sc.diag_y1.resize(buf_len, NEG);

    let n_diag = n + m - 1;
    sc.diag_tr_off.clear();
    sc.diag_tr_off.resize(n_diag, 0);
    if sc.tr.len() < n * m + 32 {
        sc.tr.resize(n * m + 32, 0);
    }

    let a_ptr = sc.diag_a_enc.as_ptr();
    let b_ptr = sc.diag_b_rev_enc.as_ptr();
    let mask_ptr = sc.diag_mask_u8.as_ptr();
    let tr_ptr = sc.tr.as_mut_ptr();

    let mut h_prev2_ptr = sc.diag_h0.as_mut_ptr();
    let mut h_prev1_ptr = sc.diag_h1.as_mut_ptr();
    let mut h_cur_ptr = sc.diag_h2.as_mut_ptr();
    let mut x_prev1_ptr = sc.diag_x0.as_mut_ptr();
    let mut x_cur_ptr = sc.diag_x1.as_mut_ptr();
    let mut y_prev1_ptr = sc.diag_y0.as_mut_ptr();
    let mut y_cur_ptr = sc.diag_y1.as_mut_ptr();

    let v_zero = _mm512_setzero_si512();
    let v_neg = _mm512_set1_epi16(NEG);
    let v_open = _mm512_set1_epi16(open_pen);
    let v_ext = _mm512_set1_epi16(ext_pen);
    let v_m6 = _mm512_set1_epi16(-6);
    let v_m5 = _mm512_set1_epi16(-5);
    let v_m1 = _mm512_set1_epi16(-1);
    let v_p6 = _mm512_set1_epi16(6);

    let v_zero256 = _mm256_setzero_si256();
    let v_f0 = _mm256_set1_epi8(0xF0u8 as i8);
    let v_0f = _mm256_set1_epi8(0x0Fi8);
    let v_1_u8 = _mm256_set1_epi8(1);
    let v_2_u8 = _mm256_set1_epi8(2);
    let v_3_u8 = _mm256_set1_epi8(3);
    let v_4_u8 = _mm256_set1_epi8(4);
    let v_8_u8 = _mm256_set1_epi8(8);

    let mut best: i16 = 0;
    let mut bi: usize = 0;
    let mut bj: usize = 0;
    let mut v_best_m1 = _mm512_setzero_si512(); // best==0 时只触发 h > 0

    let mut tr_cur_off = 0usize;
    let pad_m_m1 = PAD + m - 1;

    for d in 0..n_diag {
        let i_start = if d < m { 0 } else { d - m + 1 };
        let i_end = (d + 1).min(n);
        *sc.diag_tr_off.get_unchecked_mut(d) = tr_cur_off;
        let tr_base = tr_cur_off;
        tr_cur_off += i_end - i_start;

        let mut i = i_start;
        while i < i_end {
            let rem = i_end - i;
            let m_valid: u32 = if rem >= 32 { u32::MAX } else { (1u32 << rem) - 1 };

            let va = _mm256_loadu_si256(a_ptr.add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b_ptr.add((pad_m_m1 + i) - d) as *const __m256i);

            let m_zero = _mm256_cmpeq_epi8_mask(va, v_zero256) | _mm256_cmpeq_epi8_mask(vb, v_zero256);
            let xab = _mm256_xor_si256(va, vb);
            let m_hi = _mm256_cmpeq_epi8_mask(_mm256_and_si256(xab, v_f0), v_zero256);
            let m_lo = _mm256_cmpeq_epi8_mask(_mm256_and_si256(xab, v_0f), v_zero256);
            let m_both = m_hi & m_lo;
            let m_either = m_hi | m_lo;

            let mut s_vec = _mm512_mask_blend_epi16(m_either, v_m6, v_m1);
            s_vec = _mm512_mask_blend_epi16(m_both, s_vec, v_p6);
            s_vec = _mm512_mask_blend_epi16(m_zero, s_vec, v_m5);

            let h_diag = _mm512_loadu_si512(h_prev2_ptr.add(i) as *const __m512i);
            let h_up = _mm512_loadu_si512(h_prev1_ptr.add(i) as *const __m512i);
            let x_up = _mm512_loadu_si512(x_prev1_ptr.add(i) as *const __m512i);
            let h_left = _mm512_loadu_si512(h_prev1_ptr.add(i + 1) as *const __m512i);
            let y_left = _mm512_loadu_si512(y_prev1_ptr.add(i + 1) as *const __m512i);

            let dd = _mm512_add_epi16(h_diag, s_vec);
            let x1 = _mm512_sub_epi16(h_up, v_open);
            let x2 = _mm512_sub_epi16(x_up, v_ext);
            let m_xc = _mm512_cmpgt_epi16_mask(x2, x1);
            let mut xv = _mm512_mask_blend_epi16(m_xc, x1, x2);

            let y1 = _mm512_sub_epi16(h_left, v_open);
            let y2 = _mm512_sub_epi16(y_left, v_ext);
            let m_yc = _mm512_cmpgt_epi16_mask(y2, y1);
            let mut yv = _mm512_mask_blend_epi16(m_yc, y1, y2);

            let m_dd_ge_xv = _mm512_cmpge_epi16_mask(dd, xv);
            let m_dd_ge_yv = _mm512_cmpge_epi16_mask(dd, yv);
            let m_use_dd = m_dd_ge_xv & m_dd_ge_yv;
            let m_xv_ge_yv = _mm512_cmpge_epi16_mask(xv, yv);

            let h_raw = _mm512_max_epi16(_mm512_max_epi16(dd, xv), yv);
            let m_pos = _mm512_cmpgt_epi16_mask(h_raw, v_zero);
            let mut h = _mm512_maskz_mov_epi16(m_pos, h_raw);

            let mut v_tr = _mm256_mask_blend_epi8(m_xv_ge_yv, v_3_u8, v_2_u8);
            v_tr = _mm256_mask_blend_epi8(m_use_dd, v_tr, v_1_u8);
            v_tr = _mm256_maskz_mov_epi8(m_pos, v_tr);
            v_tr = _mm256_mask_add_epi8(v_tr, m_xc, v_tr, v_4_u8);
            v_tr = _mm256_mask_add_epi8(v_tr, m_yc, v_tr, v_8_u8);

            if HAS_MASK {
                let vm = _mm256_loadu_si256(mask_ptr.add(i) as *const __m256i);
                let m_mk = _mm256_test_epi8_mask(vm, v_1_u8);
                if m_mk != 0 {
                    h = _mm512_mask_mov_epi16(h, m_mk, v_zero);
                    xv = _mm512_mask_mov_epi16(xv, m_mk, v_neg);
                    yv = _mm512_mask_mov_epi16(yv, m_mk, v_neg);
                    v_tr = _mm256_mask_mov_epi8(v_tr, m_mk, v_zero256);
                }
            }

            if rem >= 32 {
                _mm512_storeu_si512(h_cur_ptr.add(i + 1) as *mut __m512i, h);
                _mm512_storeu_si512(x_cur_ptr.add(i + 1) as *mut __m512i, xv);
                _mm512_storeu_si512(y_cur_ptr.add(i + 1) as *mut __m512i, yv);
                _mm256_storeu_si256(tr_ptr.add(tr_base + (i - i_start)) as *mut __m256i, v_tr);
            } else {
                _mm512_mask_storeu_epi16(h_cur_ptr.add(i + 1) as *mut _, m_valid, h);
                _mm512_mask_storeu_epi16(x_cur_ptr.add(i + 1) as *mut _, m_valid, xv);
                _mm512_mask_storeu_epi16(y_cur_ptr.add(i + 1) as *mut _, m_valid, yv);
                _mm256_mask_storeu_epi8(tr_ptr.add(tr_base + (i - i_start)) as *mut _, m_valid, v_tr);
            }

            let mut m_cand = _mm512_mask_cmpgt_epi16_mask(m_valid, h, v_best_m1);
            if m_cand != 0 {
                let mut tmp_h = Align32I16([0; 32]);
                _mm512_store_si512(tmp_h.0.as_mut_ptr() as *mut __m512i, h);
                while m_cand != 0 {
                    let k = m_cand.trailing_zeros() as usize;
                    m_cand &= m_cand - 1;
                    let ch = tmp_h.0[k];
                    let ci1 = i + k + 1;
                    let cj1 = d - (i + k) + 1;
                    if ch > best || (ch == best && (ci1 < bi || (ci1 == bi && cj1 < bj))) {
                        best = ch;
                        bi = ci1;
                        bj = cj1;
                        v_best_m1 = _mm512_set1_epi16(best - 1);
                    }
                }
            }

            i += 32;
        }

        let old_h2 = h_prev2_ptr;
        h_prev2_ptr = h_prev1_ptr;
        h_prev1_ptr = h_cur_ptr;
        h_cur_ptr = old_h2;
        std::mem::swap(&mut x_prev1_ptr, &mut x_cur_ptr);
        std::mem::swap(&mut y_prev1_ptr, &mut y_cur_ptr);
    }

    if best <= 0 {
        if keep_ops {
            sc.ops.clear();
        }
        return LocalAln::default();
    }

    let (mut i, mut j) = (bi, bj);
    let mut state = 0u8;
    let mut matches = 0usize;
    let mut aligned_pairs = 0usize;
    let mut gaps = 0usize;
    if keep_ops {
        sc.ops.clear();
    }
    while i > 0 && j > 0 {
        let ii = i - 1;
        let jj = j - 1;
        let d = ii + jj;
        let i0_d = if d < m { 0 } else { d - m + 1 };
        let t = *sc.tr.get_unchecked(*sc.diag_tr_off.get_unchecked(d) + (ii - i0_d));
        match state {
            0 => match t & 3 {
                0 => break,
                1 => {
                    if keep_ops {
                        sc.ops.push(0);
                    }
                    let (xa, yb) = (*a.get_unchecked(ii), *b.get_unchecked(jj));
                    if xa != 0 || yb != 0 {
                        aligned_pairs += 1;
                        if xa == yb {
                            matches += 1;
                        }
                    }
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    if keep_ops {
                        sc.ops.push(1);
                    }
                    gaps += 1;
                    state = if t & 4 != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    if keep_ops {
                        sc.ops.push(2);
                    }
                    gaps += 1;
                    state = if t & 8 != 0 { 2 } else { 0 };
                    j -= 1;
                }
            },
            1 => {
                if keep_ops {
                    sc.ops.push(1);
                }
                gaps += 1;
                state = if t & 4 != 0 { 1 } else { 0 };
                i -= 1;
            }
            _ => {
                if keep_ops {
                    sc.ops.push(2);
                }
                gaps += 1;
                state = if t & 8 != 0 { 2 } else { 0 };
                j -= 1;
            }
        }
    }
    if keep_ops {
        sc.ops.reverse();
    }
    LocalAln {
        score: best,
        i0: i,
        i1: bi,
        j0: j,
        j1: bj,
        matches,
        aligned_pairs,
        gaps,
    }
}

#[allow(dead_code)]
pub fn sw_local_trace_scalar(
    a: &[u8],
    b: &[u8],
    masked_a: Option<&[bool]>,
    open_pen: i16,
    ext_pen: i16,
    sc: &mut SwScratch,
    keep_ops: bool,
) -> LocalAln {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        if keep_ops {
            sc.ops.clear();
        }
        return LocalAln::default();
    }
    let neg: i16 = -16_000;
    sc.h_prev.clear();
    sc.h_prev.resize(m + 1, 0);
    sc.h_cur.clear();
    sc.h_cur.resize(m + 1, 0);
    sc.x_prev.clear();
    sc.x_prev.resize(m + 1, neg);
    sc.x_cur.clear();
    sc.x_cur.resize(m + 1, neg);
    sc.tr.clear();
    sc.tr.resize(n * m, 0);

    let mut best: i16 = 0;
    let mut bi: usize = 0;
    let mut bj: usize = 0;

    for i in 0..n {
        let is_masked = masked_a.map(|mk| mk[i]).unwrap_or(false);
        let row_scores = &SCORE_MAT[a[i] as usize];
        sc.h_cur[0] = 0;
        sc.x_cur[0] = neg;
        let mut y_left: i16 = neg;
        let tr_row = &mut sc.tr[i * m..(i + 1) * m];

        if is_masked {
            for j in 0..m {
                sc.h_cur[j + 1] = 0;
                sc.x_cur[j + 1] = neg;
                tr_row[j] = 0;
            }
        } else {
            for j in 0..m {
                let s = row_scores[b[j] as usize];
                let dd = sc.h_prev[j] + s;
                let x1 = sc.h_prev[j + 1] - open_pen;
                let x2 = sc.x_prev[j + 1] - ext_pen;
                let (xv, xc) = if x2 > x1 { (x2, 4u8) } else { (x1, 0u8) };
                let y1 = sc.h_cur[j] - open_pen;
                let y2 = y_left - ext_pen;
                let (yv, yc) = if y2 > y1 { (y2, 8u8) } else { (y1, 0u8) };

                let (mut h, mut o) = if dd >= xv && dd >= yv {
                    (dd, 1u8)
                } else if xv >= yv {
                    (xv, 2u8)
                } else {
                    (yv, 3u8)
                };
                if h <= 0 {
                    h = 0;
                    o = 0;
                }
                sc.h_cur[j + 1] = h;
                sc.x_cur[j + 1] = xv;
                y_left = yv;
                tr_row[j] = o | xc | yc;
                if h > best {
                    best = h;
                    bi = i + 1;
                    bj = j + 1;
                }
            }
        }
        std::mem::swap(&mut sc.h_prev, &mut sc.h_cur);
        std::mem::swap(&mut sc.x_prev, &mut sc.x_cur);
    }

    if best <= 0 {
        if keep_ops {
            sc.ops.clear();
        }
        return LocalAln::default();
    }

    let (mut i, mut j) = (bi, bj);
    let mut state = 0u8;
    let mut matches = 0usize;
    let mut aligned_pairs = 0usize;
    let mut gaps = 0usize;
    if keep_ops {
        sc.ops.clear();
    }
    while i > 0 && j > 0 {
        let t = sc.tr[(i - 1) * m + (j - 1)];
        match state {
            0 => match t & 3 {
                0 => break,
                1 => {
                    if keep_ops {
                        sc.ops.push(0);
                    }
                    let (xa, yb) = (a[i - 1], b[j - 1]);
                    if xa != 0 || yb != 0 {
                        aligned_pairs += 1;
                        if xa == yb {
                            matches += 1;
                        }
                    }
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    if keep_ops {
                        sc.ops.push(1);
                    }
                    gaps += 1;
                    state = if t & 4 != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    if keep_ops {
                        sc.ops.push(2);
                    }
                    gaps += 1;
                    state = if t & 8 != 0 { 2 } else { 0 };
                    j -= 1;
                }
            },
            1 => {
                if keep_ops {
                    sc.ops.push(1);
                }
                gaps += 1;
                state = if t & 4 != 0 { 1 } else { 0 };
                i -= 1;
            }
            _ => {
                if keep_ops {
                    sc.ops.push(2);
                }
                gaps += 1;
                state = if t & 8 != 0 { 2 } else { 0 };
                j -= 1;
            }
        }
    }
    if keep_ops {
        sc.ops.reverse();
    }
    LocalAln {
        score: best,
        i0: i,
        i1: bi,
        j0: j,
        j1: bj,
        matches,
        aligned_pairs,
        gaps,
    }
}

/// 不许空位错位的最佳局部连续段得分（固定同时间位置 `i == j` 最大子段和 Kadane 算法，O(L) 解析对照）
#[inline]
pub fn ungapped_local_same_pos(a: &[u8], b: &[u8]) -> i16 {
    let l = a.len().min(b.len());
    let mut cur: i16 = 0;
    let mut best: i16 = 0;
    for k in 0..l {
        cur = (cur + SCORE_MAT[a[k] as usize][b[k] as usize]).max(0);
        if cur > best {
            best = cur;
        }
    }
    best
}

/// 解析零假设局部极值期望：基于 Karlin-Altschul Gumbel 尺度 + 双方经验字母分布偏置修正
#[inline]
pub fn analytical_null_max(ea: &EncodedStream, eb: &EncodedStream) -> f64 {
    let na = ea.active_cnt.max(1) as f64;
    let nb = eb.active_cnt.max(1) as f64;
    let mut mu = 0.0f64;
    for x in 0..9 {
        let px = ea.bg_prob[x];
        let row = &SCORE_MAT[x + 1];
        for y in 0..9 {
            mu += px * eb.bg_prob[y] * (row[y + 1] as f64);
        }
    }
    // 均匀分布下 mu = -14/9；若双方偏向同一种字母，mu 上浮，给予解析正偏惩罚
    let bias_pen = (mu - (-14.0 / 9.0)).max(0.0) * 10.0;
    2.35 * (na * nb + 1.0).ln() + bias_pen
}

/// 自身昨日组分偏离度（类似生物 GC 含量 / 密码子二联体偏好偏离度）：
/// sqrt(JSD(P_today || P_yest)) * 0.7 + 相邻属性保持率偏离 * 0.3，值域 [0, 1]
#[inline]
pub fn compositional_gc_deviation(today: &EncodedStream, yest: &EncodedStream) -> f64 {
    let mut jsd = 0.0f64;
    for k in 0..9 {
        let p = today.bg_prob[k];
        let q = yest.bg_prob[k];
        let m = 0.5 * (p + q);
        if p > 1e-12 {
            jsd += 0.5 * p * (p / m).ln();
        }
        if q > 1e-12 {
            jsd += 0.5 * q * (q / m).ln();
        }
    }
    let js_dist = (jsd / std::f64::consts::LN_2).clamp(0.0, 1.0).sqrt();
    let di_diff = 0.5 * ((today.bg_stay_a - yest.bg_stay_a).abs() + (today.bg_stay_b - yest.bg_stay_b).abs());
    (0.70 * js_dist + 0.30 * di_diff).clamp(0.0, 1.0)
}

/// 局部片段 [i0..i1] 相对于昨日背景的局部组分偏离度
#[inline]
pub fn segment_local_gc_dev(seq: &[u8], i0: usize, i1: usize, yest: &EncodedStream) -> f64 {
    if i1 <= i0 || i1 > seq.len() {
        return f64::NAN;
    }
    let mut cnt = [0.25f64; 9];
    let mut nz = 0usize;
    for &x in &seq[i0..i1] {
        if (1..=9).contains(&x) {
            cnt[(x - 1) as usize] += 1.0;
            nz += 1;
        }
    }
    if nz < 3 {
        return f64::NAN;
    }
    let tot: f64 = cnt.iter().sum();
    let mut jsd = 0.0f64;
    for k in 0..9 {
        let p = cnt[k] / tot;
        let q = yest.bg_prob[k];
        let m = 0.5 * (p + q);
        jsd += 0.5 * p * (p / m).ln() + 0.5 * q * (q / m).ln();
    }
    (jsd / std::f64::consts::LN_2).clamp(0.0, 1.0).sqrt()
}

/// 729 桶定长 CSR 扁平数组 3-mer 种子倒排索引（无 HashMap，连续内存零指针跳转，100% 确定性）
pub struct KmerDonorIndex {
    /// 供体池中每个槽位对应的全市场股票下标
    pub donor_stock_idx: Vec<usize>,
    /// CSR 偏移数组（729 桶）
    pub offsets: [u32; 730],
    /// 紧凑扁平倒排表，存供体池内部下标 (0..donor_stock_idx.len())
    pub flat_postings: Vec<u16>,
}

impl KmerDonorIndex {
    pub fn build_from_seqs<'a>(donor_indices: &[usize], seqs: &[&'a [u8]]) -> Self {
        let mut counts = [0u32; 729];
        let mut seen_in_donor = [u16::MAX; 729];
        for (slot, &s_idx) in donor_indices.iter().enumerate() {
            let seq = seqs[s_idx];
            if seq.len() < 3 {
                continue;
            }
            let tag = slot as u16;
            for w in seq.windows(3) {
                let (a, b, c) = (w[0], w[1], w[2]);
                if (1..=9).contains(&a) && (1..=9).contains(&b) && (1..=9).contains(&c) {
                    let k = ((a - 1) as usize) * 81 + ((b - 1) as usize) * 9 + ((c - 1) as usize);
                    if seen_in_donor[k] != tag {
                        seen_in_donor[k] = tag;
                        counts[k] += 1;
                    }
                }
            }
        }
        let mut offsets = [0u32; 730];
        let mut acc = 0u32;
        for k in 0..729 {
            offsets[k] = acc;
            acc += counts[k];
        }
        offsets[729] = acc;
        let mut flat_postings = vec![0u16; acc as usize];
        let mut write_pos = [0u32; 729];
        write_pos.copy_from_slice(&offsets[..729]);
        seen_in_donor.fill(u16::MAX);
        for (slot, &s_idx) in donor_indices.iter().enumerate() {
            let seq = seqs[s_idx];
            if seq.len() < 3 {
                continue;
            }
            let tag = slot as u16;
            for w in seq.windows(3) {
                let (a, b, c) = (w[0], w[1], w[2]);
                if (1..=9).contains(&a) && (1..=9).contains(&b) && (1..=9).contains(&c) {
                    let k = ((a - 1) as usize) * 81 + ((b - 1) as usize) * 9 + ((c - 1) as usize);
                    if seen_in_donor[k] != tag {
                        seen_in_donor[k] = tag;
                        let pos = write_pos[k] as usize;
                        flat_postings[pos] = tag;
                        write_pos[k] += 1;
                    }
                }
            }
        }
        Self {
            donor_stock_idx: donor_indices.to_vec(),
            offsets,
            flat_postings,
        }
    }

    /// 给定目标序列，累加所有候选供体的 3-mer 命中数（hits 长度 == donor_stock_idx.len()）
    #[inline]
    pub fn score_candidates(&self, seq: &[u8], hits: &mut [u16]) {
        hits.fill(0);
        if seq.len() < 3 {
            return;
        }
        let mut run = 0usize;
        let mut k = 0usize;
        for &c in seq {
            if (1..=9).contains(&c) {
                k = (k % 81) * 9 + (c - 1) as usize;
                run += 1;
                if run >= 3 {
                    let s = self.offsets[k] as usize;
                    let e = self.offsets[k + 1] as usize;
                    for &slot in &self.flat_postings[s..e] {
                        unsafe {
                            let h = hits.get_unchecked_mut(slot as usize);
                            *h = h.saturating_add(1);
                        }
                    }
                }
            } else {
                run = 0;
                k = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 32
    }

    #[test]
    fn test_avx512_dp_exact_match() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut sc_ref = SwScratch::default();
        let mut sc_opt = SwScratch::default();

        for &len in &[1usize, 7, 31, 32, 33, 63, 64, 65, 90, 118, 237, 474] {
            for trial in 0..8 {
                let a: Vec<u8> = (0..len).map(|_| (lcg(&mut seed) % 10) as u8).collect();
                let mut bs: Vec<Vec<u8>> = (0..32)
                    .map(|_| (0..len).map(|_| (lcg(&mut seed) % 10) as u8).collect())
                    .collect();
                if len >= 20 {
                    for k in 0..4 {
                        for p in 5..15 {
                            bs[k][p + k] = a[p];
                        }
                    }
                }
                let b_refs: Vec<&[u8]> = bs.iter().map(|v| v.as_slice()).collect();
                let (op, ex) = if trial % 2 == 0 {
                    (OPEN_LOOSE, EXT_LOOSE)
                } else {
                    (OPEN_TIGHT, EXT_TIGHT)
                };

                let b32 = sw_score_batch32(&a, &b_refs, op, ex, &mut sc_opt);
                for k in 0..32 {
                    let (ref_sc, _, _) = sw_score_only(&a, &bs[k], op, ex, &mut sc_ref);
                    assert_eq!(b32[k], ref_sc, "batch32 mismatch len={len} trial={trial} k={k}");
                }

                let np8 = (trial % 8) + 1;
                let b8 = sw_score_batch8(&a, &b_refs[..np8], op, ex, &mut sc_opt);
                for k in 0..np8 {
                    let (ref_sc, _, _) = sw_score_only(&a, &bs[k], op, ex, &mut sc_ref);
                    assert_eq!(b8[k], ref_sc, "batch8 mismatch len={len} trial={trial} k={k}");
                }

                let r1 = sw_local_trace_scalar(&a, &bs[0], None, op, ex, &mut sc_ref, false);
                let o1 = sw_local_trace(&a, &bs[0], None, op, ex, &mut sc_opt, false);
                assert_eq!(
                    (o1.score, o1.i0, o1.i1, o1.j0, o1.j1, o1.matches, o1.aligned_pairs, o1.gaps),
                    (r1.score, r1.i0, r1.i1, r1.j0, r1.j1, r1.matches, r1.aligned_pairs, r1.gaps),
                    "trace unmasked mismatch len={len} trial={trial}"
                );

                let mut mk = vec![false; len];
                for p in r1.i0..r1.i1 {
                    mk[p] = true;
                }
                let r2 = sw_local_trace_scalar(&a, &bs[0], Some(&mk), op, ex, &mut sc_ref, false);
                let o2 = sw_local_trace(&a, &bs[0], Some(&mk), op, ex, &mut sc_opt, false);
                assert_eq!(
                    (o2.score, o2.i0, o2.i1, o2.j0, o2.j1, o2.matches, o2.aligned_pairs, o2.gaps),
                    (r2.score, r2.i0, r2.i1, r2.j0, r2.j1, r2.matches, r2.aligned_pairs, r2.gaps),
                    "trace masked mismatch len={len} trial={trial}"
                );
            }
        }
    }
}
