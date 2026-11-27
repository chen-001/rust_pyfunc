//! 跨股票带状仿射空位动态规划核心（支持首尾免罚半全局 Semi 与局部 Smith-Waterman Local）。
//! 序列 A 为目标个股（行 i），序列 B 为参照锚点或配对股票（列 j）。
//! 当对齐点满足 j > i 时，A 在第 i 格的行为对应 B 在更晚第 j 格的行为，即 A 领先 B (j - i) 格。
//! 内层循环全部采用半开区间 `start..end`，避免闭区间状态位阻断向量化。
//!
//! SIMD 架构支持：
//! - AVX-512 (`x86_64` + `avx512f/bw/vl`)：同 A 序列 32 车道 `vpshufb` 计分内核、变 A 序列 32 车道内核、
//!   单趟 17 路 ZMM 刚性平移、融合整数回溯、8 行 L1 分块字节打包；
//! - 非 AVX-512 目标平台：严格安全的标量回退编译分支（与 AVX-512 逐位恒等）。

pub const SIZE: usize = 12; // 0 为静默格，1..10 为 3x3 双属性行为字母
pub const OP_D: u8 = 0; // 对角匹配/替换 (i+1, j+1)
pub const OP_X: u8 = 1; // A 走一步、B 留空 (i+1, j)
pub const OP_Y: u8 = 2; // B 走一步、A 留空 (i, j+1)
const NEG: i32 = -500_000_000;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
pub const NEG16: i16 = -16000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Semi,
    Local,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Aln {
    pub score: i32,
    pub i0: usize,
    pub j0: usize,
    pub i1: usize,
    pub j1: usize,
}

#[derive(Default)]
pub struct Work {
    h_prev: Vec<i32>,
    h_cur: Vec<i32>,
    x_prev: Vec<i32>,
    x_cur: Vec<i32>,
    tr: Vec<u8>,
}

/// 3x3 行为字母计分表：完全相同 +4；任一属性相同 +1；均不同 -2；双静默 +1；单侧静默 -2。
pub fn build_score_table_3x3() -> [i32; SIZE * SIZE] {
    let mut t = [-2i32; SIZE * SIZE];
    t[0] = 1;
    for x in 1..10usize {
        for y in 1..10usize {
            let (ax, bx) = ((x - 1) / 3, (x - 1) % 3);
            let (ay, by) = ((y - 1) / 3, (y - 1) % 3);
            t[x * SIZE + y] = if x == y {
                4
            } else if ax == ay || bx == by {
                1
            } else {
                -2
            };
        }
    }
    t
}

fn traceback(
    mut i: usize,
    mut j: usize,
    band: usize,
    trace: impl Fn(usize, usize) -> u8,
    ops: &mut Vec<u8>,
) -> (usize, usize) {
    ops.clear();
    let mut state = 0u8;
    loop {
        let p = j + band + 1 - i;
        let t = trace(i, p);
        match state {
            0 => match t & 3 {
                0 => break,
                1 => {
                    ops.push(OP_D);
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    ops.push(OP_X);
                    state = if t & 4 != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    ops.push(OP_Y);
                    state = if t & 8 != 0 { 2 } else { 0 };
                    j -= 1;
                }
            },
            1 => {
                ops.push(OP_X);
                state = if t & 4 != 0 { 1 } else { 0 };
                i -= 1;
            }
            _ => {
                ops.push(OP_Y);
                state = if t & 8 != 0 { 2 } else { 0 };
                j -= 1;
            }
        }
    }
    ops.reverse();
    (i, j)
}

/// 等长序列 (n == m) 标量基准实现（用于非 AVX-512 回退与单元测试对账）。
pub fn align_scalar(
    a: &[u8],
    b: &[u8],
    tbl: &[i32; SIZE * SIZE],
    open: i32,
    ext: i32,
    band: usize,
    mode: Mode,
    w: &mut Work,
    ops: &mut Vec<u8>,
) -> Aln {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    let width = 2 * band + 1;
    let row = width + 2;
    for v in [&mut w.h_prev, &mut w.h_cur, &mut w.x_prev, &mut w.x_cur] {
        v.clear();
        v.resize(row, NEG);
    }
    w.tr.clear();
    w.tr.resize((n + 1) * width, 0);
    // 第 0 行：Semi 与 Local 首行在带宽内均为 0（允许 B 先走若干格免罚，即 A 提前）
    let j0_end = band.min(n) + 1;
    for j in 0..j0_end {
        w.h_prev[band + 1 + j] = 0;
    }
    let (mut best, mut bi, mut bj) = (
        if mode == Mode::Semi && n > 0 { NEG } else { 0 },
        0usize,
        0usize,
    );
    for i in 1..(n + 1) {
        let base = i * width;
        let mut y_left = NEG;
        w.h_cur.fill(NEG);
        w.x_cur.fill(NEG);
        let jlo = i.saturating_sub(band);
        let jhi = n.min(i + band);
        let ai = a[i - 1] as usize * SIZE;
        let last_row = i == n;
        for j in jlo..(jhi + 1) {
            let p = j + band + 1 - i;
            if j == 0 {
                w.h_cur[p] = 0;
                if mode == Mode::Semi && (last_row || n == 0) && 0 > best {
                    best = 0;
                    bi = i;
                    bj = 0;
                }
                continue;
            }
            let pu = p + 1;
            let (hu, xu) = if pu <= width {
                (w.h_prev[pu], w.x_prev[pu])
            } else {
                (NEG, NEG)
            };
            let hd = w.h_prev[p];
            let (x1, x2) = (hu - open, xu - ext);
            let (xv, xc) = if x2 > x1 { (x2, 4u8) } else { (x1, 0u8) };
            let (y1, y2) = (w.h_cur[p - 1] - open, y_left - ext);
            let (yv, yc) = if y2 > y1 { (y2, 8u8) } else { (y1, 0u8) };
            let dd = hd + tbl[ai + b[j - 1] as usize];
            let (mut h, mut o) = if dd >= xv && dd >= yv {
                (dd, 1u8)
            } else if xv >= yv {
                (xv, 2u8)
            } else {
                (yv, 3u8)
            };
            if mode == Mode::Local && h <= 0 {
                h = 0;
                o = 0;
            }
            w.h_cur[p] = h;
            w.x_cur[p] = xv;
            y_left = yv;
            w.tr[base + p - 1] = o | xc | yc;
            match mode {
                Mode::Local => {
                    if h > best {
                        best = h;
                        bi = i;
                        bj = j;
                    }
                }
                Mode::Semi => {
                    if (last_row || j == n) && h > best {
                        best = h;
                        bi = i;
                        bj = j;
                    }
                }
            }
        }
        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }
    let tr = &w.tr;
    let (i0, j0) = traceback(bi, bj, band, |i, p| tr[i * width + p - 1], ops);
    Aln {
        score: best,
        i0,
        j0,
        i1: bi,
        j1: bj,
    }
}

/// 3x3 计分表下两个等长切片重叠段的精确得分和（AVX2 32 字节向量化无分支计数，与标量查表逐位恒等）
pub fn score_overlap_fast(a: &[u8], b: &[u8], tbl: &[i32; SIZE * SIZE]) -> i32 {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if n >= 32 && is_x86_feature_detected!("avx2") {
            return unsafe { score_overlap_avx2(a, b, tbl) };
        }
    }
    let mut s = 0i32;
    for i in 0..n {
        s += tbl[(a[i] as usize) * SIZE + (b[i] as usize)];
    }
    s
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn score_overlap_avx2(a: &[u8], b: &[u8], tbl: &[i32; SIZE * SIZE]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let zero = _mm256_setzero_si256();
    // 0 -> 不同哑元 (0x40 vs 0x20)，1..=9 -> (x-1)/3 与 (x-1)%3
    let ax_lut_a = _mm256_setr_epi8(
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let ax_lut_b = _mm256_setr_epi8(
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let bx_lut_a = _mm256_setr_epi8(
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let bx_lut_b = _mm256_setr_epi8(
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );

    let mut acc_sad = _mm256_setzero_si256();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 32 <= n {
        let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
        let sa = _mm256_cmpeq_epi8(va, zero);
        let sb = _mm256_cmpeq_epi8(vb, zero);
        let both_sil = _mm256_and_si256(sa, sb);
        let axa = _mm256_shuffle_epi8(ax_lut_a, va);
        let axb = _mm256_shuffle_epi8(ax_lut_b, vb);
        let bxa = _mm256_shuffle_epi8(bx_lut_a, va);
        let bxb = _mm256_shuffle_epi8(bx_lut_b, vb);
        let eq_part = _mm256_or_si256(_mm256_cmpeq_epi8(axa, axb), _mm256_cmpeq_epi8(bxa, bxb));
        let eq_xy = _mm256_andnot_si256(_mm256_or_si256(sa, sb), _mm256_cmpeq_epi8(va, vb));
        // 掩码为真时值为 -1 (0xFF)，用 zero - mask 转为 +1 (0x01)
        let hit1 = _mm256_sub_epi8(zero, _mm256_or_si256(both_sil, eq_part));
        let hit2 = _mm256_sub_epi8(zero, eq_xy);
        let hits = _mm256_add_epi8(hit1, hit2); // 每字节 0, 1 或 2
        acc_sad = _mm256_add_epi64(acc_sad, _mm256_sad_epu8(hits, zero));
        i += 32;
    }
    let mut lanes = [0i64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc_sad);
    let total_hits = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) as i32;
    let mut score = -2 * (i as i32) + 3 * total_hits;
    while i < n {
        score += tbl[(a[i] as usize) * SIZE + (b[i] as usize)];
        i += 1;
    }
    score
}

#[inline]
pub fn has_avx512() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    )))]
    {
        false
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SemiStats {
    pub score: i32,
    pub i0: usize,
    pub j0: usize,
    pub pn: u32,
    pub ls: i64,
    pub nx: u32,
    pub ny: u32,
    pub si: i64,
    pub sii: i64,
    pub sidl: i64,
    pub sdldl: i64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct LocalOrigin {
    pub score: i32,
    pub i0: usize,
    pub j0: usize,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RigidRes {
    pub ug: i32,
    pub best_sc: i32,
    pub best_k: i32,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[derive(Clone, Copy, Default)]
struct MaskCell32 {
    z: u32,
    dge: u32,
    xge: u32,
    xc: u32,
    yc: u32,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct MaskSemi32 {
    dge: u32,
    xge: u32,
    xc: u32,
    yc: u32,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[derive(Default)]
pub struct FastWork32 {
    h_prev: Vec<[i16; 32]>,
    h_cur: Vec<[i16; 32]>,
    x_prev: Vec<[i16; 32]>,
    x_cur: Vec<[i16; 32]>,
    pub a_packed: Vec<[u8; 32]>,
    pub b_packed: Vec<[u8; 32]>,
    tr_semi: Vec<MaskSemi32>,
    tr_local: Vec<MaskCell32>,
}

/// 3x3 计分表 i8 查表（前后 16 字节相同，供 256-bit vpshufb 一次查 32 车道）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
pub const SCORE_LUT32: [[i8; 32]; SIZE] = build_score_lut32();

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
const fn build_score_lut32() -> [[i8; 32]; SIZE] {
    let mut lut = [[-2i8; 32]; SIZE];
    let mut x = 0usize;
    while x < SIZE {
        let mut y = 0usize;
        while y < SIZE {
            let v: i8 = if x == 0 && y == 0 {
                1
            } else if x >= 1 && x <= 9 && y >= 1 && y <= 9 {
                let ax = (x - 1) / 3;
                let bx = (x - 1) % 3;
                let ay = (y - 1) / 3;
                let by = (y - 1) % 3;
                if x == y {
                    4
                } else if ax == ay || bx == by {
                    1
                } else {
                    -2
                }
            } else {
                -2
            };
            lut[x][y] = v;
            lut[x][16 + y] = v;
            y += 1;
        }
        x += 1;
    }
    lut
}

/// 将 1..=32 条等长字节序列转置打包为连续 [u8; 32] 切片（8 行分块提升 L1 局部性）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
pub fn pack_seqs32(seqs: &[&[u8]], n: usize, dst: &mut Vec<[u8; 32]>) {
    let np = seqs.len();
    debug_assert!(np >= 1 && np <= 32);
    if dst.len() < n {
        dst.resize(n, [0u8; 32]);
    }
    let mut ptrs = [seqs[0].as_ptr(); 32];
    for k in 0..np {
        debug_assert_eq!(seqs[k].len(), n);
        ptrs[k] = seqs[k].as_ptr();
    }
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let mut blk = [[0u8; 32]; 8];
            for k in 0..32usize {
                let p = ptrs[k].add(i);
                blk[0][k] = *p;
                blk[1][k] = *p.add(1);
                blk[2][k] = *p.add(2);
                blk[3][k] = *p.add(3);
                blk[4][k] = *p.add(4);
                blk[5][k] = *p.add(5);
                blk[6][k] = *p.add(6);
                blk[7][k] = *p.add(7);
            }
            dst[i..(i + 8)].copy_from_slice(&blk);
            i += 8;
        }
        while i < n {
            let row = dst.get_unchecked_mut(i);
            for k in 0..32usize {
                row[k] = *ptrs[k].add(i);
            }
            i += 1;
        }
    }
}

/// 纯 Semi 融合回溯（从 (i1, j1) 逆向回溯到 i==0 || j==0，直接累计整数统计量，零 ops 分配与反转）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
fn traceback_semi_stats<const NEED_SLOPE: bool, const NEED_GAP: bool>(
    mut i: usize,
    mut j: usize,
    score: i32,
    band: usize,
    width: usize,
    k: usize,
    a: &[u8],
    b: &[u8],
    tr: &[MaskSemi32],
) -> SemiStats {
    let mut state = 0u8;
    let mut pn = 0u32;
    let mut ls = 0i64;
    let mut nx = 0u32;
    let mut ny = 0u32;
    let mut si = 0i64;
    let mut sii = 0i64;
    let mut sidl = 0i64;
    let mut sdldl = 0i64;
    let bit = 1u32 << k;

    if i > 0 && j > 0 {
        let mut idx = i * width + j + band - i;
        let step_x = width - 1;
        unsafe {
            while i > 0 && j > 0 {
                let c = *tr.get_unchecked(idx);
                match state {
                    0 => {
                        if (c.dge & bit) != 0 {
                            i -= 1;
                            j -= 1;
                            idx = idx.wrapping_sub(width);
                            if *a.get_unchecked(i) != 0 && *b.get_unchecked(j) != 0 {
                                let dl = (j as i64) - (i as i64);
                                ls += dl;
                                pn += 1;
                                if NEED_SLOPE {
                                    let ii = i as i64;
                                    si += ii;
                                    sii += ii * ii;
                                    sidl += ii * dl;
                                    sdldl += dl * dl;
                                }
                            }
                        } else if (c.xge & bit) != 0 {
                            i -= 1;
                            idx = idx.wrapping_sub(step_x);
                            if NEED_GAP && *a.get_unchecked(i) != 0 {
                                nx += 1;
                            }
                            state = if (c.xc & bit) != 0 { 1 } else { 0 };
                        } else {
                            j -= 1;
                            idx = idx.wrapping_sub(1);
                            if NEED_GAP && *b.get_unchecked(j) != 0 {
                                ny += 1;
                            }
                            state = if (c.yc & bit) != 0 { 2 } else { 0 };
                        }
                    }
                    1 => {
                        i -= 1;
                        idx = idx.wrapping_sub(step_x);
                        if NEED_GAP && *a.get_unchecked(i) != 0 {
                            nx += 1;
                        }
                        state = if (c.xc & bit) != 0 { 1 } else { 0 };
                    }
                    _ => {
                        j -= 1;
                        idx = idx.wrapping_sub(1);
                        if NEED_GAP && *b.get_unchecked(j) != 0 {
                            ny += 1;
                        }
                        state = if (c.yc & bit) != 0 { 2 } else { 0 };
                    }
                }
            }
        }
    }
    SemiStats {
        score,
        i0: i,
        j0: j,
        pn,
        ls,
        nx,
        ny,
        si,
        sii,
        sidl,
        sdldl,
    }
}

/// 纯 Local 轻量回溯（只求起点 (i0, j0)，零 ops 写入、零序列内存读取）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline(always)]
fn traceback_local_origin(
    mut i: usize,
    mut j: usize,
    band: usize,
    width: usize,
    k: usize,
    tr: &[MaskCell32],
) -> (usize, usize) {
    let mut state = 0u8;
    let bit = 1u32 << k;
    if i > 0 && j > 0 {
        let mut idx = i * width + j + band - i;
        let step_x = width - 1;
        unsafe {
            while i > 0 && j > 0 {
                let c = *tr.get_unchecked(idx);
                match state {
                    0 => {
                        if (c.z & bit) != 0 {
                            break;
                        } else if (c.dge & bit) != 0 {
                            i -= 1;
                            j -= 1;
                            idx = idx.wrapping_sub(width);
                        } else if (c.xge & bit) != 0 {
                            state = if (c.xc & bit) != 0 { 1 } else { 0 };
                            i -= 1;
                            idx = idx.wrapping_sub(step_x);
                        } else {
                            state = if (c.yc & bit) != 0 { 2 } else { 0 };
                            j -= 1;
                            idx = idx.wrapping_sub(1);
                        }
                    }
                    1 => {
                        state = if (c.xc & bit) != 0 { 1 } else { 0 };
                        i -= 1;
                        idx = idx.wrapping_sub(step_x);
                    }
                    _ => {
                        state = if (c.yc & bit) != 0 { 2 } else { 0 };
                        j -= 1;
                        idx = idx.wrapping_sub(1);
                    }
                }
            }
        }
    }
    (i, j)
}

/// 32 车道共享同一条序列 A 的纯 Semi AVX-512 内核（要求 w.b_packed 已打包 b_seqs）。
/// 关键优化：2 指令 vpshufb 计分 + 3 周期 ZMM 关键路径（无 k-mask 依赖/无 store-forwarding）+ 零内层 bestv + 16B tr + 融合整数回溯。
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn align_batch32_same_a_semi_packed<const NEED_SLOPE: bool, const NEED_GAP: bool>(
    a: &[u8],
    b_seqs: &[&[u8]],
    open: i32,
    ext: i32,
    band: usize,
    w: &mut FastWork32,
) -> [SemiStats; 32] {
    use std::arch::x86_64::*;
    let np = b_seqs.len();
    debug_assert!(np >= 1 && np <= 32);
    let n = a.len();
    if n == 0 {
        return [SemiStats::default(); 32];
    }
    let width = 2 * band + 1;
    let row = width + 2;

    for v in [&mut w.h_prev, &mut w.h_cur, &mut w.x_prev, &mut w.x_cur] {
        if v.len() < row {
            v.resize(row, [NEG16; 32]);
        }
    }
    // 初始化哨兵与第 0 行
    for p in 0..row {
        w.h_prev[p] = [NEG16; 32];
        w.x_prev[p] = [NEG16; 32];
    }
    w.h_cur[0] = [NEG16; 32];
    w.h_cur[width + 1] = [NEG16; 32];
    w.x_cur[0] = [NEG16; 32];
    w.x_cur[width + 1] = [NEG16; 32];

    let j0_end = band.min(n) + 1;
    for j in 0..j0_end {
        w.h_prev[band + 1 + j] = [0i16; 32];
    }
    let need_tr = (n + 1) * width;
    if w.tr_semi.len() < need_tr {
        w.tr_semi.resize(need_tr, MaskSemi32::default());
    }

    let openv = _mm512_set1_epi16(open as i16);
    let extv = _mm512_set1_epi16(ext as i16);
    let negv = _mm512_set1_epi16(NEG16);
    let zero = _mm512_setzero_si512();

    let mut bestv = negv;
    let mut biv = zero;
    let mut bjv = zero;

    let bp = w.b_packed.as_ptr();
    let trp = w.tr_semi.as_mut_ptr();

    for i in 1..(n + 1) {
        let base = i * width;
        let lut = _mm256_loadu_si256(
            SCORE_LUT32
                .get_unchecked(*a.get_unchecked(i - 1) as usize)
                .as_ptr() as *const _,
        );
        let hp = w.h_prev.as_ptr();
        let xp = w.x_prev.as_ptr();
        let hc = w.h_cur.as_mut_ptr();
        let xcp = w.x_cur.as_mut_ptr();

        if band == 8 && i > 8 && i + 8 < n {
            // 主体行定长 17 格快路径（覆盖 >95% 行，零分支、零边界计算、零 bestv 检查）
            let bp_row = bp.add(i - 9);
            let tr_row = trp.add(base);
            let mut hl = negv;
            let mut yl = negv;
            let mut hd = _mm512_loadu_si512((*hp.add(1)).as_ptr() as *const _);
            for off in 0..17usize {
                let p = off + 1;
                let hu = _mm512_loadu_si512((*hp.add(p + 1)).as_ptr() as *const _);
                let xu = _mm512_loadu_si512((*xp.add(p + 1)).as_ptr() as *const _);

                let vb = _mm256_loadu_si256((*bp_row.add(off)).as_ptr() as *const _);
                let s = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(lut, vb));

                let x1 = _mm512_subs_epi16(hu, openv);
                let x2 = _mm512_subs_epi16(xu, extv);
                let xv = _mm512_max_epi16(x1, x2);
                let dd = _mm512_adds_epi16(hd, s);
                let dx = _mm512_max_epi16(dd, xv);

                let y1 = _mm512_subs_epi16(hl, openv);
                let y2 = _mm512_subs_epi16(yl, extv);
                let yv = _mm512_max_epi16(y1, y2);
                let h = _mm512_max_epi16(dx, yv);

                let xc = _mm512_cmpgt_epi16_mask(x2, x1);
                let yc = _mm512_cmpgt_epi16_mask(y2, y1);
                let dge = _mm512_cmpeq_epi16_mask(dd, h);
                let xge = _mm512_cmpge_epi16_mask(xv, yv);

                _mm512_storeu_si512((*hc.add(p)).as_mut_ptr() as *mut _, h);
                _mm512_storeu_si512((*xcp.add(p)).as_mut_ptr() as *mut _, xv);
                *tr_row.add(off) = MaskSemi32 { dge, xge, xc, yc };

                hd = hu;
                hl = h;
                yl = yv;
            }
            std::mem::swap(&mut w.h_prev, &mut w.h_cur);
            std::mem::swap(&mut w.x_prev, &mut w.x_cur);
            continue;
        }

        let jlo = i.saturating_sub(band);
        let jhi = n.min(i + band);
        let last_row = i == n;

        let (mut hl, mut yl, jstart) = if jlo == 0 {
            let p0 = band + 1 - i;
            _mm512_storeu_si512((*hc.add(p0)).as_mut_ptr() as *mut _, zero);
            _mm512_storeu_si512((*xcp.add(p0)).as_mut_ptr() as *mut _, negv);
            if last_row {
                let upd = _mm512_cmpgt_epi16_mask(zero, bestv);
                if upd != 0 {
                    bestv = _mm512_mask_blend_epi16(upd, bestv, zero);
                    biv = _mm512_mask_blend_epi16(upd, biv, _mm512_set1_epi16(i as i16));
                    bjv = _mm512_mask_blend_epi16(upd, bjv, zero);
                }
            }
            (zero, negv, 1usize)
        } else {
            (negv, negv, jlo)
        };

        let mut p = jstart + band + 1 - i;
        let mut hd = _mm512_loadu_si512((*hp.add(p)).as_ptr() as *const _);
        for j in jstart..(jhi + 1) {
            let hu = _mm512_loadu_si512((*hp.add(p + 1)).as_ptr() as *const _);
            let xu = _mm512_loadu_si512((*xp.add(p + 1)).as_ptr() as *const _);

            let vb = _mm256_loadu_si256((*bp.add(j - 1)).as_ptr() as *const _);
            let s = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(lut, vb));

            let x1 = _mm512_subs_epi16(hu, openv);
            let x2 = _mm512_subs_epi16(xu, extv);
            let xv = _mm512_max_epi16(x1, x2);
            let dd = _mm512_adds_epi16(hd, s);
            let dx = _mm512_max_epi16(dd, xv);

            let y1 = _mm512_subs_epi16(hl, openv);
            let y2 = _mm512_subs_epi16(yl, extv);
            let yv = _mm512_max_epi16(y1, y2);
            let h = _mm512_max_epi16(dx, yv);

            // 以下回溯掩码计算全部脱离 hl/yl 关键路径（dd == h 恒等价于 dd >= max(xv, yv)）
            let xc = _mm512_cmpgt_epi16_mask(x2, x1);
            let yc = _mm512_cmpgt_epi16_mask(y2, y1);
            let dge = _mm512_cmpeq_epi16_mask(dd, h);
            let xge = _mm512_cmpge_epi16_mask(xv, yv);

            _mm512_storeu_si512((*hc.add(p)).as_mut_ptr() as *mut _, h);
            _mm512_storeu_si512((*xcp.add(p)).as_mut_ptr() as *mut _, xv);
            *trp.add(base + p - 1) = MaskSemi32 { dge, xge, xc, yc };

            hd = hu;
            hl = h;
            yl = yv;
            p += 1;
        }

        if last_row {
            let iv = _mm512_set1_epi16(i as i16);
            let mut ps = jstart + band + 1 - i;
            for j in jstart..(jhi + 1) {
                let h = _mm512_loadu_si512((*hc.add(ps)).as_ptr() as *const _);
                let upd = _mm512_cmpgt_epi16_mask(h, bestv);
                if upd != 0 {
                    bestv = _mm512_mask_blend_epi16(upd, bestv, h);
                    biv = _mm512_mask_blend_epi16(upd, biv, iv);
                    bjv = _mm512_mask_blend_epi16(upd, bjv, _mm512_set1_epi16(j as i16));
                }
                ps += 1;
            }
        } else if jhi == n {
            let upd = _mm512_cmpgt_epi16_mask(hl, bestv);
            if upd != 0 {
                bestv = _mm512_mask_blend_epi16(upd, bestv, hl);
                biv = _mm512_mask_blend_epi16(upd, biv, _mm512_set1_epi16(i as i16));
                bjv = _mm512_mask_blend_epi16(upd, bjv, _mm512_set1_epi16(n as i16));
            }
        }

        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }

    let mut best = [0i16; 32];
    let mut bi = [0i16; 32];
    let mut bj = [0i16; 32];
    _mm512_storeu_si512(best.as_mut_ptr() as *mut _, bestv);
    _mm512_storeu_si512(bi.as_mut_ptr() as *mut _, biv);
    _mm512_storeu_si512(bj.as_mut_ptr() as *mut _, bjv);

    let mut out = [SemiStats::default(); 32];
    let tr = &w.tr_semi;
    for k in 0..np {
        out[k] = traceback_semi_stats::<NEED_SLOPE, NEED_GAP>(
            bi[k] as usize,
            bj[k] as usize,
            best[k] as i32,
            band,
            width,
            k,
            a,
            b_seqs[k],
            tr,
        );
    }
    out
}

/// 32 车道共享同一条序列 A 的纯 Local AVX-512 内核（直接复用 w.b_packed，零 ops，只返回 score 与起点 (i0, j0)）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn align_batch32_same_a_local_packed(
    a: &[u8],
    np: usize,
    open: i32,
    ext: i32,
    band: usize,
    w: &mut FastWork32,
) -> [LocalOrigin; 32] {
    use std::arch::x86_64::*;
    debug_assert!(np >= 1 && np <= 32);
    let n = a.len();
    if n == 0 {
        return [LocalOrigin::default(); 32];
    }
    let width = 2 * band + 1;
    let row = width + 2;

    for v in [&mut w.h_prev, &mut w.h_cur, &mut w.x_prev, &mut w.x_cur] {
        if v.len() < row {
            v.resize(row, [NEG16; 32]);
        }
    }
    for p in 0..row {
        w.h_prev[p] = [NEG16; 32];
        w.x_prev[p] = [NEG16; 32];
    }
    w.h_cur[0] = [NEG16; 32];
    w.h_cur[width + 1] = [NEG16; 32];
    w.x_cur[0] = [NEG16; 32];
    w.x_cur[width + 1] = [NEG16; 32];

    let j0_end = band.min(n) + 1;
    for j in 0..j0_end {
        w.h_prev[band + 1 + j] = [0i16; 32];
    }
    let need_tr = (n + 1) * width;
    if w.tr_local.len() < need_tr {
        w.tr_local.resize(need_tr, MaskCell32::default());
    }

    let openv = _mm512_set1_epi16(open as i16);
    let extv = _mm512_set1_epi16(ext as i16);
    let negv = _mm512_set1_epi16(NEG16);
    let zero = _mm512_setzero_si512();

    let mut bestv = zero;
    let mut biv = zero;
    let mut bjv = zero;

    let bp = w.b_packed.as_ptr();
    let trp = w.tr_local.as_mut_ptr();

    for i in 1..(n + 1) {
        let base = i * width;
        let jlo = i.saturating_sub(band);
        let jhi = n.min(i + band);
        let lut = _mm256_loadu_si256(
            SCORE_LUT32
                .get_unchecked(*a.get_unchecked(i - 1) as usize)
                .as_ptr() as *const _,
        );
        let iv = _mm512_set1_epi16(i as i16);
        let hp = w.h_prev.as_ptr();
        let xp = w.x_prev.as_ptr();
        let hc = w.h_cur.as_mut_ptr();
        let xcp = w.x_cur.as_mut_ptr();

        let (mut hl, mut yl, jstart) = if jlo == 0 {
            let p0 = band + 1 - i;
            _mm512_storeu_si512((*hc.add(p0)).as_mut_ptr() as *mut _, zero);
            _mm512_storeu_si512((*xcp.add(p0)).as_mut_ptr() as *mut _, negv);
            (zero, negv, 1usize)
        } else {
            (negv, negv, jlo)
        };

        let mut p = jstart + band + 1 - i;
        let mut hd = _mm512_loadu_si512((*hp.add(p)).as_ptr() as *const _);
        let onev = _mm512_set1_epi16(1);
        let mut jv = _mm512_set1_epi16(jstart as i16);
        for j in jstart..(jhi + 1) {
            let hu = _mm512_loadu_si512((*hp.add(p + 1)).as_ptr() as *const _);
            let xu = _mm512_loadu_si512((*xp.add(p + 1)).as_ptr() as *const _);

            let vb = _mm256_loadu_si256((*bp.add(j - 1)).as_ptr() as *const _);
            let s = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(lut, vb));

            let x1 = _mm512_subs_epi16(hu, openv);
            let x2 = _mm512_subs_epi16(xu, extv);
            let xv = _mm512_max_epi16(x1, x2);
            let dd = _mm512_adds_epi16(hd, s);
            let dx = _mm512_max_epi16(dd, xv);

            let y1 = _mm512_subs_epi16(hl, openv);
            let y2 = _mm512_subs_epi16(yl, extv);
            let yv = _mm512_max_epi16(y1, y2);
            let h_raw = _mm512_max_epi16(dx, yv);
            let h = _mm512_max_epi16(h_raw, zero);

            let xc = _mm512_cmpgt_epi16_mask(x2, x1);
            let yc = _mm512_cmpgt_epi16_mask(y2, y1);
            let dge = _mm512_cmpeq_epi16_mask(dd, h_raw);
            let xge = _mm512_cmpge_epi16_mask(xv, yv);
            let z = _mm512_cmple_epi16_mask(h_raw, zero);

            _mm512_storeu_si512((*hc.add(p)).as_mut_ptr() as *mut _, h);
            _mm512_storeu_si512((*xcp.add(p)).as_mut_ptr() as *mut _, xv);
            *trp.add(base + p - 1) = MaskCell32 {
                z,
                dge,
                xge,
                xc,
                yc,
            };

            let upd = _mm512_cmpgt_epi16_mask(h_raw, bestv);
            bestv = _mm512_max_epi16(bestv, h_raw);
            biv = _mm512_mask_blend_epi16(upd, biv, iv);
            bjv = _mm512_mask_blend_epi16(upd, bjv, jv);

            jv = _mm512_add_epi16(jv, onev);
            hd = hu;
            hl = h;
            yl = yv;
            p += 1;
        }

        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }

    let mut best = [0i16; 32];
    let mut bi = [0i16; 32];
    let mut bj = [0i16; 32];
    _mm512_storeu_si512(best.as_mut_ptr() as *mut _, bestv);
    _mm512_storeu_si512(bi.as_mut_ptr() as *mut _, biv);
    _mm512_storeu_si512(bj.as_mut_ptr() as *mut _, bjv);

    let mut out = [LocalOrigin::default(); 32];
    let tr = &w.tr_local;
    for k in 0..np {
        let (i0, j0) = traceback_local_origin(bi[k] as usize, bj[k] as usize, band, width, k, tr);
        out[k] = LocalOrigin {
            score: best[k] as i32,
            i0,
            j0,
        };
    }
    out
}

/// 32 车道单趟 AVX-512 刚性平移统计（band=8，直接复用热在 L1 缓存中的 w.b_packed，17 个 ZMM 累加器一次扫描完成）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn rigid_shift_batch32_same_a_packed_b8(
    a: &[u8],
    np: usize,
    w: &FastWork32,
) -> [RigidRes; 32] {
    use std::arch::x86_64::*;
    debug_assert!(np >= 1 && np <= 32);
    let n = a.len();
    if n == 0 {
        return [RigidRes::default(); 32];
    }
    let zero = _mm512_setzero_si512();
    let mut acc0 = zero;
    let mut acc_pos = [zero; 8];
    let mut acc_neg = [zero; 8];
    let bmax = 8usize.min(n.saturating_sub(1));
    let bp = w.b_packed.as_ptr();

    #[inline(always)]
    unsafe fn step_add(acc: __m512i, a_val: u8, vb: __m256i) -> __m512i {
        let lut = _mm256_loadu_si256(SCORE_LUT32.get_unchecked(a_val as usize).as_ptr() as *const _);
        let s = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(lut, vb));
        _mm512_add_epi16(acc, s)
    }

    if n > 16 {
        // 前缀 0..8
        for j in 0..8usize {
            let vb = _mm256_loadu_si256((*bp.add(j)).as_ptr() as *const _);
            acc0 = step_add(acc0, *a.get_unchecked(j), vb);
            for d in 1..(j + 1) {
                acc_pos[d - 1] = step_add(acc_pos[d - 1], *a.get_unchecked(j - d), vb);
            }
            for d in 1..9usize {
                acc_neg[d - 1] = step_add(acc_neg[d - 1], *a.get_unchecked(j + d), vb);
            }
        }
        // 主体 8..(n - 8)：完全无分支，17 路展开
        for j in 8..(n - 8) {
            let vb = _mm256_loadu_si256((*bp.add(j)).as_ptr() as *const _);
            acc0 = step_add(acc0, *a.get_unchecked(j), vb);
            acc_pos[0] = step_add(acc_pos[0], *a.get_unchecked(j - 1), vb);
            acc_pos[1] = step_add(acc_pos[1], *a.get_unchecked(j - 2), vb);
            acc_pos[2] = step_add(acc_pos[2], *a.get_unchecked(j - 3), vb);
            acc_pos[3] = step_add(acc_pos[3], *a.get_unchecked(j - 4), vb);
            acc_pos[4] = step_add(acc_pos[4], *a.get_unchecked(j - 5), vb);
            acc_pos[5] = step_add(acc_pos[5], *a.get_unchecked(j - 6), vb);
            acc_pos[6] = step_add(acc_pos[6], *a.get_unchecked(j - 7), vb);
            acc_pos[7] = step_add(acc_pos[7], *a.get_unchecked(j - 8), vb);
            acc_neg[0] = step_add(acc_neg[0], *a.get_unchecked(j + 1), vb);
            acc_neg[1] = step_add(acc_neg[1], *a.get_unchecked(j + 2), vb);
            acc_neg[2] = step_add(acc_neg[2], *a.get_unchecked(j + 3), vb);
            acc_neg[3] = step_add(acc_neg[3], *a.get_unchecked(j + 4), vb);
            acc_neg[4] = step_add(acc_neg[4], *a.get_unchecked(j + 5), vb);
            acc_neg[5] = step_add(acc_neg[5], *a.get_unchecked(j + 6), vb);
            acc_neg[6] = step_add(acc_neg[6], *a.get_unchecked(j + 7), vb);
            acc_neg[7] = step_add(acc_neg[7], *a.get_unchecked(j + 8), vb);
        }
        // 后缀 (n - 8)..n
        for j in (n - 8)..n {
            let vb = _mm256_loadu_si256((*bp.add(j)).as_ptr() as *const _);
            acc0 = step_add(acc0, *a.get_unchecked(j), vb);
            for d in 1..9usize {
                acc_pos[d - 1] = step_add(acc_pos[d - 1], *a.get_unchecked(j - d), vb);
            }
            for d in 1..(n - j) {
                acc_neg[d - 1] = step_add(acc_neg[d - 1], *a.get_unchecked(j + d), vb);
            }
        }
    } else {
        for j in 0..n {
            let vb = _mm256_loadu_si256((*bp.add(j)).as_ptr() as *const _);
            acc0 = step_add(acc0, *a.get_unchecked(j), vb);
            for d in 1..(bmax + 1) {
                if j >= d {
                    acc_pos[d - 1] = step_add(acc_pos[d - 1], *a.get_unchecked(j - d), vb);
                }
                if j + d < n {
                    acc_neg[d - 1] = step_add(acc_neg[d - 1], *a.get_unchecked(j + d), vb);
                }
            }
        }
    }

    let mut best_sc_v = acc0;
    let mut best_k_v = zero;
    for d in 1..(bmax + 1) {
        let sp = acc_pos[d - 1];
        let sn = acc_neg[d - 1];
        let m_pos = _mm512_cmpgt_epi16_mask(sp, best_sc_v) & _mm512_cmpge_epi16_mask(sp, sn);
        let m_neg = (!m_pos) & _mm512_cmpgt_epi16_mask(sn, best_sc_v);
        best_sc_v = _mm512_mask_blend_epi16(m_pos, best_sc_v, sp);
        best_k_v = _mm512_mask_blend_epi16(m_pos, best_k_v, _mm512_set1_epi16(d as i16));
        best_sc_v = _mm512_mask_blend_epi16(m_neg, best_sc_v, sn);
        best_k_v = _mm512_mask_blend_epi16(m_neg, best_k_v, _mm512_set1_epi16(-(d as i16)));
    }

    let mut ug_arr = [0i16; 32];
    let mut bs_arr = [0i16; 32];
    let mut bk_arr = [0i16; 32];
    _mm512_storeu_si512(ug_arr.as_mut_ptr() as *mut _, acc0);
    _mm512_storeu_si512(bs_arr.as_mut_ptr() as *mut _, best_sc_v);
    _mm512_storeu_si512(bk_arr.as_mut_ptr() as *mut _, best_k_v);

    let mut out = [RigidRes::default(); 32];
    for k in 0..np {
        out[k] = RigidRes {
            ug: ug_arr[k] as i32,
            best_sc: bs_arr[k] as i32,
            best_k: bk_arr[k] as i32,
        };
    }
    out
}

/// 32 车道变 A 序列的纯 Semi AVX-512 内核（DO_PACK=false 时直接复用 w.a_packed/w.b_packed，零重复打包）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn align_batch32_var_a_semi<
    const NEED_SLOPE: bool,
    const NEED_GAP: bool,
    const DO_PACK: bool,
>(
    a_seqs: &[&[u8]],
    b_seqs: &[&[u8]],
    open: &[i16; 32],
    ext: &[i16; 32],
    band: usize,
    w: &mut FastWork32,
) -> [SemiStats; 32] {
    use std::arch::x86_64::*;
    let np = a_seqs.len();
    debug_assert!(np >= 1 && np <= 32 && b_seqs.len() == np);
    let n = a_seqs[0].len();
    if n == 0 {
        return [SemiStats::default(); 32];
    }
    if DO_PACK {
        pack_seqs32(a_seqs, n, &mut w.a_packed);
        pack_seqs32(b_seqs, n, &mut w.b_packed);
    }

    let width = 2 * band + 1;
    let row = width + 2;
    for v in [&mut w.h_prev, &mut w.h_cur, &mut w.x_prev, &mut w.x_cur] {
        if v.len() < row {
            v.resize(row, [NEG16; 32]);
        }
    }
    for p in 0..row {
        w.h_prev[p] = [NEG16; 32];
        w.x_prev[p] = [NEG16; 32];
    }
    w.h_cur[0] = [NEG16; 32];
    w.h_cur[width + 1] = [NEG16; 32];
    w.x_cur[0] = [NEG16; 32];
    w.x_cur[width + 1] = [NEG16; 32];
    let j0_end = band.min(n) + 1;
    for j in 0..j0_end {
        w.h_prev[band + 1 + j] = [0i16; 32];
    }
    let need_tr = (n + 1) * width;
    if w.tr_semi.len() < need_tr {
        w.tr_semi.resize(need_tr, MaskSemi32::default());
    }

    let openv = _mm512_loadu_si512(open.as_ptr() as *const _);
    let extv = _mm512_loadu_si512(ext.as_ptr() as *const _);
    let negv = _mm512_set1_epi16(NEG16);
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();

    let ax_lut_a = _mm256_setr_epi8(
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let ax_lut_b = _mm256_setr_epi8(
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let bx_lut_a = _mm256_setr_epi8(
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let bx_lut_b = _mm256_setr_epi8(
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let sc3_lut = _mm256_setr_epi8(
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );

    let mut bestv = negv;
    let mut biv = zero;
    let mut bjv = zero;

    let ap = w.a_packed.as_ptr();
    let bp = w.b_packed.as_ptr();
    let trp = w.tr_semi.as_mut_ptr();

    for i in 1..(n + 1) {
        let base = i * width;
        let jlo = i.saturating_sub(band);
        let jhi = n.min(i + band);
        let va = _mm256_loadu_si256((*ap.add(i - 1)).as_ptr() as *const _);
        let sa = _mm256_cmpeq_epi8(va, z256);
        let axa = _mm256_shuffle_epi8(ax_lut_a, va);
        let bxa = _mm256_shuffle_epi8(bx_lut_a, va);
        let last_row = i == n;
        let hp = w.h_prev.as_ptr();
        let xp = w.x_prev.as_ptr();
        let hc = w.h_cur.as_mut_ptr();
        let xcp = w.x_cur.as_mut_ptr();

        let (mut hl, mut yl, jstart) = if jlo == 0 {
            let p0 = band + 1 - i;
            _mm512_storeu_si512((*hc.add(p0)).as_mut_ptr() as *mut _, zero);
            _mm512_storeu_si512((*xcp.add(p0)).as_mut_ptr() as *mut _, negv);
            if last_row {
                let upd = _mm512_cmpgt_epi16_mask(zero, bestv);
                if upd != 0 {
                    bestv = _mm512_mask_blend_epi16(upd, bestv, zero);
                    biv = _mm512_mask_blend_epi16(upd, biv, _mm512_set1_epi16(i as i16));
                    bjv = _mm512_mask_blend_epi16(upd, bjv, zero);
                }
            }
            (zero, negv, 1usize)
        } else {
            (negv, negv, jlo)
        };

        let mut p = jstart + band + 1 - i;
        let mut hd = _mm512_loadu_si512((*hp.add(p)).as_ptr() as *const _);
        for j in jstart..(jhi + 1) {
            let hu = _mm512_loadu_si512((*hp.add(p + 1)).as_ptr() as *const _);
            let xu = _mm512_loadu_si512((*xp.add(p + 1)).as_ptr() as *const _);

            let vb = _mm256_loadu_si256((*bp.add(j - 1)).as_ptr() as *const _);
            let sb = _mm256_cmpeq_epi8(vb, z256);
            let both = _mm256_and_si256(sa, sb);
            let axb = _mm256_shuffle_epi8(ax_lut_b, vb);
            let bxb = _mm256_shuffle_epi8(bx_lut_b, vb);
            let eq_part = _mm256_or_si256(_mm256_cmpeq_epi8(axa, axb), _mm256_cmpeq_epi8(bxa, bxb));
            let eq_xy = _mm256_andnot_si256(_mm256_or_si256(sa, sb), _mm256_cmpeq_epi8(va, vb));
            let hit1 = _mm256_sub_epi8(z256, _mm256_or_si256(both, eq_part));
            let hit2 = _mm256_sub_epi8(z256, eq_xy);
            let s8 = _mm256_shuffle_epi8(sc3_lut, _mm256_add_epi8(hit1, hit2));
            let s = _mm512_cvtepi8_epi16(s8);

            let x1 = _mm512_subs_epi16(hu, openv);
            let x2 = _mm512_subs_epi16(xu, extv);
            let xv = _mm512_max_epi16(x1, x2);
            let dd = _mm512_adds_epi16(hd, s);
            let dx = _mm512_max_epi16(dd, xv);

            let y1 = _mm512_subs_epi16(hl, openv);
            let y2 = _mm512_subs_epi16(yl, extv);
            let yv = _mm512_max_epi16(y1, y2);
            let h = _mm512_max_epi16(dx, yv);

            let xc = _mm512_cmpgt_epi16_mask(x2, x1);
            let yc = _mm512_cmpgt_epi16_mask(y2, y1);
            let dge = _mm512_cmpeq_epi16_mask(dd, h);
            let xge = _mm512_cmpge_epi16_mask(xv, yv);

            _mm512_storeu_si512((*hc.add(p)).as_mut_ptr() as *mut _, h);
            _mm512_storeu_si512((*xcp.add(p)).as_mut_ptr() as *mut _, xv);
            *trp.add(base + p - 1) = MaskSemi32 { dge, xge, xc, yc };

            hd = hu;
            hl = h;
            yl = yv;
            p += 1;
        }

        if last_row {
            let iv = _mm512_set1_epi16(i as i16);
            let mut ps = jstart + band + 1 - i;
            for j in jstart..(jhi + 1) {
                let h = _mm512_loadu_si512((*hc.add(ps)).as_ptr() as *const _);
                let upd = _mm512_cmpgt_epi16_mask(h, bestv);
                if upd != 0 {
                    bestv = _mm512_mask_blend_epi16(upd, bestv, h);
                    biv = _mm512_mask_blend_epi16(upd, biv, iv);
                    bjv = _mm512_mask_blend_epi16(upd, bjv, _mm512_set1_epi16(j as i16));
                }
                ps += 1;
            }
        } else if jhi == n {
            let upd = _mm512_cmpgt_epi16_mask(hl, bestv);
            if upd != 0 {
                bestv = _mm512_mask_blend_epi16(upd, bestv, hl);
                biv = _mm512_mask_blend_epi16(upd, biv, _mm512_set1_epi16(i as i16));
                bjv = _mm512_mask_blend_epi16(upd, bjv, _mm512_set1_epi16(n as i16));
            }
        }

        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }

    let mut best = [0i16; 32];
    let mut bi = [0i16; 32];
    let mut bj = [0i16; 32];
    _mm512_storeu_si512(best.as_mut_ptr() as *mut _, bestv);
    _mm512_storeu_si512(bi.as_mut_ptr() as *mut _, biv);
    _mm512_storeu_si512(bj.as_mut_ptr() as *mut _, bjv);

    let mut out = [SemiStats::default(); 32];
    let tr = &w.tr_semi;
    for k in 0..np {
        out[k] = traceback_semi_stats::<NEED_SLOPE, NEED_GAP>(
            bi[k] as usize,
            bj[k] as usize,
            best[k] as i32,
            band,
            width,
            k,
            a_seqs[k],
            b_seqs[k],
            tr,
        );
    }
    out
}

/// 32 车道变 A 序列的纯 Semi AVX-512 内核（输出 Aln + ops，供 A1 extract_semi_full 精确复用）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn align_batch32_var_a_semi_ops<const DO_PACK: bool>(
    a_seqs: &[&[u8]],
    b_seqs: &[&[u8]],
    open: i32,
    ext: i32,
    band: usize,
    w: &mut FastWork32,
    ops: &mut [Vec<u8>],
) -> [Aln; 32] {
    use std::arch::x86_64::*;
    let np = a_seqs.len();
    debug_assert!(np >= 1 && np <= 32 && b_seqs.len() == np);
    let n = a_seqs[0].len();
    if n == 0 {
        for k in 0..np {
            ops[k].clear();
        }
        return [Aln::default(); 32];
    }
    if DO_PACK {
        pack_seqs32(a_seqs, n, &mut w.a_packed);
        pack_seqs32(b_seqs, n, &mut w.b_packed);
    }

    let width = 2 * band + 1;
    let row = width + 2;
    for v in [&mut w.h_prev, &mut w.h_cur, &mut w.x_prev, &mut w.x_cur] {
        if v.len() < row {
            v.resize(row, [NEG16; 32]);
        }
    }
    for p in 0..row {
        w.h_prev[p] = [NEG16; 32];
        w.x_prev[p] = [NEG16; 32];
    }
    w.h_cur[0] = [NEG16; 32];
    w.h_cur[width + 1] = [NEG16; 32];
    w.x_cur[0] = [NEG16; 32];
    w.x_cur[width + 1] = [NEG16; 32];
    let j0_end = band.min(n) + 1;
    for j in 0..j0_end {
        w.h_prev[band + 1 + j] = [0i16; 32];
    }
    let need_tr = (n + 1) * width;
    if w.tr_semi.len() < need_tr {
        w.tr_semi.resize(need_tr, MaskSemi32::default());
    }

    let openv = _mm512_set1_epi16(open as i16);
    let extv = _mm512_set1_epi16(ext as i16);
    let negv = _mm512_set1_epi16(NEG16);
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();

    let ax_lut_a = _mm256_setr_epi8(
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let ax_lut_b = _mm256_setr_epi8(
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let bx_lut_a = _mm256_setr_epi8(
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let bx_lut_b = _mm256_setr_epi8(
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let sc3_lut = _mm256_setr_epi8(
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );

    let mut bestv = negv;
    let mut biv = zero;
    let mut bjv = zero;

    let ap = w.a_packed.as_ptr();
    let bp = w.b_packed.as_ptr();
    let trp = w.tr_semi.as_mut_ptr();

    for i in 1..(n + 1) {
        let base = i * width;
        let jlo = i.saturating_sub(band);
        let jhi = n.min(i + band);
        let va = _mm256_loadu_si256((*ap.add(i - 1)).as_ptr() as *const _);
        let sa = _mm256_cmpeq_epi8(va, z256);
        let axa = _mm256_shuffle_epi8(ax_lut_a, va);
        let bxa = _mm256_shuffle_epi8(bx_lut_a, va);
        let last_row = i == n;
        let hp = w.h_prev.as_ptr();
        let xp = w.x_prev.as_ptr();
        let hc = w.h_cur.as_mut_ptr();
        let xcp = w.x_cur.as_mut_ptr();

        let (mut hl, mut yl, jstart) = if jlo == 0 {
            let p0 = band + 1 - i;
            _mm512_storeu_si512((*hc.add(p0)).as_mut_ptr() as *mut _, zero);
            _mm512_storeu_si512((*xcp.add(p0)).as_mut_ptr() as *mut _, negv);
            if last_row {
                let upd = _mm512_cmpgt_epi16_mask(zero, bestv);
                if upd != 0 {
                    bestv = _mm512_mask_blend_epi16(upd, bestv, zero);
                    biv = _mm512_mask_blend_epi16(upd, biv, _mm512_set1_epi16(i as i16));
                    bjv = _mm512_mask_blend_epi16(upd, bjv, zero);
                }
            }
            (zero, negv, 1usize)
        } else {
            (negv, negv, jlo)
        };

        let mut p = jstart + band + 1 - i;
        let mut hd = _mm512_loadu_si512((*hp.add(p)).as_ptr() as *const _);
        for j in jstart..(jhi + 1) {
            let hu = _mm512_loadu_si512((*hp.add(p + 1)).as_ptr() as *const _);
            let xu = _mm512_loadu_si512((*xp.add(p + 1)).as_ptr() as *const _);

            let vb = _mm256_loadu_si256((*bp.add(j - 1)).as_ptr() as *const _);
            let sb = _mm256_cmpeq_epi8(vb, z256);
            let both = _mm256_and_si256(sa, sb);
            let axb = _mm256_shuffle_epi8(ax_lut_b, vb);
            let bxb = _mm256_shuffle_epi8(bx_lut_b, vb);
            let eq_part = _mm256_or_si256(_mm256_cmpeq_epi8(axa, axb), _mm256_cmpeq_epi8(bxa, bxb));
            let eq_xy = _mm256_andnot_si256(_mm256_or_si256(sa, sb), _mm256_cmpeq_epi8(va, vb));
            let hit1 = _mm256_sub_epi8(z256, _mm256_or_si256(both, eq_part));
            let hit2 = _mm256_sub_epi8(z256, eq_xy);
            let s8 = _mm256_shuffle_epi8(sc3_lut, _mm256_add_epi8(hit1, hit2));
            let s = _mm512_cvtepi8_epi16(s8);

            let x1 = _mm512_subs_epi16(hu, openv);
            let x2 = _mm512_subs_epi16(xu, extv);
            let xv = _mm512_max_epi16(x1, x2);
            let dd = _mm512_adds_epi16(hd, s);
            let dx = _mm512_max_epi16(dd, xv);

            let y1 = _mm512_subs_epi16(hl, openv);
            let y2 = _mm512_subs_epi16(yl, extv);
            let yv = _mm512_max_epi16(y1, y2);
            let h = _mm512_max_epi16(dx, yv);

            let xc = _mm512_cmpgt_epi16_mask(x2, x1);
            let yc = _mm512_cmpgt_epi16_mask(y2, y1);
            let dge = _mm512_cmpeq_epi16_mask(dd, h);
            let xge = _mm512_cmpge_epi16_mask(xv, yv);

            _mm512_storeu_si512((*hc.add(p)).as_mut_ptr() as *mut _, h);
            _mm512_storeu_si512((*xcp.add(p)).as_mut_ptr() as *mut _, xv);
            *trp.add(base + p - 1) = MaskSemi32 { dge, xge, xc, yc };

            hd = hu;
            hl = h;
            yl = yv;
            p += 1;
        }

        if last_row {
            let iv = _mm512_set1_epi16(i as i16);
            let mut ps = jstart + band + 1 - i;
            for j in jstart..(jhi + 1) {
                let h = _mm512_loadu_si512((*hc.add(ps)).as_ptr() as *const _);
                let upd = _mm512_cmpgt_epi16_mask(h, bestv);
                if upd != 0 {
                    bestv = _mm512_mask_blend_epi16(upd, bestv, h);
                    biv = _mm512_mask_blend_epi16(upd, biv, iv);
                    bjv = _mm512_mask_blend_epi16(upd, bjv, _mm512_set1_epi16(j as i16));
                }
                ps += 1;
            }
        } else if jhi == n {
            let upd = _mm512_cmpgt_epi16_mask(hl, bestv);
            if upd != 0 {
                bestv = _mm512_mask_blend_epi16(upd, bestv, hl);
                biv = _mm512_mask_blend_epi16(upd, biv, _mm512_set1_epi16(i as i16));
                bjv = _mm512_mask_blend_epi16(upd, bjv, _mm512_set1_epi16(n as i16));
            }
        }

        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }

    let mut best = [0i16; 32];
    let mut bi = [0i16; 32];
    let mut bj = [0i16; 32];
    _mm512_storeu_si512(best.as_mut_ptr() as *mut _, bestv);
    _mm512_storeu_si512(bi.as_mut_ptr() as *mut _, biv);
    _mm512_storeu_si512(bj.as_mut_ptr() as *mut _, bjv);

    let mut out = [Aln::default(); 32];
    let tr = &w.tr_semi;
    for k in 0..np {
        let bit = 1u32 << k;
        let (mut i, mut j) = (bi[k] as usize, bj[k] as usize);
        let (i1, j1) = (i, j);
        ops[k].clear();
        let mut state = 0u8;
        while i > 0 && j > 0 {
            let p = j + band + 1 - i;
            let c = *tr.get_unchecked(i * width + p - 1);
            match state {
                0 => {
                    if (c.dge & bit) != 0 {
                        ops[k].push(OP_D);
                        i -= 1;
                        j -= 1;
                    } else if (c.xge & bit) != 0 {
                        ops[k].push(OP_X);
                        state = if (c.xc & bit) != 0 { 1 } else { 0 };
                        i -= 1;
                    } else {
                        ops[k].push(OP_Y);
                        state = if (c.yc & bit) != 0 { 2 } else { 0 };
                        j -= 1;
                    }
                }
                1 => {
                    ops[k].push(OP_X);
                    state = if (c.xc & bit) != 0 { 1 } else { 0 };
                    i -= 1;
                }
                _ => {
                    ops[k].push(OP_Y);
                    state = if (c.yc & bit) != 0 { 2 } else { 0 };
                    j -= 1;
                }
            }
        }
        ops[k].reverse();
        out[k] = Aln {
            score: best[k] as i32,
            i0: i,
            j0: j,
            i1,
            j1,
        };
    }
    out
}

/// 32 车道变 A 序列的纯 Local AVX-512 内核（零 ops，只返回 score 与起点 (i0, j0)）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn align_batch32_var_a_local<const DO_PACK: bool>(
    a_seqs: &[&[u8]],
    b_seqs: &[&[u8]],
    open: i32,
    ext: i32,
    band: usize,
    w: &mut FastWork32,
) -> [LocalOrigin; 32] {
    use std::arch::x86_64::*;
    let np = a_seqs.len();
    debug_assert!(np >= 1 && np <= 32 && b_seqs.len() == np);
    let n = a_seqs[0].len();
    if n == 0 {
        return [LocalOrigin::default(); 32];
    }
    if DO_PACK {
        pack_seqs32(a_seqs, n, &mut w.a_packed);
        pack_seqs32(b_seqs, n, &mut w.b_packed);
    }

    let width = 2 * band + 1;
    let row = width + 2;
    for v in [&mut w.h_prev, &mut w.h_cur, &mut w.x_prev, &mut w.x_cur] {
        if v.len() < row {
            v.resize(row, [NEG16; 32]);
        }
    }
    for p in 0..row {
        w.h_prev[p] = [NEG16; 32];
        w.x_prev[p] = [NEG16; 32];
    }
    w.h_cur[0] = [NEG16; 32];
    w.h_cur[width + 1] = [NEG16; 32];
    w.x_cur[0] = [NEG16; 32];
    w.x_cur[width + 1] = [NEG16; 32];
    let j0_end = band.min(n) + 1;
    for j in 0..j0_end {
        w.h_prev[band + 1 + j] = [0i16; 32];
    }
    let need_tr = (n + 1) * width;
    if w.tr_local.len() < need_tr {
        w.tr_local.resize(need_tr, MaskCell32::default());
    }

    let openv = _mm512_set1_epi16(open as i16);
    let extv = _mm512_set1_epi16(ext as i16);
    let negv = _mm512_set1_epi16(NEG16);
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();

    let ax_lut_a = _mm256_setr_epi8(
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let ax_lut_b = _mm256_setr_epi8(
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let bx_lut_a = _mm256_setr_epi8(
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let bx_lut_b = _mm256_setr_epi8(
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let sc3_lut = _mm256_setr_epi8(
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );

    let mut bestv = zero;
    let mut biv = zero;
    let mut bjv = zero;

    let ap = w.a_packed.as_ptr();
    let bp = w.b_packed.as_ptr();
    let trp = w.tr_local.as_mut_ptr();

    for i in 1..(n + 1) {
        let base = i * width;
        let jlo = i.saturating_sub(band);
        let jhi = n.min(i + band);
        let va = _mm256_loadu_si256((*ap.add(i - 1)).as_ptr() as *const _);
        let sa = _mm256_cmpeq_epi8(va, z256);
        let axa = _mm256_shuffle_epi8(ax_lut_a, va);
        let bxa = _mm256_shuffle_epi8(bx_lut_a, va);
        let iv = _mm512_set1_epi16(i as i16);
        let hp = w.h_prev.as_ptr();
        let xp = w.x_prev.as_ptr();
        let hc = w.h_cur.as_mut_ptr();
        let xcp = w.x_cur.as_mut_ptr();

        let (mut hl, mut yl, jstart) = if jlo == 0 {
            let p0 = band + 1 - i;
            _mm512_storeu_si512((*hc.add(p0)).as_mut_ptr() as *mut _, zero);
            _mm512_storeu_si512((*xcp.add(p0)).as_mut_ptr() as *mut _, negv);
            (zero, negv, 1usize)
        } else {
            (negv, negv, jlo)
        };

        let mut p = jstart + band + 1 - i;
        let mut hd = _mm512_loadu_si512((*hp.add(p)).as_ptr() as *const _);
        let onev = _mm512_set1_epi16(1);
        let mut jv = _mm512_set1_epi16(jstart as i16);
        for j in jstart..(jhi + 1) {
            let hu = _mm512_loadu_si512((*hp.add(p + 1)).as_ptr() as *const _);
            let xu = _mm512_loadu_si512((*xp.add(p + 1)).as_ptr() as *const _);

            let vb = _mm256_loadu_si256((*bp.add(j - 1)).as_ptr() as *const _);
            let sb = _mm256_cmpeq_epi8(vb, z256);
            let both = _mm256_and_si256(sa, sb);
            let axb = _mm256_shuffle_epi8(ax_lut_b, vb);
            let bxb = _mm256_shuffle_epi8(bx_lut_b, vb);
            let eq_part = _mm256_or_si256(_mm256_cmpeq_epi8(axa, axb), _mm256_cmpeq_epi8(bxa, bxb));
            let eq_xy = _mm256_andnot_si256(_mm256_or_si256(sa, sb), _mm256_cmpeq_epi8(va, vb));
            let hit1 = _mm256_sub_epi8(z256, _mm256_or_si256(both, eq_part));
            let hit2 = _mm256_sub_epi8(z256, eq_xy);
            let s8 = _mm256_shuffle_epi8(sc3_lut, _mm256_add_epi8(hit1, hit2));
            let s = _mm512_cvtepi8_epi16(s8);

            let x1 = _mm512_subs_epi16(hu, openv);
            let x2 = _mm512_subs_epi16(xu, extv);
            let xv = _mm512_max_epi16(x1, x2);
            let dd = _mm512_adds_epi16(hd, s);
            let dx = _mm512_max_epi16(dd, xv);

            let y1 = _mm512_subs_epi16(hl, openv);
            let y2 = _mm512_subs_epi16(yl, extv);
            let yv = _mm512_max_epi16(y1, y2);
            let h_raw = _mm512_max_epi16(dx, yv);
            let h = _mm512_max_epi16(h_raw, zero);

            let xc = _mm512_cmpgt_epi16_mask(x2, x1);
            let yc = _mm512_cmpgt_epi16_mask(y2, y1);
            let dge = _mm512_cmpeq_epi16_mask(dd, h_raw);
            let xge = _mm512_cmpge_epi16_mask(xv, yv);
            let z = _mm512_cmple_epi16_mask(h_raw, zero);

            _mm512_storeu_si512((*hc.add(p)).as_mut_ptr() as *mut _, h);
            _mm512_storeu_si512((*xcp.add(p)).as_mut_ptr() as *mut _, xv);
            *trp.add(base + p - 1) = MaskCell32 {
                z,
                dge,
                xge,
                xc,
                yc,
            };

            let upd = _mm512_cmpgt_epi16_mask(h_raw, bestv);
            bestv = _mm512_max_epi16(bestv, h_raw);
            biv = _mm512_mask_blend_epi16(upd, biv, iv);
            bjv = _mm512_mask_blend_epi16(upd, bjv, jv);

            jv = _mm512_add_epi16(jv, onev);
            hd = hu;
            hl = h;
            yl = yv;
            p += 1;
        }

        std::mem::swap(&mut w.h_prev, &mut w.h_cur);
        std::mem::swap(&mut w.x_prev, &mut w.x_cur);
    }

    let mut best = [0i16; 32];
    let mut bi = [0i16; 32];
    let mut bj = [0i16; 32];
    _mm512_storeu_si512(best.as_mut_ptr() as *mut _, bestv);
    _mm512_storeu_si512(bi.as_mut_ptr() as *mut _, biv);
    _mm512_storeu_si512(bj.as_mut_ptr() as *mut _, bjv);

    let mut out = [LocalOrigin::default(); 32];
    let tr = &w.tr_local;
    for k in 0..np {
        let (i0, j0) = traceback_local_origin(bi[k] as usize, bj[k] as usize, band, width, k, tr);
        out[k] = LocalOrigin {
            score: best[k] as i32,
            i0,
            j0,
        };
    }
    out
}

/// 32 车道变 A 序列单趟 AVX-512 刚性平移统计（band=8，直接复用 w.a_packed 与 w.b_packed，零标量回退）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn rigid_shift_batch32_var_a_packed_b8(
    n: usize,
    np: usize,
    w: &FastWork32,
) -> [RigidRes; 32] {
    use std::arch::x86_64::*;
    debug_assert!(np >= 1 && np <= 32);
    if n == 0 {
        return [RigidRes::default(); 32];
    }
    let zero = _mm512_setzero_si512();
    let z256 = _mm256_setzero_si256();
    let ax_lut_a = _mm256_setr_epi8(
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let ax_lut_b = _mm256_setr_epi8(
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let bx_lut_a = _mm256_setr_epi8(
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
        0x40, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    );
    let bx_lut_b = _mm256_setr_epi8(
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    );
    let sc3_lut = _mm256_setr_epi8(
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -2, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );

    let mut acc0 = zero;
    let mut acc_pos = [zero; 8];
    let mut acc_neg = [zero; 8];
    let bmax = 8usize.min(n.saturating_sub(1));
    let ap = w.a_packed.as_ptr();
    let bp = w.b_packed.as_ptr();

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn step_var(
        acc: __m512i,
        va: __m256i,
        vb: __m256i,
        sb: __m256i,
        axb: __m256i,
        bxb: __m256i,
        z256: __m256i,
        ax_lut_a: __m256i,
        bx_lut_a: __m256i,
        sc3_lut: __m256i,
    ) -> __m512i {
        let sa = _mm256_cmpeq_epi8(va, z256);
        let both = _mm256_and_si256(sa, sb);
        let axa = _mm256_shuffle_epi8(ax_lut_a, va);
        let bxa = _mm256_shuffle_epi8(bx_lut_a, va);
        let eq_part = _mm256_or_si256(_mm256_cmpeq_epi8(axa, axb), _mm256_cmpeq_epi8(bxa, bxb));
        let eq_xy = _mm256_andnot_si256(_mm256_or_si256(sa, sb), _mm256_cmpeq_epi8(va, vb));
        let hit1 = _mm256_sub_epi8(z256, _mm256_or_si256(both, eq_part));
        let hit2 = _mm256_sub_epi8(z256, eq_xy);
        let s = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(sc3_lut, _mm256_add_epi8(hit1, hit2)));
        _mm512_add_epi16(acc, s)
    }

    for j in 0..n {
        let vb = _mm256_loadu_si256((*bp.add(j)).as_ptr() as *const _);
        let sb = _mm256_cmpeq_epi8(vb, z256);
        let axb = _mm256_shuffle_epi8(ax_lut_b, vb);
        let bxb = _mm256_shuffle_epi8(bx_lut_b, vb);

        let va0 = _mm256_loadu_si256((*ap.add(j)).as_ptr() as *const _);
        acc0 = step_var(acc0, va0, vb, sb, axb, bxb, z256, ax_lut_a, bx_lut_a, sc3_lut);
        for d in 1..(bmax + 1) {
            if j >= d {
                let va = _mm256_loadu_si256((*ap.add(j - d)).as_ptr() as *const _);
                acc_pos[d - 1] = step_var(
                    acc_pos[d - 1],
                    va,
                    vb,
                    sb,
                    axb,
                    bxb,
                    z256,
                    ax_lut_a,
                    bx_lut_a,
                    sc3_lut,
                );
            }
            if j + d < n {
                let va = _mm256_loadu_si256((*ap.add(j + d)).as_ptr() as *const _);
                acc_neg[d - 1] = step_var(
                    acc_neg[d - 1],
                    va,
                    vb,
                    sb,
                    axb,
                    bxb,
                    z256,
                    ax_lut_a,
                    bx_lut_a,
                    sc3_lut,
                );
            }
        }
    }

    let mut best_sc_v = acc0;
    let mut best_k_v = zero;
    for d in 1..(bmax + 1) {
        let sp = acc_pos[d - 1];
        let sn = acc_neg[d - 1];
        let m_pos = _mm512_cmpgt_epi16_mask(sp, best_sc_v) & _mm512_cmpge_epi16_mask(sp, sn);
        let m_neg = (!m_pos) & _mm512_cmpgt_epi16_mask(sn, best_sc_v);
        best_sc_v = _mm512_mask_blend_epi16(m_pos, best_sc_v, sp);
        best_k_v = _mm512_mask_blend_epi16(m_pos, best_k_v, _mm512_set1_epi16(d as i16));
        best_sc_v = _mm512_mask_blend_epi16(m_neg, best_sc_v, sn);
        best_k_v = _mm512_mask_blend_epi16(m_neg, best_k_v, _mm512_set1_epi16(-(d as i16)));
    }

    let mut ug_arr = [0i16; 32];
    let mut bs_arr = [0i16; 32];
    let mut bk_arr = [0i16; 32];
    _mm512_storeu_si512(ug_arr.as_mut_ptr() as *mut _, acc0);
    _mm512_storeu_si512(bs_arr.as_mut_ptr() as *mut _, best_sc_v);
    _mm512_storeu_si512(bk_arr.as_mut_ptr() as *mut _, best_k_v);

    let mut out = [RigidRes::default(); 32];
    for k in 0..np {
        out[k] = RigidRes {
            ug: ug_arr[k] as i32,
            best_sc: bs_arr[k] as i32,
            best_k: bk_arr[k] as i32,
        };
    }
    out
}

/// 标量回退：单对序列计算 SemiStats（与融合回溯逐位等价）
pub fn align_scalar_semi_stats(
    a: &[u8],
    b: &[u8],
    tbl: &[i32; SIZE * SIZE],
    open: i32,
    ext: i32,
    band: usize,
    sw: &mut Work,
    ops: &mut Vec<u8>,
) -> SemiStats {
    let aln = align_scalar(a, b, tbl, open, ext, band, Mode::Semi, sw, ops);
    let (mut i, mut j) = (aln.i0, aln.j0);
    let (mut pn, mut ls, mut nx, mut ny) = (0u32, 0i64, 0u32, 0u32);
    let (mut si, mut sii, mut sidl, mut sdldl) = (0i64, 0i64, 0i64, 0i64);
    for &op in ops.iter() {
        match op {
            OP_D => {
                if a[i] != 0 && b[j] != 0 {
                    let dl = (j as i64) - (i as i64);
                    let ii = i as i64;
                    ls += dl;
                    pn += 1;
                    si += ii;
                    sii += ii * ii;
                    sidl += ii * dl;
                    sdldl += dl * dl;
                }
                i += 1;
                j += 1;
            }
            OP_X => {
                if a[i] != 0 {
                    nx += 1;
                }
                i += 1;
            }
            _ => {
                if b[j] != 0 {
                    ny += 1;
                }
                j += 1;
            }
        }
    }
    SemiStats {
        score: aln.score,
        i0: aln.i0,
        j0: aln.j0,
        pn,
        ls,
        nx,
        ny,
        si,
        sii,
        sidl,
        sdldl,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    #[test]
    fn test_lead_sign_direction() {
        // 股票 A 在下标 2..6 爆发动作 9，股票 B 滞后 3 格在下标 5..9 爆发同样动作 9
        let mut a = [1u8; 20];
        let mut b = [1u8; 20];
        for k in 2..6 {
            a[k] = 9;
            b[k + 3] = 9;
        }
        let tbl = build_score_table_3x3();
        let mut w = Work::default();
        let mut ops = Vec::new();
        let r = align_scalar(&a, &b, &tbl, 3, 1, 8, Mode::Semi, &mut w, &mut ops);
        // A 的第 2 格应对齐 B 的第 5 格，因此 j - i == +3 > 0（正号 = A 领先 B）
        let (mut i, mut j) = (r.i0, r.j0);
        let mut sum_lead = 0i32;
        let mut cnt = 0i32;
        for &op in &ops {
            match op {
                OP_D => {
                    if a[i] == 9 && b[j] == 9 {
                        sum_lead += j as i32 - i as i32;
                        cnt += 1;
                    }
                    i += 1;
                    j += 1;
                }
                OP_X => i += 1,
                _ => j += 1,
            }
        }
        assert_eq!(cnt, 4);
        assert_eq!(sum_lead, 12); // 每格 j - i = +3，4 格合计 +12
    }

    #[test]
    fn test_score_overlap_fast_equals_scalar() {
        let tbl = build_score_table_3x3();
        let mut seed = 99u64;
        for _ in 0..120 {
            let n = 1 + (lcg(&mut seed) % 500) as usize;
            let a: Vec<u8> = (0..n).map(|_| (lcg(&mut seed) % 10) as u8).collect();
            let b: Vec<u8> = (0..n).map(|_| (lcg(&mut seed) % 10) as u8).collect();
            let mut exact = 0i32;
            for i in 0..n {
                exact += tbl[(a[i] as usize) * SIZE + (b[i] as usize)];
            }
            assert_eq!(exact, score_overlap_fast(&a, &b, &tbl), "mismatch at n={n}");
        }
    }

    #[test]
    fn test_scalar_semi_stats_consistent() {
        let tbl = build_score_table_3x3();
        let mut seed = 777u64;
        let mut sw = Work::default();
        let mut ops = Vec::new();
        for _ in 0..60 {
            let n = 10 + (lcg(&mut seed) % 150) as usize;
            let band = [3usize, 8, 16][(lcg(&mut seed) % 3) as usize];
            let a: Vec<u8> = (0..n).map(|_| (lcg(&mut seed) % 10) as u8).collect();
            let b: Vec<u8> = (0..n).map(|_| (lcg(&mut seed) % 10) as u8).collect();
            let st = align_scalar_semi_stats(&a, &b, &tbl, 3, 1, band, &mut sw, &mut ops);
            let aln = align_scalar(&a, &b, &tbl, 3, 1, band, Mode::Semi, &mut sw, &mut ops);
            assert_eq!(st.score, aln.score);
            assert_eq!(st.i0, aln.i0);
            assert_eq!(st.j0, aln.j0);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    #[test]
    fn test_fast_avx512_kernels_bit_exact() {
        if !has_avx512() {
            return;
        }
        let tbl = build_score_table_3x3();
        let mut seed = 20241231u64;
        let mut fw = FastWork32::default();
        let mut sw = Work::default();
        let mut sops = Vec::new();

        for case_idx in 0..120usize {
            let n = match case_idx % 5 {
                0 => 1 + (lcg(&mut seed) % 18) as usize, // 测边界 n <= 2*band
                1 => 20 + (lcg(&mut seed) % 45) as usize,
                _ => 60 + (lcg(&mut seed) % 420) as usize,
            };
            let band = [3usize, 8, 16][case_idx % 3];
            let np = 1 + (lcg(&mut seed) % 32) as usize;
            let open = if case_idx % 2 == 0 { 3 } else { 8 };
            let ext = if case_idx % 2 == 0 { 1 } else { 2 };

            let mk = |s: &mut u64| -> Vec<u8> {
                (0..n)
                    .map(|_| {
                        let r = lcg(s) % 12;
                        if r >= 9 { 0 } else { (r + 1) as u8 }
                    })
                    .collect()
            };
            let seq_a_shared = mk(&mut seed);
            let seqs_a: Vec<Vec<u8>> = (0..np).map(|_| mk(&mut seed)).collect();
            let seqs_b: Vec<Vec<u8>> = (0..np).map(|_| mk(&mut seed)).collect();
            let a_refs: Vec<&[u8]> = seqs_a.iter().map(|v| v.as_slice()).collect();
            let b_refs: Vec<&[u8]> = seqs_b.iter().map(|v| v.as_slice()).collect();

            // 1. same_a_semi_packed + same_a_local_packed + rigid_shift_batch32_same_a_packed_b8
            pack_seqs32(&b_refs, n, &mut fw.b_packed);
            let semi_same = unsafe {
                align_batch32_same_a_semi_packed::<true, true>(
                    &seq_a_shared,
                    &b_refs,
                    open,
                    ext,
                    band,
                    &mut fw,
                )
            };
            let loc_same = unsafe {
                align_batch32_same_a_local_packed(&seq_a_shared, np, open, ext, band, &mut fw)
            };
            let rig_same =
                unsafe { rigid_shift_batch32_same_a_packed_b8(&seq_a_shared, np, &fw) };

            for k in 0..np {
                let ref_semi = align_scalar_semi_stats(
                    &seq_a_shared,
                    b_refs[k],
                    &tbl,
                    open,
                    ext,
                    band,
                    &mut sw,
                    &mut sops,
                );
                assert_eq!(
                    semi_same[k], ref_semi,
                    "same_a_semi mismatch case={case_idx} k={k} n={n} band={band}"
                );

                let ref_loc = align_scalar(
                    &seq_a_shared,
                    b_refs[k],
                    &tbl,
                    open,
                    ext,
                    band,
                    Mode::Local,
                    &mut sw,
                    &mut sops,
                );
                assert_eq!(
                    loc_same[k].score, ref_loc.score,
                    "same_a_local score mismatch case={case_idx} k={k}"
                );
                assert_eq!(
                    loc_same[k].i0, ref_loc.i0,
                    "same_a_local i0 mismatch case={case_idx} k={k}"
                );
                assert_eq!(
                    loc_same[k].j0, ref_loc.j0,
                    "same_a_local j0 mismatch case={case_idx} k={k}"
                );

                // rigid_shift reference (band=8)
                let ug = score_overlap_fast(&seq_a_shared, b_refs[k], &tbl);
                let mut best_sc = ug;
                let mut best_k = 0i32;
                let bmax = 8usize.min(n.saturating_sub(1)) as i32;
                for d in 1..(bmax + 1) {
                    let du = d as usize;
                    let len = n - du;
                    let sp = score_overlap_fast(&seq_a_shared[..len], &b_refs[k][du..], &tbl);
                    let sn = score_overlap_fast(&seq_a_shared[du..], &b_refs[k][..len], &tbl);
                    if sp > best_sc && sp >= sn {
                        best_sc = sp;
                        best_k = d;
                    } else if sn > best_sc {
                        best_sc = sn;
                        best_k = -d;
                    }
                }
                assert_eq!(
                    rig_same[k],
                    RigidRes {
                        ug,
                        best_sc,
                        best_k
                    },
                    "rigid_b8 mismatch case={case_idx} k={k} n={n}"
                );
            }

            // 2. var_a_semi, var_a_semi_ops, var_a_local, rigid_var_b8
            let mut open_arr = [open as i16; 32];
            let mut ext_arr = [ext as i16; 32];
            for k in 0..32 {
                if k % 2 == 1 {
                    open_arr[k] = 8;
                    ext_arr[k] = 2;
                } else {
                    open_arr[k] = 3;
                    ext_arr[k] = 1;
                }
            }
            pack_seqs32(&a_refs, n, &mut fw.a_packed);
            pack_seqs32(&b_refs, n, &mut fw.b_packed);
            let semi_var = unsafe {
                align_batch32_var_a_semi::<true, true, false>(
                    &a_refs, &b_refs, &open_arr, &ext_arr, band, &mut fw,
                )
            };
            let mut bops = vec![Vec::new(); np];
            let semi_ops = unsafe {
                align_batch32_var_a_semi_ops::<false>(
                    &a_refs, &b_refs, open, ext, band, &mut fw, &mut bops,
                )
            };
            let loc_var = unsafe {
                align_batch32_var_a_local::<false>(&a_refs, &b_refs, open, ext, band, &mut fw)
            };
            let rig_var = unsafe { rigid_shift_batch32_var_a_packed_b8(n, np, &fw) };
            for k in 0..np {
                let ref_sv = align_scalar_semi_stats(
                    a_refs[k],
                    b_refs[k],
                    &tbl,
                    open_arr[k] as i32,
                    ext_arr[k] as i32,
                    band,
                    &mut sw,
                    &mut sops,
                );
                assert_eq!(
                    semi_var[k], ref_sv,
                    "var_a_semi mismatch case={case_idx} k={k} n={n} band={band}"
                );

                let ref_so = align_scalar(
                    a_refs[k],
                    b_refs[k],
                    &tbl,
                    open,
                    ext,
                    band,
                    Mode::Semi,
                    &mut sw,
                    &mut sops,
                );
                assert_eq!(
                    semi_ops[k], ref_so,
                    "var_a_semi_ops aln mismatch case={case_idx} k={k}"
                );
                assert_eq!(
                    bops[k], sops,
                    "var_a_semi_ops ops mismatch case={case_idx} k={k}"
                );

                let ref_lv = align_scalar(
                    a_refs[k],
                    b_refs[k],
                    &tbl,
                    open,
                    ext,
                    band,
                    Mode::Local,
                    &mut sw,
                    &mut sops,
                );
                assert_eq!(loc_var[k].score, ref_lv.score, "var_a_local score mismatch");
                assert_eq!(loc_var[k].i0, ref_lv.i0, "var_a_local i0 mismatch");
                assert_eq!(loc_var[k].j0, ref_lv.j0, "var_a_local j0 mismatch");

                let ug = score_overlap_fast(a_refs[k], b_refs[k], &tbl);
                let mut best_sc = ug;
                let mut best_k = 0i32;
                let bmax = 8usize.min(n.saturating_sub(1)) as i32;
                for d in 1..(bmax + 1) {
                    let du = d as usize;
                    let len = n - du;
                    let sp = score_overlap_fast(&a_refs[k][..len], &b_refs[k][du..], &tbl);
                    let sn = score_overlap_fast(&a_refs[k][du..], &b_refs[k][..len], &tbl);
                    if sp > best_sc && sp >= sn {
                        best_sc = sp;
                        best_k = d;
                    } else if sn > best_sc {
                        best_sc = sn;
                        best_k = -d;
                    }
                }
                assert_eq!(
                    rig_var[k],
                    RigidRes {
                        ug,
                        best_sc,
                        best_k
                    },
                    "rigid_var_b8 mismatch case={case_idx} k={k} n={n}"
                );
            }
        }
    }
}
