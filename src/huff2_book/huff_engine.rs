//! 空间家谱树（22 格盘口霍夫曼树）核心建树、AVX-512 向量化与高速统计引擎。
//! 严守规范：栈上定长数组零堆分配建树、确定性破平局、全文件禁用闭区间 `..=`。

use crate::features_core::{f32_sort_key, generate_feature_names};

pub const N_DIMS: usize = 4; // 0: S22, 1: S20, 2: S12, 3: S11_pair
pub const N_PARAMS: usize = 3; // 0: W_vol, 1: W_amt, 2: W_decay
pub const N_LAGS: usize = 3; // 0: k1(3s), 1: k5(15s), 2: k20(60s)
pub const LAG_STEPS: [usize; N_LAGS] = [1, 5, 20];
pub const LAG_MAX_GAP_SEC: [u32; N_LAGS] = [12, 30, 90];

/// 基础特征列数（不含 `__zscore` 和 `__cs_res` 横截面变换）：
/// 4,851(全天11统计量) + 4,524(11切片+4温差) + 906(1位代号统治率与游程) + 1,152(冠军易主与静水暗流) + 1,701(5分钟聚合面板) = 13,134。
pub const N_BASE: usize = 13_134;

pub const DIM_NAMES: [&str; N_DIMS] = ["S22", "S20", "S12", "S11_pair"];
pub const PARAM_NAMES: [&str; N_PARAMS] = ["W_vol", "W_amt", "W_decay"];
pub const LAG_SUFFIX: [&str; N_LAGS] = ["k1", "k5", "k20"];

/// 11 个子时段与条件盘面切片（不含 `all`，`all` 单独走全套 11 统计量）
pub const N_SUB_SLICES: usize = 11;
pub const SUB_SLICE_NAMES: [&str; N_SUB_SLICES] = [
    "open30m",
    "late_am",
    "early_pm",
    "midday",
    "tail30m",
    "wide_spr",
    "tight_spr",
    "shock_trd",
    "quiet_zero",
    "up_tick",
    "dn_tick",
];

/// 事件与统治率覆盖的 12 个切片（`all` + 11 个子切片）
pub const N_ALL_SLICES: usize = 12;
pub const ALL_SLICE_NAMES: [&str; N_ALL_SLICES] = [
    "all",
    "open30m",
    "late_am",
    "early_pm",
    "midday",
    "tail30m",
    "wide_spr",
    "tight_spr",
    "shock_trd",
    "quiet_zero",
    "up_tick",
    "dn_tick",
];

/// 逻辑 C 事件率覆盖的 8 个核心切片
pub const N_FLIP_EVENT_SLICES: usize = 8;
pub const FLIP_EVENT_SLICE_IDX: [usize; N_FLIP_EVENT_SLICES] = [0, 1, 2, 3, 4, 5, 7, 9]; // all, open30m..tail30m, tight_spr, quiet_zero

/// 距离市价的空间档位指数衰减表 exp(-0.25 * k)，k=0..10 为第1..10档，k=10 (idx 10) 为十档外暗盘 exp(-2.75)
pub const DECAY_WEIGHTS_11: [f64; 11] = [
    1.0,
    0.7788007830714049, // exp(-0.25)
    0.6065306597126334, // exp(-0.50)
    0.4723665527410147, // exp(-0.75)
    0.36787944117144233, // exp(-1.00)
    0.2865047968601901, // exp(-1.25)
    0.22313016014842982, // exp(-1.50)
    0.17377394345044514, // exp(-1.75)
    0.1353352832366127, // exp(-2.00)
    0.10539922456186433, // exp(-2.25)
    0.06392786120670757, // exp(-2.75) 隐藏档
];

/// 紧凑单帧快照（192 字节，正好 3 条缓存行；Pass 1 流式解析直写 Slab，避免二次磁盘 I/O）
/// `slice_bits` 位定义：
///   - bits 0..12: ALL_SLICE_NAMES[0..12]
///   - bit 12: break_chain
///   - bit 13: is_afternoon
#[allow(dead_code)]
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CompactFrame {
    pub vols22: [f32; 22], // [bid_1..10, bid_hid, ask_1..10, ask_hid]
    pub amts22: [f32; 22],
    pub last_prc: f32,
    pub tot_vol_sum: f32,
    pub raw_sec: u16,
    pub slice_bits: u16,
    pub bar_idx: u8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<CompactFrame>() == 192);

/// 16 点最近格点 `1 / (1 + i/16)` 与 `log2(1 + i/16)` 查表（256 字节 = 2 个 ZMM 寄存器，支持 AVX-512 `vpermi2pd` 零内存 gather 8 路向量计算）
const LOG2_INV_C16: [f64; 16] = [
    1.0,
    0.9411764705882353,
    0.8888888888888888,
    0.8421052631578947,
    0.8,
    0.7619047619047619,
    0.7272727272727273,
    0.6956521739130435,
    0.6666666666666666,
    0.64,
    0.6153846153846154,
    0.5925925925925926,
    0.5714285714285714,
    0.5517241379310345,
    0.5333333333333333,
    0.5161290322580645,
];

const LOG2_C16: [f64; 16] = [
    0.0,
    0.0874628412503394,
    0.16992500144231237,
    0.2479275134435855,
    0.32192809488736235,
    0.3923174227787603,
    0.45943161863729726,
    0.5235619560570128,
    0.5849625007211562,
    0.6438561897747247,
    0.7004397181410922,
    0.7548875021634686,
    0.8073549220576041,
    0.8579809951275721,
    0.9068905956085185,
    0.9541963103868752,
];

const LOG2_P1: f64 = 1.4426950408889634;
const LOG2_P2: f64 = -0.7213475204444817;
const LOG2_P3: f64 = 0.4808983469629878;
const LOG2_P4: f64 = -0.36067376022224085;
const LOG2_P5: f64 = 0.28853900817779266;
const LOG2_P6: f64 = -0.2404491734814939;
const LOG2_P7: f64 = 0.2060992915555662;
const LOG2_P8: f64 = -0.18033688011112042;
const LOG2_P9: f64 = 0.1602994489876626;
const LOG2_P10: f64 = -0.14426950408889633;

/// 标量精确 `log2(x)`（16 点查表 + 10 次 Estrin 多项式，`|r| <= 1/32`，误差 <= 0.5 ULP）
#[inline(always)]
fn fast_log2_pos_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let adj = bits.wrapping_add(1u64 << 47);
    let e_int = (adj >> 52) as i64 - 1023;
    let idx = ((adj >> 48) & 15) as usize;
    let m = f64::from_bits(bits.wrapping_sub((e_int as u64).wrapping_shl(52)));
    let r = m.mul_add(LOG2_INV_C16[idx], -1.0);
    let r2 = r * r;
    let r4 = r2 * r2;
    let p89 = r.mul_add(LOG2_P9, LOG2_P8);
    let p67 = r.mul_add(LOG2_P7, LOG2_P6);
    let p45 = r.mul_add(LOG2_P5, LOG2_P4);
    let p23 = r.mul_add(LOG2_P3, LOG2_P2);
    let p6a = r2.mul_add(r2.mul_add(LOG2_P10, p89), p67);
    let p25 = r2.mul_add(p45, p23);
    let p2a = r4.mul_add(p6a, p25);
    let poly = r2.mul_add(p2a, r * LOG2_P1);
    ((e_int as f64) + LOG2_C16[idx]) + poly
}

/// AVX-512 `vpermi2pd` 8 路寄存器内查表批量 `log2(x)`（24 元素仅 ~5.8 ns，误差 <= 1 ULP）
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq",
    target_feature = "avx512vl"
))]
#[inline(always)]
unsafe fn log2_8_avx512(
    x: std::arch::x86_64::__m512d,
    inv0: std::arch::x86_64::__m512d,
    inv1: std::arch::x86_64::__m512d,
    lg0: std::arch::x86_64::__m512d,
    lg1: std::arch::x86_64::__m512d,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let bits = _mm512_castpd_si512(x);
    let adj = _mm512_add_epi64(bits, _mm512_set1_epi64(1i64 << 47));
    let e_int = _mm512_sub_epi64(_mm512_srli_epi64(adj, 52), _mm512_set1_epi64(1023));
    let idx = _mm512_and_si512(_mm512_srli_epi64(adj, 48), _mm512_set1_epi64(15));
    let m_bits = _mm512_sub_epi64(bits, _mm512_slli_epi64(e_int, 52));
    let m = _mm512_castsi512_pd(m_bits);

    let inv_c = _mm512_permutex2var_pd(inv0, idx, inv1);
    let log_c = _mm512_permutex2var_pd(lg0, idx, lg1);
    let r = _mm512_fmsub_pd(m, inv_c, _mm512_set1_pd(1.0));

    let r2 = _mm512_mul_pd(r, r);
    let r4 = _mm512_mul_pd(r2, r2);
    let p89 = _mm512_fmadd_pd(r, _mm512_set1_pd(LOG2_P9), _mm512_set1_pd(LOG2_P8));
    let p67 = _mm512_fmadd_pd(r, _mm512_set1_pd(LOG2_P7), _mm512_set1_pd(LOG2_P6));
    let p45 = _mm512_fmadd_pd(r, _mm512_set1_pd(LOG2_P5), _mm512_set1_pd(LOG2_P4));
    let p23 = _mm512_fmadd_pd(r, _mm512_set1_pd(LOG2_P3), _mm512_set1_pd(LOG2_P2));
    let p8a = _mm512_fmadd_pd(r2, _mm512_set1_pd(LOG2_P10), p89);
    let p6a = _mm512_fmadd_pd(r2, p8a, p67);
    let p25 = _mm512_fmadd_pd(r2, p45, p23);
    let p2a = _mm512_fmadd_pd(r4, p6a, p25);
    let poly = _mm512_fmadd_pd(r2, p2a, _mm512_mul_pd(r, _mm512_set1_pd(LOG2_P1)));

    let ef = _mm512_cvtepi64_pd(e_int);
    _mm512_add_pd(_mm512_add_pd(ef, log_c), poly)
}

#[inline(never)]
fn fast_log2_batch_f64(inp: &[f64; 24], out: &mut [f64; 24], m: usize) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let inv0 = _mm512_loadu_pd(LOG2_INV_C16.as_ptr());
        let inv1 = _mm512_loadu_pd(LOG2_INV_C16.as_ptr().add(8));
        let lg0 = _mm512_loadu_pd(LOG2_C16.as_ptr());
        let lg1 = _mm512_loadu_pd(LOG2_C16.as_ptr().add(8));
        let v0 = log2_8_avx512(_mm512_loadu_pd(inp.as_ptr()), inv0, inv1, lg0, lg1);
        let v1 = log2_8_avx512(_mm512_loadu_pd(inp.as_ptr().add(8)), inv0, inv1, lg0, lg1);
        _mm512_storeu_pd(out.as_mut_ptr(), v0);
        _mm512_storeu_pd(out.as_mut_ptr().add(8), v1);
        if m > 16 {
            let v2 = log2_8_avx512(_mm512_loadu_pd(inp.as_ptr().add(16)), inv0, inv1, lg0, lg1);
            _mm512_storeu_pd(out.as_mut_ptr().add(16), v2);
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl"
    )))]
    {
        for i in 0..m {
            out[i] = fast_log2_pos_f64(inp[i]);
        }
    }
}

#[inline(always)]
fn pair_lt(w1: f64, m1: u16, w2: f64, m2: u16) -> bool {
    (w1 < w2) | ((w1 == w2) & (m1 < m2))
}

#[cold]
#[inline(never)]
fn fix_q1_ties(qw: &mut [f64; 24], qm: &mut [u16; 24], m: usize) {
    for i in 1..m {
        let cw = qw[i];
        let cm = qm[i];
        let mut j = i;
        while j > 0 && pair_lt(cw, cm, qw[j - 1], qm[j - 1]) {
            qw[j] = qw[j - 1];
            qm[j] = qm[j - 1];
            j -= 1;
        }
        qw[j] = cw;
        qm[j] = cm;
    }
}

#[cold]
#[inline(never)]
fn fix_q2_order(qw: &mut [f64; 24], qm: &mut [u16; 24], mut pos: usize, h2: usize) {
    while pos > h2 && pair_lt(qw[pos], qm[pos], qw[pos - 1], qm[pos - 1]) {
        qw.swap(pos, pos - 1);
        qm.swap(pos, pos - 1);
        pos -= 1;
    }
}

/// 最优 11 元素排序网络（35 比较器，深度 8），支持 AVX-512 6 路垂直并行无分支排序
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
const NET11: [(usize, usize); 35] = [
    (0, 9),
    (1, 6),
    (2, 4),
    (3, 7),
    (5, 8),
    (0, 1),
    (3, 5),
    (4, 10),
    (6, 9),
    (7, 8),
    (1, 3),
    (2, 5),
    (4, 7),
    (8, 10),
    (0, 4),
    (1, 2),
    (3, 7),
    (5, 9),
    (6, 8),
    (0, 1),
    (2, 6),
    (4, 5),
    (7, 8),
    (9, 10),
    (2, 4),
    (3, 6),
    (5, 7),
    (8, 9),
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (2, 3),
    (4, 5),
    (6, 7),
];

/// AVX-512 6 路垂直 `u64` 排序网络：70 条 `vpminuq`/`vpmaxuq` 指令一次性完成全帧 6 组 11 元素排序（零分支预测失误）
/// `#[inline(never)]` 防止 LLVM 看到前 4 车道低位宽而拆分 512 位 `vpminuq` 为标量/128 位混合掩码
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(never)]
unsafe fn sort6x11_avx512(rows: &mut [[u64; 8]; 11], out: &mut [[u64; 12]; 6]) {
    use std::arch::x86_64::*;
    let mut z: [__m512i; 11] = [
        _mm512_loadu_si512(rows[0].as_ptr() as *const _),
        _mm512_loadu_si512(rows[1].as_ptr() as *const _),
        _mm512_loadu_si512(rows[2].as_ptr() as *const _),
        _mm512_loadu_si512(rows[3].as_ptr() as *const _),
        _mm512_loadu_si512(rows[4].as_ptr() as *const _),
        _mm512_loadu_si512(rows[5].as_ptr() as *const _),
        _mm512_loadu_si512(rows[6].as_ptr() as *const _),
        _mm512_loadu_si512(rows[7].as_ptr() as *const _),
        _mm512_loadu_si512(rows[8].as_ptr() as *const _),
        _mm512_loadu_si512(rows[9].as_ptr() as *const _),
        _mm512_loadu_si512(rows[10].as_ptr() as *const _),
    ];
    for &(i, j) in &NET11 {
        let a = z[i];
        let b = z[j];
        z[i] = _mm512_min_epu64(a, b);
        z[j] = _mm512_max_epu64(a, b);
    }
    for k in 0..11 {
        _mm512_storeu_si512(rows[k].as_mut_ptr() as *mut _, z[k]);
        out[0][k] = rows[k][0];
        out[1][k] = rows[k][1];
        out[2][k] = rows[k][2];
        out[3][k] = rows[k][3];
        out[4][k] = rows[k][4];
        out[5][k] = rows[k][5];
    }
    for l in 0..6 {
        out[l][11] = u64::MAX;
    }
}

/// 11 元素插入排序（非 AVX-512 平台回退）
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
fn sort_order_11(w: &[f64]) -> [u8; 11] {
    let mut ord = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let mut vals = [0.0f64; 11];
    for i in 0..11 {
        vals[i] = w[i];
    }
    for i in 1..11 {
        let cv = vals[i];
        let ci = ord[i];
        let mut j = i;
        while j > 0 && cv < vals[j - 1] {
            vals[j] = vals[j - 1];
            ord[j] = ord[j - 1];
            j -= 1;
        }
        vals[j] = cv;
        ord[j] = ci;
    }
    ord
}

/// 线性 2 路归并（非 AVX-512 平台回退）
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
fn merge_order_11_11(w22: &[f64; 22], ord_b: &[u8; 11], ord_a: &[u8; 11]) -> [u8; 22] {
    let mut out = [0u8; 22];
    let mut ib = 0usize;
    let mut ia = 0usize;
    let mut wb = unsafe { *w22.get_unchecked(*ord_b.get_unchecked(0) as usize) };
    let mut wa = unsafe { *w22.get_unchecked(11 + *ord_a.get_unchecked(0) as usize) };
    for k in 0..22 {
        if ia >= 11 || (ib < 11 && wb <= wa) {
            unsafe {
                *out.get_unchecked_mut(k) = *ord_b.get_unchecked(ib);
            }
            ib += 1;
            if ib < 11 {
                wb = unsafe { *w22.get_unchecked(*ord_b.get_unchecked(ib) as usize) };
            }
        } else {
            unsafe {
                *out.get_unchecked_mut(k) = 11 + *ord_a.get_unchecked(ia);
            }
            ia += 1;
            if ia < 11 {
                wa = unsafe { *w22.get_unchecked(11 + *ord_a.get_unchecked(ia) as usize) };
            }
        }
    }
    out
}

/// 单棵霍夫曼树输出（最大 22 叶子，供 `BenchTrees` 构建使用）
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct SingleTreeOut {
    pub m: usize,
    pub probs: [f64; 22],
    pub lens: [u8; 22],
    pub l_max: u8,
    pub l_min: u8,
    pub champ: u8,
    pub l_bar: f64,
    pub shannon: f64,
    pub l_std: f64,
    pub l_skew: f64,
    pub log2_p0: f64,
    pub log2_ph: f64,
}

/// S11_pair 单侧紧凑中间输出（仅 160 字节，避免完整 `SingleTreeOut` 拷贝）
#[derive(Clone, Copy)]
struct Side11Out {
    probs: [f64; 11],
    lens: [u8; 11],
    l_max: u8,
    l_min: u8,
    champ: u8,
    l_bar: f64,
    shannon: f64,
    l_std: f64,
    l_skew: f64,
    log2_p0: f64,
}

impl Side11Out {
    const fn zeroed() -> Self {
        Self {
            probs: [0.0; 11],
            lens: [0; 11],
            l_max: 0,
            l_min: 0,
            champ: 0,
            l_bar: 0.0,
            shannon: 0.0,
            l_std: 0.0,
            l_skew: 0.0,
            log2_p0: 0.0,
        }
    }
}

/// 统一非泛型 3 路交错霍夫曼建树直写 `out: &mut [UnifiedTreeState; 3]`（供 S22/S20/S12 共用）：
/// - 单一紧凑代码体（~2 KB 常驻 L1i/OpCache，彻底消除 4 份泛型展开 33 KB 膨胀）
/// - 零 `SingleTreeOut`/`Option` 中间拷贝与 `memcpy`
/// - AVX-512 `vpermi2pd` 8 路寄存器内查表 `log2`（~5.8 ns/24 元素）
/// - 零热路径越界检查（`get_unchecked` + `debug_assert`）
#[inline(never)]
fn build_huff_3way_joint_into(
    m: usize,
    h: usize,
    w_arr: [&[f64]; 3],
    ord_arr: [&[u8]; 3],
    out: &mut [UnifiedTreeState; 3],
) -> u8 {
    debug_assert!(m >= 3 && m <= 22 && h <= m);
    const EPS: f64 = 1e-12;
    let mf = m as f64;
    let inv_denom = 1.0 / (1.0 + mf * EPS);

    let mut valid_mask = 0u8;
    let mut log2s = [[0.0f64; 24]; 3];
    let mut q1_w = [[f64::INFINITY; 24]; 3];
    let mut q1_m = [[0xffffu16; 24]; 3];

    for t in 0..3 {
        let rw = w_arr[t];
        debug_assert!(rw.len() >= m && ord_arr[t].len() >= m);
        let mut raw_sum = 0.0f64;
        for i in 0..m {
            raw_sum += unsafe { *rw.get_unchecked(i) };
        }
        if raw_sum <= 0.0 {
            let unif = 1.0 / mf;
            for i in 0..m {
                unsafe {
                    *q1_w[t].get_unchecked_mut(i) = unif;
                    *q1_m[t].get_unchecked_mut(i) = ((i as u16) << 8) | (i as u16);
                }
            }
            continue;
        }
        valid_mask |= 1u8 << t;
        let inv_raw = 1.0 / raw_sum;
        let mut p_pad = [1.0f64; 24];
        let dst_p = &mut out[t].probs;
        for i in 0..m {
            let p = (unsafe { *rw.get_unchecked(i) } * inv_raw + EPS) * inv_denom;
            unsafe {
                *p_pad.get_unchecked_mut(i) = p;
                *dst_p.get_unchecked_mut(i) = p;
            }
        }
        fast_log2_batch_f64(&p_pad, &mut log2s[t], m);

        let ord = ord_arr[t];
        for k in 0..m {
            let sym = unsafe { *ord.get_unchecked(k) } as usize;
            unsafe {
                *q1_w[t].get_unchecked_mut(k) = *p_pad.get_unchecked(sym);
                *q1_m[t].get_unchecked_mut(k) = ((sym as u16) << 8) | (sym as u16);
            }
        }
        for k in 1..m {
            let cur_w = unsafe { *q1_w[t].get_unchecked(k) };
            let prv_w = unsafe { *q1_w[t].get_unchecked(k - 1) };
            if cur_w <= prv_w
                && pair_lt(
                    cur_w,
                    unsafe { *q1_m[t].get_unchecked(k) },
                    prv_w,
                    unsafe { *q1_m[t].get_unchecked(k - 1) },
                )
            {
                fix_q1_ties(&mut q1_w[t], &mut q1_m[t], m);
                break;
            }
        }
    }

    let mut q2_w = [[f64::INFINITY; 24]; 3];
    let mut q2_m = [[0xffffu16; 24]; 3];
    let mut lc = [[0u8; 22]; 3];
    let mut rc = [[0u8; 22]; 3];
    let mut h1 = [0usize; 3];
    let mut h2 = [0usize; 3];

    let n_merges = m - 1;
    for step in 0..n_merges {
        let u = (m + step) as u16;
        for t in 0..3 {
            let i1 = h1[t];
            let i2 = h2[t];
            let (q1a_w, q1a_m, q1b_w, q1b_m, q2a_w, q2a_m, q2b_w, q2b_m) = unsafe {
                (
                    *q1_w[t].get_unchecked(i1),
                    *q1_m[t].get_unchecked(i1),
                    *q1_w[t].get_unchecked(i1 + 1),
                    *q1_m[t].get_unchecked(i1 + 1),
                    *q2_w[t].get_unchecked(i2),
                    *q2_m[t].get_unchecked(i2),
                    *q2_w[t].get_unchecked(i2 + 1),
                    *q2_m[t].get_unchecked(i2 + 1),
                )
            };

            let both_q1 = pair_lt(q1b_w, q1b_m, q2a_w, q2a_m);
            let both_q2 = pair_lt(q2b_w, q2b_m, q1a_w, q1a_m);

            let wa = if both_q2 { q2a_w } else { q1a_w };
            let ma = if both_q2 { q2a_m } else { q1a_m };
            let wb = if both_q1 {
                q1b_w
            } else if both_q2 {
                q2b_w
            } else {
                q2a_w
            };
            let mb = if both_q1 {
                q1b_m
            } else if both_q2 {
                q2b_m
            } else {
                q2a_m
            };
            let mixed = (!both_q1) & (!both_q2);
            let nh1 = i1 + ((both_q1 as usize) << 1) + (mixed as usize);
            let nh2 = i2 + ((both_q2 as usize) << 1) + (mixed as usize);
            h1[t] = nh1;
            h2[t] = nh2;

            let mw = wa + wb;
            let mm = ((ma & 0xff00).min(mb & 0xff00)) | u;
            unsafe {
                *lc[t].get_unchecked_mut(step) = (ma & 0xff) as u8;
                *rc[t].get_unchecked_mut(step) = (mb & 0xff) as u8;
                *q2_w[t].get_unchecked_mut(step) = mw;
                *q2_m[t].get_unchecked_mut(step) = mm;
            }
            if step > nh2 && mw <= unsafe { *q2_w[t].get_unchecked(step - 1) } {
                fix_q2_order(&mut q2_w[t], &mut q2_m[t], step, nh2);
            }
        }
    }

    let inv_m = 1.0 / mf;
    let inv_m1 = 1.0 / (mf - 1.0);
    let k3_scale = mf / ((mf - 1.0) * (mf - 2.0));

    for t in 0..3 {
        if (valid_mask & (1u8 << t)) == 0 {
            continue;
        }
        let mut depth = [0u8; 44];
        unsafe {
            *depth.get_unchecked_mut(2 * m - 2) = 0;
            for rstep in 0..n_merges {
                let step = (n_merges - 1) - rstep;
                let du = *depth.get_unchecked(m + step) + 1;
                *depth.get_unchecked_mut(*lc[t].get_unchecked(step) as usize) = du;
                *depth.get_unchecked_mut(*rc[t].get_unchecked(step) as usize) = du;
            }
        }

        let st = &mut out[t];
        let mut max_b = 0u8;
        let mut max_a = 0u8;
        let mut l_min = u8::MAX;
        let mut champ = 0u8;
        let mut champ_len = u8::MAX;
        let mut champ_prob = -1.0f64;
        let mut l_bar = 0.0f64;
        let mut shannon = 0.0f64;
        let mut sum_l = 0u32;

        for i in 0..h {
            let li = unsafe { *depth.get_unchecked(i) };
            unsafe { *st.lens.get_unchecked_mut(i) = li };
            if li > max_b {
                max_b = li;
            }
            if li < l_min {
                l_min = li;
            }
            let pi = unsafe { *st.probs.get_unchecked(i) };
            if li < champ_len || (li == champ_len && pi > champ_prob) {
                champ_len = li;
                champ_prob = pi;
                champ = i as u8;
            }
            l_bar += pi * (li as f64);
            shannon -= pi * unsafe { *log2s[t].get_unchecked(i) };
            sum_l += li as u32;
        }
        for i in h..m {
            let li = unsafe { *depth.get_unchecked(i) };
            unsafe { *st.lens.get_unchecked_mut(i) = li };
            if li > max_a {
                max_a = li;
            }
            if li < l_min {
                l_min = li;
            }
            let pi = unsafe { *st.probs.get_unchecked(i) };
            if li < champ_len || (li == champ_len && pi > champ_prob) {
                champ_len = li;
                champ_prob = pi;
                champ = i as u8;
            }
            l_bar += pi * (li as f64);
            shannon -= pi * unsafe { *log2s[t].get_unchecked(i) };
            sum_l += li as u32;
        }
        let l_max = max_b.max(max_a);

        let mean_l = (sum_l as f64) * inv_m;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        for i in 0..m {
            let d = (unsafe { *st.lens.get_unchecked(i) } as f64) - mean_l;
            let d2 = d * d;
            s2 += d2;
            s3 += d2 * d;
        }
        let var_l = s2 * inv_m1;
        let l_std = var_l.sqrt();
        let l_skew = if var_l > 1e-24 {
            (s3 * k3_scale) / (var_l * l_std)
        } else {
            0.0
        };

        st.n_slots = m;
        st.half = h;
        st.log2_pb1 = unsafe { *log2s[t].get_unchecked(0) };
        st.log2_pa1 = unsafe { *log2s[t].get_unchecked(h) };
        st.l_max = l_max as f64;
        st.l_min = l_min as f64;
        st.l_span = (l_max - l_min) as f64;
        st.l_std = l_std;
        st.l_skew = l_skew;
        st.l_bar = l_bar;
        st.redund = l_bar - shannon;
        st.side_dmax_diff = (max_b as f64) - (max_a as f64);
        st.champ_bid_or_all = champ;
        st.champ_ask = champ;
        st.is_pair = false;
    }

    valid_mask
}

/// 紧凑 11 叶 3 路交错建树（供 `S11_pair` 买卖独立双树复用）
#[inline(never)]
fn build_huff_3way_side11(
    w_arr: [&[f64]; 3],
    ord_arr: [&[u8; 11]; 3],
    out: &mut [Side11Out; 3],
) -> u8 {
    const M: usize = 11;
    const N_MERGES: usize = 10;
    const EPS: f64 = 1e-12;
    const INV_DENOM: f64 = 1.0 / (1.0 + 11.0 * EPS);
    const INV_M: f64 = 1.0 / 11.0;
    const INV_M1: f64 = 1.0 / 10.0;
    const K3_SCALE: f64 = 11.0 / (10.0 * 9.0);

    let mut valid_mask = 0u8;
    let mut log2s = [[0.0f64; 24]; 3];
    let mut q1_w = [[f64::INFINITY; 24]; 3];
    let mut q1_m = [[0xffffu16; 24]; 3];

    for t in 0..3 {
        let rw = w_arr[t];
        debug_assert!(rw.len() >= M);
        let mut raw_sum = 0.0f64;
        for i in 0..M {
            raw_sum += unsafe { *rw.get_unchecked(i) };
        }
        if raw_sum <= 0.0 {
            for i in 0..M {
                unsafe {
                    *q1_w[t].get_unchecked_mut(i) = INV_M;
                    *q1_m[t].get_unchecked_mut(i) = ((i as u16) << 8) | (i as u16);
                }
            }
            continue;
        }
        valid_mask |= 1u8 << t;
        let inv_raw = 1.0 / raw_sum;
        let mut p_pad = [1.0f64; 24];
        for i in 0..M {
            let p = (unsafe { *rw.get_unchecked(i) } * inv_raw + EPS) * INV_DENOM;
            unsafe {
                *p_pad.get_unchecked_mut(i) = p;
                *out[t].probs.get_unchecked_mut(i) = p;
            }
        }
        fast_log2_batch_f64(&p_pad, &mut log2s[t], M);

        let ord = ord_arr[t];
        for k in 0..M {
            let sym = ord[k] as usize;
            unsafe {
                *q1_w[t].get_unchecked_mut(k) = *p_pad.get_unchecked(sym);
                *q1_m[t].get_unchecked_mut(k) = ((sym as u16) << 8) | (sym as u16);
            }
        }
        for k in 1..M {
            let cur_w = q1_w[t][k];
            let prv_w = q1_w[t][k - 1];
            if cur_w <= prv_w && pair_lt(cur_w, q1_m[t][k], prv_w, q1_m[t][k - 1]) {
                fix_q1_ties(&mut q1_w[t], &mut q1_m[t], M);
                break;
            }
        }
    }

    let mut q2_w = [[f64::INFINITY; 24]; 3];
    let mut q2_m = [[0xffffu16; 24]; 3];
    let mut lc = [[0u8; 10]; 3];
    let mut rc = [[0u8; 10]; 3];
    let mut h1 = [0usize; 3];
    let mut h2 = [0usize; 3];

    for step in 0..N_MERGES {
        let u = (M + step) as u16;
        for t in 0..3 {
            let i1 = h1[t];
            let i2 = h2[t];
            let (q1a_w, q1a_m, q1b_w, q1b_m, q2a_w, q2a_m, q2b_w, q2b_m) = unsafe {
                (
                    *q1_w[t].get_unchecked(i1),
                    *q1_m[t].get_unchecked(i1),
                    *q1_w[t].get_unchecked(i1 + 1),
                    *q1_m[t].get_unchecked(i1 + 1),
                    *q2_w[t].get_unchecked(i2),
                    *q2_m[t].get_unchecked(i2),
                    *q2_w[t].get_unchecked(i2 + 1),
                    *q2_m[t].get_unchecked(i2 + 1),
                )
            };

            let both_q1 = pair_lt(q1b_w, q1b_m, q2a_w, q2a_m);
            let both_q2 = pair_lt(q2b_w, q2b_m, q1a_w, q1a_m);

            let wa = if both_q2 { q2a_w } else { q1a_w };
            let ma = if both_q2 { q2a_m } else { q1a_m };
            let wb = if both_q1 {
                q1b_w
            } else if both_q2 {
                q2b_w
            } else {
                q2a_w
            };
            let mb = if both_q1 {
                q1b_m
            } else if both_q2 {
                q2b_m
            } else {
                q2a_m
            };
            let mixed = (!both_q1) & (!both_q2);
            let nh1 = i1 + ((both_q1 as usize) << 1) + (mixed as usize);
            let nh2 = i2 + ((both_q2 as usize) << 1) + (mixed as usize);
            h1[t] = nh1;
            h2[t] = nh2;

            let mw = wa + wb;
            let mm = ((ma & 0xff00).min(mb & 0xff00)) | u;
            unsafe {
                *lc[t].get_unchecked_mut(step) = (ma & 0xff) as u8;
                *rc[t].get_unchecked_mut(step) = (mb & 0xff) as u8;
                *q2_w[t].get_unchecked_mut(step) = mw;
                *q2_m[t].get_unchecked_mut(step) = mm;
            }
            if step > nh2 && mw <= unsafe { *q2_w[t].get_unchecked(step - 1) } {
                fix_q2_order(&mut q2_w[t], &mut q2_m[t], step, nh2);
            }
        }
    }

    for t in 0..3 {
        if (valid_mask & (1u8 << t)) == 0 {
            continue;
        }
        let mut depth = [0u8; 22];
        depth[20] = 0;
        for rstep in 0..N_MERGES {
            let step = (N_MERGES - 1) - rstep;
            let du = unsafe { *depth.get_unchecked(M + step) } + 1;
            unsafe {
                *depth.get_unchecked_mut(*lc[t].get_unchecked(step) as usize) = du;
                *depth.get_unchecked_mut(*rc[t].get_unchecked(step) as usize) = du;
            }
        }

        let s = &mut out[t];
        let mut l_max = 0u8;
        let mut l_min = u8::MAX;
        let mut champ = 0u8;
        let mut champ_len = u8::MAX;
        let mut champ_prob = -1.0f64;
        let mut l_bar = 0.0f64;
        let mut shannon = 0.0f64;
        let mut sum_l = 0u32;

        for i in 0..M {
            let li = depth[i];
            s.lens[i] = li;
            if li > l_max {
                l_max = li;
            }
            if li < l_min {
                l_min = li;
            }
            let pi = s.probs[i];
            if li < champ_len || (li == champ_len && pi > champ_prob) {
                champ_len = li;
                champ_prob = pi;
                champ = i as u8;
            }
            l_bar += pi * (li as f64);
            shannon -= pi * log2s[t][i];
            sum_l += li as u32;
        }
        let mean_l = (sum_l as f64) * INV_M;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        for i in 0..M {
            let d = (s.lens[i] as f64) - mean_l;
            let d2 = d * d;
            s2 += d2;
            s3 += d2 * d;
        }
        let var_l = s2 * INV_M1;
        let l_std = var_l.sqrt();
        let l_skew = if var_l > 1e-24 {
            (s3 * K3_SCALE) / (var_l * l_std)
        } else {
            0.0
        };

        s.l_max = l_max;
        s.l_min = l_min;
        s.champ = champ;
        s.l_bar = l_bar;
        s.shannon = shannon;
        s.l_std = l_std;
        s.l_skew = l_skew;
        s.log2_p0 = log2s[t][0];
    }

    valid_mask
}

/// 单帧 3 套权重（`W_vol`/`W_amt`/`W_decay`）共享预排序工作包（原位复用，零值返回拷贝，零 S12 重排）
pub(crate) struct FramePrep3P {
    pub w22: [[f64; 22]; 3],
    pub w20: [[f64; 20]; 3],
    pub w12: [[f64; 12]; 3],
    pub ord_b: [[u8; 11]; 3],
    pub ord_a: [[u8; 11]; 3],
    pub ord_22: [[u8; 22]; 3],
    pub ord_20: [[u8; 20]; 3],
    pub ord_12: [[u8; 12]; 3],
}

impl FramePrep3P {
    #[inline(never)]
    pub(crate) fn fill_from_frame(&mut self, f: &CompactFrame) {
        for i in 0..22 {
            let v = f.vols22[i] as f64;
            self.w22[0][i] = if v > 0.0 && v.is_finite() { v } else { 0.0 };
            let a = f.amts22[i] as f64;
            self.w22[1][i] = if a > 0.0 && a.is_finite() { a } else { 0.0 };
        }
        for k in 0..11 {
            let d = DECAY_WEIGHTS_11[k];
            self.w22[2][k] = self.w22[0][k] * d;
            self.w22[2][11 + k] = self.w22[0][11 + k] * d;
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            // AVX-512 6 路垂直排序网络一次完成全部 3 套权重买卖两侧 6×11 排序 + 3 路无分支 22 归并
            let mut rows = [[0u64; 8]; 11];
            for k in 0..11 {
                let kb = k as u64;
                let ka = (11 + k) as u64;
                let vb = f.vols22[k];
                let va = f.vols22[11 + k];
                let ab = f.amts22[k];
                let aa = f.amts22[11 + k];
                let vb_u = if vb > 0.0 && vb.is_finite() {
                    vb.to_bits() as u64
                } else {
                    0
                };
                let va_u = if va > 0.0 && va.is_finite() {
                    va.to_bits() as u64
                } else {
                    0
                };
                let ab_u = if ab > 0.0 && ab.is_finite() {
                    ab.to_bits() as u64
                } else {
                    0
                };
                let aa_u = if aa > 0.0 && aa.is_finite() {
                    aa.to_bits() as u64
                } else {
                    0
                };
                rows[k][0] = (vb_u << 8) | kb;
                rows[k][1] = (va_u << 8) | ka;
                rows[k][2] = (ab_u << 8) | kb;
                rows[k][3] = (aa_u << 8) | ka;
                rows[k][4] = (self.w22[2][k].to_bits() & !0x1Fu64) | kb;
                rows[k][5] = (self.w22[2][11 + k].to_bits() & !0x1Fu64) | ka;
            }
            let mut sorted = [[0u64; 12]; 6];
            unsafe {
                sort6x11_avx512(&mut rows, &mut sorted);
            }
            for p in 0..3 {
                let sb = &sorted[2 * p];
                let sa = &sorted[2 * p + 1];
                for k in 0..11 {
                    self.ord_b[p][k] = (sb[k] & 0x1f) as u8;
                    self.ord_a[p][k] = ((sa[k] & 0x1f) as u8) - 11;
                }
            }
            // 3 路交错哨兵无分支 22 元素归并
            let mut ib = [0usize; 3];
            let mut ia = [0usize; 3];
            for k in 0..22 {
                for p in 0..3 {
                    let kb = unsafe { *sorted[2 * p].get_unchecked(ib[p]) };
                    let ka = unsafe { *sorted[2 * p + 1].get_unchecked(ia[p]) };
                    let take_b = kb <= ka;
                    let pick = if take_b { kb } else { ka };
                    self.ord_22[p][k] = (pick & 0x1f) as u8;
                    ib[p] += take_b as usize;
                    ia[p] += (!take_b) as usize;
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            for p in 0..3 {
                let wp = &self.w22[p];
                self.ord_b[p] = sort_order_11(&wp[0..11]);
                self.ord_a[p] = sort_order_11(&wp[11..22]);
                self.ord_22[p] = merge_order_11_11(wp, &self.ord_b[p], &self.ord_a[p]);
            }
        }

        for p in 0..3 {
            let wp = &self.w22[p];
            for i in 0..10 {
                self.w20[p][i] = wp[i];
                self.w20[p][10 + i] = wp[11 + i];
            }
            for i in 0..5 {
                self.w12[p][i] = wp[i];
                self.w12[p][6 + i] = wp[11 + i];
            }
            let mut b_out5 = 0.0f64;
            let mut a_out5 = 0.0f64;
            for i in 5..11 {
                b_out5 += wp[i];
                a_out5 += wp[11 + i];
            }
            self.w12[p][5] = b_out5;
            self.w12[p][11] = a_out5;

            // 单趟从 `ord_22[p]` 同时过滤 `ord_20[p]` (20 个) 与 `ord_12[p]` 的 10 个内部元素，再仅插入 `5` 与 `11`
            let mut k20 = 0usize;
            let mut k12 = 0usize;
            for k in 0..22 {
                let sym = self.ord_22[p][k];
                if sym != 10 && sym != 21 {
                    unsafe {
                        *self.ord_20[p].get_unchecked_mut(k20) =
                            if sym > 10 { sym - 1 } else { sym };
                    }
                    k20 += 1;
                }
                if sym < 5 {
                    unsafe {
                        *self.ord_12[p].get_unchecked_mut(k12) = sym;
                    }
                    k12 += 1;
                } else if sym >= 11 && sym < 16 {
                    unsafe {
                        *self.ord_12[p].get_unchecked_mut(k12) = sym - 5;
                    }
                    k12 += 1;
                }
            }
            // 插入 idx = 5 (权重 b_out5)，按 (w, idx) 升序稳定破平局
            let w12p = &self.w12[p];
            let o12p = &mut self.ord_12[p];
            let mut j = 10usize;
            while j > 0 {
                let prev_idx = unsafe { *o12p.get_unchecked(j - 1) };
                let prev_w = unsafe { *w12p.get_unchecked(prev_idx as usize) };
                if b_out5 < prev_w || (b_out5 == prev_w && 5 < prev_idx) {
                    unsafe {
                        *o12p.get_unchecked_mut(j) = prev_idx;
                    }
                    j -= 1;
                } else {
                    break;
                }
            }
            unsafe {
                *o12p.get_unchecked_mut(j) = 5;
            }

            // 插入 idx = 11 (权重 a_out5)，11 大于所有其余下标故仅严格 `<` 前移
            let mut j2 = 11usize;
            while j2 > 0 {
                let prev_idx = unsafe { *o12p.get_unchecked(j2 - 1) };
                let prev_w = unsafe { *w12p.get_unchecked(prev_idx as usize) };
                if a_out5 < prev_w {
                    unsafe {
                        *o12p.get_unchecked_mut(j2) = prev_idx;
                    }
                    j2 -= 1;
                } else {
                    break;
                }
            }
            unsafe {
                *o12p.get_unchecked_mut(j2) = 11;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn build_dim0_into(&self, out: &mut [UnifiedTreeState; 3]) -> u8 {
        build_huff_3way_joint_into(
            22,
            11,
            [&self.w22[0], &self.w22[1], &self.w22[2]],
            [&self.ord_22[0], &self.ord_22[1], &self.ord_22[2]],
            out,
        )
    }

    #[inline(always)]
    pub(crate) fn build_dim1_into(&self, out: &mut [UnifiedTreeState; 3]) -> u8 {
        build_huff_3way_joint_into(
            20,
            10,
            [&self.w20[0], &self.w20[1], &self.w20[2]],
            [&self.ord_20[0], &self.ord_20[1], &self.ord_20[2]],
            out,
        )
    }

    #[inline(always)]
    pub(crate) fn build_dim2_into(&self, out: &mut [UnifiedTreeState; 3]) -> u8 {
        build_huff_3way_joint_into(
            12,
            6,
            [&self.w12[0], &self.w12[1], &self.w12[2]],
            [&self.ord_12[0], &self.ord_12[1], &self.ord_12[2]],
            out,
        )
    }

    #[inline(never)]
    pub(crate) fn build_dim3_into(&self, out: &mut [UnifiedTreeState; 3]) -> u8 {
        let mut tbs = [Side11Out::zeroed(); 3];
        let mut tas = [Side11Out::zeroed(); 3];
        let mb = build_huff_3way_side11(
            [&self.w22[0][0..11], &self.w22[1][0..11], &self.w22[2][0..11]],
            [&self.ord_b[0], &self.ord_b[1], &self.ord_b[2]],
            &mut tbs,
        );
        let ma = build_huff_3way_side11(
            [
                &self.w22[0][11..22],
                &self.w22[1][11..22],
                &self.w22[2][11..22],
            ],
            [&self.ord_a[0], &self.ord_a[1], &self.ord_a[2]],
            &mut tas,
        );
        let valid_mask = mb & ma;
        for p in 0..3 {
            if (valid_mask & (1u8 << p)) == 0 {
                continue;
            }
            let tb = &tbs[p];
            let ta = &tas[p];
            let st = &mut out[p];
            for i in 0..11 {
                st.probs[i] = 0.5 * tb.probs[i];
                st.probs[11 + i] = 0.5 * ta.probs[i];
                st.lens[i] = tb.lens[i];
                st.lens[11 + i] = ta.lens[i];
            }
            let l_max = 0.5 * ((tb.l_max as f64) + (ta.l_max as f64));
            let l_min = 0.5 * ((tb.l_min as f64) + (ta.l_min as f64));
            let l_bar = 0.5 * (tb.l_bar + ta.l_bar);
            let shannon = 0.5 * (tb.shannon + ta.shannon);
            st.n_slots = 22;
            st.half = 11;
            st.log2_pb1 = tb.log2_p0;
            st.log2_pa1 = ta.log2_p0;
            st.l_max = l_max;
            st.l_min = l_min;
            st.l_span = l_max - l_min;
            st.l_std = 0.5 * (tb.l_std + ta.l_std);
            st.l_skew = 0.5 * (tb.l_skew + ta.l_skew);
            st.l_bar = l_bar;
            st.redund = l_bar - shannon;
            st.side_dmax_diff = (tb.l_max as f64) - (ta.l_max as f64);
            st.champ_bid_or_all = tb.champ;
            st.champ_ask = ta.champ;
            st.is_pair = true;
        }
        valid_mask
    }
}

/// 单树构建（供 `BenchTrees` 构建使用）
#[inline]
fn build_huffman_const<const M: usize, const H: usize>(
    raw_weights: &[f64],
) -> Option<SingleTreeOut> {
    let mut raw_sum = 0.0f64;
    let mut clean = [0.0f64; 22];
    for i in 0..M {
        let w = raw_weights[i];
        if w > 0.0 && w.is_finite() {
            clean[i] = w;
            raw_sum += w;
        }
    }
    if raw_sum <= 0.0 {
        return None;
    }

    const EPS: f64 = 1e-12;
    let inv_raw = 1.0 / raw_sum;
    let inv_denom = 1.0 / (1.0 + (M as f64) * EPS);

    let mut probs = [0.0f64; 22];
    let mut log2s = [0.0f64; 22];
    let mut q1_w = [f64::INFINITY; 24];
    let mut q1_m = [0xffffu16; 24];

    for i in 0..M {
        let p = (clean[i] * inv_raw + EPS) * inv_denom;
        probs[i] = p;
        log2s[i] = fast_log2_pos_f64(p);
        q1_w[i] = p;
        q1_m[i] = ((i as u16) << 8) | (i as u16);
    }
    for i in 1..M {
        let cw = q1_w[i];
        let cm = q1_m[i];
        let mut j = i;
        while j > 0 && cw < q1_w[j - 1] {
            q1_w[j] = q1_w[j - 1];
            q1_m[j] = q1_m[j - 1];
            j -= 1;
        }
        q1_w[j] = cw;
        q1_m[j] = cm;
    }

    let mut q2_w = [f64::INFINITY; 24];
    let mut q2_m = [0xffffu16; 24];
    let mut lc = [0u8; 22];
    let mut rc = [0u8; 22];
    let mut h1 = 0usize;
    let mut h2 = 0usize;

    let n_merges = M - 1;
    for step in 0..n_merges {
        let q1a_w = q1_w[h1];
        let q1a_m = q1_m[h1];
        let q1b_w = q1_w[h1 + 1];
        let q1b_m = q1_m[h1 + 1];
        let q2a_w = q2_w[h2];
        let q2a_m = q2_m[h2];
        let q2b_w = q2_w[h2 + 1];
        let q2b_m = q2_m[h2 + 1];

        let both_q1 = pair_lt(q1b_w, q1b_m, q2a_w, q2a_m);
        let both_q2 = pair_lt(q2b_w, q2b_m, q1a_w, q1a_m);
        let wa = if both_q2 { q2a_w } else { q1a_w };
        let ma = if both_q2 { q2a_m } else { q1a_m };
        let wb = if both_q1 {
            q1b_w
        } else if both_q2 {
            q2b_w
        } else {
            q2a_w
        };
        let mb = if both_q1 {
            q1b_m
        } else if both_q2 {
            q2b_m
        } else {
            q2a_m
        };
        let mixed = (!both_q1) & (!both_q2);
        h1 += ((both_q1 as usize) << 1) + (mixed as usize);
        h2 += ((both_q2 as usize) << 1) + (mixed as usize);

        let u = (M + step) as u16;
        lc[step] = (ma & 0xff) as u8;
        rc[step] = (mb & 0xff) as u8;
        let mw = wa + wb;
        let mm = ((ma & 0xff00).min(mb & 0xff00)) | u;
        let mut pos = step;
        q2_w[pos] = mw;
        q2_m[pos] = mm;
        if pos > h2 && mw <= q2_w[pos - 1] {
            while pos > h2 && pair_lt(q2_w[pos], q2_m[pos], q2_w[pos - 1], q2_m[pos - 1]) {
                q2_w.swap(pos, pos - 1);
                q2_m.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    }

    let mut depth = [0u8; 44];
    depth[2 * M - 2] = 0;
    for rstep in 0..n_merges {
        let step = (n_merges - 1) - rstep;
        let du = depth[M + step] + 1;
        depth[lc[step] as usize] = du;
        depth[rc[step] as usize] = du;
    }

    let mut lens = [0u8; 22];
    let mut l_max = 0u8;
    let mut l_min = u8::MAX;
    let mut champ = 0u8;
    let mut champ_len = u8::MAX;
    let mut champ_prob = -1.0f64;
    let mut l_bar = 0.0f64;
    let mut shannon = 0.0f64;
    let mut sum_l = 0u32;

    for i in 0..M {
        let li = depth[i];
        lens[i] = li;
        if li > l_max {
            l_max = li;
        }
        if li < l_min {
            l_min = li;
        }
        let pi = probs[i];
        if li < champ_len || (li == champ_len && pi > champ_prob) {
            champ_len = li;
            champ_prob = pi;
            champ = i as u8;
        }
        l_bar += pi * (li as f64);
        shannon -= pi * log2s[i];
        sum_l += li as u32;
    }

    let mf = M as f64;
    let mean_l = (sum_l as f64) / mf;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    for i in 0..M {
        let d = (lens[i] as f64) - mean_l;
        let d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
    }
    let var_l = s2 / (mf - 1.0);
    let l_std = var_l.sqrt();
    let l_skew = if M >= 3 && var_l > 1e-24 {
        let k3 = mf * s3 / ((mf - 1.0) * (mf - 2.0));
        k3 / (var_l * l_std)
    } else {
        0.0
    };

    Some(SingleTreeOut {
        m: M,
        probs,
        lens,
        l_max,
        l_min,
        champ,
        l_bar,
        shannon,
        l_std,
        l_skew,
        log2_p0: log2s[0],
        log2_ph: log2s[H],
    })
}

/// 零堆分配构建 m 叶确定性霍夫曼树。
#[allow(dead_code)]
#[inline]
pub fn build_huffman_stack(raw_weights: &[f64], m: usize) -> Option<SingleTreeOut> {
    match m {
        22 => build_huffman_const::<22, 11>(raw_weights),
        20 => build_huffman_const::<20, 10>(raw_weights),
        12 => build_huffman_const::<12, 6>(raw_weights),
        11 => build_huffman_const::<11, 0>(raw_weights),
        _ => None,
    }
}

/// 验证 Kraft 不等式 sum_{i=0}^{m-1} 2^{-L(i)} == 1.0
#[allow(dead_code)]
#[inline]
pub fn kraft_sum(lens: &[u8], m: usize) -> f64 {
    let mut s = 0.0f64;
    for i in 0..m {
        s += 0.5f64.powi(lens[i] as i32);
    }
    s
}

/// 统一封装的某 `(dim, param)` 树结果（兼容联合树 `S22`/`S20`/`S12` 与独立双树 `S11_pair`）
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct UnifiedTreeState {
    pub n_slots: usize, // S22->22, S20->20, S12->12, S11_pair->22 (0..11 bid, 11..22 ask)
    pub half: usize,    // 买侧槽位数：11, 10, 6, 11
    pub probs: [f64; 22], // 在联合树中总和=1；在 S11_pair 中买侧和=0.5、卖侧和=0.5
    pub lens: [u8; 22],
    pub log2_pb1: f64, // log2(side_probs[0])，直接复用避免二次 log2
    pub log2_pa1: f64, // log2(side_probs[half])
    pub l_max: f64,
    pub l_min: f64,
    pub l_span: f64,
    pub l_std: f64,
    pub l_skew: f64,
    pub l_bar: f64,
    pub redund: f64,
    pub side_dmax_diff: f64, // max_bid_L - max_ask_L
    pub champ_bid_or_all: u8,
    pub champ_ask: u8,
    pub is_pair: bool,
}

/// 根据 22 格权重构建指定 `dim` (0:S22, 1:S20, 2:S12, 3:S11_pair) 的空间树状态
#[inline]
pub fn build_dim_tree(w22: &[f64; 22], dim: usize) -> Option<UnifiedTreeState> {
    match dim {
        0 => {
            let t = build_huffman_const::<22, 11>(w22)?;
            let mut max_b = 0u8;
            let mut max_a = 0u8;
            for i in 0..11 {
                max_b = max_b.max(t.lens[i]);
                max_a = max_a.max(t.lens[11 + i]);
            }
            Some(UnifiedTreeState {
                n_slots: 22,
                half: 11,
                probs: t.probs,
                lens: t.lens,
                log2_pb1: t.log2_p0,
                log2_pa1: t.log2_ph,
                l_max: t.l_max as f64,
                l_min: t.l_min as f64,
                l_span: (t.l_max - t.l_min) as f64,
                l_std: t.l_std,
                l_skew: t.l_skew,
                l_bar: t.l_bar,
                redund: t.l_bar - t.shannon,
                side_dmax_diff: (max_b as f64) - (max_a as f64),
                champ_bid_or_all: t.champ,
                champ_ask: t.champ,
                is_pair: false,
            })
        }
        1 => {
            let mut w20 = [0.0f64; 20];
            for i in 0..10 {
                w20[i] = w22[i];
                w20[10 + i] = w22[11 + i];
            }
            let t = build_huffman_const::<20, 10>(&w20)?;
            let mut max_b = 0u8;
            let mut max_a = 0u8;
            for i in 0..10 {
                max_b = max_b.max(t.lens[i]);
                max_a = max_a.max(t.lens[10 + i]);
            }
            Some(UnifiedTreeState {
                n_slots: 20,
                half: 10,
                probs: t.probs,
                lens: t.lens,
                log2_pb1: t.log2_p0,
                log2_pa1: t.log2_ph,
                l_max: t.l_max as f64,
                l_min: t.l_min as f64,
                l_span: (t.l_max - t.l_min) as f64,
                l_std: t.l_std,
                l_skew: t.l_skew,
                l_bar: t.l_bar,
                redund: t.l_bar - t.shannon,
                side_dmax_diff: (max_b as f64) - (max_a as f64),
                champ_bid_or_all: t.champ,
                champ_ask: t.champ,
                is_pair: false,
            })
        }
        2 => {
            let mut w12 = [0.0f64; 12];
            for i in 0..5 {
                w12[i] = w22[i];
                w12[6 + i] = w22[11 + i];
            }
            let mut b_out5 = 0.0f64;
            let mut a_out5 = 0.0f64;
            for i in 5..11 {
                b_out5 += w22[i];
                a_out5 += w22[11 + i];
            }
            w12[5] = b_out5;
            w12[11] = a_out5;
            let t = build_huffman_const::<12, 6>(&w12)?;
            let mut max_b = 0u8;
            let mut max_a = 0u8;
            for i in 0..6 {
                max_b = max_b.max(t.lens[i]);
                max_a = max_a.max(t.lens[6 + i]);
            }
            Some(UnifiedTreeState {
                n_slots: 12,
                half: 6,
                probs: t.probs,
                lens: t.lens,
                log2_pb1: t.log2_p0,
                log2_pa1: t.log2_ph,
                l_max: t.l_max as f64,
                l_min: t.l_min as f64,
                l_span: (t.l_max - t.l_min) as f64,
                l_std: t.l_std,
                l_skew: t.l_skew,
                l_bar: t.l_bar,
                redund: t.l_bar - t.shannon,
                side_dmax_diff: (max_b as f64) - (max_a as f64),
                champ_bid_or_all: t.champ,
                champ_ask: t.champ,
                is_pair: false,
            })
        }
        _ => {
            let tb = build_huffman_const::<11, 0>(&w22[0..11])?;
            let ta = build_huffman_const::<11, 0>(&w22[11..22])?;
            let mut probs = [0.0f64; 22];
            let mut lens = [0u8; 22];
            for i in 0..11 {
                probs[i] = 0.5 * tb.probs[i];
                probs[11 + i] = 0.5 * ta.probs[i];
                lens[i] = tb.lens[i];
                lens[11 + i] = ta.lens[i];
            }
            let l_max = 0.5 * ((tb.l_max as f64) + (ta.l_max as f64));
            let l_min = 0.5 * ((tb.l_min as f64) + (ta.l_min as f64));
            let l_bar = 0.5 * (tb.l_bar + ta.l_bar);
            let shannon = 0.5 * (tb.shannon + ta.shannon);
            Some(UnifiedTreeState {
                n_slots: 22,
                half: 11,
                probs,
                lens,
                log2_pb1: tb.log2_p0,
                log2_pa1: ta.log2_p0,
                l_max,
                l_min,
                l_span: l_max - l_min,
                l_std: 0.5 * (tb.l_std + ta.l_std),
                l_skew: 0.5 * (tb.l_skew + ta.l_skew),
                l_bar,
                redund: l_bar - shannon,
                side_dmax_diff: (tb.l_max as f64) - (ta.l_max as f64),
                champ_bid_or_all: tb.champ,
                champ_ask: ta.champ,
                is_pair: true,
            })
        }
    }
}

/// 堆上零初始化分配工具（仅用于全 0 字节为合法值的 POD 结构体，彻底避免大数组临时占栈）
#[inline]
pub(crate) unsafe fn box_zeroed_pod<T>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    debug_assert!(layout.size() > 0);
    let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    Box::from_raw(ptr)
}

/// 横截面公用标准盘口树组（全市场、3 个绝对股价带、10 个股价等分位组；~52 KB，直接堆上原位构建以保栈帧 < 16 KB）
#[derive(Clone)]
pub struct BenchTrees {
    pub mkt: [[UnifiedTreeState; N_PARAMS]; N_DIMS],
    pub pband: [[[UnifiedTreeState; N_PARAMS]; N_DIMS]; 3],
    pub pdec: [[[UnifiedTreeState; N_PARAMS]; N_DIMS]; 10],
    pub decile_cuts: [f64; 9],
}

impl BenchTrees {
    /// 直接在堆上分配并原位填充 `BenchTrees`，避免 52 KB 结构体在调用栈上展开
    #[inline(never)]
    pub(crate) fn build_boxed(
        mkt_sh: &[[f64; 22]; N_PARAMS],
        band_sh: &[[[f64; 22]; N_PARAMS]; 3],
        band_cnt: &[usize; 3],
        dec_sh: &[[[f64; 22]; N_PARAMS]; 10],
        dec_cnt: &[usize; 10],
        decile_cuts: [f64; 9],
    ) -> Box<Self> {
        let fallback_w = [1.0f64; 22];
        let build_safe = |w: &[f64; 22], dim: usize| {
            build_dim_tree(w, dim).unwrap_or_else(|| build_dim_tree(&fallback_w, dim).unwrap())
        };
        // SAFETY: `BenchTrees` 仅含整数、浮点、布尔与固定数组，全 0 字节为合法初值，且下方全部字段均被覆写。
        let mut boxed: Box<Self> = unsafe { box_zeroed_pod() };
        for d in 0..N_DIMS {
            for p in 0..N_PARAMS {
                boxed.mkt[d][p] = build_safe(&mkt_sh[p], d);
            }
        }
        for b in 0..3 {
            for d in 0..N_DIMS {
                for p in 0..N_PARAMS {
                    boxed.pband[b][d][p] = if band_cnt[b] > 0 {
                        build_safe(&band_sh[b][p], d)
                    } else {
                        boxed.mkt[d][p]
                    };
                }
            }
        }
        for dc in 0..10 {
            for d in 0..N_DIMS {
                for p in 0..N_PARAMS {
                    boxed.pdec[dc][d][p] = if dec_cnt[dc] > 0 {
                        build_safe(&dec_sh[dc][p], d)
                    } else {
                        boxed.mkt[d][p]
                    };
                }
            }
        }
        boxed.decile_cuts = decile_cuts;
        boxed
    }

    #[inline]
    pub fn band_of(prc: f64) -> usize {
        if prc <= 5.0 {
            0
        } else if prc <= 20.0 {
            1
        } else {
            2
        }
    }

    #[inline]
    pub fn dec_of(&self, prc: f64) -> usize {
        let mut d = 0usize;
        for i in 0..9 {
            if prc > self.decile_cuts[i] {
                d = i + 1;
            } else {
                break;
            }
        }
        d
    }
}

// ============================================================================
// 连续游程跟踪器
// ============================================================================

#[derive(Clone, Copy, Default)]
pub(crate) struct RunTracker {
    pub(crate) cur_run: u32,
    pub(crate) max_run: u32,
    pub(crate) bout_cnt: u32,
    pub(crate) total_ones: u32,
}

impl RunTracker {
    #[inline(always)]
    pub(crate) fn step(&mut self, active: bool, break_chain: bool) {
        if break_chain && self.cur_run > 0 {
            if self.cur_run > self.max_run {
                self.max_run = self.cur_run;
            }
            self.cur_run = 0;
        }
        if active {
            if self.cur_run == 0 {
                self.bout_cnt += 1;
            }
            self.cur_run += 1;
            self.total_ones += 1;
        } else if self.cur_run > 0 {
            if self.cur_run > self.max_run {
                self.max_run = self.cur_run;
            }
            self.cur_run = 0;
        }
    }
    #[inline(always)]
    pub(crate) fn finish(&mut self) {
        if self.cur_run > self.max_run {
            self.max_run = self.cur_run;
            self.cur_run = 0;
        }
    }
    #[inline(always)]
    pub(crate) fn dur_mean_sec(&self) -> f32 {
        if self.bout_cnt == 0 {
            0.0
        } else {
            (self.total_ones as f32 * 3.0) / (self.bout_cnt as f32)
        }
    }
    #[inline(always)]
    pub(crate) fn dur_max_sec(&self) -> f32 {
        (self.max_run as f32) * 3.0
    }
}

// ============================================================================
// 全天序列统计：4 路无写后读冲突直方图 + 无分支垃圾槽基数分位提取 11 统计量
// [mean, std, skew, kurt, p5, p25, median, p75, p95, iqr, ac1]
// ============================================================================

pub const ALL_STATS_11: [&str; 11] = [
    "mean", "std", "skew", "kurt", "p5", "p25", "median", "p75", "p95", "iqr", "ac1",
];

#[inline(always)]
fn f32_from_sort_key(k: u32) -> f32 {
    let b = if (k & 0x8000_0000) != 0 {
        k & 0x7fff_ffff
    } else {
        !k
    };
    f32::from_bits(b)
}

/// 分层 5 枢轴局部选择（在 `u32` 保序键上原地 O(N) 精确求 p5/p25/median/p75/p95，免全排序）
#[inline]
fn quantiles_5_select_u32(keys: &mut [u32]) -> (f32, f32, f32, f32, f32) {
    let n = keys.len();
    if n == 1 {
        let v = f32_from_sort_key(keys[0]);
        return (v, v, v, v, v);
    }
    if n < 64 {
        keys.sort_unstable();
        let at = |idx: usize| f32_from_sort_key(keys[idx]);
        let q_at = |q: f32| -> f32 {
            let pos = q * (n - 1) as f32;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - lo as f32;
            at(lo) * (1.0 - frac) + at(hi) * frac
        };
        let med = if n % 2 == 1 {
            at(n / 2)
        } else {
            0.5 * (at(n / 2 - 1) + at(n / 2))
        };
        return (q_at(0.05), q_at(0.25), med, q_at(0.75), q_at(0.95));
    }

    let nf1 = (n - 1) as f32;
    let pos5 = 0.05f32 * nf1;
    let lo5 = pos5.floor() as usize;
    let frac5 = pos5 - lo5 as f32;

    let pos25 = 0.25f32 * nf1;
    let lo25 = pos25.floor() as usize;
    let frac25 = pos25 - lo25 as f32;

    let mid_hi = n / 2;

    let pos75 = 0.75f32 * nf1;
    let lo75 = pos75.floor() as usize;
    let frac75 = pos75 - lo75 as f32;

    let pos95 = 0.95f32 * nf1;
    let lo95 = pos95.floor() as usize;
    let frac95 = pos95 - lo95 as f32;

    // 1. 枢轴 mid_hi
    let (left, mid_ref, right) = keys.select_nth_unstable(mid_hi);
    let k_mid_hi = *mid_ref;

    // 2. 左半边 [0..mid_hi]: 枢轴 lo25
    let (l_left, k25_ref, l_mid) = left.select_nth_unstable(lo25);
    let k_lo25 = *k25_ref;
    let mut k_hi25 = u32::MAX;
    let mut k_mid_lo = 0u32;
    for &x in l_mid.iter() {
        if x < k_hi25 {
            k_hi25 = x;
        }
        if x > k_mid_lo {
            k_mid_lo = x;
        }
    }

    // 3. l_left = [0..lo25]: 枢轴 lo5
    let (_, k5_ref, l5_right) = l_left.select_nth_unstable(lo5);
    let k_lo5 = *k5_ref;
    let mut k_hi5 = u32::MAX;
    for &x in l5_right.iter() {
        if x < k_hi5 {
            k_hi5 = x;
        }
    }

    // 4. 右半边 [mid_hi+1..n]: 枢轴 lo75
    let r_off = mid_hi + 1;
    let (_, k75_ref, r_right) = right.select_nth_unstable(lo75 - r_off);
    let k_lo75 = *k75_ref;

    // 5. r_right = [lo75+1..n]: 枢轴 lo95
    let (r75_mid, k95_ref, r95_right) = r_right.select_nth_unstable(lo95 - (lo75 + 1));
    let k_lo95 = *k95_ref;
    let mut k_hi75 = u32::MAX;
    for &x in r75_mid.iter() {
        if x < k_hi75 {
            k_hi75 = x;
        }
    }
    let mut k_hi95 = u32::MAX;
    for &x in r95_right.iter() {
        if x < k_hi95 {
            k_hi95 = x;
        }
    }

    let p5 = f32_from_sort_key(k_lo5) * (1.0 - frac5) + f32_from_sort_key(k_hi5) * frac5;
    let p25 = f32_from_sort_key(k_lo25) * (1.0 - frac25) + f32_from_sort_key(k_hi25) * frac25;
    let med = if n % 2 == 1 {
        f32_from_sort_key(k_mid_hi)
    } else {
        0.5 * (f32_from_sort_key(k_mid_lo) + f32_from_sort_key(k_mid_hi))
    };
    let p75 = f32_from_sort_key(k_lo75) * (1.0 - frac75) + f32_from_sort_key(k_hi75) * frac75;
    let p95 = f32_from_sort_key(k_lo95) * (1.0 - frac95) + f32_from_sort_key(k_hi95) * frac95;
    (p5, p25, med, p75, p95)
}

/// 从 256 桶小整数/半整数直方图 O(256) 精确读取 5 分位数（零排序，100% 逐位一致）
#[inline]
fn quantiles_5_from_hist(
    hist: &[u32; 256],
    n: usize,
    offset: i32,
    scale: f32,
) -> (f32, f32, f32, f32, f32) {
    let nf1 = (n - 1) as f32;
    let pos5 = 0.05f32 * nf1;
    let lo5 = pos5.floor() as usize;
    let hi5 = (lo5 + 1).min(n - 1);
    let frac5 = pos5 - lo5 as f32;

    let pos25 = 0.25f32 * nf1;
    let lo25 = pos25.floor() as usize;
    let hi25 = (lo25 + 1).min(n - 1);
    let frac25 = pos25 - lo25 as f32;

    let mid_hi = n / 2;
    let mid_lo = if n % 2 == 0 { mid_hi - 1 } else { mid_hi };

    let pos75 = 0.75f32 * nf1;
    let lo75 = pos75.floor() as usize;
    let hi75 = (lo75 + 1).min(n - 1);
    let frac75 = pos75 - lo75 as f32;

    let pos95 = 0.95f32 * nf1;
    let lo95 = pos95.floor() as usize;
    let hi95 = (lo95 + 1).min(n - 1);
    let frac95 = pos95 - lo95 as f32;

    let targets = [lo5, hi5, lo25, hi25, mid_lo, mid_hi, lo75, hi75, lo95, hi95];
    let mut vals = [0.0f32; 10];
    let mut acc = 0usize;
    for b in 0..256 {
        let c = hist[b] as usize;
        if c == 0 {
            continue;
        }
        let prev_acc = acc;
        acc += c;
        let v = ((b as i32 - offset) as f32) * scale;
        for k in 0..10 {
            let t = targets[k];
            if prev_acc <= t && t < acc {
                vals[k] = v;
            }
        }
        if acc >= n {
            break;
        }
    }
    let p5 = if n == 1 {
        vals[0]
    } else {
        vals[0] * (1.0 - frac5) + vals[1] * frac5
    };
    let p25 = if n == 1 {
        vals[2]
    } else {
        vals[2] * (1.0 - frac25) + vals[3] * frac25
    };
    let med = if n % 2 == 1 {
        vals[5]
    } else {
        0.5 * (vals[4] + vals[5])
    };
    let p75 = if n == 1 {
        vals[6]
    } else {
        vals[6] * (1.0 - frac75) + vals[7] * frac75
    };
    let p95 = if n == 1 {
        vals[8]
    } else {
        vals[8] * (1.0 - frac95) + vals[9] * frac95
    };
    (p5, p25, med, p75, p95)
}

/// 2 级基数细化单大桶（`slice.len() > 128`，零堆分配复用 `scratch`，全等值 O(1) 瞬出，100% 逐位一致）
#[inline(never)]
fn select_bucket_radix_u32(
    slice: &mut [u32],
    ranks: &[usize],
    scratch: &mut [u32],
    res: &mut [u32],
) {
    let mut b_min = u32::MAX;
    let mut b_max = 0u32;
    for &x in slice.iter() {
        b_min = b_min.min(x);
        b_max = b_max.max(x);
    }
    if b_min == b_max {
        res.fill(b_min);
        return;
    }
    let m = slice.len();
    let span = b_max - b_min;
    let shift = (32 - span.leading_zeros()).saturating_sub(8);
    let mut cnt = [0u32; 256];
    for &x in slice.iter() {
        unsafe {
            *cnt.get_unchecked_mut(((x - b_min) >> shift) as usize) += 1;
        }
    }
    let nr = ranks.len();
    let mut t_slot = [0u8; 10];
    let mut t_rank = [0usize; 10];
    let mut bkt_to_slot = [255u8; 256];
    let mut slot_cnt = [0usize; 10];
    let mut n_slots = 0usize;
    let mut acc = 0usize;
    for b in 0..256 {
        let c = cnt[b] as usize;
        if c == 0 {
            continue;
        }
        let prev = acc;
        acc += c;
        for k in 0..nr {
            let t = ranks[k];
            if prev <= t && t < acc {
                if bkt_to_slot[b] == 255 {
                    bkt_to_slot[b] = n_slots as u8;
                    slot_cnt[n_slots] = c;
                    n_slots += 1;
                }
                t_slot[k] = bkt_to_slot[b];
                t_rank[k] = t - prev;
            }
        }
        if acc >= m {
            break;
        }
    }
    let mut slot_off = [0usize; 11];
    let mut tot = 0usize;
    for s in 0..n_slots {
        slot_off[s] = tot;
        tot += slot_cnt[s];
    }
    slot_off[n_slots] = tot;
    let mut slot_cur = slot_off;
    if tot < scratch.len() {
        // 100% 无分支散写：非目标桶统一映射到垃圾槽 `n_slots`（位置 `tot`，步长 0），彻底消除随机分支预测失误
        let trash = n_slots as u8;
        for b in 0..256 {
            if bkt_to_slot[b] == 255 {
                bkt_to_slot[b] = trash;
            }
        }
        let mut slot_inc = [1usize; 11];
        slot_inc[n_slots] = 0;
        for &x in slice.iter() {
            let si =
                unsafe { *bkt_to_slot.get_unchecked(((x - b_min) >> shift) as usize) } as usize;
            unsafe {
                let pos = *slot_cur.get_unchecked(si);
                *scratch.get_unchecked_mut(pos) = x;
                *slot_cur.get_unchecked_mut(si) = pos + *slot_inc.get_unchecked(si);
            }
        }
    } else {
        for &x in slice.iter() {
            let si =
                unsafe { *bkt_to_slot.get_unchecked(((x - b_min) >> shift) as usize) } as usize;
            unsafe {
                let pos = *slot_cur.get_unchecked(si);
                *scratch.get_unchecked_mut(pos) = x;
                *slot_cur.get_unchecked_mut(si) = pos + 1;
            }
        }
    }
    let mut k_idx = 0usize;
    while k_idx < nr {
        let s = t_slot[k_idx] as usize;
        let mut k_end = k_idx + 1;
        while k_end < nr && (t_slot[k_end] as usize) == s {
            k_end += 1;
        }
        let sub_slice = &mut scratch[slot_off[s]..slot_off[s + 1]];
        if sub_slice.len() <= 64 {
            sub_slice.sort_unstable();
            for j in k_idx..k_end {
                res[j] = sub_slice[t_rank[j]];
            }
        } else {
            let mut base = 0usize;
            let mut sub: &mut [u32] = sub_slice;
            let mut prev_r = usize::MAX;
            let mut prev_v = 0u32;
            for j in k_idx..k_end {
                let r = t_rank[j];
                if r == prev_r {
                    res[j] = prev_v;
                } else {
                    let rel = r - base;
                    let (_, piv, rest) = sub.select_nth_unstable(rel);
                    let pv = *piv;
                    res[j] = pv;
                    prev_r = r;
                    prev_v = pv;
                    sub = rest;
                    base = r + 1;
                }
            }
        }
        k_idx = k_end;
    }
}

/// 自适应 256 桶基数分箱局部选择（`n >= 256`，4 路无写后读冲突计数 + 大桶二级细化，100% 逐位一致）
#[inline(never)]
fn quantiles_5_radix_u32(
    keys: &mut [u32],
    min_k: u32,
    max_k: u32,
    bkt_buf: &mut Vec<u32>,
) -> (f32, f32, f32, f32, f32) {
    let n = keys.len();
    if min_k == max_k {
        let v = f32_from_sort_key(min_k);
        return (v, v, v, v, v);
    }
    let span = max_k - min_k;
    let shift = (32 - span.leading_zeros()).saturating_sub(8);

    let mut cnt = [0u32; 256];
    if n <= 65535 {
        let mut c0 = [0u16; 256];
        let mut c1 = [0u16; 256];
        let mut c2 = [0u16; 256];
        let mut c3 = [0u16; 256];
        let mut it = keys.chunks_exact(4);
        for ch in &mut it {
            unsafe {
                *c0.get_unchecked_mut(((ch[0] - min_k) >> shift) as usize) += 1;
                *c1.get_unchecked_mut(((ch[1] - min_k) >> shift) as usize) += 1;
                *c2.get_unchecked_mut(((ch[2] - min_k) >> shift) as usize) += 1;
                *c3.get_unchecked_mut(((ch[3] - min_k) >> shift) as usize) += 1;
            }
        }
        for &k in it.remainder() {
            unsafe {
                *c0.get_unchecked_mut(((k - min_k) >> shift) as usize) += 1;
            }
        }
        for b in 0..256 {
            cnt[b] = (c0[b] as u32) + (c1[b] as u32) + (c2[b] as u32) + (c3[b] as u32);
        }
    } else {
        for &k in keys.iter() {
            unsafe {
                *cnt.get_unchecked_mut(((k - min_k) >> shift) as usize) += 1;
            }
        }
    }

    let nf1 = (n - 1) as f32;
    let pos5 = 0.05f32 * nf1;
    let lo5 = pos5.floor() as usize;
    let hi5 = lo5 + 1;
    let frac5 = pos5 - lo5 as f32;

    let pos25 = 0.25f32 * nf1;
    let lo25 = pos25.floor() as usize;
    let hi25 = lo25 + 1;
    let frac25 = pos25 - lo25 as f32;

    let mid_hi = n / 2;
    let mid_lo = if n % 2 == 0 { mid_hi - 1 } else { mid_hi };

    let pos75 = 0.75f32 * nf1;
    let lo75 = pos75.floor() as usize;
    let hi75 = lo75 + 1;
    let frac75 = pos75 - lo75 as f32;

    let pos95 = 0.95f32 * nf1;
    let lo95 = pos95.floor() as usize;
    let hi95 = lo95 + 1;
    let frac95 = pos95 - lo95 as f32;

    let targets = [lo5, hi5, lo25, hi25, mid_lo, mid_hi, lo75, hi75, lo95, hi95];
    let mut t_slot = [0u8; 10];
    let mut t_rank = [0usize; 10];
    let mut bkt_to_slot = [255u8; 256];
    let mut slot_cnt = [0usize; 10];
    let mut n_slots = 0usize;

    let mut acc = 0usize;
    for b in 0..256 {
        let c = cnt[b] as usize;
        if c == 0 {
            continue;
        }
        let prev = acc;
        acc += c;
        for k in 0..10 {
            let t = targets[k];
            if prev <= t && t < acc {
                if bkt_to_slot[b] == 255 {
                    bkt_to_slot[b] = n_slots as u8;
                    slot_cnt[n_slots] = c;
                    n_slots += 1;
                }
                t_slot[k] = bkt_to_slot[b];
                t_rank[k] = t - prev;
            }
        }
        if acc >= n {
            break;
        }
    }

    let mut slot_off = [0usize; 11];
    let mut tot_sel = 0usize;
    for s in 0..n_slots {
        slot_off[s] = tot_sel;
        tot_sel += slot_cnt[s];
    }
    slot_off[n_slots] = tot_sel;
    if bkt_buf.len() <= tot_sel {
        bkt_buf.resize(tot_sel + 1, 0);
    }

    // 100% 无分支垃圾槽散写（消除每列 300~500 次随机 `if s != 255` 分支预测失误）
    let trash = n_slots as u8;
    for b in 0..256 {
        if bkt_to_slot[b] == 255 {
            bkt_to_slot[b] = trash;
        }
    }
    let mut slot_cur = slot_off;
    let mut slot_inc = [1usize; 11];
    slot_inc[n_slots] = 0;
    for &k in keys.iter() {
        let si = unsafe { *bkt_to_slot.get_unchecked(((k - min_k) >> shift) as usize) } as usize;
        unsafe {
            let pos = *slot_cur.get_unchecked(si);
            *bkt_buf.get_unchecked_mut(pos) = k;
            *slot_cur.get_unchecked_mut(si) = pos + *slot_inc.get_unchecked(si);
        }
    }

    // 目标桶处理：小桶直接 sort_unstable；大桶（>128）复用已失效的 `keys` 做二级基数细化
    let mut res_k = [0u32; 10];
    let mut k_idx = 0usize;
    while k_idx < 10 {
        let s = t_slot[k_idx] as usize;
        let mut k_end = k_idx + 1;
        while k_end < 10 && (t_slot[k_end] as usize) == s {
            k_end += 1;
        }
        let slice = &mut bkt_buf[slot_off[s]..slot_off[s + 1]];
        if slice.len() <= 64 {
            slice.sort_unstable();
            for j in k_idx..k_end {
                res_k[j] = slice[t_rank[j]];
            }
        } else if slice.len() > 128 {
            select_bucket_radix_u32(
                slice,
                &t_rank[k_idx..k_end],
                keys,
                &mut res_k[k_idx..k_end],
            );
        } else {
            let mut base = 0usize;
            let mut sub: &mut [u32] = slice;
            let mut prev_r = usize::MAX;
            let mut prev_v = 0u32;
            for j in k_idx..k_end {
                let r = t_rank[j];
                if r == prev_r {
                    res_k[j] = prev_v;
                } else {
                    let rel = r - base;
                    if j + 1 == k_end && rel == 0 {
                        let mut mn = u32::MAX;
                        for &x in sub.iter() {
                            if x < mn {
                                mn = x;
                            }
                        }
                        res_k[j] = mn;
                        prev_r = r;
                        prev_v = mn;
                    } else {
                        let (_, piv, rest) = sub.select_nth_unstable(rel);
                        let pv = *piv;
                        res_k[j] = pv;
                        prev_r = r;
                        prev_v = pv;
                        sub = rest;
                        base = r + 1;
                    }
                }
            }
        }
        k_idx = k_end;
    }

    let p5 = f32_from_sort_key(res_k[0]) * (1.0 - frac5) + f32_from_sort_key(res_k[1]) * frac5;
    let p25 = f32_from_sort_key(res_k[2]) * (1.0 - frac25) + f32_from_sort_key(res_k[3]) * frac25;
    let med = if n % 2 == 1 {
        f32_from_sort_key(res_k[5])
    } else {
        0.5 * (f32_from_sort_key(res_k[4]) + f32_from_sort_key(res_k[5]))
    };
    let p75 = f32_from_sort_key(res_k[6]) * (1.0 - frac75) + f32_from_sort_key(res_k[7]) * frac75;
    let p95 = f32_from_sort_key(res_k[8]) * (1.0 - frac95) + f32_from_sort_key(res_k[9]) * frac95;
    (p5, p25, med, p75, p95)
}

/// 融合单趟精确计算全有限序列 2/3/4 阶中心矩与 1 阶自相关：
/// 6 条独立 `f64` 顺序累加链（`s2,s3,s4` 与 `cov,vi,vj`）并行跑满双 FMA 管线，比拆两趟快近 2 倍且 100% 逐位一致
#[inline(never)]
fn moments_and_ac1_all_finite(col: &[f32], mean: f64, mi: f64, mj: f64) -> (f64, f64, f64, f32) {
    let n = col.len();
    let v0 = col[0] as f64;
    let d0 = v0 - mean;
    let d02 = d0 * d0;
    let mut s2 = d02;
    let mut s3 = d02 * d0;
    let mut s4 = d02 * d02;
    if n < 3 {
        for &v_f32 in &col[1..] {
            let d = (v_f32 as f64) - mean;
            let d2 = d * d;
            s2 += d2;
            s3 += d2 * d;
            s4 += d2 * d2;
        }
        return (s2, s3, s4, f32::NAN);
    }
    let (mut cov, mut vi, mut vj) = (0.0f64, 0.0f64, 0.0f64);
    let mut pv = v0;
    for &v_f32 in &col[1..] {
        let v = v_f32 as f64;
        let d = v - mean;
        let d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;

        let di = v - mi;
        let dj = pv - mj;
        cov += di * dj;
        vi += di * di;
        vj += dj * dj;
        pv = v;
    }
    let ac1 = if vi <= 1e-24 || vj <= 1e-24 {
        0.0
    } else {
        (cov / (vi.sqrt() * vj.sqrt())) as f32
    };
    (s2, s3, s4, ac1)
}

/// 融合单趟精确计算含 NaN 序列（主要为 `L_flip` 108 列）2/3/4 阶中心矩与 1 阶自相关：
/// 免 `valid` 拷贝，6 条独立 `f64` 累加链单趟并行完成且 100% 逐位一致
#[inline(never)]
fn moments_and_ac1_has_nan(
    col: &[f32],
    mean: f64,
    mi: f64,
    mj: f64,
    do_ac1: bool,
) -> (f64, f64, f64, f32) {
    let (mut s2, mut s3, mut s4) = (0.0f64, 0.0f64, 0.0f64);
    let (mut cov, mut vi, mut vj) = (0.0f64, 0.0f64, 0.0f64);
    let mut prev_fin = false;
    let mut prev_v = 0.0f64;
    for &v_f32 in col {
        if v_f32.is_finite() {
            let v = v_f32 as f64;
            let d = v - mean;
            let d2 = d * d;
            s2 += d2;
            s3 += d2 * d;
            s4 += d2 * d2;
            if prev_fin {
                let di = v - mi;
                let dj = prev_v - mj;
                cov += di * dj;
                vi += di * di;
                vj += dj * dj;
            }
            prev_fin = true;
            prev_v = v;
        } else {
            prev_fin = false;
        }
    }
    let ac1 = if !do_ac1 {
        f32::NAN
    } else if vi <= 1e-24 || vj <= 1e-24 {
        0.0
    } else {
        (cov / (vi.sqrt() * vj.sqrt())) as f32
    };
    (s2, s3, s4, ac1)
}

/// 高速 11 统计量提取（`#[inline(never)]` 保持外层 L1i 紧凑，100% 逐位精确）：
/// - `int_kind != 0` 全有限路径：4 路 `[u16; 256]` 无写后读冲突直方图免 `all_finite` 扫描、免串行浮点 `sum`，直方图 O(256) 精确求和+取 5 分位
/// - `int_kind != 0` 含 NaN 路径（`L_flip` 108 列）：纯 `i64` 整数求和/自相关均值 + 2 路直方图 + 零 `valid.push` + 融合单趟中心矩/`ac1`
/// - `int_kind == 0` 全有限路径：单趟融合 `all_finite + sum + keys + min/max` + 无分支 4 路基数分箱二级细化
/// - 中心矩 + `ac1` 单趟 6 链融合（2x 提速、100% 逐位一致）
#[inline(never)]
pub(crate) fn extract_11_stats_fast(
    col: &[f32],
    int_kind: u8,
    keys: &mut Vec<u32>,
    bkt_buf: &mut Vec<u32>,
    out: &mut [f32],
) {
    let nf = col.len();
    if nf == 0 {
        out.fill(f32::NAN);
        return;
    }

    let mut hist = [0u32; 256];
    let mut hist_ok = int_kind != 0;
    let hist_off: i32 = if int_kind == 1 { 128 } else { 0 };
    let hist_scale: f32 = if int_kind == 3 { 0.5 } else { 1.0 };
    let hist_mul: f32 = if int_kind == 3 { 2.0 } else { 1.0 };

    let mut all_finite = false;
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut ac_si = 0.0f64;
    let mut ac_sj = 0.0f64;
    let mut ac_n = 0usize;
    let mut min_k = u32::MAX;
    let mut max_k = 0u32;

    if int_kind != 0 && nf <= 65535 && col[0].is_finite() {
        // 4 路无写后读冲突小整数直方图快速尝试：全通过即自动证明全有限且零串行 FP sum
        let mut h0 = [0u16; 256];
        let mut h1 = [0u16; 256];
        let mut h2 = [0u16; 256];
        let mut h3 = [0u16; 256];
        let mut ok = true;
        let mut it = col.chunks_exact(4);
        for ch in &mut it {
            let s0 = ch[0] * hist_mul;
            let s1 = ch[1] * hist_mul;
            let s2 = ch[2] * hist_mul;
            let s3 = ch[3] * hist_mul;
            let i0 = s0 as i32;
            let i1 = s1 as i32;
            let i2 = s2 as i32;
            let i3 = s3 as i32;
            let b0 = i0 + hist_off;
            let b1 = i1 + hist_off;
            let b2 = i2 + hist_off;
            let b3 = i3 + hist_off;
            if ((i0 as f32) == s0)
                & ((i1 as f32) == s1)
                & ((i2 as f32) == s2)
                & ((i3 as f32) == s3)
                & ((b0 as u32) < 256)
                & ((b1 as u32) < 256)
                & ((b2 as u32) < 256)
                & ((b3 as u32) < 256)
            {
                unsafe {
                    *h0.get_unchecked_mut(b0 as usize) += 1;
                    *h1.get_unchecked_mut(b1 as usize) += 1;
                    *h2.get_unchecked_mut(b2 as usize) += 1;
                    *h3.get_unchecked_mut(b3 as usize) += 1;
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            for &v in it.remainder() {
                let sv = v * hist_mul;
                let iv = sv as i32;
                let b = iv + hist_off;
                if (iv as f32) == sv && (b as u32) < 256 {
                    unsafe {
                        *h0.get_unchecked_mut(b as usize) += 1;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            all_finite = true;
            hist_ok = true;
            n = nf;
            let mut sum_i64 = 0i64;
            let off64 = hist_off as i64;
            for b in 0..256 {
                let c = (h0[b] as u32) + (h1[b] as u32) + (h2[b] as u32) + (h3[b] as u32);
                hist[b] = c;
                sum_i64 += (c as i64) * ((b as i64) - off64);
            }
            sum = (sum_i64 as f64) * (hist_scale as f64);
            if nf >= 2 {
                ac_n = nf - 1;
                ac_si = sum - (col[0] as f64);
                ac_sj = sum - (col[nf - 1] as f64);
            }
        }
    } else if int_kind == 0 {
        // 连续浮点单趟尝试：同时检查全有限 + 精确顺序求和 + 构建 u32 排序键与 min/max
        if keys.len() < nf {
            keys.resize(nf, 0);
        }
        let ks = &mut keys[..nf];
        let mut s = 0.0f64;
        let mut ok = true;
        for i in 0..nf {
            let v = unsafe { *col.get_unchecked(i) };
            if !v.is_finite() {
                ok = false;
                break;
            }
            s += v as f64;
            let k = f32_sort_key(v);
            unsafe {
                *ks.get_unchecked_mut(i) = k;
            }
            min_k = min_k.min(k);
            max_k = max_k.max(k);
        }
        if ok {
            all_finite = true;
            hist_ok = false;
            n = nf;
            sum = s;
            if nf >= 2 {
                ac_n = nf - 1;
                ac_si = sum - (col[0] as f64);
                ac_sj = sum - (col[nf - 1] as f64);
            }
        }
    }

    if !all_finite {
        // 快速判断：若首元素为 NaN（如全部 108 列 L_flip），跳过 `all_finite` 扫描直接进入含 NaN 路径
        let af = col[0].is_finite() && col.iter().all(|v| v.is_finite());
        if af {
            all_finite = true;
            hist_ok = false;
            n = nf;
            if keys.len() < nf {
                keys.resize(nf, 0);
            }
            let ks = &mut keys[..nf];
            let mut s = 0.0f64;
            min_k = u32::MAX;
            max_k = 0u32;
            for i in 0..nf {
                let v = col[i];
                s += v as f64;
                let k = f32_sort_key(v);
                ks[i] = k;
                min_k = min_k.min(k);
                max_k = max_k.max(k);
            }
            sum = s;
            if nf >= 2 {
                ac_n = nf - 1;
                ac_si = sum - (col[0] as f64);
                ac_sj = sum - (col[nf - 1] as f64);
            }
        } else if int_kind != 0 && nf <= 65535 {
            // 含 NaN 小整数高速路径（覆盖全部 108 列 L_flip）：纯整数累加 + 2 路直方图 + 零 `valid.push`
            let mut h0 = [0u16; 256];
            let mut h1 = [0u16; 256];
            let mut sum_i64 = 0i64;
            let mut asi_i64 = 0i64;
            let mut asj_i64 = 0i64;
            let mut an = 0usize;
            let mut cnt_fin = 0usize;
            let mut prev_fin = false;
            let mut prev_iv = 0i64;
            let mut ok = true;
            for (idx, &v) in col.iter().enumerate() {
                if v.is_finite() {
                    let sv = v * hist_mul;
                    let iv = sv as i32;
                    let b = iv + hist_off;
                    if (iv as f32) == sv && (b as u32) < 256 {
                        let iv64 = iv as i64;
                        sum_i64 += iv64;
                        cnt_fin += 1;
                        if (idx & 1) == 0 {
                            unsafe {
                                *h0.get_unchecked_mut(b as usize) += 1;
                            }
                        } else {
                            unsafe {
                                *h1.get_unchecked_mut(b as usize) += 1;
                            }
                        }
                        if prev_fin {
                            asi_i64 += iv64;
                            asj_i64 += prev_iv;
                            an += 1;
                        }
                        prev_fin = true;
                        prev_iv = iv64;
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    prev_fin = false;
                }
            }
            if ok {
                hist_ok = true;
                for b in 0..256 {
                    hist[b] = (h0[b] as u32) + (h1[b] as u32);
                }
                let sc = hist_scale as f64;
                sum = (sum_i64 as f64) * sc;
                n = cnt_fin;
                ac_si = (asi_i64 as f64) * sc;
                ac_sj = (asj_i64 as f64) * sc;
                ac_n = an;
            } else {
                // 极罕见越界回退
                hist_ok = false;
                keys.clear();
                min_k = u32::MAX;
                max_k = 0u32;
                let mut s = 0.0f64;
                let mut asi = 0.0f64;
                let mut asj = 0.0f64;
                let mut an2 = 0usize;
                let mut pf = false;
                let mut pv = 0.0f64;
                for &v in col {
                    if v.is_finite() {
                        let vf = v as f64;
                        s += vf;
                        let k = f32_sort_key(v);
                        keys.push(k);
                        min_k = min_k.min(k);
                        max_k = max_k.max(k);
                        if pf {
                            asi += vf;
                            asj += pv;
                            an2 += 1;
                        }
                        pf = true;
                        pv = vf;
                    } else {
                        pf = false;
                    }
                }
                sum = s;
                n = keys.len();
                ac_si = asi;
                ac_sj = asj;
                ac_n = an2;
            }
        } else {
            // 含 NaN 连续浮点路径（零 `valid.push`）
            hist_ok = false;
            keys.clear();
            min_k = u32::MAX;
            max_k = 0u32;
            let mut s = 0.0f64;
            let mut asi = 0.0f64;
            let mut asj = 0.0f64;
            let mut an = 0usize;
            let mut prev_fin = false;
            let mut prev_v = 0.0f64;
            for &v in col {
                if v.is_finite() {
                    let vf = v as f64;
                    s += vf;
                    let k = f32_sort_key(v);
                    keys.push(k);
                    min_k = min_k.min(k);
                    max_k = max_k.max(k);
                    if prev_fin {
                        asi += vf;
                        asj += prev_v;
                        an += 1;
                    }
                    prev_fin = true;
                    prev_v = vf;
                } else {
                    prev_fin = false;
                }
            }
            sum = s;
            n = keys.len();
            ac_si = asi;
            ac_sj = asj;
            ac_n = an;
        }
    }

    if n == 0 {
        out.fill(f32::NAN);
        return;
    }

    let nf_f = n as f64;
    let mean = sum / nf_f;
    let (mi, mj) = if ac_n >= 2 {
        (ac_si / (ac_n as f64), ac_sj / (ac_n as f64))
    } else {
        (0.0, 0.0)
    };
    let (s2, s3, s4, ac1_v) = if all_finite {
        moments_and_ac1_all_finite(col, mean, mi, mj)
    } else {
        moments_and_ac1_has_nan(col, mean, mi, mj, ac_n >= 2)
    };

    let std_v = if n >= 2 {
        (s2 / (nf_f - 1.0)).sqrt() as f32
    } else {
        f32::NAN
    };
    let skew_v = if n < 3 {
        f32::NAN
    } else {
        let k2 = s2 / (nf_f - 1.0);
        if k2.abs() < 1e-24 {
            0.0
        } else {
            let k3 = nf_f * s3 / ((nf_f - 1.0) * (nf_f - 2.0));
            (k3 / k2.powf(1.5)) as f32
        }
    };
    let kurt_v = if n < 4 {
        f32::NAN
    } else {
        let k2 = s2 / (nf_f - 1.0);
        if k2.abs() < 1e-24 {
            0.0
        } else {
            let k4 = nf_f * ((nf_f + 1.0) * s4 - 3.0 * (nf_f - 1.0) * s2 * s2 / nf_f)
                / ((nf_f - 1.0) * (nf_f - 2.0) * (nf_f - 3.0));
            (k4 / (k2 * k2)) as f32
        }
    };

    let (p5_v, p25_v, med_v, p75_v, p95_v) = if hist_ok {
        quantiles_5_from_hist(&hist, n, hist_off, hist_scale)
    } else if n >= 256 {
        quantiles_5_radix_u32(&mut keys[..n], min_k, max_k, bkt_buf)
    } else {
        quantiles_5_select_u32(&mut keys[..n])
    };
    let iqr_v = p75_v - p25_v;

    out[0] = mean as f32;
    out[1] = std_v;
    out[2] = skew_v;
    out[3] = kurt_v;
    out[4] = p5_v;
    out[5] = p25_v;
    out[6] = med_v;
    out[7] = p75_v;
    out[8] = p95_v;
    out[9] = iqr_v;
    out[10] = ac1_v;
}

// ============================================================================
// 单帧连续序列元数据表（确保列名与数值计算 100% 静态对齐）
// ============================================================================

#[derive(Clone)]
pub struct SeqSpec {
    pub logic: &'static str,
    pub dim: &'static str,
    pub view: &'static str,
    pub param: String,
    pub in_sub_slices: bool, // 是否进入 11 个子时段/条件切片与 4 个温差统计
}

const SEAT_COMMON_VIEWS: [&str; 7] = [
    "b1_len",
    "a1_len",
    "near_diff",
    "near3_diff",
    "grad_nf",
    "grad_asym",
    "near_step_exc",
];
const SEAT_HID_VIEWS: [&str; 5] = [
    "bhid_len",
    "ahid_len",
    "hid_diff",
    "b1_vs_bhid",
    "a1_vs_ahid",
];
const GEOM_VIEWS: [&str; 8] = [
    "l_max",
    "l_min",
    "l_span",
    "l_std",
    "l_skew",
    "l_bar",
    "redund",
    "side_dmax_diff",
];
const FLIP_CONT_VIEWS: [&str; 3] = ["jump_cnt", "l1_disp", "side_disp_diff"];
const BENCH_VIEWS: [&str; 9] = [
    "exc_mkt",
    "asym_mkt",
    "l1dev_mkt",
    "exc_pband",
    "asym_pband",
    "l1dev_pband",
    "exc_pdec",
    "asym_pdec",
    "l1dev_pdec",
];

pub fn build_seq_specs() -> Vec<SeqSpec> {
    let mut specs = Vec::with_capacity(450);
    // 1. 逻辑 A: L_seat
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for (v_idx, &vn) in SEAT_COMMON_VIEWS.iter().enumerate() {
                // b1_len(0), a1_len(1), near_diff(2), grad_nf(4) 进入子切片
                let sub = v_idx == 0 || v_idx == 1 || v_idx == 2 || v_idx == 4;
                specs.push(SeqSpec {
                    logic: "L_seat",
                    dim: DIM_NAMES[d],
                    view: vn,
                    param: PARAM_NAMES[p].to_string(),
                    in_sub_slices: sub,
                });
            }
            if d != 1 {
                // S22, S12, S11_pair 拥有暗盘/远端汇总格
                for (v_idx, &vn) in SEAT_HID_VIEWS.iter().enumerate() {
                    // hid_diff(2), b1_vs_bhid(3) 进入子切片
                    let sub = v_idx == 2 || v_idx == 3;
                    specs.push(SeqSpec {
                        logic: "L_seat",
                        dim: DIM_NAMES[d],
                        view: vn,
                        param: PARAM_NAMES[p].to_string(),
                        in_sub_slices: sub,
                    });
                }
            }
        }
    }
    // 2. 逻辑 B: L_geom
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for (v_idx, &vn) in GEOM_VIEWS.iter().enumerate() {
                // l_max(0), l_bar(5), redund(6), side_dmax_diff(7) 进入子切片
                let sub = v_idx == 0 || v_idx == 5 || v_idx == 6 || v_idx == 7;
                specs.push(SeqSpec {
                    logic: "L_geom",
                    dim: DIM_NAMES[d],
                    view: vn,
                    param: PARAM_NAMES[p].to_string(),
                    in_sub_slices: sub,
                });
            }
        }
    }
    // 3. 逻辑 C: L_flip 连续位移
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for l in 0..N_LAGS {
                let p_name = format!("{}_{}", PARAM_NAMES[p], LAG_SUFFIX[l]);
                for (v_idx, &vn) in FLIP_CONT_VIEWS.iter().enumerate() {
                    // k1 的 jump_cnt(0), l1_disp(1) 与 k5 的 jump_cnt(0) 进入子切片
                    let sub = (l == 0 && (v_idx == 0 || v_idx == 1)) || (l == 1 && v_idx == 0);
                    specs.push(SeqSpec {
                        logic: "L_flip",
                        dim: DIM_NAMES[d],
                        view: vn,
                        param: p_name.clone(),
                        in_sub_slices: sub,
                    });
                }
            }
        }
    }
    // 4. 逻辑 D: L_bench 标准树交互
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for (v_idx, &vn) in BENCH_VIEWS.iter().enumerate() {
                // exc_mkt(0), exc_pband(3) 进入子切片
                let sub = v_idx == 0 || v_idx == 3;
                specs.push(SeqSpec {
                    logic: "L_bench",
                    dim: DIM_NAMES[d],
                    view: vn,
                    param: PARAM_NAMES[p].to_string(),
                    in_sub_slices: sub,
                });
            }
        }
    }
    specs
}

/// 5 分钟聚合面板中的 18 列定义（每种权重参数 `W_vol`, `W_amt`, `W_decay` 各一张 48x18 矩阵）
pub(crate) const N_BAR5M_COLS: usize = 18;
const BAR5M_COL_META: [(&str, &str, &str); N_BAR5M_COLS] = [
    ("L_seat", "S22", "b1_len"),
    ("L_seat", "S22", "a1_len"),
    ("L_seat", "S22", "near_diff"),
    ("L_seat", "S22", "hid_diff"),
    ("L_seat", "S22", "b1_vs_bhid"),
    ("L_seat", "S20", "near_diff"),
    ("L_seat", "S12", "near_diff"),
    ("L_seat", "S11_pair", "near_diff"),
    ("L_geom", "S22", "l_max"),
    ("L_geom", "S22", "l_bar"),
    ("L_geom", "S22", "redund"),
    ("L_geom", "S22", "side_dmax_diff"),
    ("L_geom", "S11_pair", "side_dmax_diff"),
    ("L_flip", "S22", "jump_cnt_k1"),
    ("L_flip", "S22", "undercurrent_k1"),
    ("L_bench", "S22", "exc_mkt"),
    ("L_bench", "S22", "exc_pband"),
    ("L_bench", "S20", "exc_pband"),
];

/// 生成全部基础特征名（不含 `__zscore` 和 `__cs_res` 后缀），严格满足 `<logic>__<dim>__<view>__<param>__<period>__<stat>`
pub fn build_base_names(specs: &[SeqSpec]) -> Vec<String> {
    let mut names = Vec::with_capacity(N_BASE);

    // 模块一：全天 441 条序列 × 11 统计量
    for sp in specs {
        for &st in &ALL_STATS_11 {
            names.push(format!(
                "{}__{}__{}__{}__all__{}",
                sp.logic, sp.dim, sp.view, sp.param, st
            ));
        }
    }

    // 模块二：11 个子时段/条件切片 × (mean, std) + 4 个核心温差
    for sp in specs {
        if !sp.in_sub_slices {
            continue;
        }
        for &sl in &SUB_SLICE_NAMES {
            names.push(format!(
                "{}__{}__{}__{}__{}__mean",
                sp.logic, sp.dim, sp.view, sp.param, sl
            ));
            names.push(format!(
                "{}__{}__{}__{}__{}__std",
                sp.logic, sp.dim, sp.view, sp.param, sl
            ));
        }
        for &(diff_period, diff_stat) in &[
            ("tail_vs_open", "diff_mean"),
            ("shock_vs_quiet", "diff_mean"),
            ("wide_vs_tight", "diff_mean"),
            ("up_vs_dn", "diff_mean"),
        ] {
            names.push(format!(
                "{}__{}__{}__{}__{}__{}",
                sp.logic, sp.dim, sp.view, sp.param, diff_period, diff_stat
            ));
        }
    }

    // 模块三 A：`1位代号` 独占率（12 切片）与全天连续统治持续时长
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            let d_str = DIM_NAMES[d];
            let p_str = PARAM_NAMES[p];
            for &vn in &["b1_code1", "a1_code1", "imb_code1"] {
                for &sl in &ALL_SLICE_NAMES {
                    names.push(format!(
                        "L_seat__{}__{}__{}__{}__rate",
                        d_str, vn, p_str, sl
                    ));
                }
            }
            if d != 1 {
                for &vn in &["bhid_code1", "ahid_code1", "hid_imb_code1"] {
                    for &sl in &ALL_SLICE_NAMES {
                        names.push(format!(
                            "L_seat__{}__{}__{}__{}__rate",
                            d_str, vn, p_str, sl
                        ));
                    }
                }
            }
            // 持续时长（秒）
            for &(vn, st) in &[
                ("b1_code1", "dur_mean"),
                ("b1_code1", "dur_max"),
                ("b1_code1", "bout_cnt"),
                ("a1_code1", "dur_mean"),
                ("a1_code1", "dur_max"),
                ("a1_code1", "bout_cnt"),
                ("imb_code1", "dur_mean_diff"),
                ("imb_code1", "dur_max_diff"),
            ] {
                names.push(format!(
                    "L_seat__{}__{}__{}__all__{}",
                    d_str, vn, p_str, st
                ));
            }
            if d != 1 {
                for &(vn, st) in &[
                    ("bhid_code1", "dur_mean"),
                    ("bhid_code1", "dur_max"),
                    ("ahid_code1", "dur_mean"),
                    ("ahid_code1", "dur_max"),
                    ("hid_imb_code1", "dur_mean_diff"),
                    ("hid_imb_code1", "dur_max_diff"),
                ] {
                    names.push(format!(
                        "L_seat__{}__{}__{}__all__{}",
                        d_str, vn, p_str, st
                    ));
                }
            }
        }
    }

    // 模块三 B：逻辑 C 冠军易主率与“静水暗流”频率、强度、方向不对称（8 个核心切片）
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            for l in 0..N_LAGS {
                let d_str = DIM_NAMES[d];
                let p_str = format!("{}_{}", PARAM_NAMES[p], LAG_SUFFIX[l]);
                for &s_idx in &FLIP_EVENT_SLICE_IDX {
                    let sl = ALL_SLICE_NAMES[s_idx];
                    names.push(format!(
                        "L_flip__{}__champ_flip__{}__{}__rate",
                        d_str, p_str, sl
                    ));
                    names.push(format!(
                        "L_flip__{}__undercurrent__{}__{}__rate",
                        d_str, p_str, sl
                    ));
                    names.push(format!(
                        "L_flip__{}__undercurrent__{}__{}__inten",
                        d_str, p_str, sl
                    ));
                    names.push(format!(
                        "L_flip__{}__undercurrent__{}__{}__side_asym",
                        d_str, p_str, sl
                    ));
                }
            }
        }
    }

    // 模块四：48 个 5 分钟聚合桶送入 `extract_features_col_major_f32`
    let dummy_tags: Vec<String> = (0..N_BAR5M_COLS).map(|i| format!("C{}", i)).collect();
    let raw_feat_names = generate_feature_names(&dummy_tags, true, true);
    for p in 0..N_PARAMS {
        let p_str = PARAM_NAMES[p];
        for rfn in &raw_feat_names {
            if let Some(corr_pos) = rfn.find("_corr_") {
                let left_idx: usize = rfn[1..corr_pos].parse().unwrap();
                let right_idx: usize = rfn[corr_pos + 7..].parse().unwrap();
                let (l1, d1, v1) = BAR5M_COL_META[left_idx];
                let (_l2, d2, v2) = BAR5M_COL_META[right_idx];
                let dim_tag = if d1 == d2 { d1 } else { "S_mix" };
                let view_tag = format!(
                    "{}_{}_vs_{}_{}",
                    d1.to_lowercase(),
                    v1,
                    d2.to_lowercase(),
                    v2
                );
                names.push(format!(
                    "{}__{}__{}__{}__bar5m__corr",
                    l1, dim_tag, view_tag, p_str
                ));
            } else {
                let us = rfn.find('_').unwrap();
                let col_idx: usize = rfn[1..us].parse().unwrap();
                let stat_sfx = &rfn[us + 1..];
                let (lg, dm, vw) = BAR5M_COL_META[col_idx];
                names.push(format!(
                    "{}__{}__{}__{}__bar5m__{}",
                    lg, dm, vw, p_str, stat_sfx
                ));
            }
        }
    }

    names
}

pub fn expand_all_cs_names(base_names: &[String]) -> Vec<String> {
    let b = base_names.len();
    let mut all = Vec::with_capacity(b * 3);
    for n in base_names {
        all.push(n.clone());
    }
    for n in base_names {
        all.push(format!("{}__zscore", n));
    }
    for n in base_names {
        all.push(format!("{}__cs_res", n));
    }
    all
}
