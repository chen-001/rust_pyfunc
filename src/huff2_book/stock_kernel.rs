//! 单股全量特征零分配融合计算主核（Pass 2，生产裁剪版）。
//! 核心优化：
//!   1. 每 Pass 2 worker 线程局部堆装箱 `Box<StockWorkspace>` 复用，Pass 2 结束自动释放（零每股堆分配、零常驻 worker TLS 大内存）
//!   2. 全函数单帧栈占用 < 16 KB（所有大缓冲直接堆上零初始化与原地清零，安全适配 2 MB worker 线程栈与 fat LTO）
//!   3. 24 字节紧凑 `HistTree`（6 KB 常驻 L1 缓存）
//!   4. `(p, d)` 融合单树处理：建 1 棵树即刻原地完成逻辑 A/B/C/D + `bar5m`，零中间树结构搬运
//!   5. 预计算每股 `PreBench`（`f64`+`u8`）三基准融合扫描、`u8::abs_diff` 促发 AVX-512 `vpsadbw`
//!   6. 64 帧 L2 驻留分块转置写入列主序 `seq_mat`
//!   7. SoA 16-对齐 `sub_stats` + 活跃切片位掩码遍历 + `Code1Acc`/`FlipAcc` 纯整数定宽向量计数
//!   8. 模块一 4 路无写后读冲突小整数直方图零排序 + 无分支垃圾槽基数分位选择

use super::huff_engine::{
    box_zeroed_pod, extract_11_stats_fast, BenchTrees, CompactFrame, FramePrep3P, RunTracker,
    SeqSpec, UnifiedTreeState, FLIP_EVENT_SLICE_IDX, LAG_MAX_GAP_SEC, LAG_STEPS, N_ALL_SLICES,
    N_BAR5M_COLS, N_DIMS, N_FLIP_EVENT_SLICES, N_LAGS, N_PARAMS, N_SUB_SLICES,
};
use crate::features_core::{
    extract_features_col_major_f32, transpose_row_to_col_f32, FeaturesScratch,
};

const N_SEQS: usize = 441;
const SUB_PAD: usize = 176; // >= 174 且为 16 的倍数，满载 AVX-512 8×f64 / 16×u32
const TILE_F: usize = 64;
const RING: usize = 21;

/// 逻辑 A 在 `cur_vals[0..441]` 中的静态起始偏移（按 `d * 3 + p` 索引）
const A_OFF: [usize; 12] = [0, 12, 24, 36, 43, 50, 57, 69, 81, 93, 105, 117];
const B_BASE: usize = 129;
const C_BASE: usize = 225;
const D_BASE: usize = 333;

/// `run_trackers[42]` 中每个 `(d, p)` 的静态起始偏移
const RT_OFF: [usize; 12] = [0, 4, 8, 12, 14, 16, 18, 22, 26, 30, 34, 38];

/// 静态只读序列元数据（全市场只构建一次，免每股重复构建）
pub(crate) struct SeqMeta {
    pub(crate) n_sub_seqs: usize,
    pub(crate) sub_to_seq: Vec<u16>,
    pub(crate) seq_int_kind: Vec<u8>, // 0=连续浮点, 1=有符号小整数[-128..127], 2=无符号小整数[0..255], 3=半整数
}

impl SeqMeta {
    pub(crate) fn from_specs(specs: &[SeqSpec]) -> Self {
        let n_seqs = specs.len();
        assert_eq!(n_seqs, N_SEQS, "N_SEQS 静态常量与 specs 不一致");
        let mut sub_to_seq = Vec::with_capacity(200);
        let mut seq_int_kind = Vec::with_capacity(n_seqs);
        for (i, sp) in specs.iter().enumerate() {
            if sp.in_sub_slices {
                sub_to_seq.push(i as u16);
            }
            let kind = match sp.logic {
                "L_seat" => match sp.view {
                    "b1_len" | "a1_len" | "near_diff" | "bhid_len" | "ahid_len" | "hid_diff"
                    | "b1_vs_bhid" | "a1_vs_ahid" => 1u8,
                    _ => 0u8,
                },
                "L_geom" => match sp.view {
                    "side_dmax_diff" => 1u8,
                    "l_max" | "l_min" | "l_span" if sp.dim != "S11_pair" => 1u8,
                    "l_max" | "l_min" | "l_span" => 3u8, // S11_pair 半整数 (0.5 步长)
                    _ => 0u8,
                },
                "L_flip" => match sp.view {
                    "jump_cnt" | "l1_disp" => 2u8,
                    "side_disp_diff" => 1u8,
                    _ => 0u8,
                },
                _ => 0u8,
            };
            seq_int_kind.push(kind);
        }
        let n_sub_seqs = sub_to_seq.len();
        Self {
            n_sub_seqs,
            sub_to_seq,
            seq_int_kind,
        }
    }
}

/// 24 字节紧凑历史树快照（6 KB 常驻 L1 缓存）
/// `lens[0] == 0` 表示空树（合法霍夫曼码长恒 >= 1）
#[derive(Clone, Copy)]
#[repr(C)]
struct HistTree {
    lens: [u8; 22],
    champ_b: u8,
    champ_a: u8,
}

const _: () = assert!(std::mem::size_of::<HistTree>() == 24);

/// 预转换后的单股 3 基准树码长（每股仅构建一次，7.1 KB 常驻 L1 缓存）
#[derive(Clone, Copy)]
struct PreBench {
    lens_u8: [[u8; 22]; 3],
    lens_f64: [[f64; 22]; 3],
}

/// 逻辑 A `1位代号` 紧凑 16-对齐整数计数器（每行 64 字节 = 1 条 AVX-512 ZMM `vpaddd` 指令）
#[derive(Clone, Copy)]
struct Code1Acc {
    n: [[u32; 16]; 12],
    b1: [[u32; 16]; 12],
    a1: [[u32; 16]; 12],
    bh: [[u32; 16]; 12],
    ah: [[u32; 16]; 12],
}

/// 逻辑 C 离散事件紧凑整数计数器（8 宽定长行 = 1 条 AVX2 `vpaddd` / AVX-512 `vpaddq`）
#[derive(Clone, Copy)]
struct FlipAcc {
    n: [[u32; N_FLIP_EVENT_SLICES]; 36],
    champ_2x: [[u32; N_FLIP_EVENT_SLICES]; 36],
    uc_cnt: [[u32; N_FLIP_EVENT_SLICES]; 36],
    uc_inten: [[u64; N_FLIP_EVENT_SLICES]; 36],
    uc_asym: [[i64; N_FLIP_EVENT_SLICES]; 36],
}

/// 每 Pass 2 worker 线程局部堆装箱复用工作区（随单日 Pass 2 作用域自动销毁，零常驻 worker TLS 内存）
pub(crate) struct StockWorkspace {
    seq_mat: Vec<f32>,
    tile: Vec<f32>,
    // SoA 16-对齐切片累加器：满载 AVX-512 8×f64 `vaddpd` + 16×u32 `vpaddd`
    sub_n: Box<[[u32; SUB_PAD]; N_SUB_SLICES]>,
    sub_sum: Box<[[f64; SUB_PAD]; N_SUB_SLICES]>,
    sub_sum2: Box<[[f64; SUB_PAD]; N_SUB_SLICES]>,
    bar5m_sum: Vec<f64>,
    bar5m_cnt: Vec<u32>,
    hist_trees: Box<[[HistTree; 12]; RING]>,
    pre_bench: Box<[PreBench; 12]>,
    code1: Box<Code1Acc>,
    flip: Box<FlipAcc>,
    prep: Box<FramePrep3P>,
    trees3: Box<[UnifiedTreeState; 3]>,
    row_major_5m: Box<[f32; 48 * N_BAR5M_COLS]>,
    keys_u32: Vec<u32>,
    bkt_u32: Vec<u32>,
    col_major_5m: Vec<f32>,
    feat_5m_out: Vec<f32>,
    feat_scratch: FeaturesScratch,
}

impl StockWorkspace {
    #[inline(never)]
    pub(crate) fn new_boxed() -> Box<Self> {
        // SAFETY: 各子字段均为纯 POD 数值/定长数组结构体，全 0 字节均为合法初值，直接堆上分配避免大对象临时占栈。
        unsafe {
            Box::new(Self {
                seq_mat: Vec::new(),
                tile: vec![f32::NAN; TILE_F * N_SEQS],
                sub_n: box_zeroed_pod(),
                sub_sum: box_zeroed_pod(),
                sub_sum2: box_zeroed_pod(),
                bar5m_sum: vec![0.0; N_PARAMS * 48 * N_BAR5M_COLS],
                bar5m_cnt: vec![0; N_PARAMS * 48 * N_BAR5M_COLS],
                hist_trees: box_zeroed_pod(),
                pre_bench: box_zeroed_pod(),
                code1: box_zeroed_pod(),
                flip: box_zeroed_pod(),
                prep: box_zeroed_pod(),
                trees3: box_zeroed_pod(),
                row_major_5m: box_zeroed_pod(),
                keys_u32: Vec::with_capacity(5000),
                bkt_u32: Vec::with_capacity(1024),
                col_major_5m: Vec::with_capacity(48 * N_BAR5M_COLS),
                feat_5m_out: Vec::with_capacity(600),
                feat_scratch: FeaturesScratch::new(),
            })
        }
    }

    #[inline]
    fn reset_for_stock(&mut self, nf: usize, n_sub_seqs: usize) {
        debug_assert!(n_sub_seqs <= SUB_PAD);
        let need_seq = N_SEQS * nf;
        if self.seq_mat.len() < need_seq {
            self.seq_mat.resize(need_seq, f32::NAN);
        }
        // SAFETY: 纯 POD 数值数组原地清零，避免栈上构造临时大数组
        unsafe {
            std::ptr::write_bytes(self.sub_n.as_mut(), 0, 1);
            std::ptr::write_bytes(self.sub_sum.as_mut(), 0, 1);
            std::ptr::write_bytes(self.sub_sum2.as_mut(), 0, 1);
            std::ptr::write_bytes(self.code1.as_mut(), 0, 1);
            std::ptr::write_bytes(self.flip.as_mut(), 0, 1);
        }
        self.bar5m_sum.fill(0.0);
        self.bar5m_cnt.fill(0);
        for slot in self.hist_trees.iter_mut() {
            for ht in slot.iter_mut() {
                ht.lens[0] = 0;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct LagInfo {
    valid: bool,
    prev_ring: usize,
    rel_tot_chg: f64,
    prc_unchg: bool,
}

/// 预转换每股 3 套基准树码长（mkt, pband, pdec），一次转换复用于全天 ~4000 帧
#[inline]
fn fill_pre_bench(
    bench: &BenchTrees,
    pband_idx: usize,
    pdec_idx: usize,
    out: &mut [PreBench; 12],
) {
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            let tid = d * N_PARAMS + p;
            let refs = [
                &bench.mkt[d][p].lens,
                &bench.pband[pband_idx][d][p].lens,
                &bench.pdec[pdec_idx][d][p].lens,
            ];
            let pb = &mut out[tid];
            for k in 0..3 {
                pb.lens_u8[k] = *refs[k];
                for i in 0..22 {
                    pb.lens_f64[k][i] = refs[k][i] as f64;
                }
            }
        }
    }
}

/// 单趟融合计算 3 套基准树错配（`mkt` / `pband` / `pdec`）：
/// 拆离纯 `u8::abs_diff`（促发 AVX-512 `vpsadbw`）与纯 `f64` 乘加（促发 AVX-512 `vfmadd231pd`），数值逐位一致
#[inline(always)]
fn compute_bench3<const M: usize, const H: usize>(
    st_probs: &[f64; 22],
    st_lens: &[u8; 22],
    pre: &PreBench,
    out: &mut [f32],
) {
    let mut l1_0 = 0u32;
    let mut l1_1 = 0u32;
    let mut l1_2 = 0u32;
    for i in 0..M {
        let slu = st_lens[i];
        l1_0 += slu.abs_diff(pre.lens_u8[0][i]) as u32;
        l1_1 += slu.abs_diff(pre.lens_u8[1][i]) as u32;
        l1_2 += slu.abs_diff(pre.lens_u8[2][i]) as u32;
    }

    let mut st_lf = [0.0f64; 22];
    for i in 0..M {
        st_lf[i] = st_lens[i] as f64;
    }

    let mut eb0 = 0.0f64;
    let mut eb1 = 0.0f64;
    let mut eb2 = 0.0f64;
    for i in 0..H {
        let p = st_probs[i];
        let sl = st_lf[i];
        eb0 += p * (pre.lens_f64[0][i] - sl);
        eb1 += p * (pre.lens_f64[1][i] - sl);
        eb2 += p * (pre.lens_f64[2][i] - sl);
    }

    let mut ea0 = 0.0f64;
    let mut ea1 = 0.0f64;
    let mut ea2 = 0.0f64;
    for i in H..M {
        let p = st_probs[i];
        let sl = st_lf[i];
        ea0 += p * (pre.lens_f64[0][i] - sl);
        ea1 += p * (pre.lens_f64[1][i] - sl);
        ea2 += p * (pre.lens_f64[2][i] - sl);
    }

    let mf = M as f64;
    out[0] = (eb0 + ea0) as f32;
    out[1] = (eb0 - ea0) as f32;
    out[2] = ((l1_0 as f64) / mf) as f32;
    out[3] = (eb1 + ea1) as f32;
    out[4] = (eb1 - ea1) as f32;
    out[5] = ((l1_1 as f64) / mf) as f32;
    out[6] = (eb2 + ea2) as f32;
    out[7] = (eb2 - ea2) as f32;
    out[8] = ((l1_2 as f64) / mf) as f32;
}

/// 将 64 帧 L2 分块缓冲转置刷入列主序 `seq_mat`（每次连续写 64 个 `f32` = 4 缓存行）
#[inline]
fn flush_tile_to_col_major(
    tile: &[f32],
    rows: usize,
    t0: usize,
    nf: usize,
    seq_mat: &mut [f32],
) {
    for s in 0..N_SEQS {
        let dst = &mut seq_mat[s * nf + t0..s * nf + t0 + rows];
        for r in 0..rows {
            dst[r] = tile[r * N_SEQS + s];
        }
    }
}

/// 编译期维度特化单树融合处理（Logic A + Logic B + Logic C + Logic D + 历史写回 + bar5m）
/// `#[inline(never)]` 仅生成 4 份紧凑特化体，避免外层主循环代码膨胀撑爆 32 KB L1i / OpCache
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_single_tree<const D: usize, const M: usize, const H: usize>(
    p: usize,
    ring_slot: usize,
    bar_idx: usize,
    break_chain: bool,
    all_inc: &[u32; 16],
    flip_inc: &[u32; N_FLIP_EVENT_SLICES],
    lags: &[LagInfo; N_LAGS],
    st: &UnifiedTreeState,
    pre_bench: &PreBench,
    hist_trees: &mut [[HistTree; 12]; RING],
    cur_vals: &mut [f32],
    code1: &mut Code1Acc,
    run_trackers: &mut [RunTracker; 42],
    flip: &mut FlipAcc,
    bar5m_sum: &mut [f64],
    bar5m_cnt: &mut [u32],
) {
    let tid = D * N_PARAMS + p;
    let base_5m = (p * 48 + bar_idx) * N_BAR5M_COLS;

    // ---- 1) 逻辑 A (L_seat) ----
    let a_off = A_OFF[tid];
    let lb1 = st.lens[0] as f64;
    let la1 = st.lens[H] as f64;
    let near_diff = la1 - lb1;

    let (near3_b, near3_a, grad_b, grad_a) = if D == 2 {
        let nb = 0.5 * ((st.lens[0] + st.lens[1]) as f64);
        let na = 0.5 * ((st.lens[6] + st.lens[7]) as f64);
        let fb = 0.5 * ((st.lens[3] + st.lens[4]) as f64);
        let fa = 0.5 * ((st.lens[9] + st.lens[10]) as f64);
        (nb, na, nb - fb, na - fa)
    } else {
        let nb = ((st.lens[0] + st.lens[1] + st.lens[2]) as f64) / 3.0;
        let na = ((st.lens[H] + st.lens[H + 1] + st.lens[H + 2]) as f64) / 3.0;
        let fb = ((st.lens[5] as u32
            + st.lens[6] as u32
            + st.lens[7] as u32
            + st.lens[8] as u32
            + st.lens[9] as u32) as f64)
            * 0.2;
        let fa = ((st.lens[H + 5] as u32
            + st.lens[H + 6] as u32
            + st.lens[H + 7] as u32
            + st.lens[H + 8] as u32
            + st.lens[H + 9] as u32) as f64)
            * 0.2;
        (nb, na, nb - fb, na - fa)
    };

    let step_exc_b = lb1 + st.log2_pb1;
    let step_exc_a = la1 + st.log2_pa1;

    cur_vals[a_off] = lb1 as f32;
    cur_vals[a_off + 1] = la1 as f32;
    cur_vals[a_off + 2] = near_diff as f32;
    cur_vals[a_off + 3] = (near3_a - near3_b) as f32;
    cur_vals[a_off + 4] = (0.5 * (grad_b + grad_a)) as f32;
    cur_vals[a_off + 5] = (grad_b - grad_a) as f32;
    cur_vals[a_off + 6] = (step_exc_a - step_exc_b) as f32;

    let b1_c1 = st.lens[0] == 1;
    let a1_c1 = st.lens[H] == 1;
    {
        let cn = &mut code1.n[tid];
        for sl in 0..16 {
            cn[sl] += all_inc[sl];
        }
    }
    if b1_c1 {
        let cb = &mut code1.b1[tid];
        for sl in 0..16 {
            cb[sl] += all_inc[sl];
        }
    }
    if a1_c1 {
        let ca = &mut code1.a1[tid];
        for sl in 0..16 {
            ca[sl] += all_inc[sl];
        }
    }
    let rt_off = RT_OFF[tid];
    run_trackers[rt_off].step(b1_c1, break_chain);
    run_trackers[rt_off + 1].step(a1_c1, break_chain);

    if D != 1 {
        let hid_b_idx = H - 1;
        let hid_a_idx = M - 1;
        let lbh = st.lens[hid_b_idx] as f64;
        let lah = st.lens[hid_a_idx] as f64;
        cur_vals[a_off + 7] = lbh as f32;
        cur_vals[a_off + 8] = lah as f32;
        cur_vals[a_off + 9] = (lah - lbh) as f32;
        cur_vals[a_off + 10] = (lbh - lb1) as f32;
        cur_vals[a_off + 11] = (lah - la1) as f32;

        let bh_c1 = st.lens[hid_b_idx] == 1;
        let ah_c1 = st.lens[hid_a_idx] == 1;
        if bh_c1 {
            let cbh = &mut code1.bh[tid];
            for sl in 0..16 {
                cbh[sl] += all_inc[sl];
            }
        }
        if ah_c1 {
            let cah = &mut code1.ah[tid];
            for sl in 0..16 {
                cah[sl] += all_inc[sl];
            }
        }
        run_trackers[rt_off + 2].step(bh_c1, break_chain);
        run_trackers[rt_off + 3].step(ah_c1, break_chain);

        if D == 0 {
            bar5m_sum[base_5m] += lb1;
            bar5m_cnt[base_5m] += 1;
            bar5m_sum[base_5m + 1] += la1;
            bar5m_cnt[base_5m + 1] += 1;
            bar5m_sum[base_5m + 2] += near_diff;
            bar5m_cnt[base_5m + 2] += 1;
            bar5m_sum[base_5m + 3] += lah - lbh;
            bar5m_cnt[base_5m + 3] += 1;
            bar5m_sum[base_5m + 4] += lbh - lb1;
            bar5m_cnt[base_5m + 4] += 1;
        } else if D == 2 {
            bar5m_sum[base_5m + 6] += near_diff;
            bar5m_cnt[base_5m + 6] += 1;
        } else if D == 3 {
            bar5m_sum[base_5m + 7] += near_diff;
            bar5m_cnt[base_5m + 7] += 1;
        }
    } else {
        bar5m_sum[base_5m + 5] += near_diff;
        bar5m_cnt[base_5m + 5] += 1;
    }

    // ---- 2) 逻辑 B (L_geom) ----
    let b_off = B_BASE + tid * 8;
    cur_vals[b_off] = st.l_max as f32;
    cur_vals[b_off + 1] = st.l_min as f32;
    cur_vals[b_off + 2] = st.l_span as f32;
    cur_vals[b_off + 3] = st.l_std as f32;
    cur_vals[b_off + 4] = st.l_skew as f32;
    cur_vals[b_off + 5] = st.l_bar as f32;
    cur_vals[b_off + 6] = st.redund as f32;
    cur_vals[b_off + 7] = st.side_dmax_diff as f32;

    if D == 0 {
        bar5m_sum[base_5m + 8] += st.l_max;
        bar5m_cnt[base_5m + 8] += 1;
        bar5m_sum[base_5m + 9] += st.l_bar;
        bar5m_cnt[base_5m + 9] += 1;
        bar5m_sum[base_5m + 10] += st.redund;
        bar5m_cnt[base_5m + 10] += 1;
        bar5m_sum[base_5m + 11] += st.side_dmax_diff;
        bar5m_cnt[base_5m + 11] += 1;
    } else if D == 3 {
        bar5m_sum[base_5m + 12] += st.side_dmax_diff;
        bar5m_cnt[base_5m + 12] += 1;
    }

    // ---- 3) 逻辑 C (L_flip) ----
    let c_base_tid = C_BASE + tid * 9;
    for l in 0..N_LAGS {
        let li = &lags[l];
        if !li.valid {
            continue;
        }
        let pst = &hist_trees[li.prev_ring][tid];
        if pst.lens[0] == 0 {
            continue;
        }

        let mut j_cnt = 0u32;
        let mut disp_b = 0u32;
        let mut disp_a = 0u32;
        for i in 0..H {
            let diff = st.lens[i].abs_diff(pst.lens[i]);
            j_cnt += (diff != 0) as u32;
            disp_b += diff as u32;
        }
        for i in H..M {
            let diff = st.lens[i].abs_diff(pst.lens[i]);
            j_cnt += (diff != 0) as u32;
            disp_a += diff as u32;
        }
        let tot_disp = disp_b + disp_a;
        let asym_i32 = (disp_b as i32) - (disp_a as i32);

        let c_off = c_base_tid + l * 3;
        cur_vals[c_off] = j_cnt as f32;
        cur_vals[c_off + 1] = tot_disp as f32;
        cur_vals[c_off + 2] = asym_i32 as f32;

        let ch2: u32 = if D == 3 {
            ((st.champ_bid_or_all != pst.champ_b) as u32)
                + ((st.champ_ask != pst.champ_a) as u32)
        } else if st.champ_bid_or_all != pst.champ_b {
            2
        } else {
            0
        };

        let is_uc = li.rel_tot_chg < 0.01 && li.prc_unchg && j_cnt >= 4;
        let flip_grp = tid * N_LAGS + l;
        {
            let fn_row = &mut flip.n[flip_grp];
            for es in 0..N_FLIP_EVENT_SLICES {
                fn_row[es] += flip_inc[es];
            }
        }
        if ch2 != 0 {
            let fc_row = &mut flip.champ_2x[flip_grp];
            for es in 0..N_FLIP_EVENT_SLICES {
                fc_row[es] += flip_inc[es] * ch2;
            }
        }
        if is_uc {
            let td64 = tot_disp as u64;
            let as64 = asym_i32 as i64;
            let uc_c = &mut flip.uc_cnt[flip_grp];
            let uc_i = &mut flip.uc_inten[flip_grp];
            let uc_a = &mut flip.uc_asym[flip_grp];
            for es in 0..N_FLIP_EVENT_SLICES {
                let inc = flip_inc[es];
                uc_c[es] += inc;
                uc_i[es] += (inc as u64) * td64;
                uc_a[es] += (inc as i64) * as64;
            }
        }

        if D == 0 && l == 0 {
            bar5m_sum[base_5m + 13] += j_cnt as f64;
            bar5m_cnt[base_5m + 13] += 1;
            let uc_val = if is_uc { 1.0 } else { 0.0 };
            bar5m_sum[base_5m + 14] += uc_val;
            bar5m_cnt[base_5m + 14] += 1;
        }
    }

    // ---- 4) 逻辑 D (L_bench) 三基准融合计算 ----
    let d_off = D_BASE + tid * 9;
    compute_bench3::<M, H>(&st.probs, &st.lens, pre_bench, &mut cur_vals[d_off..d_off + 9]);
    if D == 0 {
        bar5m_sum[base_5m + 15] += cur_vals[d_off] as f64;
        bar5m_cnt[base_5m + 15] += 1;
        bar5m_sum[base_5m + 16] += cur_vals[d_off + 3] as f64;
        bar5m_cnt[base_5m + 16] += 1;
    } else if D == 1 {
        bar5m_sum[base_5m + 17] += cur_vals[d_off + 3] as f64;
        bar5m_cnt[base_5m + 17] += 1;
    }

    // 写入 24 字节紧凑历史树槽位
    hist_trees[ring_slot][tid] = HistTree {
        lens: st.lens,
        champ_b: st.champ_bid_or_all,
        champ_a: st.champ_ask,
    };
}

/// 单股全量基础特征计算主入口（直写 `out_row: &mut [f32]`，零每股堆分配，零常驻 worker TLS）
#[inline(never)]
pub(crate) fn compute_stock_all(
    frames: &[CompactFrame],
    mean_prc: f64,
    bench: &BenchTrees,
    meta: &SeqMeta,
    ws: &mut StockWorkspace,
    out_row: &mut [f32],
) {
    let nf = frames.len();
    let n_sub_seqs = meta.n_sub_seqs;

    let pband_idx = BenchTrees::band_of(mean_prc);
    let pdec_idx = bench.dec_of(mean_prc);

    ws.reset_for_stock(nf, n_sub_seqs);
    fill_pre_bench(bench, pband_idx, pdec_idx, &mut ws.pre_bench);

    let mut run_trackers = [RunTracker::default(); 42];
    let mut tile_row = 0usize;
    let mut tile_t0 = 0usize;
    let sub_to_seq = &meta.sub_to_seq;

    let StockWorkspace {
        ref mut seq_mat,
        ref mut tile,
        ref mut sub_n,
        ref mut sub_sum,
        ref mut sub_sum2,
        ref mut bar5m_sum,
        ref mut bar5m_cnt,
        ref mut hist_trees,
        ref pre_bench,
        ref mut code1,
        ref mut flip,
        ref mut prep,
        ref mut trees3,
        ref mut row_major_5m,
        ref mut keys_u32,
        ref mut bkt_u32,
        ref mut col_major_5m,
        ref mut feat_5m_out,
        ref mut feat_scratch,
    } = *ws;

    let mut sub_ok = [0u32; SUB_PAD];
    let mut sub_v = [0.0f64; SUB_PAD];
    let mut sub_v2 = [0.0f64; SUB_PAD];

    for t in 0..nf {
        let f = &frames[t];
        let ring_slot = t % RING;
        let sb = f.slice_bits;
        let break_chain = (sb & (1 << 12)) != 0;
        let bar_idx = f.bar_idx as usize;

        // 构建 16 宽 ZMM 增量向量 `all_inc` 与 8 宽 YMM 增量向量 `flip_inc`（消除内层变长循环）
        let mut all_inc = [0u32; 16];
        for sl in 0..N_ALL_SLICES {
            all_inc[sl] = ((sb >> sl) & 1) as u32;
        }
        let mut flip_inc = [0u32; N_FLIP_EVENT_SLICES];
        for es in 0..N_FLIP_EVENT_SLICES {
            flip_inc[es] = ((sb >> FLIP_EVENT_SLICE_IDX[es]) & 1) as u32;
        }

        // 仅对子切片在线统计提取活跃子切片下标列表
        let mut active_sub = [0u8; N_SUB_SLICES];
        let mut n_active_sub = 0usize;
        let mut m_sub = (sb >> 1) & 0x07FF;
        while m_sub != 0 {
            let bit = m_sub.trailing_zeros() as u8;
            active_sub[n_active_sub] = bit;
            n_active_sub += 1;
            m_sub &= m_sub - 1;
        }
        let active_sub_s = &active_sub[..n_active_sub];

        // 预计算 3 个滞后档位元数据（提出 (d, p) 循环，消除 12 倍重复浮点除法）
        let mut lags = [LagInfo::default(); N_LAGS];
        for l in 0..N_LAGS {
            let k_step = LAG_STEPS[l];
            if t >= k_step {
                let prev_t = t - k_step;
                let prev_f = &frames[prev_t];
                let same_half = ((sb ^ prev_f.slice_bits) & (1 << 13)) == 0;
                let dt_sec = f.raw_sec.saturating_sub(prev_f.raw_sec) as u32;
                if same_half && dt_sec <= LAG_MAX_GAP_SEC[l] {
                    lags[l] = LagInfo {
                        valid: true,
                        prev_ring: prev_t % RING,
                        rel_tot_chg: ((f.tot_vol_sum - prev_f.tot_vol_sum).abs() as f64)
                            / ((prev_f.tot_vol_sum as f64) + 1e-9),
                        prc_unchg: (f.last_prc - prev_f.last_prc).abs() < 1e-4,
                    };
                }
            }
        }

        // 本帧 441 序列直接写进 64 帧 L2 分块缓冲的当前行
        let cur_vals = &mut tile[tile_row * N_SEQS..(tile_row + 1) * N_SEQS];
        cur_vals.fill(f32::NAN);

        // 共享预排序原位填充 + 3 路交错无拷贝直写建树
        prep.fill_from_frame(f);

        // d = 0 (S22: M=22, H=11)
        let m0 = prep.build_dim0_into(trees3);
        for p in 0..N_PARAMS {
            if (m0 & (1u8 << p)) != 0 {
                process_single_tree::<0, 22, 11>(
                    p,
                    ring_slot,
                    bar_idx,
                    break_chain,
                    &all_inc,
                    &flip_inc,
                    &lags,
                    &trees3[p],
                    &pre_bench[p],
                    hist_trees,
                    cur_vals,
                    code1,
                    &mut run_trackers,
                    flip,
                    bar5m_sum,
                    bar5m_cnt,
                );
            } else {
                hist_trees[ring_slot][p].lens[0] = 0;
            }
        }

        // d = 1 (S20: M=20, H=10)
        let m1 = prep.build_dim1_into(trees3);
        for p in 0..N_PARAMS {
            if (m1 & (1u8 << p)) != 0 {
                process_single_tree::<1, 20, 10>(
                    p,
                    ring_slot,
                    bar_idx,
                    break_chain,
                    &all_inc,
                    &flip_inc,
                    &lags,
                    &trees3[p],
                    &pre_bench[3 + p],
                    hist_trees,
                    cur_vals,
                    code1,
                    &mut run_trackers,
                    flip,
                    bar5m_sum,
                    bar5m_cnt,
                );
            } else {
                hist_trees[ring_slot][3 + p].lens[0] = 0;
            }
        }

        // d = 2 (S12: M=12, H=6)
        let m2 = prep.build_dim2_into(trees3);
        for p in 0..N_PARAMS {
            if (m2 & (1u8 << p)) != 0 {
                process_single_tree::<2, 12, 6>(
                    p,
                    ring_slot,
                    bar_idx,
                    break_chain,
                    &all_inc,
                    &flip_inc,
                    &lags,
                    &trees3[p],
                    &pre_bench[6 + p],
                    hist_trees,
                    cur_vals,
                    code1,
                    &mut run_trackers,
                    flip,
                    bar5m_sum,
                    bar5m_cnt,
                );
            } else {
                hist_trees[ring_slot][6 + p].lens[0] = 0;
            }
        }

        // d = 3 (S11_pair: M=22, H=11)
        let m3 = prep.build_dim3_into(trees3);
        for p in 0..N_PARAMS {
            if (m3 & (1u8 << p)) != 0 {
                process_single_tree::<3, 22, 11>(
                    p,
                    ring_slot,
                    bar_idx,
                    break_chain,
                    &all_inc,
                    &flip_inc,
                    &lags,
                    &trees3[p],
                    &pre_bench[9 + p],
                    hist_trees,
                    cur_vals,
                    code1,
                    &mut run_trackers,
                    flip,
                    bar5m_sum,
                    bar5m_cnt,
                );
            } else {
                hist_trees[ring_slot][9 + p].lens[0] = 0;
            }
        }

        // SoA 无分支 AVX-512 更新 11 个子切片在线统计（单次转 f64 + 平方，再对各活跃切片纯向量加法）
        if n_active_sub > 0 {
            for j in 0..n_sub_seqs {
                let v = cur_vals[sub_to_seq[j] as usize];
                if v.is_finite() {
                    let vf = v as f64;
                    sub_ok[j] = 1;
                    sub_v[j] = vf;
                    sub_v2[j] = vf * vf;
                } else {
                    sub_ok[j] = 0;
                    sub_v[j] = 0.0;
                    sub_v2[j] = 0.0;
                }
            }
            for &sl_u8 in active_sub_s {
                let sl = sl_u8 as usize;
                let rn = &mut sub_n[sl];
                let rs = &mut sub_sum[sl];
                let rq = &mut sub_sum2[sl];
                for j in 0..SUB_PAD {
                    rn[j] += sub_ok[j];
                    rs[j] += sub_v[j];
                    rq[j] += sub_v2[j];
                }
            }
        }

        tile_row += 1;
        if tile_row == TILE_F {
            flush_tile_to_col_major(tile, TILE_F, tile_t0, nf, seq_mat);
            tile_t0 += TILE_F;
            tile_row = 0;
        }
    }

    if tile_row > 0 {
        flush_tile_to_col_major(tile, tile_row, tile_t0, nf, seq_mat);
    }

    for rt in run_trackers.iter_mut() {
        rt.finish();
    }

    // ====================================================================
    // 汇总直写 out_row（顺序严格与 `build_base_names` 对齐，零每股 Vec 分配）
    // ====================================================================
    let mut cursor = 0usize;

    // 模块一：全天 441 条序列 × 11 统计量
    for s_idx in 0..N_SEQS {
        let col = &seq_mat[s_idx * nf..(s_idx + 1) * nf];
        extract_11_stats_fast(
            col,
            meta.seq_int_kind[s_idx],
            keys_u32,
            bkt_u32,
            &mut out_row[cursor..cursor + 11],
        );
        cursor += 11;
    }

    // 模块二：11 个子时段/条件切片 (mean, std) + 4 温差
    let diff_f32 = |a: f32, b: f32| -> f32 {
        if a.is_finite() && b.is_finite() {
            a - b
        } else {
            f32::NAN
        }
    };
    let sub_mean = |sl: usize, j: usize| -> f32 {
        let n = sub_n[sl][j];
        if n == 0 {
            f32::NAN
        } else {
            (sub_sum[sl][j] / n as f64) as f32
        }
    };
    let sub_std = |sl: usize, j: usize| -> f32 {
        let n = sub_n[sl][j];
        if n < 2 {
            f32::NAN
        } else {
            let nf_f = n as f64;
            let m = sub_sum[sl][j] / nf_f;
            let var = ((sub_sum2[sl][j] - nf_f * m * m) / (nf_f - 1.0)).max(0.0);
            var.sqrt() as f32
        }
    };
    for sub_id in 0..n_sub_seqs {
        for sl in 0..N_SUB_SLICES {
            out_row[cursor] = sub_mean(sl, sub_id);
            out_row[cursor + 1] = sub_std(sl, sub_id);
            cursor += 2;
        }
        let m_open = sub_mean(0, sub_id);
        let m_tail = sub_mean(4, sub_id);
        let m_wide = sub_mean(5, sub_id);
        let m_tight = sub_mean(6, sub_id);
        let m_shock = sub_mean(7, sub_id);
        let m_quiet = sub_mean(8, sub_id);
        let m_up = sub_mean(9, sub_id);
        let m_dn = sub_mean(10, sub_id);

        out_row[cursor] = diff_f32(m_tail, m_open);
        out_row[cursor + 1] = diff_f32(m_shock, m_quiet);
        out_row[cursor + 2] = diff_f32(m_wide, m_tight);
        out_row[cursor + 3] = diff_f32(m_up, m_dn);
        cursor += 4;
    }

    // 模块三 A：`1位代号` 统治率与游程持续时长
    for d in 0..N_DIMS {
        for p in 0..N_PARAMS {
            let tid = d * N_PARAMS + p;
            for sl in 0..N_ALL_SLICES {
                let n = code1.n[tid][sl];
                out_row[cursor + sl] = if n == 0 {
                    f32::NAN
                } else {
                    (code1.b1[tid][sl] as f64 / n as f64) as f32
                };
                out_row[cursor + N_ALL_SLICES + sl] = if n == 0 {
                    f32::NAN
                } else {
                    (code1.a1[tid][sl] as f64 / n as f64) as f32
                };
                out_row[cursor + 2 * N_ALL_SLICES + sl] = if n == 0 {
                    f32::NAN
                } else {
                    ((code1.b1[tid][sl] as i64 - code1.a1[tid][sl] as i64) as f64 / n as f64) as f32
                };
            }
            cursor += 3 * N_ALL_SLICES;

            if d != 1 {
                for sl in 0..N_ALL_SLICES {
                    let n = code1.n[tid][sl];
                    out_row[cursor + sl] = if n == 0 {
                        f32::NAN
                    } else {
                        (code1.bh[tid][sl] as f64 / n as f64) as f32
                    };
                    out_row[cursor + N_ALL_SLICES + sl] = if n == 0 {
                        f32::NAN
                    } else {
                        (code1.ah[tid][sl] as f64 / n as f64) as f32
                    };
                    out_row[cursor + 2 * N_ALL_SLICES + sl] = if n == 0 {
                        f32::NAN
                    } else {
                        ((code1.bh[tid][sl] as i64 - code1.ah[tid][sl] as i64) as f64 / n as f64)
                            as f32
                    };
                }
                cursor += 3 * N_ALL_SLICES;
            }

            let rt_off = RT_OFF[tid];
            let rb = &run_trackers[rt_off];
            let ra = &run_trackers[rt_off + 1];
            out_row[cursor] = rb.dur_mean_sec();
            out_row[cursor + 1] = rb.dur_max_sec();
            out_row[cursor + 2] = rb.bout_cnt as f32;
            out_row[cursor + 3] = ra.dur_mean_sec();
            out_row[cursor + 4] = ra.dur_max_sec();
            out_row[cursor + 5] = ra.bout_cnt as f32;
            out_row[cursor + 6] = rb.dur_mean_sec() - ra.dur_mean_sec();
            out_row[cursor + 7] = rb.dur_max_sec() - ra.dur_max_sec();
            cursor += 8;

            if d != 1 {
                let rbh = &run_trackers[rt_off + 2];
                let rah = &run_trackers[rt_off + 3];
                out_row[cursor] = rbh.dur_mean_sec();
                out_row[cursor + 1] = rbh.dur_max_sec();
                out_row[cursor + 2] = rah.dur_mean_sec();
                out_row[cursor + 3] = rah.dur_max_sec();
                out_row[cursor + 4] = rbh.dur_mean_sec() - rah.dur_mean_sec();
                out_row[cursor + 5] = rbh.dur_max_sec() - rah.dur_max_sec();
                cursor += 6;
            }
        }
    }

    // 模块三 B：冠军易主率与静水暗流
    for grp in 0..36 {
        for es in 0..N_FLIP_EVENT_SLICES {
            let n = flip.n[grp][es];
            if n == 0 {
                out_row[cursor] = f32::NAN;
                out_row[cursor + 1] = f32::NAN;
                out_row[cursor + 2] = f32::NAN;
                out_row[cursor + 3] = f32::NAN;
            } else {
                let nf_f = n as f64;
                let uc = flip.uc_cnt[grp][es];
                out_row[cursor] = ((flip.champ_2x[grp][es] as f64) * 0.5 / nf_f) as f32;
                out_row[cursor + 1] = ((uc as f64) / nf_f) as f32;
                if uc == 0 {
                    out_row[cursor + 2] = 0.0;
                    out_row[cursor + 3] = 0.0;
                } else {
                    let ucf = uc as f64;
                    out_row[cursor + 2] = ((flip.uc_inten[grp][es] as f64) / ucf) as f32;
                    out_row[cursor + 3] = ((flip.uc_asym[grp][es] as f64) / ucf) as f32;
                }
            }
            cursor += 4;
        }
    }

    // 模块四：48 × 18 5 分钟面板送入 `extract_features_col_major_f32`
    for p in 0..N_PARAMS {
        let base_p = p * 48 * N_BAR5M_COLS;
        for i in 0..(48 * N_BAR5M_COLS) {
            let c = bar5m_cnt[base_p + i];
            row_major_5m[i] = if c == 0 {
                f32::NAN
            } else {
                (bar5m_sum[base_p + i] / (c as f64)) as f32
            };
        }
        transpose_row_to_col_f32(row_major_5m.as_slice(), 48, N_BAR5M_COLS, col_major_5m);
        extract_features_col_major_f32(
            col_major_5m,
            48,
            N_BAR5M_COLS,
            true,
            true,
            feat_scratch,
            feat_5m_out,
        );
        let flen = feat_5m_out.len();
        out_row[cursor..cursor + flen].copy_from_slice(feat_5m_out);
        cursor += flen;
    }

    assert_eq!(
        cursor,
        out_row.len(),
        "基础特征数与名称表严格对齐断言失败: {} != {}",
        cursor,
        out_row.len()
    );
}
