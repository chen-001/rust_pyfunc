//! 确定性双队列霍夫曼建树核（含 `k <= 64` 零分配栈快路径与大树 scratch 复用）、
//! 离散阶梯跃迁动力学与 Frisch-Waugh-Lovell 横截面控制残差核（全有效列预计算正交基加速）。
use std::cmp::Ordering;

pub const HUFF_EPS: f64 = 1e-6;

/// 可复用的大树霍夫曼工作缓冲（消除热路径重复堆分配，随栈作用域自动释放）。
#[derive(Default)]
pub struct HuffmanScratch {
    leaves: Vec<(f64, u32)>,
    internals: Vec<(f64, u32)>,
    parent: Vec<u32>,
    depth: Vec<u16>,
}

impl HuffmanScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// 零堆分配栈上小树双队列霍夫曼（`k <= 64`，占栈 < 3 KB）。
#[inline]
fn two_queue_huffman_depths_small(raw_weights: &[f64], out_depths: &mut [u16]) {
    let k = raw_weights.len();
    debug_assert!((2..=64).contains(&k));
    let mut leaves = [(0.0f64, 0u32); 64];
    for idx in 0..k {
        let rw = raw_weights[idx];
        let w = if rw.is_finite() && rw > 0.0 {
            rw
        } else {
            HUFF_EPS
        };
        leaves[idx] = (w, idx as u32);
    }
    leaves[..k].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let n_total = 2 * k - 1;
    let mut internals = [(0.0f64, 0u32); 64];
    let mut parent = [0u32; 128];
    let mut p_leaf = 0usize;
    let mut p_int = 0usize;

    for m in 0..(k - 1) {
        let (w1, s1, n1) = if p_leaf < k && p_int < m {
            let lf = leaves[p_leaf];
            let nd = internals[p_int];
            if lf.0.total_cmp(&nd.0).then_with(|| lf.1.cmp(&nd.1)) != Ordering::Greater {
                let idx = p_leaf;
                p_leaf += 1;
                (lf.0, lf.1, idx)
            } else {
                let idx = p_int;
                p_int += 1;
                (nd.0, nd.1, k + idx)
            }
        } else if p_leaf < k {
            let idx = p_leaf;
            p_leaf += 1;
            (leaves[idx].0, leaves[idx].1, idx)
        } else {
            let idx = p_int;
            p_int += 1;
            (internals[idx].0, internals[idx].1, k + idx)
        };

        let (w2, s2, n2) = if p_leaf < k && p_int < m {
            let lf = leaves[p_leaf];
            let nd = internals[p_int];
            if lf.0.total_cmp(&nd.0).then_with(|| lf.1.cmp(&nd.1)) != Ordering::Greater {
                let idx = p_leaf;
                p_leaf += 1;
                (lf.0, lf.1, idx)
            } else {
                let idx = p_int;
                p_int += 1;
                (nd.0, nd.1, k + idx)
            }
        } else if p_leaf < k {
            let idx = p_leaf;
            p_leaf += 1;
            (leaves[idx].0, leaves[idx].1, idx)
        } else {
            let idx = p_int;
            p_int += 1;
            (internals[idx].0, internals[idx].1, k + idx)
        };

        let par_id = (k + m) as u32;
        parent[n1] = par_id;
        parent[n2] = par_id;
        internals[m] = (w1 + w2, s1.min(s2));
    }

    let mut depth = [0u16; 128];
    for node in (0..(n_total - 1)).rev() {
        depth[node] = depth[parent[node] as usize] + 1;
    }
    for s in 0..k {
        out_depths[leaves[s].1 as usize] = depth[s];
    }
}

/// 复用 scratch 的双队列霍夫曼建树核（`k <= 64` 自动走零分配栈路径）。
pub fn two_queue_huffman_depths_with_scratch(
    raw_weights: &[f64],
    out_depths: &mut [u16],
    sc: &mut HuffmanScratch,
) {
    let k = raw_weights.len();
    assert_eq!(out_depths.len(), k);
    if k == 0 {
        return;
    }
    if k == 1 {
        out_depths[0] = 0;
        return;
    }
    if k <= 64 {
        two_queue_huffman_depths_small(raw_weights, out_depths);
        return;
    }

    sc.leaves.clear();
    if sc.leaves.capacity() < k {
        sc.leaves.reserve(k - sc.leaves.capacity());
    }
    for (idx, &rw) in raw_weights.iter().enumerate() {
        let w = if rw.is_finite() && rw > 0.0 {
            rw
        } else {
            HUFF_EPS
        };
        sc.leaves.push((w, idx as u32));
    }
    sc.leaves
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let n_total = 2 * k - 1;
    sc.internals.clear();
    if sc.internals.capacity() < k - 1 {
        sc.internals.reserve((k - 1) - sc.internals.capacity());
    }
    sc.parent.clear();
    sc.parent.resize(n_total, 0u32);

    let leaves = &sc.leaves;
    let internals = &mut sc.internals;
    let parent = &mut sc.parent;
    let mut p_leaf = 0usize;
    let mut p_int = 0usize;

    for m in 0..(k - 1) {
        let pick_one =
            |p_leaf: &mut usize, p_int: &mut usize, internals: &[(f64, u32)]| -> (f64, u32, usize) {
                let take_leaf = if *p_leaf < k && *p_int < internals.len() {
                    let lf = leaves[*p_leaf];
                    let nd = internals[*p_int];
                    lf.0.total_cmp(&nd.0).then_with(|| lf.1.cmp(&nd.1)) != Ordering::Greater
                } else {
                    *p_leaf < k
                };
                if take_leaf {
                    let idx = *p_leaf;
                    *p_leaf += 1;
                    (leaves[idx].0, leaves[idx].1, idx)
                } else {
                    let idx = *p_int;
                    *p_int += 1;
                    (internals[idx].0, internals[idx].1, k + idx)
                }
            };

        let (w1, s1, n1) = pick_one(&mut p_leaf, &mut p_int, internals);
        let (w2, s2, n2) = pick_one(&mut p_leaf, &mut p_int, internals);
        let par_id = (k + m) as u32;
        parent[n1] = par_id;
        parent[n2] = par_id;
        internals.push((w1 + w2, s1.min(s2)));
    }

    sc.depth.clear();
    sc.depth.resize(n_total, 0u16);
    for node in (0..(n_total - 1)).rev() {
        sc.depth[node] = sc.depth[sc.parent[node] as usize] + 1;
    }
    for s in 0..k {
        out_depths[sc.leaves[s].1 as usize] = sc.depth[s];
    }
}

/// O(K log K) 排序 + O(K) 双队列构建真实霍夫曼二叉树，输出整数码长 `out_depths[0..k]`。
/// 平局严格按最小原始叶子下标 `min_sym` 确定性破除；零权重叶子赋予极小正底数 `HUFF_EPS`，
/// 严格满足 Kraft 等式 `sum 2^{-L_i} == 1.0`。
pub fn two_queue_huffman_depths(raw_weights: &[f64], out_depths: &mut [u16]) {
    let k = raw_weights.len();
    assert_eq!(out_depths.len(), k);
    if k == 0 {
        return;
    }
    if k == 1 {
        out_depths[0] = 0;
        return;
    }
    if k <= 64 {
        two_queue_huffman_depths_small(raw_weights, out_depths);
        return;
    }
    let mut sc = HuffmanScratch::new();
    two_queue_huffman_depths_with_scratch(raw_weights, out_depths, &mut sc);
}

/// 计算整数台阶序列的 10 个专用跃迁动力学指标。
/// `lower_is_better = true` 用于码长序列（码长缩短 = 向树根晋升）；
/// `lower_is_better = false` 用于多空/真假跨树码长差序列（差值增大 = 多头座次晋升）。
pub fn compute_jump_kinetics(seq: &[f32], lower_is_better: bool) -> [f32; 10] {
    let n = seq.len();
    if n < 4 {
        return [f32::NAN; 10];
    }
    let mut n_steps = 0usize;
    let mut jmp_cnt = 0usize;
    let mut up_cnt = 0usize;
    let mut big2_cnt = 0usize;
    let mut max_promo = f32::NEG_INFINITY;
    let mut max_demo = f32::NEG_INFINITY;
    let mut abs_step_sum = 0.0f32;

    let mut best_val = if lower_is_better {
        f32::INFINITY
    } else {
        f32::NEG_INFINITY
    };
    let mut n_valid = 0usize;
    let mut last_valid = f32::NAN;

    for i in 0..n {
        let v = seq[i];
        if v.is_finite() {
            n_valid += 1;
            last_valid = v;
            if lower_is_better {
                if v < best_val {
                    best_val = v;
                }
            } else if v > best_val {
                best_val = v;
            }
            if i > 0 && seq[i - 1].is_finite() {
                let prev = seq[i - 1];
                let promo = if lower_is_better { prev - v } else { v - prev };
                let abs_d = promo.abs();
                n_steps += 1;
                if abs_d > 0.5 {
                    jmp_cnt += 1;
                }
                if promo > 0.5 {
                    up_cnt += 1;
                }
                if abs_d > 1.5 {
                    big2_cnt += 1;
                }
                if promo > max_promo {
                    max_promo = promo;
                }
                let demo = -promo;
                if demo > max_demo {
                    max_demo = demo;
                }
                abs_step_sum += abs_d;
            }
        }
    }

    if n_valid < 4 || n_steps == 0 {
        return [f32::NAN; 10];
    }

    let k_win = if n >= 32 { 3 } else { 2 };
    let (mut open_sum, mut open_n) = (0.0f32, 0usize);
    let (mut tail_sum, mut tail_n) = (0.0f32, 0usize);
    for i in 0..k_win {
        if seq[i].is_finite() {
            open_sum += seq[i];
            open_n += 1;
        }
        let ti = n - 1 - i;
        if seq[ti].is_finite() {
            tail_sum += seq[ti];
            tail_n += 1;
        }
    }
    let net_promo = if open_n > 0 && tail_n > 0 {
        let om = open_sum / open_n as f32;
        let tm = tail_sum / tail_n as f32;
        if lower_is_better {
            om - tm
        } else {
            tm - om
        }
    } else {
        f32::NAN
    };

    let tail_vs_best = if lower_is_better {
        last_valid - best_val
    } else {
        best_val - last_valid
    };
    let best_seat_signed = if lower_is_better { -best_val } else { best_val };

    let inv_steps = 1.0 / n_steps as f32;
    [
        jmp_cnt as f32 * inv_steps,
        up_cnt as f32 * inv_steps,
        big2_cnt as f32 * inv_steps,
        max_promo.max(0.0),
        max_demo.max(0.0),
        max_promo.max(0.0) - max_demo.max(0.0),
        net_promo,
        abs_step_sum * inv_steps,
        best_seat_signed,
        tail_vs_best,
    ]
}

/// 针对全有效列（95%+ 基础列）预计算的 FWL 正交基缓存，避免对 6,620 列重复跑 Modified Gram-Schmidt。
pub struct FwlFullCache {
    pub ind_clamped: Vec<u8>,
    pub ind_g_inv: [f64; 32],
    pub q_sz: Vec<Vec<f64>>,
    pub q_ind: Vec<Vec<f64>>,
}

impl FwlFullCache {
    pub fn new(ind: &[u8], ctrl3: &[[f64; 3]]) -> Self {
        let n = ind.len();
        let ind_clamped: Vec<u8> = ind.iter().map(|&g| g.min(31)).collect();
        let mut ind_g_cnt = [0usize; 32];
        for &g in &ind_clamped {
            ind_g_cnt[g as usize] += 1;
        }
        let mut ind_g_inv = [0.0f64; 32];
        for g in 0..32 {
            if ind_g_cnt[g] > 0 {
                ind_g_inv[g] = 1.0 / ind_g_cnt[g] as f64;
            }
        }

        let build_q = |use_ind: bool| -> Vec<Vec<f64>> {
            let mut g_cnt = [0usize; 32];
            let mut g_sx = [[0.0f64; 3]; 32];
            for i in 0..n {
                let g = if use_ind { ind_clamped[i] as usize } else { 0 };
                g_cnt[g] += 1;
                g_sx[g][0] += ctrl3[i][0];
                g_sx[g][1] += ctrl3[i][1];
                g_sx[g][2] += ctrl3[i][2];
            }
            for g in 0..32 {
                if g_cnt[g] > 0 {
                    let inv = 1.0 / g_cnt[g] as f64;
                    g_sx[g][0] *= inv;
                    g_sx[g][1] *= inv;
                    g_sx[g][2] *= inv;
                }
            }
            let mut rx = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
            for i in 0..n {
                let g = if use_ind { ind_clamped[i] as usize } else { 0 };
                rx[0][i] = ctrl3[i][0] - g_sx[g][0];
                rx[1][i] = ctrl3[i][1] - g_sx[g][1];
                rx[2][i] = ctrl3[i][2] - g_sx[g][2];
            }
            let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(3);
            for c in 0..3 {
                let mut v = std::mem::take(&mut rx[c]);
                for q in &q_cols {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot += q[i] * v[i];
                    }
                    for i in 0..n {
                        v[i] -= dot * q[i];
                    }
                }
                let mut norm2 = 0.0f64;
                for i in 0..n {
                    norm2 += v[i] * v[i];
                }
                if norm2 > 1e-12 {
                    let inv_norm = 1.0 / norm2.sqrt();
                    for i in 0..n {
                        v[i] *= inv_norm;
                    }
                    q_cols.push(v);
                }
            }
            q_cols
        };

        let q_sz = build_q(false);
        let q_ind = build_q(true);
        Self {
            ind_clamped,
            ind_g_inv,
            q_sz,
            q_ind,
        }
    }
}

/// 线程复用 FWL 缓冲（通过 `rayon::for_each_init` 生命周期管理，结束后即时释放，无常驻 TLS）。
pub struct FwlScratch {
    mask: Vec<bool>,
    y: Vec<f64>,
    ry: Vec<f64>,
    rx: [Vec<f64>; 3],
}

impl FwlScratch {
    pub fn new(n: usize) -> Self {
        Self {
            mask: vec![false; n],
            y: vec![0.0f64; n],
            ry: vec![0.0f64; n],
            rx: [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]],
        }
    }
}

#[inline]
fn zscore_all_valid_to_f32(vals: &[f64], dst: &mut [f32]) {
    let n = vals.len();
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += vals[i];
    }
    let mean = sum / n as f64;
    let mut var = 0.0f64;
    for i in 0..n {
        let d = vals[i] - mean;
        var += d * d;
    }
    let std = (var / n as f64).sqrt();
    if std < 1e-12 {
        dst.fill(0.0);
        return;
    }
    let inv = 1.0 / std;
    for i in 0..n {
        dst[i] = ((vals[i] - mean) * inv) as f32;
    }
}

#[inline]
fn zscore_masked_to_f32(vals: &[f64], mask: &[bool], dst: &mut [f32]) {
    let n = vals.len();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n {
        if mask[i] && vals[i].is_finite() {
            sum += vals[i];
            cnt += 1;
        }
    }
    if cnt < 2 {
        dst.fill(f32::NAN);
        return;
    }
    let mean = sum / cnt as f64;
    let mut var = 0.0f64;
    for i in 0..n {
        if mask[i] && vals[i].is_finite() {
            let d = vals[i] - mean;
            var += d * d;
        }
    }
    let std = (var / cnt as f64).sqrt();
    if std < 1e-12 {
        for i in 0..n {
            dst[i] = if mask[i] { 0.0 } else { f32::NAN };
        }
        return;
    }
    let inv = 1.0 / std;
    for i in 0..n {
        if mask[i] && vals[i].is_finite() {
            dst[i] = ((vals[i] - mean) * inv) as f32;
        } else {
            dst[i] = f32::NAN;
        }
    }
}

/// 零堆分配 + 全有效列预计算正交基加速的 FWL 截面三变体计算（与原实现逐位一致）。
pub fn compute_cs_variants_fast(
    raw_col: &[f32],
    ctrl3: &[[f64; 3]],
    cache: &FwlFullCache,
    sc: &mut FwlScratch,
    out_zsc: &mut [f32],
    out_res_sz: &mut [f32],
    out_res_ind: &mut [f32],
) {
    let n = raw_col.len();
    let mut n_valid = 0usize;
    let mut sum_y = 0.0f64;
    for i in 0..n {
        let v = raw_col[i];
        if v.is_finite() {
            let vf = v as f64;
            sc.mask[i] = true;
            sc.y[i] = vf;
            sum_y += vf;
            n_valid += 1;
        } else {
            sc.mask[i] = false;
            sc.y[i] = 0.0;
        }
    }
    if n_valid < 5 {
        out_zsc.fill(f32::NAN);
        out_res_sz.fill(f32::NAN);
        out_res_ind.fill(f32::NAN);
        return;
    }

    let ind_c = &cache.ind_clamped;

    if n_valid == n {
        // 全有效列极速路径（直接复用预计算 MGS 正交基，纯点积与 AXPY，AVX-512 自动向量化）
        let mean_y = sum_y / n as f64;
        let mut var_y = 0.0f64;
        for i in 0..n {
            let d = sc.y[i] - mean_y;
            sc.ry[i] = d;
            var_y += d * d;
        }
        let std_y = (var_y / n as f64).sqrt();
        if std_y < 1e-12 {
            out_zsc.fill(0.0);
        } else {
            let inv = 1.0 / std_y;
            for i in 0..n {
                out_zsc[i] = (sc.ry[i] * inv) as f32;
            }
        }

        // res_sz: ry 已是 y - mean_y，直接投影去掉 q_sz
        for q in &cache.q_sz {
            let mut dot = 0.0f64;
            for i in 0..n {
                dot += q[i] * sc.ry[i];
            }
            for i in 0..n {
                sc.ry[i] -= dot * q[i];
            }
        }
        zscore_all_valid_to_f32(&sc.ry, out_res_sz);

        // res_ind: 组内去均值，再投影去掉 q_ind
        let mut g_sy = [0.0f64; 32];
        for i in 0..n {
            g_sy[ind_c[i] as usize] += sc.y[i];
        }
        for g in 0..32 {
            g_sy[g] *= cache.ind_g_inv[g];
        }
        for i in 0..n {
            sc.ry[i] = sc.y[i] - g_sy[ind_c[i] as usize];
        }
        for q in &cache.q_ind {
            let mut dot = 0.0f64;
            for i in 0..n {
                dot += q[i] * sc.ry[i];
            }
            for i in 0..n {
                sc.ry[i] -= dot * q[i];
            }
        }
        zscore_all_valid_to_f32(&sc.ry, out_res_ind);
        return;
    }

    // 含缺失值列的通用精确路径（零堆分配，复用 sc）
    zscore_masked_to_f32(&sc.y, &sc.mask, out_zsc);

    for (use_ind, dst) in [(false, out_res_sz), (true, out_res_ind)] {
        let mut g_cnt = [0usize; 32];
        let mut g_sy = [0.0f64; 32];
        let mut g_sx = [[0.0f64; 3]; 32];
        for i in 0..n {
            if sc.mask[i] {
                let g = if use_ind { ind_c[i] as usize } else { 0 };
                g_cnt[g] += 1;
                g_sy[g] += sc.y[i];
                g_sx[g][0] += ctrl3[i][0];
                g_sx[g][1] += ctrl3[i][1];
                g_sx[g][2] += ctrl3[i][2];
            }
        }
        for g in 0..32 {
            if g_cnt[g] > 0 {
                let inv = 1.0 / g_cnt[g] as f64;
                g_sy[g] *= inv;
                g_sx[g][0] *= inv;
                g_sx[g][1] *= inv;
                g_sx[g][2] *= inv;
            }
        }
        for i in 0..n {
            if sc.mask[i] {
                let g = if use_ind { ind_c[i] as usize } else { 0 };
                sc.ry[i] = sc.y[i] - g_sy[g];
                sc.rx[0][i] = ctrl3[i][0] - g_sx[g][0];
                sc.rx[1][i] = ctrl3[i][1] - g_sx[g][1];
                sc.rx[2][i] = ctrl3[i][2] - g_sx[g][2];
            } else {
                sc.ry[i] = 0.0;
                sc.rx[0][i] = 0.0;
                sc.rx[1][i] = 0.0;
                sc.rx[2][i] = 0.0;
            }
        }
        let mut q_valid = [false; 3];
        for c in 0..3 {
            for prev in 0..c {
                if !q_valid[prev] {
                    continue;
                }
                let (left, right) = sc.rx.split_at_mut(c);
                let q = &left[prev];
                let v = &mut right[0];
                let mut dot = 0.0f64;
                for i in 0..n {
                    dot += q[i] * v[i];
                }
                for i in 0..n {
                    v[i] -= dot * q[i];
                }
            }
            let v = &mut sc.rx[c];
            let mut norm2 = 0.0f64;
            for i in 0..n {
                norm2 += v[i] * v[i];
            }
            if norm2 > 1e-12 {
                let inv_norm = 1.0 / norm2.sqrt();
                for i in 0..n {
                    v[i] *= inv_norm;
                }
                let mut dot_y = 0.0f64;
                for i in 0..n {
                    dot_y += v[i] * sc.ry[i];
                }
                for i in 0..n {
                    sc.ry[i] -= dot_y * v[i];
                }
                q_valid[c] = true;
            }
        }
        zscore_masked_to_f32(&sc.ry, &sc.mask, dst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BinaryHeap;

    fn heap_huffman_depths_ref(raw_weights: &[f64]) -> Vec<u16> {
        let k = raw_weights.len();
        if k == 0 {
            return Vec::new();
        }
        if k == 1 {
            return vec![0u16];
        }
        #[derive(Clone, Copy)]
        struct Item {
            w: f64,
            min_sym: u32,
            node: usize,
        }
        impl PartialEq for Item {
            fn eq(&self, other: &Self) -> bool {
                self.w.to_bits() == other.w.to_bits()
                    && self.min_sym == other.min_sym
                    && self.node == other.node
            }
        }
        impl Eq for Item {}
        impl PartialOrd for Item {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Item {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .w
                    .total_cmp(&self.w)
                    .then_with(|| other.min_sym.cmp(&self.min_sym))
                    .then_with(|| other.node.cmp(&self.node))
            }
        }
        let n_total = 2 * k - 1;
        let mut parent = vec![0usize; n_total];
        let mut heap = BinaryHeap::with_capacity(k);
        for (idx, &rw) in raw_weights.iter().enumerate() {
            let w = if rw.is_finite() && rw > 0.0 { rw } else { HUFF_EPS };
            heap.push(Item {
                w,
                min_sym: idx as u32,
                node: idx,
            });
        }
        for m in 0..(k - 1) {
            let a = heap.pop().unwrap();
            let b = heap.pop().unwrap();
            let par = k + m;
            parent[a.node] = par;
            parent[b.node] = par;
            heap.push(Item {
                w: a.w + b.w,
                min_sym: a.min_sym.min(b.min_sym),
                node: par,
            });
        }
        let mut depth = vec![0u16; n_total];
        for node in (0..(n_total - 1)).rev() {
            depth[node] = depth[parent[node]] + 1;
        }
        depth[..k].to_vec()
    }

    fn kraft_sum(depths: &[u16]) -> f64 {
        depths
            .iter()
            .map(|&d| {
                if d < 1022 {
                    f64::from_bits((1023u64 - d as u64) << 52)
                } else {
                    (-(d as i32) as f64).exp2()
                }
            })
            .sum()
    }

    #[test]
    fn two_queue_small_and_large_match_heap_exact() {
        let small = [0.0, 5.0, 5.0, 12.5, 100.0, 0.0, 3.2, 40.0, 5.0, f64::NAN, 18.0];
        let mut qd = vec![0u16; small.len()];
        two_queue_huffman_depths(&small, &mut qd);
        assert_eq!(qd, heap_huffman_depths_ref(&small));
        assert!((kraft_sum(&qd) - 1.0).abs() < 1e-12);

        let large: Vec<f64> = (0..120).map(|i| ((i * 37) % 19) as f64).collect();
        let mut qd_l = vec![0u16; large.len()];
        let mut sc = HuffmanScratch::new();
        two_queue_huffman_depths_with_scratch(&large, &mut qd_l, &mut sc);
        assert_eq!(qd_l, heap_huffman_depths_ref(&large));
        assert!((kraft_sum(&qd_l) - 1.0).abs() < 1e-12);
    }
}
