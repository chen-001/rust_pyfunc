//! 真实二叉霍夫曼树构建（精确整数码长 L_P(x)、Kraft 恒等式 = 1、最小符号编号确定性破平局）与串台互译核。

pub const MAX_K: usize = 64;
const MAX_NODES: usize = 2 * MAX_K - 1;

#[derive(Clone, Copy)]
pub struct HuffDict {
    pub k: usize,
    pub valid: bool,
    pub min_lp: u8,
    pub max_lp: u8,
    pub max_active_depth: u8,
    pub lengths: [u8; MAX_K],
    pub lengths_f64: [f64; MAX_K],
    pub probs: [f64; MAX_K],
    pub raw_probs: [f64; MAX_K],
    pub neg_log2_probs: [f64; MAX_K],
    pub ent_bits: f64,
    pub self_len: f64,
    pub self_step_redund: f64,
}

impl Default for HuffDict {
    fn default() -> Self {
        Self {
            k: 0,
            valid: false,
            min_lp: 0,
            max_lp: 0,
            max_active_depth: 0,
            lengths: [0u8; MAX_K],
            lengths_f64: [0.0; MAX_K],
            probs: [0.0; MAX_K],
            raw_probs: [0.0; MAX_K],
            neg_log2_probs: [0.0; MAX_K],
            ent_bits: f64::NAN,
            self_len: f64::NAN,
            self_step_redund: f64::NAN,
        }
    }
}

#[inline(always)]
fn node_less(a: u8, b: u8, weights: &[f64; MAX_NODES], min_sym: &[u8; MAX_NODES]) -> bool {
    let wa = weights[a as usize];
    let wb = weights[b as usize];
    wa < wb || (wa == wb && min_sym[a as usize] < min_sym[b as usize])
}

#[inline(always)]
fn heap_sift_down(
    heap: &mut [u8; MAX_K],
    len: usize,
    mut pos: usize,
    weights: &[f64; MAX_NODES],
    min_sym: &[u8; MAX_NODES],
) {
    loop {
        let left = 2 * pos + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut smallest = left;
        if right < len && node_less(heap[right], heap[left], weights, min_sym) {
            smallest = right;
        }
        if node_less(heap[smallest], heap[pos], weights, min_sym) {
            heap.swap(pos, smallest);
            pos = smallest;
        } else {
            break;
        }
    }
}

#[inline(always)]
fn heap_pop(
    heap: &mut [u8; MAX_K],
    len: &mut usize,
    weights: &[f64; MAX_NODES],
    min_sym: &[u8; MAX_NODES],
) -> u8 {
    let top = heap[0];
    *len -= 1;
    if *len > 0 {
        heap[0] = heap[*len];
        heap_sift_down(heap, *len, 0, weights, min_sym);
    }
    top
}

/// 原地零拷贝构建真实二叉霍夫曼树并预计算 `neg_log2_probs` / `lengths_f64` / `min_lp` / `max_lp`，
/// 彻底消除 `eval_cross` 内上亿次 `log2()` 与 `u8->f64` 转换以及结构体大块按值拷贝。
pub fn build_huff_dict_into(
    raw_weights: &[f64],
    raw_event_count: u32,
    min_events: u32,
    eps: f64,
    out: &mut HuffDict,
) {
    let k = raw_weights.len();
    if k < 2 || k > MAX_K || raw_event_count < min_events {
        out.k = 0;
        out.valid = false;
        return;
    }
    let mut sum_w = 0.0f64;
    for i in 0..k {
        let w = raw_weights[i];
        if w.is_finite() && w > 0.0 {
            sum_w += w;
        }
    }
    if !sum_w.is_finite() || sum_w <= 0.0 {
        out.k = 0;
        out.valid = false;
        return;
    }

    out.k = k;
    out.valid = true;

    let denom = 1.0 + (k as f64) * eps;
    let mut p_sum = 0.0f64;
    for s in 0..k {
        let rw = if raw_weights[s].is_finite() && raw_weights[s] > 0.0 {
            raw_weights[s] / sum_w
        } else {
            0.0
        };
        out.raw_probs[s] = rw;
        let ps = (rw + eps) / denom;
        out.probs[s] = ps;
        p_sum += ps;
    }
    let inv_p = 1.0 / p_sum;
    for s in 0..k {
        out.probs[s] *= inv_p;
    }

    let mut node_w = [0.0f64; MAX_NODES];
    let mut node_min_sym = [0u8; MAX_NODES];
    let mut parent = [u8::MAX; MAX_NODES];
    let mut heap = [0u8; MAX_K];
    let mut heap_len = k;

    for s in 0..k {
        node_w[s] = out.probs[s];
        node_min_sym[s] = s as u8;
        heap[s] = s as u8;
    }
    let half = heap_len / 2;
    for pos in (0..half).rev() {
        heap_sift_down(&mut heap, heap_len, pos, &node_w, &node_min_sym);
    }

    let n_merges = k - 1;
    for step in 0..n_merges {
        let a = heap_pop(&mut heap, &mut heap_len, &node_w, &node_min_sym);
        let b = heap[0];
        let u = (k + step) as u8;
        let ui = u as usize;
        node_w[ui] = node_w[a as usize] + node_w[b as usize];
        node_min_sym[ui] = node_min_sym[a as usize].min(node_min_sym[b as usize]);
        parent[a as usize] = u;
        parent[b as usize] = u;
        // 融合第二次 pop + push 为单次 replace_top + sift_down，堆操作减少 33% 且树形 100% 逐位一致
        heap[0] = u;
        heap_sift_down(&mut heap, heap_len, 0, &node_w, &node_min_sym);
    }

    let root = 2 * k - 2;
    let mut depth = [0u8; MAX_NODES];
    for idx in (0..root).rev() {
        depth[idx] = depth[parent[idx] as usize] + 1;
    }

    let p_zero = (eps / denom) * inv_p;
    let nlp_zero = if p_zero > 0.0 { -p_zero.log2() } else { 0.0 };

    let mut ent = 0.0f64;
    let mut slen = 0.0f64;
    let mut max_act = 0u8;
    let mut min_lp = u8::MAX;
    let mut max_lp = 0u8;
    for s in 0..k {
        let l = depth[s];
        out.lengths[s] = l;
        let lf = l as f64;
        out.lengths_f64[s] = lf;
        if l < min_lp {
            min_lp = l;
        }
        if l > max_lp {
            max_lp = l;
        }
        let p = out.probs[s];
        let is_pos = raw_weights[s].is_finite() && raw_weights[s] > 0.0;
        let nlp = if is_pos {
            if p > 0.0 { -p.log2() } else { 0.0 }
        } else {
            nlp_zero
        };
        out.neg_log2_probs[s] = nlp;
        ent += p * nlp;
        slen += p * lf;
        if raw_weights[s] > 0.0 && l > max_act {
            max_act = l;
        }
    }
    out.min_lp = min_lp;
    out.max_lp = max_lp;
    out.ent_bits = ent;
    out.self_len = slen;
    out.self_step_redund = slen - ent;
    out.max_active_depth = max_act;
}

#[inline]
pub fn build_huff_dict(
    raw_weights: &[f64],
    raw_event_count: u32,
    min_events: u32,
    eps: f64,
) -> HuffDict {
    let mut out = HuffDict::default();
    build_huff_dict_into(raw_weights, raw_event_count, min_events, eps, &mut out);
    out
}

#[inline]
pub fn kraft_sum(dict: &HuffDict) -> f64 {
    if !dict.valid {
        return f64::NAN;
    }
    let mut s = 0.0f64;
    for i in 0..dict.k {
        s += 2.0_f64.powi(-(dict.lengths[i] as i32));
    }
    s
}

#[derive(Clone, Copy, Default)]
pub struct CrossEval {
    pub valid: bool,
    pub cross_len: f64,
    pub excess_bits: f64,
    pub step_redund: f64,
    pub net_step_diff: f64,
    pub kl_div: f64,
    pub l2_dist: f64,
    pub abs_ent_diff: f64,
    pub rare_mid: f64,
    pub rare_deep: f64,
}

/// 完整版串台互译（含 `l2_dist` 与 `abs_ent_diff`，供审计核对使用）。
#[inline]
pub fn eval_cross(target: &HuffDict, code_book: &HuffDict, d_mid: u8, d_deep: u8) -> CrossEval {
    if !target.valid || !code_book.valid || target.k != code_book.k {
        return CrossEval::default();
    }
    let k = target.k;
    let floor_tail = code_book.min_lp.saturating_add(1).min(code_book.max_lp);
    let eff_deep = d_deep.min(code_book.max_lp).max(floor_tail);
    let eff_mid = d_mid.min(eff_deep.saturating_sub(1)).max(floor_tail);

    let q_arr = &target.probs[..k];
    let p_arr = &code_book.probs[..k];
    let lf_arr = &code_book.lengths_f64[..k];
    let nlp_arr = &code_book.neg_log2_probs[..k];
    let lp_arr = &code_book.lengths[..k];

    let mut cross_len = 0.0f64;
    let mut cross_ent = 0.0f64;
    let mut l2_sq = 0.0f64;
    let mut rare_mid = 0.0f64;
    let mut rare_deep = 0.0f64;

    for s in 0..k {
        let q = q_arr[s];
        let p = p_arr[s];
        let lp = lp_arr[s];
        cross_len += q * lf_arr[s];
        cross_ent += q * nlp_arr[s];
        let diff = q - p;
        l2_sq += diff * diff;
        if lp >= eff_mid {
            rare_mid += q;
        }
        if lp >= eff_deep {
            rare_deep += q;
        }
    }

    let excess_bits = (cross_len - target.self_len).max(0.0);
    let kl_div = (cross_ent - target.ent_bits).max(0.0);
    let step_redund = cross_len - cross_ent;
    let net_step_diff = excess_bits - kl_div;

    CrossEval {
        valid: true,
        cross_len,
        excess_bits,
        step_redund,
        net_step_diff,
        kl_div,
        l2_dist: l2_sq.sqrt(),
        abs_ent_diff: (target.ent_bits - code_book.ent_bits).abs(),
        rare_mid,
        rare_deep,
    }
}

/// 因子合成高速版串台互译（跳过无用的 `l2_dist`、`sqrt`、`abs_ent_diff`，零 `log2` 调用）。
#[inline(always)]
pub fn eval_cross_fast(target: &HuffDict, code_book: &HuffDict, d_mid: u8, d_deep: u8) -> CrossEval {
    if !target.valid || !code_book.valid || target.k != code_book.k {
        return CrossEval::default();
    }
    let k = target.k;
    let floor_tail = code_book.min_lp.saturating_add(1).min(code_book.max_lp);
    let eff_deep = d_deep.min(code_book.max_lp).max(floor_tail);
    let eff_mid = d_mid.min(eff_deep.saturating_sub(1)).max(floor_tail);

    let q_arr = &target.probs[..k];
    let lf_arr = &code_book.lengths_f64[..k];
    let nlp_arr = &code_book.neg_log2_probs[..k];
    let lp_arr = &code_book.lengths[..k];

    let mut cross_len = 0.0f64;
    let mut cross_ent = 0.0f64;
    let mut rare_mid = 0.0f64;
    let mut rare_deep = 0.0f64;

    for s in 0..k {
        let q = q_arr[s];
        let lp = lp_arr[s];
        cross_len += q * lf_arr[s];
        cross_ent += q * nlp_arr[s];
        if lp >= eff_mid {
            rare_mid += q;
        }
        if lp >= eff_deep {
            rare_deep += q;
        }
    }

    let excess_bits = (cross_len - target.self_len).max(0.0);
    let kl_div = (cross_ent - target.ent_bits).max(0.0);
    let step_redund = cross_len - cross_ent;
    let net_step_diff = excess_bits - kl_div;

    CrossEval {
        valid: true,
        cross_len,
        excess_bits,
        step_redund,
        net_step_diff,
        kl_div,
        l2_dist: 0.0,
        abs_ent_diff: 0.0,
        rare_mid,
        rare_deep,
    }
}

/// 动态 48×5m 专用极速串台互译（仅需 `excess_bits` 与 `step_redund`，纯双点积无分支）。
#[inline(always)]
pub fn eval_cross_dyn(target: &HuffDict, code_book: &HuffDict) -> Option<(f64, f64)> {
    if !target.valid || !code_book.valid || target.k != code_book.k {
        return None;
    }
    let k = target.k;
    let q_arr = &target.probs[..k];
    let lf_arr = &code_book.lengths_f64[..k];
    let nlp_arr = &code_book.neg_log2_probs[..k];

    let mut cross_len = 0.0f64;
    let mut cross_ent = 0.0f64;
    for s in 0..k {
        let q = q_arr[s];
        cross_len += q * lf_arr[s];
        cross_ent += q * nlp_arr[s];
    }
    let excess_bits = (cross_len - target.self_len).max(0.0);
    let step_redund = cross_len - cross_ent;
    Some((excess_bits, step_redund))
}

/// L5 25圈层专用极速串台互译（仅需 `excess_bits`, `step_redund`, `rare_mid`）。
#[inline(always)]
pub fn eval_cross_cohort(
    target: &HuffDict,
    code_book: &HuffDict,
    d_mid: u8,
    d_deep: u8,
) -> Option<(f64, f64, f64)> {
    if !target.valid || !code_book.valid || target.k != code_book.k {
        return None;
    }
    let k = target.k;
    let floor_tail = code_book.min_lp.saturating_add(1).min(code_book.max_lp);
    let eff_deep = d_deep.min(code_book.max_lp).max(floor_tail);
    let eff_mid = d_mid.min(eff_deep.saturating_sub(1)).max(floor_tail);

    let q_arr = &target.probs[..k];
    let lf_arr = &code_book.lengths_f64[..k];
    let nlp_arr = &code_book.neg_log2_probs[..k];
    let lp_arr = &code_book.lengths[..k];

    let mut cross_len = 0.0f64;
    let mut cross_ent = 0.0f64;
    let mut rare_mid = 0.0f64;

    for s in 0..k {
        let q = q_arr[s];
        cross_len += q * lf_arr[s];
        cross_ent += q * nlp_arr[s];
        if lp_arr[s] >= eff_mid {
            rare_mid += q;
        }
    }
    let excess_bits = (cross_len - target.self_len).max(0.0);
    let step_redund = cross_len - cross_ent;
    Some((excess_bits, step_redund, rare_mid))
}
