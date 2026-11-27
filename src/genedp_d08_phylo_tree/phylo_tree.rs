//! 演化树（Phylogenetic Tree）构建引擎与拓扑/支系/树枝跃迁特征提取器。
//! 包含：
//! 1. 精确全矩阵 UPGMA 有根超度量演化树 (`build_exact_upgma`)
//! 2. 精确全矩阵 Saitou-Nei Neighbor-Joining 无根演化树 + 树直径中点定根 (`build_exact_nj`)
//! 3. 精确 Kruskal 最小生成演化骨架 + O(N) 精确树割点中介度 (`build_mst_and_extract`)
//! 4. 全市场 5100+ 股稀疏精确距离层次合并树 (`build_sparse_upgma`)
//! 5. 全市场 5100+ 股 30 锚点导引分层 NJ 自由枝长演化树 (`build_hierarchical_phylo`)
//! 6. 单树 22 维生态位/支系纯度/同枝背离特征 + MST 10 维骨架特征 + 双树对比 14 维树枝跃迁特征。

use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const N_TREE_FEATS: usize = 22;
pub const N_MST_FEATS: usize = 10;
pub const N_JUMP_FEATS: usize = 14;

pub const TREE_FEAT_NAMES: [&str; N_TREE_FEATS] = [
    "term_len",
    "term_rel_clade",
    "sister_dist",
    "root_tip_div",
    "internal_ratio",
    "node_depth",
    "local_colless",
    "sibling_size_asym",
    "clade8_height",
    "clade8_disp",
    "clade4_pur",
    "clade8_pur",
    "clade16_pur",
    "clade32_pur",
    "clade8_cap_diff",
    "clade8_ret_div",
    "clade16_ret_div",
    "clade8_flow_div",
    "clade16_flow_div",
    "clade8_amt_div",
    "clade8_ret_mean",
    "clade8_flow_mean",
];

pub const MST_FEAT_NAMES: [&str; N_MST_FEATS] = [
    "mst_deg",
    "mst_min_edge",
    "mst_mean_edge",
    "mst_max_ratio",
    "mst_core_dist",
    "mst_between",
    "mst_pur",
    "mst_ret_div",
    "mst_flow_div",
    "mst_nb_ret",
];

pub const JUMP_FEAT_NAMES: [&str; N_JUMP_FEATS] = [
    "jump_jacc8",
    "jump_jacc16",
    "jump_jacc32",
    "jump_sister_far",
    "jump_term_delta",
    "jump_depth_delta",
    "jump_div_delta",
    "jump_colless_delta",
    "jump_pur_delta",
    "jump_to_hot_ret",
    "jump_to_hot_flow",
    "jump_to_hot_amt",
    "jump_cap_shift",
    "jump_ret_lag_new",
];

/// 用于提取支系纯度与同枝背离的横截面节点属性（长度为局部有效叶节点数 `m`）
#[derive(Clone, Copy)]
pub struct LeafMeta {
    pub global_idx: usize,
    pub ind_id: i32,   // 申万一级行业 1..=31（未知 <= 0）
    pub cap_tier: i32, // 行业内市值分档 0..=4（用于行业内树的分档纯度，防止恒等于 1）
    pub log_cap: f64,  // 昨日对数流通市值
    pub ret: f64,      // 当前时段收益率
    pub flow: f64,     // 当前时段主买净流入率
    pub log_amt: f64,  // 当前时段对数成交额
}

/// 统一的有根二叉演化树表示：
/// `0..n_leaves` 为叶节点，`n_leaves..total_nodes` 为内部合并节点，`root` 为根节点下标。
#[derive(Clone, Debug)]
pub struct RootedPhyloTree {
    pub n_leaves: usize,
    pub root: usize,
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub parent: Vec<usize>,
    pub branch_len: Vec<f64>, // 当前节点到其父节点的树枝长度（根节点为 0）
    pub height: Vec<f64>,     // 节点高度（UPGMA 超度量高度或子代累积最大枝长）
    // 预计算的 DFS 序与子树信息，加速 Clade 查询与跨树跃迁
    pub sub_size: Vec<usize>,
    pub tin: Vec<usize>,
    pub tout: Vec<usize>,
    pub euler_leaves: Vec<usize>, // 按 DFS 访问顺序排列的叶节点局部下标 0..n_leaves
    pub root_dist: Vec<f64>,      // 根到当前节点的树枝路径长度
    pub depth_steps: Vec<usize>,  // 根到当前节点的拓扑步数
    pub min_rd_leaf: Vec<usize>,  // 子树内 root_dist 最小的叶节点（平局取下标最小），使 nearest_sister_leaf O(1)
}

impl RootedPhyloTree {
    fn finalize_indexing(&mut self) {
        let tot = self.left.len();
        self.sub_size = vec![0; tot];
        self.tin = vec![0; tot];
        self.tout = vec![0; tot];
        self.euler_leaves = Vec::with_capacity(self.n_leaves);
        self.root_dist = vec![0.0; tot];
        self.depth_steps = vec![0; tot];
        self.min_rd_leaf = vec![usize::MAX; tot];
        if self.n_leaves == 0 {
            return;
        }
        // 非递归显式栈 DFS，避免极端毛毛虫树（深度 5000）栈溢出
        let mut stack: Vec<(usize, bool)> = Vec::with_capacity(tot * 2);
        stack.push((self.root, false));
        while let Some((u, visited)) = stack.pop() {
            if !visited {
                self.tin[u] = self.euler_leaves.len();
                if u < self.n_leaves {
                    self.euler_leaves.push(u);
                    self.sub_size[u] = 1;
                    self.tout[u] = self.euler_leaves.len();
                    self.min_rd_leaf[u] = u;
                } else {
                    stack.push((u, true));
                    let l = self.left[u];
                    let r = self.right[u];
                    self.root_dist[l] = self.root_dist[u] + self.branch_len[l];
                    self.root_dist[r] = self.root_dist[u] + self.branch_len[r];
                    self.depth_steps[l] = self.depth_steps[u] + 1;
                    self.depth_steps[r] = self.depth_steps[u] + 1;
                    // 右先入栈，使左先遍历
                    stack.push((r, false));
                    stack.push((l, false));
                }
            } else {
                let l = self.left[u];
                let r = self.right[u];
                self.sub_size[u] = self.sub_size[l] + self.sub_size[r];
                self.tout[u] = self.euler_leaves.len();
                let hl = self.height[l] + self.branch_len[l];
                let hr = self.height[r] + self.branch_len[r];
                if self.height[u] <= 0.0 {
                    self.height[u] = hl.max(hr);
                }
                let ml = self.min_rd_leaf[l];
                let mr = self.min_rd_leaf[r];
                let rdl = self.root_dist[ml];
                let rdr = self.root_dist[mr];
                self.min_rd_leaf[u] = if rdl < rdr || (rdl == rdr && ml < mr) {
                    ml
                } else {
                    mr
                };
            }
        }
    }

    /// 向上回溯找到包含叶节点 `leaf` 且叶节点数 `>= min_sz` 的最小祖先节点
    #[inline]
    pub fn find_clade_ancestor(&self, leaf: usize, min_sz: usize) -> usize {
        let mut u = leaf;
        while u != self.root && self.sub_size[u] < min_sz {
            let p = self.parent[u];
            if p == usize::MAX || p == u {
                break;
            }
            u = p;
        }
        u
    }

    /// 找到离叶节点 `leaf` 树上路径距离最近的另一叶节点及其路径距离（O(1) 查预计算 `min_rd_leaf`）
    #[inline]
    pub fn nearest_sister_leaf(&self, leaf: usize) -> (usize, f64) {
        if self.n_leaves <= 1 {
            return (leaf, 0.0);
        }
        let p = self.parent[leaf];
        let sib_sub = if self.left[p] == leaf {
            self.right[p]
        } else {
            self.left[p]
        };
        let best_leaf = self.min_rd_leaf[sib_sub];
        let best_rd = self.root_dist[best_leaf];
        let dist = (self.branch_len[leaf] + (best_rd - self.root_dist[p]).max(0.0)).max(0.0);
        (best_leaf, dist)
    }

    /// 计算两叶节点的树上路径距离（Patristic Distance）
    pub fn patristic_dist(&self, mut u: usize, mut v: usize) -> f64 {
        if u == v {
            return 0.0;
        }
        let du0 = self.root_dist[u];
        let dv0 = self.root_dist[v];
        while self.depth_steps[u] > self.depth_steps[v] {
            u = self.parent[u];
        }
        while self.depth_steps[v] > self.depth_steps[u] {
            v = self.parent[v];
        }
        while u != v {
            u = self.parent[u];
            v = self.parent[v];
        }
        (du0 + dv0 - 2.0 * self.root_dist[u]).max(0.0)
    }
}

#[derive(Clone, Copy)]
struct HeapPair {
    dist: f64,
    a: u32,
    b: u32,
}
impl PartialEq for HeapPair {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.a == other.a && self.b == other.b
    }
}
impl Eq for HeapPair {}
impl PartialOrd for HeapPair {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapPair {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap 是最大堆，反转比较以弹出最小 (dist, a, b)
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}

/// 1. 精确全矩阵 UPGMA 有根层次演化树（紧凑活跃矩阵 + Nearest-Neighbor 堆过滤，100% 逐位一致）
pub fn build_exact_upgma(m: usize, dist_mat: &[f64]) -> RootedPhyloTree {
    if m == 0 {
        return RootedPhyloTree {
            n_leaves: 0,
            root: 0,
            left: vec![],
            right: vec![],
            parent: vec![],
            branch_len: vec![],
            height: vec![],
            sub_size: vec![],
            tin: vec![],
            tout: vec![],
            euler_leaves: vec![],
            root_dist: vec![],
            depth_steps: vec![],
            min_rd_leaf: vec![],
        };
    }
    if m == 1 {
        let mut t = RootedPhyloTree {
            n_leaves: 1,
            root: 0,
            left: vec![usize::MAX],
            right: vec![usize::MAX],
            parent: vec![usize::MAX],
            branch_len: vec![0.0],
            height: vec![0.0],
            sub_size: vec![],
            tin: vec![],
            tout: vec![],
            euler_leaves: vec![],
            root_dist: vec![],
            depth_steps: vec![],
            min_rd_leaf: vec![],
        };
        t.finalize_indexing();
        return t;
    }

    let cap = 2 * m - 1;
    let mut left = vec![usize::MAX; cap];
    let mut right = vec![usize::MAX; cap];
    let mut parent = vec![usize::MAX; cap];
    let mut branch_len = vec![0.0f64; cap];
    let mut height = vec![0.0f64; cap];
    let mut csize = vec![0usize; cap];
    let mut active = vec![false; cap];
    let mut best_d = vec![f64::INFINITY; cap];

    // 紧凑 m x m 活跃距离矩阵（内存仅为 (2m-1)^2 的 1/4）
    let mut cd = vec![0.0f64; m * m];
    let mut slot_of = vec![usize::MAX; cap];
    let mut id_of: Vec<usize> = (0..m).collect();

    for i in 0..m {
        csize[i] = 1;
        active[i] = true;
        slot_of[i] = i;
        for j in (i + 1)..m {
            let d = dist_mat[i * m + j].max(0.0);
            cd[i * m + j] = d;
            cd[j * m + i] = d;
        }
    }

    let mut heap = BinaryHeap::with_capacity(m * 4);
    for i in 0..m {
        let mut best_j = usize::MAX;
        let mut bd = f64::INFINITY;
        let row = &cd[i * m..i * m + m];
        for j in (i + 1)..m {
            let d = row[j];
            if d < bd {
                bd = d;
                best_j = j;
            }
        }
        if best_j != usize::MAX {
            best_d[i] = bd;
            heap.push(HeapPair {
                dist: bd,
                a: i as u32,
                b: best_j as u32,
            });
        }
    }

    let mut cur_k = m;
    let mut new_row = vec![0.0f64; m];

    for step in 0..(m - 1) {
        let new_id = m + step;
        let (a, b, dab) = loop {
            if let Some(top) = heap.pop() {
                let ta = top.a as usize;
                let tb = top.b as usize;
                if !active[ta] {
                    continue;
                }
                if active[tb] {
                    break (ta, tb, top.dist);
                }
                // active[ta] && !active[tb]: 在紧凑活跃行中重找右侧最小搭档
                let sa = slot_of[ta];
                let row = &cd[sa * m..sa * m + cur_k];
                let mut bj = usize::MAX;
                let mut bd = f64::INFINITY;
                for s in 0..cur_k {
                    let j_id = id_of[s];
                    if j_id > ta {
                        let d = row[s];
                        if d < bd || (d == bd && j_id < bj) {
                            bd = d;
                            bj = j_id;
                        }
                    }
                }
                best_d[ta] = bd;
                if bj != usize::MAX {
                    heap.push(HeapPair {
                        dist: bd,
                        a: top.a,
                        b: bj as u32,
                    });
                }
            } else {
                // 兜底扫描
                let mut ba = 0;
                let mut bb = 1;
                let mut bd = f64::INFINITY;
                for si in 0..cur_k {
                    let i_id = id_of[si];
                    let row = &cd[si * m..si * m + cur_k];
                    for sj in (si + 1)..cur_k {
                        let j_id = id_of[sj];
                        let d = row[sj];
                        let (lo, hi) = if i_id < j_id {
                            (i_id, j_id)
                        } else {
                            (j_id, i_id)
                        };
                        if d < bd || (d == bd && (lo, hi) < (ba, bb)) {
                            bd = d;
                            ba = lo;
                            bb = hi;
                        }
                    }
                }
                break (ba, bb, bd);
            }
        };

        active[a] = false;
        active[b] = false;
        active[new_id] = true;
        left[new_id] = a;
        right[new_id] = b;
        parent[a] = new_id;
        parent[b] = new_id;
        let sa_cnt = csize[a];
        let sb_cnt = csize[b];
        csize[new_id] = sa_cnt + sb_cnt;
        let h_new = (0.5 * dab).max(height[a]).max(height[b]);
        height[new_id] = h_new;
        branch_len[a] = (h_new - height[a]).max(0.0);
        branch_len[b] = (h_new - height[b]).max(0.0);

        let slot_a = slot_of[a];
        let slot_b = slot_of[b];
        let inv_tot = 1.0 / ((sa_cnt + sb_cnt) as f64);
        let sa_f = sa_cnt as f64;
        let sb_f = sb_cnt as f64;

        let ra_off = slot_a * m;
        let rb_off = slot_b * m;
        for s in 0..cur_k {
            if s == slot_a || s == slot_b {
                continue;
            }
            let d_new = (sa_f * cd[ra_off + s] + sb_f * cd[rb_off + s]) * inv_tot;
            new_row[s] = d_new;
            let k_id = id_of[s];
            if d_new < best_d[k_id] {
                best_d[k_id] = d_new;
                heap.push(HeapPair {
                    dist: d_new,
                    a: k_id as u32,
                    b: new_id as u32,
                });
            }
        }

        // 将 new_id 写入 keep_slot，将末尾槽位 last 搬入 drop_slot（O(k) 零大拷贝）
        let last = cur_k - 1;
        let keep_slot = if slot_a == last { slot_b } else { slot_a };
        let drop_slot = if slot_a == last { slot_a } else { slot_b };
        // 先写回 keep_slot 的行与列（基于原槽位索引 s）
        for s in 0..cur_k {
            if s != slot_a && s != slot_b {
                let d_new = new_row[s];
                cd[keep_slot * m + s] = d_new;
                cd[s * m + keep_slot] = d_new;
            }
        }
        cd[keep_slot * m + keep_slot] = 0.0;
        id_of[keep_slot] = new_id;
        slot_of[new_id] = keep_slot;

        if drop_slot != last {
            let moved_id = id_of[last];
            id_of[drop_slot] = moved_id;
            slot_of[moved_id] = drop_slot;
            for s in 0..last {
                if s != drop_slot {
                    let v = cd[last * m + s];
                    cd[drop_slot * m + s] = v;
                    cd[s * m + drop_slot] = v;
                }
            }
            cd[drop_slot * m + drop_slot] = 0.0;
        }
        cur_k -= 1;
    }

    let mut tree = RootedPhyloTree {
        n_leaves: m,
        root: cap - 1,
        left,
        right,
        parent,
        branch_len,
        height,
        sub_size: vec![],
        tin: vec![],
        tout: vec![],
        euler_leaves: vec![],
        root_dist: vec![],
        depth_steps: vec![],
        min_rd_leaf: vec![],
    };
    tree.finalize_indexing();
    tree
}

/// 2. 精确 Saitou-Nei Neighbor-Joining 无根演化树 + 树直径中点定根（紧凑活跃矩阵 + AVX-512F 8 路向量化，100% 逐位一致）
pub fn build_exact_nj(m: usize, dist_mat: &[f64]) -> RootedPhyloTree {
    if m <= 2 {
        return build_exact_upgma(m, dist_mat);
    }
    let cap = 2 * m - 1; // 最后一个槽位 2m - 2 留给中点根节点
    let stride = (m + 7) & !7;
    let mut cd = vec![0.0f64; m * stride];
    for i in 0..m {
        for j in (i + 1)..m {
            let d = dist_mat[i * m + j].max(0.0);
            cd[i * stride + j] = d;
            cd[j * stride + i] = d;
        }
    }

    let mut cid: Vec<usize> = (0..m).collect();
    let mut cr = vec![0.0f64; stride];
    for u in 0..m {
        let mut s = 0.0;
        let row = &cd[u * stride..u * stride + m];
        for v in 0..m {
            if u != v {
                s += row[v];
            }
        }
        cr[u] = s;
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(3); cap];
    let mut next_node = m;
    let mut k = m;
    let mut tmp_dw = vec![0.0f64; m];

    while k > 2 {
        let kf_m2 = (k - 2) as f64;
        let mut best_q = f64::INFINITY;
        let mut best_pair = (0usize, 1usize);

        for ia in 0..(k - 1) {
            let ru = cr[ia];

            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            let row_may_beat = unsafe {
                use std::arch::x86_64::*;
                let row_ptr = cd.as_ptr().add(ia * stride);
                let mut ib = ia + 1;
                if k - ib >= 8 {
                    let v_kf = _mm512_set1_pd(kf_m2);
                    let v_ru = _mm512_set1_pd(ru);
                    let mut vmin = _mm512_set1_pd(f64::INFINITY);
                    let cr_ptr = cr.as_ptr();
                    while ib + 8 <= k {
                        let vd = _mm512_loadu_pd(row_ptr.add(ib));
                        let vr = _mm512_loadu_pd(cr_ptr.add(ib));
                        let vq = _mm512_sub_pd(_mm512_sub_pd(_mm512_mul_pd(v_kf, vd), v_ru), vr);
                        vmin = _mm512_min_pd(vmin, vq);
                        ib += 8;
                    }
                    let mut lane_min = [0.0f64; 8];
                    _mm512_storeu_pd(lane_min.as_mut_ptr(), vmin);
                    let mut rmin = lane_min[0];
                    for &x in &lane_min[1..] {
                        if x < rmin {
                            rmin = x;
                        }
                    }
                    while ib < k {
                        let q = kf_m2 * *row_ptr.add(ib) - ru - *cr_ptr.add(ib);
                        if q < rmin {
                            rmin = q;
                        }
                        ib += 1;
                    }
                    rmin <= best_q
                } else {
                    true
                }
            };
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
            let row_may_beat = true;

            if row_may_beat {
                let u = cid[ia];
                let row = &cd[ia * stride..ia * stride + k];
                for ib in (ia + 1)..k {
                    let q = kf_m2 * row[ib] - ru - cr[ib];
                    if q < best_q
                        || (q.to_bits() == best_q.to_bits()
                            && (u, cid[ib]) < (cid[best_pair.0], cid[best_pair.1]))
                    {
                        best_q = q;
                        best_pair = (ia, ib);
                    }
                }
            }
        }

        let (sa, sb) = best_pair; // 恒有 sa < sb 且 cid[sa] < cid[sb]
        let u = cid[sa];
        let v = cid[sb];
        let duv = cd[sa * stride + sb];
        let lu = (0.5 * duv + (cr[sa] - cr[sb]) / (2.0 * kf_m2)).max(0.0);
        let lv = (duv - lu).max(0.0);

        let w = next_node;
        next_node += 1;
        adj[w].push((u, lu));
        adj[u].push((w, lu));
        adj[w].push((v, lv));
        adj[v].push((w, lv));

        // 严格按 cid 升序更新 cr 并计算 tmp_dw 与 rw，保持 100% 逐位一致
        let ra_off = sa * stride;
        let rb_off = sb * stride;
        let mut rw = 0.0f64;
        let mut out_idx = 0usize;
        for s in 0..k {
            if s == sa || s == sb {
                continue;
            }
            let duz = cd[ra_off + s];
            let dvz = cd[rb_off + s];
            let dwz = (0.5 * (duz + dvz - duv)).max(0.0);
            cr[out_idx] = cr[s] - duz - dvz + dwz;
            cid[out_idx] = cid[s];
            tmp_dw[out_idx] = dwz;
            rw += dwz;
            out_idx += 1;
        }
        let k_rem = k - 2; // == out_idx
        cid[k_rem] = w;
        cr[k_rem] = rw;

        // 将剩余 k_rem 行原地紧凑前移并剔除 sa, sb 两列，尾部追加新节点 w（全程保持 cid 严格升序！）
        let mut dst_r = 0usize;
        for src_r in 0..k {
            if src_r == sa || src_r == sb {
                continue;
            }
            let src_off = src_r * stride;
            let dst_off = dst_r * stride;
            if dst_r != src_r {
                // 前段 0..sa
                if sa > 0 {
                    cd.copy_within(src_off..src_off + sa, dst_off);
                }
                // 中段 sa+1..sb
                if sb > sa + 1 {
                    cd.copy_within(src_off + sa + 1..src_off + sb, dst_off + sa);
                }
                // 后段 sb+1..k
                if k > sb + 1 {
                    cd.copy_within(src_off + sb + 1..src_off + k, dst_off + sb - 1);
                }
            } else {
                // dst_r == src_r (即 src_r < sa): 仅需左移中段与后段
                if sb > sa + 1 {
                    cd.copy_within(src_off + sa + 1..src_off + sb, dst_off + sa);
                }
                if k > sb + 1 {
                    cd.copy_within(src_off + sb + 1..src_off + k, dst_off + sb - 1);
                }
            }
            cd[dst_off + k_rem] = tmp_dw[dst_r];
            dst_r += 1;
        }
        let w_off = k_rem * stride;
        cd[w_off..w_off + k_rem].copy_from_slice(&tmp_dw[..k_rem]);
        cd[w_off + k_rem] = 0.0;
        k -= 1;
    }

    // 最后两个活跃节点直接相连
    let u_last = cid[0];
    let v_last = cid[1];
    let d_last = cd[1].max(0.0);
    adj[u_last].push((v_last, d_last));
    adj[v_last].push((u_last, d_last));

    // 用两次树遍历寻找直径叶节点对 (leaf_a, leaf_b)，并在路径中点插入根节点 root_id = cap - 1
    let farthest_leaf =
        |start: usize, adj_ref: &[Vec<(usize, f64)>]| -> (usize, Vec<usize>, Vec<f64>) {
            let n_cur = adj_ref.len();
            let mut par = vec![usize::MAX; n_cur];
            let mut dist = vec![-1.0f64; n_cur];
            let mut stack = vec![start];
            dist[start] = 0.0;
            let mut best_l = start.min(m - 1);
            let mut best_d = -1.0f64;
            while let Some(x) = stack.pop() {
                if x < m && (dist[x] > best_d || (dist[x] == best_d && x < best_l)) {
                    best_d = dist[x];
                    best_l = x;
                }
                for &(nb, w) in &adj_ref[x] {
                    if dist[nb] < 0.0 {
                        dist[nb] = dist[x] + w;
                        par[nb] = x;
                        stack.push(nb);
                    }
                }
            }
            (best_l, par, dist)
        };

    let (leaf_a, _, _) = farthest_leaf(0, &adj);
    let (leaf_b, par_a, dist_a) = farthest_leaf(leaf_a, &adj);
    let total_diam = dist_a[leaf_b].max(0.0);
    let half_diam = 0.5 * total_diam;

    // 从 leaf_b 沿 par_a 回溯到 leaf_a，找到跨越 half_diam 的那条边 (x, y)
    let mut path = Vec::new();
    let mut cur = leaf_b;
    while cur != usize::MAX {
        path.push(cur);
        if cur == leaf_a {
            break;
        }
        cur = par_a[cur];
    }
    path.reverse(); // leaf_a -> ... -> leaf_b

    let mut split_u = u_last;
    let mut split_v = v_last;
    let mut split_wu = 0.5 * d_last;
    let mut split_wv = 0.5 * d_last;
    for w_idx in 0..path.len().saturating_sub(1) {
        let x = path[w_idx];
        let y = path[w_idx + 1];
        if dist_a[y] >= half_diam {
            let edge_w = (dist_a[y] - dist_a[x]).max(0.0);
            let wx = (half_diam - dist_a[x]).clamp(0.0, edge_w);
            let wy = (edge_w - wx).max(0.0);
            split_u = x;
            split_v = y;
            split_wu = wx;
            split_wv = wy;
            break;
        }
    }

    // 在 (split_u, split_v) 之间断开并插入 root_id = cap - 1，然后定向成有根二叉树
    let root_id = cap - 1;
    let mut left = vec![usize::MAX; cap];
    let mut right = vec![usize::MAX; cap];
    let mut parent = vec![usize::MAX; cap];
    let mut branch_len = vec![0.0f64; cap];
    let height = vec![0.0f64; cap];

    let (c0, w0, c1, w1) = if split_u <= split_v {
        (split_u, split_wu, split_v, split_wv)
    } else {
        (split_v, split_wv, split_u, split_wu)
    };
    left[root_id] = c0;
    right[root_id] = c1;
    parent[c0] = root_id;
    parent[c1] = root_id;
    branch_len[c0] = w0;
    branch_len[c1] = w1;

    let mut stack = if split_u > split_v {
        vec![(c0, split_u), (c1, split_v)]
    } else {
        vec![(c0, split_v), (c1, split_u)]
    };
    while let Some((node, blocked)) = stack.pop() {
        if node < m {
            continue;
        }
        let mut kids: Vec<(usize, f64)> = adj[node]
            .iter()
            .copied()
            .filter(|&(nb, _)| nb != blocked && nb != parent[node])
            .collect();
        kids.sort_by_key(|&(nb, _)| nb);
        if kids.len() >= 2 {
            let (l, wl) = kids[0];
            let (r, wr) = kids[1];
            left[node] = l;
            right[node] = r;
            parent[l] = node;
            parent[r] = node;
            branch_len[l] = wl;
            branch_len[r] = wr;
            stack.push((l, node));
            stack.push((r, node));
        }
    }

    let mut tree = RootedPhyloTree {
        n_leaves: m,
        root: root_id,
        left,
        right,
        parent,
        branch_len,
        height,
        sub_size: vec![],
        tin: vec![],
        tout: vec![],
        euler_leaves: vec![],
        root_dist: vec![],
        depth_steps: vec![],
        min_rd_leaf: vec![],
    };
    tree.finalize_indexing();
    tree
}

#[derive(Clone, Copy)]
struct AdjEntry {
    nb: u32,
    cnt: u32,
    sum_d: f64,
}

/// 3. 全市场稀疏精确距离层次合并演化树（Nearest-Neighbor Heap + 紧凑 16B 邻接表 + 惰性清理，100% 逐位一致）
pub fn build_sparse_upgma(m: usize, edges: &[(usize, usize)], dists: &[f64]) -> RootedPhyloTree {
    if m <= 1 {
        return build_exact_upgma(m, &vec![0.0; m * m]);
    }
    let cap = 2 * m - 1;
    let mut left = vec![usize::MAX; cap];
    let mut right = vec![usize::MAX; cap];
    let mut parent = vec![usize::MAX; cap];
    let mut branch_len = vec![0.0f64; cap];
    let mut height = vec![0.0f64; cap];
    let mut csize = vec![0usize; cap];
    let mut active = vec![false; cap];
    let mut best_d = vec![f64::INFINITY; cap];

    for u in 0..m {
        csize[u] = 1;
        active[u] = true;
    }

    // 先统计度数，一次精确预分配每个叶节点的紧凑邻接表
    let mut deg = vec![0usize; m];
    for &(u, v) in edges {
        if u != v && u < m && v < m {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    let mut adj: Vec<Vec<AdjEntry>> = Vec::with_capacity(cap);
    for u in 0..m {
        adj.push(Vec::with_capacity(deg[u]));
    }
    for _ in m..cap {
        adj.push(Vec::new());
    }

    let mut max_edge_dist = 0.5f64;
    let mut valid_ds = Vec::with_capacity(dists.len());
    for (&(u, v), &d_raw) in edges.iter().zip(dists.iter()) {
        if u == v || u >= m || v >= m {
            continue;
        }
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        let d = d_raw.max(0.0);
        if d > max_edge_dist {
            max_edge_dist = d;
        }
        valid_ds.push(d);
        adj[a].push(AdjEntry {
            nb: b as u32,
            cnt: 1,
            sum_d: d,
        });
        adj[b].push(AdjEntry {
            nb: a as u32,
            cnt: 1,
            sum_d: d,
        });
    }
    // 非候选远邻背景距离（P90 分位的 1.05 倍），O(E) select_nth 替代 O(E log E) 全排序
    let bg_dist = if valid_ds.is_empty() {
        1.0
    } else {
        let q_idx = (valid_ds.len() * 9 / 10).min(valid_ds.len() - 1);
        let (_, q_ref, _) = valid_ds.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
        (*q_ref * 1.05).max(0.05)
    };
    let upgma_avg = |sd: f64, cnt: usize, sa: usize, sb: usize| -> f64 {
        let tot = (sa * sb).max(1);
        let miss = tot.saturating_sub(cnt);
        (sd + (miss as f64) * bg_dist) / (tot as f64)
    };

    // 仅在输入未有序时排序，并初始化每个节点的右侧最小搭档进堆（堆大小仅 ~m 而非 ~2E）
    let mut heap = BinaryHeap::with_capacity(m * 4);
    for u in 0..m {
        let list = &mut adj[u];
        if !list.windows(2).all(|w| w[0].nb < w[1].nb) {
            list.sort_unstable_by_key(|x| x.nb);
        }
        let u32_id = u as u32;
        let mut bd = f64::INFINITY;
        let mut bj = u32::MAX;
        for e in list.iter() {
            if e.nb > u32_id {
                let d = e.sum_d;
                if d < bd {
                    bd = d;
                    bj = e.nb;
                }
            }
        }
        if bj != u32::MAX {
            best_d[u] = bd;
            heap.push(HeapPair {
                dist: bd,
                a: u32_id,
                b: bj,
            });
        }
    }

    let mut next_id = m;
    while next_id < cap {
        let mut found: Option<(usize, usize, f64)> = None;
        while let Some(top) = heap.pop() {
            let ta = top.a as usize;
            let tb = top.b as usize;
            if !active[ta] {
                continue;
            }
            if active[tb] {
                found = Some((ta, tb, top.dist));
                break;
            }
            // active[ta] && !active[tb]: 重扫 adj[ta]，顺便原地剔除失效邻居并找新的最小右侧活跃搭档
            let list = &mut adj[ta];
            let mut write = 0usize;
            let mut bd = f64::INFINITY;
            let mut bj = u32::MAX;
            let sa = csize[ta];
            let ta32 = top.a;
            for read in 0..list.len() {
                let e = list[read];
                let nb = e.nb as usize;
                if active[nb] {
                    list[write] = e;
                    write += 1;
                    if e.nb > ta32 {
                        let avg = upgma_avg(e.sum_d, e.cnt as usize, sa, csize[nb]);
                        if avg < bd {
                            bd = avg;
                            bj = e.nb;
                        }
                    }
                }
            }
            list.truncate(write);
            best_d[ta] = bd;
            if bj != u32::MAX {
                heap.push(HeapPair {
                    dist: bd,
                    a: ta32,
                    b: bj,
                });
            }
        }

        let (a, b, dab) = if let Some(pair) = found {
            pair
        } else {
            let mut roots = Vec::new();
            for x in 0..next_id {
                if active[x] {
                    roots.push(x);
                    if roots.len() == 2 {
                        break;
                    }
                }
            }
            if roots.len() < 2 {
                break;
            }
            (roots[0], roots[1], max_edge_dist * 1.05)
        };

        let w = next_id;
        next_id += 1;
        active[a] = false;
        active[b] = false;
        active[w] = true;
        left[w] = a;
        right[w] = b;
        parent[a] = w;
        parent[b] = w;
        csize[w] = csize[a] + csize[b];
        let h_new = (0.5 * dab).max(height[a]).max(height[b]);
        height[w] = h_new;
        branch_len[a] = (h_new - height[a]).max(0.0);
        branch_len[b] = (h_new - height[b]).max(0.0);

        let list_a = std::mem::take(&mut adj[a]);
        let list_b = std::mem::take(&mut adj[b]);

        // 双指针有序线性归并 list_a 与 list_b 到 merged（仅保留活跃邻居）
        let mut merged: Vec<AdjEntry> = Vec::with_capacity(list_a.len() + list_b.len());
        let (mut ia, mut ib) = (0usize, 0usize);
        let la_len = list_a.len();
        let lb_len = list_b.len();
        while ia < la_len && ib < lb_len {
            let ea = list_a[ia];
            let eb = list_b[ib];
            if ea.nb == eb.nb {
                ia += 1;
                ib += 1;
                let nb = ea.nb as usize;
                if active[nb] {
                    merged.push(AdjEntry {
                        nb: ea.nb,
                        cnt: ea.cnt + eb.cnt,
                        sum_d: ea.sum_d + eb.sum_d,
                    });
                }
            } else if ea.nb < eb.nb {
                ia += 1;
                let nb = ea.nb as usize;
                if active[nb] {
                    merged.push(ea);
                }
            } else {
                ib += 1;
                let nb = eb.nb as usize;
                if active[nb] {
                    merged.push(eb);
                }
            }
        }
        while ia < la_len {
            let ea = list_a[ia];
            ia += 1;
            if active[ea.nb as usize] {
                merged.push(ea);
            }
        }
        while ib < lb_len {
            let eb = list_b[ib];
            ib += 1;
            if active[eb.nb as usize] {
                merged.push(eb);
            }
        }

        // 在每个活跃邻居 nb 的升序邻接表尾部直接 push 新编号 w（天然严格升序 O(1)），且仅严格优于 best_d[nb] 才入堆！
        let sw = csize[w];
        let w32 = w as u32;
        for &e in &merged {
            let nb = e.nb as usize;
            adj[nb].push(AdjEntry {
                nb: w32,
                cnt: e.cnt,
                sum_d: e.sum_d,
            });
            let avg = upgma_avg(e.sum_d, e.cnt as usize, csize[nb], sw);
            if avg < best_d[nb] {
                best_d[nb] = avg;
                heap.push(HeapPair {
                    dist: avg,
                    a: e.nb,
                    b: w32,
                });
            }
        }
        adj[w] = merged;
    }

    let mut tree = RootedPhyloTree {
        n_leaves: m,
        root: cap - 1,
        left,
        right,
        parent,
        branch_len,
        height,
        sub_size: vec![],
        tin: vec![],
        tout: vec![],
        euler_leaves: vec![],
        root_dist: vec![],
        depth_steps: vec![],
        min_rd_leaf: vec![],
    };
    tree.finalize_indexing();
    tree
}

/// 4. 全市场分层锚点导引 NJ 演化树（Hierarchical Anchor-Guided NJ Tree）
/// 先按精确锚点距离将全市场划分为超支系（大支系自动二分至 <= 260 股），
/// 子支系内运行精确 NJ 捕捉异速长枝，顶层超支系间同样运行精确 NJ 中点定根主干树并无缝拼接。
pub fn build_hierarchical_phylo(
    m: usize,
    anchors: &[usize],
    edges: &[(usize, usize)],
    dists: &[f64],
) -> RootedPhyloTree {
    if m <= 250 || anchors.len() <= 2 {
        // 小规模直接转矩阵跑 NJ
        let mut mat = vec![1.0f64; m * m];
        for i in 0..m {
            mat[i * m + i] = 0.0;
        }
        for (&(u, v), &d) in edges.iter().zip(dists.iter()) {
            mat[u * m + v] = d;
            mat[v * m + u] = d;
        }
        return build_exact_nj(m, &mat);
    }

    // 构建每个节点的紧凑升序邻接表（仅 ~30 个邻居，L1 缓存命中，替代对 10 万条全局边的反复二分查找）
    let mut node_adj: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(36); m];
    for (&(u, v), &d) in edges.iter().zip(dists.iter()) {
        if u < m && v < m && u != v {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            node_adj[a].push((b, d));
        }
    }
    for list in &mut node_adj {
        list.sort_unstable_by_key(|x| x.0);
    }
    let lookup = |u: usize, v: usize| -> Option<f64> {
        if u == v {
            return Some(0.0);
        }
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        let lst = &node_adj[a];
        lst.binary_search_by_key(&b, |x| x.0).ok().map(|i| lst[i].1)
    };

    let na = anchors.len();
    // 每个节点到全部锚点的距离（均在 edges 中已精确算出）
    let mut node_anc = vec![vec![1.0f64; na]; m];
    for u in 0..m {
        for (ai, &a) in anchors.iter().enumerate() {
            node_anc[u][ai] = lookup(u, a).unwrap_or(1.0);
        }
    }

    // 分配到最近锚点（平局取 ai 最小）
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); na];
    for u in 0..m {
        let mut best_ai = 0usize;
        let mut best_d = node_anc[u][0];
        for ai in 1..na {
            let d = node_anc[u][ai];
            if d < best_d {
                best_d = d;
                best_ai = ai;
            }
        }
        groups[best_ai].push(u);
    }

    // 过滤空簇并将超过 260 股的大簇按对锚点剖面投影确定性二分
    let mut clusters: Vec<Vec<usize>> = Vec::with_capacity(na * 2);
    for grp in groups {
        if grp.is_empty() {
            continue;
        }
        let mut queue = vec![grp];
        while let Some(cur) = queue.pop() {
            if cur.len() <= 260 {
                clusters.push(cur);
            } else {
                // 按 cur[0] 与最远节点的锚点距离差二分
                let p0 = cur[0];
                let mut p1 = cur[1];
                let mut best = -1.0f64;
                for &x in &cur[1..] {
                    let d: f64 = (0..na)
                        .map(|k| (node_anc[x][k] - node_anc[p0][k]).abs())
                        .sum();
                    if d > best {
                        best = d;
                        p1 = x;
                    }
                }
                let mut g_left = Vec::new();
                let mut g_right = Vec::new();
                for x in cur {
                    let dl: f64 = (0..na)
                        .map(|k| (node_anc[x][k] - node_anc[p0][k]).powi(2))
                        .sum();
                    let dr: f64 = (0..na)
                        .map(|k| (node_anc[x][k] - node_anc[p1][k]).powi(2))
                        .sum();
                    if dl <= dr {
                        g_left.push(x);
                    } else {
                        g_right.push(x);
                    }
                }
                if g_left.is_empty() || g_right.is_empty() {
                    let mut merged = g_left;
                    merged.extend(g_right);
                    let mid = merged.len() / 2;
                    clusters.push(merged[..mid].to_vec());
                    clusters.push(merged[mid..].to_vec());
                } else {
                    queue.push(g_right);
                    queue.push(g_left);
                }
            }
        }
    }

    let nc = clusters.len();
    // 对每个超支系内部构建 NJ 子树；距离优先用精确 DP 边，未连边对用锚点剖面均方根距离对齐量纲
    let mut subtrees: Vec<RootedPhyloTree> = Vec::with_capacity(nc);
    let mut reps: Vec<usize> = Vec::with_capacity(nc);
    let inv_sqrt_na = 1.0 / (na as f64).sqrt();

    for cl in &clusters {
        let s = cl.len();
        reps.push(cl[0]);
        let mut smat = vec![0.0f64; s * s];
        for i in 0..s {
            let gu = cl[i];
            for j in (i + 1)..s {
                let gv = cl[j];
                let d = if let Some(ed) = lookup(gu, gv) {
                    ed
                } else {
                    let mut sum2 = 0.0f64;
                    for k in 0..na {
                        let diff = node_anc[gu][k] - node_anc[gv][k];
                        sum2 += diff * diff;
                    }
                    (sum2.sqrt() * inv_sqrt_na).clamp(0.02, 1.5)
                };
                smat[i * s + j] = d;
                smat[j * s + i] = d;
            }
        }
        subtrees.push(build_exact_nj(s, &smat));
    }

    if nc == 1 {
        return subtrees.into_iter().next().unwrap();
    }

    // 顶层 nc 个超支系之间构建 NJ 主干演化树
    let mut top_mat = vec![0.0f64; nc * nc];
    for i in 0..nc {
        for j in (i + 1)..nc {
            let ru = reps[i];
            let rv = reps[j];
            let d = if let Some(ed) = lookup(ru, rv) {
                ed
            } else {
                let mut sum2 = 0.0f64;
                for k in 0..na {
                    let diff = node_anc[ru][k] - node_anc[rv][k];
                    sum2 += diff * diff;
                }
                (sum2.sqrt() * inv_sqrt_na).clamp(0.05, 1.5)
            };
            top_mat[i * nc + j] = d;
            top_mat[j * nc + i] = d;
        }
    }
    let top_tree = build_exact_nj(nc, &top_mat);

    // 将各子树的节点编号重映射并挂接到 top_tree 的叶节点位置，合成全局 2m-1 节点有根二叉树
    let cap = 2 * m - 1;
    let mut left = vec![usize::MAX; cap];
    let mut right = vec![usize::MAX; cap];
    let mut parent = vec![usize::MAX; cap];
    let mut branch_len = vec![0.0f64; cap];
    let height = vec![0.0f64; cap];
    let mut next_internal = m;

    let mut sub_roots = vec![0usize; nc];
    for ci in 0..nc {
        let cl = &clusters[ci];
        let st = &subtrees[ci];
        let s = cl.len();
        if s == 1 {
            sub_roots[ci] = cl[0];
            continue;
        }
        let tot_st = st.left.len();
        let mut id_map = vec![0usize; tot_st];
        for li in 0..s {
            id_map[li] = cl[li];
        }
        for ii in s..tot_st {
            id_map[ii] = next_internal;
            next_internal += 1;
        }
        for u in 0..tot_st {
            let gu = id_map[u];
            if u >= s {
                left[gu] = id_map[st.left[u]];
                right[gu] = id_map[st.right[u]];
            }
            if st.parent[u] != usize::MAX {
                parent[gu] = id_map[st.parent[u]];
                branch_len[gu] = st.branch_len[u];
            }
        }
        sub_roots[ci] = id_map[st.root];
    }

    let tot_top = top_tree.left.len();
    let mut top_map = vec![0usize; tot_top];
    for ci in 0..nc {
        top_map[ci] = sub_roots[ci];
    }
    for ii in nc..tot_top {
        top_map[ii] = next_internal;
        next_internal += 1;
    }
    debug_assert_eq!(next_internal, cap);

    for u in 0..tot_top {
        let gu = top_map[u];
        if u >= nc {
            left[gu] = top_map[top_tree.left[u]];
            right[gu] = top_map[top_tree.right[u]];
        }
        if top_tree.parent[u] != usize::MAX {
            parent[gu] = top_map[top_tree.parent[u]];
            branch_len[gu] = top_tree.branch_len[u];
        }
    }
    let global_root = top_map[top_tree.root];

    let mut merged = RootedPhyloTree {
        n_leaves: m,
        root: global_root,
        left,
        right,
        parent,
        branch_len,
        height,
        sub_size: vec![],
        tin: vec![],
        tout: vec![],
        euler_leaves: vec![],
        root_dist: vec![],
        depth_steps: vec![],
        min_rd_leaf: vec![],
    };
    merged.finalize_indexing();
    merged
}

/// 5. 最小生成演化骨架（Kruskal MST）及 10 维骨架拓扑与精确割点中介度提取
pub fn build_mst_and_extract(
    m: usize,
    edges: &[(usize, usize)],
    dists: &[f64],
    metas: &[LeafMeta],
    is_intra_industry: bool,
) -> Vec<[f32; N_MST_FEATS]> {
    if m <= 1 {
        return vec![[f32::NAN; N_MST_FEATS]; m];
    }
    #[derive(Clone, Copy)]
    struct MstEdge {
        dist: f64,
        u: u32,
        v: u32,
    }
    let mut sorted_edges: Vec<MstEdge> = Vec::with_capacity(edges.len());
    for (&(u, v), &d) in edges.iter().zip(dists.iter()) {
        sorted_edges.push(MstEdge {
            dist: d,
            u: u as u32,
            v: v as u32,
        });
    }
    sorted_edges.sort_unstable_by(|a, b| {
        a.dist
            .total_cmp(&b.dist)
            .then_with(|| a.u.cmp(&b.u))
            .then_with(|| a.v.cmp(&b.v))
    });

    // 并查集
    let mut uf_p: Vec<usize> = (0..m).collect();
    let mut uf_r: Vec<u8> = vec![0; m];
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let union = |x: usize, y: usize, p: &mut [usize], r: &mut [u8]| -> bool {
        let rx = find(p, x);
        let ry = find(p, y);
        if rx == ry {
            return false;
        }
        if r[rx] < r[ry] {
            p[rx] = ry;
        } else if r[rx] > r[ry] {
            p[ry] = rx;
        } else {
            p[ry] = rx;
            r[rx] += 1;
        }
        true
    };

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    let mut chosen_cnt = 0usize;
    let mut max_d = 0.5f64;
    for e in &sorted_edges {
        let u = e.u as usize;
        let v = e.v as usize;
        let d = e.dist.max(0.0);
        if union(u, v, &mut uf_p, &mut uf_r) {
            adj[u].push((v, d));
            adj[v].push((u, d));
            if d > max_d {
                max_d = d;
            }
            chosen_cnt += 1;
            if chosen_cnt == m - 1 {
                break;
            }
        }
    }
    // 若仍有孤立分量，确定性连向 0 号所在分量保证单棵连通树
    if chosen_cnt < m - 1 {
        for u in 1..m {
            if union(0, u, &mut uf_p, &mut uf_r) {
                let d = max_d * 1.05;
                adj[0].push((u, d));
                adj[u].push((0, d));
                chosen_cnt += 1;
                if chosen_cnt == m - 1 {
                    break;
                }
            }
        }
    }

    // 一次非递归树 BFS 计算每个节点的子树大小、树的重心（Centroid）和精确树中介度（Betweenness）
    let mut par = vec![usize::MAX; m];
    let mut bfs_ord = Vec::with_capacity(m);
    bfs_ord.push(0usize);
    let mut head = 0usize;
    while head < bfs_ord.len() {
        let u = bfs_ord[head];
        head += 1;
        for &(v, _) in &adj[u] {
            if v != par[u] && v != 0 {
                par[v] = u;
                bfs_ord.push(v);
            }
        }
    }
    let mut sub_sz = vec![1usize; m];
    for &u in bfs_ord.iter().rev() {
        if par[u] != usize::MAX {
            sub_sz[par[u]] += sub_sz[u];
        }
    }

    let mut centroid = 0usize;
    let mut best_max_comp = m + 1;
    let mut between = vec![0.0f64; m];
    let denom_pairs = if m > 2 {
        ((m - 1) * (m - 2)) as f64
    } else {
        1.0
    };

    for u in 0..m {
        let mut sum_sq = 0usize;
        let mut max_comp = m - sub_sz[u];
        sum_sq += max_comp * max_comp;
        for &(v, _) in &adj[u] {
            if v != par[u] {
                let s = sub_sz[v];
                sum_sq += s * s;
                if s > max_comp {
                    max_comp = s;
                }
            }
        }
        // 无序非自身节点对总数 (m-1)^2 - sum_sq 即经过 u 的不同子树路径有向对数
        let pass_ordered = ((m - 1) * (m - 1)).saturating_sub(sum_sq);
        between[u] = (pass_ordered as f64) / denom_pairs;
        if max_comp < best_max_comp {
            best_max_comp = max_comp;
            centroid = u;
        }
    }

    // 从重心出发一次遍历求到演化骨架重心的树上路径距离
    let mut core_dist = vec![-1.0f64; m];
    core_dist[centroid] = 0.0;
    let mut stack = vec![centroid];
    while let Some(u) = stack.pop() {
        for &(v, w) in &adj[u] {
            if core_dist[v] < 0.0 {
                core_dist[v] = core_dist[u] + w;
                stack.push(v);
            }
        }
    }

    let mut out = vec![[f32::NAN; N_MST_FEATS]; m];
    for u in 0..m {
        let deg = adj[u].len();
        if deg == 0 {
            continue;
        }
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0f64;
        let mut sum_e = 0.0f64;
        let mut same_grp = 0.0f64;
        let mut valid_grp = 0.0f64;
        let mut sum_ret = 0.0f64;
        let mut sum_flow = 0.0f64;

        let my_grp = if is_intra_industry {
            metas[u].cap_tier
        } else {
            metas[u].ind_id
        };

        for &(v, w) in &adj[u] {
            if w < min_e {
                min_e = w;
            }
            if w > max_e {
                max_e = w;
            }
            sum_e += w;
            let nb_grp = if is_intra_industry {
                metas[v].cap_tier
            } else {
                metas[v].ind_id
            };
            if my_grp > 0 && nb_grp > 0 {
                valid_grp += 1.0;
                if my_grp == nb_grp {
                    same_grp += 1.0;
                }
            }
            sum_ret += metas[v].ret;
            sum_flow += metas[v].flow;
        }
        let deg_f = deg as f64;
        let nb_ret = sum_ret / deg_f;
        let nb_flow = sum_flow / deg_f;

        out[u][0] = deg_f as f32;
        out[u][1] = min_e as f32;
        out[u][2] = (sum_e / deg_f) as f32;
        out[u][3] = (max_e / (min_e + 1e-6)) as f32;
        out[u][4] = core_dist[u] as f32;
        out[u][5] = between[u] as f32;
        out[u][6] = if valid_grp > 0.0 {
            (same_grp / valid_grp) as f32
        } else {
            f32::NAN
        };
        out[u][7] = (metas[u].ret - nb_ret) as f32;
        out[u][8] = (metas[u].flow - nb_flow) as f32;
        out[u][9] = nb_ret as f32;
    }
    out
}

/// 6. 从有根演化树提取每股 22 维因子
pub fn extract_rooted_tree_features(
    tree: &RootedPhyloTree,
    metas: &[LeafMeta],
    is_intra_industry: bool,
) -> Vec<[f32; N_TREE_FEATS]> {
    let m = tree.n_leaves;
    if m <= 2 {
        return vec![[f32::NAN; N_TREE_FEATS]; m];
    }
    let tot = tree.left.len();

    // 预计算每个内部节点子树内的树枝长度和、平方和、边数，使 Clade 分散度查询 O(1)
    let mut sub_bl_sum = vec![0.0f64; tot];
    let mut sub_bl_sq = vec![0.0f64; tot];
    let mut sub_edges = vec![0usize; tot];
    let mut post_ord = Vec::with_capacity(tot);
    let mut st = vec![tree.root];
    while let Some(u) = st.pop() {
        post_ord.push(u);
        if u >= m {
            st.push(tree.left[u]);
            st.push(tree.right[u]);
        }
    }
    for &u in post_ord.iter().rev() {
        if u >= m {
            let l = tree.left[u];
            let r = tree.right[u];
            let bl_l = tree.branch_len[l];
            let bl_r = tree.branch_len[r];
            sub_bl_sum[u] = sub_bl_sum[l] + sub_bl_sum[r] + bl_l + bl_r;
            sub_bl_sq[u] = sub_bl_sq[l] + sub_bl_sq[r] + bl_l * bl_l + bl_r * bl_r;
            sub_edges[u] = sub_edges[l] + sub_edges[r] + 2;
        }
    }

    // 预计算欧拉序前缀和，使任意 Clade [tin..tout] 的均值查询变成 O(1)
    let mut pref_cap = vec![0.0f64; m + 1];
    let mut pref_cap_cnt = vec![0usize; m + 1];
    let mut pref_ret = vec![0.0f64; m + 1];
    let mut pref_flow = vec![0.0f64; m + 1];
    let mut pref_amt = vec![0.0f64; m + 1];

    for pos in 0..m {
        let lf = tree.euler_leaves[pos];
        let meta = &metas[lf];
        pref_cap[pos + 1] = pref_cap[pos]
            + if meta.log_cap.is_finite() {
                meta.log_cap
            } else {
                0.0
            };
        pref_cap_cnt[pos + 1] = pref_cap_cnt[pos] + if meta.log_cap.is_finite() { 1 } else { 0 };
        pref_ret[pos + 1] = pref_ret[pos] + meta.ret;
        pref_flow[pos + 1] = pref_flow[pos] + meta.flow;
        pref_amt[pos + 1] = pref_amt[pos] + meta.log_amt;
    }

    let clade_purity = |anc: usize, self_leaf: usize| -> f64 {
        let my_grp = if is_intra_industry {
            metas[self_leaf].cap_tier
        } else {
            metas[self_leaf].ind_id
        };
        if my_grp <= 0 {
            return f64::NAN;
        }
        let mut same = 0usize;
        let mut cnt = 0usize;
        for &lf in &tree.euler_leaves[tree.tin[anc]..tree.tout[anc]] {
            if lf == self_leaf {
                continue;
            }
            let g = if is_intra_industry {
                metas[lf].cap_tier
            } else {
                metas[lf].ind_id
            };
            if g > 0 {
                cnt += 1;
                if g == my_grp {
                    same += 1;
                }
            }
        }
        if cnt > 0 {
            (same as f64) / (cnt as f64)
        } else {
            f64::NAN
        }
    };

    let clade_other_means = |anc: usize, self_leaf: usize| -> (f64, f64, f64, f64) {
        let a = tree.tin[anc];
        let b = tree.tout[anc];
        let n_cl = b - a;
        if n_cl <= 1 {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        let n_oth = (n_cl - 1) as f64;
        let m_self = &metas[self_leaf];
        let oth_ret = (pref_ret[b] - pref_ret[a] - m_self.ret) / n_oth;
        let oth_flow = (pref_flow[b] - pref_flow[a] - m_self.flow) / n_oth;
        let oth_amt = (pref_amt[b] - pref_amt[a] - m_self.log_amt) / n_oth;

        let self_cap_ok = m_self.log_cap.is_finite();
        let cap_cnt =
            (pref_cap_cnt[b] - pref_cap_cnt[a]).saturating_sub(if self_cap_ok { 1 } else { 0 });
        let oth_cap = if cap_cnt > 0 {
            let sub_self = if self_cap_ok { m_self.log_cap } else { 0.0 };
            (pref_cap[b] - pref_cap[a] - sub_self) / (cap_cnt as f64)
        } else {
            f64::NAN
        };
        (oth_cap, oth_ret, oth_flow, oth_amt)
    };

    let norm_log_m = (m as f64).log2().max(1.0);
    // 检测是否为严格超度量树（所有叶节点 root_dist 相等）：若是，则第 4 维采用祖先路径平均合并树龄，避免全树常数零方差
    let rd_mean = tree.root_dist[0..m].iter().sum::<f64>() / (m as f64);
    let rd_var = tree.root_dist[0..m]
        .iter()
        .map(|&x| (x - rd_mean).powi(2))
        .sum::<f64>()
        / (m as f64);
    let is_ultrametric = rd_var < 1e-14;

    let mut feats = vec![[f32::NAN; N_TREE_FEATS]; m];

    for u in 0..m {
        let term = tree.branch_len[u];
        let rdiv = tree.root_dist[u];
        let div_metric = if is_ultrametric {
            let mut cur = tree.parent[u];
            let mut h_sum = 0.0f64;
            let mut h_cnt = 0.0f64;
            while cur != usize::MAX && cur >= m {
                h_sum += tree.height[cur];
                h_cnt += 1.0;
                if cur == tree.root {
                    break;
                }
                cur = tree.parent[cur];
            }
            if h_cnt > 0.0 {
                h_sum / h_cnt
            } else {
                rdiv
            }
        } else {
            rdiv
        };
        let p = tree.parent[u];
        let sib = if tree.left[p] == u {
            tree.right[p]
        } else {
            tree.left[p]
        };
        let (_, sis_dist) = tree.nearest_sister_leaf(u);

        // 向上 4 层祖先局部 Colless 不平衡度
        let mut cur_a = p;
        let mut col_acc = 0.0f64;
        let mut col_n = 0.0f64;
        for _ in 0..4 {
            if cur_a == usize::MAX || cur_a < m {
                break;
            }
            let nl = tree.sub_size[tree.left[cur_a]] as f64;
            let nr = tree.sub_size[tree.right[cur_a]] as f64;
            if nl + nr > 0.0 {
                col_acc += (nl - nr).abs() / (nl + nr);
                col_n += 1.0;
            }
            if cur_a == tree.root {
                break;
            }
            cur_a = tree.parent[cur_a];
        }

        let anc4 = tree.find_clade_ancestor(u, 4.min(m));
        let anc8 = tree.find_clade_ancestor(u, 8.min(m));
        let anc16 = tree.find_clade_ancestor(u, 16.min(m));
        let anc32 = tree.find_clade_ancestor(u, 32.min(m));

        let c8_edges = sub_edges[anc8].max(1) as f64;
        let c8_mean_bl = sub_bl_sum[anc8] / c8_edges;
        let c8_var_bl = (sub_bl_sq[anc8] / c8_edges - c8_mean_bl * c8_mean_bl).max(0.0);
        let c8_disp = if c8_mean_bl > 1e-9 {
            c8_var_bl.sqrt() / c8_mean_bl
        } else {
            0.0
        };

        let (c8_cap, c8_ret, c8_flow, c8_amt) = clade_other_means(anc8, u);
        let (_, c16_ret, c16_flow, _) = clade_other_means(anc16, u);

        let row = &mut feats[u];
        row[0] = term as f32;
        row[1] = (term / (c8_mean_bl + 1e-6)) as f32;
        row[2] = sis_dist as f32;
        row[3] = div_metric as f32;
        row[4] = if rdiv > 1e-9 {
            ((rdiv - term).max(0.0) / rdiv) as f32
        } else {
            0.0
        };
        row[5] = (tree.depth_steps[u] as f64 / norm_log_m) as f32;
        row[6] = if col_n > 0.0 {
            (col_acc / col_n) as f32
        } else {
            0.0
        };
        row[7] = ((tree.sub_size[sib] as f64 + 1.0).ln()) as f32;
        row[8] = tree.height[anc8] as f32;
        row[9] = c8_disp as f32;
        row[10] = clade_purity(anc4, u) as f32;
        row[11] = clade_purity(anc8, u) as f32;
        row[12] = clade_purity(anc16, u) as f32;
        row[13] = clade_purity(anc32, u) as f32;
        row[14] = if metas[u].log_cap.is_finite() && c8_cap.is_finite() {
            (metas[u].log_cap - c8_cap) as f32
        } else {
            f32::NAN
        };
        row[15] = (metas[u].ret - c8_ret) as f32;
        row[16] = (metas[u].ret - c16_ret) as f32;
        row[17] = (metas[u].flow - c8_flow) as f32;
        row[18] = (metas[u].flow - c16_flow) as f32;
        row[19] = (metas[u].log_amt - c8_amt) as f32;
        row[20] = c8_ret as f32;
        row[21] = c8_flow as f32;
    }

    feats
}

/// 计算两个已排序 `usize` 切片的 Jaccard 跃迁率 `1 - |A ∩ B| / |A ∪ B|`（排除自身 `exclude`）
fn jaccard_jump_sorted(a: &[usize], b: &[usize], exclude: usize) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let (mut inter, mut na, mut nb) = (0usize, 0usize, 0usize);
    while i < a.len() && a[i] == exclude {
        i += 1;
    }
    while j < b.len() && b[j] == exclude {
        j += 1;
    }
    while i < a.len() || j < b.len() {
        let va = if i < a.len() { a[i] } else { usize::MAX };
        let vb = if j < b.len() { b[j] } else { usize::MAX };
        if va == exclude {
            i += 1;
            continue;
        }
        if vb == exclude {
            j += 1;
            continue;
        }
        if va == vb {
            inter += 1;
            na += 1;
            nb += 1;
            i += 1;
            j += 1;
        } else if va < vb {
            na += 1;
            i += 1;
        } else {
            nb += 1;
            j += 1;
        }
    }
    let uni = na + nb - inter;
    if uni == 0 {
        f64::NAN
    } else {
        1.0 - (inter as f64) / (uni as f64)
    }
}

/// 7. 双树对比（复用缓冲写入版，避免行业内循环 31 次重复分配 O(n_global) 数组）
#[allow(clippy::too_many_arguments)]
pub fn extract_clade_jump_features_into(
    out: &mut [[f32; N_JUMP_FEATS]],
    g2l_1: &mut [usize],
    g2l_2: &mut [usize],
    t1: &RootedPhyloTree,
    metas1: &[LeafMeta],
    feats1: &[[f32; N_TREE_FEATS]],
    t2: &RootedPhyloTree,
    metas2: &[LeafMeta],
    feats2: &[[f32; N_TREE_FEATS]],
    curr_ret: &[f64],
    curr_flow: &[f64],
    curr_log_amt: &[f64],
    curr_log_cap: &[f64],
    curr_valid: &[bool],
) {
    if t1.n_leaves <= 4 || t2.n_leaves <= 4 {
        return;
    }

    for (li, m) in metas1.iter().enumerate() {
        g2l_1[m.global_idx] = li;
    }
    for (li, m) in metas2.iter().enumerate() {
        g2l_2[m.global_idx] = li;
    }

    let euler1_global: Vec<usize> = t1
        .euler_leaves
        .iter()
        .map(|&l| metas1[l].global_idx)
        .collect();
    let euler2_global: Vec<usize> = t2
        .euler_leaves
        .iter()
        .map(|&l| metas2[l].global_idx)
        .collect();

    let mut s1 = Vec::with_capacity(64);
    let mut s2 = Vec::with_capacity(64);

    // 仅遍历 metas2 中存在的股票，O(m2) 替代 O(n_global)！
    for (l2, m2) in metas2.iter().enumerate() {
        let g = m2.global_idx;
        let l1 = g2l_1[g];
        if l1 == usize::MAX || !curr_valid[g] {
            continue;
        }

        let fill_clade = |tree: &RootedPhyloTree,
                          eg: &[usize],
                          lf: usize,
                          k: usize,
                          dst: &mut Vec<usize>| {
            let anc = tree.find_clade_ancestor(lf, k.min(tree.n_leaves));
            dst.clear();
            let slice = &eg[tree.tin[anc]..tree.tout[anc]];
            // 控制极大退化子树切片开销，若某层一口气并入过多则截取叶节点周围窗口（保持确定性）
            if slice.len() <= k * 4 {
                dst.extend_from_slice(slice);
            } else {
                let pos = tree.tin[lf];
                let half = k * 2;
                let a = pos.saturating_sub(half).max(tree.tin[anc]);
                let b = (a + k * 4).min(tree.tout[anc]);
                dst.extend_from_slice(&eg[a..b]);
            }
            dst.sort_unstable();
        };

        fill_clade(t1, &euler1_global, l1, 8, &mut s1);
        fill_clade(t2, &euler2_global, l2, 8, &mut s2);
        let jacc8 = jaccard_jump_sorted(&s1, &s2, g);

        // 最近姊妹股在今天新树上的疏远度
        let (sis1_local, _) = t1.nearest_sister_leaf(l1);
        let sis1_global = metas1[sis1_local].global_idx;
        let sis_far = if g2l_2[sis1_global] != usize::MAX {
            t2.patristic_dist(l2, g2l_2[sis1_global])
        } else {
            f64::NAN
        };

        fill_clade(t1, &euler1_global, l1, 16, &mut s1);
        fill_clade(t2, &euler2_global, l2, 16, &mut s2);
        let jacc16 = jaccard_jump_sorted(&s1, &s2, g);

        // 计算旧支系室友 s1 与新支系室友 s2 在【当前时段】的平均表现（零未来信息！）
        let clade_curr_stats = |members: &[usize]| -> (f64, f64, f64, f64) {
            let mut sr = 0.0;
            let mut sf = 0.0;
            let mut sa = 0.0;
            let mut n = 0usize;
            let mut sc = 0.0;
            let mut nc = 0usize;
            for &x in members {
                if x == g {
                    continue;
                }
                if curr_valid[x] {
                    sr += curr_ret[x];
                    sf += curr_flow[x];
                    sa += curr_log_amt[x];
                    n += 1;
                }
                if curr_log_cap[x].is_finite() {
                    sc += curr_log_cap[x];
                    nc += 1;
                }
            }
            let nf = n as f64;
            if n > 0 {
                (
                    sr / nf,
                    sf / nf,
                    sa / nf,
                    if nc > 0 { sc / nc as f64 } else { f64::NAN },
                )
            } else {
                (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
            }
        };

        let (old_ret, old_flow, old_amt, old_cap) = clade_curr_stats(&s1);
        let (new_ret, new_flow, new_amt, new_cap) = clade_curr_stats(&s2);

        fill_clade(t1, &euler1_global, l1, 32, &mut s1);
        fill_clade(t2, &euler2_global, l2, 32, &mut s2);
        let jacc32 = jaccard_jump_sorted(&s1, &s2, g);

        let f1 = &feats1[l1];
        let f2 = &feats2[l2];
        let row = &mut out[g];
        row[0] = jacc8 as f32;
        row[1] = jacc16 as f32;
        row[2] = jacc32 as f32;
        row[3] = sis_far as f32;
        row[4] = f2[0] - f1[0]; // term_len delta
        row[5] = f2[5] - f1[5]; // node_depth delta
        row[6] = f2[3] - f1[3]; // root_tip_div delta
        row[7] = f2[6] - f1[6]; // local_colless delta
        row[8] = f2[12] - f1[12]; // clade16_pur delta
        row[9] = (new_ret - old_ret) as f32;
        row[10] = (new_flow - old_flow) as f32;
        row[11] = (new_amt - old_amt) as f32;
        row[12] = if new_cap.is_finite() && old_cap.is_finite() {
            (new_cap - old_cap) as f32
        } else {
            f32::NAN
        };
        row[13] = if jacc16.is_finite() && new_ret.is_finite() {
            (jacc16 * (new_ret - curr_ret[g])) as f32
        } else {
            f32::NAN
        };
    }

    // 仅重置本次写过的槽位，O(m1 + m2) 归还干净缓冲
    for m in metas1 {
        g2l_1[m.global_idx] = usize::MAX;
    }
    for m in metas2 {
        g2l_2[m.global_idx] = usize::MAX;
    }
}

/// 7. 双树对比：计算从旧演化树 `t1`（上午或昨天）到新演化树 `t2`（下午或今天）的 14 维树枝跃迁因子！
/// 输出长度为全局股票总数 `n_global`。
#[allow(clippy::too_many_arguments)]
pub fn extract_clade_jump_features(
    n_global: usize,
    t1: &RootedPhyloTree,
    metas1: &[LeafMeta],
    feats1: &[[f32; N_TREE_FEATS]],
    t2: &RootedPhyloTree,
    metas2: &[LeafMeta],
    feats2: &[[f32; N_TREE_FEATS]],
    curr_ret: &[f64],
    curr_flow: &[f64],
    curr_log_amt: &[f64],
    curr_log_cap: &[f64],
    curr_valid: &[bool],
) -> Vec<[f32; N_JUMP_FEATS]> {
    let mut out = vec![[f32::NAN; N_JUMP_FEATS]; n_global];
    if t1.n_leaves <= 4 || t2.n_leaves <= 4 {
        return out;
    }
    let mut g2l_1 = vec![usize::MAX; n_global];
    let mut g2l_2 = vec![usize::MAX; n_global];
    extract_clade_jump_features_into(
        &mut out,
        &mut g2l_1,
        &mut g2l_2,
        t1,
        metas1,
        feats1,
        t2,
        metas2,
        feats2,
        curr_ret,
        curr_flow,
        curr_log_amt,
        curr_log_cap,
        curr_valid,
    );
    out
}
