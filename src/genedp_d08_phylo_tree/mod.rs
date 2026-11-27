//! 基因动态规划 · 方向 8「演化树」：全市场与行业比对距离建树、拓扑位置与树枝跃迁。
//! 由沙箱 `sandbox_genedp_d08_phylo_tree` 极限压速版无损迁入（全市场每股 27,884 个独立因子，与沙箱逐位等价）。
//!
//! 架构与口径：
//! - 依赖当日（t）与前一日（t-1）全市场 Level2 逐笔/撤单/十档盘口，以及申万一级行业（<= t）与前日流通市值（<= t-1，严格零前视），不落盘任何中间文件；内置进程内有界 1 日滚动内存缓存（仅缓存单股前 3 时段编码产物，受 `RUST_PYFUNC_DISABLE_GENEDP_CACHE` 控制）；
//! - 第 1 层（`letters`）：8 套微观行为字母表（price / volsig / size / big / cxl / oid / book / vc_volsig），全天单次大单识别与 30s 时间格零拷贝视图复用；
//! - 第 2 层（`align_dist`）：1-vs-32 AVX-512BW 与 32-way AVX-512VBMI 无分支带状仿射空位动态规划 + 30 锚点与 18 维 k-mer 联合 4×16 AVX-512F 候选召回 + 行业全配对精确矩阵；
//! - 第 3 层（`phylo_tree`）：全市场稀疏 UPGMA（Nearest-Neighbor Heap）、分层锚点导引 NJ、Kruskal MST + 行业内精确 UPGMA / AVX-512F Saitou-Nei NJ / MST + 双树支系跃迁；
//! - 第 4 层（`mod`）：Part 1 单时段静态演化树与结构增益（13,296 列）+ Part 2 跨时段差（7,776 列）+ Part 3 日内/隔夜树枝跃迁（5,376 列）+ Part 4 60s 粗粒度稳健性与行业/市值组内超额（1,436 列）= 27,884 列；
//! - 撤单可用性红线：仅 `cxl` 字母表衍生的 3,502 列名含 `_cxl_`，沪市 20211105 / 深市 20160104 之前严格写 `NaN`；
//! - 统一 Level2 读取经 `reader.rs` 收口至 `crate::fast_csv_reader`，白名单、前一日与日频变量经 `crate::data_paths` / `crate::genedp_common` 解析，零硬编码路径。

pub mod align_dist;
pub mod letters;
pub mod phylo_tree;
pub mod reader;

use align_dist::{
    compute_dense_corr_matrix, compute_dense_dp_upper_dist, compute_edges_corr_dist,
    compute_edges_dp_dist_with_anchors, compute_edges_ug_dist, screen_full_market_candidates,
    select_market_anchors, PackedSeqs32,
};
use hdf5_metno as hdf5;
use letters::*;
use phylo_tree::*;
use pyo3::prelude::*;
use rayon::prelude::*;
use reader::{read_market_fast, read_trade_fast_inner};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub const N_FACTORS: usize = 27_884;

/// 进程内有界 1 日滚动内存缓存（仅存单股前 3 时段 all/pm/tail 编码产物 `StockDayPack`，约 ~190 MB/日）：
/// - 缓存键 `(level2_root, wl_hash, date)`；不含任何 H5 行业/市值数据；
/// - 严格容量上限 1 条（新日写入原子覆盖并释放旧日）；
/// - 尊重 `crate::genedp_common::day_cache_disabled()`（禁用时不读不写）。
type DayPackCacheKey = (String, u64, i64);
type DayPackMap = HashMap<String, StockDayPack>;

fn day_pack_cache() -> &'static Mutex<Option<(DayPackCacheKey, Arc<DayPackMap>)>> {
    static CACHE: OnceLock<Mutex<Option<(DayPackCacheKey, Arc<DayPackMap>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn get_cached_day_packs(key: &DayPackCacheKey) -> Option<Arc<DayPackMap>> {
    if crate::genedp_common::day_cache_disabled() {
        return None;
    }
    let guard = day_pack_cache().lock().ok()?;
    match guard.as_ref() {
        Some((k, v)) if k == key => Some(Arc::clone(v)),
        _ => None,
    }
}

fn put_cached_day_packs(key: DayPackCacheKey, map: Arc<DayPackMap>) {
    if crate::genedp_common::day_cache_disabled() {
        return;
    }
    if let Ok(mut guard) = day_pack_cache().lock() {
        *guard = Some((key, map));
    }
}

/// 单股单日 Level2 读盘与字母表编码（纯单股单日函数，与当日截面股票池/行业/市值完全无关）。
fn load_and_encode_stock(code: &str, d_use: i64, sp_use: &[SliceSpec]) -> StockDayPack {
    let need_cxl = cxl_available_single(code, d_use);
    let all_tr = read_trade_fast_inner(code, d_use, need_cxl, true).unwrap_or_default();
    if all_tr.is_empty() {
        return StockDayPack {
            states: vec![WinStockState::default(); sp_use.len()],
            alphas: vec![Default::default(); sp_use.len()],
        };
    }
    let (tr, ca) = split_trades_cancels(all_tr, need_cxl);
    let mkt = read_market_fast(code, d_use).unwrap_or_default();
    encode_stock_day(code, d_use, sp_use, &tr, &ca, &mkt)
}

const N_ANCHORS: usize = 30; // 30 锚点 + 18 k-mer = 48 维 (3 x 16 AVX-512 对齐)
const CAND_TOP_K: usize = 24;

const DIST_TAGS_4: [&str; 4] = ["dpL", "dpT", "ug", "corr"];
const DIST_TAGS_3: [&str; 3] = ["dpL", "dpT", "corr"];
const DIST_MAP_4_FROM_3: [usize; 3] = [0, 1, 3]; // 在 mkt_* 数组中的下标

const P2_SPECS: [(usize, usize, &str); 3] = [
    (SLICE_PM, SLICE_ALL, "p2_d_pm_all"),
    (SLICE_TAIL, SLICE_ALL, "p2_d_tail_all"),
    (SLICE_TAIL, SLICE_PM, "p2_d_tail_pm"),
];

// term_len, term_rel_clade, root_tip_div, node_depth, local_colless, clade8_pur, clade8_ret_div, clade8_flow_div
const KEY_TREE_8: [usize; 8] = [0, 1, 3, 5, 6, 11, 15, 17];
// jump_jacc8, jump_jacc16, jump_sister_far, jump_term_delta, jump_pur_delta, jump_to_hot_ret, jump_to_hot_flow, jump_ret_lag_new
const KEY_JUMP_8: [usize; 8] = [0, 1, 3, 4, 8, 9, 10, 13];

/// 从日频变量目录 `{vars_root}/{dir}/{field}.h5` 读取 `<= target_date` 最近一行并对齐到 `codes`
fn read_h5_row_aligned(
    dir: &str,
    field: &str,
    target_date: i64,
    codes: &[String],
) -> std::io::Result<Vec<f64>> {
    let cal_path = crate::genedp_common::vars_file(&format!("{dir}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{dir}/symbol_map.csv"));
    let h5_path = crate::genedp_common::vars_file(&format!("{dir}/{field}.h5"));
    let cal_str = std::fs::read_to_string(&cal_path).map_err(|e| {
        crate::genedp_common::invalid(format!("读取 H5 calendar_map.csv 失败 {cal_path}: {e}"))
    })?;
    let sym_str = std::fs::read_to_string(&sym_path).map_err(|e| {
        crate::genedp_common::invalid(format!("读取 H5 symbol_map.csv 失败 {sym_path}: {e}"))
    })?;
    let dates: Vec<i64> = cal_str
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let r = dates.partition_point(|&d| d <= target_date);
    if r == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "{dir}/{field}.h5 无 {target_date} 及以前日期"
        )));
    }

    // HashMap 仅用于 O(1) 点查，绝不遍历其键序！
    let mut code_to_col: HashMap<String, usize> = HashMap::with_capacity(6000);
    for line in sym_str.lines().skip(1) {
        let mut sp = line.split(',');
        let c = sp.next().unwrap_or("").trim();
        let p = sp.next().unwrap_or("").trim();
        if !c.is_empty() {
            if let Ok(col_idx) = p.parse::<usize>() {
                code_to_col.insert(format!("{c:0>6}"), col_idx);
            }
        }
    }
    let n_sym = code_to_col.len();
    let file = hdf5::File::open(&h5_path)
        .map_err(|e| crate::genedp_common::invalid(format!("打开 H5 文件失败 {h5_path}: {e}")))?;
    let ds = file.dataset("data").map_err(|e| {
        crate::genedp_common::invalid(format!("打开 H5 dataset('data') 失败 {h5_path}: {e}"))
    })?;
    let ncol = ds.shape()[1].min(n_sym.max(1));
    let row: ndarray::Array2<f64> = ds
        .read_slice_2d(ndarray::s![(r - 1)..r, ..ncol])
        .map_err(|e| crate::genedp_common::invalid(format!("读取 H5 行切片失败 {h5_path}: {e}")))?;

    Ok(codes
        .iter()
        .map(|c| match code_to_col.get(c) {
            Some(&col) if col < ncol => row[[0, col]],
            _ => f64::NAN,
        })
        .collect())
}

/// 单个（时段切片, 字母表）的全套建树产物（供单时段因子、跨时段差、树枝跃迁复用）
struct SliceAlphaTrees {
    // 全市场 4 种距离: 0=dpL, 1=dpT, 2=ug, 3=corr (若 need_ug=false 则 [2] 为 None)
    mkt_metas: Vec<LeafMeta>,
    mkt_upgma: [Option<(RootedPhyloTree, Vec<[f32; N_TREE_FEATS]>)>; 4],
    mkt_hphylo: [Option<(RootedPhyloTree, Vec<[f32; N_TREE_FEATS]>)>; 4],
    mkt_mst: [Option<Vec<[f32; N_MST_FEATS]>>; 4],
    // 行业内 3 种距离: 0=dpL, 1=dpT, 2=corr
    ind_upgma_vals: [Vec<[f32; N_TREE_FEATS]>; 3],
    ind_nj_vals: [Vec<[f32; N_TREE_FEATS]>; 3],
    ind_mst_vals: [Vec<[f32; N_MST_FEATS]>; 3],
    // 保存每个行业 (1..=31) 的树以便精确计算行业内树枝跃迁：[dist_idx][ind_idx]
    ind_upgma_trees: [Vec<Option<(RootedPhyloTree, Vec<LeafMeta>, Vec<[f32; N_TREE_FEATS]>)>>; 3],
    ind_nj_trees: [Vec<Option<(RootedPhyloTree, Vec<LeafMeta>, Vec<[f32; N_TREE_FEATS]>)>>; 3],
}

#[allow(clippy::too_many_arguments)]
fn build_slice_alpha_bundle(
    slice_tag: &str,
    alpha_idx: usize,
    packs: &[&StockDayPack],
    slice_idx: usize,
    industries: &[i32],
    log_caps: &[f64],
    need_ug: bool,
    need_corr_and_tight: bool,
) -> SliceAlphaTrees {
    let n_global = packs.len();
    let (band_l, band_t) = match slice_tag {
        "all" => (10usize, 5usize),
        "pm" | "am" | "all60" => (8usize, 4usize),
        _ => (8usize, 4usize),
    };

    // 1. 收集当前（切片, 字母表）下的有效股票
    let mut mkt_metas = Vec::with_capacity(n_global);
    let mut mkt_seqs: Vec<&EncodedSeq> = Vec::with_capacity(n_global);
    for g in 0..n_global {
        let es = &packs[g].alphas[slice_idx][alpha_idx];
        let st = &packs[g].states[slice_idx];
        if es.valid && st.valid_trade {
            mkt_metas.push(LeafMeta {
                global_idx: g,
                ind_id: industries[g],
                cap_tier: 0,
                log_cap: log_caps[g],
                ret: st.ret,
                flow: st.flow,
                log_amt: st.log_amt,
            });
            mkt_seqs.push(es);
        }
    }

    let m = mkt_seqs.len();
    let mut mkt_upgma: [Option<(RootedPhyloTree, Vec<[f32; N_TREE_FEATS]>)>; 4] =
        [None, None, None, None];
    let mut mkt_hphylo: [Option<(RootedPhyloTree, Vec<[f32; N_TREE_FEATS]>)>; 4] =
        [None, None, None, None];
    let mut mkt_mst: [Option<Vec<[f32; N_MST_FEATS]>>; 4] = [None, None, None, None];

    if m >= 6 {
        let local_inds: Vec<i32> = mkt_metas.iter().map(|x| x.ind_id).collect();
        let local_caps: Vec<f64> = mkt_metas.iter().map(|x| x.log_cap).collect();
        let anchors = select_market_anchors(m, &local_inds, &local_caps, N_ANCHORS);
        let packed_mkt = PackedSeqs32::build(&mkt_seqs);
        let (cand_edges, anc_dists_l) =
            screen_full_market_candidates(&mkt_seqs, &packed_mkt, &anchors, 3, 1, band_l, CAND_TOP_K);

        let d_dp_l = compute_edges_dp_dist_with_anchors(
            &mkt_seqs,
            &packed_mkt,
            &anchors,
            Some(&anc_dists_l),
            &cand_edges,
            3,
            1,
            band_l,
        );
        let t_up_l = build_sparse_upgma(m, &cand_edges, &d_dp_l);
        let f_up_l = extract_rooted_tree_features(&t_up_l, &mkt_metas, false);
        let t_hp_l = build_hierarchical_phylo(m, &anchors, &cand_edges, &d_dp_l);
        let f_hp_l = extract_rooted_tree_features(&t_hp_l, &mkt_metas, false);
        let f_mst_l = build_mst_and_extract(m, &cand_edges, &d_dp_l, &mkt_metas, false);

        mkt_upgma[0] = Some((t_up_l, f_up_l));
        mkt_hphylo[0] = Some((t_hp_l, f_hp_l));
        mkt_mst[0] = Some(f_mst_l);

        if need_corr_and_tight {
            let d_dp_t = compute_edges_dp_dist_with_anchors(
                &mkt_seqs,
                &packed_mkt,
                &anchors,
                None,
                &cand_edges,
                7,
                2,
                band_t,
            );
            let t_up_t = build_sparse_upgma(m, &cand_edges, &d_dp_t);
            let f_up_t = extract_rooted_tree_features(&t_up_t, &mkt_metas, false);
            let t_hp_t = build_hierarchical_phylo(m, &anchors, &cand_edges, &d_dp_t);
            let f_hp_t = extract_rooted_tree_features(&t_hp_t, &mkt_metas, false);
            let f_mst_t = build_mst_and_extract(m, &cand_edges, &d_dp_t, &mkt_metas, false);
            mkt_upgma[1] = Some((t_up_t, f_up_t));
            mkt_hphylo[1] = Some((t_hp_t, f_hp_t));
            mkt_mst[1] = Some(f_mst_t);

            let d_corr = compute_edges_corr_dist(&mkt_seqs, &cand_edges);
            let t_up_c = build_sparse_upgma(m, &cand_edges, &d_corr);
            let f_up_c = extract_rooted_tree_features(&t_up_c, &mkt_metas, false);
            let t_hp_c = build_hierarchical_phylo(m, &anchors, &cand_edges, &d_corr);
            let f_hp_c = extract_rooted_tree_features(&t_hp_c, &mkt_metas, false);
            let f_mst_c = build_mst_and_extract(m, &cand_edges, &d_corr, &mkt_metas, false);
            mkt_upgma[3] = Some((t_up_c, f_up_c));
            mkt_hphylo[3] = Some((t_hp_c, f_hp_c));
            mkt_mst[3] = Some(f_mst_c);

            if need_ug {
                let d_ug = compute_edges_ug_dist(&mkt_seqs, &cand_edges);
                let t_up_u = build_sparse_upgma(m, &cand_edges, &d_ug);
                let f_up_u = extract_rooted_tree_features(&t_up_u, &mkt_metas, false);
                let t_hp_u = build_hierarchical_phylo(m, &anchors, &cand_edges, &d_ug);
                let f_hp_u = extract_rooted_tree_features(&t_hp_u, &mkt_metas, false);
                let f_mst_u = build_mst_and_extract(m, &cand_edges, &d_ug, &mkt_metas, false);
                mkt_upgma[2] = Some((t_up_u, f_up_u));
                mkt_hphylo[2] = Some((t_hp_u, f_hp_u));
                mkt_mst[2] = Some(f_mst_u);
            }
        }
    }

    // 2. 申万一级行业内部（1..=31）精确全配对演化树构建（31 个行业并行）
    let n_dists_ind = if need_corr_and_tight { 3 } else { 1 };
    let mut ind_upgma_vals = [
        vec![[f32::NAN; N_TREE_FEATS]; n_global],
        vec![[f32::NAN; N_TREE_FEATS]; n_global],
        vec![[f32::NAN; N_TREE_FEATS]; n_global],
    ];
    let mut ind_nj_vals = [
        vec![[f32::NAN; N_TREE_FEATS]; n_global],
        vec![[f32::NAN; N_TREE_FEATS]; n_global],
        vec![[f32::NAN; N_TREE_FEATS]; n_global],
    ];
    let mut ind_mst_vals = [
        vec![[f32::NAN; N_MST_FEATS]; n_global],
        vec![[f32::NAN; N_MST_FEATS]; n_global],
        vec![[f32::NAN; N_MST_FEATS]; n_global],
    ];
    let mut ind_upgma_trees: [Vec<
        Option<(RootedPhyloTree, Vec<LeafMeta>, Vec<[f32; N_TREE_FEATS]>)>,
    >; 3] = [vec![None; 32], vec![None; 32], vec![None; 32]];
    let mut ind_nj_trees: [Vec<Option<(RootedPhyloTree, Vec<LeafMeta>, Vec<[f32; N_TREE_FEATS]>)>>;
        3] = [vec![None; 32], vec![None; 32], vec![None; 32]];

    // 按行业分组
    let mut by_ind: Vec<Vec<LeafMeta>> = vec![Vec::new(); 32];
    for meta in &mkt_metas {
        if meta.ind_id >= 1 && meta.ind_id <= 31 {
            by_ind[meta.ind_id as usize].push(*meta);
        }
    }

    // 计算本行业内昨日流通市值四分位档 cap_tier (1..=4)，使行业内树的 clade*_pur 有真实截面区分度
    for ind_id in 1..=31 {
        let grp = &mut by_ind[ind_id];
        if grp.len() < 5 {
            continue;
        }
        let mut caps: Vec<f64> = grp
            .iter()
            .filter_map(|m| if m.log_cap.is_finite() { Some(m.log_cap) } else { None })
            .collect();
        if caps.len() >= 4 {
            caps.sort_unstable_by(|a, b| a.total_cmp(b));
            let q1 = caps[caps.len() / 4];
            let q2 = caps[caps.len() / 2];
            let q3 = caps[caps.len() * 3 / 4];
            for m_item in grp.iter_mut() {
                if m_item.log_cap.is_finite() {
                    m_item.cap_tier = if m_item.log_cap <= q1 {
                        1
                    } else if m_item.log_cap <= q2 {
                        2
                    } else if m_item.log_cap <= q3 {
                        3
                    } else {
                        4
                    };
                }
            }
        }
    }

    // 并行跑 31 个申万一级行业的全配对精确矩阵建树
    let ind_results: Vec<_> = (1..=31usize)
        .into_par_iter()
        .map(|ind_id| {
            let grp = &by_ind[ind_id];
            let k = grp.len();
            if k < 5 {
                return (ind_id, Vec::new());
            }
            let seqs_g: Vec<&EncodedSeq> = grp
                .iter()
                .map(|m_item| &packs[m_item.global_idx].alphas[slice_idx][alpha_idx])
                .collect();
            let mut full_edges = Vec::with_capacity(k * (k - 1) / 2);
            for u in 0..k {
                for v in (u + 1)..k {
                    full_edges.push((u, v));
                }
            }

            let edges_to_mat = |ed_dists: &[f64]| -> Vec<f64> {
                let mut mat = vec![0.0f64; k * k];
                let mut idx = 0usize;
                for u in 0..k {
                    for v in (u + 1)..k {
                        let d = ed_dists[idx];
                        mat[u * k + v] = d;
                        mat[v * k + u] = d;
                        idx += 1;
                    }
                }
                mat
            };

            let mut per_dist = Vec::with_capacity(n_dists_ind);
            let packed_g = PackedSeqs32::build(&seqs_g);

            // dist 0: dpL
            let d_l = compute_dense_dp_upper_dist(&seqs_g, &packed_g, 3, 1, band_l);
            let mat_l = edges_to_mat(&d_l);
            let up_l = build_exact_upgma(k, &mat_l);
            let f_up_l = extract_rooted_tree_features(&up_l, grp, true);
            let nj_l = build_exact_nj(k, &mat_l);
            let f_nj_l = extract_rooted_tree_features(&nj_l, grp, true);
            let f_mst_l = build_mst_and_extract(k, &full_edges, &d_l, grp, true);
            per_dist.push((0usize, up_l, f_up_l, nj_l, f_nj_l, f_mst_l));

            if need_corr_and_tight {
                // dist 1: dpT
                let d_t = compute_dense_dp_upper_dist(&seqs_g, &packed_g, 7, 2, band_t);
                let mat_t = edges_to_mat(&d_t);
                let up_t = build_exact_upgma(k, &mat_t);
                let f_up_t = extract_rooted_tree_features(&up_t, grp, true);
                let nj_t = build_exact_nj(k, &mat_t);
                let f_nj_t = extract_rooted_tree_features(&nj_t, grp, true);
                let f_mst_t = build_mst_and_extract(k, &full_edges, &d_t, grp, true);
                per_dist.push((1usize, up_t, f_up_t, nj_t, f_nj_t, f_mst_t));

                // dist 2: corr（直接调公共核 batch_corr_upper_row_major_f32）
                let mat_c = compute_dense_corr_matrix(&seqs_g);
                let mut d_c = Vec::with_capacity(full_edges.len());
                for &(u, v) in &full_edges {
                    d_c.push(mat_c[u * k + v]);
                }
                let up_c = build_exact_upgma(k, &mat_c);
                let f_up_c = extract_rooted_tree_features(&up_c, grp, true);
                let nj_c = build_exact_nj(k, &mat_c);
                let f_nj_c = extract_rooted_tree_features(&nj_c, grp, true);
                let f_mst_c = build_mst_and_extract(k, &full_edges, &d_c, grp, true);
                per_dist.push((2usize, up_c, f_up_c, nj_c, f_nj_c, f_mst_c));
            }
            (ind_id, per_dist)
        })
        .collect();

    for (ind_id, per_dist) in ind_results {
        let grp = &by_ind[ind_id];
        for (di, up_t, f_up, nj_t, f_nj, f_mst) in per_dist {
            for (li, meta) in grp.iter().enumerate() {
                let g = meta.global_idx;
                ind_upgma_vals[di][g] = f_up[li];
                ind_nj_vals[di][g] = f_nj[li];
                ind_mst_vals[di][g] = f_mst[li];
            }
            ind_upgma_trees[di][ind_id] = Some((up_t, grp.clone(), f_up));
            ind_nj_trees[di][ind_id] = Some((nj_t, grp.clone(), f_nj));
        }
    }

    SliceAlphaTrees {
        mkt_metas,
        mkt_upgma,
        mkt_hphylo,
        mkt_mst,
        ind_upgma_vals,
        ind_nj_vals,
        ind_mst_vals,
        ind_upgma_trees,
        ind_nj_trees,
    }
}

/// 辅助：合并 31 个行业的双树跃迁结果到全局 `n_global`（复用 g2l 缓冲，零 31 次全局重分配）
#[allow(clippy::too_many_arguments)]
fn compute_industry_jump_global(
    n_global: usize,
    trees1: &[Option<(RootedPhyloTree, Vec<LeafMeta>, Vec<[f32; N_TREE_FEATS]>)>],
    trees2: &[Option<(RootedPhyloTree, Vec<LeafMeta>, Vec<[f32; N_TREE_FEATS]>)>],
    curr_ret: &[f64],
    curr_flow: &[f64],
    curr_log_amt: &[f64],
    curr_log_cap: &[f64],
    curr_valid: &[bool],
) -> Vec<[f32; N_JUMP_FEATS]> {
    let mut out = vec![[f32::NAN; N_JUMP_FEATS]; n_global];
    let mut g2l_1 = vec![usize::MAX; n_global];
    let mut g2l_2 = vec![usize::MAX; n_global];
    for ind_id in 1..=31 {
        if let (Some((t1, m1, f1)), Some((t2, m2, f2))) = (&trees1[ind_id], &trees2[ind_id]) {
            extract_clade_jump_features_into(
                &mut out,
                &mut g2l_1,
                &mut g2l_2,
                t1,
                m1,
                f1,
                t2,
                m2,
                f2,
                curr_ret,
                curr_flow,
                curr_log_amt,
                curr_log_cap,
                curr_valid,
            );
        }
    }
    out
}

/// 组内去均值超额（group_id > 0 参与分组，组内有效样本 >= 3 才计算）
fn group_demean_col(vals: &[f32], groups: &[i32], max_grp: usize) -> Vec<f32> {
    let n = vals.len();
    let mut sum = vec![0.0f64; max_grp + 1];
    let mut cnt = vec![0usize; max_grp + 1];
    for i in 0..n {
        let g = groups[i];
        let v = vals[i];
        if g > 0 && (g as usize) <= max_grp && v.is_finite() {
            sum[g as usize] += v as f64;
            cnt[g as usize] += 1;
        }
    }
    let mut out = vec![f32::NAN; n];
    for i in 0..n {
        let g = groups[i];
        let v = vals[i];
        if g > 0 && (g as usize) <= max_grp && v.is_finite() && cnt[g as usize] >= 3 {
            let mean = sum[g as usize] / (cnt[g as usize] as f64);
            out[i] = (v as f64 - mean) as f32;
        }
    }
    out
}

/// 返回全部 27,884 个演化树因子名称，顺序与沙箱 `sandbox_genedp_d08_phylo_tree` 100% 一致。
pub fn genedp_d08_phylo_tree_names() -> Vec<String> {
    let mut col_names = Vec::with_capacity(N_FACTORS);
    let mut base_win_col_indices: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    // Part 1: 单时段静态演化树因子 (13,296 列)
    for wi in 0..3usize {
        let wtag = TODAY_SLICES[wi].tag;
        for ai_idx in 0..N_ALPHAS {
            let atag = ALPHA_NAMES[ai_idx];
            // 1A. 全市场树
            for di in 0..4usize {
                let dtag = DIST_TAGS_4[di];
                let in_diff_set = di != 2;
                for fk in 0..N_TREE_FEATS {
                    if in_diff_set {
                        base_win_col_indices[wi].push(col_names.len());
                    }
                    col_names.push(format!(
                        "p1_{wtag}_{atag}_{dtag}_m_upgma_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
                for fk in 0..N_TREE_FEATS {
                    if in_diff_set {
                        base_win_col_indices[wi].push(col_names.len());
                    }
                    col_names.push(format!(
                        "p1_{wtag}_{atag}_{dtag}_m_hphylo_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
                for fk in 0..N_MST_FEATS {
                    if in_diff_set {
                        base_win_col_indices[wi].push(col_names.len());
                    }
                    col_names.push(format!("p1_{wtag}_{atag}_{dtag}_m_{}", MST_FEAT_NAMES[fk]));
                }
            }
            // 1B. 行业内精确树
            for di in 0..3usize {
                let dtag = DIST_TAGS_3[di];
                for fk in 0..N_TREE_FEATS {
                    base_win_col_indices[wi].push(col_names.len());
                    col_names.push(format!(
                        "p1_{wtag}_{atag}_{dtag}_ind_upgma_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
                for fk in 0..N_TREE_FEATS {
                    base_win_col_indices[wi].push(col_names.len());
                    col_names.push(format!(
                        "p1_{wtag}_{atag}_{dtag}_ind_nj_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
                for fk in 0..N_MST_FEATS {
                    base_win_col_indices[wi].push(col_names.len());
                    col_names.push(format!(
                        "p1_{wtag}_{atag}_{dtag}_ind_{}",
                        MST_FEAT_NAMES[fk]
                    ));
                }
            }
            // 1C. DP 结构增益差
            for ref_tag in ["dpL_vs_ug", "dpL_vs_corr"] {
                for fk in 0..N_TREE_FEATS {
                    col_names.push(format!(
                        "p1g_{wtag}_{atag}_{ref_tag}_m_upgma_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
                for fk in 0..N_TREE_FEATS {
                    col_names.push(format!(
                        "p1g_{wtag}_{atag}_{ref_tag}_m_hphylo_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
            }
            for ref_tag in ["dpL_vs_dpT", "dpL_vs_corr"] {
                for fk in 0..N_TREE_FEATS {
                    col_names.push(format!(
                        "p1g_{wtag}_{atag}_{ref_tag}_ind_upgma_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
                for fk in 0..N_TREE_FEATS {
                    col_names.push(format!(
                        "p1g_{wtag}_{atag}_{ref_tag}_ind_nj_{}",
                        TREE_FEAT_NAMES[fk]
                    ));
                }
            }
        }
    }
    debug_assert_eq!(col_names.len(), 13_296);
    debug_assert_eq!(base_win_col_indices[0].len(), 2_592);

    // Part 2: 3 种跨时段差 (7,776 列)
    for &(w_hi, _, dprefix) in &P2_SPECS {
        for &idx_hi in &base_win_col_indices[w_hi] {
            let suffix = col_names[idx_hi]
                .splitn(3, '_')
                .nth(2)
                .expect("base factor name format")
                .to_string();
            col_names.push(format!("{dprefix}_{suffix}"));
        }
    }
    debug_assert_eq!(col_names.len(), 13_296 + 7_776);

    // Part 3: 跨时段与跨日树枝跃迁 (5,376 列)
    let mut jump_prefixes: Vec<(String, usize)> = Vec::with_capacity(32);
    for ai_idx in 0..N_ALPHAS {
        jump_prefixes.push(("p3_ampm".to_string(), ai_idx));
    }
    for wi in 0..3usize {
        let wtag = TODAY_SLICES[wi].tag;
        for ai_idx in 0..N_ALPHAS {
            jump_prefixes.push((format!("p3_ov_{wtag}"), ai_idx));
        }
    }
    for (prefix_tag, ai_idx) in jump_prefixes {
        let atag = ALPHA_NAMES[ai_idx];
        for dtag in DIST_TAGS_3 {
            for jn in JUMP_FEAT_NAMES {
                col_names.push(format!("{prefix_tag}_{atag}_{dtag}_m_upgma_{jn}"));
            }
            for jn in JUMP_FEAT_NAMES {
                col_names.push(format!("{prefix_tag}_{atag}_{dtag}_m_hphylo_{jn}"));
            }
            for jn in JUMP_FEAT_NAMES {
                col_names.push(format!("{prefix_tag}_{atag}_{dtag}_ind_upgma_{jn}"));
            }
            for jn in JUMP_FEAT_NAMES {
                col_names.push(format!("{prefix_tag}_{atag}_{dtag}_ind_nj_{jn}"));
            }
        }
    }
    debug_assert_eq!(col_names.len(), 13_296 + 7_776 + 5_376);

    // Part 4A: 全天 60s 粗粒度树及 (all60 - all30) 粒度差 (924 列)
    for ai_idx in 0..7usize {
        let atag = ALPHA_NAMES[ai_idx];
        for tn in TREE_FEAT_NAMES {
            col_names.push(format!("p4_all60_{atag}_dpL_m_upgma_{tn}"));
            col_names.push(format!("p4_dg60_{atag}_dpL_m_upgma_{tn}"));
        }
        for tn in TREE_FEAT_NAMES {
            col_names.push(format!("p4_all60_{atag}_dpL_ind_upgma_{tn}"));
            col_names.push(format!("p4_dg60_{atag}_dpL_ind_upgma_{tn}"));
        }
        for tn in TREE_FEAT_NAMES {
            col_names.push(format!("p4_all60_{atag}_dpL_ind_nj_{tn}"));
            col_names.push(format!("p4_dg60_{atag}_dpL_ind_nj_{tn}"));
        }
    }

    // Part 4B: 行业组内超额 (indx) 与昨日市值十档超额 (capx) (512 列)
    for &wi in &[SLICE_ALL, SLICE_PM] {
        let wtag = TODAY_SLICES[wi].tag;
        for ai_idx in 0..N_ALPHAS {
            let atag = ALPHA_NAMES[ai_idx];
            for &fk in &KEY_TREE_8 {
                col_names.push(format!(
                    "p4x_{wtag}_{atag}_dpL_m_upgma_{}_indx",
                    TREE_FEAT_NAMES[fk]
                ));
                col_names.push(format!(
                    "p4x_{wtag}_{atag}_dpL_m_upgma_{}_capx",
                    TREE_FEAT_NAMES[fk]
                ));
            }
            for &jk in &KEY_JUMP_8 {
                col_names.push(format!(
                    "p4x_ov_{wtag}_{atag}_dpL_m_upgma_{}_indx",
                    JUMP_FEAT_NAMES[jk]
                ));
                col_names.push(format!(
                    "p4x_ov_{wtag}_{atag}_dpL_m_upgma_{}_capx",
                    JUMP_FEAT_NAMES[jk]
                ));
            }
        }
    }

    assert_eq!(col_names.len(), N_FACTORS);
    col_names
}

/// 核心唯一真相源：读当日及前一日全市场 Level2 与申万一级行业/昨日流通市值，
/// 构建全市场与行业内全套演化树，计算全部 27,884 个因子并返回按代码升序、行优先展平 `(codes, vals)`。
/// 使用当前 rayon 线程池并行（不在内部自建线程池）。
pub fn compute_genedp_d08_phylo_tree_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let prev_date = crate::genedp_common::prev_level2_date(date).ok_or_else(|| {
        crate::genedp_common::invalid(format!(
            "{date} 之前没有 Level2 数据目录，无法计算演化树跨日跃迁特征"
        ))
    })?;
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, wl_hash) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 当日匹配的股票代码数为 0"
        )));
    }
    let n_stocks = codes.len();

    // 读取申万一级行业（<= date）与昨日流通市值（<= prev_date，零未来信息）
    let ind_raw = read_h5_row_aligned("SzBa", "industry", date, &codes)?;
    let mv_prev_raw = read_h5_row_aligned("DailyDerived", "S_DQ_MV", prev_date, &codes)?;

    let industries: Vec<i32> = ind_raw
        .iter()
        .map(|&v| {
            if v.is_finite() && (1.0..=31.0).contains(&v) {
                v.round() as i32
            } else {
                0
            }
        })
        .collect();
    let log_caps: Vec<f64> = mv_prev_raw
        .iter()
        .map(|&v| {
            if v.is_finite() && v > 0.0 {
                v.ln()
            } else {
                f64::NAN
            }
        })
        .collect();

    // 昨日流通市值十档分组（1..=10），用于 Part 4B 组内相对超额
    let mut cap_decile = vec![0i32; n_stocks];
    {
        let mut valid_c: Vec<(f64, usize)> = (0..n_stocks)
            .filter_map(|i| {
                if log_caps[i].is_finite() {
                    Some((log_caps[i], i))
                } else {
                    None
                }
            })
            .collect();
        valid_c.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let nc = valid_c.len();
        for (rk, &(_, idx)) in valid_c.iter().enumerate() {
            cap_decile[idx] = ((rk * 10 / nc.max(1)).min(9) + 1) as i32;
        }
    }

    // Step 1: 读取并编码今日与昨日全市场 Level2。
    // 若进程内 1 日滚动缓存命中 prev_date，则昨日已编码股票零读盘、零重算、零拷贝直接借用，
    // 仅对当日全部股票及昨日缓存未覆盖的极少数新股/复牌股合并并行读取。
    let prev_specs = &TODAY_SLICES[0..N_PREV_SLICES];
    let cached_prev = get_cached_day_packs(&(root.clone(), wl_hash, prev_date));

    let (today_packs, prev_owned, miss_owned, miss_slot_of): (
        Vec<StockDayPack>,
        Vec<StockDayPack>,
        Vec<StockDayPack>,
        Vec<usize>,
    ) = if let Some(ref prev_map) = cached_prev {
        let mut missing_indices: Vec<usize> = Vec::new();
        let mut miss_slot_of = vec![usize::MAX; n_stocks];
        for (idx, code) in codes.iter().enumerate() {
            if !prev_map.contains_key(code.as_str()) {
                miss_slot_of[idx] = missing_indices.len();
                missing_indices.push(idx);
            }
        }
        let n_miss = missing_indices.len();
        let mut combined: Vec<StockDayPack> = (0..(n_stocks + n_miss))
            .into_par_iter()
            .map(|task_id| {
                if task_id < n_stocks {
                    load_and_encode_stock(&codes[task_id], date, &TODAY_SLICES)
                } else {
                    let idx = missing_indices[task_id - n_stocks];
                    load_and_encode_stock(&codes[idx], prev_date, prev_specs)
                }
            })
            .collect();
        let miss_owned = combined.split_off(n_stocks);
        (combined, Vec::new(), miss_owned, miss_slot_of)
    } else {
        let mut combined: Vec<StockDayPack> = (0..(2 * n_stocks))
            .into_par_iter()
            .map(|task_id| {
                if task_id < n_stocks {
                    load_and_encode_stock(&codes[task_id], date, &TODAY_SLICES)
                } else {
                    load_and_encode_stock(&codes[task_id - n_stocks], prev_date, prev_specs)
                }
            })
            .collect();
        let prev_owned = combined.split_off(n_stocks);
        (combined, prev_owned, Vec::new(), Vec::new())
    };

    let today_pack_refs: Vec<&StockDayPack> = today_packs.iter().collect();
    let prev_pack_refs: Vec<&StockDayPack> = if let Some(ref prev_map) = cached_prev {
        (0..n_stocks)
            .map(|idx| {
                if let Some(p) = prev_map.get(codes[idx].as_str()) {
                    p
                } else {
                    &miss_owned[miss_slot_of[idx]]
                }
            })
            .collect()
    } else {
        prev_owned.iter().collect()
    };

    // Step 2: 构建全部 63 个 (切片, 字母表) 的全市场树与行业精确树
    // 任务列表：(is_today, slice_idx, alpha_idx, need_ug, need_corr_tight)
    let mut specs_jobs: Vec<(bool, usize, usize, bool, bool)> = Vec::with_capacity(63);
    // 今日基础 3 时段 (0=all, 1=pm, 2=tail) x 8 字母表：全量 4 距离
    for si in 0..3usize {
        for ai_idx in 0..N_ALPHAS {
            specs_jobs.push((true, si, ai_idx, true, true));
        }
    }
    // 今日上午 am (si=3) x 8 字母表：需 dpL, dpT, corr (need_ug=false)
    for ai_idx in 0..N_ALPHAS {
        specs_jobs.push((true, SLICE_AM, ai_idx, false, true));
    }
    // 今日 all60 (si=4) x 前 7 字母表：仅需 dpL
    for ai_idx in 0..7usize {
        specs_jobs.push((true, SLICE_ALL60, ai_idx, false, false));
    }
    // 昨日 3 时段 (0..3) x 8 字母表：需 dpL, dpT, corr
    for si in 0..3usize {
        for ai_idx in 0..N_ALPHAS {
            specs_jobs.push((false, si, ai_idx, false, true));
        }
    }

    // 按预估计算重量降序排布任务：最重的 all/prev_all 最先执行，轻量 tail/all60 最后填缝，消除木桶长尾
    let job_weight = |&(is_today, si, ai_idx, need_ug, need_ct): &(bool, usize, usize, bool, bool)| -> usize {
        let len_w = match si {
            SLICE_ALL => 474,
            SLICE_PM | SLICE_AM => 240,
            SLICE_ALL60 => 237,
            _ => 180,
        };
        let dist_w = 1 + if need_ct { 2 } else { 0 } + if need_ug { 1 } else { 0 };
        let vc_penalty = if ai_idx == ALPHA_VC_VOLSIG { 70 } else { 100 };
        let day_tie = if is_today { 1 } else { 0 };
        len_w * dist_w * vc_penalty + day_tie
    };
    specs_jobs.sort_by(|a, b| job_weight(b).cmp(&job_weight(a)));

    let job_results: Vec<((bool, usize, usize), SliceAlphaTrees)> = specs_jobs
        .into_par_iter()
        .map(|(is_today, si, ai_idx, need_ug, need_ct)| {
            let b = if is_today {
                let tag = TODAY_SLICES[si].tag;
                build_slice_alpha_bundle(
                    tag,
                    ai_idx,
                    &today_pack_refs,
                    si,
                    &industries,
                    &log_caps,
                    need_ug,
                    need_ct,
                )
            } else {
                let tag = match si {
                    0 => "prev_all",
                    1 => "prev_pm",
                    _ => "prev_tail",
                };
                build_slice_alpha_bundle(
                    tag,
                    ai_idx,
                    &prev_pack_refs,
                    si,
                    &industries,
                    &log_caps,
                    need_ug,
                    need_ct,
                )
            };
            ((is_today, si, ai_idx), b)
        })
        .collect();
    drop(prev_pack_refs);
    drop(today_pack_refs);
    drop(prev_owned);
    drop(miss_owned);
    drop(cached_prev);

    let mut today_bundles: Vec<Vec<Option<SliceAlphaTrees>>> = (0..N_TODAY_SLICES)
        .map(|_| (0..N_ALPHAS).map(|_| None).collect())
        .collect();
    let mut prev_bundles: Vec<Vec<Option<SliceAlphaTrees>>> = (0..N_PREV_SLICES)
        .map(|_| (0..N_ALPHAS).map(|_| None).collect())
        .collect();

    for ((is_today, si, ai_idx), b) in job_results {
        if is_today {
            today_bundles[si][ai_idx] = Some(b);
        } else {
            prev_bundles[si][ai_idx] = Some(b);
        }
    }

    // Step 3: 严格按四层架构组装全部 27,884 个因子（零拷贝列索引，与 genedp_d08_phylo_tree_names 顺序 100% 同步）
    let mut cols: Vec<Vec<f32>> = Vec::with_capacity(N_FACTORS);

    let map_mkt_tree_to_global =
        |metas: &[LeafMeta], local_vals: &[[f32; N_TREE_FEATS]], feat_k: usize| -> Vec<f32> {
            let mut v = vec![f32::NAN; n_stocks];
            for (li, m_item) in metas.iter().enumerate() {
                v[m_item.global_idx] = local_vals[li][feat_k];
            }
            v
        };
    let map_mkt_mst_to_global =
        |metas: &[LeafMeta], local_vals: &[[f32; N_MST_FEATS]], feat_k: usize| -> Vec<f32> {
            let mut v = vec![f32::NAN; n_stocks];
            for (li, m_item) in metas.iter().enumerate() {
                v[m_item.global_idx] = local_vals[li][feat_k];
            }
            v
        };
    let diff_vecs = |a: &[f32], b: &[f32]| -> Vec<f32> {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                if x.is_finite() && y.is_finite() {
                    x - y
                } else {
                    f32::NAN
                }
            })
            .collect()
    };

    let mut base_win_col_indices: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut m_upgma_dpl_col_start = [[0usize; N_ALPHAS]; 3];
    let mut ind_upgma_dpl_col_start = [[0usize; N_ALPHAS]; 3];
    let mut ind_nj_dpl_col_start = [[0usize; N_ALPHAS]; 3];

    // ==================== Part 1: 单时段静态演化树因子 (13,296 列) ====================
    for wi in 0..3usize {
        for ai_idx in 0..N_ALPHAS {
            let b = today_bundles[wi][ai_idx].as_ref().unwrap();

            // 1A. 全市场树：4 距离 × 54 = 216
            let mut m_up_starts = [0usize; 4];
            let mut m_hp_starts = [0usize; 4];
            for di in 0..4usize {
                let in_diff_set = di != 2;
                m_up_starts[di] = cols.len();
                if di == 0 {
                    m_upgma_dpl_col_start[wi][ai_idx] = cols.len();
                }
                for fk in 0..N_TREE_FEATS {
                    let c = if let Some((_, ref lv)) = b.mkt_upgma[di] {
                        map_mkt_tree_to_global(&b.mkt_metas, lv, fk)
                    } else {
                        vec![f32::NAN; n_stocks]
                    };
                    if in_diff_set {
                        base_win_col_indices[wi].push(cols.len());
                    }
                    cols.push(c);
                }
                m_hp_starts[di] = cols.len();
                for fk in 0..N_TREE_FEATS {
                    let c = if let Some((_, ref lv)) = b.mkt_hphylo[di] {
                        map_mkt_tree_to_global(&b.mkt_metas, lv, fk)
                    } else {
                        vec![f32::NAN; n_stocks]
                    };
                    if in_diff_set {
                        base_win_col_indices[wi].push(cols.len());
                    }
                    cols.push(c);
                }
                for fk in 0..N_MST_FEATS {
                    let c = if let Some(ref lv) = b.mkt_mst[di] {
                        map_mkt_mst_to_global(&b.mkt_metas, lv, fk)
                    } else {
                        vec![f32::NAN; n_stocks]
                    };
                    if in_diff_set {
                        base_win_col_indices[wi].push(cols.len());
                    }
                    cols.push(c);
                }
            }

            // 1B. 行业内精确树：3 距离 × 54 = 162
            let mut i_up_starts = [0usize; 3];
            let mut i_nj_starts = [0usize; 3];
            for di in 0..3usize {
                i_up_starts[di] = cols.len();
                if di == 0 {
                    ind_upgma_dpl_col_start[wi][ai_idx] = cols.len();
                }
                for fk in 0..N_TREE_FEATS {
                    let c: Vec<f32> = (0..n_stocks)
                        .map(|g| b.ind_upgma_vals[di][g][fk])
                        .collect();
                    base_win_col_indices[wi].push(cols.len());
                    cols.push(c);
                }
                i_nj_starts[di] = cols.len();
                if di == 0 {
                    ind_nj_dpl_col_start[wi][ai_idx] = cols.len();
                }
                for fk in 0..N_TREE_FEATS {
                    let c: Vec<f32> = (0..n_stocks).map(|g| b.ind_nj_vals[di][g][fk]).collect();
                    base_win_col_indices[wi].push(cols.len());
                    cols.push(c);
                }
                for fk in 0..N_MST_FEATS {
                    let c: Vec<f32> = (0..n_stocks).map(|g| b.ind_mst_vals[di][g][fk]).collect();
                    base_win_col_indices[wi].push(cols.len());
                    cols.push(c);
                }
            }

            // 1C. DP 结构增益差 (176 列)
            for ref_di in [2usize, 3usize] {
                for fk in 0..N_TREE_FEATS {
                    let c = diff_vecs(&cols[m_up_starts[0] + fk], &cols[m_up_starts[ref_di] + fk]);
                    cols.push(c);
                }
                for fk in 0..N_TREE_FEATS {
                    let c = diff_vecs(&cols[m_hp_starts[0] + fk], &cols[m_hp_starts[ref_di] + fk]);
                    cols.push(c);
                }
            }
            for ref_di in [1usize, 2usize] {
                for fk in 0..N_TREE_FEATS {
                    let c = diff_vecs(&cols[i_up_starts[0] + fk], &cols[i_up_starts[ref_di] + fk]);
                    cols.push(c);
                }
                for fk in 0..N_TREE_FEATS {
                    let c = diff_vecs(&cols[i_nj_starts[0] + fk], &cols[i_nj_starts[ref_di] + fk]);
                    cols.push(c);
                }
            }
        }
    }
    debug_assert_eq!(cols.len(), 13_296);
    debug_assert_eq!(base_win_col_indices[0].len(), 2_592);

    // ==================== Part 2: 3 种跨时段差 (7,776 列，并行加速) ====================
    let p2_built: Vec<Vec<f32>> = (0..(3 * 2_592usize))
        .into_par_iter()
        .map(|k| {
            let (w_hi, w_lo, _) = P2_SPECS[k / 2_592];
            let pos = k % 2_592;
            let idx_hi = base_win_col_indices[w_hi][pos];
            let idx_lo = base_win_col_indices[w_lo][pos];
            diff_vecs(&cols[idx_hi], &cols[idx_lo])
        })
        .collect();
    cols.extend(p2_built);
    debug_assert_eq!(cols.len(), 13_296 + 7_776);

    // ==================== Part 3: 跨时段与跨日树枝跃迁 (5,376 列) ====================
    let mut ov_dpl_m_upgma_col_start = [[0usize; N_ALPHAS]; 3];

    let state_vecs =
        |packs_ref: &[StockDayPack], si: usize, check_prev_cxl: bool, ai_idx: usize| {
            let mut r = vec![0.0f64; n_stocks];
            let mut fl = vec![0.0f64; n_stocks];
            let mut am = vec![0.0f64; n_stocks];
            let mut val = vec![false; n_stocks];
            for g in 0..n_stocks {
                let st = &packs_ref[g].states[si];
                let mut ok = st.valid_trade && packs_ref[g].alphas[si][ai_idx].valid;
                if check_prev_cxl && ai_idx == ALPHA_CXL {
                    ok = ok
                        && cxl_available_single(&codes[g], date)
                        && cxl_available_single(&codes[g], prev_date);
                }
                val[g] = ok;
                r[g] = st.ret;
                fl[g] = st.flow;
                am[g] = st.log_amt;
            }
            (r, fl, am, val)
        };

    // 3A + 3B 共 32 组并行计算全部 384 组树枝跃迁，再按固定顺序拼入 cols
    let mut jump_tasks: Vec<(bool, usize, usize)> = Vec::with_capacity(32);
    for ai_idx in 0..N_ALPHAS {
        jump_tasks.push((true, SLICE_PM, ai_idx)); // true = am->pm
    }
    for wi in 0..3usize {
        for ai_idx in 0..N_ALPHAS {
            jump_tasks.push((false, wi, ai_idx)); // false = ov (prev->today)
        }
    }

    let jump_results: Vec<((bool, usize, usize), Vec<Vec<f32>>)> = jump_tasks
        .par_iter()
        .map(|&(is_ampm, wi, ai_idx)| {
            let (b1, b2) = if is_ampm {
                (
                    today_bundles[SLICE_AM][ai_idx].as_ref().unwrap(),
                    today_bundles[SLICE_PM][ai_idx].as_ref().unwrap(),
                )
            } else {
                (
                    prev_bundles[wi][ai_idx].as_ref().unwrap(),
                    today_bundles[wi][ai_idx].as_ref().unwrap(),
                )
            };
            let (cr, cf, ca, cval) = state_vecs(&today_packs, wi, !is_ampm, ai_idx);
            let mut sub_cols = Vec::with_capacity(3 * 4 * N_JUMP_FEATS);

            for di3 in 0..3usize {
                let dm4 = DIST_MAP_4_FROM_3[di3];

                let j_m_up = if let (Some((t1, f1)), Some((t2, f2))) =
                    (&b1.mkt_upgma[dm4], &b2.mkt_upgma[dm4])
                {
                    extract_clade_jump_features(
                        n_stocks,
                        t1,
                        &b1.mkt_metas,
                        f1,
                        t2,
                        &b2.mkt_metas,
                        f2,
                        &cr,
                        &cf,
                        &ca,
                        &log_caps,
                        &cval,
                    )
                } else {
                    vec![[f32::NAN; N_JUMP_FEATS]; n_stocks]
                };
                for jk in 0..N_JUMP_FEATS {
                    sub_cols.push((0..n_stocks).map(|g| j_m_up[g][jk]).collect::<Vec<f32>>());
                }

                let j_m_hp = if let (Some((t1, f1)), Some((t2, f2))) =
                    (&b1.mkt_hphylo[dm4], &b2.mkt_hphylo[dm4])
                {
                    extract_clade_jump_features(
                        n_stocks,
                        t1,
                        &b1.mkt_metas,
                        f1,
                        t2,
                        &b2.mkt_metas,
                        f2,
                        &cr,
                        &cf,
                        &ca,
                        &log_caps,
                        &cval,
                    )
                } else {
                    vec![[f32::NAN; N_JUMP_FEATS]; n_stocks]
                };
                for jk in 0..N_JUMP_FEATS {
                    sub_cols.push((0..n_stocks).map(|g| j_m_hp[g][jk]).collect::<Vec<f32>>());
                }

                let j_i_up = compute_industry_jump_global(
                    n_stocks,
                    &b1.ind_upgma_trees[di3],
                    &b2.ind_upgma_trees[di3],
                    &cr,
                    &cf,
                    &ca,
                    &log_caps,
                    &cval,
                );
                for jk in 0..N_JUMP_FEATS {
                    sub_cols.push((0..n_stocks).map(|g| j_i_up[g][jk]).collect::<Vec<f32>>());
                }

                let j_i_nj = compute_industry_jump_global(
                    n_stocks,
                    &b1.ind_nj_trees[di3],
                    &b2.ind_nj_trees[di3],
                    &cr,
                    &cf,
                    &ca,
                    &log_caps,
                    &cval,
                );
                for jk in 0..N_JUMP_FEATS {
                    sub_cols.push((0..n_stocks).map(|g| j_i_nj[g][jk]).collect::<Vec<f32>>());
                }
            }
            ((is_ampm, wi, ai_idx), sub_cols)
        })
        .collect();

    for ((is_ampm, wi, ai_idx), sub_cols) in jump_results {
        if !is_ampm {
            ov_dpl_m_upgma_col_start[wi][ai_idx] = cols.len();
        }
        cols.extend(sub_cols);
    }
    debug_assert_eq!(cols.len(), 13_296 + 7_776 + 5_376);
    drop(prev_bundles);
    // 将今日编码产物原地裁剪为前 3 个时段 (all/pm/tail) 并零拷贝存入进程内 1 日滚动缓存，供下一连续交易日复用
    if !crate::genedp_common::day_cache_disabled() {
        let mut day_map: DayPackMap = HashMap::with_capacity(n_stocks);
        for (code, mut pack) in codes.iter().zip(today_packs.into_iter()) {
            pack.states.truncate(N_PREV_SLICES);
            pack.states.shrink_to_fit();
            pack.alphas.truncate(N_PREV_SLICES);
            pack.alphas.shrink_to_fit();
            day_map.insert(code.clone(), pack);
        }
        put_cached_day_packs((root, wl_hash, date), Arc::new(day_map));
    } else {
        drop(today_packs);
    }

    // ==================== Part 4: 粗粒度稳健性与行业/市值组内相对超额 (1,436 列) ====================
    // 4A. 全天 60s 粗粒度树及 (all60 - all30) 粒度差：7 时间钟字母表 × 3 树 × 22 × 2 = 924 列
    for ai_idx in 0..7usize {
        let b60 = today_bundles[SLICE_ALL60][ai_idx].as_ref().unwrap();

        let base_m = m_upgma_dpl_col_start[SLICE_ALL][ai_idx];
        for fk in 0..N_TREE_FEATS {
            let c60 = if let Some((_, ref lv)) = b60.mkt_upgma[0] {
                map_mkt_tree_to_global(&b60.mkt_metas, lv, fk)
            } else {
                vec![f32::NAN; n_stocks]
            };
            let d60 = diff_vecs(&c60, &cols[base_m + fk]);
            cols.push(c60);
            cols.push(d60);
        }

        let base_iu = ind_upgma_dpl_col_start[SLICE_ALL][ai_idx];
        for fk in 0..N_TREE_FEATS {
            let c60: Vec<f32> = (0..n_stocks)
                .map(|g| b60.ind_upgma_vals[0][g][fk])
                .collect();
            let d60 = diff_vecs(&c60, &cols[base_iu + fk]);
            cols.push(c60);
            cols.push(d60);
        }

        let base_inj = ind_nj_dpl_col_start[SLICE_ALL][ai_idx];
        for fk in 0..N_TREE_FEATS {
            let c60: Vec<f32> = (0..n_stocks).map(|g| b60.ind_nj_vals[0][g][fk]).collect();
            let d60 = diff_vecs(&c60, &cols[base_inj + fk]);
            cols.push(c60);
            cols.push(d60);
        }
    }
    drop(today_bundles);

    // 4B. 行业组内超额 (indx) 与昨日市值十档超额 (capx)：2 时段(all, pm) × 8 字母表 × 16 指标 × 2 = 512 列
    for &wi in &[SLICE_ALL, SLICE_PM] {
        for ai_idx in 0..N_ALPHAS {
            let st_m = m_upgma_dpl_col_start[wi][ai_idx];
            for &fk in &KEY_TREE_8 {
                let c_ind = group_demean_col(&cols[st_m + fk], &industries, 31);
                let c_cap = group_demean_col(&cols[st_m + fk], &cap_decile, 10);
                cols.push(c_ind);
                cols.push(c_cap);
            }
            let st_j = ov_dpl_m_upgma_col_start[wi][ai_idx];
            for &jk in &KEY_JUMP_8 {
                let c_ind = group_demean_col(&cols[st_j + jk], &industries, 31);
                let c_cap = group_demean_col(&cols[st_j + jk], &cap_decile, 10);
                cols.push(c_ind);
                cols.push(c_cap);
            }
        }
    }

    assert_eq!(cols.len(), N_FACTORS);

    // 转置为行主序 `[n_stocks x N_FACTORS]` 连续块（64 行分块缓存友好并行转置）
    let n_fac = cols.len();
    let mut row_major = vec![f32::NAN; n_stocks * n_fac];
    const ROW_TILE: usize = 64;
    row_major
        .par_chunks_mut(ROW_TILE * n_fac)
        .enumerate()
        .for_each(|(ti, tile)| {
            let r0 = ti * ROW_TILE;
            let n_rows = tile.len() / n_fac;
            for c in 0..n_fac {
                let col = &cols[c];
                for dr in 0..n_rows {
                    tile[dr * n_fac + c] = col[r0 + dr];
                }
            }
        });

    debug_assert_eq!(row_major.len(), n_stocks * N_FACTORS);
    Ok((codes, row_major))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` (27,884) 列。
#[pyfunction]
pub fn py_genedp_d08_phylo_tree(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d08_phylo_tree_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d08_phylo_tree_names() -> Vec<String> {
    genedp_d08_phylo_tree_names()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn factor_names_invariants() {
        let names = genedp_d08_phylo_tree_names();
        assert_eq!(names.len(), N_FACTORS);
        let unique: HashSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), N_FACTORS, "因子名存在重复");
        let mut cxl_cnt = 0usize;
        for nm in &names {
            let has_cxl_tag = nm.contains("_cxl_");
            let any_cxl_sub = nm.contains("cxl");
            assert_eq!(has_cxl_tag, any_cxl_sub, "撤单命名规范冲突: {nm}");
            if has_cxl_tag {
                cxl_cnt += 1;
            }
        }
        assert_eq!(cxl_cnt, 3_502);
    }
}
