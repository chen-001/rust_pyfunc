//! 基因动态规划 · 方向 10「单量指纹」：跨股票单量序列动态规划比对与机构篮子交易识别。
//! 由沙箱 `sandbox_genedp_d10_vol_print` 极限压速版无损迁入（全市场每股 19,368 个独立因子，与沙箱逐位等价）。
//!
//! 架构与口径：
//! - 第 1 层（`alphabets`）：20 条单量/方向/母单/撤单/时间窗形态序列 × 3 时段（full / pm / tail30），单股平坦 4-Vec 布局 + 线程局部 `PREP_SCRATCH` 复用；
//! - 第 2A/2B 层（`align_dp`）：BLAST 4096 桶 CSR 倒排种子召回 + 16 路 AVX2 批并行三档带状 Smith-Waterman 动态规划，Layer A 与 Layer B 共享一次 `SubMat` + `SliceSeeds`；
//! - 第 3 层（`mod`）：Block A 全市场层（12,960 列）+ Block B 同伴池层（5,184 列）+ Block C 跨字母表对比层（1,224 列）= 19,368 列；
//! - 撤单可用性红线：仅 `cxl_vol12` / `cxl_mix_dir12` 两条撤单流衍生出的 1,944 列含 `cxl`，沪市 20211105 / 深市 20160104 之前严格写 `NaN`；
//! - 统一 Level2 读取经 `reader.rs` 收口至 `crate::fast_csv_reader`，白名单与日频变量经 `crate::data_paths` / `crate::genedp_common` 解析，零硬编码路径、零落盘中间文件。

pub mod align_dp;
pub mod alphabets;
pub mod reader;

use align_dp::{
    compute_slice_market, compute_slice_pool, CrossMeta, SliceSeeds, FEAT_NAMES, N_FEATS,
    N_POOL_FEATS, POOL_FEAT_NAMES,
};
use alphabets::{
    cxl_available, prepare_stock, verify_spec_invariants, StockPrepared, WinStat,
    CORE_POOL_STREAMS, N_STREAMS, N_WIN, SPECS, WINDOWS,
};
use hdf5_metno as hdf5;
use pyo3::prelude::*;
use rayon::prelude::*;
use reader::read_trade_fast_inner;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::io::{Error, ErrorKind};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const N_FACTORS: usize = 19_368;

const POOL_TAGS: [&str; 3] = ["pind", "pidx", "pcap"];
const WIN_DIFFS: [(&str, usize, usize); 3] = [
    ("pm_minus_full", 1, 0),
    ("tail_minus_full", 2, 0),
    ("tail_minus_pm", 2, 1),
];
const AMT_LOT_PAIRS: [(&str, usize, usize); 4] = [
    ("amt_vs_lot_raw", 4, 0),
    ("amt_vs_lot_agg", 5, 1),
    ("amtfine_vs_lotspec", 6, 3),
    ("amtround_vs_lotodd", 7, 2),
];
const AGG_PAIRS: [(&str, usize, usize); 3] = [
    ("agg_vs_raw_amt", 5, 4),
    ("parent_vs_agg_amt", 14, 5),
    ("agg_vs_raw_lot", 1, 0),
];

fn whitelisted_codes_for_date(root: &str, date: i64) -> std::io::Result<Vec<String>> {
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单交集为空"
        )));
    }
    Ok(codes)
}

/// 读取日频 H5 单行（严格截断 <= target_date，防止未来行泄露；HashMap 仅用于 O(1) 查找不遍历）
fn read_h5_row_aligned(
    subdir: &str,
    field: &str,
    target_date: i64,
    exact: bool,
    codes: &[String],
) -> std::io::Result<Vec<f32>> {
    let cal_path = crate::genedp_common::vars_file(&format!("{subdir}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{subdir}/symbol_map.csv"));
    let h5_path = crate::genedp_common::vars_file(&format!("{subdir}/{field}.h5"));
    let cal_str = std::fs::read_to_string(&cal_path).map_err(|e| {
        crate::genedp_common::invalid(format!("calendar_map 读取失败 {cal_path}: {e}"))
    })?;
    let sym_str = std::fs::read_to_string(&sym_path).map_err(|e| {
        crate::genedp_common::invalid(format!("symbol_map 读取失败 {sym_path}: {e}"))
    })?;
    let cal: Vec<i64> = cal_str
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse().ok())
        .collect();
    let sym: Vec<String> = sym_str
        .lines()
        .skip(1)
        .map(|l| format!("{:0>6}", l.split(',').next().unwrap_or("").trim()))
        .collect();
    let r = cal.partition_point(|&d| d <= target_date);
    if r == 0 || (exact && cal[r - 1] != target_date) {
        return Ok(vec![f32::NAN; codes.len()]);
    }
    let f = hdf5::File::open(&h5_path)
        .map_err(|e| Error::new(ErrorKind::Other, format!("H5 打开失败 {subdir}/{field}: {e}")))?;
    let ds = f
        .dataset("data")
        .map_err(|e| Error::new(ErrorKind::Other, format!("H5 dataset 失败: {e}")))?;
    let ncol = ds.shape()[1];
    let read_cols = sym.len().min(ncol);
    let row: ndarray::Array2<f64> = ds
        .read_slice_2d(ndarray::s![r - 1..r, ..read_cols])
        .map_err(|e| Error::new(ErrorKind::Other, format!("H5 slice 失败: {e}")))?;
    let pos: HashMap<&str, usize> = sym
        .iter()
        .take(read_cols)
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    Ok(codes
        .iter()
        .map(|c| pos.get(c.as_str()).map_or(f32::NAN, |&p| row[[0, p]] as f32))
        .collect())
}

fn build_cross_meta(
    date: i64,
    prev_opt: Option<i64>,
    codes: &[String],
) -> std::io::Result<(CrossMeta, Vec<f32>)> {
    let m = codes.len();
    // 市值与宽基成分严格取 prev_date（t-1），彻底杜绝当日收盘市值/未来权重泄露
    let ref_d = prev_opt.unwrap_or(date);
    let exact_prev = prev_opt.is_some();

    let mv = read_h5_row_aligned("DailyDerived", "S_DQ_MV", ref_d, exact_prev, codes)?;
    let lcap: Vec<f32> = mv.iter().map(|&v| if v > 0.0 { v.ln() } else { f32::NAN }).collect();
    let ind_f = read_h5_row_aligned("SzBa", "industry", date, false, codes)?;

    let c300 = read_h5_row_aligned("Base", "300S_comp", ref_d, false, codes)?;
    let c500 = read_h5_row_aligned("Base", "905S_comp", ref_d, false, codes)?;
    let c1000 = read_h5_row_aligned("Base", "852S_comp", ref_d, false, codes)?;
    let c2000 = read_h5_row_aligned("Base", "932S_comp", ref_d, false, codes)?;
    let ca500 = read_h5_row_aligned("Base", "A500S_comp", ref_d, false, codes)?;

    let mut ind = vec![-1i16; m];
    let mut ind_cnt = [0u32; 32];
    let mut ind_tot = 0u32;
    for i in 0..m {
        if ind_f[i].is_finite() {
            let k = ind_f[i].round() as i16;
            if (1..=31).contains(&k) {
                ind[i] = k;
                ind_cnt[k as usize] += 1;
                ind_tot += 1;
            }
        }
    }
    let mut ind_share = [0.0f32; 32];
    if ind_tot > 0 {
        for k in 1..32 {
            ind_share[k] = (ind_cnt[k] as f32) / (ind_tot as f32);
        }
    }

    let mut idx_mask = vec![0u8; m];
    let mut idx_tier = vec![4i16; m];
    let mut idx_cnt = [0u32; 5];
    for i in 0..m {
        let mut mk = 0u8;
        if c300[i].is_finite() && c300[i] > 0.0 { mk |= 1; }
        if c500[i].is_finite() && c500[i] > 0.0 { mk |= 2; }
        if c1000[i].is_finite() && c1000[i] > 0.0 { mk |= 4; }
        if c2000[i].is_finite() && c2000[i] > 0.0 { mk |= 8; }
        if ca500[i].is_finite() && ca500[i] > 0.0 { mk |= 16; }
        idx_mask[i] = mk;
        let tier = if (mk & 1) != 0 {
            0
        } else if (mk & 2) != 0 || (mk & 16) != 0 {
            1
        } else if (mk & 4) != 0 {
            2
        } else if (mk & 8) != 0 {
            3
        } else {
            4
        };
        idx_tier[i] = tier;
        idx_cnt[tier as usize] += 1;
    }
    let mut idx_share = [0.0f32; 5];
    for t in 0..5 {
        idx_share[t] = (idx_cnt[t] as f32) / (m.max(1) as f32);
    }

    let mut cap_valid: Vec<usize> = (0..m).filter(|&i| lcap[i].is_finite()).collect();
    cap_valid.sort_unstable_by(|&a, &b| lcap[a].total_cmp(&lcap[b]).then_with(|| a.cmp(&b)));
    let mut cap_decile = vec![-1i16; m];
    let mut cap_bin20 = vec![-1i16; m];
    let nv = cap_valid.len();
    for (pos, &i) in cap_valid.iter().enumerate() {
        cap_decile[i] = ((pos * 10) / nv.max(1)).min(9) as i16;
        cap_bin20[i] = ((pos * 20) / nv.max(1)).min(19) as i16;
    }

    Ok((
        CrossMeta { ind, idx_tier, idx_mask, cap_decile, cap_bin20, ind_share, idx_share },
        lcap,
    ))
}

/// 截面同值平均名次映射至 [0, 1]（不使用闭区间 ..= 以利向量化）
fn rank01_into(y: &[f32], chunk: &[usize], out: &mut [f32], idx_buf: &mut Vec<usize>) {
    idx_buf.clear();
    for &k in chunk {
        if y[k].is_finite() {
            idx_buf.push(k);
        }
    }
    let m = idx_buf.len();
    if m < 2 {
        return;
    }
    idx_buf.sort_unstable_by(|&a, &b| y[a].total_cmp(&y[b]));
    let mut i = 0;
    while i < m {
        let yi = y[idx_buf[i]];
        let mut j = i;
        while j + 1 < m && y[idx_buf[j + 1]] == yi {
            j += 1;
        }
        let r = (i + j) as f32 * 0.5 / ((m - 1) as f32);
        for k in i..(j + 1) {
            out[idx_buf[k]] = r;
        }
        i = j + 1;
    }
}

fn rank01(y: &[f32]) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..y.len()).filter(|&i| y[i].is_finite()).collect();
    let mut out = vec![f32::NAN; y.len()];
    if idx.len() < 2 {
        return out;
    }
    idx.sort_unstable_by(|&a, &b| y[a].total_cmp(&y[b]));
    let m = idx.len();
    let mut i = 0;
    while i < m {
        let mut j = i;
        while j + 1 < m && y[idx[j + 1]] == y[idx[i]] {
            j += 1;
        }
        let r = (i + j) as f32 * 0.5 / ((m - 1) as f32);
        for k in i..(j + 1) {
            out[idx[k]] = r;
        }
        i = j + 1;
    }
    out
}

fn build_bin_chunks(x: &[f32], bins: usize) -> Option<Vec<Vec<usize>>> {
    let mut idx: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite()).collect();
    if idx.len() < bins {
        return None;
    }
    idx.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]).then_with(|| a.cmp(&b)));
    let m = idx.len();
    let mut chunks = Vec::with_capacity(bins);
    for b in 0..bins {
        chunks.push(idx[(b * m) / bins..((b + 1) * m) / bins].to_vec());
    }
    Some(chunks)
}

fn build_group_chunks(g: &[i16], min_grp: i16, max_grp: i16) -> Vec<Vec<usize>> {
    let n_grp = (max_grp - min_grp + 1).max(0) as usize;
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_grp];
    for (i, &gv) in g.iter().enumerate() {
        if gv >= min_grp && gv <= max_grp {
            buckets[(gv - min_grp) as usize].push(i);
        }
    }
    buckets.into_iter().filter(|b| !b.is_empty()).collect()
}

fn rank_with_chunks(y: &[f32], chunks: Option<&[Vec<usize>]>, idx_buf: &mut Vec<usize>) -> Vec<f32> {
    let Some(chs) = chunks else {
        return rank01(y);
    };
    let mut out = vec![f32::NAN; y.len()];
    for ch in chs {
        rank01_into(y, ch, &mut out, idx_buf);
    }
    out
}

fn zscore_col(v: &[f32]) -> Vec<f32> {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &x in v {
        if x.is_finite() {
            sum += x as f64;
            cnt += 1;
        }
    }
    if cnt < 3 {
        return vec![f32::NAN; v.len()];
    }
    let mean = sum / (cnt as f64);
    let mut s2 = 0.0f64;
    for &x in v {
        if x.is_finite() {
            let d = (x as f64) - mean;
            s2 += d * d;
        }
    }
    let std = (s2 / ((cnt - 1) as f64)).sqrt();
    if std < 1e-12 {
        return vec![0.0f32; v.len()];
    }
    v.iter()
        .map(|&x| if x.is_finite() { (((x as f64) - mean) / std) as f32 } else { f32::NAN })
        .collect()
}

/// 返回全部 19,368 个因子名（长度恒等于 `N_FACTORS`，顺序与沙箱 100% 一致）。
pub fn genedp_d10_vol_print_names() -> Vec<String> {
    verify_spec_invariants();
    let n_raw_a = N_STREAMS * N_WIN * N_FEATS; // 1,440
    let n_raw_b = POOL_TAGS.len() * CORE_POOL_STREAMS.len() * N_WIN * N_POOL_FEATS; // 864
    let mut names = Vec::with_capacity(N_FACTORS);

    let idx_a = |j: usize| -> (usize, usize, usize) {
        (j / (N_WIN * N_FEATS), (j / N_FEATS) % N_WIN, j % N_FEATS)
    };
    let name_a = |s: usize, w_str: &str, f: usize| -> String {
        format!("{}__{}__{}", SPECS[s].name, w_str, FEAT_NAMES[f])
    };

    // Block A1: 原始值 (1,440)
    for j in 0..n_raw_a {
        let (s, w, f) = idx_a(j);
        names.push(name_a(s, WINDOWS[w].0, f));
    }
    // Block A2: 4 类组内排名 (5,760)
    for rk in ["nrank_act", "nrank_cap", "rank_ind", "rank_idx"] {
        for j in 0..n_raw_a {
            let (s, w, f) = idx_a(j);
            names.push(format!("{}__{rk}", name_a(s, WINDOWS[w].0, f)));
        }
    }
    // Block A3: 3 个时段差 × (raw, nrank_act) (2,880)
    for &(wd_name, _, _) in &WIN_DIFFS {
        for mode in ["raw", "nrank_act"] {
            for s in 0..N_STREAMS {
                for f in 0..N_FEATS {
                    names.push(format!("{}__{mode}", name_a(s, wd_name, f)));
                }
            }
        }
    }
    // Block A4: 跨日差 d1 × (raw, nrank_act) (2,880)
    for mode in ["d1_raw", "d1_nrank_act"] {
        for j in 0..n_raw_a {
            let (s, w, f) = idx_a(j);
            names.push(format!("{}__{mode}", name_a(s, WINDOWS[w].0, f)));
        }
    }

    // Block B: 同伴池密集动态规划层 (5,184)
    let idx_b = |j: usize| -> (usize, usize, usize, usize) {
        let f = j % N_POOL_FEATS;
        let rem1 = j / N_POOL_FEATS;
        let w = rem1 % N_WIN;
        let rem2 = rem1 / N_WIN;
        let cs = rem2 % CORE_POOL_STREAMS.len();
        let p = rem2 / CORE_POOL_STREAMS.len();
        (p, cs, w, f)
    };
    let name_b = |p: usize, cs: usize, w_str: &str, f: usize| -> String {
        let s = CORE_POOL_STREAMS[cs];
        format!("{}_{}__{}__{}", POOL_TAGS[p], SPECS[s].name, w_str, POOL_FEAT_NAMES[f])
    };
    for j in 0..n_raw_b {
        let (p, cs, w, f) = idx_b(j);
        names.push(name_b(p, cs, WINDOWS[w].0, f));
    }
    for rk in ["nrank_act", "rank_ind"] {
        for j in 0..n_raw_b {
            let (p, cs, w, f) = idx_b(j);
            names.push(format!("{}__{rk}", name_b(p, cs, WINDOWS[w].0, f)));
        }
    }
    for &(wd_name, _, _) in &WIN_DIFFS {
        for p in 0..POOL_TAGS.len() {
            for cs in 0..CORE_POOL_STREAMS.len() {
                for f in 0..N_POOL_FEATS {
                    names.push(format!("{}__nrank_act", name_b(p, cs, wd_name, f)));
                }
            }
        }
    }
    for mode in ["d1_raw", "d1_nrank_act"] {
        for j in 0..n_raw_b {
            let (p, cs, w, f) = idx_b(j);
            names.push(format!("{}__{mode}", name_b(p, cs, WINDOWS[w].0, f)));
        }
    }

    // Block C: 跨字母表对比层 (1,224)
    // C1: 固定金额拆单 vs 固定手数拆单 (576)
    for &(tag, _, _) in &AMT_LOT_PAIRS {
        for w in 0..N_WIN {
            for f in 0..N_FEATS {
                names.push(format!("xalpha_{tag}__{}__{}__zdiff", WINDOWS[w].0, FEAT_NAMES[f]));
                names.push(format!("xalpha_{tag}__{}__{}__rankdiff", WINDOWS[w].0, FEAT_NAMES[f]));
            }
        }
    }
    // C2: 买入篮子流 vs 卖出篮子流 (216)
    for w in 0..N_WIN {
        for f in 0..N_FEATS {
            names.push(format!("xalpha_buy_vs_sell_amt__{}__{}__rawdiff", WINDOWS[w].0, FEAT_NAMES[f]));
            names.push(format!("xalpha_buy_vs_sell_amt__{}__{}__rankdiff", WINDOWS[w].0, FEAT_NAMES[f]));
            names.push(format!("xalpha_buy_vs_sell_amt__{}__{}__d1_rankdiff", WINDOWS[w].0, FEAT_NAMES[f]));
        }
    }
    // C3: 吃单合并/母单聚合 vs 原始碎单 (432)
    for &(tag, _, _) in &AGG_PAIRS {
        for w in 0..N_WIN {
            for f in 0..N_FEATS {
                names.push(format!("xalpha_{tag}__{}__{}__zdiff", WINDOWS[w].0, FEAT_NAMES[f]));
                names.push(format!("xalpha_{tag}__{}__{}__rankdiff", WINDOWS[w].0, FEAT_NAMES[f]));
            }
        }
    }

    assert_eq!(names.len(), N_FACTORS, "总因子数算式核对失败");
    let uniq: BTreeSet<&str> = names.iter().map(|s| s.as_str()).collect();
    assert_eq!(uniq.len(), N_FACTORS, "存在重名因子列");
    names
}

fn cxl_col_flags() -> &'static [bool] {
    static FLAGS: OnceLock<Vec<bool>> = OnceLock::new();
    FLAGS.get_or_init(|| {
        genedp_d10_vol_print_names()
            .iter()
            .map(|n| n.contains("cxl"))
            .collect()
    })
}

struct SingleDayBase {
    codes: Vec<String>,
    cxl_ok: Vec<bool>,
    meta: CrossMeta,
    lcap: Vec<f32>,
    raw_a: Vec<Vec<f32>>,      // 1,440 列，每列长度 m
    act_rank_a: Vec<Vec<f32>>, // 1,440 列，每列长度 m
    raw_b: Vec<Vec<f32>>,      // 864 列，每列长度 m
    act_rank_b: Vec<Vec<f32>>, // 864 列，每列长度 m
}

#[derive(Clone, PartialEq, Eq)]
struct DayCacheKey {
    root: String,
    vars_dir: String,
    wl_hash: u64,
    date: i64,
}

/// 进程内有界 1 日滚动缓存：连续交易日计算时使 `prev_date` 零读盘、零重算直接命中上一轮 `today`。
/// 严格受 `crate::genedp_common::day_cache_disabled()` 门控（禁用时既不读也不写）。
fn day_base_cache() -> &'static Mutex<Option<(DayCacheKey, Arc<SingleDayBase>)>> {
    static CACHE: OnceLock<Mutex<Option<(DayCacheKey, Arc<SingleDayBase>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn get_cached_day_base(key: &DayCacheKey) -> Option<Arc<SingleDayBase>> {
    if crate::genedp_common::day_cache_disabled() {
        return None;
    }
    let guard = day_base_cache().lock().ok()?;
    match guard.as_ref() {
        Some((k, v)) if k == key => Some(Arc::clone(v)),
        _ => None,
    }
}

fn put_cached_day_base(key: DayCacheKey, base: Arc<SingleDayBase>) {
    if crate::genedp_common::day_cache_disabled() {
        return;
    }
    if let Ok(mut guard) = day_base_cache().lock() {
        *guard = Some((key, base));
    }
}

fn compute_single_day_base(
    date: i64,
    prev_for_meta: Option<i64>,
    root: &str,
    reuse_pool: &mut Vec<StockPrepared>,
    recycle_for_next: bool,
) -> std::io::Result<SingleDayBase> {
    let codes = whitelisted_codes_for_date(root, date)?;
    let m = codes.len();
    let (meta, lcap) = build_cross_meta(date, prev_for_meta, &codes)?;
    let cxl_ok: Vec<bool> = codes.iter().map(|c| cxl_available(c, date)).collect();

    // 按文件大小从大到小调度，确保大股票分散在不同线程不拖尾，并按容量降序配对前日复用缓冲
    let tx_dir = Path::new(root).join(date.to_string()).join("transaction");
    let mut order: Vec<(u64, usize)> = (0..m)
        .map(|i| {
            let p = tx_dir.join(format!("{}_{date}_transaction.csv", codes[i]));
            let sz = std::fs::metadata(p).map_or(0, |md| md.len());
            (sz, i)
        })
        .collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if !reuse_pool.is_empty() {
        reuse_pool.sort_unstable_by(|a, b| b.letters.capacity().cmp(&a.letters.capacity()));
    }
    let mut reuse_iter = reuse_pool.drain(..);
    let tasks: Vec<(usize, Option<StockPrepared>)> = order
        .iter()
        .map(|&(_, i)| (i, reuse_iter.next()))
        .collect();
    drop(reuse_iter);

    let prepared_unord: Vec<(usize, Option<StockPrepared>)> = tasks
        .into_par_iter()
        .with_max_len(1)
        .map(|(i, reuse)| {
            let code = &codes[i];
            let p = read_trade_fast_inner(code, date, cxl_ok[i], true)
                .ok()
                .and_then(|rows| prepare_stock(code, date, rows, reuse));
            (i, p)
        })
        .collect();

    let mut prepared: Vec<Option<StockPrepared>> = (0..m).map(|_| None).collect();
    for (i, p) in prepared_unord {
        prepared[i] = p;
    }

    let wstats_by_win: [Vec<WinStat>; N_WIN] = std::array::from_fn(|w| {
        (0..m)
            .map(|i| prepared[i].as_ref().map_or(WinStat::default(), |sp| sp.win_stat[w]))
            .collect()
    });
    let act_log: [Vec<f32>; N_WIN] = std::array::from_fn(|w| {
        wstats_by_win[w]
            .iter()
            .map(|ws| if ws.n_trade > 0.0 { (1.0 + ws.n_trade).ln() } else { f32::NAN })
            .collect()
    });
    let act_chunks: [Option<Vec<Vec<usize>>>; N_WIN] =
        std::array::from_fn(|w| build_bin_chunks(&act_log[w], 20));

    // Layer A: 优先启动重负载 full(w=0) 切片，避免尾延迟；同时为核心同伴池序列保留共享 SliceSeeds
    let n_slices_a = N_STREAMS * N_WIN;
    let sw_order_a: Vec<usize> = (0..N_WIN)
        .flat_map(|w| (0..N_STREAMS).map(move |s| s * N_WIN + w))
        .collect();
    let slice_results_a_ord: Vec<(usize, Vec<f32>, Option<SliceSeeds>)> = sw_order_a
        .into_par_iter()
        .with_max_len(1)
        .map(|sw| {
            let s = sw / N_WIN;
            let w = sw % N_WIN;
            let seq_refs: Vec<Option<alphabets::Seq10<'_>>> = (0..m)
                .map(|i| prepared[i].as_ref().and_then(|sp| sp.seq(s, w)))
                .collect();
            let win_len = (WINDOWS[w].2 - WINDOWS[w].1) as f32;
            let keep_seeds = CORE_POOL_STREAMS.contains(&s);
            let (flat, seeds) = compute_slice_market(
                &seq_refs,
                &wstats_by_win[w],
                &meta,
                &SPECS[s],
                win_len,
                keep_seeds,
            );
            (sw, flat, seeds)
        })
        .collect();
    let mut slice_results_a: Vec<Option<(Vec<f32>, Option<SliceSeeds>)>> =
        (0..n_slices_a).map(|_| None).collect();
    for (sw, flat, seeds) in slice_results_a_ord {
        slice_results_a[sw] = Some((flat, seeds));
    }

    let n_raw_a = N_STREAMS * N_WIN * N_FEATS;
    let mut raw_a: Vec<Vec<f32>> = vec![vec![f32::NAN; m]; n_raw_a];
    for sw in 0..n_slices_a {
        let s = sw / N_WIN;
        let w = sw % N_WIN;
        let (ref flat, _) = slice_results_a[sw].as_ref().unwrap();
        for f in 0..N_FEATS {
            let col_idx = (s * N_WIN + w) * N_FEATS + f;
            let col = &mut raw_a[col_idx];
            for i in 0..m {
                if SPECS[s].cxl && !cxl_ok[i] {
                    col[i] = f32::NAN;
                } else {
                    col[i] = flat[i * N_FEATS + f];
                }
            }
        }
    }

    // Layer B: 3 同伴池 × 8 核心序列 × 3 时段 = 72 个密集池内切片（优先启动 w=0，零重复建表与提种子）
    let mut ind_groups: Vec<Vec<usize>> = vec![Vec::new(); 31];
    let mut ind_pid = vec![-1i16; m];
    for i in 0..m {
        if (1..=31).contains(&meta.ind[i]) {
            let pid = (meta.ind[i] - 1) as usize;
            ind_groups[pid].push(i);
            ind_pid[i] = pid as i16;
        }
    }
    let mut idx_groups: Vec<Vec<usize>> = vec![Vec::new(); 5];
    for i in 0..m {
        if (0..5).contains(&meta.idx_tier[i]) {
            idx_groups[meta.idx_tier[i] as usize].push(i);
        }
    }
    let mut cap_groups: Vec<Vec<usize>> = vec![Vec::new(); 20];
    for i in 0..m {
        if (0..20).contains(&meta.cap_bin20[i]) {
            cap_groups[meta.cap_bin20[i] as usize].push(i);
        }
    }

    let n_slices_b = POOL_TAGS.len() * CORE_POOL_STREAMS.len() * N_WIN;
    let idx_order_b: Vec<usize> = (0..N_WIN)
        .flat_map(|w| {
            (0..POOL_TAGS.len()).flat_map(move |p| {
                (0..CORE_POOL_STREAMS.len())
                    .map(move |cs| (p * CORE_POOL_STREAMS.len() + cs) * N_WIN + w)
            })
        })
        .collect();
    let slice_results_b_ord: Vec<(usize, Vec<f32>)> = idx_order_b
        .into_par_iter()
        .with_max_len(1)
        .map(|idx| {
            let w = idx % N_WIN;
            let rem = idx / N_WIN;
            let cs = rem % CORE_POOL_STREAMS.len();
            let p = rem / CORE_POOL_STREAMS.len();
            let s = CORE_POOL_STREAMS[cs];
            let seq_refs: Vec<Option<alphabets::Seq10<'_>>> = (0..m)
                .map(|i| prepared[i].as_ref().and_then(|sp| sp.seq(s, w)))
                .collect();
            let win_len = (WINDOWS[w].2 - WINDOWS[w].1) as f32;
            let (grps, pids): (&[Vec<usize>], &[i16]) = match p {
                0 => (&ind_groups, &ind_pid),
                1 => (&idx_groups, &meta.idx_tier),
                _ => (&cap_groups, &meta.cap_bin20),
            };
            let shared_seeds = slice_results_a[s * N_WIN + w]
                .as_ref()
                .unwrap()
                .1
                .as_ref()
                .expect("核心序列 SliceSeeds 缺失");
            let flat = compute_slice_pool(
                &seq_refs,
                &wstats_by_win[w],
                grps,
                pids,
                &SPECS[s],
                win_len,
                shared_seeds,
            );
            (idx, flat)
        })
        .collect();
    let mut slice_results_b: Vec<Vec<f32>> = vec![Vec::new(); n_slices_b];
    for (idx, flat) in slice_results_b_ord {
        slice_results_b[idx] = flat;
    }

    let n_raw_b = n_slices_b * N_POOL_FEATS;
    let mut raw_b: Vec<Vec<f32>> = vec![vec![f32::NAN; m]; n_raw_b];
    for idx in 0..n_slices_b {
        let w = idx % N_WIN;
        let rem = idx / N_WIN;
        let cs = rem % CORE_POOL_STREAMS.len();
        let p = rem / CORE_POOL_STREAMS.len();
        let s = CORE_POOL_STREAMS[cs];
        let flat = &slice_results_b[idx];
        for f in 0..N_POOL_FEATS {
            let col_idx = ((p * CORE_POOL_STREAMS.len() + cs) * N_WIN + w) * N_POOL_FEATS + f;
            let col = &mut raw_b[col_idx];
            for i in 0..m {
                if SPECS[s].cxl && !cxl_ok[i] {
                    col[i] = f32::NAN;
                } else {
                    col[i] = flat[i * N_POOL_FEATS + f];
                }
            }
        }
    }

    let act_rank_a: Vec<Vec<f32>> = (0..n_raw_a)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(512),
            |buf, j| {
                let w = (j / N_FEATS) % N_WIN;
                rank_with_chunks(&raw_a[j], act_chunks[w].as_deref(), buf)
            },
        )
        .collect();

    let act_rank_b: Vec<Vec<f32>> = (0..n_raw_b)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(512),
            |buf, j| {
                let w = (j / N_POOL_FEATS) % N_WIN;
                rank_with_chunks(&raw_b[j], act_chunks[w].as_deref(), buf)
            },
        )
        .collect();

    // 回收 StockPrepared 平坦缓冲留给前一日零分配复用；无需复用时直接并行释放
    if recycle_for_next {
        reuse_pool.clear();
        reuse_pool.reserve(m);
        for sp_opt in prepared {
            if let Some(sp) = sp_opt {
                reuse_pool.push(sp);
            }
        }
    } else {
        prepared.into_par_iter().for_each(drop);
    }

    Ok(SingleDayBase {
        codes,
        cxl_ok,
        meta,
        lcap,
        raw_a,
        act_rank_a,
        raw_b,
        act_rank_b,
    })
}

fn assemble_full_columns<'a>(
    today: &'a SingleDayBase,
    prev: Option<&SingleDayBase>,
) -> Vec<Cow<'a, [f32]>> {
    let m = today.codes.len();
    let n_raw_a = today.raw_a.len();
    let n_raw_b = today.raw_b.len();

    let cap_chunks = build_bin_chunks(&today.lcap, 20);
    let ind_chunks = build_group_chunks(&today.meta.ind, 1, 31);
    let idx_chunks = build_group_chunks(&today.meta.idx_tier, 0, 4);

    let cap_rank_a: Vec<Vec<f32>> = (0..n_raw_a)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(512),
            |b, j| rank_with_chunks(&today.raw_a[j], cap_chunks.as_deref(), b),
        )
        .collect();
    let ind_rank_a: Vec<Vec<f32>> = (0..n_raw_a)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(512),
            |b, j| rank_with_chunks(&today.raw_a[j], Some(&ind_chunks), b),
        )
        .collect();
    let idx_rank_a: Vec<Vec<f32>> = (0..n_raw_a)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(2048),
            |b, j| rank_with_chunks(&today.raw_a[j], Some(&idx_chunks), b),
        )
        .collect();
    let ind_rank_b: Vec<Vec<f32>> = (0..n_raw_b)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(512),
            |b, j| rank_with_chunks(&today.raw_b[j], Some(&ind_chunks), b),
        )
        .collect();

    let prev_map: Vec<Option<usize>> = match prev {
        Some(p) => today.codes.iter().map(|c| p.codes.binary_search(c).ok()).collect(),
        None => vec![None; m],
    };

    // 并行构造派生列块（A3, A4, B3, B4, C1, C2, C3）
    let a3_cols: Vec<Vec<f32>> = (0..(WIN_DIFFS.len() * 2 * N_STREAMS * N_FEATS))
        .into_par_iter()
        .map(|k| {
            let f = k % N_FEATS;
            let r1 = k / N_FEATS;
            let s = r1 % N_STREAMS;
            let r2 = r1 / N_STREAMS;
            let mode = r2 % 2;
            let wd = r2 / 2;
            let (_, wa, wb) = WIN_DIFFS[wd];
            let src = if mode == 0 { &today.raw_a } else { &today.act_rank_a };
            let ca = &src[(s * N_WIN + wa) * N_FEATS + f];
            let cb = &src[(s * N_WIN + wb) * N_FEATS + f];
            (0..m).map(|i| ca[i] - cb[i]).collect()
        })
        .collect();

    let a4_cols: Vec<Vec<f32>> = (0..(2 * n_raw_a))
        .into_par_iter()
        .map(|k| {
            let mode = k / n_raw_a;
            let j = k % n_raw_a;
            let s = j / (N_WIN * N_FEATS);
            let cur = if mode == 0 { &today.raw_a[j] } else { &today.act_rank_a[j] };
            match prev {
                Some(p) => {
                    let prv = if mode == 0 { &p.raw_a[j] } else { &p.act_rank_a[j] };
                    (0..m)
                        .map(|i| match prev_map[i] {
                            Some(pi) if !SPECS[s].cxl || (today.cxl_ok[i] && p.cxl_ok[pi]) => {
                                cur[i] - prv[pi]
                            }
                            _ => f32::NAN,
                        })
                        .collect()
                }
                None => vec![f32::NAN; m],
            }
        })
        .collect();

    let n_cs = CORE_POOL_STREAMS.len();
    let b3_cols: Vec<Vec<f32>> = (0..(WIN_DIFFS.len() * POOL_TAGS.len() * n_cs * N_POOL_FEATS))
        .into_par_iter()
        .map(|k| {
            let f = k % N_POOL_FEATS;
            let r1 = k / N_POOL_FEATS;
            let cs = r1 % n_cs;
            let r2 = r1 / n_cs;
            let p = r2 % POOL_TAGS.len();
            let wd = r2 / POOL_TAGS.len();
            let (_, wa, wb) = WIN_DIFFS[wd];
            let ca = &today.act_rank_b[((p * n_cs + cs) * N_WIN + wa) * N_POOL_FEATS + f];
            let cb = &today.act_rank_b[((p * n_cs + cs) * N_WIN + wb) * N_POOL_FEATS + f];
            (0..m).map(|i| ca[i] - cb[i]).collect()
        })
        .collect();

    let b4_cols: Vec<Vec<f32>> = (0..(2 * n_raw_b))
        .into_par_iter()
        .map(|k| {
            let mode = k / n_raw_b;
            let j = k % n_raw_b;
            let cs = (j / (N_WIN * N_POOL_FEATS)) % n_cs;
            let s = CORE_POOL_STREAMS[cs];
            let cur = if mode == 0 { &today.raw_b[j] } else { &today.act_rank_b[j] };
            match prev {
                Some(p) => {
                    let prv = if mode == 0 { &p.raw_b[j] } else { &p.act_rank_b[j] };
                    (0..m)
                        .map(|i| match prev_map[i] {
                            Some(pi) if !SPECS[s].cxl || (today.cxl_ok[i] && p.cxl_ok[pi]) => {
                                cur[i] - prv[pi]
                            }
                            _ => f32::NAN,
                        })
                        .collect()
                }
                None => vec![f32::NAN; m],
            }
        })
        .collect();

    // 预计算 C1 + C3 涉及的 9 条流 zscore（消除 0/1/4/5 号流重复标准化）
    let mut need_z = [false; N_STREAMS];
    for &(_, sa, sb) in AMT_LOT_PAIRS.iter().chain(AGG_PAIRS.iter()) {
        need_z[sa] = true;
        need_z[sb] = true;
    }
    let z_cache: Vec<Option<Vec<f32>>> = (0..n_raw_a)
        .into_par_iter()
        .map(|j| {
            let s = j / (N_WIN * N_FEATS);
            if need_z[s] { Some(zscore_col(&today.raw_a[j])) } else { None }
        })
        .collect();

    let c1_cols: Vec<[Vec<f32>; 2]> = (0..(AMT_LOT_PAIRS.len() * N_WIN * N_FEATS))
        .into_par_iter()
        .map(|k| {
            let f = k % N_FEATS;
            let r1 = k / N_FEATS;
            let w = r1 % N_WIN;
            let pi = r1 / N_WIN;
            let (_, sa, sb) = AMT_LOT_PAIRS[pi];
            let ia = (sa * N_WIN + w) * N_FEATS + f;
            let ib = (sb * N_WIN + w) * N_FEATS + f;
            let za = z_cache[ia].as_ref().unwrap();
            let zb = z_cache[ib].as_ref().unwrap();
            let ra = &today.act_rank_a[ia];
            let rb = &today.act_rank_a[ib];
            [
                (0..m).map(|i| za[i] - zb[i]).collect(),
                (0..m).map(|i| ra[i] - rb[i]).collect(),
            ]
        })
        .collect();

    let c2_cols: Vec<[Vec<f32>; 3]> = (0..(N_WIN * N_FEATS))
        .into_par_iter()
        .map(|k| {
            let f = k % N_FEATS;
            let w = k / N_FEATS;
            let ia = (11 * N_WIN + w) * N_FEATS + f;
            let ib = (12 * N_WIN + w) * N_FEATS + f;
            let raw_d: Vec<f32> = (0..m).map(|i| today.raw_a[ia][i] - today.raw_a[ib][i]).collect();
            let rnk_d: Vec<f32> =
                (0..m).map(|i| today.act_rank_a[ia][i] - today.act_rank_a[ib][i]).collect();
            let d1_rnk_d: Vec<f32> = match prev {
                Some(p) => (0..m)
                    .map(|i| match prev_map[i] {
                        Some(pi) => rnk_d[i] - (p.act_rank_a[ia][pi] - p.act_rank_a[ib][pi]),
                        None => f32::NAN,
                    })
                    .collect(),
                None => vec![f32::NAN; m],
            };
            [raw_d, rnk_d, d1_rnk_d]
        })
        .collect();

    let c3_cols: Vec<[Vec<f32>; 2]> = (0..(AGG_PAIRS.len() * N_WIN * N_FEATS))
        .into_par_iter()
        .map(|k| {
            let f = k % N_FEATS;
            let r1 = k / N_FEATS;
            let w = r1 % N_WIN;
            let pi = r1 / N_WIN;
            let (_, sa, sb) = AGG_PAIRS[pi];
            let ia = (sa * N_WIN + w) * N_FEATS + f;
            let ib = (sb * N_WIN + w) * N_FEATS + f;
            let za = z_cache[ia].as_ref().unwrap();
            let zb = z_cache[ib].as_ref().unwrap();
            let ra = &today.act_rank_a[ia];
            let rb = &today.act_rank_a[ib];
            [
                (0..m).map(|i| za[i] - zb[i]).collect(),
                (0..m).map(|i| ra[i] - rb[i]).collect(),
            ]
        })
        .collect();

    let mut cols: Vec<Cow<'a, [f32]>> = Vec::with_capacity(N_FACTORS);
    cols.extend(today.raw_a.iter().map(|v| Cow::Borrowed(v.as_slice())));
    cols.extend(today.act_rank_a.iter().map(|v| Cow::Borrowed(v.as_slice())));
    cols.extend(cap_rank_a.into_iter().map(Cow::Owned));
    cols.extend(ind_rank_a.into_iter().map(Cow::Owned));
    cols.extend(idx_rank_a.into_iter().map(Cow::Owned));
    cols.extend(a3_cols.into_iter().map(Cow::Owned));
    cols.extend(a4_cols.into_iter().map(Cow::Owned));
    cols.extend(today.raw_b.iter().map(|v| Cow::Borrowed(v.as_slice())));
    cols.extend(today.act_rank_b.iter().map(|v| Cow::Borrowed(v.as_slice())));
    cols.extend(ind_rank_b.into_iter().map(Cow::Owned));
    cols.extend(b3_cols.into_iter().map(Cow::Owned));
    cols.extend(b4_cols.into_iter().map(Cow::Owned));
    for [a, b] in c1_cols {
        cols.push(Cow::Owned(a));
        cols.push(Cow::Owned(b));
    }
    for [a, b, c] in c2_cols {
        cols.push(Cow::Owned(a));
        cols.push(Cow::Owned(b));
        cols.push(Cow::Owned(c));
    }
    for [a, b] in c3_cols {
        cols.push(Cow::Owned(a));
        cols.push(Cow::Owned(b));
    }

    assert_eq!(cols.len(), N_FACTORS);
    // 终检撤单可用性红线：任何含 cxl 的列，在 !cxl_ok 的股票上必须全为 NaN
    let cxl_flags = cxl_col_flags();
    for (c_idx, &is_cxl) in cxl_flags.iter().enumerate() {
        if is_cxl {
            let col: &[f32] = &cols[c_idx];
            for i in 0..m {
                if !today.cxl_ok[i] {
                    assert!(
                        col[i].is_nan(),
                        "撤单不可用股票 {} 在撤单列 #{c_idx} 出现了非空值!",
                        today.codes[i]
                    );
                }
            }
        }
    }
    cols
}

fn transpose_cols_to_flat(cols: &[Cow<'_, [f32]>], m: usize) -> Vec<f32> {
    let ncol = cols.len();
    let mut flat = vec![f32::NAN; m * ncol];
    const ROW_TILE: usize = 64;
    flat.par_chunks_mut(ROW_TILE * ncol)
        .enumerate()
        .for_each(|(ti, tile)| {
            let r0 = ti * ROW_TILE;
            let n_rows = tile.len() / ncol;
            for c in 0..ncol {
                let col: &[f32] = &cols[c];
                for dr in 0..n_rows {
                    let v = col[r0 + dr];
                    tile[dr * ncol + c] = if v.is_finite() { v } else { f32::NAN };
                }
            }
        });
    flat
}

/// 核心唯一真相源：读当日及前一日全市场 Level2 逐笔/撤单与前日市值/行业/宽基成分，
/// 计算全部 19,368 个单量指纹因子并返回按代码升序、行优先展平 `(codes, vals)`。
/// 使用当前 rayon 线程池并行（不在内部自建线程池）；默认启用进程内有界 1 日滚动缓存复用前日底座。
pub fn compute_genedp_d10_vol_print_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let root = crate::genedp_common::level2_root_string();
    let vars_dir = crate::data_paths::vars_root().to_string_lossy().into_owned();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (_, wl_hash) = crate::genedp_common::load_symbol_whitelist(&sym_map)
        .map_err(crate::genedp_common::invalid)?;
    let pdate = crate::genedp_common::prev_level2_date(date);

    let prev_cached = pdate.and_then(|pd| {
        get_cached_day_base(&DayCacheKey {
            root: root.clone(),
            vars_dir: vars_dir.clone(),
            wl_hash,
            date: pd,
        })
    });
    let need_prev_compute = pdate.is_some() && prev_cached.is_none();

    let mut reuse_pool: Vec<StockPrepared> = Vec::new();
    let today = Arc::new(compute_single_day_base(
        date,
        pdate,
        &root,
        &mut reuse_pool,
        need_prev_compute,
    )?);

    let prev_base: Option<Arc<SingleDayBase>> = match (pdate, prev_cached) {
        (_, Some(cached)) => Some(cached),
        (Some(pd), None) => {
            let pp = crate::genedp_common::prev_level2_date(pd);
            Some(Arc::new(compute_single_day_base(
                pd,
                pp,
                &root,
                &mut reuse_pool,
                false,
            )?))
        }
        (None, None) => None,
    };
    if !reuse_pool.is_empty() {
        reuse_pool.into_par_iter().for_each(drop);
    }

    put_cached_day_base(
        DayCacheKey {
            root,
            vars_dir,
            wl_hash,
            date,
        },
        Arc::clone(&today),
    );

    let cols = assemble_full_columns(&today, prev_base.as_deref());
    drop(prev_base);
    let codes = today.codes.clone();
    let m = codes.len();
    let flat = transpose_cols_to_flat(&cols, m);
    debug_assert_eq!(flat.len(), m * N_FACTORS);
    Ok((codes, flat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` (19,368) 列。
#[pyfunction]
pub fn py_genedp_d10_vol_print(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d10_vol_print_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d10_vol_print_names() -> Vec<String> {
    genedp_d10_vol_print_names()
}
