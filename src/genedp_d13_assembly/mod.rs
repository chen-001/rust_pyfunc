//! 基因动态规划 · 方向 13「基因组组装」：Read → Contig → Scaffold 动态规划最优链式组装与 Nx/Lx/auN 谱系。
//! 由沙箱 `sandbox_genedp_d13_assembly` 极限压速版无损迁入（全市场每股 32,712 个独立因子，与沙箱逐位等价）。
//!
//! 架构与口径：
//! - 依赖当日（t）与前一日（t-1）全市场 Level2 逐笔成交/撤单及申万一级行业（`SzBa/industry.h5`，`<= t`）与流通市值（`DailyDerived/S_DQ_MV.h5`，`<= t`），不落盘任何中间结果；
//! - Stage 0（`prep_day_reads`）：按微秒时间与委托序号确定性排序，为撤单记录对齐当时成交参考价；
//! - Stage 1（`build_side_raw_contigs`）：按物理委托编号 2~3 趟基数排序线性扫描精确聚合，整手 `ln` LUT 零超越函数开销；
//! - Stage 2（`forward_stage2_all4_fused` + `extract_and_eval_fused_mode`）：全量 SoA + AVX-512 16/8 路单趟四模式融合 DAG DP（含非 AVX-512 标量安全回退）+ 叶节点定理 3 趟基数排序 + 64B 对齐 `ExtNode` + 2 节点快路径 + 计数直方图 & 11-bit MSB 桶化精确谱系；
//! - 全市场调度与横截面合成（`mod`）：内置进程内有界 1 日滚动内存缓存（键 `(root, wl_hash, date)`，值 `Arc<(codes, raw_today_flat)>` ≈ 131 MB，受 `RUST_PYFUNC_DISABLE_GENEDP_CACHE` 控制），连续交易日零读盘、零重算复用前日原始层；未命中/当日任务按文件大小 LPT 降序派发并连续展平直写，并行合成三时段原始（6,420）+ 三时段差（6,420）+ 跨日差（6,420）+ 全天五维组相对（10,700）+ 下午尾盘双组超额（2,752）= 32,712 列；
//! - 撤单可用性红线：仅含 `cxl` 的 8,164 列（`buy_cxl`/`sell_cxl`/`cxl_bs`/`naive_cxl_*` 及其时段差、跨日差、组相对衍生）在沪市 20211105 / 深市 20160104 之前严格写 `NaN`；
//! - 统一 Level2 读取与文件大小查询经 `reader.rs` 收口至 `crate::fast_csv_reader`，白名单、前一日与日频变量经 `crate::data_paths` / `crate::genedp_common` 解析，零硬编码路径。

pub mod assembly;
pub mod reader;

use assembly::{
    compute_stock_raw, prep_day_reads, raw_window_names, PreppedRead, ThreadScratch, N_RAW,
    N_SUB_A, N_SUB_B, N_SUB_C, PER_WIN, WIN_NAMES,
};
use hdf5_metno as hdf5;
use pyo3::prelude::*;
use rayon::prelude::*;
use reader::{read_trade_fast_inner, transaction_csv_file_size};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type DayCacheKey = (String, u64, i64);
type CachedDayRaw = (Vec<String>, Vec<f32>);

/// 进程内有界 1 日滚动缓存：键为 `(root, wl_hash, date)`，值为 `Arc<(codes, raw_today_flat)>`（约 131 MB）。
/// 配合升序成块派发，连续交易日的 `prev` 零读盘、零重算直接命中上一轮 `today`。
fn day_raw_cache() -> &'static Mutex<Option<(DayCacheKey, Arc<CachedDayRaw>)>> {
    static CACHE: OnceLock<Mutex<Option<(DayCacheKey, Arc<CachedDayRaw>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn get_cached_day_raw(root: &str, wl_hash: u64, date: i64) -> Option<Arc<CachedDayRaw>> {
    let guard = day_raw_cache().lock().ok()?;
    if let Some(((ref r, h, d), ref entry)) = *guard {
        if h == wl_hash && d == date && r == root {
            return Some(Arc::clone(entry));
        }
    }
    None
}

fn put_cached_day_raw(key: DayCacheKey, entry: Arc<CachedDayRaw>) {
    if let Ok(mut guard) = day_raw_cache().lock() {
        *guard = Some((key, entry));
    }
}

/// 核心截面衍生集：下午与尾盘的子集 B (448) + 子集 C (240) = 688 列/时段 × 2 时段 = 1,376 列
const N_PM_TAIL_CORE: usize = 2 * (N_SUB_B + N_SUB_C); // 1,376

/// 全部独立因子总数 = 6,420 (三时段原始) + 6,420 (三时段差) + 6,420 (跨日差) + 10,700 (全天五维组相对) + 2,752 (下午尾盘双组超额) = 32,712
pub const N_FACTORS: usize = 32_712;

const _: () = assert!(
    N_FACTORS == N_RAW + 3 * PER_WIN + N_RAW + 5 * PER_WIN + 2 * N_PM_TAIL_CORE
);

/// 撤单数据可用性门禁：沪市 20211105 起，深市 20160104 起
#[inline]
fn cxl_available_single(code: &str, date: i64) -> bool {
    let start = match code.as_bytes().first().copied().unwrap_or(0) {
        b'6' => 20211105,
        b'0' | b'3' => 20160104,
        _ => i64::MAX,
    };
    date >= start
}

/// 严格按 `<= date` 的最近一行读取日频 HDF5（零未来数据泄露）
fn read_h5_row_aligned(
    subdir: &str,
    field: &str,
    date: i64,
    codes: &[String],
) -> std::io::Result<Vec<f64>> {
    let cal_path = crate::genedp_common::vars_file(&format!("{subdir}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{subdir}/symbol_map.csv"));
    let h5_path = crate::genedp_common::vars_file(&format!("{subdir}/{field}.h5"));

    let cal_txt = std::fs::read_to_string(&cal_path)
        .map_err(|e| crate::genedp_common::invalid(format!("读取 {cal_path} 失败: {e}")))?;
    let dates: Vec<i64> = cal_txt
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let r = dates.partition_point(|&d| d <= date);
    if r == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "{h5_path} 无 <= {date} 的日期行"
        )));
    }

    let sym_txt = std::fs::read_to_string(&sym_path)
        .map_err(|e| crate::genedp_common::invalid(format!("读取 {sym_path} 失败: {e}")))?;
    // HashMap 仅按代码做 O(1) 键查找，绝不依赖其遍历顺序
    let mut pos_map: HashMap<String, usize> = HashMap::with_capacity(6400);
    for line in sym_txt.lines().skip(1) {
        let mut it = line.split(',');
        let c = it.next().unwrap_or("").trim();
        let p = it.next().unwrap_or("").trim();
        if !c.is_empty() {
            if let Ok(idx) = p.parse::<usize>() {
                pos_map.insert(format!("{c:0>6}"), idx);
            }
        }
    }

    let file = hdf5::File::open(&h5_path)
        .map_err(|e| crate::genedp_common::invalid(format!("打开 {h5_path} 失败: {e}")))?;
    let ds = file
        .dataset("data")
        .map_err(|e| crate::genedp_common::invalid(format!("读取 {h5_path}/data 失败: {e}")))?;
    let shape = ds.shape();
    if shape.len() < 2 || r > shape[0] {
        return Err(crate::genedp_common::invalid(format!(
            "{h5_path}/data 维度异常: shape={shape:?}, row={}",
            r - 1
        )));
    }
    let ncol = shape[1];
    let row: ndarray::Array1<f64> = ds
        .read_slice_1d(ndarray::s![r - 1, ..])
        .map_err(|e| crate::genedp_common::invalid(format!("切片 {h5_path} 失败: {e}")))?;
    Ok(codes
        .iter()
        .map(|c| match pos_map.get(c) {
            Some(&p) if p < ncol => row[p],
            _ => f64::NAN,
        })
        .collect())
}

fn build_decile_groups(vals: &[f64]) -> Vec<i32> {
    let mut idx: Vec<usize> = (0..vals.len()).filter(|&i| vals[i].is_finite()).collect();
    idx.sort_unstable_by(|&a, &b| vals[a].total_cmp(&vals[b]).then_with(|| a.cmp(&b)));
    let mut g = vec![-1i32; vals.len()];
    let n = idx.len();
    if n == 0 {
        return g;
    }
    for (rk, &i) in idx.iter().enumerate() {
        g[i] = ((rk * 10) / n).min(9) as i32;
    }
    g
}

fn group_demean_col(col: &[f32], groups: &[i32], out: &mut [f32]) {
    let mut sums = [0.0f64; 64];
    let mut cnts = [0u32; 64];
    for i in 0..col.len() {
        let g = groups[i];
        let v = col[i];
        if g >= 0 && (g as usize) < 64 && v.is_finite() {
            sums[g as usize] += v as f64;
            cnts[g as usize] += 1;
        }
    }
    for i in 0..col.len() {
        let g = groups[i];
        let v = col[i];
        if g >= 0 && (g as usize) < 64 && v.is_finite() && cnts[g as usize] >= 5 {
            out[i] = (v as f64 - sums[g as usize] / cnts[g as usize] as f64) as f32;
        } else {
            out[i] = f32::NAN;
        }
    }
}

fn group_pct_rank_col_reused(
    col: &[f32],
    groups: &[i32],
    buckets: &mut [Vec<usize>; 64],
    out: &mut [f32],
) {
    out.fill(f32::NAN);
    for b in buckets.iter_mut() {
        b.clear();
    }
    for i in 0..col.len() {
        let g = groups[i];
        if g >= 0 && (g as usize) < 64 && col[i].is_finite() {
            buckets[g as usize].push(i);
        }
    }
    for b in buckets.iter_mut() {
        let n = b.len();
        if n < 5 {
            continue;
        }
        b.sort_unstable_by(|&x, &y| col[x].total_cmp(&col[y]).then_with(|| x.cmp(&y)));
        let denom = (n - 1) as f64;
        let mut s = 0usize;
        while s < n {
            let mut e = s + 1;
            while e < n && col[b[e]] == col[b[s]] {
                e += 1;
            }
            let avg_rk = 0.5 * ((s + e - 1) as f64) / denom;
            for k in s..e {
                out[b[k]] = avg_rk as f32;
            }
            s = e;
        }
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    unsafe fn add(self, n: usize) -> *mut T {
        self.0.add(n)
    }
}

fn compute_one_stock_single_day_into(
    code: &str,
    day: i64,
    out_raw: &mut [f32],
    tr_cnt_out: Option<&mut u32>,
    sc: &mut ThreadScratch,
) {
    let cxl_ok = cxl_available_single(code, day);
    if let Ok(recs) = read_trade_fast_inner(code, day, cxl_ok, true) {
        let mut reads: Vec<PreppedRead> = std::mem::take(&mut sc.reads);
        let n_tr = prep_day_reads(recs, &mut reads);
        if let Some(cnt_slot) = tr_cnt_out {
            *cnt_slot = n_tr;
        }
        if n_tr >= 20 {
            compute_stock_raw(&reads, cxl_ok, sc, out_raw);
        }
        sc.reads = reads;
    }
}

fn pm_tail_core_cols() -> Vec<usize> {
    let mut cols = Vec::with_capacity(N_PM_TAIL_CORE);
    for wi in 1..3 {
        let base = wi * PER_WIN + N_SUB_A;
        for k in 0..(N_SUB_B + N_SUB_C) {
            cols.push(base + k);
        }
    }
    assert_eq!(cols.len(), N_PM_TAIL_CORE);
    cols
}

/// 返回全部 32,712 个基因组组装因子的有序唯一列名（顺序与沙箱 100% 一致）。
pub fn genedp_d13_assembly_names() -> Vec<String> {
    let mut names = Vec::with_capacity(N_FACTORS);
    // 1. 三时段原始层 (6,420)
    for &w in &WIN_NAMES {
        names.extend(raw_window_names(w));
    }
    assert_eq!(names.len(), N_RAW);

    // 2. 三种日内时段差 (6,420)
    let base_suffixes: Vec<String> = (0..PER_WIN)
        .map(|c| names[c].splitn(2, '_').nth(1).unwrap().to_string())
        .collect();
    for tag in ["pm_minus_all", "tail_minus_all", "tail_minus_pm"] {
        for suf in &base_suffixes {
            names.push(format!("{tag}_{suf}"));
        }
    }

    // 3. 跨日跃迁差 d1_diff (6,420)
    for c in 0..N_RAW {
        names.push(format!("d1_diff_{}", names[c]));
    }

    // 4. 全天窗口五维横截面相对位置：indx, capx, liqx, indr, capr (5 × 2,140 = 10,700)
    for g_tag in ["indx", "capx", "liqx", "indr", "capr"] {
        for c in 0..PER_WIN {
            names.push(format!("{}_{g_tag}", names[c]));
        }
    }

    // 5. 下午与尾盘核心组装博弈集双组超额：indx, capx (2 × 1,376 = 2,752)
    let pt_cols = pm_tail_core_cols();
    for g_tag in ["indx", "capx"] {
        for &c in &pt_cols {
            names.push(format!("{}_{g_tag}", names[c]));
        }
    }

    assert_eq!(names.len(), N_FACTORS);
    names
}

/// 核心唯一真相源：读取当日与前一日全市场 Level2 逐笔/撤单与日频行业/流通市值，
/// 计算全部 32,712 个基因组组装因子，返回按代码升序、行优先展平 `(codes, vals)`。
/// 直接使用当前 rayon 线程池并行（不在内部自建线程池）。
pub fn compute_genedp_d13_assembly_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let prev = crate::genedp_common::prev_level2_date(date).ok_or_else(|| {
        crate::genedp_common::invalid(format!(
            "未找到早于 {date} 的前置 Level2 交易日，无法计算基因组组装跨日差"
        ))
    })?;
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, wl_hash) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单交集股票数为 0"
        )));
    }
    let nrow = codes.len();

    let ind_vals = read_h5_row_aligned("SzBa", "industry", date, &codes)?;
    let cap_vals = read_h5_row_aligned("DailyDerived", "S_DQ_MV", date, &codes)?;

    let cache_disabled = crate::genedp_common::day_cache_disabled();
    let cached_prev = if cache_disabled {
        None
    } else {
        get_cached_day_raw(&root, wl_hash, prev)
    };

    // 预分配展平输出矩阵与当日成交笔数数组（消除 10,000+ 次热路径 Vec<f32> 堆分配与 mmap_lock 争用）
    let mut raw_today_flat = vec![f32::NAN; nrow * N_RAW];
    let mut raw_prev_flat = vec![f32::NAN; nrow * N_RAW];
    let mut trade_counts = vec![0u32; nrow];

    // 命中前一日有界滚动缓存时直接按代码二分对齐拷贝 raw_prev_flat，仅对极少数前日未见代码回退原读盘路径
    let mut prev_hit = false;
    let mut prev_miss_indices: Vec<usize> = Vec::new();
    if let Some(prev_arc) = cached_prev {
        prev_hit = true;
        let (prev_codes, prev_raw) = prev_arc.as_ref();
        debug_assert_eq!(prev_raw.len(), prev_codes.len() * N_RAW);
        let prev_match: Vec<Option<usize>> = codes
            .iter()
            .map(|c| prev_codes.binary_search(c).ok())
            .collect();
        raw_prev_flat
            .par_chunks_mut(N_RAW)
            .enumerate()
            .for_each(|(idx, dst)| {
                if let Some(p_idx) = prev_match[idx] {
                    dst.copy_from_slice(&prev_raw[p_idx * N_RAW..(p_idx + 1) * N_RAW]);
                }
            });
        for (idx, m) in prev_match.iter().enumerate() {
            if m.is_none() {
                prev_miss_indices.push(idx);
            }
        }
        drop(prev_arc);
    }

    // 拆分为独立 (股, 日) 任务并按文件字节大小降序做动态 LPT 调度；命中前日缓存时省去约 50% 读盘与 50% DAG DP 计算
    let mut tasks: Vec<(usize, bool, u64)> = if prev_hit {
        let n_miss = prev_miss_indices.len();
        (0..(nrow + n_miss))
            .into_par_iter()
            .map(|t| {
                if t < nrow {
                    let sz = transaction_csv_file_size(&codes[t], date);
                    (t, true, sz)
                } else {
                    let idx = prev_miss_indices[t - nrow];
                    let sz = transaction_csv_file_size(&codes[idx], prev);
                    (idx, false, sz)
                }
            })
            .collect()
    } else {
        (0..(nrow * 2))
            .into_par_iter()
            .map(|t| {
                let idx = t >> 1;
                let is_today = (t & 1) == 0;
                let day = if is_today { date } else { prev };
                let sz = transaction_csv_file_size(&codes[idx], day);
                (idx, is_today, sz)
            })
            .collect()
    };
    tasks.sort_unstable_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| b.1.cmp(&a.1))
    });

    let today_ptr = SyncMutPtr(raw_today_flat.as_mut_ptr());
    let prev_ptr = SyncMutPtr(raw_prev_flat.as_mut_ptr());
    let tr_cnt_ptr = SyncMutPtr(trade_counts.as_mut_ptr());

    let next_task = AtomicUsize::new(0);
    // 使用 rayon::broadcast 复用外部/worker 当前线程池全部线程并发消费 LPT 队列，并在结束后立即释放每线程 ThreadScratch
    rayon::broadcast(|_| {
        let mut t_idx = next_task.fetch_add(1, Ordering::Relaxed);
        if t_idx >= tasks.len() {
            return;
        }
        let mut sc = ThreadScratch::with_initial_cap(131_072, 65_536);
        loop {
            let (idx, is_today, _) = tasks[t_idx];
            let day = if is_today { date } else { prev };
            // 每个 (idx, is_today) 在 tasks 中严格只出现一次，切片与 trade_counts 槽位完全互不相交
            let (out_raw, tr_cnt_opt) = unsafe {
                if is_today {
                    (
                        std::slice::from_raw_parts_mut(today_ptr.add(idx * N_RAW), N_RAW),
                        Some(&mut *tr_cnt_ptr.add(idx)),
                    )
                } else {
                    (
                        std::slice::from_raw_parts_mut(prev_ptr.add(idx * N_RAW), N_RAW),
                        None,
                    )
                }
            };
            compute_one_stock_single_day_into(&codes[idx], day, out_raw, tr_cnt_opt, &mut sc);
            t_idx = next_task.fetch_add(1, Ordering::Relaxed);
            if t_idx >= tasks.len() {
                break;
            }
        }
    });

    // 零拷贝将 raw_today_flat 移入 Arc 并写入有界 1 日滚动缓存（同时覆盖释放旧日缓存，避免后续 mat 阶段双份滞留）
    let raw_today_arc = Arc::new((
        if cache_disabled {
            Vec::new()
        } else {
            codes.clone()
        },
        raw_today_flat,
    ));
    if !cache_disabled {
        put_cached_day_raw((root, wl_hash, date), Arc::clone(&raw_today_arc));
    }
    let raw_today_slice: &[f32] = &raw_today_arc.1;

    // 构建三类横截面分组：申万一级行业 (1..31)、流通市值十档 (0..9)、当日成交笔数活跃度十档 (0..9)
    let ind_grp: Vec<i32> = ind_vals
        .iter()
        .map(|&v| {
            if v.is_finite() && v >= 1.0 && v < 63.0 {
                v as i32
            } else {
                -1
            }
        })
        .collect();
    let cap_grp = build_decile_groups(&cap_vals);
    let liq_f64: Vec<f64> = trade_counts
        .iter()
        .map(|&cnt| {
            if cnt >= 20 {
                cnt as f64
            } else {
                f64::NAN
            }
        })
        .collect();
    let liq_grp = build_decile_groups(&liq_f64);

    // 分配最终每股一行展平矩阵 (nrow × N_FACTORS)
    let mut mat = vec![f32::NAN; nrow * N_FACTORS];

    // 先并行填入：三时段原始层 (0..6,420) + 三时段差 (6,420..12,840) + 跨日差 (12,840..19,260)
    mat.par_chunks_mut(N_FACTORS)
        .enumerate()
        .for_each(|(i, row)| {
            let rt = &raw_today_slice[i * N_RAW..(i + 1) * N_RAW];
            let rp = &raw_prev_flat[i * N_RAW..(i + 1) * N_RAW];
            row[..N_RAW].copy_from_slice(rt);
            let mut off = N_RAW;
            for (wa, wb) in [(1usize, 0usize), (2, 0), (2, 1)] {
                let a_base = wa * PER_WIN;
                let b_base = wb * PER_WIN;
                for c in 0..PER_WIN {
                    row[off + c] = rt[a_base + c] - rt[b_base + c];
                }
                off += PER_WIN;
            }
            for c in 0..N_RAW {
                row[off + c] = rt[c] - rp[c];
            }
        });
    drop(raw_prev_flat);

    // 再按列并行计算全天窗口 5 类横截面组相对特征 + 下午/尾盘核心层 2 类组超额 (共 13,452 列)
    let base_cs_all = N_RAW + 3 * PER_WIN + N_RAW; // 19,260
    let pt_cols = pm_tail_core_cols();
    let n_cs_total = 5 * PER_WIN + 2 * N_PM_TAIL_CORE; // 13,452

    let cs_cols: Vec<Vec<f32>> = (0..n_cs_total)
        .into_par_iter()
        .map_init(
            || {
                let buckets: [Vec<usize>; 64] = std::array::from_fn(|_| Vec::new());
                (vec![0.0f32; nrow], buckets)
            },
            |(src, buckets), q| {
                let mut out_col = vec![f32::NAN; nrow];
                if q < 5 * PER_WIN {
                    let g_kind = q / PER_WIN;
                    let raw_c = q % PER_WIN;
                    for i in 0..nrow {
                        src[i] = raw_today_slice[i * N_RAW + raw_c];
                    }
                    match g_kind {
                        0 => group_demean_col(src, &ind_grp, &mut out_col),
                        1 => group_demean_col(src, &cap_grp, &mut out_col),
                        2 => group_demean_col(src, &liq_grp, &mut out_col),
                        3 => group_pct_rank_col_reused(src, &ind_grp, buckets, &mut out_col),
                        _ => group_pct_rank_col_reused(src, &cap_grp, buckets, &mut out_col),
                    }
                } else {
                    let rem = q - 5 * PER_WIN;
                    let g_kind = rem / N_PM_TAIL_CORE;
                    let raw_c = pt_cols[rem % N_PM_TAIL_CORE];
                    for i in 0..nrow {
                        src[i] = raw_today_slice[i * N_RAW + raw_c];
                    }
                    if g_kind == 0 {
                        group_demean_col(src, &ind_grp, &mut out_col);
                    } else {
                        group_demean_col(src, &cap_grp, &mut out_col);
                    }
                }
                out_col
            },
        )
        .collect();
    drop(raw_today_arc);

    mat.par_chunks_mut(N_FACTORS)
        .enumerate()
        .for_each(|(i, row)| {
            let dst = &mut row[base_cs_all..base_cs_all + n_cs_total];
            for q in 0..n_cs_total {
                dst[q] = cs_cols[q][i];
            }
        });

    debug_assert_eq!(mat.len(), nrow * N_FACTORS);
    Ok((codes, mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` (32,712) 列。
#[pyfunction]
pub fn py_genedp_d13_assembly(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d13_assembly_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d13_assembly_names() -> Vec<String> {
    genedp_d13_assembly_names()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn factor_names_invariants() {
        let names = genedp_d13_assembly_names();
        assert_eq!(names.len(), N_FACTORS);
        let unique: HashSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), N_FACTORS, "因子名存在重复");
        let cxl_cnt = names.iter().filter(|n| n.contains("cxl")).count();
        assert_eq!(cxl_cnt, 8_164);
    }
}
