//! 基因动态规划 · 方向 06「领先滞后（跨股票局部动态规划对齐）」全市场横截面因子核心。
//! 由极限压速沙箱 `sandbox_genedp_d06_lead_lag` 无损迁入（全市场每股 36,984 列，与沙箱 100% bit-exact 零误差）。
//!
//! 架构与口径：
//! - 第 1 层（`letters`）：5 秒基础微格单趟扫描 + 3 时段（all / pm / tail）× 6 时钟（10s/15s/30s/60s 时间钟 + 成交量钟 + 事件钟）× 8 大微观行为字母表（42 条序列流），含对数委托龄单次预计算、合并同委托号大单标记、无撤单资格跳过撤单行解析及 O(L) 融合 Leave-One-Out 群体锚点；
//! - 第 2 层（`align`）：AVX-512 32 车道同 A 序列 `vpshufb` 计分与变 A 序列带状仿射空位 DP（Semi / Local）、单趟 17 路 ZMM 刚性平移、融合整数回溯、8 行 L1 分块字节打包，并附带严格安全的非 AVX-512 标量回退编译分支；
//! - 第 3 层（`factors`）：64 格分块并行群体锚点累加与 504 组并行任务、支柱 A1（5 锚点）/ A2（Top-12 领航股）跨 4 股满车道合批与共享锚点零拷贝借用、支柱 B（同行业全量两两网络）、前置日 `keys_only=true` 精确跳过非关键算子与连续信号，最终合成 36,984 列（原始 14,040 + 时段差 14,040 + 横截面变换与跨日差 8,904）；
//! - 撤单可用性红线：仅时间钟 4 档 `cxl` 字母表衍生的 3,648 列名含 `_cxl_`，沪市 20211105 / 深市 20160104 之前严格写 `NaN`（跨日差 `chg1d` 要求当日与前一日均具备撤单资格）；
//! - 历史依赖：严格依赖前一日（t-1）Level2 逐笔/盘口与日频申万行业/流通市值/换手率，2015 年起始日须从第二个交易日 `20150106` 起算（`20150105` 无前置日直接返回 `Err`）；
//! - 统一 Level2 读取经 `reader.rs` 收口至 `crate::fast_csv_reader`，白名单与日频变量经 `crate::data_paths` / `crate::genedp_common` 解析，零硬编码路径、零全局 `mallopt`、零落盘中间文件，单日计算结束自动释放所有线程 DP/LOO 临时工作区。

pub mod align;
pub mod factors;
pub mod letters;
pub mod reader;

use factors::{
    assemble_full_factors, compute_single_day_raw, factor_names, is_cxl_column_mask,
    release_worker_scratch, PrevDaySummary,
};
use hdf5_metno as hdf5;
use pyo3::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

pub const N_FACTORS: usize = factors::N_FACTORS;
const _: () = assert!(N_FACTORS == 36_984);

/// 进程内有界跨日滚动缓存键：`(level2_root, vars_root, wl_hash, date)`。
/// 仅缓存已计算完成当日的最小 `PrevDaySummary`（2,226 关键列 + `cxl_ok` + `codes`，5,500 股约 46.9 MiB），
/// 最多保留 2 天并淘汰最旧条目，零前视、无内存泄漏。
type PrevCacheKey = (String, String, u64, i64);
const MAX_PREV_CACHE_ENTRIES: usize = 2;

fn prev_day_cache() -> &'static Mutex<VecDeque<(PrevCacheKey, Arc<PrevDaySummary>)>> {
    static CACHE: OnceLock<Mutex<VecDeque<(PrevCacheKey, Arc<PrevDaySummary>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_PREV_CACHE_ENTRIES + 1)))
}

fn get_cached_prev(key: &PrevCacheKey) -> Option<Arc<PrevDaySummary>> {
    let guard = prev_day_cache().lock().ok()?;
    guard
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| Arc::clone(v))
}

fn put_cached_prev(key: PrevCacheKey, summary: Arc<PrevDaySummary>) {
    if let Ok(mut guard) = prev_day_cache().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard.remove(pos);
        }
        while guard.len() >= MAX_PREV_CACHE_ENTRIES {
            guard.pop_front();
        }
        guard.push_back((key, summary));
    }
}

/// 返回全部 36,984 个领先滞后因子列名（顺序与沙箱 100% 一致）。
pub fn genedp_d06_lead_lag_names() -> Vec<String> {
    factor_names()
}

fn cached_cxl_mask() -> &'static [bool] {
    static CXL_MASK: OnceLock<Vec<bool>> = OnceLock::new();
    CXL_MASK.get_or_init(|| {
        let names = factor_names();
        is_cxl_column_mask(&names)
    })
}

/// RAII 守卫：无论正常返回还是 panic 展开，结束时统一释放活动线程池内每线程的 DP/LOO 临时工作区。
struct ScratchCleanupGuard;

impl Drop for ScratchCleanupGuard {
    fn drop(&mut self) {
        release_worker_scratch();
    }
}

/// 读取 `vars_root/{dir_name}/{field}.h5` 在 `<= target_date` 最近一行的各股数值（HashMap 仅做 O(1) 按键查找，绝不无序遍历）。
fn read_vars_h5_row(
    dir_name: &str,
    field: &str,
    target_date: i64,
    codes: &[String],
) -> std::io::Result<Vec<f64>> {
    let cal_path = crate::genedp_common::vars_file(&format!("{dir_name}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{dir_name}/symbol_map.csv"));
    let h5_path = crate::genedp_common::vars_file(&format!("{dir_name}/{field}.h5"));

    let dates: Vec<i64> = std::fs::read_to_string(&cal_path)
        .map_err(|e| crate::genedp_common::invalid(format!("{cal_path}: {e}")))?
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let r = dates.partition_point(|&d| d <= target_date);
    if r == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "{h5_path} 无 <= {target_date} 的行"
        )));
    }

    let mut pos_map: HashMap<String, usize> = HashMap::with_capacity(6500);
    for line in std::fs::read_to_string(&sym_path)
        .map_err(|e| crate::genedp_common::invalid(format!("{sym_path}: {e}")))?
        .lines()
        .skip(1)
    {
        let mut it = line.split(',');
        let c = it.next().unwrap_or("").trim();
        let p = it.next().unwrap_or("").trim();
        if !c.is_empty() {
            if let Ok(pu) = p.parse::<usize>() {
                pos_map.insert(format!("{c:0>6}"), pu);
            }
        }
    }

    let file = hdf5::File::open(&h5_path)
        .map_err(|e| crate::genedp_common::invalid(format!("{h5_path}: {e}")))?;
    let ds = file
        .dataset("data")
        .map_err(|e| crate::genedp_common::invalid(format!("{h5_path}: {e}")))?;
    let ncol = ds.shape().get(1).copied().unwrap_or(0);
    let row: ndarray::Array1<f64> = ds
        .read_slice_1d(ndarray::s![r - 1, ..ncol])
        .map_err(|e| crate::genedp_common::invalid(format!("{h5_path} slice: {e}")))?;

    Ok(codes
        .iter()
        .map(|c| match pos_map.get(c) {
            Some(&p) if p < row.len() => row[p],
            _ => f64::NAN,
        })
        .collect())
}

fn load_daily_inputs(
    date: i64,
    codes: &[String],
) -> std::io::Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let ind = read_vars_h5_row("SzBa", "industry", date, codes)?;
    let cap = read_vars_h5_row("DailyDerived", "S_DQ_MV", date, codes)?;
    let mut trn = read_vars_h5_row("DailyDerived", "S_DQ_TURN", date, codes)?;
    for v in &mut trn {
        if *v == 0.0 {
            *v = f64::NAN;
        }
    }
    Ok((ind, cap, trn))
}

/// 核心唯一真相源：读当日及前一日全市场 Level2 逐笔（按撤单资格按需含撤单）+ 盘口，以及申万一级行业、流通市值、换手率，
/// 计算全部 36,984 个领先滞后因子并返回按代码升序、行主序扁平 `(codes, vals)`。
/// 直接复用当前 rayon 线程池并行（不在内部自建线程池）。
pub fn compute_genedp_d06_lead_lag_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let prev_date = crate::genedp_common::prev_level2_date(date).ok_or_else(|| {
        crate::genedp_common::invalid(format!(
            "{date} 之前没有 Level2 数据目录，无法计算基因动态规划领先滞后因子"
        ))
    })?;

    let root = crate::genedp_common::level2_root_string();
    let vars_dir = crate::data_paths::vars_root().to_string_lossy().into_owned();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, wl_hash) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 在白名单下匹配到 0 只股票"
        )));
    }

    let (ind, cap, trn) = load_daily_inputs(date, &codes)?;

    let cache_enabled = !crate::genedp_common::day_cache_disabled();
    let prev_cache_key = (root.clone(), vars_dir.clone(), wl_hash, prev_date);
    let cached_prev = if cache_enabled {
        get_cached_prev(&prev_cache_key)
    } else {
        None
    };

    let _cleanup = ScratchCleanupGuard;

    // 命中进程内滚动缓存时：零读盘、零日频 H5、零重算直接复用前一日关键快照；
    // 未命中时先冷算前日并立即压缩为 47 MiB 快照释放完整 raw_mat，降低冷启动峰值内存。
    let prev_summary: Arc<PrevDaySummary> = if let Some(hit) = cached_prev {
        hit
    } else {
        let (prev_codes, _, _) = crate::genedp_common::stock_codes_whitelisted(
            &root,
            &sym_map,
            prev_date,
            "transaction",
        )
        .map_err(crate::genedp_common::invalid)?;
        if prev_codes.is_empty() {
            return Err(crate::genedp_common::invalid(format!(
                "前置日期 {prev_date} 在白名单下匹配到 0 只股票"
            )));
        }
        let (pind, pcap, ptrn) = load_daily_inputs(prev_date, &prev_codes)?;
        let prev_out = compute_single_day_raw(prev_date, &prev_codes, &pind, &pcap, &ptrn, true);
        let summary = Arc::new(PrevDaySummary::from_single_day(prev_codes, &prev_out));
        drop(prev_out);
        summary
    };

    let today_out = compute_single_day_raw(date, &codes, &ind, &cap, &trn, false);

    let cxl_mask = cached_cxl_mask();
    let full_mat = assemble_full_factors(&codes, &today_out, &prev_summary, cxl_mask);

    if cache_enabled {
        let today_summary = Arc::new(PrevDaySummary::from_single_day(codes.clone(), &today_out));
        put_cached_prev((root, vars_dir, wl_hash, date), today_summary);
    }

    drop(today_out);
    drop(prev_summary);

    debug_assert_eq!(full_mat.len(), codes.len() * N_FACTORS);
    Ok((codes, full_mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` (36,984) 列。
#[pyfunction]
pub fn py_genedp_d06_lead_lag(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d06_lead_lag_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d06_lead_lag_names() -> Vec<String> {
    genedp_d06_lead_lag_names()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn factor_names_invariants() {
        let names = genedp_d06_lead_lag_names();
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
        assert_eq!(cxl_cnt, 3_648);
    }
}
