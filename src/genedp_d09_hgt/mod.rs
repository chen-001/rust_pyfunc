//! 基因动态规划 · 方向 09「基因水平转移（HGT）」：跨股票外源基因岛局部动态规划检测与供体溯源。
//! 由沙箱 `sandbox_genedp_d09_hgt` 极限压速版无损迁入（全市场每股 22,608 个因子，与沙箱逐位等价）。
//!
//! 架构与口径：
//! - 第 1 层（`letters`）：3 时段（all / pm / tail）× 32 条行为序列流（时间钟 3 粒度 × 8 字母表 + 量钟 2 粒度 × 4 字母表），单线程 `PrepScratch` 缓冲复用 + 原地成交/撤单拆分 + 昨日精简 `BarKeep`；
//! - 第 2 层（`hgt_dp`）：729 桶 CSR 3-mer 种子倒排表 + AVX-512 32 车道双行错位波前 Smith-Waterman + SSE 8 车道 TIGHT 评分 + AVX-512 反对角线精确回溯与 Waterman-Eggert 次优岛检测；
//! - 第 3 层（`factors`）：O(1) 留一法行业常规模板 + 192 任务 L² 降序调度 + 全市场五层 22,608 列降维合成（原始 3,972 + 时段差 3,972 + 截面变换 12,360 + 跨日差 768 + 跨日差组内超额 1,536）；
//! - 撤单可用性红线：仅 3 条时间钟 `cxl` 流衍生的 2,376 列含 `cxl`，沪市 20211105 / 深市 20160104 之前严格写 `NaN`；
//! - 历史依赖：严格依赖前一日（t-1）Level2 逐笔/盘口及前一日流通市值/换手率（零前视泄露），2015 年起始日须从第二个交易日 `20150106` 起算；
//! - 统一 Level2 读取经 `reader.rs` 收口至 `crate::fast_csv_reader`，白名单与日频变量经 `crate::data_paths` / `crate::genedp_common` 解析，零硬编码路径、零全局 `mallopt`、零落盘中间文件。

pub mod factors;
pub mod hgt_dp;
pub mod letters;
pub mod reader;

use factors::{assemble_all_factors, factor_names};
use hdf5_metno as hdf5;
use letters::{
    cxl_available, prepare_stock_day, split_trades_cancels_inplace, stream_specs, PrepScratch,
    StockDayPrepared,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use reader::{read_market_fast_inner, read_trade_fast_inner};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub const N_FACTORS: usize = factors::N_FACTORS;
const _: () = assert!(N_FACTORS == 22_608);

type DayCacheKey = (String, u64, i64);
/// 单日瘦身缓存：`code -> (cached_with_cxl, Option<StockDayPrepared>)`，仅保留昨日复用所需的瘦身字段。
type DayPrepMap = HashMap<String, (bool, Option<StockDayPrepared>)>;

/// 进程内有界 1 日滚动缓存（严格最多保留 1 天；配合 pipeline 升序成块派发使连续交易日零读盘、零重算命中 `prev_date`）。
fn prev_day_cache() -> &'static Mutex<Option<(DayCacheKey, Arc<DayPrepMap>)>> {
    static CACHE: OnceLock<Mutex<Option<(DayCacheKey, Arc<DayPrepMap>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn get_cached_day(root: &str, wl_hash: u64, date: i64) -> Option<Arc<DayPrepMap>> {
    if crate::genedp_common::day_cache_disabled() {
        return None;
    }
    let guard = prev_day_cache().lock().ok()?;
    match guard.as_ref() {
        Some(((r, h, d), map)) if *h == wl_hash && *d == date && r == root => Some(Arc::clone(map)),
        _ => None,
    }
}

fn put_cached_day(key: DayCacheKey, map: Arc<DayPrepMap>) {
    if crate::genedp_common::day_cache_disabled() {
        return;
    }
    let old = if let Ok(mut guard) = prev_day_cache().lock() {
        guard.replace((key, map))
    } else {
        None
    };
    drop(old);
}

/// 返回全部 22,608 个基因水平转移因子列名（顺序与沙箱 100% 一致）。
pub fn genedp_d09_hgt_names() -> Vec<String> {
    factor_names()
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

/// 核心唯一真相源：读当日及前一日全市场 Level2 逐笔（含撤单）+ 盘口、申万一级行业与前日市值/换手率，
/// 计算全部 22,608 个基因水平转移因子并返回按代码升序、行优先展平 `(codes, vals)`。
/// 使用当前 rayon 线程池并行（不在内部自建线程池）。
pub fn compute_genedp_d09_hgt_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let prev_date = crate::genedp_common::prev_level2_date(date).ok_or_else(|| {
        crate::genedp_common::invalid(format!(
            "{date} 之前没有 Level2 数据目录，无法计算基因水平转移因子"
        ))
    })?;

    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, wl_hash) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 在白名单下匹配到 0 只股票"
        )));
    }

    let cache_disabled = crate::genedp_common::day_cache_disabled();
    let prev_cache: Option<Arc<DayPrepMap>> = if cache_disabled {
        None
    } else {
        get_cached_day(&root, wl_hash, prev_date)
    };
    let prev_cache_ref: Option<&DayPrepMap> = prev_cache.as_deref();

    // 行业（当日）与前一日市值/换手率（严格只用 prev_date 做先验分层，零前视泄露）
    let ind_f64 = read_vars_h5_row("SzBa", "industry", date, &codes)?;
    let ind: Vec<i32> = ind_f64
        .iter()
        .map(|&v| {
            if v.is_finite() && (1.0..=31.0).contains(&v) {
                v.round() as i32
            } else {
                -1
            }
        })
        .collect();
    let prev_mv = read_vars_h5_row("DailyDerived", "S_DQ_MV", prev_date, &codes)?;
    let mut prev_turn = read_vars_h5_row("DailyDerived", "S_DQ_TURN", prev_date, &codes)?;
    for v in &mut prev_turn {
        if *v <= 0.0 {
            *v = f64::NAN;
        }
    }

    // 利用前一日先验成交额代理（prev_mv * prev_turn）把前 100 只超大成交票排最前消除长尾等待，
    // 其余保持原代码升序以维持目录局部性；最终按 orig_idx 写回，与调度顺序 100% 无关。
    let est_act: Vec<f64> = prev_mv
        .iter()
        .zip(prev_turn.iter())
        .map(|(&mv, &tn)| if mv.is_finite() && tn.is_finite() { mv * tn } else { -1.0 })
        .collect();
    let mut order: Vec<usize> = (0..codes.len()).collect();
    let top_big = 100.min(order.len());
    if top_big > 0 && top_big < order.len() {
        order.select_nth_unstable_by(top_big, |&a, &b| {
            est_act[b].total_cmp(&est_act[a]).then(a.cmp(&b))
        });
        order[..top_big]
            .sort_unstable_by(|&a, &b| est_act[b].total_cmp(&est_act[a]).then(a.cmp(&b)));
        order[top_big..].sort_unstable();
    }

    // 并行读取当日（以及未命中昨日缓存的股票的 prev_date）Level2 逐笔（含撤单）+ 盘口并构建 32 条行为序列流：
    // 命中昨日缓存且撤单门控一致（cached_with_cxl == need_cxl）时跳过 prev_date 读盘与编码并零拷贝借用；
    // 撤单临界次日（深市 20160105 / 沪市 20211108）或缓存缺失时自动回退冷读 prev_date，保证 100% 逐位一致。
    let specs = stream_specs();
    let prep_unordered: Vec<(usize, bool, Option<StockDayPrepared>, bool, Option<StockDayPrepared>)> =
        order
            .par_iter()
            .with_max_len(1)
            .map_init(
                || (PrepScratch::default(), Vec::new()),
                |(ps, ca_buf), &orig_idx| {
                    let code = &codes[orig_idx];
                    let need_cxl = cxl_available(code, date, prev_date);

                    let today_p = match read_trade_fast_inner(code, date, need_cxl, true) {
                        Ok(mut all) => {
                            let mt = read_market_fast_inner(code, date, true).unwrap_or_default();
                            split_trades_cancels_inplace(&mut all, ca_buf);
                            let p = prepare_stock_day(&all, ca_buf, &mt, &specs, true, ps);
                            drop(all);
                            drop(mt);
                            p
                        }
                        Err(_) => None,
                    };

                    let hit_prev_cache = prev_cache_ref
                        .and_then(|m| m.get(code.as_str()))
                        .is_some_and(|(cached_cxl, _)| *cached_cxl == need_cxl);

                    let yest_owned_p = if hit_prev_cache {
                        None
                    } else {
                        match read_trade_fast_inner(code, prev_date, need_cxl, true) {
                            Ok(mut all) => {
                                let my =
                                    read_market_fast_inner(code, prev_date, true).unwrap_or_default();
                                split_trades_cancels_inplace(&mut all, ca_buf);
                                let p = prepare_stock_day(&all, ca_buf, &my, &specs, false, ps);
                                drop(all);
                                drop(my);
                                p
                            }
                            Err(_) => None,
                        }
                    };

                    (orig_idx, need_cxl, today_p, hit_prev_cache, yest_owned_p)
                },
            )
            .collect();

    let n = codes.len();
    let mut today_days: Vec<Option<StockDayPrepared>> = vec![None; n];
    let mut today_with_cxl: Vec<bool> = vec![false; n];
    let mut yest_owned: Vec<Option<StockDayPrepared>> = vec![None; n];
    let mut yest_from_cache: Vec<bool> = vec![false; n];
    for (orig_idx, need_cxl, td, hit_cache, yd_owned) in prep_unordered {
        today_days[orig_idx] = td;
        today_with_cxl[orig_idx] = need_cxl;
        yest_from_cache[orig_idx] = hit_cache;
        yest_owned[orig_idx] = yd_owned;
    }

    let today_refs: Vec<Option<&StockDayPrepared>> =
        today_days.iter().map(|o| o.as_ref()).collect();
    let yest_refs: Vec<Option<&StockDayPrepared>> = (0..n)
        .map(|i| {
            if yest_from_cache[i] {
                prev_cache_ref
                    .expect("yest_from_cache implies prev_cache present")
                    .get(codes[i].as_str())
                    .expect("yest_from_cache implies key present")
                    .1
                    .as_ref()
            } else {
                yest_owned[i].as_ref()
            }
        })
        .collect();

    let flat_mat = assemble_all_factors(
        &codes,
        &today_refs,
        &yest_refs,
        &ind,
        &prev_mv,
        &prev_turn,
        date,
        prev_date,
    );
    drop(today_refs);
    drop(yest_refs);
    drop(prev_cache);
    drop(yest_owned);

    if !cache_disabled {
        // 原地瘦身今日编码（释放仅当日用到的 5 个时间钟量价字段），零拷贝 move 入 1 日有界滚动缓存
        today_days.par_iter_mut().for_each(|opt| {
            if let Some(ref mut s) = opt {
                s.strip_to_yest_only();
            }
        });
        let mut day_map: DayPrepMap = HashMap::with_capacity(n);
        for (i, td) in today_days.into_iter().enumerate() {
            day_map.insert(codes[i].clone(), (today_with_cxl[i], td));
        }
        put_cached_day((root, wl_hash, date), Arc::new(day_map));
    } else {
        drop(today_days);
    }

    debug_assert_eq!(flat_mat.len(), codes.len() * N_FACTORS);
    Ok((codes, flat_mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` (22,608) 列。
#[pyfunction]
pub fn py_genedp_d09_hgt(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d09_hgt_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d09_hgt_names() -> Vec<String> {
    genedp_d09_hgt_names()
}
