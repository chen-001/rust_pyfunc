//! 基因动态规划 · 方向 15「让市场学计分表」：
//! 滚动前 5 个交易日严格零前视学习 BLOSUM45/62/80、行业专属、大小盘分层、Dayhoff PAM-1/5/20 与收益条件计分表，
//! 驱动 16 车道 AVX-512 / 8 车道 AVX2 带状仿射空位动态规划比对，并同步提取个体语法偏离、跨日漂移、多方言似然、时段差、跨字母表耦合与三类横截面组内超额。
//!
//! 由沙箱 `sandbox_genedp_d15_score_mat` 极限压速版无损同步：
//! - Level2 读取唯一收口 `crate::fast_csv_reader`（1 MiB 对齐流式分块早退 + 单次打开 + `POSIX_FADV_SEQUENTIAL` + 无条件 `POSIX_FADV_DONTNEED` 页缓存释放）；
//! - 股票白名单、Level2 根目录、历史交易日与日频变量路径全部经 `crate::data_paths` 与 `crate::genedp_common` 解析，零硬编码路径；
//! - 前 5 日历史合并为单一 ~25,500 股扁平并行任务池现场读算，无任何落盘快照依赖，无 TLS 常驻大缓冲，单函数栈帧 < 64 KB；
//! - 精确 18,960 列（含 6,576 列撤单相关 `cxl` 列与 12,384 列非撤单列），撤单不可用时期自动写 `NaN`。

mod csv_scan;
mod data_io;
mod dp_simd;
mod factors;
mod letters;
mod matrices;
pub mod reader;

use pyo3::prelude::*;

const DEFAULT_HIST_LEN: usize = 5;

pub const N_FACTORS: usize = factors::TOTAL_FACTORS;
const _: () = assert!(N_FACTORS == 18_960);

/// 返回全部 18,960 个因子名（长度恒等于 `N_FACTORS`，顺序与沙箱 100% 一致）。
pub fn genedp_d15_score_mat_names() -> Vec<String> {
    factors::build_all_factor_names()
}

/// 核心计算入口：现场读算 `t-5..t-1` 与当日 `date` 全市场 Level2 + 严格截至 `t-1` 日频先验，
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平的 `Vec<f32>`，长度恒等于 `codes.len() * N_FACTORS`。
/// 使用当前 rayon 线程池并行，不在内部自建线程池。
pub fn compute_genedp_d15_score_mat_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    // 1. 加载并严格校验股票白名单（缺失/空表/非法代码立即报错）
    let wl = data_io::load_whitelist().map_err(crate::genedp_common::invalid)?;

    // 2. 获取严格早于 date 的前 5 个 Level2 交易日
    let hist_days = data_io::prev_n_trading_days(date, DEFAULT_HIST_LEN)
        .map_err(crate::genedp_common::invalid)?;

    // 3. 加载严格截至 t-1 的日频先验（行业、市值档、流动性档、历史次日收益标签）
    let hist_ctx = data_io::load_historical_daily_context(&wl, &hist_days, date)
        .map_err(crate::genedp_common::invalid)?;
    assert!(
        hist_ctx.max_vars_date_used < date,
        "零前视断言失败: max_vars_date_used={} >= target_date={date}",
        hist_ctx.max_vars_date_used
    );

    // 4. 合并前 5 日为单一扁平并行任务池现场读算，并在接触当日数据前学完全部历史计分表
    let hist_snaps = letters::build_hist_snaps_batch(&wl, &hist_days, date)
        .map_err(crate::genedp_common::invalid)?;
    let (learned_tables, hist_luts) =
        matrices::learn_historical_suite(date, &wl, &hist_snaps, &hist_ctx);

    // 5. 现场读算当日 Level2 扁平快照并计算 18,960 个因子（行优先展平）
    let today_snap = letters::build_day_snap(&wl, date, hist_days[0])
        .map_err(crate::genedp_common::invalid)?;
    let today_agg = matrices::build_today_close_aggregate(
        &wl,
        hist_days[0],
        date,
        &today_snap,
        &hist_ctx,
        &learned_tables,
    );
    let (codes, vals) = factors::compute_all_factors_for_day(
        date,
        &wl,
        &hist_snaps,
        &hist_luts,
        &today_snap,
        &hist_ctx,
        &learned_tables,
        &today_agg,
    );
    debug_assert_eq!(vals.len(), codes.len() * N_FACTORS);
    Ok((codes, vals))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS` (18,960) 列。
#[pyfunction]
pub fn py_genedp_d15_score_mat(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d15_score_mat_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d15_score_mat_names() -> Vec<String> {
    genedp_d15_score_mat_names()
}
