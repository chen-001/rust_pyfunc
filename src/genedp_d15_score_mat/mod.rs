//! 基因动态规划 · 方向 15「让市场学计分表」：
//! 滚动前 5 个交易日严格零前视学习 BLOSUM45/62/80、行业专属、大小盘分层、Dayhoff PAM-1/5/20 与收益条件计分表，
//! 驱动 16 车道 AVX-512 / 8 车道 AVX2 带状仿射空位动态规划比对，并同步提取个体语法偏离、跨日漂移、多方言似然、时段差、跨字母表耦合与三类横截面组内超额。
//!
//! 由沙箱 `sandbox_genedp_d15_score_mat` 极限压速版无损同步：
//! - Level2 读取唯一收口 `crate::fast_csv_reader`（1 MiB 对齐流式分块早退 + 单次打开 + `POSIX_FADV_SEQUENTIAL` + 无条件 `POSIX_FADV_DONTNEED` 页缓存释放）；
//! - 股票白名单、Level2 根目录、历史交易日与日频变量路径全部经 `crate::data_paths` 与 `crate::genedp_common` 解析，零硬编码路径；
//! - 进程内有界 6 槽跨日滚动快照缓存（5 日历史 + 当日，按 `(root, wl_hash, date, sh_cxl_on, sz_cxl_on)` 精确索引，
//!   连续升序交易日块内历史日零读盘、零重编码复用，撤单临界日自动未命中重算以保证 100% 逐位一致；
//!   严格遵守 `crate::genedp_common::day_cache_disabled()`）；
//! - 未命中历史日合并为单一扁平并行任务池现场读算，无任何落盘快照依赖，无 TLS 常驻大缓冲，单函数栈帧 < 64 KB；
//! - 精确 18,960 列（含 6,576 列撤单相关 `cxl` 列与 12,384 列非撤单列），撤单不可用时期自动写 `NaN`。

mod csv_scan;
mod data_io;
mod dp_simd;
mod factors;
mod letters;
mod matrices;
pub mod reader;

use pyo3::prelude::*;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

const DEFAULT_HIST_LEN: usize = 5;
/// 进程内有界滚动快照缓存上限：5 个历史日 + 当日 = 6 条（~114–233 MiB/进程）。
const SNAP_CACHE_CAP: usize = DEFAULT_HIST_LEN + 1;

#[derive(Clone, PartialEq, Eq)]
struct SnapCacheKey {
    root: String,
    wl_hash: u64,
    date: i64,
    sh_cxl_on: bool,
    sz_cxl_on: bool,
}

type SnapCacheDeque = VecDeque<(SnapCacheKey, Arc<letters::MarketDaySnap>)>;

fn snap_cache() -> &'static Mutex<SnapCacheDeque> {
    static C: OnceLock<Mutex<SnapCacheDeque>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(VecDeque::with_capacity(SNAP_CACHE_CAP)))
}

fn get_cached_snap(key: &SnapCacheKey) -> Option<Arc<letters::MarketDaySnap>> {
    if crate::genedp_common::day_cache_disabled() {
        return None;
    }
    let mut guard = snap_cache().lock().ok()?;
    let pos = guard.iter().position(|(k, _)| k == key)?;
    let (k, snap) = guard.remove(pos)?;
    let out = Arc::clone(&snap);
    guard.push_back((k, snap));
    Some(out)
}

fn put_cached_snap(key: SnapCacheKey, snap: Arc<letters::MarketDaySnap>) {
    if crate::genedp_common::day_cache_disabled() {
        return;
    }
    if let Ok(mut guard) = snap_cache().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard.remove(pos);
        }
        while guard.len() >= SNAP_CACHE_CAP {
            guard.pop_front();
        }
        guard.push_back((key, snap));
    }
}

pub const N_FACTORS: usize = factors::TOTAL_FACTORS;
const _: () = assert!(N_FACTORS == 18_960);

/// 返回全部 18,960 个因子名（长度恒等于 `N_FACTORS`，顺序与沙箱 100% 一致）。
pub fn genedp_d15_score_mat_names() -> Vec<String> {
    factors::build_all_factor_names()
}

/// 核心计算入口：获取 `t-5..t-1`（优先复用进程内有界 6 槽滚动快照缓存，未命中则合并为单一任务池现场读算）
/// 与当日 `date` 全市场 Level2 + 严格截至 `t-1` 日频先验，
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平的 `Vec<f32>`，长度恒等于 `codes.len() * N_FACTORS`。
/// 使用当前 rayon 线程池并行，不在内部自建线程池。
pub fn compute_genedp_d15_score_mat_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    // 1. 加载并严格校验股票白名单（缺失/空表/非法代码立即报错）
    let wl = data_io::load_whitelist().map_err(crate::genedp_common::invalid)?;

    // 2. 获取严格早于 date 的前 5 个 Level2 交易日（升序 [t-5, ..., t-1]）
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

    // 4. 按 (root, wl_hash, snap_date, sh_cxl_on, sz_cxl_on) 查有界缓存，仅对未命中历史日现场读算；
    //    在接触当日数据前完成全部历史计分表学习（严格零前视）。
    let root = crate::genedp_common::level2_root_string();
    let (sh_cxl_on, sz_cxl_on) = data_io::cxl_mode_flags(hist_days[0], date);

    let mut hist_slots: Vec<Option<Arc<letters::MarketDaySnap>>> = vec![None; hist_days.len()];
    let mut miss_meta: Vec<(usize, SnapCacheKey)> = Vec::new();
    let mut miss_days: Vec<i64> = Vec::new();

    for (idx, &hd) in hist_days.iter().enumerate() {
        let key = SnapCacheKey {
            root: root.clone(),
            wl_hash: wl.hash,
            date: hd,
            sh_cxl_on,
            sz_cxl_on,
        };
        if let Some(hit) = get_cached_snap(&key) {
            hist_slots[idx] = Some(hit);
        } else {
            miss_days.push(hd);
            miss_meta.push((idx, key));
        }
    }

    if !miss_days.is_empty() {
        let built = letters::build_hist_snaps_batch(&wl, &miss_days, date, sh_cxl_on, sz_cxl_on)
            .map_err(crate::genedp_common::invalid)?;
        for ((idx, key), snap) in miss_meta.into_iter().zip(built.into_iter()) {
            let arc = Arc::new(snap);
            put_cached_snap(key, Arc::clone(&arc));
            hist_slots[idx] = Some(arc);
        }
    }

    let hist_snaps: Vec<Arc<letters::MarketDaySnap>> = hist_slots
        .into_iter()
        .map(|s| s.expect("全部历史快照必须已就绪"))
        .collect();

    let (learned_tables, hist_luts) =
        matrices::learn_historical_suite(date, &wl, &hist_snaps, &hist_ctx);

    // 5. 现场读算当日 Level2 扁平快照（并写入有界缓存供下一交易日作 t-1 复用）并计算 18,960 个因子
    let today_snap = Arc::new(
        letters::build_day_snap(&wl, date, sh_cxl_on, sz_cxl_on)
            .map_err(crate::genedp_common::invalid)?,
    );
    put_cached_snap(
        SnapCacheKey {
            root,
            wl_hash: wl.hash,
            date,
            sh_cxl_on,
            sz_cxl_on,
        },
        Arc::clone(&today_snap),
    );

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
