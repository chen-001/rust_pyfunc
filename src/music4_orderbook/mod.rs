//! 市场之歌分支四：纯盘口挂单呼吸、价格步进与价差脉动（`music4_orderbook`，30,842 列）。
//! 由极限压速版 `sandbox_music_rhythm/branch4_orderbook_breath` 无损迁入，数值核与列名顺序 100% 一致。
//!
//! 架构与门禁约束：
//! - 仅读取当日 `date` 的 Level2 10 档盘口快照（`market_data`），零逐笔依赖；
//! - 底层字节流统一走 `crate::fast_csv_reader::with_market_csv_bytes`（自带 `POSIX_FADV_DONTNEED` 页缓存释放）；
//! - 股票白名单走 `crate::music_common::list_codes_mk`，申万行业走 `crate::music_common::load_industry_map_for_date`；
//! - 曲库 V2（`crate::music_common::CORPUS_V2_JSON`）与 Schema 在进程内由 `OnceLock` 仅初始化一次；
//! - 零全局线程池初始化副作用，全部栈帧 < 64 KB（安全运行于 2 MiB Rayon worker 栈）。

mod corpus;
mod orderbook;
mod signals;
mod synth;

use pyo3::prelude::*;
use std::sync::OnceLock;

/// 总输出因子列数（stage1=14,420 + stage3=14,492 + stage4=1,930 = 30,842 列）
pub const N_FACTORS: usize = 30_842;

static CORPUS: OnceLock<corpus::PreparedCorpus> = OnceLock::new();
static SCHEMA: OnceLock<synth::FactorSchema> = OnceLock::new();

#[inline]
fn get_corpus() -> &'static corpus::PreparedCorpus {
    CORPUS.get_or_init(|| {
        corpus::load_corpus_v2_from_str(crate::music_common::CORPUS_V2_JSON)
            .expect("内嵌 V2 音乐曲库 JSON 解析失败")
    })
}

#[inline]
fn get_schema() -> &'static synth::FactorSchema {
    SCHEMA.get_or_init(|| {
        let s = synth::build_schema();
        assert_eq!(s.n_total, N_FACTORS, "music4_orderbook 因子总数不匹配");
        s
    })
}

/// 全部因子列名（30,842 列，与沙箱优化版 100% 逐位一致）
pub fn music4_orderbook_names() -> Vec<String> {
    get_schema().names.clone()
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池并行）。
/// 返回 `(codes, vals)`，其中 `codes` 严格升序，`vals` 为行优先展平矩阵（长度恒等于 `codes.len() * N_FACTORS`）。
pub fn compute_music4_orderbook_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes = crate::music_common::list_codes_mk(date)?;
    let ind_map = crate::music_common::load_industry_map_for_date(date)?;
    let corpus = get_corpus();
    let schema = get_schema();

    let (out_codes, vals_flat, _tim) =
        synth::compute_branch4_day(date, &codes, corpus, &ind_map, schema)
            .map_err(crate::genedp_common::invalid)?;

    debug_assert_eq!(vals_flat.len(), out_codes.len() * N_FACTORS);
    debug_assert!(out_codes.windows(2).all(|w| w[0] < w[1]));

    Ok((out_codes, vals_flat))
}

/// 单日全市场 Python 调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS` 列
#[pyfunction]
pub fn py_music4_orderbook(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_music4_orderbook_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_music4_orderbook_names() -> Vec<String> {
    music4_orderbook_names()
}
