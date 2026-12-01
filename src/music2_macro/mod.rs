//! 「市场之歌」系列 2：宏观去共性乐句与多层级交响乐团（`music2_macro`，31,009 列）。
//! 由极限无损提速版 `sandbox_music_rhythm/branch2_macro_symphony` 无损迁入，列名顺序与数值 100% 逐位一致。
//!
//! 数据依赖与架构约束：
//! - 仅读取当日 `date` 的 Level2 逐笔成交（不含撤单 flag=32）与申万一级行业标签（经 `crate::music_common::load_industry_map_for_date`）；
//! - 曲库 V2 内嵌自 `crate::music_common::CORPUS_V2_JSON`，通过 `OnceLock` 进程内仅解析与转置一次；
//! - 底层逐笔字节流与文件大小统一走 `crate::fast_csv_reader::{with_transaction_csv_bytes, transaction_csv_file_size}`（自带页缓存释放）；
//! - 股票白名单与目录列举统一走 `crate::music_common::list_codes_tx`；
//! - 无全局线程池副作用，全部工作缓冲随单日作用域释放。

mod corpus;
mod engine;
mod kernels;
mod profile;
mod schema;

use corpus::{load_corpus_v2_from_str, PreparedCorpusV2};
use pyo3::prelude::*;
use std::io::{Error, ErrorKind};
use std::sync::OnceLock;

/// 总输出列数（M1 9,954 + M2 6,027 + M3 3,570 + M4 6,768 + M5 4,690 = 31,009 列）
pub const N_FACTORS: usize = 31_009;
const _: () = assert!(N_FACTORS == schema::TOTAL_FACTORS);

fn get_corpus() -> std::io::Result<&'static PreparedCorpusV2> {
    static CORPUS_CACHE: OnceLock<Result<PreparedCorpusV2, String>> = OnceLock::new();
    let res = CORPUS_CACHE.get_or_init(|| load_corpus_v2_from_str(crate::music_common::CORPUS_V2_JSON));
    match res {
        Ok(c) => Ok(c),
        Err(e) => Err(Error::new(
            ErrorKind::InvalidData,
            format!("music2_macro 内嵌曲库 V2 加载失败: {e}"),
        )),
    }
}

/// 全部因子列名（31,009 列，与沙箱版本 100% 逐个一致，进程内缓存）
pub fn music2_macro_names() -> Vec<String> {
    static NAMES_CACHE: OnceLock<Vec<String>> = OnceLock::new();
    NAMES_CACHE
        .get_or_init(|| {
            let names = schema::build_factor_names();
            debug_assert_eq!(names.len(), N_FACTORS);
            names
        })
        .clone()
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池，不重建全局线程池）。
/// 返回 `(codes, vals)`，其中 `codes` 按 6 位代码严格升序，`vals` 为行优先展平矩阵（长度恒等于 `codes.len() * N_FACTORS`）。
pub fn compute_music2_macro_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes = crate::music_common::list_codes_tx(date)?;
    let ind_map = crate::music_common::load_industry_map_for_date(date)?;
    let corpus = get_corpus()?;

    let (vals_flat, inf_cnt) = engine::compute_music2_day_in_pool(date, &codes, &ind_map, corpus);
    if inf_cnt > 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("music2_macro date={date} 产生 {inf_cnt} 个非有限 Inf 数值"),
        ));
    }
    debug_assert_eq!(vals_flat.len(), codes.len() * N_FACTORS);
    Ok((codes, vals_flat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS` 列
#[pyfunction]
pub fn py_music2_macro(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_music2_macro_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_music2_macro_names() -> Vec<String> {
    music2_macro_names()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_music2_macro_schema_and_corpus() {
        let names = music2_macro_names();
        assert_eq!(names.len(), N_FACTORS);
        let uniq: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
        assert_eq!(uniq.len(), N_FACTORS);
        assert!(get_corpus().is_ok());
    }
}
