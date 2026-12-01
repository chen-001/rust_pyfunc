//! 「市场之歌」分支系列 3：多维双声部复调与跨层镜像背离（`music3_polyphony`，31,772 列）。
//! 由极限无损提速版 `sandbox_music_rhythm/branch3_polyphony_duet` 逐位无损迁入正式库。
//!
//! 架构与门禁合规：
//! - 底层 Level2 逐笔与盘口统一走 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes, transaction_csv_file_size, market_csv_file_size}`（自带线程局部缓冲复用与 `POSIX_FADV_DONTNEED` 页缓存释放）；
//! - 股票白名单并集列举与申万一级行业标签（2015–最新全历史）统一走 `crate::music_common`；
//! - V2 分类音乐曲库通过 `crate::music_common::CORPUS_V2_JSON` 进程内 `OnceLock` 单次解析缓存，31,772 列 Schema 同走 `OnceLock` 缓存；
//! - 不创建全局线程池，直接复用当前 rayon 线程池；所有临时缓冲随单日函数作用域自动释放。

mod corpus;
mod engine;
mod polyphony;
mod schema;
mod streaming_reader;

use corpus::{parse_corpus_v2_str, CorpusV2Ref};
use engine::{compute_branch3_day, StockTask};
use pyo3::prelude::*;
use rayon::prelude::*;
use schema::{build_schema, Schema, N_TOTAL_COLS};
use std::io::{Error, ErrorKind};
use std::sync::OnceLock;

/// 总输出因子列数（与沙箱优化版 100% 逐列一致）。
pub const N_FACTORS: usize = N_TOTAL_COLS;
const _: () = assert!(N_FACTORS == 31_772);

fn get_schema() -> &'static Schema {
    static SCHEMA_CACHE: OnceLock<Schema> = OnceLock::new();
    SCHEMA_CACHE.get_or_init(build_schema)
}

fn get_corpus_v2() -> std::io::Result<&'static CorpusV2Ref> {
    static CORPUS_CACHE: OnceLock<Result<CorpusV2Ref, String>> = OnceLock::new();
    match CORPUS_CACHE.get_or_init(|| parse_corpus_v2_str(crate::music_common::CORPUS_V2_JSON)) {
        Ok(c) => Ok(c),
        Err(e) => Err(Error::new(ErrorKind::InvalidData, e.clone())),
    }
}

/// 全部 31,772 个因子列名（顺序恒定，与沙箱优化版 100% 逐个一致）。
pub fn music3_polyphony_names() -> Vec<String> {
    get_schema().names.clone()
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池并行）。
/// 返回 `(codes, vals)`：`codes` 严格升序，`vals` 为行优先展平矩阵，长度恒等于 `codes.len() * N_FACTORS`。
pub fn compute_music3_polyphony_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let raw_codes = crate::music_common::list_codes_union_with_flags(date)?;
    let corpus = get_corpus_v2()?;
    let ind_map = crate::music_common::load_industry_map_for_date(date)?;
    let schema = get_schema();

    // 并行查询白名单股票文件字节大小用于 LPT 大文件优先调度（统一走 crate::fast_csv_reader）
    let tasks: Vec<StockTask> = raw_codes
        .into_par_iter()
        .map(|(code, has_tx, has_mkt)| {
            let mut est_bytes = 0u64;
            if has_tx {
                est_bytes = est_bytes.saturating_add(
                    crate::fast_csv_reader::transaction_csv_file_size(&code, date),
                );
            }
            if has_mkt {
                est_bytes = est_bytes.saturating_add(
                    crate::fast_csv_reader::market_csv_file_size(&code, date),
                );
            }
            StockTask {
                code,
                has_tx,
                has_mkt,
                est_bytes,
            }
        })
        .collect();

    let (codes, vals_row_major) = compute_branch3_day(date, &tasks, corpus, &ind_map, schema);
    debug_assert_eq!(vals_row_major.len(), codes.len() * N_FACTORS);
    Ok((codes, vals_row_major))
}

/// 单日全市场 Python 调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS = 31,772` 列。
#[pyfunction]
pub fn py_music3_polyphony(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_music3_polyphony_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

/// 返回全部 `31,772` 个因子列名。
#[pyfunction]
pub fn py_music3_polyphony_names() -> Vec<String> {
    music3_polyphony_names()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_schema_and_embedded_corpus() {
        let names = music3_polyphony_names();
        assert_eq!(names.len(), N_FACTORS);
        assert_eq!(names.len(), 31_772);
        let uniq: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
        assert_eq!(uniq.len(), names.len());

        let corpus = get_corpus_v2().expect("embedded CORPUS_V2_JSON must parse");
        assert_eq!(corpus.real_pieces.len(), 32);
        assert_eq!(corpus.centroids.len(), 12);
    }
}
