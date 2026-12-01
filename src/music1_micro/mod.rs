//! 「市场之歌」系列一：微观多尺度鼓点全景（`music1_micro`，30,971 列）。
//! 由极限压速版 `sandbox_music_rhythm/branch1_micro_multiscale` 无损迁入，数值核与列名顺序 100% 一致。
//!
//! 数据依赖与架构约束：
//! - 仅读取当日 `date` 的 Level2 逐笔成交（`transaction`，剔除撤单 `flag=32`/`32.0`），零历史交易日依赖；
//! - 曲库 V2 通过 `crate::music_common::CORPUS_V2_JSON` 进程内 `OnceLock` 一次编译复用；
//! - 白名单股票列表走 `crate::music_common::list_codes_tx(date)`；
//! - 申万一级行业映射走 `crate::music_common::load_industry_map_for_date(date)`（兼容缺失或为 0 的历史股）；
//! - 底层 CSV 字节流唯一走 `crate::fast_csv_reader::with_transaction_csv_bytes`（自带页缓存释放）；
//! - 零 `SYS_mbind` / 零全局内存策略副作用，不重建全局 rayon 线程池，单日缓冲随作用域自动释放。

mod corpus;
mod cross_section;
mod dsp;
mod engine;
mod schema;
mod stream_parser;

use pyo3::prelude::*;
use std::sync::OnceLock;

/// 总输出列数（22,478 基础微观多尺度特征 + 3 × 2,831 截面标准化 = 30,971 列）
pub const N_FACTORS: usize = 30_971;

struct Music1Static {
    corpus: corpus::CompiledCorpus,
    fft_plan: dsp::Fft512Plan,
    schema: schema::FactorSchema,
}

fn static_state() -> &'static Music1Static {
    static STATE: OnceLock<Music1Static> = OnceLock::new();
    STATE.get_or_init(|| {
        let compiled_corpus = corpus::load_corpus_from_str(crate::music_common::CORPUS_V2_JSON)
            .expect("music1_micro: 内嵌 music_corpus_v2.json 解析失败");
        let fft_plan = dsp::Fft512Plan::new();
        let factor_schema = schema::build_schema();
        assert_eq!(
            factor_schema.n_total, N_FACTORS,
            "music1_micro: schema 列数 {} != N_FACTORS {}",
            factor_schema.n_total, N_FACTORS
        );
        Music1Static {
            corpus: compiled_corpus,
            fft_plan,
            schema: factor_schema,
        }
    })
}

/// 全部因子列名（30,971 列，顺序与沙箱优化版 100% 一致）
pub fn music1_micro_names() -> Vec<String> {
    let names = static_state().schema.names.clone();
    debug_assert_eq!(names.len(), N_FACTORS);
    names
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池并行）。
/// 返回 `(codes, vals)`，其中 `codes` 按代码严格升序，`vals` 为行优先展平矩阵（长度恒等于 `codes.len() * N_FACTORS`）。
pub fn compute_music1_micro_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes = crate::music_common::list_codes_tx(date)?;
    let industry_map = crate::music_common::load_industry_map_for_date(date)?;
    let st = static_state();

    let (valid_codes, vals_flat) = engine::compute_branch1_day(
        date,
        &codes,
        &st.corpus,
        &st.fft_plan,
        &st.schema,
        &industry_map,
    )
    .map_err(crate::genedp_common::invalid)?;

    debug_assert_eq!(vals_flat.len(), valid_codes.len() * N_FACTORS);
    Ok((valid_codes, vals_flat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS` 列
#[pyfunction]
pub fn py_music1_micro(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_music1_micro_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_music1_micro_names() -> Vec<String> {
    music1_micro_names()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_music1_static_and_ratio_edges() {
        dsp::verify_ratio_edges_exact().expect("bin16_smooth_ratio IEEE-754 edges must be exact");
        let names = music1_micro_names();
        assert_eq!(names.len(), N_FACTORS);
        let st = static_state();
        assert_eq!(st.corpus.centroids.len(), corpus::N_CENTROIDS);
        assert_eq!(st.corpus.real_pieces.len(), 32);
    }
}
