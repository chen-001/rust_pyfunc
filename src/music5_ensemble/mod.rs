//! 「市场之歌」分支系列 5：跨股同频小乐队与不同截面邻域规模（`music5_ensemble`，30,344 列）。
//!
//! 由 `sandbox_music_rhythm/branch5_cross_ensemble` 极限无损提速版 100% 逐位无损迁入：
//! - 16 个去全市场 U 型/去基线日内与 84 维音乐 DNA 向量空间（全部经 `crate::features_core::batch_corr_upper_row_major_f32`）；
//! - 15 种截面邻域规模（`K=5/15/50/150/500/1500/All` + `Bot15/50/150` + 同行业/跨行业隐藏乐友 `sindall/sind10/dind15/dind50/dind150`）；
//! - 24 维个股画像传递/背离/局部 Z/离散度 + 跨尺度差 `kdiff` + 跨时段漂移/成员重组 + 2 个滞后领奏空间与合奏领奏角色；
//! - 底层字节流统一走 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes}`；
//! - 白名单与行业映射统一走 `crate::music_common::{list_codes_tx, load_industry_map_for_date}`；
//! - 曲库 V2 经 `crate::music_common::CORPUS_V2_JSON` 进程内 `OnceLock` 仅解析一次。

pub mod corpus;
pub mod ensemble;
pub mod extract;

use pyo3::prelude::*;
use std::io::{Error, ErrorKind};

/// 总输出列数（30,344 列，与沙箱版严格逐列一致）
pub const N_FACTORS: usize = 30_344;
const _: () = assert!(N_FACTORS == ensemble::TOTAL_FACTORS);

/// 全部因子列名（30,344 列，顺序与沙箱 100% 一致）
pub fn music5_ensemble_names() -> Vec<String> {
    let names = ensemble::build_factor_names();
    debug_assert_eq!(names.len(), N_FACTORS);
    names
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池并行，严禁新建全局线程池）。
/// 返回 `(codes, vals)`，其中 `codes` 按 6 位代码严格升序，`vals` 为行优先展平矩阵（长度恒等于 `codes.len() * N_FACTORS`）。
pub fn compute_music5_ensemble_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes = crate::music_common::list_codes_tx(date)?;
    if codes.len() > u16::MAX as usize {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("music5_ensemble: 股票数量 {} 超过 u16 上限", codes.len()),
        ));
    }
    let corpus = corpus::get_corpus_v2()?;
    let ind_map = crate::music_common::load_industry_map_for_date(date)?;
    let vals = ensemble::compute_branch5_day(date, &codes, corpus, &ind_map);
    debug_assert_eq!(vals.len(), codes.len() * N_FACTORS);
    Ok((codes, vals))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS` 列
#[pyfunction]
pub fn py_music5_ensemble(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_music5_ensemble_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_music5_ensemble_names() -> Vec<String> {
    music5_ensemble_names()
}
