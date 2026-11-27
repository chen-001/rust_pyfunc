//! 霍夫曼系列一：跨时空与跨个体“串台词典”（错配冗余与独门方言系列，45,604 列）。
//! 由极限压速版 `sandbox_huff1_dict` 无损同步，数值计算核与列名顺序 100% 逐位一致。
//!
//! 数据依赖与架构约束：
//! - 仅读取当日 `date` 的 Level2 逐笔成交（不含撤单 flag=32）与 10 档盘口快照；
//! - 零历史交易日依赖，零日频 HDF5 依赖，无撤单 `cxl` 列；
//! - 底层字节流统一走 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes}`；
//! - 股票白名单与 Level2 根目录统一走 `crate::data_paths` / `crate::genedp_common`；
//! - 无全局 `mallopt` 副作用，所有工作缓冲随单日作用域释放，全部函数单帧栈占用 < 64 KB。

pub mod alphabets;
pub mod factors;
pub mod huffman;
pub mod reader;

use alphabets::{
    build_compact_stock_streaming, build_stock_histograms, compute_market_thresholds,
    CompactStockRaw, Stage1Arena, Stage1Scratch, StockHistograms, NON_DYN_WIN_STRIDE, N_WIN,
};
use factors::{
    assign_cohorts_and_build_market_dicts, compute_stock_base_factors_into_uninit,
    expand_cross_section_transforms_inplace_uninit, generate_all_factor_names, Stage4Scratch,
    N_BASE_FACTORS,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::mem::MaybeUninit;

/// 总输出列数（11,401 基础因子 × 4 横截面变换 = 45,604 列）
pub const N_FACTORS: usize = 45_604;
const _: () = assert!(N_FACTORS == N_BASE_FACTORS * 4);

/// 列出当日在 `symbol_map.csv` 白名单内且存在 `transaction` 或 `market_data` 原始文件的股票代码（升序）。
/// 缺失/损坏白名单、双目录缺失或空交集时一律报错，绝不退化为全目录扫描。
fn list_candidate_codes(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let tr_res =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction");
    let mk_res =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data");

    let codes = match (tr_res, mk_res) {
        (Ok((tr_codes, _, _)), Ok((mk_codes, _, _))) => {
            let mut merged = BTreeSet::new();
            merged.extend(tr_codes);
            merged.extend(mk_codes);
            merged.into_iter().collect()
        }
        (Ok((codes, _, _)), Err(_)) | (Err(_), Ok((codes, _, _))) => codes,
        (Err(e_tr), Err(e_mk)) => {
            return Err(crate::genedp_common::invalid(format!(
                "日期 {date} 股票白名单或 Level2 目录校验失败 (transaction: {e_tr}; market_data: {e_mk})"
            )));
        }
    };

    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单与 Level2 目录无任何交集股票"
        )));
    }
    Ok(codes)
}

/// 全部因子列名（45,604 列，顺序与沙箱 100% 一致）
pub fn huff1_dict_names() -> Vec<String> {
    let (names, n_base) = generate_all_factor_names();
    debug_assert_eq!(n_base, N_BASE_FACTORS);
    debug_assert_eq!(names.len(), N_FACTORS);
    names
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池并行）。
/// 返回 `(codes, vals)`，其中 `codes` 按代码严格升序，`vals` 为行优先展平矩阵（长度恒等于 `codes.len() * N_FACTORS`）。
pub fn compute_huff1_dict_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let candidate_codes = list_candidate_codes(date)?;

    // 阶段 1：流式读取白名单股票原始 CSV 字节（AVX2 列裁剪）并直接压缩进连续线程 slab 池
    let arena = Stage1Arena::new(rayon::current_num_threads(), true);
    let raw_opts: Vec<Option<CompactStockRaw>> = candidate_codes
        .par_iter()
        .map_init(Stage1Scratch::new_preallocated, |sc, code| {
            build_compact_stock_streaming(code, date, &arena, sc)
        })
        .collect();

    let mut raw_stocks: Vec<CompactStockRaw> = raw_opts.into_iter().flatten().collect();
    if raw_stocks.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "当日无任何有效股票数据: date={date}"
        )));
    }
    let arena_frozen = arena.freeze();
    // 严格保持代码升序确定性
    raw_stocks.sort_by(|a, b| a.code.cmp(&b.code));

    // 阶段 2：全市场分位阈值 + 并行 L1 友好紧凑直方图构建
    let mkt_th = compute_market_thresholds(&raw_stocks);
    let mut stocks: Vec<StockHistograms> = raw_stocks
        .into_par_iter()
        .map_init(
            || vec![0.0f64; N_WIN * NON_DYN_WIN_STRIDE],
            |nd_win, r| build_stock_histograms(r, &arena_frozen, &mkt_th, nd_win),
        )
        .collect();
    drop(arena_frozen);

    // 阶段 3：并行聚合全市场普通话、10 档圈层、25 档网格与 48×5m 动态公用词典
    let mkt_dicts = assign_cohorts_and_build_market_dicts(&mut stocks);

    // 阶段 4：并行合成每股 N_BASE_FACTORS 个基础因子并直接写入输出矩阵前 N_BASE_FACTORS 列
    let n_stocks = stocks.len();
    let total_elems = n_stocks * N_FACTORS;
    let mut flat_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total_elems);
    // SAFETY: MaybeUninit<f32> 无有效性不变式；Stage 4 完整写入 [0..N_BASE_FACTORS)，Stage 5 完整写入 [N_BASE_FACTORS..N_FACTORS)。
    unsafe {
        flat_uninit.set_len(total_elems);
    }

    flat_uninit
        .par_chunks_mut(N_FACTORS)
        .zip(stocks.par_iter())
        .for_each_init(Stage4Scratch::new, |sc, (row_out, st)| {
            compute_stock_base_factors_into_uninit(
                st,
                &mkt_dicts,
                &mut row_out[..N_BASE_FACTORS],
                sc,
            );
        });

    // 阶段 5：原地 64 列分块并行横截面展开（raw, zscore, pctrank, resid4）
    expand_cross_section_transforms_inplace_uninit(&stocks, &mut flat_uninit, N_BASE_FACTORS);

    let ptr = flat_uninit.as_mut_ptr() as *mut f32;
    let len = flat_uninit.len();
    let cap = flat_uninit.capacity();
    std::mem::forget(flat_uninit);
    // SAFETY: n_stocks > 0 且 N_BASE_FACTORS > 0，Stage 4 与 Stage 5 已完整初始化全部 total_elems 个 f32 元素。
    let flat_mat = unsafe { Vec::from_raw_parts(ptr, len, cap) };

    let codes: Vec<String> = stocks.into_iter().map(|s| s.code).collect();
    debug_assert_eq!(flat_mat.len(), codes.len() * N_FACTORS);

    Ok((codes, flat_mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS` 列
#[pyfunction]
pub fn py_huff1_dict(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| crate::genedp_common::run_in_50_threads(|| compute_huff1_dict_full(date)))
        .and_then(|r| r)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_huff1_dict_names() -> Vec<String> {
    huff1_dict_names()
}
