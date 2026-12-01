//! `music2_macro` 纯横截面执行引擎（复用调用方 rayon 线程池，零全局副作用）。
//! Stage 1 按文件字节大小降序（LPT）动态调度读取，落回严格升序股票槽位保证确定性 100% 逐位一致；
//! Stage 3 使用 `Vec<MaybeUninit<f32>>` 消除单线程 633 MB 缺页初始化。

use super::corpus::PreparedCorpusV2;
use super::profile::{
    build_cross_section_bg, stream_extract_stock_profile, Stage1Scratch, StockProfile,
};
use super::schema::{compute_stock_row_uninit, StockScratch, TOTAL_FACTORS};
use crate::fast_csv_reader::transaction_csv_file_size;
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;

/// 在当前 rayon 线程池上执行全市场 31,009 因子计算，返回 `(vals_flat, inf_cnt)`。
pub fn compute_music2_day_in_pool(
    date: i64,
    codes: &[String],
    ind_map: &HashMap<String, u8>,
    corpus: &PreparedCorpusV2,
) -> (Vec<f32>, usize) {
    let n_codes = codes.len();
    if n_codes == 0 {
        return (Vec::new(), 0);
    }
    let date_str = date.to_string();
    let date_bytes = date_str.as_bytes();

    let ind_ids: Vec<u8> = codes
        .iter()
        .map(|c| ind_map.get(c).copied().unwrap_or(0))
        .collect();

    // Stage 1: LPT 大文件优先 + chunk=1 动态负载均衡，落回原升序股票下标保证确定性
    let mut order: Vec<(u64, usize)> = codes
        .par_iter()
        .enumerate()
        .map(|(i, c)| (transaction_csv_file_size(c, date), i))
        .collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let extracted: Vec<(usize, Box<StockProfile>)> = order
        .par_iter()
        .with_max_len(1)
        .map_init(Stage1Scratch::new, |sc, &(_, orig_idx)| {
            let prof = stream_extract_stock_profile(
                &codes[orig_idx],
                date,
                date_bytes,
                ind_ids[orig_idx],
                sc,
            );
            (orig_idx, prof)
        })
        .collect();

    let mut slots: Vec<Option<Box<StockProfile>>> = (0..n_codes).map(|_| None).collect();
    for (orig_idx, prof) in extracted {
        slots[orig_idx] = Some(prof);
    }
    let mut profiles: Vec<Box<StockProfile>> = slots
        .into_iter()
        .map(|p| p.expect("all stock profile slots populated"))
        .collect();

    // Stage 2: 确定性横截面 4 级背景音汇总（严格按升序股票顺序累加）
    let bg_all = build_cross_section_bg(&mut profiles);

    // Stage 3: MaybeUninit<f32> 并行首触缺页 + 16 路显式 AVX-512 因子合成
    let total_elems = n_codes * TOTAL_FACTORS;
    let mut flat_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total_elems);
    // SAFETY: MaybeUninit<f32> 无有效性不变式；下方并行循环保证每行 [0..TOTAL_FACTORS) 100% 写入。
    unsafe {
        flat_uninit.set_len(total_elems);
    }

    flat_uninit
        .par_chunks_exact_mut(TOTAL_FACTORS)
        .enumerate()
        .for_each_init(
            || StockScratch::new_boxed(),
            |scratch, (idx, out_row)| {
                compute_stock_row_uninit(&profiles[idx], &bg_all, corpus, scratch, out_row);
            },
        );

    let ptr = flat_uninit.as_mut_ptr() as *mut f32;
    let len = flat_uninit.len();
    let cap = flat_uninit.capacity();
    std::mem::forget(flat_uninit);
    // SAFETY: 全部 total_elems 个元素均已在上方并行循环完整初始化。
    let vals_flat = unsafe { Vec::from_raw_parts(ptr, len, cap) };

    let inf_cnt = vals_flat
        .par_chunks(262_144)
        .map(|ch| ch.iter().filter(|v| v.is_infinite()).count())
        .sum();

    (vals_flat, inf_cnt)
}
