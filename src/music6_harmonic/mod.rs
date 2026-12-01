//! 「市场之歌」分支 6：节奏谐波频谱、高阶三连拍动机词袋与乐章演化算子（`music6_harmonic`，31,706 列）。
//! 由极限无损压速版 `sandbox_music_rhythm/branch6_motif_harmonic` 逐位无损迁入正式库。
//!
//! 架构与数据边界：
//! - 仅读取当日 `date` 的双端完整白名单股票（`transaction ∩ market_data`）Level2 逐笔与盘口快照；
//! - 底层字节流统一走 `crate::fast_csv_reader::{with_transaction_csv_bytes, with_market_csv_bytes, transaction_csv_file_size}`；
//! - 股票白名单列举、内嵌曲库 V2 与申万一级行业（2015–最新全历史 `SzBa/industry.h5`）统一走 `crate::music_common`；
//! - 乐章/小节演化与全对共变相关性统一复用 `crate::features_core`；
//! - 直接复用当前 rayon 线程池（LPT 动态负载均衡 + `MaybeUninit<f32>` 大页并行预缺页零拷贝输出），无全局池/内存副作用。

mod compute;
mod corpus;
mod cross_section;
mod fast_stream;
mod fft;
mod schema;

use compute::{compute_stock_into_uninit, WorkerScratch};
use corpus::CorpusV2;
use cross_section::{build_amount_quintiles, fill_cs_in_place_uninit};
use fft::FftBank;
use pyo3::prelude::*;
use rayon::prelude::*;
use schema::Schema;
use std::collections::HashSet;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// 总输出列数（24,458 基础因子 + 3 × 2,416 截面标准化 = 31,706 列）
pub const N_FACTORS: usize = 31_706;

struct StaticAssets {
    corpus: CorpusV2,
    bank: FftBank,
    schema: Schema,
}

fn static_assets() -> &'static StaticAssets {
    static ASSETS: OnceLock<StaticAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let corpus = corpus::parse_corpus_v2_str(crate::music_common::CORPUS_V2_JSON)
            .expect("embedded CORPUS_V2_JSON must be valid");
        let bank = FftBank::new();
        let schema = Schema::build(&corpus);
        assert_eq!(
            schema.n_total,
            schema.n_base + 3 * schema.n_cs_src,
            "music6_harmonic schema invariant failed"
        );
        assert_eq!(
            schema.n_total, N_FACTORS,
            "music6_harmonic schema.n_total ({}) != N_FACTORS ({N_FACTORS})",
            schema.n_total
        );
        StaticAssets {
            corpus,
            bank,
            schema,
        }
    })
}

/// 全部因子列名（31,706 列，顺序与沙箱优化版 100% 一致）
pub fn music6_harmonic_names() -> Vec<String> {
    static_assets().schema.names.clone()
}

/// 列出当日白名单内同时存在逐笔与盘口原始文件的股票代码（严格升序）。
fn list_dual_codes(date: i64) -> std::io::Result<Vec<String>> {
    let tx_codes = crate::music_common::list_codes_tx(date)?;
    let mk_codes = crate::music_common::list_codes_mk(date)?;
    let mk_set: HashSet<&str> = mk_codes.iter().map(|s| s.as_str()).collect();
    let codes: Vec<String> = tx_codes
        .into_iter()
        .filter(|c| mk_set.contains(c.as_str()))
        .collect();
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单下双端完整股票交集为空"
        )));
    }
    Ok(codes)
}

#[derive(Clone, Copy)]
struct RawUninitPtr(*mut MaybeUninit<f32>);
unsafe impl Send for RawUninitPtr {}
unsafe impl Sync for RawUninitPtr {}
impl RawUninitPtr {
    #[inline(always)]
    fn as_ptr(&self) -> *mut MaybeUninit<f32> {
        self.0
    }
}

#[derive(Clone, Copy)]
struct RawF64Ptr(*mut f64);
unsafe impl Send for RawF64Ptr {}
unsafe impl Sync for RawF64Ptr {}
impl RawF64Ptr {
    #[inline(always)]
    fn as_ptr(&self) -> *mut f64 {
        self.0
    }
}

/// 确定性 LPT（最长耗时优先）任务排序：按逐笔字节大小降序，同大按原股序升序打破平局。
fn build_lpt_order(date: i64, codes: &[String]) -> Vec<usize> {
    let n = codes.len();
    if n < 64 {
        return (0..n).collect();
    }
    let mut pairs: Vec<(u64, usize)> = codes
        .par_iter()
        .enumerate()
        .map(|(idx, code)| (crate::fast_csv_reader::transaction_csv_file_size(code, date), idx))
        .collect();
    pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    pairs.into_iter().map(|(_, idx)| idx).collect()
}

/// 分配未初始化输出矩阵，在 Linux 下对当前 VMA 建议透明大页并并行预缺页，消除写回与截面阶段的缺页争用。
fn alloc_huge_prefaulted_uninit(total_elems: usize) -> Vec<MaybeUninit<f32>> {
    let mut flat_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total_elems);
    // SAFETY: MaybeUninit<f32> 无有效性不变式。
    unsafe {
        flat_uninit.set_len(total_elems);
    }
    if total_elems == 0 {
        return flat_uninit;
    }

    #[cfg(target_os = "linux")]
    {
        let raw_addr = flat_uninit.as_mut_ptr() as usize;
        let byte_len = total_elems * std::mem::size_of::<MaybeUninit<f32>>();
        if byte_len >= 4096 {
            let aligned_addr = (raw_addr + 4095) & !4095;
            let skip = aligned_addr - raw_addr;
            if byte_len > skip {
                unsafe {
                    let _ = libc::madvise(
                        aligned_addr as *mut libc::c_void,
                        byte_len - skip,
                        libc::MADV_HUGEPAGE,
                    );
                }
            }
        }
    }

    flat_uninit.par_chunks_mut(524_288).for_each(|chunk| {
        let mut i = 0usize;
        while i < chunk.len() {
            chunk[i].write(0.0f32);
            i += 1024;
        }
    });

    flat_uninit
}

/// 核心唯一真相源：单日全市场横截面计算（直接复用当前 rayon 线程池并行）。
/// 返回 `(codes, vals)`，`codes` 严格升序，`vals` 为行优先展平矩阵（长度恒等于 `codes.len() * N_FACTORS`）。
pub fn compute_music6_harmonic_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes = list_dual_codes(date)?;
    let ind_map = crate::music_common::load_industry_map_for_date(date)?;
    let assets = static_assets();

    let n_codes = codes.len();
    let n_base = assets.schema.n_base;
    let n_total = assets.schema.n_total;
    debug_assert_eq!(n_total, N_FACTORS);

    let industries: Vec<u8> = codes
        .iter()
        .map(|c| ind_map.get(c).copied().unwrap_or(0))
        .collect();

    let mut flat_uninit = alloc_huge_prefaulted_uninit(n_codes * n_total);
    let order = build_lpt_order(date, &codes);
    let mut turnovers = vec![0.0f64; n_codes];

    if n_codes > 0 {
        let next_job = AtomicUsize::new(0);
        let flat_ptr = RawUninitPtr(flat_uninit.as_mut_ptr());
        let tov_ptr = RawF64Ptr(turnovers.as_mut_ptr());
        let codes_ref = &codes;
        let order_ref = &order;
        let corpus_ref = &assets.corpus;
        let bank_ref = &assets.bank;

        rayon::broadcast(|_| {
            let mut sc = WorkerScratch::new();
            loop {
                let job = next_job.fetch_add(1, Ordering::Relaxed);
                if job >= n_codes {
                    break;
                }
                let orig_idx = order_ref[job];
                // SAFETY: `order_ref` 是 `0..n_codes` 的双射排列且每个 `job` 仅由唯一线程领取，
                // 因此各线程写入的 `row_base` 与 `turnovers[orig_idx]` 严格互不相交。
                let row_base = unsafe {
                    std::slice::from_raw_parts_mut(flat_ptr.as_ptr().add(orig_idx * n_total), n_base)
                };
                let tov = compute_stock_into_uninit(
                    &codes_ref[orig_idx],
                    date,
                    corpus_ref,
                    bank_ref,
                    row_base,
                    &mut sc,
                );
                unsafe {
                    *tov_ptr.as_ptr().add(orig_idx) = tov;
                }
            }
        });

        let amt_quintiles = build_amount_quintiles(&turnovers);
        // SAFETY: 所有 `n_codes` 行的 `[0..n_base)` 均已初始化；本调用完整写入所有 `[n_base..n_total)`。
        unsafe {
            fill_cs_in_place_uninit(
                &mut flat_uninit,
                n_codes,
                n_base,
                n_total,
                &assets.schema.cs_source_indices,
                &industries,
                &amt_quintiles,
            );
        }
    }

    // SAFETY: 全部 `n_codes * n_total` 个元素均已完整初始化。
    let vals_flat: Vec<f32> = unsafe {
        let mut md = ManuallyDrop::new(flat_uninit);
        Vec::from_raw_parts(md.as_mut_ptr() as *mut f32, md.len(), md.capacity())
    };
    debug_assert_eq!(vals_flat.len(), codes.len() * N_FACTORS);

    Ok((codes, vals_flat))
}

/// 单日全市场调试入口（50 线程）：返回 `(股票代码, 行优先展平因子值)`，每股 `N_FACTORS = 31,706` 列。
#[pyfunction]
pub fn py_music6_harmonic(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_music6_harmonic_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_music6_harmonic_names() -> Vec<String> {
    music6_harmonic_names()
}
