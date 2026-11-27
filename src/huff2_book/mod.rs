//! 霍夫曼系列二：十档盘口“空间家谱树”（22 格挂单座次与拓扑翻车系列，39,402 列）。
//! 由极限压速版沙箱 `sandbox_huff2_book` 无损同步（纯计算核与因子值同沙箱一致）。
//!
//! 数据依赖与架构约束：
//!   - 当日全市场 Level2 十档盘口（`market_data`，底层逐行流式读取与 LPT 大小查询唯一走 `crate::fast_csv_reader::{with_market_csv_lines, market_csv_file_size}`）；
//!   - 日频流通市值 `DailyDerived/S_DQ_MV.h5`（当日或近 5 个交易日最近非空值，经由 `crate::genedp_common::vars_file`）；
//!   - 股票白名单与 Level2 根目录经由 `crate::data_paths::basic_info_path("symbol_map.csv")` 与 `crate::genedp_common::{level2_root_string, stock_codes_whitelisted}`；
//!   - 不依赖前一日 Level2 数据，不含撤单（`cxl`）列；
//!   - 复用当前 rayon 线程池（不自建 `ThreadPoolBuilder`），零常驻 worker TLS 大内存，无全局 `mallopt`，全函数单帧栈占用 < 64 KB。

pub mod huff_engine;
mod market_stream;
pub mod reader;
mod stock_kernel;

use hdf5_metno as hdf5;
use huff_engine::{
    build_base_names, build_seq_specs, expand_all_cs_names, BenchTrees, CompactFrame, N_BASE,
    N_PARAMS,
};
use market_stream::{stream_stock_into_slab, Pass1Scratch};
use ndarray::{s, Array2};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use stock_kernel::{compute_stock_all, SeqMeta, StockWorkspace};

/// 全部因子列数：13,134 个基础特征 × 3 种横截面口径（raw / zscore / cs_res）= 39,402。
pub const N_FACTORS: usize = 39_402;
const _: () = assert!(N_BASE * 3 == N_FACTORS);

/// 严格按白名单（`symbol_map.csv`）列出当日 `market_data` 目录下存在的 A 股代码（升序）。
fn list_codes(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "当日 ({date}) 在 {root}/{date}/market_data 下无任何白名单股票文件"
        )));
    }
    Ok(codes)
}

/// 从日频变量目录 `DailyDerived/S_DQ_MV.h5` 读取当日（或近 5 个交易日最近非空）流通市值。
fn load_daily_flow_mv(date: i64) -> std::io::Result<BTreeMap<String, f64>> {
    let cal_path = crate::genedp_common::vars_file("DailyDerived/calendar_map.csv");
    let sym_path = crate::genedp_common::vars_file("DailyDerived/symbol_map.csv");
    let h5_path = crate::genedp_common::vars_file("DailyDerived/S_DQ_MV.h5");

    let cal_str = std::fs::read_to_string(&cal_path)
        .map_err(|e| crate::genedp_common::invalid(format!("读取日历失败 {cal_path}: {e}")))?;
    let sym_str = std::fs::read_to_string(&sym_path)
        .map_err(|e| crate::genedp_common::invalid(format!("读取股票映射失败 {sym_path}: {e}")))?;

    let dates: Vec<i32> = cal_str
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i32>().ok())
        .collect();
    if dates.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日历表为空: {cal_path}"
        )));
    }
    let target_d = date as i32;
    let pp = dates.partition_point(|&d| d <= target_d);
    if pp == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "{h5_path} 没有 {date} 及以前的交易日"
        )));
    }
    let r_end = pp;
    let r_start = r_end.saturating_sub(6);

    let mut sym_pos = Vec::new();
    let mut max_pos = 0usize;
    for line in sym_str.lines().skip(1) {
        let mut it = line.trim().split(',');
        if let (Some(sym), Some(pos_s)) = (it.next(), it.next()) {
            if let Ok(pos) = pos_s.trim().parse::<usize>() {
                if pos + 1 > max_pos {
                    max_pos = pos + 1;
                }
                sym_pos.push((format!("{:0>6}", sym.trim()), pos));
            }
        }
    }
    if max_pos == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "股票映射表为空: {sym_path}"
        )));
    }

    let file = hdf5::File::open(&h5_path).map_err(|e| {
        crate::genedp_common::invalid(format!("打开流通市值 H5 失败 {h5_path}: {e}"))
    })?;
    let ds = file.dataset("data").map_err(|e| {
        crate::genedp_common::invalid(format!("读取 dataset data 失败 {h5_path}: {e}"))
    })?;
    let shape = ds.shape();
    let col_end = if shape.len() >= 2 {
        max_pos.min(shape[1])
    } else {
        return Err(crate::genedp_common::invalid(format!(
            "流通市值 H5 维度异常 {h5_path}: {shape:?}"
        )));
    };
    if col_end == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "流通市值 H5 列数为 0: {h5_path}"
        )));
    }
    let slice: Array2<f64> = ds
        .read_slice_2d(s![r_start..r_end, 0..col_end])
        .map_err(|e| {
            crate::genedp_common::invalid(format!("读取流通市值切片失败 {h5_path}: {e}"))
        })?;
    let n_rows = slice.nrows();
    let mut out = BTreeMap::new();
    for (code, pos) in sym_pos {
        if pos >= col_end {
            continue;
        }
        // 从最近一日往前找有效流通市值
        for step in 0..n_rows {
            let r = n_rows - 1 - step;
            let v = slice[[r, pos]];
            if v.is_finite() && v > 0.0 {
                out.insert(code, v);
                break;
            }
        }
    }
    Ok(out)
}

/// 5x5 对称正定/岭正则线性方程组高斯主元消去求解器
#[inline]
fn solve_linear_5x5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for k in 0..5 {
        let mut piv = k;
        let mut max_abs = a[k][k].abs();
        for i in (k + 1)..5 {
            let v = a[i][k].abs();
            if v > max_abs {
                max_abs = v;
                piv = i;
            }
        }
        if max_abs < 1e-18 {
            return None;
        }
        if piv != k {
            a.swap(piv, k);
            b.swap(piv, k);
        }
        let inv_piv = 1.0 / a[k][k];
        for i in (k + 1)..5 {
            let factor = a[i][k] * inv_piv;
            a[i][k] = 0.0;
            for j in (k + 1)..5 {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = [0.0f64; 5];
    for step in 0..5 {
        let i = 4 - step;
        let mut s = b[i];
        for j in (i + 1)..5 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

/// 横截面标准化与双条件回归残差（`[1, zp, zp^2, zm, zp*zm]`）2 阶段并行计算：
/// - Stage 1：64 行连续条带并行预缺页 `full_mat` + 拷贝 `raw` + 初始化 `zscore`/`cs_res` 为 `NaN`
/// - Stage 2：32 列 L2 友好分块并行计算 `zscore`/`cs_res`（全样本 `xtx_full` 预计算，原位复用局部列缓冲）并散写到已缺页 `full_mat`
#[inline(never)]
fn compute_cross_section_transforms(
    base_row_major: &[f32],
    n_stocks: usize,
    n_base: usize,
    mean_prcs: &[f64],
    ln_mvs: &[f64],
) -> Vec<f32> {
    let z_standardize = |arr: &[f64]| -> Vec<f64> {
        let mut s = 0.0f64;
        let mut n = 0usize;
        for &v in arr {
            if v.is_finite() {
                s += v;
                n += 1;
            }
        }
        let m = if n > 0 { s / (n as f64) } else { 0.0 };
        let mut v2 = 0.0f64;
        for &v in arr {
            if v.is_finite() {
                let d = v - m;
                v2 += d * d;
            }
        }
        let sd = if n > 1 {
            (v2 / ((n - 1) as f64)).sqrt().max(1e-9)
        } else {
            1.0
        };
        arr.iter()
            .map(|&v| {
                if v.is_finite() {
                    ((v - m) / sd).clamp(-4.0, 4.0)
                } else {
                    0.0
                }
            })
            .collect()
    };

    let ln_prcs: Vec<f64> = mean_prcs.iter().map(|&p| p.max(0.05).ln()).collect();
    let zp = z_standardize(&ln_prcs);
    let zm = z_standardize(ln_mvs);

    let mut x1 = vec![0.0f64; n_stocks];
    let mut x2 = vec![0.0f64; n_stocks];
    let mut x3 = vec![0.0f64; n_stocks];
    let mut x4 = vec![0.0f64; n_stocks];
    let mut xtx_full = [[0.0f64; 5]; 5];
    for i in 0..n_stocks {
        let p = zp[i];
        let m = zm[i];
        let p2 = p * p;
        let pm = p * m;
        x1[i] = p;
        x2[i] = p2;
        x3[i] = m;
        x4[i] = pm;
        let xi = [1.0, p, p2, m, pm];
        for a in 0..5 {
            for b in a..5 {
                xtx_full[a][b] += xi[a] * xi[b];
            }
        }
    }
    for a in 0..5 {
        xtx_full[a][a] += 1e-6;
        for b in 0..a {
            xtx_full[a][b] = xtx_full[b][a];
        }
    }

    let n_total = n_base * 3;
    let total_len = n_stocks * n_total;
    let mut full_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(total_len);
    // SAFETY: `MaybeUninit<f32>` 无初始化不变式；Stage 1 完整初始化全部 `total_len` 元素。
    unsafe {
        full_uninit.set_len(total_len);
    }

    // Stage 1: 并行 64 行条带拷贝 raw + 预缺页初始化 zscore/cs_res（每线程独占连续 4 KB 页，零 mmap_lock 争抢）
    const ROW_BLK: usize = 64;
    full_uninit
        .par_chunks_mut(ROW_BLK * n_total)
        .enumerate()
        .for_each(|(rbi, out_chunk)| {
            let i0 = rbi * ROW_BLK;
            let rh = out_chunk.len() / n_total;
            for r in 0..rh {
                let i = i0 + r;
                let row = &mut out_chunk[r * n_total..(r + 1) * n_total];
                let src = &base_row_major[i * n_base..(i + 1) * n_base];
                // SAFETY: `MaybeUninit<f32>` 与 `f32` 同布局，且 `src` 与 `row` 不重叠。
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        row.as_mut_ptr() as *mut f32,
                        n_base,
                    );
                }
                row[n_base..n_total].fill(MaybeUninit::new(f32::NAN));
            }
        });

    let ptr = full_uninit.as_mut_ptr() as *mut f32;
    let len = full_uninit.len();
    let cap = full_uninit.capacity();
    std::mem::forget(full_uninit);
    // SAFETY: Stage 1 已完整初始化全部 `0..total_len` 元素。
    let mut full_mat: Vec<f32> = unsafe { Vec::from_raw_parts(ptr, len, cap) };

    // Stage 2: 32 列 L2 友好分块并行计算 zscore 与 cs_res 并写回已缺页 full_mat
    const TILE_C: usize = 32;
    let n_tiles = (n_base + TILE_C - 1) / TILE_C;
    let full_ptr = full_mat.as_mut_ptr() as usize;

    (0..n_tiles).into_par_iter().for_each_init(
        || {
            (
                vec![0.0f32; TILE_C * n_stocks],
                vec![f32::NAN; TILE_C * n_stocks],
            )
        },
        |(z_buf, r_buf), tile_idx| {
            let j0 = tile_idx * TILE_C;
            let tw = (n_base - j0).min(TILE_C);

            // 1) 从行主序 base_row_major 聚拢当前 32 列到 L2 局部列主序缓冲 z_buf
            for i in 0..n_stocks {
                let src = &base_row_major[i * n_base + j0..i * n_base + j0 + tw];
                for k in 0..tw {
                    z_buf[k * n_stocks + i] = src[k];
                }
            }

            // 2) 逐列原地计算 zscore (覆写 z_buf) 与 cs_res (写入 r_buf)
            for k in 0..tw {
                let z_col = &mut z_buf[k * n_stocks..(k + 1) * n_stocks];
                let r_col = &mut r_buf[k * n_stocks..(k + 1) * n_stocks];

                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for &v in z_col.iter() {
                    if v.is_finite() {
                        sum += v as f64;
                        cnt += 1;
                    }
                }
                if cnt < 5 {
                    z_col.fill(f32::NAN);
                    r_col.fill(f32::NAN);
                    continue;
                }
                let mean = sum / (cnt as f64);
                let mut s2 = 0.0f64;
                if cnt == n_stocks {
                    for &v in z_col.iter() {
                        let d = (v as f64) - mean;
                        s2 += d * d;
                    }
                } else {
                    for &v in z_col.iter() {
                        if v.is_finite() {
                            let d = (v as f64) - mean;
                            s2 += d * d;
                        }
                    }
                }
                let sd = (s2 / ((cnt - 1) as f64)).sqrt();
                if sd < 1e-12 {
                    z_col.fill(f32::NAN);
                    r_col.fill(f32::NAN);
                    continue;
                }
                let inv_sd = 1.0 / sd;

                if cnt == n_stocks {
                    for i in 0..n_stocks {
                        z_col[i] = (((z_col[i] as f64) - mean) * inv_sd) as f32;
                    }
                } else {
                    for i in 0..n_stocks {
                        let v = z_col[i];
                        z_col[i] = if v.is_finite() {
                            (((v as f64) - mean) * inv_sd) as f32
                        } else {
                            f32::NAN
                        };
                    }
                }

                if cnt < 20 {
                    r_col.fill(f32::NAN);
                    continue;
                }

                let mut xty = [0.0f64; 5];
                let xtx = if cnt == n_stocks {
                    for i in 0..n_stocks {
                        let y_fit = (z_col[i] as f64).clamp(-6.0, 6.0);
                        xty[0] += y_fit;
                        xty[1] += x1[i] * y_fit;
                        xty[2] += x2[i] * y_fit;
                        xty[3] += x3[i] * y_fit;
                        xty[4] += x4[i] * y_fit;
                    }
                    xtx_full
                } else {
                    let mut m = [[0.0f64; 5]; 5];
                    for i in 0..n_stocks {
                        let zv = z_col[i];
                        if zv.is_finite() {
                            let y_fit = (zv as f64).clamp(-6.0, 6.0);
                            let xi = [1.0, x1[i], x2[i], x3[i], x4[i]];
                            for a in 0..5 {
                                xty[a] += xi[a] * y_fit;
                                for b in a..5 {
                                    m[a][b] += xi[a] * xi[b];
                                }
                            }
                        }
                    }
                    for a in 0..5 {
                        m[a][a] += 1e-6;
                        for b in 0..a {
                            m[a][b] = m[b][a];
                        }
                    }
                    m
                };

                if let Some(beta) = solve_linear_5x5(xtx, xty) {
                    let mut r_sum = 0.0f64;
                    if cnt == n_stocks {
                        for i in 0..n_stocks {
                            let pred = beta[0]
                                + beta[1] * x1[i]
                                + beta[2] * x2[i]
                                + beta[3] * x3[i]
                                + beta[4] * x4[i];
                            let res = (z_col[i] as f64) - pred;
                            r_col[i] = res as f32;
                            r_sum += res;
                        }
                        let r_mean = r_sum / (cnt as f64);
                        let mut r_s2 = 0.0f64;
                        for i in 0..n_stocks {
                            let d = (r_col[i] as f64) - r_mean;
                            r_s2 += d * d;
                        }
                        let r_sd = (r_s2 / ((cnt - 1) as f64)).sqrt();
                        if r_sd > 1e-12 {
                            let inv_rsd = 1.0 / r_sd;
                            for i in 0..n_stocks {
                                r_col[i] = (((r_col[i] as f64) - r_mean) * inv_rsd) as f32;
                            }
                        } else {
                            r_col.fill(f32::NAN);
                        }
                    } else {
                        for i in 0..n_stocks {
                            let zv = z_col[i];
                            if zv.is_finite() {
                                let pred = beta[0]
                                    + beta[1] * x1[i]
                                    + beta[2] * x2[i]
                                    + beta[3] * x3[i]
                                    + beta[4] * x4[i];
                                let res = (zv as f64) - pred;
                                r_col[i] = res as f32;
                                r_sum += res;
                            } else {
                                r_col[i] = f32::NAN;
                            }
                        }
                        let r_mean = r_sum / (cnt as f64);
                        let mut r_s2 = 0.0f64;
                        for i in 0..n_stocks {
                            let rv = r_col[i];
                            if rv.is_finite() {
                                let d = (rv as f64) - r_mean;
                                r_s2 += d * d;
                            }
                        }
                        let r_sd = (r_s2 / ((cnt - 1) as f64)).sqrt();
                        if r_sd > 1e-12 {
                            let inv_rsd = 1.0 / r_sd;
                            for i in 0..n_stocks {
                                let rv = r_col[i];
                                if rv.is_finite() {
                                    r_col[i] = (((rv as f64) - r_mean) * inv_rsd) as f32;
                                }
                            }
                        } else {
                            r_col.fill(f32::NAN);
                        }
                    }
                } else {
                    r_col.fill(f32::NAN);
                }
            }

            // 3) 连续 128 字节（2 缓存行）写回已缺页 full_mat（各 tile_idx 列区间严格互斥）
            let dst_base = full_ptr as *mut f32;
            for i in 0..n_stocks {
                let row_off = i * n_total;
                unsafe {
                    let dz = dst_base.add(row_off + n_base + j0);
                    let dr = dst_base.add(row_off + 2 * n_base + j0);
                    for k in 0..tw {
                        *dz.add(k) = z_buf[k * n_stocks + i];
                        *dr.add(k) = r_buf[k * n_stocks + i];
                    }
                }
            }
        },
    );

    full_mat
}

/// 全部因子列名（39,402 列）：13,134 基础特征 → `__zscore` → `__cs_res`（顺序与沙箱 100% 一致）。
pub fn huff2_book_names() -> Vec<String> {
    let specs = build_seq_specs();
    let base_names = build_base_names(&specs);
    debug_assert_eq!(base_names.len(), N_BASE);
    let names = expand_all_cs_names(&base_names);
    debug_assert_eq!(names.len(), N_FACTORS);
    names
}

/// 核心唯一真相源：流式读当日全市场白名单十档盘口（连续 Slab 竞技场）→ 公用标准盘口树 →
/// 融合单树 13,134 基础特征 → 顺序释放帧 Slab → 2 阶段横截面标准化与股价/市值双条件残差。
/// 返回 `(codes, vals)`，其中 `vals` 为行优先展平的 `Vec<f32>`，长度恒等于 `codes.len() * N_FACTORS`。
/// 直接复用当前 rayon 线程池（适配任意 `n_threads >= 1`）。
pub fn compute_huff2_book_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let codes_for_day = list_codes(date)?;
    let mv_map = load_daily_flow_mv(date)?;

    // Pass 1: 统一入口 LPT 文件大小降序动态调度 + 256 KiB 流式零拷贝解析 + 连续 Slab 竞技场
    let n_tasks = codes_for_day.len();
    let file_sizes: Vec<u64> = codes_for_day
        .par_iter()
        .map(|code| crate::fast_csv_reader::market_csv_file_size(code, date))
        .collect();
    let total_csv_bytes: u64 = file_sizes.iter().copied().sum();
    let mut lpt_order: Vec<usize> = (0..n_tasks).collect();
    lpt_order.sort_unstable_by(|&a, &b| file_sizes[b].cmp(&file_sizes[a]).then_with(|| a.cmp(&b)));

    let n_threads = rayon::current_num_threads().max(1);
    let n_p1_workers = n_threads.min(n_tasks);
    let est_frames_per_worker =
        ((total_csv_bytes as usize) / 380 / n_p1_workers.max(1)).max(8192);
    let next_task = AtomicUsize::new(0);

    #[derive(Clone, Copy)]
    struct FrameSpan {
        slab_idx: u32,
        start: u32,
        len: u32,
    }

    let worker_outs: Vec<(
        Vec<CompactFrame>,
        Vec<(usize, FrameSpan, f64, [[f64; 22]; N_PARAMS])>,
    )> = (0..n_p1_workers)
        .into_par_iter()
        .map(|tid| {
            let mut slab = Vec::with_capacity(est_frames_per_worker);
            let mut meta = Vec::with_capacity(n_tasks / n_p1_workers.max(1) + 16);
            let mut scratch = Pass1Scratch::new();
            loop {
                let q = next_task.fetch_add(1, Ordering::Relaxed);
                if q >= n_tasks {
                    break;
                }
                let orig_idx = lpt_order[q];
                let code = &codes_for_day[orig_idx];
                if let Ok(Some(r)) = stream_stock_into_slab(code, date, &mut slab, &mut scratch) {
                    meta.push((
                        orig_idx,
                        FrameSpan {
                            slab_idx: tid as u32,
                            start: r.start_idx as u32,
                            len: r.len as u32,
                        },
                        r.mean_prc,
                        r.avg_share,
                    ));
                }
            }
            (slab, meta)
        })
        .collect();

    let mut frame_slabs: Vec<Vec<CompactFrame>> = Vec::with_capacity(n_p1_workers);
    let mut slot_meta: Vec<Option<(FrameSpan, f64, [[f64; 22]; N_PARAMS])>> = vec![None; n_tasks];
    for (slab, meta) in worker_outs {
        frame_slabs.push(slab);
        for (orig_idx, span, mp, sh) in meta {
            slot_meta[orig_idx] = Some((span, mp, sh));
        }
    }

    let mut valid_codes = Vec::with_capacity(n_tasks);
    let mut stock_spans = Vec::with_capacity(n_tasks);
    let mut mean_prcs = Vec::with_capacity(n_tasks);
    let mut stock_shares = Vec::with_capacity(n_tasks);

    for (orig_idx, item) in slot_meta.into_iter().enumerate() {
        if let Some((span, mp, sh)) = item {
            valid_codes.push(codes_for_day[orig_idx].clone());
            stock_spans.push(span);
            mean_prcs.push(mp);
            stock_shares.push(sh);
        }
    }
    let n_valid = valid_codes.len();
    if n_valid == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "当日 ({date}) 有效盘口股票数为 0"
        )));
    }

    // 对齐流通市值 ln(MV)，极少数当日新股缺失用横截面中位数对数市值稳健兜底
    let mut raw_ln_mvs = vec![f64::NAN; n_valid];
    let mut finite_mvs = Vec::with_capacity(n_valid);
    for (i, c) in valid_codes.iter().enumerate() {
        if let Some(&mv) = mv_map.get(c) {
            let lmv = mv.ln();
            raw_ln_mvs[i] = lmv;
            finite_mvs.push(lmv);
        }
    }
    finite_mvs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_ln_mv = if finite_mvs.is_empty() {
        15.0
    } else {
        finite_mvs[finite_mvs.len() / 2]
    };
    for v in raw_ln_mvs.iter_mut() {
        if !v.is_finite() {
            *v = med_ln_mv;
        }
    }

    // Step 2: 汇总全市场 / 3 个绝对价位带 / 10 个股价分位组平均 22 格份额，堆上构建公用标准盘口树
    let mut sorted_prcs = mean_prcs.clone();
    sorted_prcs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut decile_cuts = [0.0f64; 9];
    for k in 0..9 {
        let pos = ((k + 1) * (n_valid - 1)) / 10;
        decile_cuts[k] = sorted_prcs[pos];
    }

    let mut mkt_sh = [[0.0f64; 22]; N_PARAMS];
    let mut band_sh = [[[0.0f64; 22]; N_PARAMS]; 3];
    let mut band_cnt = [0usize; 3];
    let mut dec_sh = [[[0.0f64; 22]; N_PARAMS]; 10];
    let mut dec_cnt = [0usize; 10];

    for i in 0..n_valid {
        let b = BenchTrees::band_of(mean_prcs[i]);
        let mut d = 0usize;
        for k in 0..9 {
            if mean_prcs[i] > decile_cuts[k] {
                d = k + 1;
            } else {
                break;
            }
        }
        band_cnt[b] += 1;
        dec_cnt[d] += 1;
        for p in 0..N_PARAMS {
            for s_idx in 0..22 {
                let val = stock_shares[i][p][s_idx];
                mkt_sh[p][s_idx] += val;
                band_sh[b][p][s_idx] += val;
                dec_sh[d][p][s_idx] += val;
            }
        }
    }
    drop(stock_shares);

    let bench = BenchTrees::build_boxed(
        &mkt_sh,
        &band_sh,
        &band_cnt,
        &dec_sh,
        &dec_cnt,
        decile_cuts,
    );

    // Step 3: Pass 2 动态 LPT（按帧数降序）直写 pre-allocated base_row_major
    // 每 worker 局部堆装箱 `Box<StockWorkspace>` 复用，Pass 2 结束自动释放（零常驻 worker TLS）
    let specs = build_seq_specs();
    let seq_meta = SeqMeta::from_specs(&specs);
    let mut p2_order: Vec<usize> = (0..n_valid).collect();
    p2_order.sort_unstable_by(|&a, &b| {
        stock_spans[b]
            .len
            .cmp(&stock_spans[a].len)
            .then_with(|| a.cmp(&b))
    });

    let base_len = n_valid * N_BASE;
    let mut base_uninit: Vec<MaybeUninit<f32>> = Vec::with_capacity(base_len);
    // SAFETY: `MaybeUninit<f32>` 无初始化不变式；下方 Pass 2 对每个 `idx in 0..n_valid` 互斥精确写入全部 `N_BASE` 元素。
    unsafe {
        base_uninit.set_len(base_len);
    }
    let base_ptr_raw = base_uninit.as_mut_ptr() as usize;
    let n_p2_workers = n_threads.min(n_valid);
    let next_p2 = AtomicUsize::new(0);

    (0..n_p2_workers).into_par_iter().for_each(|_| {
        let mut ws = StockWorkspace::new_boxed();
        loop {
            let q = next_p2.fetch_add(1, Ordering::Relaxed);
            if q >= n_valid {
                break;
            }
            let idx = p2_order[q];
            let sp = stock_spans[idx];
            let s0 = sp.start as usize;
            let frames = &frame_slabs[sp.slab_idx as usize][s0..s0 + (sp.len as usize)];
            // SAFETY: 每个 `idx` 由原子计数器唯一分配给单个线程，各行切片严格互斥；`compute_stock_all` 断言写满全部 `N_BASE` 元素。
            let row_slice: &mut [f32] = unsafe {
                std::slice::from_raw_parts_mut(
                    (base_ptr_raw as *mut f32).add(idx * N_BASE),
                    N_BASE,
                )
            };
            compute_stock_all(frames, mean_prcs[idx], &bench, &seq_meta, &mut ws, row_slice);
        }
    });

    // 顺序释放全部帧 Slab 竞技场（避免多线程并发 `munmap` 争抢内核 `mmap_lock` 并立即降低峰值 RSS）
    drop(frame_slabs);

    let b_ptr = base_uninit.as_mut_ptr() as *mut f32;
    let b_len = base_uninit.len();
    let b_cap = base_uninit.capacity();
    std::mem::forget(base_uninit);
    // SAFETY: Pass 2 已对全部 `0..n_valid` 股票完整写入 `N_BASE` 个 `f32`。
    let base_row_major: Vec<f32> = unsafe { Vec::from_raw_parts(b_ptr, b_len, b_cap) };

    // Step 4: 2 阶段横截面标准化与同股价同流通市值双条件回归残差合成
    let full_mat = compute_cross_section_transforms(
        &base_row_major,
        n_valid,
        N_BASE,
        &mean_prcs,
        &raw_ln_mvs,
    );
    drop(base_row_major);

    debug_assert_eq!(full_mat.len(), n_valid * N_FACTORS);
    Ok((valid_codes, full_mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` 列。
#[pyfunction]
pub fn py_huff2_book(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_huff2_book_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_huff2_book_names() -> Vec<String> {
    huff2_book_names()
}
