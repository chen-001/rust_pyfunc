//! 基因动态规划 · 方向 07「多序列比对（MSA）」：行业/市场/市值/换手群体迭代 Profile 动态规划共识与保守区偏离。
//! 由沙箱 `sandbox_genedp_d07_msa` 极限压速版无损迁入（全市场每股 31,248 个独立因子，与沙箱 100% 逐位等价）。
//!
//! 架构与口径：
//! - 第 1 层（`stream_reader` + `letters`）：经 `crate::fast_csv_reader::with_transaction_csv_lines` /
//!   `with_market_csv_lines` 256 KiB 分块流式列裁剪解析逐笔成交、撤单与盘口快照，编码为
//!   3 时段（all / pm / tail）× 4 时钟（t15 / t30 / t60 / vol）× 6 字母表（dir / prc / siz / cxl / oid / bk）= 72 条流，
//!   采用全市场双日连续 `DaySeqsSlab` 预分配、开放寻址大单表及 t15→t30/t60 无损降采样复用；
//! - 第 2 层（`msa`）：5 群体剖面族（ind_eq / ind_vw / mkt_eq / cap_eq / turn_eq）两轮 16 路 AVX-512/AVX2
//!   跨股 SIMD 带状仿射空位 Profile DP 迭代精炼与 `UgPrecomp` 共享特征提取，双日 144 条流按 `L * band`
//!   降序联合并行调度；
//! - 第 3 层（`mod`）：第一层原始三时段（9,648 列）+ 第二层三时段差（9,648 列）+ 第三层组内百分比排名（2,304 列）
//!   + 第四层跨日变化 d1（9,648 列）= 31,248 列，按代码升序输出行主序展平 `Vec<f32>`；
//! - 撤单可用性红线：仅 `cxl` 字母表衍生的 5,208 列含 `cxl`（且均含 `_cxl_`），沪市 20211105 / 深市 20160104
//!   之前严格为 `NaN`，临界日 `d1_` 跨日差亦自然为 `NaN`；
//! - 历史依赖：严格依赖前一日（`t-1`）Level2 逐笔/盘口数据，2015 年最早有效计算起始日为 `20150106`；
//! - 统一数据治理：白名单与日频 HDF5 路径全走 `crate::data_paths` / `crate::genedp_common`，零硬编码路径、
//!   零全局 `mallopt`、TLS 超限自动缩容、2MB Worker 线程栈安全；支持进程内有界 1 日滚动内存缓存
//!   （`RUST_PYFUNC_DISABLE_GENEDP_CACHE=1` 可强制禁用）。

pub mod data_io;
pub mod letters;
pub mod msa;
pub mod stream_reader;

use data_io::{
    list_whitelisted_codes, list_whitelisted_codes_with_hash, load_day_groups, DayGroupMeta,
};
use letters::{
    build_stock_day_into, cxl_available_single, seq_len_of, std_band_of, DaySeqsSlab,
    StockDayMeta, StockDayScratch, ALPHA_NAMES, CLOCK_NAMES, N_ALPHAS, N_CLOCKS,
    N_STREAMS_PER_WIN, N_WINS, TOTAL_BAR_VOLS, TOTAL_SEQ_BYTES, WIN_NAMES,
};
use msa::{
    align_batch16_fill, extract_core_16_with_ug, extract_param_sub6_with_ug, precompute_ug,
    refine_group_profile_2rounds_fast, traceback_lane_ops, with_batch_work, Profile, UgPrecomp,
    BATCH_LANES, CORE_FEAT_NAMES, GRP_COH_NAMES, N_CORE_FEATS, N_FEATS_PER_STREAM,
    N_PARAM_FEATS_PER_IND, PARAM_SUB6_NAMES, PARAM_TAGS, PROF_NAMES, RANK_SUB8_IDX,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, OnceLock};
use stream_reader::{read_market_stream, read_trade_stream};

thread_local! {
    static TL_STOCK_SCRATCH: RefCell<StockDayScratch> = RefCell::new(StockDayScratch::default());
}

#[inline]
fn with_stock_scratch<R>(f: impl FnOnce(&mut StockDayScratch) -> R) -> R {
    TL_STOCK_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let res = f(&mut guard);
            guard.shrink_oversized();
            res
        } else {
            let mut tmp = StockDayScratch::default();
            f(&mut tmp)
        }
    })
}

const OPEN_STD: i32 = 3;
const EXT_STD: i32 = 1;
const OPEN_STRICT: i32 = 8;
const EXT_STRICT: i32 = 3;

/// 单时段因子数 = 24 条流 × 134 列 = 3,216 列
pub const PER_WIN_COLS: usize = N_STREAMS_PER_WIN * N_FEATS_PER_STREAM; // 3,216
/// 第一层（原始三时段） = 3 × 3,216 = 9,648 列
pub const LAYER1_RAW_COLS: usize = N_WINS * PER_WIN_COLS; // 9,648
/// 第二层（三时段差） = 3 × 3,216 = 9,648 列
pub const LAYER2_DIFF_COLS: usize = 3 * PER_WIN_COLS; // 9,648
/// 第三层（4 分组 × 8 核心个体特征的组内百分比排名） = 3 × 24 × 4 × 8 = 2,304 列
pub const LAYER3_RANK_COLS: usize = N_WINS * N_STREAMS_PER_WIN * 4 * RANK_SUB8_IDX.len(); // 2,304
/// 第四层（原始三时段全部因子的跨日变化 today - prev_day） = 9,648 列
pub const LAYER4_D1_COLS: usize = LAYER1_RAW_COLS; // 9,648
/// 全部输出独立因子总数 = 31,248 列
pub const N_FACTORS: usize =
    LAYER1_RAW_COLS + LAYER2_DIFF_COLS + LAYER3_RANK_COLS + LAYER4_D1_COLS;

const _: () = assert!(N_FACTORS == 31_248);

/// 返回全部 31,248 个因子名（长度恒等于 `N_FACTORS`，顺序与沙箱 100% 一致），并校验唯一性与 `cxl` 排他约定。
pub fn genedp_d07_msa_names() -> Vec<String> {
    let mut names = Vec::with_capacity(N_FACTORS);

    // 第一层：原始三时段 9,648 列
    for &win in &WIN_NAMES {
        for &clk in &CLOCK_NAMES {
            for &al in &ALPHA_NAMES {
                let pfx = format!("{win}_{clk}_{al}");
                // 1) 5 类群体剖面 × 16 个核心特征 = 80
                for &pf in &PROF_NAMES {
                    for &fnm in &CORE_FEAT_NAMES {
                        names.push(format!("{pfx}_{pf}_{fnm}"));
                    }
                }
                // 2) 2 类行业剖面（ind_eq, ind_vw）× 19 个多参数特征 = 38
                for &pf in &["ind_eq", "ind_vw"] {
                    for &ptag in &PARAM_TAGS {
                        for &fnm in &PARAM_SUB6_NAMES {
                            names.push(format!("{pfx}_{pf}_{ptag}_{fnm}"));
                        }
                    }
                    names.push(format!("{pfx}_{pf}_ls_cons40_diff"));
                }
                // 3) 4 类分组剖面（ind_eq, ind_vw, cap_eq, turn_eq）× 4 个群体自身凝聚度特征 = 16
                for &pf in &["ind_eq", "ind_vw", "cap_eq", "turn_eq"] {
                    for &gnm in &GRP_COH_NAMES {
                        names.push(format!("{pfx}_{pf}_{gnm}"));
                    }
                }
            }
        }
    }
    assert_eq!(names.len(), LAYER1_RAW_COLS);

    // 第二层：三时段差 9,648 列
    for dtag in ["pm_minus_all", "tail_minus_all", "tail_minus_pm"] {
        for c in 0..PER_WIN_COLS {
            let suffix = names[c].splitn(2, '_').nth(1).unwrap();
            names.push(format!("{dtag}_{suffix}"));
        }
    }
    assert_eq!(names.len(), LAYER1_RAW_COLS + LAYER2_DIFF_COLS);

    // 第三层：组内百分比排名 2,304 列
    let prof_rank_order = [(0usize, "ind_eq"), (1, "ind_vw"), (3, "cap_eq"), (4, "turn_eq")];
    for &win in &WIN_NAMES {
        for &clk in &CLOCK_NAMES {
            for &al in &ALPHA_NAMES {
                let pfx = format!("{win}_{clk}_{al}");
                for &(_, pf_name) in &prof_rank_order {
                    for &sub_i in &RANK_SUB8_IDX {
                        names.push(format!("{pfx}_{pf_name}_{}_grprank", CORE_FEAT_NAMES[sub_i]));
                    }
                }
            }
        }
    }
    assert_eq!(
        names.len(),
        LAYER1_RAW_COLS + LAYER2_DIFF_COLS + LAYER3_RANK_COLS
    );

    // 第四层：跨日变化 d1_ 9,648 列
    for c in 0..LAYER1_RAW_COLS {
        names.push(format!("d1_{}", names[c]));
    }
    assert_eq!(names.len(), N_FACTORS);

    // 严格核查：只有 cxl 字母表的列含 "cxl"，且全部列名严格唯一
    let mut cxl_cnt = 0usize;
    for nm in &names {
        if nm.contains("cxl") {
            assert!(
                nm.contains("_cxl_"),
                "发现非 cxl 字母表却意外含 cxl 子串的列名: {nm}"
            );
            cxl_cnt += 1;
        }
    }
    assert_eq!(cxl_cnt, N_FACTORS / N_ALPHAS);
    let uniq: BTreeSet<&str> = names.iter().map(|s| s.as_str()).collect();
    assert_eq!(uniq.len(), N_FACTORS, "存在重名因子列");
    names
}

/// 按行业成交额加权并做单股上限 25% 裁剪（迭代两次归一），防止单只超大权重股独占整个行业剖面。
fn build_capped_vw_members(indices: &[usize], amts: &[f64]) -> Vec<(usize, f64)> {
    let mut raw: Vec<(usize, f64)> = indices.iter().map(|&i| (i, amts[i].max(1.0))).collect();
    if raw.len() < 5 {
        return raw;
    }
    for _ in 0..2 {
        let tot: f64 = raw.iter().map(|x| x.1).sum();
        if tot <= 0.0 {
            break;
        }
        let cap = 0.25 * tot;
        for item in &mut raw {
            if item.1 > cap {
                item.1 = cap;
            }
        }
    }
    raw
}

/// 单组核心 16 特征 16 路 SIMD 批量提取（适用于 mkt_eq / cap_eq / turn_eq）。
#[allow(clippy::too_many_arguments)]
fn extract_group_core16_batch(
    indices: &[usize],
    seqs: &[Option<&[u8]>],
    slab: &DaySeqsSlab,
    wi: usize,
    ci: usize,
    p0: &Profile,
    p_star: &Profile,
    band: usize,
) -> Vec<(usize, [f32; N_CORE_FEATS])> {
    let l = p_star.len;
    let process_chunk = |ch: &[usize]| -> Vec<(usize, [f32; N_CORE_FEATS])> {
        let mut out = Vec::with_capacity(ch.len());
        with_batch_work(|bw| {
            let mut off = 0usize;
            while off < ch.len() {
                let cnt = (ch.len() - off).min(BATCH_LANES);
                let first_s = seqs[ch[off]].unwrap();
                let mut batch_seqs = [first_s; BATCH_LANES];
                for k in 0..cnt {
                    batch_seqs[k] = seqs[ch[off + k]].unwrap();
                }
                let scores = align_batch16_fill(&batch_seqs, p_star, OPEN_STD, EXT_STD, band, bw);
                for k in 0..cnt {
                    let idx = ch[off + k];
                    let s = batch_seqs[k];
                    let vols = slab.bar_vols_slice(idx, wi, ci);
                    let ug = precompute_ug(s, vols, p0);
                    traceback_lane_ops(k, l, band, bw);
                    let mut core = [f32::NAN; N_CORE_FEATS];
                    extract_core_16_with_ug(s, vols, &ug, p_star, scores[k], &bw.ops, &mut core);
                    out.push((idx, core));
                }
                off += cnt;
            }
        });
        out
    };

    const PAR_CHUNK: usize = 256;
    if indices.len() >= PAR_CHUNK * 2 {
        let chunks: Vec<Vec<(usize, [f32; N_CORE_FEATS])>> = indices
            .par_chunks(PAR_CHUNK)
            .map(process_chunk)
            .collect();
        let mut merged = Vec::with_capacity(indices.len());
        for c in chunks {
            merged.extend(c);
        }
        merged
    } else {
        process_chunk(indices)
    }
}

/// 行业分组（ind_eq / ind_vw）完整 16 路 SIMD 批量提取：1 次 core_16 + 3 组 param_sub6 + ls_diff，共享 precompute_ug。
#[allow(clippy::too_many_arguments)]
fn extract_ind_group_full_batch(
    indices: &[usize],
    seqs: &[Option<&[u8]>],
    slab: &DaySeqsSlab,
    wi: usize,
    ci: usize,
    p0: &Profile,
    p_star: &Profile,
    band_std: usize,
    band_narrow: usize,
    band_wide: usize,
) -> Vec<(usize, [f32; N_CORE_FEATS], [f32; N_PARAM_FEATS_PER_IND])> {
    let l = p_star.len;
    let param_specs = [
        (OPEN_STRICT, EXT_STRICT, band_std),
        (OPEN_STD, EXT_STD, band_narrow),
        (OPEN_STD, EXT_STD, band_wide),
    ];

    let process_chunk =
        |ch: &[usize]| -> Vec<(usize, [f32; N_CORE_FEATS], [f32; N_PARAM_FEATS_PER_IND])> {
            let mut out = Vec::with_capacity(ch.len());
            with_batch_work(|bw| {
                let mut off = 0usize;
                while off < ch.len() {
                    let cnt = (ch.len() - off).min(BATCH_LANES);
                    let first_s = seqs[ch[off]].unwrap();
                    let mut batch_seqs = [first_s; BATCH_LANES];
                    let mut ugs = [UgPrecomp {
                        ug_norm: 0.0,
                        ug_c40_dev: f64::NAN,
                        active_cnt: 0.0,
                        tot_vol: 0.0,
                    }; BATCH_LANES];
                    for k in 0..cnt {
                        let idx = ch[off + k];
                        let s = seqs[idx].unwrap();
                        batch_seqs[k] = s;
                        let vols = slab.bar_vols_slice(idx, wi, ci);
                        ugs[k] = precompute_ug(s, vols, p0);
                    }

                    // 1) 标准参数 core_16
                    let mut cores = [[f32::NAN; N_CORE_FEATS]; BATCH_LANES];
                    let sc_std =
                        align_batch16_fill(&batch_seqs, p_star, OPEN_STD, EXT_STD, band_std, bw);
                    for k in 0..cnt {
                        let idx = ch[off + k];
                        let vols = slab.bar_vols_slice(idx, wi, ci);
                        traceback_lane_ops(k, l, band_std, bw);
                        extract_core_16_with_ug(
                            batch_seqs[k],
                            vols,
                            &ugs[k],
                            p_star,
                            sc_std[k],
                            &bw.ops,
                            &mut cores[k],
                        );
                    }

                    // 2) 三组多参数 (strict, narrow, wide) 精简 sub6
                    let mut params = [[f32::NAN; N_PARAM_FEATS_PER_IND]; BATCH_LANES];
                    for (pk, &(op_p, ex_p, bd_p)) in param_specs.iter().enumerate() {
                        let sc_p = align_batch16_fill(&batch_seqs, p_star, op_p, ex_p, bd_p, bw);
                        let poff = pk * 6;
                        for k in 0..cnt {
                            traceback_lane_ops(k, l, bd_p, bw);
                            let mut sub6 = [f32::NAN; 6];
                            extract_param_sub6_with_ug(
                                batch_seqs[k],
                                &ugs[k],
                                p_star,
                                sc_p[k],
                                &bw.ops,
                                &mut sub6,
                            );
                            params[k][poff..poff + 6].copy_from_slice(&sub6);
                        }
                    }

                    for k in 0..cnt {
                        let loose_c40 = cores[k][1];
                        let strict_c40 = params[k][1];
                        params[k][18] = loose_c40 - strict_c40;
                        out.push((ch[off + k], cores[k], params[k]));
                    }
                    off += cnt;
                }
            });
            out
        };

    const PAR_CHUNK: usize = 128;
    if indices.len() >= PAR_CHUNK * 2 {
        let chunks: Vec<Vec<(usize, [f32; N_CORE_FEATS], [f32; N_PARAM_FEATS_PER_IND])>> = indices
            .par_chunks(PAR_CHUNK)
            .map(process_chunk)
            .collect();
        let mut merged = Vec::with_capacity(indices.len());
        for c in chunks {
            merged.extend(c);
        }
        merged
    } else {
        process_chunk(indices)
    }
}

/// 计算单条序列流（固定 `wi`, `ci`, `al`）在全市场 N 只股票上的 134 列因子（行主序 `nrow * 134`）。
fn compute_one_stream(
    wi: usize,
    ci: usize,
    al: usize,
    nrow: usize,
    slab: &DaySeqsSlab,
    groups: &DayGroupMeta,
) -> Vec<f32> {
    let l = seq_len_of(wi, ci);
    let band_std = std_band_of(wi, ci);
    let band_narrow = (band_std / 2).max(1);
    let band_wide = band_std * 2;

    // 零克隆引用每只股票在该流上的有效序列切片
    let seqs: Vec<Option<&[u8]>> = (0..nrow).map(|i| slab.seq_slice(i, wi, ci, al)).collect();
    let amts: Vec<f64> = (0..nrow)
        .map(|i| {
            if slab.metas[i].valid {
                slab.metas[i].win_amt[wi]
            } else {
                0.0
            }
        })
        .collect();

    // 按固定升序索引组建 5 套群体成员列表（100% 确定性）
    let mut ind_indices: Vec<Vec<usize>> = vec![Vec::new(); 31];
    let mut cap_indices: Vec<Vec<usize>> = vec![Vec::new(); 10];
    let mut turn_indices: Vec<Vec<usize>> = vec![Vec::new(); 10];
    let mut mkt_indices: Vec<usize> = Vec::with_capacity(nrow);
    let mut mkt_members: Vec<(usize, f64)> = Vec::with_capacity(nrow);

    for i in 0..nrow {
        if seqs[i].is_none() {
            continue;
        }
        mkt_indices.push(i);
        mkt_members.push((i, 1.0));
        let ig = groups.ind_grp[i];
        if (0..31).contains(&ig) {
            ind_indices[ig as usize].push(i);
        }
        let cg = groups.cap_grp[i];
        if (0..10).contains(&cg) {
            cap_indices[cg as usize].push(i);
        }
        let tg = groups.turn_grp[i];
        if (0..10).contains(&tg) {
            turn_indices[tg as usize].push(i);
        }
    }

    // 1. 全并行构建并两轮迭代精炼全部 5 个群体剖面族（16 路跨股 SIMD + 等权大组并行分块）
    let ((ind_eq_profs, ind_vw_profs), (mkt_prof, (cap_profs, turn_profs))) = rayon::join(
        || {
            rayon::join(
                || {
                    (0..31)
                        .into_par_iter()
                        .map(|g| {
                            let mem: Vec<(usize, f64)> =
                                ind_indices[g].iter().map(|&i| (i, 1.0)).collect();
                            refine_group_profile_2rounds_fast(
                                &mem, &seqs, l, OPEN_STD, EXT_STD, band_std, true,
                            )
                        })
                        .collect::<Vec<_>>()
                },
                || {
                    (0..31)
                        .into_par_iter()
                        .map(|g| {
                            let mem = build_capped_vw_members(&ind_indices[g], &amts);
                            // ind_vw 组内按严格升序串行累加浮点成交额权重，保证 100% 逐位一致
                            refine_group_profile_2rounds_fast(
                                &mem, &seqs, l, OPEN_STD, EXT_STD, band_std, false,
                            )
                        })
                        .collect::<Vec<_>>()
                },
            )
        },
        || {
            rayon::join(
                || {
                    refine_group_profile_2rounds_fast(
                        &mkt_members,
                        &seqs,
                        l,
                        OPEN_STD,
                        EXT_STD,
                        band_std,
                        true,
                    )
                },
                || {
                    rayon::join(
                        || {
                            (0..10)
                                .into_par_iter()
                                .map(|g| {
                                    let mem: Vec<(usize, f64)> =
                                        cap_indices[g].iter().map(|&i| (i, 1.0)).collect();
                                    refine_group_profile_2rounds_fast(
                                        &mem, &seqs, l, OPEN_STD, EXT_STD, band_std, true,
                                    )
                                })
                                .collect::<Vec<_>>()
                        },
                        || {
                            (0..10)
                                .into_par_iter()
                                .map(|g| {
                                    let mem: Vec<(usize, f64)> =
                                        turn_indices[g].iter().map(|&i| (i, 1.0)).collect();
                                    refine_group_profile_2rounds_fast(
                                        &mem, &seqs, l, OPEN_STD, EXT_STD, band_std, true,
                                    )
                                })
                                .collect::<Vec<_>>()
                        },
                    )
                },
            )
        },
    );

    // 2. 按组 16 路跨股 SIMD 并发提取 5 个剖面族特征（无锁、零写冲突）
    let ((ind_eq_res, ind_vw_res), (mkt_res, (cap_res, turn_res))) = rayon::join(
        || {
            rayon::join(
                || {
                    (0..31)
                        .into_par_iter()
                        .map(|g| {
                            ind_eq_profs[g].as_ref().map(|(p0, ps)| {
                                extract_ind_group_full_batch(
                                    &ind_indices[g],
                                    &seqs,
                                    slab,
                                    wi,
                                    ci,
                                    p0,
                                    ps,
                                    band_std,
                                    band_narrow,
                                    band_wide,
                                )
                            })
                        })
                        .collect::<Vec<_>>()
                },
                || {
                    (0..31)
                        .into_par_iter()
                        .map(|g| {
                            ind_vw_profs[g].as_ref().map(|(p0, ps)| {
                                extract_ind_group_full_batch(
                                    &ind_indices[g],
                                    &seqs,
                                    slab,
                                    wi,
                                    ci,
                                    p0,
                                    ps,
                                    band_std,
                                    band_narrow,
                                    band_wide,
                                )
                            })
                        })
                        .collect::<Vec<_>>()
                },
            )
        },
        || {
            rayon::join(
                || {
                    mkt_prof.as_ref().map(|(p0, ps)| {
                        extract_group_core16_batch(
                            &mkt_indices,
                            &seqs,
                            slab,
                            wi,
                            ci,
                            p0,
                            ps,
                            band_std,
                        )
                    })
                },
                || {
                    rayon::join(
                        || {
                            (0..10)
                                .into_par_iter()
                                .map(|g| {
                                    cap_profs[g].as_ref().map(|(p0, ps)| {
                                        extract_group_core16_batch(
                                            &cap_indices[g],
                                            &seqs,
                                            slab,
                                            wi,
                                            ci,
                                            p0,
                                            ps,
                                            band_std,
                                        )
                                    })
                                })
                                .collect::<Vec<_>>()
                        },
                        || {
                            (0..10)
                                .into_par_iter()
                                .map(|g| {
                                    turn_profs[g].as_ref().map(|(p0, ps)| {
                                        extract_group_core16_batch(
                                            &turn_indices[g],
                                            &seqs,
                                            slab,
                                            wi,
                                            ci,
                                            p0,
                                            ps,
                                            band_std,
                                        )
                                    })
                                })
                                .collect::<Vec<_>>()
                        },
                    )
                },
            )
        },
    );

    // 将 5 个剖面族的提取结果散列填入 stream_mat (nrow × 134)
    let mut stream_mat = vec![f32::NAN; nrow * N_FEATS_PER_STREAM];

    // ind_eq: core [0..16], param [80..99], coh [118..122]
    for g in 0..31 {
        if let (Some((p0, ps)), Some(items)) = (&ind_eq_profs[g], &ind_eq_res[g]) {
            let coh = [
                ps.coh_mean as f32,
                ps.coh_cons20 as f32,
                ps.longest_dom_frac as f32,
                (ps.coh_mean - p0.coh_mean) as f32,
            ];
            for &(idx, ref core, ref param) in items {
                let row = &mut stream_mat[idx * N_FEATS_PER_STREAM..(idx + 1) * N_FEATS_PER_STREAM];
                row[0..16].copy_from_slice(core);
                row[80..99].copy_from_slice(param);
                row[118..122].copy_from_slice(&coh);
            }
        }
    }

    // ind_vw: core [16..32], param [99..118], coh [122..126]
    for g in 0..31 {
        if let (Some((p0, ps)), Some(items)) = (&ind_vw_profs[g], &ind_vw_res[g]) {
            let coh = [
                ps.coh_mean as f32,
                ps.coh_cons20 as f32,
                ps.longest_dom_frac as f32,
                (ps.coh_mean - p0.coh_mean) as f32,
            ];
            for &(idx, ref core, ref param) in items {
                let row = &mut stream_mat[idx * N_FEATS_PER_STREAM..(idx + 1) * N_FEATS_PER_STREAM];
                row[16..32].copy_from_slice(core);
                row[99..118].copy_from_slice(param);
                row[122..126].copy_from_slice(&coh);
            }
        }
    }

    // mkt_eq: core [32..48]
    if let Some(items) = &mkt_res {
        for &(idx, ref core) in items {
            let row = &mut stream_mat[idx * N_FEATS_PER_STREAM..(idx + 1) * N_FEATS_PER_STREAM];
            row[32..48].copy_from_slice(core);
        }
    }

    // cap_eq: core [48..64], coh [126..130]
    for g in 0..10 {
        if let (Some((p0, ps)), Some(items)) = (&cap_profs[g], &cap_res[g]) {
            let coh = [
                ps.coh_mean as f32,
                ps.coh_cons20 as f32,
                ps.longest_dom_frac as f32,
                (ps.coh_mean - p0.coh_mean) as f32,
            ];
            for &(idx, ref core) in items {
                let row = &mut stream_mat[idx * N_FEATS_PER_STREAM..(idx + 1) * N_FEATS_PER_STREAM];
                row[48..64].copy_from_slice(core);
                row[126..130].copy_from_slice(&coh);
            }
        }
    }

    // turn_eq: core [64..80], coh [130..134]
    for g in 0..10 {
        if let (Some((p0, ps)), Some(items)) = (&turn_profs[g], &turn_res[g]) {
            let coh = [
                ps.coh_mean as f32,
                ps.coh_cons20 as f32,
                ps.longest_dom_frac as f32,
                (ps.coh_mean - p0.coh_mean) as f32,
            ];
            for &(idx, ref core) in items {
                let row = &mut stream_mat[idx * N_FEATS_PER_STREAM..(idx + 1) * N_FEATS_PER_STREAM];
                row[64..80].copy_from_slice(core);
                row[130..134].copy_from_slice(&coh);
            }
        }
    }

    stream_mat
}

/// 进程内有界 1 日滚动缓存键：`(level2_root, vars_dir, wl_hash, date)`。
type DayRawCacheKey = (String, String, u64, i64);
/// 进程内有界 1 日滚动缓存载荷：`Arc<(codes, raw_mat[nrow * LAYER1_RAW_COLS])>`（~197 MB）。
type DayRawPayload = Arc<(Vec<String>, Vec<f32>)>;

fn day_raw_cache() -> &'static Mutex<Option<(DayRawCacheKey, DayRawPayload)>> {
    static CACHE: OnceLock<Mutex<Option<(DayRawCacheKey, DayRawPayload)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn get_cached_day_raw(key: &DayRawCacheKey) -> Option<DayRawPayload> {
    if crate::genedp_common::day_cache_disabled() {
        return None;
    }
    let guard = day_raw_cache().lock().ok()?;
    guard
        .as_ref()
        .and_then(|(k, v)| if k == key { Some(Arc::clone(v)) } else { None })
}

fn put_cached_day_raw(key: DayRawCacheKey, payload: DayRawPayload) {
    if crate::genedp_common::day_cache_disabled() {
        return;
    }
    if let Ok(mut guard) = day_raw_cache().lock() {
        *guard = Some((key, payload));
    }
}

fn pack_streams_to_raw_mat(nrow: usize, streams: &[Vec<f32>]) -> Vec<f32> {
    let mut raw_mat = vec![f32::NAN; nrow * LAYER1_RAW_COLS];
    raw_mat
        .par_chunks_mut(LAYER1_RAW_COLS)
        .enumerate()
        .for_each(|(i, row)| {
            let src_off = i * N_FEATS_PER_STREAM;
            for (t_idx, smat) in streams.iter().enumerate() {
                let dst_off = t_idx * N_FEATS_PER_STREAM;
                row[dst_off..dst_off + N_FEATS_PER_STREAM]
                    .copy_from_slice(&smat[src_off..src_off + N_FEATS_PER_STREAM]);
            }
        });
    raw_mat
}

/// 命中 `prev_date` 滚动缓存时的单日读取与 72 流 MSA 计算路径，与双日合并路径 100% 逐位一致。
fn compute_single_day_raw(
    date: i64,
    codes: Vec<String>,
) -> std::io::Result<(DayRawPayload, DayGroupMeta)> {
    let groups = load_day_groups(date, &codes)?;
    let ds = date.to_string();
    let ds_bytes = ds.as_bytes();
    let nrow = codes.len();
    let mut slab = DaySeqsSlab::new(nrow);

    {
        let mut bv_it = slab.bar_vols.chunks_exact_mut(TOTAL_BAR_VOLS);
        let mut sq_it = slab.seqs.chunks_exact_mut(TOTAL_SEQ_BYTES);
        let mut mt_it = slab.metas.iter_mut();
        let mut read_tasks: Vec<(usize, &mut [f64], &mut [u8], &mut StockDayMeta)> =
            Vec::with_capacity(nrow);
        for i in 0..nrow {
            read_tasks.push((
                i,
                bv_it.next().unwrap(),
                sq_it.next().unwrap(),
                mt_it.next().unwrap(),
            ));
        }

        read_tasks
            .par_iter_mut()
            .for_each(|(idx, bv_out, sq_out, mt_out)| {
                let idx = *idx;
                with_stock_scratch(|sc| {
                    let code = &codes[idx];
                    let need_cxl = cxl_available_single(code, date);
                    if read_trade_stream(
                        code,
                        date,
                        ds_bytes,
                        need_cxl,
                        &mut sc.trades,
                        &mut sc.cancels,
                    )
                    .is_err()
                    {
                        return;
                    }
                    let _ = read_market_stream(code, date, ds_bytes, &mut sc.mkt);
                    **mt_out = build_stock_day_into(code, date, sc, bv_out, sq_out);
                });
            });
    }

    let n_streams = N_WINS * N_STREAMS_PER_WIN;
    let mut tasks: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(n_streams);
    let mut t_idx = 0usize;
    for wi in 0..N_WINS {
        for ci in 0..N_CLOCKS {
            let weight = seq_len_of(wi, ci) * std_band_of(wi, ci);
            for al in 0..N_ALPHAS {
                tasks.push((t_idx, wi, ci, al, weight));
                t_idx += 1;
            }
        }
    }
    tasks.sort_by(|a, b| b.4.cmp(&a.4));

    let results: Vec<(usize, Vec<f32>)> = tasks
        .par_iter()
        .map(|&(ti, wi, ci, al, _)| (ti, compute_one_stream(wi, ci, al, nrow, &slab, &groups)))
        .collect();

    drop(slab);

    let mut streams: Vec<Vec<f32>> = vec![Vec::new(); n_streams];
    for (ti, smat) in results {
        streams[ti] = smat;
    }
    let raw_mat = pack_streams_to_raw_mat(nrow, &streams);

    Ok((Arc::new((codes, raw_mat)), groups))
}

/// 未命中 `prev_date` 滚动缓存时的双日交错读取与 144 流联合并行计算路径（零退化）。
fn compute_both_days_raw(
    root: &str,
    date: i64,
    prev_date: i64,
    codes_t: Vec<String>,
) -> std::io::Result<(DayRawPayload, DayGroupMeta, DayRawPayload)> {
    let codes_p = list_whitelisted_codes(root, prev_date)?;
    let groups_t = load_day_groups(date, &codes_t)?;
    let groups_p = load_day_groups(prev_date, &codes_p)?;

    let ds_t = date.to_string();
    let ds_p = prev_date.to_string();

    // 预分配并预触碰全市场双日连续 Slab（4 次总分配，读盘循环内零碎片 malloc 与匿名页缺页）
    let n_t = codes_t.len();
    let n_p = codes_p.len();
    let mut slab_t = DaySeqsSlab::new(n_t);
    let mut slab_p = DaySeqsSlab::new(n_p);

    {
        let mut t_bv_it = slab_t.bar_vols.chunks_exact_mut(TOTAL_BAR_VOLS);
        let mut t_sq_it = slab_t.seqs.chunks_exact_mut(TOTAL_SEQ_BYTES);
        let mut t_mt_it = slab_t.metas.iter_mut();
        let mut p_bv_it = slab_p.bar_vols.chunks_exact_mut(TOTAL_BAR_VOLS);
        let mut p_sq_it = slab_p.seqs.chunks_exact_mut(TOTAL_SEQ_BYTES);
        let mut p_mt_it = slab_p.metas.iter_mut();

        let max_n = n_t.max(n_p);
        let mut read_tasks: Vec<(bool, usize, &mut [f64], &mut [u8], &mut StockDayMeta)> =
            Vec::with_capacity(n_t + n_p);
        for i in 0..max_n {
            if i < n_t {
                read_tasks.push((
                    true,
                    i,
                    t_bv_it.next().unwrap(),
                    t_sq_it.next().unwrap(),
                    t_mt_it.next().unwrap(),
                ));
            }
            if i < n_p {
                read_tasks.push((
                    false,
                    i,
                    p_bv_it.next().unwrap(),
                    p_sq_it.next().unwrap(),
                    p_mt_it.next().unwrap(),
                ));
            }
        }

        read_tasks
            .par_iter_mut()
            .for_each(|(is_today, idx, bv_out, sq_out, mt_out)| {
                let is_today = *is_today;
                let idx = *idx;
                with_stock_scratch(|sc| {
                    let (code, dt, ds_bytes) = if is_today {
                        (&codes_t[idx], date, ds_t.as_bytes())
                    } else {
                        (&codes_p[idx], prev_date, ds_p.as_bytes())
                    };
                    let need_cxl = cxl_available_single(code, dt);
                    if read_trade_stream(
                        code,
                        dt,
                        ds_bytes,
                        need_cxl,
                        &mut sc.trades,
                        &mut sc.cancels,
                    )
                    .is_err()
                    {
                        return;
                    }
                    let _ = read_market_stream(code, dt, ds_bytes, &mut sc.mkt);
                    **mt_out = build_stock_day_into(code, dt, sc, bv_out, sq_out);
                });
            });
    }

    // 合并双日全部 144 条 MSA 流，按单流工作量 (L * band) 稳定降序调度，消除长尾并满载并行线程
    let mut all_tasks: Vec<(bool, usize, usize, usize, usize, usize)> =
        Vec::with_capacity(2 * N_WINS * N_STREAMS_PER_WIN);
    for is_today in [true, false] {
        let mut t_idx = 0usize;
        for wi in 0..N_WINS {
            for ci in 0..N_CLOCKS {
                let weight = seq_len_of(wi, ci) * std_band_of(wi, ci);
                for al in 0..N_ALPHAS {
                    all_tasks.push((is_today, t_idx, wi, ci, al, weight));
                    t_idx += 1;
                }
            }
        }
    }
    all_tasks.sort_by(|a, b| b.5.cmp(&a.5));

    let all_results: Vec<(bool, usize, Vec<f32>)> = all_tasks
        .par_iter()
        .map(|&(is_today, t_idx, wi, ci, al, _)| {
            let smat = if is_today {
                compute_one_stream(wi, ci, al, n_t, &slab_t, &groups_t)
            } else {
                compute_one_stream(wi, ci, al, n_p, &slab_p, &groups_p)
            };
            (is_today, t_idx, smat)
        })
        .collect();

    drop(slab_t);
    drop(slab_p);
    drop(groups_p);

    let n_streams = N_WINS * N_STREAMS_PER_WIN;
    let mut streams_t: Vec<Vec<f32>> = vec![Vec::new(); n_streams];
    let mut streams_p: Vec<Vec<f32>> = vec![Vec::new(); n_streams];
    for (is_today, t_idx, smat) in all_results {
        if is_today {
            streams_t[t_idx] = smat;
        } else {
            streams_p[t_idx] = smat;
        }
    }

    let (raw_mat_t, raw_mat_p) = rayon::join(
        || pack_streams_to_raw_mat(n_t, &streams_t),
        || pack_streams_to_raw_mat(n_p, &streams_p),
    );

    Ok((
        Arc::new((codes_t, raw_mat_t)),
        groups_t,
        Arc::new((codes_p, raw_mat_p)),
    ))
}

/// 组内百分比排名 [0, 1]（有效组员 >= 5 才输出，并列取平均秩）。
fn compute_group_pct_rank(col: &[f32], group: &[i32], n_groups: usize, out: &mut [f32]) {
    out.fill(f32::NAN);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
    for (i, &v) in col.iter().enumerate() {
        let g = group[i];
        if g >= 0 && (g as usize) < n_groups && v.is_finite() {
            buckets[g as usize].push(i);
        }
    }
    for members in buckets {
        let m = members.len();
        if m < 5 {
            continue;
        }
        let mut sorted = members;
        sorted.sort_by(|&a, &b| col[a].total_cmp(&col[b]).then(a.cmp(&b)));
        let denom = (m - 1) as f64;
        let mut p = 0usize;
        while p < m {
            let mut q = p;
            while q + 1 < m && col[sorted[q + 1]].to_bits() == col[sorted[p]].to_bits() {
                q += 1;
            }
            let avg_rk = ((p + q) as f64 * 0.5 / denom) as f32;
            for k in p..(q + 1) {
                out[sorted[k]] = avg_rk;
            }
            p = q + 1;
        }
    }
}

/// 核心唯一真相源：读当日及前一日全市场 Level2 逐笔（含撤单）+ 盘口、申万一级行业、流通市值与换手率，
/// 计算全部 31,248 个多序列比对因子并返回按代码升序、行优先展平 `(codes, vals)`。
/// 使用当前 rayon 线程池并行（绝不在内部自建线程池）；连续交易日自动命中进程内有界 1 日滚动缓存。
pub fn compute_genedp_d07_msa_full(date: i64) -> std::io::Result<(Vec<String>, Vec<f32>)> {
    let prev_date = crate::genedp_common::prev_level2_date(date).ok_or_else(|| {
        crate::genedp_common::invalid(format!(
            "{date} 之前没有 Level2 数据目录，无法计算多序列比对（MSA）跨日因子"
        ))
    })?;
    let root = crate::genedp_common::level2_root_string();
    let vars_dir = crate::data_paths::vars_root().to_string_lossy().into_owned();
    let (codes_t, wl_hash) = list_whitelisted_codes_with_hash(&root, date)?;

    let cache_disabled = crate::genedp_common::day_cache_disabled();
    let prev_key: DayRawCacheKey = (root.clone(), vars_dir.clone(), wl_hash, prev_date);
    let cached_prev = if cache_disabled {
        None
    } else {
        get_cached_day_raw(&prev_key)
    };

    let (today_payload, today_groups, prev_payload) = if let Some(prev_hit) = cached_prev {
        let (today_p, today_g) = compute_single_day_raw(date, codes_t)?;
        (today_p, today_g, prev_hit)
    } else {
        compute_both_days_raw(&root, date, prev_date, codes_t)?
    };

    let today_codes = &today_payload.0;
    let today_raw_mat = &today_payload.1;
    let prev_codes = &prev_payload.0;
    let prev_raw_mat = &prev_payload.1;
    let nrow = today_codes.len();

    // prev_codes 严格升序，二分查找定位前一日行号（零额外容器分配，语义与映射表完全一致）
    let prev_row_of: Vec<Option<usize>> = today_codes
        .iter()
        .map(|c| prev_codes.binary_search(c).ok())
        .collect();

    // 预计算第三层：2,304 列组内百分比排名（按列并行）
    let mut rank_specs: Vec<(usize, usize)> = Vec::with_capacity(LAYER3_RANK_COLS);
    let prof_rank_slots = [(0usize, 0usize), (1, 0), (3, 1), (4, 2)]; // (prof_idx, grp_kind: 0=ind,1=cap,2=turn)
    for wi in 0..N_WINS {
        for s in 0..N_STREAMS_PER_WIN {
            let s_base = wi * PER_WIN_COLS + s * N_FEATS_PER_STREAM;
            for &(pi, gk) in &prof_rank_slots {
                for &sub_i in &RANK_SUB8_IDX {
                    rank_specs.push((s_base + pi * N_CORE_FEATS + sub_i, gk));
                }
            }
        }
    }
    debug_assert_eq!(rank_specs.len(), LAYER3_RANK_COLS);

    let rank_cols: Vec<Vec<f32>> = rank_specs
        .par_iter()
        .map(|&(raw_col, gk)| {
            let col: Vec<f32> = (0..nrow)
                .map(|r| today_raw_mat[r * LAYER1_RAW_COLS + raw_col])
                .collect();
            let mut out = vec![f32::NAN; nrow];
            match gk {
                0 => compute_group_pct_rank(&col, &today_groups.ind_grp, 31, &mut out),
                1 => compute_group_pct_rank(&col, &today_groups.cap_grp, 10, &mut out),
                _ => compute_group_pct_rank(&col, &today_groups.turn_grp, 10, &mut out),
            }
            out
        })
        .collect();

    // 拼装最终全量矩阵 nrow × 31,248（行主序扁平 Vec<f32>）
    let mut full_mat = vec![f32::NAN; nrow * N_FACTORS];
    full_mat
        .par_chunks_mut(N_FACTORS)
        .enumerate()
        .for_each(|(r, dst)| {
            let raw_row = &today_raw_mat[r * LAYER1_RAW_COLS..(r + 1) * LAYER1_RAW_COLS];
            // 第一层：0..9648
            dst[..LAYER1_RAW_COLS].copy_from_slice(raw_row);

            // 第二层：9648..19296 (pm - all, tail - all, tail - pm)
            let mut off = LAYER1_RAW_COLS;
            for (wa, wb) in [(1usize, 0usize), (2, 0), (2, 1)] {
                let ra = &raw_row[wa * PER_WIN_COLS..(wa + 1) * PER_WIN_COLS];
                let rb = &raw_row[wb * PER_WIN_COLS..(wb + 1) * PER_WIN_COLS];
                for c in 0..PER_WIN_COLS {
                    dst[off + c] = ra[c] - rb[c];
                }
                off += PER_WIN_COLS;
            }

            // 第三层：19296..21600 组内百分比排名
            for (k, rcol) in rank_cols.iter().enumerate() {
                dst[off + k] = rcol[r];
            }
            off += LAYER3_RANK_COLS;

            // 第四层：21600..31248 跨日变化 (today - prev_day)
            if let Some(pr) = prev_row_of[r] {
                let prow = &prev_raw_mat[pr * LAYER1_RAW_COLS..(pr + 1) * LAYER1_RAW_COLS];
                for c in 0..LAYER1_RAW_COLS {
                    dst[off + c] = raw_row[c] - prow[c];
                }
            }
        });

    drop(prev_payload);
    drop(today_groups);

    let out_codes = if !cache_disabled {
        let codes_out = today_payload.0.clone();
        put_cached_day_raw((root, vars_dir, wl_hash, date), today_payload);
        codes_out
    } else {
        match Arc::try_unwrap(today_payload) {
            Ok((codes_out, _raw_mat)) => codes_out,
            Err(arc) => arc.0.clone(),
        }
    };

    debug_assert_eq!(full_mat.len(), nrow * N_FACTORS);
    Ok((out_codes, full_mat))
}

/// 单日全市场调试入口（50 线程）：返回 `(codes, vals)`，每股 `N_FACTORS` (31,248) 列。
#[pyfunction]
pub fn py_genedp_d07_msa(py: Python<'_>, date: i64) -> PyResult<(Vec<String>, Vec<f32>)> {
    py.allow_threads(|| {
        crate::genedp_common::run_in_50_threads(|| compute_genedp_d07_msa_full(date))
    })
    .and_then(|r| r)
    .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e:?}")))
}

#[pyfunction]
pub fn py_genedp_d07_msa_names() -> Vec<String> {
    genedp_d07_msa_names()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn factor_names_invariants() {
        let names = genedp_d07_msa_names();
        assert_eq!(names.len(), N_FACTORS);
        assert_eq!(N_FACTORS, 31_248);
        let uniq: HashSet<&String> = names.iter().collect();
        assert_eq!(uniq.len(), N_FACTORS, "存在重复列名");

        let mut cxl_cnt = 0usize;
        for nm in &names {
            let has_tag = nm.contains("_cxl_");
            let has_sub = nm.contains("cxl");
            assert_eq!(has_tag, has_sub, "撤单命名规范冲突: {nm}");
            if has_tag {
                cxl_cnt += 1;
            }
        }
        assert_eq!(cxl_cnt, 5_208);
    }

    #[test]
    fn cxl_availability_boundaries() {
        assert!(!cxl_available_single("600000", 20211104));
        assert!(cxl_available_single("600000", 20211105));
        assert!(!cxl_available_single("000001", 20151231));
        assert!(cxl_available_single("000001", 20160104));
        assert!(!cxl_available_single("300001", 20151231));
        assert!(cxl_available_single("300001", 20160104));
        assert!(!cxl_available_single("830001", 20241231));
    }

    #[test]
    fn sym_tbl_symmetry() {
        for x in 0..msa::ALPHA_CARD {
            for y in 0..msa::ALPHA_CARD {
                assert_eq!(msa::SYM_TBL[x][y], msa::SYM_TBL[y][x]);
            }
        }
        assert_eq!(msa::SYM_TBL[0][0], 1);
        for x in 1..msa::ALPHA_CARD {
            assert_eq!(msa::SYM_TBL[x][x], 4);
        }
    }

    #[test]
    fn day_raw_cache_bounded_single_entry() {
        if crate::genedp_common::day_cache_disabled() {
            return;
        }
        let k1: DayRawCacheKey = ("r1".into(), "v1".into(), 11, 20241230);
        let k2: DayRawCacheKey = ("r1".into(), "v1".into(), 11, 20241231);
        let k_other_wl: DayRawCacheKey = ("r1".into(), "v1".into(), 22, 20241231);
        let p1 = Arc::new((vec!["000001".into()], vec![1.0f32]));
        let p2 = Arc::new((vec!["000001".into()], vec![2.0f32]));

        put_cached_day_raw(k1.clone(), Arc::clone(&p1));
        assert!(get_cached_day_raw(&k1).is_some());
        assert!(get_cached_day_raw(&k2).is_none());

        // 写入新日后严格覆盖旧日（有界最多 1 条），旧日键失效且不同 wl_hash 不串命
        put_cached_day_raw(k2.clone(), Arc::clone(&p2));
        assert!(get_cached_day_raw(&k1).is_none());
        assert!(get_cached_day_raw(&k_other_wl).is_none());
        let hit = get_cached_day_raw(&k2).expect("新日应命中");
        assert_eq!(hit.1, vec![2.0f32]);

        // 清理测试条目
        if let Ok(mut guard) = day_raw_cache().lock() {
            *guard = None;
        }
    }
}
