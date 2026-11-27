//! 白名单、历史 Level2 交易日历与严格零前视日频 HDF5 数据读取模块。
//!
//! 铁律：
//! 1. 股票范围唯一来自 `symbol_map.csv` 的 `symbol` 列（经 `crate::data_paths` 与 `crate::genedp_common`）；
//!    缺失、为空或含非法代码立即报错，绝不退化扫全目录。
//! 2. 所有用于构建当日比对计分表及横截面分组（行业、市值档、流动性档、历史收益条件表）的日频数据，
//!    一律强制截断在 `cutoff_date <= prev_1_date < target_date`，物理级禁止读取 `target_date` 及以后的行。

use hdf5_metno as hdf5;
use ndarray::s;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone)]
pub struct Whitelist {
    pub codes: Arc<Vec<String>>,
    pub hash: u64,
}

pub fn load_whitelist() -> Result<Whitelist, String> {
    let sym_path = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, hash) = crate::genedp_common::load_symbol_whitelist(&sym_path)?;
    Ok(Whitelist { codes, hash })
}

/// 单次扫描目录，返回当日存在于 `subdir` 且属于 `Whitelist` 的 `(sid, code)` 升序列表。
pub fn present_whitelisted_stocks(
    wl: &Whitelist,
    date: i64,
    subdir: &str,
) -> Result<Vec<(usize, String)>, String> {
    let root = crate::genedp_common::level2_root_string();
    let sym_path = crate::data_paths::basic_info_path("symbol_map.csv");
    let (present_codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_path, date, subdir)?;
    let mut out = Vec::with_capacity(present_codes.len());
    let mut sid = 0usize;
    for code in present_codes {
        while sid < wl.codes.len() && wl.codes[sid] < code {
            sid += 1;
        }
        if sid < wl.codes.len() && wl.codes[sid] == code {
            out.push((sid, code));
            sid += 1;
        }
    }
    if out.is_empty() {
        return Err(format!("日期 {date} 在白名单下有效股票数为 0"));
    }
    Ok(out)
}

/// 基于生效 Level2 根目录，返回严格小于 `target_date` 的前 `n_hist` 个交易日（升序：`[t-n_hist, ..., t-1]`）。
pub fn prev_n_trading_days(target_date: i64, n_hist: usize) -> Result<Vec<i64>, String> {
    let mut days = Vec::with_capacity(n_hist);
    let mut cur = target_date;
    for _ in 0..n_hist {
        let prev = crate::genedp_common::prev_level2_date(cur).ok_or_else(|| {
            format!(
                "目标日 {target_date} 之前在 Level2 根目录 {} 下的历史交易日不足 {n_hist} 天 (仅有 {} 天)",
                crate::data_paths::level2_roots()[0].display(),
                days.len()
            )
        })?;
        days.push(prev);
        cur = prev;
    }
    days.reverse();
    for &d in &days {
        assert!(
            d < target_date,
            "零前视断言失败: 历史日 {d} >= 目标日 {target_date}"
        );
    }
    Ok(days)
}

/// 撤单可用性判断：沪市 20211105 起，深市 20160104 起，其余市场无标准逐笔撤单。
/// 必须保证用到的最早历史日 `earliest_date` 与当日 `target_date` 均达到起始日！
#[inline]
pub fn cxl_available(code: &str, earliest_date: i64, target_date: i64) -> bool {
    let start = match code.as_bytes().first().copied().unwrap_or(0) {
        b'6' => 20211105,
        b'0' | b'3' => 20160104,
        _ => i64::MAX,
    };
    earliest_date >= start && target_date >= start
}

/// 计算窗口 `(earliest_date, target_date)` 下的沪/深撤单启用标志 `(sh_cxl_on, sz_cxl_on)`。
/// 单日 `MarketDaySnap` 编码的跨日条件分支完全由该二元组决定；纳入缓存键即可保证临界日 100% 逐位一致。
#[inline]
pub fn cxl_mode_flags(earliest_date: i64, target_date: i64) -> (bool, bool) {
    let sh_cxl_on = earliest_date >= 20211105 && target_date >= 20211105;
    let sz_cxl_on = earliest_date >= 20160104 && target_date >= 20160104;
    (sh_cxl_on, sz_cxl_on)
}

/// 按已解析的 `(sh_cxl_on, sz_cxl_on)` 标志判断单只股票是否启用撤单编码（与 `cxl_available` 逐位等价）。
#[inline]
pub fn cxl_available_with_flags(code: &str, sh_cxl_on: bool, sz_cxl_on: bool) -> bool {
    match code.as_bytes().first().copied().unwrap_or(0) {
        b'6' => sh_cxl_on,
        b'0' | b'3' => sz_cxl_on,
        _ => false,
    }
}

/// 严格截至 `prev_1_date < target_date` 的日频先验上下文（绝不读取 `>= target_date` 的任何行！）
pub struct HistoricalDailyContext {
    /// 按 `wl.codes` 下标 `sid` 对齐的申万一级行业 `1..=31`（0 表示未知）
    pub industry: Vec<u8>,
    /// 市值分档：`2` = 大盘前 30%，`0` = 小盘后 30%，`1` = 中盘，`255` = 缺失
    pub cap_regime: Vec<u8>,
    /// 市值十档 `0..10`（`255` 表示缺失），用于横截面 `capx` 组内超额
    pub cap_decile: Vec<u8>,
    /// 历史 5 日成交额流动性十档 `0..10`（`255` 表示缺失），用于横截面 `liqx` 组内超额
    pub liq_decile: Vec<u8>,
    /// 严格历史日对 `(hist_days[k] -> hist_days[k+1])`（共 `n_hist - 1` 对，最晚到 `prev_1_date` 收盘！）
    /// 对应的次日超额收益分组：`2` = 领涨前 30%（up），`0` = 领跌后 30%（dn），`1` = 中性，`255` = 缺失
    pub hist_outcome_label: Vec<Vec<u8>>,
    /// 记录实际读取的日频最大日期（供零前视运行时断言核验）
    pub max_vars_date_used: i64,
}

fn load_vars_map(subdir: &str) -> Result<(Vec<i64>, HashMap<String, usize>), String> {
    let cal_path = crate::genedp_common::vars_file(&format!("{subdir}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{subdir}/symbol_map.csv"));
    let cal_txt = std::fs::read_to_string(&cal_path)
        .map_err(|e| format!("读取 calendar_map 失败 {cal_path}: {e}"))?;
    let sym_txt = std::fs::read_to_string(&sym_path)
        .map_err(|e| format!("读取 symbol_map 失败 {sym_path}: {e}"))?;
    let dates: Vec<i64> = cal_txt
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let mut pos_map = HashMap::with_capacity(6500);
    for line in sym_txt.lines().skip(1) {
        let mut it = line.split(',');
        let c = it.next().unwrap_or("").trim();
        let p = it.next().unwrap_or("").trim();
        if !c.is_empty() {
            if let Ok(pi) = p.parse::<usize>() {
                pos_map.insert(format!("{c:0>6}"), pi);
            }
        }
    }
    Ok((dates, pos_map))
}

fn deciles_for_valid(vals: &[f64], n_bins: usize) -> Vec<u8> {
    let mut valid: Vec<(f64, usize)> = vals
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite() && **v > 0.0)
        .map(|(i, &v)| (v, i))
        .collect();
    let mut out = vec![255u8; vals.len()];
    if valid.is_empty() {
        return out;
    }
    valid.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let m = valid.len();
    for (rank, &(_, sid)) in valid.iter().enumerate() {
        let b = (rank * n_bins / m).min(n_bins - 1);
        out[sid] = b as u8;
    }
    out
}

pub fn load_historical_daily_context(
    wl: &Whitelist,
    hist_days: &[i64],
    target_date: i64,
) -> Result<HistoricalDailyContext, String> {
    assert!(!hist_days.is_empty());
    let prev_1_date = *hist_days.last().unwrap();
    assert!(
        prev_1_date < target_date,
        "零前视违规: prev_1_date={prev_1_date} >= target_date={target_date}"
    );
    let n_wl = wl.codes.len();
    let mut max_used: i64 = 0;

    // 1. 申万一级行业（严格取 <= prev_1_date 的最近一行）
    let (sz_dates, sz_pos) = load_vars_map("SzBa")?;
    let r_ind = sz_dates.partition_point(|&d| d <= prev_1_date);
    if r_ind == 0 {
        return Err(format!("SzBa 无 <= {prev_1_date} 的行"));
    }
    let ind_date = sz_dates[r_ind - 1];
    assert!(ind_date <= prev_1_date && ind_date < target_date);
    max_used = max_used.max(ind_date);

    let ind_f = hdf5::File::open(crate::genedp_common::vars_file("SzBa/industry.h5"))
        .map_err(|e| format!("打开 industry.h5 失败: {e}"))?;
    let ind_ds = ind_f.dataset("data").map_err(|e| e.to_string())?;
    let ncol_ind = ind_ds.shape()[1];
    let ind_row = ind_ds
        .read_slice_1d::<f64, _>(s![r_ind - 1, ..ncol_ind])
        .map_err(|e| e.to_string())?;
    let mut industry = vec![0u8; n_wl];
    for (sid, code) in wl.codes.iter().enumerate() {
        if let Some(&p) = sz_pos.get(code) {
            if p < ncol_ind {
                let v = ind_row[p];
                if v.is_finite() && (1.0..31.5).contains(&v) {
                    industry[sid] = v.round() as u8;
                }
            }
        }
    }

    // 2. 流通市值 S_DQ_MV（严格取 <= prev_1_date 的最近一行）
    let (dd_dates, dd_pos) = load_vars_map("DailyDerived")?;
    let r_mv = dd_dates.partition_point(|&d| d <= prev_1_date);
    if r_mv == 0 {
        return Err(format!("DailyDerived 无 <= {prev_1_date} 的行"));
    }
    let mv_date = dd_dates[r_mv - 1];
    assert!(mv_date <= prev_1_date && mv_date < target_date);
    max_used = max_used.max(mv_date);

    let mv_f = hdf5::File::open(crate::genedp_common::vars_file("DailyDerived/S_DQ_MV.h5"))
        .map_err(|e| format!("打开 S_DQ_MV.h5 失败: {e}"))?;
    let mv_ds = mv_f.dataset("data").map_err(|e| e.to_string())?;
    let ncol_mv = mv_ds.shape()[1];
    let mv_row = mv_ds
        .read_slice_1d::<f64, _>(s![r_mv - 1, ..ncol_mv])
        .map_err(|e| e.to_string())?;
    let mut mv_vals = vec![f64::NAN; n_wl];
    for (sid, code) in wl.codes.iter().enumerate() {
        if let Some(&p) = dd_pos.get(code) {
            if p < ncol_mv {
                let v = mv_row[p];
                if v.is_finite() && v > 0.0 {
                    mv_vals[sid] = v;
                }
            }
        }
    }
    let cap_decile = deciles_for_valid(&mv_vals, 10);
    let mut cap_regime = vec![255u8; n_wl];
    for sid in 0..n_wl {
        let d = cap_decile[sid];
        if d != 255 {
            cap_regime[sid] = if d >= 7 {
                2 // 大盘前 30%
            } else if d <= 2 {
                0 // 小盘后 30%
            } else {
                1
            };
        }
    }

    // 3. DailyPrice: S_DQ_AMOUNT (t-5..t-1 均值流动性) 与 S_DQ_ADJCLOSE (严格只读 hist_days 行！)
    let (dp_dates, dp_pos) = load_vars_map("DailyPrice")?;
    let r0 = dp_dates.partition_point(|&d| d < hist_days[0]);
    let r1 = dp_dates.partition_point(|&d| d <= prev_1_date);
    if r1 <= r0 {
        return Err(format!(
            "DailyPrice 在 {}..={} 区间无行",
            hist_days[0], prev_1_date
        ));
    }
    for &d in &dp_dates[r0..r1] {
        assert!(
            d <= prev_1_date && d < target_date,
            "零前视断言失败: DailyPrice 读取到 {d}"
        );
        max_used = max_used.max(d);
    }

    let amt_f = hdf5::File::open(crate::genedp_common::vars_file("DailyPrice/S_DQ_AMOUNT.h5"))
        .map_err(|e| format!("打开 S_DQ_AMOUNT.h5 失败: {e}"))?;
    let amt_ds = amt_f.dataset("data").map_err(|e| e.to_string())?;
    let ncol_dp = amt_ds.shape()[1];
    let amt_slice = amt_ds
        .read_slice_2d::<f64, _>(s![r0..r1, ..ncol_dp])
        .map_err(|e| e.to_string())?;
    let mut amt_mean = vec![f64::NAN; n_wl];
    for (sid, code) in wl.codes.iter().enumerate() {
        if let Some(&p) = dp_pos.get(code) {
            if p < ncol_dp {
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for row_i in 0..(r1 - r0) {
                    let v = amt_slice[[row_i, p]];
                    if v.is_finite() && v > 0.0 {
                        sum += v;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    amt_mean[sid] = sum / cnt as f64;
                }
            }
        }
    }
    let liq_decile = deciles_for_valid(&amt_mean, 10);

    // 4. 历史收益条件标签：仅用 (hist_days[k] -> hist_days[k+1])，最晚一笔为 hist_days[n-2] -> prev_1_date！
    let cls_f = hdf5::File::open(crate::genedp_common::vars_file(
        "DailyPrice/S_DQ_ADJCLOSE.h5",
    ))
    .map_err(|e| format!("打开 S_DQ_ADJCLOSE.h5 失败: {e}"))?;
    let cls_ds = cls_f.dataset("data").map_err(|e| e.to_string())?;
    let ncol_cls = cls_ds.shape()[1];
    let cls_slice = cls_ds
        .read_slice_2d::<f64, _>(s![r0..r1, ..ncol_cls])
        .map_err(|e| e.to_string())?;
    let sub_dates = &dp_dates[r0..r1];

    let mut hist_outcome_label = Vec::with_capacity(hist_days.len().saturating_sub(1));
    for k in 0..hist_days.len().saturating_sub(1) {
        let d_seq = hist_days[k];
        let d_ret = hist_days[k + 1];
        assert!(
            d_seq < d_ret && d_ret <= prev_1_date && d_ret < target_date,
            "零前视断言失败: 监督收益日期 d_ret={d_ret} >= target_date={target_date}"
        );
        let i0_opt = sub_dates.binary_search(&d_seq).ok();
        let i1_opt = sub_dates.binary_search(&d_ret).ok();
        let mut labels = vec![255u8; n_wl];
        if let (Some(i0), Some(i1)) = (i0_opt, i1_opt) {
            let mut rets: Vec<(f64, usize)> = Vec::with_capacity(n_wl);
            for (sid, code) in wl.codes.iter().enumerate() {
                if let Some(&p) = dp_pos.get(code) {
                    if p < ncol_cls {
                        let c0 = cls_slice[[i0, p]];
                        let c1 = cls_slice[[i1, p]];
                        if c0.is_finite() && c1.is_finite() && c0 > 0.0 {
                            let r = c1 / c0 - 1.0;
                            if r.is_finite() {
                                rets.push((r, sid));
                            }
                        }
                    }
                }
            }
            if rets.len() >= 10 {
                rets.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let m = rets.len();
                for (rk, &(_, sid)) in rets.iter().enumerate() {
                    labels[sid] = if rk * 10 >= m * 7 {
                        2 // 历史领涨前 30%
                    } else if rk * 10 < m * 3 {
                        0 // 历史领跌后 30%
                    } else {
                        1
                    };
                }
            }
        }
        hist_outcome_label.push(labels);
    }

    Ok(HistoricalDailyContext {
        industry,
        cap_regime,
        cap_decile,
        liq_decile,
        hist_outcome_label,
        max_vars_date_used: max_used,
    })
}
