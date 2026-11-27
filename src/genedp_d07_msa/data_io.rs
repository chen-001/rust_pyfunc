//! 白名单硬校验、前置交易日导航与日频 HDF5 元信息读取（申万一级行业、流通市值、换手率）。
//!
//! 所有路径均经 `crate::data_paths` / `crate::genedp_common` 统一解析，零硬编码路径。

use hdf5_metno as hdf5;
use std::collections::HashMap;

/// 严格按 `symbol_map.csv` 白名单枚举当日有效 A 股代码（严格升序）并返回白名单内容哈希。
/// 白名单缺失、损坏、含非法代码或交集为空时立即返回错误，绝不静默降级。
pub fn list_whitelisted_codes_with_hash(
    root: &str,
    date: i64,
) -> std::io::Result<(Vec<String>, u64)> {
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, wl_hash) =
        crate::genedp_common::stock_codes_whitelisted(root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单过滤后股票数为 0"
        )));
    }
    Ok((codes, wl_hash))
}

/// 严格按 `symbol_map.csv` 白名单枚举当日有效 A 股代码（严格升序）。
/// 白名单缺失、损坏、含非法代码或交集为空时立即返回错误，绝不静默降级。
pub fn list_whitelisted_codes(root: &str, date: i64) -> std::io::Result<Vec<String>> {
    list_whitelisted_codes_with_hash(root, date).map(|(codes, _)| codes)
}

/// 从 `{vars_root}/{subdir}/{field}.h5` 读取 `<= date` 最近一行，并按 `codes` 顺序对齐。
/// 每个子目录独立使用该子目录自身的 `calendar_map.csv` 与 `symbol_map.csv`；
/// `HashMap` 仅用于 O(1) 按键查找，绝不无序遍历。
pub fn read_vars_row(
    subdir: &str,
    field: &str,
    date: i64,
    codes: &[String],
) -> std::io::Result<Vec<f64>> {
    let cal_path = crate::genedp_common::vars_file(&format!("{subdir}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{subdir}/symbol_map.csv"));
    let h5_path = crate::genedp_common::vars_file(&format!("{subdir}/{field}.h5"));

    let cal_str = std::fs::read_to_string(&cal_path)
        .map_err(|e| crate::genedp_common::invalid(format!("读取 {cal_path} 失败: {e}")))?;
    let dates: Vec<i64> = cal_str
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let r = dates.partition_point(|&d| d <= date);
    if r == 0 {
        return Err(crate::genedp_common::invalid(format!(
            "{h5_path} 无 <= {date} 的日期行"
        )));
    }

    let sym_str = std::fs::read_to_string(&sym_path)
        .map_err(|e| crate::genedp_common::invalid(format!("读取 {sym_path} 失败: {e}")))?;
    let mut pos_map: HashMap<String, usize> = HashMap::with_capacity(6500);
    for line in sym_str.lines().skip(1) {
        let mut it = line.split(',');
        let c = it.next().unwrap_or("").trim();
        let p = it.next().unwrap_or("").trim();
        if !c.is_empty() {
            if let Ok(idx) = p.parse::<usize>() {
                pos_map.insert(format!("{c:0>6}"), idx);
            }
        }
    }
    let n_valid_syms = pos_map.len();

    let file = hdf5::File::open(&h5_path)
        .map_err(|e| crate::genedp_common::invalid(format!("打开 {h5_path} 失败: {e}")))?;
    let ds = file
        .dataset("data")
        .map_err(|e| crate::genedp_common::invalid(format!("读取 dataset(data) 失败 {h5_path}: {e}")))?;
    let ncol = ds.shape()[1].min(n_valid_syms.max(1));
    let row: ndarray::Array1<f64> = ds
        .read_slice_1d(ndarray::s![r - 1, ..ncol])
        .map_err(|e| crate::genedp_common::invalid(format!("切片读取 {h5_path} 失败: {e}")))?;

    Ok(codes
        .iter()
        .map(|c| match pos_map.get(c) {
            Some(&p) if p < row.len() => row[p],
            _ => f64::NAN,
        })
        .collect())
}

/// 将连续变量划分为 0..10 十分位组（NaN 或非正值记为 -1），同值按股票下标升序确定性破平。
pub fn decile_groups(vals: &[f64], positive_only: bool) -> Vec<i32> {
    let mut idx: Vec<usize> = (0..vals.len())
        .filter(|&i| vals[i].is_finite() && (!positive_only || vals[i] > 0.0))
        .collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]).then(a.cmp(&b)));
    let mut out = vec![-1i32; vals.len()];
    let n = idx.len();
    if n == 0 {
        return out;
    }
    for (rank, &i) in idx.iter().enumerate() {
        out[i] = ((rank * 10) / n).min(9) as i32;
    }
    out
}

pub struct DayGroupMeta {
    pub ind_grp: Vec<i32>,  // 0..31 (对应申万 1..=31)，未知为 -1
    pub cap_grp: Vec<i32>,  // 0..10
    pub turn_grp: Vec<i32>, // 0..10
}

pub fn load_day_groups(date: i64, codes: &[String]) -> std::io::Result<DayGroupMeta> {
    let ind_raw = read_vars_row("SzBa", "industry", date, codes)?;
    let mv_raw = read_vars_row("DailyDerived", "S_DQ_MV", date, codes)?;
    let turn_raw = read_vars_row("DailyDerived", "S_DQ_TURN", date, codes)?;

    let ind_grp: Vec<i32> = ind_raw
        .iter()
        .map(|&v| {
            if v.is_finite() && (1.0..=31.0).contains(&v) {
                (v.round() as i32) - 1
            } else {
                -1
            }
        })
        .collect();
    let cap_grp = decile_groups(&mv_raw, true);
    let turn_grp = decile_groups(&turn_raw, true);

    Ok(DayGroupMeta {
        ind_grp,
        cap_grp,
        turn_grp,
    })
}
