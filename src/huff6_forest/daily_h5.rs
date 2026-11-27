//! 日频行业标签与市值/换手率只读映射（经 `crate::genedp_common::vars_file` 读取当日截面控制变量，不参与任何因子合成）。
use hdf5_metno as hdf5;
use ndarray::{s, Array2};
use std::collections::BTreeMap;
use std::io::{Error, ErrorKind};

pub struct DailyControls {
    pub ind_by_code: BTreeMap<String, u8>,
    pub mv_by_code: BTreeMap<String, f64>,
    pub turn_by_code: BTreeMap<String, f64>,
}

fn load_map(dir: &str) -> std::io::Result<(Vec<i32>, Vec<String>)> {
    let cal_path = crate::genedp_common::vars_file(&format!("{dir}/calendar_map.csv"));
    let sym_path = crate::genedp_common::vars_file(&format!("{dir}/symbol_map.csv"));
    let cal = std::fs::read_to_string(&cal_path)?;
    let sym = std::fs::read_to_string(&sym_path)?;
    let mut dates = Vec::new();
    for line in cal.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let d = trimmed.parse::<i32>().map_err(|e| {
            Error::new(
                ErrorKind::InvalidData,
                format!("解析 {cal_path} 日期失败 `{trimmed}`: {e}"),
            )
        })?;
        dates.push(d);
    }
    let mut codes = Vec::new();
    for line in sym.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw = trimmed.split(',').next().unwrap_or("").trim();
        codes.push(format!("{raw:0>6}"));
    }
    Ok((dates, codes))
}

fn row_of(dates: &[i32], date: i32, tag: &str) -> std::io::Result<usize> {
    let p = dates.partition_point(|&d| d <= date);
    if p == 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("{tag}: date {date} earlier than calendar_map start"),
        ));
    }
    Ok(p - 1)
}

fn read_row(path: &str, row: usize, n_symbols: usize) -> std::io::Result<Vec<f64>> {
    let file = hdf5::File::open(path)
        .map_err(|e| Error::new(ErrorKind::Other, format!("hdf5 open {path}: {e}")))?;
    let ds = file
        .dataset("data")
        .map_err(|e| Error::new(ErrorKind::Other, format!("hdf5 ds {path}: {e}")))?;
    let arr: Array2<f64> = ds
        .read_slice_2d(s![row..row + 1, ..n_symbols])
        .map_err(|e| Error::new(ErrorKind::Other, format!("hdf5 slice {path}: {e}")))?;
    Ok(arr.into_raw_vec())
}

impl DailyControls {
    pub fn load_for_date(date: i32) -> std::io::Result<Self> {
        let (sz_dates, sz_codes) = load_map("SzBa")?;
        let r_sz = row_of(&sz_dates, date, "SzBa")?;
        let ind_path = crate::genedp_common::vars_file("SzBa/industry.h5");
        let ind_vals = read_row(&ind_path, r_sz, sz_codes.len())?;
        let mut ind_by_code = BTreeMap::new();
        for (c, &v) in sz_codes.iter().zip(ind_vals.iter()) {
            if v.is_finite() && v >= 1.0 && v <= 31.0 {
                ind_by_code.insert(c.clone(), v.round() as u8);
            }
        }

        let (dd_dates, dd_codes) = load_map("DailyDerived")?;
        let r_dd = row_of(&dd_dates, date, "DailyDerived")?;
        let mv_path = crate::genedp_common::vars_file("DailyDerived/S_DQ_MV.h5");
        let turn_path = crate::genedp_common::vars_file("DailyDerived/S_DQ_TURN.h5");
        let mv_vals = read_row(&mv_path, r_dd, dd_codes.len())?;
        let tr_vals = read_row(&turn_path, r_dd, dd_codes.len())?;
        let mut mv_by_code = BTreeMap::new();
        let mut turn_by_code = BTreeMap::new();
        for (i, c) in dd_codes.iter().enumerate() {
            let mv = mv_vals[i];
            if mv.is_finite() && mv > 0.0 {
                mv_by_code.insert(c.clone(), mv);
            }
            let tr = tr_vals[i];
            if tr.is_finite() && tr > 0.0 {
                turn_by_code.insert(c.clone(), tr / 100.0);
            }
        }

        Ok(Self {
            ind_by_code,
            mv_by_code,
            turn_by_code,
        })
    }
}
