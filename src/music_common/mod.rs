//! 「市场之歌」六大音乐节拍横截面因子系列（`music1_micro` ~ `music6_harmonic`）公共基础设施。
//!
//! 职责边界：
//! - 通过 `include_str!` 将 8 大流派 32 首真实名曲 + 4 个反面对照的曲库 V2 零外部依赖地内嵌进二进制；
//! - 股票白名单与 Level2 目录列举统一委托 `crate::genedp_common::stock_codes_whitelisted` 与 `crate::data_paths`；
//! - 底层 Level2 字节流与双精度记录统一委托 `crate::fast_csv_reader`（自带页缓存释放）；
//! - 申万一级行业标签（1..=31）直接从 `/ssd_data/data/vars/SzBa/industry.h5`（经 `crate::genedp_common::vars_file`）按 `≤ date` 最近行读取，支持 2015–最新全历史交易日。

use hdf5_metno as hdf5;
use ndarray::{s, Array2};
use std::collections::{BTreeSet, HashMap};
use std::io::{Error, ErrorKind};
use std::sync::{Arc, Mutex, OnceLock};

/// 内嵌的 V2 分类音乐曲库 JSON（32 首真实 Score-MIDI + 4 个反面对照 = 36 轨，12 个质心）。
pub const CORPUS_V2_JSON: &str = include_str!("music_corpus_v2.json");

/// 统一委托给 `crate::fast_csv_reader` 的标准读取入口（兼容 sandbox 模块迁移）。
pub mod reader {
    pub use crate::fast_csv_reader::{
        with_market_csv_bytes, with_transaction_csv_bytes, MarketRecordF64 as MarketRecord,
        TradeRecordF64 as TradeRecord,
    };

    #[inline]
    pub fn read_trade_fast_inner(
        code: &str,
        date: i64,
        with_retreat: bool,
        with_afternoon_adjust: bool,
    ) -> std::io::Result<Vec<TradeRecord>> {
        crate::fast_csv_reader::read_trade_f64_inner(code, date, with_retreat, with_afternoon_adjust)
    }

    #[inline]
    pub fn read_trade_fast(code: &str, date: i64) -> std::io::Result<Vec<TradeRecord>> {
        read_trade_fast_inner(code, date, false, true)
    }

    #[inline]
    pub fn read_market_fast_inner(
        code: &str,
        date: i64,
        with_afternoon_adjust: bool,
    ) -> std::io::Result<Vec<MarketRecord>> {
        crate::fast_csv_reader::read_market_f64_inner(code, date, false, with_afternoon_adjust)
    }

    #[inline]
    pub fn read_market_fast(code: &str, date: i64) -> std::io::Result<Vec<MarketRecord>> {
        read_market_fast_inner(code, date, true)
    }
}

/// 列出当日在 `symbol_map.csv` 白名单内且存在 `transaction` 原始文件的股票代码（严格升序）。
pub fn list_codes_tx(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单与 transaction 目录无任何交集股票"
        )));
    }
    Ok(codes)
}

/// 列出当日在 `symbol_map.csv` 白名单内且存在 `market_data` 原始文件的股票代码（严格升序）。
pub fn list_codes_mk(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let (codes, _, _) =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data")
            .map_err(crate::genedp_common::invalid)?;
    if codes.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单与 market_data 目录无任何交集股票"
        )));
    }
    Ok(codes)
}

/// 列出当日在 `symbol_map.csv` 白名单内且存在 `transaction` 或 `market_data` 原始文件的股票并集（严格升序）。
pub fn list_codes_union(date: i64) -> std::io::Result<Vec<String>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let tr_res =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction");
    let mk_res =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data");

    let codes: Vec<String> = match (tr_res, mk_res) {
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

/// 列出当日在 `symbol_map.csv` 白名单内且存在 `transaction` 或 `market_data` 的股票并集及两侧存在标记。
pub fn list_codes_union_with_flags(date: i64) -> std::io::Result<Vec<(String, bool, bool)>> {
    let root = crate::genedp_common::level2_root_string();
    let sym_map = crate::data_paths::basic_info_path("symbol_map.csv");
    let tr_res =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "transaction");
    let mk_res =
        crate::genedp_common::stock_codes_whitelisted(&root, &sym_map, date, "market_data");

    let (tr_set, mk_set): (BTreeSet<String>, BTreeSet<String>) = match (tr_res, mk_res) {
        (Ok((tr, _, _)), Ok((mk, _, _))) => (tr.into_iter().collect(), mk.into_iter().collect()),
        (Ok((tr, _, _)), Err(_)) => (tr.into_iter().collect(), BTreeSet::new()),
        (Err(_), Ok((mk, _, _))) => (BTreeSet::new(), mk.into_iter().collect()),
        (Err(e_tr), Err(e_mk)) => {
            return Err(crate::genedp_common::invalid(format!(
                "日期 {date} 股票白名单或 Level2 目录校验失败 (transaction: {e_tr}; market_data: {e_mk})"
            )));
        }
    };

    let mut merged = BTreeSet::new();
    merged.extend(tr_set.iter().cloned());
    merged.extend(mk_set.iter().cloned());
    if merged.is_empty() {
        return Err(crate::genedp_common::invalid(format!(
            "日期 {date} 白名单与 Level2 目录无任何交集股票"
        )));
    }
    Ok(merged
        .into_iter()
        .map(|c| {
            let has_tx = tr_set.contains(&c);
            let has_mk = mk_set.contains(&c);
            (c, has_tx, has_mk)
        })
        .collect())
}

struct SzBaMapCache {
    cal_path: String,
    sym_path: String,
    dates: Arc<Vec<i32>>,
    codes: Arc<Vec<String>>,
}

fn load_szba_maps() -> std::io::Result<(Arc<Vec<i32>>, Arc<Vec<String>>)> {
    static MAP_CACHE: OnceLock<Mutex<Option<SzBaMapCache>>> = OnceLock::new();
    let cal_path = crate::genedp_common::vars_file("SzBa/calendar_map.csv");
    let sym_path = crate::genedp_common::vars_file("SzBa/symbol_map.csv");
    let lock = MAP_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some(ref entry) = *guard {
            if entry.cal_path == cal_path && entry.sym_path == sym_path {
                return Ok((Arc::clone(&entry.dates), Arc::clone(&entry.codes)));
            }
        }
    }
    let cal = std::fs::read_to_string(&cal_path)?;
    let sym = std::fs::read_to_string(&sym_path)?;
    let mut dates = Vec::with_capacity(7000);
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
    let mut codes = Vec::with_capacity(6000);
    for line in sym.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw = trimmed.split(',').next().unwrap_or("").trim();
        codes.push(format!("{raw:0>6}"));
    }
    let dates_arc = Arc::new(dates);
    let codes_arc = Arc::new(codes);
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(SzBaMapCache {
            cal_path,
            sym_path,
            dates: Arc::clone(&dates_arc),
            codes: Arc::clone(&codes_arc),
        });
    }
    Ok((dates_arc, codes_arc))
}

/// 读取指定交易日（`≤ date` 最近一行）的申万一级行业映射（6 位裸代码 → 行业编号 `1..=31`；未知/NaN 股票不写入或视为 `0`）。
///
/// 源头：`/ssd_data/data/vars/SzBa/industry.h5`（通过 `RUST_PYFUNC_VARS_DIR` 可覆盖）。
/// 线程安全：内部使用静态互斥锁串行访问 HDF5 C 库句柄，且单日仅在横截面并行外层调用一次（耗时 < 2ms）。
pub fn load_industry_map_for_date(date: i64) -> std::io::Result<HashMap<String, u8>> {
    static HDF5_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let (sz_dates, sz_codes) = load_szba_maps()?;
    let d32 = date as i32;
    let p = sz_dates.partition_point(|&d| d <= d32);
    if p == 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("SzBa/industry.h5: date {date} earlier than calendar_map start"),
        ));
    }
    let row = p - 1;
    let ind_path = crate::genedp_common::vars_file("SzBa/industry.h5");
    let ind_vals: Vec<f64> = {
        let _guard = HDF5_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .map_err(|_| Error::new(ErrorKind::Other, "SzBa HDF5 mutex poisoned"))?;
        let file = hdf5::File::open(&ind_path)
            .map_err(|e| Error::new(ErrorKind::Other, format!("hdf5 open {ind_path}: {e}")))?;
        let ds = file
            .dataset("data")
            .map_err(|e| Error::new(ErrorKind::Other, format!("hdf5 ds {ind_path}: {e}")))?;
        let arr: Array2<f64> = ds
            .read_slice_2d(s![row..row + 1, ..sz_codes.len()])
            .map_err(|e| Error::new(ErrorKind::Other, format!("hdf5 slice {ind_path}: {e}")))?;
        arr.into_raw_vec()
    };

    let mut ind_by_code = HashMap::with_capacity(sz_codes.len());
    for (c, &v) in sz_codes.iter().zip(ind_vals.iter()) {
        if v.is_finite() && v >= 1.0 && v <= 31.0 {
            ind_by_code.insert(c.clone(), v.round() as u8);
        }
    }
    Ok(ind_by_code)
}
