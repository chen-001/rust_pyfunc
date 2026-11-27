//! 统一委托给 `crate::fast_csv_reader` 双精度标准读取与文件大小查询（消除重复 CSV 解析与页缓存泄漏）。
#![allow(dead_code)]

pub use crate::fast_csv_reader::{
    transaction_csv_file_size, MarketRecordF64 as MarketRecord, TradeRecordF64 as TradeRecord,
};

#[inline]
pub fn read_trade_fast(code: &str, date: i64) -> std::io::Result<Vec<TradeRecord>> {
    crate::fast_csv_reader::read_trade_f64_inner(code, date, false, true)
}

#[inline]
pub fn read_trade_fast_inner(
    code: &str,
    date: i64,
    with_retreat: bool,
    with_afternoon_adjust: bool,
) -> std::io::Result<Vec<TradeRecord>> {
    crate::fast_csv_reader::read_trade_f64_inner(code, date, with_retreat, with_afternoon_adjust)
}
