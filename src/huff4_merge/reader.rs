//! 统一委托给 `crate::fast_csv_reader` 双精度标准读取与 256 KiB 分块流式逐行读取（消除重复 CSV 解析与页缓存泄漏）。
pub use crate::fast_csv_reader::{MarketRecordF64 as MarketRecord, TradeRecordF64 as TradeRecord};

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

#[inline]
pub fn with_transaction_csv_lines<F: FnMut(&[u8])>(
    code: &str,
    date: i64,
    on_line: F,
) -> std::io::Result<()> {
    crate::fast_csv_reader::with_transaction_csv_lines(code, date, on_line)
}

#[inline]
pub fn with_market_csv_lines<F: FnMut(&[u8])>(
    code: &str,
    date: i64,
    on_line: F,
) -> std::io::Result<()> {
    crate::fast_csv_reader::with_market_csv_lines(code, date, on_line)
}

#[inline]
pub fn transaction_csv_file_size(code: &str, date: i64) -> u64 {
    crate::fast_csv_reader::transaction_csv_file_size(code, date)
}

#[inline]
pub fn market_csv_file_size(code: &str, date: i64) -> u64 {
    crate::fast_csv_reader::market_csv_file_size(code, date)
}
