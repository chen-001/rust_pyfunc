//! 统一委托给 `crate::fast_csv_reader` 双精度标准读取与 1 MiB 流式分块读取
//! （单次打开 + `POSIX_FADV_SEQUENTIAL` + 线程缓冲复用 + 无条件 `POSIX_FADV_DONTNEED` 页缓存释放）。
#![allow(dead_code)]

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
pub fn with_transaction_csv_chunks<F: FnMut(&[u8]) -> bool>(
    code: &str,
    date: i64,
    on_chunk: F,
) -> std::io::Result<()> {
    crate::fast_csv_reader::with_transaction_csv_chunks(code, date, on_chunk)
}

#[inline]
pub fn with_market_csv_chunks<F: FnMut(&[u8]) -> bool>(
    code: &str,
    date: i64,
    on_chunk: F,
) -> std::io::Result<()> {
    crate::fast_csv_reader::with_market_csv_chunks(code, date, on_chunk)
}
