//! 高速 CSV 读取器：替代 pandas.read_csv 的 Rust 多线程实现。
//!
//! 设计目标（run_factor_pipeline 优化方案 Phase 1）：
//! - 用 memmap2 内存映射文件，热数据走 OS page cache
//! - 大文件按字节块切分，rayon 并行解析（消除 pandas 单线程瓶颈）
//! - 读取时即完成全部预处理：flag!=32 过滤、exchtime→epoch 秒、下午时段平移
//! - 列裁剪：只解析 hm90.go 等流水线需要的 7 列
//! - 输出连续内存的 Vec<TradeRecord>，对后续 Rust 算法友好（零拷贝）
//!
//! 与 python/rust_pyfunc/trading_data_utils.py 中 read_trade 的语义对齐：
//!   read_trade(symbol, date, with_retreat=0) 返回 DataFrame，列含
//!   exchtime(已转 Timestamp)/price/volume/turnover/flag/index/localtime/ask_order/bid_order
//!   - with_retreat=0 (默认)：过滤 flag!=32
//!   - exchtime 由微秒整数转为 Timestamp（= 微秒/1e6 秒 + 1970-01-01 08:00:00 偏移）
//!   - 不做 adjust_afternoon（那由调用方显式调用）
//!
//! 本模块的 read_trade_fast 直接返回 epoch 秒（float64），跳过 Timestamp 往返转换。
//! adjust_afternoon 由参数 with_afternoon_adjust 控制，读取时直接平移（避免 pandas 索引操作）。

use memmap2::Mmap;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cell::RefCell;
use std::fs::File;
use std::io::Read;

/// 每个工作线程复用一块原始字节缓冲，消除千万次小文件读取中的重复内存分配、扩容拷贝和无意义 UTF-8 校验。
/// 2024~2026 年逐笔 CSV 常在 16~40 MiB 区间，保留 32 MiB 并在超过 64 MiB 时缩回，避免高频 mmap/munmap 争抢 mm->mmap_lock。
const RETAINED_CSV_BUF_CAP: usize = 32 * 1024 * 1024;
const SHRINK_CSV_BUF_THRESHOLD: usize = 64 * 1024 * 1024;

thread_local! {
    static CSV_READ_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn read_file_bytes_with<T>(
    file: &mut File,
    file_size: usize,
    parse_fn: impl FnOnce(&[u8]) -> T,
) -> std::io::Result<T> {
    CSV_READ_BUF.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            let needed = file_size.saturating_add(64);
            if buf.capacity() < needed {
                buf.reserve(needed);
            }
            file.read_to_end(&mut buf)?;
            let out = parse_fn(&buf);
            buf.clear();
            if buf.capacity() > SHRINK_CSV_BUF_THRESHOLD {
                buf.shrink_to(RETAINED_CSV_BUF_CAP);
            }
            Ok(out)
        } else {
            let mut tmp = Vec::with_capacity(file_size.saturating_add(64));
            file.read_to_end(&mut tmp)?;
            Ok(parse_fn(&tmp))
        }
    })
}

/// 读完一个 Level2 文件后，直接复用已打开的文件句柄把它占的页缓存丢掉（不再二次 open）。
///
/// 背景（2026-10-16 实测）：批量跑 pipeline 时每个 (date, code) 文件只读一次，
/// 但读进来的干净页会一直留在页缓存里。计算任务的 cgroup 内存因此被顶到 1 TiB 硬上限
/// （memory.events 里 max 触发 3.15 亿次，compact_stall 峰值 105 次/秒），内核只能不停回收，
/// 表现为大量 kworker/mm_percpu_wq 与 kcompactd 活动（实测可运行内核线程 50~240 个）。
/// 读完马上 DONTNEED，页不再堆积，回收压力随之消失。
///
/// 注意：必须在 mmap 解除映射之后再调——映射还在时页丢不掉。
/// 丢缓存只是省内存的提示，失败不影响读取结果，所以这里不返回错误。
#[cfg(target_os = "linux")]
fn advise_sequential_file(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_sequential_file(_file: &File) {}

#[cfg(target_os = "linux")]
#[inline]
fn posix_fadvise_dontneed_now(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

/// 读完一个 Level2 文件后，把已打开的文件句柄交给本进程专属的 4 线程异步页缓存释放池
/// （有界队列 192 个句柄，远低于默认 `ulimit -n = 1024` 且瞬态页缓存 < 800 MiB/进程）：
/// - 50 个计算线程热路径只需 ~50ns 入队，彻底消除 400 并发下同时调 `POSIX_FADV_DONTNEED`
///   撞上 Linux 内核 512 核 `__lru_add_drain_all` 全局互斥锁队列拥堵（实测提速 3.5× 且页缓存净增 ~0）；
/// - 若队列短暂满载则退回原地同步 `POSIX_FADV_DONTNEED`，确保永不泄漏 FD 且页缓存严格受控。
#[cfg(target_os = "linux")]
fn drop_page_cache_file(file: File) {
    use std::sync::OnceLock;
    const DROP_WORKERS: usize = 4;
    const DROP_QUEUE_CAP: usize = 192;

    static DROP_TX: OnceLock<Option<crossbeam::channel::Sender<File>>> = OnceLock::new();
    let tx_opt = DROP_TX.get_or_init(|| {
        let (tx, rx) = crossbeam::channel::bounded::<File>(DROP_QUEUE_CAP);
        let mut spawned = 0usize;
        for i in 0..DROP_WORKERS {
            let rx_c = rx.clone();
            let res = std::thread::Builder::new()
                .name(format!("l2-fadv-drop-{i}"))
                .stack_size(256 * 1024)
                .spawn(move || {
                    while let Ok(f) = rx_c.recv() {
                        posix_fadvise_dontneed_now(&f);
                        drop(f);
                    }
                });
            if res.is_ok() {
                spawned += 1;
            }
        }
        if spawned > 0 {
            Some(tx)
        } else {
            None
        }
    });

    if let Some(tx) = tx_opt {
        if let Err(crossbeam::channel::TrySendError::Full(f) | crossbeam::channel::TrySendError::Disconnected(f)) =
            tx.try_send(file)
        {
            posix_fadvise_dontneed_now(&f);
            drop(f);
        }
    } else {
        posix_fadvise_dontneed_now(&file);
        drop(file);
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_page_cache_file(_file: File) {}

#[inline(always)]
fn trim_trailing_cr(line: &[u8]) -> &[u8] {
    let len = line.len();
    if len > 0 && line[len - 1] == b'\r' {
        &line[..len - 1]
    } else {
        line
    }
}

const STREAM_CHUNK_BUF_SIZE: usize = 256 * 1024;
const STREAM_CHUNK_SHRINK_THRESHOLD: usize = 1024 * 1024;

thread_local! {
    static CSV_STREAM_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn stream_file_lines_into<F: FnMut(&[u8])>(
    file: &mut File,
    buf: &mut Vec<u8>,
    mut on_line: F,
) -> std::io::Result<()> {
    advise_sequential_file(file);
    if buf.len() < STREAM_CHUNK_BUF_SIZE {
        buf.resize(STREAM_CHUNK_BUF_SIZE, 0);
    }
    let mut valid_len = 0usize;
    loop {
        let n = file.read(&mut buf[valid_len..])?;
        if n == 0 {
            if valid_len > 0 {
                on_line(trim_trailing_cr(&buf[..valid_len]));
            }
            break;
        }
        valid_len += n;
        let mut pos = 0usize;
        while let Some(rel) = memchr::memchr(b'\n', &buf[pos..valid_len]) {
            let end = pos + rel;
            on_line(trim_trailing_cr(&buf[pos..end]));
            pos = end + 1;
        }
        let rem = valid_len - pos;
        if rem > 0 {
            if rem == buf.len() {
                buf.resize(buf.len() * 2, 0);
            } else {
                buf.copy_within(pos..valid_len, 0);
            }
        }
        valid_len = rem;
    }
    if buf.len() > STREAM_CHUNK_SHRINK_THRESHOLD {
        buf.truncate(STREAM_CHUNK_BUF_SIZE);
        buf.shrink_to(STREAM_CHUNK_BUF_SIZE);
    }
    Ok(())
}

fn stream_file_lines_tls<F: FnMut(&[u8])>(
    file: &mut File,
    on_line: F,
) -> std::io::Result<()> {
    CSV_STREAM_BUF.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            stream_file_lines_into(file, &mut buf, on_line)
        } else {
            let mut tmp = vec![0u8; STREAM_CHUNK_BUF_SIZE];
            stream_file_lines_into(file, &mut tmp, on_line)
        }
    })
}

/// 单条逐笔成交记录（已预处理）。
///
/// 字段顺序与 hm90.go 的 prepare() 中 np.column_stack 顺序一致：
///   [time, price, volume, turnover, flag, bid_order, ask_order]
/// 其中 time 为 epoch 秒（float64，与 prepare 中 exchtime.astype(int64)//1e9 一致）。
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct TradeRecord {
    /// 成交时间，epoch 秒（exchtime 微秒整数 / 1e6，整数秒精度）
    pub time_sec: f32,
    /// 成交时间，epoch 微秒（time_sec 的精确版，含 8h 偏移 + 下午前移）。
    /// time_sec 在 2025 年 epoch(1.7e9) 附近 f32 精度仅 ±128s，无法做毫秒级窗口对齐；
    /// 需要精确时间（窗口二分、延迟区间）的因子请用 time_us。
    pub time_us: i64,
    pub price: f32,
    pub volume: f32,
    pub turnover: f32,
    /// 成交标志（i32）：66=主买, 83=主卖, 32=撤单（已被过滤）
    pub flag: i32,
    pub bid_order: i64,
    pub ask_order: i64,
}

/// adjust_afternoon 的默认时间窗口（only_inday=1）。
/// 上午保留 [09:30:00, 11:30:00]；下午 [13:00:00, 14:57:00] 整体前移 90 分钟。
const AFTERNOON_START_SEC: i64 = 13 * 3600; // 13:00:00 当天零点起的秒数
const AFTERNOON_END_SEC: i64 = 14 * 3600 + 57 * 60; // 14:57:00
const MORNING_START_SEC: i64 = 9 * 3600 + 30 * 60; // 09:30:00
const MORNING_END_SEC: i64 = 11 * 3600 + 30 * 60; // 11:30:00
const AFTERNOON_SHIFT_SEC: i64 = 90 * 60; // 下午时段前移 90 分钟

/// 列在 CSV 中的 0-based 索引（与 transaction CSV 头一致）。
///   symbol,datetime,date,time,exchtime,localtime,index,price,volume,turnover,flag,order_type,func_code,ask_order,bid_order
///     0      1     2    3      4         5       6     7      8       9       10     11         12        13        14
const COL_EXCHTIME: usize = 4;
const COL_PRICE: usize = 7;
const COL_VOLUME: usize = 8;
const COL_TURNOVER: usize = 9;
const COL_FLAG: usize = 10;
const COL_ASK_ORDER: usize = 13;
const COL_BID_ORDER: usize = 14;

/// resolve 股票数据路径，复用 read_trade 的多路径搜索逻辑。
///
/// 优先级（见 crate::data_paths）：pipeline 参数 data_root > RUST_PYFUNC_LEVEL2_ROOT
/// > 旧变量 RUST_PYFUNC_LEVEL2_PATH > /ssd_data/stock > /nas197/binary/stock/sz_alpha/stock。
/// 显式指定数据目录时只查该目录，不回退。
fn open_stock_file(date: i64, subdir: &str, filename: &str) -> std::io::Result<File> {
    let roots = crate::data_paths::level2_roots();
    let date_str = date.to_string();
    let mut first_other_err: Option<std::io::Error> = None;
    for root in &roots {
        let p = root.join(&date_str).join(subdir).join(filename);
        match File::open(&p) {
            Ok(f) => return Ok(f),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                first_other_err.get_or_insert(e);
            }
        }
    }
    if let Some(err) = first_other_err {
        return Err(err);
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!(
            "股票数据文件未找到: date={date}, subdir={subdir}, file={filename}, 查找根目录={:?}",
            roots
                .iter()
                .map(|r| r.display().to_string())
                .collect::<Vec<_>>()
        ),
    ))
}

/// 统一底层 Level2 文件字节读取入口（按 date + subdir + filename 解析路径）：
/// - 单次 `File::open`（省去前置 `exists()` 与二次打开）
/// - 复用线程局部 `Vec<u8>` 缓冲（免堆重分配与 UTF-8 校验，超大文件后自动缩回 8 MiB）
/// - 解析闭包返回后**无条件**调用 `POSIX_FADV_DONTNEED` 释放 OS 页缓存
///
/// 仓库内所有需要自定义列裁剪/特殊行序（如旧框架 `hmXXX` 复现）的模块，
/// 必须通过本函数或其包装器读取原始字节，禁止自行 `File::open` / `std::fs::read`。
pub fn with_stock_csv_bytes<T>(
    date: i64,
    subdir: &str,
    filename: &str,
    parse_fn: impl FnOnce(&[u8]) -> T,
) -> std::io::Result<T> {
    let mut file = open_stock_file(date, subdir, filename)?;
    let file_size = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let res = read_file_bytes_with(&mut file, file_size, parse_fn);
    drop_page_cache_file(file);
    res
}

/// 统一底层逐笔成交（`transaction`）原始字节读取入口。
#[inline]
pub fn with_transaction_csv_bytes<T>(
    code: &str,
    date: i64,
    parse_fn: impl FnOnce(&[u8]) -> T,
) -> std::io::Result<T> {
    let filename = format!("{}_{}_transaction.csv", code, date);
    with_stock_csv_bytes(date, "transaction", &filename, parse_fn)
}

/// 统一底层盘口快照（`market_data`）原始字节读取入口。
#[inline]
pub fn with_market_csv_bytes<T>(
    code: &str,
    date: i64,
    parse_fn: impl FnOnce(&[u8]) -> T,
) -> std::io::Result<T> {
    let filename = format!("{}_{}_market_data.csv", code, date);
    with_stock_csv_bytes(date, "market_data", &filename, parse_fn)
}

/// 统一底层 Level2 文件字符串视图读取入口（复用线程局部字节缓冲，零 `String` 分配，读后立即释放页缓存）。
pub fn with_stock_csv_str<T>(
    date: i64,
    subdir: &str,
    filename: &str,
    parse_fn: impl FnOnce(&str) -> T,
) -> std::io::Result<T> {
    let mut file = open_stock_file(date, subdir, filename)?;
    let file_size = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let res = read_file_bytes_with(&mut file, file_size, |bytes| {
        std::str::from_utf8(bytes)
            .map(parse_fn)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    });
    drop_page_cache_file(file);
    res?
}

/// 统一底层逐笔成交（`transaction`）字符串视图读取入口。
#[inline]
pub fn with_transaction_csv_str<T>(
    code: &str,
    date: i64,
    parse_fn: impl FnOnce(&str) -> T,
) -> std::io::Result<T> {
    let filename = format!("{}_{}_transaction.csv", code, date);
    with_stock_csv_str(date, "transaction", &filename, parse_fn)
}

/// 统一底层盘口快照（`market_data`）字符串视图读取入口。
#[inline]
pub fn with_market_csv_str<T>(
    code: &str,
    date: i64,
    parse_fn: impl FnOnce(&str) -> T,
) -> std::io::Result<T> {
    let filename = format!("{}_{}_market_data.csv", code, date);
    with_stock_csv_str(date, "market_data", &filename, parse_fn)
}


/// 统一底层按显式路径读取 Level2 CSV 原始字节（供已通过 `read_dir` 拿到 `Path` 的模块复用）：
/// 单次 `File::open` + 线程局部字节缓冲复用 + 读后立即 `POSIX_FADV_DONTNEED` 丢弃页缓存。
pub fn with_csv_path_bytes<T>(
    path: &std::path::Path,
    parse_fn: impl FnOnce(&[u8]) -> T,
) -> std::io::Result<T> {
    let mut file = File::open(path)?;
    let file_size = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let res = read_file_bytes_with(&mut file, file_size, parse_fn);
    drop_page_cache_file(file);
    res
}

/// 统一底层 Level2 文件流式逐行读取入口（256 KiB L2 缓存常驻固定块，零整文件分配）：
/// - 单次 `File::open` + `POSIX_FADV_SEQUENTIAL` 预读提示
/// - 复用线程局部 256 KiB 分块缓冲逐行扫描（`memchr`），避免超大文件堆扩容
/// - 读取完成后无条件调用 `POSIX_FADV_DONTNEED` 释放 OS 页缓存
pub fn with_stock_csv_lines<F: FnMut(&[u8])>(
    date: i64,
    subdir: &str,
    filename: &str,
    on_line: F,
) -> std::io::Result<()> {
    let mut file = open_stock_file(date, subdir, filename)?;
    let res = stream_file_lines_tls(&mut file, on_line);
    drop_page_cache_file(file);
    res
}

/// 统一底层逐笔成交（`transaction`）流式逐行读取入口（256 KiB 分块 + `POSIX_FADV_DONTNEED`）。
#[inline]
pub fn with_transaction_csv_lines<F: FnMut(&[u8])>(
    code: &str,
    date: i64,
    on_line: F,
) -> std::io::Result<()> {
    let filename = format!("{}_{}_transaction.csv", code, date);
    with_stock_csv_lines(date, "transaction", &filename, on_line)
}

/// 统一底层盘口快照（`market_data`）流式逐行读取入口（256 KiB 分块 + `POSIX_FADV_DONTNEED`）。
#[inline]
pub fn with_market_csv_lines<F: FnMut(&[u8])>(
    code: &str,
    date: i64,
    on_line: F,
) -> std::io::Result<()> {
    let filename = format!("{}_{}_market_data.csv", code, date);
    with_stock_csv_lines(date, "market_data", &filename, on_line)
}

/// 统一底层按显式路径流式逐行读取 Level2 CSV（256 KiB 分块 + `POSIX_FADV_DONTNEED`）。
pub fn with_csv_path_lines<F: FnMut(&[u8])>(
    path: &std::path::Path,
    on_line: F,
) -> std::io::Result<()> {
    let mut file = File::open(path)?;
    let res = stream_file_lines_tls(&mut file, on_line);
    drop_page_cache_file(file);
    res
}

const STREAM_CHUNK_1M_SIZE: usize = 1024 * 1024;
const STREAM_CHUNK_1M_SHRINK_THRESHOLD: usize = 4 * 1024 * 1024;

thread_local! {
    static CSV_CHUNK_1M_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn stream_file_chunks_into<F: FnMut(&[u8]) -> bool>(
    file: &mut File,
    buf: &mut Vec<u8>,
    mut on_chunk: F,
) -> std::io::Result<()> {
    advise_sequential_file(file);
    if buf.len() < STREAM_CHUNK_1M_SIZE {
        buf.resize(STREAM_CHUNK_1M_SIZE, 0);
    }
    let mut carry = 0usize;
    loop {
        if carry == buf.len() {
            let new_len = buf.len() * 2;
            buf.resize(new_len, 0);
        }
        let n = match file.read(&mut buf[carry..]) {
            Ok(n) => n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n == 0 {
            if carry > 0 {
                let _ = on_chunk(&buf[..carry]);
            }
            break;
        }
        let end = carry + n;
        if let Some(last_nl) = memchr::memrchr(b'\n', &buf[..end]) {
            let keep_going = on_chunk(&buf[..last_nl]);
            if !keep_going {
                break;
            }
            let rem = end - (last_nl + 1);
            if rem > 0 {
                buf.copy_within((last_nl + 1)..end, 0);
            }
            carry = rem;
        } else {
            carry = end;
        }
    }
    if buf.len() > STREAM_CHUNK_1M_SHRINK_THRESHOLD {
        buf.truncate(STREAM_CHUNK_1M_SIZE);
        buf.shrink_to(STREAM_CHUNK_1M_SIZE);
    }
    Ok(())
}

fn stream_file_chunks_tls<F: FnMut(&[u8]) -> bool>(
    file: &mut File,
    on_chunk: F,
) -> std::io::Result<()> {
    CSV_CHUNK_1M_BUF.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            stream_file_chunks_into(file, &mut buf, on_chunk)
        } else {
            let mut tmp = vec![0u8; STREAM_CHUNK_1M_SIZE];
            stream_file_chunks_into(file, &mut tmp, on_chunk)
        }
    })
}

/// 统一底层 Level2 文件按完整行对齐的 1 MiB 流式分块读取入口（支持回调返回 `false` 提前退出）：
/// - 单次 `File::open` + `POSIX_FADV_SEQUENTIAL`
/// - 复用线程局部 1 MiB 固定块缓冲，每次回调传入以 `\n` 截断的完整行块（不含尾部 `\n`）
/// - 无论正常完成或提前退出，均无条件调用 `POSIX_FADV_DONTNEED` 释放 OS 页缓存
pub fn with_stock_csv_chunks<F: FnMut(&[u8]) -> bool>(
    date: i64,
    subdir: &str,
    filename: &str,
    on_chunk: F,
) -> std::io::Result<()> {
    let mut file = open_stock_file(date, subdir, filename)?;
    let res = stream_file_chunks_tls(&mut file, on_chunk);
    drop_page_cache_file(file);
    res
}

/// 统一底层逐笔成交（`transaction`）1 MiB 对齐分块流式读取入口（支持早退 + `POSIX_FADV_DONTNEED`）。
#[inline]
pub fn with_transaction_csv_chunks<F: FnMut(&[u8]) -> bool>(
    code: &str,
    date: i64,
    on_chunk: F,
) -> std::io::Result<()> {
    let filename = format!("{}_{}_transaction.csv", code, date);
    with_stock_csv_chunks(date, "transaction", &filename, on_chunk)
}

/// 统一底层盘口快照（`market_data`）1 MiB 对齐分块流式读取入口（支持早退 + `POSIX_FADV_DONTNEED`）。
#[inline]
pub fn with_market_csv_chunks<F: FnMut(&[u8]) -> bool>(
    code: &str,
    date: i64,
    on_chunk: F,
) -> std::io::Result<()> {
    let filename = format!("{}_{}_market_data.csv", code, date);
    with_stock_csv_chunks(date, "market_data", &filename, on_chunk)
}

/// 查询某只股票 Level2 文件字节长度（供 LPT 负载均衡按文件大小降序调度，不读文件内容）。
#[inline]
pub fn stock_csv_file_size(date: i64, subdir: &str, filename: &str) -> u64 {
    let roots = crate::data_paths::level2_roots();
    let date_str = date.to_string();
    for root in &roots {
        let p = root.join(&date_str).join(subdir).join(filename);
        if let Ok(meta) = std::fs::metadata(&p) {
            return meta.len();
        }
    }
    0
}

/// 查询某只股票逐笔成交文件大小（字节），缺失返回 0。
#[inline]
pub fn transaction_csv_file_size(code: &str, date: i64) -> u64 {
    let filename = format!("{}_{}_transaction.csv", code, date);
    stock_csv_file_size(date, "transaction", &filename)
}

/// 查询某只股票盘口快照文件大小（字节），缺失返回 0。
#[inline]
pub fn market_csv_file_size(code: &str, date: i64) -> u64 {
    let filename = format!("{}_{}_market_data.csv", code, date);
    stock_csv_file_size(date, "market_data", &filename)
}

/// 把代码字段规范成“去掉前导 0 的纯数字”，用于按数值比较股票代码。
/// 去掉首尾空格和末尾的 ".0"/".00" 这类小数写法；不是纯数字时返回 None。
/// 全是 0 时保留一个 "0"。
#[inline]
fn normalize_symbol_digits(bytes: &[u8]) -> Option<&[u8]> {
    let mut s = bytes;
    while let [b' ', rest @ ..] = s {
        s = rest;
    }
    while let [rest @ .., b' '] = s {
        s = rest;
    }
    if let Some(dot) = s.iter().position(|&b| b == b'.') {
        if !s[dot + 1..].iter().all(|&b| b == b'0') {
            return None;
        }
        s = &s[..dot];
    }
    if s.is_empty() || !s.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let first_nonzero = s.iter().position(|&b| b != b'0').unwrap_or(s.len() - 1);
    Some(&s[first_nonzero..])
}

/// 判断 CSV 第 0 列（symbol）是否就是本只股票。
///
/// 2016 年部分日期的逐笔、盘口文件把 "000001" 写成 "1"，按原始字节比会把 0 开头的
/// 深市股票整只丢掉，所以这里按数值比较："1"、"000001"、"1.0" 都算 000001。
/// 字节完全相同时直接返回，正常日期不多花时间。
#[inline]
pub(crate) fn symbol_field_matches(field: &[u8], code: &str) -> bool {
    let code = code.as_bytes();
    if field == code {
        return true;
    }
    match (normalize_symbol_digits(field), normalize_symbol_digits(code)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// 手写快速解析 i64（比 std::from_str 快，无 Unicode 校验开销）。
/// 输入为纯 ASCII 数字字节切片，允许前导空格。
#[inline]
fn parse_i64_fast(bytes: &[u8]) -> i64 {
    let mut neg = false;
    let mut i = 0;
    // 跳过前导空白
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let mut val: i64 = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c < b'0' || c > b'9' {
            break;
        }
        val = val * 10 + (c - b'0') as i64;
        i += 1;
    }
    if neg {
        -val
    } else {
        val
    }
}

/// 手写快速解析 f64。优先尝试整数快速路径，失败再走 std 解析。
#[inline]
fn parse_f64_fast(bytes: &[u8]) -> f64 {
    // 快速整数路径（无小数点、无 e/E、无 inf/nan）
    let mut has_dot = false;
    let mut has_exp = false;
    let mut all_digits_or_sign = true;
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'.' {
            has_dot = true;
            continue;
        }
        if c == b'e' || c == b'E' {
            has_exp = true;
            continue;
        }
        if c == b'-' || c == b'+' {
            // 仅首位或 e 后允许
            if i != 0 && bytes[i - 1] != b'e' && bytes[i - 1] != b'E' {
                all_digits_or_sign = false;
                break;
            }
            continue;
        }
        if c < b'0' || c > b'9' {
            all_digits_or_sign = false;
            break;
        }
    }
    if all_digits_or_sign && !has_exp {
        if !has_dot {
            // 纯整数
            return parse_i64_fast(bytes) as f64;
        }
        // 含小数点：手动解析
        return parse_decimal_fast(bytes);
    }
    // 退化到 std（处理科学计数、inf、nan、空串等）
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

/// 手写小数 f64 解析（如 "12.34"、"-0.00001"）。
#[inline]
fn parse_decimal_fast(bytes: &[u8]) -> f64 {
    let mut i = 0;
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'-') {
        neg = true;
        i += 1;
    } else if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
    }
    let mut int_part: f64 = 0.0;
    while i < bytes.len() && bytes[i] >= b'0' && bytes[i] <= b'9' {
        int_part = int_part * 10.0 + (bytes[i] - b'0') as f64;
        i += 1;
    }
    let mut frac: f64 = 0.0;
    let mut frac_scale: f64 = 1.0;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i] >= b'0' && bytes[i] <= b'9' {
            frac = frac * 10.0 + (bytes[i] - b'0') as f64;
            frac_scale *= 10.0;
            i += 1;
        }
    }
    let mut result = int_part + frac / frac_scale;
    if neg {
        result = -result;
    }
    result
}

/// 解析单行（不带回车换行），返回 Option<TradeRecord>（None 表示被过滤或空行）。
///
/// with_retreat=false 时过滤 flag==32；exchtime 微秒整数转 epoch 秒；
/// with_afternoon_adjust=true 时做下午时段平移（时间超出 [09:30,11:30]∪[13:00,14:57] 的行被过滤）。
/// code/date 用于剔除混入文件的非本股票、非本日期行（symbol 列按数值比（"1" 与 "000001" 视为同一只），date 列解析成整数再比，
/// 覆盖 "20251031" 与 "20251031.0" 两种写法）。
#[inline]
fn parse_line(
    line: &[u8],
    with_retreat: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Option<TradeRecord> {
    if line.is_empty() {
        return None;
    }
    // 按逗号切分字段。已知结构 15 列，用游标遍历避免分配 Vec。
    // 我们需要的列：4(exchtime), 7(price), 8(volume), 9(turnover), 10(flag), 13(ask_order), 14(bid_order)
    let mut fields: [&[u8]; 15] = [&[][..]; 15];
    let mut start = 0usize;
    let mut col = 0usize;
    for i in memchr::memchr_iter(b',', line) {
        if col < 15 {
            fields[col] = &line[start..i];
        }
        col += 1;
        start = i + 1;
    }
    if col < 15 {
        fields[col] = &line[start..];
    }

    // 非本股票 / 非本日期行直接丢（0=symbol, 2=date）。
    // date 列先解析成数值再比较：部分文件写 "20251031.0"，按字节比会误杀整份文件。
    if !symbol_field_matches(fields[0], code) || parse_i64_fast(fields[2]) != date {
        return None;
    }

    // 解析 flag
    let flag_bytes = fields[COL_FLAG];
    let flag = if flag_bytes.is_empty() {
        0
    } else {
        parse_i64_fast(flag_bytes) as i32
    };
    // flag==32 过滤：仅当 with_retreat=false。
    // 必须先解析再比较: CSV 里这一列写的是浮点（"32.0" / "66.0" / "83.0"），
    // 用字节精确比较 b"32" 永远匹配不上，撤单会全部漏进矩阵。
    // 2026-10 修正: 修正前撤单占全部记录的 17%（20251031 实测 Σcnt 里 17.1% 是撤单），
    // 它们没有主动方向，会让"主买+主卖"与"全部"对不上，也污染所有 28 张矩阵。
    if !with_retreat && flag == 32 {
        return None;
    }

    build_trade_record(
        parse_i64_fast(fields[COL_EXCHTIME]),
        parse_f64_fast(fields[COL_PRICE]) as f32,
        parse_f64_fast(fields[COL_VOLUME]) as f32,
        parse_f64_fast(fields[COL_TURNOVER]) as f32,
        flag,
        parse_i64_fast(fields[COL_BID_ORDER]),
        parse_i64_fast(fields[COL_ASK_ORDER]),
        with_afternoon_adjust,
    )
}

/// 由已解析出的字段构造 TradeRecord；None 表示该行被过滤（表头、无效时间、非盘中）。
///
/// parse_line（读磁盘）与 py_anneal_volume_from_data（Python 传数组）共用这一处，
/// 保证「Rust 自己读数据」和「Python 读好数据传进来」两条路径逐位一致。
///
/// exchtime_us：原始 Level2 transaction.csv 的 exchtime 列（epoch 微秒，UTC）。
/// 与 read_trade + hm90.go 的 prepare() 语义对齐：
///   read_trade: exchtime = to_timedelta(微秒/1e6) + Timestamp('1970-01-01 08:00:00')
///   prepare:    time_sec = exchtime.astype(int64) // 1e9
///             = (微秒数*1000 + 28800e9) // 1e9   （Timestamp int64 是纳秒）
///             = (微秒数 + 28800e6) // 1e6         （整除截断小数部分）
/// 故输出 = (exchtime_us + 28800_000_000) / 1_000_000 的整数部分。
pub fn build_trade_record(
    exchtime_us: i64,
    price: f32,
    volume: f32,
    turnover: f32,
    flag: i32,
    bid_order: i64,
    ask_order: i64,
    with_afternoon_adjust: bool,
) -> Option<TradeRecord> {
    // 跳过 CSV 表头及无效时间行；未做 afternoon adjust 时也必须过滤。
    if exchtime_us == 0 {
        return None;
    }
    const EXCHANGE_OFFSET_US: i64 = 8 * 3600 * 1_000_000;
    let total_us = exchtime_us + EXCHANGE_OFFSET_US;

    // 精确微秒时间（含 afternoon 平移）。final_time_sec 由它派生为整数秒。
    // time_us 保留微秒精度，供需要毫秒级跨股时间对齐的因子使用。
    let final_time_us: Option<i64> = if with_afternoon_adjust {
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            // 下午时段：前移 90 分钟
            Some(total_us - AFTERNOON_SHIFT_SEC * 1_000_000)
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            // 上午时段：保留
            Some(total_us)
        } else {
            // 集合竞价前或收盘后：过滤
            None
        }
    } else {
        Some(total_us)
    };
    let final_time_us = final_time_us?;
    let final_time_sec = (final_time_us / 1_000_000) as f64;

    Some(TradeRecord {
        time_sec: final_time_sec as f32,
        time_us: final_time_us,
        price,
        volume,
        turnover,
        flag,
        bid_order,
        ask_order,
    })
}

/// 在字节切片中找到第 N 个换行符后的位置（作为并行块起点）。
/// 返回该换行符之后第一个字节的索引（确保不在行中间切分）。
fn find_line_boundary(data: &[u8], approx_pos: usize) -> usize {
    if approx_pos >= data.len() {
        return data.len();
    }
    // 从 approx_pos 向后找第一个 \n，返回其后位置
    let search = &data[approx_pos..];
    match search.iter().position(|&b| b == b'\n') {
        Some(offset) => approx_pos + offset + 1,
        None => data.len(),
    }
}

/// 内部核心：读 transaction CSV → Vec<TradeRecord>。
///
/// - `with_retreat`: true 保留 flag==32 的撤单记录；false 过滤（与 read_trade 默认一致）
/// - `with_afternoon_adjust`: true 则读时做 adjust_afternoon 平移并过滤非盘中数据
/// - `parallel_threshold`: 文件大于此字节数时启用多线程并行解析（默认 8MB）
pub fn read_trade_fast_inner(
    code: &str,
    date: i64,
    with_retreat: bool,
    with_afternoon_adjust: bool,
    parallel_threshold: usize,
) -> std::io::Result<Vec<TradeRecord>> {
    let filename = format!("{}_{}_transaction.csv", code, date);
    let mut file = open_stock_file(date, "transaction", &filename)?;
    let file_size = file.metadata()?.len() as usize;

    // 小文件（或外层禁用嵌套 rayon 时 parallel_threshold=usize::MAX）直接复用单句柄 + 原始字节缓冲，避免 mmap/二次 open/UTF-8 校验
    if file_size < parallel_threshold {
        let out = read_file_bytes_with(&mut file, file_size, |bytes| {
            parse_chunk(bytes, with_retreat, with_afternoon_adjust, code, date)
        })?;
        drop_page_cache_file(file);
        return Ok(out);
    }

    // 大文件用 mmap + 多线程并行解析
    let mmap = unsafe { Mmap::map(&file)? };
    let data = &mmap[..];

    // 跳过表头行
    let body_start = data
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| p + 1)
        .unwrap_or(0);

    // 切分块数：基于文件大小和可用 CPU 数决定，避免过度切分
    let n_threads = rayon::current_num_threads().min(32).max(1);
    let chunk_size = (data.len() - body_start) / n_threads + 1;

    let chunks: Vec<(usize, usize)> = (0..n_threads)
        .map(|i| {
            let start = body_start + i * chunk_size;
            let raw_end = start + chunk_size;
            let start = if i == 0 {
                start
            } else {
                find_line_boundary(data, start)
            };
            let end = if i == n_threads - 1 {
                data.len()
            } else {
                find_line_boundary(data, raw_end.min(data.len()))
            };
            (start.min(end), end)
        })
        .filter(|(s, e)| s < e)
        .collect();

    // 并行解析各块
    let mut partials: Vec<Vec<TradeRecord>> = chunks
        .par_iter()
        .map(|&(s, e)| {
            parse_chunk(&data[s..e], with_retreat, with_afternoon_adjust, code, date)
        })
        .collect();

    // 合并结果（预分配总容量减少 reallocation）
    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut result = Vec::with_capacity(total);
    for p in partials.drain(..) {
        result.extend(p);
    }
    // 先解除映射，再丢页缓存（映射还在时页丢不掉）
    drop(mmap);
    drop_page_cache_file(file);
    Ok(result)
}

/// 解析一个字节块（可能含多行）→ Vec<TradeRecord>。
fn parse_chunk(
    data: &[u8],
    with_retreat: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Vec<TradeRecord> {
    // 估算行数（按平均行长）预分配
    let est_lines = data.len() / 80 + 1;
    let mut out = Vec::with_capacity(est_lines);
    let mut start = 0usize;
    for i in memchr::memchr_iter(b'\n', data) {
        let line = &data[start..i];
        // 去掉行尾 \r
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_line(line, with_retreat, with_afternoon_adjust, code, date) {
            out.push(rec);
        }
        start = i + 1;
    }
    // 处理最后一段（无结尾换行的情况）
    if start < data.len() {
        let line = &data[start..];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_line(line, with_retreat, with_afternoon_adjust, code, date) {
            out.push(rec);
        }
    }
    out
}

/// 将 Vec<TradeRecord> 转为 (n, 8) 的 f64 二维数组（含精确时间 time_us）。
///
/// 列顺序：在 (n,7) 基础上头部追加 time_us（epoch 微秒，含 8h 偏移 + 下午前移）：
///   [time_us, time_sec, price, volume, turnover, flag, bid_order, ask_order]
pub fn trade_records_to_array2_us(records: &[TradeRecord]) -> ndarray::Array2<f64> {
    let n = records.len();
    let mut arr = ndarray::Array2::<f64>::zeros((n, 8));
    for (i, r) in records.iter().enumerate() {
        arr[(i, 0)] = r.time_us as f64;
        arr[(i, 1)] = r.time_sec as f64;
        arr[(i, 2)] = r.price as f64;
        arr[(i, 3)] = r.volume as f64;
        arr[(i, 4)] = r.turnover as f64;
        arr[(i, 5)] = r.flag as f64;
        arr[(i, 6)] = r.bid_order as f64;
        arr[(i, 7)] = r.ask_order as f64;
    }
    arr
}

/// 将 Vec<TradeRecord> 转为 (n, 7) 的 f64 二维数组。
///
/// 列顺序与 hm90.go 的 prepare() 一致：
///   [time_sec, price, volume, turnover, flag, bid_order, ask_order]
/// （注意 hm90 prepare 中是 bid_order 在 ask_order 前）
pub fn trade_records_to_array2(records: &[TradeRecord]) -> ndarray::Array2<f64> {
    let n = records.len();
    let mut arr = ndarray::Array2::<f64>::zeros((n, 7));
    for (i, r) in records.iter().enumerate() {
        arr[(i, 0)] = r.time_sec as f64;
        arr[(i, 1)] = r.price as f64;
        arr[(i, 2)] = r.volume as f64;
        arr[(i, 3)] = r.turnover as f64;
        arr[(i, 4)] = r.flag as f64;
        arr[(i, 5)] = r.bid_order as f64;
        arr[(i, 6)] = r.ask_order as f64;
    }
    arr
}

// ============================================================================
// PyO3 接口层
// ============================================================================

/// Python 可调用：read_trade_fast(code, date, with_retreat=0, with_afternoon_adjust=False)
///
/// 返回 (n, 7) float64 numpy 数组，列顺序：
///   [time_sec, price, volume, turnover, flag, bid_order, ask_order]
///
/// time_sec 为 epoch 秒（与 prepare() 中 exchtime.astype(int64)//1e9 一致）。
///
/// 与 read_trade 的差异：
/// - flag!=32 过滤默认开启（with_retreat=0）
/// - adjust_afternoon 可在读时一步完成（with_afternoon_adjust=True）
/// - 不返回 DataFrame，直接返回 numpy 数组（供流水线内部使用或独立验证）
#[pyfunction]
#[pyo3(signature = (code, date, with_retreat=0, with_afternoon_adjust=false))]
pub fn read_trade_fast(
    py: Python<'_>,
    code: &str,
    date: i64,
    with_retreat: i32,
    with_afternoon_adjust: bool,
) -> PyResult<PyObject> {
    let records = read_trade_fast_inner(
        code,
        date,
        with_retreat != 0,
        with_afternoon_adjust,
        8 * 1024 * 1024, // 8MB 阈值
    )
    .map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("read_trade_fast 失败: {}", e))
    })?;

    let arr = trade_records_to_array2(&records);
    let py_array = numpy::PyArray2::from_owned_array(py, arr);
    Ok(py_array.into())
}

/// Python 可调用：read_trade_fast_us(code, date, with_retreat=0, with_afternoon_adjust=False)
///
/// 返回 (n, 8) float64 numpy 数组，列顺序：
///   [time_us, time_sec, price, volume, turnover, flag, bid_order, ask_order]
///
/// time_us 为 epoch 微秒（i64 精度，含 8h 偏移 + 下午前移），可用于毫秒级事件对齐；
/// time_sec 为 f32 截断的 epoch 秒，2025 年附近精度仅 ±128s，做窗口匹配务必用 time_us。
#[pyfunction]
#[pyo3(signature = (code, date, with_retreat=0, with_afternoon_adjust=false))]
pub fn read_trade_fast_us(
    py: Python<'_>,
    code: &str,
    date: i64,
    with_retreat: i32,
    with_afternoon_adjust: bool,
) -> PyResult<PyObject> {
    let records = read_trade_fast_inner(
        code,
        date,
        with_retreat != 0,
        with_afternoon_adjust,
        8 * 1024 * 1024, // 8MB 阈值
    )
    .map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("read_trade_fast_us 失败: {}", e))
    })?;

    let arr = trade_records_to_array2_us(&records);
    let py_array = numpy::PyArray2::from_owned_array(py, arr);
    Ok(py_array.into())
}

// ============================================================================
// read_market_fast：高速读取 market_data CSV（10档盘口快照）
// ============================================================================

/// market_data CSV 的列索引（0-based）。
/// 列顺序：symbol,datetime,date,time,exchtime,localtime,last_prc,status,prev_close,
///         open,high,low,high_limited,low_limited,volume,turnover,num_trades,
///         weighted_ask_prc,weighted_bid_prc,total_ask_vol,total_bid_vol,
///         [ask_prc{i},ask_vol{i},bid_prc{i},bid_vol{i}] × 10档
const MKT_COL_EXCHTIME: usize = 4;
const MKT_COL_LAST_PRC: usize = 6;
const MKT_COL_HIGH_LIMITED: usize = 12;
const MKT_COL_LOW_LIMITED: usize = 13;
const MKT_COL_VOLUME: usize = 14;
const MKT_COL_TURNOVER: usize = 15;
const MKT_COL_TOTAL_ASK_VOL: usize = 19;
const MKT_COL_TOTAL_BID_VOL: usize = 20;
const MKT_COL_ASK_PRC_BASE: usize = 21; // ask_prc1=21, ask_vol1=22, bid_prc1=23, bid_vol1=24, ...

/// 单条 market_data 快照记录（已预处理）。
/// 包含 10 档 ask/bid 量价，以及常用字段。
#[derive(Clone, Copy, Debug, Default)]
pub struct MarketRecord {
    /// 成交时间，epoch 秒（exchtime 微秒 + 8h 偏移，再整除 1e6，与 read_trade_fast 一致）
    pub time_sec: f32,
    /// 精确到微秒的快照时间（含 8h 偏移及可选的下午时段平移）。
    /// 3 秒及更细粒度分桶必须使用本字段，不能使用精度不足的 `time_sec`。
    pub time_us: i64,
    pub last_prc: f32,
    pub volume: f32,
    pub turnover: f32,
    /// 全部档位卖单挂单量（含 10 档之外）
    pub total_ask_vol: f32,
    /// 全部档位买单挂单量（含 10 档之外）
    pub total_bid_vol: f32,
    /// 10 档卖价 [ask_prc1, ..., ask_prc10]
    pub ask_prcs: [f32; 10],
    /// 10 档卖量
    pub ask_vols: [f32; 10],
    /// 10 档买价
    pub bid_prcs: [f32; 10],
    /// 10 档买量
    pub bid_vols: [f32; 10],
}

/// 解析 market_data 的一行。
/// with_high_low_limited=false 时过滤涨跌停（ask_prc1==0 或 bid_prc1==0）。
/// with_afternoon_adjust=true 时做下午时段平移（同 read_trade_fast）。
/// code/date 用于剔除混入文件的非本股票、非本日期行（同 parse_line）。
#[inline]
fn parse_market_line(
    line: &[u8],
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Option<MarketRecord> {
    if line.is_empty() {
        return None;
    }
    // market_data 有 61 列，按逗号切分
    let mut fields: [&[u8]; 61] = [&[][..]; 61];
    let mut start = 0usize;
    let mut col = 0usize;
    for i in memchr::memchr_iter(b',', line) {
        if col < 61 {
            fields[col] = &line[start..i];
        }
        col += 1;
        start = i + 1;
    }
    if col < 61 {
        fields[col] = &line[start..];
    }

    // 非本股票 / 非本日期行直接丢（0=symbol, 2=date）
    if !symbol_field_matches(fields[0], code) || parse_i64_fast(fields[2]) != date {
        return None;
    }

    // 提前校验一档买卖价与时间：被过滤行无需白解析剩余 42 个浮点列
    let ask_prc1 = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE]) as f32;
    let bid_prc1 = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 2]) as f32;
    if !with_high_low_limited && (ask_prc1 == 0.0 || bid_prc1 == 0.0) {
        return None;
    }
    let exchtime_us = parse_i64_fast(fields[MKT_COL_EXCHTIME]);
    if exchtime_us == 0 {
        return None;
    }

    // 解析 10 档 ask/bid（每档 4 列：ask_prc, ask_vol, bid_prc, bid_vol）
    let mut ask_prcs = [0.0f32; 10];
    let mut ask_vols = [0.0f32; 10];
    let mut bid_prcs = [0.0f32; 10];
    let mut bid_vols = [0.0f32; 10];
    ask_prcs[0] = ask_prc1;
    ask_vols[0] = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 1]) as f32;
    bid_prcs[0] = bid_prc1;
    bid_vols[0] = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 3]) as f32;
    for i in 1..10 {
        let base = MKT_COL_ASK_PRC_BASE + i * 4;
        ask_prcs[i] = parse_f64_fast(fields[base]) as f32;
        ask_vols[i] = parse_f64_fast(fields[base + 1]) as f32;
        bid_prcs[i] = parse_f64_fast(fields[base + 2]) as f32;
        bid_vols[i] = parse_f64_fast(fields[base + 3]) as f32;
    }

    build_market_record(
        exchtime_us,
        parse_f64_fast(fields[MKT_COL_LAST_PRC]) as f32,
        parse_f64_fast(fields[MKT_COL_VOLUME]) as f32,
        parse_f64_fast(fields[MKT_COL_TURNOVER]) as f32,
        parse_f64_fast(fields[MKT_COL_TOTAL_ASK_VOL]) as f32,
        parse_f64_fast(fields[MKT_COL_TOTAL_BID_VOL]) as f32,
        ask_prcs,
        ask_vols,
        bid_prcs,
        bid_vols,
        true,
        with_afternoon_adjust,
    )
}

/// 由已解析出的字段构造 MarketRecord；None 表示该行被过滤。
///
/// parse_market_line（读磁盘）与 py_observable_order_from_data / py_extreme_point_fit_from_data
/// （Python 传数组）共用这一处，保证「Rust 自己读数据」和「Python 读好数据传进来」两条路径逐位一致。
///
/// - `with_high_low_limited=false` 时按涨跌停过滤（ask_prc1==0 或 bid_prc1==0）
/// - `with_afternoon_adjust=true` 时做下午时段平移；不在盘中时段的行返回 None
/// - exchtime_us==0 视为无效行
///
/// exchtime_us：原始 Level2 market_data.csv 的 exchtime 列（epoch 微秒，UTC）。
pub fn build_market_record(
    exchtime_us: i64,
    last_prc: f32,
    volume: f32,
    turnover: f32,
    total_ask_vol: f32,
    total_bid_vol: f32,
    ask_prcs: [f32; 10],
    ask_vols: [f32; 10],
    bid_prcs: [f32; 10],
    bid_vols: [f32; 10],
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
) -> Option<MarketRecord> {
    if !with_high_low_limited && (ask_prcs[0] == 0.0 || bid_prcs[0] == 0.0) {
        return None;
    }
    if exchtime_us == 0 {
        return None;
    }
    let total_us = exchtime_us + 8 * 3600 * 1_000_000;
    let final_time_us = if with_afternoon_adjust {
        let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            total_us - AFTERNOON_SHIFT_SEC * 1_000_000
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            total_us
        } else {
            return None;
        }
    } else {
        total_us
    };
    Some(MarketRecord {
        time_sec: (final_time_us / 1_000_000) as f32,
        time_us: final_time_us,
        last_prc,
        volume,
        turnover,
        total_ask_vol,
        total_bid_vol,
        ask_prcs,
        ask_vols,
        bid_prcs,
        bid_vols,
    })
}

/// 解析 market_data 的字节块 → Vec<MarketRecord>。
fn parse_market_chunk(
    data: &[u8],
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Vec<MarketRecord> {
    let est_lines = data.len() / 200 + 1; // market_data 行较长
    let mut out = Vec::with_capacity(est_lines);
    let mut start = 0usize;
    for i in memchr::memchr_iter(b'\n', data) {
        let line = &data[start..i];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_market_line(
            line,
            with_high_low_limited,
            with_afternoon_adjust,
            code,
            date,
        ) {
            out.push(rec);
        }
        start = i + 1;
    }
    if start < data.len() {
        let line = &data[start..];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_market_line(
            line,
            with_high_low_limited,
            with_afternoon_adjust,
            code,
            date,
        ) {
            out.push(rec);
        }
    }
    out
}

/// 内部核心：读 market_data CSV → Vec<MarketRecord>。
///
/// - `with_high_low_limited`: true 保留涨跌停；false 过滤（ask_prc1==0 或 bid_prc1==0）
/// - `with_afternoon_adjust`: true 做下午时段平移
/// - `parallel_threshold`: 文件大于此字节数时启用多线程解析
pub fn read_market_fast_inner(
    code: &str,
    date: i64,
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
    parallel_threshold: usize,
) -> std::io::Result<Vec<MarketRecord>> {
    let filename = format!("{}_{}_market_data.csv", code, date);
    let mut file = open_stock_file(date, "market_data", &filename)?;
    let file_size = file.metadata()?.len() as usize;

    if file_size < parallel_threshold {
        let out = read_file_bytes_with(&mut file, file_size, |bytes| {
            parse_market_chunk(
                bytes,
                with_high_low_limited,
                with_afternoon_adjust,
                code,
                date,
            )
        })?;
        drop_page_cache_file(file);
        return Ok(out);
    }

    let mmap = unsafe { Mmap::map(&file)? };
    let data = &mmap[..];
    let body_start = data
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| p + 1)
        .unwrap_or(0);

    let n_threads = rayon::current_num_threads().min(16).max(1);
    let chunk_size = (data.len() - body_start) / n_threads + 1;
    let chunks: Vec<(usize, usize)> = (0..n_threads)
        .map(|i| {
            let start = body_start + i * chunk_size;
            let raw_end = start + chunk_size;
            let start = if i == 0 {
                start
            } else {
                find_line_boundary(data, start)
            };
            let end = if i == n_threads - 1 {
                data.len()
            } else {
                find_line_boundary(data, raw_end.min(data.len()))
            };
            (start.min(end), end)
        })
        .filter(|(s, e)| s < e)
        .collect();

    let mut partials: Vec<Vec<MarketRecord>> = chunks
        .par_iter()
        .map(|&(s, e)| {
            parse_market_chunk(
                &data[s..e],
                with_high_low_limited,
                with_afternoon_adjust,
                code,
                date,
            )
        })
        .collect();

    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut result = Vec::with_capacity(total);
    for p in partials.drain(..) {
        result.extend(p);
    }
    // 先解除映射，再丢页缓存（映射还在时页丢不掉）
    drop(mmap);
    drop_page_cache_file(file);
    Ok(result)
}

/// Python 可调用：read_market_fast(code, date, with_high_low_limited=0, with_afternoon_adjust=False)
///
/// 返回 Python dict，含 time_sec/last_prc/volume/turnover 数组 + ask_prcs/ask_vols/bid_prcs/bid_vols
/// 的 (n, 10) 二维数组。供验证和独立调用使用。
#[pyfunction]
#[pyo3(signature = (code, date, with_high_low_limited=0, with_afternoon_adjust=false))]
pub fn read_market_fast(
    py: Python<'_>,
    code: &str,
    date: i64,
    with_high_low_limited: i32,
    with_afternoon_adjust: bool,
) -> PyResult<PyObject> {
    let records = read_market_fast_inner(
        code,
        date,
        with_high_low_limited != 0,
        with_afternoon_adjust,
        8 * 1024 * 1024,
    )
    .map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("read_market_fast 失败: {}", e))
    })?;

    let n = records.len();
    let py_dict = pyo3::types::PyDict::new(py);

    // 一维数组
    let time_sec: Vec<f64> = records.iter().map(|r| r.time_sec as f64).collect();
    let time_us: Vec<i64> = records.iter().map(|r| r.time_us).collect();
    let last_prc: Vec<f64> = records.iter().map(|r| r.last_prc as f64).collect();
    let volume: Vec<f64> = records.iter().map(|r| r.volume as f64).collect();
    let turnover: Vec<f64> = records.iter().map(|r| r.turnover as f64).collect();

    py_dict.set_item("time_sec", numpy::PyArray1::from_vec(py, time_sec))?;
    py_dict.set_item("time_us", numpy::PyArray1::from_vec(py, time_us))?;
    py_dict.set_item("last_prc", numpy::PyArray1::from_vec(py, last_prc))?;
    py_dict.set_item("volume", numpy::PyArray1::from_vec(py, volume))?;
    py_dict.set_item("turnover", numpy::PyArray1::from_vec(py, turnover))?;

    // total_ask_vol / total_bid_vol（全部档位挂单量，含 10 档之外）
    let total_ask_vol: Vec<f64> = records.iter().map(|r| r.total_ask_vol as f64).collect();
    let total_bid_vol: Vec<f64> = records.iter().map(|r| r.total_bid_vol as f64).collect();
    py_dict.set_item(
        "total_ask_vol",
        numpy::PyArray1::from_vec(py, total_ask_vol),
    )?;
    py_dict.set_item(
        "total_bid_vol",
        numpy::PyArray1::from_vec(py, total_bid_vol),
    )?;

    // 二维数组 (n, 10)
    let mut ask_prcs = ndarray::Array2::zeros((n, 10));
    let mut ask_vols = ndarray::Array2::zeros((n, 10));
    let mut bid_prcs = ndarray::Array2::zeros((n, 10));
    let mut bid_vols = ndarray::Array2::zeros((n, 10));
    for (i, r) in records.iter().enumerate() {
        for j in 0..10 {
            ask_prcs[(i, j)] = r.ask_prcs[j];
            ask_vols[(i, j)] = r.ask_vols[j];
            bid_prcs[(i, j)] = r.bid_prcs[j];
            bid_vols[(i, j)] = r.bid_vols[j];
        }
    }
    py_dict.set_item("ask_prcs", numpy::PyArray2::from_owned_array(py, ask_prcs))?;
    py_dict.set_item("ask_vols", numpy::PyArray2::from_owned_array(py, ask_vols))?;
    py_dict.set_item("bid_prcs", numpy::PyArray2::from_owned_array(py, bid_prcs))?;
    py_dict.set_item("bid_vols", numpy::PyArray2::from_owned_array(py, bid_vols))?;

    Ok(py_dict.into())
}

// ============================================================================
// read_market_pair_fast：将 10 档盘口 melt 为长表（对应 Python read_market_pair）
// 与 read_market_fast 的区别：保留 exchtime 微秒（无损）+ 全程 f64，用于还原
// 与 pandas 完全一致的 (exchtime, number, price, vol) 长表。
// ============================================================================

/// 单条 market_data 快照（仅 pair 展开所需字段）。
/// exchtime_us 为已加 8h 偏移的微秒时间戳；
/// Python 侧 pd.to_datetime(arr, unit='us') 即得东八区 Timestamp（与 read_market 一致）。
#[derive(Clone, Copy, Debug, Default)]
struct MarketPairRow {
    exchtime_us: i64,
    ask_prcs: [f64; 10],
    ask_vols: [f64; 10],
    bid_prcs: [f64; 10],
    bid_vols: [f64; 10],
}

/// 解析 market_data 一行 → MarketPairRow。
/// 过滤条件（与 Python read_market_pair 等价）：
///   symbol!=code 或 date 不匹配（混入的非本股/非本日行）→ 丢弃
///   ask_prc1==0 或 bid_prc1==0（涨跌停）→ 丢弃
///   last_prc==0（无成交快照）→ 丢弃
///   exchtime==0（无效行）→ 丢弃
#[inline]
fn parse_market_pair_line(line: &[u8], code: &str, date: i64) -> Option<MarketPairRow> {
    if line.is_empty() {
        return None;
    }
    // market_data 有 61 列，按逗号切分
    let mut fields: [&[u8]; 61] = [&[][..]; 61];
    let mut start = 0usize;
    let mut col = 0usize;
    for (i, &b) in line.iter().enumerate() {
        if b == b',' {
            if col < 61 {
                fields[col] = &line[start..i];
            }
            col += 1;
            start = i + 1;
        }
    }
    if col < 61 {
        fields[col] = &line[start..];
    }

    // 非本股票 / 非本日期行直接丢（0=symbol, 2=date）
    if !symbol_field_matches(fields[0], code) || parse_i64_fast(fields[2]) != date {
        return None;
    }

    // 涨跌停过滤（同 read_market 默认 with_high_low_limited=0）
    let ask_prc1 = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE]);
    let bid_prc1 = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 2]);
    if ask_prc1 == 0.0 || bid_prc1 == 0.0 {
        return None;
    }
    // 无成交快照过滤（read_market_pair 特有：df = df[df.last_prc != 0]）
    if parse_f64_fast(fields[MKT_COL_LAST_PRC]) == 0.0 {
        return None;
    }
    // 无效行过滤（集合竞价前空快照 exchtime 可能为 0）
    let exchtime_us = parse_i64_fast(fields[MKT_COL_EXCHTIME]);
    if exchtime_us == 0 {
        return None;
    }

    // 解析 10 档 ask/bid（每档 4 列：ask_prc, ask_vol, bid_prc, bid_vol）
    let mut ask_prcs = [0.0f64; 10];
    let mut ask_vols = [0.0f64; 10];
    let mut bid_prcs = [0.0f64; 10];
    let mut bid_vols = [0.0f64; 10];
    for i in 0..10 {
        let base = MKT_COL_ASK_PRC_BASE + i * 4;
        ask_prcs[i] = parse_f64_fast(fields[base]);
        ask_vols[i] = parse_f64_fast(fields[base + 1]);
        bid_prcs[i] = parse_f64_fast(fields[base + 2]);
        bid_vols[i] = parse_f64_fast(fields[base + 3]);
    }

    Some(MarketPairRow {
        exchtime_us: exchtime_us + 8 * 3600 * 1_000_000,
        ask_prcs,
        ask_vols,
        bid_prcs,
        bid_vols,
    })
}

/// 解析 market_data 字节块 → Vec<MarketPairRow>。
fn parse_market_pair_chunk(data: &[u8], code: &str, date: i64) -> Vec<MarketPairRow> {
    let est_lines = data.len() / 200 + 1;
    let mut out = Vec::with_capacity(est_lines);
    let mut start = 0usize;
    for i in 0..data.len() {
        if data[i] == b'\n' {
            let line = &data[start..i];
            let line = if line.last() == Some(&b'\r') {
                &line[..line.len() - 1]
            } else {
                line
            };
            if let Some(rec) = parse_market_pair_line(line, code, date) {
                out.push(rec);
            }
            start = i + 1;
        }
    }
    if start < data.len() {
        let line = &data[start..];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_market_pair_line(line, code, date) {
            out.push(rec);
        }
    }
    out
}

/// 读 market_data CSV → Vec<MarketPairRow>（大文件 mmap + rayon 多线程）。
/// 输出按 exchtime 升序（CSV 时间单调 + 按文件顺序拼接，全局有序）。
pub fn read_market_pair_inner(
    code: &str,
    date: i64,
    parallel_threshold: usize,
) -> std::io::Result<Vec<MarketPairRow>> {
    let filename = format!("{}_{}_market_data.csv", code, date);
    let mut file = open_stock_file(date, "market_data", &filename)?;
    let file_size = file.metadata()?.len() as usize;

    if file_size < parallel_threshold {
        let out = read_file_bytes_with(&mut file, file_size, |bytes| {
            parse_market_pair_chunk(bytes, code, date)
        })?;
        drop_page_cache_file(file);
        return Ok(out);
    }

    let mmap = unsafe { Mmap::map(&file)? };
    let data = &mmap[..];
    let body_start = data
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| p + 1)
        .unwrap_or(0);

    let n_threads = rayon::current_num_threads().min(16).max(1);
    let chunk_size = (data.len() - body_start) / n_threads + 1;
    let chunks: Vec<(usize, usize)> = (0..n_threads)
        .map(|i| {
            let start = body_start + i * chunk_size;
            let raw_end = start + chunk_size;
            let start = if i == 0 {
                start
            } else {
                find_line_boundary(data, start)
            };
            let end = if i == n_threads - 1 {
                data.len()
            } else {
                find_line_boundary(data, raw_end.min(data.len()))
            };
            (start.min(end), end)
        })
        .filter(|(s, e)| s < e)
        .collect();

    let mut partials: Vec<Vec<MarketPairRow>> = chunks
        .par_iter()
        .map(|&(s, e)| parse_market_pair_chunk(&data[s..e], code, date))
        .collect();

    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut result = Vec::with_capacity(total);
    for p in partials.drain(..) {
        result.extend(p);
    }
    // 先解除映射，再丢页缓存（映射还在时页丢不掉）
    drop(mmap);
    drop_page_cache_file(file);
    Ok(result)
}

/// Python 可调用：read_market_pair_fast(code, date)
///
/// 将 10 档盘口 melt 为长表，功能等价于 Python read_market_pair。
/// 返回 dict：
///   {"asks": {"exchtime": i64[], "number": i32[], "price": f64[], "vol": f64[]},
///    "bids": {...同结构}}
/// - exchtime 为已加 8h 偏移的微秒时间戳，pd.to_datetime(arr, unit='us') 即得东八区 Timestamp
/// - number 为档位序号 1..10
/// - price==0 的空档位已被过滤
/// - 输出按 (exchtime, number) 升序（CSV 时间单调，逐行 number 1→10 展开天然有序）
#[pyfunction]
pub fn read_market_pair_fast(py: Python<'_>, code: &str, date: i64) -> PyResult<PyObject> {
    let records = read_market_pair_inner(code, date, 8 * 1024 * 1024).map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("read_market_pair_fast 失败: {}", e))
    })?;

    // 预估容量：每行最多 10 档 ask / 10 档 bid
    let cap = records.len() * 10;
    let mut ask_exch = Vec::<i64>::with_capacity(cap);
    let mut ask_num = Vec::<i32>::with_capacity(cap);
    let mut ask_prc = Vec::<f64>::with_capacity(cap);
    let mut ask_vol = Vec::<f64>::with_capacity(cap);
    let mut bid_exch = Vec::<i64>::with_capacity(cap);
    let mut bid_num = Vec::<i32>::with_capacity(cap);
    let mut bid_prc = Vec::<f64>::with_capacity(cap);
    let mut bid_vol = Vec::<f64>::with_capacity(cap);

    for r in &records {
        for i in 0..10usize {
            let ap = r.ask_prcs[i];
            if ap != 0.0 {
                ask_exch.push(r.exchtime_us);
                ask_num.push((i + 1) as i32);
                ask_prc.push(ap);
                ask_vol.push(r.ask_vols[i]);
            }
        }
        for i in 0..10usize {
            let bp = r.bid_prcs[i];
            if bp != 0.0 {
                bid_exch.push(r.exchtime_us);
                bid_num.push((i + 1) as i32);
                bid_prc.push(bp);
                bid_vol.push(r.bid_vols[i]);
            }
        }
    }

    let make_side = |py: Python<'_>,
                     exch: Vec<i64>,
                     num: Vec<i32>,
                     prc: Vec<f64>,
                     vol: Vec<f64>|
     -> PyResult<PyObject> {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("exchtime", numpy::PyArray1::from_vec(py, exch))?;
        d.set_item("number", numpy::PyArray1::from_vec(py, num))?;
        d.set_item("price", numpy::PyArray1::from_vec(py, prc))?;
        d.set_item("vol", numpy::PyArray1::from_vec(py, vol))?;
        Ok(d.into())
    };

    let asks = make_side(py, ask_exch, ask_num, ask_prc, ask_vol)?;
    let bids = make_side(py, bid_exch, bid_num, bid_prc, bid_vol)?;

    let top = pyo3::types::PyDict::new(py);
    top.set_item("asks", asks)?;
    top.set_item("bids", bids)?;
    Ok(top.into())
}

// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_i64() {
        assert_eq!(parse_i64_fast(b"1780622100020000"), 1780622100020000i64);
        assert_eq!(parse_i64_fast(b"32"), 32);
        assert_eq!(parse_i64_fast(b"66"), 66);
        assert_eq!(parse_i64_fast(b"-5"), -5);
        assert_eq!(parse_i64_fast(b""), 0);
        assert_eq!(parse_i64_fast(b"  42 "), 42);
    }

    #[test]
    fn test_parse_f64() {
        assert_eq!(parse_f64_fast(b"12.34"), 12.34);
        assert!((parse_f64_fast(b"0.00001") - 0.00001).abs() < 1e-12);
        assert_eq!(parse_f64_fast(b"100"), 100.0);
        assert!((parse_f64_fast(b"-0.5") + 0.5).abs() < 1e-12);
        assert!(parse_f64_fast(b"").is_nan());
    }

    #[test]
    fn test_parse_line_basic() {
        // 真实 CSV 行格式（含空字段 order_type,func_code）
        let line = b"000001,2026-06-05 09:30:00.000,20260605,93000000,1780622580000000,1780622580000000,1,13.50,100,1350.0,66,,,0,302";
        let rec = parse_line(line, false, false, "000001", 20260605).expect("应解析成功");
        assert_eq!(rec.flag, 66);
        assert!((rec.price - 13.50).abs() < 1e-9);
        assert_eq!(rec.volume, 100.0);
        assert!((rec.turnover - 1350.0).abs() < 1e-9);
        assert_eq!(rec.bid_order, 302);
        assert_eq!(rec.ask_order, 0);
        // time_sec = 1780622580000000 / 1e6 = 1780622580.0
        assert!((rec.time_sec - 1780622580.0).abs() < 1e-6);
    }

    #[test]
    fn test_parse_line_flag32_filtered() {
        let line = b"000001,2026-06-05 09:15:00.020,20260605,91500020,1780622100020000,1780622100042000,305,0.0,100,0.0,32,,,0,302";
        // with_retreat=false → 过滤
        assert!(parse_line(line, false, false, "000001", 20260605).is_none());
        // with_retreat=true → 保留
        assert!(parse_line(line, true, false, "000001", 20260605).is_some());
    }

    #[test]
    fn test_parse_line_wrong_code_or_date_filtered() {
        let line = b"000001,2026-06-05 09:30:00.000,20260605,93000000,1780622580000000,1780622580000000,1,13.50,100,1350.0,66,,,0,302";
        // 别的股票行混入 → 丢
        assert!(parse_line(line, false, false, "600519", 20260605).is_none());
        // 别的日期行混入 → 丢
        assert!(parse_line(line, false, false, "000001", 20260606).is_none());
        // date 写成浮点文本也能正确匹配
        let line_f = b"000001,2026-06-05 09:30:00.000,20260605.0,93000000,1780622580000000,1780622580000000,1,13.50,100,1350.0,66,,,0,302";
        assert!(parse_line(line_f, false, false, "000001", 20260605).is_some());
    }

    #[test]
    fn test_afternoon_shift() {
        // 构造一个东八区下午 13:30:00 的成交时间。
        // 东八区 13:30:00 当天零点起的秒数 = 13*3600+30*60 = 48600
        // day_offset = (UTC秒 + 8*3600) % 86400 = 48600 → UTC秒 = 48600 - 28800 = 19800
        let utc_sec = 48600i64 - 8 * 3600;
        let exchtime_us = utc_sec * 1_000_000i64;
        let line = format!(
            "000001,t,20260605,0,{},{},1,10.0,100,1000.0,66,,,0,5",
            exchtime_us, exchtime_us
        );
        let rec = parse_line(line.as_bytes(), false, true, "000001", 20260605).expect("应解析成功");
        // 输出 = (UTC秒 + 8h) - 90min = (19800+28800) - 5400 = 43200
        assert!((rec.time_sec - 43200.0).abs() < 1e-6);
    }

    #[test]
    fn test_morning_kept() {
        // 东八区上午 10:00:00 = day_offset 36000，应保留不平移
        // UTC秒 = 36000 - 28800 = 7200
        let utc_sec = 36000i64 - 8 * 3600;
        let exchtime_us = utc_sec * 1_000_000i64;
        let line = format!(
            "000001,t,20260605,0,{},{},1,10.0,100,1000.0,66,,,0,5",
            exchtime_us, exchtime_us
        );
        let rec = parse_line(line.as_bytes(), false, true, "000001", 20260605).expect("应解析成功");
        // 输出 = UTC秒 + 8h = 7200 + 28800 = 36000
        assert!((rec.time_sec - 36000.0).abs() < 1e-6);
    }

    #[test]
    fn test_pre_open_filtered() {
        // 东八区 09:15:00（集合竞价前）= day_offset 33300，应被过滤
        let utc_sec = 33300i64 - 8 * 3600;
        let exchtime_us = utc_sec * 1_000_000i64;
        let line = format!(
            "000001,t,20260605,0,{},{},1,10.0,100,1000.0,66,,,0,5",
            exchtime_us, exchtime_us
        );
        assert!(parse_line(line.as_bytes(), false, true, "000001", 20260605).is_none());
    }

    #[test]
    fn test_symbol_field_matches_numeric() {
        // 2016 年部分文件把 000001 写成 1：按数值比必须认得出来
        assert!(symbol_field_matches(b"000001", "000001"));
        assert!(symbol_field_matches(b"1", "000001"));
        assert!(symbol_field_matches(b"1.0", "000001"));
        assert!(symbol_field_matches(b" 2594 ", "002594"));
        assert!(symbol_field_matches(b"600000", "600000"));
        // 混入的别的股票、非数字仍然要丢
        assert!(!symbol_field_matches(b"2", "000001"));
        assert!(!symbol_field_matches(b"10", "000001"));
        assert!(!symbol_field_matches(b"1.5", "000001"));
        assert!(!symbol_field_matches(b"", "000001"));
        assert!(!symbol_field_matches(b"abc", "000001"));
        assert!(!symbol_field_matches(b"600001", "600000"));
        // 整行解析：代码列写成 "1" 的成交行应保留
        let utc_sec = 34200i64 + 60 - 8 * 3600;
        let exchtime_us = utc_sec * 1_000_000i64;
        let line = format!(
            "1,t,20160630,0,{},{},1,10.0,100,1000.0,66,,,0,5",
            exchtime_us, exchtime_us
        );
        assert!(parse_line(line.as_bytes(), false, true, "000001", 20160630).is_some());
    }

    #[test]
    fn test_find_line_boundary() {
        let data = b"abc\ndef\nghi\njkl";
        // 从位置 5 开始找边界，应定位到第二个 \n 之后（位置 8）
        assert_eq!(find_line_boundary(data, 5), 8);
        // 超出范围
        assert_eq!(find_line_boundary(data, 100), data.len());
    }
}

/// 轻量解析：只取时间、成交量、方向、两个挂单号。
///
/// 相对 `parse_line` 省两件事：
///   1. 先看方向列，撤单（flag=32）和方向不明（flag=0）直接丢弃，不再解析时间和成交量。
///      实测撤单占全部记录的 17% 到 25%，这一条省下的是整行解析的大头。
///   2. 不解析价格和成交额，这两列在配对网络里用不到。
fn parse_line_light(
    line: &[u8],
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Option<TradeRecord> {
    if line.is_empty() {
        return None;
    }
    let mut fields: [&[u8]; 15] = [&[][..]; 15];
    let mut start = 0usize;
    let mut col = 0usize;
    for (i, &b) in line.iter().enumerate() {
        if b == b',' {
            if col < 15 {
                fields[col] = &line[start..i];
            }
            col += 1;
            start = i + 1;
            if col == 14 {
                fields[14] = &line[start..];
                break;
            }
        }
    }
    if col < 14 {
        return None;
    }
    // 非本股票 / 非本日期行直接丢（0=symbol, 2=date）
    if !symbol_field_matches(fields[0], code) || parse_i64_fast(fields[2]) != date {
        return None;
    }
    let flag = if fields[COL_FLAG].is_empty() {
        0
    } else {
        parse_i64_fast(fields[COL_FLAG]) as i32
    };
    if flag != 66 && flag != 83 {
        return None;
    }
    build_trade_record(
        parse_i64_fast(fields[COL_EXCHTIME]),
        0.0,
        parse_f64_fast(fields[COL_VOLUME]) as f32,
        0.0,
        flag,
        parse_i64_fast(fields[COL_BID_ORDER]),
        parse_i64_fast(fields[COL_ASK_ORDER]),
        with_afternoon_adjust,
    )
}

/// 轻量读取：与 `read_trade_fast_inner(with_retreat=false, with_afternoon_adjust=true)`
/// 返回同一批「主买/主卖」记录，但只解析配对网络用得到的列。
pub fn read_trade_light_inner(code: &str, date: i64) -> std::io::Result<Vec<TradeRecord>> {
    let filename = format!("{}_{}_transaction.csv", code, date);
    let mut file = open_stock_file(date, "transaction", &filename)?;
    let file_size = file.metadata()?.len() as usize;

    if file_size < 1_000_000 {
        let out = read_file_bytes_with(&mut file, file_size, |bytes| {
            parse_chunk_light(bytes, true, code, date)
        })?;
        drop_page_cache_file(file);
        return Ok(out);
    }
    let mmap = unsafe { Mmap::map(&file)? };
    let data = &mmap[..];
    let body_start = data
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| p + 1)
        .unwrap_or(0);
    let n_threads = rayon::current_num_threads().min(32).max(1);
    let chunk_size = (data.len() - body_start) / n_threads + 1;
    let chunks: Vec<(usize, usize)> = (0..n_threads)
        .map(|i| {
            let start = body_start + i * chunk_size;
            let raw_end = start + chunk_size;
            let start = if i == 0 { start } else { find_line_boundary(data, start) };
            let end = if i == n_threads - 1 {
                data.len()
            } else {
                find_line_boundary(data, raw_end.min(data.len()))
            };
            (start.min(end), end)
        })
        .filter(|(s, e)| s < e)
        .collect();
    let mut partials: Vec<Vec<TradeRecord>> = chunks
        .par_iter()
        .map(|&(s, e)| parse_chunk_light(&data[s..e], true, code, date))
        .collect();
    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut result = Vec::with_capacity(total);
    for p in partials.drain(..) {
        result.extend(p);
    }
    drop(mmap);
    drop_page_cache_file(file);
    Ok(result)
}

fn parse_chunk_light(
    data: &[u8],
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Vec<TradeRecord> {
    let est = data.len() / 80 + 1;
    let mut out = Vec::with_capacity(est);
    let mut start = 0usize;
    for i in 0..data.len() {
        if data[i] == b'\n' {
            let line = &data[start..i];
            let line = if line.last() == Some(&b'\r') { &line[..line.len() - 1] } else { line };
            if let Some(rec) = parse_line_light(line, with_afternoon_adjust, code, date) {
                out.push(rec);
            }
            start = i + 1;
        }
    }
    if start < data.len() {
        let line = &data[start..];
        let line = if line.last() == Some(&b'\r') { &line[..line.len() - 1] } else { line };
        if let Some(rec) = parse_line_light(line, with_afternoon_adjust, code, date) {
            out.push(rec);
        }
    }
    out
}

// ============================================================================
// 双精度标准读取（TradeRecordF64 / MarketRecordF64）：
// 供对价格/成交额 f64 精度敏感、或需要委托序号 index / 涨跌停价 / 原始日内秒数的因子统一复用，
// 消除各因子模块自行复制一套 reader 导致的页缓存泄漏与多套解析漂移。
// ============================================================================

const COL_INDEX: usize = 6;

/// 全精度逐笔成交记录（f64 量价 + 委托序号 index + 原始日内秒数 raw_sec）。
#[derive(Clone, Copy, Debug, Default)]
pub struct TradeRecordF64 {
    pub time_us: i64,
    pub time_sec: f64,
    pub price: f64,
    pub volume: f64,
    pub turnover: f64,
    pub flag: i32,
    pub bid_order: i64,
    pub ask_order: i64,
    pub index: i64,
    pub raw_sec: u32,
}

/// 全精度 10 档盘口快照记录（f64 量价 + 涨跌停价 + 原始日内秒数 raw_sec）。
#[derive(Clone, Copy, Debug, Default)]
pub struct MarketRecordF64 {
    pub time_us: i64,
    pub time_sec: f64,
    pub last_prc: f64,
    pub volume: f64,
    pub turnover: f64,
    pub total_ask_vol: f64,
    pub total_bid_vol: f64,
    pub high_limited: f64,
    pub low_limited: f64,
    pub raw_sec: u32,
    pub ask_prcs: [f64; 10],
    pub ask_vols: [f64; 10],
    pub bid_prcs: [f64; 10],
    pub bid_vols: [f64; 10],
}

/// 由已解析字段构造 `TradeRecordF64`（供读盘与外部数组传入路径共用）。
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn build_trade_record_f64(
    exchtime_us: i64,
    price: f64,
    volume: f64,
    turnover: f64,
    flag: i32,
    bid_order: i64,
    ask_order: i64,
    index: i64,
    with_afternoon_adjust: bool,
) -> Option<TradeRecordF64> {
    if exchtime_us == 0 {
        return None;
    }
    const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
    const SHIFT_US: i64 = AFTERNOON_SHIFT_SEC * 1_000_000;
    let total_us = exchtime_us + OFFSET_US;
    let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
    let final_us = if with_afternoon_adjust {
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            total_us - SHIFT_US
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            total_us
        } else {
            return None;
        }
    } else {
        total_us
    };
    Some(TradeRecordF64 {
        time_us: final_us,
        time_sec: (final_us as f64) / 1_000_000.0,
        price,
        volume,
        turnover,
        flag,
        bid_order,
        ask_order,
        index,
        raw_sec: day_offset as u32,
    })
}

/// 由已解析字段构造 `MarketRecordF64`（供读盘与外部数组传入路径共用）。
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn build_market_record_f64(
    exchtime_us: i64,
    last_prc: f64,
    volume: f64,
    turnover: f64,
    total_ask_vol: f64,
    total_bid_vol: f64,
    high_limited: f64,
    low_limited: f64,
    ask_prcs: [f64; 10],
    ask_vols: [f64; 10],
    bid_prcs: [f64; 10],
    bid_vols: [f64; 10],
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
) -> Option<MarketRecordF64> {
    if !with_high_low_limited && (ask_prcs[0] == 0.0 || bid_prcs[0] == 0.0) {
        return None;
    }
    if exchtime_us == 0 {
        return None;
    }
    const OFFSET_US: i64 = 8 * 3600 * 1_000_000;
    const SHIFT_US: i64 = AFTERNOON_SHIFT_SEC * 1_000_000;
    let total_us = exchtime_us + OFFSET_US;
    let day_offset = ((exchtime_us / 1_000_000) + 8 * 3600).rem_euclid(86400);
    let final_us = if with_afternoon_adjust {
        if day_offset >= AFTERNOON_START_SEC && day_offset <= AFTERNOON_END_SEC {
            total_us - SHIFT_US
        } else if day_offset >= MORNING_START_SEC && day_offset <= MORNING_END_SEC {
            total_us
        } else {
            return None;
        }
    } else {
        total_us
    };
    Some(MarketRecordF64 {
        time_us: final_us,
        time_sec: (final_us as f64) / 1_000_000.0,
        last_prc,
        volume,
        turnover,
        total_ask_vol,
        total_bid_vol,
        high_limited,
        low_limited,
        raw_sec: day_offset as u32,
        ask_prcs,
        ask_vols,
        bid_prcs,
        bid_vols,
    })
}

#[inline]
fn parse_line_f64(
    line: &[u8],
    with_retreat: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Option<TradeRecordF64> {
    if line.is_empty() {
        return None;
    }
    let mut fields: [&[u8]; 15] = [&[][..]; 15];
    let mut start = 0usize;
    let mut col = 0usize;
    for i in memchr::memchr_iter(b',', line) {
        if col < 15 {
            fields[col] = &line[start..i];
        }
        col += 1;
        start = i + 1;
    }
    if col < 15 {
        fields[col] = &line[start..];
    }
    if !symbol_field_matches(fields[0], code) || parse_i64_fast(fields[2]) != date {
        return None;
    }
    let flag_bytes = fields[COL_FLAG];
    let flag = if flag_bytes.is_empty() {
        0
    } else {
        parse_i64_fast(flag_bytes) as i32
    };
    if !with_retreat && flag == 32 {
        return None;
    }
    build_trade_record_f64(
        parse_i64_fast(fields[COL_EXCHTIME]),
        parse_f64_fast(fields[COL_PRICE]),
        parse_f64_fast(fields[COL_VOLUME]),
        parse_f64_fast(fields[COL_TURNOVER]),
        flag,
        parse_i64_fast(fields[COL_BID_ORDER]),
        parse_i64_fast(fields[COL_ASK_ORDER]),
        parse_i64_fast(fields[COL_INDEX]),
        with_afternoon_adjust,
    )
}

fn parse_chunk_f64(
    data: &[u8],
    with_retreat: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Vec<TradeRecordF64> {
    let mut out = Vec::with_capacity(data.len() / 80 + 1);
    let mut start = 0usize;
    for nl in memchr::memchr_iter(b'\n', data) {
        let line = &data[start..nl];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_line_f64(line, with_retreat, with_afternoon_adjust, code, date) {
            out.push(rec);
        }
        start = nl + 1;
    }
    if start < data.len() {
        let line = &data[start..];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_line_f64(line, with_retreat, with_afternoon_adjust, code, date) {
            out.push(rec);
        }
    }
    out
}

#[inline]
fn parse_market_line_f64(
    line: &[u8],
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Option<MarketRecordF64> {
    if line.is_empty() {
        return None;
    }
    let mut fields: [&[u8]; 61] = [&[][..]; 61];
    let mut start = 0usize;
    let mut col = 0usize;
    for i in memchr::memchr_iter(b',', line) {
        if col < 61 {
            fields[col] = &line[start..i];
        }
        col += 1;
        start = i + 1;
    }
    if col < 61 {
        fields[col] = &line[start..];
    }
    if !symbol_field_matches(fields[0], code) || parse_i64_fast(fields[2]) != date {
        return None;
    }
    let ask_prc1 = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE]);
    let bid_prc1 = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 2]);
    if !with_high_low_limited && (ask_prc1 == 0.0 || bid_prc1 == 0.0) {
        return None;
    }
    let exchtime_us = parse_i64_fast(fields[MKT_COL_EXCHTIME]);
    if exchtime_us == 0 {
        return None;
    }
    let mut ask_prcs = [0.0f64; 10];
    let mut ask_vols = [0.0f64; 10];
    let mut bid_prcs = [0.0f64; 10];
    let mut bid_vols = [0.0f64; 10];
    ask_prcs[0] = ask_prc1;
    ask_vols[0] = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 1]);
    bid_prcs[0] = bid_prc1;
    bid_vols[0] = parse_f64_fast(fields[MKT_COL_ASK_PRC_BASE + 3]);
    for i in 1..10 {
        let base = MKT_COL_ASK_PRC_BASE + i * 4;
        ask_prcs[i] = parse_f64_fast(fields[base]);
        ask_vols[i] = parse_f64_fast(fields[base + 1]);
        bid_prcs[i] = parse_f64_fast(fields[base + 2]);
        bid_vols[i] = parse_f64_fast(fields[base + 3]);
    }
    build_market_record_f64(
        exchtime_us,
        parse_f64_fast(fields[MKT_COL_LAST_PRC]),
        parse_f64_fast(fields[MKT_COL_VOLUME]),
        parse_f64_fast(fields[MKT_COL_TURNOVER]),
        parse_f64_fast(fields[MKT_COL_TOTAL_ASK_VOL]),
        parse_f64_fast(fields[MKT_COL_TOTAL_BID_VOL]),
        parse_f64_fast(fields[MKT_COL_HIGH_LIMITED]),
        parse_f64_fast(fields[MKT_COL_LOW_LIMITED]),
        ask_prcs,
        ask_vols,
        bid_prcs,
        bid_vols,
        true,
        with_afternoon_adjust,
    )
}

fn parse_market_chunk_f64(
    data: &[u8],
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
    code: &str,
    date: i64,
) -> Vec<MarketRecordF64> {
    let mut out = Vec::with_capacity(data.len() / 200 + 1);
    let mut start = 0usize;
    for nl in memchr::memchr_iter(b'\n', data) {
        let line = &data[start..nl];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_market_line_f64(
            line,
            with_high_low_limited,
            with_afternoon_adjust,
            code,
            date,
        ) {
            out.push(rec);
        }
        start = nl + 1;
    }
    if start < data.len() {
        let line = &data[start..];
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if let Some(rec) = parse_market_line_f64(
            line,
            with_high_low_limited,
            with_afternoon_adjust,
            code,
            date,
        ) {
            out.push(rec);
        }
    }
    out
}

/// 统一全精度（f64）逐笔成交读取：单次打开 + 线程缓冲复用 + 读完立即释放 OS 页缓存。
pub fn read_trade_f64_inner(
    code: &str,
    date: i64,
    with_retreat: bool,
    with_afternoon_adjust: bool,
) -> std::io::Result<Vec<TradeRecordF64>> {
    with_transaction_csv_bytes(code, date, |bytes| {
        parse_chunk_f64(bytes, with_retreat, with_afternoon_adjust, code, date)
    })
}

/// 统一全精度（f64）10 档盘口快照读取：单次打开 + 线程缓冲复用 + 读完立即释放 OS 页缓存。
pub fn read_market_f64_inner(
    code: &str,
    date: i64,
    with_high_low_limited: bool,
    with_afternoon_adjust: bool,
) -> std::io::Result<Vec<MarketRecordF64>> {
    with_market_csv_bytes(code, date, |bytes| {
        parse_market_chunk_f64(bytes, with_high_low_limited, with_afternoon_adjust, code, date)
    })
}

