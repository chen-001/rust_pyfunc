//! # 列式因子存储 RPFBINV5
//!
//! 统一"计算时增量备份"与"回测时并发顺序读取"的存储格式。
//!
//! ## 设计目标
//! - **计算时**：collector 线程攒批后把 N 条任务结果按列重排，追加成 1 个 chunk（纯顺序追加）。
//! - **回测时**：计算结束后投影一次，让"同一因子的所有行"连续存放，单线程顺序读零寻道。
//! - **断点续算**：重启时从 idx 字典 + colblk header 恢复已写记录集合。
//!
//! ## 文件布局
//! - `factors.colblk`：数据文件（顺序追加）。Header + 多个 zstd chunk（列优先）+ 投影列区。
//! - `factors.idx`：字典/索引文件。因子名 + 日期字典 + 股票字典 + projected_flag。
//!
//! ## 布局选择的理由
//! 追加阶段任务乱序到达（多进程并行），无法预知完整排序，所以 chunk 内列优先（因子0全部→因子1全部…）。
//! 这样回测读因子 k 时，在单个 chunk 内只需读 k×n 段；跨 chunk 的跳读靠投影消除。
//! 投影把"按 chunk 组织"重排为"按因子组织"，让回测的列扫描变成单次连续顺序读。

use crate::backup_reader::TaskResult;
use crate::factor_store_segments::{DirectSegmentWriter, MANIFEST_NAME as SEGMENT_MANIFEST_NAME};
use crate::storage_policy::{
    atomic_write, publish, read_optional, sync_dir, sync_file, StorageProfile,
};
use memmap2::Mmap;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

// 跨平台 pread 与 Linux 专属 syscall 的守卫：
// - pread_at() 统一分派 pread（unix→FileExt::read_at，windows→FileExt::seek_read），
//   消除对 std::os::unix::fs::FileExt 的直接依赖，让 Windows 也能编译。
// - fallocate / posix_fadvise / as_raw_fd 仅 Linux 启用（btrfs 抗碎片化专用）；
//   macOS/Windows 退化为普通追加 / 跳过预读（不影响正确性，仅放弃碎片化优化）。
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

/// 跨平台 pread：从 offset 处读取 buf.len() 字节到 buf，不移动文件游标。
/// unix 用 FileExt::read_at；windows 用 FileExt::seek_read。两者签名一致（均返回实际读取字节数）。
#[allow(dead_code)]
fn pread_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        let off = offset
            .checked_add(done as u64)
            .ok_or_else(|| std::io::Error::other("read offset overflow"))?;
        #[cfg(unix)]
        let result = {
            use std::os::unix::fs::FileExt;
            file.read_at(&mut buf[done..], off)
        };
        #[cfg(not(unix))]
        let result = {
            use std::os::windows::fs::FileExt;
            file.seek_read(&mut buf[done..], off)
        };
        match result {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("offset={offset}, expected={}, read={done}", buf.len()),
                ))
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// 创建空的 factors.proj；仅在 btrfs 上设置 NOCOW（chattr +C）。
/// NOCOW 让投影数据绕过 btrfs compress-force：可压缩的 f32 数据不再被压成大量碎片 extent
/// （实测同等数据 COW 8189 extents/GB vs NOCOW 16 extents/GB）。必须在空文件上设 +C
/// （已写入 extent 的文件设 +C 不影响旧数据）。
/// ext4 等非 btrfs 文件系统没有 btrfs COW，直接按普通文件写入即可。
/// btrfs 上 chattr 失败时降级为普通写并醒目警告，提示排查权限或文件系统。
fn create_nocow_proj_file(path: &Path) -> Result<File, String> {
    let f = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .open(path)
        .map_err(|e| format!("创建 proj 文件失败: {e}"))?;
    #[cfg(target_os = "linux")]
    {
        // 用已打开文件的 fd 判断实际文件系统，避免路径上的挂载点/软链接误判。
        let mut fs = std::mem::MaybeUninit::<libc::statfs>::uninit();
        if unsafe { libc::fstatfs(f.as_raw_fd(), fs.as_mut_ptr()) } != 0 {
            return Err(format!(
                "检查 proj 文件系统失败: {}",
                std::io::Error::last_os_error()
            ));
        }
        if unsafe { fs.assume_init() }.f_type != libc::BTRFS_SUPER_MAGIC {
            return Ok(f);
        }
        match std::process::Command::new("chattr")
            .arg("+C")
            .arg(path)
            .output()
        {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                eprintln!(
                    "⚠️⚠️⚠️ chattr +C 失败 status={:?} stderr={}。NOCOW 未生效，投影将碎片化！\
                     （生产 /hdd 不应出现此警告，请检查文件系统与 chattr 权限）",
                    o.status.code(),
                    String::from_utf8_lossy(&o.stderr).trim()
                );
            }
            Err(e) => {
                eprintln!(
                    "⚠️⚠️⚠️ 无法执行 chattr: {e}。NOCOW 未生效，投影将碎片化！（需 e2fsprogs 提供 chattr）"
                );
            }
        }
    }
    Ok(f)
}

/// 对 NOCOW 的 proj 文件 fallocate 预留 [0, len) 连续物理空间。
/// NOCOW 文件下 fallocate 创建真实未压缩 extent（与压缩 COW 文件不同，完全兼容），
/// 让整段 value 区物理连续。失败仅警告并退化为 NOCOW 普通顺序写（仍远少于 COW 碎片），不致命。
fn fallocate_proj(file: &mut File, len: u64) {
    #[cfg(target_os = "linux")]
    {
        let mut st = std::mem::MaybeUninit::<libc::statfs>::uninit();
        if unsafe { libc::fstatfs(file.as_raw_fd(), st.as_mut_ptr()) } == 0
            && unsafe { st.assume_init() }.f_type == 0x6969
        {
            return;
        }
    }
    #[cfg(target_os = "linux")]
    {
        let rc = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len as libc::off_t) };
        if rc != 0 {
            eprintln!("⚠️ proj fallocate 失败 rc={}，退化为 NOCOW 普通顺序写", rc);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, len);
    }
}

// ============================ 增量投影（delta）============================
//
// 背景：全量投影（finish_and_project）把整个分片的 chunk 区重排成 factors.proj，
// 追加少量新日期也要重写全部行（读 + 写 ≈ 2× store 体积的 I/O）。
//
// 增量投影：把"尚未投影的行"单独写成 `factors.proj.delta.<end_offset>`，格式与
// factors.proj 完全一致（同一个 write_proj_file），只是 total_rows = 新增行数。
// base 文件一个字节都不动；读取端按 base → delta 顺序把各段拼起来读。
//
// 崩溃恢复（幂等）：
// - 文件名里的 `<end_offset>` = 该 delta 覆盖到的 colblk chunk 区末尾偏移；
// - 每次写 delta 时都把「最新 delta 的全部行」+「新 chunk 的行」合并成一份新 delta
//   （新 delta 是旧 delta 的超集），写完 rename 落盘后才删旧 delta；
// - 收集新行的起点 = max(header.projected_offset, 最新 delta 的 end_offset)，
//   因此即使 header 已投影到的位置没来得及更新（崩溃），也不会把同一批 chunk 重复投影。
//
// 完整性判定：colblk 的 `file_len == projected_offset` ⟺ 所有 chunk 都已被
// base+delta 覆盖（投影结束会 set_len 截断到 chunk 区末尾）。不等时读取端回退到
// chunk 扫描（读全部 chunk，结果等价，只是慢），绝不静默漏行。

/// delta 文件名前缀（完整名 `factors.proj.delta.<end_offset>`）
const PROJ_DELTA_PREFIX: &str = "factors.proj.delta.";

/// 列出所有 delta 文件，按覆盖的 chunk 区末尾偏移升序返回 (end_offset, path)。
/// `.tmp` 等非纯数字后缀会被忽略（写入中途的临时文件不参与读取）。
fn list_delta_files(store_dir: &Path) -> Result<Vec<(u64, PathBuf)>, String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(store_dir).map_err(|e| format!("列出 delta {store_dir:?}: {e}"))? {
        let e = e.map_err(|e| format!("读取目录项: {e}"))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if let Some(suffix) = name.strip_prefix(PROJ_DELTA_PREFIX) {
            if let Ok(end) = suffix.parse::<u64>() {
                out.push((end, e.path()));
            }
        }
    }
    out.sort_by_key(|v| v.0);
    Ok(out)
}

// A corrupt/stale metadata cache must never trigger destructive dictionary recovery.
fn checkpoint_hash(cp: &serde_json::Value) -> Result<u64, String> {
    let fields = [
        "version",
        "factor_count",
        "data_end",
        "rows",
        "dates",
        "codes",
        "chunks",
    ];
    let payload: Vec<_> = fields.iter().map(|k| &cp[*k]).collect();
    let bytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
    Ok(bytes.iter().fold(14695981039346656037u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(1099511628211)
    }))
}
fn load_checkpoint(dir: &Path) -> Result<Option<serde_json::Value>, String> {
    let Some(bytes) = read_optional(&dir.join("chunks.checkpoint"))? else {
        return Ok(None);
    };
    let cp: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("chunk checkpoint 损坏: {e}"))?;
    let Some(hash) = cp["checksum"].as_str() else {
        return Ok(None);
    }; // pre-checksum checkpoints are only hints; scan once
    if hash != format!("{:016x}", checkpoint_hash(&cp)?) || cp["version"].as_u64() != Some(1) {
        return Err("chunk checkpoint 校验失败，未修改任何数据文件".into());
    }
    Ok(Some(cp))
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct DeltaPart {
    start: u64,
    end: u64,
    file: String,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct DeltaManifest {
    version: u32,
    base_end: u64,
    parts: Vec<DeltaPart>,
}
impl DeltaManifest {
    fn end(&self) -> u64 {
        self.parts.last().map(|p| p.end).unwrap_or(self.base_end)
    }
    fn load(dir: &Path) -> Result<Option<Self>, String> {
        let Some(bytes) = read_optional(&dir.join("projection.manifest"))? else {
            return Ok(None);
        };
        let m: Self = serde_json::from_slice(&bytes).map_err(|e| format!("投影清单损坏: {e}"))?;
        if m.version != 1 {
            return Err("投影清单版本不支持".into());
        }
        let mut end = m.base_end;
        for p in &m.parts {
            if p.start != end
                || p.end <= p.start
                || p.file != format!("{PROJ_DELTA_PREFIX}{}", p.end)
            {
                return Err("投影段覆盖有重叠/缺口".into());
            }
            end = p.end;
        }
        Ok(Some(m))
    }
    fn save(&self, dir: &Path) -> Result<(), String> {
        atomic_write(
            &dir.join("projection.manifest"),
            &serde_json::to_vec(self).map_err(|e| e.to_string())?,
        )
    }
}

/// 删除某分片的全部投影文件（base + 所有 delta）。
/// 只在"全量重投影/降级为未投影"路径调用：base 会被整片重写，旧 delta 若不删会重复计数。
fn remove_projection_files(store_dir: &Path) -> Result<(), String> {
    let base = store_dir.join("factors.proj");
    if base.exists() {
        std::fs::remove_file(&base).map_err(|e| format!("删除旧投影失败: {e}"))?;
    }
    for (_, p) in list_delta_files(store_dir)? {
        std::fs::remove_file(&p).map_err(|e| format!("删除旧 delta 投影失败: {e}"))?;
    }
    let manifest = store_dir.join("projection.manifest");
    match std::fs::remove_file(&manifest) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("删除投影清单: {e}")),
    }
    sync_dir(store_dir)?;
    Ok(())
}

/// value 区分段强制落盘的段大小。挂载的耐心约 189 秒，按 NAS 实测单次 1 GiB 确认最慢
/// 14.8 秒算，留 13 倍余量；取 1 GiB。环境变量覆盖只给测试用（好在 MB 级 store 上验证
/// 分段确实发生），一旦设了就明确打一行提示，免得被当成生产调参用。
fn proj_sync_chunk() -> usize {
    match std::env::var("RUST_PYFUNC_PROJ_SYNC_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(v) if v > 0 => {
            eprintln!(
                "⚠️ RUST_PYFUNC_PROJ_SYNC_CHUNK={v} 覆盖了投影分段确认的默认段大小，这个开关只给测试用"
            );
            v
        }
        _ => 1 << 30,
    }
}

/// 写入 value 区并逐段确认。整段只在最后确认一次，会让本地内核把远超对面吸收速度的数据
/// 推给对面，对面缓存一满就停住，耐心（约 189 秒）用尽后内核把那批写丢掉，调用方只看到
/// 一个 I/O 错误，hm95 投影就是这么挂的。独立核验实测：64 GB 一次确认时，第一次确认在
/// 192.6 秒报 EIO，之后服务端那 64 GB 里约 30 GB 内容是空的，而且再确认一次会假报成功；
/// 同样 64 GB 改成每 1 GiB 确认一次，64 次确认零失败、读回 65536 块全对。分段才是真正
/// 防住这件事的一步，所以这里不靠失败重试，靠把未确认量压在一段以内。
fn write_proj_values(
    proj_file: &mut File,
    buf: &[u8],
    path: &Path,
    chunk: usize,
) -> Result<(), String> {
    for piece in buf.chunks(chunk) {
        proj_file
            .write_all(piece)
            .map_err(|e| format!("写 value 段批量失败: {e}"))?;
        sync_file(proj_file, &path.display().to_string())?;
    }
    Ok(())
}

/// 把一组行写成 v3 格式投影文件（header + 共享行序段 + 每因子连续 raw f32 段）。
/// 全量投影（factors.proj）与增量 delta（factors.proj.delta.<end>）共用同一份布局，
/// 因此读取端对两者用同一套解析逻辑。
fn write_proj_file(
    path: &Path,
    date_ids: &[u32],
    code_ids: &[u32],
    factor_values: &[Vec<f32>],
) -> Result<(), String> {
    let total_rows = date_ids.len();
    let factor_count = factor_values.len();
    if code_ids.len() != total_rows {
        return Err(format!(
            "投影行数不一致: date_ids={total_rows}, code_ids={}",
            code_ids.len()
        ));
    }
    for (f, v) in factor_values.iter().enumerate() {
        if v.len() != total_rows {
            return Err(format!(
                "投影因子 {f} 值数 {} != 行数 {total_rows}",
                v.len()
            ));
        }
    }

    let mut proj_file = create_nocow_proj_file(path)?;
    let project_start: u64 = 0;
    // 头布局：[proj_format_version u32][factor_count u32][total_rows u64]
    //         [row_order_offset u64][row_order_csz u64][factor_count × (val_off u64, val_csz u64)]
    let header_size = 32 + factor_count * 16;
    proj_file
        .seek(SeekFrom::Start(project_start))
        .map_err(|e| format!("seek 投影起点失败: {e}"))?;
    proj_file
        .write_all(&vec![0u8; header_size])
        .map_err(|e| format!("写投影头占位失败: {e}"))?;

    // 共享行序段（[date_id, code_id] × total_rows，zstd 压缩）
    let mut ro_bytes = Vec::with_capacity(total_rows * ID_BYTES * 2);
    for i in 0..total_rows {
        ro_bytes.extend_from_slice(&date_ids[i].to_le_bytes());
        ro_bytes.extend_from_slice(&code_ids[i].to_le_bytes());
    }
    let ro_compressed =
        zstd::encode_all(&ro_bytes[..], ZSTD_LEVEL).map_err(|e| format!("行序段压缩失败: {e}"))?;
    let row_order_offset = project_start + header_size as u64;
    let row_order_csz = ro_compressed.len() as u64;
    proj_file
        .write_all(&ro_compressed)
        .map_err(|e| format!("写共享行序段失败: {e}"))?;

    // 每因子 value 段（raw f32，窗口化 rayon 并行生成，顺序追加）
    let mut cur = row_order_offset + row_order_csz;
    let value_area_size = (total_rows * factor_count * F32_BYTES) as u64;
    fallocate_proj(&mut proj_file, cur + value_area_size);
    let window = 256usize;
    let mut val_offsets: Vec<(u64, u64)> = Vec::with_capacity(factor_count);
    let mut f0 = 0usize;
    while f0 < factor_count {
        let f1 = (f0 + window).min(factor_count);
        let segments: Vec<Vec<u8>> = (f0..f1)
            .into_par_iter()
            .map(|fi| -> Vec<u8> {
                let vals = &factor_values[fi];
                let mut seg = Vec::with_capacity(total_rows * F32_BYTES);
                for &v in vals.iter() {
                    seg.extend_from_slice(&v.to_le_bytes());
                }
                seg
            })
            .collect();
        let mut batch_buf: Vec<u8> = Vec::with_capacity(segments.len() * total_rows * F32_BYTES);
        for c in &segments {
            let csz = c.len() as u64;
            val_offsets.push((cur, csz));
            cur += csz;
            batch_buf.extend_from_slice(c);
        }
        write_proj_values(&mut proj_file, &batch_buf, path, proj_sync_chunk())?;
        f0 = f1;
    }
    proj_file
        .flush()
        .map_err(|e| format!("flush 投影区失败: {e}"))?;

    // 回填投影头
    let mut hdr = Vec::with_capacity(header_size);
    hdr.extend_from_slice(&PROJ_FORMAT_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(factor_count as u32).to_le_bytes());
    hdr.extend_from_slice(&(total_rows as u64).to_le_bytes());
    hdr.extend_from_slice(&row_order_offset.to_le_bytes());
    hdr.extend_from_slice(&row_order_csz.to_le_bytes());
    for (off, csz) in &val_offsets {
        hdr.extend_from_slice(&off.to_le_bytes());
        hdr.extend_from_slice(&csz.to_le_bytes());
    }
    proj_file
        .seek(SeekFrom::Start(project_start))
        .map_err(|e| format!("seek 回填投影头失败: {e}"))?;
    proj_file
        .write_all(&hdr)
        .map_err(|e| format!("回填投影头失败: {e}"))?;
    proj_file
        .flush()
        .map_err(|e| format!("flush 投影头失败: {e}"))?;
    Ok(())
}

/// 读一个 v3 格式投影文件（base 或 delta），把行追加到调用方的缓冲区。
/// 用于增量投影时把"已有 delta 的行"读回来合并。
fn read_proj_file_into(
    path: &Path,
    date_ids: &mut Vec<u32>,
    code_ids: &mut Vec<u32>,
    factor_values: &mut [Vec<f32>],
) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("打开投影文件失败: {e}"))?;
    let mut hdr = [0u8; 32];
    if pread_at(&file, &mut hdr, 0).map_err(|e| format!("读投影头失败: {e}"))? != 32 {
        return Err("读投影头失败（文件过短）".to_string());
    }
    let ver = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    if ver != PROJ_FORMAT_VERSION {
        return Err(format!(
            "投影文件格式版本 {ver}（期望 {PROJ_FORMAT_VERSION}）: {path:?}"
        ));
    }
    let fc = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    if fc != factor_values.len() {
        return Err(format!(
            "投影因子数不一致: 文件 {fc} vs 期望 {}",
            factor_values.len()
        ));
    }
    let total_rows = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let row_order_offset = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    let row_order_csz = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;

    let mut idx_bytes = vec![0u8; fc * 16];
    if pread_at(&file, &mut idx_bytes, 32).map_err(|e| format!("读投影索引失败: {e}"))? != fc * 16
    {
        return Err("读投影索引失败（文件过短）".to_string());
    }
    let mut ro_raw = vec![0u8; row_order_csz];
    if pread_at(&file, &mut ro_raw, row_order_offset).map_err(|e| format!("读行序段失败: {e}"))?
        != row_order_csz
    {
        return Err("读行序段失败（文件过短）".to_string());
    }
    let ro = zstd::decode_all(&ro_raw[..]).map_err(|e| format!("解压行序段失败: {e}"))?;
    if ro.len() != total_rows * ID_BYTES * 2 {
        return Err(format!(
            "行序段长度 {} != 期望 {}",
            ro.len(),
            total_rows * ID_BYTES * 2
        ));
    }
    for i in 0..total_rows {
        date_ids.push(u32::from_le_bytes(ro[i * 8..i * 8 + 4].try_into().unwrap()));
        code_ids.push(u32::from_le_bytes(
            ro[i * 8 + 4..i * 8 + 8].try_into().unwrap(),
        ));
    }
    for f in 0..fc {
        let off = u64::from_le_bytes(idx_bytes[f * 16..f * 16 + 8].try_into().unwrap());
        let csz =
            u64::from_le_bytes(idx_bytes[f * 16 + 8..f * 16 + 16].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; csz];
        if pread_at(&file, &mut raw, off).map_err(|e| format!("读因子 {f} 值段失败: {e}"))? != csz
        {
            return Err(format!("读因子 {f} 值段失败（文件过短）"));
        }
        if csz != total_rows * F32_BYTES {
            return Err(format!(
                "因子 {f} 值段 {csz}B != 期望 {}B",
                total_rows * F32_BYTES
            ));
        }
        factor_values[f].extend(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())),
        );
    }
    Ok(())
}

// ============================ 常量 ============================

/// 数据文件魔数 "RPFBINV5"
const COLBLK_MAGIC: [u8; 8] = *b"RPFBINV5";
/// 索引文件魔数 "RPFBIDX6"
/// V6：dates/codes 改为 append-only 独立文件（dates.bin/codes.bin），factors.idx 只存 header+因子名。
/// 消除 append_batch 每 batch 全量重写 idx（含 61344 因子名 2.4MB）的写盘瓶颈。
/// 旧 RPFBIDX5 数据自然报错（parse_idx_header magic 校验），需清空 store_dir 重跑。
const IDX_MAGIC: [u8; 8] = *b"RPFBIDX6";
const COLBLK_VERSION: u32 = 5;
const IDX_VERSION: u32 = 6;
/// colblk header 固定 64 字节
const COLBLK_HEADER_SIZE: usize = 64;
/// idx header 固定 64 字节
const IDX_HEADER_SIZE: usize = 64;
/// zstd 压缩等级
const ZSTD_LEVEL: i32 = 1; // level 1：浮点数据压缩比loss小，速度快5-10倍
/// date_id / code_id 编码宽度（用 u32 留余量，突破旧 colblk_cache_v2 的 u16 上限）
const ID_BYTES: usize = 4;
/// 股票代码在字典里的固定槽位
const CODE_SLOT_BYTES: usize = 16;
/// 因子值宽度（f32）
const F32_BYTES: usize = 4;
/// 投影区格式版本，写在 colblk header reserved[44..48]。
/// 0 = 追加期未投影；2 = 去冗余新格式（共享行序 + 每因子 value 列）。旧 1.x 格式不兼容。
const PROJ_FORMAT_VERSION: u32 = 3; // V3: 投影 value 段不压缩（raw f32），让 btrfs 单层压缩避免碎片化
/// fallocate 每次预留的连续空间大小（2GB）。
/// 追加写入在预留区内填充，避免 btrfs 在满盘上把 colblk 切成百万级碎片 extent
/// （实测 2.4M extent → 读回 90MB/s 寻道受限；预留后 extent 数降到 ~150/shard，
///  再叠加投影前 defrag，读取命中顺序带宽）。值可调大（如 16GB）进一步减少 extent 数。
const FALLOCATE_RESERVE: u64 = 2 * 1024 * 1024 * 1024;
/// append_batch 改动 B：colblk header 每 N 个 chunk 才同步一次。
/// 断点续算靠 chunk 区扫描重建 chunk_index（from_existing 不读 header 的 chunk_count），故降频安全。
const HEADER_SYNC_EVERY_CHUNKS: u32 = 64;

// ============================ colblk Header ============================
// 字段布局（小端）：
//   [0..8]   magic "RPFBINV5"
//   [8..12]  version u32
//   [12..20] record_count u64  —— 已写入的总行数（date×code 对）
//   [20..24] factor_count u32  —— 原始因子数 F
//   [24..28] chunk_count u32   —— 已追加 chunk 数
//   [28..32] date_count u32    —— 字典日期数（追加期增量增长）
//   [32..36] code_count u32    —— 字典股票数
//   [36..44] projected_offset u64 —— 投影区起始偏移；0 表示未投影（追加期）
//            注意：追加期此字段恒为 0，下一 chunk 写入位置由"文件末尾"决定（seek End）。
//   [44..64] reserved

fn write_colblk_header_fields(
    file: &mut File,
    record_count: u64,
    factor_count: u32,
    chunk_count: u32,
    date_count: u32,
    code_count: u32,
    projected_offset: u64,
    proj_format_version: u32,
) -> Result<(), String> {
    let mut buf = [0u8; COLBLK_HEADER_SIZE];
    buf[0..8].copy_from_slice(&COLBLK_MAGIC);
    buf[8..12].copy_from_slice(&COLBLK_VERSION.to_le_bytes());
    buf[12..20].copy_from_slice(&record_count.to_le_bytes());
    buf[20..24].copy_from_slice(&factor_count.to_le_bytes());
    buf[24..28].copy_from_slice(&chunk_count.to_le_bytes());
    buf[28..32].copy_from_slice(&date_count.to_le_bytes());
    buf[32..36].copy_from_slice(&code_count.to_le_bytes());
    buf[36..44].copy_from_slice(&projected_offset.to_le_bytes());
    buf[44..48].copy_from_slice(&proj_format_version.to_le_bytes());
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek header 失败: {e}"))?;
    file.write_all(&buf)
        .map_err(|e| format!("写 header 失败: {e}"))?;
    file.flush()
        .map_err(|e| format!("flush header 失败: {e}"))?;
    Ok(())
}

/// 解析 colblk header
pub struct ColblkHeader {
    pub record_count: u64,
    pub factor_count: usize,
    pub chunk_count: u32,
    pub date_count: usize,
    pub code_count: usize,
    pub projected_offset: u64,
    pub proj_format_version: u32,
}

fn parse_colblk_header(bytes: &[u8]) -> Result<ColblkHeader, String> {
    if bytes.len() < COLBLK_HEADER_SIZE {
        return Err(format!(
            "colblk header 过短: {} < {}",
            bytes.len(),
            COLBLK_HEADER_SIZE
        ));
    }
    if &bytes[0..8] != &COLBLK_MAGIC {
        return Err(format!(
            "colblk 魔数错误: {:?}（期望 {:?}）",
            &bytes[0..8],
            COLBLK_MAGIC
        ));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != COLBLK_VERSION {
        return Err(format!(
            "不支持的 colblk 版本 {version}，期望 {COLBLK_VERSION}"
        ));
    }
    Ok(ColblkHeader {
        record_count: u64::from_le_bytes(bytes[12..20].try_into().unwrap()),
        factor_count: u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize,
        chunk_count: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        date_count: u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize,
        code_count: u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize,
        projected_offset: u64::from_le_bytes(bytes[36..44].try_into().unwrap()),
        proj_format_version: u32::from_le_bytes(bytes[44..48].try_into().unwrap()),
    })
}

// ============================ idx 文件 ============================
// 布局：
//   [0..8]   magic "RPFBIDX5"
//   [8..12]  version u32
//   [12..16] factor_count u32
//   [16..20] date_count u32
//   [20..24] code_count u32
//   [24..32] projected_flag u64（0=追加中, 非0=已投影）
//   [32..64] reserved
//   因子名区：factor_count × 长度前缀字符串（u16 长度 + utf8 字节）
//   日期字典：date_count × i64（小端）
//   股票字典：code_count × 16 字节（null-terminated）

struct IdxHeader {
    factor_count: usize,
    projected_flag: u64,
}

fn parse_idx_header(bytes: &[u8]) -> Result<IdxHeader, String> {
    if bytes.len() < IDX_HEADER_SIZE {
        return Err("idx header 过短".to_string());
    }
    if &bytes[0..8] != &IDX_MAGIC {
        return Err(format!(
            "idx 魔数错误: {:?}（期望 {:?}）；若是旧格式数据，请清空 store_dir 重跑",
            &bytes[0..8],
            &IDX_MAGIC
        ));
    }
    Ok(IdxHeader {
        factor_count: u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize,
        projected_flag: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
    })
}

/// 字典：因子名、日期、股票代码。所有 id 对应其在数组中的下标。
pub struct FactorDict {
    pub factor_names: Vec<String>,
    /// date_id → 真实日期 i64
    pub dates: Vec<i64>,
    /// code_id → 股票代码（不带交易所后缀）
    pub codes: Vec<String>,
    /// 反查：真实日期 → date_id
    pub date_to_id: HashMap<i64, u32>,
    /// 反查：股票代码 → code_id
    pub code_to_id: HashMap<String, u32>,
}

impl FactorDict {
    fn new(factor_names: Vec<String>) -> Self {
        Self {
            factor_names,
            dates: Vec::new(),
            codes: Vec::new(),
            date_to_id: HashMap::new(),
            code_to_id: HashMap::new(),
        }
    }

    /// 查/分配 date_id（不存在则分配）
    fn intern_date(&mut self, date: i64) -> u32 {
        if let Some(&id) = self.date_to_id.get(&date) {
            return id;
        }
        let id = self.dates.len() as u32;
        self.dates.push(date);
        self.date_to_id.insert(date, id);
        id
    }

    fn intern_code(&mut self, code: &str) -> u32 {
        if let Some(&id) = self.code_to_id.get(code) {
            return id;
        }
        let id = self.codes.len() as u32;
        self.codes.push(code.to_string());
        self.code_to_id.insert(code.to_string(), id);
        id
    }

    /// 写 idx 骨架（header + 因子名区）。V6：dates/codes 不在此文件，改 append-only 到 dates.bin/codes.bin。
    /// 仅 create（全新 store）和 finish_and_project（投影结束更新 projected_flag）调用。
    fn write_idx_skeleton(&self, path: &Path, projected_flag: u64) -> Result<(), String> {
        let mut buf: Vec<u8> = Vec::with_capacity(IDX_HEADER_SIZE + self.factor_names.len() * 40);
        let mut hdr = [0u8; IDX_HEADER_SIZE];
        hdr[0..8].copy_from_slice(&IDX_MAGIC);
        hdr[8..12].copy_from_slice(&IDX_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(self.factor_names.len() as u32).to_le_bytes());
        // [16..24] date_count/code_count 已废弃（V6 由 dates.bin/codes.bin 文件大小决定），置 0
        hdr[24..32].copy_from_slice(&projected_flag.to_le_bytes());
        buf.extend_from_slice(&hdr);
        // 因子名区（create 后永不变）
        for name in &self.factor_names {
            let bytes = name.as_bytes();
            let len = bytes.len() as u16;
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(bytes);
        }
        atomic_write(path, &buf)?;
        Ok(())
    }

    /// 读取 idx：factors.idx（header + 因子名）+ dates.bin（append-only i64 序列）+ codes.bin（append-only 16字节槽）。
    /// dates.len() = dates.bin 字节数 / 8；codes.len() = codes.bin 字节数 / CODE_SLOT_BYTES。
    /// 文件大小即边界，无需 header 的 count 字段，杜绝 off-by-one。
    fn read_idx(store_dir: &Path) -> Result<(Self, u64), String> {
        let idx_path = store_dir.join("factors.idx");
        let bytes =
            std::fs::read(&idx_path).map_err(|e| format!("读取 idx 文件失败 {idx_path:?}: {e}"))?;
        let hdr = parse_idx_header(&bytes)?;
        let mut pos = IDX_HEADER_SIZE;
        // 因子名
        let mut factor_names = Vec::with_capacity(hdr.factor_count);
        for _ in 0..hdr.factor_count {
            if pos + 2 > bytes.len() {
                return Err("idx 因子名区截断".to_string());
            }
            let len = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + len > bytes.len() {
                return Err("idx 因子名截断".to_string());
            }
            let name = String::from_utf8(bytes[pos..pos + len].to_vec())
                .map_err(|e| format!("idx 因子名 utf8 失败: {e}"))?;
            factor_names.push(name);
            pos += len;
        }
        // 日期字典：dates.bin（纯 i64 序列，append-only）
        let dates_path = store_dir.join("dates.bin");
        let dates_bytes = std::fs::read(&dates_path)
            .map_err(|e| format!("读取 dates.bin 失败 {dates_path:?}: {e}"))?;
        if dates_bytes.len() % 8 != 0 {
            return Err(format!(
                "dates.bin 长度 {} 非 8 字节对齐（崩溃残留），请清空 store_dir 重跑",
                dates_bytes.len()
            ));
        }
        let n_dates = dates_bytes.len() / 8;
        let mut dates = Vec::with_capacity(n_dates);
        let mut date_to_id = HashMap::with_capacity(n_dates);
        // dates.bin 是 append-only 的 i64 序列，可能因多次续算/崩溃残留出现重复条目。
        // 写入端 intern_date 用「首次出现顺序」作 id，故读取端必须同样保序去重：
        // 跳过已见过的 date，仅对首次出现分配 id（= 当前 dates.len()），与写入端语义一致。
        // 若不去重，位置 i 与去重 id 错位，会把后期数据「藏」在 id 表之外无法读取。
        for i in 0..n_dates {
            let d = i64::from_le_bytes(dates_bytes[i * 8..i * 8 + 8].try_into().unwrap());
            if date_to_id.contains_key(&d) {
                continue;
            }
            let id = dates.len() as u32;
            date_to_id.insert(d, id);
            dates.push(d);
        }
        // 股票字典：codes.bin（纯 16 字节槽，append-only）
        let codes_path = store_dir.join("codes.bin");
        let codes_bytes = std::fs::read(&codes_path)
            .map_err(|e| format!("读取 codes.bin 失败 {codes_path:?}: {e}"))?;
        if codes_bytes.len() % CODE_SLOT_BYTES != 0 {
            return Err(format!(
                "codes.bin 长度 {} 非 {} 字节对齐（崩溃残留），请清空 store_dir 重跑",
                codes_bytes.len(),
                CODE_SLOT_BYTES
            ));
        }
        let n_codes = codes_bytes.len() / CODE_SLOT_BYTES;
        let mut codes = Vec::with_capacity(n_codes);
        let mut code_to_id = HashMap::with_capacity(n_codes);
        // codes.bin 同 dates.bin，可能含重复条目。保序去重，与写入端 intern_code 语义一致。
        for i in 0..n_codes {
            let slot = &codes_bytes[i * CODE_SLOT_BYTES..(i + 1) * CODE_SLOT_BYTES];
            let end = slot.iter().position(|&b| b == 0).unwrap_or(CODE_SLOT_BYTES);
            let code = String::from_utf8(slot[..end].to_vec())
                .map_err(|e| format!("codes.bin utf8 失败: {e}"))?;
            if code_to_id.contains_key(&code) {
                continue;
            }
            let id = codes.len() as u32;
            code_to_id.insert(code.clone(), id);
            codes.push(code);
        }
        Ok((
            Self {
                factor_names,
                dates,
                codes,
                date_to_id,
                code_to_id,
            },
            hdr.projected_flag,
        ))
    }
}

// ============================ Writer ============================

/// 列式因子存储写入器。
///
/// 生命周期：
/// 1. `open` / `create`：新建或断点续算加载
/// 2. `append_batch`：collector 线程反复调用，攒批按列重排追加 chunk
/// 3. `finish_and_project`：计算结束后投影，让回测顺序读
pub struct FactorStoreWriter {
    store_dir: PathBuf,
    colblk_path: PathBuf,
    idx_path: PathBuf,
    colblk_file: File,
    /// dates 字典 append-only 文件句柄（dates.bin，O_APPEND）。intern 新增项时追加。
    dates_file: File,
    /// codes 字典 append-only 文件句柄（codes.bin，O_APPEND）。
    codes_file: File,
    dict: FactorDict,
    factor_count: usize,
    record_count: u64,
    chunk_count: u32,
    /// 自上次 colblk header 同步以来的 chunk 数（改动 B：降频写 header）。
    chunks_since_header_sync: u32,
    projected_offset: u64,
    /// chunk 索引：每个 chunk 的 (data_file_offset, compressed_size, n_in_batch)
    /// 用于投影阶段快速定位
    chunk_index: Vec<(u64, u32, u32)>,
    /// 投影区格式版本（0=未投影/旧，PROJ_FORMAT_VERSION=新格式）。投影后置位。
    proj_format_version: u32,
    /// 实际数据末尾（header + 所有 chunk 的字节偏移）。fallocate 预留后 file size > data_end，
    /// 故追加必须用 data_end 定位，不能用 seek End（会落到预留尾部）。
    data_end: u64,
    /// fallocate 已预留到的偏移（file 在 [0, allocated_end) 已分配物理空间）。
    /// u64::MAX 表示 fallocate 不可用/已放弃，退化为普通追加。
    allocated_end: u64,
    /// fallocate 是否已警告过失败（避免刷屏）。
    fallocate_warned: bool,
    /// 增量投影模式：追加新 chunk 时保留已有投影（base + delta）不删，
    /// 收尾时只把未投影的新行写成 factors.proj.delta.<end>（base 一个字节不动）。
    /// false = 旧行为：追加即删投影降级，收尾时整片重投影。
    incremental: bool,
}

const COLBLK_TRANSPOSE_TILE: usize = 64;

fn transpose_task_col_chunk_bytes(
    chunk: &mut [u8],
    col_base: usize,
    col_bytes: usize,
    results: &[TaskResult],
) {
    let n_rows = results.len();
    let cw = chunk.len() / col_bytes;
    let mut tile = [0.0f32; COLBLK_TRANSPOSE_TILE * COLBLK_TRANSPOSE_TILE];
    let mut row_base = 0usize;
    while row_base < n_rows {
        let rh = (n_rows - row_base).min(COLBLK_TRANSPOSE_TILE);
        for r in 0..rh {
            let src = &results[row_base + r].facs[col_base..col_base + cw];
            tile[r * COLBLK_TRANSPOSE_TILE..r * COLBLK_TRANSPOSE_TILE + cw].copy_from_slice(src);
        }
        for c in 0..cw {
            let dst_off = c * col_bytes + row_base * F32_BYTES;
            let dst = &mut chunk[dst_off..dst_off + rh * F32_BYTES];
            for r in 0..rh {
                dst[r * 4..r * 4 + 4]
                    .copy_from_slice(&tile[r * COLBLK_TRANSPOSE_TILE + c].to_le_bytes());
            }
        }
        row_base += rh;
    }
}

fn transpose_task_results_to_col_bytes(
    factors_bytes: &mut [u8],
    results: &[TaskResult],
    factor_count: usize,
) {
    let n_rows = results.len();
    if n_rows == 0 || factor_count == 0 {
        return;
    }
    let col_bytes = n_rows * F32_BYTES;
    let tile_chunk_bytes = COLBLK_TRANSPOSE_TILE * col_bytes;
    let use_par = rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
        && n_rows.saturating_mul(factor_count) >= 65_536;
    if use_par {
        use rayon::prelude::*;
        factors_bytes
            .par_chunks_mut(tile_chunk_bytes)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                transpose_task_col_chunk_bytes(
                    chunk,
                    chunk_idx * COLBLK_TRANSPOSE_TILE,
                    col_bytes,
                    results,
                );
            });
    } else {
        for (chunk_idx, chunk) in factors_bytes.chunks_mut(tile_chunk_bytes).enumerate() {
            transpose_task_col_chunk_bytes(
                chunk,
                chunk_idx * COLBLK_TRANSPOSE_TILE,
                col_bytes,
                results,
            );
        }
    }
}

fn transpose_flat_col_chunk_bytes(
    chunk: &mut [u8],
    col_base: usize,
    col_bytes: usize,
    row_major_vals: &[f32],
    n_cols: usize,
    accepted_rows: &[usize],
) {
    let n_rows = accepted_rows.len();
    let cw = chunk.len() / col_bytes;
    let mut tile = [0.0f32; COLBLK_TRANSPOSE_TILE * COLBLK_TRANSPOSE_TILE];
    let mut row_base = 0usize;
    while row_base < n_rows {
        let rh = (n_rows - row_base).min(COLBLK_TRANSPOSE_TILE);
        for r in 0..rh {
            let row_off = accepted_rows[row_base + r] * n_cols + col_base;
            let src = &row_major_vals[row_off..row_off + cw];
            tile[r * COLBLK_TRANSPOSE_TILE..r * COLBLK_TRANSPOSE_TILE + cw].copy_from_slice(src);
        }
        for c in 0..cw {
            let dst_off = c * col_bytes + row_base * F32_BYTES;
            let dst = &mut chunk[dst_off..dst_off + rh * F32_BYTES];
            for r in 0..rh {
                dst[r * 4..r * 4 + 4]
                    .copy_from_slice(&tile[r * COLBLK_TRANSPOSE_TILE + c].to_le_bytes());
            }
        }
        row_base += rh;
    }
}

fn transpose_flat_rows_to_col_bytes(
    factors_bytes: &mut [u8],
    row_major_vals: &[f32],
    n_cols: usize,
    accepted_rows: &[usize],
) {
    let n_rows = accepted_rows.len();
    if n_rows == 0 || n_cols == 0 {
        return;
    }
    let col_bytes = n_rows * F32_BYTES;
    let tile_chunk_bytes = COLBLK_TRANSPOSE_TILE * col_bytes;
    let use_par = rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
        && n_rows.saturating_mul(n_cols) >= 65_536;
    if use_par {
        use rayon::prelude::*;
        factors_bytes
            .par_chunks_mut(tile_chunk_bytes)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                transpose_flat_col_chunk_bytes(
                    chunk,
                    chunk_idx * COLBLK_TRANSPOSE_TILE,
                    col_bytes,
                    row_major_vals,
                    n_cols,
                    accepted_rows,
                );
            });
    } else {
        for (chunk_idx, chunk) in factors_bytes.chunks_mut(tile_chunk_bytes).enumerate() {
            transpose_flat_col_chunk_bytes(
                chunk,
                chunk_idx * COLBLK_TRANSPOSE_TILE,
                col_bytes,
                row_major_vals,
                n_cols,
                accepted_rows,
            );
        }
    }
}

impl FactorStoreWriter {
    /// 新建存储（或断点续算）。
    /// `factor_names`：原始因子名列表，长度必须等于每条结果的因子数。
    /// `incremental`：true = 增量投影模式（追加不删投影，收尾只投影新行）。
    pub fn open(
        store_dir: &str,
        factor_names: &[String],
        incremental: bool,
    ) -> Result<Self, String> {
        let store_dir = PathBuf::from(store_dir);
        if store_dir
            .join(SEGMENT_MANIFEST_NAME)
            .try_exists()
            .map_err(|e| format!("检查直接列段目录失败: {e}"))?
        {
            return Err(format!(
                "{store_dir:?} 是直接列段存储，不能用 colblk 写入；请沿用直接列段模式或使用新目录"
            ));
        }
        std::fs::create_dir_all(&store_dir).map_err(|e| format!("创建 store_dir 失败: {e}"))?;
        let colblk_path = store_dir.join("factors.colblk");
        let idx_path = store_dir.join("factors.idx");

        let factor_count = factor_names.len();

        // 断点续算：colblk 和 idx 都存在 → 加载并校验因子数一致
        if colblk_path.exists() && idx_path.exists() {
            return Self::resume(colblk_path, idx_path, factor_names, incremental);
        }

        // 全新创建
        let mut colblk_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&colblk_path)
            .map_err(|e| format!("创建 colblk 失败: {e}"))?;

        let dict = FactorDict::new(factor_names.to_vec());
        // 写空 header（record_count=0 等），然后定位到 header 之后等待追加
        write_colblk_header_fields(&mut colblk_file, 0, factor_count as u32, 0, 0, 0, 0, 0)?;
        colblk_file
            .seek(SeekFrom::Start(COLBLK_HEADER_SIZE as u64))
            .map_err(|e| format!("seek 起始位置失败: {e}"))?;
        // 写 idx 骨架（V6：header + 因子名，dates/codes 改 append-only 独立文件）
        dict.write_idx_skeleton(&idx_path, 0)?;
        // 创建空的 dates.bin / codes.bin（read+write，后续 append_dict_entries 用 seek End 追加）
        let dates_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(store_dir.join("dates.bin"))
            .map_err(|e| format!("创建 dates.bin 失败: {e}"))?;
        let codes_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(store_dir.join("codes.bin"))
            .map_err(|e| format!("创建 codes.bin 失败: {e}"))?;

        // fallocate 预留初始连续空间，避免追加期碎片化（见 FALLOCATE_RESERVE 注释）。
        // 仅 Linux 启用（btrfs 抗碎片化）；macOS/Windows 无 fallocate，allocated_end=u64::MAX 退化为普通追加。
        let mut allocated_end = COLBLK_HEADER_SIZE as u64;
        let mut fallocate_warned = false;
        #[cfg(target_os = "linux")]
        {
            let rc = if StorageProfile::detect(&store_dir)?.network {
                -1
            } else {
                unsafe {
                    libc::fallocate(
                        colblk_file.as_raw_fd(),
                        0,
                        COLBLK_HEADER_SIZE as libc::off_t,
                        FALLOCATE_RESERVE as libc::off_t,
                    )
                }
            };
            if rc == 0 {
                allocated_end = COLBLK_HEADER_SIZE as u64 + FALLOCATE_RESERVE;
            } else {
                fallocate_warned = true;
                allocated_end = u64::MAX; // fallocate 不可用，退化为普通追加
                if !StorageProfile::detect(&store_dir)?.network {
                    eprintln!(
                        "⚠️ fallocate 初始预留失败，普通追加: {}",
                        std::io::Error::last_os_error()
                    );
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            allocated_end = u64::MAX; // 非 Linux 无 fallocate，退化为普通追加
        }

        let mut writer = Self {
            store_dir: store_dir.clone(),
            colblk_path,
            idx_path,
            colblk_file,
            dates_file,
            codes_file,
            dict,
            factor_count,
            record_count: 0,
            chunk_count: 0,
            chunks_since_header_sync: 0,
            projected_offset: 0,
            chunk_index: Vec::new(),
            proj_format_version: 0,
            data_end: COLBLK_HEADER_SIZE as u64,
            allocated_end,
            fallocate_warned,
            incremental,
        };
        if StorageProfile::detect(&writer.store_dir)?.network {
            writer.commit()?;
        }
        Ok(writer)
    }

    /// 断点续算：加载已有 colblk + idx，重建 chunk_index
    fn resume(
        colblk_path: PathBuf,
        idx_path: PathBuf,
        expected_factor_names: &[String],
        incremental: bool,
    ) -> Result<Self, String> {
        let store_dir = colblk_path.parent().unwrap().to_path_buf();
        if StorageProfile::detect(&store_dir)?.network {
            if let Some(cp) = load_checkpoint(&store_dir)? {
                if cp["factor_count"].as_u64() != Some(expected_factor_names.len() as u64)
                    || cp["data_end"]
                        .as_u64()
                        .filter(|&end| {
                            end <= std::fs::metadata(&colblk_path)
                                .map(|m| m.len())
                                .unwrap_or(0)
                        })
                        .is_none()
                {
                    return Err("checkpoint 与数据文件不一致，未修改字典".into());
                }
                for (field, name, stride) in
                    [("dates", "dates.bin", 8u64), ("codes", "codes.bin", 16u64)]
                {
                    let size = cp[field]
                        .as_u64()
                        .and_then(|n| n.checked_mul(stride))
                        .ok_or("checkpoint 字典大小无效")?;
                    let file = OpenOptions::new()
                        .write(true)
                        .open(store_dir.join(name))
                        .map_err(|e| e.to_string())?;
                    let len = file.metadata().map_err(|e| e.to_string())?.len();
                    if len < size {
                        return Err(format!("已提交字典 {name} 截断"));
                    }
                    if len > size {
                        file.set_len(size).map_err(|e| e.to_string())?;
                        sync_file(&file, name)?;
                    }
                }
            }
        }
        let (dict, _projected_flag) = FactorDict::read_idx(&store_dir)?;
        if dict.factor_names != *expected_factor_names {
            return Err(format!(
                "断点续算因子名不匹配: idx 有 {} 个因子，期望 {} 个因子。\n                 现有前 5 个: {:?}\n                 期望前 5 个: {:?}\n                 补充因子必须写入新的 group 子目录，不能直接追加到已有初版 store。",
                dict.factor_names.len(),
                expected_factor_names.len(),
                &dict.factor_names.iter().take(5).collect::<Vec<_>>(),
                &expected_factor_names.iter().take(5).collect::<Vec<_>>(),
            ));
        }
        let factor_count = dict.factor_names.len();

        // 解析 colblk header
        let mut colblk_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&colblk_path)
            .map_err(|e| format!("打开 colblk 失败: {e}"))?;
        let mut hdr_buf = [0u8; COLBLK_HEADER_SIZE];
        colblk_file
            .read_exact(&mut hdr_buf)
            .map_err(|e| format!("读 colblk header 失败: {e}"))?;
        let hdr = parse_colblk_header(&hdr_buf)?;
        if hdr.factor_count != factor_count {
            return Err(format!(
                "colblk factor_count={} 与 idx factor_count={} 不一致",
                hdr.factor_count, factor_count
            ));
        }

        // 扫描所有 chunk 重建 chunk_index（每个 chunk 头 = [compressed_size:u32][n_in_batch:u32]）
        let file_len = std::fs::metadata(&colblk_path)
            .map_err(|e| format!("读 colblk 元数据失败: {e}"))?
            .len();
        // chunk 扫描上界：
        // - 有 factors.proj（v3 布局：投影在独立文件，colblk 内只有 chunk + fallocate 零尾）
        //   → 扫到文件末尾；增量投影下 chunk 区会超过 projected_offset，必须扫全。
        // - 无 factors.proj 且 projected_offset>0 → 旧格式投影残留在 colblk 内，只扫到投影起点。
        // - 未投影 → 扫到文件末尾。
        let has_proj_file = store_dir.join("factors.proj").exists();
        let mut scan_end = if has_proj_file {
            file_len
        } else if hdr.projected_offset > 0 {
            hdr.projected_offset
        } else {
            file_len
        };
        let mut chunk_index: Vec<(u64, u32, u32)> = Vec::with_capacity(hdr.chunk_count as usize);
        let mut offset = COLBLK_HEADER_SIZE as u64;
        let mut chunk_count = 0u32;
        let mut record_count = 0u64;
        if StorageProfile::detect(&store_dir)?.network {
            if let Some(value) = load_checkpoint(&store_dir)? {
                #[derive(serde::Deserialize)]
                struct Checkpoint {
                    version: u32,
                    factor_count: usize,
                    data_end: u64,
                    rows: u64,
                    dates: usize,
                    codes: usize,
                    chunks: Vec<(u64, u32, u32)>,
                }
                let cp: Checkpoint = serde_json::from_value(value)
                    .map_err(|e| format!("chunk checkpoint 损坏: {e}"))?;
                if cp.version != 1
                    || cp.factor_count != factor_count
                    || cp.data_end > file_len
                    || cp.dates > dict.dates.len()
                    || cp.codes > dict.codes.len()
                {
                    return Err("chunk checkpoint 与数据/字典不一致".into());
                }
                let mut end = COLBLK_HEADER_SIZE as u64;
                let mut rows = 0u64;
                for &(off, csz, n) in &cp.chunks {
                    if off != end + 8 || n == 0 {
                        return Err("chunk checkpoint 非连续索引".into());
                    }
                    let len = if csz == 0 {
                        n as u64 * (8 + factor_count as u64 * 4)
                    } else {
                        csz as u64
                    };
                    end = off.checked_add(len).ok_or("chunk offset 溢出")?;
                    rows += n as u64;
                }
                if end != cp.data_end || rows != cp.rows {
                    return Err("chunk checkpoint 计数不一致".into());
                }
                if let Some(&(off, csz, n)) = cp.chunks.last() {
                    let mut h = [0u8; 8];
                    pread_at(&colblk_file, &mut h, off - 8)
                        .map_err(|e| format!("校验 chunk checkpoint: {e}"))?;
                    if u32::from_le_bytes(h[..4].try_into().unwrap()) != csz
                        || u32::from_le_bytes(h[4..].try_into().unwrap()) != n
                    {
                        return Err("chunk checkpoint 末块与文件不一致".into());
                    }
                }
                chunk_count = cp.chunks.len().try_into().map_err(|_| "chunk 数量溢出")?;
                record_count = cp.rows;
                offset = cp.data_end;
                chunk_index = cp.chunks;
                // Only the durable prefix is reusable. Discard all uncommitted tail bytes.
                if file_len > offset {
                    colblk_file
                        .set_len(offset)
                        .map_err(|e| format!("回退未提交尾部: {e}"))?;
                    sync_file(&colblk_file, "恢复 colblk")?;
                }
                scan_end = offset;
            }
        }
        while offset + 8 <= scan_end {
            colblk_file
                .seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek chunk 失败: {e}"))?;
            let mut chunk_hdr = [0u8; 8];
            colblk_file
                .read_exact(&mut chunk_hdr)
                .map_err(|e| format!("续算读取 chunk 头 offset={offset}: {e}"))?;
            let compressed_size = u32::from_le_bytes(chunk_hdr[0..4].try_into().unwrap());
            let n_in_batch = u32::from_le_bytes(chunk_hdr[4..8].try_into().unwrap());
            if n_in_batch == 0 {
                break; // 0 = 非法 chunk（fallocate 预留的尾部零区/崩溃残留），停止扫描
            }
            let data_offset = offset + 8;
            let body_row_size = ID_BYTES * 2 + hdr.factor_count * F32_BYTES;
            // chunk_index 存原始 compressed_size（0=不压缩），offset 计算用实际 data 大小
            let data_size = if compressed_size == 0 {
                n_in_batch as u64 * body_row_size as u64
            } else {
                compressed_size as u64
            };
            if data_offset
                .checked_add(data_size)
                .filter(|&end| end <= file_len)
                .is_none()
            {
                // Only an uncommitted, structurally truncated tail is recoverable. EIO is an error.
                colblk_file
                    .set_len(offset)
                    .map_err(|e| format!("截断未完成尾块: {e}"))?;
                break;
            }
            chunk_index.push((data_offset, compressed_size, n_in_batch));
            offset = data_offset + data_size as u64;
            chunk_count += 1;
            record_count += n_in_batch as u64;
        }

        // projected_offset 从 header 取（未投影时为 0）
        let projected_offset = hdr.projected_offset;
        // data_end = 实际数据末尾（最后 chunk 之后）；fallocate 预留的尾部不计入
        let data_end = offset;
        // 定位到实际数据末尾准备追加（不能用 seek End：fallocate 使 file size > data_end）
        colblk_file
            .seek(SeekFrom::Start(data_end))
            .map_err(|e| format!("seek data_end 失败: {e}"))?;

        // 打开 dates.bin/codes.bin（read+write，续算时新 intern 项 seek End 追加）
        let dates_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(store_dir.join("dates.bin"))
            .map_err(|e| format!("打开 dates.bin 失败: {e}"))?;
        let codes_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(store_dir.join("codes.bin"))
            .map_err(|e| format!("打开 codes.bin 失败: {e}"))?;

        Ok(Self {
            store_dir: store_dir.clone(),
            colblk_path,
            idx_path,
            colblk_file,
            dates_file,
            codes_file,
            dict,
            factor_count,
            record_count,
            chunk_count,
            chunks_since_header_sync: 0,
            projected_offset,
            proj_format_version: hdr.proj_format_version,
            chunk_index,
            data_end,
            allocated_end: if StorageProfile::detect(&store_dir)?.network {
                u64::MAX
            } else {
                file_len
            }, // NFS 不预分配
            fallocate_warned: false,
            incremental,
        })
    }

    pub fn commit(&mut self) -> Result<(), String> {
        sync_file(&self.dates_file, "dates.bin")?;
        sync_file(&self.codes_file, "codes.bin")?;
        write_colblk_header_fields(
            &mut self.colblk_file,
            self.record_count,
            self.factor_count as u32,
            self.chunk_count,
            self.dict.dates.len() as u32,
            self.dict.codes.len() as u32,
            self.projected_offset,
            self.proj_format_version,
        )?;
        sync_file(&self.colblk_file, "factors.colblk")?;
        if StorageProfile::detect(&self.store_dir)?.network
            || self.store_dir.join("chunks.checkpoint").exists()
        {
            let mut cp = serde_json::json!({"version":1,"factor_count":self.factor_count,"data_end":self.data_end,"rows":self.record_count,"dates":self.dict.dates.len(),"codes":self.dict.codes.len(),"chunks":self.chunk_index});
            cp["checksum"] = serde_json::Value::String(format!("{:016x}", checkpoint_hash(&cp)?));
            atomic_write(
                &self.store_dir.join("chunks.checkpoint"),
                &serde_json::to_vec(&cp).map_err(|e| e.to_string())?,
            )?;
        }
        sync_dir(&self.store_dir)
    }

    /// 追加一批任务结果。writer 线程调用（V6：异步 writer 解耦后），攒批后写入。
    /// 内部：intern 字典 → append-only 持久化新增字典项（先落盘）→ 列重排 → 追加 chunk → header 降频写。
    pub fn append_batch(&mut self, results: &[TaskResult]) -> Result<(), String> {
        if results.is_empty() {
            return Ok(());
        }

        // 严格长度校验：每条结果的因子数必须恰好等于注册因子数。
        // 必须在删除旧投影之前执行：输入非法时不能破坏已有投影。
        let factor_count_early = self.factor_count;
        for (idx, r) in results.iter().enumerate() {
            if r.facs.len() != factor_count_early {
                return Err(format!(
                    "append_batch 第 {idx} 条任务结果因子数不匹配: got={}, expected={}",
                    r.facs.len(),
                    factor_count_early
                ));
            }
        }

        // 已投影后允许追加，两种模式：
        // - 增量投影（incremental=true）：保留 base + delta 投影不删，已投影到的位置（projected_offset）
        //   也不动；新 chunk 追加在 chunk 区尾部，收尾时由 project_incremental 只投影这些新行。
        // - 全量投影（incremental=false，旧行为）：自动降级为未投影（删 base + 全部 delta、
        //   重置投影标志、回写 header），收尾时整片重投影。
        // 背景：每日增量更新（update_mode=True 对已投影 store 追加新日期）依赖此行为；
        // 若调用方忘记重投影，is_projected()=false 会迫使回测走在线转置（慢），不会静默错读。
        // 增量模式下这里不再打印提示：append_batch 每批每分片都会被调用，逐次打印会淹没日志；
        // 入口层（factor_pipeline 的 run_factor_pipeline / _v6 / _cross_section）已各打印一次。
        if self.projected_offset > 0 {
            if !self.incremental {
                remove_projection_files(&self.store_dir)?;
                self.projected_offset = 0;
                self.proj_format_version = 0;
                write_colblk_header_fields(
                    &mut self.colblk_file,
                    self.record_count,
                    self.factor_count as u32,
                    self.chunk_count,
                    self.dict.dates.len() as u32,
                    self.dict.codes.len() as u32,
                    0,
                    0,
                )?;
                eprintln!(
                    "⚠️ store 已投影，自动降级为未投影以便追加（追加完成后需重新投影；\
                     若只想补算新日期、不想整库重投影，请改用增量投影 incremental_projection=True）: {}",
                    self.store_dir.display()
                );
            }
        }
        let n = results.len();
        let factor_count = self.factor_count;

        // ---- 1. 分配 date_id / code_id（字典增量更新，内存）----
        // 记录本 batch 新 intern 的 date/code（intern 只 push 不重复项），稍后 append-only 持久化。
        let date_base = self.dict.dates.len();
        let code_base = self.dict.codes.len();
        let mut date_ids = Vec::with_capacity(n);
        let mut code_ids = Vec::with_capacity(n);
        for r in results {
            date_ids.push(self.dict.intern_date(r.date));
            code_ids.push(self.dict.intern_code(&r.code));
        }

        // ---- 2. 持久化新增字典项（V6 append-only，dict 必须先于 chunk 落盘！）----
        // 崩溃安全：dict 先落盘 → 若崩在 chunk 写前，dict 多出的 id 对应 chunk 未落盘，
        //   resume 从 chunk 区扫描重建 chunk_index 时不含该 chunk → check_completed 不处理 →
        //   重算 intern hit（幂等，返回相同 id）→ 正确，绝不重复 append。
        // 取出本 batch 新增的 date/code（owned，避免后续 &mut self.append_dict_entries 借用冲突）
        let new_dates: Vec<i64> = self.dict.dates[date_base..].to_vec();
        let new_codes: Vec<String> = self.dict.codes[code_base..].to_vec();
        if !new_dates.is_empty() || !new_codes.is_empty() {
            self.append_dict_entries(&new_dates, &new_codes)?;
        }

        // ---- 3. 列优先布局序列化（64×64 L1 分块转置，消除跨行跳跃写缓存未命中）----
        // chunk 体 = [n×u32 date_id][n×u32 code_id][n×F×f32 factors(列优先)]
        let ids_bytes = n * ID_BYTES * 2;
        let body_size = ids_bytes + n * factor_count * F32_BYTES;
        let mut body: Vec<u8> = vec![0u8; body_size];
        for (i, &d) in date_ids.iter().enumerate() {
            body[i * 4..i * 4 + 4].copy_from_slice(&d.to_le_bytes());
        }
        let code_off = n * ID_BYTES;
        for (i, &c) in code_ids.iter().enumerate() {
            let off = code_off + i * 4;
            body[off..off + 4].copy_from_slice(&c.to_le_bytes());
        }
        transpose_task_results_to_col_bytes(&mut body[ids_bytes..], results, factor_count);

        self.write_raw_chunk_body(&body, n)
    }

    /// 直接从 `/dev/shm` 行优先连续 `f32` 切片按列优先追加整日数据，零 `TaskResult` 分配。
    pub fn append_date_flat(
        &mut self,
        date: i64,
        codes: &[&str],
        row_major_vals: &[f32],
        n_cols: usize,
        accepted_rows: &[usize],
    ) -> Result<(), String> {
        if accepted_rows.is_empty() {
            return Ok(());
        }
        if n_cols != self.factor_count {
            return Err(format!(
                "append_date_flat 因子数不匹配: got={}, expected={}",
                n_cols, self.factor_count
            ));
        }
        let expected_vals = codes
            .len()
            .checked_mul(n_cols)
            .ok_or_else(|| "append_date_flat 元素数溢出".to_string())?;
        if row_major_vals.len() != expected_vals {
            return Err(format!(
                "append_date_flat 平坦矩阵长度不匹配: got={}, expected={}",
                row_major_vals.len(),
                expected_vals
            ));
        }
        if self.projected_offset > 0 && !self.incremental {
            remove_projection_files(&self.store_dir)?;
            self.projected_offset = 0;
            self.proj_format_version = 0;
            write_colblk_header_fields(
                &mut self.colblk_file,
                self.record_count,
                self.factor_count as u32,
                self.chunk_count,
                self.dict.dates.len() as u32,
                self.dict.codes.len() as u32,
                0,
                0,
            )?;
            eprintln!(
                "⚠️ store 已投影，自动降级为未投影以便追加（追加完成后需重新投影；\
                 若只想补算新日期、不想整库重投影，请改用增量投影 incremental_projection=True）: {}",
                self.store_dir.display()
            );
        }

        let n = accepted_rows.len();
        let factor_count = self.factor_count;
        let date_base = self.dict.dates.len();
        let code_base = self.dict.codes.len();
        let d_id = self.dict.intern_date(date);
        let mut code_ids = Vec::with_capacity(n);
        for &row_idx in accepted_rows {
            code_ids.push(self.dict.intern_code(codes[row_idx]));
        }
        let new_dates: Vec<i64> = self.dict.dates[date_base..].to_vec();
        let new_codes: Vec<String> = self.dict.codes[code_base..].to_vec();
        if !new_dates.is_empty() || !new_codes.is_empty() {
            self.append_dict_entries(&new_dates, &new_codes)?;
        }

        let ids_bytes = n * ID_BYTES * 2;
        let body_size = ids_bytes + n * factor_count * F32_BYTES;
        let mut body: Vec<u8> = vec![0u8; body_size];
        let d_le = d_id.to_le_bytes();
        for i in 0..n {
            body[i * 4..i * 4 + 4].copy_from_slice(&d_le);
        }
        let code_off = n * ID_BYTES;
        for (i, &c) in code_ids.iter().enumerate() {
            let off = code_off + i * 4;
            body[off..off + 4].copy_from_slice(&c.to_le_bytes());
        }
        transpose_flat_rows_to_col_bytes(
            &mut body[ids_bytes..],
            row_major_vals,
            n_cols,
            accepted_rows,
        );

        self.write_raw_chunk_body(&body, n)
    }

    fn write_raw_chunk_body(&mut self, data_bytes: &[u8], n: usize) -> Result<(), String> {
        let compressed_size = 0u32; // 0 = 不压缩标记
        let chunk_total = 8 + data_bytes.len() as u64; // [compressed_size][n_in_batch] + body
        self.ensure_allocated(self.data_end + chunk_total);
        let chunk_head_offset = self.data_end;
        self.colblk_file
            .seek(SeekFrom::Start(chunk_head_offset))
            .map_err(|e| format!("seek data_end 失败: {e}"))?;
        self.colblk_file
            .write_all(&compressed_size.to_le_bytes())
            .map_err(|e| format!("写 chunk compressed_size 失败: {e}"))?;
        self.colblk_file
            .write_all(&(n as u32).to_le_bytes())
            .map_err(|e| format!("写 chunk n_in_batch 失败: {e}"))?;
        self.colblk_file
            .write_all(data_bytes)
            .map_err(|e| format!("写 chunk 数据失败: {e}"))?;
        self.colblk_file
            .flush()
            .map_err(|e| format!("flush chunk 失败: {e}"))?;
        self.data_end += chunk_total;

        self.chunk_index
            .push((chunk_head_offset + 8, 0u32, n as u32));
        self.chunk_count += 1;
        self.record_count += n as u64;

        self.chunks_since_header_sync += 1;
        if self.chunks_since_header_sync >= HEADER_SYNC_EVERY_CHUNKS {
            write_colblk_header_fields(
                &mut self.colblk_file,
                self.record_count,
                self.factor_count as u32,
                self.chunk_count,
                self.dict.dates.len() as u32,
                self.dict.codes.len() as u32,
                self.projected_offset,
                self.proj_format_version,
            )?;
            self.chunks_since_header_sync = 0;
        }
        Ok(())
    }

    /// 把本 batch 新 intern 的 date/code append-only 追加到 dates.bin/codes.bin。
    /// seek End(0) 定位文件尾后 write；文件大小即边界（read_idx 不依赖 count）。
    fn append_dict_entries(
        &mut self,
        new_dates: &[i64],
        new_codes: &[String],
    ) -> Result<(), String> {
        if !new_dates.is_empty() {
            let mut buf = Vec::with_capacity(new_dates.len() * 8);
            for &d in new_dates {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            self.dates_file
                .seek(SeekFrom::End(0))
                .map_err(|e| format!("seek dates.bin 末尾失败: {e}"))?;
            self.dates_file
                .write_all(&buf)
                .map_err(|e| format!("写 dates.bin 失败: {e}"))?;
            self.dates_file
                .flush()
                .map_err(|e| format!("flush dates.bin 失败: {e}"))?;
        }
        if !new_codes.is_empty() {
            let mut buf = Vec::with_capacity(new_codes.len() * CODE_SLOT_BYTES);
            for code in new_codes {
                let mut slot = [0u8; CODE_SLOT_BYTES];
                let bytes = code.as_bytes();
                let copy_len = bytes.len().min(CODE_SLOT_BYTES - 1);
                slot[..copy_len].copy_from_slice(&bytes[..copy_len]);
                buf.extend_from_slice(&slot);
            }
            self.codes_file
                .seek(SeekFrom::End(0))
                .map_err(|e| format!("seek codes.bin 末尾失败: {e}"))?;
            self.codes_file
                .write_all(&buf)
                .map_err(|e| format!("写 codes.bin 失败: {e}"))?;
            self.codes_file
                .flush()
                .map_err(|e| format!("flush codes.bin 失败: {e}"))?;
        }
        Ok(())
    }

    /// 确保 colblk 在 [0, needed_end) 已 fallocate 预留连续空间。
    /// 每 FALLOCATE_RESERVE 一段，把追加写入约束在预留区内，避免 btrfs 在满盘上分配散乱 extent。
    /// fallocate 失败则退化为普通追加（allocated_end=u64::MAX，不再重试），仅警告一次。
    fn ensure_allocated(&mut self, needed_end: u64) {
        // fallocate 仅 Linux 启用；非 Linux 直接 no-op（allocated_end 恒为 u64::MAX）。
        #[cfg(target_os = "linux")]
        {
            if self.allocated_end == u64::MAX || needed_end <= self.allocated_end {
                return;
            }
            let new_end = needed_end + FALLOCATE_RESERVE;
            let len = new_end - self.allocated_end;
            let rc = unsafe {
                libc::fallocate(
                    self.colblk_file.as_raw_fd(),
                    0,
                    self.allocated_end as libc::off_t,
                    len as libc::off_t,
                )
            };
            if rc == 0 {
                self.allocated_end = new_end;
            } else {
                if !self.fallocate_warned {
                    eprintln!(
                        "⚠️ fallocate 失败 rc={}，退化为普通追加（投影读可能碎片化变慢）",
                        rc
                    );
                    self.fallocate_warned = true;
                }
                self.allocated_end = u64::MAX;
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = needed_end;
        }
    }

    /// 投影前 defrag：先截掉 fallocate 预留的尾部，再 `btrfs filesystem defrag` 合并 extent。
    /// 让投影（及后续回测）的顺序读命中磁盘顺序带宽，而非碎片寻道。
    pub fn defrag_colblk(&mut self) -> Result<(), String> {
        if !StorageProfile::detect(&self.store_dir)?.btrfs {
            return Ok(());
        }
        // 截掉预留尾部（投影只读实际数据区 [0, data_end)）
        if self.data_end < self.allocated_end && self.allocated_end != u64::MAX {
            self.colblk_file
                .set_len(self.data_end)
                .map_err(|e| format!("truncate reserve 失败: {e}"))?;
            sync_file(&self.colblk_file, "defrag 前截断")?;
            self.allocated_end = self.data_end;
        }
        let path = self.colblk_path.to_string_lossy().to_string();
        eprintln!("🔧 defrag {}", path);
        match std::process::Command::new("btrfs")
            .arg("filesystem")
            .arg("defrag")
            .arg(&path)
            .output()
        {
            Ok(o) if o.status.success() => {
                eprintln!("✅ defrag 完成 {}", path);
                Ok(())
            }
            Ok(o) => Err(format!(
                "btrfs defrag 失败: {}",
                String::from_utf8_lossy(&o.stderr)
            )),
            Err(e) => Err(format!("无法执行 btrfs defrag: {e}")),
        }
    }

    fn actual_dates(&self) -> Result<HashSet<i64>, String> {
        let mut out = HashSet::new();
        if self.projected_offset == self.data_end && self.store_dir.join("factors.proj").exists() {
            let reader = SingleStoreReader::open_dir(&self.store_dir)?;
            if reader.is_projected() {
                for seg in &reader.proj_segments {
                    let (ds, _) = seg.row_order()?;
                    for &id in ds {
                        out.insert(*self.dict.dates.get(id as usize).ok_or("日期 id 越界")?);
                    }
                }
                return Ok(out);
            }
        }
        for &(off, compressed, n) in &self.chunk_index {
            let mut raw = vec![
                0;
                if compressed == 0 {
                    n as usize * 4
                } else {
                    compressed as usize
                }
            ];
            pread_at(&self.colblk_file, &mut raw, off)
                .map_err(|e| format!("核对已完成日期: {e}"))?;
            let decoded = if compressed == 0 {
                raw
            } else {
                zstd::decode_all(&raw[..]).map_err(|e| e.to_string())?
            };
            if decoded.len() < n as usize * 4 {
                return Err("已完成日期索引截断".into());
            }
            for bytes in decoded[..n as usize * 4].chunks_exact(4) {
                let id = u32::from_le_bytes(bytes.try_into().unwrap());
                out.insert(*self.dict.dates.get(id as usize).ok_or("日期 id 越界")?);
            }
        }
        Ok(out)
    }

    /// 返回已写入记录的 (date, code) 集合，用于断点续算过滤。
    /// 扫描所有 chunk 解压，提取 date_id/code_id 并经字典还原。
    pub fn check_completed(&self) -> Result<HashSet<(i64, String)>, String> {
        let mut completed = HashSet::new();
        if StorageProfile::detect(&self.store_dir)?.network
            && self.projected_offset == self.data_end
            && self.store_dir.join("factors.proj").exists()
        {
            let reader = SingleStoreReader::open_dir(&self.store_dir)?;
            if reader.is_projected() {
                for seg in &reader.proj_segments {
                    let (ds, cs) = seg.row_order()?;
                    for (&d, &c) in ds.iter().zip(cs) {
                        let date = *self.dict.dates.get(d as usize).ok_or("投影日期 id 越界")?;
                        let code = self.dict.codes.get(c as usize).ok_or("投影股票 id 越界")?;
                        completed.insert((date, code.clone()));
                    }
                }
                if completed.len() != self.record_count as usize {
                    return Err("投影完成记录有重复/缺失".into());
                }
                return Ok(completed);
            }
        }
        let file = File::open(&self.colblk_path).map_err(|e| format!("打开 colblk 失败: {e}"))?;
        let id_w = ID_BYTES;
        let mut skipped_out_of_range = 0u64;
        for (data_offset, compressed_size, n_in_batch) in &self.chunk_index {
            let n = *n_in_batch as usize;
            // 只读 date_id + code_id（每条 8 字节），用 pread 精确定位读，不触发 mmap readahead。
            // 不压缩时 id 区在 chunk 前 n*8 字节，pread 直接读；压缩时整体解压。
            let id_bytes: Vec<u8> = if *compressed_size == 0 {
                let id_size = n * id_w * 2;
                let mut buf = vec![0u8; id_size];
                if pread_at(&file, &mut buf, *data_offset)
                    .map_err(|e| format!("读 id 区失败: {e}"))?
                    < id_size
                {
                    continue; // 崩溃残留：chunk 未完整落盘
                }
                buf
            } else {
                let comp_size = *compressed_size as usize;
                let mut buf = vec![0u8; comp_size];
                if pread_at(&file, &mut buf, *data_offset)
                    .map_err(|e| format!("读压缩 chunk 失败: {e}"))?
                    < comp_size
                {
                    continue;
                }
                zstd::decode_all(&buf[..]).map_err(|e| format!("解压 chunk 失败: {e}"))?
            };
            // date_ids: [0..n*4], code_ids: [n*4..n*8]
            let code_base = n * id_w;
            for i in 0..n {
                let d_id = u32::from_le_bytes(id_bytes[i * id_w..i * id_w + 4].try_into().unwrap())
                    as usize;
                let c_id = u32::from_le_bytes(
                    id_bytes[code_base + i * id_w..code_base + i * id_w + 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                // 越界 id 跳过（崩溃残留：chunk 已落盘但 idx 字典未更新）
                match (self.dict.dates.get(d_id), self.dict.codes.get(c_id)) {
                    (Some(&date), Some(code)) => {
                        completed.insert((date, code.clone()));
                    }
                    _ => skipped_out_of_range += 1,
                }
            }
        }
        if skipped_out_of_range > 0 {
            eprintln!(
                "⚠️ 跳过 {} 条越界记录（崩溃残留，id 超出字典范围）",
                skipped_out_of_range
            );
        }
        Ok(completed)
    }

    /// 计算结束后投影：把"按 chunk 组织"重排为"按因子组织"（新格式 proj_format_version=2）。
    /// 新格式 = 共享行序段（[date_id,code_id]×total_rows 写一次）+ 每因子纯 value 列。
    /// 相比旧格式去掉每因子重复的 date_id/code_id（写量 3×→1×），并用 rayon 窗口化并行压缩。
    /// 投影完成后设置 colblk header projected_offset + proj_format_version=2，idx projected_flag=1。
    pub fn finish_and_project(&mut self, n_jobs: usize) -> Result<(), String> {
        self.commit()?;
        let _ = n_jobs; // 保留既有投影线程池
        if self.record_count == 0 {
            // 空存储：写最小有效投影区（0因子0行）到独立 factors.proj（NOCOW），让 is_projected()=True。
            // 否则空分片 projected_offset=0 会使整个 sharded store 的 is_projected()=False，
            // 任何短日期回测（某些 date%8 桶为空）会被误判为未投影。
            let proj_path = self.store_dir.join("factors.proj");
            let mut proj_file = create_nocow_proj_file(&proj_path)?;
            let mut hdr = Vec::with_capacity(32);
            hdr.extend_from_slice(&PROJ_FORMAT_VERSION.to_le_bytes());
            hdr.extend_from_slice(&0u32.to_le_bytes()); // factor_count=0（空投影无因子段）
            hdr.extend_from_slice(&0u64.to_le_bytes()); // total_rows=0
            hdr.extend_from_slice(&0u64.to_le_bytes()); // row_order_offset=0
            hdr.extend_from_slice(&0u64.to_le_bytes()); // row_order_csz=0
            proj_file
                .write_all(&hdr)
                .map_err(|e| format!("写空投影头失败: {e}"))?;
            proj_file
                .flush()
                .map_err(|e| format!("flush 空投影失败: {e}"))?;
            // colblk 无 chunk：projected_offset = header 末尾，作为"已投影"标志（>0）
            self.projected_offset = COLBLK_HEADER_SIZE as u64;
            self.proj_format_version = PROJ_FORMAT_VERSION;
            // 截掉 fallocate 预留尾：维持 file_len == projected_offset 的完整性判据
            // （否则空分片会被判为"有未投影 chunk"，读取端退化为扫描 2GB 零尾）。
            self.colblk_file
                .set_len(self.projected_offset)
                .map_err(|e| format!("truncate 空 colblk 预留尾失败: {e}"))?;
            write_colblk_header_fields(
                &mut self.colblk_file,
                0,
                self.factor_count as u32,
                self.chunk_count,
                self.dict.dates.len() as u32,
                self.dict.codes.len() as u32,
                self.projected_offset,
                self.proj_format_version,
            )?;
            self.dict.write_idx_skeleton(&self.idx_path, 1)?;
            self.commit()?;
            return Ok(());
        }
        let chunk_area_end = self.chunk_area_end();

        // ---- 增量投影路径（incremental=true）：只投影"尚未投影的新行"，base 一个字节不动 ----
        if self.incremental
            && self.projected_offset > 0
            && self.proj_format_version == PROJ_FORMAT_VERSION
            && self.store_dir.join("factors.proj").exists()
        {
            if self.projected_offset >= chunk_area_end {
                return Ok(()); // 所有 chunk 都已被 base+delta 覆盖：幂等返回
            }
            let n_new = self.project_incremental(chunk_area_end)?;
            eprintln!(
                "✅ 增量投影完成（格式 v{}）：新增 {n_new} 行 → {}{}",
                PROJ_FORMAT_VERSION, PROJ_DELTA_PREFIX, chunk_area_end
            );
            return Ok(());
        }

        // 已是新格式投影（独立 factors.proj 存在）且已投影到的位置覆盖全部 chunk → 幂等返回。
        // 旧格式投影残留在 colblk 内（projected_offset>0 但无 factors.proj）不算已投影，需重投影。
        // 已投影到的位置未覆盖全部 chunk（增量追加后中断/未投影）时也必须走全量重投影把它修好，
        // 否则 store 会永远停在"未完整投影"状态。
        if self.store_dir.join("factors.proj").exists()
            && self.projected_offset > 0
            && self.proj_format_version == PROJ_FORMAT_VERSION
            && self.projected_offset >= chunk_area_end
        {
            return Ok(());
        }

        let factor_count = self.factor_count;
        let total_rows = self.record_count as usize;

        // ---- 步骤①：顺序 pread 读所有 chunk，内存转置 + 收集共享行序 ----
        eprintln!(
            "🏗️ 投影①：顺序读 chunk 内存转置（峰值 ~{}GB）...",
            total_rows as u64 * factor_count as u64 * 4 / 1_000_000_000
        );
        let mut factor_values: Vec<Vec<f32>> = (0..factor_count)
            .map(|_| Vec::with_capacity(total_rows))
            .collect();
        let mut date_ids: Vec<u32> = Vec::with_capacity(total_rows);
        let mut code_ids: Vec<u32> = Vec::with_capacity(total_rows);
        self.read_chunks_into(
            0,
            u64::MAX,
            &mut date_ids,
            &mut code_ids,
            &mut factor_values,
            true,
        )?;
        eprintln!("🏗️ 投影②：写共享行序段 + rayon 并行压缩每因子 value 列...");

        // ---- 步骤②：truncate 掉 chunk 区之后的预留尾（投影写在独立 factors.proj）----
        self.colblk_file
            .set_len(chunk_area_end)
            .map_err(|e| format!("truncate 旧投影失败: {e}"))?;
        let proj_path = self.store_dir.join("factors.proj");
        let tmp = proj_path.with_extension("proj.tmp");
        write_proj_file(&tmp, &date_ids, &code_ids, &factor_values)?;
        publish(&tmp, &proj_path)?;
        drop(factor_values); // 释放转置大数组

        // 全量投影已包含全部行 → 旧 delta 必须删除（否则读取端会把同一批行读两遍）
        for (_, p) in list_delta_files(&self.store_dir)? {
            std::fs::remove_file(&p).map_err(|e| format!("删除旧 delta {p:?}: {e}"))?;
        }

        if self.store_dir.join("projection.manifest").exists() {
            std::fs::remove_file(self.store_dir.join("projection.manifest"))
                .map_err(|e| e.to_string())?;
            sync_dir(&self.store_dir)?;
        }
        // ---- 步骤⑦：更新 colblk header（projected_offset=chunk 区末尾作已投影标志 + proj_format_version）+ idx ----
        // 投影数据在独立 factors.proj；colblk 的 projected_offset 记 chunk 区末尾，既作 is_projected()
        // 标志（>0），又作增量投影的"已投影到的位置"。
        self.projected_offset = chunk_area_end;
        self.proj_format_version = PROJ_FORMAT_VERSION;
        write_colblk_header_fields(
            &mut self.colblk_file,
            self.record_count,
            self.factor_count as u32,
            self.chunk_count,
            self.dict.dates.len() as u32,
            self.dict.codes.len() as u32,
            self.projected_offset,
            self.proj_format_version,
        )?;
        self.dict.write_idx_skeleton(&self.idx_path, 1)?;
        self.commit()?;
        eprintln!("✅ 投影完成（格式 v{}）", PROJ_FORMAT_VERSION);
        Ok(())
    }

    /// chunk 区末尾偏移（最后一个 chunk 的 data 末尾；无 chunk = header 末尾）。
    /// 等价于"全部 chunk 都投影后的 projected_offset"。
    fn chunk_area_end(&self) -> u64 {
        let body = (ID_BYTES * 2 + self.factor_count * F32_BYTES) as u64;
        self.chunk_index
            .last()
            .map(|(off, csz, n)| {
                let dsize = if *csz == 0 {
                    *n as u64 * body
                } else {
                    *csz as u64
                };
                off + dsize
            })
            .unwrap_or(COLBLK_HEADER_SIZE as u64)
    }

    /// 把 chunk 头偏移落在 [start, end) 的 chunk 的行追加到缓冲区（行序 + 每因子值列）。
    /// 全量投影用 [0, u64::MAX)；增量投影用 [已投影到的位置, chunk_area_end)。
    fn read_chunks_into(
        &self,
        start: u64,
        end: u64,
        date_ids: &mut Vec<u32>,
        code_ids: &mut Vec<u32>,
        factor_values: &mut [Vec<f32>],
        verbose: bool,
    ) -> Result<(), String> {
        let factor_count = self.factor_count;
        let id_w = ID_BYTES;
        let colblk_file_read =
            File::open(&self.colblk_path).map_err(|e| format!("打开 colblk 读失败: {e}"))?;
        let n_chunks = self.chunk_index.len();
        let mut n_read = 0usize;
        for (ci, (data_offset, compressed_size, n_in_batch)) in self.chunk_index.iter().enumerate()
        {
            let head = data_offset - 8; // chunk_index 存的是 data 起点，chunk 头在其前 8 字节
            if head < start || head >= end {
                continue;
            }
            let n = *n_in_batch as usize;
            let body_row_size = id_w * 2 + factor_count * F32_BYTES;
            let data_size = if *compressed_size == 0 {
                n * body_row_size
            } else {
                *compressed_size as usize
            };
            let mut buf = vec![0u8; data_size];
            pread_at(&colblk_file_read, &mut buf, *data_offset)
                .map_err(|e| format!("投影读取 chunk offset={data_offset}: {e}"))?;
            let dec_owned: Vec<u8>;
            let dec: &[u8] = if *compressed_size == 0 {
                &buf[..]
            } else {
                dec_owned =
                    zstd::decode_all(&buf[..]).map_err(|e| format!("投影解压 chunk 失败: {e}"))?;
                &dec_owned[..]
            };
            let code_base = n * id_w;
            let fac_base = n * id_w * 2;
            for i in 0..n {
                date_ids.push(u32::from_le_bytes(
                    dec[i * id_w..i * id_w + 4].try_into().unwrap(),
                ));
                code_ids.push(u32::from_le_bytes(
                    dec[code_base + i * id_w..code_base + i * id_w + 4]
                        .try_into()
                        .unwrap(),
                ));
            }
            // 转置因子值：chunk 内列优先 [因子0的n值][因子1的n值]...
            for (f, fv) in factor_values.iter_mut().enumerate() {
                let f_off = fac_base + f * n * F32_BYTES;
                fv.reserve(n);
                for i in 0..n {
                    fv.push(f32::from_le_bytes(
                        dec[f_off + i * F32_BYTES..f_off + i * F32_BYTES + F32_BYTES]
                            .try_into()
                            .unwrap(),
                    ));
                }
            }
            n_read += 1;
            if verbose && (ci + 1) % 500 == 0 {
                eprintln!(
                    "🏗️ 读取进度: {}/{} chunks ({}%)",
                    ci + 1,
                    n_chunks,
                    (ci + 1) * 100 / n_chunks
                );
            }
        }
        if verbose {
            eprintln!(
                "🏗️ 读取 chunk 完成: {n_read}/{n_chunks} 个 chunk, 累计 {} 行",
                date_ids.len()
            );
        }
        Ok(())
    }

    /// 增量投影：把"尚未投影的新行"写成 `factors.proj.delta.<chunk_area_end>`，base 文件不动。
    ///
    /// 新 delta = 最新 delta 的全部行（它是旧 delta 的超集，天然去重）+ chunk 区
    /// [起点, chunk_area_end) 的新行；起点 = max(header 已投影到的位置, 最新 delta 的 end_offset)，
    /// 因此 header 已投影到的位置没来得及更新（崩溃）也不会重复投影同一批 chunk。
    /// 返回本次新增（不含从旧 delta 继承）的行数。
    fn project_incremental(&mut self, chunk_area_end: u64) -> Result<usize, String> {
        if StorageProfile::detect(&self.store_dir)?.network
            || self.store_dir.join("projection.manifest").exists()
        {
            return self.project_incremental_segments(chunk_area_end);
        }
        let deltas = list_delta_files(&self.store_dir)?;
        let delta_end = deltas.iter().map(|(e, _)| *e).max().unwrap_or(0);
        let start = self.projected_offset.max(delta_end);

        let factor_count = self.factor_count;
        let mut date_ids: Vec<u32> = Vec::new();
        let mut code_ids: Vec<u32> = Vec::new();
        let mut factor_values: Vec<Vec<f32>> = (0..factor_count).map(|_| Vec::new()).collect();

        // ① 继承最新 delta 的行（只读最新那份：它包含此前所有 delta 的行）
        if let Some((_, newest)) = deltas.last() {
            read_proj_file_into(newest, &mut date_ids, &mut code_ids, &mut factor_values)?;
        }
        let n_inherited = date_ids.len();

        // ② 追加 chunk 区 [start, chunk_area_end) 的新行
        self.read_chunks_into(
            start,
            chunk_area_end,
            &mut date_ids,
            &mut code_ids,
            &mut factor_values,
            false,
        )?;
        let n_new = date_ids.len() - n_inherited;
        if date_ids.is_empty() {
            return Ok(0);
        }
        eprintln!(
            "🏗️ 增量投影：继承 {n_inherited} 行 + 新增 {n_new} 行 = {} 行（base 不动）",
            date_ids.len()
        );

        // ③ 写临时文件 → fsync → rename（原子替换；崩溃只留 .tmp，不参与读取）
        let final_path = self
            .store_dir
            .join(format!("{PROJ_DELTA_PREFIX}{chunk_area_end}"));
        let tmp_path = self
            .store_dir
            .join(format!("{PROJ_DELTA_PREFIX}{chunk_area_end}.tmp"));
        let _ = std::fs::remove_file(&tmp_path);
        write_proj_file(&tmp_path, &date_ids, &code_ids, &factor_values)?;
        publish(&tmp_path, &final_path)?;
        drop(factor_values);

        // ④ 删除旧 delta（新 delta 已落盘且是它们的超集）
        for (_, p) in &deltas {
            if p != &final_path {
                std::fs::remove_file(p).map_err(|e| format!("删除旧 delta {p:?}: {e}"))?;
            }
        }

        // ⑤ 已投影到的位置前移 + 截断到 chunk 区末尾（维持 file_len == projected_offset 的完整性判据）
        self.projected_offset = chunk_area_end;
        self.proj_format_version = PROJ_FORMAT_VERSION;
        self.colblk_file
            .set_len(chunk_area_end)
            .map_err(|e| format!("truncate chunk 区失败: {e}"))?;
        write_colblk_header_fields(
            &mut self.colblk_file,
            self.record_count,
            self.factor_count as u32,
            self.chunk_count,
            self.dict.dates.len() as u32,
            self.dict.codes.len() as u32,
            self.projected_offset,
            self.proj_format_version,
        )?;
        self.dict.write_idx_skeleton(&self.idx_path, 1)?;
        self.commit()?;
        Ok(n_new)
    }

    fn project_incremental_segments(&mut self, end: u64) -> Result<usize, String> {
        let mut manifest = if let Some(m) = DeltaManifest::load(&self.store_dir)? {
            m
        } else {
            let base = open_proj_segment(&self.store_dir.join("factors.proj"))?;
            let base_rows = base.row_order()?.0.len();
            let mut rows = 0usize;
            let mut base_end = COLBLK_HEADER_SIZE as u64;
            for &(off, csz, n) in &self.chunk_index {
                if rows >= base_rows {
                    break;
                }
                rows += n as usize;
                base_end = off
                    + if csz == 0 {
                        n as u64 * (8 + self.factor_count as u64 * 4)
                    } else {
                        csz as u64
                    };
            }
            if rows != base_rows {
                return Err("基础投影不是完整 chunk 前缀".into());
            }
            let parts = list_delta_files(&self.store_dir)?
                .last()
                .map(|(e, p)| DeltaPart {
                    start: base_end,
                    end: *e,
                    file: p.file_name().unwrap().to_string_lossy().into_owned(),
                })
                .into_iter()
                .collect();
            let m = DeltaManifest {
                version: 1,
                base_end,
                parts,
            };
            m.save(&self.store_dir)?;
            m
        };
        if manifest.end() >= end {
            if manifest.end() != end {
                return Err("投影覆盖超过数据末尾".into());
            }
            self.complete_projection(end)?;
            return Ok(0);
        }
        let start = manifest.end();
        let mut ds = Vec::new();
        let mut cs = Vec::new();
        let mut vs: Vec<Vec<f32>> = (0..self.factor_count).map(|_| Vec::new()).collect();
        // Size-bounded number of segments. Consolidation preserves their disjoint coverage.
        let limit = std::env::var("RUST_PYFUNC_NAS_DELTA_SEGMENTS")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()
            .map_err(|e| format!("delta 合并阈值: {e}"))?
            .unwrap_or(16)
            .max(2);
        let merge = manifest.parts.len() + 1 >= limit;
        if merge {
            for part in &manifest.parts {
                read_proj_file_into(&self.store_dir.join(&part.file), &mut ds, &mut cs, &mut vs)?;
            }
        }
        let inherited = ds.len();
        self.read_chunks_into(start, end, &mut ds, &mut cs, &mut vs, false)?;
        let added = ds.len() - inherited;
        if added == 0 {
            return Err("待投影 chunk 没有有效行".into());
        }
        let name = format!("{PROJ_DELTA_PREFIX}{end}");
        let dest = self.store_dir.join(&name);
        let tmp = self.store_dir.join(format!("{name}.tmp"));
        write_proj_file(&tmp, &ds, &cs, &vs)?;
        publish(&tmp, &dest)?;
        let old = manifest.parts.clone();
        if merge {
            manifest.parts = vec![DeltaPart {
                start: manifest.base_end,
                end,
                file: name,
            }];
        } else {
            manifest.parts.push(DeltaPart {
                start,
                end,
                file: name,
            });
        }
        // This is the commit point; before it readers use the prior manifest, after it the new one.
        manifest.save(&self.store_dir)?;
        self.complete_projection(end)?;
        // After commit, delete only unreferenced legacy/merged/orphan files. Recovery can repeat this.
        let keep: HashSet<_> = manifest.parts.iter().map(|p| p.file.as_str()).collect();
        for (_, p) in list_delta_files(&self.store_dir)? {
            if !keep.contains(
                p.file_name()
                    .unwrap()
                    .to_str()
                    .ok_or("delta filename utf8")?,
            ) {
                std::fs::remove_file(&p).map_err(|e| format!("清理旧 delta {p:?}: {e}"))?;
            }
        }
        sync_dir(&self.store_dir)?;
        let _ = old;
        Ok(added)
    }
    fn complete_projection(&mut self, end: u64) -> Result<(), String> {
        self.projected_offset = end;
        self.proj_format_version = PROJ_FORMAT_VERSION;
        self.colblk_file.set_len(end).map_err(|e| e.to_string())?;
        self.dict.write_idx_skeleton(&self.idx_path, 1)?;
        self.commit()
    }

    /// 返回已写入记录数
    pub fn record_count(&self) -> u64 {
        self.record_count
    }

    /// 是否已投影
    pub fn is_projected(&self) -> bool {
        self.projected_offset > 0
    }

    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }
}

// ============================ Reader ============================

/// 一个投影段（base `factors.proj` 或增量 delta `factors.proj.delta.<end>`）的元信息。
/// 两者格式完全一致（同一个 write_proj_file 产出），只是行集不同。
struct ProjMeta {
    ver: u32,
    rows: u64,
    row_order_offset: u64,
    row_order_csz: u64,
    /// 每因子 value 段 (offset, byte_len)
    val_index: Vec<(u64, u64)>,
}

/// 投影段读取句柄：文件 + 元信息 + 该段自己的共享行序缓存。
struct ProjSegment {
    path: PathBuf,
    file: File,
    meta: ProjMeta,
    row_order: std::sync::OnceLock<Result<(Vec<u32>, Vec<u32>), String>>,
}

impl ProjSegment {
    fn pread(&self, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; len];
        pread_at(&self.file, &mut buf, offset)
            .map_err(|e| format!("读取投影 {:?}, offset={offset}, len={len}: {e}", self.path))?;
        Ok(buf)
    }
    fn load_row_order(&self) -> Result<(Vec<u32>, Vec<u32>), String> {
        let raw = self.pread(self.meta.row_order_offset, self.meta.row_order_csz as usize)?;
        if raw.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let expected_bytes = self.meta.rows.checked_mul(8).ok_or("投影行序长度溢出")?;
        let decoder = zstd::stream::read::Decoder::new(&raw[..])
            .map_err(|e| format!("解压行序 {:?}: {e}", self.path))?;
        let mut dec = Vec::new();
        decoder.take(expected_bytes + 1).read_to_end(&mut dec)
            .map_err(|e| format!("解压行序 {:?}: {e}", self.path))?;
        if dec.len() as u64 != expected_bytes {
            return Err(format!("投影行序损坏: {:?}", self.path));
        }
        let mut d = Vec::with_capacity(dec.len() / 8);
        let mut c = Vec::with_capacity(dec.len() / 8);
        for v in dec.chunks_exact(8) {
            d.push(u32::from_le_bytes(v[..4].try_into().unwrap()));
            c.push(u32::from_le_bytes(v[4..].try_into().unwrap()));
        }
        let raw_col_bytes = d.len() as u64 * 4;
        if self.meta.ver <= 3 {
            if self
                .meta
                .val_index
                .iter()
                .any(|&(_, len)| len != raw_col_bytes)
            {
                return Err(format!("投影值长度与行序不一致: {:?}", self.path));
            }
        } else if self
            .meta
            .val_index
            .iter()
            .any(|&(_, len)| len == 0 || len > raw_col_bytes)
        {
            return Err(format!("压缩投影值长度越界: {:?}", self.path));
        }
        Ok((d, c))
    }
    fn row_order(&self) -> Result<&(Vec<u32>, Vec<u32>), String> {
        self.row_order
            .get_or_init(|| self.load_row_order())
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// 解析一个 v3（未压缩）或 v4（列级自适应压缩）格式投影文件的头部，构造读取句柄。
fn open_proj_segment(path: &Path) -> Result<ProjSegment, String> {
    let pf = File::open(path).map_err(|e| format!("打开投影 {path:?}: {e}"))?;
    let size = pf.metadata().map_err(|e| e.to_string())?.len();
    let read = |off: u64, len: usize| -> Result<Vec<u8>, String> {
        if off
            .checked_add(len as u64)
            .filter(|&end| end <= size)
            .is_none()
        {
            return Err(format!(
                "投影截断 {path:?}: offset={off}, len={len}, size={size}"
            ));
        }
        let mut b = vec![0; len];
        pread_at(&pf, &mut b, off).map_err(|e| format!("读取投影 {path:?}: {e}"))?;
        Ok(b)
    };
    let h = read(0, 32)?;
    let ver = u32::from_le_bytes(h[..4].try_into().unwrap());
    if ver != PROJ_FORMAT_VERSION && ver != 4 {
        return Err(format!(
            "投影格式 {ver}, 期望 {PROJ_FORMAT_VERSION} 或 4: {path:?}"
        ));
    }
    let fc = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
    let rows = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let row_order_offset = u64::from_le_bytes(h[16..24].try_into().unwrap());
    let row_order_csz = u64::from_le_bytes(h[24..32].try_into().unwrap());
    let ix = read(32, fc.checked_mul(16).ok_or("投影索引溢出")?)?;
    if rows > 0 && (row_order_csz == 0 || row_order_offset < 32 + fc as u64 * 16) {
        return Err(format!("无效投影行序索引: {path:?}"));
    }
    if row_order_offset
        .checked_add(row_order_csz)
        .filter(|&end| end <= size)
        .is_none()
    {
        return Err(format!("投影行序越界: {path:?}"));
    }
    let raw_col_bytes = rows.checked_mul(4).ok_or("投影行数溢出")?;
    let mut val_index = Vec::with_capacity(fc);
    let mut expected = row_order_offset + row_order_csz;
    for v in ix.chunks_exact(16) {
        let off = u64::from_le_bytes(v[..8].try_into().unwrap());
        let len = u64::from_le_bytes(v[8..].try_into().unwrap());
        let len_ok = if ver == 3 {
            len == raw_col_bytes
        } else {
            (rows == 0 && len == 0) || (len > 0 && len <= raw_col_bytes)
        };
        if off != expected
            || !len_ok
            || off.checked_add(len).filter(|&end| end <= size).is_none()
        {
            return Err(format!("投影值索引损坏/截断: {path:?}"));
        }
        expected = off + len;
        val_index.push((off, len));
    }
    Ok(ProjSegment {
        path: path.to_path_buf(),
        file: pf,
        meta: ProjMeta {
            ver,
            rows,
            row_order_offset,
            row_order_csz,
            val_index,
        },
        row_order: std::sync::OnceLock::new(),
    })
}

struct SingleStoreReader {
    file: File,
    file_len: u64,
    hdr: ColblkHeader,
    dict: FactorDict,
    /// 投影段列表：base（factors.proj）在前，增量 delta（factors.proj.delta.<end>）按 end 升序在后。
    /// 空 = 未投影（旧格式投影残留在 colblk 内的情况 open_dir 已报错拦截）。
    proj_segments: Vec<ProjSegment>,
    coverage_end: u64,
    /// 直接列段没有 colblk；file 仅持有 manifest，禁止进入旧 chunk 扫描路径。
    direct_segments: bool,
}

impl SingleStoreReader {
    fn pread(&self, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        if self.direct_segments {
            return Err("直接列段存储不含 colblk，不能扫描旧 chunk".into());
        }
        let mut buf = vec![0; len];
        pread_at(&self.file, &mut buf, offset)
            .map_err(|e| format!("读取 colblk offset={offset}, len={len}: {e}"))?;
        Ok(buf)
    }

    /// 直接列段共享既有 v3 列读取格式；空 manifest 也是可读取的已提交快照。
    fn open_direct_segments(
        store_dir: &Path,
        manifest: crate::factor_store_segments::SegmentManifest,
    ) -> Result<Self, String> {
        for name in ["factors.colblk", "factors.idx", "factors.proj", "shards.layout.json"] {
            if store_dir.join(name).try_exists().map_err(|e| e.to_string())? {
                return Err(format!("存储目录混合了直接列段和旧 colblk 布局: {store_dir:?}"));
            }
        }
        for entry in std::fs::read_dir(store_dir).map_err(|e| e.to_string())? {
            let name = entry.map_err(|e| e.to_string())?.file_name();
            if name.to_string_lossy().strip_prefix("shard_")
                .is_some_and(|n| n.parse::<usize>().is_ok())
            {
                return Err(format!("直接列段目录包含旧分片布局: {store_dir:?}"));
            }
        }
        if manifest.dates.len() > u32::MAX as usize || manifest.codes.len() > u32::MAX as usize {
            return Err("直接列段字典超过 u32 编码范围".into());
        }
        let mut dict = FactorDict::new(manifest.factor_names);
        for date in manifest.dates {
            if dict.date_to_id.contains_key(&date) {
                return Err("直接列段日期字典重复".into());
            }
            dict.intern_date(date);
        }
        for code in manifest.codes {
            if dict.code_to_id.contains_key(&code) {
                return Err("直接列段股票字典重复".into());
            }
            dict.intern_code(&code);
        }
        let mut record_count = 0u64;
        let mut proj_segments = Vec::with_capacity(manifest.parts.len());
        let mut seen = HashSet::new();
        let mut present_dates = vec![false; dict.dates.len()];
        for part in manifest.parts {
            let rel = Path::new(&part.file);
            if rel.components().count() != 1
                || !matches!(rel.components().next(), Some(std::path::Component::Normal(_)))
                || !seen.insert(part.file.clone())
            {
                return Err(format!("直接列段清单文件名非法或重复: {}", part.file));
            }
            let segment = open_proj_segment(&store_dir.join(rel))?;
            if segment.meta.rows != part.rows
                || segment.meta.val_index.len() != dict.factor_names.len()
            {
                return Err(format!("直接列段与清单行数/因子数不一致: {}", part.file));
            }
            // 只读取各段的压缩行序，不读取因子值；共享缓存供后续所有列复用。
            let (ds, cs) = segment.row_order()?;
            if ds.len() as u64 != part.rows
                || ds.iter().any(|&d| d as usize >= dict.dates.len())
                || cs.iter().any(|&c| c as usize >= dict.codes.len())
            {
                return Err(format!("直接列段行索引越界或行数不一致: {}", part.file));
            }
            for &d in ds {
                present_dates[d as usize] = true;
            }
            record_count = record_count.checked_add(part.rows).ok_or("直接列段行数溢出")?;
            proj_segments.push(segment);
        }
        for date in manifest.completed_dates {
            let id = dict.date_to_id.get(&date).ok_or("直接列段完成日期不在字典中")?;
            if !present_dates[*id as usize] {
                return Err(format!("直接列段完成日期 {date} 没有对应数据"));
            }
        }
        let hdr = ColblkHeader {
            record_count,
            factor_count: dict.factor_names.len(),
            chunk_count: 0,
            date_count: dict.dates.len(),
            code_count: dict.codes.len(),
            projected_offset: 0,
            proj_format_version: PROJ_FORMAT_VERSION,
        };
        let file = File::open(store_dir.join(SEGMENT_MANIFEST_NAME))
            .map_err(|e| format!("打开直接列段清单失败: {e}"))?;
        Ok(Self {
            file,
            file_len: 0,
            hdr,
            dict,
            proj_segments,
            coverage_end: 0,
            direct_segments: true,
        })
    }

    /// 打开单个存储目录，自动识别旧 colblk 与直接列段清单。
    fn open_dir(store_dir: &Path) -> Result<Self, String> {
        if let Some(manifest) = crate::factor_store_segments::load_manifest(store_dir)? {
            return Self::open_direct_segments(store_dir, manifest);
        }
        let colblk_path = store_dir.join("factors.colblk");
        let idx_path = store_dir.join("factors.idx");
        if !colblk_path.exists() || !idx_path.exists() {
            return Err(format!("存储目录不完整: 缺少 colblk 或 idx: {store_dir:?}"));
        }
        let file = File::open(&colblk_path).map_err(|e| format!("打开 colblk 失败: {e}"))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("读取 colblk 元数据失败: {e}"))?
            .len();
        // pread header（不 mmap，避免大文件 mm 锁）
        let hdr_buf = {
            use std::io::Read;
            let mut f = File::open(&colblk_path).map_err(|e| format!("打开 colblk 失败: {e}"))?;
            let mut buf = [0u8; COLBLK_HEADER_SIZE];
            f.read_exact(&mut buf)
                .map_err(|e| format!("读 colblk header 失败: {e}"))?;
            buf
        };
        let hdr = parse_colblk_header(&hdr_buf)?;
        let (dict, _flag) = FactorDict::read_idx(store_dir)?;
        let projected_offset = hdr.projected_offset;

        // 解析投影段。base 在独立 factors.proj（NOCOW）；增量 delta 为 factors.proj.delta.<end>。
        let mut proj_segments: Vec<ProjSegment> = Vec::new();
        let base_path = store_dir.join("factors.proj");
        if base_path.exists() {
            proj_segments.push(open_proj_segment(&base_path)?);
        } else if projected_offset > 0 {
            // 旧格式：投影残留在 colblk 内（新代码不再产生）。报错要求重新投影。
            return Err(format!(
                "检测到旧格式投影（在 colblk 内 projected_offset={}），缺少 factors.proj。\
                 请用新代码重新投影此 store（factor_store_v5_project_only）",
                projected_offset
            ));
        }
        let manifest = DeltaManifest::load(store_dir)?;
        let delta_paths: Vec<PathBuf> = if let Some(m) = &manifest {
            m.parts.iter().map(|p| store_dir.join(&p.file)).collect()
        } else {
            list_delta_files(store_dir)?
                .last()
                .map(|(_, p)| p.clone())
                .into_iter()
                .collect()
        };
        for p in delta_paths {
            proj_segments.push(open_proj_segment(&p)?);
        }
        let coverage_end = manifest
            .as_ref()
            .map(|m| m.end())
            .unwrap_or(hdr.projected_offset);

        Ok(Self {
            file,
            file_len,
            hdr,
            dict,
            proj_segments,
            coverage_end,
            direct_segments: false,
        })
    }

    /// 返回已投影状态：base/delta 存在，且 colblk 里没有"尚未投影的 chunk"。
    /// 完整性判据 `file_len == projected_offset`：投影结束会把 colblk 截断到 chunk 区末尾；
    /// 追加新 chunk（增量模式）后 file_len 会超过已投影到的位置 → 判为未完整投影，读取端回退 chunk 扫描，
    /// 绝不静默漏掉新行。
    /// 例外：空分片（record_count=0）没有 chunk 可投影，旧代码不截断 fallocate 预留尾
    /// （file_len 可能是 2GB），故按 record_count 直接判定为已投影。
    fn is_projected(&self) -> bool {
        if self.direct_segments {
            return true;
        }
        if self.proj_segments.is_empty() || self.coverage_end == 0 {
            return false;
        }
        self.hdr.record_count == 0 || self.file_len == self.coverage_end
    }

    /// 增量 delta 段数量（观测用）
    fn delta_count(&self) -> usize {
        if self.direct_segments {
            return 0; // 正式列段不是增量投影 delta。
        }
        self.proj_segments.len().saturating_sub(1)
    }

    fn read_columns(
        &self,
        start: usize,
        end: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<Vec<f32>>), String> {
        if start > end || end > self.hdr.factor_count {
            return Err(format!(
                "因子区间 [{start},{end}) 超出 {}",
                self.hdr.factor_count
            ));
        }
        let mut ds = Vec::new();
        let mut cs = Vec::new();
        let mut vs: Vec<Vec<f32>> = (start..end).map(|_| Vec::new()).collect();
        if self.hdr.record_count == 0 {
            return Ok((ds, cs, vs));
        }
        if self.is_projected() {
            for seg in &self.proj_segments {
                let (d, c) = seg.row_order()?;
                if d.is_empty() {
                    continue;
                }
                if seg.meta.val_index.len() < end {
                    return Err(format!("投影缺少因子列: {:?}", seg.path));
                }
                let first = seg.meta.val_index[start].0;
                let last = seg.meta.val_index[end - 1];
                let raw = seg.pread(first, (last.0 + last.1 - first) as usize)?;
                ds.extend_from_slice(d);
                cs.extend_from_slice(c);
                let mut dec_scratch = Vec::new();
                let mut pos = 0;
                for (i, f) in (start..end).enumerate() {
                    let size = seg.meta.val_index[f].1 as usize;
                    let col_raw = crate::factor_store_segments::decode_f32_column_bytes(
                        seg.meta.ver,
                        &raw[pos..pos + size],
                        d.len(),
                        &mut dec_scratch,
                    )?;
                    vs[i].extend(
                        col_raw
                            .chunks_exact(4)
                            .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
                    );
                    pos += size;
                }
            }
        } else {
            let mut off = COLBLK_HEADER_SIZE as u64;
            while off + 8 <= self.file_len {
                let h = self.pread(off, 8)?;
                let compressed = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
                let n = u32::from_le_bytes(h[4..].try_into().unwrap()) as usize;
                if n == 0 {
                    break;
                }
                let bytes = n
                    .checked_mul(8 + self.hdr.factor_count * 4)
                    .ok_or("chunk 大小溢出")?;
                let len = if compressed == 0 { bytes } else { compressed };
                if off
                    .checked_add(8 + len as u64)
                    .filter(|&e| e <= self.file_len)
                    .is_none()
                {
                    return Err(format!("colblk chunk 截断: offset={off}"));
                }
                let body = self.pread(off + 8, len)?;
                let dec = if compressed == 0 {
                    body
                } else {
                    zstd::decode_all(&body[..]).map_err(|e| format!("chunk 解压失败: {e}"))?
                };
                if dec.len() != bytes {
                    return Err("chunk 长度损坏".into());
                }
                for i in 0..n {
                    ds.push(u32::from_le_bytes(
                        dec[i * 4..i * 4 + 4].try_into().unwrap(),
                    ));
                    cs.push(u32::from_le_bytes(
                        dec[n * 4 + i * 4..n * 4 + i * 4 + 4].try_into().unwrap(),
                    ));
                }
                for (i, f) in (start..end).enumerate() {
                    let a = n * 8 + f * n * 4;
                    vs[i].extend(
                        dec[a..a + n * 4]
                            .chunks_exact(4)
                            .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
                    );
                }
                off += 8 + len as u64;
            }
            if ds.len() != self.hdr.record_count as usize {
                return Err(format!(
                    "colblk 行数不完整: header={}, 实读={}",
                    self.hdr.record_count,
                    ds.len()
                ));
            }
        }
        if ds.len() != self.hdr.record_count as usize {
            return Err(format!(
                "投影覆盖行数不完整: header={}, 实读={}",
                self.hdr.record_count,
                ds.len()
            ));
        }
        if ds.iter().any(|&d| d as usize >= self.dict.dates.len())
            || cs.iter().any(|&c| c as usize >= self.dict.codes.len())
        {
            return Err("store 行序包含无效字典 id".into());
        }
        Ok((ds, cs, vs))
    }
    fn read_factor_into(
        &self,
        col: usize,
        dates: &HashMap<i64, usize>,
        stocks: &HashMap<String, usize>,
        output: &mut ndarray::Array2<f32>,
    ) -> Result<(), String> {
        let dm: Vec<_> = self
            .dict
            .dates
            .iter()
            .map(|d| dates.get(d).copied().unwrap_or(usize::MAX))
            .collect();
        let cm: Vec<_> = self
            .dict
            .codes
            .iter()
            .map(|c| stocks.get(c).copied().unwrap_or(usize::MAX))
            .collect();
        self.read_factor_into_fast(col, &dm, &cm, output)
    }
    fn read_factor_into_fast(
        &self,
        col: usize,
        dm: &[usize],
        cm: &[usize],
        output: &mut ndarray::Array2<f32>,
    ) -> Result<(), String> {
        if self.hdr.record_count == 0 {
            return Ok(());
        }
        if self.is_projected() {
            let mut rows = 0usize;
            let mut dec_scratch = Vec::new();
            for seg in &self.proj_segments {
                let (ds, cs) = seg.row_order()?;
                if ds.is_empty() {
                    continue;
                }
                let &(off, len) = seg.meta.val_index.get(col).ok_or("投影缺少因子列")?;
                let raw = seg.pread(off, len as usize)?;
                let col_raw = crate::factor_store_segments::decode_f32_column_bytes(
                    seg.meta.ver,
                    &raw,
                    ds.len(),
                    &mut dec_scratch,
                )?;
                rows += ds.len();
                for (i, v) in col_raw.chunks_exact(4).enumerate() {
                    let r = *dm.get(ds[i] as usize).ok_or("日期 id 越界")?;
                    let c = *cm.get(cs[i] as usize).ok_or("股票 id 越界")?;
                    if r != usize::MAX && c != usize::MAX {
                        let x = f32::from_le_bytes(v.try_into().unwrap());
                        output[[r, c]] = if x.is_finite() { x } else { f32::NAN };
                    }
                }
            }
            if rows != self.hdr.record_count as usize {
                return Err(format!(
                    "投影覆盖不完整: header={}, 实读={rows}",
                    self.hdr.record_count
                ));
            }
            return Ok(());
        }
        let (ds, cs, vs) = self.read_columns(col, col + 1)?;
        for i in 0..ds.len() {
            let r = dm[ds[i] as usize];
            let c = cm[cs[i] as usize];
            if r != usize::MAX && c != usize::MAX {
                output[[r, c]] = if vs[0][i].is_finite() {
                    vs[0][i]
                } else {
                    f32::NAN
                };
            }
        }
        Ok(())
    }
    fn read_factors_into_fast(
        &self,
        start: usize,
        end: usize,
        dm: &[usize],
        cm: &[usize],
        outputs: &mut [ndarray::Array2<f32>],
    ) -> Result<(), String> {
        if start > end || end > self.hdr.factor_count {
            return Err(format!(
                "因子区间 [{start},{end}) 超出 {}",
                self.hdr.factor_count
            ));
        }
        if start == end || self.hdr.record_count == 0 {
            return Ok(());
        }
        if outputs.len() != end - start {
            return Err("输出矩阵数量与请求因子区间不一致".into());
        }
        if self.is_projected() {
            let nrows = outputs[0].nrows();
            let ncols = outputs[0].ncols();
            let mut rows = 0usize;
            let mut raw = Vec::new();
            let mut target_idx = Vec::new();
            for seg in &self.proj_segments {
                let (ds, cs) = seg.row_order()?;
                if ds.is_empty() {
                    continue;
                }
                if seg.meta.val_index.len() < end {
                    return Err(format!("投影缺少因子列: {:?}", seg.path));
                }
                let first = seg.meta.val_index[start].0;
                let last = seg.meta.val_index[end - 1];
                let total_len = (last.0 + last.1 - first) as usize;
                raw.resize(total_len, 0u8);
                pread_at(&seg.file, &mut raw, first).map_err(|e| {
                    format!(
                        "读取投影 {:?}, offset={first}, len={total_len}: {e}",
                        seg.path
                    )
                })?;
                rows += ds.len();
                target_idx.clear();
                target_idx.reserve(ds.len());
                for i in 0..ds.len() {
                    let r = *dm.get(ds[i] as usize).ok_or("日期 id 越界")?;
                    let c = *cm.get(cs[i] as usize).ok_or("股票 id 越界")?;
                    if r < nrows && c < ncols {
                        target_idx.push(r * ncols + c);
                    } else {
                        target_idx.push(usize::MAX);
                    }
                }
                let mut dec_scratch = Vec::new();
                let mut pos = 0usize;
                for (fi, f) in (start..end).enumerate() {
                    let size = seg.meta.val_index[f].1 as usize;
                    let col_raw = crate::factor_store_segments::decode_f32_column_bytes(
                        seg.meta.ver,
                        &raw[pos..pos + size],
                        ds.len(),
                        &mut dec_scratch,
                    )?;
                    let out_slice = outputs[fi]
                        .as_slice_memory_order_mut()
                        .ok_or("输出矩阵内存布局非连续")?;
                    for (&idx, v) in target_idx
                        .iter()
                        .zip(col_raw.chunks_exact(4))
                    {
                        if idx != usize::MAX {
                            let x = f32::from_le_bytes(v.try_into().unwrap());
                            out_slice[idx] = if x.is_finite() { x } else { f32::NAN };
                        }
                    }
                    pos += size;
                }
            }
            if rows != self.hdr.record_count as usize {
                return Err(format!(
                    "投影覆盖不完整: header={}, 实读={rows}",
                    self.hdr.record_count
                ));
            }
            return Ok(());
        }
        let (ds, cs, vs) = self.read_columns(start, end)?;
        for (fi, vals) in vs.iter().enumerate() {
            let out = &mut outputs[fi];
            for i in 0..ds.len() {
                let r = dm[ds[i] as usize];
                let c = cm[cs[i] as usize];
                if r != usize::MAX && c != usize::MAX {
                    out[[r, c]] = if vals[i].is_finite() {
                        vals[i]
                    } else {
                        f32::NAN
                    };
                }
            }
        }
        Ok(())
    }
    fn read_factors_batch_contiguous(
        &self,
        col_idx_min: usize,
        n_factors: usize,
        date_pos: &HashMap<i64, usize>,
        stock_pos: &HashMap<String, usize>,
        outputs: &mut [ndarray::Array2<f32>],
    ) -> Result<(), String> {
        if col_idx_min
            .checked_add(n_factors)
            .filter(|&end| end <= self.hdr.factor_count)
            .is_none()
        {
            return Err("因子区间越界".into());
        }
        if self.direct_segments {
            if n_factors == 0 {
                return Ok(());
            }
            let (ds, cs, values) = self.read_columns(col_idx_min, col_idx_min + n_factors)?;
            let dm: Vec<_> = self.dict.dates.iter()
                .map(|d| date_pos.get(d).copied().unwrap_or(usize::MAX)).collect();
            let cm: Vec<_> = self.dict.codes.iter()
                .map(|c| stock_pos.get(c).copied().unwrap_or(usize::MAX)).collect();
            for (output, values) in outputs.iter_mut().zip(values) {
                for i in 0..ds.len() {
                    let r = dm[ds[i] as usize];
                    let c = cm[cs[i] as usize];
                    if r != usize::MAX && c != usize::MAX {
                        let value = values[i];
                        output[[r, c]] = if value.is_finite() { value } else { f32::NAN };
                    }
                }
            }
            return Ok(());
        }
        let mut offset = COLBLK_HEADER_SIZE as u64;
        // colblk 内只有 chunk（v3 起投影写在独立文件）→ 扫到文件末尾；
        // 增量投影下 chunk 区会超过 projected_offset，必须扫全（否则漏新行）。
        let scan_end = self.file_len;
        while offset + 8 <= scan_end {
            let chunk_hdr = self.pread(offset, 8)?;
            let compressed_size = u32::from_le_bytes(chunk_hdr[0..4].try_into().unwrap()) as usize;
            let n_in_batch = u32::from_le_bytes(chunk_hdr[4..8].try_into().unwrap()) as usize;
            if n_in_batch == 0 {
                break; // fallocate 预留的零尾 / 崩溃残留：扫描结束（否则会 8 字节一步爬完预留区）
            }
            let data_start = offset + 8;
            let body_row_size = ID_BYTES * 2 + self.hdr.factor_count * F32_BYTES;
            let data_end = if compressed_size == 0 {
                data_start + (n_in_batch * body_row_size) as u64
            } else {
                data_start + compressed_size as u64
            };
            if data_end > self.file_len {
                return Err("colblk chunk 截断".into());
            }
            let n = n_in_batch;
            let id_w = ID_BYTES;
            // pread chunk body（不 mmap）
            let body_len = (data_end - data_start) as usize;
            let body_raw = self.pread(data_start, body_len)?;
            let body_owned;
            let body: &[u8] = if compressed_size == 0 {
                &body_raw
            } else {
                body_owned =
                    zstd::decode_all(&body_raw[..]).map_err(|e| format!("chunk 解压失败: {e}"))?;
                &body_owned
            };
            if body.len() != n_in_batch * (8 + self.hdr.factor_count * 4) {
                return Err("chunk 长度损坏".into());
            }
            let date_ids_base = 0usize;
            let code_ids_base = n * id_w;
            let fac_base = n * id_w * 2;
            // 预计算每行 i 的 (dp, sp)，避免每个因子重复查 dict + hashmap
            let mut row_pos: Vec<(usize, usize)> = Vec::with_capacity(n);
            for i in 0..n {
                let d_id = u32::from_le_bytes(
                    body[date_ids_base + i * id_w..date_ids_base + i * id_w + 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let c_id = u32::from_le_bytes(
                    body[code_ids_base + i * id_w..code_ids_base + i * id_w + 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                if d_id >= self.dict.dates.len() || c_id >= self.dict.codes.len() {
                    return Err("chunk 字典 id 越界".into());
                }
                let (date_opt, code_opt) = (self.dict.dates.get(d_id), self.dict.codes.get(c_id));
                match (date_opt, code_opt) {
                    (Some(&date), Some(code)) => match (date_pos.get(&date), stock_pos.get(code)) {
                        (Some(&dp), Some(&sp)) => row_pos.push((dp, sp)),
                        _ => row_pos.push((usize::MAX, 0)),
                    },
                    _ => row_pos.push((usize::MAX, 0)),
                }
            }
            // 转置：bi 维度 rayon 并行（不同因子写不同矩阵 outputs[bi]，无冲突，用满多核）
            outputs.par_iter_mut().enumerate().for_each(|(bi, output)| {
                let col_idx = col_idx_min + bi;
                let seg_start = fac_base + col_idx * n * F32_BYTES;
                for i in 0..n {
                    let (dp, sp) = *unsafe { row_pos.get_unchecked(i) };
                    if dp == usize::MAX {
                        continue;
                    }
                    let off = seg_start + i * F32_BYTES;
                    if off + F32_BYTES > body.len() {
                        break;
                    }
                    let v = f32::from_le_bytes(body[off..off + F32_BYTES].try_into().unwrap());
                    output[[dp, sp]] = if v.is_finite() { v } else { f32::NAN };
                }
            });
            offset = data_end as u64;
        }
        Ok(())
    }
}

/// 列式因子存储读取器（回测侧）。
///
/// 支持三种布局：
/// - **扁平**：`store_dir/{factors.colblk, factors.idx}`
/// - **分片**：`store_dir/shard_*/{factors.colblk, factors.idx}`。
///   `run_factor_pipeline` 默认按 `n_shards=8` 写分片，对应 8 盘 LVM 条带并行，
///   按 `date % n_shards` 路由——分片间 date 互斥，同一单元格不会落在两个分片。
/// - **组合 store**：`store_dir/factor_groups.json` 声明多个 factor group。
///   每个 group 是一个独立的扁平/分片 store（初版因子和补充因子各是一个 group），
///   Reader 按 manifest 顺序把它们拼成一个全局因子名空间。
///
/// 回测侧统一入口：先 `open`，再对每个原始因子调 `read_factor_to_matrix`，
/// 得到 `Array2<f32>`（n_dates × n_stocks）喂给 tail 的 process_task。
/// 分片模式下自动跨分片合并：同一 group 内所有分片共享相同的 factor_names / col_idx 语义。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
struct FactorStoreGroupManifest {
    #[serde(default = "default_factor_group_manifest_version")]
    version: u32,
    groups: Vec<FactorStoreGroupEntry>,
}

fn default_factor_group_manifest_version() -> u32 {
    1
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
struct FactorStoreGroupEntry {
    name: String,
    /// 相对 store_dir 的子目录；`"."` 表示 store_dir 自身（兼容已有初版 store）。
    dir: String,
}

struct FactorStoreGroup {
    name: String,
    dir: String,
    /// 全局因子名空间中的起始列号（含）。
    factor_offset: usize,
    factor_count: usize,
    /// group 内的分片（扁平 store 就是单个分片）。
    stores: Vec<SingleStoreReader>,
}

pub struct ProjectedSegmentRaw {
    group_idx: usize,
    store_idx: usize,
    seg_idx: usize,
    map_idx: usize,
    global_start: usize,
    global_end: usize,
    first_offset: u64,
    bytes: Vec<u8>,
}

pub struct FactorBatchRaw {
    pub start: usize,
    pub end: usize,
    segments: Vec<ProjectedSegmentRaw>,
}

pub struct FactorStoreReader {
    store_dir: PathBuf,
    groups: Vec<FactorStoreGroup>,
    /// 全局因子名 = 各 group 因子名按 manifest 顺序拼接。
    factor_names: Vec<String>,
    io_gate: crate::storage_policy::IoGate,
    storage_profile: StorageProfile,
}

impl FactorStoreReader {
    /// 打开一个 group 目录，自动识别扁平 vs 分片布局。
    /// 返回该 group 的所有分片，并校验所有分片因子名完全一致。
    fn open_group_stores(group_dir: &Path) -> Result<Vec<SingleStoreReader>, String> {
        let mut stores = Vec::new();
        if group_dir.join(SEGMENT_MANIFEST_NAME).try_exists().map_err(|e| e.to_string())? {
            stores.push(SingleStoreReader::open_dir(group_dir)?);
        } else if group_dir.join("shard_0").join("factors.idx").exists() {
            let mut shard_dirs: Vec<(usize, PathBuf)> = Vec::new();
            let entries =
                std::fs::read_dir(group_dir).map_err(|e| format!("读取存储目录失败: {e}"))?;
            for entry in entries {
                let entry = entry.map_err(|e| format!("遍历目录项失败: {e}"))?;
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if let Some(num) = name.strip_prefix("shard_") {
                    if let Ok(i) = num.parse::<usize>() {
                        let p = entry.path();
                        shard_dirs.push((i, p));
                    }
                }
            }
            if shard_dirs.is_empty() {
                return Err(format!("存储目录无有效分片: {group_dir:?}"));
            }
            shard_dirs.sort_by_key(|(i, _)| *i);
            if shard_dirs
                .iter()
                .enumerate()
                .any(|(expected, (actual, _))| expected != *actual)
            {
                return Err(format!("store 分片序号有缺口: {group_dir:?}"));
            }
            if let Some(bytes) = read_optional(&group_dir.join("shards.layout.json"))? {
                let layout: serde_json::Value =
                    serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
                if layout["version"].as_u64() != Some(1)
                    || layout["n_shards"].as_u64() != Some(shard_dirs.len() as u64)
                {
                    return Err(format!("store 分片缺失/布局不匹配: {group_dir:?}"));
                }
            }
            for (_, p) in shard_dirs {
                stores.push(SingleStoreReader::open_dir(&p)?);
            }
        } else {
            stores.push(SingleStoreReader::open_dir(group_dir)?);
        }

        if stores.is_empty() {
            return Err(format!("存储目录无有效分片: {group_dir:?}"));
        }
        let first_names = stores[0].dict.factor_names.clone();
        for store in &stores {
            if store.dict.factor_names != first_names {
                return Err(format!("同一 group 内分片因子名不一致: {group_dir:?}"));
            }
        }
        Ok(stores)
    }

    /// 打开存储。识别 manifest 组合布局；无 manifest 时保持旧的单 group 行为。
    pub fn open(store_dir: &str) -> Result<Self, String> {
        let root = PathBuf::from(store_dir);
        let manifest_path = root.join("factor_groups.json");

        let manifest_entries: Vec<FactorStoreGroupEntry> =
            if let Some(bytes) = read_optional(&manifest_path)? {
                let manifest: FactorStoreGroupManifest = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("解析 factor_groups.json 失败: {e}"))?;
                if manifest.version != default_factor_group_manifest_version() {
                    return Err(format!(
                        "factor_groups.json 版本 {} 不受支持（期望 {}）",
                        manifest.version,
                        default_factor_group_manifest_version()
                    ));
                }
                if manifest.groups.is_empty() {
                    return Err("factor_groups.json 的 groups 不能为空".to_string());
                }
                manifest.groups
            } else {
                vec![FactorStoreGroupEntry {
                    name: "base".to_string(),
                    dir: ".".to_string(),
                }]
            };

        let mut groups: Vec<FactorStoreGroup> = Vec::with_capacity(manifest_entries.len());
        let mut factor_names: Vec<String> = Vec::new();
        let mut seen = std::collections::HashSet::<String>::new();
        let mut offset = 0usize;

        for entry in manifest_entries {
            if entry.name.trim().is_empty() {
                return Err("factor_groups.json 存在空 group name".to_string());
            }
            let group_dir = if entry.dir == "." {
                root.clone()
            } else {
                if entry.dir.is_empty() {
                    return Err(format!("group {} 的 dir 不能为空", entry.name));
                }
                root.join(&entry.dir)
            };
            let stores = Self::open_group_stores(&group_dir)?;
            let names = stores[0].dict.factor_names.clone();
            for name in &names {
                if !seen.insert(name.clone()) {
                    return Err(format!(
                        "组合 store 因子名重复: {name}（group {} 与已有 group 冲突）",
                        entry.name
                    ));
                }
            }
            factor_names.extend(names.iter().cloned());
            groups.push(FactorStoreGroup {
                name: entry.name,
                dir: entry.dir,
                factor_offset: offset,
                factor_count: names.len(),
                stores,
            });
            offset += names.len();
        }

        if factor_names.is_empty() {
            return Err("组合 store 没有任何因子".to_string());
        }

        Ok(Self {
            store_dir: root.clone(),
            groups,
            factor_names,
            io_gate: crate::storage_policy::IoGate::new(
                StorageProfile::detect(&root)?.io_concurrency(usize::MAX),
            ),
            storage_profile: StorageProfile::detect(&root)?,
        })
    }

    pub fn factor_read_bytes(&self, col: usize) -> Result<usize, String> {
        let (gi, local) = self.resolve_factor(col)?;
        let mut bytes = 0usize;
        for store in &self.groups[gi].stores {
            if store.is_projected() {
                for seg in &store.proj_segments {
                    bytes = bytes.saturating_add(
                        seg.meta
                            .val_index
                            .get(local)
                            .map(|v| v.1 as usize)
                            .unwrap_or(0),
                    );
                }
            } else {
                bytes = bytes.saturating_add(store.file_len as usize);
            }
        }
        Ok(bytes)
    }
    pub fn storage_profile(&self) -> StorageProfile {
        self.storage_profile
    }
    pub fn with_io_concurrency(mut self, limit: usize) -> Result<Self, String> {
        if limit == 0 {
            return Err("io_concurrency 必须 > 0".into());
        }
        self.io_gate = crate::storage_policy::IoGate::new(limit);
        Ok(self)
    }
    /// 全局因子列号 → (group index, group 内列号)。
    fn resolve_factor(&self, col_idx: usize) -> Result<(usize, usize), String> {
        for (group_idx, group) in self.groups.iter().enumerate() {
            if col_idx >= group.factor_offset && col_idx < group.factor_offset + group.factor_count
            {
                return Ok((group_idx, col_idx - group.factor_offset));
            }
        }
        Err(format!(
            "col_idx {col_idx} 超出范围（共 {} 个因子）",
            self.factor_names.len()
        ))
    }

    /// 返回全局因子名列表（各 group 按 manifest 顺序拼接）。
    pub fn factor_names(&self) -> &[String] {
        &self.factor_names
    }

    /// 返回 manifest 中的 group 名列表（无 manifest 时为 ["base"]）。
    pub fn group_names(&self) -> Vec<String> {
        self.groups.iter().map(|g| g.name.clone()).collect()
    }

    /// 返回所有 group 的 (name, dir, factor_offset, factor_count)。
    pub fn group_layout(&self) -> Vec<(String, String, usize, usize)> {
        self.groups
            .iter()
            .map(|g| {
                (
                    g.name.clone(),
                    g.dir.clone(),
                    g.factor_offset,
                    g.factor_count,
                )
            })
            .collect()
    }

    /// 返回已投影状态（所有 group 的所有分片都已投影才算完成）。
    pub fn is_projected(&self) -> bool {
        !self.groups.is_empty()
            && self
                .groups
                .iter()
                .all(|g| g.stores.iter().all(|s| s.is_projected()))
    }

    /// 全部 group/分片的增量 delta 段数量合计（观测用：>0 表示用了增量投影）
    pub fn delta_count(&self) -> usize {
        self.groups
            .iter()
            .map(|g| g.stores.iter().map(|s| s.delta_count()).sum::<usize>())
            .sum()
    }

    /// 读取第 col_idx 个因子（全局列号），pivot 成 (n_dates × n_stocks) 矩阵。
    /// template_dates / template_stocks 决定输出矩阵的行列轴。
    /// 组合 store 下，其他 group 没有该因子，其单元格保持 NaN。
    pub fn read_factor_to_matrix(
        &self,
        col_idx: usize,
        template_dates: &[i32],
        template_stocks: &[String],
    ) -> Result<ndarray::Array2<f32>, String> {
        let _io_permit = self.io_gate.acquire()?;
        let mut output = ndarray::Array2::<f32>::from_elem(
            (template_dates.len(), template_stocks.len()),
            f32::NAN,
        );
        let (group_idx, local_col_idx) = self.resolve_factor(col_idx)?;

        // 构建 date / code → 模板位置映射
        let date_pos: HashMap<i64, usize> = template_dates
            .iter()
            .enumerate()
            .map(|(i, &d)| (d as i64, i))
            .collect();
        // template_stocks 可能带 .SH/.SZ 后缀，字典里的是裸代码
        let stock_pos: HashMap<String, usize> = template_stocks
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let bare = s.split('.').next().unwrap_or(s).to_string();
                (bare, i)
            })
            .collect();

        for store in &self.groups[group_idx].stores {
            store.read_factor_into(local_col_idx, &date_pos, &stock_pos, &mut output)?;
        }
        Ok(output)
    }

    /// 预计算 scatter 映射：对每个 group 的每个分片，建立 date_id→output_row 和
    /// code_id→output_col 的直接索引数组。返回顺序与 groups → stores 的遍历顺序一致，
    /// read_factor_to_matrix_fast 按相同顺序切片使用。
    pub fn precompute_scatter_maps(
        &self,
        template_dates: &[i32],
        template_stocks: &[String],
    ) -> Vec<(Vec<usize>, Vec<usize>)> {
        let date_pos: HashMap<i64, usize> = template_dates
            .iter()
            .enumerate()
            .map(|(i, &d)| (d as i64, i))
            .collect();
        let stock_pos: HashMap<String, usize> = template_stocks
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let bare = s.split('.').next().unwrap_or(s).to_string();
                (bare, i)
            })
            .collect();

        let mut maps = Vec::new();
        for group in &self.groups {
            for store in &group.stores {
                let date_id_to_row: Vec<usize> = (0..store.dict.dates.len())
                    .map(|d_id| {
                        let date = store.dict.dates[d_id];
                        date_pos.get(&date).copied().unwrap_or(usize::MAX)
                    })
                    .collect();
                let code_id_to_col: Vec<usize> = (0..store.dict.codes.len())
                    .map(|c_id| {
                        let code = &store.dict.codes[c_id];
                        stock_pos.get(code).copied().unwrap_or(usize::MAX)
                    })
                    .collect();
                maps.push((date_id_to_row, code_id_to_col));
            }
        }
        maps
    }

    /// 使用预计算 scatter 映射快速读因子。与 read_factor_to_matrix 逻辑完全一致，
    /// 但用 date_id_to_row / code_id_to_col 直接数组索引替代每行 HashMap 查找。
    pub fn read_factor_to_matrix_fast(
        &self,
        col_idx: usize,
        template_dates: &[i32],
        template_stocks: &[String],
        scatter_maps: &[(Vec<usize>, Vec<usize>)],
    ) -> Result<ndarray::Array2<f32>, String> {
        if let Some(raw) = self.try_read_factors_raw_batch(col_idx, col_idx.saturating_add(1))? {
            return self.scatter_factor_from_raw_batch(
                &raw,
                col_idx,
                template_dates,
                template_stocks,
                scatter_maps,
            );
        }
        let mut output = ndarray::Array2::<f32>::from_elem(
            (template_dates.len(), template_stocks.len()),
            f32::NAN,
        );
        let _io_permit = self.io_gate.acquire()?;
        let (group_idx, local_col_idx) = self.resolve_factor(col_idx)?;
        let mut map_offset = 0usize;
        for (idx, group) in self.groups.iter().enumerate() {
            if idx == group_idx {
                let end = map_offset + group.stores.len();
                if end > scatter_maps.len() {
                    return Err("scatter_maps 数量与 store 分片数不一致".to_string());
                }
                for (store, (date_id_to_row, code_id_to_col)) in group
                    .stores
                    .iter()
                    .zip(scatter_maps[map_offset..end].iter())
                {
                    store.read_factor_into_fast(
                        local_col_idx,
                        date_id_to_row,
                        code_id_to_col,
                        &mut output,
                    )?;
                }
                return Ok(output);
            }
            map_offset += group.stores.len();
        }
        Err(format!("col_idx {col_idx} 超出范围"))
    }

    /// v6 在线转置入口：批量读连续因子 col_idx_batch 到一组矩阵（绕过投影区）。
    /// 单 group 时保留原有连续顺序读优化；组合 store 逐因子读（投影路径）。
    pub fn read_factors_batch_to_matrices(
        &self,
        col_idx_batch: &[usize],
        template_dates: &[i32],
        template_stocks: &[String],
    ) -> Result<Vec<ndarray::Array2<f32>>, String> {
        let n_factors = col_idx_batch.len();
        if n_factors == 0 {
            return Ok(Vec::new());
        }
        let is_contiguous = col_idx_batch
            .windows(2)
            .all(|w| w[1] == w[0].saturating_add(1));
        let has_projected_non_direct = self.groups.len() == 1
            && self.groups[0]
                .stores
                .iter()
                .any(|s| s.is_projected() && !s.direct_segments);
        if self.groups.len() > 1 || !is_contiguous || has_projected_non_direct {
            let scatter_maps = self.precompute_scatter_maps(template_dates, template_stocks);
            if n_factors <= 2 {
                let mut outputs = Vec::with_capacity(n_factors);
                for &col_idx in col_idx_batch {
                    outputs.push(self.read_factor_to_matrix_fast(
                        col_idx,
                        template_dates,
                        template_stocks,
                        &scatter_maps,
                    )?);
                }
                return Ok(outputs);
            }
            let n_workers = n_factors.min(32);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_workers)
                .build()
                .map_err(|e| format!("建批量读盘线程池失败: {e}"))?;
            let outputs: Result<Vec<ndarray::Array2<f32>>, String> = pool.install(|| {
                col_idx_batch
                    .par_iter()
                    .map(|&col_idx| {
                        self.read_factor_to_matrix_fast(
                            col_idx,
                            template_dates,
                            template_stocks,
                            &scatter_maps,
                        )
                    })
                    .collect()
            });
            return outputs;
        }

        let stores = &self.groups[0].stores;
        let mut outputs: Vec<ndarray::Array2<f32>> = (0..n_factors)
            .map(|_| {
                ndarray::Array2::from_elem((template_dates.len(), template_stocks.len()), f32::NAN)
            })
            .collect();
        let date_pos: HashMap<i64, usize> = template_dates
            .iter()
            .enumerate()
            .map(|(i, &d)| (d as i64, i))
            .collect();
        let stock_pos: HashMap<String, usize> = template_stocks
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let bare = s.split('.').next().unwrap_or(s).to_string();
                (bare, i)
            })
            .collect();
        let col_idx_min = col_idx_batch[0];
        for store in stores {
            store.read_factors_batch_contiguous(
                col_idx_min,
                n_factors,
                &date_pos,
                &stock_pos,
                &mut outputs,
            )?;
        }
        Ok(outputs)
    }

    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    /// 仅在 io_gate 内做连续区间 [start, end) 的裸字节顺序 pread，不做矩阵分配与 CPU 散射；
    /// 若任一命中的 store 未投影（旧 colblk chunk 路径），返回 Ok(None) 由调用方回退。
    pub fn try_read_factors_raw_batch(
        &self,
        start: usize,
        end: usize,
    ) -> Result<Option<FactorBatchRaw>, String> {
        if start > end || end > self.factor_names.len() {
            return Err("因子区间越界".into());
        }
        if start == end {
            return Ok(Some(FactorBatchRaw {
                start,
                end,
                segments: Vec::new(),
            }));
        }
        for group in &self.groups {
            let a = start.max(group.factor_offset);
            let b = end.min(group.factor_offset + group.factor_count);
            if a < b && group.stores.iter().any(|s| !s.is_projected()) {
                return Ok(None);
            }
        }
        let _io_permit = self.io_gate.acquire()?;
        let mut segments = Vec::new();
        let mut map_offset = 0usize;
        for (group_idx, group) in self.groups.iter().enumerate() {
            let a = start.max(group.factor_offset);
            let b = end.min(group.factor_offset + group.factor_count);
            if a < b {
                let local_start = a - group.factor_offset;
                let local_end = b - group.factor_offset;
                for (store_idx, store) in group.stores.iter().enumerate() {
                    if store.hdr.record_count == 0 {
                        continue;
                    }
                    let map_idx = map_offset + store_idx;
                    let mut rows = 0usize;
                    for (seg_idx, seg) in store.proj_segments.iter().enumerate() {
                        let (ds, _cs) = seg.row_order()?;
                        if ds.is_empty() {
                            continue;
                        }
                        if seg.meta.val_index.len() < local_end {
                            return Err(format!("投影缺少因子列: {:?}", seg.path));
                        }
                        let first = seg.meta.val_index[local_start].0;
                        let last = seg.meta.val_index[local_end - 1];
                        let span_end = last
                            .0
                            .checked_add(last.1)
                            .ok_or("投影列偏移溢出")?;
                        for f in local_start..local_end {
                            let (off, len) = seg.meta.val_index[f];
                            if off < first
                                || off.checked_add(len).map_or(true, |e| e > span_end)
                            {
                                return Err(format!("投影列偏移非连续单调: {:?}", seg.path));
                            }
                        }
                        let total_len = usize::try_from(span_end - first)
                            .map_err(|_| "单段连读字节数超出 usize")?;
                        let mut bytes = vec![0u8; total_len];
                        pread_at(&seg.file, &mut bytes, first).map_err(|e| {
                            format!(
                                "读取投影 {:?}, offset={first}, len={total_len}: {e}",
                                seg.path
                            )
                        })?;
                        rows += ds.len();
                        segments.push(ProjectedSegmentRaw {
                            group_idx,
                            store_idx,
                            seg_idx,
                            map_idx,
                            global_start: a,
                            global_end: b,
                            first_offset: first,
                            bytes,
                        });
                    }
                    if rows != store.hdr.record_count as usize {
                        return Err(format!(
                            "投影覆盖不完整: header={}, 实读={rows}",
                            store.hdr.record_count
                        ));
                    }
                }
            }
            map_offset += group.stores.len();
        }
        Ok(Some(FactorBatchRaw {
            start,
            end,
            segments,
        }))
    }

    /// 消费端各自在 io_gate 外分配单列输出矩阵并完成散射（多核并行且保持本线程 NUMA 局部性）。
    pub fn scatter_factor_from_raw_batch(
        &self,
        raw: &FactorBatchRaw,
        col_idx: usize,
        dates: &[i32],
        stocks: &[String],
        maps: &[(Vec<usize>, Vec<usize>)],
    ) -> Result<ndarray::Array2<f32>, String> {
        if col_idx < raw.start || col_idx >= raw.end {
            return Err(format!(
                "col_idx {col_idx} 不在批次区间 [{}, {}) 内",
                raw.start, raw.end
            ));
        }
        let nrows = dates.len();
        let ncols = stocks.len();
        let mut output = ndarray::Array2::from_elem((nrows, ncols), f32::NAN);
        let out_slice = output
            .as_slice_memory_order_mut()
            .ok_or("输出矩阵内存布局非连续")?;
        let mut dec_scratch = Vec::new();
        for s in &raw.segments {
            if col_idx < s.global_start || col_idx >= s.global_end {
                continue;
            }
            let group = &self.groups[s.group_idx];
            let store = &group.stores[s.store_idx];
            let seg = &store.proj_segments[s.seg_idx];
            let (ds, cs) = seg.row_order()?;
            let (dm, cm) = maps
                .get(s.map_idx)
                .ok_or("scatter_maps 数量与 store 分片数不一致")?;
            let local_col = col_idx - group.factor_offset;
            let (off, len) = seg.meta.val_index[local_col];
            let rel = (off - s.first_offset) as usize;
            let len_usize = len as usize;
            let col_bytes = s
                .bytes
                .get(rel..rel + len_usize)
                .ok_or("投影列切片越界")?;
            let col_raw = crate::factor_store_segments::decode_f32_column_bytes(
                seg.meta.ver,
                col_bytes,
                ds.len(),
                &mut dec_scratch,
            )?;
            for (i, v) in col_raw.chunks_exact(4).enumerate() {
                let r = *dm.get(ds[i] as usize).ok_or("日期 id 越界")?;
                let c = *cm.get(cs[i] as usize).ok_or("股票 id 越界")?;
                if r < nrows && c < ncols {
                    let x = f32::from_le_bytes(v.try_into().unwrap());
                    out_slice[r * ncols + c] = if x.is_finite() { x } else { f32::NAN };
                }
            }
        }
        Ok(output)
    }

    pub fn read_factors_batch_v7(
        &self,
        start: usize,
        end: usize,
        dates: &[i32],
        stocks: &[String],
    ) -> Result<Vec<ndarray::Array2<f32>>, String> {
        self.read_factors_batch_v7_fast(
            start,
            end,
            dates,
            stocks,
            &self.precompute_scatter_maps(dates, stocks),
        )
    }
    /// Each group has its own local columns; contiguous reads never cross group files.
    pub fn read_factors_batch_v7_fast(
        &self,
        start: usize,
        end: usize,
        dates: &[i32],
        stocks: &[String],
        maps: &[(Vec<usize>, Vec<usize>)],
    ) -> Result<Vec<ndarray::Array2<f32>>, String> {
        if start > end || end > self.factor_names.len() {
            return Err("因子区间越界".into());
        }
        if start == end {
            return Ok(Vec::new());
        }
        if let Some(raw) = self.try_read_factors_raw_batch(start, end)? {
            return (start..end)
                .into_par_iter()
                .map(|col| self.scatter_factor_from_raw_batch(&raw, col, dates, stocks, maps))
                .collect();
        }
        let mut outputs: Vec<_> = (start..end)
            .map(|_| ndarray::Array2::from_elem((dates.len(), stocks.len()), f32::NAN))
            .collect();
        let _io_permit = self.io_gate.acquire()?;
        let mut map_offset = 0;
        for group in &self.groups {
            let a = start.max(group.factor_offset);
            let b = end.min(group.factor_offset + group.factor_count);
            if a < b {
                for (si, store) in group.stores.iter().enumerate() {
                    let (dm, cm) = maps.get(map_offset + si).ok_or("scatter map 缺失")?;
                    store.read_factors_into_fast(
                        a - group.factor_offset,
                        b - group.factor_offset,
                        dm,
                        cm,
                        &mut outputs[a - start..b - start],
                    )?;
                }
            }
            map_offset += group.stores.len();
        }
        Ok(outputs)
    }

    /// 返回记录总数（所有 group 所有分片 record_count 之和）
    pub fn record_count(&self) -> u64 {
        self.groups
            .iter()
            .flat_map(|g| g.stores.iter())
            .map(|s| s.hdr.record_count)
            .sum()
    }

    /// 返回模板轴：跨 group 跨分片去重排序后的 dates（i32）和 stocks（裸代码，无交易所后缀）。
    /// 供 Python 侧推断回测模板，替代 v4 的 pandas 读 parquet。
    pub fn template_axes(&self) -> (Vec<i32>, Vec<String>) {
        let mut dates: Vec<i32> = Vec::new();
        let mut stocks: Vec<String> = Vec::new();
        for group in &self.groups {
            for store in &group.stores {
                dates.extend(store.dict.dates.iter().map(|&d| d as i32));
                stocks.extend(store.dict.codes.iter().cloned());
            }
        }
        dates.sort_unstable();
        dates.dedup();
        stocks.sort();
        stocks.dedup();
        (dates, stocks)
    }
}

// ============================ PyO3 导出 ============================

/// 目录里已经有旧 colblk / 分片 / 投影 / 组合布局时返回 true。
///
/// 用途：`direct_write` 默认自动打开时，遇到这种老库必须沿用原格式，不能自动换直写——
/// 直写 writer 见到这些文件会拒绝写入（“需要新的直接段目录，发现不兼容文件”），
/// 但对已经有数据的库来说，报错不该是默认行为的后果。
pub fn has_legacy_colblk_layout(store_dir: &str) -> bool {
    let dir = std::path::Path::new(store_dir);
    [
        "factors.colblk",
        "factors.idx",
        "factors.proj",
        "shards.layout.json",
        "shard_0",
        "factor_groups.json",
    ]
    .iter()
    .any(|name| dir.join(name).exists())
}

/// 创建/打开列式因子存储写入器（Python 侧主要供测试用；正式流程由 run_factor_pipeline 内部调用）
#[pyfunction]
#[pyo3(signature = (store_dir, factor_names))]
pub fn factor_store_v5_open(store_dir: String, factor_names: Vec<String>) -> PyResult<()> {
    let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false).map_err(pyerr)?;
    // 仅打开，不写数据。返回前 flush 确保文件落盘（V6：dates/codes 在 dates.bin/codes.bin，此处仅刷 idx 骨架）
    writer
        .dict
        .write_idx_skeleton(&writer.idx_path, 0)
        .map_err(pyerr)?;
    Ok(())
}

/// 查询列式存储的元信息（因子名、记录数、是否已投影、group 布局）
#[pyfunction]
pub fn factor_store_v5_info(store_dir: String) -> PyResult<PyObject> {
    use pyo3::types::PyDict;
    Python::with_gil(|py| {
        let reader = FactorStoreReader::open(&store_dir).map_err(pyerr)?;
        let dict = PyDict::new(py);
        dict.set_item("record_count", reader.record_count())?;
        dict.set_item(
            "storage_kind",
            if reader.storage_profile.network {
                "nas"
            } else if reader.storage_profile.btrfs {
                "local_btrfs"
            } else {
                "local"
            },
        )?;
        dict.set_item("factor_count", reader.factor_names().len())?;
        dict.set_item("is_projected", reader.is_projected())?;
        let direct_stores = reader.groups.iter().flat_map(|g| &g.stores)
            .filter(|s| s.direct_segments).count();
        let total_stores = reader.groups.iter().map(|g| g.stores.len()).sum::<usize>();
        dict.set_item("storage_layout", if direct_stores == 0 {
            "colblk"
        } else if direct_stores == total_stores {
            "direct_segments"
        } else {
            "mixed_groups"
        })?;
        dict.set_item("direct_segment_count", reader.groups.iter().flat_map(|g| &g.stores)
            .filter(|s| s.direct_segments).map(|s| s.proj_segments.len()).sum::<usize>())?;
        // 增量投影观测：delta 段数量（0 = 纯 base；>0 = base + 增量 delta）
        dict.set_item("proj_deltas", reader.delta_count())?;
        dict.set_item("factor_names", reader.factor_names().to_vec())?;
        let groups = PyDict::new(py);
        for (name, dir, offset, count) in reader.group_layout() {
            let g = PyDict::new(py);
            g.set_item("dir", dir)?;
            g.set_item("factor_offset", offset)?;
            g.set_item("factor_count", count)?;
            groups.set_item(name, g)?;
        }
        dict.set_item("groups", groups)?;
        Ok(dict.into())
    })
}

/// 把一个已完成投影的独立 store 注册为组合 store 的一个 group。
///
/// 用于把补充因子与初版因子放进同一个系列目录：
///   factor_store_<series>/                      # 系列根目录（初版 store 可能就在这里或 base group）
///   ├── factor_groups.json                      # 本函数写入的组合清单
///   ├── shard_0..7/...                          # group "." 初版因子
///   └── supplement_<comment_id>/shard_0..7/...  # group 补充因子
///
/// 写入 manifest 后立刻用 FactorStoreReader::open 做全量校验：
/// 任一 group 打不开、因子名重复、投影缺失都会报错，不会产生静默坏清单。
#[pyfunction]
#[pyo3(signature = (store_dir, group_name, group_dir))]
pub fn factor_store_v5_register_group(
    store_dir: String,
    group_name: String,
    group_dir: String,
) -> PyResult<PyObject> {
    use pyo3::types::PyDict;

    let root = PathBuf::from(&store_dir);
    std::fs::create_dir_all(&root)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("创建 store_dir 失败: {e}")))?;

    let name = group_name.trim();
    if name.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "group_name 不能为空",
        ));
    }
    let rel = Path::new(&group_dir);
    if rel.as_os_str().is_empty()
        || rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "group_dir 必须是 store_dir 下的相对路径（不能为空/绝对路径/含 ..）: {group_dir}"
        )));
    }
    let full_group_dir = root.join(rel);
    if !full_group_dir.exists() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "group_dir 不存在: {}",
            full_group_dir.display()
        )));
    }
    // 先打开 group 自身（校验 factor names / 分片一致），再写 manifest。
    let group_stores = FactorStoreReader::open_group_stores(&full_group_dir).map_err(pyerr)?;
    if !group_stores.iter().all(|s| s.is_projected()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "group {} 尚未投影，禁止注册进组合 store（先 finish_and_project）",
            group_dir
        )));
    }

    let manifest_path = root.join("factor_groups.json");

    // 模板轴一致性：补充 group 的 dates/stocks 必须与已有组合完全一致，
    // 防止日期漏算、股票模板漂移后“全量重跑看似成功但模板悄悄变化”。
    let existing_axes = if manifest_path.exists()
        || root.join("shard_0").join("factors.idx").exists()
        || root.join("factors.idx").exists()
        || root.join(SEGMENT_MANIFEST_NAME).try_exists().map_err(pyerr)?
    {
        Some(
            FactorStoreReader::open(&store_dir)
                .map_err(pyerr)?
                .template_axes(),
        )
    } else {
        None
    };
    if let Some((existing_dates, existing_stocks)) = existing_axes {
        let mut group_dates: Vec<i32> = group_stores
            .iter()
            .flat_map(|s| s.dict.dates.iter().map(|&d| d as i32))
            .collect();
        let mut group_stocks: Vec<String> = group_stores
            .iter()
            .flat_map(|s| s.dict.codes.iter().cloned())
            .collect();
        group_dates.sort_unstable();
        group_dates.dedup();
        group_stocks.sort();
        group_stocks.dedup();
        if group_dates != existing_dates || group_stocks != existing_stocks {
            let missing_dates = existing_dates
                .iter()
                .filter(|d| !group_dates.contains(d))
                .take(10)
                .copied()
                .collect::<Vec<_>>();
            let extra_dates = group_dates
                .iter()
                .filter(|d| !existing_dates.contains(d))
                .take(10)
                .copied()
                .collect::<Vec<_>>();
            let missing_stocks = existing_stocks
                .iter()
                .filter(|s| !group_stocks.contains(s))
                .take(10)
                .cloned()
                .collect::<Vec<_>>();
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "补充 group 模板轴与已有组合不一致: 已有 dates={} stocks={}, group dates={} stocks={}; 缺日期示例 {:?}, 多日期示例 {:?}, 缺股票示例 {:?}",
                existing_dates.len(),
                existing_stocks.len(),
                group_dates.len(),
                group_stocks.len(),
                missing_dates,
                extra_dates,
                missing_stocks,
            )));
        }
    }
    let old_manifest: Option<String> = if manifest_path.exists() {
        Some(
            std::fs::read_to_string(&manifest_path)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?,
        )
    } else {
        None
    };

    let mut entries: Vec<FactorStoreGroupEntry> = if let Some(ref old) = old_manifest {
        let manifest: FactorStoreGroupManifest = serde_json::from_str(old).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("解析旧 factor_groups.json 失败: {e}"))
        })?;
        if manifest.version != default_factor_group_manifest_version() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "旧 factor_groups.json 版本 {} 不受支持",
                manifest.version
            )));
        }
        manifest.groups
    } else if root.join("shard_0").join("factors.idx").exists()
        || root.join("factors.idx").exists()
        || root.join(SEGMENT_MANIFEST_NAME).try_exists().map_err(pyerr)?
    {
        vec![FactorStoreGroupEntry {
            name: "base".to_string(),
            dir: ".".to_string(),
        }]
    } else {
        Vec::new()
    };

    // 同一 dir 重复注册 → 更新 name；同一 name 但不同 dir → 报错（避免信息漂移）。
    let mut found = false;
    for entry in &mut entries {
        if entry.dir == group_dir {
            entry.name = name.to_string();
            found = true;
        } else if entry.name == name {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "group_name {name} 已被 group_dir {} 使用",
                entry.dir
            )));
        }
    }
    if !found {
        entries.push(FactorStoreGroupEntry {
            name: name.to_string(),
            dir: group_dir.clone(),
        });
    }

    let manifest = FactorStoreGroupManifest {
        version: default_factor_group_manifest_version(),
        groups: entries,
    };
    let new_text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let tmp_path = manifest_path.with_extension("json.tmp");
    std::fs::write(&tmp_path, new_text.as_bytes())
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

    if let Err(e) = (|| -> Result<(), String> {
        publish(&tmp_path, &manifest_path)?;
        FactorStoreReader::open(&store_dir).map(|_| ())
    })() {
        // Recovery errors are reported too; never claim a failed rollback succeeded.
        let rollback = if let Some(ref old) = old_manifest {
            atomic_write(&manifest_path, old.as_bytes())
        } else {
            match std::fs::remove_file(&manifest_path) {
                Ok(()) => sync_dir(&root),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(e.to_string()),
            }
        };
        let recovery = rollback
            .err()
            .map(|e| format!("；回滚保存失败: {e}"))
            .unwrap_or_default();
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "注册 group 后组合 store 校验失败: {e}{recovery}"
        )));
    }

    let reader = FactorStoreReader::open(&store_dir).map_err(pyerr)?;
    Python::with_gil(|py| {
        let dict = PyDict::new(py);
        dict.set_item("factor_count", reader.factor_names().len())?;
        dict.set_item("is_projected", reader.is_projected())?;
        dict.set_item("factor_names", reader.factor_names().to_vec())?;
        dict.set_item("group_names", reader.group_names())?;
        Ok(dict.into())
    })
}

/// 把压缩 chunk 的 colblk 转换为不压缩格式（就地转换，原地重写文件）。
/// 压缩比仅 1.15× 但解压 55min/遍，不压缩后 Reader 可直接 mmap 随机读。
/// 转换过程：遍历所有压缩 chunk → 解压 → 重新写为 compressed_size=0 的不压缩 chunk。
#[pyfunction]
pub fn factor_store_v5_decompress_inplace(store_dir: String) -> PyResult<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    if std::path::Path::new(&store_dir)
        .join("factor_groups.json")
        .exists()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "组合 store 根目录不支持 decompress_inplace；请对每个 group 子目录单独执行",
        ));
    }
    let colblk_path = std::path::Path::new(&store_dir).join("factors.colblk");
    let tmp_path = std::path::Path::new(&store_dir).join("factors.colblk.new");

    // 读 header
    let mut src = File::open(&colblk_path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let mut hdr = [0u8; 64];
    src.read_exact(&mut hdr)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let header = parse_colblk_header(&hdr).map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;

    // 创建新文件，复制 header（保持 record_count/factor_count 等，chunk_count 不变）
    let mut dst = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    dst.write_all(&hdr)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;

    // 遍历所有 chunk，解压后写为不压缩
    let mut offset = 64u64;
    let scan_end = if header.projected_offset > 0 {
        header.projected_offset
    } else {
        std::fs::metadata(&colblk_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?
            .len()
    };
    let mut processed = 0u64;
    while offset + 8 <= scan_end {
        src.seek(SeekFrom::Start(offset))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let mut chunk_hdr = [0u8; 8];
        if src.read_exact(&mut chunk_hdr).is_err() {
            break;
        }
        let csz = u32::from_le_bytes(chunk_hdr[0..4].try_into().unwrap());
        let nib = u32::from_le_bytes(chunk_hdr[4..8].try_into().unwrap());

        if csz == 0 {
            // 已不压缩，直接复制
            let body_size = nib as usize * (36 + header.factor_count * 4);
            let mut body = vec![0u8; body_size];
            src.read_exact(&mut body)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            dst.write_all(&0u32.to_le_bytes())
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            dst.write_all(&nib.to_le_bytes())
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            dst.write_all(&body)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            offset += 8 + body_size as u64;
        } else {
            // 压缩，解压后写不压缩
            let mut cdata = vec![0u8; csz as usize];
            src.read_exact(&mut cdata)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            let body = zstd::decode_all(&cdata[..])
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("解压失败: {e}")))?;
            dst.write_all(&0u32.to_le_bytes())
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            dst.write_all(&nib.to_le_bytes())
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            dst.write_all(&body)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            offset += 8 + csz as u64;
        }
        processed += 1;
        if processed % 10000 == 0 {
            println!("已转换 {} chunks...", processed);
        }
    }
    dst.flush()
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    drop(dst);
    drop(src);

    // 替换原文件
    let backup = colblk_path.with_extension("bak");
    std::fs::rename(&colblk_path, &backup)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    std::fs::rename(&tmp_path, &colblk_path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let _ = std::fs::remove_file(&backup);
    println!("✅ 转换完成，{} chunks 已转为不压缩格式", processed);
    Ok(())
}

/// V7 并行投影（pyfunction 入口，支持 sharded 布局）
#[pyfunction]
#[pyo3(signature = (store_dir, n_jobs=80))]
pub fn factor_store_v5_project_v7(store_dir: String, n_jobs: usize) -> PyResult<()> {
    let store_path = std::path::Path::new(&store_dir);
    if store_path.join("factor_groups.json").exists() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "组合 store 根目录不支持直接 project_v7；补充 group 计算完成后已自动投影，             如需重投影请对每个 group 子目录单独执行 factor_store_v5_project_v7",
        ));
    }
    // 检测 sharded 布局：如果有 shard_0 子目录，从 shard_0 读因子名
    let factor_names: Vec<String> = if store_path.join("shard_0").join("factors.idx").exists() {
        // sharded：从 shard_0 读 idx
        let shard0 = store_path.join("shard_0");
        let (dict, _) = FactorDict::read_idx(&shard0).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("读取 shard_0 idx 失败: {}", e))
        })?;
        dict.factor_names
    } else {
        // 扁平布局：从顶层读 idx
        let (dict, _) = FactorDict::read_idx(store_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("读取 idx 失败: {}", e)))?;
        dict.factor_names
    };
    let ss = ShardedBackupSink::new_colblk_sharded(&store_dir, &factor_names, 8, false)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("打开存储失败: {}", e)))?;
    ss.finish_and_project_v7(n_jobs)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("投影失败: {}", e)))?;
    Ok(())
}

/// 对已有 colblk 存储做**增量投影**（不重新计算、不重写已有 base 投影）。
///
/// 适用场景：store 已投影，之后又追加了若干天的新 chunk（例如把因子区间从 2016-2025
/// 扩到 2015-2026），只想把"新行"投影出来，而不想整片重投影（全量投影的 I/O ≈ 2× store 体积）。
///
/// 行为：每个分片只读"已投影到的位置之后的 chunk"，写成 `factors.proj.delta.<end>`；`factors.proj`
/// 一个字节都不动。读取端（回测/导出）自动按 base → delta 顺序拼接，无需改调用方。
/// 无新行时是幂等的空操作。
#[pyfunction]
#[pyo3(signature = (store_dir, n_jobs=0))]
pub fn factor_store_v5_project_incremental(store_dir: String, n_jobs: usize) -> PyResult<()> {
    let store_path = std::path::Path::new(&store_dir);
    if store_path.join("factor_groups.json").exists() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "组合 store 根目录不支持直接增量投影；请对每个 group 子目录单独执行",
        ));
    }
    let factor_names: Vec<String> = if store_path.join("shard_0").join("factors.idx").exists() {
        let shard0 = store_path.join("shard_0");
        let (dict, _) = FactorDict::read_idx(&shard0).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("读取 shard_0 idx 失败: {}", e))
        })?;
        dict.factor_names
    } else {
        let (dict, _) = FactorDict::read_idx(store_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("读取 idx 失败: {}", e)))?;
        dict.factor_names
    };
    let ss = ShardedBackupSink::new_colblk_sharded(&store_dir, &factor_names, 8, true)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("打开存储失败: {}", e)))?;
    ss.finish_and_project(n_jobs)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("增量投影失败: {}", e)))?;
    Ok(())
}

/// 对已有 colblk 存储触发投影（不重新计算）。
/// 用于计算已完成但投影失败/中断的场景。流式投影，内存可控。
#[pyfunction]
#[pyo3(signature = (store_dir, n_jobs=0))]
pub fn factor_store_v5_project_only(store_dir: String, n_jobs: usize) -> PyResult<()> {
    let store_path = std::path::Path::new(&store_dir);
    if store_path.join("factor_groups.json").exists() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "组合 store 根目录不支持直接 project_only；请对每个 group 子目录单独执行",
        ));
    }
    // 检测 sharded 布局：从 shard_0 读因子名
    let factor_names: Vec<String> = if store_path.join("shard_0").join("factors.idx").exists() {
        let shard0 = store_path.join("shard_0");
        let (dict, _) = FactorDict::read_idx(&shard0).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("读取 shard_0 idx 失败: {}", e))
        })?;
        dict.factor_names
    } else {
        let (dict, _) = FactorDict::read_idx(store_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("读取 idx 失败: {}", e)))?;
        dict.factor_names
    };
    let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("打开存储失败: {}", e)))?;
    if writer.is_projected() {
        return Ok(());
    }
    writer
        .finish_and_project(n_jobs)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("投影失败: {}", e)))?;
    Ok(())
}

/// 冒烟测试（验证 NOCOW factors.proj 端到端）：在 test_dir 创建小 store，
/// 写 n_rows×n_cols 数据 → 投影 → 读回校验。返回 (factors.proj 是否存在, 是否已投影, 读回非NaN单元格数)。
/// 用于 /hdd btrfs 上验证 NOCOW 生效、factors.proj 生成、读回一致；extent 数由外部 filefrag 检查。
#[pyfunction]
pub fn factor_store_v5_smoke_proj(
    test_dir: String,
    n_rows: usize,
    n_cols: usize,
) -> PyResult<(bool, bool, usize)> {
    use crate::backup_reader::TaskResult;
    let names: Vec<String> = (0..n_cols).map(|i| format!("f{i}")).collect();
    // 造数据：行 r → date=20230101+r/50, code=format(r%200), 因子 c 值 = r*0.001 + c（便于校验）
    let results: Vec<TaskResult> = (0..n_rows)
        .map(|r| TaskResult {
            date: 2_023_0101 + (r as i64) / 50,
            code: format!("{:06}", r % 200),
            timestamp: 0,
            facs: (0..n_cols).map(|c| r as f32 * 0.001 + c as f32).collect(),
        })
        .collect();
    let mut w = FactorStoreWriter::open(&test_dir, &names, false).map_err(pyerr)?;
    for chunk in results.chunks(1000) {
        w.append_batch(chunk).map_err(pyerr)?;
    }
    w.finish_and_project(2).map_err(pyerr)?;

    let proj_exists = std::path::Path::new(&test_dir)
        .join("factors.proj")
        .exists();
    let reader = FactorStoreReader::open(&test_dir).map_err(pyerr)?;
    let projected = reader.is_projected();
    // 读回校验：因子 0 的矩阵非 NaN 单元格数（应 = 有效 (date,code) 数，即 n_rows 去重后）
    let (dates, stocks) = reader.template_axes();
    let m = reader
        .read_factor_to_matrix(0, &dates, &stocks)
        .map_err(pyerr)?;
    let non_nan = m.iter().filter(|v| v.is_finite()).count();
    Ok((proj_exists, projected, non_nan))
}

/// 一致性验证：对比 v5 投影区读取（read_factor_to_matrix）与 v6 在线转置（read_factors_batch_to_matrices）。
/// 对 col_idx_batch 内每个因子逐元素比较，返回最大绝对误差（NaN==NaN 视为相等）。用于验证 v6 转置正确。
#[pyfunction]
pub fn factor_store_v5_verify_online(
    store_dir: String,
    col_idx_batch: Vec<usize>,
    dates: Vec<i32>,
    stocks: Vec<String>,
) -> PyResult<f64> {
    let reader = crate::factor_store_v5::FactorStoreReader::open(&store_dir).map_err(pyerr)?;
    let v6 = reader
        .read_factors_batch_to_matrices(&col_idx_batch, &dates, &stocks)
        .map_err(pyerr)?;
    let mut max_diff: f64 = 0.0;
    for (bi, &col_idx) in col_idx_batch.iter().enumerate() {
        let v5 = reader
            .read_factor_to_matrix(col_idx, &dates, &stocks)
            .map_err(pyerr)?;
        let v6m = &v6[bi];
        for r in 0..v5.nrows() {
            for c in 0..v5.ncols() {
                let a = v5[[r, c]];
                let b = v6m[[r, c]];
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                let d = (a as f64 - b as f64).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
    }
    Ok(max_diff)
}

/// 读取第 col_idx 个因子为扁平数组（date_id[], code_id[], factor[]），供测试/调试
///
/// 读盘与展平整段放进 `allow_threads`：这段是纯 Rust 工作，不需要 GIL。
/// 2026-11-13 实测（sandbox_tlq_par/probe_parallel.py，/hdd 上每因子约 80 MB 的 store）：
/// 旧实现整段持有 GIL，8 线程并行读 8 个因子只有 1.03x；在 page cache 命中的情况下
/// 反而 0.73x，纯粹是 GIL 争抢的开销。释放之后 Python 侧线程池才可能真正重叠 IO 等待，
/// 这也是 tlq_gate 并行化能从 1.33x 继续往上走的前提。
#[pyfunction]
pub fn factor_store_v5_read_factor(store_dir: String, col_idx: usize) -> PyResult<PyObject> {
    use numpy::PyArray1;
    use pyo3::types::PyDict;

    /// allow_threads 的闭包返回值必须 Send，PyErr 不是，所以先在纯 Rust 侧用 String 承载错误。
    /// 用枚举区分两类错误，保持与旧实现一致的 Python 异常类型（越界 ValueError / 读失败 IOError）。
    enum ReadFactorError {
        OutOfRange(String),
        Io(String),
    }

    Python::with_gil(|py| {
        let (dates, codes, factors) = py
            .allow_threads(|| -> Result<(Vec<u32>, Vec<u32>, Vec<f32>), ReadFactorError> {
                let reader =
                    FactorStoreReader::open(&store_dir).map_err(ReadFactorError::Io)?;
                let n_factors = reader.factor_names().len();
                if col_idx >= n_factors {
                    return Err(ReadFactorError::OutOfRange(format!(
                        "col_idx {col_idx} 超出范围（共 {n_factors} 个因子）"
                    )));
                }
                // 用空模板走投影区读取原始三元组
                // 这里直接读投影段得到 (date_id, code_id, value)
                // 支持未投影：走 read_factor_to_matrix 的回退路径
                let tmpl = reader.template_axes();
                let dates_i32: Vec<i32> = tmpl.0;
                let stocks: Vec<String> = tmpl.1;
                // 用 read_factor_to_matrix 读取（支持投影和未投影回退）
                let matrix = reader
                    .read_factor_to_matrix(col_idx, &dates_i32, &stocks)
                    .map_err(ReadFactorError::Io)?;
                // 展平矩阵为 (date_id, code_id, factor) 三元组
                let mut dates = Vec::new();
                let mut codes = Vec::new();
                let mut factors = Vec::new();
                for (di, _) in dates_i32.iter().enumerate() {
                    for (ci, _) in stocks.iter().enumerate() {
                        let v = matrix[[di, ci]];
                        if v.is_finite() {
                            dates.push(di as u32);
                            codes.push(ci as u32);
                            factors.push(v);
                        }
                    }
                }
                Ok((dates, codes, factors))
            })
            .map_err(|err| match err {
                ReadFactorError::OutOfRange(msg) => pyo3::exceptions::PyValueError::new_err(msg),
                ReadFactorError::Io(msg) => pyo3::exceptions::PyIOError::new_err(msg),
            })?;
        let dict = PyDict::new(py);
        dict.set_item("date_id", PyArray1::from_vec(py, dates))?;
        dict.set_item("code_id", PyArray1::from_vec(py, codes))?;
        dict.set_item("factor", PyArray1::from_vec(py, factors))?;
        Ok(dict.into())
    })
}

/// 单次打开 FactorStoreReader，批量合并连读多列因子并按给定 (dates, stocks) 散射为稠密 f32 矩阵列表。
/// 彻底消除 Python 循环调用 `factor_store_v5_read_factor` 导致的数百次重开库与 `Too many open files`。
#[pyfunction]
#[pyo3(signature = (store_dir, col_indices, dates, stocks))]
pub fn factor_store_v5_read_factors_batch_matrix<'py>(
    py: Python<'py>,
    store_dir: String,
    col_indices: Vec<usize>,
    dates: Vec<i32>,
    stocks: Vec<String>,
) -> PyResult<Vec<&'py numpy::PyArray2<f32>>> {
    use numpy::IntoPyArray;

    enum BatchReadErr {
        OutOfRange(String),
        Io(String),
    }

    if col_indices.is_empty() {
        return Ok(Vec::new());
    }

    let matrices = py
        .allow_threads(|| -> Result<Vec<ndarray::Array2<f32>>, BatchReadErr> {
            let reader = FactorStoreReader::open(&store_dir).map_err(BatchReadErr::Io)?;
            let n_factors = reader.factor_names().len();
            for &idx in &col_indices {
                if idx >= n_factors {
                    return Err(BatchReadErr::OutOfRange(format!(
                        "col_idx {idx} 超出范围（共 {n_factors} 个因子）"
                    )));
                }
            }
            reader
                .read_factors_batch_to_matrices(&col_indices, &dates, &stocks)
                .map_err(BatchReadErr::Io)
        })
        .map_err(|err| match err {
            BatchReadErr::OutOfRange(msg) => pyo3::exceptions::PyValueError::new_err(msg),
            BatchReadErr::Io(msg) => pyo3::exceptions::PyIOError::new_err(msg),
        })?;

    Ok(matrices
        .into_iter()
        .map(|m| m.into_pyarray(py))
        .collect())
}

/// 把 src store 中的指定因子子集复制成新的独立 store（含投影）。
///
/// 用途（补充因子 accepted group）：评估 store 保留整批因子，判定结束后把
/// "值得补充"的因子复制进 accepted 目录，该目录因子名单与正式代码产出完全一致，
/// 之后可作为正式 group 注册进组合 store 并支持增量更新。
///
/// 校验：src 必须是 group 子目录（不能是组合 store 根）；请求的因子名必须全部存在
/// （缺失直接报错，不静默漏复制）；dst 必须不存在或为空目录（拒绝覆盖）；
/// dst 不得已被所在组合 manifest 引用（防止与已注册 group 冲突）。
///
/// 写入语义：
/// - 原子交付：先写 {dst_dir}.tmp_copy 临时目录，成功后 rename 到 dst_dir，
///   中途失败自动清理临时目录，dst 不会留下残片（重试无需手动清理）。
/// - 稀疏写入：只写 src 中"至少一个因子有限值"的 (date, code) 格点，
///   dst 记录数 = src 有效格点集，不会按模板轴全叉积膨胀；
///   全部因子都缺失的格点不产生记录（读取矩阵语义与 src 完全一致：NaN = 缺失）。
/// 内存：一次性读入全部子集因子的稠密矩阵（dates×stocks×N×4B），
/// 适合 N ≤ 数十个因子；N 大时内存占用高。
#[pyfunction]
#[pyo3(signature = (src_dir, dst_dir, factor_names))]
pub fn factor_store_v5_copy_subset(
    src_dir: String,
    dst_dir: String,
    factor_names: Vec<String>,
) -> PyResult<PyObject> {
    if std::path::Path::new(&src_dir)
        .join("factor_groups.json")
        .exists()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "factor_store_v5_copy_subset 不支持组合 store 根目录（存在 factor_groups.json），请指向 group 子目录",
        ));
    }
    if factor_names.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "factor_names 不能为空",
        ));
    }
    let dst_path = PathBuf::from(&dst_dir);
    if dst_path.exists()
        && dst_path
            .read_dir()
            .map(|mut it| it.next().is_some())
            .unwrap_or(true)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "dst_dir 已存在且非空，拒绝覆盖: {dst_dir}"
        )));
    }
    // dst 不得已被所在组合 manifest 引用（防止覆盖已注册 group 的布局约定）。
    if let (Some(parent), Some(dst_name)) = (dst_path.parent(), dst_path.file_name()) {
        let manifest = parent.join("factor_groups.json");
        if manifest.exists() {
            let text = std::fs::read_to_string(&manifest)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            let parsed: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("解析组合 manifest 失败: {e}"))
            })?;
            if let Some(groups) = parsed.get("groups").and_then(|g| g.as_array()) {
                let dst_name = dst_name.to_string_lossy();
                for g in groups {
                    if g.get("dir").and_then(|d| d.as_str()) == Some(dst_name.as_ref()) {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "dst_dir {dst_dir} 已被组合 manifest 注册，拒绝覆盖"
                        )));
                    }
                }
            }
        }
    }

    // 名字校验（保持 ValueError 语义供 Python 侧断言）
    {
        let reader = FactorStoreReader::open(&src_dir).map_err(pyerr)?;
        let name_to_idx: HashMap<&str, usize> = reader
            .factor_names()
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let missing: Vec<&String> = factor_names
            .iter()
            .filter(|n| !name_to_idx.contains_key(n.as_str()))
            .collect();
        if !missing.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "factor_store_v5_copy_subset: {} 个请求因子不在 src store 中，前 20 个: {:?}",
                missing.len(),
                missing.iter().take(20).collect::<Vec<_>>()
            )));
        }
    }

    // 原子交付：写临时目录，成功后 rename。中途失败清理临时目录，dst 不留残片。
    let tmp_dir = format!("{dst_dir}.tmp_copy");
    let tmp_path = PathBuf::from(&tmp_dir);
    if tmp_path.exists() {
        std::fs::remove_dir_all(&tmp_path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("清理旧临时目录失败: {e}"))
        })?;
    }
    if let Err(e) = copy_subset_write(&src_dir, &tmp_dir, &factor_names) {
        let _ = std::fs::remove_dir_all(&tmp_path);
        return Err(pyerr(format!(
            "factor_store_v5_copy_subset 写入失败（临时目录已清理）: {e}"
        )));
    }
    std::fs::rename(&tmp_path, &dst_path).map_err(|e| {
        let _ = std::fs::remove_dir_all(&tmp_path);
        pyo3::exceptions::PyIOError::new_err(format!("rename 临时目录失败: {e}"))
    })?;

    let reader2 = FactorStoreReader::open(&dst_dir).map_err(pyerr)?;
    Python::with_gil(|py| {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("factor_count", reader2.factor_names().len())?;
        dict.set_item("is_projected", reader2.is_projected())?;
        dict.set_item("factor_names", reader2.factor_names().to_vec())?;
        Ok(dict.into())
    })
}

/// copy_subset 的写盘核心（供 pyfunction 包装与单元测试复用）。
/// 前提（调用方已校验）：factor_names 非空且全部存在于 src；dst 目录可安全重建。
/// 写入语义：
/// - 稀疏写入：只写至少一个因子有限值的 (date, code) 格点；
/// - 模板轴继承：src 中全 NaN 的日期/股票补全 NaN 占位行（读矩阵语义不变），
///   保证 dst 的 dates/codes 字典与 src 完全一致（register_group 的轴校验依赖它）。
pub fn copy_subset_write(
    src_dir: &str,
    dst_dir: &str,
    factor_names: &[String],
) -> Result<(), String> {
    let reader = FactorStoreReader::open(src_dir)?;
    let name_to_idx: HashMap<&str, usize> = reader
        .factor_names()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut col_indices: Vec<usize> = Vec::with_capacity(factor_names.len());
    for name in factor_names {
        let idx = *name_to_idx
            .get(name.as_str())
            .ok_or_else(|| format!("因子 {name} 不在 src store 中"))?;
        col_indices.push(idx);
    }
    let (dates, stocks_bare) = reader.template_axes();
    if dates.is_empty() || stocks_bare.is_empty() {
        return Err("src 模板轴为空，无法复制".to_string());
    }

    // 逐因子读稠密矩阵（NaN = 缺失）
    let mut matrices: Vec<ndarray::Array2<f32>> = Vec::with_capacity(factor_names.len());
    for (name, idx) in factor_names.iter().zip(col_indices.iter()) {
        matrices.push(
            reader
                .read_factor_to_matrix(*idx, &dates, &stocks_bare)
                .map_err(|e| format!("读取因子 {name} 失败: {e}"))?,
        );
    }

    // 必须用**分片**布局写入：横截面 pipeline（ShardedBackupSink::new_colblk_sharded）
    // 只认 shard_* 子目录，若这里写扁平布局，后续对同一目录追加新日期会另建 shard_*，
    // 形成"扁平旧数据 + 分片新数据"并存，而读取端只认 shard_* → 旧数据静默消失。
    // （2026-09-14 事故：urgency_v1/supplement_urgency_ext_cluster_accepted 就是这样丢掉
    //   2,764 天历史的。）
    let writer =
        ShardedBackupSink::new_colblk_sharded(dst_dir, factor_names, STORE_N_SHARDS, false)?;
    let nan_facs = vec![f32::NAN; factor_names.len()];
    let mut written_dates: HashSet<i32> = HashSet::new();
    let mut written_codes: HashSet<String> = HashSet::new();
    // 稀疏写入：只写至少一个因子有限值的格点。
    for (di, &d) in dates.iter().enumerate() {
        let mut batch: Vec<TaskResult> = Vec::with_capacity(stocks_bare.len());
        for (si, code) in stocks_bare.iter().enumerate() {
            let mut facs: Vec<f32> = Vec::with_capacity(factor_names.len());
            let mut any_finite = false;
            for m in &matrices {
                let v = m[[di, si]];
                any_finite |= v.is_finite();
                facs.push(v);
            }
            if !any_finite {
                continue;
            }
            written_dates.insert(d);
            written_codes.insert(code.clone());
            batch.push(TaskResult {
                date: d as i64,
                code: code.clone(),
                timestamp: 0,
                facs,
            });
        }
        if !batch.is_empty() {
            writer.append_batch(&batch)?;
        }
    }
    // 模板轴继承：全 NaN 的股票/日期补占位行。
    // 1) 缺失股票：挂在任一已有日期上（anchor 日期随之进入字典）。
    let anchor_date: i32 = *written_dates
        .iter()
        .next()
        .or_else(|| dates.first())
        .ok_or("src 模板日期为空，无法复制")?;
    let mut missing_codes: Vec<TaskResult> = Vec::new();
    for code in &stocks_bare {
        if !written_codes.contains(code) {
            missing_codes.push(TaskResult {
                date: anchor_date as i64,
                code: code.clone(),
                timestamp: 0,
                facs: nan_facs.clone(),
            });
        }
    }
    if !missing_codes.is_empty() {
        written_dates.insert(anchor_date);
        writer.append_batch(&missing_codes)?;
    }
    // 2) 缺失日期：挂在任一已有股票上（stocks_bare[0] 经上一步必已在字典中）。
    let mut missing_dates: Vec<TaskResult> = Vec::new();
    for &d in &dates {
        if !written_dates.contains(&d) {
            missing_dates.push(TaskResult {
                date: d as i64,
                code: stocks_bare[0].clone(),
                timestamp: 0,
                facs: nan_facs.clone(),
            });
        }
    }
    if !missing_dates.is_empty() {
        writer.append_batch(&missing_dates)?;
    }
    writer.finish_and_project(0)?;
    Ok(())
}

/// 从 colblk 存储推断回测模板轴：返回去重排序的 dates（int 数组）和 stocks（带 .SZ/.SH 后缀）。
/// 供 design_whatever 的 tail_v5 替代 v4 的 pandas 读 parquet 推断模板。
#[pyfunction]
pub fn factor_store_v5_template(store_dir: String) -> PyResult<PyObject> {
    use numpy::PyArray1;
    use pyo3::types::PyDict;
    Python::with_gil(|py| {
        let reader = FactorStoreReader::open(&store_dir).map_err(pyerr)?;
        let (dates, stocks_bare) = reader.template_axes();
        // 给股票代码加交易所后缀（与 v4 parquet 导出的 add_exchange_suffix 一致）
        let stocks: Vec<String> = stocks_bare.iter().map(|c| add_exchange_suffix(c)).collect();
        let dict = PyDict::new(py);
        dict.set_item("dates", PyArray1::from_vec(py, dates))?;
        dict.set_item("stocks", stocks)?;
        Ok(dict.into())
    })
}

/// 给股票代码加交易所后缀（6/9 开头→.SH，0/3 开头→.SZ，8/4 开头→.BJ）。
/// 与 backup_column_cache::add_exchange_suffix 保持一致。
fn add_exchange_suffix(code: &str) -> String {
    if code.is_empty() {
        return code.to_string();
    }
    match code.chars().next() {
        Some('6') | Some('9') => format!("{code}.SH"),
        Some('8') | Some('4') => format!("{code}.BJ"),
        _ => format!("{code}.SZ"),
    }
}

/// 把 colblk 存储中指定因子（按因子名）批量导出为 parquet 文件。
/// 每个因子一个 parquet，schema = date(Date64) + 每个股票一列(Float32, PLAIN)，
/// 行序 = 模板日期序、列序 = 模板股票序（列名带 .SH/.SZ/.BJ 后缀），
/// 供 design_whatever 的 _read_factor_to_template 直接 read_parquet → set_index("date") → 对齐模板。
///
/// 与旧实现相比：共享一个 Reader（不每因子重开）+ 预计算 scatter maps + rayon 按因子并行
/// + Float32 连续内存构造（无列优先跨步访问）+ 关字典编码。
///
/// 供 design_whatever tail_v5 在候选筛选后导出入选因子给 fulltest/materialize。
#[pyfunction]
#[pyo3(signature = (store_dir, output_dir, factor_names, n_jobs=0))]
pub fn factor_store_v5_export_factors_parquet(
    store_dir: String,
    output_dir: String,
    factor_names: Vec<String>,
    n_jobs: usize,
) -> PyResult<usize> {
    use arrow::array::Date64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::basic::{Compression, Encoding};
    use parquet::file::properties::WriterProperties;
    use rayon::prelude::*;
    use std::sync::Arc as ArrowArc;

    let t_entry = std::time::Instant::now();

    // 只打开一次 store：所有因子共用同一个 Reader（pread 线程安全，与 tail_backtest_engine
    // 的共享用法一致），不再每因子重开一次（旧实现每因子重开 + 重建全部分片字典）。
    let reader = ArrowArc::new(FactorStoreReader::open(&store_dir).map_err(pyerr)?);

    // 建立因子名 → col_idx 映射
    let name_to_idx: std::collections::HashMap<&str, usize> = reader
        .factor_names()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();

    // 模板轴（dates/stocks），用带后缀的股票代码作为列名
    let (dates, stocks_bare) = reader.template_axes();
    let stock_cols: Vec<String> = stocks_bare.iter().map(|c| add_exchange_suffix(c)).collect();
    let n_cols = stocks_bare.len();

    // scatter maps 只算一次，所有因子/线程复用（数组索引替代逐行 HashMap 查找）
    let scatter_maps = ArrowArc::new(reader.precompute_scatter_maps(&dates, &stocks_bare));

    // date 列与 schema 对所有因子相同，只构建一次。
    // date 列用 Date64（毫秒时间戳），pandas 读后可直接 pd.to_datetime 得到 DatetimeIndex。
    let date_arr = ArrowArc::new(Date64Array::from(
        dates
            .iter()
            .map(|&d| {
                let y = d / 10000;
                let m = ((d / 100) % 100) as u32;
                let dd = (d % 100) as u32;
                chrono::NaiveDate::from_ymd_opt(y, m, dd)
                    .and_then(|date| date.and_hms_opt(0, 0, 0))
                    .map(|dt| dt.and_utc().timestamp_millis())
                    .unwrap_or(0)
            })
            .collect::<Vec<i64>>(),
    ));
    // 股票列声明为非空：缺失值一律写成 NaN（合法浮点，不是 null），省掉全部 def level。
    let mut fields = Vec::with_capacity(n_cols + 1);
    fields.push(Field::new("date", DataType::Date64, false));
    for col_name in &stock_cols {
        fields.push(Field::new(col_name, DataType::Float32, false));
    }
    let schema = ArrowArc::new(Schema::new(fields));

    // parquet 写参数：因子值几乎全是互不相同的浮点，字典编码只会白做一次哈希再退回 PLAIN，
    // 故直接 PLAIN 且不压缩（实测同形状数据：关字典写出快约 2 倍、文件还更小）。
    let props = ArrowArc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN)
            .set_compression(Compression::UNCOMPRESSED)
            .build(),
    );

    std::fs::create_dir_all(&output_dir)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("创建输出目录失败: {e}")))?;

    // 收集 (name, col_idx) 对。缺失名直接报错，不静默漏导出。
    let missing: Vec<&String> = factor_names
        .iter()
        .filter(|name| !name_to_idx.contains_key(name.as_str()))
        .collect();
    if !missing.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "factor_store_v5_export_factors_parquet: {} 个请求因子不在 store 中，前 20 个: {:?}",
            missing.len(),
            missing.iter().take(20).collect::<Vec<_>>(),
        )));
    }
    let targets: Vec<(&str, usize)> = factor_names
        .iter()
        .map(|name| (name.as_str(), name_to_idx[name.as_str()]))
        .collect();

    // 并行度 = n_jobs：n_jobs>0 建一个局部 rayon 池（不用 build_global，避免污染进程全局池）；
    // n_jobs=0 用全局池（= rayon 默认核数）。
    let pool = if n_jobs > 0 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_jobs)
                .build()
                .map_err(|e| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!("创建 rayon 线程池失败: {e}"))
                })?,
        )
    } else {
        None
    };

    let export_all = || -> Result<Vec<bool>, String> {
        targets
            .par_iter()
            .map(|&(name, col_idx)| {
                export_one_factor_parquet(
                    &reader,
                    name,
                    col_idx,
                    &dates,
                    &stocks_bare,
                    &scatter_maps,
                    &schema,
                    &date_arr,
                    &props,
                    &output_dir,
                )
            })
            .collect::<Result<Vec<bool>, String>>()
    };

    let exported = match &pool {
        Some(p) => p.install(export_all),
        None => export_all(),
    }
    .map_err(pyerr)?;

    eprintln!(
        "[EXPORT] {} 个因子导出完成，总耗时 {:?}（n_jobs={}）",
        exported.len(),
        t_entry.elapsed(),
        if n_jobs > 0 {
            n_jobs
        } else {
            rayon::current_num_threads()
        }
    );
    Ok(exported.len())
}

/// 导出用的 fast 路径矩阵读取：**共享** Reader（不再每因子重开 store，也不重建分片字典）
/// + 预计算 scatter maps（数组索引，无逐行 HashMap 查找）。
fn read_factor_matrix_for_export_fast(
    reader: &FactorStoreReader,
    col_idx: usize,
    dates_i32: &[i32],
    stocks_bare: &[String],
    scatter_maps: &[(Vec<usize>, Vec<usize>)],
) -> Result<ndarray::Array2<f32>, String> {
    reader.read_factor_to_matrix_fast(col_idx, dates_i32, stocks_bare, scatter_maps)
}

/// 导出单个因子为 parquet（rayon 并行时每个因子调一次，线程间共享只读 Reader / scatter maps /
/// schema / date 列 / 写参数）。
///
/// 三步：① 共享 Reader 读成行主序矩阵 → ② 整块转置成"每列一段连续内存" →
/// ③ Float32 + PLAIN 写出。
fn export_one_factor_parquet(
    reader: &FactorStoreReader,
    name: &str,
    col_idx: usize,
    dates_i32: &[i32],
    stocks_bare: &[String],
    scatter_maps: &[(Vec<usize>, Vec<usize>)],
    schema: &Arc<arrow::datatypes::Schema>,
    date_arr: &Arc<arrow::array::Date64Array>,
    props: &Arc<parquet::file::properties::WriterProperties>,
    output_dir: &str,
) -> Result<bool, String> {
    use arrow::array::{Array, Float32Array};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::arrow_writer::ArrowWriter;

    let n_rows = dates_i32.len();
    let n_cols = stocks_bare.len();

    // ① 读因子矩阵（共享 Reader + 预计算 scatter 映射）
    let t_read = std::time::Instant::now();
    let matrix =
        read_factor_matrix_for_export_fast(reader, col_idx, dates_i32, stocks_bare, scatter_maps)?;
    let t_read = t_read.elapsed().as_secs_f64();

    // ② 整块转置成"每列一段连续内存"再交给 arrow。
    // 原实现按列遍历行主序矩阵（matrix[[r, c]]，c 固定 r 递增），步长 = n_cols×4B ≈ 31KB，
    // 几乎每次访问都是 cache miss；这里改成 64×64 分块转置，读写都在 tile 内连续。
    let t_build = std::time::Instant::now();
    let src = matrix
        .as_slice()
        .ok_or_else(|| "因子矩阵不是标准连续内存布局".to_string())?;
    let mut cols: Vec<Vec<f32>> = (0..n_cols).map(|_| vec![f32::NAN; n_rows]).collect();
    const TILE: usize = 64;
    for r0 in (0..n_rows).step_by(TILE) {
        let r1 = (r0 + TILE).min(n_rows);
        for c0 in (0..n_cols).step_by(TILE) {
            let c1 = (c0 + TILE).min(n_cols);
            let tile = &mut cols[c0..c1];
            for r in r0..r1 {
                let row = &src[r * n_cols + c0..r * n_cols + c1];
                for (c, &v) in row.iter().enumerate() {
                    tile[c][r] = if v.is_finite() { v } else { f32::NAN };
                }
            }
        }
    }
    // 每列 Vec<f32> 直接 move 进 Float32Array（From<Vec<f32>> 不复制）
    let mut columns: Vec<Arc<dyn Array>> = Vec::with_capacity(n_cols + 1);
    columns.push(date_arr.clone());
    for col_data in cols {
        columns.push(Arc::new(Float32Array::from(col_data)));
    }
    let batch = RecordBatch::try_new(schema.clone(), columns)
        .map_err(|e| format!("构造 RecordBatch 失败: {e}"))?;
    let t_build = t_build.elapsed().as_secs_f64();

    // ③ 写 parquet
    let out_path = std::path::Path::new(output_dir).join(format!("{name}.parquet"));
    let file = std::fs::File::create(&out_path)
        .map_err(|e| format!("创建 parquet 失败 {out_path:?}: {e}"))?;
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props.as_ref().clone()))
        .map_err(|e| format!("创建 ArrowWriter 失败: {e}"))?;
    let t_write = std::time::Instant::now();
    writer
        .write(&batch)
        .map_err(|e| format!("写 parquet 失败: {e}"))?;
    writer
        .close()
        .map_err(|e| format!("关闭 parquet 失败: {e}"))?;
    let t_write = t_write.elapsed().as_secs_f64();
    eprintln!("[EXPORT] {name}: 读 {t_read:.1}s 转置 {t_build:.1}s 写 {t_write:.1}s");
    Ok(true)
}

// ============================ BackupSink：统一写入封装 ============================
// 让 factor_pipeline 的 collector 线程用同一接口写"旧 bin"或"新 colblk"，
// 避免改动 collector 的线程结构。线程安全：colblk 分支用 Mutex 包裹（内部有 File）。

use std::sync::{Arc, Mutex};

/// 统一备份写入后端。
/// - `Bin`：旧 RPBACKUP v4 行式格式（`save_results_to_backup`）
/// - `Colblk`：新 RPFBINV5 列式格式（`FactorStoreWriter`）
#[derive(Clone)]
pub enum BackupSink {
    Bin {
        backup_file: String,
        expected_len: usize,
    },
    Colblk {
        writer: Arc<Mutex<FactorStoreWriter>>,
    },
}

impl BackupSink {
    /// 创建旧 bin 后端
    pub fn new_bin(backup_file: String, expected_len: usize) -> Self {
        BackupSink::Bin {
            backup_file,
            expected_len,
        }
    }

    /// 创建新 colblk 后端（打开或断点续算）。
    /// `incremental` = 增量投影模式（追加不删投影，收尾只投影新行）。
    pub fn new_colblk(
        store_dir: &str,
        factor_names: &[String],
        incremental: bool,
    ) -> Result<Self, String> {
        let writer = FactorStoreWriter::open(store_dir, factor_names, incremental)?;
        Ok(BackupSink::Colblk {
            writer: Arc::new(Mutex::new(writer)),
        })
    }

    /// 追加一批结果。collector 线程调用，线程安全。
    pub fn append_batch(&self, results: &[TaskResult]) -> Result<(), String> {
        match self {
            BackupSink::Bin {
                backup_file,
                expected_len,
            } => crate::backup_writer::save_results_to_backup(results, backup_file, *expected_len)
                .map_err(|e| e.to_string()),
            BackupSink::Colblk { writer } => {
                let mut w = writer.lock().map_err(|e| format!("锁 writer 失败: {e}"))?;
                // write_raw_chunk_body 内部已按 HEADER_SYNC_EVERY_CHUNKS=64 节流同步文件头，
                // 此处不再每批强制 commit（否则每 500 股跨 8 分片触发 32 次 fsync 与磁头回跳）。
                w.append_batch(results)
            }
        }
    }

    pub fn commit(&self) -> Result<(), String> {
        match self {
            Self::Bin { .. } => Ok(()),
            Self::Colblk { writer } => writer.lock().map_err(|e| e.to_string())?.commit(),
        }
    }
    /// 当前注册的因子数（Colblk 分支取 writer 的 factor_count；Bin 分支返回 expected_len）。
    /// 供 ShardedBackupSink 在分发 shard 前做整批长度预校验。
    /// 锁中毒统一用 Err 传播（与 append_batch 一致），不做 panic。
    pub fn factor_count(&self) -> Result<usize, String> {
        match self {
            BackupSink::Bin { expected_len, .. } => Ok(*expected_len),
            BackupSink::Colblk { writer } => writer
                .lock()
                .map(|w| w.factor_count)
                .map_err(|_| "writer mutex poisoned".to_string()),
        }
    }

    /// 克隆（仅 Colblk 分支增加 Arc 引用计数，开销极低；Bin 分支 clone 字符串）
    pub fn clone_handle(&self) -> Self {
        match self {
            BackupSink::Bin {
                backup_file,
                expected_len,
            } => BackupSink::Bin {
                backup_file: backup_file.clone(),
                expected_len: *expected_len,
            },
            BackupSink::Colblk { writer } => BackupSink::Colblk {
                writer: writer.clone(),
            },
        }
    }

    /// 计算结束后收尾：
    /// - Bin：无操作（旧流程靠后续 export_backup_to_parquet_py）
    /// - Colblk：执行投影 finish_and_project(n_jobs)
    pub fn finish_and_project(&self, n_jobs: usize) -> Result<(), String> {
        match self {
            BackupSink::Bin { .. } => Ok(()),
            BackupSink::Colblk { writer } => {
                let mut w = writer.lock().map_err(|e| format!("锁 writer 失败: {e}"))?;
                // 投影写到独立的 factors.proj（NOCOW，物理连续）；colblk 的 chunk 区不参与回测
                // （回测只读 factors.proj），其碎片无影响，故不再 defrag（defrag 数百 GB 既慢
                // 又曾恶化碎片）。投影步骤①顺序 pread 读 chunk（append 写入，本身较连续）。
                w.finish_and_project(n_jobs)
            }
        }
    }

    /// 返回已写入记录的 (date, code) 集合（断点续算过滤用）
    pub fn check_completed(&self) -> Result<HashSet<(i64, String)>, String> {
        match self {
            BackupSink::Bin {
                backup_file,
                expected_len: _,
            } => {
                // 复用旧逻辑：通过 read_existing_backup_with_filter
                let dates: Option<std::collections::HashSet<i64>> = None;
                let _ = dates;
                // 旧 bin 的断点续算：读全部记录的 (date, code)
                crate::backup_reader::read_existing_backup_with_filter(backup_file, None)
                    .map_err(|e| e.to_string())
            }
            BackupSink::Colblk { writer } => {
                let w = writer.lock().map_err(|e| format!("锁 writer 失败: {e}"))?;
                w.check_completed()
            }
        }
    }

    /// 是否为 colblk 后端
    pub fn is_colblk(&self) -> bool {
        matches!(self, BackupSink::Colblk { .. })
    }

    /// 返回存储目录（colblk 返回 store_dir 字符串，bin 返回 None）
    pub fn store_dir(&self) -> Option<String> {
        match self {
            BackupSink::Colblk { writer } => {
                let w = writer.lock().ok()?;
                Some(w.store_dir().to_string_lossy().to_string())
            }
            BackupSink::Bin { .. } => None,
        }
    }
}

// ============================ ShardedBackupSink：多分片并行写 ============================

/// 分片数：**所有**写同一个 store 的入口必须用同一个值，否则会在同一目录形成
/// 两套不兼容的布局（见 `new_colblk_sharded` 里的扁平布局守卫）。
/// 目前使用方：run_factor_pipeline / run_factor_pipeline_v6 / run_factor_pipeline_cross_section
/// （原各自硬编码 8）与 factor_store_v5_copy_subset。
pub const STORE_N_SHARDS: usize = 8;

/// 多分片备份写入后端。N 个独立 Writer 分片，按 date % N 路由，无锁并行写。
/// 解决单 collector 写盘瓶颈：200 worker 生产速度远超单流 HDD 写盘。
#[derive(Clone)]
pub struct ShardedBackupSink {
    shards: Vec<BackupSink>,
    n_shards: usize,
    direct: Option<Arc<Mutex<DirectSegmentWriter>>>,
}

impl ShardedBackupSink {
    /// 直接列段写入不创建旧备份或投影文件；克隆句柄共享同一个有界缓冲 writer。
    pub fn new_direct_segments(
        store_dir: &str,
        factor_names: &[String],
        buffer_bytes: usize,
    ) -> Result<Self, String> {
        let writer = DirectSegmentWriter::open(store_dir, factor_names, buffer_bytes)?;
        Ok(Self {
            shards: Vec::new(),
            n_shards: 1,
            direct: Some(Arc::new(Mutex::new(writer))),
        })
    }

    pub fn is_direct_segments(&self) -> bool {
        self.direct.is_some()
    }

    /// 只返回 manifest 已发布的完整日期；尚在缓冲中的日期不能作为续算完成依据。
    pub fn direct_completed_dates(&self) -> Result<Option<HashSet<i64>>, String> {
        self.direct.as_ref().map(|writer| {
            writer.lock().map_err(|e| format!("锁直接列段 writer 失败: {e}"))
                .map(|w| w.completed_dates())
        }).transpose()
    }

    pub fn new_colblk_sharded(
        store_dir: &str,
        factor_names: &[String],
        n_shards: usize,
        incremental: bool,
    ) -> Result<Self, String> {
        if Path::new(store_dir).join(SEGMENT_MANIFEST_NAME)
            .try_exists().map_err(|e| format!("检查直接列段目录失败: {e}"))?
        {
            return Err(format!(
                "{store_dir} 是直接列段存储，不能切换为 colblk 分片写入；请沿用原模式或使用新目录"
            ));
        }
        // 守卫：目标目录若已是**扁平布局** store（顶层 factors.idx），分片写入会在同目录
        // 另建 shard_*，而读取端（FactorStoreReader）只认 shard_* → 扁平数据静默不可见。
        // 2026-09-14 事故：factor_store_v5_copy_subset 产出的 accepted group 是扁平布局，
        // 被横截面 pipeline 追加后该 group 的 2,764 天历史在读取端消失。
        // 正常情况不会触发：全新目录没有 factors.idx；已是分片布局的目录顶层也没有。
        if std::path::Path::new(store_dir).join("factors.idx").exists() {
            return Err(format!(
                "store_dir {store_dir} 是扁平布局的 store（顶层存在 factors.idx），\
                 不能用分片写入：会在同目录另建 shard_*，形成并行两套布局，\
                 读取端只认 shard_* 会让扁平数据静默消失。\
                 请用分片布局重建该 store（如 factor_store_v5_copy_subset，已改为分片写入）。"
            ));
        }
        let layout_path = Path::new(store_dir).join("shards.layout.json");
        if let Some(bytes) = read_optional(&layout_path)? {
            let layout: serde_json::Value =
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            if layout["version"].as_u64() != Some(1)
                || layout["n_shards"].as_u64() != Some(n_shards as u64)
            {
                return Err("写入分片数与已有布局不一致".into());
            }
            for i in 0..n_shards {
                let dir = Path::new(store_dir).join(format!("shard_{i}"));
                if !dir
                    .join("factors.colblk")
                    .try_exists()
                    .map_err(|e| e.to_string())?
                    || !dir
                        .join("factors.idx")
                        .try_exists()
                        .map_err(|e| e.to_string())?
                {
                    return Err(format!("已登记分片缺失: {dir:?}"));
                }
            }
        }
        let mut shards = Vec::with_capacity(n_shards);
        for i in 0..n_shards {
            let shard_dir = format!("{store_dir}/shard_{i}");
            shards.push(BackupSink::new_colblk(
                &shard_dir,
                factor_names,
                incremental,
            )?);
        }
        if !layout_path.try_exists().map_err(|e| e.to_string())? {
            atomic_write(
                &layout_path,
                &serde_json::to_vec(&serde_json::json!({"version":1,"n_shards":n_shards}))
                    .map_err(|e| e.to_string())?,
            )?;
        }
        Ok(ShardedBackupSink { shards, n_shards, direct: None })
    }

    /// 按 date % n_shards 路由 + rayon 并行写各 shard（不同 shard 的 Mutex 不竞争）。
    pub fn append_batch(&self, results: &[TaskResult]) -> Result<(), String> {
        if let Some(writer) = &self.direct {
            return writer.lock().map_err(|e| e.to_string())?.append_batch(results);
        }
        if results.is_empty() {
            return Ok(());
        }
        // 整批统一预校验：分发 shard 前先验证全部结果因子数一致。
        // 这只拦截"因子数不匹配"这一类输入错误（最常见、最容易造成污染）。
        // 注意：写盘过程中的 IO 级失败（磁盘满/路径错误等）仍可能出现
        // "部分 shard 已落盘、部分失败"的半成功状态；该状态由断点续算兜底
        // （date 粒度 mark_complete，失败日期下次重算，计算是确定性的）。
        let Some(first_shard) = self.shards.first() else {
            return Err("ShardedBackupSink 没有分片，无法写入".to_string());
        };
        let expected = first_shard.factor_count()?;
        for (idx, r) in results.iter().enumerate() {
            if r.facs.len() != expected {
                return Err(format!(
                    "ShardedBackupSink.append_batch 第 {idx} 条任务结果因子数不匹配: got={}, expected={}",
                    r.facs.len(),
                    expected
                ));
            }
        }
        let mut buckets: Vec<Vec<TaskResult>> = (0..self.n_shards).map(|_| Vec::new()).collect();
        for r in results {
            let idx = (r.date as usize) % self.n_shards;
            buckets[idx].push(r.clone());
        }
        // rayon 并行写各 shard（每 shard 独立 Mutex，无竞争）
        let results: Vec<Result<(), String>> = buckets
            .into_par_iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .map(|(i, batch)| self.shards[i].append_batch(&batch))
            .collect();
        for r in results {
            r?;
        }
        Ok(())
    }

    pub fn store_dir(&self) -> Option<String> {
        if let Some(writer) = &self.direct {
            return writer.lock().ok().map(|w| w.store_dir().to_string_lossy().into_owned());
        }
        self.shards.first().and_then(BackupSink::store_dir)
    }
    pub fn commit_batch(&self, results: &[TaskResult]) -> Result<(), String> {
        if self.direct.is_some() {
            // append 已按缓冲上限封段；不为旧每批提交接口强制制造小列段。
            return Ok(());
        }
        let mut seen = vec![false; self.n_shards];
        for r in results {
            seen[r.date as usize % self.n_shards] = true;
        }
        for (i, used) in seen.iter().enumerate() {
            if *used {
                self.shards[i].commit()?;
            }
        }
        Ok(())
    }
    /// Retry only missing cells of a date. A prior marker/receipt failure must not duplicate a durable day.
    pub fn append_date(&self, date: i64, batch: &[TaskResult]) -> Result<(), String> {
        if batch.iter().any(|r| r.date != date) {
            return Err("日期批次含其他日期".into());
        }
        let mut seen = HashSet::new();
        if batch.iter().any(|r| !seen.insert(r.code.as_str())) {
            return Err("日期批次股票代码重复".into());
        }
        if let Some(writer) = &self.direct {
            return writer.lock().map_err(|e| e.to_string())?.append_date(date, batch);
        }
        let shard = &self.shards[date as usize % self.n_shards];
        if let BackupSink::Colblk { writer } = shard {
            let mut w = writer.lock().map_err(|e| e.to_string())?;
            if w.dict.date_to_id.contains_key(&date) {
                let existing = w.check_completed()?;
                let missing: Vec<_> = batch
                    .iter()
                    .filter(|r| !existing.contains(&(date, r.code.clone())))
                    .cloned()
                    .collect();
                w.append_batch(&missing)?;
            } else {
                w.append_batch(batch)?;
            }
            Ok(())
        } else {
            shard.append_batch(batch)
        }
    }
    /// 直接将 `/dev/shm` 中的整日 `(股票代码, 行优先连续 f32 切片)` 写入底层列段或分片 colblk，零 `TaskResult` 分配。
    pub fn append_date_flat(
        &self,
        date: i64,
        codes: &[&str],
        row_major_vals: &[f32],
        n_cols: usize,
    ) -> Result<(), String> {
        let mut seen = HashSet::with_capacity(codes.len());
        if codes.iter().any(|c| !seen.insert(*c)) {
            return Err("日期批次股票代码重复".into());
        }
        if let Some(writer) = &self.direct {
            return writer
                .lock()
                .map_err(|e| e.to_string())?
                .append_date_flat(date, codes, row_major_vals, n_cols);
        }
        let shard = &self.shards[date as usize % self.n_shards];
        if let BackupSink::Colblk { writer } = shard {
            let mut w = writer.lock().map_err(|e| e.to_string())?;
            if w.dict.date_to_id.contains_key(&date) {
                let existing = w.check_completed()?;
                let missing_rows: Vec<usize> = codes
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !existing.contains(&(date, (**c).to_string())))
                    .map(|(i, _)| i)
                    .collect();
                w.append_date_flat(date, codes, row_major_vals, n_cols, &missing_rows)?;
            } else {
                let all_rows: Vec<usize> = (0..codes.len()).collect();
                w.append_date_flat(date, codes, row_major_vals, n_cols, &all_rows)?;
            }
            Ok(())
        } else {
            let expected_vals = codes
                .len()
                .checked_mul(n_cols)
                .ok_or_else(|| "整日平坦切片长度溢出".to_string())?;
            if row_major_vals.len() != expected_vals {
                return Err(format!(
                    "整日平坦切片长度不匹配: got={}, expected={}",
                    row_major_vals.len(),
                    expected_vals
                ));
            }
            let batch: Vec<TaskResult> = codes
                .iter()
                .enumerate()
                .map(|(i, &code)| TaskResult {
                    date,
                    code: code.to_string(),
                    timestamp: 0,
                    facs: row_major_vals[i * n_cols..(i + 1) * n_cols].to_vec(),
                })
                .collect();
            shard.append_batch(&batch)
        }
    }
    pub fn commit_date(&self, date: i64) -> Result<(), String> {
        if self.direct.is_some() {
            // 日期完成状态只能随正式段 manifest 发布，不能写旧 date_commits 凭据。
            return Ok(());
        }
        let shard = &self.shards[date as usize % self.n_shards];
        shard.commit()?;
        if let BackupSink::Colblk { writer } = shard {
            let w = writer.lock().map_err(|e| e.to_string())?;
            let path = w.store_dir.join("date_commits.json");
            let mut receipts: std::collections::BTreeMap<i64, (u64, usize)> =
                match read_optional(&path)? {
                    Some(b) => {
                        serde_json::from_slice(&b).map_err(|e| format!("日期提交凭据损坏: {e}"))?
                    }
                    None => Default::default(),
                };
            receipts.insert(date, (w.data_end, w.factor_count));
            atomic_write(
                &path,
                &serde_json::to_vec(&receipts).map_err(|e| e.to_string())?,
            )?;
        }
        Ok(())
    }
    /// Stable receipts precede the human-readable marker. At most one small read per shard.
    pub fn validate_completed_dates(&self, dates: &HashSet<i64>) -> Result<(), String> {
        if let Some(committed) = self.direct_completed_dates()? {
            let mut missing: Vec<_> = dates.difference(&committed).copied().collect();
            missing.sort_unstable();
            if !missing.is_empty() {
                return Err(format!("直接列段清单没有提交这些完整日期: {missing:?}"));
            }
            return Ok(());
        }
        for (i, shard) in self.shards.iter().enumerate() {
            let expected: Vec<_> = dates
                .iter()
                .copied()
                .filter(|d| *d as usize % self.n_shards == i)
                .collect();
            if expected.is_empty() {
                continue;
            }
            if let BackupSink::Colblk { writer } = shard {
                let w = writer.lock().map_err(|e| e.to_string())?;
                let actual = w.actual_dates()?;
                for date in expected {
                    if !actual.contains(&date) {
                        return Err(format!(
                            "完成标记包含日期 {date}，但 shard_{i} 中没有对应数据"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    pub fn committed_dates(&self) -> Result<HashSet<i64>, String> {
        if let Some(dates) = self.direct_completed_dates()? {
            return Ok(dates);
        }
        let mut dates = HashSet::new();
        for shard in &self.shards {
            if let BackupSink::Colblk { writer } = shard {
                let w = writer.lock().map_err(|e| e.to_string())?;
                let path = w.store_dir.join("date_commits.json");
                let receipts: std::collections::BTreeMap<i64, (u64, usize)> =
                    match read_optional(&path)? {
                        Some(b) => serde_json::from_slice(&b)
                            .map_err(|e| format!("日期提交凭据损坏: {e}"))?,
                        None => Default::default(),
                    };
                for (date, (end, fc)) in receipts {
                    if end > w.data_end || fc != w.factor_count {
                        return Err(format!("日期 {date} 保存凭据与数据不一致"));
                    }
                    dates.insert(date);
                }
            }
        }
        Ok(dates)
    }

    pub fn clone_handle(&self) -> Self {
        ShardedBackupSink {
            shards: self.shards.iter().map(|s| s.clone_handle()).collect(),
            n_shards: self.n_shards,
            direct: self.direct.clone(),
        }
    }

    pub fn finish_and_project(&self, n_jobs: usize) -> Result<(), String> {
        if let Some(writer) = &self.direct {
            return writer.lock().map_err(|e| e.to_string())?.finish();
        }
        let n_shards = self.shards.len();
        if n_shards > 1 && n_jobs >= 4 {
            // 受控分片级并行投影（每路分配独立小线程池，避免全局 512 核池失控或 8 分片纯单线程排队）
            let shard_par = 2usize.min(n_shards);
            let per_shard_threads = (n_jobs / shard_par).clamp(1, 32);
            let shard_clones: Vec<BackupSink> = self.shards.iter().map(|s| s.clone_handle()).collect();
            for (chunk_idx, chunk) in shard_clones.chunks(shard_par).enumerate() {
                let handles: Vec<std::thread::JoinHandle<Result<(), String>>> = chunk
                    .iter()
                    .enumerate()
                    .map(|(off, shard)| {
                        let shard = shard.clone_handle();
                        let shard_no = chunk_idx * shard_par + off + 1;
                        std::thread::spawn(move || {
                            eprintln!("🏗️ 投影 shard {shard_no}/{n_shards}");
                            let pool = rayon::ThreadPoolBuilder::new()
                                .num_threads(per_shard_threads)
                                .build()
                                .map_err(|e| format!("建分片投影池失败: {e}"))?;
                            pool.install(|| shard.finish_and_project(per_shard_threads))
                        })
                    })
                    .collect();
                for h in handles {
                    h.join().map_err(|_| "投影线程 panic".to_string())??;
                }
            }
            return Ok(());
        }
        for (i, shard) in self.shards.iter().enumerate() {
            eprintln!("🏗️ 投影 shard {}/{}", i + 1, n_shards);
            shard.finish_and_project(n_jobs)?;
        }
        Ok(())
    }

    /// V7 并行投影：rayon par_iter 并行投影多个 shard（每 shard 独立文件，btrfs 不同物理盘）。
    /// 并行度 = min(shard数, 4)（内存约束：每 shard 转置 ~300GB，4 并行 1.2TB < 1.5TB）。
    /// 每个 shard 内部已有 rayon 窗口并行压缩（步骤⑤），此处在 shard 间叠加并行。
    pub fn finish_and_project_v7(&self, n_jobs: usize) -> Result<(), String> {
        if let Some(writer) = &self.direct {
            return writer.lock().map_err(|e| e.to_string())?.finish();
        }
        let n_shards = self.shards.len();
        let parallelism = n_shards.min(4);
        eprintln!("🚀 V7 并行投影：{} shard，{} 路并行", n_shards, parallelism);
        // 用线程池控制并行度（避免 rayon 全局池 512 核全上导致内存爆炸）
        // clone BackupSink（内含 Arc，clone 廉价）后 move 进线程
        let shard_clones: Vec<BackupSink> = self.shards.iter().map(|s| s.clone()).collect();
        for chunk in shard_clones.chunks(parallelism) {
            let chunk_handles: Vec<std::thread::JoinHandle<Result<(), String>>> = chunk
                .iter()
                .map(|shard| {
                    let shard = shard.clone();
                    std::thread::spawn(move || shard.finish_and_project(n_jobs))
                })
                .collect();
            for h in chunk_handles {
                h.join().map_err(|_| "投影线程 panic".to_string())??;
            }
        }
        eprintln!("✅ V7 并行投影完成");
        Ok(())
    }

    pub fn check_completed(&self) -> Result<HashSet<(i64, String)>, String> {
        if let Some(writer) = &self.direct {
            return writer.lock().map_err(|e| e.to_string())?.check_completed();
        }
        let mut all = HashSet::new();
        let n_shards = self.shards.len();
        for (i, shard) in self.shards.iter().enumerate() {
            eprintln!("📂 读取已有数据: 分片 {}/{}", i + 1, n_shards);
            all.extend(shard.check_completed()?);
        }
        eprintln!("📂 已读取 {} 条 (date, code) 记录，准备断点续算", all.len());
        Ok(all)
    }

    pub fn n_shards(&self) -> usize {
        self.n_shards
    }
}

fn pyerr<E: std::fmt::Display>(e: E) -> PyErr {
    pyo3::exceptions::PyIOError::new_err(e.to_string())
}

// ============================ 单元测试 ============================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backup_reader::TaskResult;
    use ndarray::Array2;

    /// 构造测试数据：dates × codes 个任务，每个任务 F 个因子值。
    /// 因子 f 在 (date_idx, code_idx) 的值 = date_idx * 1000 + code_idx * 10 + f（便于校验）
    fn make_test_results(dates: &[i64], codes: &[&str], factor_count: usize) -> Vec<TaskResult> {
        let mut results = Vec::new();
        for (di, &date) in dates.iter().enumerate() {
            for (ci, code) in codes.iter().enumerate() {
                let facs: Vec<f32> = (0..factor_count)
                    .map(|f| (di as f32) * 1000.0 + (ci as f32) * 10.0 + f as f32)
                    .collect();
                results.push(TaskResult {
                    date,
                    code: code.to_string(),
                    timestamp: 0,
                    facs,
                });
            }
        }
        results
    }

    #[test]
    fn test_write_project_read_consistency() {
        let tmp = tempfile::tempdir().unwrap();
        let store_dir = tmp.path().to_str().unwrap().to_string();

        let dates: Vec<i64> = vec![20230101, 20230102, 20230103, 20230104, 20230105];
        let codes: Vec<&str> = vec!["000001", "600519", "000858"];
        let factor_count = 4;
        let factor_names: Vec<String> = (0..factor_count).map(|i| format!("f{i}")).collect();
        let results = make_test_results(&dates, &codes, factor_count);

        // 写入（分两批，模拟增量追加）
        let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        let mid = results.len() / 2;
        writer.append_batch(&results[..mid]).unwrap();
        writer.append_batch(&results[mid..]).unwrap();
        assert_eq!(writer.record_count(), results.len() as u64);

        // 投影
        writer.finish_and_project(2).unwrap();

        // 读取校验：每个因子的矩阵应正确
        let reader = FactorStoreReader::open(&store_dir).unwrap();
        assert!(reader.is_projected());
        assert_eq!(reader.factor_names(), factor_names);

        // template_dates 用 i32（tail 的约定），template_stocks 带后缀测试去后缀逻辑
        let template_dates: Vec<i32> = dates.iter().map(|&d| d as i32).collect();
        let template_stocks: Vec<String> = codes.iter().map(|c| format!("{c}.SZ")).collect();

        for f_idx in 0..factor_count {
            let matrix: Array2<f32> = reader
                .read_factor_to_matrix(f_idx, &template_dates, &template_stocks)
                .unwrap();
            assert_eq!(matrix.shape(), [dates.len(), codes.len()]);
            // 校验每个值（注意 f32 截断）
            for (di, _) in dates.iter().enumerate() {
                for (ci, _) in codes.iter().enumerate() {
                    let expected = (di as f32) * 1000.0 + (ci as f32) * 10.0 + f_idx as f32;
                    let actual = matrix[[di, ci]];
                    assert!(
                        (actual - expected).abs() < 0.01,
                        "因子 {f_idx} 在 (date_idx={di}, code_idx={ci}) 值不符: 期望 {expected}, 实际 {actual}"
                    );
                }
            }
        }
        println!("✅ test_write_project_read_consistency 通过");
    }

    #[test]
    fn test_checkpoint_resume() {
        let tmp = tempfile::tempdir().unwrap();
        let store_dir = tmp.path().to_str().unwrap().to_string();

        let dates: Vec<i64> = vec![20230101, 20230102, 20230103];
        let codes: Vec<&str> = vec!["000001", "600519"];
        let factor_count = 2;
        let factor_names: Vec<String> = (0..factor_count).map(|i| format!("f{i}")).collect();
        let results = make_test_results(&dates, &codes, factor_count);

        // 第一批写入
        let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        writer.append_batch(&results[..3]).unwrap(); // 写 3 条
        let first_count = writer.record_count();
        assert_eq!(first_count, 3);
        drop(writer); // 模拟进程退出

        // 断点续算：重新打开，检查已完成记录
        let mut writer2 = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        assert_eq!(writer2.record_count(), 3);
        let completed = writer2.check_completed().unwrap();
        // 前 3 条应标记为已完成
        assert!(completed.contains(&(dates[0], codes[0].to_string())));
        assert!(completed.contains(&(dates[1], codes[1].to_string())));
        // 第 4 条（dates[1], codes[1]）= index 3
        assert_eq!(completed.len(), 3);

        // 继续追加剩余
        writer2.append_batch(&results[3..]).unwrap();
        assert_eq!(writer2.record_count(), 6);
        writer2.finish_and_project(2).unwrap();

        // 最终读取校验
        let reader = FactorStoreReader::open(&store_dir).unwrap();
        let template_dates: Vec<i32> = dates.iter().map(|&d| d as i32).collect();
        let template_stocks: Vec<String> = codes.iter().map(|c| c.to_string()).collect();
        for f_idx in 0..factor_count {
            let matrix = reader
                .read_factor_to_matrix(f_idx, &template_dates, &template_stocks)
                .unwrap();
            for (di, _) in dates.iter().enumerate() {
                for (ci, _) in codes.iter().enumerate() {
                    let expected = (di as f32) * 1000.0 + (ci as f32) * 10.0 + f_idx as f32;
                    assert!((matrix[[di, ci]] - expected).abs() < 0.01);
                }
            }
        }
        println!("✅ test_checkpoint_resume 通过");
    }

    #[test]
    fn test_dictionary_growth_across_batches() {
        // 验证字典跨批次增长：不同批次引入新 date/code，字典 id 应稳定递增
        let tmp = tempfile::tempdir().unwrap();
        let store_dir = tmp.path().to_str().unwrap().to_string();
        let factor_names = vec!["x".to_string()];

        let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        // 批1：2 个日期 2 个股票
        writer
            .append_batch(&[
                TaskResult {
                    date: 20230101,
                    code: "000001".into(),
                    timestamp: 0,
                    facs: vec![1.0],
                },
                TaskResult {
                    date: 20230101,
                    code: "600519".into(),
                    timestamp: 0,
                    facs: vec![2.0],
                },
            ])
            .unwrap();
        // 批2：新增 1 个日期 1 个股票
        writer
            .append_batch(&[TaskResult {
                date: 20230102,
                code: "000858".into(),
                timestamp: 0,
                facs: vec![3.0],
            }])
            .unwrap();
        writer.finish_and_project(1).unwrap();

        let reader = FactorStoreReader::open(&store_dir).unwrap();
        // 字典应有 2 日期 + 3 股票
        assert_eq!(reader.groups[0].stores[0].dict.dates.len(), 2);
        assert_eq!(reader.groups[0].stores[0].dict.codes.len(), 3);

        // 读取唯一因子，校验 3 个值都正确
        let template_dates: Vec<i32> = vec![20230101, 20230102];
        let template_stocks: Vec<String> = vec![
            "000001".to_string(),
            "600519".to_string(),
            "000858".to_string(),
        ];
        let m = reader
            .read_factor_to_matrix(0, &template_dates, &template_stocks)
            .unwrap();
        assert!((m[[0, 0]] - 1.0).abs() < 0.01); // (20230101, 000001) = 1.0
        assert!((m[[0, 1]] - 2.0).abs() < 0.01); // (20230101, 600519) = 2.0
        assert!((m[[1, 2]] - 3.0).abs() < 0.01); // (20230102, 000858) = 3.0
        assert!(m[[0, 2]].is_nan()); // (20230101, 000858) 不存在 = NaN
        assert!(m[[1, 0]].is_nan()); // (20230102, 000001) 不存在 = NaN
        println!("✅ test_dictionary_growth_across_batches 通过");
    }

    #[test]
    fn test_crash_chunk_truncated() {
        // V6 崩溃安全：append_batch 内 dict 先于 chunk 落盘。模拟"chunk data 未落盘"的崩溃——
        // append_batch 完成后手动截断 colblk 去掉最后一个 chunk。
        // 验证：resume 的 check_completed 不含残缺任务（重算），且重算 intern hit 幂等无重复。
        let tmp = tempfile::tempdir().unwrap();
        let store_dir = tmp.path().to_str().unwrap().to_string();
        let factor_names: Vec<String> = (0..2).map(|i| format!("f{i}")).collect();

        let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        let r1 = make_test_results(&[20230101], &["000001", "600519"], 2);
        let r2 = make_test_results(&[20230102], &["000858"], 2);
        writer.append_batch(&r1).unwrap();
        let cut_point = writer.data_end; // r2 的 chunk 将从这里开始
        writer.append_batch(&r2).unwrap();
        assert_eq!(writer.record_count(), 4);
        drop(writer); // 模拟进程退出

        // 截断 colblk 到 cut_point（去掉 r2 的 chunk，模拟 r2 chunk 未落盘）
        let colblk_path = std::path::Path::new(&store_dir).join("factors.colblk");
        {
            let f = std::fs::OpenOptions::new()
                .write(true)
                .open(&colblk_path)
                .unwrap();
            f.set_len(cut_point).unwrap();
        }

        // resume：chunk 区扫描只识别第一个 chunk（残缺的 r2 不算）
        let mut writer2 = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        assert_eq!(
            writer2.record_count(),
            2,
            "截断后只应有第一个 chunk 的 2 条"
        );
        // 但 dates.bin/codes.bin 已先于 chunk 落盘，dict 含全部 id（r2 的 20230102/000858 也在）
        assert_eq!(
            writer2.dict.dates.len(),
            2,
            "dates.bin 含 r2 的 date（dict 先落盘）"
        );
        assert_eq!(
            writer2.dict.codes.len(),
            3,
            "codes.bin 含 r2 的 code（dict 先落盘）"
        );
        // check_completed 只含第一个 chunk 的 2 条（残缺 chunk 不算完成 → 会重算）
        let completed = writer2.check_completed().unwrap();
        assert_eq!(completed.len(), 2);
        assert!(completed.contains(&(20230101, "000001".to_string())));
        assert!(completed.contains(&(20230101, "600519".to_string())));

        // 重算 r2：intern hit（dict 已有 20230102/000858），返回相同 id，append 无重复
        writer2.append_batch(&r2).unwrap();
        assert_eq!(writer2.record_count(), 4, "重算后应 2+2=4 条，幂等无重复");
        writer2.finish_and_project(1).unwrap();

        // 读取校验：(20230102, 000858) 重算后有值，(20230101, 000001) 也有值
        let reader = FactorStoreReader::open(&store_dir).unwrap();
        let td: Vec<i32> = vec![20230101, 20230102];
        let ts: Vec<String> = vec!["000001".into(), "600519".into(), "000858".into()];
        let m = reader.read_factor_to_matrix(0, &td, &ts).unwrap();
        assert!(!m[[1, 2]].is_nan(), "(20230102,000858) 重算后应有值");
        assert!(!m[[0, 0]].is_nan(), "(20230101,000001) 应有值");
        println!("✅ test_crash_chunk_truncated 通过（崩溃安全 + 幂等无重复）");
    }

    #[test]
    fn test_dates_bin_codes_bin_append_only() {
        // V6：验证 dates.bin/codes.bin 是 append-only 物理文件，文件大小 = 元素数 × 单元字节，
        // 且不再每 batch 全量重写 idx（factors.idx 写一次后大小稳定）。
        let tmp = tempfile::tempdir().unwrap();
        let store_dir = tmp.path().to_str().unwrap().to_string();
        let factor_names: Vec<String> = (0..1).map(|i| format!("f{i}")).collect();
        let dir = std::path::Path::new(&store_dir);

        let mut writer = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        writer
            .append_batch(&make_test_results(&[20230101], &["000001"], 1))
            .unwrap();
        assert_eq!(std::fs::metadata(dir.join("dates.bin")).unwrap().len(), 8);
        assert_eq!(
            std::fs::metadata(dir.join("codes.bin")).unwrap().len(),
            CODE_SLOT_BYTES as u64
        );
        let idx_size_after_batch1 = std::fs::metadata(dir.join("factors.idx")).unwrap().len();

        // 再写一批（新 date + 新 code），dates.bin/codes.bin 应 append-only 增长
        writer
            .append_batch(&make_test_results(&[20230102], &["600519"], 1))
            .unwrap();
        assert_eq!(
            std::fs::metadata(dir.join("dates.bin")).unwrap().len(),
            16,
            "2 个 date = 16 字节"
        );
        assert_eq!(
            std::fs::metadata(dir.join("codes.bin")).unwrap().len(),
            2 * CODE_SLOT_BYTES as u64,
            "2 个 code = 32 字节"
        );
        // factors.idx 骨架不随 batch 增长（V6 不再每 batch 全量重写）
        assert_eq!(
            std::fs::metadata(dir.join("factors.idx")).unwrap().len(),
            idx_size_after_batch1,
            "factors.idx 大小稳定（不再每 batch 重写）"
        );
        drop(writer);

        // resume 读回，dict 一致
        let writer2 = FactorStoreWriter::open(&store_dir, &factor_names, false).unwrap();
        assert_eq!(writer2.dict.dates, vec![20230101, 20230102]);
        assert_eq!(writer2.dict.codes, vec!["000001", "600519"]);
        println!("✅ test_dates_bin_codes_bin_append_only 通过");
    }

    #[test]
    fn test_combined_store_groups() {
        // 组合 store：base group 两个因子 + supplement group 一个因子，放在同一根目录。
        // 验证 factor_groups.json 后 Reader 拼接因子名并正确读全局 col_idx。
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap().to_string();
        let base_dir = format!("{root}/base");
        let supp_dir = format!("{root}/supp");

        let base_names = vec!["base_a".to_string(), "base_b".to_string()];
        let supp_names = vec!["supp_x".to_string()];
        let mut w = FactorStoreWriter::open(&base_dir, &base_names, false).unwrap();
        w.append_batch(&make_test_results(&[20230101], &["000001", "600519"], 2))
            .unwrap();
        w.finish_and_project(1).unwrap();
        let mut w = FactorStoreWriter::open(&supp_dir, &supp_names, false).unwrap();
        w.append_batch(&make_test_results(&[20230102], &["000001", "000858"], 1))
            .unwrap();
        w.finish_and_project(1).unwrap();

        std::fs::write(
            std::path::Path::new(&root).join("factor_groups.json"),
            serde_json::json!({
                "version": 1,
                "groups": [
                    {"name": "base", "dir": "base"},
                    {"name": "supp", "dir": "supp"}
                ]
            })
            .to_string(),
        )
        .unwrap();

        let reader = FactorStoreReader::open(&root).unwrap();
        assert_eq!(
            reader.factor_names(),
            &[
                "base_a".to_string(),
                "base_b".to_string(),
                "supp_x".to_string()
            ]
        );
        let (dates, stocks) = reader.template_axes();
        assert_eq!(dates, vec![20230101, 20230102]);
        assert_eq!(stocks, vec!["000001", "000858", "600519"]);

        // base_a 在 base group col 0
        let m0 = reader.read_factor_to_matrix(0, &dates, &stocks).unwrap();
        assert!(!m0[[0, 0]].is_nan());
        assert!(!m0[[0, 2]].is_nan());
        assert!(m0[[1, 0]].is_nan(), "base group 无 20230102");
        // supp_x 在全局 col 2
        let m2 = reader.read_factor_to_matrix(2, &dates, &stocks).unwrap();
        assert!(!m2[[1, 0]].is_nan());
        assert!(!m2[[1, 1]].is_nan());
        assert!(m2[[0, 0]].is_nan(), "supp group 无 20230101");

        // scatter fast 与普通读一致
        let maps = reader.precompute_scatter_maps(&dates, &stocks);
        let m2_fast = reader
            .read_factor_to_matrix_fast(2, &dates, &stocks, &maps)
            .unwrap();
        for r in 0..2 {
            for c in 0..3 {
                assert!(m2[[r, c]].is_nan() == m2_fast[[r, c]].is_nan());
                if !m2[[r, c]].is_nan() {
                    assert!((m2[[r, c]] - m2_fast[[r, c]]).abs() < 0.01);
                }
            }
        }
        assert!(reader.is_projected());
        println!("✅ test_combined_store_groups 通过");
    }
}

/// 验证 read_factor_to_matrix_fast 与 read_factor_to_matrix 结果完全一致。
/// 返回 (最大绝对误差, old 耗时 ns, new 耗时 ns)。
#[pyfunction]
pub fn factor_store_v5_verify_scatter_fast(
    store_dir: String,
    col_idx: usize,
) -> PyResult<(f64, u128, u128)> {
    use std::time::Instant;
    let reader = FactorStoreReader::open(&store_dir).map_err(pyerr)?;
    let (dates, stocks_bare) = reader.template_axes();
    let stocks: Vec<String> = stocks_bare.iter().map(|c| add_exchange_suffix(c)).collect();

    // 原版
    let t0 = Instant::now();
    let m_old = reader
        .read_factor_to_matrix(col_idx, &dates, &stocks)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
    let t_old = t0.elapsed().as_nanos();

    // 快速版
    let scatter_maps = reader.precompute_scatter_maps(&dates, &stocks);
    let t0 = Instant::now();
    let m_new = reader
        .read_factor_to_matrix_fast(col_idx, &dates, &stocks, &scatter_maps)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e))?;
    let t_new = t0.elapsed().as_nanos();

    // 比较
    let mut max_diff: f64 = 0.0;
    for di in 0..dates.len() {
        for ci in 0..stocks.len() {
            let a = m_old[[di, ci]];
            let b = m_new[[di, ci]];
            if a.is_nan() && b.is_nan() {
                continue;
            }
            if a.is_nan() || b.is_nan() {
                max_diff = f64::MAX;
            } else {
                max_diff = max_diff.max((a as f64 - b as f64).abs());
            }
        }
    }
    Ok((max_diff, t_old, t_new))
}

/// 模板轴继承：src 中某股票/某日期在全部被复制因子上都是 NaN 时，
/// 稀疏写入会跳过它们——copy_subset_write 必须补 NaN 占位行，
/// 否则 dst 字典缺轴、register_group 的严格轴校验会拒绝 accepted group。
#[test]
fn copy_subset_inherits_template_axes() {
    let dir = std::env::temp_dir().join(format!("copy_subset_axes_test_{}", std::process::id()));
    let src = dir.join("src");
    let dst_stock = dir.join("dst_stock");
    let dst_date = dir.join("dst_date");
    let _ = std::fs::remove_dir_all(&dir);
    let names: Vec<String> = vec!["f0".to_string(), "f1".to_string(), "f2".to_string()];
    let dates = [20230103i64, 20230104];
    let codes = ["000001", "000002", "000003"];
    let mut results: Vec<TaskResult> = Vec::new();
    for &d in &dates {
        for (ci, &c) in codes.iter().enumerate() {
            let base = ci as f32 * 10.0 + if d == 20230103 { 0.0 } else { 1.0 };
            let f0 = base;
            let f1 = if c == "000002" { f32::NAN } else { base + 2.0 }; // 股票 000002 全程 NaN
            let f2 = if d == 20230104 { f32::NAN } else { base + 4.0 }; // 日期 20230104 全程 NaN
            results.push(TaskResult {
                date: d,
                code: c.to_string(),
                timestamp: 0,
                facs: vec![f0, f1, f2],
            });
        }
    }
    let mut w = FactorStoreWriter::open(src.to_str().unwrap(), &names, false).unwrap();
    w.append_batch(&results).unwrap();
    w.finish_and_project(0).unwrap();
    let src_axes = FactorStoreReader::open(src.to_str().unwrap())
        .unwrap()
        .template_axes();

    // 只复制 f1：股票 000002 全 NaN → 必须靠占位行继承股票轴
    copy_subset_write(
        src.to_str().unwrap(),
        dst_stock.to_str().unwrap(),
        &["f1".to_string()],
    )
    .unwrap();
    let dst_stock_axes = FactorStoreReader::open(dst_stock.to_str().unwrap())
        .unwrap()
        .template_axes();
    assert_eq!(src_axes, dst_stock_axes, "全 NaN 股票的轴必须继承");

    // 只复制 f2：日期 20230104 全 NaN → 必须靠占位行继承日期轴
    copy_subset_write(
        src.to_str().unwrap(),
        dst_date.to_str().unwrap(),
        &["f2".to_string()],
    )
    .unwrap();
    let dst_date_axes = FactorStoreReader::open(dst_date.to_str().unwrap())
        .unwrap()
        .template_axes();
    assert_eq!(src_axes, dst_date_axes, "全 NaN 日期的轴必须继承");

    let _ = std::fs::remove_dir_all(&dir);
}
