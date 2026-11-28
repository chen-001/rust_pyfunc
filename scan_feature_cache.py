#!/home/chenzongwei/.conda/envs/chenzongwei311/bin/python
# -*- coding: utf-8 -*-
"""阶段 1 全库扫描特征持久化缓存库（Scan Feature Cache · 优化一）。

核心目标：
  把黑旋风 / 消融实验 / 伴星多体实验中最耗时的 Stage 1（从机械盘读取 640 GB ~ 23.3 TB 原始 float32 因子并计算
  50/93 视角周度 IC 矩阵与截面指纹）做成【一次扫描、百次秒读】的持久化特征缓存：
    - 单个系列体积缩小 45x ~ 90x（例如 Dijkstra 640 GB -> ~9 GB，柜员游戏 v3 1.3 TB -> ~37 GB）
    - 严格 SHA-256 指纹校验（绑定 store 路径、有效原始因子顺序、日期轴、股票轴、训练截止日、视角模式），零脏读
    - 原子写入（写完校验字节数后才落盘 meta.json），中断绝不留半成品
    - 零拷贝 memmap 或高速顺序加载：NVMe 热点区 1~5 秒加载，HDD 顺序加载 10~35 秒（vs 重扫 15~60+ 分钟）
    - 智能降维复用：请求 50 面（b0_50）时，若已有同参数的 93 面（v2_93）缓存，自动切片复用前半段，零重复扫盘
    - 严格遵守存储红线：绝不往 /home/chenzongwei 写大缓存；永久库落 /hdd/user_home_unsafe/chenzongwei/scan_feature_cache_v2，
      NVMe 热点区仅允许在 /nvme/chenzongwei/scan_feature_cache_hot 且强校验 <= 250 GiB 并预留 >= 500 GiB 安全余量。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime
import errno
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, "/home/chenzongwei/rust_pyfunc/python")
sys.path.insert(0, "/home/chenzongwei/rust_pyfunc")
sys.path.insert(0, "/home/chenzongwei/design_whatever")
sys.path.insert(0, "/home/chenzongwei")

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np

DEFAULT_HDD_CACHE_ROOT = Path("/hdd/user_home_unsafe/chenzongwei/scan_feature_cache_v2")
DEFAULT_NVME_HOT_ROOT = Path("/nvme/chenzongwei/scan_feature_cache_hot")
NVME_HOT_CAP_GIB = 250.0
NVME_MIN_FREE_GIB = 500.0
CACHE_FORMAT_VERSION = 1

_HDD_ROOT = "/hdd/user_home_unsafe/chenzongwei"
# 全部 14 个核心因子系列统一登记表（与 likui_c / likui_d / run_fullstore_super_v2 完全对齐）
SERIES_REGISTRY: dict[str, dict[str, str]] = {
    "dijkstra": {"cn_name": "Dijkstra最短路微结构", "old_ver": "dijkstra", "store_dir": f"{_HDD_ROOT}/factor_store_dijkstra"},
    "orderflow_ctx": {"cn_name": "盘口订单流上下文", "old_ver": "orderflow_ctx", "store_dir": f"{_HDD_ROOT}/factor_store_orderflow_ctx"},
    "liuren": {"cn_name": "六人定律", "old_ver": "六人定律", "store_dir": f"{_HDD_ROOT}/factor_store_六人定律"},
    "lfsr_ext2": {"cn_name": "线性反馈移位拓展二", "old_ver": "线性反馈移位存储器的非线性组合拓展二", "store_dir": f"{_HDD_ROOT}/factor_store_线性反馈移位存储器的非线性组合拓展二_direct"},
    "dagpath": {"cn_name": "有向无环图路径", "old_ver": "dagpath", "store_dir": f"{_HDD_ROOT}/factor_store_dagpath"},
    "yupei_trim": {"cn_name": "玉佩四合一精简版", "old_ver": "yupei_union_trim", "store_dir": f"{_HDD_ROOT}/factor_store_yupei_union_trim_direct"},
    "anneal_v3": {"cn_name": "柜员游戏_订单画像博弈序v3", "old_ver": "柜员游戏_订单画像博弈序v3_01", "store_dir": f"{_HDD_ROOT}/factor_store_柜员游戏_订单画像博弈序v3_01_direct"},
    "genedp_self": {"cn_name": "基因动态规划_自比对找重复", "old_ver": "基因动态规划_自比对找重复_01", "store_dir": f"{_HDD_ROOT}/factor_store_基因动态规划_自比对找重复_01_direct"},
    "anneal_peer3": {"cn_name": "柜员游戏_跨股票同伴联动03", "old_ver": "柜员游戏_跨股票同伴联动03", "store_dir": f"{_HDD_ROOT}/factor_store_柜员游戏_跨股票同伴联动03/factors"},
    "genedp_day": {"cn_name": "基因动态规划_今天对昨天", "old_ver": "基因动态规划_今天对昨天_01", "store_dir": f"{_HDD_ROOT}/factor_store_基因动态规划_今天对昨天_01_direct"},
    "genedp_mirror": {"cn_name": "基因动态规划_镜像比对", "old_ver": "基因动态规划_镜像比对_01", "store_dir": f"{_HDD_ROOT}/factor_store_基因动态规划_镜像比对_01_direct"},
    "anneal_ext1": {"cn_name": "柜员游戏_原始与超额可还原性v3", "old_ver": "柜员游戏_原始与超额可还原性v3_01", "store_dir": f"{_HDD_ROOT}/factor_store_柜员游戏_原始与超额可还原性v3_01_direct"},
    "genedp_fold": {"cn_name": "基因动态规划_买卖配对折叠_精简版", "old_ver": "基因动态规划_买卖配对折叠_精简版_01", "store_dir": f"{_HDD_ROOT}/factor_store_基因动态规划_买卖配对折叠_精简版_01_direct"},
    "combo_leak": {"cn_name": "组合泄露全历史", "old_ver": "组合泄露全历史", "store_dir": f"{_HDD_ROOT}/factor_store_组合泄露全历史_direct"},
}
CORE3_SERIES = ["dijkstra", "lfsr_ext2", "anneal_v3"]
ALL14_SERIES = list(SERIES_REGISTRY.keys())

# 数组清单：(key_name, numpy_dtype)
ARRAY_DTYPES: dict[str, str] = {
    "ic5_b10": "float32",
    "ic5_c2": "float32",
    "ic1_b10": "float32",
    "ic1_c2": "float32",
    "fp_full_i8": "int8",
    "fp_full_sc": "float32",
    "res_full_sc": "float32",
    "fp_tr_i8": "int8",
    "fp_tr_sc": "float32",
    "res_tr_sc": "float32",
    "vd5_all": "uint16",
    "vd1_all": "uint16",
}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _check_not_home_path(p: Path) -> None:
    rp = str(p.resolve())
    if rp.startswith("/home/"):
        raise ValueError(f"安全门禁拒绝：严禁将大体积扫描缓存写入系统盘 /home 目录 ({rp})")


def _dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    total = 0
    for root, _, files in os.walk(p):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _sha256_list(items: list[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_scan_fingerprint(
    *,
    series_key: str,
    store_dir: str,
    raw_names: list[str],
    valid_store_cols: np.ndarray,
    dates: np.ndarray,
    stocks: list[str],
    n_g5: int,
    n_g1: int,
    n_g5_tr: int,
    d_fp: int,
    fp_k_per_day: int,
    train_end_date: int | None,
    faces_mode: str,
    do_causal: bool,
    do_g1_10: bool,
    do_g1_c2: bool,
) -> tuple[str, dict]:
    """计算严格确定性的缓存签名与元信息，任何因子/日期/股票/参数变动都会自动换 key。"""
    spec = {
        "format_version": CACHE_FORMAT_VERSION,
        "series_key": str(series_key),
        "store_dir": str(Path(store_dir).resolve()),
        "n_raw": int(len(raw_names)),
        "raw_names_sha": _sha256_list([str(x) for x in raw_names]),
        "valid_cols_sha": _sha256_arr(np.asarray(valid_store_cols, dtype=np.int32)),
        "t_len": int(len(dates)),
        "date_start": int(dates[0]),
        "date_end": int(dates[-1]),
        "dates_sha": _sha256_arr(np.asarray(dates, dtype=np.int32)),
        "n_stocks": int(len(stocks)),
        "stocks_sha": _sha256_list([str(x) for x in stocks]),
        "n_g5": int(n_g5),
        "n_g1": int(n_g1),
        "n_g5_tr": int(n_g5_tr),
        "d_fp": int(d_fp),
        "fp_k_per_day": int(fp_k_per_day),
        "train_end_date": int(train_end_date) if train_end_date is not None else None,
        "faces_mode": str(faces_mode),
        "do_causal": bool(do_causal),
        "do_g1_10": bool(do_g1_10),
        "do_g1_c2": bool(do_g1_c2),
    }
    raw_json = json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8")
    sig = hashlib.sha256(raw_json).hexdigest()[:12]
    tr_tag = f"tr{train_end_date}" if (do_causal and train_end_date is not None) else "notr"
    g1_tag = f"g1_{int(do_g1_10)}{int(do_g1_c2)}"
    entry_name = f"{series_key}__{faces_mode}__{spec['date_start']}_{spec['date_end']}__{tr_tag}__{g1_tag}__dfp{d_fp}__{sig}"
    spec["signature"] = sig
    spec["entry_name"] = entry_name
    return entry_name, spec


def _verify_entry_dir(entry_dir: Path, expected_spec: dict) -> dict | None:
    meta_p = entry_dir / "meta.json"
    if not meta_p.is_file():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if meta.get("signature") != expected_spec["signature"]:
        return None
    if meta.get("format_version") != CACHE_FORMAT_VERSION:
        return None
    arr_info = meta.get("arrays", {})
    if not arr_info:
        return None
    for k, info in arr_info.items():
        fp = entry_dir / info["file"]
        if not fp.is_file():
            return None
        if os.path.getsize(fp) != int(info["nbytes"]):
            return None
    return meta


def find_existing_cache_dir(
    entry_name: str,
    expected_spec: dict,
    *,
    hdd_root: Path = DEFAULT_HDD_CACHE_ROOT,
    nvme_root: Path = DEFAULT_NVME_HOT_ROOT,
    allow_slice_from_v2_93: bool = True,
) -> tuple[Path | None, dict | None, bool]:
    """按 NVMe 热点区 -> HDD 永久区顺序查找精确匹配的缓存；若请求 b0_50 且存在同签名 v2_93，支持零重扫切片复用。"""
    # 1. 精确命中（优先 NVMe 热点区）
    for root in (nvme_root, hdd_root):
        cand = root / entry_name
        meta = _verify_entry_dir(cand, expected_spec)
        if meta is not None:
            return cand, meta, False

    # 2. 智能降维复用：请求 b0_50 时，自动查找同一份数据的 v2_93 缓存
    if allow_slice_from_v2_93 and expected_spec["faces_mode"] == "b0_50":
        up_spec = dict(expected_spec)
        up_spec["faces_mode"] = "v2_93"
        up_spec.pop("signature", None)
        up_spec.pop("entry_name", None)
        up_sig = hashlib.sha256(json.dumps(up_spec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
        tr_tag = f"tr{up_spec['train_end_date']}" if (up_spec["do_causal"] and up_spec["train_end_date"] is not None) else "notr"
        g1_tag = f"g1_{int(up_spec['do_g1_10'])}{int(up_spec['do_g1_c2'])}"
        up_name = f"{up_spec['series_key']}__v2_93__{up_spec['date_start']}_{up_spec['date_end']}__{tr_tag}__{g1_tag}__dfp{up_spec['d_fp']}__{up_sig}"
        up_spec["signature"] = up_sig
        up_spec["entry_name"] = up_name
        for root in (nvme_root, hdd_root):
            cand = root / up_name
            meta = _verify_entry_dir(cand, up_spec)
            if meta is not None:
                return cand, meta, True

    return None, None, False


_NETWORK_FS_MAGICS = (0x6969, 0xFF534D42, 0xFE534D42)  # NFS / CIFS / SMB2，与 src/storage_policy.rs 一致
_SYNC_FILE_RANGE_WAIT_BEFORE = 1
_SYNC_FILE_RANGE_WRITE = 2


class _StatFS(ctypes.Structure):
    # Linux x86_64/arm64 struct statfs 首字段为 __fsword_t f_type (c_long)，保留充裕填充位避免越界
    _fields_ = [("f_type", ctypes.c_long), ("_pad", ctypes.c_byte * 248)]


def _init_linux_io_funcs():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except Exception:
        return None, None
    statfs_fn = getattr(libc, "statfs", None)
    if statfs_fn is not None:
        statfs_fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(_StatFS)]
        statfs_fn.restype = ctypes.c_int
    sfr_fn = getattr(libc, "sync_file_range", None)
    if sfr_fn is not None:
        sfr_fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
        sfr_fn.restype = ctypes.c_int
    return statfs_fn, sfr_fn


_LIBC_STATFS, _LIBC_SYNC_FILE_RANGE = _init_linux_io_funcs()


def _is_network_fs(path: Path) -> bool:
    """检测路径所在真实挂载文件系统是否为网络盘（statfs 判 0x6969 / 0xff534d42 / 0xfe534d42，与 storage_policy.rs 一致）。"""
    if _LIBC_STATFS is None:
        return False
    existing = Path(path)
    while not existing.exists():
        parent = existing.parent
        if parent == existing:
            existing = Path(".")
            break
        existing = parent
    st = _StatFS()
    try:
        rc = _LIBC_STATFS(os.fsencode(str(existing)), ctypes.byref(st))
    except OSError:
        return False
    if rc != 0:
        return False
    f_type = int(st.f_type) & 0xFFFFFFFFFFFFFFFF
    return f_type in _NETWORK_FS_MAGICS


def _write_array_nocache(
    fpath: Path,
    arr: np.ndarray,
    chunk_bytes: int = 64 * 1024 * 1024,
    *,
    is_network: bool | None = None,
) -> int:
    """分块顺序落盘并及时释放 OS 页缓存，防止大体积缓存写出时撑爆 cgroup 文件缓存额度。

    - 网络盘（NFS/SMB）：保持每 64 MiB `fdatasync` + `POSIX_FADV_DONTNEED`，严守 NAS 同步步长红线；
    - 本地盘（如 /hdd Btrfs）：严禁每 64 MiB 触发 Btrfs 全局事务提交；改为每 256 MiB 调非阻塞
      `sync_file_range(WRITE)` 并对前一段执行 `WAIT_BEFORE` + `POSIX_FADV_DONTNEED`（单文件页缓存稳控 <= 512 MiB），
      仅在单文件写完末尾调 1 次 `fdatasync` + `POSIX_FADV_DONTNEED`。
    """
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    total = len(mv)
    net_fs = _is_network_fs(fpath) if is_network is None else bool(is_network)
    fd = os.open(fpath, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o664)
    try:
        if net_fs:
            off = 0
            while off < total:
                end = min(total, off + chunk_bytes)
                sub = mv[off:end]
                pos = 0
                while pos < len(sub):
                    n = os.write(fd, sub[pos:])
                    if n <= 0:
                        raise OSError(f"写入缓存文件中断: {fpath} offset={off + pos}")
                    pos += n
                try:
                    os.fdatasync(fd)
                    os.posix_fadvise(fd, off, end - off, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                off = end
        else:
            win_bytes = 256 * 1024 * 1024
            off = 0
            prev_off = 0
            prev_len = 0
            while off < total:
                end = min(total, off + win_bytes)
                seg_len = end - off
                sub = mv[off:end]
                pos = 0
                while pos < len(sub):
                    n = os.write(fd, sub[pos:])
                    if n <= 0:
                        raise OSError(f"写入缓存文件中断: {fpath} offset={off + pos}")
                    pos += n
                if _LIBC_SYNC_FILE_RANGE is not None:
                    _LIBC_SYNC_FILE_RANGE(fd, off, seg_len, _SYNC_FILE_RANGE_WRITE)
                    if prev_len > 0:
                        _LIBC_SYNC_FILE_RANGE(fd, prev_off, prev_len, _SYNC_FILE_RANGE_WAIT_BEFORE)
                        try:
                            os.posix_fadvise(fd, prev_off, prev_len, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
                prev_off = off
                prev_len = seg_len
                off = end
            try:
                os.fdatasync(fd)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EROFS, errno.ENOSYS):
                    raise
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)
    return total


def save_scan_cache(
    entry_name: str,
    spec: dict,
    arrays: dict[str, np.ndarray | None],
    *,
    cache_root: Path = DEFAULT_HDD_CACHE_ROOT,
    scan_elapsed_sec: float | None = None,
    min_free_gib: float = 500.0,
) -> Path:
    """原子化落盘 Stage 1 扫描数组（原始二进制，不污染页缓存，支持后续秒级 memmap 或顺序加载）。"""
    _check_not_home_path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    need_bytes = sum(
        int(a.size) * int(np.dtype(ARRAY_DTYPES[k]).itemsize)
        for k, a in arrays.items()
        if a is not None and k in ARRAY_DTYPES
    )
    free_gib = shutil.disk_usage(cache_root).free / (1024**3)
    need_gib = need_bytes / (1024**3)
    if free_gib - need_gib < min_free_gib:
        raise RuntimeError(
            f"扫描缓存目标盘剩余空间不足安全余量: {cache_root} 空闲 {free_gib:.1f} GiB - 需写 {need_gib:.1f} GiB < 最低保留 {min_free_gib:.0f} GiB"
        )
    final_dir = cache_root / entry_name
    tmp_dir = cache_root / f".{entry_name}.tmp_{os.getpid()}_{int(time.time())}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    is_net = _is_network_fs(cache_root)
    arr_meta: dict[str, dict] = {}
    tot_bytes = 0
    try:
        ordered_keys: list[str] = []
        write_items: list[tuple[str, np.ndarray, str, Path]] = []
        for k, arr in arrays.items():
            if arr is None:
                continue
            if k not in ARRAY_DTYPES:
                raise KeyError(f"未知缓存数组键: {k}")
            a = np.ascontiguousarray(arr, dtype=np.dtype(ARRAY_DTYPES[k]))
            fname = f"{k}.bin"
            fpath = tmp_dir / fname
            ordered_keys.append(k)
            write_items.append((k, a, fname, fpath))

        def _write_one(item: tuple[str, np.ndarray, str, Path]) -> tuple[str, dict, int]:
            k_i, a_i, fname_i, fpath_i = item
            sz_i = _write_array_nocache(fpath_i, a_i, is_network=is_net)
            assert os.path.getsize(fpath_i) == sz_i, f"写入长度校验失败: {fpath_i}"
            meta_i = {
                "file": fname_i,
                "dtype": str(a_i.dtype),
                "shape": [int(x) for x in a_i.shape],
                "nbytes": sz_i,
            }
            return k_i, meta_i, sz_i

        results_map: dict[str, tuple[dict, int]] = {}
        if not is_net and len(write_items) > 1:
            # 本地盘并发写出（按体积降序调度，避免大文件拖尾；保持 3 路写流兼顾机械盘带宽与低页缓存）
            sched_items = sorted(write_items, key=lambda x: int(x[1].nbytes), reverse=True)
            with ThreadPoolExecutor(max_workers=min(3, len(sched_items))) as ex:
                futs = [ex.submit(_write_one, it) for it in sched_items]
                for fut in futs:
                    k_r, meta_r, sz_r = fut.result()
                    results_map[k_r] = (meta_r, sz_r)
        else:
            for it in write_items:
                k_r, meta_r, sz_r = _write_one(it)
                results_map[k_r] = (meta_r, sz_r)

        for k in ordered_keys:
            meta_r, sz_r = results_map[k]
            arr_meta[k] = meta_r
            tot_bytes += sz_r

        meta_out = {
            **spec,
            "created_at": _now_str(),
            "total_bytes": tot_bytes,
            "total_gib": round(tot_bytes / (1024**3), 3),
            "scan_elapsed_sec": round(float(scan_elapsed_sec), 1) if scan_elapsed_sec is not None else None,
            "save_elapsed_sec": round(time.perf_counter() - t0, 2),
            "arrays": arr_meta,
        }
        (tmp_dir / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

        if final_dir.exists():
            backup_dir = cache_root / f".{entry_name}.old_{os.getpid()}"
            os.replace(final_dir, backup_dir)
            try:
                os.replace(tmp_dir, final_dir)
            finally:
                shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, final_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return final_dir


def load_scan_cache(
    entry_dir: Path,
    meta: dict,
    *,
    slice_to_b0: bool = False,
    use_mmap: bool = False,
    keys_needed: set[str] | None = None,
) -> dict[str, np.ndarray | None]:
    """从缓存目录高速加载扫描特征数组（支持 memmap 瞬时映射或顺序加载到连续内存）。"""
    t0 = time.perf_counter()
    n_raw = int(meta["n_raw"])
    m_b0 = n_raw * 50
    out: dict[str, np.ndarray | None] = {k: None for k in ARRAY_DTYPES}
    arr_info = meta["arrays"]

    for k, info in arr_info.items():
        if keys_needed is not None and k not in keys_needed:
            continue
        fp = entry_dir / info["file"]
        dt = np.dtype(info["dtype"])
        shape = tuple(int(x) for x in info["shape"])
        if use_mmap:
            mm = np.memmap(fp, dtype=dt, mode="r", shape=shape)
            out[k] = mm[:m_b0] if slice_to_b0 else mm
        else:
            if slice_to_b0:
                new_shape = (m_b0,) + shape[1:]
                count = int(np.prod(new_shape))
                arr = np.fromfile(fp, dtype=dt, count=count).reshape(new_shape)
                out[k] = np.ascontiguousarray(arr)
            else:
                arr = np.fromfile(fp, dtype=dt).reshape(shape)
                out[k] = arr
    out["_load_sec"] = round(time.perf_counter() - t0, 2)  # type: ignore[assignment]
    out["_cache_dir"] = str(entry_dir)  # type: ignore[assignment]
    out["_cache_hit"] = True  # type: ignore[assignment]
    out["_sliced_from_v2_93"] = bool(slice_to_b0)  # type: ignore[assignment]
    return out


def promote_cache_to_nvme(
    entry_name: str,
    *,
    hdd_root: Path = DEFAULT_HDD_CACHE_ROOT,
    nvme_root: Path = DEFAULT_NVME_HOT_ROOT,
) -> Path:
    """将指定系列的缓存安全拷贝到 /nvme 热点区（强校验 <= 250 GiB 且预留 >= 500 GiB 空余）。"""
    _check_not_home_path(nvme_root)
    src = hdd_root / entry_name
    if not (src / "meta.json").is_file():
        raise FileNotFoundError(f"HDD 缓存不存在: {src}")
    dst = nvme_root / entry_name
    if (dst / "meta.json").is_file():
        return dst

    nvme_root.mkdir(parents=True, exist_ok=True)
    entry_bytes = _dir_size_bytes(src)
    cur_hot_bytes = _dir_size_bytes(nvme_root)
    free_bytes = shutil.disk_usage(nvme_root).free
    entry_gib = entry_bytes / (1024**3)
    cur_hot_gib = cur_hot_bytes / (1024**3)
    free_gib = free_bytes / (1024**3)

    if cur_hot_gib + entry_gib > NVME_HOT_CAP_GIB:
        raise RuntimeError(
            f"NVMe 热点缓存超配额: 当前 {cur_hot_gib:.1f} GiB + 新增 {entry_gib:.1f} GiB > 上限 {NVME_HOT_CAP_GIB:.0f} GiB，请先清理旧热点"
        )
    if free_gib - entry_gib < NVME_MIN_FREE_GIB:
        raise RuntimeError(
            f"NVMe 剩余空间不足安全余量: 当前空闲 {free_gib:.1f} GiB - 新增 {entry_gib:.1f} GiB < 最低保留 {NVME_MIN_FREE_GIB:.0f} GiB"
        )

    tmp = nvme_root / f".{entry_name}.cp_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    os.replace(tmp, dst)
    return dst


def load_or_build_series_scan_cache(
    *,
    series_key: str,
    store_dir: str,
    lib_sf: ctypes.CDLL,
    lib_v2: ctypes.CDLL,
    store_handle: int,
    ctx_full: dict,
    ctx_tr: dict | None,
    ind_mat: np.ndarray | None,
    raw_names: list[str],
    valid_store_cols: np.ndarray,
    faces_mode: str = "v2_93",
    do_causal: bool = True,
    do_g1_10: bool = False,
    do_g1_c2: bool = False,
    batch_size: int = 768,
    double_buffer: bool = True,
    hdd_root: Path = DEFAULT_HDD_CACHE_ROOT,
    nvme_root: Path = DEFAULT_NVME_HOT_ROOT,
    use_mmap: bool = False,
    promote_nvme: bool = False,
    log_fn=print,
) -> dict[str, np.ndarray | None]:
    """统一入口：命中缓存则秒级加载；未命中则执行双缓冲全库扫描并自动落盘缓存，后续实验直接秒读。"""
    from rust_pyfunc.super_factor import ptr_f32, ptr_i8, ptr_i32, ptr_u8, ptr_u16

    assert faces_mode in ("v2_93", "b0_50")
    if faces_mode == "v2_93":
        assert ind_mat is not None, "v2_93 模式需要传入 ind_mat"

    n_raw = len(raw_names)
    t_len = int(ctx_full["t_len"])
    n_stocks = int(ctx_full["n_stocks"])
    n_g1 = int(ctx_full["n_g1"])
    n_g5 = int(ctx_full["n_g5"])
    n_g5_tr = int(ctx_tr["n_g5"]) if (do_causal and ctx_tr is not None) else 0
    n_g1_tr = int(ctx_tr["n_g1"]) if (do_causal and ctx_tr is not None) else 0
    d_fp = int(ctx_full["d_fp"])
    train_end_date = int(ctx_tr["dates"][ctx_tr["t_eval_len"] - 1]) if (do_causal and ctx_tr is not None) else None

    entry_name, spec = compute_scan_fingerprint(
        series_key=series_key,
        store_dir=store_dir,
        raw_names=raw_names,
        valid_store_cols=valid_store_cols,
        dates=ctx_full["dates"],
        stocks=[str(s) for s in ctx_full["stocks"]],
        n_g5=n_g5,
        n_g1=n_g1,
        n_g5_tr=n_g5_tr,
        d_fp=d_fp,
        fp_k_per_day=int(ctx_full["fp_k_per_day"]),
        train_end_date=train_end_date,
        faces_mode=faces_mode,
        do_causal=do_causal,
        do_g1_10=do_g1_10,
        do_g1_c2=do_g1_c2,
    )

    hit_dir, hit_meta, is_sliced = find_existing_cache_dir(
        entry_name, spec, hdd_root=hdd_root, nvme_root=nvme_root, allow_slice_from_v2_93=True
    )
    if hit_dir is not None and hit_meta is not None:
        log_fn(
            f"  [扫描缓存命中!] {hit_dir} ({hit_meta['total_gib']:.2f} GiB"
            f"{', 从93面切片复用50面' if is_sliced else ''}) -> 秒级加载中..."
        )
        res = load_scan_cache(hit_dir, hit_meta, slice_to_b0=is_sliced, use_mmap=use_mmap)
        log_fn(f"  [扫描缓存加载完成] 耗时 {res['_load_sec']}s（跳过 100% 阶段 1 机械盘扫描！）")
        return res

    # 未命中：执行双缓冲全库扫描并自动落盘缓存
    t_s1 = time.perf_counter()
    m_b0 = n_raw * 50
    m_tot = (2 * m_b0) if faces_mode == "v2_93" else m_b0
    log_fn(f"  [扫描缓存未命中] 执行全库扫描 ({series_key}: {n_raw:,} 因子, 模式={faces_mode}, 双缓冲={double_buffer}) 并将自动落盘缓存...")

    ic5_b10 = np.empty((m_tot, n_g5), dtype=np.float32)
    ic5_c2 = np.empty((m_tot, n_g5), dtype=np.float32)
    ic1_b10 = np.empty((m_tot, n_g1), dtype=np.float32) if do_g1_10 else None
    ic1_c2 = np.empty((m_tot, n_g1), dtype=np.float32) if do_g1_c2 else None
    fp_full_i8 = np.empty((m_tot, d_fp), dtype=np.int8)
    fp_full_sc = np.empty(m_tot, dtype=np.float32)
    res_full_sc = np.empty(m_tot, dtype=np.float32)
    vd5_all = np.empty(m_tot, dtype=np.uint16)
    vd1_all = np.empty(m_tot, dtype=np.uint16) if do_g1_10 else None

    if do_causal and ctx_tr is not None:
        fp_tr_i8 = np.empty((m_tot, d_fp), dtype=np.int8)
        fp_tr_sc = np.empty(m_tot, dtype=np.float32)
        res_tr_sc = np.empty(m_tot, dtype=np.float32)
        fp_g1_map_tr_full = np.full(n_g1, -1, dtype=np.int32)
        fp_g1_map_tr_full[:n_g1_tr] = ctx_tr["fp_g1_map"]
    else:
        fp_tr_i8 = fp_tr_sc = res_tr_sc = fp_g1_map_tr_full = None

    bs = min(int(batch_size), n_raw)
    n_bufs = 2 if double_buffer else 1
    ru_bufs = [np.empty((bs, t_len, n_stocks), dtype=np.uint16) for _ in range(n_bufs)]
    fu_bufs = [np.empty((bs, t_len, n_stocks), dtype=np.uint16) for _ in range(n_bufs)]
    batches = [(r0, min(n_raw, r0 + bs)) for r0 in range(0, n_raw, bs)]

    def _load_batch(b_idx: int, slot: int) -> int:
        r0, r1 = batches[b_idx]
        st_cols = np.ascontiguousarray(valid_store_cols[r0:r1], dtype=np.int32)
        return int(
            lib_sf.sf_load_and_rank_store_cols_u16(
                ctypes.c_void_p(store_handle), ptr_i32(st_cols), r1 - r0,
                ptr_u16(ru_bufs[slot]), ptr_u16(fu_bufs[slot]),
            )
        )

    t_comp_tot = 0.0
    if double_buffer and len(batches) > 1:
        assert _load_batch(0, 0) == 0, "batch 0 IO 失败"
        with ThreadPoolExecutor(max_workers=1) as io_ex:
            for bi, (r0, r1) in enumerate(batches):
                cur_s = bi & 1
                nxt_s = 1 - cur_s
                fut = io_ex.submit(_load_batch, bi + 1, nxt_s) if (bi + 1 < len(batches)) else None
                nb = r1 - r0
                tc0 = time.perf_counter()
                rc0 = lib_v2.sb_scan_batch_b0_50faces_dual_g5g1(
                    ptr_u16(ru_bufs[cur_s]), ptr_u16(fu_bufs[cur_s]), nb, t_len, n_stocks, ptr_u8(ctx_full["win_len_turn"]),
                    ctx_full["n_b10"], ctx_full["n_c2"], 1, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 1 if do_causal else 0, n_g5_tr,
                    ptr_i32(ctx_full["g1_rows"]), n_g1, ptr_u8(ctx_full["ev_g1"]), ptr_f32(ctx_full["q14_g1"]), ptr_f32(ctx_full["ret1_ord"]),
                    ptr_i32(ctx_full["g5_from_g1"]), n_g5, ptr_u8(ctx_full["ev_g5"]), ptr_f32(ctx_full["q14_g5"]), ptr_f32(ctx_full["ret5_ord"]),
                    ptr_i32(ctx_full["fp_g1_map"]), ptr_i32(ctx_full["fp_stock_idx"]),
                    ptr_i32(fp_g1_map_tr_full) if do_causal else None,
                    ptr_i32(ctx_tr["fp_stock_idx"]) if (do_causal and ctx_tr is not None) else None,
                    ctx_full["n_fp_dates"], ctx_full["fp_k_per_day"], r0,
                    ptr_f32(ic5_b10), ptr_f32(ic5_c2),
                    ptr_f32(ic1_b10) if do_g1_10 else None, ptr_f32(ic1_c2) if do_g1_c2 else None,
                    ptr_i8(fp_full_i8), ptr_f32(fp_full_sc), ptr_f32(res_full_sc),
                    ptr_i8(fp_tr_i8) if do_causal else None, ptr_f32(fp_tr_sc) if do_causal else None, ptr_f32(res_tr_sc) if do_causal else None,
                    ptr_u16(vd5_all), ptr_u16(vd1_all) if do_g1_10 else None,
                )
                assert rc0 == 0, f"B0 scan 失败 rc={rc0}"
                if faces_mode == "v2_93":
                    rc1 = lib_v2.sb_scan_batch_new43_dual_g5g1(
                        ptr_u16(ru_bufs[cur_s]), ptr_u16(fu_bufs[cur_s]), ptr_i8(ind_mat), nb, t_len, n_stocks, ptr_u8(ctx_full["win_len_turn"]),
                        ctx_full["n_b10"], ctx_full["n_c2"], 1, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 1 if do_causal else 0, n_g5_tr,
                        ptr_i32(ctx_full["g1_rows"]), n_g1, ptr_u8(ctx_full["ev_g1"]), ptr_f32(ctx_full["q14_g1"]), ptr_f32(ctx_full["ret1_ord"]),
                        ptr_i32(ctx_full["g5_from_g1"]), n_g5, ptr_u8(ctx_full["ev_g5"]), ptr_f32(ctx_full["q14_g5"]), ptr_f32(ctx_full["ret5_ord"]),
                        ptr_i32(ctx_full["fp_g1_map"]), ptr_i32(ctx_full["fp_stock_idx"]),
                        ptr_i32(fp_g1_map_tr_full) if do_causal else None,
                        ptr_i32(ctx_tr["fp_stock_idx"]) if (do_causal and ctx_tr is not None) else None,
                        ctx_full["n_fp_dates"], ctx_full["fp_k_per_day"], n_raw + r0,
                        ptr_f32(ic5_b10), ptr_f32(ic5_c2),
                        ptr_f32(ic1_b10) if do_g1_10 else None, ptr_f32(ic1_c2) if do_g1_c2 else None,
                        ptr_i8(fp_full_i8), ptr_f32(fp_full_sc), ptr_f32(res_full_sc),
                        ptr_i8(fp_tr_i8) if do_causal else None, ptr_f32(fp_tr_sc) if do_causal else None, ptr_f32(res_tr_sc) if do_causal else None,
                        ptr_u16(vd5_all), ptr_u16(vd1_all) if do_g1_10 else None,
                    )
                    assert rc1 == 0, f"New43 scan 失败 rc={rc1}"
                t_comp_tot += time.perf_counter() - tc0
                if fut is not None:
                    assert fut.result() == 0, f"预读 batch {bi+1} 失败"
                if (bi + 1) % 5 == 0 or (bi + 1) == len(batches):
                    el = time.perf_counter() - t_s1
                    log_fn(f"    [扫描 {bi+1:2d}/{len(batches)}] {r1:,}/{n_raw:,} ({r1*100/n_raw:5.1f}%) | 墙钟={el:.1f}s 计算={t_comp_tot:.1f}s")
    else:
        for bi, (r0, r1) in enumerate(batches):
            assert _load_batch(bi, 0) == 0
            nb = r1 - r0
            rc0 = lib_v2.sb_scan_batch_b0_50faces_dual_g5g1(
                ptr_u16(ru_bufs[0]), ptr_u16(fu_bufs[0]), nb, t_len, n_stocks, ptr_u8(ctx_full["win_len_turn"]),
                ctx_full["n_b10"], ctx_full["n_c2"], 1, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 1 if do_causal else 0, n_g5_tr,
                ptr_i32(ctx_full["g1_rows"]), n_g1, ptr_u8(ctx_full["ev_g1"]), ptr_f32(ctx_full["q14_g1"]), ptr_f32(ctx_full["ret1_ord"]),
                ptr_i32(ctx_full["g5_from_g1"]), n_g5, ptr_u8(ctx_full["ev_g5"]), ptr_f32(ctx_full["q14_g5"]), ptr_f32(ctx_full["ret5_ord"]),
                ptr_i32(ctx_full["fp_g1_map"]), ptr_i32(ctx_full["fp_stock_idx"]),
                ptr_i32(fp_g1_map_tr_full) if do_causal else None,
                ptr_i32(ctx_tr["fp_stock_idx"]) if (do_causal and ctx_tr is not None) else None,
                ctx_full["n_fp_dates"], ctx_full["fp_k_per_day"], r0,
                ptr_f32(ic5_b10), ptr_f32(ic5_c2),
                ptr_f32(ic1_b10) if do_g1_10 else None, ptr_f32(ic1_c2) if do_g1_c2 else None,
                ptr_i8(fp_full_i8), ptr_f32(fp_full_sc), ptr_f32(res_full_sc),
                ptr_i8(fp_tr_i8) if do_causal else None, ptr_f32(fp_tr_sc) if do_causal else None, ptr_f32(res_tr_sc) if do_causal else None,
                ptr_u16(vd5_all), ptr_u16(vd1_all) if do_g1_10 else None,
            )
            assert rc0 == 0
            if faces_mode == "v2_93":
                rc1 = lib_v2.sb_scan_batch_new43_dual_g5g1(
                    ptr_u16(ru_bufs[0]), ptr_u16(fu_bufs[0]), ptr_i8(ind_mat), nb, t_len, n_stocks, ptr_u8(ctx_full["win_len_turn"]),
                    ctx_full["n_b10"], ctx_full["n_c2"], 1, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 1 if do_causal else 0, n_g5_tr,
                    ptr_i32(ctx_full["g1_rows"]), n_g1, ptr_u8(ctx_full["ev_g1"]), ptr_f32(ctx_full["q14_g1"]), ptr_f32(ctx_full["ret1_ord"]),
                    ptr_i32(ctx_full["g5_from_g1"]), n_g5, ptr_u8(ctx_full["ev_g5"]), ptr_f32(ctx_full["q14_g5"]), ptr_f32(ctx_full["ret5_ord"]),
                    ptr_i32(ctx_full["fp_g1_map"]), ptr_i32(ctx_full["fp_stock_idx"]),
                    ptr_i32(fp_g1_map_tr_full) if do_causal else None,
                    ptr_i32(ctx_tr["fp_stock_idx"]) if (do_causal and ctx_tr is not None) else None,
                    ctx_full["n_fp_dates"], ctx_full["fp_k_per_day"], n_raw + r0,
                    ptr_f32(ic5_b10), ptr_f32(ic5_c2),
                    ptr_f32(ic1_b10) if do_g1_10 else None, ptr_f32(ic1_c2) if do_g1_c2 else None,
                    ptr_i8(fp_full_i8), ptr_f32(fp_full_sc), ptr_f32(res_full_sc),
                    ptr_i8(fp_tr_i8) if do_causal else None, ptr_f32(fp_tr_sc) if do_causal else None, ptr_f32(res_tr_sc) if do_causal else None,
                    ptr_u16(vd5_all), ptr_u16(vd1_all) if do_g1_10 else None,
                )
                assert rc1 == 0

    del ru_bufs, fu_bufs
    gc.collect()
    scan_sec = time.perf_counter() - t_s1

    out_arrays: dict[str, np.ndarray | None] = {
        "ic5_b10": ic5_b10, "ic5_c2": ic5_c2, "ic1_b10": ic1_b10, "ic1_c2": ic1_c2,
        "fp_full_i8": fp_full_i8, "fp_full_sc": fp_full_sc, "res_full_sc": res_full_sc,
        "fp_tr_i8": fp_tr_i8, "fp_tr_sc": fp_tr_sc, "res_tr_sc": res_tr_sc,
        "vd5_all": vd5_all, "vd1_all": vd1_all,
    }
    saved_dir = save_scan_cache(entry_name, spec, out_arrays, cache_root=hdd_root, scan_elapsed_sec=scan_sec)
    tot_gib = _dir_size_bytes(saved_dir) / (1024**3)
    log_fn(f"  [扫描缓存已持久化] {saved_dir} ({tot_gib:.2f} GiB, 原扫耗时={scan_sec/60:.1f}m；今后同库研究秒读跳过全库扫描！)")
    final_dir = saved_dir
    if promote_nvme:
        try:
            hot_dir = promote_cache_to_nvme(entry_name, hdd_root=hdd_root, nvme_root=nvme_root)
            final_dir = hot_dir
            log_fn(f"  [已提升至 NVMe 热点区] {hot_dir}")
        except RuntimeError as exc:
            log_fn(f"  [NVMe 热点区跳过（保留 HDD 永久缓存）] {exc}")
    out_arrays["_cache_dir"] = str(final_dir)  # type: ignore[assignment]
    out_arrays["_load_sec"] = round(scan_sec, 2)  # type: ignore[assignment]
    out_arrays["_sliced_from_v2_93"] = False  # type: ignore[assignment]
    return out_arrays


def _pwrite_all(fd: int, arr: np.ndarray, offset: int) -> None:
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    total = len(mv)
    written = 0
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"pwrite 写入中断: offset={offset + written}, total={total}")
        written += n


def build_series_scan_cache_streaming(
    *,
    series_key: str,
    store_dir: str,
    lib_sf: ctypes.CDLL,
    lib_v2: ctypes.CDLL,
    store_handle: int,
    ctx_full: dict,
    ctx_tr: dict | None,
    ind_mat: np.ndarray | None,
    raw_names: list[str],
    valid_store_cols: np.ndarray,
    faces_mode: str = "v2_93",
    do_causal: bool = True,
    do_g1_10: bool = False,
    do_g1_c2: bool = False,
    batch_size: int = 512,
    double_buffer: bool = True,
    hdd_root: Path = DEFAULT_HDD_CACHE_ROOT,
    nvme_root: Path = DEFAULT_NVME_HOT_ROOT,
    promote_nvme: bool = False,
    min_hdd_free_gib: float = 500.0,
    log_fn=print,
) -> tuple[Path, bool]:
    """低内存流式落盘构建器：每批只占 ~1.6 GiB 输出缓冲并直接顺序写入 HDD 临时文件，
    即使 14.4 万因子（918 GiB 缓存）的 combo_leak 也能在 <30 GiB 内存内零 OOM 风险安全建完，
    且输出文件与 save_scan_cache 逐字节等价。返回 (cache_dir, already_existed)。"""
    from rust_pyfunc.super_factor import ptr_f32, ptr_i8, ptr_i32, ptr_u8, ptr_u16

    assert faces_mode in ("v2_93", "b0_50")
    if faces_mode == "v2_93":
        assert ind_mat is not None, "v2_93 模式需要传入 ind_mat"

    n_raw = len(raw_names)
    t_len = int(ctx_full["t_len"])
    n_stocks = int(ctx_full["n_stocks"])
    n_g1 = int(ctx_full["n_g1"])
    n_g5 = int(ctx_full["n_g5"])
    n_g5_tr = int(ctx_tr["n_g5"]) if (do_causal and ctx_tr is not None) else 0
    n_g1_tr = int(ctx_tr["n_g1"]) if (do_causal and ctx_tr is not None) else 0
    d_fp = int(ctx_full["d_fp"])
    train_end_date = int(ctx_tr["dates"][ctx_tr["t_eval_len"] - 1]) if (do_causal and ctx_tr is not None) else None

    entry_name, spec = compute_scan_fingerprint(
        series_key=series_key,
        store_dir=store_dir,
        raw_names=raw_names,
        valid_store_cols=valid_store_cols,
        dates=ctx_full["dates"],
        stocks=[str(s) for s in ctx_full["stocks"]],
        n_g5=n_g5,
        n_g1=n_g1,
        n_g5_tr=n_g5_tr,
        d_fp=d_fp,
        fp_k_per_day=int(ctx_full["fp_k_per_day"]),
        train_end_date=train_end_date,
        faces_mode=faces_mode,
        do_causal=do_causal,
        do_g1_10=do_g1_10,
        do_g1_c2=do_g1_c2,
    )

    hit_dir, hit_meta, is_sliced = find_existing_cache_dir(
        entry_name, spec, hdd_root=hdd_root, nvme_root=nvme_root, allow_slice_from_v2_93=False
    )
    if hit_dir is not None and hit_meta is not None and not is_sliced:
        log_fn(f"  [扫描缓存已存在，跳过重扫] {hit_dir} ({hit_meta['total_gib']:.2f} GiB)")
        if promote_nvme and str(hit_dir).startswith(str(hdd_root)):
            try:
                hd = promote_cache_to_nvme(entry_name, hdd_root=hdd_root, nvme_root=nvme_root)
                log_fn(f"  [已提升至 NVMe 热点区] {hd}")
                return hd, True
            except RuntimeError as exc:
                log_fn(f"  [NVMe 热点区跳过（保留 HDD 永久缓存）] {exc}")
        return hit_dir, True

    _check_not_home_path(hdd_root)
    hdd_root.mkdir(parents=True, exist_ok=True)

    m_b0 = n_raw * 50
    m_tot = (2 * m_b0) if faces_mode == "v2_93" else m_b0
    has_tr = bool(do_causal and ctx_tr is not None)

    active_specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {
        "ic5_b10": ((m_tot, n_g5), np.dtype("float32")),
        "ic5_c2": ((m_tot, n_g5), np.dtype("float32")),
        "fp_full_i8": ((m_tot, d_fp), np.dtype("int8")),
        "fp_full_sc": ((m_tot,), np.dtype("float32")),
        "res_full_sc": ((m_tot,), np.dtype("float32")),
        "vd5_all": ((m_tot,), np.dtype("uint16")),
    }
    if do_g1_10:
        active_specs["ic1_b10"] = ((m_tot, n_g1), np.dtype("float32"))
        active_specs["vd1_all"] = ((m_tot,), np.dtype("uint16"))
    if do_g1_c2:
        active_specs["ic1_c2"] = ((m_tot, n_g1), np.dtype("float32"))
    if has_tr:
        active_specs["fp_tr_i8"] = ((m_tot, d_fp), np.dtype("int8"))
        active_specs["fp_tr_sc"] = ((m_tot,), np.dtype("float32"))
        active_specs["res_tr_sc"] = ((m_tot,), np.dtype("float32"))

    tot_bytes = sum(int(np.prod(sh)) * int(dt.itemsize) for sh, dt in active_specs.values())
    tot_gib = tot_bytes / (1024**3)
    free_gib = shutil.disk_usage(hdd_root).free / (1024**3)
    if free_gib - tot_gib < min_hdd_free_gib:
        raise RuntimeError(
            f"HDD 剩余空间不足安全余量: 当前空闲 {free_gib:.1f} GiB - 需写 {tot_gib:.1f} GiB < 最低保留 {min_hdd_free_gib:.0f} GiB"
        )

    bs = min(int(batch_size), n_raw)
    rows_cap = bs * 50
    t_s1 = time.perf_counter()
    log_fn(
        f"  [流式低内存扫描落盘] {series_key}: {n_raw:,} 原始因子, 模式={faces_mode}, "
        f"预计体积={tot_gib:.2f} GiB, 批大小={bs}, 双缓冲={double_buffer} (HDD 当前余量={free_gib:.0f} GiB)"
    )

    final_dir = hdd_root / entry_name
    tmp_dir = hdd_root / f".{entry_name}.stream_{os.getpid()}_{int(time.time())}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    fds: dict[str, int] = {}
    row_bytes: dict[str, int] = {}
    arr_meta: dict[str, dict] = {}
    try:
        for k, (sh, dt) in active_specs.items():
            nbytes = int(np.prod(sh)) * int(dt.itemsize)
            rb = int(np.prod(sh[1:])) * int(dt.itemsize) if len(sh) > 1 else int(dt.itemsize)
            row_bytes[k] = rb
            fname = f"{k}.bin"
            fp = tmp_dir / fname
            fd = os.open(fp, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o664)
            os.ftruncate(fd, nbytes)
            fds[k] = fd
            arr_meta[k] = {
                "file": fname,
                "dtype": str(dt),
                "shape": [int(x) for x in sh],
                "nbytes": nbytes,
            }

        # 复用单批小输出缓冲（bs=512 时合计仅 ~1.63 GiB 内存！）
        b_ic5_b10 = np.empty((rows_cap, n_g5), dtype=np.float32)
        b_ic5_c2 = np.empty((rows_cap, n_g5), dtype=np.float32)
        b_ic1_b10 = np.empty((rows_cap, n_g1), dtype=np.float32) if do_g1_10 else None
        b_ic1_c2 = np.empty((rows_cap, n_g1), dtype=np.float32) if do_g1_c2 else None
        b_fp_full_i8 = np.zeros((rows_cap, d_fp), dtype=np.int8)
        b_fp_full_sc = np.zeros(rows_cap, dtype=np.float32)
        b_res_full_sc = np.zeros(rows_cap, dtype=np.float32)
        b_vd5 = np.empty(rows_cap, dtype=np.uint16)
        b_vd1 = np.empty(rows_cap, dtype=np.uint16) if do_g1_10 else None
        if has_tr:
            b_fp_tr_i8 = np.zeros((rows_cap, d_fp), dtype=np.int8)
            b_fp_tr_sc = np.zeros(rows_cap, dtype=np.float32)
            b_res_tr_sc = np.zeros(rows_cap, dtype=np.float32)
            fp_g1_map_tr_full = np.full(n_g1, -1, dtype=np.int32)
            fp_g1_map_tr_full[:n_g1_tr] = ctx_tr["fp_g1_map"]
        else:
            b_fp_tr_i8 = b_fp_tr_sc = b_res_tr_sc = fp_g1_map_tr_full = None

        batch_arr_map: dict[str, np.ndarray | None] = {
            "ic5_b10": b_ic5_b10, "ic5_c2": b_ic5_c2, "ic1_b10": b_ic1_b10, "ic1_c2": b_ic1_c2,
            "fp_full_i8": b_fp_full_i8, "fp_full_sc": b_fp_full_sc, "res_full_sc": b_res_full_sc,
            "fp_tr_i8": b_fp_tr_i8, "fp_tr_sc": b_fp_tr_sc, "res_tr_sc": b_res_tr_sc,
            "vd5_all": b_vd5, "vd1_all": b_vd1,
        }

        def _flush_half(row_start: int, rows_cnt: int) -> None:
            for k, fd in fds.items():
                arr = batch_arr_map[k]
                assert arr is not None
                _pwrite_all(fd, arr[:rows_cnt], row_start * row_bytes[k])

        n_bufs = 2 if double_buffer else 1
        ru_bufs = [np.empty((bs, t_len, n_stocks), dtype=np.uint16) for _ in range(n_bufs)]
        fu_bufs = [np.empty((bs, t_len, n_stocks), dtype=np.uint16) for _ in range(n_bufs)]
        batches = [(r0, min(n_raw, r0 + bs)) for r0 in range(0, n_raw, bs)]

        def _load_batch(b_idx: int, slot: int) -> int:
            r0, r1 = batches[b_idx]
            st_cols = np.ascontiguousarray(valid_store_cols[r0:r1], dtype=np.int32)
            return int(
                lib_sf.sf_load_and_rank_store_cols_u16(
                    ctypes.c_void_p(store_handle), ptr_i32(st_cols), r1 - r0,
                    ptr_u16(ru_bufs[slot]), ptr_u16(fu_bufs[slot]),
                )
            )

        t_comp_tot = 0.0
        t_write_tot = 0.0

        def _process_one(bi: int, cur_s: int, r0: int, r1: int) -> None:
            nonlocal t_comp_tot, t_write_tot
            nb = r1 - r0
            rows = nb * 50

            tc0 = time.perf_counter()
            rc0 = lib_v2.sb_scan_batch_b0_50faces_dual_g5g1(
                ptr_u16(ru_bufs[cur_s]), ptr_u16(fu_bufs[cur_s]), nb, t_len, n_stocks, ptr_u8(ctx_full["win_len_turn"]),
                ctx_full["n_b10"], ctx_full["n_c2"], 1, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 1 if has_tr else 0, n_g5_tr,
                ptr_i32(ctx_full["g1_rows"]), n_g1, ptr_u8(ctx_full["ev_g1"]), ptr_f32(ctx_full["q14_g1"]), ptr_f32(ctx_full["ret1_ord"]),
                ptr_i32(ctx_full["g5_from_g1"]), n_g5, ptr_u8(ctx_full["ev_g5"]), ptr_f32(ctx_full["q14_g5"]), ptr_f32(ctx_full["ret5_ord"]),
                ptr_i32(ctx_full["fp_g1_map"]), ptr_i32(ctx_full["fp_stock_idx"]),
                ptr_i32(fp_g1_map_tr_full) if has_tr else None,
                ptr_i32(ctx_tr["fp_stock_idx"]) if (has_tr and ctx_tr is not None) else None,
                ctx_full["n_fp_dates"], ctx_full["fp_k_per_day"], 0,
                ptr_f32(b_ic5_b10), ptr_f32(b_ic5_c2),
                ptr_f32(b_ic1_b10) if do_g1_10 else None, ptr_f32(b_ic1_c2) if do_g1_c2 else None,
                ptr_i8(b_fp_full_i8), ptr_f32(b_fp_full_sc), ptr_f32(b_res_full_sc),
                ptr_i8(b_fp_tr_i8) if has_tr else None, ptr_f32(b_fp_tr_sc) if has_tr else None, ptr_f32(b_res_tr_sc) if has_tr else None,
                ptr_u16(b_vd5), ptr_u16(b_vd1) if do_g1_10 else None,
            )
            assert rc0 == 0, f"B0 scan 失败 rc={rc0}"
            t_comp_tot += time.perf_counter() - tc0

            tw0 = time.perf_counter()
            _flush_half(r0 * 50, rows)
            t_write_tot += time.perf_counter() - tw0

            if faces_mode == "v2_93":
                # 清零尾部 7 个未用槽位（43..50），保证跨批零污染且便于底层压缩
                b_fp_full_i8[:rows].fill(0)
                b_fp_full_sc[:rows].fill(0.0)
                b_res_full_sc[:rows].fill(0.0)
                if has_tr:
                    b_fp_tr_i8[:rows].fill(0)
                    b_fp_tr_sc[:rows].fill(0.0)
                    b_res_tr_sc[:rows].fill(0.0)

                tc1 = time.perf_counter()
                rc1 = lib_v2.sb_scan_batch_new43_dual_g5g1(
                    ptr_u16(ru_bufs[cur_s]), ptr_u16(fu_bufs[cur_s]), ptr_i8(ind_mat), nb, t_len, n_stocks, ptr_u8(ctx_full["win_len_turn"]),
                    ctx_full["n_b10"], ctx_full["n_c2"], 1, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 1 if has_tr else 0, n_g5_tr,
                    ptr_i32(ctx_full["g1_rows"]), n_g1, ptr_u8(ctx_full["ev_g1"]), ptr_f32(ctx_full["q14_g1"]), ptr_f32(ctx_full["ret1_ord"]),
                    ptr_i32(ctx_full["g5_from_g1"]), n_g5, ptr_u8(ctx_full["ev_g5"]), ptr_f32(ctx_full["q14_g5"]), ptr_f32(ctx_full["ret5_ord"]),
                    ptr_i32(ctx_full["fp_g1_map"]), ptr_i32(ctx_full["fp_stock_idx"]),
                    ptr_i32(fp_g1_map_tr_full) if has_tr else None,
                    ptr_i32(ctx_tr["fp_stock_idx"]) if (has_tr and ctx_tr is not None) else None,
                    ctx_full["n_fp_dates"], ctx_full["fp_k_per_day"], 0,
                    ptr_f32(b_ic5_b10), ptr_f32(b_ic5_c2),
                    ptr_f32(b_ic1_b10) if do_g1_10 else None, ptr_f32(b_ic1_c2) if do_g1_c2 else None,
                    ptr_i8(b_fp_full_i8), ptr_f32(b_fp_full_sc), ptr_f32(b_res_full_sc),
                    ptr_i8(b_fp_tr_i8) if has_tr else None, ptr_f32(b_fp_tr_sc) if has_tr else None, ptr_f32(b_res_tr_sc) if has_tr else None,
                    ptr_u16(b_vd5), ptr_u16(b_vd1) if do_g1_10 else None,
                )
                assert rc1 == 0, f"New43 scan 失败 rc={rc1}"
                t_comp_tot += time.perf_counter() - tc1

                tw1 = time.perf_counter()
                _flush_half((n_raw + r0) * 50, rows)
                t_write_tot += time.perf_counter() - tw1

            # 每 4 批释放一次大指纹文件的页缓存，防止长时间连续写入撑大系统缓存
            if (bi + 1) % 4 == 0:
                for hk in ("fp_full_i8", "fp_tr_i8"):
                    if hk in fds:
                        try:
                            os.fdatasync(fds[hk])
                            os.posix_fadvise(fds[hk], 0, 0, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass

        if double_buffer and len(batches) > 1:
            assert _load_batch(0, 0) == 0, "batch 0 IO 失败"
            with ThreadPoolExecutor(max_workers=1) as io_ex:
                for bi, (r0, r1) in enumerate(batches):
                    cur_s = bi & 1
                    nxt_s = 1 - cur_s
                    fut = io_ex.submit(_load_batch, bi + 1, nxt_s) if (bi + 1 < len(batches)) else None
                    _process_one(bi, cur_s, r0, r1)
                    if fut is not None:
                        assert fut.result() == 0, f"预读 batch {bi + 1} 失败"
                    if (bi + 1) % 5 == 0 or (bi + 1) == len(batches):
                        el = time.perf_counter() - t_s1
                        log_fn(
                            f"    [流式扫描 {bi+1:3d}/{len(batches)}] {r1:,}/{n_raw:,} ({r1*100/n_raw:5.1f}%) | "
                            f"墙钟={el:.1f}s 计算={t_comp_tot:.1f}s 写盘={t_write_tot:.1f}s"
                        )
        else:
            for bi, (r0, r1) in enumerate(batches):
                assert _load_batch(bi, 0) == 0
                _process_one(bi, 0, r0, r1)
                if (bi + 1) % 5 == 0 or (bi + 1) == len(batches):
                    el = time.perf_counter() - t_s1
                    log_fn(
                        f"    [流式扫描 {bi+1:3d}/{len(batches)}] {r1:,}/{n_raw:,} ({r1*100/n_raw:5.1f}%) | "
                        f"墙钟={el:.1f}s 计算={t_comp_tot:.1f}s 写盘={t_write_tot:.1f}s"
                    )

        del ru_bufs, fu_bufs, batch_arr_map
        for k, fd in list(fds.items()):
            os.fdatasync(fd)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            os.close(fd)
        fds.clear()

        for k, info in arr_meta.items():
            fp = tmp_dir / info["file"]
            assert os.path.getsize(fp) == int(info["nbytes"]), f"文件大小校验失败: {fp}"

        scan_sec = time.perf_counter() - t_s1
        meta_out = {
            **spec,
            "created_at": _now_str(),
            "total_bytes": tot_bytes,
            "total_gib": round(tot_gib, 3),
            "scan_elapsed_sec": round(scan_sec, 1),
            "save_elapsed_sec": round(t_write_tot, 2),
            "streaming_build": True,
            "arrays": arr_meta,
        }
        (tmp_dir / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

        if final_dir.exists():
            backup_dir = hdd_root / f".{entry_name}.old_{os.getpid()}"
            os.replace(final_dir, backup_dir)
            try:
                os.replace(tmp_dir, final_dir)
            finally:
                shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, final_dir)
    except Exception:
        for fd in fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    log_fn(
        f"  [扫描缓存已流式持久化] {final_dir} ({tot_gib:.2f} GiB, 总耗时={scan_sec/60:.1f}m；今后同库研究秒读跳过全库扫描！)"
    )
    out_dir = final_dir
    if promote_nvme:
        try:
            hot_dir = promote_cache_to_nvme(entry_name, hdd_root=hdd_root, nvme_root=nvme_root)
            out_dir = hot_dir
            log_fn(f"  [已提升至 NVMe 热点区] {hot_dir}")
        except RuntimeError as exc:
            log_fn(f"  [NVMe 热点区跳过（保留 HDD 永久缓存）] {exc}")
    gc.collect()
    return out_dir, False


def _cmd_list(hdd_root: Path, nvme_root: Path) -> None:
    for label, root in (("NVMe 热点区", nvme_root), ("HDD 永久区", hdd_root)):
        print(f"=== {label}: {root} ===")
        if not root.is_dir():
            print("  (空)")
            continue
        entries = sorted([p for p in root.iterdir() if p.is_dir() and (p / "meta.json").is_file()])
        if not entries:
            print("  (空)")
            continue
        tot_g = 0.0
        for p in entries:
            m = json.loads((p / "meta.json").read_text(encoding="utf-8"))
            tot_g += float(m.get("total_gib", 0.0))
            print(
                f"  {p.name} | {m.get('total_gib', 0.0):6.2f} GiB | n_raw={m.get('n_raw', 0):,} | "
                f"mode={m.get('faces_mode')} | {m.get('date_start')}..{m.get('date_end')} | created={m.get('created_at')}"
            )
        print(f"  合计: {len(entries)} 个缓存, {tot_g:.2f} GiB")


def _cmd_self_test() -> None:
    """轻量零盘 IO 单元测试：验证原子写入、指纹校验、精确加载、以及 v2_93 -> b0_50 智能切片复用。"""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="scan_cache_test_", dir="/nvme/chenzongwei") as td:
        hdd_t = Path(td) / "hdd"
        nvme_t = Path(td) / "nvme"
        n_raw = 4
        m_b0 = n_raw * 50
        m_tot = 2 * m_b0
        n_g5 = 20
        d_fp = 32
        dates = np.arange(20160104, 20160104 + 100, dtype=np.int32)
        stocks = [f"{i:06d}" for i in range(10)]
        raw_names = [f"f_{i}" for i in range(n_raw)]
        vcols = np.arange(n_raw, dtype=np.int32)

        rng = np.random.default_rng(42)
        arrs = {
            "ic5_b10": rng.standard_normal((m_tot, n_g5)).astype(np.float32),
            "ic5_c2": rng.standard_normal((m_tot, n_g5)).astype(np.float32),
            "fp_full_i8": rng.integers(-120, 120, size=(m_tot, d_fp), dtype=np.int8),
            "fp_full_sc": rng.random(m_tot).astype(np.float32),
            "res_full_sc": rng.random(m_tot).astype(np.float32),
            "fp_tr_i8": rng.integers(-120, 120, size=(m_tot, d_fp), dtype=np.int8),
            "fp_tr_sc": rng.random(m_tot).astype(np.float32),
            "res_tr_sc": rng.random(m_tot).astype(np.float32),
            "vd5_all": rng.integers(10, 20, size=m_tot, dtype=np.uint16),
        }

        en93, sp93 = compute_scan_fingerprint(
            series_key="utest", store_dir="/hdd/utest", raw_names=raw_names, valid_store_cols=vcols,
            dates=dates, stocks=stocks, n_g5=n_g5, n_g1=100, n_g5_tr=10, d_fp=d_fp, fp_k_per_day=16,
            train_end_date=20211231, faces_mode="v2_93", do_causal=True, do_g1_10=False, do_g1_c2=False,
        )
        save_scan_cache(en93, sp93, arrs, cache_root=hdd_t, scan_elapsed_sec=12.3)

        # 1) 精确命中 v2_93
        hdir, hmeta, slc = find_existing_cache_dir(en93, sp93, hdd_root=hdd_t, nvme_root=nvme_t)
        assert hdir is not None and not slc
        ld93 = load_scan_cache(hdir, hmeta, slice_to_b0=False, use_mmap=False)
        for k, v in arrs.items():
            assert np.array_equal(ld93[k], v), f"v2_93 字节不一致: {k}"

        # 2) 请求 b0_50 自动从 v2_93 切片复用
        en50, sp50 = compute_scan_fingerprint(
            series_key="utest", store_dir="/hdd/utest", raw_names=raw_names, valid_store_cols=vcols,
            dates=dates, stocks=stocks, n_g5=n_g5, n_g1=100, n_g5_tr=10, d_fp=d_fp, fp_k_per_day=16,
            train_end_date=20211231, faces_mode="b0_50", do_causal=True, do_g1_10=False, do_g1_c2=False,
        )
        hdir50, hmeta50, slc50 = find_existing_cache_dir(en50, sp50, hdd_root=hdd_t, nvme_root=nvme_t)
        assert hdir50 is not None and slc50
        ld50 = load_scan_cache(hdir50, hmeta50, slice_to_b0=True, use_mmap=True)
        assert np.array_equal(ld50["ic5_b10"], arrs["ic5_b10"][:m_b0])
        assert np.array_equal(ld50["fp_tr_i8"], arrs["fp_tr_i8"][:m_b0])

        # 3) 校验参数变更绝不误命中
        en_bad, sp_bad = compute_scan_fingerprint(
            series_key="utest", store_dir="/hdd/utest", raw_names=raw_names, valid_store_cols=vcols,
            dates=dates, stocks=stocks, n_g5=n_g5, n_g1=100, n_g5_tr=10, d_fp=d_fp, fp_k_per_day=16,
            train_end_date=20221231, faces_mode="v2_93", do_causal=True, do_g1_10=False, do_g1_c2=False,
        )
        hbad, _, _ = find_existing_cache_dir(en_bad, sp_bad, hdd_root=hdd_t, nvme_root=nvme_t)
        assert hbad is None

        # 4) 校验 /home 安全门禁
        try:
            _check_not_home_path(Path("/home/chenzongwei/bad_cache"))
            raise AssertionError("应拒绝 /home 路径")
        except ValueError:
            pass
    print("SELF_TEST_PASSED: 原子写入、SHA指纹、逐字节一致、93面->50面自动切片复用、/home安全门禁全部通过！")


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 1 扫描特征持久化缓存管理工具")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="列出当前所有已落盘扫描特征缓存")
    sub.add_parser("selftest", help="运行完整零盘 IO 单元测试")
    p_build = sub.add_parser("build", help="为指定系列（或 core3 / all14）预建并落盘全库 93 面扫描缓存")
    p_build.add_argument("--series", required=True, help="系列名（逗号分隔），或 core3 / all14")
    p_build.add_argument("--sf-threads", type=int, default=96)
    p_build.add_argument("--v2-threads", type=int, default=160)
    p_build.add_argument("--batch-size", type=int, default=512)
    p_build.add_argument("--promote-nvme", action="store_true", help="建完后在 <=250GiB 配额内安全拷贝到 NVMe 热点区")
    p_build.add_argument("--log", type=str, default="", help="可选带时间戳日志文件路径")
    p_pro = sub.add_parser("promote", help="将 HDD 缓存提升到 NVMe 热点区")
    p_pro.add_argument("entry_name")
    p_ev = sub.add_parser("evict", help="从 NVMe 热点区删除指定缓存（保留 HDD 永久库）")
    p_ev.add_argument("entry_name")
    args = parser.parse_args()

    if args.cmd == "list":
        _cmd_list(DEFAULT_HDD_CACHE_ROOT, DEFAULT_NVME_HOT_ROOT)
    elif args.cmd == "selftest":
        _cmd_self_test()
    elif args.cmd == "promote":
        dst = promote_cache_to_nvme(args.entry_name)
        print(f"已安全提升至 NVMe 热点区: {dst}")
    elif args.cmd == "evict":
        tgt = DEFAULT_NVME_HOT_ROOT / args.entry_name
        if tgt.is_dir():
            shutil.rmtree(tgt)
            print(f"已从 NVMe 热点区移除（HDD 永久版不受影响）: {tgt}")
        else:
            print(f"NVMe 热点区未找到: {tgt}")
    elif args.cmd == "build":
        os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        os.environ["NUMBA_NUM_THREADS"] = "64"

        import run_fullstore_super_v2 as v2
        import 方案B_前置底座提纯_六系列实测 as sb_base
        import swarm2_feat_ts_exp3_indrank as e3
        from rust_pyfunc.super_factor import _trim_malloc, load_super_factor_cdll, ptr_i32, ptr_u8
        from design_whatever.super_factor_engine import build_super_market_context, list_valid_raw_factors_for_super

        def _log(msg: str) -> None:
            line = f"[{_now_str()}] {msg}"
            print(line, flush=True)
            if args.log:
                with open(args.log, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()

        # 解析目标系列列表
        if args.series == "core3":
            targets = list(CORE3_SERIES)
        elif args.series == "all14":
            targets = list(ALL14_SERIES)
        else:
            targets = [s.strip() for s in args.series.split(",") if s.strip()]
        for sk in targets:
            assert sk in SERIES_REGISTRY or sk in v2.SERIES_CONFIGS, f"未知系列 {sk}，可选: {ALL14_SERIES}"

        _log(f"================ 启动扫描特征缓存批量预建: targets={targets} (sf={args.sf_threads}, v2={args.v2_threads}, bs={args.batch_size}, promote_nvme={args.promote_nvme}) ================")
        lib_sf = load_super_factor_cdll(n_threads=int(args.sf_threads))
        lib_v2 = v2.load_v2_cdll(n_threads=int(args.v2_threads))

        ref_store = SERIES_REGISTRY["dijkstra"]["store_dir"]
        ctx_full = build_super_market_context(
            colblk_store_dir=ref_store,
            start_date=v2.START_DATE, backtest_start_date=v2.BACKTEST_START_DATE,
            end_date=v2.END_DATE, index_name=v2.INDEX_NAME, n_threads=int(args.sf_threads),
        )
        eff_i = ctx_full["eff_indices"]
        ctx_full["g5_fut_rows"] = np.array([int(eff_i[5 * p + 4]) for p in range(ctx_full["n_g5"])], dtype=np.int32)
        ctx_full["fp_te1_choices"] = np.flatnonzero(ctx_full["fp_g1_map"] >= 0).astype(np.int32)
        ctx_tr = sb_base.build_causal_train_ctx(ctx_full, train_end_date=20211231)
        ind_mat = e3.load_sw1_industry_aligned(ctx_full["dates"], ctx_full["stocks"])

        t_tot = time.perf_counter()
        for idx_s, sk in enumerate(targets, start=1):
            spec_s = SERIES_REGISTRY.get(sk) or v2.SERIES_CONFIGS[sk]
            t_one = time.perf_counter()
            raw_names, vcols = list_valid_raw_factors_for_super(
                spec_s["store_dir"], ver=spec_s["old_ver"], min_raw_cover=0.30, max_raw_override=None
            )
            vcols = np.ascontiguousarray(vcols, dtype=np.int32)
            _log(f"\n--- [{idx_s}/{len(targets)}] {sk} ({spec_s['cn_name']}, n_raw={len(raw_names):,}) ---")
            h_st = lib_sf.sf_open_direct_store(
                spec_s["store_dir"].encode("utf-8"), ptr_i32(ctx_full["dates"]), int(ctx_full["t_len"]),
                ptr_u8(ctx_full["stocks_flat"]), ctx_full["stock_stride"], int(ctx_full["n_stocks"]),
            )
            assert h_st, f"打开失败: {spec_s['store_dir']}"
            try:
                build_series_scan_cache_streaming(
                    series_key=sk, store_dir=spec_s["store_dir"],
                    lib_sf=lib_sf, lib_v2=lib_v2, store_handle=h_st,
                    ctx_full=ctx_full, ctx_tr=ctx_tr, ind_mat=ind_mat,
                    raw_names=raw_names, valid_store_cols=vcols,
                    faces_mode="v2_93", do_causal=True, do_g1_10=False, do_g1_c2=False,
                    batch_size=int(args.batch_size), double_buffer=True,
                    promote_nvme=bool(args.promote_nvme), log_fn=_log,
                )
            finally:
                lib_sf.sf_close_direct_store(ctypes.c_void_p(h_st))
                gc.collect()
                _trim_malloc()
            _log(f"--- [{idx_s}/{len(targets)}] {sk} 完成，耗时={(time.perf_counter()-t_one)/60:.1f} 分钟 ---")
        _log(f"================ 全部 {len(targets)} 个系列扫描特征缓存预建完成！总耗时={(time.perf_counter()-t_tot)/60:.1f} 分钟 ================")


if __name__ == "__main__":
    main()
