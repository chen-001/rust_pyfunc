"""黑旋风超因子团 V2（极简 V2：1/0.5 权 + 简单挑团）及三开关统一生产引擎（自包含正式版）。

支持任意组合三个独立布尔开关：
  - `super_v2`  : 极简黑旋风 V2（93 视角四轨 [FixedCal/TurnEq/DynTs/IndSW1] + EWMA50 抗衰打分
                  + EWGuard 近期相关性防御 + 原版 1.0/0.5 离散权 + 单团降序简单三趟挑团
                  + AsymBot16 左尾 1.6 次方软排雷 + Turn3B50 换手三档融合）；
  - `super_a3_experimental`  : 方案 A3 逐团前 20% 硬漏斗局部补强（不改后 80% 骨架，仅用该团专属困难期补强重排头部 20%）；
  - `super_hbs_experimental` : 二阶段伴星升格虚拟单因子（18 周带隔离带均匀分块采样 + 穿透血缘计数）。

当三个开关全部为 False 时，由 `super_factor.py` 原版路径执行，与历史版本 100% 保持一致。
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
from datetime import datetime
import gc
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable, Iterable

import h5py
import numba
import numpy as np
import pandas as pd

from .super_factor import (
    INTER_IC_CORR_HARD,
    INTER_MAX_CORR,
    INTER_MEAN_CORR,
    INTRA_MAX_CORR,
    K_FINAL_SQUADS,
    K_TRACK_CANDS_CORE,
    MAX_RAW_REUSE_FINAL,
    MAX_RAW_REUSE_TRACK,
    MAX_SQUAD_LEN,
    MIN_REL_GAIN_ADD,
    MIN_REL_GAIN_SCAN,
    MIN_REL_GAIN_SWAP,
    PREFER_EQ_REL,
    WEIGHT_TIERS,
    _max_abs_ic_corr_vec_vs_mat,
    _screen_single_horizon,
    _to_unit_ic_1d,
    _to_unit_ic_rows,
    _trim_malloc,
    _unit_fp,
    compute_pure_score_full_1d,
    decode_col_id,
    deduplicate_tagged_cands,
    load_super_factor_cdll,
    pairwise_ic_corr_matrix_strict,
    ptr_f32,
    ptr_f64,
    ptr_i8,
    ptr_i32,
    ptr_u8,
    ptr_u16,
    sanitize_lead_name,
)

SQRT_12 = np.float32(math.sqrt(12.0))

_MADV_NOHUGEPAGE = 15


def _init_madvise():
    try:
        libc = ctypes.CDLL(None)
        fn = getattr(libc, "madvise", None)
        if fn is None:
            return None, 4096
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        fn.restype = ctypes.c_int
        ps = int(os.sysconf("SC_PAGE_SIZE"))
        return fn, (ps if ps > 0 else 4096)
    except Exception:
        return None, 4096


_LIBC_MADVISE, _OS_PAGE_SIZE = _init_madvise()


def _madvise_nohugepage(arr: np.ndarray | None):
    """对大块常驻/复用 NumPy 数组关闭透明大页 (MADV_NOHUGEPAGE)，消灭内核大页同步紧缩风暴。"""
    if arr is None or _LIBC_MADVISE is None:
        return arr
    try:
        nbytes = int(arr.nbytes)
        if nbytes < 262144:
            return arr
        addr = int(arr.ctypes.data)
        if addr == 0:
            return arr
        ps = _OS_PAGE_SIZE
        aligned = addr & ~(ps - 1)
        end_aligned = (addr + nbytes + ps - 1) & ~(ps - 1)
        _LIBC_MADVISE(
            ctypes.c_void_p(aligned),
            ctypes.c_size_t(end_aligned - aligned),
            ctypes.c_int(_MADV_NOHUGEPAGE),
        )
    except Exception:
        pass
    return arr

NEW_TS_SLOTS_28 = [
    "diff_1_5", "diff_1_20", "diff_5_20", "diff_5_40", "diff_tceq_15_60",
    "ewma_hl2", "ewma_hl5", "ewma_hl12", "ewma_hl25", "ewma_diff_3_15",
    "ts_rank_10", "ts_rank_20", "ts_rank_40", "ts_zscore_20", "ts_zscore_tceq60",
    "ts_slope_10", "ts_slope_20", "ts_accel_20", "ts_abs_chg_10",
    "upper_relu_5", "lower_relu_5", "upper_relu_20", "lower_relu_20", "skew_pos_20",
    "fold_ewma_hl12", "fold_ewma_hl25", "fold_diff_5_20", "fold_ts_zscore_20",
]

IND_SLOTS_15 = [
    "ind_smooth_1", "ind_ma_5", "ind_ma_10", "ind_ma_20",
    "ind_max_20", "ind_min_20", "ind_std_20", "ind_ewma_hl12", "ind_diff_5_20",
    "ind_tceq_mean_15", "ind_tceq_mean_30", "ind_tceq_mean_60",
    "ind_fold_smooth_1", "ind_fold_ma_10", "ind_fold_ma_20",
]

ALL_NEW_SLOTS_43 = NEW_TS_SLOTS_28 + IND_SLOTS_15
NEW_SLOT_TO_FID = {nm: idx for idx, nm in enumerate(ALL_NEW_SLOTS_43)}

TRACK_SHORT = {
    "FixedCal": "fix",
    "TurnEq": "trn",
    "DynTs": "dyn",
    "IndSW1": "ind",
}
TRACK_CN = {
    "FixedCal": "固定日历窗轨[5,10,20]",
    "TurnEq": "累积换手等权窗轨[15%,30%,60%]",
    "DynTs": "动态时序新算子轨(28面)",
    "IndSW1": "申万一级行业内相对秩轨(15面)",
}


def _log(msg: str, log_fn: Callable[[str], None] | None = None) -> None:
    if log_fn is not None:
        log_fn(msg)
    else:
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _orig_raw(m: int, n_raw: int) -> int:
    return (int(m) // 50) % int(n_raw)


# ==============================================================================
# 1. 公共基础数据加载与时序/换手辅助算子（零外部研究脚本依赖）
# ==============================================================================
def load_sw1_industry_aligned(
    dates_i32: np.ndarray,
    stocks_arr: np.ndarray,
    style_vars_dir: str = "/ssd_data/data/vars",
) -> np.ndarray:
    """从 `{style_vars_dir}/SzBa/industry.h5` 按 <= 目标日期加载申万一级行业编码 (T, N) int8 ∈ [-1, 30]。"""
    sz_dir = Path(style_vars_dir) / "SzBa"
    cal = pd.read_csv(sz_dir / "calendar_map.csv", dtype=np.int64).iloc[:, 0].to_numpy(dtype=np.int64)
    syms = pd.read_csv(sz_dir / "symbol_map.csv", dtype={"symbol": str})["symbol"].astype(str).tolist()
    s_map = {s.split(".")[0]: i for i, s in enumerate(syms)}

    row_idx = np.searchsorted(cal, dates_i32.astype(np.int64), side="right") - 1
    assert int(row_idx.min()) >= 0, "存在早于 SzBa 日历的日期"
    r0, r1 = int(row_idx.min()), int(row_idx.max()) + 1
    with h5py.File(sz_dir / "industry.h5", "r") as f:
        sub = np.asarray(f["data"][r0:r1, : len(syms)], dtype=np.float64)

    t_len = len(dates_i32)
    n_stocks = len(stocks_arr)
    out = np.full((t_len, n_stocks), -1, dtype=np.int8)
    col_idx = np.array([s_map.get(str(s).split(".")[0], -1) for s in stocks_arr], dtype=np.int64)
    ok_c = col_idx >= 0
    raw_aligned = sub[np.ix_(row_idx - r0, col_idx[ok_c])]
    fin = np.isfinite(raw_aligned) & (raw_aligned >= 1.0) & (raw_aligned <= 31.0)
    out[:, ok_c] = np.where(fin, np.rint(raw_aligned).astype(np.int8) - np.int8(1), np.int8(-1))
    return np.ascontiguousarray(out, dtype=np.int8)


def load_freeturnover_aligned(
    dates_i32: np.ndarray,
    stocks_arr: np.ndarray,
    style_vars_dir: str = "/ssd_data/data/vars",
) -> np.ndarray:
    """读取与 (dates_i32, stocks_arr) 对齐的自由流通换手率 S_DQ_FREETURNOVER (T, N) float32。"""
    dd_dir = Path(style_vars_dir) / "DailyDerived"
    cal = pd.read_csv(dd_dir / "calendar_map.csv", dtype=np.int64).iloc[:, 0].to_numpy(dtype=np.int64)
    syms = pd.read_csv(dd_dir / "symbol_map.csv", dtype={"symbol": str})["symbol"].astype(str).tolist()
    s_map = {s.split(".")[0]: i for i, s in enumerate(syms)}

    d_map = {int(dt): idx for idx, dt in enumerate(cal)}
    t_len, n_stocks = len(dates_i32), len(stocks_arr)
    out = np.full((t_len, n_stocks), np.nan, dtype=np.float32)

    valid_t = [(ti, d_map[int(dt)]) for ti, dt in enumerate(dates_i32) if int(dt) in d_map]
    if not valid_t:
        return out
    t_dst = np.array([x[0] for x in valid_t], dtype=np.int64)
    r_src = np.array([x[1] for x in valid_t], dtype=np.int64)
    r0, r1 = int(r_src.min()), int(r_src.max()) + 1

    with h5py.File(dd_dir / "S_DQ_FREETURNOVER.h5", "r") as f:
        sub = np.asarray(f["data"][r0:r1, : len(syms)], dtype=np.float32)

    col_idx = np.array([s_map.get(str(s).split(".")[0], -1) for s in stocks_arr], dtype=np.int64)
    ok_c = col_idx >= 0
    out[np.ix_(t_dst, np.flatnonzero(ok_c))] = sub[np.ix_(r_src - r0, col_idx[ok_c])]
    return np.ascontiguousarray(out, dtype=np.float32)


@numba.njit(parallel=True, fastmath=False)
def causal_roll_mean_2d(mat: np.ndarray, win: int, min_p: int) -> np.ndarray:
    t_len, n_s = mat.shape
    out = np.full((t_len, n_s), np.nan, dtype=np.float32)
    for s in numba.prange(n_s):
        for t in range(t_len):
            t0 = t - win + 1
            if t0 < 0:
                t0 = 0
            acc = 0.0
            cnt = 0
            for k in range(t0, t + 1):
                v = mat[k, s]
                if np.isfinite(v):
                    acc += v
                    cnt += 1
            if cnt >= min_p:
                out[t, s] = acc / cnt
    return out


@numba.njit(parallel=True, fastmath=False)
def build_quantile_buckets_2d(regime: np.ndarray, tradable: np.ndarray, n_buckets: int) -> np.ndarray:
    """每日截面严格因果按 regime 值划分 n_buckets 等人数桶 (0..n_buckets-1; 无效为 -1)。"""
    t_len, n_s = regime.shape
    bkt = np.full((t_len, n_s), -1, dtype=np.int8)
    for t in numba.prange(t_len):
        vals = np.empty(n_s, dtype=np.float32)
        idxs = np.empty(n_s, dtype=np.int32)
        cnt = 0
        for s in range(n_s):
            if tradable[t, s] != 0:
                v = regime[t, s]
                if np.isfinite(v):
                    vals[cnt] = v
                    idxs[cnt] = s
                    cnt += 1
        if cnt < n_buckets * 30:
            continue
        order = np.argsort(vals[:cnt])
        for p in range(cnt):
            b = (p * n_buckets) // cnt
            if b >= n_buckets:
                b = n_buckets - 1
            bkt[t, idxs[order[p]]] = b
    return bkt


@numba.njit(parallel=True, fastmath=False)
def stratified_rank_3d_into(
    raw_k: np.ndarray,
    buckets_2d: np.ndarray,
    tradable: np.ndarray,
    n_buckets: int,
    blend_global: float,
    out: np.ndarray,
) -> np.ndarray:
    """对 (K, T, N) 面板逐日按 buckets_2d 做桶内均匀排序 [-sqrt(3), +sqrt(3)] 并与全局秩 50/50 融合（原地写入预分配 out）。"""
    k_cnt, t_len, n_s = raw_k.shape
    for row_id in numba.prange(k_cnt * t_len):
        k = row_id // t_len
        t = row_id % t_len
        vals = np.empty(n_s, dtype=np.float32)
        idxs = np.empty(n_s, dtype=np.int32)
        glob_rk = np.full(n_s, np.nan, dtype=np.float32)
        g_cnt = 0
        for s in range(n_s):
            if tradable[t, s] != 0:
                v = raw_k[k, t, s]
                if np.isfinite(v):
                    vals[g_cnt] = v
                    idxs[g_cnt] = s
                    g_cnt += 1
        if g_cnt < 30:
            for s in range(n_s):
                out[k, t, s] = np.nan
            continue
        order_g = np.argsort(vals[:g_cnt])
        inv_g = np.float32(1.0 / g_cnt)
        i = 0
        while i < g_cnt:
            v0 = vals[order_g[i]]
            j = i + 1
            while j < g_cnt and vals[order_g[j]] == v0:
                j += 1
            rk = (np.float32(0.5 * (i + 1 + j)) * inv_g - np.float32(0.5)) * SQRT_12
            for p in range(i, j):
                glob_rk[idxs[order_g[p]]] = rk
            i = j

        strat_rk = np.full(n_s, np.nan, dtype=np.float32)
        for b in range(n_buckets):
            b_cnt = 0
            for s in range(n_s):
                if buckets_2d[t, s] == b and tradable[t, s] != 0:
                    v = raw_k[k, t, s]
                    if np.isfinite(v):
                        vals[b_cnt] = v
                        idxs[b_cnt] = s
                        b_cnt += 1
            if b_cnt < 10:
                continue
            order_b = np.argsort(vals[:b_cnt])
            inv_b = np.float32(1.0 / b_cnt)
            i = 0
            while i < b_cnt:
                v0 = vals[order_b[i]]
                j = i + 1
                while j < b_cnt and vals[order_b[j]] == v0:
                    j += 1
                rk = (np.float32(0.5 * (i + 1 + j)) * inv_b - np.float32(0.5)) * SQRT_12
                for p in range(i, j):
                    strat_rk[idxs[order_b[p]]] = rk
                i = j

        w_g = np.float32(blend_global)
        w_s = np.float32(1.0 - blend_global)
        for s in range(n_s):
            gr = glob_rk[s]
            if np.isfinite(gr):
                sr = strat_rk[s]
                if np.isfinite(sr):
                    out[k, t, s] = w_g * gr + w_s * sr
                else:
                    out[k, t, s] = gr
            else:
                out[k, t, s] = np.nan
    return out


def stratified_rank_3d(
    raw_k: np.ndarray,
    buckets_2d: np.ndarray,
    tradable: np.ndarray,
    n_buckets: int,
    blend_global: float,
) -> np.ndarray:
    """对 (K, T, N) 面板逐日按 buckets_2d 做桶内均匀排序 [-sqrt(3), +sqrt(3)] 并与全局秩 50/50 融合。"""
    out = _madvise_nohugepage(np.empty(raw_k.shape, dtype=np.float32))
    return stratified_rank_3d_into(raw_k, buckets_2d, tradable, n_buckets, blend_global, out)


def pack_raw_k_p1(panels_k: np.ndarray) -> np.ndarray:
    n_sq, t_len, n_s = panels_k.shape
    out = np.empty((n_sq + 1, t_len, n_s), dtype=np.float32)
    out[:n_sq] = panels_k
    min_c = n_sq // 2
    fin = np.isfinite(panels_k)
    cnt = fin.sum(axis=0)
    acc = np.where(fin, panels_k, np.float32(0.0)).sum(axis=0)
    out[n_sq] = np.where(cnt >= min_c, acc / np.maximum(cnt, 1), np.float32(np.nan))
    return out


def build_turnover_quantile_buckets(
    dates_i32: np.ndarray,
    stocks_arr: np.ndarray,
    tradable: np.ndarray,
    style_vars_dir: str = "/ssd_data/data/vars",
    fturn_override: np.ndarray | None = None,
) -> np.ndarray:
    fturn = fturn_override if fturn_override is not None else load_freeturnover_aligned(dates_i32, stocks_arr, style_vars_dir)
    ft20 = causal_roll_mean_2d(np.ascontiguousarray(fturn, dtype=np.float32), 20, 5)
    bkt = build_quantile_buckets_2d(ft20, np.ascontiguousarray(tradable, dtype=np.uint8), 3)
    del ft20
    return bkt


def make_time_masks(dates_1d: np.ndarray) -> dict:
    d_i = dates_1d.astype(np.int64)
    yr = d_i // 10000
    mo = (d_i % 10000) // 100
    dy = d_i % 100
    t_cont = (yr + (mo - 1.0) / 12.0 + (dy - 1.0) / 365.0).astype(np.float64)
    age = float(t_cont[-1]) - t_cont
    t_mid = float(np.median(t_cont))
    return {
        "dates": dates_1d,
        "years": yr,
        "t_cont": t_cont,
        "t_end": float(t_cont[-1]),
        "m_h1": t_cont <= t_mid,
        "m_h2": t_cont > t_mid,
        "w_ew25": np.power(0.5, age / 2.5).astype(np.float64),
        "w_ew35": np.power(0.5, age / 3.5).astype(np.float64),
    }


def pairwise_weighted_ic_corr_matrix(ic_mat_kt: np.ndarray, w_t: np.ndarray) -> np.ndarray:
    arr = ic_mat_kt.astype(np.float64, copy=False)
    fin = np.isfinite(arr)
    w = w_t.astype(np.float64)[None, :]
    wm = np.where(fin, w, 0.0)
    ws = np.maximum(wm.sum(axis=1, keepdims=True), 1e-12)
    mu = np.sum(wm * np.where(fin, arr, 0.0), axis=1, keepdims=True) / ws
    cen = np.where(fin, arr - mu, 0.0)
    xw = cen * np.sqrt(wm)
    nrm = np.sqrt(np.maximum(np.sum(xw * xw, axis=1, keepdims=True), 1e-12))
    u = xw / nrm
    c = u @ u.T
    np.fill_diagonal(c, 1.0)
    return np.abs(np.clip(c, -1.0, 1.0))


def make_single_basis_ctx(ctx_arena: dict, style_q_k: np.ndarray, q_g1_k: np.ndarray, q_g5_k: np.ndarray, n_k: int) -> dict:
    sq_k = np.ascontiguousarray(style_q_k[:, :n_k, :], dtype=np.float32)
    qg1_k = np.ascontiguousarray(q_g1_k[:, :n_k, :], dtype=np.float32)
    qg5_k = np.ascontiguousarray(q_g5_k[:, :n_k, :], dtype=np.float32)
    return {
        **ctx_arena,
        "n_b10": int(n_k),
        "n_c2": int(n_k),
        "style_q_10_full": sq_k,
        "style_q_c2_full": sq_k,
        "q14_g1": qg1_k,
        "q14_g5": qg5_k,
    }


def _build_raw_dedup_order_expanded(scores: np.ndarray, n_raw: int, max_per_raw: int = 2) -> np.ndarray:
    m_b0 = n_raw * 50
    s_b0 = scores[:m_b0].reshape(n_raw, 50)
    if len(scores) >= 2 * m_b0:
        s_b1 = scores[m_b0 : 2 * m_b0].reshape(n_raw, 50)
        s_comb = np.concatenate([s_b0, s_b1], axis=1)
        top_loc = np.argsort(-s_comb, axis=1)[:, :max_per_raw]
        r_grid = np.arange(n_raw, dtype=np.int64)[:, None]
        cols = np.where(top_loc < 50, r_grid * 50 + top_loc, m_b0 + r_grid * 50 + (top_loc - 50)).reshape(-1)
    else:
        top_loc = np.argsort(-s_b0, axis=1)[:, :max_per_raw]
        r_grid = np.arange(n_raw, dtype=np.int64)[:, None]
        cols = (r_grid * 50 + top_loc).reshape(-1)
    sc = scores[cols]
    valid = sc > -1e8
    cols = cols[valid]
    sc = sc[valid]
    return cols[np.argsort(-sc)]


def summarize_squad_composition(
    squads: list[tuple[str, list[tuple[int, int, float]]]],
    n_raw_stride: int,
) -> dict:
    m_b0 = n_raw_stride * 50
    n_tot_mem = 0
    n_new_mem = 0
    n_sq_has_new = 0
    new_slot_hist: dict[str, int] = {}
    for _, sq in squads:
        has_n = False
        for m, _, _ in sq:
            n_tot_mem += 1
            if m >= m_b0:
                n_new_mem += 1
                has_n = True
                sn = ALL_NEW_SLOTS_43[(m - m_b0) % 50]
                new_slot_hist[sn] = new_slot_hist.get(sn, 0) + 1
        if has_n:
            n_sq_has_new += 1
    return {
        "new_member_ratio": round(n_new_mem / max(n_tot_mem, 1), 4),
        "n_squads_with_new": n_sq_has_new,
        "new_slot_hist": dict(sorted(new_slot_hist.items(), key=lambda kv: -kv[1])),
    }


# ==============================================================================
# 2. 支持预热 + LRU 缺页补载 + 平凡因子内存锁定的 u16 内存底座与物化器
# ==============================================================================
class StreamingRawU16Bank:
    """有限内存 Top-K raw_u16 / fold_u16 缓存池，命中 0 I/O，缺页 LRU 零拷贝直写补载，支持 HBS 平凡因子锁定。"""

    def __init__(
        self,
        lib_sf: ctypes.CDLL,
        store_handle: int,
        valid_store_cols: np.ndarray,
        t_len: int,
        n_stocks: int,
        max_raw: int,
    ):
        self.lib_sf = lib_sf
        self.store_handle = int(store_handle)
        self.valid_store_cols = np.ascontiguousarray(valid_store_cols, dtype=np.int32)
        self.t_len = int(t_len)
        self.n_stocks = int(n_stocks)
        self.max_raw = max(1, min(int(max_raw), len(valid_store_cols)))
        self.raw_slab = _madvise_nohugepage(np.empty((self.max_raw, self.t_len, self.n_stocks), dtype=np.uint16))
        self.fold_slab = _madvise_nohugepage(np.empty((self.max_raw, self.t_len, self.n_stocks), dtype=np.uint16))
        self.cache: OrderedDict[int, int] = OrderedDict()
        self.free_slots: list[int] = list(range(self.max_raw))
        self.pinned: set[int] = set()
        self.n_miss_loads = 0
        self.n_miss_cols = 0
        self._has_into_slots = hasattr(self.lib_sf, "sf_load_and_rank_store_cols_into_slots_u16")

    def preload_raw_ids(self, raw_ids: list[int], chunk_load: int = 512, log_fn=None) -> None:
        max_add = len(self.free_slots)
        uniq: list[int] = []
        seen: set[int] = set()
        for r in raw_ids:
            ri = int(r)
            if 0 <= ri < len(self.valid_store_cols) and ri not in seen and ri not in self.cache:
                seen.add(ri)
                uniq.append(ri)
            if len(uniq) >= max_add:
                break
        if not uniq:
            return
        t0 = time.perf_counter()
        if self._has_into_slots:
            for p0 in range(0, len(uniq), chunk_load):
                sub = uniq[p0 : p0 + chunk_load]
                k = len(sub)
                dst_list = [self.free_slots.pop(0) for _ in range(k)]
                st_cols = np.ascontiguousarray(self.valid_store_cols[sub], dtype=np.int32)
                dst_slots = np.ascontiguousarray(dst_list, dtype=np.int32)
                rc = self.lib_sf.sf_load_and_rank_store_cols_into_slots_u16(
                    ctypes.c_void_p(self.store_handle),
                    ptr_i32(st_cols),
                    ptr_i32(dst_slots),
                    k,
                    self.max_raw,
                    ptr_u16(self.raw_slab),
                    ptr_u16(self.fold_slab),
                )
                if rc != 0:
                    raise RuntimeError(f"preload_raw_ids(into_slots) failed rc={rc}")
                for ri, sl in zip(sub, dst_list):
                    self.cache[ri] = sl
        else:
            tmp_r = _madvise_nohugepage(np.empty((min(chunk_load, len(uniq)), self.t_len, self.n_stocks), dtype=np.uint16))
            tmp_f = _madvise_nohugepage(np.empty((min(chunk_load, len(uniq)), self.t_len, self.n_stocks), dtype=np.uint16))
            for p0 in range(0, len(uniq), chunk_load):
                sub = uniq[p0 : p0 + chunk_load]
                k = len(sub)
                st_cols = np.ascontiguousarray(self.valid_store_cols[sub], dtype=np.int32)
                rc = self.lib_sf.sf_load_and_rank_store_cols_u16(
                    ctypes.c_void_p(self.store_handle), ptr_i32(st_cols), k, ptr_u16(tmp_r), ptr_u16(tmp_f),
                )
                if rc != 0:
                    raise RuntimeError(f"preload_raw_ids failed rc={rc}")
                for i, ri in enumerate(sub):
                    sl = self.free_slots.pop(0)
                    self.raw_slab[sl] = tmp_r[i]
                    self.fold_slab[sl] = tmp_f[i]
                    self.cache[ri] = sl
            del tmp_r, tmp_f
        _log(
            f"  [u16_bank 预热完成] 驻留={len(self.cache)}/{self.max_raw} 列 "
            f"(~{len(self.cache)*self.t_len*self.n_stocks*4/1e9:.1f} GB), 耗时={time.perf_counter()-t0:.1f}s",
            log_fn,
        )

    def pin_raw_ids(self, raw_ids: list[int], chunk_load: int = 512) -> dict:
        t0 = time.perf_counter()
        max_pin = max(0, self.max_raw - 128)
        uniq: list[int] = []
        seen: set[int] = set()
        for r in raw_ids:
            ri = int(r)
            if 0 <= ri < len(self.valid_store_cols) and ri not in seen:
                seen.add(ri)
                uniq.append(ri)
            if len(self.pinned | seen) >= max_pin:
                break
        if not uniq:
            return {"pinned_cnt": len(self.pinned), "newly_loaded": 0, "pin_gb": 0.0, "elapsed_sec": 0.0}
        newly_loaded = sum(1 for ri in uniq if ri not in self.cache)
        for p0 in range(0, len(uniq), chunk_load):
            sub = uniq[p0 : p0 + chunk_load]
            self.ensure_raw_ids(sub)
            self.pinned.update(sub)
        pin_gb = len(self.pinned) * self.t_len * self.n_stocks * 4.0 / 1e9
        return {
            "pinned_cnt": len(self.pinned),
            "newly_loaded": newly_loaded,
            "pin_gb": round(pin_gb, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def unpin_all(self) -> None:
        self.pinned.clear()

    def ensure_raw_ids(self, raw_ids: list[int]) -> dict[int, int]:
        req_uniq: list[int] = []
        seen: set[int] = set()
        for r in raw_ids:
            ri = int(r)
            if ri not in seen:
                seen.add(ri)
                req_uniq.append(ri)
        if not req_uniq:
            return {}
        if len(req_uniq) > self.max_raw:
            raise RuntimeError(f"单次请求 raw 数 {len(req_uniq)} 超过 slab 容量 {self.max_raw}")
        req_set = set(req_uniq)
        missing: list[int] = []
        for ri in req_uniq:
            if ri in self.cache:
                self.cache.move_to_end(ri)
            else:
                missing.append(ri)
        if missing:
            n_m = len(missing)
            self.n_miss_loads += 1
            self.n_miss_cols += n_m
            dst_list: list[int] = []
            for _ri in missing:
                if self.free_slots:
                    sl = self.free_slots.pop(0)
                else:
                    evict_r = None
                    for cand_r in self.cache.keys():
                        if cand_r not in req_set and cand_r not in self.pinned:
                            evict_r = cand_r
                            break
                    if evict_r is None:
                        for cand_r in self.cache.keys():
                            if cand_r not in req_set:
                                evict_r = cand_r
                                self.pinned.discard(cand_r)
                                break
                    if evict_r is None:
                        raise RuntimeError("LRU 无法腾出槽位")
                    sl = self.cache.pop(evict_r)
                dst_list.append(sl)

            st_cols = np.ascontiguousarray(self.valid_store_cols[missing], dtype=np.int32)
            if self._has_into_slots:
                dst_slots = np.ascontiguousarray(dst_list, dtype=np.int32)
                rc = self.lib_sf.sf_load_and_rank_store_cols_into_slots_u16(
                    ctypes.c_void_p(self.store_handle),
                    ptr_i32(st_cols),
                    ptr_i32(dst_slots),
                    n_m,
                    self.max_raw,
                    ptr_u16(self.raw_slab),
                    ptr_u16(self.fold_slab),
                )
                if rc != 0:
                    raise RuntimeError(f"ensure_raw_ids(into_slots) failed rc={rc}")
                for ri, sl in zip(missing, dst_list):
                    self.cache[ri] = sl
            else:
                tmp_r = _madvise_nohugepage(np.empty((n_m, self.t_len, self.n_stocks), dtype=np.uint16))
                tmp_f = _madvise_nohugepage(np.empty((n_m, self.t_len, self.n_stocks), dtype=np.uint16))
                rc = self.lib_sf.sf_load_and_rank_store_cols_u16(
                    ctypes.c_void_p(self.store_handle), ptr_i32(st_cols), n_m, ptr_u16(tmp_r), ptr_u16(tmp_f),
                )
                if rc != 0:
                    raise RuntimeError(f"ensure_raw_ids failed rc={rc}")
                for i, (ri, sl) in enumerate(zip(missing, dst_list)):
                    self.raw_slab[sl] = tmp_r[i]
                    self.fold_slab[sl] = tmp_f[i]
                    self.cache[ri] = sl
                del tmp_r, tmp_f
        return {ri: self.cache[ri] for ri in req_uniq}

    def materialize_specs(
        self,
        specs_raw_var_slot_sgn: np.ndarray,
        sub_raw_rows: np.ndarray,
        win_len_turn: np.ndarray,
    ) -> np.ndarray:
        l_cnt = specs_raw_var_slot_sgn.shape[0]
        n_sub = len(sub_raw_rows)
        out = np.empty((l_cnt, n_sub, self.n_stocks), dtype=np.float32)
        if l_cnt == 0 or n_sub == 0:
            return out
        sub_i32 = np.ascontiguousarray(sub_raw_rows, dtype=np.int32)
        uniq_r = np.unique(specs_raw_var_slot_sgn[:, 0])
        if len(uniq_r) <= self.max_raw:
            slot_map = self.ensure_raw_ids([int(r) for r in uniq_r])
            sp_loc = np.ascontiguousarray(specs_raw_var_slot_sgn.copy(), dtype=np.int32)
            for i in range(l_cnt):
                sp_loc[i, 0] = slot_map[int(specs_raw_var_slot_sgn[i, 0])]
            self.lib_sf.sf_materialize_faces_u16(
                ptr_u16(self.raw_slab), ptr_u16(self.fold_slab), self.max_raw, self.t_len, self.n_stocks,
                ptr_u8(win_len_turn), 0, ptr_i32(sub_i32), n_sub,
                None, 0, None, None, 0, None,
                ptr_i32(sp_loc), l_cnt, ptr_f32(out),
            )
            return out
        step = max(1, self.max_raw - len(self.pinned))
        for st in range(0, len(uniq_r), step):
            grp = [int(x) for x in uniq_r[st : st + step]]
            grp_set = set(grp)
            idx = np.array([i for i in range(l_cnt) if int(specs_raw_var_slot_sgn[i, 0]) in grp_set], dtype=np.int32)
            slot_map = self.ensure_raw_ids(grp)
            sp_loc = np.ascontiguousarray(specs_raw_var_slot_sgn[idx].copy(), dtype=np.int32)
            for j in range(len(idx)):
                sp_loc[j, 0] = slot_map[int(sp_loc[j, 0])]
            sub_out = np.empty((len(idx), n_sub, self.n_stocks), dtype=np.float32)
            self.lib_sf.sf_materialize_faces_u16(
                ptr_u16(self.raw_slab), ptr_u16(self.fold_slab), self.max_raw, self.t_len, self.n_stocks,
                ptr_u8(win_len_turn), 0, ptr_i32(sub_i32), n_sub,
                None, 0, None, None, 0, None,
                ptr_i32(sp_loc), len(idx), ptr_f32(sub_out),
            )
            out[idx] = sub_out
        return out

    def clear(self) -> None:
        self.cache.clear()
        self.free_slots.clear()
        self.pinned.clear()
        self.raw_slab = np.empty((0, 0, 0), dtype=np.uint16)
        self.fold_slab = np.empty((0, 0, 0), dtype=np.uint16)


class StreamingHybridFaceProvider:
    """全 Rust 正式库混合面物化器：Block0 走 sf_materialize_faces_u16(_into_slots)，Block1 走 sf_v2_materialize_new43_faces(_into_slots)。"""

    def __init__(
        self,
        u16_bank: StreamingRawU16Bank,
        lib_sf: ctypes.CDLL,
        ind_mat: np.ndarray | None,
        n_raw: int,
        asym_bot16: bool = False,
    ):
        self.u16_bank = u16_bank
        self.lib_sf = lib_sf
        self.lib_v2 = lib_sf
        self.ind_mat = np.ascontiguousarray(ind_mat, dtype=np.int8) if ind_mat is not None else None
        self.n_raw = int(n_raw)
        self.base_m_total = self.n_raw * 50
        self.n_stocks = u16_bank.n_stocks
        self.t_len = u16_bank.t_len
        self.asym_bot16 = bool(asym_bot16)
        self._has_b0_into_slots = hasattr(self.lib_sf, "sf_materialize_faces_u16_into_slots")
        self._has_b1_into_slots = hasattr(self.lib_sf, "sf_v2_materialize_new43_faces_into_slots")

    def with_asym(self, asym_bot16: bool) -> "StreamingHybridFaceProvider":
        return StreamingHybridFaceProvider(self.u16_bank, self.lib_sf, self.ind_mat, self.n_raw, asym_bot16=asym_bot16)

    def materialize_col_keys_into_slots(
        self,
        keys: list[tuple[int, int]],
        dst_slots: list[int] | np.ndarray,
        face_slab: np.ndarray,
        sub_raw_rows: np.ndarray,
        win_len_turn: np.ndarray,
    ) -> None:
        """零拷贝把 keys 物化直写到 face_slab[dst_slots]（彻底消除内循环 u_old/u_new 分配与拷贝）。"""
        l_cnt = len(keys)
        n_sub = len(sub_raw_rows)
        if l_cnt == 0 or n_sub == 0:
            return
        if len(dst_slots) != l_cnt:
            raise ValueError(f"dst_slots 长度 {len(dst_slots)} != keys 长度 {l_cnt}")
        face_slab_cap = int(face_slab.shape[0])
        sub_i32 = np.ascontiguousarray(sub_raw_rows, dtype=np.int32)
        asym_i32 = 1 if self.asym_bot16 else 0

        def _run_group(grp_keys: list[tuple[int, int]], grp_dsts: list[int]) -> None:
            req_raws = [_orig_raw(m, self.n_raw) for m, _ in grp_keys]
            slot_map = self.u16_bank.ensure_raw_ids(req_raws)

            old_dsts: list[int] = []
            old_specs: list[tuple[int, int, int, int]] = []
            new_dsts: list[int] = []
            new_specs: list[tuple[int, int, int]] = []
            for (m, sgn), d_sl in zip(grp_keys, grp_dsts):
                mi = int(m)
                si = int(sgn)
                di = int(d_sl)
                if mi < self.base_m_total:
                    rem = mi % 50
                    old_dsts.append(di)
                    old_specs.append((slot_map[mi // 50], rem // 25, rem % 25, si))
                else:
                    m_off = mi - self.base_m_total
                    new_dsts.append(di)
                    new_specs.append((slot_map[m_off // 50], m_off % 50, si))

            if old_specs:
                sp_old = np.ascontiguousarray(np.asarray(old_specs, dtype=np.int32))
                if self._has_b0_into_slots:
                    ds_old = np.ascontiguousarray(np.asarray(old_dsts, dtype=np.int32))
                    rc0 = self.lib_sf.sf_materialize_faces_u16_into_slots(
                        ptr_u16(self.u16_bank.raw_slab),
                        ptr_u16(self.u16_bank.fold_slab),
                        self.u16_bank.max_raw,
                        self.t_len,
                        self.n_stocks,
                        ptr_u8(win_len_turn),
                        ptr_i32(sub_i32),
                        n_sub,
                        ptr_i32(sp_old),
                        ptr_i32(ds_old),
                        len(old_specs),
                        face_slab_cap,
                        asym_i32,
                        ptr_f32(face_slab),
                    )
                    if rc0 != 0:
                        raise RuntimeError(f"sf_materialize_faces_u16_into_slots failed rc={rc0}")
                else:
                    u_old = _madvise_nohugepage(np.empty((len(old_specs), n_sub, self.n_stocks), dtype=np.float32))
                    self.lib_sf.sf_materialize_faces_u16(
                        ptr_u16(self.u16_bank.raw_slab), ptr_u16(self.u16_bank.fold_slab),
                        self.u16_bank.max_raw, self.t_len, self.n_stocks,
                        ptr_u8(win_len_turn), 0, ptr_i32(sub_i32), n_sub,
                        None, 0, None, None, 0, None,
                        ptr_i32(sp_old), len(old_specs), ptr_f32(u_old),
                    )
                    if self.asym_bot16:
                        self.lib_sf.sf_v2_apply_asym_bot16_inplace(ptr_f32(u_old), len(old_specs) * n_sub, self.n_stocks)
                    for j, d_sl in enumerate(old_dsts):
                        face_slab[d_sl] = u_old[j]
                    del u_old

            if new_specs:
                assert self.ind_mat is not None, "物化 Block 1 新 43 面需要申万一级行业矩阵 ind_mat"
                sp_new = np.ascontiguousarray(np.asarray(new_specs, dtype=np.int32))
                if self._has_b1_into_slots:
                    ds_new = np.ascontiguousarray(np.asarray(new_dsts, dtype=np.int32))
                    rc1 = self.lib_sf.sf_v2_materialize_new43_faces_into_slots(
                        ptr_u16(self.u16_bank.raw_slab),
                        ptr_u16(self.u16_bank.fold_slab),
                        ptr_i8(self.ind_mat),
                        self.u16_bank.max_raw,
                        self.t_len,
                        self.n_stocks,
                        ptr_u8(win_len_turn),
                        ptr_i32(sub_i32),
                        n_sub,
                        ptr_i32(sp_new),
                        ptr_i32(ds_new),
                        len(new_specs),
                        face_slab_cap,
                        asym_i32,
                        ptr_f32(face_slab),
                    )
                    if rc1 != 0:
                        raise RuntimeError(f"sf_v2_materialize_new43_faces_into_slots failed rc={rc1}")
                else:
                    u_new = _madvise_nohugepage(np.empty((len(new_specs), n_sub, self.n_stocks), dtype=np.float32))
                    rc = self.lib_sf.sf_v2_materialize_new43_faces(
                        ptr_u16(self.u16_bank.raw_slab), ptr_u16(self.u16_bank.fold_slab),
                        self.u16_bank.max_raw, self.t_len, self.n_stocks,
                        ptr_i8(self.ind_mat), ptr_u8(win_len_turn),
                        ptr_i32(sub_i32), n_sub, ptr_i32(sp_new), len(new_specs),
                        asym_i32, ptr_f32(u_new),
                    )
                    if rc != 0:
                        raise RuntimeError(f"sf_v2_materialize_new43_faces failed rc={rc}")
                    for j, d_sl in enumerate(new_dsts):
                        face_slab[d_sl] = u_new[j]
                    del u_new

        uniq_raws = list(dict.fromkeys(_orig_raw(m, self.n_raw) for m, _ in keys))
        dst_list = [int(x) for x in dst_slots]
        if len(uniq_raws) <= self.u16_bank.max_raw:
            _run_group(keys, dst_list)
            return
        step = max(1, self.u16_bank.max_raw - len(self.u16_bank.pinned))
        for st in range(0, len(uniq_raws), step):
            grp_set = set(uniq_raws[st : st + step])
            g_keys: list[tuple[int, int]] = []
            g_dsts: list[int] = []
            for k_it, d_sl in zip(keys, dst_list):
                if _orig_raw(k_it[0], self.n_raw) in grp_set:
                    g_keys.append(k_it)
                    g_dsts.append(d_sl)
            if g_keys:
                _run_group(g_keys, g_dsts)

    def materialize_col_keys(
        self,
        keys: list[tuple[int, int]],
        sub_raw_rows: np.ndarray,
        win_len_turn: np.ndarray,
    ) -> np.ndarray:
        l_cnt = len(keys)
        n_sub = len(sub_raw_rows)
        out = _madvise_nohugepage(np.empty((l_cnt, n_sub, self.n_stocks), dtype=np.float32))
        if l_cnt == 0 or n_sub == 0:
            return out
        self.materialize_col_keys_into_slots(keys, list(range(l_cnt)), out, sub_raw_rows, win_len_turn)
        return out


class HybridVerifFaceCache:
    """兼容原生 50 面 / 新 43 面 / HBS 虚拟单因子的验证期衍生面预分配 slab LRU 缓存（零内循环 mmap/munmap/copy）。"""

    def __init__(self, provider, ctx: dict, sub_eval_idx: np.ndarray, sig_rows_all: np.ndarray, max_items: int = 12000):
        self.provider = provider
        self.ctx = ctx
        self.sub_eval_idx = np.ascontiguousarray(sub_eval_idx, dtype=np.int32)
        self.sub_raw_rows = np.ascontiguousarray(sig_rows_all[self.sub_eval_idx], dtype=np.int32)
        self.n_sub = int(len(self.sub_eval_idx))
        self.n_stocks = int(ctx["n_stocks"])
        self.max_items = max(1, int(max_items))
        self.face_slab: np.ndarray | None = _madvise_nohugepage(
            np.empty((self.max_items, self.n_sub, self.n_stocks), dtype=np.float32)
        )
        self.free_slots: list[int] = list(range(self.max_items))
        self.cache: OrderedDict[tuple[int, int], int] = OrderedDict()

    def release(self) -> None:
        self.cache.clear()
        self.free_slots.clear()
        self.face_slab = None

    def get_many(self, keys: list[tuple[int, int]]) -> list[np.ndarray]:
        if not keys:
            return []
        if self.face_slab is None:
            raise RuntimeError("HybridVerifFaceCache 已释放，无法继续 get_many")
        req_set: set[tuple[int, int]] = set()
        missing: list[tuple[int, int]] = []
        for k in keys:
            if k not in req_set:
                req_set.add(k)
                if k in self.cache:
                    self.cache.move_to_end(k)
                else:
                    missing.append(k)
        if len(req_set) > self.max_items:
            raise RuntimeError(f"单次请求面数 {len(req_set)} 超过 face_slab 容量 {self.max_items}")
        if missing:
            dst_slots: list[int] = []
            for _k in missing:
                if self.free_slots:
                    sl = self.free_slots.pop(0)
                else:
                    evict_k = None
                    for cand_k in self.cache.keys():
                        if cand_k not in req_set:
                            evict_k = cand_k
                            break
                    if evict_k is None:
                        raise RuntimeError("HybridVerifFaceCache LRU 无法腾出槽位")
                    sl = self.cache.pop(evict_k)
                dst_slots.append(sl)
            if hasattr(self.provider, "materialize_col_keys_into_slots"):
                self.provider.materialize_col_keys_into_slots(
                    missing, dst_slots, self.face_slab, self.sub_raw_rows, self.ctx["win_len_turn"]
                )
            else:
                u = self.provider.materialize_col_keys(missing, self.sub_raw_rows, self.ctx["win_len_turn"])
                for i, sl in enumerate(dst_slots):
                    self.face_slab[sl] = u[i]
                del u
            for k, sl in zip(missing, dst_slots):
                self.cache[k] = sl
        return [self.face_slab[self.cache[k]] for k in keys]


# ==============================================================================
# 3. 极简 V2 核心算子（视图打分、四轨组团、双尺子+EWGuard 精确评估、简单三趟挑团）
# ==============================================================================
def score_ic_1d_gap(ic_row: np.ndarray, tmeta: dict, obj_kind: str, ir_sqrt: float, min_cnt: int = 40) -> tuple[float, float, float, bool]:
    fin = np.isfinite(ic_row)
    cnt = int(fin.sum())
    if cnt < min_cnt:
        return -1e9, 0.0, 0.0, False
    vals = ic_row[fin].astype(np.float64)
    mu = float(np.mean(vals))
    if mu <= 0.0:
        return -1e9, mu, 0.0, False
    sd = max(float(np.std(vals, ddof=0)), 1e-6)
    ir = float((mu / sd) * ir_sqrt)

    if obj_kind == "b0_ir":
        return ir, mu, ir, (ir > 0.0)
    if obj_kind == "b0_ic":
        return mu, mu, ir, (mu > 0.0)
    if obj_kind == "b0_geom":
        sc = float(np.sqrt(mu * ir))
        return sc, mu, ir, (sc > 0.0)

    def _sub(arr_sub: np.ndarray) -> tuple[float, float, bool]:
        fs = np.isfinite(arr_sub)
        if int(fs.sum()) < 15:
            return 0.0, -1e9, False
        vs = arr_sub[fs].astype(np.float64)
        m = float(np.mean(vs))
        s = max(float(np.std(vs, ddof=0)), 1e-6)
        return m, float((m / s) * ir_sqrt), True

    if obj_kind in ("ewma_ir_hl2p5", "ewma_ir_hl3p5", "blend50_full_ewma2p5"):
        w_key = "w_ew35" if obj_kind == "ewma_ir_hl3p5" else "w_ew25"
        w = tmeta[w_key][fin]
        ws = float(np.sum(w))
        if ws <= 1e-9:
            return -1e9, mu, ir, False
        mu_e = float(np.sum(w * vals) / ws)
        if mu_e <= 0.0:
            return -1e9, mu, ir, False
        sd_e = float(np.sqrt(max(float(np.sum(w * (vals - mu_e) ** 2) / ws), 1e-12)))
        ir_e = float((mu_e / sd_e) * ir_sqrt)
        m1, _, ok1 = _sub(ic_row[tmeta["m_h1"]])
        if not ok1 or m1 <= 0.0:
            return -1e9, mu, ir, False
        sc = (0.50 * ir + 0.50 * ir_e) if obj_kind == "blend50_full_ewma2p5" else ir_e
        return sc, mu, ir, (sc > 0.0)

    if obj_kind == "antidecay_ic":
        m1, _, ok1 = _sub(ic_row[tmeta["m_h1"]])
        m2, r2, ok2 = _sub(ic_row[tmeta["m_h2"]])
        if not (ok1 and ok2) or m2 <= 0.0 or r2 <= 0.0:
            return -1e9, mu, ir, False
        sc = mu - 0.60 * max(0.0, m1 - m2)
        return (sc if sc > 0.0 else -1e9), mu, ir, (sc > 0.0)

    if obj_kind == "antidecay_geom":
        m1, r1, ok1 = _sub(ic_row[tmeta["m_h1"]])
        m2, r2, ok2 = _sub(ic_row[tmeta["m_h2"]])
        if not (ok1 and ok2) or m2 <= 0.0 or r2 <= 0.0:
            return -1e9, mu, ir, False
        ic_a = mu - 0.50 * max(0.0, m1 - m2)
        ir_a = ir - 0.80 * max(0.0, r1 - r2)
        if ic_a <= 0.0 or ir_a <= 0.0:
            return -1e9, mu, ir, False
        sc = float(np.sqrt(ic_a * ir_a))
        return sc, mu, ir, (sc > 0.0)

    raise ValueError(f"Unknown obj_kind={obj_kind}")


def compute_view_scores_batch_chunked(
    ic_mat: np.ndarray,
    vdays: np.ndarray,
    fp_i8: np.ndarray,
    fp_sc: np.ndarray,
    res_sc: np.ndarray,
    tmeta: dict,
    obj_kind: str,
    *,
    gap: int = 5,
    chunk_rows: int = 50_000,
) -> dict:
    m_total, n_T = ic_mat.shape
    ir_sqrt = math.sqrt(50.0 if gap == 5 else 250.0)
    mu_min_col = 0.005 if gap == 5 else 0.0025
    vd_min = int(0.60 * n_T)

    sgn_all = np.ones(m_total, dtype=np.int8)
    valid_all = np.zeros(m_total, dtype=bool)
    obj_all = np.full(m_total, -1e9, dtype=np.float64)

    m_h1 = tmeta["m_h1"]
    m_h2 = tmeta["m_h2"]
    w_ew = (tmeta["w_ew35"] if obj_kind == "ewma_ir_hl3p5" else tmeta["w_ew25"])[None, :]

    for r0 in range(0, m_total, chunk_rows):
        r1 = min(m_total, r0 + chunk_rows)
        sub = ic_mat[r0:r1]
        vd_s = vdays[r0:r1]
        fps_s = fp_sc[r0:r1]

        fin = np.isfinite(sub)
        cnt = np.maximum(fin.sum(axis=1), 1)
        z = np.where(fin, sub, 0.0)
        mu10 = np.sum(z, axis=1, dtype=np.float64) / cnt
        sgn = np.where(mu10 >= 0.0, 1, -1).astype(np.int8)
        mua = np.abs(mu10)
        sq = np.sum(z.astype(np.float32) ** 2, axis=1, dtype=np.float64)
        var_raw = np.maximum(sq / cnt - mu10 * mu10, 0.0)
        sd10 = np.maximum(np.sqrt(var_raw), 1e-6)
        ir10 = (mua / sd10) * ir_sqrt

        vc = (vd_s >= vd_min) & (fps_s > 0.0) & (var_raw > 1e-12) & (mua >= mu_min_col)
        ic_s = sub * sgn[:, None].astype(np.float32)

        def _sub_mu_ir(mask_c: np.ndarray):
            sc_m = ic_s[:, mask_c]
            f = np.isfinite(sc_m)
            c = np.maximum(f.sum(axis=1), 1).astype(np.float64)
            zs = np.where(f, sc_m, 0.0).astype(np.float64)
            m = zs.sum(axis=1) / c
            s = np.maximum(np.sqrt(np.maximum((zs * zs).sum(axis=1) / c - m * m, 0.0)), 1e-6)
            return m, (m / s) * ir_sqrt, f.sum(axis=1) >= 15

        if obj_kind == "b0_ir":
            raw_obj = ir10
        elif obj_kind == "b0_ic":
            raw_obj = mua
        elif obj_kind == "b0_geom":
            raw_obj = np.sqrt(np.maximum(mua * ir10, 0.0))
        elif obj_kind in ("ewma_ir_hl2p5", "ewma_ir_hl3p5", "blend50_full_ewma2p5"):
            m1, _, ok1 = _sub_mu_ir(m_h1)
            wm = np.where(fin, w_ew, 0.0)
            ws = np.maximum(wm.sum(axis=1), 1e-9)
            zs = np.where(fin, ic_s.astype(np.float64), 0.0)
            mu_e = np.sum(wm * zs, axis=1) / ws
            diff = np.where(fin, zs - mu_e[:, None], 0.0)
            sd_e = np.maximum(np.sqrt(np.maximum(np.sum(wm * diff * diff, axis=1) / ws, 0.0)), 1e-6)
            ir_e = (mu_e / sd_e) * ir_sqrt
            raw_obj = (0.50 * ir10 + 0.50 * ir_e) if obj_kind == "blend50_full_ewma2p5" else ir_e
            vc = vc & ok1 & (m1 > 0.0) & (mu_e > 0.0) & (raw_obj > 0.0)
        elif obj_kind in ("antidecay_ic", "antidecay_geom"):
            m1, r1_sub, ok1 = _sub_mu_ir(m_h1)
            m2, r2_sub, ok2 = _sub_mu_ir(m_h2)
            vc = vc & ok1 & ok2 & (m2 > 0.0) & (r2_sub > 0.0)
            if obj_kind == "antidecay_ic":
                raw_obj = mua - 0.60 * np.maximum(0.0, m1 - m2)
            else:
                ic_a = mua - 0.50 * np.maximum(0.0, m1 - m2)
                ir_a = ir10 - 0.80 * np.maximum(0.0, r1_sub - r2_sub)
                vc = vc & (ic_a > 0.0) & (ir_a > 0.0)
                raw_obj = np.sqrt(np.maximum(ic_a * ir_a, 0.0))
            vc = vc & (raw_obj > 0.0)
        else:
            raise ValueError(f"Unknown obj_kind={obj_kind}")

        sgn_all[r0:r1] = sgn
        valid_all[r0:r1] = vc
        obj_all[r0:r1] = np.where(vc, raw_obj, -1e9)

    return {
        "gap": int(gap),
        "obj_kind": obj_kind,
        "n_T": n_T,
        "ir_sqrt": ir_sqrt,
        "mu_floor_scan": mu_min_col,
        "ic_target": ic_mat,
        "fp_i8": fp_i8,
        "fp_sc": fp_sc,
        "res_sc": res_sc,
        "vdays": vdays,
        "col_sgn": np.ascontiguousarray(sgn_all),
        "valid_col": valid_all,
        "col_obj_clean": obj_all,
    }


def build_h1h2_proxy_multi5_strided(ic_mat: np.ndarray, stride: int = 1) -> np.ndarray:
    sub = ic_mat[:, ::stride] if stride > 1 else ic_mat
    m_tot, n_t = sub.shape
    t_half = n_t // 2
    out = _madvise_nohugepage(np.empty((5, m_tot, t_half), dtype=np.float32))
    chunk = 50_000
    for r0 in range(0, m_tot, chunk):
        r1 = min(m_tot, r0 + chunk)
        h1 = sub[r0:r1, :t_half]
        h2 = sub[r0:r1, n_t - t_half :]
        h1_c = np.where(np.isfinite(h1), h1, np.float32(0.0))
        h2_c = np.where(np.isfinite(h2), h2, np.float32(0.0))
        out[0, r0:r1] = h2
        out[1, r0:r1] = h2_c
        out[2, r0:r1] = h1_c
        out[3, r0:r1] = h1_c
        out[4, r0:r1] = h2_c
    return out


def assemble_track_v2(
    lib: ctypes.CDLL,
    n_raw: int,
    m_total: int,
    ctx_score: dict,
    view: dict,
    tmeta_verif: dict,
    face_cache: HybridVerifFaceCache,
    track_name: str,
    pool_mask: np.ndarray,
    k_target: int,
    *,
    gap: int = 5,
    obj_kind: str = "blend50_full_ewma2p5",
    ic_proxy_multi5: np.ndarray | None = None,
    proxy_ir_sqrt: float | None = None,
    ortho_power: float = 0.0,
    lineage_mgr=None,
) -> list[tuple[str, list[tuple[int, int, float]]]]:
    d_fp = int(ctx_score["d_fp"])
    n_T = int(view["n_T"])
    fp_i8 = view["fp_i8"]
    fp_sc = view["fp_sc"]
    res_sc = view["res_sc"]
    col_sgn = view["col_sgn"]
    if gap == 5:
        ev_mat, q14_mat, ret_ord_mat = ctx_score["ev_g5"], ctx_score["q14_g5"], ctx_score["ret5_ord"]
        n_eval_full = int(ctx_score["n_g5"])
        verif_ir_sqrt = math.sqrt(50.0)
        verif_min_cnt = 40
    else:
        ev_mat, q14_mat, ret_ord_mat = ctx_score["ev_g1"], ctx_score["q14_g1"], ctx_score["ret1_ord"]
        n_eval_full = int(ctx_score["n_g1"])
        verif_ir_sqrt = math.sqrt(250.0 / 3.0)
        verif_min_cnt = 60
    n_b_dim = int(ctx_score["n_b10"])
    n_c2_dim = int(ctx_score["n_c2"])
    weights_arr = np.asarray(WEIGHT_TIERS, dtype=np.float32)
    eff_proxy_ir_sqrt = float(proxy_ir_sqrt) if proxy_ir_sqrt is not None else float(view["ir_sqrt"])

    use_multi5 = (ic_proxy_multi5 is not None) and (obj_kind not in ("b0_ir", "b0_ic", "b0_geom"))
    b0_obj_mode = {"b0_ir": 0, "b0_ic": 1, "b0_geom": 2}.get(obj_kind, 0)
    min_rel_scan = 0.002 if use_multi5 else MIN_REL_GAIN_SCAN
    top_exact_add = 22 if use_multi5 else 20
    top_exact_swap = 14

    seed_scores = np.where(pool_mask & view["valid_col"], view["col_obj_clean"], -1e9)
    order = _build_raw_dedup_order_expanded(seed_scores, n_raw, max_per_raw=2)
    n_ord = len(order)
    if n_ord == 0:
        return []
    if n_ord > 16000:
        order = order[:16000]
        n_ord = len(order)
    seed_uics = _to_unit_ic_rows(view["ic_target"][order] * col_sgn[order, None].astype(np.float32))
    seed_sc_base = seed_scores[order].astype(np.float64)
    seed_raws = np.asarray([_orig_raw(int(m), n_raw) for m in order], dtype=np.int32)

    base_valid_u8 = np.ascontiguousarray((pool_mask & view["valid_col"]).astype(np.uint8))
    top_k_scan = min(1500, n_raw)
    out_top_idx = np.empty(top_k_scan, dtype=np.int32)
    out_top_score = np.empty(top_k_scan, dtype=np.float32)
    f32_p_t = ctypes.POINTER(ctypes.c_float)

    def _make_ptr_array(arrs: list[np.ndarray]):
        n_a = len(arrs)
        if n_a == 0:
            return ctypes.POINTER(f32_p_t)()
        c_arr = (f32_p_t * n_a)()
        for idx_a, a in enumerate(arrs):
            c_arr[idx_a] = a.ctypes.data_as(f32_p_t)
        return c_arr

    def _eval_verif_1d(ic_row: np.ndarray) -> tuple[float, bool, np.ndarray]:
        if obj_kind in ("b0_ir", "b0_ic", "b0_geom"):
            sc, mu_t, _, ok_t = compute_pure_score_full_1d(ic_row, verif_ir_sqrt, b0_obj_mode)
        else:
            sc, mu_t, _, ok_t = score_ic_1d_gap(ic_row, tmeta_verif, obj_kind, verif_ir_sqrt, min_cnt=verif_min_cnt)
        ok = ok_t and (mu_t > 0.0) and (sc > 0.0)
        return (sc if ok else -1e9), ok, ic_row

    def _build_squad_ic_and_fp(members: list[tuple[int, int, float]]):
        sq_ic = np.zeros(n_T, dtype=np.float32)
        sq_fp = np.zeros(d_fp, dtype=np.float32)
        any_fin = np.zeros(n_T, dtype=bool)
        for m_i, s_i, w_i in members:
            w_eff = float(w_i) * float(res_sc[m_i]) * float(s_i)
            ic_row = view["ic_target"][m_i]
            fin_r = np.isfinite(ic_row)
            any_fin |= fin_r
            sq_ic += np.where(fin_r, ic_row * w_eff, 0.0).astype(np.float32)
            sq_fp += float(w_i) * float(res_sc[m_i]) * _unit_fp(fp_i8, fp_sc, m_i, s_i)
        nm = float(np.linalg.norm(sq_fp))
        ufp = (sq_fp / nm) if nm > 1e-8 else np.zeros(d_fp, dtype=np.float32)
        sq_ic_clean = np.where(any_fin, sq_ic, np.float32(np.nan))
        return sq_ic, sq_fp, float(np.dot(sq_fp, sq_fp)), sq_ic_clean, ufp

    def _build_squad_multi5_ic(members: list[tuple[int, int, float]]) -> np.ndarray:
        t_scan = ic_proxy_multi5.shape[2]
        sq_m5 = np.zeros((5, t_scan), dtype=np.float32)
        any_fin0 = np.zeros(t_scan, dtype=bool)
        for m_i, s_i, w_i in members:
            w_eff = float(w_i) * float(res_sc[m_i]) * float(s_i)
            r0 = ic_proxy_multi5[0, m_i]
            f0 = np.isfinite(r0)
            any_fin0 |= f0
            sq_m5[0] += np.where(f0, r0 * w_eff, 0.0).astype(np.float32)
            for sg in range(1, 5):
                rs = ic_proxy_multi5[sg, m_i]
                sq_m5[sg] += np.where(np.isfinite(rs), rs * w_eff, 0.0).astype(np.float32)
        sq_m5[0] = np.where(any_fin0, sq_m5[0], np.float32(np.nan))
        return np.ascontiguousarray(sq_m5, dtype=np.float32)

    locked_squads: list[list[tuple[int, int, float]]] = []
    locked_fps = np.zeros((k_target, d_fp), dtype=np.float32)
    locked_proxy_ics = np.zeros((k_target, n_T), dtype=np.float32)
    locked_proxy_uics = np.zeros((k_target, n_T), dtype=np.float32)
    locked_verif_ics = np.zeros((k_target, face_cache.n_sub), dtype=np.float32)
    raw_counts: dict[int, int] = {}
    used_cols: set[int] = set()

    q_basis: list[np.ndarray] = []
    proj_r2 = np.zeros(n_ord, dtype=np.float64)
    dead_ord = np.zeros(n_ord, dtype=bool)

    def _update_gs_basis(u_vec: np.ndarray) -> None:
        if ortho_power <= 0.0:
            return
        v = u_vec.astype(np.float64).copy()
        for qb in q_basis:
            v -= float(np.dot(v, qb)) * qb
        nm_v = float(np.linalg.norm(v))
        if nm_v > 1e-6:
            qf = (v / nm_v).astype(np.float32)
            q_basis.append(qf.astype(np.float64))
            pr = seed_uics @ qf
            proj_r2[:] = np.clip(proj_r2 + pr.astype(np.float64) ** 2, 0.0, 0.9999)

    def _search_best_addition(
        n_locked: int,
        base_members: list[tuple[int, int, float]],
        cur_score: float,
        top_exact_m: int,
        min_rel_gain: float,
    ):
        sq_ic, sq_fp, sq_norm_sq, sq_ic_clean, _ = _build_squad_ic_and_fp(base_members)
        if lineage_mgr is not None:
            blocked_orig: set[int] = {r for r, c in raw_counts.items() if c >= MAX_RAW_REUSE_TRACK}
            for m_i, _, _ in base_members:
                for r in lineage_mgr.get_col_lineages(m_i):
                    blocked_orig.add(r)
            blocked_arr = lineage_mgr.expand_blocked_raws_v2(blocked_orig)
        else:
            in_squad_raws = {_orig_raw(m_i, n_raw) for m_i, _, _ in base_members}
            blocked_orig = {r for r, c in raw_counts.items() if c >= MAX_RAW_REUSE_TRACK} | in_squad_raws
            blocked_both = []
            for r in blocked_orig:
                blocked_both.append(r)
                blocked_both.append(r + n_raw)
            blocked_arr = np.ascontiguousarray(np.asarray(sorted(blocked_both), dtype=np.int32)) if blocked_both else None

        if use_multi5:
            t_scan = ic_proxy_multi5.shape[2]
            sq_m5 = _build_squad_multi5_ic(base_members)
            n_found = int(
                lib.sf_v2_exhaustive_helper_scan_multi5(
                    ptr_f32(ic_proxy_multi5), m_total, t_scan, t_scan,
                    ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc), d_fp,
                    ptr_i8(col_sgn), ptr_u8(base_valid_u8),
                    ptr_i32(blocked_arr), 0 if blocked_arr is None else len(blocked_arr),
                    ptr_f32(sq_m5), ptr_f32(sq_fp), sq_norm_sq,
                    ptr_f32(weights_arr), len(WEIGHT_TIERS),
                    INTRA_MAX_CORR, eff_proxy_ir_sqrt, view["mu_floor_scan"],
                    0.62, 0.38, 0.0, 0, 2,
                    min_rel_scan, PREFER_EQ_REL,
                    top_k_scan, ptr_i32(out_top_idx), ptr_f32(out_top_score),
                )
            )
        else:
            n_found = int(
                lib.sf_exhaustive_helper_scan_pure(
                    ptr_f32(view["ic_target"]), m_total, n_T, n_T,
                    ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc), d_fp,
                    ptr_i8(col_sgn), ptr_u8(base_valid_u8),
                    ptr_i32(blocked_arr), 0 if blocked_arr is None else len(blocked_arr),
                    ptr_f32(sq_ic), ptr_f32(sq_fp), sq_norm_sq,
                    ptr_f32(weights_arr), len(WEIGHT_TIERS),
                    INTRA_MAX_CORR, float(view["ir_sqrt"]), view["mu_floor_scan"],
                    b0_obj_mode, min_rel_scan, PREFER_EQ_REL,
                    top_k_scan, ptr_i32(out_top_idx), ptr_f32(out_top_score),
                )
            )
        if n_found == 0:
            return None

        part_idx = np.ascontiguousarray(out_top_idx[:n_found], dtype=np.int32)
        other_fps = np.ascontiguousarray(locked_fps[:n_locked], dtype=np.float32) if n_locked > 0 else None
        other_proxy_uics = np.ascontiguousarray(locked_proxy_uics[:n_locked], dtype=np.float32) if n_locked > 0 else None
        other_verif_ics = locked_verif_ics[:n_locked]

        # 渐进分批调用 sf_filter_helper_cands（0..128 -> 128..384 -> 384..end），满 top_exact_m 即停，与全量筛 100% 逐位一致
        cand_cols: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        seen_raw_in_cands: set[int] = set()
        seg_bounds = (
            (0, min(n_found, 128)),
            (128, min(n_found, 384)),
            (384, n_found),
        )
        for seg_b0, seg_b1 in seg_bounds:
            if seg_b0 >= seg_b1 or len(cand_cols) >= top_exact_m:
                break
            seg_n = seg_b1 - seg_b0
            seg_part = np.ascontiguousarray(part_idx[seg_b0:seg_b1], dtype=np.int32)
            seg_ok1 = np.zeros(seg_n, dtype=np.uint8)
            seg_ok05 = np.zeros(seg_n, dtype=np.uint8)
            lib.sf_filter_helper_cands(
                ptr_i32(seg_part), seg_n,
                ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc), ptr_i8(col_sgn), d_fp,
                ptr_f32(view["ic_target"]), n_T,
                ptr_f32(sq_fp), float(sq_norm_sq), ptr_f32(sq_ic_clean),
                ptr_f32(other_fps), ptr_f32(other_proxy_uics), n_locked,
                float(INTER_MAX_CORR), float(INTER_MEAN_CORR), 0.59,
                ptr_u8(seg_ok1), ptr_u8(seg_ok05),
            )
            acc_pos = np.flatnonzero((seg_ok1 | seg_ok05) != 0)
            for idx_p in acc_pos:
                m_c = int(seg_part[idx_p])
                if m_c in used_cols:
                    continue
                r_orig = _orig_raw(m_c, n_raw)
                if r_orig in seen_raw_in_cands:
                    continue
                if lineage_mgr is not None:
                    if lineage_mgr.intersects_blocked(m_c, blocked_orig):
                        continue
                    if not lineage_mgr.can_add_col(raw_counts, m_c, MAX_RAW_REUSE_TRACK):
                        continue
                elif r_orig in blocked_orig:
                    continue
                sgn_c = int(col_sgn[m_c])
                u_c = _unit_fp(fp_i8, fp_sc, m_c, sgn_c)
                sig_c = float(res_sc[m_c])
                fp1 = sq_fp + 1.0 * sig_c * u_c
                fp05 = sq_fp + 0.5 * sig_c * u_c
                nm1 = float(np.linalg.norm(fp1))
                nm05 = float(np.linalg.norm(fp05))
                if nm1 <= 1e-8 or nm05 <= 1e-8:
                    continue
                ok1 = bool(seg_ok1[idx_p] != 0)
                ok05 = bool(seg_ok05[idx_p] != 0)
                seen_raw_in_cands.add(r_orig)
                cand_cols.append((m_c, sgn_c, (fp1 / nm1) if ok1 else np.zeros(0), (fp05 / nm05) if ok05 else np.zeros(0)))
                if len(cand_cols) >= top_exact_m:
                    break

        if not cand_cols:
            return None

        n_base_m = len(base_members)
        all_eval_keys = [(m_b, s_b) for m_b, s_b, _ in base_members] + [(m_c, sgn_c) for m_c, sgn_c, _, _ in cand_cols]
        all_eval_faces = face_cache.get_many(all_eval_keys)
        base_faces = all_eval_faces[:n_base_m]
        col_faces = all_eval_faces[n_base_m:]
        base_ptrs = _make_ptr_array(base_faces)
        base_w_arr = np.asarray([w_b for _, _, w_b in base_members], dtype=np.float32)

        # 跳过已被 sf_filter_helper_cands 否决的权重，仅传入通过的 (cand, weight) 对
        eval_faces: list[np.ndarray] = []
        eval_w: list[float] = []
        eval_slot_map: list[tuple[int, int]] = []
        for fi, (_, _, ufp1, ufp05) in zip(col_faces, cand_cols):
            idx1 = -1
            idx05 = -1
            if len(ufp1) > 0:
                idx1 = len(eval_faces)
                eval_faces.append(fi)
                eval_w.append(1.0)
            if len(ufp05) > 0:
                idx05 = len(eval_faces)
                eval_faces.append(fi)
                eval_w.append(0.5)
            eval_slot_map.append((idx1, idx05))

        k_fin = len(eval_faces)
        if k_fin == 0:
            return None
        cand_ptrs = _make_ptr_array(eval_faces)
        cand_w_arr = np.asarray(eval_w, dtype=np.float32)
        min_fin_need = (len(base_members) + 2) // 2

        verif_ic10 = np.empty((k_fin, face_cache.n_sub), dtype=np.float32)
        verif_icc2 = np.empty((k_fin, face_cache.n_sub), dtype=np.float32)
        lib.sf_eval_squad_candidates_dual_ptrs(
            base_ptrs, ptr_f32(base_w_arr), len(base_members),
            cand_ptrs, ptr_f32(cand_w_arr), min_fin_need,
            k_fin, face_cache.n_sub, ctx_score["n_stocks"],
            ptr_i32(face_cache.sub_eval_idx), n_eval_full,
            ptr_u8(ev_mat), ptr_f32(q14_mat), n_b_dim, n_c2_dim, 0,
            ptr_f32(ret_ord_mat), ptr_f32(verif_ic10), ptr_f32(verif_icc2),
        )

        target_min_sc = cur_score * (1.0 + min_rel_gain)
        best_choice = None
        best_eff_sc = cur_score * (1.0 + min_rel_gain * 0.5)

        for ci_c, (m_c, sgn_c, ufp1, ufp05) in enumerate(cand_cols):
            idx1, idx05 = eval_slot_map[ci_c]
            pass1 = False
            sc1 = -1e9
            vic1 = None
            if idx1 >= 0:
                sc1, ok1_sc, vic1 = _eval_verif_1d(verif_ic10[idx1])
                pass1 = ok1_sc and (sc1 > target_min_sc)
                if pass1 and n_locked > 0 and _max_abs_ic_corr_vec_vs_mat(vic1, other_verif_ics) > 0.575:
                    pass1 = False

            pass05 = False
            sc05 = -1e9
            vic05 = None
            if idx05 >= 0:
                sc05, ok05_sc, vic05 = _eval_verif_1d(verif_ic10[idx05])
                pass05 = ok05_sc and (sc05 > target_min_sc)
                if pass05 and n_locked > 0 and _max_abs_ic_corr_vec_vs_mat(vic05, other_verif_ics) > 0.575:
                    pass05 = False

            chosen_c = None
            if pass1 and pass05:
                chosen_c = (0.5, sc05, ufp05, vic05) if sc05 > sc1 * (1.0 + PREFER_EQ_REL) else (1.0, sc1, ufp1, vic1)
            elif pass1:
                chosen_c = (1.0, sc1, ufp1, vic1)
            elif pass05:
                chosen_c = (0.5, sc05, ufp05, vic05)

            if chosen_c is not None:
                w_pick, sc_pick, ufp_pick, vic_pick = chosen_c
                eff_sc = sc_pick / (1.008 if w_pick < 0.99 else 1.0)
                if eff_sc > best_eff_sc:
                    best_eff_sc = eff_sc
                    best_choice = (m_c, sgn_c, w_pick, sc_pick, ufp_pick, vic_pick)
        return best_choice

    seed_pass_specs = (
        (0.32, 0.50, 1, 0.17),
        (0.35, 0.54, MAX_RAW_REUSE_TRACK, 0.17),
    )
    pass_cursors = [0] * len(seed_pass_specs)

    for g in range(k_target):
        seed_picked = None
        if ortho_power > 0.0:
            eff_prio = np.where(dead_ord, -1e18, seed_sc_base * np.power(np.maximum(1.0 - proj_r2, 1e-4), ortho_power))
            dyn_ord = np.argsort(-eff_prio)
            for seed_cs_cap, seed_ic_cap, raw_cap_seed, seed_mean_cs_cap in seed_pass_specs:
                pos = 0
                while pos < n_ord and seed_picked is None:
                    b_end = min(n_ord, pos + 256)
                    cand_ois = []
                    for k_i in range(pos, b_end):
                        oi = int(dyn_ord[k_i])
                        if eff_prio[oi] <= 0.0:
                            pos = n_ord
                            break
                        m_k = int(order[oi])
                        if m_k in used_cols:
                            dead_ord[oi] = True
                            continue
                        if lineage_mgr is not None:
                            if not lineage_mgr.can_add_col(raw_counts, m_k, raw_cap_seed):
                                continue
                        elif raw_counts.get(int(seed_raws[oi]), 0) >= raw_cap_seed:
                            continue
                        cand_ois.append(oi)
                    if not cand_ois:
                        pos = b_end
                        continue
                    if g > 0:
                        uic_b = seed_uics[cand_ois]
                        max_uic_c = np.max(np.abs(uic_b @ locked_proxy_uics[:g].T), axis=1)
                        surv_ois = [cand_ois[i] for i in range(len(cand_ois)) if float(max_uic_c[i]) <= seed_ic_cap + 0.02]
                    else:
                        surv_ois = cand_ois
                    if not surv_ois:
                        pos = b_end
                        continue
                    surv_ms = [int(order[oi]) for oi in surv_ois]
                    surv_sgns = col_sgn[surv_ms].astype(np.float32)
                    ufps_surv = fp_i8[surv_ms].astype(np.float32) * (surv_sgns * fp_sc[surv_ms])[:, None]
                    if g > 0:
                        cs_mat_s = np.abs(ufps_surv @ locked_fps[:g].T)
                        cs_ok = np.max(cs_mat_s, axis=1) <= seed_cs_cap
                        if g >= 5:
                            cs_ok &= np.mean(cs_mat_s, axis=1) <= seed_mean_cs_cap
                    else:
                        cs_ok = np.ones(len(surv_ois), dtype=bool)
                    for si_loc, oi in enumerate(surv_ois):
                        if not cs_ok[si_loc]:
                            continue
                        m = surv_ms[si_loc]
                        sgn = int(col_sgn[m])
                        ufp = ufps_surv[si_loc]
                        ic_v = view["ic_target"][m] * np.float32(sgn)
                        if g > 0:
                            if _max_abs_ic_corr_vec_vs_mat(ic_v, locked_proxy_ics[:g]) > seed_ic_cap:
                                continue
                            if _max_abs_ic_corr_vec_vs_mat(ic_v[face_cache.sub_eval_idx], locked_verif_ics[:g]) > seed_ic_cap + 0.015:
                                continue
                        vic0 = np.ascontiguousarray(ic_v[face_cache.sub_eval_idx], dtype=np.float32)
                        sc0, ok0, _ = _eval_verif_1d(vic0)
                        if not ok0 or sc0 <= 0.0:
                            dead_ord[oi] = True
                            used_cols.add(m)
                            continue
                        seed_picked = (m, sgn, sc0, ufp, vic0, oi)
                        break
                    pos = b_end
                if seed_picked is not None:
                    break
        else:
            for p_idx, (seed_cs_cap, seed_ic_cap, raw_cap_seed, seed_mean_cs_cap) in enumerate(seed_pass_specs):
                oi = pass_cursors[p_idx]
                while oi < n_ord and seed_picked is None:
                    b_end = min(n_ord, oi + 256)
                    cand_ois = []
                    for k_oi in range(oi, b_end):
                        m_k = int(order[k_oi])
                        if m_k in used_cols:
                            continue
                        if lineage_mgr is not None:
                            if not lineage_mgr.can_add_col(raw_counts, m_k, raw_cap_seed):
                                continue
                        elif raw_counts.get(int(seed_raws[k_oi]), 0) >= raw_cap_seed:
                            continue
                        cand_ois.append(k_oi)
                    if not cand_ois:
                        oi = b_end
                        continue
                    if g > 0:
                        uic_b = seed_uics[cand_ois]
                        max_uic_c = np.max(np.abs(uic_b @ locked_proxy_uics[:g].T), axis=1)
                        surv_ois = [cand_ois[i] for i in range(len(cand_ois)) if float(max_uic_c[i]) <= seed_ic_cap + 0.02]
                    else:
                        surv_ois = cand_ois
                    if not surv_ois:
                        oi = b_end
                        continue
                    surv_ms = [int(order[k_oi]) for k_oi in surv_ois]
                    surv_sgns = col_sgn[surv_ms].astype(np.float32)
                    ufps_surv = fp_i8[surv_ms].astype(np.float32) * (surv_sgns * fp_sc[surv_ms])[:, None]
                    if g > 0:
                        cs_mat_s = np.abs(ufps_surv @ locked_fps[:g].T)
                        cs_ok = np.max(cs_mat_s, axis=1) <= seed_cs_cap
                        if g >= 5:
                            cs_ok &= np.mean(cs_mat_s, axis=1) <= seed_mean_cs_cap
                    else:
                        cs_ok = np.ones(len(surv_ois), dtype=bool)
                    chosen_next_oi = b_end
                    for si_loc, k_oi in enumerate(surv_ois):
                        if not cs_ok[si_loc]:
                            continue
                        m = surv_ms[si_loc]
                        sgn = int(col_sgn[m])
                        ufp = ufps_surv[si_loc]
                        ic_v = view["ic_target"][m] * np.float32(sgn)
                        if g > 0:
                            if _max_abs_ic_corr_vec_vs_mat(ic_v, locked_proxy_ics[:g]) > seed_ic_cap:
                                continue
                            if _max_abs_ic_corr_vec_vs_mat(ic_v[face_cache.sub_eval_idx], locked_verif_ics[:g]) > seed_ic_cap + 0.015:
                                continue
                        vic0 = np.ascontiguousarray(ic_v[face_cache.sub_eval_idx], dtype=np.float32)
                        sc0, ok0, _ = _eval_verif_1d(vic0)
                        if not ok0 or sc0 <= 0.0:
                            used_cols.add(m)
                            continue
                        seed_picked = (m, sgn, sc0, ufp, vic0, k_oi)
                        chosen_next_oi = k_oi + 1
                        break
                    oi = chosen_next_oi
                pass_cursors[p_idx] = oi
                if seed_picked is not None:
                    break

        if seed_picked is None:
            break

        m0, sgn0, cur_sc, cur_ufp, cur_vic, oi0 = seed_picked
        dead_ord[oi0] = True
        sq_cur: list[tuple[int, int, float]] = [(m0, sgn0, 1.0)]
        used_cols.add(m0)
        if lineage_mgr is not None:
            lineage_mgr.add_col_counts(raw_counts, m0, +1)
        else:
            r0_m = _orig_raw(m0, n_raw)
            raw_counts[r0_m] = raw_counts.get(r0_m, 0) + 1

        for _step in range(MAX_SQUAD_LEN - 1):
            res = _search_best_addition(
                n_locked=g, base_members=sq_cur, cur_score=cur_sc,
                top_exact_m=top_exact_add, min_rel_gain=MIN_REL_GAIN_ADD,
            )
            if res is None:
                break
            m_w, sgn_w, w_w, sc_w, ufp_w, vic_w = res
            sq_cur.append((m_w, sgn_w, w_w))
            used_cols.add(m_w)
            if lineage_mgr is not None:
                lineage_mgr.add_col_counts(raw_counts, m_w, +1)
            else:
                rw = _orig_raw(m_w, n_raw)
                raw_counts[rw] = raw_counts.get(rw, 0) + 1
            cur_sc, cur_ufp, cur_vic = sc_w, ufp_w, vic_w

        if len(sq_cur) >= 2:
            for pos in range(len(sq_cur)):
                old_m, _, _ = sq_cur[pos]
                old_r = _orig_raw(old_m, n_raw)
                rem_members = sq_cur[:pos] + sq_cur[pos + 1 :]
                if lineage_mgr is not None:
                    lineage_mgr.add_col_counts(raw_counts, old_m, -1)
                else:
                    raw_counts[old_r] = max(0, raw_counts.get(old_r, 1) - 1)
                used_cols.discard(old_m)
                res = _search_best_addition(
                    n_locked=g, base_members=rem_members, cur_score=cur_sc,
                    top_exact_m=top_exact_swap, min_rel_gain=MIN_REL_GAIN_SWAP,
                )
                if res is not None:
                    m_w, sgn_w, w_w, sc_w, ufp_w, vic_w = res
                    sq_cur[pos] = (m_w, sgn_w, w_w)
                    used_cols.add(m_w)
                    if lineage_mgr is not None:
                        lineage_mgr.add_col_counts(raw_counts, m_w, +1)
                    else:
                        rw = _orig_raw(m_w, n_raw)
                        raw_counts[rw] = raw_counts.get(rw, 0) + 1
                    cur_sc, cur_ufp, cur_vic = sc_w, ufp_w, vic_w
                else:
                    used_cols.add(old_m)
                    if lineage_mgr is not None:
                        lineage_mgr.add_col_counts(raw_counts, old_m, +1)
                    else:
                        raw_counts[old_r] = raw_counts.get(old_r, 0) + 1

        _, _, _, sq_ic_clean, ufp_final = _build_squad_ic_and_fp(sq_cur)
        locked_squads.append(sq_cur)
        locked_fps[g] = ufp_final if np.linalg.norm(ufp_final) > 1e-8 else cur_ufp
        locked_proxy_ics[g] = sq_ic_clean
        uic_g = _to_unit_ic_1d(sq_ic_clean)
        locked_proxy_uics[g] = uic_g
        locked_verif_ics[g] = cur_vic
        _update_gs_basis(uic_g)

    return [(track_name, sq) for sq in locked_squads]


def eval_pool_grand_stats_gap(
    lib: ctypes.CDLL,
    provider_use,
    ctx_ar: dict,
    tmeta_bt: dict,
    bkt_t3: np.ndarray | None,
    cand_squads: list[list[tuple[int, int, float]]],
    *,
    gap: int = 5,
    use_turn3_b50: bool = True,
    chunk_size: int = 128,
    log_fn=None,
) -> dict:
    t0 = time.perf_counter()
    n_k = len(cand_squads)
    t_eval = int(ctx_ar.get("t_eval_len", ctx_ar["t_len"]))
    n_stocks = int(ctx_ar["n_stocks"])
    eff_ar = ctx_ar["eff_indices"]
    d_bt = len(eff_ar)
    eval_t_idx = np.arange(t_eval, dtype=np.int32)
    ir_sqrt = math.sqrt(50.0 if gap == 5 else 250.0)
    if n_k == 0:
        z0 = np.zeros((0, 0), dtype=np.float64)
        e0 = np.zeros(0, dtype=np.float64)
        return {
            "n_k": 0, "gap": int(gap), "ir_sqrt": ir_sqrt,
            "mu10": e0, "sd10": e0, "ir10": e0,
            "muc2": e0, "sdc2": e0, "irc2": e0,
            "ew_mu10": e0, "ew_ir10": e0, "ew_blend10": e0,
            "ew_muc2": e0, "ew_irc2": e0, "ew_blendc2": e0,
            "cs10_signed": z0, "csc2_signed": z0,
            "ic10_signed": z0, "icc2_signed": z0,
            "abs_cs10": z0, "abs_csc2": z0,
            "abs_ic10": z0, "abs_icc2": z0,
            "abs_ic10_ewguard": z0, "abs_icc2_ewguard": z0,
        }

    trad_ar = np.ascontiguousarray(ctx_ar["tradable"][:t_eval])
    sq10_ar = np.ascontiguousarray(ctx_ar["style_q_10_full"][:t_eval])
    sqc2_ar = np.ascontiguousarray(ctx_ar["style_q_c2_full"][:t_eval])
    ret_ar = np.ascontiguousarray((ctx_ar["ret_gap5"] if gap == 5 else ctx_ar["ret_gap1"])[:t_eval])
    rsum_ar = np.ascontiguousarray((ctx_ar["ret_sum_gap5"] if gap == 5 else ctx_ar["ret_sum_gap1"])[:t_eval])
    res_ar = np.ascontiguousarray(ctx_ar["restrict"][:t_eval])
    bkt_ar = np.ascontiguousarray(bkt_t3[:t_eval]) if (use_turn3_b50 and bkt_t3 is not None) else None

    cs_days = np.linspace(30, max(31, t_eval - 10), 60, dtype=np.int32)
    n_cs_d = len(cs_days)

    cs10_buf = _madvise_nohugepage(np.zeros((n_cs_d, n_k, n_stocks), dtype=np.float32))
    csc2_buf = _madvise_nohugepage(np.zeros((n_cs_d, n_k, n_stocks), dtype=np.float32))
    ic10_no = np.full((n_k, d_bt), np.nan, dtype=np.float32)
    ic10_dy = np.full((n_k, d_bt), np.nan, dtype=np.float32)
    icc2_no = np.full((n_k, d_bt), np.nan, dtype=np.float32)
    icc2_dy = np.full((n_k, d_bt), np.nan, dtype=np.float32)

    eff_chunk = max(1, min(int(chunk_size), 64, n_k))
    raw_c_buf = _madvise_nohugepage(np.empty((eff_chunk + 1, t_eval, n_stocks), dtype=np.float32))
    panel_buf = (
        _madvise_nohugepage(np.empty((eff_chunk, t_eval, n_stocks), dtype=np.float32))
        if bkt_ar is not None
        else None
    )
    neu_c_buf = _madvise_nohugepage(np.empty((eff_chunk, t_eval, n_stocks), dtype=np.float32))
    ic_no_buf = np.empty((eff_chunk, d_bt), dtype=np.float32)
    ic_dy_buf = np.empty((eff_chunk, d_bt), dtype=np.float32)
    # 新版 Rust 库中 sf_eval_tail_v4_exact_backtest 支持 4 个收益输出指针传 None（触发 IC-only 快路径）；
    # 若尚未重编旧 .so，则安全复用小缓冲避免空指针解引用
    use_ic_only_null = hasattr(lib, "sf_materialize_faces_u16_into_slots")
    if use_ic_only_null:
        top_buf = bot_buf = mkt_buf = rat_buf = None
    else:
        top_buf = np.empty((eff_chunk, d_bt), dtype=np.float64)
        bot_buf = np.empty((eff_chunk, d_bt), dtype=np.float64)
        mkt_buf = np.empty((eff_chunk, d_bt), dtype=np.float64)
        rat_buf = np.empty((eff_chunk, d_bt), dtype=np.float64)

    for c0 in range(0, n_k, eff_chunk):
        c1 = min(n_k, c0 + eff_chunk)
        sub_sq = cand_squads[c0:c1]
        sub_n = c1 - c0

        uniq_keys: list[tuple[int, int]] = []
        key_to_idx: dict[tuple[int, int], int] = {}
        for sq in sub_sq:
            for m, sgn, _ in sq:
                k = (int(m), int(sgn))
                if k not in key_to_idx:
                    key_to_idx[k] = len(uniq_keys)
                    uniq_keys.append(k)
        l_u = len(uniq_keys)
        u_u = provider_use.materialize_col_keys(uniq_keys, eval_t_idx, ctx_ar["win_len_turn"])

        offs = np.zeros(sub_n + 1, dtype=np.int32)
        ui_l, w_l = [], []
        for gi, sq in enumerate(sub_sq):
            offs[gi] = len(ui_l)
            for m, sgn, w in sq:
                ui_l.append(key_to_idx[(int(m), int(sgn))])
                w_l.append(float(w))
        offs[sub_n] = len(ui_l)
        ui_arr = np.ascontiguousarray(ui_l, dtype=np.int32)
        w_arr = np.ascontiguousarray(w_l, dtype=np.float32)

        raw_c = raw_c_buf[: sub_n + 1]
        lib.sf_combine_squads_from_uniq(
            ptr_f32(u_u), l_u, t_eval, n_stocks,
            ptr_i32(offs), ptr_i32(ui_arr), ptr_f32(w_arr), sub_n, ptr_f32(raw_c),
        )
        del u_u

        if bkt_ar is not None and panel_buf is not None:
            p_cont = panel_buf[:sub_n]
            stratified_rank_3d_into(raw_c_buf[:sub_n], bkt_ar, trad_ar, 3, 0.50, p_cont)
        else:
            p_cont = raw_c_buf[:sub_n]

        neu_c = neu_c_buf[:sub_n]
        ic_no_c = ic_no_buf[:sub_n]
        ic_dy_c = ic_dy_buf[:sub_n]
        for tag, style_q, n_st in (("b10", sq10_ar, int(ctx_ar["n_b10"])), ("c2", sqc2_ar, int(ctx_ar["n_c2"]))):
            lib.sf_neutralize_block(
                ptr_f32(p_cont), sub_n, t_eval, n_stocks,
                ptr_u8(trad_ar), ptr_f32(style_q), n_st, ptr_f32(neu_c),
            )
            if tag == "b10":
                for di_pos, d_row in enumerate(cs_days):
                    cs10_buf[di_pos, c0:c1, :] = neu_c[:, int(d_row), :]
            else:
                for di_pos, d_row in enumerate(cs_days):
                    csc2_buf[di_pos, c0:c1, :] = neu_c[:, int(d_row), :]

            lib.sf_eval_tail_v4_exact_backtest(
                ptr_f32(neu_c), sub_n, t_eval, n_stocks,
                ptr_f32(ret_ar), ptr_f32(rsum_ar), ptr_f32(res_ar),
                ptr_i32(eff_ar), d_bt, int(gap), 10,
                None if use_ic_only_null else ptr_f64(top_buf[:sub_n]),
                None if use_ic_only_null else ptr_f64(bot_buf[:sub_n]),
                None if use_ic_only_null else ptr_f64(mkt_buf[:sub_n]),
                None if use_ic_only_null else ptr_f64(rat_buf[:sub_n]),
                ptr_f32(ic_no_c), ptr_f32(ic_dy_c),
            )
            if tag == "b10":
                ic10_no[c0:c1] = ic_no_c
                ic10_dy[c0:c1] = ic_dy_c
            else:
                icc2_no[c0:c1] = ic_no_c
                icc2_dy[c0:c1] = ic_dy_c

    del raw_c_buf, panel_buf, neu_c_buf, ic_no_buf, ic_dy_buf, top_buf, bot_buf, mkt_buf, rat_buf

    def _cs_from_buf(buf: np.ndarray) -> np.ndarray:
        corr_acc = np.zeros((n_k, n_k), dtype=np.float64)
        n_vd = 0
        for di_pos, d_row in enumerate(cs_days):
            tr_ok = trad_ar[int(d_row)] != 0
            if int(tr_ok.sum()) < 300:
                continue
            mat = buf[di_pos][:, tr_ok].astype(np.float64)
            fin = np.isfinite(mat)
            cnt_r = fin.sum(axis=1)
            row_ok = cnt_r >= 200
            if int(row_ok.sum()) < max(1, n_k // 2):
                continue
            mu_r = np.where(row_ok, np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt_r, 1), 0.0)
            cen = np.where(fin, mat - mu_r[:, None], 0.0)
            nrm = np.linalg.norm(cen, axis=1)
            vn = nrm > 1e-9
            unit = np.zeros_like(cen)
            unit[vn] = cen[vn] / nrm[vn, None]
            c_day = unit @ unit.T
            np.fill_diagonal(c_day, 1.0)
            corr_acc += c_day
            n_vd += 1
        return (corr_acc / n_vd) if n_vd > 0 else np.eye(n_k, dtype=np.float64)

    cs10_signed = _cs_from_buf(cs10_buf)
    csc2_signed = _cs_from_buf(csc2_buf)
    del cs10_buf, csc2_buf

    ic10_cmat, _ = pairwise_ic_corr_matrix_strict(ic10_dy)
    icc2_cmat, _ = pairwise_ic_corr_matrix_strict(icc2_dy)
    abs_ic10_full = np.abs(ic10_cmat)
    abs_icc2_full = np.abs(icc2_cmat)

    w_ew25 = tmeta_bt["w_ew25"]
    abs_ic10_ew = pairwise_weighted_ic_corr_matrix(ic10_dy, w_ew25)
    abs_icc2_ew = pairwise_weighted_ic_corr_matrix(icc2_dy, w_ew25)

    def _summarize_no(ic_no_mat: np.ndarray):
        mu_a = np.full(n_k, -1e9, dtype=np.float64)
        sd_a = np.ones(n_k, dtype=np.float64)
        ir_a = np.full(n_k, -1e9, dtype=np.float64)
        ew_mu_a = np.full(n_k, -1e9, dtype=np.float64)
        ew_ir_a = np.full(n_k, -1e9, dtype=np.float64)
        ew_blend_a = np.full(n_k, -1e9, dtype=np.float64)
        for i in range(n_k):
            row = ic_no_mat[i]
            fin = np.isfinite(row)
            if int(fin.sum()) >= 20:
                vals = row[fin].astype(np.float64)
                mu = float(np.mean(vals))
                sd = max(float(np.std(vals, ddof=0)), 1e-6)
                mu_a[i] = mu; sd_a[i] = sd; ir_a[i] = float((mu / sd) * ir_sqrt)
                w_f = w_ew25[fin]
                ws = float(np.sum(w_f))
                if ws > 1e-9:
                    mu_e = float(np.sum(w_f * vals) / ws)
                    sd_e = float(np.sqrt(max(float(np.sum(w_f * (vals - mu_e) ** 2) / ws), 1e-12)))
                    ew_mu_a[i] = mu_e
                    ew_ir_a[i] = float((mu_e / sd_e) * ir_sqrt)
            sc_b, _, _, ok_b = score_ic_1d_gap(row, tmeta_bt, "blend50_full_ewma2p5", ir_sqrt, min_cnt=20)
            if ok_b and sc_b > 0.0:
                ew_blend_a[i] = sc_b
        return mu_a, sd_a, ir_a, ew_mu_a, ew_ir_a, ew_blend_a

    mu10, sd10, ir10, ew_mu10, ew_ir10, ew_blend10 = _summarize_no(ic10_no)
    muc2, sdc2, irc2, ew_muc2, ew_irc2, ew_blendc2 = _summarize_no(icc2_no)
    del ic10_no, ic10_dy, icc2_no, icc2_dy
    _trim_malloc()

    _log(f"  [候选池精确双尺统计完成] gap={gap}, n_cands={n_k}, turn3={use_turn3_b50}, 耗时={time.perf_counter()-t0:.1f}s", log_fn)
    return {
        "n_k": n_k, "gap": int(gap), "ir_sqrt": ir_sqrt,
        "mu10": mu10, "sd10": sd10, "ir10": ir10,
        "muc2": muc2, "sdc2": sdc2, "irc2": irc2,
        "ew_mu10": ew_mu10, "ew_ir10": ew_ir10, "ew_blend10": ew_blend10,
        "ew_muc2": ew_muc2, "ew_irc2": ew_irc2, "ew_blendc2": ew_blendc2,
        "cs10_signed": cs10_signed, "csc2_signed": csc2_signed,
        "ic10_signed": ic10_cmat, "icc2_signed": icc2_cmat,
        "abs_cs10": np.abs(cs10_signed), "abs_csc2": np.abs(csc2_signed),
        "abs_ic10": abs_ic10_full, "abs_icc2": abs_icc2_full,
        "abs_ic10_ewguard": np.maximum(abs_ic10_full, abs_ic10_ew),
        "abs_icc2_ewguard": np.maximum(abs_icc2_full, abs_icc2_ew),
    }


def reweight_squads_ridge_strong(
    ic_all: np.ndarray,
    fp_i8: np.ndarray,
    fp_sc: np.ndarray,
    squads: list[tuple[str, list[tuple[int, int, float]]]],
) -> list[tuple[str, list[tuple[int, int, float]]]]:
    """完整 V2 团内马科维茨强收缩正权（W5_RidgeICIR，支持 gap5/gap1 任意 IC 矩阵）。"""
    lam_cov = 0.30
    lam_mu = 0.30
    blend_eq = 0.15
    out: list[tuple[str, list[tuple[int, int, float]]]] = []

    for trk, sq in squads:
        m_len = len(sq)
        if m_len <= 1:
            out.append((trk, list(sq)))
            continue
        ic_mat = np.empty((m_len, ic_all.shape[1]), dtype=np.float64)
        w_orig = np.array([float(w) for _, _, w in sq], dtype=np.float64)
        for j, (m_j, s_j, _) in enumerate(sq):
            ic_mat[j] = ic_all[m_j].astype(np.float64) * float(s_j)

        fin = np.isfinite(ic_mat)
        mu = np.array(
            [float(np.mean(ic_mat[j, fin[j]])) if fin[j].sum() >= 10 else 0.0 for j in range(m_len)],
            dtype=np.float64,
        )
        centered = np.where(fin, ic_mat - mu[:, None], 0.0)
        denom_cnt = np.maximum(fin.astype(np.float64) @ fin.astype(np.float64).T, 10.0)
        sigma = (centered @ centered.T) / denom_cnt
        diag_var = np.maximum(np.diag(sigma), 1e-8)

        sigma_sh = (1.0 - lam_cov) * sigma + lam_cov * np.diag(diag_var)
        mu_pos = np.maximum(mu, 1e-4)
        mu_sh = (1.0 - lam_mu) * mu_pos + lam_mu * float(np.mean(mu_pos))
        try:
            w_opt = np.linalg.solve(sigma_sh, mu_sh)
        except np.linalg.LinAlgError:
            w_opt = np.ones(m_len, dtype=np.float64)
        w_opt = np.maximum(w_opt, 0.10 * float(np.mean(np.maximum(w_opt, 1e-6))))
        w_opt = w_opt / max(float(np.mean(w_opt)), 1e-8)
        w_opt = np.clip(w_opt, 0.25, 2.00)
        w_new = blend_eq * (w_orig / max(float(np.mean(w_orig)), 1e-8)) + (1.0 - blend_eq) * w_opt
        w_new = w_new / max(float(np.mean(w_new)), 1e-8)
        out.append((trk, [(int(m_j), int(s_j), float(w_new[j])) for j, (m_j, s_j, _) in enumerate(sq)]))
    return out


def pack_45_grand_2opt_v2(
    cands_meta: list[tuple[str, list[tuple[int, int, float]]]],
    stats: dict,
    n_raw: int,
    *,
    k_final: int = K_FINAL_SQUADS,
    use_ewma_score: bool = True,
    use_ewguard: bool = True,
    w_comp_ir: float = 0.55,
    w_comp_ic: float = 0.20,
    w_single_ir: float = 0.10,
    w_single_ic: float = 0.15,
    cov_shrink: float = 0.15,
    ir_floor_ratio: float = 0.80,
    mu_floor_ratio: float = 0.78,
    do_2opt: bool = True,
    lineage_mgr=None,
) -> tuple[list[tuple[str, list[tuple[int, int, float]]]], list[int], dict]:
    """完整 V2 组合级挑团优化 + 一对一换人（O3 + 2-Opt，兼容 HBS 穿透血缘）。"""
    n_k = len(cands_meta)
    ir_sqrt = float(stats["ir_sqrt"])
    abs_cs10 = stats["abs_cs10"]
    abs_ic10_gate = stats["abs_ic10_ewguard"] if use_ewguard else stats["abs_ic10"]
    abs_icc2_gate = stats["abs_icc2_ewguard"] if use_ewguard else stats["abs_icc2"]

    if use_ewma_score:
        mu_full_min = np.minimum(stats["mu10"], stats["muc2"])
        mu_ew_min = np.minimum(stats["ew_mu10"], stats["ew_muc2"])
        mu_v = 0.50 * mu_full_min + 0.50 * mu_ew_min
        ir_v = np.minimum(stats["ew_blend10"], stats["ew_blendc2"])
        base_valid_strict = (
            (stats["mu10"] > 0.0) & (stats["muc2"] > 0.0)
            & (stats["ir10"] > 0.0) & (stats["irc2"] > 0.0)
            & (stats["ew_blend10"] > 0.0) & (stats["ew_blendc2"] > 0.0)
            & (mu_v > 0.0)
        )
        base_valid_full = (stats["mu10"] > 0.0) & (stats["muc2"] > 0.0) & (stats["ir10"] > 0.0) & (stats["irc2"] > 0.0)
    else:
        mu_v = np.minimum(stats["mu10"], stats["muc2"])
        ir_v = np.minimum(stats["ir10"], stats["irc2"])
        base_valid_strict = (stats["mu10"] > 0.0) & (stats["muc2"] > 0.0) & (stats["ir10"] > 0.0) & (stats["irc2"] > 0.0)
        base_valid_full = base_valid_strict

    def _shrunk_cov(sd_vec: np.ndarray, cmat: np.ndarray, lam: float) -> np.ndarray:
        c_reg = (1.0 - lam) * (0.5 * (cmat + cmat.T)) + lam * np.eye(n_k, dtype=np.float64)
        np.fill_diagonal(c_reg, 1.0)
        return c_reg * (sd_vec[:, None] * sd_vec[None, :])

    cov10 = _shrunk_cov(stats["sd10"], stats["ic10_signed"], cov_shrink)
    covc2 = _shrunk_cov(stats["sdc2"], stats["icc2_signed"], cov_shrink)
    cov_m = 0.5 * cov10 + 0.5 * covc2
    cs_s = 0.5 * (
        0.5 * (stats["cs10_signed"] + stats["cs10_signed"].T)
        + 0.5 * (stats["csc2_signed"] + stats["csc2_signed"].T)
    )
    cs_m = 0.90 * cs_s + 0.10 * np.eye(n_k, dtype=np.float64)
    np.fill_diagonal(cs_m, 1.0)

    bv_idx = np.flatnonzero(base_valid_strict)
    if len(bv_idx) < k_final:
        mu_v = np.where(base_valid_strict, mu_v, np.minimum(stats["mu10"], stats["muc2"]))
        ir_v = np.where(base_valid_strict, ir_v, np.minimum(stats["ir10"], stats["irc2"]))
        bv_idx = np.flatnonzero(base_valid_full)
    if len(bv_idx) == 0:
        return [], [], {"strict_b0_gate_ok": False, "n_squads": 0}

    top_ref_n = min(max(k_final, 1), len(bv_idx))
    top45_ir = np.sort(ir_v[bv_idx])[-top_ref_n:]
    top45_mu = np.sort(mu_v[bv_idx])[-top_ref_n:]
    ref_single_ir = max(float(np.mean(top45_ir)), 1.0)
    ref_single_ic = max(float(np.mean(top45_mu)), 0.0025)
    ref_comp_ir = max(ref_single_ir * 1.85, 1.0)
    ref_comp_ic = max(ref_single_ic * 2.45, 0.005)

    ir_floor = ir_floor_ratio * float(np.median(top45_ir))
    mu_floor = mu_floor_ratio * float(np.median(top45_mu))
    qual_valid = base_valid_strict & (ir_v >= ir_floor) & (mu_v >= mu_floor)
    v_idx_primary = np.flatnonzero(qual_valid)
    v_idx_fallback = bv_idx

    cand_raws = (
        [lineage_mgr.get_squad_lineages(sq) for _, sq in cands_meta]
        if lineage_mgr is not None
        else [[_orig_raw(m, n_raw) for m, _, _ in sq] for _, sq in cands_meta]
    )
    cand_trks = [trk for trk, _ in cands_meta]
    cand_sigs = [frozenset((int(m), int(s)) for m, s, _ in sq) for _, sq in cands_meta]

    q_strict = max(1, int(round(k_final * 0.60)))
    q_mid = min(k_final, max(q_strict, int(round(k_final * 0.67))))
    pass_specs = [
        (0.35, 0.17, 0.550, INTER_IC_CORR_HARD, q_strict, MAX_RAW_REUSE_FINAL),
        (INTER_MAX_CORR, INTER_MEAN_CORR, 0.575, INTER_IC_CORR_HARD, q_mid, MAX_RAW_REUSE_FINAL),
        (0.38, 0.19, INTER_IC_CORR_HARD, INTER_IC_CORR_HARD, k_final, MAX_RAW_REUSE_FINAL),
    ]

    sel: list[int] = []
    sel_set: set[int] = set()
    seen_sigs: set[frozenset[tuple[int, int]]] = set()
    raw_counts: dict[int, int] = {}
    trk_cnt: dict[str, int] = {}

    def _set_obj(s_idx: list[int]) -> float:
        m = len(s_idx)
        if m == 0:
            return -1e9
        arr = np.asarray(s_idx, dtype=np.int64)
        sum_mu = float(np.sum(mu_v[arr]))
        sum_ir = float(np.sum(ir_v[arr]))
        var_ic = float(np.sum(cov_m[np.ix_(arr, arr)]))
        var_cs = float(np.sum(cs_m[np.ix_(arr, arr)]))
        comp_ir = (sum_mu / max(np.sqrt(max(var_ic, 1e-12)), 1e-9)) * ir_sqrt
        comp_ic = sum_mu / max(np.sqrt(max(var_cs, 1e-12)), 1e-9)
        return (
            w_comp_ir * (comp_ir / ref_comp_ir)
            + w_comp_ic * (comp_ic / ref_comp_ic)
            + w_single_ir * ((sum_ir / m) / ref_single_ir)
            + w_single_ic * ((sum_mu / m) / ref_single_ic)
        )

    active_gate = pass_specs[0]
    used_fallback_in_fill = False
    for pool_idx_arr in (v_idx_primary, v_idx_fallback):
        if len(sel) >= k_final:
            break
        if pool_idx_arr is v_idx_fallback:
            used_fallback_in_fill = True
        for cs_cap, mean_cs_cap, ic_cap, c2_cap, quota_cap, raw_cap in pass_specs:
            active_gate = (cs_cap, mean_cs_cap, ic_cap, c2_cap, quota_cap, raw_cap)
            while len(sel) < k_final:
                m_cur = len(sel)
                if m_cur > 0:
                    arr = np.asarray(sel, dtype=np.int64)
                    sum_mu = float(np.sum(mu_v[arr]))
                    sum_ir = float(np.sum(ir_v[arr]))
                    var_ic = float(np.sum(cov_m[np.ix_(arr, arr)]))
                    var_cs = float(np.sum(cs_m[np.ix_(arr, arr)]))
                    cov_to_sel = np.sum(cov_m[:, arr], axis=1)
                    cs_to_sel = np.sum(cs_m[:, arr], axis=1)
                    max_cs_v = np.max(abs_cs10[:, arr], axis=1)
                    mean_cs_v = np.mean(abs_cs10[:, arr], axis=1)
                    max_ic10_v = np.max(abs_ic10_gate[:, arr], axis=1)
                    max_icc2_v = np.max(abs_icc2_gate[:, arr], axis=1)
                else:
                    sum_mu = sum_ir = var_ic = var_cs = 0.0
                    cov_to_sel = cs_to_sel = None
                    max_cs_v = mean_cs_v = max_ic10_v = max_icc2_v = None

                best_ci = -1
                best_obj = -1e18
                for ci in pool_idx_arr:
                    ci = int(ci)
                    if ci in sel_set or cand_sigs[ci] in seen_sigs:
                        continue
                    if trk_cnt.get(cand_trks[ci], 0) >= quota_cap:
                        continue
                    if any(raw_counts.get(r, 0) + cand_raws[ci].count(r) > raw_cap for r in set(cand_raws[ci])):
                        continue
                    if m_cur > 0:
                        if float(max_cs_v[ci]) > cs_cap:
                            continue
                        if m_cur >= 5 and float(mean_cs_v[ci]) > mean_cs_cap:
                            continue
                        if float(max_ic10_v[ci]) > ic_cap:
                            continue
                        if float(max_icc2_v[ci]) > c2_cap:
                            continue
                        new_mu = sum_mu + float(mu_v[ci])
                        new_ir = sum_ir + float(ir_v[ci])
                        new_vic = var_ic + float(cov_m[ci, ci]) + 2.0 * float(cov_to_sel[ci])
                        new_vcs = var_cs + float(cs_m[ci, ci]) + 2.0 * float(cs_to_sel[ci])
                    else:
                        new_mu = float(mu_v[ci])
                        new_ir = float(ir_v[ci])
                        new_vic = float(cov_m[ci, ci])
                        new_vcs = float(cs_m[ci, ci])
                    comp_ir = (new_mu / max(np.sqrt(max(new_vic, 1e-12)), 1e-9)) * ir_sqrt
                    comp_ic = new_mu / max(np.sqrt(max(new_vcs, 1e-12)), 1e-9)
                    obj = (
                        w_comp_ir * (comp_ir / ref_comp_ir)
                        + w_comp_ic * (comp_ic / ref_comp_ic)
                        + w_single_ir * ((new_ir / (m_cur + 1)) / ref_single_ir)
                        + w_single_ic * ((new_mu / (m_cur + 1)) / ref_single_ic)
                    )
                    if obj > best_obj:
                        best_obj = obj
                        best_ci = ci

                if best_ci < 0:
                    break
                sel.append(best_ci)
                sel_set.add(best_ci)
                seen_sigs.add(cand_sigs[best_ci])
                trk_cnt[cand_trks[best_ci]] = trk_cnt.get(cand_trks[best_ci], 0) + 1
                for r in cand_raws[best_ci]:
                    raw_counts[r] = raw_counts.get(r, 0) + 1
            if len(sel) >= k_final:
                break

    init_obj = _set_obj(sel)
    n_swaps = 0
    swap_pool = v_idx_fallback if used_fallback_in_fill else v_idx_primary

    if do_2opt and len(sel) >= 6:
        cs_cap, mean_cs_cap, ic_cap, c2_cap, quota_cap, raw_cap = active_gate
        g_info = verify_grand_gates_v2(sel, cands_meta, stats, n_raw, use_ewguard=use_ewguard, lineage_mgr=lineage_mgr)
        cur_ic10_mx = g_info["train_max_ic10_ewguard"] if use_ewguard else g_info["train_max_ic10"]
        eff_cs_cap = min(cs_cap, 0.35 if g_info["train_max_cs10"] <= 0.35 else (0.36 if g_info["train_max_cs10"] <= 0.36 else 0.38))
        eff_mean_cs = min(mean_cs_cap, 0.17 if g_info["train_mean_cs10"] <= 0.17 else (0.18 if g_info["train_mean_cs10"] <= 0.18 else 0.19))
        eff_ic10_cap = min(ic_cap, 0.550 if cur_ic10_mx <= 0.550 else (0.575 if cur_ic10_mx <= 0.575 else INTER_IC_CORR_HARD))
        eff_icc2_cap = INTER_IC_CORR_HARD
        eff_quota = min(max(max(trk_cnt.values(), default=0), q_strict), quota_cap)

        cur_obj = init_obj
        for _sweep in range(80):
            m_cur = len(sel)
            arr = np.asarray(sel, dtype=np.int64)
            sum_mu = float(np.sum(mu_v[arr]))
            sum_ir = float(np.sum(ir_v[arr]))
            var_ic = float(np.sum(cov_m[np.ix_(arr, arr)]))
            var_cs = float(np.sum(cs_m[np.ix_(arr, arr)]))
            cov_all_sel = np.sum(cov_m[:, arr], axis=1)
            cs_all_sel = np.sum(cs_m[:, arr], axis=1)
            abs_cs_all_sel = np.sum(abs_cs10[:, arr], axis=1)
            total_abs_cs_offdiag = float(np.sum(abs_cs10[np.ix_(arr, arr)])) - float(np.sum(np.diag(abs_cs10)[arr]))
            n_pairs_cur = max(1, m_cur * (m_cur - 1))

            cands_out = [int(c) for c in swap_pool if int(c) not in sel_set and cand_sigs[int(c)] not in seen_sigs]
            if not cands_out:
                break
            out_arr = np.asarray(cands_out, dtype=np.int64)
            best_swap = None
            best_new_obj = cur_obj + 1e-6

            for pos_a in range(m_cur):
                a = sel[pos_a]
                trk_a = cand_trks[a]
                rem_arr = np.delete(arr, pos_a)
                max_cs_b = np.max(abs_cs10[np.ix_(out_arr, rem_arr)], axis=1)
                sum_cs_b = abs_cs_all_sel[out_arr] - abs_cs10[out_arr, a]
                mean_cs_b = sum_cs_b / max(1, m_cur - 1)
                sum_cs_a = float(abs_cs_all_sel[a] - abs_cs10[a, a])
                new_global_mean_cs = (total_abs_cs_offdiag - 2.0 * sum_cs_a + 2.0 * sum_cs_b) / n_pairs_cur
                max_ic10_b = np.max(abs_ic10_gate[np.ix_(out_arr, rem_arr)], axis=1)
                max_icc2_b = np.max(abs_icc2_gate[np.ix_(out_arr, rem_arr)], axis=1)
                feas = (
                    (max_cs_b <= eff_cs_cap)
                    & (mean_cs_b <= eff_mean_cs)
                    & (new_global_mean_cs <= eff_mean_cs)
                    & (max_ic10_b <= eff_ic10_cap)
                    & (max_icc2_b <= eff_icc2_cap)
                )
                feas_locs = np.flatnonzero(feas)
                if len(feas_locs) == 0:
                    continue

                base_mu = sum_mu - float(mu_v[a])
                base_ir = sum_ir - float(ir_v[a])
                base_vic = var_ic - 2.0 * float(cov_all_sel[a]) + float(cov_m[a, a])
                base_vcs = var_cs - 2.0 * float(cs_all_sel[a]) + float(cs_m[a, a])

                fb = out_arr[feas_locs]
                cov_b_rem = cov_all_sel[fb] - cov_m[fb, a]
                cs_b_rem = cs_all_sel[fb] - cs_m[fb, a]
                new_mu = base_mu + mu_v[fb]
                new_ir = base_ir + ir_v[fb]
                new_vic = base_vic + np.diag(cov_m)[fb] + 2.0 * cov_b_rem
                new_vcs = base_vcs + np.diag(cs_m)[fb] + 2.0 * cs_b_rem
                comp_ir = (new_mu / np.maximum(np.sqrt(np.maximum(new_vic, 1e-12)), 1e-9)) * ir_sqrt
                comp_ic = new_mu / np.maximum(np.sqrt(np.maximum(new_vcs, 1e-12)), 1e-9)
                objs = (
                    w_comp_ir * (comp_ir / ref_comp_ir)
                    + w_comp_ic * (comp_ic / ref_comp_ic)
                    + w_single_ir * ((new_ir / m_cur) / ref_single_ir)
                    + w_single_ic * ((new_mu / m_cur) / ref_single_ic)
                )
                ord_f = np.argsort(-objs)
                for loc_o in ord_f:
                    if float(objs[loc_o]) <= best_new_obj:
                        break
                    b = int(fb[loc_o])
                    trk_b = cand_trks[b]
                    if trk_b != trk_a and trk_cnt.get(trk_b, 0) + 1 > eff_quota:
                        continue
                    tmp_raw_ok = True
                    for r in set(cand_raws[b]):
                        cur_c = raw_counts.get(r, 0) - cand_raws[a].count(r)
                        if cur_c + cand_raws[b].count(r) > raw_cap:
                            tmp_raw_ok = False
                            break
                    if not tmp_raw_ok:
                        continue
                    best_new_obj = float(objs[loc_o])
                    best_swap = (pos_a, a, b)
                    break

            if best_swap is None:
                break
            pos_a, a, b = best_swap
            sel[pos_a] = b
            sel_set.remove(a)
            sel_set.add(b)
            seen_sigs.discard(cand_sigs[a])
            seen_sigs.add(cand_sigs[b])
            trk_cnt[cand_trks[a]] -= 1
            trk_cnt[cand_trks[b]] = trk_cnt.get(cand_trks[b], 0) + 1
            for r in cand_raws[a]:
                raw_counts[r] = max(0, raw_counts.get(r, 1) - 1)
            for r in cand_raws[b]:
                raw_counts[r] = raw_counts.get(r, 0) + 1
            cur_obj = best_new_obj
            n_swaps += 1

    gate_audit = verify_grand_gates_v2(sel, cands_meta, stats, n_raw, use_ewguard=use_ewguard, lineage_mgr=lineage_mgr)
    gate_audit["init_obj"] = round(init_obj, 5)
    gate_audit["final_obj"] = round(_set_obj(sel), 5)
    gate_audit["n_2opt_swaps"] = int(n_swaps)
    gate_audit["n_qual_pool"] = int(len(v_idx_primary))
    gate_audit["pool_size"] = int(n_k)
    return [cands_meta[ci] for ci in sel], sel, gate_audit


def verify_grand_gates_v2(
    sel_indices: list[int],
    cands_meta: list[tuple[str, list[tuple[int, int, float]]]],
    stats: dict,
    n_raw: int,
    *,
    use_ewguard: bool = True,
    lineage_mgr=None,
) -> dict:
    m = len(sel_indices)
    if m == 0:
        return {"strict_b0_gate_ok": False, "n_squads": 0, "pass_used": 0}
    arr = np.asarray(sel_indices, dtype=np.int64)
    selected = [cands_meta[i] for i in sel_indices]

    if m >= 2:
        iu = np.triu_indices(m, k=1)
        sub_cs10 = stats["abs_cs10"][np.ix_(arr, arr)][iu]
        sub_ic10 = stats["abs_ic10"][np.ix_(arr, arr)][iu]
        sub_icc2 = stats["abs_icc2"][np.ix_(arr, arr)][iu]
        sub_ic10_ew = stats["abs_ic10_ewguard"][np.ix_(arr, arr)][iu]
        sub_icc2_ew = stats["abs_icc2_ewguard"][np.ix_(arr, arr)][iu]
        mx_cs10, mn_cs10 = float(np.max(sub_cs10)), float(np.mean(sub_cs10))
        mx_ic10, mn_ic10 = float(np.max(sub_ic10)), float(np.mean(sub_ic10))
        mx_icc2, mn_icc2 = float(np.max(sub_icc2)), float(np.mean(sub_icc2))
        mx_ic10_ew, mx_icc2_ew = float(np.max(sub_ic10_ew)), float(np.max(sub_icc2_ew))
    else:
        mx_cs10 = mn_cs10 = mx_ic10 = mn_ic10 = mx_icc2 = mn_icc2 = mx_ic10_ew = mx_icc2_ew = 0.0

    raw_cnt: dict[int, int] = {}
    trk_cnt: dict[str, int] = {}
    max_sq_len = 0
    for trk, sq in selected:
        trk_cnt[trk] = trk_cnt.get(trk, 0) + 1
        max_sq_len = max(max_sq_len, len(sq))
        sq_lins = lineage_mgr.get_squad_lineages(sq) if lineage_mgr is not None else [_orig_raw(m_id, n_raw) for m_id, _, _ in sq]
        for r0 in sq_lins:
            raw_cnt[r0] = raw_cnt.get(r0, 0) + 1
    mx_reuse = max(raw_cnt.values()) if raw_cnt else 0
    mx_trk = max(trk_cnt.values()) if trk_cnt else 0

    chk_ic10 = mx_ic10_ew if use_ewguard else mx_ic10
    chk_icc2 = mx_icc2_ew if use_ewguard else mx_icc2
    if mx_cs10 <= 0.3501 and mn_cs10 <= 0.1701 and chk_ic10 <= 0.5501 and chk_icc2 <= 0.5901 and mx_trk <= 27:
        pass_used = 1
    elif mx_cs10 <= 0.3601 and mn_cs10 <= 0.1801 and chk_ic10 <= 0.5751 and chk_icc2 <= 0.5901 and mx_trk <= 30:
        pass_used = 2
    else:
        pass_used = 3

    gate_ok = (
        mx_cs10 <= 0.3805
        and mn_cs10 <= 0.1905
        and mx_ic10 <= INTER_IC_CORR_HARD + 1e-4
        and mx_icc2 <= INTER_IC_CORR_HARD + 1e-4
        and (not use_ewguard or (mx_ic10_ew <= INTER_IC_CORR_HARD + 1e-4 and mx_icc2_ew <= INTER_IC_CORR_HARD + 1e-4))
        and mx_reuse <= MAX_RAW_REUSE_FINAL
        and max_sq_len <= MAX_SQUAD_LEN
    )
    n_raw_comp = lineage_mgr.n_raw_ext if lineage_mgr is not None else n_raw
    comp = summarize_squad_composition(selected, n_raw_comp)
    return {
        "strict_b0_gate_ok": bool(gate_ok),
        "use_ewguard": bool(use_ewguard),
        "pass_used": int(pass_used),
        "n_squads": int(m),
        "avg_squad_size": round(float(np.mean([len(sq) for _, sq in selected])), 2),
        "max_squad_len": int(max_sq_len),
        "max_raw_reuse": int(mx_reuse),
        "n_unique_orig_raws": int(len(raw_cnt)),
        "track_counts": dict(sorted(trk_cnt.items())),
        "train_max_cs10": round(mx_cs10, 4),
        "train_mean_cs10": round(mn_cs10, 4),
        "train_max_ic10": round(mx_ic10, 4),
        "train_mean_ic10": round(mn_ic10, 4),
        "train_max_icc2": round(mx_icc2, 4),
        "train_mean_icc2": round(mn_icc2, 4),
        "train_max_ic10_ewguard": round(mx_ic10_ew, 4),
        "train_max_icc2_ewguard": round(mx_icc2_ew, 4),
        "new_member_ratio": comp["new_member_ratio"],
        "n_squads_with_new": comp["n_squads_with_new"],
        "new_slot_hist": comp["new_slot_hist"],
    }


def arbitrate_simple_greedy_v2(
    cands_meta: list[tuple[str, list[tuple[int, int, float]]]],
    stats: dict,
    n_raw: int,
    *,
    k_final: int = K_FINAL_SQUADS,
    use_ewma_score: bool = True,
    use_ewguard: bool = True,
    lineage_mgr=None,
) -> tuple[list[tuple[str, list[tuple[int, int, float]]]], list[int], dict]:
    """极简 V2 单团得分降序三趟贪心排阵（原版 1/0.5 权、无马科维茨/2-Opt、严守同款相关性+EWGuard红线）。"""
    abs_cs10 = stats["abs_cs10"]
    abs_ic10_gate = stats["abs_ic10_ewguard"] if use_ewguard else stats["abs_ic10"]
    abs_icc2_gate = stats["abs_icc2_ewguard"] if use_ewguard else stats["abs_icc2"]

    if use_ewma_score:
        ir_v = np.minimum(stats["ew_blend10"], stats["ew_blendc2"])
        valid = (
            (stats["mu10"] > 0.0) & (stats["muc2"] > 0.0)
            & (stats["ir10"] > 0.0) & (stats["irc2"] > 0.0)
            & (stats["ew_blend10"] > 0.0) & (stats["ew_blendc2"] > 0.0)
        )
        if int(valid.sum()) < k_final:
            ir_v = np.where(valid, ir_v, np.minimum(stats["ir10"], stats["irc2"]))
            valid = (stats["mu10"] > 0.0) & (stats["muc2"] > 0.0) & (stats["ir10"] > 0.0) & (stats["irc2"] > 0.0)
    else:
        ir_v = np.minimum(stats["ir10"], stats["irc2"])
        valid = (stats["mu10"] > 0.0) & (stats["muc2"] > 0.0) & (stats["ir10"] > 0.0) & (stats["irc2"] > 0.0)

    scores = np.where(valid, ir_v, -1e9)
    order = np.argsort(-scores)

    q_strict = max(1, int(round(k_final * 0.60)))
    q_mid = min(k_final, max(q_strict, int(round(k_final * 0.67))))
    pass_specs = [
        (0.35, 0.17, 0.550, INTER_IC_CORR_HARD, q_strict, MAX_RAW_REUSE_FINAL),
        (INTER_MAX_CORR, INTER_MEAN_CORR, 0.575, INTER_IC_CORR_HARD, q_mid, MAX_RAW_REUSE_FINAL),
        (0.38, 0.19, INTER_IC_CORR_HARD, INTER_IC_CORR_HARD, k_final, MAX_RAW_REUSE_FINAL),
    ]

    sel_idx: list[int] = []
    used_idx: set[int] = set()
    seen_sigs: set[frozenset[tuple[int, int]]] = set()
    raw_counts: dict[int, int] = {}
    trk_cnt: dict[str, int] = {}

    for cs_cap, mean_cs_cap, ic_cap, c2_cap, quota_cap, raw_cap in pass_specs:
        for ci_np in order:
            if len(sel_idx) >= k_final:
                break
            ci = int(ci_np)
            if ci in used_idx or float(scores[ci]) <= 0.0:
                continue
            trk, sq = cands_meta[ci]
            if trk_cnt.get(trk, 0) >= quota_cap:
                continue
            sig = frozenset((int(m), int(s)) for m, s, _ in sq)
            if sig in seen_sigs:
                continue
            sq_raws = (
                lineage_mgr.get_squad_lineages(sq)
                if lineage_mgr is not None
                else [_orig_raw(m, n_raw) for m, _, _ in sq]
            )
            if any(raw_counts.get(r, 0) + sq_raws.count(r) > raw_cap for r in set(sq_raws)):
                continue
            if sel_idx:
                cs_v = abs_cs10[ci, sel_idx]
                if float(np.max(cs_v)) > cs_cap:
                    continue
                if len(sel_idx) >= 5 and float(np.mean(cs_v)) > mean_cs_cap:
                    continue
                if float(np.max(abs_ic10_gate[ci, sel_idx])) > ic_cap:
                    continue
                if float(np.max(abs_icc2_gate[ci, sel_idx])) > c2_cap:
                    continue
            sel_idx.append(ci)
            used_idx.add(ci)
            seen_sigs.add(sig)
            trk_cnt[trk] = trk_cnt.get(trk, 0) + 1
            for r in sq_raws:
                raw_counts[r] = raw_counts.get(r, 0) + 1
        if len(sel_idx) >= k_final:
            break

    selected = [cands_meta[i] for i in sel_idx]
    gate = verify_grand_gates_v2(sel_idx, cands_meta, stats, n_raw, use_ewguard=use_ewguard, lineage_mgr=lineage_mgr)
    return selected, sel_idx, gate


def materialize_squads_full(
    lib: ctypes.CDLL,
    ctx_full: dict,
    provider_use,
    bkt_t3: np.ndarray | None,
    selected: list[tuple[str, list[tuple[int, int, float]]]],
    *,
    use_turn3_b50: bool = True,
) -> np.ndarray:
    """物化入选的 K 个因子团，返回 (K+1, T, N) float32 面板（前 K 行为各团，末行为等权合体）。"""
    n_sq = len(selected)
    t_len = int(ctx_full["t_len"])
    n_stocks = int(ctx_full["n_stocks"])
    if n_sq == 0:
        return np.zeros((1, t_len, n_stocks), dtype=np.float32)
    all_t_idx = np.arange(t_len, dtype=np.int32)

    uniq_keys: list[tuple[int, int]] = []
    key_to_idx: dict[tuple[int, int], int] = {}
    for _, sq in selected:
        for m, sgn, _ in sq:
            k = (int(m), int(sgn))
            if k not in key_to_idx:
                key_to_idx[k] = len(uniq_keys)
                uniq_keys.append(k)
    l_u = len(uniq_keys)
    u_u = provider_use.materialize_col_keys(uniq_keys, all_t_idx, ctx_full["win_len_turn"])

    offs = np.zeros(n_sq + 1, dtype=np.int32)
    ui_l, w_l = [], []
    for g, (_, sq) in enumerate(selected):
        offs[g] = len(ui_l)
        for m, sgn, w in sq:
            ui_l.append(key_to_idx[(int(m), int(sgn))])
            w_l.append(float(w))
    offs[n_sq] = len(ui_l)

    raw_k_p1 = np.empty((n_sq + 1, t_len, n_stocks), dtype=np.float32)
    lib.sf_combine_squads_from_uniq(
        ptr_f32(u_u), l_u, t_len, n_stocks,
        ptr_i32(offs), ptr_i32(np.asarray(ui_l, dtype=np.int32)),
        ptr_f32(np.asarray(w_l, dtype=np.float32)), n_sq, ptr_f32(raw_k_p1),
    )
    del u_u

    if use_turn3_b50 and bkt_t3 is not None:
        p_t3 = stratified_rank_3d(raw_k_p1[:n_sq], bkt_t3, ctx_full["tradable"], 3, 0.50)
        del raw_k_p1
        raw_k_p1 = pack_raw_k_p1(p_t3)
        del p_t3
    return raw_k_p1


def decode_col_id_v2(m: int, raw_names: list[str], sgn: int, weight: float, lineage_mgr=None) -> dict:
    if lineage_mgr is not None:
        return lineage_mgr.decode_col_id_v2_hbs(m, raw_names, sgn, weight, ALL_NEW_SLOTS_43)
    n_raw = len(raw_names)
    m_b0 = n_raw * 50
    if m < m_b0:
        d = decode_col_id(m, raw_names, sgn, weight)
        d["block"] = 0
        d["is_virtual"] = False
        d["weight"] = float(np.float32(weight))
        return d
    m_off = m - m_b0
    r_idx = m_off // 50
    fid = m_off % 50
    slot_nm = ALL_NEW_SLOTS_43[fid]
    rnm = raw_names[r_idx]
    return {
        "block": 1,
        "is_virtual": False,
        "col_id": int(m),
        "raw_idx": int(r_idx),
        "raw_name": rnm,
        "var_id": 2 if fid < 28 else 3,
        "slot_id": int(fid),
        "sign": int(sgn),
        "weight": float(np.float32(weight)),
        "win_family": "DynTs" if fid < 28 else "IndSW1",
        "derived_name": f"{rnm}_{slot_nm}",
    }


def format_v2_names_and_descriptions(
    recipes: list[dict],
    gap_tag: str,
) -> tuple[list[str], list[str], dict[str, str]]:
    """根据完整自描述配方生成标准因子名、源名与 Word 文档中文定义（兼容原版/极简V2/完整V2/A3/HBS 任意组合）。"""
    sel_names: list[str] = []
    base_names: list[str] = []
    desc_map: dict[str, str] = {}
    for gi, sq in enumerate(recipes):
        trk = str(sq["track"])
        trk_short = TRACK_SHORT.get(trk, "mix")
        trk_cn = TRACK_CN.get(trk, trk)
        members = sq["members"]
        lead_raw = sanitize_lead_name(str(members[0]["raw_name"]))
        bnm = f"{gap_tag}_{gi + 1:02d}_{trk_short}_m{len(members)}__{lead_raw}"
        fnm = f"{bnm}_smooth_1"
        sel_names.append(fnm)
        base_names.append(bnm)

        parts = [f"{'+' if int(mb['sign']) > 0 else '-'}{float(mb['weight']):.2f}×{mb['derived_name']}" for mb in members]
        post_tf = list(sq.get("post_transforms") or [])
        is_v2 = any("AsymBot16" in t or "Turn3B50" in t for t in post_tf)
        has_w5 = any("W5_Markowitz" in t for t in post_tf)
        has_o3 = any("O3_PortfolioOpt" in t for t in post_tf)
        has_hbs = any("HBS_Virtual" in t for t in post_tf) or any(bool(mb.get("is_virtual")) for mb in members)
        a3_resc = sq.get("a3_rescue_members")
        has_a3 = bool(a3_resc)

        if is_v2:
            if has_w5 and has_o3:
                v2_tag = "完整V2(马科维茨权+组合2-Opt+左尾1.6+换手分层)"
            elif has_w5:
                v2_tag = "V2(马科维茨权+简单挑团+左尾1.6+换手分层)"
            elif has_o3:
                v2_tag = "V2(1/0.5权+组合2-Opt+左尾1.6+换手分层)"
            else:
                v2_tag = "极简V2(1/0.5权+简单挑团+左尾1.6+换手分层)"
            tags = [v2_tag]
        else:
            tags = ["原版黑旋风"]
        if has_hbs:
            tags.append("伴星虚拟单因子(穿透血缘)")
        if has_a3:
            pct = int(round(float(sq.get("a3_top_pct", 0.20)) * 100))
            tags.append(f"A3前{pct}%硬漏斗重排")

        rescue_str = ""
        if has_a3:
            r_parts = [f"{'+' if int(rb['sign']) > 0 else '-'}{rb['derived_name']}" for rb in a3_resc]
            rescue_str = f" ｜ 【A3困难期补强F2】 " + " + ".join(r_parts)

        desc_map[fnm] = f"【{' + '.join(tags)} · {trk_cn} · {len(members)}成员】 " + "  ".join(parts) + rescue_str
    return sel_names, base_names, desc_map


def _build_recipes_list(
    selected: list[tuple[str, list[tuple[int, int, float]]]],
    raw_names: list[str],
    *,
    super_v2: bool,
    super_a3_experimental: bool,
    super_hbs_experimental: bool,
    use_markowitz: bool = False,
    use_portfolio_opt: bool = False,
    lineage_mgr=None,
    a3_rescues: list[list[tuple[int, int, float]]] | None = None,
    a3_cfg=None,
    roles: list[str] | None = None,
) -> list[dict]:
    post_tf: list[str] = []
    if super_hbs_experimental and lineage_mgr is not None and lineage_mgr.n_virt > 0:
        post_tf.append(f"HBS_Virtual({lineage_mgr.lineage_mode})")
    if super_v2:
        post_tf.append("W5_Markowitz" if use_markowitz else "OrigWeight_1_0.5")
        if use_portfolio_opt:
            post_tf.append("O3_PortfolioOpt_2Opt")
        post_tf.extend(["AsymBot16(p=1.6)", "Turn3B50"])
    if super_a3_experimental and a3_rescues is not None and a3_cfg is not None:
        post_tf.append(f"A3_HardFunnel({a3_cfg.funnel_top_pct:.2f},{a3_cfg.pre_neu_basis})")

    default_role = (
        ("V2_Full_2Opt" if use_portfolio_opt else "V2_SimpleGreedy")
        if super_v2
        else "B0_Hybrid"
    )
    recipes: list[dict] = []
    for gi, (trk, sq) in enumerate(selected):
        m_recs = [decode_col_id_v2(m, raw_names, sgn, w, lineage_mgr=lineage_mgr) for m, sgn, w in sq]
        parts = [f"{'+' if int(mb['sign']) > 0 else '-'}{float(mb['weight']):.2f}×{mb['derived_name']}" for mb in m_recs]
        item = {
            "squad_idx": gi + 1,
            "role": roles[gi] if roles is not None else default_role,
            "track": trk,
            "size": len(m_recs),
            "captain_name": m_recs[0]["derived_name"],
            "formula": " + ".join(parts),
            "post_transforms": list(post_tf),
            "members": m_recs,
        }
        if super_a3_experimental and a3_rescues is not None and a3_cfg is not None:
            item["a3_top_pct"] = float(a3_cfg.funnel_top_pct)
            item["a3_pre_neu_basis"] = str(a3_cfg.pre_neu_basis)
            item["a3_rescue_members"] = [
                decode_col_id_v2(m, raw_names, sgn, w, lineage_mgr=lineage_mgr)
                for m, sgn, w in a3_rescues[gi]
            ]
        recipes.append(item)
    return recipes


# ==============================================================================
# 4. 统一四开关生产筛选 + 物化引擎（覆盖 super_v2 / super_v2_full / super_a3_experimental / super_hbs_experimental 任意组合）
# ==============================================================================
def screen_super_v2_or_ext_from_context(
    ctx: dict,
    store_dir: str,
    raw_names: list[str],
    valid_store_cols: np.ndarray,
    disp: str = "series",
    gaps: Iterable[int] = (5, 1),
    mode: str = "hybrid_adapt_icir",
    slab_cap: int = 3000,
    n_threads: int = 128,
    k_final: int = K_FINAL_SQUADS,
    style_vars_dir: str = "/ssd_data/data/vars",
    super_v2: bool = False,
    super_v2_full: bool = False,
    super_a3_experimental: bool = False,
    super_hbs_experimental: bool = False,
    super_v2_markowitz: bool | None = None,
    super_v2_portfolio_opt: bool | None = None,
    super_v2_do_2opt: bool = True,
    a3_top_pct: float = 0.20,
    a3_pre_neu: str = "coldv2",
    hbs_lineage_mode: str = "lineage",
    hbs_track_cands: int = 64,
    batch_size: int = 800,
    scan_cache_hdd_root: str | None = None,
    scan_cache_series_key: str | None = None,
    scan_cache_canonical_store_dir: str | None = None,
    log_fn: Callable[[str], None] | None = None,
    skip_precompute_mat: bool = False,
) -> dict:
    """四开关黑旋风统一筛选+物化入口（支持 super_v2 / super_v2_full / super_a3_experimental / super_hbs_experimental 任意组合）。"""
    from .super_factor_a3 import A3FunnelConfig, enhance_squads_with_a3
    from .super_factor_hbs import (
        HBSVirtualConfig,
        materialize_hybrid_squads,
        prepare_hbs_virtuals_for_b0,
        prepare_hbs_virtuals_for_v2,
        run_stage2_black_whirlwind_hybrid,
    )

    use_w5 = bool(super_v2_full if super_v2_markowitz is None else super_v2_markowitz)
    use_o3 = bool(super_v2_full if super_v2_portfolio_opt is None else super_v2_portfolio_opt)
    eff_v2 = bool(super_v2 or super_v2_full or use_w5 or use_o3)
    super_v2 = eff_v2

    t_all = time.perf_counter()
    gap_list = [int(g) for g in gaps]
    for g in gap_list:
        if g not in (5, 1):
            raise ValueError(f"仅支持 gap=5 或 gap=1，收到 gap={g}")
    need_gap5 = 5 in gap_list
    need_gap1 = 1 in gap_list

    # 补齐 g5_fut_rows / fp_te1_choices（确保 HBS 均匀分块采样与对齐自检随时可用）
    ctx_work = dict(ctx)
    if "g5_fut_rows" not in ctx_work:
        eff_i = ctx_work["eff_indices"]
        ctx_work["g5_fut_rows"] = np.array([int(eff_i[5 * p + 4]) for p in range(ctx_work["n_g5"])], dtype=np.int32)
    if "fp_te1_choices" not in ctx_work:
        ctx_work["fp_te1_choices"] = np.flatnonzero(ctx_work["fp_g1_map"] >= 0).astype(np.int32)
    ctx_work["t_eval_len"] = int(ctx_work["t_len"])

    lib = load_super_factor_cdll(n_threads=n_threads)
    n_raw = len(raw_names)
    m_b0 = n_raw * 50
    m_tot = (2 * m_b0) if super_v2 else m_b0
    t_len = int(ctx_work["t_len"])
    n_stocks = int(ctx_work["n_stocks"])
    n_g1 = int(ctx_work["n_g1"])
    n_g5 = int(ctx_work["n_g5"])
    d_fp = int(ctx_work["d_fp"])

    _log(
        f"[黑旋风增强引擎启动] ver={disp}, n_raw={n_raw:,}, gaps={gap_list}, "
        f"super_v2={super_v2}, super_a3_experimental={super_a3_experimental}, super_hbs_experimental={super_hbs_experimental}, threads={n_threads}",
        log_fn,
    )

    ind_mat = load_sw1_industry_aligned(ctx_work["dates"], ctx_work["stocks"], style_vars_dir) if super_v2 else None
    bkt_t3 = build_turnover_quantile_buckets(
        ctx_work["dates"], ctx_work["stocks"], ctx_work["tradable"], style_vars_dir
    ) if super_v2 else None

    do_g5_c2 = bool(super_v2 or super_a3_experimental or super_hbs_experimental)
    do_g1_10 = bool(need_gap1)
    do_g1_c2 = bool(need_gap1 and (super_v2 or super_a3_experimental))

    store_handle = lib.sf_open_direct_store(
        store_dir.encode("utf-8"),
        ptr_i32(ctx_work["dates"]), t_len,
        ptr_u8(ctx_work["stocks_flat"]), ctx_work["stock_stride"], n_stocks,
    )
    if not store_handle:
        raise RuntimeError(f"sf_open_direct_store 打开失败: {store_dir}")

    u16_bank: StreamingRawU16Bank | None = None
    _bg_save_thread: threading.Thread | None = None
    _bg_save_err: list[BaseException] = []
    _bg_save_arrays: dict[str, np.ndarray | None] = {}

    def _wait_bg_save(raise_on_error: bool = True) -> None:
        nonlocal _bg_save_thread
        if _bg_save_thread is not None:
            if _bg_save_thread.is_alive():
                _log("  [等待 Stage 1 扫描特征缓存后台落盘完成...]", log_fn)
            _bg_save_thread.join()
            _bg_save_thread = None
            _bg_save_arrays.clear()
        if raise_on_error and _bg_save_err:
            raise RuntimeError(f"Stage 1 扫描特征缓存后台落盘失败: {_bg_save_err[0]}") from _bg_save_err[0]

    try:
        # ---- Stage 1: Rust 单趟流式扫描（50 面或 93 面，同步产出 10B+C2 与 32k 指纹；支持命中/持久化本地 HDD 扫描缓存） ----
        t_s1 = time.perf_counter()
        _cache_mod = None
        _cache_entry_name = None
        _cache_spec = None
        _cache_hdd_path = None
        _cache_hit_arrays = None
        if scan_cache_hdd_root:
            import sys as _sys
            if "/home/chenzongwei/rust_pyfunc" not in _sys.path:
                _sys.path.insert(0, "/home/chenzongwei/rust_pyfunc")
            import scan_feature_cache as _sfc
            _cache_mod = _sfc
            _cache_hdd_path = Path(scan_cache_hdd_root)
            _skey = str(scan_cache_series_key or disp)
            _canon_store = str(scan_cache_canonical_store_dir or store_dir)
            _fmode = "v2_93" if super_v2 else "b0_50"
            _cache_entry_name, _cache_spec = _sfc.compute_scan_fingerprint(
                series_key=_skey,
                store_dir=_canon_store,
                raw_names=raw_names,
                valid_store_cols=valid_store_cols,
                dates=ctx_work["dates"],
                stocks=[str(s) for s in ctx_work["stocks"]],
                n_g5=n_g5,
                n_g1=n_g1,
                n_g5_tr=0,
                d_fp=d_fp,
                fp_k_per_day=int(ctx_work["fp_k_per_day"]),
                train_end_date=None,
                faces_mode=_fmode,
                do_causal=False,
                do_g1_10=do_g1_10,
                do_g1_c2=do_g1_c2,
            )
            _hit_dir, _hit_meta, _is_sliced = _sfc.find_existing_cache_dir(
                _cache_entry_name,
                _cache_spec,
                hdd_root=_cache_hdd_path,
                nvme_root=_sfc.DEFAULT_NVME_HOT_ROOT,
                allow_slice_from_v2_93=True,
            )
            if _hit_dir is not None and _hit_meta is not None:
                _log(
                    f"  [Stage 1 扫描缓存命中] {_hit_dir} ({_hit_meta.get('total_gib', 0.0):.2f} GiB"
                    f"{', 从93面切片复用50面' if _is_sliced else ''})，直接秒级加载！",
                    log_fn,
                )
                _cache_hit_arrays = _sfc.load_scan_cache(_hit_dir, _hit_meta, slice_to_b0=_is_sliced, use_mmap=False)

        if _cache_hit_arrays is not None:
            ic5_b10 = _madvise_nohugepage(_cache_hit_arrays["ic5_b10"])
            ic5_c2 = _madvise_nohugepage(_cache_hit_arrays["ic5_c2"]) if do_g5_c2 else None
            ic1_b10 = _madvise_nohugepage(_cache_hit_arrays["ic1_b10"]) if do_g1_10 else None
            ic1_c2 = _madvise_nohugepage(_cache_hit_arrays["ic1_c2"]) if do_g1_c2 else None
            fp_i8 = _madvise_nohugepage(_cache_hit_arrays["fp_full_i8"])
            fp_sc = _madvise_nohugepage(_cache_hit_arrays["fp_full_sc"])
            res_sc = _madvise_nohugepage(_cache_hit_arrays["res_full_sc"])
            vd5 = _madvise_nohugepage(_cache_hit_arrays["vd5_all"])
            vd1 = _madvise_nohugepage(_cache_hit_arrays["vd1_all"]) if do_g1_10 else None
            _cache_hit_arrays.clear()
            _log(
                f"  [Stage 1 扫描缓存加载完成] n_raw={n_raw:,}, faces={'93' if super_v2 else '50'}, 耗时={time.perf_counter()-t_s1:.1f}s",
                log_fn,
            )
        else:
            ic5_b10 = _madvise_nohugepage(np.empty((m_tot, n_g5), dtype=np.float32))
            ic5_c2 = _madvise_nohugepage(np.empty((m_tot, n_g5), dtype=np.float32)) if do_g5_c2 else None
            ic1_b10 = _madvise_nohugepage(np.empty((m_tot, n_g1), dtype=np.float32)) if do_g1_10 else None
            ic1_c2 = _madvise_nohugepage(np.empty((m_tot, n_g1), dtype=np.float32)) if do_g1_c2 else None
            fp_i8 = _madvise_nohugepage(np.empty((m_tot, d_fp), dtype=np.int8))
            fp_sc = _madvise_nohugepage(np.empty(m_tot, dtype=np.float32))
            res_sc = _madvise_nohugepage(np.empty(m_tot, dtype=np.float32))
            vd5 = _madvise_nohugepage(np.empty(m_tot, dtype=np.uint16))
            vd1 = _madvise_nohugepage(np.empty(m_tot, dtype=np.uint16)) if do_g1_10 else None

            bs = min(int(batch_size), n_raw)
            batch_ru = _madvise_nohugepage(np.empty((bs, t_len, n_stocks), dtype=np.uint16))
            batch_fu = _madvise_nohugepage(np.empty((bs, t_len, n_stocks), dtype=np.uint16))

            for r0 in range(0, n_raw, bs):
                r1 = min(n_raw, r0 + bs)
                nb = r1 - r0
                st_cols = np.ascontiguousarray(valid_store_cols[r0:r1], dtype=np.int32)
                rc_io = lib.sf_load_and_rank_store_cols_u16(
                    ctypes.c_void_p(store_handle), ptr_i32(st_cols), nb, ptr_u16(batch_ru), ptr_u16(batch_fu),
                )
                if rc_io != 0:
                    raise RuntimeError(f"sf_load_and_rank_store_cols_u16 failed rc={rc_io}")

                rc_b0 = lib.sf_v2_scan_batch_b0_50faces_dual_g5g1(
                    ptr_u16(batch_ru), ptr_u16(batch_fu), nb, t_len, n_stocks, ptr_u8(ctx_work["win_len_turn"]),
                    ctx_work["n_b10"], ctx_work["n_c2"],
                    1 if do_g5_c2 else 0, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 0, 0,
                    ptr_i32(ctx_work["g1_rows"]), n_g1, ptr_u8(ctx_work["ev_g1"]), ptr_f32(ctx_work["q14_g1"]), ptr_f32(ctx_work["ret1_ord"]),
                    ptr_i32(ctx_work["g5_from_g1"]), n_g5, ptr_u8(ctx_work["ev_g5"]), ptr_f32(ctx_work["q14_g5"]), ptr_f32(ctx_work["ret5_ord"]),
                    ptr_i32(ctx_work["fp_g1_map"]), ptr_i32(ctx_work["fp_stock_idx"]), None, None,
                    ctx_work["n_fp_dates"], ctx_work["fp_k_per_day"], r0,
                    ptr_f32(ic5_b10), ptr_f32(ic5_c2) if do_g5_c2 else None,
                    ptr_f32(ic1_b10) if do_g1_10 else None, ptr_f32(ic1_c2) if do_g1_c2 else None,
                    ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc),
                    None, None, None, ptr_u16(vd5), ptr_u16(vd1) if do_g1_10 else None,
                )
                if rc_b0 != 0:
                    raise RuntimeError(f"sf_v2_scan_batch_b0_50faces_dual_g5g1 failed rc={rc_b0}")

                if super_v2:
                    rc_n43 = lib.sf_v2_scan_batch_new43_dual_g5g1(
                        ptr_u16(batch_ru), ptr_u16(batch_fu), ptr_i8(ind_mat), nb, t_len, n_stocks, ptr_u8(ctx_work["win_len_turn"]),
                        ctx_work["n_b10"], ctx_work["n_c2"],
                        1 if do_g5_c2 else 0, 1 if do_g1_10 else 0, 1 if do_g1_c2 else 0, 1, 0, 0,
                        ptr_i32(ctx_work["g1_rows"]), n_g1, ptr_u8(ctx_work["ev_g1"]), ptr_f32(ctx_work["q14_g1"]), ptr_f32(ctx_work["ret1_ord"]),
                        ptr_i32(ctx_work["g5_from_g1"]), n_g5, ptr_u8(ctx_work["ev_g5"]), ptr_f32(ctx_work["q14_g5"]), ptr_f32(ctx_work["ret5_ord"]),
                        ptr_i32(ctx_work["fp_g1_map"]), ptr_i32(ctx_work["fp_stock_idx"]), None, None,
                        ctx_work["n_fp_dates"], ctx_work["fp_k_per_day"], n_raw + r0,
                        ptr_f32(ic5_b10), ptr_f32(ic5_c2) if do_g5_c2 else None,
                        ptr_f32(ic1_b10) if do_g1_10 else None, ptr_f32(ic1_c2) if do_g1_c2 else None,
                        ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc),
                        None, None, None, ptr_u16(vd5), ptr_u16(vd1) if do_g1_10 else None,
                    )
                    if rc_n43 != 0:
                        raise RuntimeError(f"sf_v2_scan_batch_new43_dual_g5g1 failed rc={rc_n43}")

            del batch_ru, batch_fu
            gc.collect()
            _trim_malloc()
            scan_elapsed = time.perf_counter() - t_s1
            _log(f"  [Stage 1 流式扫描完成] n_raw={n_raw:,}, faces={'93' if super_v2 else '50'}, 耗时={scan_elapsed:.1f}s", log_fn)

            if _cache_mod is not None and _cache_entry_name is not None and _cache_spec is not None and _cache_hdd_path is not None:
                save_spec = dict(_cache_spec)
                if scan_cache_canonical_store_dir and str(Path(scan_cache_canonical_store_dir).resolve()) != str(Path(store_dir).resolve()):
                    save_spec["source_staging_store_dir"] = str(Path(store_dir).resolve())
                # Stage 2 对以下 9 个扫描数组全程只读不改写，后台线程与 u16_bank 预热及 Stage 2 并行落盘
                _bg_save_arrays = {
                    "ic5_b10": ic5_b10,
                    "ic5_c2": ic5_c2,
                    "ic1_b10": ic1_b10,
                    "ic1_c2": ic1_c2,
                    "fp_full_i8": fp_i8,
                    "fp_full_sc": fp_sc,
                    "res_full_sc": res_sc,
                    "vd5_all": vd5,
                    "vd1_all": vd1,
                }

                def _bg_save_worker(
                    _mod=_cache_mod,
                    _ename=_cache_entry_name,
                    _sp=save_spec,
                    _arrs=_bg_save_arrays,
                    _root=_cache_hdd_path,
                    _sel=scan_elapsed,
                ) -> None:
                    t_save = time.perf_counter()
                    try:
                        saved_path = _mod.save_scan_cache(
                            _ename,
                            _sp,
                            _arrs,
                            cache_root=_root,
                            scan_elapsed_sec=_sel,
                        )
                        _log(
                            f"  [Stage 1 扫描特征缓存后台落盘完成] {saved_path}（耗时={time.perf_counter()-t_save:.1f}s，后续跨系列研究可直接秒读）",
                            log_fn,
                        )
                    except BaseException as exc:
                        _bg_save_err.append(exc)
                        _log(f"  [Stage 1 扫描特征缓存后台落盘失败] {type(exc).__name__}: {exc}", log_fn)

                _bg_save_thread = threading.Thread(target=_bg_save_worker, name="scan_cache_bg_save", daemon=False)
                _bg_save_thread.start()
                _log("  [Stage 1 扫描特征缓存已转入后台异步落盘] 主线程继续 u16_bank 预热与 Stage 2 筛选...", log_fn)

        # 构建轨道掩码 + 预热 Top-slab_cap 内存 u16_bank
        idx_all = np.arange(m_tot, dtype=np.int64)
        is_b0 = idx_all < m_b0
        b0_slot = (idx_all % 50) % 25
        if super_v2:
            is_b1 = ~is_b0
            b1_slot = idx_all % 50
            track_masks = {
                "FixedCal": is_b0 & (b0_slot < 13),
                "TurnEq": is_b0 & ((b0_slot == 0) | (b0_slot >= 13)),
                "IndSW1": is_b1 & (b1_slot >= 28) & (b1_slot < 43),
                "DynTs": is_b1 & (b1_slot < 28),
            }
        else:
            track_masks = {
                "FixedCal": is_b0 & (b0_slot < 13),
                "TurnEq": is_b0 & ((b0_slot == 0) | (b0_slot >= 13)),
            }

        raw_best_by_trk = {tk: np.full(n_raw, -1e9, dtype=np.float64) for tk in track_masks}
        for tk, t_mask in track_masks.items():
            pos = np.flatnonzero(t_mask)
            for p0 in range(0, len(pos), 50_000):
                cols = pos[p0 : p0 + 50_000]
                vc = (vd5[cols] >= int(0.60 * n_g5)) & (fp_sc[cols] > 0.0)
                bsc = np.full(len(cols), -1e9, dtype=np.float64)
                for src_m in ([ic5_b10, ic5_c2] if ic5_c2 is not None else [ic5_b10]):
                    s2 = src_m[cols]
                    fin = np.isfinite(s2)
                    cnt = np.maximum(fin.sum(axis=1), 1)
                    z = np.where(fin, s2, 0.0)
                    mu = np.abs(np.sum(z, axis=1, dtype=np.float64) / cnt)
                    sd = np.maximum(np.sqrt(np.maximum(np.sum(z.astype(np.float32) ** 2, axis=1, dtype=np.float64) / cnt - mu * mu, 0.0)), 1e-6)
                    ir = np.where(vc & (cnt >= 30), (mu / sd) * math.sqrt(50.0), -1e9)
                    np.maximum(bsc, ir, out=bsc)
                np.maximum.at(raw_best_by_trk[tk], (cols // 50) % n_raw, bsc)

        cap_eff = min(int(slab_cap), n_raw)
        per_trk_k = max(1, cap_eff // len(track_masks))
        top_union: list[int] = []
        seen_top: set[int] = set()
        for tk in track_masks:
            added = 0
            for r in np.argsort(-raw_best_by_trk[tk]):
                ri = int(r)
                if ri not in seen_top:
                    seen_top.add(ri)
                    top_union.append(ri)
                    added += 1
                    if added >= per_trk_k:
                        break
        overall_best = np.maximum.reduce(list(raw_best_by_trk.values()))
        for r in np.argsort(-overall_best):
            if len(top_union) >= cap_eff:
                break
            ri = int(r)
            if ri not in seen_top:
                seen_top.add(ri)
                top_union.append(ri)

        u16_bank = StreamingRawU16Bank(lib, store_handle, valid_store_cols, t_len, n_stocks, max_raw=cap_eff)
        u16_bank.preload_raw_ids(top_union, chunk_load=512, log_fn=log_fn)
        provider_linear = StreamingHybridFaceProvider(u16_bank, lib, ind_mat, n_raw, asym_bot16=False)

        a3_cfg = A3FunnelConfig(
            enabled=bool(super_a3_experimental),
            funnel_top_pct=float(a3_top_pct),
            pre_neu_basis=str(a3_pre_neu),
            rescue_face_scope="v2_93" if super_v2 else "b0_50",
        )
        hbs_cfg = HBSVirtualConfig(
            enabled=bool(super_hbs_experimental),
            lineage_mode=str(hbs_lineage_mode),
            track_cands_core=int(hbs_track_cands),
            allow_virtuals_in_b1_tracks=bool(super_v2),
        )

        results_by_gap: dict[str, dict] = {}
        precomputed_by_gap: dict[str, dict] = {}

        for g_idx, g in enumerate(gap_list):
            g_tag = "sf5" if g == 5 else "sf1"
            ic_10_g = ic5_b10 if g == 5 else ic1_b10
            ic_c2_g = ic5_c2 if g == 5 else ic1_c2
            vd_g = vd5 if g == 5 else vd1
            ir_sqrt_g = math.sqrt(50.0 if g == 5 else 250.0)
            use_hbs_g = bool(super_hbs_experimental and g == 5)
            if super_hbs_experimental and g != 5:
                _log(f"  [gap={g}] 伴星虚拟单因子按 18 周频设计，gap=1 自动仅用原生视角", log_fn)

            # ---- 分支 A: 极简 V2（含可选 HBS 与 A3） ----
            if super_v2:
                hbs_bundle = None
                lineage_mgr = None
                n_raw_work = n_raw
                prov_work = provider_linear
                tmasks_work = track_masks
                ic10_w, icc2_w = ic_10_g, ic_c2_g
                fpi8_w, fpsc_w, ressc_w, vd_w = fp_i8, fp_sc, res_sc, vd_g
                k_core_eff = K_TRACK_CANDS_CORE

                try:
                    if use_hbs_g:
                        hbs_bundle = prepare_hbs_virtuals_for_v2(
                            f"{disp}/gap{g}", lib, u16_bank, provider_linear, ctx_work, ctx_work,
                            ic_10_g, ic_c2_g, fp_i8, fp_sc, res_sc, vd_g, n_raw, raw_names, hbs_cfg, log_fn=log_fn,
                        )
                        if hbs_bundle["n_virt"] > 0:
                            lineage_mgr = hbs_bundle["lineage_mgr"]
                            n_raw_work = int(hbs_bundle["n_raw_ext"])
                            prov_work = hbs_bundle["provider_linear_ext"]
                            tmasks_work = hbs_bundle["track_masks_ext"]
                            ic10_w = hbs_bundle["ic_b10_ext"]
                            icc2_w = hbs_bundle["ic_c2_ext"]
                            fpi8_w = hbs_bundle["fp_i8_ext"]
                            fpsc_w = hbs_bundle["fp_sc_ext"]
                            ressc_w = hbs_bundle["res_sc_ext"]
                            vd_w = hbs_bundle["vdays_ext"]
                            k_core_eff = max(K_TRACK_CANDS_CORE, int(hbs_cfg.track_cands_core))

                    m_work = ic10_w.shape[0]
                    if g == 5:
                        sub_idx = np.arange(0, n_g5, dtype=np.int32)
                        sig_rows_all = ctx_work["g5_rows"]
                        tmeta_scan = make_time_masks(ctx_work["dates"][sig_rows_all])
                        tmeta_verif = tmeta_scan
                        proxy_stride = 1
                        proxy_ir_sqrt = math.sqrt(50.0)
                        cache_cap = 14000
                    else:
                        sub_idx = np.arange(0, n_g1, 3, dtype=np.int32)
                        sig_rows_all = ctx_work["g1_rows"]
                        tmeta_scan = make_time_masks(ctx_work["dates"][sig_rows_all])
                        tmeta_verif = make_time_masks(ctx_work["dates"][sig_rows_all[sub_idx]])
                        proxy_stride = 3
                        proxy_ir_sqrt = math.sqrt(250.0 / 3.0)
                        cache_cap = 4500

                    tmeta_bt = make_time_masks(ctx_work["dates"][ctx_work["eff_indices"]])
                    fc_ar = HybridVerifFaceCache(prov_work, ctx_work, sub_idx, sig_rows_all, max_items=cache_cap)
                    ctx_c2_sc = make_single_basis_ctx(
                        ctx_work, ctx_work["style_q_c2_full"], ctx_work["q14_g1"], ctx_work["q14_g5"], ctx_work["n_c2"]
                    )
                    try:
                        v11_ew = compute_view_scores_batch_chunked(ic10_w, vd_w, fpi8_w, fpsc_w, ressc_w, tmeta_scan, "blend50_full_ewma2p5", gap=g)
                        v11_adg = compute_view_scores_batch_chunked(ic10_w, vd_w, fpi8_w, fpsc_w, ressc_w, tmeta_scan, "antidecay_geom", gap=g)
                        v11_adi = compute_view_scores_batch_chunked(ic10_w, vd_w, fpi8_w, fpsc_w, ressc_w, tmeta_scan, "antidecay_ic", gap=g)
                        m5_11 = build_h1h2_proxy_multi5_strided(ic10_w, stride=proxy_stride)

                        v14_ew = None
                        m5_14 = None
                        if icc2_w is not None:
                            v14_ew = compute_view_scores_batch_chunked(icc2_w, vd_w, fpi8_w, fpsc_w, ressc_w, tmeta_scan, "blend50_full_ewma2p5", gap=g)
                            m5_14 = build_h1h2_proxy_multi5_strided(icc2_w, stride=proxy_stride)

                        # 同轨道分组执行：每条轨道连续跑完 4 个 cands_11 + 2 个 cands_14 最大化 face_slab/u16_bank 命中率，
                        # 结束后严格按原 cands_11 顺序 + cands_14 顺序拼回，与原版 100% 逐位一致
                        cands_11_by_trk: dict[str, list] = {}
                        cands_14_by_trk: dict[str, list] = {}
                        for trk_nm, t_mask in tmasks_work.items():
                            c11_t = []
                            c11_t.extend(assemble_track_v2(lib, n_raw_work, m_work, ctx_work, v11_ew, tmeta_verif, fc_ar, trk_nm, t_mask, k_core_eff, gap=g, obj_kind="blend50_full_ewma2p5", ic_proxy_multi5=m5_11, proxy_ir_sqrt=proxy_ir_sqrt, ortho_power=0.0, lineage_mgr=lineage_mgr))
                            c11_t.extend(assemble_track_v2(lib, n_raw_work, m_work, ctx_work, v11_adg, tmeta_verif, fc_ar, trk_nm, t_mask, 14, gap=g, obj_kind="antidecay_geom", ic_proxy_multi5=None, ortho_power=0.0, lineage_mgr=lineage_mgr))
                            c11_t.extend(assemble_track_v2(lib, n_raw_work, m_work, ctx_work, v11_adi, tmeta_verif, fc_ar, trk_nm, t_mask, 14, gap=g, obj_kind="antidecay_ic", ic_proxy_multi5=None, ortho_power=0.0, lineage_mgr=lineage_mgr))
                            c11_t.extend(assemble_track_v2(lib, n_raw_work, m_work, ctx_work, v11_ew, tmeta_verif, fc_ar, trk_nm, t_mask, 32, gap=g, obj_kind="blend50_full_ewma2p5", ic_proxy_multi5=m5_11, proxy_ir_sqrt=proxy_ir_sqrt, ortho_power=0.65, lineage_mgr=lineage_mgr))
                            cands_11_by_trk[trk_nm] = c11_t

                            if v14_ew is not None:
                                c14_t = []
                                c14_t.extend(assemble_track_v2(lib, n_raw_work, m_work, ctx_c2_sc, v14_ew, tmeta_verif, fc_ar, trk_nm, t_mask, 40, gap=g, obj_kind="blend50_full_ewma2p5", ic_proxy_multi5=m5_14, proxy_ir_sqrt=proxy_ir_sqrt, ortho_power=0.0, lineage_mgr=lineage_mgr))
                                c14_t.extend(assemble_track_v2(lib, n_raw_work, m_work, ctx_c2_sc, v14_ew, tmeta_verif, fc_ar, trk_nm, t_mask, 22, gap=g, obj_kind="blend50_full_ewma2p5", ic_proxy_multi5=m5_14, proxy_ir_sqrt=proxy_ir_sqrt, ortho_power=0.65, lineage_mgr=lineage_mgr))
                                cands_14_by_trk[trk_nm] = c14_t

                        del m5_11, v11_ew, v11_adg, v11_adi, m5_14, v14_ew
                        _trim_malloc()

                        cands_11 = []
                        cands_14 = []
                        for trk_nm in tmasks_work.keys():
                            cands_11.extend(cands_11_by_trk[trk_nm])
                            if trk_nm in cands_14_by_trk:
                                cands_14.extend(cands_14_by_trk[trk_nm])
                        cands_dual = deduplicate_tagged_cands(cands_11 + cands_14)
                    finally:
                        fc_ar.release()
                        del fc_ar
                        _trim_malloc()

                    # V2 成员定权（默认原版 1/0.5；开启 super_v2_full / super_v2_markowitz 时升级为马科维茨强收缩权）
                    cands_for_eval = (
                        reweight_squads_ridge_strong(ic10_w, fpi8_w, fpsc_w, cands_dual)
                        if use_w5
                        else cands_dual
                    )
                    prov_asym = prov_work.with_asym(True)
                    stats_g = eval_pool_grand_stats_gap(
                        lib, prov_asym, ctx_work, tmeta_bt, bkt_t3, [sq for _, sq in cands_for_eval],
                        gap=g, use_turn3_b50=True, chunk_size=64, log_fn=log_fn,
                    )
                    # V2 挑团策略（默认简单三趟贪心；开启 super_v2_full / super_v2_portfolio_opt 时升级为组合优化 + 2-Opt 一对一换人）
                    if use_o3:
                        sel_g, _, gate_g = pack_45_grand_2opt_v2(
                            cands_for_eval, stats_g, n_raw_work, k_final=k_final,
                            use_ewma_score=True, use_ewguard=True, do_2opt=bool(super_v2_do_2opt),
                            lineage_mgr=lineage_mgr,
                        )
                    else:
                        sel_g, _, gate_g = arbitrate_simple_greedy_v2(
                            cands_for_eval, stats_g, n_raw_work, k_final=k_final,
                            use_ewma_score=True, use_ewguard=True, lineage_mgr=lineage_mgr,
                        )
                    del stats_g
                    _trim_malloc()

                    if lineage_mgr is not None:
                        hbs_adopt, _ = lineage_mgr.audit_virtual_adoption_v2(sel_g, raw_names, ALL_NEW_SLOTS_43)
                        gate_g["hbs_stage1_audit"] = hbs_bundle["stage1_audit"]
                        gate_g["hbs_virtual_audit"] = hbs_adopt

                    a3_rescues = None
                    need_a3_g = bool(super_a3_experimental and icc2_w is not None)
                    if need_a3_g or not skip_precompute_mat:
                        raw_kp1 = materialize_squads_full(lib, ctx_work, prov_asym, bkt_t3, sel_g, use_turn3_b50=True)
                    else:
                        raw_kp1 = None
                    if need_a3_g and raw_kp1 is not None:
                        raw_kp1, a3_rescues, a3_audit = enhance_squads_with_a3(
                            lib, ctx_work, prov_work, raw_kp1, sel_g,
                            ic10_w, icc2_w, fpi8_w, fpsc_w, vd_w, n_raw, a3_cfg,
                            ir_sqrt=ir_sqrt_g, n_raw_stride=n_raw_work, lineage_mgr=lineage_mgr, log_fn=log_fn,
                        )
                        gate_g["a3_funnel_audit"] = a3_audit

                    recs_g = _build_recipes_list(
                        sel_g, raw_names, super_v2=True, super_a3_experimental=bool(a3_rescues is not None),
                        super_hbs_experimental=bool(lineage_mgr is not None),
                        use_markowitz=use_w5, use_portfolio_opt=use_o3,
                        lineage_mgr=lineage_mgr, a3_rescues=a3_rescues, a3_cfg=a3_cfg,
                    )
                    results_by_gap[f"gap{g}"] = {"summary": gate_g, "squads": recs_g}
                    if not skip_precompute_mat and raw_kp1 is not None:
                        sel_names, base_names, desc_map = format_v2_names_and_descriptions(recs_g, g_tag)
                        mats_g = np.ascontiguousarray(raw_kp1[: len(sel_g)], dtype=np.float32)
                        precomputed_by_gap[f"gap{g}"] = {
                            "selected_names": sel_names,
                            "base_names": base_names,
                            "descriptions": desc_map,
                            "matrices": mats_g,
                        }
                    if raw_kp1 is not None:
                        del raw_kp1
                finally:
                    if hbs_bundle is not None and hbs_bundle.get("n_virt", 0) > 0:
                        u16_bank.unpin_all()
                        del ic10_w, icc2_w, fpi8_w, fpsc_w, ressc_w, vd_w, prov_work
                        hbs_bundle.clear()
                        gc.collect()
                        _trim_malloc()

            # ---- 分支 B: 原版黑旋风 + 可选 HBS 和/或 A3（super_v2=False） ----
            else:
                hbs_bundle = None
                lineage_mgr = None
                roles_g: list[str] | None = None
                try:
                    need_a3_b = bool(super_a3_experimental and ic_c2_g is not None)
                    if use_hbs_g:
                        hbs_bundle = prepare_hbs_virtuals_for_b0(
                            f"{disp}/gap{g}", lib, u16_bank, ctx_work,
                            ic_10_g, ic_c2_g, fp_i8, fp_sc, res_sc, vd_g, n_raw, raw_names, hbs_cfg, log_fn=log_fn,
                        )
                        lineage_mgr = hbs_bundle["lineage_mgr"]
                        n_raw_work = int(hbs_bundle["n_raw_ext"])
                        ic10_w = hbs_bundle["ic_b10_ext"]
                        icc2_w = hbs_bundle["ic_c2_ext"]
                        fpi8_w = hbs_bundle["fp_i8_ext"]
                        fpsc_w = hbs_bundle["fp_sc_ext"]
                        ressc_w = hbs_bundle["res_sc_ext"]
                        vd_w = hbs_bundle["vdays_ext"]
                        sel_g, roles_g, summ_g = run_stage2_black_whirlwind_hybrid(
                            f"{disp}_B0HBS", lib, u16_bank, ctx_work, n_raw, raw_names,
                            ic10_w, fpi8_w, fpsc_w, ressc_w, vd_w,
                            hbs_bundle["virt_defs"], hbs_bundle["virt_u_g5"],
                            lineage_mode=hbs_cfg.lineage_mode, k_final=k_final,
                        )
                        need_a3_b = bool(super_a3_experimental and icc2_w is not None)
                        if need_a3_b or not skip_precompute_mat:
                            all_t = np.arange(t_len, dtype=np.int32)
                            raw_k = materialize_hybrid_squads(
                                lib, u16_bank, ctx_work, [sq for _, sq in sel_g], n_raw, hbs_bundle["virt_defs"], all_t
                            )
                            raw_kp1 = pack_raw_k_p1(raw_k)
                            del raw_k
                        else:
                            raw_kp1 = None
                        if lineage_mgr is not None:
                            hbs_adopt, _ = lineage_mgr.audit_virtual_adoption_v2(sel_g, raw_names, ALL_NEW_SLOTS_43, roles=roles_g)
                            summ_g["hbs_stage1_audit"] = hbs_bundle["stage1_audit"]
                            summ_g["hbs_virtual_audit"] = hbs_adopt
                    else:
                        n_raw_work = n_raw
                        ic10_w, icc2_w, fpi8_w, fpsc_w, vd_w = ic_10_g, ic_c2_g, fp_i8, fp_sc, vd_g
                        scan_b0 = {
                            "store_handle": store_handle,
                            "u16_bank": u16_bank,
                            "raw_names": raw_names,
                            "valid_store_cols": valid_store_cols,
                            "n_raw": n_raw,
                            "m_total": m_b0,
                            "ic5_b10": ic5_b10 if g == 5 else None,
                            "ic1_b10": ic1_b10 if g == 1 else None,
                            "fp_b10_i8": fp_i8,
                            "fp_b10_sc": fp_sc,
                            "res_b10_sc": res_sc,
                            "vdays_g5": vd5 if g == 5 else None,
                            "vdays_g1": vd1 if g == 1 else None,
                        }
                        summ_g, recs_b0 = _screen_single_horizon(
                            lib=lib, scan=scan_b0, ctx=ctx_work, gap=g, mode=mode,
                            compute_captain_attribution=False, k_final=k_final, skip_final_eval=True,
                        )
                        sel_g = [
                            (str(r["track"]), [(int(m["col_id"]), int(m["sign"]), float(m["weight"])) for m in r["members"]])
                            for r in recs_b0
                        ]
                        roles_g = [str(r.get("role", "B0_Hybrid")) for r in recs_b0]
                        if need_a3_b or not skip_precompute_mat:
                            raw_kp1 = materialize_squads_full(lib, ctx_work, provider_linear, None, sel_g, use_turn3_b50=False)
                        else:
                            raw_kp1 = None

                    a3_rescues = None
                    if need_a3_b and raw_kp1 is not None:
                        raw_kp1, a3_rescues, a3_audit = enhance_squads_with_a3(
                            lib, ctx_work, provider_linear, raw_kp1, sel_g,
                            ic10_w, icc2_w, fpi8_w, fpsc_w, vd_w, n_raw, a3_cfg,
                            ir_sqrt=ir_sqrt_g, n_raw_stride=n_raw_work, lineage_mgr=lineage_mgr, log_fn=log_fn,
                        )
                        summ_g["a3_funnel_audit"] = a3_audit

                    recs_g = _build_recipes_list(
                        sel_g, raw_names, super_v2=False, super_a3_experimental=bool(a3_rescues is not None),
                        super_hbs_experimental=bool(lineage_mgr is not None), lineage_mgr=lineage_mgr,
                        a3_rescues=a3_rescues, a3_cfg=a3_cfg, roles=roles_g,
                    )
                    results_by_gap[f"gap{g}"] = {"summary": summ_g, "squads": recs_g}
                    if not skip_precompute_mat and raw_kp1 is not None:
                        sel_names, base_names, desc_map = format_v2_names_and_descriptions(recs_g, g_tag)
                        mats_g = np.ascontiguousarray(raw_kp1[: len(sel_g)], dtype=np.float32)
                        precomputed_by_gap[f"gap{g}"] = {
                            "selected_names": sel_names,
                            "base_names": base_names,
                            "descriptions": desc_map,
                            "matrices": mats_g,
                        }
                    if raw_kp1 is not None:
                        del raw_kp1
                finally:
                    if hbs_bundle is not None and hbs_bundle.get("n_virt", 0) > 0:
                        u16_bank.unpin_all()
                        del ic10_w, icc2_w, fpi8_w, fpsc_w, ressc_w, vd_w
                        hbs_bundle.clear()
                        gc.collect()
                        _trim_malloc()

            # gap5 -> gap1 切换前，确认后台落盘已完成并安全释放不再需要的 gap5 扫描数组，降低 gap1 阶段内存峰值
            if g == 5 and (5 not in gap_list[g_idx + 1 :]) and (len(gap_list[g_idx + 1 :]) > 0):
                _wait_bg_save(raise_on_error=True)
                ic_10_g = ic_c2_g = vd_g = None
                ic5_b10 = ic5_c2 = vd5 = None
                gc.collect()
                _trim_malloc()

        _wait_bg_save(raise_on_error=True)

        return {
            "disp": disp,
            "store_dir": store_dir,
            "mode": mode,
            "super_v2": bool(super_v2),
            "super_v2_full": bool(use_w5 and use_o3),
            "super_v2_markowitz": bool(use_w5),
            "super_v2_portfolio_opt": bool(use_o3),
            "super_a3_experimental": bool(super_a3_experimental),
            "super_hbs_experimental": bool(super_hbs_experimental),
            "n_raw_factors": n_raw,
            "n_derived_cols": m_tot,
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
            "_precomputed": precomputed_by_gap,
            **results_by_gap,
        }
    finally:
        _wait_bg_save(raise_on_error=False)
        if u16_bank is not None:
            u16_bank.clear()
        try:
            lib.sf_close_direct_store(ctypes.c_void_p(store_handle))
        except Exception:
            pass
        gc.collect()
        _trim_malloc()


# ==============================================================================
# 5. 独立配方物化器（从 super_recipes.json 精准复现原版/V2/HBS/A3 全部因子矩阵）
# ==============================================================================
def recipes_need_v2_materializer(recipes: list[dict]) -> bool:
    for sq in recipes:
        if sq.get("post_transforms") or sq.get("a3_rescue_members"):
            return True
        for mb in sq.get("members", []):
            if mb.get("is_virtual") or int(mb.get("block", 0)) == 1:
                return True
    return False


def materialize_super_v2_recipes_from_store(
    store_dir: str,
    dates: np.ndarray,
    stocks: Iterable[str],
    win_len_turn: np.ndarray,
    gap5_recipes: list[dict] | None = None,
    gap1_recipes: list[dict] | None = None,
    store_factor_names: list[str] | None = None,
    style_vars_dir: str = "/ssd_data/data/vars",
    ctx: dict | None = None,
    n_threads: int = 32,
) -> dict[str, dict]:
    """根据已保存的 JSON 配方（支持原版/V2/HBS 虚拟单因子/A3 补强任意组合）直接从 factor_store 精准复现全轴矩阵。"""
    from rust_pyfunc import factor_store_v5_info
    from .super_factor_a3 import apply_a3_hard_funnel_matrices
    from .super_factor_hbs import standardize_rank_rows_3d_inplace

    rec5 = list(gap5_recipes or [])
    rec1 = list(gap1_recipes or [])
    dates_i32 = np.ascontiguousarray(dates, dtype=np.int32)
    stocks_list = [str(s) for s in stocks]
    stocks_arr = np.asarray(stocks_list, dtype=str)
    t_len, n_stocks = len(dates_i32), len(stocks_list)

    # 收集所有直接成员、虚拟伴星子成员及 A3 补强成员涉及的原始因子名
    uniq_raw_names: list[str] = []
    raw_name_to_local: dict[str, int] = {}
    need_b1 = False
    need_turn3 = False
    need_a3 = False

    def _collect_mb(mb: dict) -> None:
        nonlocal need_b1
        if mb.get("is_virtual"):
            for sub in mb.get("sub_members", []):
                _collect_mb(sub)
            return
        if int(mb.get("block", 0)) == 1:
            need_b1 = True
        rnm = str(mb["raw_name"])
        if rnm not in raw_name_to_local:
            raw_name_to_local[rnm] = len(uniq_raw_names)
            uniq_raw_names.append(rnm)

    for sq_list in (rec5, rec1):
        for sq in sq_list:
            ptf = sq.get("post_transforms") or []
            if any("Turn3B50" in t for t in ptf):
                need_turn3 = True
            if sq.get("a3_rescue_members"):
                need_a3 = True
                for rb in sq["a3_rescue_members"]:
                    _collect_mb(rb)
            for mb in sq.get("members", []):
                _collect_mb(mb)

    if not uniq_raw_names:
        empty_m = np.zeros((0, t_len, n_stocks), dtype=np.float32)
        return {
            "gap5": {"selected_names": [], "base_names": [], "descriptions": {}, "matrices": empty_m},
            "gap1": {"selected_names": [], "base_names": [], "descriptions": {}, "matrices": empty_m},
        }

    all_st_names = (
        store_factor_names
        if store_factor_names is not None
        else [str(nm) for nm in factor_store_v5_info(store_dir)["factor_names"]]
    )
    st_name_to_col = {nm: idx for idx, nm in enumerate(all_st_names)}
    store_col_idxs = np.asarray([st_name_to_col[rnm] for rnm in uniq_raw_names], dtype=np.int32)

    lib = load_super_factor_cdll(n_threads=n_threads)
    n_u = len(uniq_raw_names)
    raw_u16 = _madvise_nohugepage(np.empty((n_u, t_len, n_stocks), dtype=np.uint16))
    fold_u16 = _madvise_nohugepage(np.empty((n_u, t_len, n_stocks), dtype=np.uint16))

    stride_s = 16
    stocks_flat = np.zeros((n_stocks, stride_s), dtype=np.uint8)
    for si_b, s_str in enumerate(stocks_list):
        bs = s_str.split(".")[0].encode("utf-8")[:stride_s]
        stocks_flat[si_b, : len(bs)] = list(bs)
    stocks_flat = np.ascontiguousarray(stocks_flat)

    h_store = lib.sf_open_direct_store(
        store_dir.encode("utf-8"), ptr_i32(dates_i32), t_len, ptr_u8(stocks_flat), stride_s, n_stocks,
    )
    if not h_store:
        raise RuntimeError(f"sf_open_direct_store 打开失败: {store_dir}")
    try:
        rc = lib.sf_load_and_rank_store_cols_u16(
            ctypes.c_void_p(h_store), ptr_i32(store_col_idxs), n_u, ptr_u16(raw_u16), ptr_u16(fold_u16),
        )
        if rc != 0:
            raise RuntimeError(f"sf_load_and_rank_store_cols_u16 failed rc={rc}")
    finally:
        lib.sf_close_direct_store(ctypes.c_void_p(h_store))

    ind_mat = load_sw1_industry_aligned(dates_i32, stocks_arr, style_vars_dir) if need_b1 else None
    tradable = ctx["tradable"] if (ctx is not None and "tradable" in ctx) else np.ones((t_len, n_stocks), dtype=np.uint8)
    bkt_t3 = build_turnover_quantile_buckets(dates_i32, stocks_arr, tradable, style_vars_dir) if need_turn3 else None
    win_u8 = np.ascontiguousarray(win_len_turn, dtype=np.uint8)
    all_t = np.arange(t_len, dtype=np.int32)
    has_b0_into = hasattr(lib, "sf_materialize_faces_u16_into_slots")
    has_b1_into = hasattr(lib, "sf_v2_materialize_new43_faces_into_slots")

    def _member_dedup_key(mb: dict, asym_bot16: bool) -> tuple:
        if mb.get("is_virtual"):
            sub_sig = tuple(
                (_member_dedup_key(sb, False), float(np.float32(sb["weight"])))
                for sb in mb["sub_members"]
            )
            return ("v", sub_sig, int(mb["sign"]), bool(asym_bot16))
        if int(mb.get("block", 0)) == 1:
            return ("b1", raw_name_to_local[str(mb["raw_name"])], int(mb["slot_id"]), int(mb["sign"]), bool(asym_bot16))
        return (
            "b0",
            raw_name_to_local[str(mb["raw_name"])],
            int(mb["var_id"]),
            int(mb["slot_id"]),
            int(mb["sign"]),
            bool(asym_bot16),
        )

    def _batch_materialize_and_combine(squad_specs: list[tuple[list[dict], bool]]) -> np.ndarray:
        """全局去重一次性批量物化全部团的成员面（Block0 / Block1 / HBS 虚拟伴星），再一次调 sf_combine_squads_from_uniq 合成。"""
        n_sq_loc = len(squad_specs)
        if n_sq_loc == 0:
            return np.zeros((0, t_len, n_stocks), dtype=np.float32)

        key_to_uid: dict[tuple, int] = {}
        b0_groups: dict[bool, tuple[list[int], list[tuple[int, int, int, int]]]] = {
            False: ([], []),
            True: ([], []),
        }
        b1_groups: dict[bool, tuple[list[int], list[tuple[int, int, int]]]] = {
            False: ([], []),
            True: ([], []),
        }
        v_entries: list[tuple[int, dict, bool]] = []

        offs = np.zeros(n_sq_loc + 1, dtype=np.int32)
        ui_l: list[int] = []
        w_l: list[float] = []

        for gi, (mb_list, asym_flag) in enumerate(squad_specs):
            offs[gi] = len(ui_l)
            asym_b = bool(asym_flag)
            for mb in mb_list:
                dk = _member_dedup_key(mb, asym_b)
                uid = key_to_uid.get(dk)
                if uid is None:
                    uid = len(key_to_uid)
                    key_to_uid[dk] = uid
                    if mb.get("is_virtual"):
                        v_entries.append((uid, mb, asym_b))
                    elif int(mb.get("block", 0)) == 1:
                        ds_l, sp_l = b1_groups[asym_b]
                        ds_l.append(uid)
                        sp_l.append((raw_name_to_local[str(mb["raw_name"])], int(mb["slot_id"]), int(mb["sign"])))
                    else:
                        ds_l, sp_l = b0_groups[asym_b]
                        ds_l.append(uid)
                        sp_l.append(
                            (raw_name_to_local[str(mb["raw_name"])], int(mb["var_id"]), int(mb["slot_id"]), int(mb["sign"]))
                        )
                ui_l.append(uid)
                w_l.append(float(mb["weight"]))
        offs[n_sq_loc] = len(ui_l)

        l_u = len(key_to_uid)
        if l_u == 0:
            return np.full((n_sq_loc, t_len, n_stocks), np.nan, dtype=np.float32)

        u_uniq = _madvise_nohugepage(np.empty((l_u, t_len, n_stocks), dtype=np.float32))
        for asym_b in (False, True):
            asym_i32 = 1 if asym_b else 0
            b0_ds, b0_sp = b0_groups[asym_b]
            if b0_sp:
                sp0 = np.ascontiguousarray(np.asarray(b0_sp, dtype=np.int32))
                if has_b0_into:
                    ds0 = np.ascontiguousarray(np.asarray(b0_ds, dtype=np.int32))
                    rc0 = lib.sf_materialize_faces_u16_into_slots(
                        ptr_u16(raw_u16), ptr_u16(fold_u16), n_u, t_len, n_stocks,
                        ptr_u8(win_u8), ptr_i32(all_t), t_len,
                        ptr_i32(sp0), ptr_i32(ds0), len(b0_sp), l_u, asym_i32, ptr_f32(u_uniq),
                    )
                    if rc0 != 0:
                        raise RuntimeError(f"sf_materialize_faces_u16_into_slots failed rc={rc0}")
                else:
                    u0 = _madvise_nohugepage(np.empty((len(b0_sp), t_len, n_stocks), dtype=np.float32))
                    lib.sf_materialize_faces_u16(
                        ptr_u16(raw_u16), ptr_u16(fold_u16), n_u, t_len, n_stocks,
                        ptr_u8(win_u8), 0, ptr_i32(all_t), t_len,
                        None, 0, None, None, 0, None,
                        ptr_i32(sp0), len(b0_sp), ptr_f32(u0),
                    )
                    if asym_b:
                        lib.sf_v2_apply_asym_bot16_inplace(ptr_f32(u0), len(b0_sp) * t_len, n_stocks)
                    for j, dp in enumerate(b0_ds):
                        u_uniq[dp] = u0[j]
                    del u0

            b1_ds, b1_sp = b1_groups[asym_b]
            if b1_sp:
                assert ind_mat is not None, "物化 Block 1 新 43 面需要申万一级行业矩阵 ind_mat"
                sp1 = np.ascontiguousarray(np.asarray(b1_sp, dtype=np.int32))
                if has_b1_into:
                    ds1 = np.ascontiguousarray(np.asarray(b1_ds, dtype=np.int32))
                    rc1 = lib.sf_v2_materialize_new43_faces_into_slots(
                        ptr_u16(raw_u16), ptr_u16(fold_u16), ptr_i8(ind_mat), n_u, t_len, n_stocks,
                        ptr_u8(win_u8), ptr_i32(all_t), t_len,
                        ptr_i32(sp1), ptr_i32(ds1), len(b1_sp), l_u, asym_i32, ptr_f32(u_uniq),
                    )
                    if rc1 != 0:
                        raise RuntimeError(f"sf_v2_materialize_new43_faces_into_slots failed rc={rc1}")
                else:
                    u1 = _madvise_nohugepage(np.empty((len(b1_sp), t_len, n_stocks), dtype=np.float32))
                    rc1 = lib.sf_v2_materialize_new43_faces(
                        ptr_u16(raw_u16), ptr_u16(fold_u16), n_u, t_len, n_stocks,
                        ptr_i8(ind_mat), ptr_u8(win_u8), ptr_i32(all_t), t_len,
                        ptr_i32(sp1), len(b1_sp), asym_i32, ptr_f32(u1),
                    )
                    if rc1 != 0:
                        raise RuntimeError(f"sf_v2_materialize_new43_faces failed rc={rc1}")
                    for j, dp in enumerate(b1_ds):
                        u_uniq[dp] = u1[j]
                    del u1

        if v_entries:
            v_comb = _batch_materialize_and_combine([(vmb["sub_members"], False) for _, vmb, _ in v_entries])
            standardize_rank_rows_3d_inplace(v_comb)
            for vi, (dp, vmb, asym_b) in enumerate(v_entries):
                v_row = v_comb[vi]
                if int(vmb["sign"]) < 0:
                    np.negative(v_row, out=v_row)
                if asym_b:
                    lib.sf_v2_apply_asym_bot16_inplace(ptr_f32(v_row), t_len, n_stocks)
                u_uniq[dp] = v_row
            del v_comb

        ui_arr = np.ascontiguousarray(ui_l, dtype=np.int32)
        w_arr = np.ascontiguousarray(w_l, dtype=np.float32)
        raw_kp1 = _madvise_nohugepage(np.empty((n_sq_loc + 1, t_len, n_stocks), dtype=np.float32))
        lib.sf_combine_squads_from_uniq(
            ptr_f32(u_uniq), l_u, t_len, n_stocks,
            ptr_i32(offs), ptr_i32(ui_arr), ptr_f32(w_arr), n_sq_loc, ptr_f32(raw_kp1),
        )
        del u_uniq
        out_sq = _madvise_nohugepage(np.array(raw_kp1[:n_sq_loc], dtype=np.float32, copy=True))
        del raw_kp1
        return out_sq

    def _mat_horizon(rec_list: list[dict], gap_tag: str) -> dict:
        if not rec_list:
            return {
                "selected_names": [], "base_names": [], "descriptions": {},
                "matrices": np.zeros((0, t_len, n_stocks), dtype=np.float32),
            }
        has_turn3 = any(any("Turn3B50" in t for t in (sq.get("post_transforms") or [])) for sq in rec_list)
        has_a3 = any(bool(sq.get("a3_rescue_members")) for sq in rec_list)

        f1_specs = [
            (sq["members"], any("AsymBot16" in t for t in (sq.get("post_transforms") or [])))
            for sq in rec_list
        ]
        mats_f1 = _batch_materialize_and_combine(f1_specs)

        if has_turn3 and bkt_t3 is not None:
            mats_f1_t3 = stratified_rank_3d(mats_f1, bkt_t3, tradable, 3, 0.50)
            del mats_f1
            mats_f1 = mats_f1_t3

        if has_a3:
            mats_f2 = _batch_materialize_and_combine([(sq["a3_rescue_members"], False) for sq in rec_list])
            pre_b = str(rec_list[0].get("a3_pre_neu_basis", "coldv2"))
            top_p = float(rec_list[0].get("a3_top_pct", 0.20))
            style_q_pre = None
            if ctx is not None and pre_b == "coldv2":
                style_q_pre = ctx["style_q_c2_full"]
            elif ctx is not None and pre_b in ("barra10", "10barra", "neu10"):
                style_q_pre = ctx["style_q_10_full"]
            elif pre_b != "none":
                raise ValueError("离线物化含 A3 补强且需要风格前置中性化的配方时，必须传入 ctx")
            mats_f1 = apply_a3_hard_funnel_matrices(
                lib, mats_f1, mats_f2, tradable, style_q_pre, funnel_top_pct=top_p,
            )
            del mats_f2

        sel_names, base_names, desc_map = format_v2_names_and_descriptions(rec_list, gap_tag)
        return {
            "selected_names": sel_names,
            "base_names": base_names,
            "descriptions": desc_map,
            "matrices": np.ascontiguousarray(mats_f1, dtype=np.float32),
        }

    out5 = _mat_horizon(rec5, "sf5")
    out1 = _mat_horizon(rec1, "sf1")
    del raw_u16, fold_u16
    _trim_malloc()
    return {"gap5": out5, "gap1": out1}
