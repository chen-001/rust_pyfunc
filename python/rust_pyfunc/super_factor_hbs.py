"""黑旋风超因子团可选增强模块：二阶段伴星升格虚拟单因子（均匀分块采样 + 穿透血缘，生产级自包含版）。

核心机制：
  1. 带隔离带的 18 周均匀分块交错采样（11 周熔炼 + 1 周隔离 + 5 周独立验证 + 1 周隔离），
     消除历史风格周期偏差，且第一阶段代理指纹严格限定在熔炼块日期内；
  2. 在剔除前 15% 强单因子后的“平凡因子底池”中并行熔炼四类纯等权伴星：
       - V_Diff2  （2-体共噪对消双星）
       - V_NegIC2 （2-体负相关互补双星）
       - V_LowIC2 （2-体低相关互补双星）
       - V_Body34 （3~4-体多体结构）
  3. 独立验证段真伪闸门放行后，所有存活虚拟单因子执行确定性稳定排秩标准化（与原生面同尺子），
     并自动将涉及的底层平凡原始因子一次性预加载并锁定进内存池以消除磁盘缺页；
  4. 支持原版 50 视角双轨（run_stage2_black_whirlwind_hybrid）与 V2 93 视角四轨（prepare_hbs_virtuals_for_v2）
     两套无缝注入，并严格执行穿透血缘互斥与底层原始因子复用上限（轨内 <= 2，全局 <= 3）。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import ctypes
from datetime import datetime
import math
import time
from typing import Callable

import numba
import numpy as np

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
    _build_raw_dedup_order,
    _make_pool_mask,
    _max_abs_ic_corr_vec_vs_mat,
    _to_unit_ic_1d,
    _to_unit_ic_rows,
    _trim_malloc,
    _unit_fp,
    build_fullhist_objective_view,
    compute_cs_corr_matrix_exact,
    compute_pure_score_full_1d,
    decode_col_id,
    deduplicate_tagged_cands,
    pairwise_ic_corr_matrix_strict,
    ptr_f32,
    ptr_f64,
    ptr_i8,
    ptr_i32,
    ptr_u8,
    ptr_u16,
)

IR_SQRT_G5 = math.sqrt(50.0)

_ACTIVE_LOG_FN: Callable[[str], None] | None = None


def _hbs_log(msg: str) -> None:
    if _ACTIVE_LOG_FN is not None:
        _ACTIVE_LOG_FN(msg)
    else:
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _ir_from_1d(v: np.ndarray, ir_sqrt: float = IR_SQRT_G5) -> tuple[float, float]:
    fin = v[np.isfinite(v)].astype(np.float64)
    if len(fin) < 12:
        return 0.0, 0.0
    mu = float(np.mean(fin))
    sd = float(np.std(fin, ddof=0))
    return mu, float((mu / sd) * ir_sqrt) if sd > 1e-12 else 0.0


def _unit_rows_nan(mat: np.ndarray) -> np.ndarray:
    """按行居中并归一化到单位 L2 范数（NaN 填 0）。"""
    x = mat.astype(np.float64, copy=False)
    fin = np.isfinite(x)
    cnt = np.maximum(fin.sum(axis=1, keepdims=True), 1)
    mu = np.sum(np.where(fin, x, 0.0), axis=1, keepdims=True) / cnt
    cen = np.where(fin, x - mu, 0.0)
    nrm = np.linalg.norm(cen, axis=1, keepdims=True)
    return np.ascontiguousarray(np.where(nrm > 1e-12, cen / np.maximum(nrm, 1e-12), 0.0), dtype=np.float32)


def materialize_b0_squads_rows(
    lib_sf: ctypes.CDLL,
    u16_bank,
    ctx: dict,
    squads: list[list[tuple[int, int, float]]],
    row_indices: np.ndarray,
    win_len_turn: np.ndarray,
) -> np.ndarray:
    """在指定日期子集 row_indices 上精确物化任意数量 B0 50-face 因子团，返回 (K, len(rows), N) float32。"""
    n_sq = len(squads)
    t_sub = len(row_indices)
    n_stocks = int(ctx["n_stocks"])
    if n_sq == 0:
        return np.empty((0, t_sub, n_stocks), dtype=np.float32)

    uniq_keys: list[tuple[int, int]] = []
    key_to_i: dict[tuple[int, int], int] = {}
    need_raws: list[int] = []
    for sq in squads:
        for m, sgn, _ in sq:
            k = (int(m), int(sgn))
            if k not in key_to_i:
                key_to_i[k] = len(uniq_keys)
                uniq_keys.append(k)
                need_raws.append(int(m) // 50)

    slot_map = u16_bank.ensure_raw_ids(need_raws)
    specs = []
    for m, sgn in uniq_keys:
        r_glob = m // 50
        f50 = m % 50
        specs.append((slot_map[r_glob], f50 // 25, f50 % 25, sgn))
    sp_arr = np.ascontiguousarray(np.asarray(specs, dtype=np.int32))
    l_u = len(uniq_keys)
    u_u = np.empty((l_u, t_sub, n_stocks), dtype=np.float32)
    lib_sf.sf_materialize_faces_u16(
        ptr_u16(u16_bank.raw_slab), ptr_u16(u16_bank.fold_slab),
        u16_bank.max_raw, u16_bank.t_len, n_stocks,
        ptr_u8(win_len_turn), 0, ptr_i32(row_indices), t_sub,
        None, 0, None, None, 0, None,
        ptr_i32(sp_arr), l_u, ptr_f32(u_u),
    )

    offs = np.zeros(n_sq + 1, dtype=np.int32)
    ui_l, w_l = [], []
    for g, sq in enumerate(squads):
        offs[g] = len(ui_l)
        for m, sgn, w in sq:
            ui_l.append(key_to_i[(int(m), int(sgn))])
            w_l.append(float(w))
    offs[n_sq] = len(ui_l)
    raw_kp1 = np.empty((n_sq + 1, t_sub, n_stocks), dtype=np.float32)
    lib_sf.sf_combine_squads_from_uniq(
        ptr_f32(u_u), l_u, t_sub, n_stocks,
        ptr_i32(offs), ptr_i32(np.asarray(ui_l, dtype=np.int32)),
        ptr_f32(np.asarray(w_l, dtype=np.float32)), n_sq,
        ptr_f32(raw_kp1),
    )
    del u_u
    return np.ascontiguousarray(raw_kp1[:n_sq], dtype=np.float32)


@numba.njit(parallel=True, cache=False)
def standardize_rank_rows_3d_inplace(mat: np.ndarray) -> None:
    """对 (K, T, N) 矩阵的每一行做与 Rust standardize_rank_row_barra_free 完全一致的每日截面秩标准化。"""
    k_cnt, t_cnt, n_stocks = mat.shape
    total_rows = k_cnt * t_cnt
    for flat_r in numba.prange(total_rows):
        ki = flat_r // t_cnt
        ti = flat_r % t_cnt
        row = mat[ki, ti]
        cnt = 0
        for s in range(n_stocks):
            if np.isfinite(row[s]):
                cnt += 1
        if cnt < 10:
            for s in range(n_stocks):
                row[s] = np.nan
            continue
        vals = np.empty(cnt, dtype=np.float64)
        idxs = np.empty(cnt, dtype=np.int32)
        p = 0
        for s in range(n_stocks):
            v = row[s]
            if np.isfinite(v):
                vals[p] = float(v)
                idxs[p] = s
                p += 1
        order = np.argsort(vals, kind="mergesort")
        mean_r = 0.5 * (cnt - 1)
        std_r = math.sqrt((cnt * cnt - 1.0) / 12.0)
        inv_s = 1.0 / max(std_r, 1e-12)
        for s in range(n_stocks):
            row[s] = np.nan
        for ord_i in range(cnt):
            s = idxs[order[ord_i]]
            row[s] = np.float32((ord_i - mean_r) * inv_s)


@numba.njit(cache=False)
def _neutralize_and_spearman_single_row(
    f_row: np.ndarray,
    ev_row: np.ndarray,
    q_day: np.ndarray,
    n_b10: int,
    n_c2: int,
    ret_ord_row: np.ndarray,
    do_c2: bool,
    out_e10_std: np.ndarray,
    fill_e10: bool,
) -> tuple[float, float, float]:
    """与 Rust kernels.rs::neutralize_and_spearman_dual_radix 完全同公式的单日计算。"""
    n_stocks = f_row.shape[0]
    tot_ev = 0
    fin_cnt = 0
    for s in range(n_stocks):
        if ev_row[s] != 0:
            tot_ev += 1
            if np.isfinite(f_row[s]):
                fin_cnt += 1
    if tot_ev < 200 or fin_cnt * 2 < tot_ev:
        if fill_e10:
            for s in range(n_stocks):
                out_e10_std[s] = 0.0
        return np.nan, np.nan, np.nan

    med_val = 0.0
    if fin_cnt < tot_ev:
        fb = np.empty(fin_cnt, dtype=np.float64)
        p = 0
        for s in range(n_stocks):
            if ev_row[s] != 0 and np.isfinite(f_row[s]):
                fb[p] = float(f_row[s])
                p += 1
        fb.sort()
        med_val = fb[fin_cnt // 2]

    vals = np.empty(tot_ev, dtype=np.float64)
    idxs = np.empty(tot_ev, dtype=np.int32)
    p = 0
    for s in range(n_stocks):
        if ev_row[s] != 0:
            v = f_row[s]
            vals[p] = float(v) if np.isfinite(v) else med_val
            idxs[p] = s
            p += 1
    order = np.argsort(vals, kind="mergesort")
    rk = np.zeros(n_stocks, dtype=np.float64)
    for ord_i in range(tot_ev):
        rk[idxs[order[ord_i]]] = float(ord_i + 1)

    cnt_f = float(tot_ev)
    rk_norm_sq = cnt_f * (cnt_f + 1.0) * (2.0 * cnt_f + 1.0) / 6.0
    mean_rk = 0.5 * (cnt_f + 1.0)
    centered_rk_sq = max(rk_norm_sq - cnt_f * mean_rk * mean_rk, 1e-9)

    proj_c = np.zeros(n_c2, dtype=np.float64)
    proj_sq_10 = 0.0
    for b in range(n_b10):
        dot = 0.0
        for s in range(n_stocks):
            dot += rk[s] * float(q_day[b, s])
        proj_c[b] = dot
        proj_sq_10 += dot * dot
    resid_sq_10 = rk_norm_sq - proj_sq_10
    if resid_sq_10 <= 1e-9:
        if fill_e10:
            for s in range(n_stocks):
                out_e10_std[s] = 0.0
        return np.nan, np.nan, np.nan

    e10 = rk.copy()
    for b in range(n_b10):
        cb = proj_c[b]
        for s in range(n_stocks):
            e10[s] -= cb * float(q_day[b, s])

    sig_10 = math.sqrt(min(max(resid_sq_10 / centered_rk_sq, 0.01), 1.0))
    std_10 = math.sqrt(cnt_f / resid_sq_10)

    if fill_e10:
        for s in range(n_stocks):
            out_e10_std[s] = (e10[s] * std_10) if ev_row[s] != 0 else 0.0

    # Spearman IC 10-Barra
    mean_ord = 0.5 * (tot_ev - 1)
    norm_ord = math.sqrt(cnt_f * (cnt_f * cnt_f - 1.0) / 12.0)
    e10_ev = np.empty(tot_ev, dtype=np.float64)
    for k in range(tot_ev):
        e10_ev[k] = e10[idxs[k]]
    ord10 = np.argsort(e10_ev, kind="mergesort")
    dot10 = 0.0
    for r_i in range(tot_ev):
        s = idxs[ord10[r_i]]
        dot10 += (float(r_i) - mean_ord) * float(ret_ord_row[s])
    ic10 = dot10 / max(norm_ord, 1e-12)

    ic_c2 = np.nan
    if do_c2:
        proj_sq_c2 = proj_sq_10
        for b in range(n_b10, n_c2):
            dot = 0.0
            for s in range(n_stocks):
                dot += rk[s] * float(q_day[b, s])
            proj_c[b] = dot
            proj_sq_c2 += dot * dot
        resid_sq_c2 = rk_norm_sq - proj_sq_c2
        if resid_sq_c2 > 1e-9:
            ec2 = e10.copy()
            for b in range(n_b10, n_c2):
                cb = proj_c[b]
                for s in range(n_stocks):
                    ec2[s] -= cb * float(q_day[b, s])
            ec2_ev = np.empty(tot_ev, dtype=np.float64)
            for k in range(tot_ev):
                ec2_ev[k] = ec2[idxs[k]]
            ordc2 = np.argsort(ec2_ev, kind="mergesort")
            dotc2 = 0.0
            for r_i in range(tot_ev):
                s = idxs[ordc2[r_i]]
                dotc2 += (float(r_i) - mean_ord) * float(ret_ord_row[s])
            ic_c2 = dotc2 / max(norm_ord, 1e-12)

    return ic10, ic_c2, sig_10


@numba.njit(parallel=True, cache=False)
def compute_virt_scan_features_numba(
    u_g5: np.ndarray,          # (K, n_g5, N) float32
    ev_g5: np.ndarray,         # (n_g5, N) uint8
    q14_g5: np.ndarray,        # (n_g5, n_c2, N) float32
    ret5_ord: np.ndarray,      # (n_g5, N) float32
    u_fp: np.ndarray,          # (K, n_fp_dates, N) float32
    ev_fp: np.ndarray,         # (n_fp_dates, N) uint8
    q14_fp: np.ndarray,        # (n_fp_dates, n_c2, N) float32
    ret1_fp_ord: np.ndarray,   # (n_fp_dates, N) float32
    fp_stock_idx: np.ndarray,  # (n_fp_dates, fp_k) int32
    n_b10: int,
    n_c2: int,
):
    """并行精确计算 K 个虚拟单因子的 (ic5_b10, ic5_c2, fp_b10_i8, fp_b10_sc, res_b10_sc, vd5)。"""
    k_cnt, n_g5, n_stocks = u_g5.shape
    n_fp_dates, fp_k = fp_stock_idx.shape
    d_fp = n_fp_dates * fp_k

    ic5_b10 = np.full((k_cnt, n_g5), np.nan, dtype=np.float32)
    ic5_c2 = np.full((k_cnt, n_g5), np.nan, dtype=np.float32)
    fp_i8 = np.zeros((k_cnt, d_fp), dtype=np.int8)
    fp_sc = np.zeros(k_cnt, dtype=np.float32)
    res_sc = np.full(k_cnt, 0.95, dtype=np.float32)
    vd5 = np.zeros(k_cnt, dtype=np.uint16)

    for ki in numba.prange(k_cnt):
        dummy = np.empty(n_stocks, dtype=np.float64)
        sig_sum = 0.0
        v_cnt = 0
        for p in range(n_g5):
            ic10, icc2, sig10 = _neutralize_and_spearman_single_row(
                u_g5[ki, p], ev_g5[p], q14_g5[p], n_b10, n_c2, ret5_ord[p], True, dummy, False
            )
            if np.isfinite(ic10) and np.isfinite(icc2):
                ic5_b10[ki, p] = np.float32(ic10)
                ic5_c2[ki, p] = np.float32(icc2)
                sig_sum += sig10
                v_cnt += 1
        vd5[ki] = np.uint16(v_cnt)
        if v_cnt > 0:
            rs = sig_sum / float(v_cnt)
            res_sc[ki] = np.float32(min(max(rs, 0.10), 1.0))

        fp_acc = np.zeros(d_fp, dtype=np.float64)
        e10_buf = np.empty(n_stocks, dtype=np.float64)
        for fs in range(n_fp_dates):
            _neutralize_and_spearman_single_row(
                u_fp[ki, fs], ev_fp[fs], q14_fp[fs], n_b10, n_c2, ret1_fp_ord[fs], False, e10_buf, True
            )
            off = fs * fp_k
            for j in range(fp_k):
                s_idx = fp_stock_idx[fs, j]
                if s_idx >= 0:
                    fp_acc[off + j] = e10_buf[s_idx]

        # 与 Rust quantize_fp_vec 完全同公式
        mean_fp = 0.0
        for j in range(d_fp):
            mean_fp += fp_acc[j]
        mean_fp /= float(d_fp)
        var_fp = 0.0
        for j in range(d_fp):
            d = fp_acc[j] - mean_fp
            var_fp += d * d
        sd_fp = math.sqrt(var_fp / float(d_fp))
        if sd_fp > 1e-8:
            inv_sd = 1.0 / sd_fp
            q_sq = 0.0
            for j in range(d_fp):
                z = (fp_acc[j] - mean_fp) * inv_sd
                if z < -3.5:
                    z = -3.5
                elif z > 3.5:
                    z = 3.5
                qi = int(math.floor(z * 36.0 + 0.5)) if z >= 0.0 else int(math.ceil(z * 36.0 - 0.5))
                if qi > 127:
                    qi = 127
                elif qi < -128:
                    qi = -128
                fp_i8[ki, j] = np.int8(qi)
                q_sq += float(qi * qi)
            if q_sq > 1e-9:
                fp_sc[ki] = np.float32(1.0 / math.sqrt(q_sq))

    return ic5_b10, ic5_c2, fp_i8, fp_sc, res_sc, vd5


def extract_fp_day_tables(ctx_tr: dict) -> dict:
    """从 ctx_tr 提取与 Rust eval_50faces_from_tl_u16 完全一致的 32 天指纹日表。"""
    fp_g1_map = ctx_tr["fp_g1_map"]
    n_fp_dates = int(ctx_tr["n_fp_dates"])
    fp_k = int(ctx_tr["fp_k_per_day"])
    fp_te1_by_slot = np.full(n_fp_dates, -1, dtype=np.int32)
    for te1, fs in enumerate(fp_g1_map):
        if int(fs) >= 0:
            fp_te1_by_slot[int(fs)] = int(te1)
    assert np.all(fp_te1_by_slot >= 0), "ctx_tr 中 fp_g1_map 存在未覆盖的指纹槽位！"
    fp_rows = np.ascontiguousarray(ctx_tr["g1_rows"][fp_te1_by_slot], dtype=np.int32)
    fp_dates = np.ascontiguousarray(ctx_tr["dates"][fp_rows], dtype=np.int32)
    ev_fp = np.ascontiguousarray(ctx_tr["ev_g1"][fp_te1_by_slot], dtype=np.uint8)
    q14_fp = np.ascontiguousarray(ctx_tr["q14_g1"][fp_te1_by_slot], dtype=np.float32)
    ret1_fp_ord = np.ascontiguousarray(ctx_tr["ret1_ord"][fp_te1_by_slot], dtype=np.float32)
    fp_stock_2d = np.ascontiguousarray(ctx_tr["fp_stock_idx"].reshape(n_fp_dates, fp_k), dtype=np.int32)
    return {
        "fp_te1_by_slot": fp_te1_by_slot,
        "fp_rows": fp_rows,
        "fp_dates": fp_dates,
        "ev_fp": ev_fp,
        "q14_fp": q14_fp,
        "ret1_fp_ord": ret1_fp_ord,
        "fp_stock_2d": fp_stock_2d,
    }


def run_alignment_selftest(
    lib_sf: ctypes.CDLL,
    u16_bank: object,
    ctx_tr: dict,
    fp_tbl: dict,
    ic10_tr: np.ndarray,
    icc2_tr: np.ndarray,
    fp_tr_i8: np.ndarray,
    fp_tr_sc: np.ndarray,
    res_tr_sc: np.ndarray,
    vd5_tr: np.ndarray,
) -> dict:
    """内置强制自检：取 5 个真实原生衍生面，验证自算虚拟单因子特征与 Rust 缓存 99.9% 一致！"""
    n_g5_tr = int(ctx_tr["n_g5"])
    ok_cols = np.flatnonzero((vd5_tr >= int(0.85 * n_g5_tr)) & (fp_tr_sc > 1e-7))
    pick_pos = np.linspace(0, len(ok_cols) - 1, 5, dtype=np.int64)
    test_cols = [int(ok_cols[p]) for p in pick_pos]
    test_sq = [[(m, 1, 1.0)] for m in test_cols]

    u_g5 = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_tr, test_sq, ctx_tr["g5_rows"], ctx_tr["win_len_turn"])
    u_fp = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_tr, test_sq, fp_tbl["fp_rows"], ctx_tr["win_len_turn"])
    standardize_rank_rows_3d_inplace(u_g5)
    standardize_rank_rows_3d_inplace(u_fp)

    py_ic10, py_icc2, py_fpi8, py_fpsc, py_ressc, _ = compute_virt_scan_features_numba(
        u_g5, ctx_tr["ev_g5"], ctx_tr["q14_g5"], ctx_tr["ret5_ord"],
        u_fp, fp_tbl["ev_fp"], fp_tbl["q14_fp"], fp_tbl["ret1_fp_ord"], fp_tbl["fp_stock_2d"],
        int(ctx_tr["n_b10"]), int(ctx_tr["n_c2"]),
    )
    corrs_ic10, corrs_icc2, cos_fps, diff_res = [], [], [], []
    for k, m in enumerate(test_cols):
        f10 = np.isfinite(py_ic10[k]) & np.isfinite(ic10_tr[m])
        fc2 = np.isfinite(py_icc2[k]) & np.isfinite(icc2_tr[m])
        c10 = float(np.corrcoef(py_ic10[k, f10], ic10_tr[m, f10])[0, 1])
        cc2 = float(np.corrcoef(py_icc2[k, fc2], icc2_tr[m, fc2])[0, 1])
        v_py = py_fpi8[k].astype(np.float64) * float(py_fpsc[k])
        v_rs = fp_tr_i8[m].astype(np.float64) * float(fp_tr_sc[m])
        cfp = float(np.dot(v_py, v_rs))
        dr = abs(float(py_ressc[k]) - float(res_tr_sc[m]))
        corrs_ic10.append(c10); corrs_icc2.append(cc2); cos_fps.append(cfp); diff_res.append(dr)

    info = {
        "min_corr_ic10": round(min(corrs_ic10), 6),
        "min_corr_icc2": round(min(corrs_icc2), 6),
        "min_cos_fp32k": round(min(cos_fps), 6),
        "max_abs_diff_res_sc": round(max(diff_res), 5),
    }
    assert info["min_corr_ic10"] > 0.998, f"IC10 对齐自检失败: {info}"
    assert info["min_corr_icc2"] > 0.998, f"ICc2 对齐自检失败: {info}"
    assert info["min_cos_fp32k"] > 0.995, f"32k 指纹对齐自检失败: {info}"
    assert info["max_abs_diff_res_sc"] < 0.02, f"res_sc 对齐自检失败: {info}"
    _hbs_log(f"[虚拟单因子 Rust 对齐自检 100% 通过] {info}")
    return info


# ==============================================================================
# 2. Stage 1：从平凡因子池熔炼高纯度虚拟单因子（Whole vs Split1920）
# ==============================================================================
def _vec_stats_2d(mat2d: np.ndarray, min_valid_ratio: float = 0.60):
    f = np.isfinite(mat2d)
    c = np.maximum(f.sum(axis=1), 1)
    mu = np.sum(np.where(f, mat2d, 0.0), axis=1, dtype=np.float64) / c
    var = np.maximum(np.sum(np.where(f, (mat2d - mu[:, None]) ** 2, 0.0), axis=1, dtype=np.float64) / c, 1e-10)
    sd = np.sqrt(var)
    ir = np.where(c >= int(min_valid_ratio * mat2d.shape[1]), (mu / sd) * IR_SQRT_G5, 0.0)
    return mu, sd, ir


def smelt_virtual_single_factors(
    mode_tag: str,
    lib_sf: ctypes.CDLL,
    u16_bank: object,
    ctx_tr: dict,
    fp_tbl: dict,
    ic10_tr: np.ndarray,
    icc2_tr: np.ndarray,
    fp_tr_i8: np.ndarray,
    fp_tr_sc: np.ndarray,
    vd5_tr: np.ndarray,
    n_raw: int,
    raw_names: list[str],
    smelt_g5_mask: np.ndarray,
    smelt_fp_cols: np.ndarray,
    val_g5_mask: np.ndarray | None = None,
) -> tuple[list[dict], np.ndarray, dict]:
    """Stage 1 熔炼：严格仅使用 smelt_g5_mask & smelt_fp_cols，零泄露产出标准化虚拟单因子！"""
    t0 = time.perf_counter()
    n_g5_tr = int(ctx_tr["n_g5"])
    smelt_idx = np.flatnonzero(smelt_g5_mask).astype(np.int32)
    n_sm = len(smelt_idx)
    mid_sm = n_sm // 2
    g5_rows_sm = np.ascontiguousarray(ctx_tr["g5_rows"][smelt_idx], dtype=np.int32)
    ev_sm = np.ascontiguousarray(ctx_tr["ev_g5"][smelt_idx], dtype=np.uint8)
    q14_sm = np.ascontiguousarray(ctx_tr["q14_g5"][smelt_idx], dtype=np.float32)
    ret5_sm = np.ascontiguousarray(ctx_tr["ret5_ord"][smelt_idx], dtype=np.float32)

    ic10_sm = ic10_tr[:, smelt_idx]
    icc2_sm = icc2_tr[:, smelt_idx]
    vd_sm = np.sum(np.isfinite(ic10_sm), axis=1)

    _, _, ir10_sm_all = _vec_stats_2d(ic10_sm)
    _, _, irc2_sm_all = _vec_stats_2d(icc2_sm)
    min_abs_ir_sm = np.where((ir10_sm_all * irc2_sm_all) > 0.0, np.minimum(np.abs(ir10_sm_all), np.abs(irc2_sm_all)), 0.0)
    raw_best_ir_sm = min_abs_ir_sm.reshape(n_raw, 50).max(axis=1)

    pos_raw = raw_best_ir_sm[raw_best_ir_sm > 0.0]
    p85_raw = float(np.percentile(pos_raw, 85)) if len(pos_raw) > 0 else 3.0
    ir_sun_cut = p85_raw

    # 构建 100% 零抽样的平凡因子池（剔除前 15% 强单因子，每个平凡原始因子保留 FixedCal 最优 + TurnEq 最优）
    slot_in_25 = np.arange(50) % 25
    fc_slots = np.flatnonzero(slot_in_25 < 13)
    te_slots = np.flatnonzero(slot_in_25 >= 13)
    valid_face_sm = (vd_sm >= int(0.65 * n_sm)) & (fp_tr_sc > 1e-8)

    med_cols, med_raws, med_sgns, med_minir = [], [], [], []
    for r in range(n_raw):
        if raw_best_ir_sm[r] >= ir_sun_cut:
            continue
        base = r * 50
        for grp_slots in (fc_slots, te_slots):
            cands_g = base + grp_slots
            ok_g = cands_g[valid_face_sm[cands_g]]
            if len(ok_g) == 0:
                continue
            best_m = int(ok_g[int(np.argmax(np.abs(ir10_sm_all[ok_g])))])
            if min_abs_ir_sm[best_m] >= ir_sun_cut:
                continue
            sgn = 1 if ir10_sm_all[best_m] >= 0.0 else -1
            med_cols.append(best_m); med_raws.append(r); med_sgns.append(sgn); med_minir.append(float(min_abs_ir_sm[best_m]))

    n_med = len(med_cols)
    med_cols_a = np.asarray(med_cols, dtype=np.int32)
    med_raws_a = np.asarray(med_raws, dtype=np.int32)
    med_sgns_a = np.asarray(med_sgns, dtype=np.int8)
    med_minir_a = np.asarray(med_minir, dtype=np.float32)
    _hbs_log(f"[{mode_tag} Stage1] 熔炼窗周数={n_sm}, 指纹维数={len(smelt_fp_cols)} | 剔除 Top15% 强单因子(IR>={ir_sun_cut:.3f}) -> 平凡池={len(set(med_raws)):,} 原始因子, {n_med:,} 视角")

    m_ic10 = np.ascontiguousarray(ic10_sm[med_cols_a] * med_sgns_a[:, None].astype(np.float32))
    m_icc2 = np.ascontiguousarray(icc2_sm[med_cols_a] * med_sgns_a[:, None].astype(np.float32))
    # 从 smelt_fp_cols 均匀下采样至 ~6000 维做分块矩阵乘（零泄露、省内存、误差 <0.005）
    step_fp = max(1, len(smelt_fp_cols) // 6000)
    fp_sub = smelt_fp_cols[::step_fp]
    m_ufp = fp_tr_i8[med_cols_a][:, fp_sub].astype(np.float32) * (med_sgns_a.astype(np.float32) * fp_tr_sc[med_cols_a])[:, None]
    m_ufp /= np.maximum(np.linalg.norm(m_ufp, axis=1, keepdims=True), 1e-8)
    m_ufp = np.ascontiguousarray(m_ufp, dtype=np.float32)

    u_ic10 = np.ascontiguousarray(_unit_rows_nan(m_ic10), dtype=np.float32)
    u_ic10_h1 = np.ascontiguousarray(_unit_rows_nan(m_ic10[:, :mid_sm]), dtype=np.float32)
    u_ic10_h2 = np.ascontiguousarray(_unit_rows_nan(m_ic10[:, mid_sm:]), dtype=np.float32)
    u_icc2 = np.ascontiguousarray(_unit_rows_nan(m_icc2), dtype=np.float32)

    mu10_m, sd10_m, _ = _vec_stats_2d(m_ic10)
    muc2_m, sdc2_m, _ = _vec_stats_2d(m_icc2)
    mu10_h1, sd10_h1, _ = _vec_stats_2d(m_ic10[:, :mid_sm])
    mu10_h2, sd10_h2, _ = _vec_stats_2d(m_ic10[:, mid_sm:])

    def _pick_diverse_pairs(scored_pairs: list[tuple[float, int, int, int, dict]], max_cands: int = 420, max_raw_app: int = 3):
        scored_pairs.sort(key=lambda x: -x[0])
        out_sq, out_mt = [], []
        rcnt: dict[int, int] = {}
        seen = set()
        for sc, i, j, s_j_rel, info in scored_pairs:
            if len(out_sq) >= max_cands:
                break
            ri, rj = int(med_raws_a[i]), int(med_raws_a[j])
            if ri == rj:
                continue
            key = (min(int(med_cols_a[i]), int(med_cols_a[j])), max(int(med_cols_a[i]), int(med_cols_a[j])), s_j_rel)
            if key in seen or rcnt.get(ri, 0) >= max_raw_app or rcnt.get(rj, 0) >= max_raw_app:
                continue
            seen.add(key)
            rcnt[ri] = rcnt.get(ri, 0) + 1
            rcnt[rj] = rcnt.get(rj, 0) + 1
            out_sq.append([(int(med_cols_a[i]), int(med_sgns_a[i]), 1.0), (int(med_cols_a[j]), int(med_sgns_a[j]) * int(s_j_rel), 1.0)])
            out_mt.append({**info, "proxy_score": round(float(sc), 4), "raw_ids": [ri, rj]})
        return out_sq, out_mt

    # ---- (A) 分块全量扫 V_Diff2（2-体共噪对消双星）----
    t_s = time.perf_counter()
    diff_pairs = []
    blk = 1024
    for b0 in range(0, n_med, blk):
        b1 = min(n_med, b0 + blk)
        cs_blk = m_ufp[b0:b1] @ m_ufp.T  # (blk, n_med)
        for li in range(b1 - b0):
            i = b0 + li
            cs_row = cs_blk[li, i + 1 :]
            hits = np.flatnonzero((np.abs(cs_row) >= 0.60) & (np.abs(cs_row) <= 0.96))
            if len(hits) == 0:
                continue
            js = hits + (i + 1)
            js = js[med_raws_a[js] != med_raws_a[i]]
            if len(js) == 0:
                continue
            cs_v = cs_blk[li, js]
            s_cs = np.where(cs_v >= 0.0, 1.0, -1.0)
            ic10_v = u_ic10[js] @ u_ic10[i]
            icc2_v = u_icc2[js] @ u_icc2[i]
            d_mu10 = mu10_m[i] - s_cs * mu10_m[js]
            d_var10 = np.maximum(sd10_m[i] ** 2 + sd10_m[js] ** 2 - 2.0 * s_cs * sd10_m[i] * sd10_m[js] * ic10_v, 1e-10)
            d_ir10 = (d_mu10 / np.sqrt(d_var10)) * IR_SQRT_G5
            d_muc2 = muc2_m[i] - s_cs * muc2_m[js]
            d_varc2 = np.maximum(sdc2_m[i] ** 2 + sdc2_m[js] ** 2 - 2.0 * s_cs * sdc2_m[i] * sdc2_m[js] * icc2_v, 1e-10)
            d_irc2 = (d_muc2 / np.sqrt(d_varc2)) * IR_SQRT_G5
            sgn_d = np.where(d_ir10 >= 0.0, 1.0, -1.0)
            min_ir_p = np.minimum(d_ir10 * sgn_d, d_irc2 * sgn_d)
            best_m = np.maximum(med_minir_a[i], med_minir_a[js])
            ok_p = (min_ir_p >= 2.8) & (min_ir_p >= best_m * 1.15) & ((d_irc2 * sgn_d) > 0.0)
            locs = np.flatnonzero(ok_p)
            if len(locs) > 12:
                locs = locs[np.argpartition(-min_ir_p[locs], 12)[:12]]
            for loc in locs:
                j = int(js[loc])
                sc_s = float(s_cs[loc])
                sd_dir = float(sgn_d[loc])
                h1_mu = (mu10_h1[i] - sc_s * mu10_h1[j]) * sd_dir
                h2_mu = (mu10_h2[i] - sc_s * mu10_h2[j]) * sd_dir
                if h1_mu <= 0.0 or h2_mu <= 0.0:
                    continue
                c_h1 = float(np.dot(u_ic10_h1[i], u_ic10_h1[j]))
                c_h2 = float(np.dot(u_ic10_h2[i], u_ic10_h2[j]))
                h1_ir = (h1_mu / math.sqrt(max(sd10_h1[i] ** 2 + sd10_h1[j] ** 2 - 2.0 * sc_s * sd10_h1[i] * sd10_h1[j] * c_h1, 1e-10))) * IR_SQRT_G5
                h2_ir = (h2_mu / math.sqrt(max(sd10_h2[i] ** 2 + sd10_h2[j] ** 2 - 2.0 * sc_s * sd10_h2[i] * sd10_h2[j] * c_h2, 1e-10))) * IR_SQRT_G5
                if min(h1_ir, h2_ir) < 1.0:
                    continue
                diff_pairs.append((0.65 * float(min_ir_p[loc]) + 0.35 * min(h1_ir, h2_ir), i, j, -int(sc_s), {
                    "vtype": "V_Diff2", "rho_cs": round(float(cs_v[loc]), 4), "best_member_ir_sm": round(float(best_m[loc]), 3),
                }))
    c_diff, m_diff = _pick_diverse_pairs(diff_pairs, max_cands=420, max_raw_app=3)

    # ---- (B) 分块扫 V_NegIC2（2-体负相关互补）与 V_LowIC2（2-体低相关互补）----
    waist_idx = np.flatnonzero((med_minir_a >= 1.1) & (med_minir_a < ir_sun_cut))
    if len(waist_idx) > 7500:
        # 优先保留全部腰部中段到上段高潜力视角（绝不抽样高分腰部）
        waist_idx = waist_idx[np.argsort(-med_minir_a[waist_idx])[:7500]]
    w_ufp = np.ascontiguousarray(m_ufp[waist_idx])
    w_uic10 = np.ascontiguousarray(u_ic10[waist_idx])
    w_uicc2 = np.ascontiguousarray(u_icc2[waist_idx])
    w_uh1 = np.ascontiguousarray(u_ic10_h1[waist_idx])
    w_uh2 = np.ascontiguousarray(u_ic10_h2[waist_idx])
    w_raws = med_raws_a[waist_idx]
    w_mu10, w_sd10 = mu10_m[waist_idx], sd10_m[waist_idx]
    w_muc2, w_sdc2 = muc2_m[waist_idx], sdc2_m[waist_idx]
    w_mh1, w_sh1 = mu10_h1[waist_idx], sd10_h1[waist_idx]
    w_mh2, w_sh2 = mu10_h2[waist_idx], sd10_h2[waist_idx]
    w_mir = med_minir_a[waist_idx]
    n_w = len(waist_idx)

    neg_pairs, low_pairs = [], []
    for b0 in range(0, n_w, blk):
        b1 = min(n_w, b0 + blk)
        cs_b = w_ufp[b0:b1] @ w_ufp.T
        ic_b = w_uic10[b0:b1] @ w_uic10.T
        for li in range(b1 - b0):
            wi = b0 + li
            if wi + 1 >= n_w:
                continue
            cs_r = cs_b[li, wi + 1 :]
            ic_r = ic_b[li, wi + 1 :]
            ok_b = (w_raws[wi + 1 :] != w_raws[wi]) & (np.abs(cs_r) <= 0.40) & (ic_r <= 0.15)
            if not np.any(ok_b):
                continue
            loc_j = np.flatnonzero(ok_b) + (wi + 1)
            ic_sub = ic_b[li, loc_j]
            c2_sub = w_uicc2[loc_j] @ w_uicc2[wi]
            s_ir10 = ((w_mu10[wi] + w_mu10[loc_j]) / np.sqrt(np.maximum(w_sd10[wi] ** 2 + w_sd10[loc_j] ** 2 + 2.0 * w_sd10[wi] * w_sd10[loc_j] * ic_sub, 1e-10))) * IR_SQRT_G5
            s_irc2 = ((w_muc2[wi] + w_muc2[loc_j]) / np.sqrt(np.maximum(w_sdc2[wi] ** 2 + w_sdc2[loc_j] ** 2 + 2.0 * w_sdc2[wi] * w_sdc2[loc_j] * c2_sub, 1e-10))) * IR_SQRT_G5
            min_ir_s = np.minimum(s_ir10, s_irc2)
            best_m = np.maximum(w_mir[wi], w_mir[loc_j])

            # 2A 负相关双星
            m2a = (ic_sub <= -0.08) & (c2_sub <= -0.04) & (min_ir_s >= 3.2) & (min_ir_s >= best_m * 1.18)
            l2a = np.flatnonzero(m2a)
            if len(l2a) > 10:
                l2a = l2a[np.argpartition(-min_ir_s[l2a], 10)[:10]]
            for p_l in l2a:
                wj = int(loc_j[p_l])
                ch1 = float(np.dot(w_uh1[wi], w_uh1[wj]))
                ch2 = float(np.dot(w_uh2[wi], w_uh2[wj]))
                if ch1 > 0.08 or ch2 > 0.08:
                    continue
                h1_ir = ((w_mh1[wi] + w_mh1[wj]) / math.sqrt(max(w_sh1[wi] ** 2 + w_sh1[wj] ** 2 + 2.0 * w_sh1[wi] * w_sh1[wj] * ch1, 1e-10))) * IR_SQRT_G5
                h2_ir = ((w_mh2[wi] + w_mh2[wj]) / math.sqrt(max(w_sh2[wi] ** 2 + w_sh2[wj] ** 2 + 2.0 * w_sh2[wi] * w_sh2[wj] * ch2, 1e-10))) * IR_SQRT_G5
                if min(h1_ir, h2_ir) < 1.2:
                    continue
                neg_pairs.append((0.65 * float(min_ir_s[p_l]) + 0.35 * min(h1_ir, h2_ir), int(waist_idx[wi]), int(waist_idx[wj]), 1, {
                    "vtype": "V_NegIC2", "rho_ic": round(float(ic_sub[p_l]), 4), "best_member_ir_sm": round(float(best_m[p_l]), 3),
                }))

            # 2B 低/零相关双星
            m2b = (np.abs(cs_b[li, loc_j]) <= 0.35) & (ic_sub > -0.08) & (ic_sub <= 0.15) & (c2_sub <= 0.18) & (min_ir_s >= 3.3) & (min_ir_s >= best_m * 1.18)
            l2b = np.flatnonzero(m2b)
            if len(l2b) > 10:
                l2b = l2b[np.argpartition(-min_ir_s[l2b], 10)[:10]]
            for p_l in l2b:
                wj = int(loc_j[p_l])
                ch1 = float(np.dot(w_uh1[wi], w_uh1[wj]))
                ch2 = float(np.dot(w_uh2[wi], w_uh2[wj]))
                if ch1 > 0.25 or ch2 > 0.25:
                    continue
                h1_ir = ((w_mh1[wi] + w_mh1[wj]) / math.sqrt(max(w_sh1[wi] ** 2 + w_sh1[wj] ** 2 + 2.0 * w_sh1[wi] * w_sh1[wj] * ch1, 1e-10))) * IR_SQRT_G5
                h2_ir = ((w_mh2[wi] + w_mh2[wj]) / math.sqrt(max(w_sh2[wi] ** 2 + w_sh2[wj] ** 2 + 2.0 * w_sh2[wi] * w_sh2[wj] * ch2, 1e-10))) * IR_SQRT_G5
                if min(h1_ir, h2_ir) < 1.2:
                    continue
                low_pairs.append((0.65 * float(min_ir_s[p_l]) + 0.35 * min(h1_ir, h2_ir), int(waist_idx[wi]), int(waist_idx[wj]), 1, {
                    "vtype": "V_LowIC2", "rho_ic": round(float(ic_sub[p_l]), 4), "best_member_ir_sm": round(float(best_m[p_l]), 3),
                }))

    c_neg, m_neg = _pick_diverse_pairs(neg_pairs, max_cands=380, max_raw_app=3)
    c_low, m_low = _pick_diverse_pairs(low_pairs, max_cands=360, max_raw_app=3)
    _hbs_log(f"[{mode_tag} Stage1 代理双星粗筛完成 ({time.perf_counter()-t_s:.1f}s)] V_Diff2={len(diff_pairs):,}->{len(c_diff)} | V_NegIC2={len(neg_pairs):,}->{len(c_neg)} | V_LowIC2={len(low_pairs):,}->{len(c_low)}")

    # ---- (C) 3~4-体多体结构 V_Body34（3A 双星核生长 + 3B 400组无队长反向剪枝）----
    t_b3 = time.perf_counter()
    top_w_for3 = waist_idx[np.argsort(-med_minir_a[waist_idx])[: min(1600, len(waist_idx))]]
    u3_fp = m_ufp[top_w_for3]
    u3_ic10 = np.where(np.isfinite(m_ic10[top_w_for3]), m_ic10[top_w_for3], 0.0).astype(np.float64)
    u3_icc2 = np.where(np.isfinite(m_icc2[top_w_for3]), m_icc2[top_w_for3], 0.0).astype(np.float64)
    C3_cs = u3_fp @ u3_fp.T

    def _sc3(v10: np.ndarray, vc2: np.ndarray) -> float:
        _, r10 = _ir_from_1d(v10); _, rc2 = _ir_from_1d(vc2)
        _, h1 = _ir_from_1d(v10[:mid_sm]); _, h2 = _ir_from_1d(v10[mid_sm:])
        return 0.65 * min(r10, rc2) + 0.35 * min(h1, h2)

    c_body34, m_body34 = [], []
    seen_34 = set()

    # 3A: 取前 80 个高分双星核等权生长第 3/4 颗低相关伴星
    seed_2_list = (c_diff[:35] + c_neg[:25] + c_low[:20])
    for sq_b in seed_2_list:
        ic10_c = np.zeros(n_sm, dtype=np.float64)
        icc2_c = np.zeros(n_sm, dtype=np.float64)
        fp_c = np.zeros(len(fp_sub), dtype=np.float64)
        cur_raws = set()
        cur_sq = list(sq_b)
        for m_i, s_i, w_i in cur_sq:
            cur_raws.add(m_i // 50)
            ic10_c += np.where(np.isfinite(ic10_sm[m_i]), ic10_sm[m_i] * s_i * w_i, 0.0)
            icc2_c += np.where(np.isfinite(icc2_sm[m_i]), icc2_sm[m_i] * s_i * w_i, 0.0)
            fp_c += fp_tr_i8[m_i, fp_sub].astype(np.float64) * (s_i * float(fp_tr_sc[m_i]) * w_i)
        fp_c /= max(np.linalg.norm(fp_c), 1e-8)
        sc_now = _sc3(ic10_c, icc2_c)
        for _add in range(2):
            dots = np.abs(u3_fp @ fp_c.astype(np.float32))
            best_loc = -1
            best_sc = sc_now * 1.04
            for loc_i in np.flatnonzero(dots <= 0.35):
                wi = int(top_w_for3[loc_i])
                if int(med_raws_a[wi]) in cur_raws:
                    continue
                sc_t = _sc3(ic10_c + u3_ic10[loc_i], icc2_c + u3_icc2[loc_i])
                if sc_t > best_sc:
                    best_sc = sc_t
                    best_loc = int(loc_i)
            if best_loc < 0:
                break
            wi = int(top_w_for3[best_loc])
            cur_sq.append((int(med_cols_a[wi]), int(med_sgns_a[wi]), 1.0))
            cur_raws.add(int(med_raws_a[wi]))
            ic10_c += u3_ic10[best_loc]
            icc2_c += u3_icc2[best_loc]
            fp_c = fp_c * math.sqrt(len(cur_sq) - 1) + u3_fp[best_loc].astype(np.float64)
            fp_c /= max(np.linalg.norm(fp_c), 1e-8)
            sc_now = best_sc
        if len(cur_sq) >= 3:
            sig = frozenset((int(m), int(s)) for m, s, _ in cur_sq)
            if sig not in seen_34:
                seen_34.add(sig)
                best_mem = max(float(min_abs_ir_sm[m]) for m, _, _ in cur_sq)
                c_body34.append(cur_sq)
                m_body34.append({"vtype": "V_Body34", "sub": "3A_Grown", "size": len(cur_sq), "best_member_ir_sm": round(best_mem, 3)})

    # 3B: 400 组随机 16 因子低相关群，彻底无队长反向剪枝到 3-体与 4-体
    rng3 = np.random.default_rng(20261130 if mode_tag == "Whole" else 20261201)
    n_t3 = len(top_w_for3)
    for _trial in range(400):
        perm = rng3.permutation(n_t3)
        grp: list[int] = []
        grp_raws: set[int] = set()
        for loc_i in perm:
            ri = int(med_raws_a[top_w_for3[loc_i]])
            if ri in grp_raws:
                continue
            if grp and float(np.max(np.abs(C3_cs[loc_i, grp]))) > 0.35:
                continue
            grp.append(int(loc_i))
            grp_raws.add(ri)
            if len(grp) >= 16:
                break
        if len(grp) < 8:
            continue
        sum10 = np.sum(u3_ic10[grp], axis=0)
        sumc2 = np.sum(u3_icc2[grp], axis=0)
        active = list(grp)
        while len(active) > 3:
            best_drop = -1
            best_rem = -1e9
            for pos, loc_i in enumerate(active):
                sc_r = _sc3(sum10 - u3_ic10[loc_i], sumc2 - u3_icc2[loc_i])
                if sc_r > best_rem:
                    best_rem = sc_r
                    best_drop = pos
            drop_loc = active.pop(best_drop)
            sum10 -= u3_ic10[drop_loc]
            sumc2 -= u3_icc2[drop_loc]
            if len(active) in (4, 3):
                sq_a = [(int(med_cols_a[top_w_for3[l]]), int(med_sgns_a[top_w_for3[l]]), 1.0) for l in active]
                sig = frozenset((int(m), int(s)) for m, s, _ in sq_a)
                if sig not in seen_34:
                    seen_34.add(sig)
                    best_mem = max(float(med_minir_a[top_w_for3[l]]) for l in active)
                    c_body34.append(sq_a)
                    m_body34.append({"vtype": "V_Body34", "sub": "3B_BackPrune", "size": len(active), "best_member_ir_sm": round(best_mem, 3)})

    if len(c_body34) > 450:
        # 优先按大小多样保留
        c_body34 = c_body34[:450]
        m_body34 = m_body34[:450]
    _hbs_log(f"[{mode_tag} Stage1 多体粗筛完成 ({time.perf_counter()-t_b3:.1f}s)] V_Body34 候选={len(c_body34)}")

    # ---- (D) 在熔炼窗上做股票级精确验真 + 池内适度去重，产出各类虚拟单因子 ----
    def _verify_smelt_bucket(
        vtype: str,
        cands: list[list[tuple[int, int, float]]],
        metas: list[dict],
        k_cap: int,
        min_ir_req: float,
        min_gain_over_best: float,
    ) -> tuple[list[dict], dict]:
        if not cands:
            return [], {"n_cands": 0, "n_pass_smelt": 0, "n_kept": 0}
        n_c = len(cands)
        ic10_v = np.full((n_c, n_sm), np.nan, dtype=np.float32)
        icc2_v = np.full((n_c, n_sm), np.nan, dtype=np.float32)
        # 36 个熔炼窗采样日 × 160 股作为虚拟池内部去重指纹
        cs_pos = np.linspace(3, n_sm - 2, min(36, max(8, n_sm - 4)), dtype=np.int32)
        rng_p = np.random.default_rng(7711)
        fp_picks = []
        for pi in cs_pos:
            ok_s = np.flatnonzero(ev_sm[pi] != 0)
            fp_picks.append((int(pi), rng_p.choice(ok_s, size=min(160, len(ok_s)), replace=False)))
        d_sub = sum(len(pk) for _, pk in fp_picks)
        fp_sub_m = np.zeros((n_c, d_sub), dtype=np.float32)

        dummy_fp_stock = np.zeros((1, 1), dtype=np.int32)
        dummy_ev1 = np.zeros((1, ctx_tr["n_stocks"]), dtype=np.uint8)
        dummy_q1 = np.zeros((1, int(ctx_tr["n_c2"]), ctx_tr["n_stocks"]), dtype=np.float32)
        dummy_r1 = np.zeros((1, ctx_tr["n_stocks"]), dtype=np.float32)

        chunk = 96
        for b0 in range(0, n_c, chunk):
            b1 = min(n_c, b0 + chunk)
            sub_sq = cands[b0:b1]
            u_sub = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_tr, sub_sq, g5_rows_sm, ctx_tr["win_len_turn"])
            standardize_rank_rows_3d_inplace(u_sub)
            dummy_ufp = np.zeros((len(sub_sq), 1, ctx_tr["n_stocks"]), dtype=np.float32)
            ic10_b, icc2_b, _, _, _, _ = compute_virt_scan_features_numba(
                u_sub, ev_sm, q14_sm, ret5_sm,
                dummy_ufp, dummy_ev1, dummy_q1, dummy_r1, dummy_fp_stock,
                int(ctx_tr["n_b10"]), int(ctx_tr["n_c2"]),
            )
            ic10_v[b0:b1] = ic10_b
            icc2_v[b0:b1] = icc2_b
            off = 0
            for pi, pk in fp_picks:
                lk = len(pk)
                xv = u_sub[:, pi, pk].astype(np.float64)
                xv = np.where(np.isfinite(xv), xv, 0.0)
                xv -= xv.mean(axis=1, keepdims=True)
                sdx = np.std(xv, axis=1, keepdims=True)
                fp_sub_m[b0:b1, off : off + lk] = np.where(sdx > 1e-9, xv / np.maximum(sdx, 1e-9), 0.0).astype(np.float32)
                off += lk
            del u_sub

        ufp = _unit_rows_nan(fp_sub_m)
        uic10 = _unit_rows_nan(ic10_v)
        uicc2 = _unit_rows_nan(icc2_v)

        scores = np.full(n_c, -1e9, dtype=np.float64)
        flip_flags = np.zeros(n_c, dtype=bool)
        sm_stats = []
        n_pass = 0
        for i in range(n_c):
            mu10, ir10 = _ir_from_1d(ic10_v[i])
            muc2, irc2 = _ir_from_1d(icc2_v[i])
            _, ir10_h1 = _ir_from_1d(ic10_v[i, :mid_sm])
            _, ir10_h2 = _ir_from_1d(ic10_v[i, mid_sm:])
            _, irc2_h1 = _ir_from_1d(icc2_v[i, :mid_sm])
            _, irc2_h2 = _ir_from_1d(icc2_v[i, mid_sm:])
            if ir10 < 0.0 and irc2 < 0.0:
                mu10, ir10, muc2, irc2 = -mu10, -ir10, -muc2, -irc2
                ir10_h1, ir10_h2, irc2_h1, irc2_h2 = -ir10_h1, -ir10_h2, -irc2_h1, -irc2_h2
                flip_flags[i] = True
                ufp[i] = -ufp[i]; uic10[i] = -uic10[i]; uicc2[i] = -uicc2[i]
            min_ir = min(ir10, irc2)
            min_h = min(ir10_h1, ir10_h2, irc2_h1, irc2_h2)
            best_m = float(metas[i].get("best_member_ir_sm", 0.0))
            ok = (mu10 > 0.0) and (muc2 > 0.0) and (min_ir >= min_ir_req) and (min_h > 0.4) and (min_ir >= best_m * (1.0 + min_gain_over_best))
            if ok:
                n_pass += 1
                scores[i] = 0.65 * min_ir + 0.35 * min_h
            sm_stats.append((ir10, irc2, min_h, best_m))

        order = np.argsort(-scores)
        kept = []
        sel_idx = []
        raw_use: dict[int, int] = {}
        seen_sig = set()
        for ci_np in order:
            if len(kept) >= k_cap:
                break
            ci = int(ci_np)
            if scores[ci] <= -1e8:
                break
            sq_i = [(int(m), -int(s) if flip_flags[ci] else int(s), float(w)) for m, s, w in cands[ci]]
            sig = frozenset((m, s) for m, s, _ in sq_i)
            if sig in seen_sig:
                continue
            r_ids = sorted({m // 50 for m, _, _ in sq_i})
            if any(raw_use.get(r, 0) >= 4 for r in r_ids):
                continue
            if sel_idx:
                if float(np.max(np.abs(ufp[ci] @ ufp[sel_idx].T))) > 0.50:
                    continue
                if float(np.max(np.abs(uic10[ci] @ uic10[sel_idx].T))) > 0.62:
                    continue
                if float(np.max(np.abs(uicc2[ci] @ uicc2[sel_idx].T))) > 0.62:
                    continue
            sel_idx.append(ci)
            seen_sig.add(sig)
            for r in r_ids:
                raw_use[r] = raw_use.get(r, 0) + 1
            ir10, irc2, min_h, best_m = sm_stats[ci]
            kept.append({
                "vtype": vtype,
                "members": sq_i,
                "raw_lineage": r_ids,
                "n_body": len(sq_i),
                "sm_ir10": round(ir10, 3),
                "sm_irc2": round(irc2, 3),
                "sm_min_h12": round(min_h, 3),
                "sm_best_member_ir": round(best_m, 3),
                "meta": metas[ci],
            })
        audit_b = {"n_cands": n_c, "n_pass_smelt": n_pass, "n_kept": len(kept)}
        _hbs_log(f"  [{mode_tag} {vtype:9s}] 股票级验真: 候选={n_c:3d} -> 达标={n_pass:3d} -> 去重保留={len(kept):2d} 个")
        return kept, audit_b

    v_diff, au_diff = _verify_smelt_bucket("V_Diff2", c_diff, m_diff, k_cap=90, min_ir_req=2.6, min_gain_over_best=0.10)
    v_neg, au_neg = _verify_smelt_bucket("V_NegIC2", c_neg, m_neg, k_cap=65, min_ir_req=2.8, min_gain_over_best=0.12)
    v_low, au_low = _verify_smelt_bucket("V_LowIC2", c_low, m_low, k_cap=55, min_ir_req=2.8, min_gain_over_best=0.12)
    v_b34, au_b34 = _verify_smelt_bucket("V_Body34", c_body34, m_body34, k_cap=80, min_ir_req=3.0, min_gain_over_best=0.12)

    all_virts_raw = v_diff + v_neg + v_low + v_b34
    # 跨类去重（完全相同成员集合不重复）
    dedup_virts = []
    seen_v = set()
    for vd in all_virts_raw:
        sig = frozenset((m, s) for m, s, _ in vd["members"])
        if sig not in seen_v:
            seen_v.add(sig)
            dedup_virts.append(vd)

    smelt_audit = {
        "mode_tag": mode_tag,
        "n_smelt_weeks": n_sm,
        "ir_sun_cut": round(ir_sun_cut, 4),
        "n_mediocre_raws": len(set(med_raws)),
        "n_mediocre_faces": n_med,
        "buckets": {"V_Diff2": au_diff, "V_NegIC2": au_neg, "V_LowIC2": au_low, "V_Body34": au_b34},
        "n_smelted_before_val": len(dedup_virts),
    }

    # ---- (E) 构造全体 2016–2021 训练周矩阵；若为 Split1920 则在独立 2020–2021 段做真伪校验与过滤！----
    n_v0 = len(dedup_virts)
    if n_v0 == 0:
        raise RuntimeError(f"[{mode_tag}] Stage 1 未熔炼出任何虚拟单因子！")

    virt_squads_0 = [vd["members"] for vd in dedup_virts]
    u_g5_all = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_tr, virt_squads_0, ctx_tr["g5_rows"], ctx_tr["win_len_turn"])
    standardize_rank_rows_3d_inplace(u_g5_all)

    if val_g5_mask is not None:
        val_idx = np.flatnonzero(val_g5_mask).astype(np.int32)
        assert len(np.intersect1d(smelt_idx, val_idx)) == 0, "Split1920 熔炼窗与校验窗存在重叠！"
        u_val = np.ascontiguousarray(u_g5_all[:, val_idx, :])
        dummy_ufp = np.zeros((n_v0, 1, ctx_tr["n_stocks"]), dtype=np.float32)
        dummy_fp_stock = np.zeros((1, 1), dtype=np.int32)
        dummy_ev1 = np.zeros((1, ctx_tr["n_stocks"]), dtype=np.uint8)
        dummy_q1 = np.zeros((1, int(ctx_tr["n_c2"]), ctx_tr["n_stocks"]), dtype=np.float32)
        dummy_r1 = np.zeros((1, ctx_tr["n_stocks"]), dtype=np.float32)
        val_ic10, val_icc2, _, _, _, _ = compute_virt_scan_features_numba(
            u_val, ctx_tr["ev_g5"][val_idx], ctx_tr["q14_g5"][val_idx], ctx_tr["ret5_ord"][val_idx],
            dummy_ufp, dummy_ev1, dummy_q1, dummy_r1, dummy_fp_stock,
            int(ctx_tr["n_b10"]), int(ctx_tr["n_c2"]),
        )
        del u_val
        keep_indices = []
        val_ir10_all, val_irc2_all, decay_ratios = [], [], []
        n_pos_both = 0
        for vi, vd in enumerate(dedup_virts):
            mu10_v, ir10_v = _ir_from_1d(val_ic10[vi])
            muc2_v, irc2_v = _ir_from_1d(val_icc2[vi])
            min_val_ir = min(ir10_v, irc2_v)
            sm_min_ir = min(vd["sm_ir10"], vd["sm_irc2"])
            decay_r = min_val_ir / max(sm_min_ir, 1e-6)
            # 计算底层成员在 2020–2021 的最强表现，检验 1+1>2 是否真金延续
            mem_val_irs = []
            for m_i, s_i, _ in vd["members"]:
                _, r10_m = _ir_from_1d(ic10_tr[m_i, val_idx] * s_i)
                _, rc2_m = _ir_from_1d(icc2_tr[m_i, val_idx] * s_i)
                mem_val_irs.append(min(r10_m, rc2_m))
            best_mem_val_ir = max(mem_val_irs) if mem_val_irs else 0.0
            vd["val2021_ir10"] = round(ir10_v, 3)
            vd["val2021_irc2"] = round(irc2_v, 3)
            vd["val2021_best_member_ir"] = round(best_mem_val_ir, 3)
            vd["val2021_decay_ratio"] = round(decay_r, 3)
            val_ir10_all.append(ir10_v); val_irc2_all.append(irc2_v); decay_ratios.append(decay_r)
            if mu10_v > 0.0 and muc2_v > 0.0:
                n_pos_both += 1
            # 独立 2020–2021 真伪校验闸门：双向正收益、min_IR >= 1.5 且衰减比 >= 0.35 且不严重输给单成员
            if (mu10_v > 0.0) and (muc2_v > 0.0) and (min_val_ir >= 1.5) and (decay_r >= 0.35) and (min_val_ir >= best_mem_val_ir * 0.90):
                keep_indices.append(vi)

        final_virts = [dedup_virts[i] for i in keep_indices]
        u_g5_final = np.ascontiguousarray(u_g5_all[keep_indices])
        del u_g5_all
        by_type_surv = {}
        for vt in ("V_Diff2", "V_NegIC2", "V_LowIC2", "V_Body34"):
            tot_t = sum(1 for vd in dedup_virts if vd["vtype"] == vt)
            srv_t = sum(1 for vd in final_virts if vd["vtype"] == vt)
            by_type_surv[vt] = {"smelted_1619": tot_t, "survived_2021": srv_t, "surv_pct": round(srv_t * 100.0 / max(tot_t, 1), 1)}
        smelt_audit["split1920_val2021"] = {
            "n_val_weeks": int(len(val_idx)),
            "n_tested": n_v0,
            "n_pos_both_2021": n_pos_both,
            "n_survived_gate": len(final_virts),
            "surv_rate_pct": round(len(final_virts) * 100.0 / max(n_v0, 1), 1),
            "all_mean_val_ir10": round(float(np.mean(val_ir10_all)), 3),
            "all_mean_val_irc2": round(float(np.mean(val_irc2_all)), 3),
            "survived_mean_val_ir10": round(float(np.mean([v["val2021_ir10"] for v in final_virts])), 3) if final_virts else 0.0,
            "survived_mean_val_irc2": round(float(np.mean([v["val2021_irc2"] for v in final_virts])), 3) if final_virts else 0.0,
            "by_type": by_type_surv,
        }
        _hbs_log(f"[{mode_tag} 2020–2021 独立校验] 送检={n_v0} -> 双向为正={n_pos_both} -> 过硬闸门存活={len(final_virts)} ({smelt_audit['split1920_val2021']['surv_rate_pct']}%) | 存活均值 2021_IR10={smelt_audit['split1920_val2021']['survived_mean_val_ir10']} C2={smelt_audit['split1920_val2021']['survived_mean_val_irc2']} | 分类={by_type_surv}")
    else:
        final_virts = dedup_virts
        u_g5_final = u_g5_all

    for vi, vd in enumerate(final_virts):
        vd["virt_idx"] = vi
        vd["virt_name"] = f"VIRT_{mode_tag}_{vi + 1:03d}_{vd['vtype']}_m{vd['n_body']}"

    smelt_audit["n_final_virtuals"] = len(final_virts)
    smelt_audit["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _hbs_log(f"[{mode_tag} Stage1 熔炼完成] 最终送入 Stage2 虚拟单因子={len(final_virts)} 个 (耗时 {smelt_audit['elapsed_sec']}s)")
    return final_virts, u_g5_final, smelt_audit


# ==============================================================================
# 3. Stage 2：支持虚拟单因子 + Indep / Lineage 双计数模式的完整黑旋风引擎
# ==============================================================================
class HybridVerifFaceCache:
    """兼容原生 50 视角与虚拟单因子的 LRU 截面标准化衍生面缓存。"""

    def __init__(
        self,
        u16_bank: object,
        ctx_tr: dict,
        n_raw: int,
        virt_u_g5: np.ndarray | None,
        max_items: int = 6000,
    ):
        self.u16_bank = u16_bank
        self.ctx_tr = ctx_tr
        self.n_raw = int(n_raw)
        self.n_sub = int(ctx_tr["n_g5"])
        self.sub_eval_idx = np.arange(0, self.n_sub, dtype=np.int32)
        self.sub_raw_rows = np.ascontiguousarray(ctx_tr["g5_rows"], dtype=np.int32)
        self.n_stocks = int(ctx_tr["n_stocks"])
        self.virt_u_g5 = virt_u_g5  # (n_virt, n_g5_tr, N) float32
        self.max_items = max_items
        self.cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    def get_many(self, items: list[tuple[int, int]]) -> list[np.ndarray]:
        missing_raw: list[tuple[int, int]] = []
        seen_miss: set[tuple[int, int]] = set()
        for key in items:
            if key in self.cache:
                self.cache.move_to_end(key)
            elif key not in seen_miss:
                m, sgn = key
                r_idx = m // 50
                if r_idx >= self.n_raw:
                    vi = r_idx - self.n_raw
                    arr = self.virt_u_g5[vi] if sgn > 0 else (-self.virt_u_g5[vi])
                    while len(self.cache) >= self.max_items:
                        self.cache.popitem(last=False)
                    self.cache[key] = np.ascontiguousarray(arr, dtype=np.float32)
                else:
                    missing_raw.append(key)
                seen_miss.add(key)

        if missing_raw:
            l_cnt = len(missing_raw)
            specs = np.empty((l_cnt, 4), dtype=np.int32)
            for i, (m, sgn) in enumerate(missing_raw):
                rem = m % 50
                specs[i, 0] = m // 50
                specs[i, 1] = rem // 25
                specs[i, 2] = rem % 25
                specs[i, 3] = sgn
            out_u = self.u16_bank.materialize_specs(specs, self.sub_raw_rows, self.ctx_tr["win_len_turn"])
            for i, key in enumerate(missing_raw):
                while len(self.cache) >= self.max_items:
                    self.cache.popitem(last=False)
                self.cache[key] = out_u[i].copy()
        return [self.cache[key] for key in items]


def materialize_hybrid_squads(
    lib_sf: ctypes.CDLL,
    u16_bank: object,
    ctx: dict,
    squads: list[list[tuple[int, int, float]]],
    n_raw: int,
    virt_defs: list[dict],
    target_rows: np.ndarray,
) -> np.ndarray:
    """物化含原生面和/或虚拟单因子的超因子团（输出 (K, len(target_rows), N) float32）。"""
    n_sq = len(squads)
    n_t = len(target_rows)
    n_stocks = int(ctx["n_stocks"])
    if n_sq == 0:
        return np.zeros((0, n_t, n_stocks), dtype=np.float32)

    uniq_keys: list[tuple[int, int]] = []
    key_to_idx: dict[tuple[int, int], int] = {}
    used_virt_ids: list[int] = []
    used_virt_set: set[int] = set()
    raw_keys: list[tuple[int, int]] = []

    for sq in squads:
        for m, sgn, _ in sq:
            k = (int(m), int(sgn))
            if k not in key_to_idx:
                key_to_idx[k] = len(uniq_keys)
                uniq_keys.append(k)
                r_idx = int(m) // 50
                if r_idx >= n_raw:
                    vi = r_idx - n_raw
                    if vi not in used_virt_set:
                        used_virt_set.add(vi)
                        used_virt_ids.append(vi)
                else:
                    raw_keys.append(k)

    l_uniq = len(uniq_keys)
    u_uniq = np.empty((l_uniq, n_t, n_stocks), dtype=np.float32)

    # 1) 物化所有用到的原生衍生面
    if raw_keys:
        specs = np.empty((len(raw_keys), 4), dtype=np.int32)
        for i, (m, sgn) in enumerate(raw_keys):
            rem = m % 50
            specs[i, 0] = m // 50
            specs[i, 1] = rem // 25
            specs[i, 2] = rem % 25
            specs[i, 3] = sgn
        u_raw = u16_bank.materialize_specs(specs, target_rows, ctx["win_len_turn"])
        for i, k in enumerate(raw_keys):
            u_uniq[key_to_idx[k]] = u_raw[i]
        del u_raw

    # 2) 物化所有用到的虚拟单因子，并做每日截面秩标准化（与原生单因子 100% 同尺子）
    if used_virt_ids:
        v_sq_list = [virt_defs[vi]["members"] for vi in used_virt_ids]
        v_mats = materialize_b0_squads_rows(lib_sf, u16_bank, ctx, v_sq_list, target_rows, ctx["win_len_turn"])
        standardize_rank_rows_3d_inplace(v_mats)
        v_pos = {vi: idx for idx, vi in enumerate(used_virt_ids)}
        for k in uniq_keys:
            m, sgn = k
            r_idx = m // 50
            if r_idx >= n_raw:
                vi = r_idx - n_raw
                arr = v_mats[v_pos[vi]]
                u_uniq[key_to_idx[k]] = arr if sgn > 0 else (-arr)
        del v_mats

    # 3) Rust 合成各超因子团
    sq_offsets = np.zeros(n_sq + 1, dtype=np.int32)
    u_idx_l, w_l = [], []
    for gi, sq in enumerate(squads):
        sq_offsets[gi] = len(u_idx_l)
        for m, sgn, w in sq:
            u_idx_l.append(key_to_idx[(int(m), int(sgn))])
            w_l.append(float(w))
    sq_offsets[n_sq] = len(u_idx_l)

    raw_kp1 = np.empty((n_sq + 1, n_t, n_stocks), dtype=np.float32)
    lib_sf.sf_combine_squads_from_uniq(
        ptr_f32(u_uniq), l_uniq, n_t, n_stocks,
        ptr_i32(sq_offsets), ptr_i32(np.asarray(u_idx_l, dtype=np.int32)),
        ptr_f32(np.asarray(w_l, dtype=np.float32)), n_sq, ptr_f32(raw_kp1),
    )
    del u_uniq
    out_k = np.ascontiguousarray(raw_kp1[:n_sq])
    del raw_kp1
    return out_k


def run_stage2_black_whirlwind_hybrid(
    scheme_name: str,
    lib_sf: ctypes.CDLL,
    u16_bank: object,
    ctx_tr: dict,
    n_raw: int,
    raw_names: list[str],
    ic10_ext: np.ndarray,
    fp_i8_ext: np.ndarray,
    fp_sc_ext: np.ndarray,
    res_sc_ext: np.ndarray,
    vd5_ext: np.ndarray,
    virt_defs: list[dict],
    virt_u_g5: np.ndarray | None,
    lineage_mode: str,  # "indep" | "lineage"
    k_final: int = K_FINAL_SQUADS,
) -> tuple[list[tuple[str, list[tuple[int, int, float]]]], list[str], dict]:
    """100% 忠实复刻原版 _screen_single_horizon(mode='hybrid_adapt_icir', gap=5)，支持虚拟单因子与 Indep/Lineage！"""
    t0 = time.perf_counter()
    assert lineage_mode in ("indep", "lineage")
    n_virt = len(virt_defs)
    n_raw_ext = n_raw + n_virt
    m_ext = n_raw_ext * 50
    n_ev = int(ctx_tr["n_g5"])
    d_fp = int(ctx_tr["d_fp"])
    ev_mat, q14_mat, ret_ord = ctx_tr["ev_g5"], ctx_tr["q14_g5"], ctx_tr["ret5_ord"]
    ir_sqrt = float(np.sqrt(50.0))
    eff_quota = max(1, int(round(k_final * 0.60)))  # 27

    # 血缘映射 & 反向索引（供 Rust blocked_raws 零改动实现精确穿透阻断！）
    virt_lineages: list[tuple[int, ...]] = []
    raw_to_virt_ext_r: dict[int, list[int]] = {}
    for vi, vd in enumerate(virt_defs):
        if lineage_mode == "lineage":
            lin = tuple(sorted(set(int(r) for r in vd["raw_lineage"])))
        else:
            lin = (n_raw + vi,)
        virt_lineages.append(lin)
        for r in lin:
            raw_to_virt_ext_r.setdefault(r, []).append(n_raw + vi)

    def _get_col_lineages(m: int) -> tuple[int, ...]:
        r_ext = int(m) // 50
        if r_ext < n_raw:
            return (r_ext,)
        return virt_lineages[r_ext - n_raw]

    def _get_squad_lineages(sq: list[tuple[int, int, float]]) -> list[int]:
        out = []
        for m, _, _ in sq:
            out.extend(_get_col_lineages(m))
        return out

    def _expand_blocked_ext_raws(blocked_base_raws: set[int]) -> np.ndarray | None:
        if not blocked_base_raws:
            return None
        ext_set = set(blocked_base_raws)
        if lineage_mode == "lineage":
            for r in blocked_base_raws:
                for vr in raw_to_virt_ext_r.get(r, ()):
                    ext_set.add(vr)
        return np.ascontiguousarray(np.array(sorted(ext_set), dtype=np.int32))

    def _can_add_lineages(raw_counts: dict[int, int], lins: list[int] | tuple[int, ...], cap: int) -> bool:
        if len(lins) == 1:
            return raw_counts.get(lins[0], 0) + 1 <= cap
        # 处理同一团内多个成员的情况（Lineage 模式团内已互斥；Indep 模式不同虚拟因子互不重叠）
        tmp: dict[int, int] = {}
        for r in lins:
            tmp[r] = tmp.get(r, 0) + 1
        return all(raw_counts.get(r, 0) + c <= cap for r, c in tmp.items())

    scan_ext = {
        "n_raw": n_raw_ext,
        "m_total": m_ext,
        "ic5_b10": ic10_ext,
        "ic1_b10": None,
        "fp_b10_i8": fp_i8_ext,
        "fp_b10_sc": fp_sc_ext,
        "res_b10_sc": res_sc_ext,
        "vdays_g5": vd5_ext,
        "vdays_g1": None,
    }

    face_cache = HybridVerifFaceCache(u16_bank, ctx_tr, n_raw, virt_u_g5, max_items=6000)
    f32_p_t = ctypes.POINTER(ctypes.c_float)

    def _make_ptr_array(arrs: list[np.ndarray]):
        n_a = len(arrs)
        if n_a == 0:
            return ctypes.POINTER(f32_p_t)()
        c_arr = (f32_p_t * n_a)()
        for idx_a, a in enumerate(arrs):
            c_arr[idx_a] = a.ctypes.data_as(f32_p_t)
        return c_arr

    def _assemble_track(
        view: dict,
        track_name: str,
        k_target: int,
        prelocked_squads: list[list[tuple[int, int, float]]] | None = None,
    ) -> list[tuple[str, list[tuple[int, int, float]]]]:
        n_T = view["n_T"]
        obj_mode = view["objective_mode"]
        fp_i8 = view["fp_i8"]
        fp_sc = view["fp_sc"]
        res_sc = view["res_sc"]
        col_sgn = view["col_sgn"]
        weights_arr = np.asarray(WEIGHT_TIERS, dtype=np.float32)

        pool_mask = _make_pool_mask(m_ext, track_name)
        seed_scores = np.where(pool_mask & view["valid_col"], view["col_obj_clean"], -1e9)
        order = _build_raw_dedup_order(seed_scores, max_per_raw=2)
        seed_cand_uics = _to_unit_ic_rows(view["ic_target"][order] * col_sgn[order, None].astype(np.float32))

        base_valid_u8 = np.ascontiguousarray((pool_mask & view["valid_col"]).astype(np.uint8))
        top_k_scan = min(1500, n_raw_ext)
        out_top_idx = np.empty(top_k_scan, dtype=np.int32)
        out_top_score = np.empty(top_k_scan, dtype=np.float32)

        def _eval_verif_1d(ic10_row: np.ndarray) -> tuple[float, bool, np.ndarray]:
            sc, mu_t, _, ok_t = compute_pure_score_full_1d(ic10_row, ir_sqrt, obj_mode)
            ok = ok_t and (mu_t > 0.0) and (sc > 0.0)
            return (sc if ok else -1e9), ok, ic10_row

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

        init_list = list(prelocked_squads) if prelocked_squads else []
        n_init = len(init_list)
        total_cap = n_init + k_target

        locked_squads: list[list[tuple[int, int, float]]] = []
        locked_fps = np.zeros((total_cap, d_fp), dtype=np.float32)
        locked_proxy_ics = np.zeros((total_cap, n_T), dtype=np.float32)
        locked_proxy_uics = np.zeros((total_cap, n_T), dtype=np.float32)
        locked_verif_ics = np.zeros((total_cap, face_cache.n_sub), dtype=np.float32)
        raw_counts: dict[int, int] = {}
        used_cols: set[int] = set()

        for idx_pre, sq_pre in enumerate(init_list):
            _, _, _, sq_ic_clean, ufp_pre = _build_squad_ic_and_fp(sq_pre)
            pre_faces = face_cache.get_many([(m_b, s_b) for m_b, s_b, _ in sq_pre])
            base_ptrs = _make_ptr_array(pre_faces)
            base_w_arr = np.asarray([w_b for _, _, w_b in sq_pre], dtype=np.float32)
            zero_face = [np.zeros_like(pre_faces[0])]
            zero_ptrs = _make_ptr_array(zero_face)
            zero_w = np.asarray([0.0], dtype=np.float32)
            vic10_pre = np.empty((1, face_cache.n_sub), dtype=np.float32)
            vicc2_pre = np.empty((1, face_cache.n_sub), dtype=np.float32)
            lib_sf.sf_eval_squad_candidates_dual_ptrs(
                base_ptrs, ptr_f32(base_w_arr), len(sq_pre),
                zero_ptrs, ptr_f32(zero_w), max(1, (len(sq_pre) + 1) // 2),
                1, face_cache.n_sub, ctx_tr["n_stocks"],
                ptr_i32(face_cache.sub_eval_idx), n_ev,
                ptr_u8(ev_mat), ptr_f32(q14_mat), ctx_tr["n_b10"], ctx_tr["n_c2"], 0,
                ptr_f32(ret_ord), ptr_f32(vic10_pre), ptr_f32(vicc2_pre),
            )
            locked_squads.append(sq_pre)
            locked_fps[idx_pre] = ufp_pre
            locked_proxy_ics[idx_pre] = sq_ic_clean
            locked_proxy_uics[idx_pre] = _to_unit_ic_1d(sq_ic_clean)
            locked_verif_ics[idx_pre] = vic10_pre[0]
            for m_p, _, _ in sq_pre:
                used_cols.add(m_p)
                for r in _get_col_lineages(m_p):
                    raw_counts[r] = raw_counts.get(r, 0) + 1

        def _search_best_addition(
            n_locked: int,
            base_members: list[tuple[int, int, float]],
            cur_score: float,
            top_exact_m: int,
            min_rel_gain: float,
        ):
            sq_ic, sq_fp, sq_norm_sq, sq_ic_clean, _ = _build_squad_ic_and_fp(base_members)
            blocked_base: set[int] = {r for r, c in raw_counts.items() if c >= MAX_RAW_REUSE_TRACK}
            for m_i, _, _ in base_members:
                for r in _get_col_lineages(m_i):
                    blocked_base.add(r)
            blocked_arr = _expand_blocked_ext_raws(blocked_base)

            n_found = int(
                lib_sf.sf_exhaustive_helper_scan_pure(
                    ptr_f32(view["ic_target"]), m_ext, n_T, n_T,
                    ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc), d_fp,
                    ptr_i8(col_sgn), ptr_u8(base_valid_u8),
                    ptr_i32(blocked_arr), 0 if blocked_arr is None else len(blocked_arr),
                    ptr_f32(sq_ic), ptr_f32(sq_fp), sq_norm_sq,
                    ptr_f32(weights_arr), len(WEIGHT_TIERS),
                    INTRA_MAX_CORR, ir_sqrt, view["mu_floor_scan"],
                    obj_mode, MIN_REL_GAIN_SCAN, PREFER_EQ_REL,
                    top_k_scan, ptr_i32(out_top_idx), ptr_f32(out_top_score),
                )
            )
            if n_found == 0:
                return None
            part_idx = np.ascontiguousarray(out_top_idx[:n_found], dtype=np.int32)
            other_fps = np.ascontiguousarray(locked_fps[:n_locked], dtype=np.float32) if n_locked > 0 else None
            other_proxy_uics = np.ascontiguousarray(locked_proxy_uics[:n_locked], dtype=np.float32) if n_locked > 0 else None
            other_verif_ics = locked_verif_ics[:n_locked]

            out_ok1 = np.zeros(n_found, dtype=np.uint8)
            out_ok05 = np.zeros(n_found, dtype=np.uint8)
            lib_sf.sf_filter_helper_cands(
                ptr_i32(part_idx), n_found,
                ptr_i8(fp_i8), ptr_f32(fp_sc), ptr_f32(res_sc), ptr_i8(col_sgn), d_fp,
                ptr_f32(view["ic_target"]), n_T,
                ptr_f32(sq_fp), float(sq_norm_sq), ptr_f32(sq_ic_clean),
                ptr_f32(other_fps), ptr_f32(other_proxy_uics), n_locked,
                float(INTER_MAX_CORR), float(INTER_MEAN_CORR), 0.59,
                ptr_u8(out_ok1), ptr_u8(out_ok05),
            )

            acc_pos = np.flatnonzero((out_ok1 | out_ok05) != 0)
            cand_cols: list[tuple[int, int, np.ndarray, np.ndarray]] = []
            for idx_p in acc_pos:
                m_c = int(part_idx[idx_p])
                if m_c in used_cols:
                    continue
                if not _can_add_lineages(raw_counts, _get_col_lineages(m_c), MAX_RAW_REUSE_TRACK):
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
                ok1 = bool(out_ok1[idx_p] != 0)
                ok05 = bool(out_ok05[idx_p] != 0)
                cand_cols.append((m_c, sgn_c, (fp1 / nm1) if ok1 else np.zeros(0), (fp05 / nm05) if ok05 else np.zeros(0)))
                if len(cand_cols) >= top_exact_m:
                    break
            if not cand_cols:
                return None

            base_faces = face_cache.get_many([(m_b, s_b) for m_b, s_b, _ in base_members])
            col_faces = face_cache.get_many([(m_c, sgn_c) for m_c, sgn_c, _, _ in cand_cols])
            base_ptrs = _make_ptr_array(base_faces)
            base_w_arr = np.asarray([w_b for _, _, w_b in base_members], dtype=np.float32)

            eval_faces, eval_w = [], []
            for fi in col_faces:
                eval_faces.append(fi); eval_w.append(1.0)
                eval_faces.append(fi); eval_w.append(0.5)
            k_fin = len(eval_faces)
            cand_ptrs = _make_ptr_array(eval_faces)
            cand_w_arr = np.asarray(eval_w, dtype=np.float32)
            min_fin_need = (len(base_members) + 1 + 1) // 2

            verif_ic10 = np.empty((k_fin, face_cache.n_sub), dtype=np.float32)
            verif_icc2 = np.empty((k_fin, face_cache.n_sub), dtype=np.float32)
            lib_sf.sf_eval_squad_candidates_dual_ptrs(
                base_ptrs, ptr_f32(base_w_arr), len(base_members),
                cand_ptrs, ptr_f32(cand_w_arr), min_fin_need,
                k_fin, face_cache.n_sub, ctx_tr["n_stocks"],
                ptr_i32(face_cache.sub_eval_idx), n_ev,
                ptr_u8(ev_mat), ptr_f32(q14_mat), ctx_tr["n_b10"], ctx_tr["n_c2"], 0,
                ptr_f32(ret_ord), ptr_f32(verif_ic10), ptr_f32(verif_icc2),
            )

            target_min_sc = cur_score * (1.0 + min_rel_gain)
            best_choice = None
            best_eff_sc = cur_score * (1.0 + min_rel_gain * 0.5)
            for ci_c, (m_c, sgn_c, ufp1, ufp05) in enumerate(cand_cols):
                sc1, ok1_sc, vic1 = _eval_verif_1d(verif_ic10[2 * ci_c])
                sc05, ok05_sc, vic05 = _eval_verif_1d(verif_ic10[2 * ci_c + 1])

                pass1 = (len(ufp1) > 0) and ok1_sc and (sc1 > target_min_sc)
                if pass1 and n_locked > 0 and _max_abs_ic_corr_vec_vs_mat(vic1, other_verif_ics) > 0.575:
                    pass1 = False
                pass05 = (len(ufp05) > 0) and ok05_sc and (sc05 > target_min_sc)
                if pass05 and n_locked > 0 and _max_abs_ic_corr_vec_vs_mat(vic05, other_verif_ics) > 0.575:
                    pass05 = False

                chosen_c = None
                if pass1 and pass05:
                    chosen_c = (0.5, sc05, ufp05, vic05) if (sc05 > sc1 * (1.0 + PREFER_EQ_REL)) else (1.0, sc1, ufp1, vic1)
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

        for g in range(n_init, total_cap):
            seed_picked = None
            for p_idx, (seed_cs_cap, seed_ic_cap, raw_cap_seed, seed_mean_cs_cap) in enumerate(seed_pass_specs):
                oi = pass_cursors[p_idx]
                while oi < len(order) and seed_picked is None:
                    b_end = min(len(order), oi + 256)
                    cand_ois = []
                    for k_oi in range(oi, b_end):
                        m_k = int(order[k_oi])
                        if m_k in used_cols:
                            continue
                        if not _can_add_lineages(raw_counts, _get_col_lineages(m_k), raw_cap_seed):
                            continue
                        cand_ois.append(k_oi)
                    if not cand_ois:
                        oi = b_end
                        continue
                    if g > 0:
                        uic_batch = seed_cand_uics[cand_ois]
                        max_uic_c = np.max(np.abs(uic_batch @ locked_proxy_uics[:g].T), axis=1)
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
                        sc0, _, _, ok0 = compute_pure_score_full_1d(vic0, ir_sqrt, obj_mode)
                        if not ok0 or sc0 <= 0.0:
                            used_cols.add(m)
                            continue
                        seed_picked = (m, sgn, sc0, ufp, vic0)
                        chosen_next_oi = k_oi + 1
                        break
                    oi = chosen_next_oi
                pass_cursors[p_idx] = oi
                if seed_picked is not None:
                    break
            if seed_picked is None:
                break

            m0, sgn0, cur_sc, cur_ufp, cur_vic = seed_picked
            sq_cur: list[tuple[int, int, float]] = [(m0, sgn0, 1.0)]
            used_cols.add(m0)
            for r in _get_col_lineages(m0):
                raw_counts[r] = raw_counts.get(r, 0) + 1

            for _step in range(MAX_SQUAD_LEN - 1):
                res = _search_best_addition(g, sq_cur, cur_sc, top_exact_m=20, min_rel_gain=MIN_REL_GAIN_ADD)
                if res is None:
                    break
                m_w, sgn_w, w_w, sc_w, ufp_w, vic_w = res
                sq_cur.append((m_w, sgn_w, w_w))
                used_cols.add(m_w)
                for r in _get_col_lineages(m_w):
                    raw_counts[r] = raw_counts.get(r, 0) + 1
                cur_sc, cur_ufp, cur_vic = sc_w, ufp_w, vic_w

            if len(sq_cur) >= 2:
                for pos in range(len(sq_cur)):
                    old_m, _, _ = sq_cur[pos]
                    old_lins = _get_col_lineages(old_m)
                    rem_members = sq_cur[:pos] + sq_cur[pos + 1 :]
                    for r in old_lins:
                        raw_counts[r] = max(0, raw_counts.get(r, 1) - 1)
                    used_cols.discard(old_m)
                    res = _search_best_addition(g, rem_members, cur_sc, top_exact_m=14, min_rel_gain=MIN_REL_GAIN_SWAP)
                    if res is not None:
                        m_w, sgn_w, w_w, sc_w, ufp_w, vic_w = res
                        sq_cur[pos] = (m_w, sgn_w, w_w)
                        used_cols.add(m_w)
                        for r in _get_col_lineages(m_w):
                            raw_counts[r] = raw_counts.get(r, 0) + 1
                        cur_sc, cur_ufp, cur_vic = sc_w, ufp_w, vic_w
                    else:
                        used_cols.add(old_m)
                        for r in old_lins:
                            raw_counts[r] = raw_counts.get(r, 0) + 1

            _, _, _, sq_ic_clean, ufp_final = _build_squad_ic_and_fp(sq_cur)
            locked_squads.append(sq_cur)
            locked_fps[g] = ufp_final if np.linalg.norm(ufp_final) > 1e-8 else cur_ufp
            locked_proxy_ics[g] = sq_ic_clean
            locked_proxy_uics[g] = _to_unit_ic_1d(sq_ic_clean)
            locked_verif_ics[g] = cur_vic

        return [(track_name, sq) for sq in locked_squads[n_init:]]

    def _eval_cand_pool_hybrid(cand_squads: list[list[tuple[int, int, float]]]):
        n_k = len(cand_squads)
        if n_k == 0:
            z0 = np.zeros((0, 0), dtype=np.float64)
            return np.zeros(0), np.zeros(0), z0, z0, z0
        t_len_tr = int(ctx_tr["t_len"])
        n_stocks = int(ctx_tr["n_stocks"])
        eff_indices = ctx_tr["eff_indices"]
        d_bt = len(eff_indices)
        all_t_tr = np.arange(t_len_tr, dtype=np.int32)
        raw_k = materialize_hybrid_squads(lib_sf, u16_bank, ctx_tr, cand_squads, n_raw, virt_defs, all_t_tr)

        def _run_st(style_q: np.ndarray, n_style: int, need_cs: bool):
            neu_k = np.empty((n_k, t_len_tr, n_stocks), dtype=np.float32)
            lib_sf.sf_neutralize_block(
                ptr_f32(raw_k), n_k, t_len_tr, n_stocks,
                ptr_u8(ctx_tr["tradable"]), ptr_f32(style_q), n_style, ptr_f32(neu_k),
            )
            cs_m = compute_cs_corr_matrix_exact(neu_k, ctx_tr["tradable"], n_k) if need_cs else None
            top_r = np.empty((n_k, d_bt), dtype=np.float64)
            bot_r = np.empty((n_k, d_bt), dtype=np.float64)
            mkt_r = np.empty((n_k, d_bt), dtype=np.float64)
            rat_r = np.empty((n_k, d_bt), dtype=np.float64)
            ic_no = np.empty((n_k, d_bt), dtype=np.float32)
            ic_dy = np.empty((n_k, d_bt), dtype=np.float32)
            lib_sf.sf_eval_tail_v4_exact_backtest(
                ptr_f32(neu_k), n_k, t_len_tr, n_stocks,
                ptr_f32(ctx_tr["ret_gap5"]), ptr_f32(ctx_tr["ret_sum_gap5"]), ptr_f32(ctx_tr["restrict"]),
                ptr_i32(eff_indices), d_bt, 5, 10,
                ptr_f64(top_r), ptr_f64(bot_r), ptr_f64(mkt_r), ptr_f64(rat_r),
                ptr_f32(ic_no), ptr_f32(ic_dy),
            )
            del neu_k, top_r, bot_r, mkt_r, rat_r
            ic_cmat, _ = pairwise_ic_corr_matrix_strict(ic_dy)
            return cs_m, np.abs(ic_cmat), ic_no

        cs10, abs_ic10, ic10_no = _run_st(ctx_tr["style_q_10_full"], ctx_tr["n_b10"], True)
        _, abs_icc2, _ = _run_st(ctx_tr["style_q_c2_full"], ctx_tr["n_c2"], False)
        del raw_k

        mu_arr = np.full(n_k, -1e9, dtype=np.float64)
        ir_arr = np.full(n_k, -1e9, dtype=np.float64)
        for i in range(n_k):
            fin = ic10_no[i][np.isfinite(ic10_no[i])].astype(np.float64)
            if len(fin) >= 20:
                mu = float(np.mean(fin))
                sd = max(float(np.std(fin, ddof=0)), 1e-6)
                mu_arr[i] = mu
                ir_arr[i] = float((mu / sd) * ir_sqrt)
        return mu_arr, ir_arr, np.abs(cs10), abs_ic10, abs_icc2

    def _arbitrate_pure(cands_meta, exact_scores, abs_cs, abs_ic10, abs_icc2):
        order_idx = np.argsort(-exact_scores)
        selected, sel_indices = [], []
        raw_counts: dict[int, int] = {}
        track_cnt = {"FixedCal": 0, "TurnEq": 0}
        used_idx, seen_sigs = set(), set()
        q_strict = eff_quota
        q_mid = min(k_final, max(q_strict, int(round(k_final * 0.67))))
        pass_specs = [
            (0.35, 0.17, 0.550, INTER_IC_CORR_HARD, q_strict, MAX_RAW_REUSE_FINAL),
            (INTER_MAX_CORR, INTER_MEAN_CORR, 0.575, INTER_IC_CORR_HARD, q_mid, MAX_RAW_REUSE_FINAL),
            (0.38, 0.19, INTER_IC_CORR_HARD, INTER_IC_CORR_HARD, k_final, MAX_RAW_REUSE_FINAL),
        ]
        for cs_cap, mean_cs_cap, ic_cap, c2_cap, quota_cap, raw_cap in pass_specs:
            for ci_np in order_idx:
                if len(selected) >= k_final:
                    break
                ci = int(ci_np)
                if ci in used_idx or float(exact_scores[ci]) <= 0.0:
                    continue
                trk, sq = cands_meta[ci]
                if track_cnt[trk] >= quota_cap:
                    continue
                sq_sig = frozenset((m_i, s_i) for m_i, s_i, _ in sq)
                if sq_sig in seen_sigs:
                    continue
                sq_lins = _get_squad_lineages(sq)
                if not _can_add_lineages(raw_counts, sq_lins, raw_cap):
                    continue
                if sel_indices:
                    cs_vec = abs_cs[ci, sel_indices]
                    if float(np.max(cs_vec)) > cs_cap:
                        continue
                    if len(sel_indices) >= 5 and float(np.mean(cs_vec)) > mean_cs_cap:
                        continue
                    if float(np.max(abs_ic10[ci, sel_indices])) > ic_cap:
                        continue
                    if float(np.max(abs_icc2[ci, sel_indices])) > c2_cap:
                        continue
                sel_indices.append(ci)
                selected.append((trk, sq))
                used_idx.add(ci)
                seen_sigs.add(sq_sig)
                track_cnt[trk] += 1
                for r in sq_lins:
                    raw_counts[r] = raw_counts.get(r, 0) + 1
            if len(selected) >= k_final:
                break
        return selected

    def _select_spears(spear_pool, mu_arr, ir_arr, abs_cs, abs_ic10, abs_icc2, k_max, mu_min, ir_min):
        if k_max <= 0 or not spear_pool:
            return []
        sc = np.where((mu_arr >= mu_min) & (ir_arr >= ir_min), mu_arr * (1.0 + 0.05 * np.minimum(ir_arr, 10.0)), -1e9)
        order = np.argsort(-sc)
        picked, sel_idx = [], []
        raw_counts: dict[int, int] = {}
        trk_cnt = {"FixedCal": 0, "TurnEq": 0}
        seen_sigs = set()
        max_per_trk = max(2, k_max - 1) if k_max >= 3 else k_max
        for ci_np in order:
            if len(picked) >= k_max:
                break
            ci = int(ci_np)
            if float(sc[ci]) <= 0.0:
                break
            trk, sq = spear_pool[ci]
            if trk_cnt[trk] >= max_per_trk:
                continue
            msig = frozenset((m_i, s_i) for m_i, s_i, _ in sq)
            if msig in seen_sigs:
                continue
            sq_lins = _get_squad_lineages(sq)
            if not _can_add_lineages(raw_counts, sq_lins, MAX_RAW_REUSE_FINAL):
                continue
            if sel_idx:
                if float(np.max(abs_cs[ci, sel_idx])) > 0.34:
                    continue
                if len(sel_idx) >= 5 and float(np.mean(abs_cs[ci, sel_idx])) > 0.165:
                    continue
                if float(np.max(abs_ic10[ci, sel_idx])) > 0.54:
                    continue
                if float(np.max(abs_icc2[ci, sel_idx])) > INTER_IC_CORR_HARD:
                    continue
            sel_idx.append(ci)
            picked.append((trk, sq))
            seen_sigs.add(msig)
            trk_cnt[trk] += 1
            for r in sq_lins:
                raw_counts[r] = raw_counts.get(r, 0) + 1
        return picked

    def _arbitrate_locked_spears_plus_core(spears, core_cands):
        k_sp = len(spears)
        combined = list(spears) + deduplicate_tagged_cands(core_cands)
        mu_all, ir_all, abs_cs, abs_ic10, abs_icc2 = _eval_cand_pool_hybrid([sq for _, sq in combined])
        selected, roles, sel_indices = [], [], []
        raw_counts: dict[int, int] = {}
        track_cnt = {"FixedCal": 0, "TurnEq": 0}
        used_idx, seen_sigs = set(), set()
        for ci in range(k_sp):
            trk, sq = combined[ci]
            sel_indices.append(ci); selected.append((trk, sq)); roles.append("Spearhead_HighIC")
            used_idx.add(ci); seen_sigs.add(frozenset((m_i, s_i) for m_i, s_i, _ in sq))
            track_cnt[trk] += 1
            for r in _get_squad_lineages(sq):
                raw_counts[r] = raw_counts.get(r, 0) + 1

        core_indices = np.arange(k_sp, len(combined), dtype=np.int32)
        core_scores = np.where(mu_all[core_indices] > 0.0, ir_all[core_indices], -1e9)
        order_core = core_indices[np.argsort(-core_scores)]
        q_strict = eff_quota
        q_mid = min(k_final, max(q_strict, int(round(k_final * 0.67))))
        pass_specs = [
            (0.35, 0.17, 0.550, INTER_IC_CORR_HARD, q_strict, MAX_RAW_REUSE_FINAL),
            (INTER_MAX_CORR, INTER_MEAN_CORR, 0.575, INTER_IC_CORR_HARD, q_mid, MAX_RAW_REUSE_FINAL),
            (0.38, 0.19, INTER_IC_CORR_HARD, INTER_IC_CORR_HARD, k_final, MAX_RAW_REUSE_FINAL),
        ]
        for cs_cap, mean_cs_cap, ic_cap, c2_cap, quota_cap, raw_cap in pass_specs:
            for ci_np in order_core:
                if len(selected) >= k_final:
                    break
                ci = int(ci_np)
                if ci in used_idx or float(ir_all[ci]) <= 0.0 or float(mu_all[ci]) <= 0.0:
                    continue
                trk, sq = combined[ci]
                if track_cnt[trk] >= quota_cap:
                    continue
                sq_sig = frozenset((m_i, s_i) for m_i, s_i, _ in sq)
                if sq_sig in seen_sigs:
                    continue
                sq_lins = _get_squad_lineages(sq)
                if not _can_add_lineages(raw_counts, sq_lins, raw_cap):
                    continue
                if sel_indices:
                    cs_vec = abs_cs[ci, sel_indices]
                    if float(np.max(cs_vec)) > cs_cap:
                        continue
                    if len(sel_indices) >= 5 and float(np.mean(cs_vec)) > mean_cs_cap:
                        continue
                    if float(np.max(abs_ic10[ci, sel_indices])) > ic_cap:
                        continue
                    if float(np.max(abs_icc2[ci, sel_indices])) > c2_cap:
                        continue
                sel_indices.append(ci); selected.append((trk, sq)); roles.append("Core_PureICIR")
                used_idx.add(ci); seen_sigs.add(sq_sig); track_cnt[trk] += 1
                for r in sq_lins:
                    raw_counts[r] = raw_counts.get(r, 0) + 1
            if len(selected) >= k_final:
                break
        return selected, roles

    try:
        v_icir = build_fullhist_objective_view(scan_ext, 5, objective_mode=0)
        v_ic = build_fullhist_objective_view(scan_ext, 5, objective_mode=1)
        v_bal = build_fullhist_objective_view(scan_ext, 5, objective_mode=2)

        cands_icir_fix = _assemble_track(v_icir, "FixedCal", K_TRACK_CANDS_CORE)
        cands_icir_trn = _assemble_track(v_icir, "TurnEq", K_TRACK_CANDS_CORE)
        cands_icir_all = cands_icir_fix + cands_icir_trn
        mu_ia, ir_ia, cs_ia, ic10_ia, icc2_ia = _eval_cand_pool_hybrid([sq for _, sq in cands_icir_all])
        sc_ia = np.where(mu_ia > 0.0, ir_ia, -1e9)
        sel_icir = _arbitrate_pure(cands_icir_all, sc_ia, cs_ia, ic10_ia, icc2_ia)

        mu_45, ir_45, _, _, _ = _eval_cand_pool_hybrid([sq for _, sq in sel_icir])
        p80_ic = float(np.percentile(mu_45, 80)) if len(mu_45) else 0.0
        med_ir = float(np.median(ir_45)) if len(ir_45) else 0.0
        ir_floor_sp = float(max(5.0, min(6.2, 0.70 * med_ir)))
        ic_thresh_ad = float(max(0.022, 1.15 * p80_ic))

        cands_bal_fix = _assemble_track(v_bal, "FixedCal", 18)
        cands_bal_trn = _assemble_track(v_bal, "TurnEq", 18)
        cands_pic_fix = _assemble_track(v_ic, "FixedCal", 18)
        cands_pic_trn = _assemble_track(v_ic, "TurnEq", 18)
        spear_pool = deduplicate_tagged_cands(cands_bal_fix + cands_bal_trn + cands_pic_fix + cands_pic_trn)
        mu_sp, ir_sp, cs_sp, ic10_sp, icc2_sp = _eval_cand_pool_hybrid([sq for _, sq in spear_pool])
        spears = _select_spears(spear_pool, mu_sp, ir_sp, cs_sp, ic10_sp, icc2_sp, k_max=8, mu_min=ic_thresh_ad, ir_min=ir_floor_sp)

        if len(spears) == 0:
            selected, roles = sel_icir, ["Core_PureICIR"] * len(sel_icir)
        else:
            pre_fix = [sq for trk, sq in spears if trk == "FixedCal"]
            pre_trn = [sq for trk, sq in spears if trk == "TurnEq"]
            core_fix = _assemble_track(v_icir, "FixedCal", 28, prelocked_squads=pre_fix)
            core_trn = _assemble_track(v_icir, "TurnEq", 28, prelocked_squads=pre_trn)
            selected, roles = _arbitrate_locked_spears_plus_core(spears, core_fix + core_trn + cands_icir_all)
    finally:
        del face_cache
        _trim_malloc()

    meta = {
        "scheme": scheme_name,
        "lineage_mode": lineage_mode,
        "n_virt_injected": n_virt,
        "n_squads": len(selected),
        "n_spearheads": sum(1 for r in roles if r == "Spearhead_HighIC"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    _hbs_log(f"[{scheme_name:22s} Stage2 选团完成] 45团就绪 (实选={len(selected)}, 尖刀={meta['n_spearheads']}, 注入虚拟={n_virt}, 耗时={meta['elapsed_sec']}s)")
    return selected, roles, meta


# ==============================================================================
# 4. 虚拟单因子录用审计 & 2022–2026 纯样本外完整验收
# ==============================================================================

@dataclass
class HBSVirtualConfig:
    """二阶段伴星升格虚拟单因子（均匀分块采样 + 穿透血缘）一键开关配置。"""

    enabled: bool = False
    lineage_mode: str = "lineage"       # "lineage"（定稿：穿透血缘计数） | "indep"（独立身份对照）
    cycle_len: int = 18                 # 固定 18 周循环
    smelt_in_cycle: int = 11            # 每 18 周前 11 周为熔炼段（~61%）
    purge_before_val: int = 1           # 第 12 周为前隔离缓冲带（1 周）
    val_in_cycle: int = 5               # 第 13~17 周为独立验证段（~28%），第 18 周为后隔离带
    track_cands_core: int = 64          # 开启 HBS 时轨内核心候选池规模（默认 64，防止小库在穿透<=3下缺团）
    run_alignment_selftest: bool = True # 强制运行 5 列 Rust 扫描核逐日对齐自检
    pin_mediocre_raws: bool = True      # Stage 1 后自动把存活虚拟单因子涉及的底层平凡因子锁定进 u16_bank
    allow_virtuals_in_b1_tracks: bool = True  # 允许虚拟单因子跨轨同时参与 DynTs / IndSW1 竞争（既可当队长也可当帮手）

    def to_dict(self) -> dict:
        return asdict(self)


def build_purged_uniform_masks_cfg(
    ctx_tr: dict,
    fp_tbl: dict,
    cfg: HBSVirtualConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """按 cfg 构造带隔离带的均匀分块交错采样掩码，保证熔炼块与验证块间隔 >= 1 周且指纹日绝不跨块泄露。"""
    n_g5 = int(ctx_tr["n_g5"])
    g5_sig_dates = ctx_tr["dates"][ctx_tr["g5_rows"]]
    g5_fut_dates = ctx_tr["dates"][ctx_tr["g5_fut_rows"]]

    cyc = int(cfg.cycle_len)
    sm_len = int(cfg.smelt_in_cycle)
    pg_pre = int(cfg.purge_before_val)
    va_len = int(cfg.val_in_cycle)
    assert sm_len + pg_pre + va_len < cyc, f"循环切分缺少后隔离带: {cfg}"

    idx = np.arange(n_g5, dtype=np.int32)
    pos_in_cyc = idx % cyc
    smelt_mask = pos_in_cyc < sm_len
    val_mask = (pos_in_cyc >= sm_len + pg_pre) & (pos_in_cyc < sm_len + pg_pre + va_len)
    purge_mask = ~(smelt_mask | val_mask)

    assert not np.any(smelt_mask & val_mask)
    sm_i = np.flatnonzero(smelt_mask)
    va_i = np.flatnonzero(val_mask)
    min_gap = int(np.min(np.abs(sm_i[:, None] - va_i[None, :])))
    assert min_gap >= 2, f"熔炼与验证隔离带不足: min_gap={min_gap}"

    fp_dates = fp_tbl["fp_dates"]
    fp_k = int(ctx_tr["fp_k_per_day"])
    smelt_ranges: list[tuple[int, int]] = []
    in_blk = False
    b_start = 0
    for p in range(n_g5):
        if smelt_mask[p] and not in_blk:
            b_start = p
            in_blk = True
        elif (not smelt_mask[p]) and in_blk:
            smelt_ranges.append((int(g5_sig_dates[b_start]), int(g5_fut_dates[p - 1])))
            in_blk = False
    if in_blk:
        smelt_ranges.append((int(g5_sig_dates[b_start]), int(g5_fut_dates[n_g5 - 1])))

    smelt_fp_slots = [
        fs for fs, fdt in enumerate(fp_dates)
        if any(lo <= int(fdt) <= hi for lo, hi in smelt_ranges)
    ]
    assert len(smelt_fp_slots) >= 8, f"熔炼块覆盖的指纹日过少: {len(smelt_fp_slots)}"
    smelt_fp_cols = np.concatenate([np.arange(s * fp_k, (s + 1) * fp_k, dtype=np.int32) for s in smelt_fp_slots])

    years = sorted(set(int(d) // 10000 for d in g5_sig_dates))
    per_year = {}
    for yr in years:
        ym = (g5_sig_dates // 10000) == yr
        per_year[str(yr)] = {
            "total_w": int(ym.sum()),
            "smelt_w": int((ym & smelt_mask).sum()),
            "val_w": int((ym & val_mask).sum()),
            "purge_w": int((ym & purge_mask).sum()),
        }

    info = {
        "cycle_spec": f"{cyc}周循环({sm_len}周熔炼+{pg_pre}周隔离+{va_len}周验证+{cyc - sm_len - pg_pre - va_len}周隔离)",
        "n_total_weeks": n_g5,
        "n_smelt_weeks": int(smelt_mask.sum()),
        "n_val_weeks": int(val_mask.sum()),
        "n_purge_weeks": int(purge_mask.sum()),
        "min_week_index_gap": min_gap,
        "n_smelt_fp_days": len(smelt_fp_slots),
        "n_total_fp_days": int(len(fp_dates)),
        "per_year_breakdown": per_year,
    }
    return smelt_mask, val_mask, smelt_fp_cols, info


def run_alignment_selftest_b0(
    lib_sf: ctypes.CDLL,
    u16_bank,
    ctx_ar: dict,
    fp_tbl: dict,
    ic10_b0: np.ndarray,
    icc2_b0: np.ndarray,
    fp_b0_i8: np.ndarray,
    fp_b0_sc: np.ndarray,
    res_b0_sc: np.ndarray,
    vd5_b0: np.ndarray,
    *,
    res_tol: float = 0.03,
) -> dict:
    """内置 5 列虚拟单因子核与 Rust 扫描核逐日对齐自检断言（确保稳定排序、零尺度偏移）。"""
    n_g5 = int(ctx_ar["n_g5"])
    ok_cols = np.flatnonzero((vd5_b0 >= int(0.85 * n_g5)) & (fp_b0_sc > 1e-7))
    assert len(ok_cols) >= 5, f"可用对齐校验列不足: {len(ok_cols)}"
    pick = np.linspace(0, len(ok_cols) - 1, 5, dtype=np.int64)
    test_cols = [int(ok_cols[p]) for p in pick]
    test_sq = [[(m, 1, 1.0)] for m in test_cols]

    ug5 = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_ar, test_sq, ctx_ar["g5_rows"], ctx_ar["win_len_turn"])
    ufp = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_ar, test_sq, fp_tbl["fp_rows"], ctx_ar["win_len_turn"])
    standardize_rank_rows_3d_inplace(ug5)
    standardize_rank_rows_3d_inplace(ufp)

    p_ic10, p_icc2, p_fpi8, p_fpsc, p_ressc, _ = compute_virt_scan_features_numba(
        ug5, ctx_ar["ev_g5"], ctx_ar["q14_g5"], ctx_ar["ret5_ord"],
        ufp, fp_tbl["ev_fp"], fp_tbl["q14_fp"], fp_tbl["ret1_fp_ord"], fp_tbl["fp_stock_2d"],
        int(ctx_ar["n_b10"]), int(ctx_ar["n_c2"]),
    )
    del ug5, ufp

    c10s, cc2s, cfps, drs = [], [], [], []
    for k_i, m_i in enumerate(test_cols):
        f10 = np.isfinite(p_ic10[k_i]) & np.isfinite(ic10_b0[m_i])
        fc2 = np.isfinite(p_icc2[k_i]) & np.isfinite(icc2_b0[m_i])
        c10s.append(float(np.corrcoef(p_ic10[k_i, f10], ic10_b0[m_i, f10])[0, 1]))
        cc2s.append(float(np.corrcoef(p_icc2[k_i, fc2], icc2_b0[m_i, fc2])[0, 1]))
        cfps.append(float(np.dot(
            p_fpi8[k_i].astype(np.float64) * float(p_fpsc[k_i]),
            fp_b0_i8[m_i].astype(np.float64) * float(fp_b0_sc[m_i]),
        )))
        drs.append(abs(float(p_ressc[k_i]) - float(res_b0_sc[m_i])))

    info = {
        "min_corr_ic10": round(min(c10s), 6),
        "min_corr_icc2": round(min(cc2s), 6),
        "min_cos_fp": round(min(cfps), 6),
        "max_abs_diff_res_sc": round(max(drs), 5),
    }
    assert info["min_corr_ic10"] > 0.998, f"虚拟单因子 IC10 与 Rust 对齐自检失败: {info}"
    assert info["min_corr_icc2"] > 0.998, f"虚拟单因子 ICc2 与 Rust 对齐自检失败: {info}"
    assert info["min_cos_fp"] > 0.995, f"虚拟单因子指纹与 Rust 对齐自检失败: {info}"
    assert info["max_abs_diff_res_sc"] < res_tol, f"虚拟单因子 res_sc 偏差过大: {info}"
    return info


class HBSLineageManager:
    """双块 93 面 + 虚拟单因子血缘管理器（兼容 Block 0 原生 / Block 0 虚拟 / Block 1 原生新 43 面）。

    列编号布局（n_raw_ext = n_raw + n_virt, m_b0_ext = n_raw_ext * 50）：
      - [0 .. n_raw*50 - 1]                     : 原生 Block 0（FixedCal / TurnEq 50 视角）
      - [n_raw*50 .. n_raw_ext*50 - 1]          : 虚拟单因子 Block 0（每个虚拟因子置于 slot 0）
      - [m_b0_ext .. m_b0_ext + n_raw*50 - 1]   : 原生 Block 1（28 DynTs + 15 IndSW1，共 43 有效视角）
      - [m_b0_ext + n_raw*50 .. 2*m_b0_ext - 1] : 对齐空占位（无效）
    """

    def __init__(
        self,
        n_raw: int,
        virt_defs: list[dict],
        lineage_mode: str = "lineage",
    ):
        assert lineage_mode in ("lineage", "indep"), f"未知 lineage_mode: {lineage_mode}"
        self.n_raw = int(n_raw)
        self.virt_defs = list(virt_defs)
        self.n_virt = len(self.virt_defs)
        self.n_raw_ext = self.n_raw + self.n_virt
        self.m_b0_ext = self.n_raw_ext * 50
        self.m_tot_ext = 2 * self.m_b0_ext
        self.lineage_mode = str(lineage_mode)

        self.virt_lineages: list[tuple[int, ...]] = []
        self.raw_to_virt_ext_r: dict[int, list[int]] = {}
        self.underlying_raw_set: set[int] = set()

        for vi, vd in enumerate(self.virt_defs):
            raw_lin = tuple(sorted(set(int(r) for r in vd["raw_lineage"])))
            self.underlying_raw_set.update(raw_lin)
            lin = raw_lin if self.lineage_mode == "lineage" else (self.n_raw + vi,)
            self.virt_lineages.append(lin)
            for r in lin:
                self.raw_to_virt_ext_r.setdefault(r, []).append(self.n_raw + vi)

    def orig_ext_raw(self, m: int) -> int:
        return (int(m) // 50) % self.n_raw_ext

    def is_virtual_col(self, m: int) -> bool:
        mi = int(m)
        return (mi < self.m_b0_ext) and ((mi // 50) >= self.n_raw)

    def virt_idx_of_col(self, m: int) -> int:
        return (int(m) // 50) - self.n_raw

    def get_col_lineages(self, m: int) -> tuple[int, ...]:
        r_ext = self.orig_ext_raw(m)
        if r_ext < self.n_raw:
            return (r_ext,)
        return self.virt_lineages[r_ext - self.n_raw]

    def get_squad_lineages(self, sq: list[tuple[int, int, float]]) -> list[int]:
        out: list[int] = []
        for m, _, _ in sq:
            out.extend(self.get_col_lineages(m))
        return out

    def can_add_lineages(self, raw_counts: dict[int, int], lins: list[int] | tuple[int, ...], cap: int) -> bool:
        if len(lins) == 1:
            return raw_counts.get(lins[0], 0) + 1 <= cap
        tmp: dict[int, int] = {}
        for r in lins:
            tmp[r] = tmp.get(r, 0) + 1
        return all(raw_counts.get(r, 0) + c <= cap for r, c in tmp.items())

    def can_add_col(self, raw_counts: dict[int, int], m: int, cap: int) -> bool:
        return self.can_add_lineages(raw_counts, self.get_col_lineages(m), cap)

    def intersects_blocked(self, m: int, blocked_base: set[int]) -> bool:
        for r in self.get_col_lineages(m):
            if r in blocked_base:
                return True
        return False

    def add_col_counts(self, raw_counts: dict[int, int], m: int, delta: int) -> None:
        for r in self.get_col_lineages(m):
            nv = raw_counts.get(r, 0) + delta
            raw_counts[r] = nv if nv > 0 else 0

    def expand_blocked_raws_v2(self, blocked_base_raws: set[int]) -> np.ndarray | None:
        """零改动适配 Rust 帮手扫描核：同时封锁 Block 0 (x) 与 Block 1 (x + n_raw_ext)，以及全部关联虚拟伪编号。"""
        if not blocked_base_raws:
            return None
        ext_set = set(blocked_base_raws)
        if self.lineage_mode == "lineage":
            for r in blocked_base_raws:
                for vr in self.raw_to_virt_ext_r.get(r, ()):
                    ext_set.add(vr)
        blocked_both: list[int] = []
        for x in ext_set:
            blocked_both.append(x)
            blocked_both.append(x + self.n_raw_ext)
        return np.ascontiguousarray(np.asarray(sorted(blocked_both), dtype=np.int32))

    def decode_col_id_v2_hbs(
        self,
        m: int,
        raw_names: list[str],
        sgn: int,
        weight: float,
        new_slots_43: list[str],
    ) -> dict:
        """解码 Block 0 原生 / Block 0 虚拟伴星 / Block 1 新 43 面，输出完整人类可读配方字典。"""
        mi = int(m)
        if mi < self.n_raw * 50:
            d = decode_col_id(mi, raw_names, sgn, weight)
            d["block"] = 0
            d["is_virtual"] = False
            d["weight"] = float(np.float32(weight))
            return d
        if mi < self.m_b0_ext:
            vi = (mi // 50) - self.n_raw
            vd = self.virt_defs[vi]
            sub_members = [decode_col_id(int(mm), raw_names, int(ms), float(mw)) for mm, ms, mw in vd["members"]]
            sub_formula = " + ".join(
                f"{'+' if int(sb['sign']) > 0 else '-'}{sb['derived_name']}" for sb in sub_members
            )
            return {
                "block": 0,
                "is_virtual": True,
                "col_id": mi,
                "raw_idx": self.n_raw + vi,
                "raw_name": vd["virt_name"],
                "virt_idx": int(vi),
                "vtype": str(vd["vtype"]),
                "n_body": int(vd["n_body"]),
                "raw_lineage": [int(r) for r in vd["raw_lineage"]],
                "var_id": 9,
                "slot_id": 0,
                "sign": int(sgn),
                "weight": float(np.float32(weight)),
                "win_family": f"HBS_{vd['vtype']}",
                "derived_name": f"{vd['virt_name']}[{sub_formula}]",
                "sub_members": sub_members,
            }
        m_off = mi - self.m_b0_ext
        r_idx = m_off // 50
        fid = m_off % 50
        slot_nm = new_slots_43[fid]
        rnm = raw_names[r_idx]
        return {
            "block": 1,
            "is_virtual": False,
            "col_id": mi,
            "raw_idx": int(r_idx),
            "raw_name": rnm,
            "var_id": 2 if fid < 28 else 3,
            "slot_id": int(fid),
            "sign": int(sgn),
            "weight": float(np.float32(weight)),
            "win_family": "DynTs" if fid < 28 else "IndSW1",
            "derived_name": f"{rnm}_{slot_nm}",
        }

    def audit_virtual_adoption_v2(
        self,
        tagged_squads: list[tuple[str, list[tuple[int, int, float]]]],
        raw_names: list[str],
        new_slots_43: list[str],
        roles: list[str] | None = None,
    ) -> tuple[dict, list[dict]]:
        """2-块 93 面全兼容版虚拟单因子录用与血缘审计器（绝不混淆虚拟 Block 0 与原生 Block 1）。"""
        n_sq = len(tagged_squads)
        n_pure_native = 0
        n_virt_captain = 0
        n_native_cap_virt_help = 0
        n_virt_cap_and_virt_help = 0
        n_virt_slots_total = 0
        n_total_slots = 0
        vtype_counts = {"V_Diff2": 0, "V_NegIC2": 0, "V_LowIC2": 0, "V_Body34": 0}
        vtype_cap_counts = {"V_Diff2": 0, "V_NegIC2": 0, "V_LowIC2": 0, "V_Body34": 0}
        vtype_help_counts = {"V_Diff2": 0, "V_NegIC2": 0, "V_LowIC2": 0, "V_Body34": 0}
        used_virt_ids: set[int] = set()
        underlying_raw_counts: dict[int, int] = {}
        underlying_per_sq: list[int] = []
        n_coexist_squads = 0
        squad_rows: list[dict] = []

        for si, (trk, sq) in enumerate(tagged_squads):
            n_total_slots += len(sq)
            cap_is_virt = self.is_virtual_col(sq[0][0])
            help_virt_cnt = sum(1 for m, _, _ in sq[1:] if self.is_virtual_col(m))
            n_virt_slots_total += (1 if cap_is_virt else 0) + help_virt_cnt
            if cap_is_virt:
                n_virt_captain += 1
                if help_virt_cnt > 0:
                    n_virt_cap_and_virt_help += 1
            elif help_virt_cnt > 0:
                n_native_cap_virt_help += 1
            else:
                n_pure_native += 1

            sq_raw_direct: set[int] = set()
            sq_raw_from_virt: set[int] = set()
            sq_all_raws: list[int] = []
            parts: list[str] = []

            for pos, (m, s, w) in enumerate(sq):
                if self.is_virtual_col(m):
                    vi = self.virt_idx_of_col(m)
                    vd = self.virt_defs[vi]
                    vt = str(vd["vtype"])
                    used_virt_ids.add(vi)
                    vtype_counts[vt] = vtype_counts.get(vt, 0) + 1
                    if pos == 0:
                        vtype_cap_counts[vt] = vtype_cap_counts.get(vt, 0) + 1
                    else:
                        vtype_help_counts[vt] = vtype_help_counts.get(vt, 0) + 1
                    for rr in vd["raw_lineage"]:
                        sq_raw_from_virt.add(int(rr))
                        sq_all_raws.append(int(rr))
                    sub_s = " ".join(
                        f"{'+' if ms > 0 else '-'}{raw_names[int(mm) // 50]}[f{int(mm) % 50}]"
                        for mm, ms, _ in vd["members"]
                    )
                    parts.append(f"{'+' if s > 0 else '-'}{w:.2f}*{vd['virt_name']}({sub_s})")
                elif m < self.n_raw * 50:
                    r0 = int(m) // 50
                    sq_raw_direct.add(r0)
                    sq_all_raws.append(r0)
                    parts.append(f"{'+' if s > 0 else '-'}{w:.2f}*{raw_names[r0]}[f{int(m) % 50}]")
                else:
                    m_off = int(m) - self.m_b0_ext
                    r0 = m_off // 50
                    fid = m_off % 50
                    sq_raw_direct.add(r0)
                    sq_all_raws.append(r0)
                    parts.append(f"{'+' if s > 0 else '-'}{w:.2f}*{raw_names[r0]}[{new_slots_43[fid]}]")

            overlap = len(sq_raw_direct & sq_raw_from_virt) > 0
            if overlap:
                n_coexist_squads += 1
            uniq_sq_raws = set(sq_all_raws)
            underlying_per_sq.append(len(uniq_sq_raws))
            for rr in uniq_sq_raws:
                underlying_raw_counts[rr] = underlying_raw_counts.get(rr, 0) + 1

            squad_rows.append({
                "团号": si + 1,
                "角色": roles[si] if roles is not None else "V2_Squad",
                "轨道": trk,
                "结构分类": (
                    "虚拟队长+虚拟帮手" if (cap_is_virt and help_virt_cnt > 0)
                    else ("虚拟队长+原生帮手" if cap_is_virt
                          else ("原生队长+虚拟帮手" if help_virt_cnt > 0 else "纯原生团"))
                ),
                "槽位数": len(sq),
                "虚拟槽位数": (1 if cap_is_virt else 0) + help_virt_cnt,
                "底层不重复原始因子数": len(uniq_sq_raws),
                "含v与r同团共存": overlap,
                "配方": "  +  ".join(parts),
            })

        audit = {
            "lineage_mode": self.lineage_mode,
            "n_virt_pool": self.n_virt,
            "n_squads": n_sq,
            "n_pure_native_squads": n_pure_native,
            "n_any_virt_squads": n_sq - n_pure_native,
            "n_virt_captain_squads": n_virt_captain,
            "n_native_cap_virt_helper_squads": n_native_cap_virt_help,
            "n_virt_cap_and_virt_helper_squads": n_virt_cap_and_virt_help,
            "total_slots": n_total_slots,
            "virt_slots": n_virt_slots_total,
            "virt_slot_pct": round(n_virt_slots_total * 100.0 / max(n_total_slots, 1), 1),
            "unique_virt_used": len(used_virt_ids),
            "vtype_total": vtype_counts,
            "vtype_as_captain": vtype_cap_counts,
            "vtype_as_helper": vtype_help_counts,
            "avg_slots_per_squad": round(n_total_slots / max(n_sq, 1), 2),
            "avg_underlying_raws_per_squad": round(float(np.mean(underlying_per_sq)), 2) if underlying_per_sq else 0.0,
            "max_underlying_raws_in_one_squad": int(max(underlying_per_sq)) if underlying_per_sq else 0,
            "unique_underlying_raws": len(underlying_raw_counts),
            "max_underlying_raw_reuse": int(max(underlying_raw_counts.values())) if underlying_raw_counts else 0,
            "n_squads_v_and_member_coexist": n_coexist_squads,
        }
        return audit, squad_rows


class VirtualAwareHybridFaceProvider:
    """无缝支持「Block 0 原生 + Block 0 虚拟单因子 + Block 1 新 43 面」及可选 AsymBot16 的高速物化器。

    对外接口与 StreamingHybridFaceProvider 100% 一致（asym_bot16 / with_asym / materialize_col_keys），
    可零改动透传给 HybridVerifFaceCache、eval_pool_grand_stats_gap、materialize_squads_full 与 A3 漏斗模块。
    """

    def __init__(
        self,
        base_provider,
        lib_sf: ctypes.CDLL,
        ctx_for_mat: dict,
        lineage_mgr: HBSLineageManager,
        virt_u_g5: np.ndarray | None = None,
        virt_g5_rows: np.ndarray | None = None,
        asym_bot16: bool = False,
    ):
        self.base_provider = base_provider
        self.u16_bank = base_provider.u16_bank
        self.lib_v2 = getattr(base_provider, 'lib_v2', lib_sf)
        self.lib_sf = lib_sf
        self.ind_mat = base_provider.ind_mat
        self.ctx_for_mat = ctx_for_mat
        self.lineage_mgr = lineage_mgr
        self.n_raw = lineage_mgr.n_raw
        self.n_raw_ext = lineage_mgr.n_raw_ext
        self.m_b0_native = self.n_raw * 50
        self.m_b0_ext = lineage_mgr.m_b0_ext
        self.n_stocks = base_provider.n_stocks
        self.t_len = base_provider.t_len
        self.virt_u_g5 = virt_u_g5
        self.virt_g5_rows = np.ascontiguousarray(virt_g5_rows, dtype=np.int32) if virt_g5_rows is not None else None
        self.asym_bot16 = bool(asym_bot16)

    def with_asym(self, asym_bot16: bool) -> "VirtualAwareHybridFaceProvider":
        return VirtualAwareHybridFaceProvider(
            self.base_provider,
            self.lib_sf,
            self.ctx_for_mat,
            self.lineage_mgr,
            virt_u_g5=self.virt_u_g5,
            virt_g5_rows=self.virt_g5_rows,
            asym_bot16=asym_bot16,
        )

    def materialize_col_keys(
        self,
        keys: list[tuple[int, int]],
        sub_raw_rows: np.ndarray,
        win_len_turn: np.ndarray,
    ) -> np.ndarray:
        l_cnt = len(keys)
        n_sub = len(sub_raw_rows)
        out = np.empty((l_cnt, n_sub, self.n_stocks), dtype=np.float32)
        if l_cnt == 0 or n_sub == 0:
            return out

        sub_i32 = np.ascontiguousarray(sub_raw_rows, dtype=np.int32)
        old_pos, old_specs, old_raws = [], [], []
        new_pos, new_specs, new_raws = [], [], []
        virt_pos: list[int] = []
        virt_keys: list[tuple[int, int]] = []

        for i, (m, sgn) in enumerate(keys):
            mi = int(m)
            si = int(sgn)
            if mi < self.m_b0_native:
                r_idx = mi // 50
                rem = mi % 50
                old_pos.append(i)
                old_raws.append(r_idx)
                old_specs.append((r_idx, rem // 25, rem % 25, si))
            elif mi < self.m_b0_ext:
                vi = (mi // 50) - self.n_raw
                virt_pos.append(i)
                virt_keys.append((vi, si))
            else:
                m_off = mi - self.m_b0_ext
                r_idx = m_off // 50
                fid = m_off % 50
                new_pos.append(i)
                new_raws.append(r_idx)
                new_specs.append((r_idx, fid, si))

        # 1) 批量物化原生 Block 0 & Block 1
        if old_raws or new_raws:
            slot_map = self.u16_bank.ensure_raw_ids(old_raws + new_raws)
            if old_pos:
                sp_old = np.ascontiguousarray(
                    np.asarray([(slot_map[r], v, sl, sg) for r, v, sl, sg in old_specs], dtype=np.int32)
                )
                u_old = np.empty((len(old_pos), n_sub, self.n_stocks), dtype=np.float32)
                self.u16_bank.lib_sf.sf_materialize_faces_u16(
                    ptr_u16(self.u16_bank.raw_slab), ptr_u16(self.u16_bank.fold_slab),
                    self.u16_bank.max_raw, self.t_len, self.n_stocks,
                    ptr_u8(win_len_turn), 0, ptr_i32(sub_i32), n_sub,
                    None, 0, None, None, 0, None,
                    ptr_i32(sp_old), len(old_pos), ptr_f32(u_old),
                )
                if self.asym_bot16:
                    self.lib_sf.sf_v2_apply_asym_bot16_inplace(
                        ptr_f32(u_old), len(old_pos) * n_sub, self.n_stocks
                    )
                for j, dst_i in enumerate(old_pos):
                    out[dst_i] = u_old[j]
                del u_old

            if new_pos:
                sp_new = np.ascontiguousarray(
                    np.asarray([(slot_map[r], fid, sg) for r, fid, sg in new_specs], dtype=np.int32)
                )
                u_new = np.empty((len(new_pos), n_sub, self.n_stocks), dtype=np.float32)
                rc = self.lib_sf.sf_v2_materialize_new43_faces(
                    ptr_u16(self.u16_bank.raw_slab), ptr_u16(self.u16_bank.fold_slab),
                    self.u16_bank.max_raw, self.t_len, self.n_stocks,
                    ptr_i8(self.ind_mat), ptr_u8(win_len_turn),
                    ptr_i32(sub_i32), n_sub, ptr_i32(sp_new), len(new_pos),
                    1 if self.asym_bot16 else 0, ptr_f32(u_new),
                )
                if rc != 0:
                    raise RuntimeError(f"VirtualAware sb_materialize_new43_faces failed rc={rc}")
                for j, dst_i in enumerate(new_pos):
                    out[dst_i] = u_new[j]
                del u_new

        # 2) 物化虚拟单因子（命中 g5 缓存零计算；其余时间轴动态合成 + 确定性秩标准化 + 可选 AsymBot16）
        if virt_pos:
            hit_g5_cache = (
                self.virt_u_g5 is not None
                and self.virt_g5_rows is not None
                and len(sub_i32) == len(self.virt_g5_rows)
                and bool(np.array_equal(sub_i32, self.virt_g5_rows))
            )
            if hit_g5_cache:
                for dst_i, (vi, si) in zip(virt_pos, virt_keys):
                    arr = self.virt_u_g5[vi] if si > 0 else (-self.virt_u_g5[vi])
                    if self.asym_bot16:
                        buf = np.ascontiguousarray(arr, dtype=np.float32)
                        self.lib_sf.sf_v2_apply_asym_bot16_inplace(ptr_f32(buf), n_sub, self.n_stocks)
                        out[dst_i] = buf
                    else:
                        out[dst_i] = arr
            else:
                uniq_vis: list[int] = []
                vi_to_loc: dict[int, int] = {}
                for vi, _ in virt_keys:
                    if vi not in vi_to_loc:
                        vi_to_loc[vi] = len(uniq_vis)
                        uniq_vis.append(vi)
                v_sq_list = [self.lineage_mgr.virt_defs[vi]["members"] for vi in uniq_vis]
                v_mats = materialize_b0_squads_rows(
                    self.lib_sf, self.u16_bank, self.ctx_for_mat, v_sq_list, sub_i32, win_len_turn
                )
                standardize_rank_rows_3d_inplace(v_mats)
                for dst_i, (vi, si) in zip(virt_pos, virt_keys):
                    arr = v_mats[vi_to_loc[vi]]
                    buf = np.ascontiguousarray(arr if si > 0 else (-arr), dtype=np.float32)
                    if self.asym_bot16:
                        self.lib_sf.sf_v2_apply_asym_bot16_inplace(ptr_f32(buf), n_sub, self.n_stocks)
                    out[dst_i] = buf
                del v_mats

        return out


def prepare_hbs_virtuals_for_v2(
    tag: str,
    lib_sf: ctypes.CDLL,
    u16_bank,
    provider_linear,
    ctx_full: dict,
    ctx_ar: dict,
    ic_b10: np.ndarray,
    ic_c2: np.ndarray,
    fp_i8: np.ndarray,
    fp_sc: np.ndarray,
    res_sc: np.ndarray,
    vdays: np.ndarray,
    n_raw: int,
    raw_names: list[str],
    cfg: HBSVirtualConfig,
    *,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """在当前训练/筛选窗口 ctx_ar 上完成 Stage 1 伴星熔炼、验证、尺度对齐、平凡因子内存锁定与双块 93 面扩展。"""
    t0 = time.perf_counter()
    m_b0 = int(n_raw) * 50
    m_tot_in, n_g5 = ic_b10.shape
    assert m_tot_in == 2 * m_b0, f"期望双块 93 面布局 m_tot={2 * m_b0}，实得 {m_tot_in}"
    d_fp = int(fp_i8.shape[1])

    global _ACTIVE_LOG_FN
    _prev_log_fn = _ACTIVE_LOG_FN
    _ACTIVE_LOG_FN = log_fn
    def _lg(msg: str) -> None:
        _hbs_log(msg)

    try:
        return _prepare_hbs_virtuals_for_v2_body(
            tag=tag, lib_sf=lib_sf, u16_bank=u16_bank, provider_linear=provider_linear,
            ctx_full=ctx_full, ctx_ar=ctx_ar,
            ic_b10=ic_b10, ic_c2=ic_c2, fp_i8=fp_i8, fp_sc=fp_sc, res_sc=res_sc, vdays=vdays,
            n_raw=n_raw, raw_names=raw_names, cfg=cfg, t0=t0, m_b0=m_b0, m_tot_in=m_tot_in,
            n_g5=n_g5, d_fp=d_fp, _lg=_lg,
        )
    finally:
        _ACTIVE_LOG_FN = _prev_log_fn


def _prepare_hbs_virtuals_for_v2_body(
    *,
    tag: str,
    lib_sf: ctypes.CDLL,
    u16_bank,
    provider_linear,
    ctx_full: dict,
    ctx_ar: dict,
    ic_b10: np.ndarray,
    ic_c2: np.ndarray,
    fp_i8: np.ndarray,
    fp_sc: np.ndarray,
    res_sc: np.ndarray,
    vdays: np.ndarray,
    n_raw: int,
    raw_names: list[str],
    cfg: HBSVirtualConfig,
    t0: float,
    m_b0: int,
    m_tot_in: int,
    n_g5: int,
    d_fp: int,
    _lg: Callable[[str], None],
) -> dict:

    # 1) 提取当前窗口指纹日表，并在 Block 0 上运行 5 列 Rust 对齐自检（避坑要点 1）
    fp_tbl = extract_fp_day_tables(ctx_ar)
    align_info = None
    if cfg.run_alignment_selftest:
        align_info = run_alignment_selftest_b0(
            lib_sf, u16_bank, ctx_ar, fp_tbl,
            ic_b10[:m_b0], ic_c2[:m_b0], fp_i8[:m_b0], fp_sc[:m_b0], res_sc[:m_b0], vdays[:m_b0],
        )
        _lg(f"  [{tag} | HBS对齐自检通过] {align_info}")

    # 2) 构建 18 周带隔离带均匀分块采样掩码（11 熔炼 + 1 隔离 + 5 验证 + 1 隔离）
    smelt_mask, val_mask, smelt_fp_cols, unif_info = build_purged_uniform_masks_cfg(ctx_ar, fp_tbl, cfg)
    _lg(
        f"  [{tag} | HBS均匀采样] {unif_info['cycle_spec']} | "
        f"熔炼={unif_info['n_smelt_weeks']}周 验证={unif_info['n_val_weeks']}周 隔离={unif_info['n_purge_weeks']}周 "
        f"熔炼指纹日={unif_info['n_smelt_fp_days']}/{unif_info['n_total_fp_days']}"
    )

    # 3) Stage 1：严格在原生 Block 0 的平凡因子池（剔除前 15% 强单因子）上熔炼 4 类伴星 + 独立验证段过滤
    mode_tag = f"V2HBS_{tag.replace('/', '_')}"
    virt_defs, virt_u_g5, stage1_audit = smelt_virtual_single_factors(
        mode_tag, lib_sf, u16_bank, ctx_ar, fp_tbl,
        ic_b10[:m_b0], ic_c2[:m_b0], fp_i8[:m_b0], fp_sc[:m_b0], vdays[:m_b0],
        n_raw, raw_names, smelt_mask, smelt_fp_cols, val_mask,
    )
    n_virt = len(virt_defs)

    # 若极端情况下没有虚拟单因子存活，优雅退回原生 V2
    if n_virt == 0:
        _lg(f"  [{tag} | HBS警告] Stage 1 独立校验后存活虚拟单因子为 0，自动退回原生 V2 空间")
        return {
            "n_virt": 0,
            "n_raw_ext": n_raw,
            "m_tot_ext": m_tot_in,
            "lineage_mgr": None,
            "provider_linear_ext": provider_linear,
            "track_masks_ext": None,
            "ic_b10_ext": ic_b10,
            "ic_c2_ext": ic_c2,
            "fp_i8_ext": fp_i8,
            "fp_sc_ext": fp_sc,
            "res_sc_ext": res_sc,
            "vdays_ext": vdays,
            "pinned_raws": [],
            "stage1_audit": {
                "config": cfg.to_dict(),
                "alignment_selftest": align_info,
                "uniform_split_info": unif_info,
                "smelt_audit": stage1_audit,
            },
        }

    # 4) 避坑要点 3：立刻把存活虚拟单因子涉及的约 150~220 个底层平凡原始因子一次性预加载并锁定进 u16_bank！
    lineage_mgr = HBSLineageManager(n_raw=n_raw, virt_defs=virt_defs, lineage_mode=cfg.lineage_mode)
    pinned_raws = sorted(lineage_mgr.underlying_raw_set)
    pin_info = {"pinned_cnt": 0}
    if cfg.pin_mediocre_raws and hasattr(u16_bank, "pin_raw_ids"):
        pin_info = u16_bank.pin_raw_ids(pinned_raws, chunk_load=512)
        _lg(
            f"  [{tag} | HBS底层平凡因子内存锁定] 锁定 {pin_info['pinned_cnt']} 个底层原始因子 "
            f"(新补读={pin_info.get('newly_loaded', 0)}, 占内存~{pin_info.get('pin_gb', 0.0):.1f} GB, "
            f"耗时={pin_info.get('elapsed_sec', 0.0):.1f}s)"
        )

    # 5) 避坑要点 2：计算所有存活虚拟单因子在完整样本内上的精确周度 10B/C2 IC、32k 指纹与残差尺度
    v_sq = [vd["members"] for vd in virt_defs]
    u_v_fp = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_ar, v_sq, fp_tbl["fp_rows"], ctx_ar["win_len_turn"])
    standardize_rank_rows_3d_inplace(u_v_fp)
    v_ic10, v_icc2, v_fpi8, v_fpsc, v_ressc, v_vd5 = compute_virt_scan_features_numba(
        virt_u_g5, ctx_ar["ev_g5"], ctx_ar["q14_g5"], ctx_ar["ret5_ord"],
        u_v_fp, fp_tbl["ev_fp"], fp_tbl["q14_fp"], fp_tbl["ret1_fp_ord"], fp_tbl["fp_stock_2d"],
        int(ctx_ar["n_b10"]), int(ctx_ar["n_c2"]),
    )
    del u_v_fp

    _, _, v_ir10_tr = _vec_stats_2d(v_ic10)
    _, _, v_irc2_tr = _vec_stats_2d(v_icc2)
    for vi, vd in enumerate(virt_defs):
        vd["tr_full_ir10"] = round(float(abs(v_ir10_tr[vi])), 3)
        vd["tr_full_irc2"] = round(float(abs(v_irc2_tr[vi])), 3)
    stage1_audit["virt_tr_stats"] = {
        "n_virt": n_virt,
        "mean_tr_ir10": round(float(np.mean(np.abs(v_ir10_tr))), 3),
        "max_tr_ir10": round(float(np.max(np.abs(v_ir10_tr))), 3),
        "p90_tr_ir10": round(float(np.percentile(np.abs(v_ir10_tr), 90)), 3),
        "mean_tr_irc2": round(float(np.mean(np.abs(v_irc2_tr))), 3),
    }

    # 6) 构造双块 93 面无缝扩展矩阵：(2 * n_raw_ext * 50, ...)
    #    Block 0 = [原生 n_raw*50 | 虚拟 n_virt*50 (slot 0 有效)]
    #    Block 1 = [原生 n_raw*50 (43 新面) | 虚拟对齐空占位 n_virt*50]
    n_raw_ext = lineage_mgr.n_raw_ext
    m_b0_ext = lineage_mgr.m_b0_ext
    m_tot_ext = lineage_mgr.m_tot_ext

    ic10_ext = np.full((m_tot_ext, n_g5), np.nan, dtype=np.float32)
    icc2_ext = np.full((m_tot_ext, n_g5), np.nan, dtype=np.float32)
    fp_i8_ext = np.zeros((m_tot_ext, d_fp), dtype=np.int8)
    fp_sc_ext = np.zeros(m_tot_ext, dtype=np.float32)
    res_sc_ext = np.zeros(m_tot_ext, dtype=np.float32)
    vd5_ext = np.zeros(m_tot_ext, dtype=np.uint16)

    # 原生 Block 0 -> [0 .. m_b0)
    ic10_ext[:m_b0] = ic_b10[:m_b0]
    icc2_ext[:m_b0] = ic_c2[:m_b0]
    fp_i8_ext[:m_b0] = fp_i8[:m_b0]
    fp_sc_ext[:m_b0] = fp_sc[:m_b0]
    res_sc_ext[:m_b0] = res_sc[:m_b0]
    vd5_ext[:m_b0] = vdays[:m_b0]

    # 虚拟单因子 -> Block 0 slot 0: [(n_raw + vi) * 50]
    for vi in range(n_virt):
        c_v = (n_raw + vi) * 50
        ic10_ext[c_v] = v_ic10[vi]
        icc2_ext[c_v] = v_icc2[vi]
        fp_i8_ext[c_v] = v_fpi8[vi]
        fp_sc_ext[c_v] = v_fpsc[vi]
        res_sc_ext[c_v] = v_ressc[vi]
        vd5_ext[c_v] = v_vd5[vi]

    # 原生 Block 1 -> [m_b0_ext .. m_b0_ext + m_b0)
    ic10_ext[m_b0_ext : m_b0_ext + m_b0] = ic_b10[m_b0 : 2 * m_b0]
    icc2_ext[m_b0_ext : m_b0_ext + m_b0] = ic_c2[m_b0 : 2 * m_b0]
    fp_i8_ext[m_b0_ext : m_b0_ext + m_b0] = fp_i8[m_b0 : 2 * m_b0]
    fp_sc_ext[m_b0_ext : m_b0_ext + m_b0] = fp_sc[m_b0 : 2 * m_b0]
    res_sc_ext[m_b0_ext : m_b0_ext + m_b0] = res_sc[m_b0 : 2 * m_b0]
    vd5_ext[m_b0_ext : m_b0_ext + m_b0] = vdays[m_b0 : 2 * m_b0]

    # 7) 构造扩展 4 轨掩码
    idx_all = np.arange(m_tot_ext, dtype=np.int64)
    is_b0 = idx_all < m_b0_ext
    b0_slot = (idx_all % 50) % 25
    is_b1 = ~is_b0
    b1_slot = idx_all % 50
    is_virt_col = is_b0 & ((idx_all // 50) >= n_raw) & ((idx_all % 50) == 0)
    is_native_b1 = is_b1 & (((idx_all - m_b0_ext) // 50) < n_raw)

    track_masks_ext = {
        "FixedCal": is_b0 & (b0_slot < 13),
        "TurnEq": is_b0 & ((b0_slot == 0) | (b0_slot >= 13)),
        "IndSW1": (is_native_b1 & (b1_slot >= 28) & (b1_slot < 43)) | (is_virt_col if cfg.allow_virtuals_in_b1_tracks else False),
        "DynTs": (is_native_b1 & (b1_slot < 28)) | (is_virt_col if cfg.allow_virtuals_in_b1_tracks else False),
    }

    provider_ext = VirtualAwareHybridFaceProvider(
        provider_linear, lib_sf, ctx_full, lineage_mgr,
        virt_u_g5=virt_u_g5, virt_g5_rows=ctx_ar["g5_rows"], asym_bot16=False,
    )

    _lg(
        f"  [{tag} | HBS Stage1->V2 注入就绪] 存活虚拟单因子={n_virt} (IR10均值={stage1_audit['virt_tr_stats']['mean_tr_ir10']:.3f}, "
        f"最高={stage1_audit['virt_tr_stats']['max_tr_ir10']:.3f}) | n_raw_ext={n_raw_ext:,}, "
        f"lineage={cfg.lineage_mode}, 4轨共享={cfg.allow_virtuals_in_b1_tracks}, 总耗时={time.perf_counter()-t0:.1f}s"
    )
    return {
        "n_virt": n_virt,
        "n_raw_ext": n_raw_ext,
        "m_tot_ext": m_tot_ext,
        "lineage_mgr": lineage_mgr,
        "provider_linear_ext": provider_ext,
        "track_masks_ext": track_masks_ext,
        "ic_b10_ext": ic10_ext,
        "ic_c2_ext": icc2_ext,
        "fp_i8_ext": fp_i8_ext,
        "fp_sc_ext": fp_sc_ext,
        "res_sc_ext": res_sc_ext,
        "vdays_ext": vd5_ext,
        "pinned_raws": pinned_raws,
        "stage1_audit": {
            "config": cfg.to_dict(),
            "alignment_selftest": align_info,
            "uniform_split_info": unif_info,
            "smelt_audit": stage1_audit,
            "pin_info": pin_info,
            "total_prepare_sec": round(time.perf_counter() - t0, 1),
        },
    }


def prepare_hbs_virtuals_for_b0(
    tag: str,
    lib_sf: ctypes.CDLL,
    u16_bank,
    ctx_ar: dict,
    ic_b10_b0: np.ndarray,
    ic_c2_b0: np.ndarray,
    fp_i8_b0: np.ndarray,
    fp_sc_b0: np.ndarray,
    res_sc_b0: np.ndarray,
    vdays_b0: np.ndarray,
    n_raw: int,
    raw_names: list[str],
    cfg: HBSVirtualConfig,
    *,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """在原版 50 视角黑旋风空间（super_v2=False, super_hbs_experimental=True）上执行 Stage 1 熔炼与 50-face 扩展。"""
    global _ACTIVE_LOG_FN
    prev_log = _ACTIVE_LOG_FN
    _ACTIVE_LOG_FN = log_fn
    t0 = time.perf_counter()
    try:
        m_b0 = int(n_raw) * 50
        n_g5 = int(ic_b10_b0.shape[1])
        d_fp = int(fp_i8_b0.shape[1])

        fp_tbl = extract_fp_day_tables(ctx_ar)
        align_info = None
        if cfg.run_alignment_selftest:
            align_info = run_alignment_selftest_b0(
                lib_sf, u16_bank, ctx_ar, fp_tbl,
                ic_b10_b0[:m_b0], ic_c2_b0[:m_b0], fp_i8_b0[:m_b0], fp_sc_b0[:m_b0], res_sc_b0[:m_b0], vdays_b0[:m_b0],
            )
            _hbs_log(f"  [{tag} | HBS对齐自检通过] {align_info}")

        smelt_mask, val_mask, smelt_fp_cols, unif_info = build_purged_uniform_masks_cfg(ctx_ar, fp_tbl, cfg)
        mode_tag = f"B0HBS_{tag.replace('/', '_')}"
        virt_defs, virt_u_g5, stage1_audit = smelt_virtual_single_factors(
            mode_tag, lib_sf, u16_bank, ctx_ar, fp_tbl,
            ic_b10_b0[:m_b0], ic_c2_b0[:m_b0], fp_i8_b0[:m_b0], fp_sc_b0[:m_b0], vdays_b0[:m_b0],
            n_raw, raw_names, smelt_mask, smelt_fp_cols, val_mask,
        )
        n_virt = len(virt_defs)
        if n_virt == 0:
            return {
                "n_virt": 0,
                "n_raw_ext": n_raw,
                "lineage_mgr": None,
                "virt_defs": [],
                "virt_u_g5": None,
                "ic_b10_ext": ic_b10_b0[:m_b0],
                "ic_c2_ext": ic_c2_b0[:m_b0],
                "fp_i8_ext": fp_i8_b0[:m_b0],
                "fp_sc_ext": fp_sc_b0[:m_b0],
                "res_sc_ext": res_sc_b0[:m_b0],
                "vdays_ext": vdays_b0[:m_b0],
                "stage1_audit": {
                    "config": cfg.to_dict(),
                    "alignment_selftest": align_info,
                    "uniform_split_info": unif_info,
                    "smelt_audit": stage1_audit,
                },
            }

        lineage_mgr = HBSLineageManager(n_raw=n_raw, virt_defs=virt_defs, lineage_mode=cfg.lineage_mode)
        pin_info = {"pinned_cnt": 0}
        if cfg.pin_mediocre_raws and hasattr(u16_bank, "pin_raw_ids"):
            pin_info = u16_bank.pin_raw_ids(sorted(lineage_mgr.underlying_raw_set), chunk_load=512)
            _hbs_log(f"  [{tag} | HBS底层平凡因子内存锁定] 锁定 {pin_info['pinned_cnt']} 个底层原始因子")

        v_sq = [vd["members"] for vd in virt_defs]
        u_v_fp = materialize_b0_squads_rows(lib_sf, u16_bank, ctx_ar, v_sq, fp_tbl["fp_rows"], ctx_ar["win_len_turn"])
        standardize_rank_rows_3d_inplace(u_v_fp)
        v_ic10, v_icc2, v_fpi8, v_fpsc, v_ressc, v_vd5 = compute_virt_scan_features_numba(
            virt_u_g5, ctx_ar["ev_g5"], ctx_ar["q14_g5"], ctx_ar["ret5_ord"],
            u_v_fp, fp_tbl["ev_fp"], fp_tbl["q14_fp"], fp_tbl["ret1_fp_ord"], fp_tbl["fp_stock_2d"],
            int(ctx_ar["n_b10"]), int(ctx_ar["n_c2"]),
        )
        del u_v_fp

        n_raw_ext = n_raw + n_virt
        m_ext = n_raw_ext * 50
        ic10_ext = np.full((m_ext, n_g5), np.nan, dtype=np.float32)
        icc2_ext = np.full((m_ext, n_g5), np.nan, dtype=np.float32)
        fp_i8_ext = np.zeros((m_ext, d_fp), dtype=np.int8)
        fp_sc_ext = np.zeros(m_ext, dtype=np.float32)
        res_sc_ext = np.zeros(m_ext, dtype=np.float32)
        vd5_ext = np.zeros(m_ext, dtype=np.uint16)

        ic10_ext[:m_b0] = ic_b10_b0[:m_b0]
        icc2_ext[:m_b0] = ic_c2_b0[:m_b0]
        fp_i8_ext[:m_b0] = fp_i8_b0[:m_b0]
        fp_sc_ext[:m_b0] = fp_sc_b0[:m_b0]
        res_sc_ext[:m_b0] = res_sc_b0[:m_b0]
        vd5_ext[:m_b0] = vdays_b0[:m_b0]

        for vi in range(n_virt):
            c_v = (n_raw + vi) * 50
            ic10_ext[c_v] = v_ic10[vi]
            icc2_ext[c_v] = v_icc2[vi]
            fp_i8_ext[c_v] = v_fpi8[vi]
            fp_sc_ext[c_v] = v_fpsc[vi]
            res_sc_ext[c_v] = v_ressc[vi]
            vd5_ext[c_v] = v_vd5[vi]

        return {
            "n_virt": n_virt,
            "n_raw_ext": n_raw_ext,
            "lineage_mgr": lineage_mgr,
            "virt_defs": virt_defs,
            "virt_u_g5": virt_u_g5,
            "ic_b10_ext": ic10_ext,
            "ic_c2_ext": icc2_ext,
            "fp_i8_ext": fp_i8_ext,
            "fp_sc_ext": fp_sc_ext,
            "res_sc_ext": res_sc_ext,
            "vdays_ext": vd5_ext,
            "stage1_audit": {
                "config": cfg.to_dict(),
                "alignment_selftest": align_info,
                "uniform_split_info": unif_info,
                "smelt_audit": stage1_audit,
                "pin_info": pin_info,
                "total_prepare_sec": round(time.perf_counter() - t0, 1),
            },
        }
    finally:
        _ACTIVE_LOG_FN = prev_log
