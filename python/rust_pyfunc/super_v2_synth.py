"""黑旋风极简 V2（super_v2）单团与 45 合一大因子纯 Python/NumPy 合成工具。

供示例脚本与离线复现直接调用（无需依赖本机因子库或 design_whatever）：
  - prepare_super_v2_aux(freeturnover, industry, tradable) -> aux
  - build_squad_factor(formula, base_inputs, ..., aux=aux) -> pd.DataFrame
  - build_combo_factor(squad_tables) -> pd.DataFrame
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

SQRT_12 = float(np.sqrt(12.0))

BLOCK0_SLOTS = (
    "smooth_1",
    "mean_smooth_5", "max_smooth_5", "min_smooth_5", "std_smooth_5",
    "mean_smooth_10", "max_smooth_10", "min_smooth_10", "std_smooth_10",
    "mean_smooth_20", "max_smooth_20", "min_smooth_20", "std_smooth_20",
    "tceq_mean_15pct", "tceq_max_15pct", "tceq_min_15pct", "tceq_std_15pct",
    "tceq_mean_30pct", "tceq_max_30pct", "tceq_min_30pct", "tceq_std_30pct",
    "tceq_mean_60pct", "tceq_max_60pct", "tceq_min_60pct", "tceq_std_60pct",
)

DYNTS_SLOTS = (
    "diff_1_5", "diff_1_20", "diff_5_20", "diff_5_40", "diff_tceq_15_60",
    "ewma_hl2", "ewma_hl5", "ewma_hl12", "ewma_hl25", "ewma_diff_3_15",
    "ts_rank_10", "ts_rank_20", "ts_rank_40", "ts_zscore_20", "ts_zscore_tceq60",
    "ts_slope_10", "ts_slope_20", "ts_accel_20", "ts_abs_chg_10",
    "upper_relu_5", "lower_relu_5", "upper_relu_20", "lower_relu_20", "skew_pos_20",
    "fold_ewma_hl12", "fold_ewma_hl25", "fold_diff_5_20", "fold_ts_zscore_20",
)

INDSW1_SLOTS = (
    "ind_smooth_1", "ind_ma_5", "ind_ma_10", "ind_ma_20",
    "ind_max_20", "ind_min_20", "ind_std_20", "ind_ewma_hl12", "ind_diff_5_20",
    "ind_tceq_mean_15", "ind_tceq_mean_30", "ind_tceq_mean_60",
    "ind_fold_smooth_1", "ind_fold_ma_10", "ind_fold_ma_20",
)

_ALL_SUFFIXES = sorted(
    [f"_fold_{s}" for s in BLOCK0_SLOTS]
    + [f"_{s}" for s in BLOCK0_SLOTS]
    + [f"_{s}" for s in DYNTS_SLOTS]
    + [f"_{s}" for s in INDSW1_SLOTS],
    key=len,
    reverse=True,
)


def parse_squad_formula(formula: str, base_names=None):
    """解析极简 V2 因子团公式，返回 [(base_name, op_name, sign, weight), ...]。"""
    terms = re.findall(r"([+-])\s*([0-9]+(?:\.[0-9]+)?)\s*[×*]\s*([^\s+]+)", formula)
    if not terms:
        raise ValueError(f"无法解析因子团公式: {formula}")
    known = sorted(set(base_names), key=len, reverse=True) if base_names else None
    parsed = []
    for sgn_s, w_s, derived in terms:
        sign = 1 if sgn_s == "+" else -1
        weight = float(w_s)
        base_nm = op_nm = None
        if known is not None:
            for bn in known:
                if derived.startswith(bn + "_"):
                    base_nm = bn
                    op_nm = derived[len(bn) + 1:]
                    break
        if base_nm is None:
            for suf in _ALL_SUFFIXES:
                if derived.endswith(suf):
                    base_nm = derived[:-len(suf)]
                    op_nm = suf[1:]
                    break
        if base_nm is None or op_nm is None:
            raise ValueError(f"无法从 {derived} 拆分 base 因子名与算子名")
        parsed.append((base_nm, op_nm, sign, weight))
    return parsed


def _rank_1d_avg(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    edges = np.flatnonzero(np.concatenate(([True], sv[1:] != sv[:-1], [True])))
    starts = edges[:-1]
    ends = edges[1:]
    avg_rks = 0.5 * (starts + 1 + ends)
    out[order] = np.repeat(avg_rks, ends - starts)
    return out


def _cs_rank_avg(mat_f32: np.ndarray, min_cnt: int = 10):
    arr = np.asarray(mat_f32, dtype=np.float32)
    t_len, n_s = arr.shape
    rk = np.full((t_len, n_s), np.nan, dtype=np.float64)
    cnt = np.zeros(t_len, dtype=np.int32)
    for t in range(t_len):
        row = arr[t]
        ok = np.isfinite(row)
        c = int(ok.sum())
        cnt[t] = c
        if c >= min_cnt:
            rk[t, ok] = _rank_1d_avg(row[ok])
    return rk, cnt


def _raw_ranks(raw_f32: np.ndarray):
    arr = np.asarray(raw_f32, dtype=np.float32)
    raw_rk, raw_cnt = _cs_rank_avg(arr, min_cnt=10)
    raw_pct64 = (raw_rk - 0.5) / np.maximum(raw_cnt[:, None], 1)
    return raw_rk.astype(np.float32), raw_pct64, raw_pct64.astype(np.float32)


def _fold_ranks(raw_f32: np.ndarray):
    arr = np.asarray(raw_f32, dtype=np.float32)
    fin = np.isfinite(arr)
    cnt = fin.sum(axis=1)
    mean_f32 = np.full(arr.shape[0], np.nan, dtype=np.float32)
    ok_d = cnt >= 10
    if np.any(ok_d):
        mean_f32[ok_d] = (
            np.sum(np.where(fin[ok_d], arr[ok_d], 0.0), axis=1, dtype=np.float64) / cnt[ok_d]
        ).astype(np.float32)
    fold_arr = np.where(fin & ok_d[:, None], np.abs(arr - mean_f32[:, None]), np.nan).astype(np.float32)
    fold_rk, fold_cnt = _cs_rank_avg(fold_arr, min_cnt=10)
    fold_pct64 = (fold_rk - 0.5) / np.maximum(fold_cnt[:, None], 1)
    return fold_rk.astype(np.float32), fold_pct64, fold_pct64.astype(np.float32)


def _build_turnover_win_lens(fturn: np.ndarray):
    ft = np.asarray(fturn, dtype=np.float32)
    t_len, n_s = ft.shape
    out = np.empty((3, t_len, n_s), dtype=np.uint8)
    thetas = (np.float32(15.0), np.float32(30.0), np.float32(60.0))
    ft_pos = np.where(np.isfinite(ft) & (ft > 0.0), ft, np.float32(0.0)).astype(np.float32)
    for t in range(t_len):
        max_k = min(t + 1, 40)
        acc = np.zeros(n_s, dtype=np.float32)
        chosen = np.full((3, n_s), max_k, dtype=np.int32)
        done = np.zeros((3, n_s), dtype=bool)
        for k in range(max_k):
            acc = (acc + ft_pos[t - k]).astype(np.float32)
            clamped = min(max(k + 1, 2), max_k)
            for h, th in enumerate(thetas):
                hit = (~done[h]) & (acc >= th)
                if np.any(hit):
                    chosen[h, hit] = clamped
                    done[h, hit] = True
            if done.all():
                break
        out[:, t, :] = chosen.astype(np.uint8)
    return out


def _roll_fixed(mat: np.ndarray, w: int, min_p: int, stat: str):
    df = pd.DataFrame(np.asarray(mat, dtype=np.float64))
    r = df.rolling(w, min_periods=min_p)
    if stat == "mean":
        res = r.mean()
    elif stat == "max":
        res = r.max()
    elif stat == "min":
        res = r.min()
    elif stat == "std":
        res = r.std(ddof=1)
    else:
        raise ValueError(stat)
    return res.to_numpy(dtype=np.float32)


def _roll_tceq(mat: np.ndarray, win_2d: np.ndarray, stat: str):
    arr = np.asarray(mat, dtype=np.float64)
    t_len, n_s = arr.shape
    out = np.full((t_len, n_s), np.nan, dtype=np.float32)
    for t in range(t_len):
        max_lag = min(t + 1, 40)
        w_row = win_2d[t]
        cnt = np.zeros(n_s, dtype=np.int32)
        s1 = np.zeros(n_s, dtype=np.float64)
        s2 = np.zeros(n_s, dtype=np.float64) if stat == "std" else None
        mx = np.full(n_s, -np.inf, dtype=np.float64) if stat == "max" else None
        mn = np.full(n_s, np.inf, dtype=np.float64) if stat == "min" else None
        for lag in range(max_lag):
            v = arr[t - lag]
            ok = np.isfinite(v) & (lag < w_row)
            if not np.any(ok):
                continue
            cnt[ok] += 1
            if stat in ("mean", "std"):
                vf = v[ok]
                s1[ok] += vf
                if stat == "std":
                    s2[ok] += vf * vf
            elif stat == "max":
                mx[ok] = np.maximum(mx[ok], v[ok])
            elif stat == "min":
                mn[ok] = np.minimum(mn[ok], v[ok])
        min_p = np.maximum(w_row.astype(np.int32) // 2, 2)
        valid = cnt >= min_p
        if stat == "mean":
            out[t, valid] = (s1[valid] / cnt[valid]).astype(np.float32)
        elif stat == "std":
            valid &= cnt > 1
            vv = (s2[valid] - s1[valid] * s1[valid] / cnt[valid]) / (cnt[valid] - 1)
            out[t, valid] = np.sqrt(np.maximum(vv, 0.0)).astype(np.float32)
        elif stat == "max":
            out[t, valid] = mx[valid].astype(np.float32)
        elif stat == "min":
            out[t, valid] = mn[valid].astype(np.float32)
    return out


def _ewma_hl(x: np.ndarray, hl: float):
    arr = np.asarray(x, dtype=np.float32)
    t_len, n_s = arr.shape
    alpha = 1.0 - 0.5 ** (1.0 / hl)
    ew = np.zeros(n_s, dtype=np.float32)
    seen = np.zeros(n_s, dtype=np.int32)
    last_t = np.full(n_s, -100, dtype=np.int32)
    out = np.full((t_len, n_s), np.nan, dtype=np.float32)
    for t in range(t_len):
        xv = arr[t]
        ok = np.isfinite(xv)
        if np.any(ok):
            first = ok & (seen == 0)
            later = ok & (seen > 0)
            if np.any(first):
                ew[first] = xv[first]
            if np.any(later):
                ew[later] = (
                    alpha * xv[later].astype(np.float64) + (1.0 - alpha) * ew[later].astype(np.float64)
                ).astype(np.float32)
            last_t[ok] = t
            seen[ok] += 1
        emit = ((t - last_t) < 5) & (seen >= 3)
        out[t, emit] = ew[emit]
    return out


def _ts_rank(x: np.ndarray, win: int, min_p: int):
    arr = np.asarray(x, dtype=np.float32)
    t_len, n_s = arr.shape
    out = np.full((t_len, n_s), np.nan, dtype=np.float32)
    for t in range(t_len):
        x0 = arr[t]
        x0_ok = np.isfinite(x0)
        sub = arr[max(0, t - win + 1):t + 1]
        fin = np.isfinite(sub)
        cnt = fin.sum(axis=0)
        lt = (fin & (sub < x0[None, :])).sum(axis=0)
        eq = (fin & (sub == x0[None, :])).sum(axis=0)
        ok = x0_ok & (cnt >= min_p)
        out[t, ok] = ((lt[ok] + 0.5 * eq[ok]) / cnt[ok]).astype(np.float32)
    return out


def _ts_slope(x: np.ndarray, win: int, min_p: int):
    arr = np.asarray(x, dtype=np.float32)
    t_len, n_s = arr.shape
    out = np.full((t_len, n_s), np.nan, dtype=np.float32)
    for t in range(t_len):
        sub = arr[max(0, t - win + 1):t + 1]
        k = sub.shape[0]
        tau = np.arange(-(k - 1), 1, dtype=np.float64)[:, None]
        fin = np.isfinite(sub)
        cnt = fin.sum(axis=0)
        vf = np.where(fin, sub.astype(np.float64), 0.0)
        s_y = vf.sum(axis=0)
        s_t = np.where(fin, tau, 0.0).sum(axis=0)
        s_t2 = np.where(fin, tau * tau, 0.0).sum(axis=0)
        s_ty = (tau * vf).sum(axis=0)
        cf = np.maximum(cnt, 1).astype(np.float64)
        den = s_t2 - s_t * s_t / cf
        ok = (cnt >= min_p) & (den > 1e-9)
        out[t, ok] = ((s_ty[ok] - s_t[ok] * s_y[ok] / cf[ok]) / den[ok]).astype(np.float32)
    return out


def _ts_abs_chg_10(x: np.ndarray):
    arr = np.asarray(x, dtype=np.float32)
    t_len, n_s = arr.shape
    achg = np.full((t_len, n_s), np.nan, dtype=np.float32)
    prev = np.full(n_s, np.nan, dtype=np.float32)
    for t in range(t_len):
        xv = arr[t]
        ok = np.isfinite(xv)
        both = ok & np.isfinite(prev)
        achg[t, both] = np.abs(xv[both].astype(np.float64) - prev[both].astype(np.float64)).astype(np.float32)
        prev[ok] = xv[ok]
    return _roll_fixed(achg, 10, 4, "mean")


def _ind_pct_and_fold(raw_rk: np.ndarray, ind_0_30: np.ndarray):
    t_len, n_s = raw_rk.shape
    pct = np.full((t_len, n_s), np.nan, dtype=np.float32)
    fld = np.full((t_len, n_s), np.nan, dtype=np.float32)
    for t in range(t_len):
        r_row = raw_rk[t]
        i_row = ind_0_30[t]
        valid = np.isfinite(r_row) & (i_row >= 0) & (i_row < 31)
        if int(valid.sum()) < 50:
            continue
        v_idx = np.flatnonzero(valid)
        v_ind = i_row[v_idx]
        v_val = r_row[v_idx]
        for k in range(31):
            sel = np.flatnonzero(v_ind == k)
            seg_n = len(sel)
            if seg_n < 8:
                continue
            rk = _rank_1d_avg(v_val[sel])
            p = ((rk - 0.5) / seg_n).astype(np.float32)
            cols = v_idx[sel]
            pct[t, cols] = p
            fld[t, cols] = (np.abs(p.astype(np.float64) - 0.5) * 2.0).astype(np.float32)
    return pct, fld


def _standardize_rank_and_asym(face: np.ndarray, sign: int):
    rk, cnt = _cs_rank_avg(face, min_cnt=12)
    u = np.full(face.shape, np.nan, dtype=np.float32)
    ok_d = cnt >= 12
    if np.any(ok_d):
        u[ok_d] = (((rk[ok_d] - 0.5) / cnt[ok_d, None] - 0.5) * (sign * SQRT_12)).astype(np.float32)

    out = u.copy()
    for t in range(u.shape[0]):
        row = u[t]
        ok = np.isfinite(row)
        c = int(ok.sum())
        if c < 12:
            continue
        rv = row[ok].astype(np.float64)
        v = rv.copy()
        neg = rv < 0.0
        if np.any(neg):
            v[neg] = -((-rv[neg]) ** 1.6)
        mu = float(np.mean(v))
        var = float(np.mean(v * v) - mu * mu)
        if var <= 1e-12:
            continue
        out[t, ok] = ((v - mu) / np.sqrt(var)).astype(np.float32)
    return out


def _build_turn3_buckets(fturn: np.ndarray, tradable: np.ndarray):
    t_len, n_s = fturn.shape
    ft20 = _roll_fixed(fturn, 20, 5, "mean")
    trad = np.asarray(tradable, dtype=np.uint8) != 0
    bkt = np.full((t_len, n_s), -1, dtype=np.int8)
    for t in range(t_len):
        idxs = np.flatnonzero(trad[t] & np.isfinite(ft20[t]))
        cnt = len(idxs)
        if cnt < 90:
            continue
        order = np.argsort(ft20[t, idxs], kind="mergesort")
        b = np.minimum((np.arange(cnt) * 3) // cnt, 2).astype(np.int8)
        bkt[t, idxs[order]] = b
    return bkt


def _apply_turn3_b50(squad_mat: np.ndarray, bkt: np.ndarray, tradable: np.ndarray):
    t_len, n_s = squad_mat.shape
    trad = np.asarray(tradable, dtype=np.uint8) != 0
    out = np.full((t_len, n_s), np.nan, dtype=np.float32)
    arr = np.asarray(squad_mat, dtype=np.float32)
    for t in range(t_len):
        row = arr[t]
        ok = trad[t] & np.isfinite(row)
        g_cnt = int(ok.sum())
        if g_cnt < 30:
            continue
        gr = np.full(n_s, np.nan, dtype=np.float32)
        g_rk = _rank_1d_avg(row[ok])
        gr[ok] = ((g_rk / g_cnt - 0.5) * SQRT_12).astype(np.float32)

        sr = np.full(n_s, np.nan, dtype=np.float32)
        for b in range(3):
            bm = ok & (bkt[t] == b)
            b_cnt = int(bm.sum())
            if b_cnt < 10:
                continue
            b_rk = _rank_1d_avg(row[bm])
            sr[bm] = ((b_rk / b_cnt - 0.5) * SQRT_12).astype(np.float32)

        out[t] = np.where(np.isfinite(gr), np.where(np.isfinite(sr), 0.5 * gr + 0.5 * sr, gr), np.nan).astype(np.float32)
    return out


def prepare_super_v2_aux(freeturnover: pd.DataFrame, industry: pd.DataFrame, tradable: pd.DataFrame) -> dict:
    """一次性预计算极简 V2 共享日频辅助状态（动态换手窗、申万一级行业编码、Turn3B50 换手三桶）。"""
    dates, stocks = freeturnover.index, freeturnover.columns
    fturn_arr = freeturnover.to_numpy(dtype=np.float32)
    ind_raw = industry.reindex(index=dates, columns=stocks).to_numpy(dtype=np.float64)
    ind_0_30 = np.full(ind_raw.shape, -1, dtype=np.int8)
    ok_ind = np.isfinite(ind_raw) & (ind_raw >= 1.0) & (ind_raw <= 31.0)
    ind_0_30[ok_ind] = np.rint(ind_raw[ok_ind]).astype(np.int8) - np.int8(1)
    trad_arr = tradable.reindex(index=dates, columns=stocks).fillna(0).to_numpy(dtype=np.uint8)
    return {
        "dates": dates,
        "stocks": stocks,
        "win_turn": _build_turnover_win_lens(fturn_arr),
        "ind_0_30": ind_0_30,
        "tradable": trad_arr,
        "bkt_t3": _build_turn3_buckets(fturn_arr, trad_arr),
    }


def compute_super_v2_face(raw_f32: np.ndarray, op_name: str, win_turn: np.ndarray, ind_0_30: np.ndarray) -> np.ndarray:
    """按极简 V2 93 面口径计算单个衍生面（Block 0 原值/折叠 50 面 + Block 1 DynTs 28 面 + IndSW1 15 面）。"""
    is_fold = op_name.startswith("fold_") and op_name[5:] in BLOCK0_SLOTS
    b0_op = op_name[5:] if is_fold else op_name
    if b0_op in BLOCK0_SLOTS:
        rk_src, pct_src64, _ = _fold_ranks(raw_f32) if is_fold else _raw_ranks(raw_f32)
        if b0_op == "smooth_1":
            return rk_src
        m = re.match(r"^(mean|max|min|std)_smooth_(5|10|20)$", b0_op)
        if m:
            w = int(m.group(2))
            min_p = {5: 2, 10: 5, 20: 10}[w]
            return _roll_fixed(rk_src, w, min_p, m.group(1))
        m = re.match(r"^tceq_(mean|max|min|std)_(15|30|60)pct$", b0_op)
        if m:
            h = {15: 0, 30: 1, 60: 2}[int(m.group(2))]
            return _roll_tceq(pct_src64, win_turn[h], m.group(1))

    if op_name in ("fold_ewma_hl12", "fold_ewma_hl25", "fold_diff_5_20", "fold_ts_zscore_20"):
        _, _, fold_pct = _fold_ranks(raw_f32)
        if op_name == "fold_ewma_hl12":
            return _ewma_hl(fold_pct, 12.0)
        if op_name == "fold_ewma_hl25":
            return _ewma_hl(fold_pct, 25.0)
        if op_name == "fold_diff_5_20":
            return (_roll_fixed(fold_pct, 5, 2, "mean") - _roll_fixed(fold_pct, 20, 10, "mean")).astype(np.float32)
        ma = _roll_fixed(fold_pct, 20, 10, "mean")
        sd = _roll_fixed(fold_pct, 20, 10, "std")
        return ((fold_pct - ma) / (sd + 0.05)).astype(np.float32)

    raw_rk, _, raw_pct = _raw_ranks(raw_f32)

    if op_name == "diff_1_5":
        return (raw_pct - _roll_fixed(raw_pct, 5, 2, "mean")).astype(np.float32)
    if op_name == "diff_1_20":
        return (raw_pct - _roll_fixed(raw_pct, 20, 10, "mean")).astype(np.float32)
    if op_name == "diff_5_20":
        return (_roll_fixed(raw_pct, 5, 2, "mean") - _roll_fixed(raw_pct, 20, 10, "mean")).astype(np.float32)
    if op_name == "diff_5_40":
        return (_roll_fixed(raw_pct, 5, 2, "mean") - _roll_fixed(raw_pct, 40, 20, "mean")).astype(np.float32)
    if op_name == "diff_tceq_15_60":
        return (_roll_tceq(raw_pct, win_turn[0], "mean") - _roll_tceq(raw_pct, win_turn[2], "mean")).astype(np.float32)
    if op_name in ("ewma_hl2", "ewma_hl5", "ewma_hl12", "ewma_hl25"):
        return _ewma_hl(raw_pct, float(op_name.split("hl")[1]))
    if op_name == "ewma_diff_3_15":
        return (_ewma_hl(raw_pct, 3.0) - _ewma_hl(raw_pct, 15.0)).astype(np.float32)
    if op_name in ("ts_rank_10", "ts_rank_20", "ts_rank_40"):
        w = int(op_name.split("_")[-1])
        return _ts_rank(raw_pct, w, w // 2)
    if op_name == "ts_zscore_20":
        ma = _roll_fixed(raw_pct, 20, 10, "mean")
        sd = _roll_fixed(raw_pct, 20, 10, "std")
        return ((raw_pct - ma) / (sd + 0.05)).astype(np.float32)
    if op_name == "ts_zscore_tceq60":
        ma = _roll_tceq(raw_pct, win_turn[2], "mean")
        sd = _roll_tceq(raw_pct, win_turn[2], "std")
        return ((raw_pct - ma) / (sd + 0.05)).astype(np.float32)
    if op_name in ("ts_slope_10", "ts_slope_20"):
        w = int(op_name.split("_")[-1])
        return _ts_slope(raw_pct, w, w // 2)
    if op_name == "ts_accel_20":
        return (_roll_fixed(raw_pct, 5, 2, "mean") - 2.0 * _roll_fixed(raw_pct, 10, 5, "mean") + _roll_fixed(raw_pct, 20, 10, "mean")).astype(np.float32)
    if op_name == "ts_abs_chg_10":
        return _ts_abs_chg_10(raw_pct)
    if op_name in ("upper_relu_5", "upper_relu_20"):
        w = int(op_name.split("_")[-1])
        x = np.where(np.isfinite(raw_pct), np.maximum(raw_pct - 0.70, 0.0), np.nan)
        return _roll_fixed(x, w, 2 if w == 5 else 10, "mean")
    if op_name in ("lower_relu_5", "lower_relu_20"):
        w = int(op_name.split("_")[-1])
        x = np.where(np.isfinite(raw_pct), np.maximum(0.30 - raw_pct, 0.0), np.nan)
        return _roll_fixed(x, w, 2 if w == 5 else 10, "mean")
    if op_name == "skew_pos_20":
        mx = _roll_fixed(raw_pct, 20, 10, "max")
        mn = _roll_fixed(raw_pct, 20, 10, "min")
        ma = _roll_fixed(raw_pct, 20, 10, "mean")
        return (0.5 * (mx + mn) - ma).astype(np.float32)

    if op_name in INDSW1_SLOTS:
        ind_pct, ind_fld = _ind_pct_and_fold(raw_rk, ind_0_30)
        if op_name == "ind_smooth_1":
            return ind_pct
        if op_name in ("ind_ma_5", "ind_ma_10", "ind_ma_20"):
            w = int(op_name.split("_")[-1])
            return _roll_fixed(ind_pct, w, {5: 2, 10: 5, 20: 10}[w], "mean")
        if op_name == "ind_max_20":
            return _roll_fixed(ind_pct, 20, 10, "max")
        if op_name == "ind_min_20":
            return _roll_fixed(ind_pct, 20, 10, "min")
        if op_name == "ind_std_20":
            return _roll_fixed(ind_pct, 20, 10, "std")
        if op_name == "ind_ewma_hl12":
            return _ewma_hl(ind_pct, 12.0)
        if op_name == "ind_diff_5_20":
            return (_roll_fixed(ind_pct, 5, 2, "mean") - _roll_fixed(ind_pct, 20, 10, "mean")).astype(np.float32)
        if op_name in ("ind_tceq_mean_15", "ind_tceq_mean_30", "ind_tceq_mean_60"):
            h = {15: 0, 30: 1, 60: 2}[int(op_name.split("_")[-1])]
            return _roll_tceq(ind_pct, win_turn[h], "mean")
        if op_name == "ind_fold_smooth_1":
            return ind_fld
        if op_name in ("ind_fold_ma_10", "ind_fold_ma_20"):
            w = int(op_name.split("_")[-1])
            return _roll_fixed(ind_fld, w, {10: 5, 20: 10}[w], "mean")

    raise ValueError(f"未知极简 V2 算子: {op_name}")


def build_squad_factor(
    formula: str,
    base_inputs,
    freeturnover: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    tradable: pd.DataFrame | None = None,
    base_dir: str = ".",
    aux: dict | None = None,
) -> pd.DataFrame:
    """按黑旋风极简 V2 口径合成单个因子团。

    - base_inputs 支持传入 {base_name: DataFrame} 字典，或 base 因子名称列表（从 base_dir 读取同名 .parquet）
    - 完整复现：截面排序/折叠 -> 93 面算子 -> 均匀秩标准化与方向 -> AsymBot16(p=1.6) 空头放大 -> 1.0/0.5 加权 -> Turn3B50 换手三档融合
    """
    if isinstance(base_inputs, dict):
        tables = base_inputs
        base_names = list(tables.keys())
    else:
        base_names = list(base_inputs)
        tables = {nm: pd.read_parquet(f"{base_dir}/{nm}.parquet") for nm in base_names}

    members = parse_squad_formula(formula, base_names=base_names)
    ref_df = tables[members[0][0]]
    dates, stocks = ref_df.index, ref_df.columns
    if aux is None:
        aux = prepare_super_v2_aux(
            freeturnover.reindex(index=dates, columns=stocks),
            industry.reindex(index=dates, columns=stocks),
            tradable.reindex(index=dates, columns=stocks),
        )
    win_turn = aux["win_turn"]
    ind_0_30 = aux["ind_0_30"]
    trad_arr = aux["tradable"]
    bkt_t3 = aux["bkt_t3"]

    member_mats = []
    weights = []
    for bn, op, sign, w in members:
        raw_arr = tables[bn].reindex(index=dates, columns=stocks).to_numpy(dtype=np.float32)
        face = compute_super_v2_face(raw_arr, op, win_turn, ind_0_30)
        member_mats.append(_standardize_rank_and_asym(face, sign))
        weights.append(float(w))

    m_len = len(member_mats)
    if m_len == 1:
        combined = member_mats[0]
    else:
        stack = np.stack(member_mats, axis=0)
        w_arr = np.asarray(weights, dtype=np.float64)[:, None, None]
        fin = np.isfinite(stack)
        cnt = fin.sum(axis=0)
        num = np.sum(np.where(fin, w_arr * stack.astype(np.float64), 0.0), axis=0)
        w2 = np.sum(np.where(fin, w_arr * w_arr, 0.0), axis=0)
        min_need = (m_len + 1) // 2
        combined = np.where(cnt >= min_need, num / np.sqrt(np.maximum(w2, 1e-6)), np.nan).astype(np.float32)

    final_arr = _apply_turn3_b50(combined, bkt_t3, trad_arr)
    return pd.DataFrame(final_arr, index=dates, columns=stocks)


def build_combo_factor(squad_tables) -> pd.DataFrame:
    """将多个极简 V2 因子团（如 45 个团）等权合成为合一大因子（至少半数有效时取等权均值）。"""
    dfs = list(squad_tables.values()) if isinstance(squad_tables, dict) else list(squad_tables)
    ref = dfs[0]
    dates, stocks = ref.index, ref.columns
    stack = np.stack([df.reindex(index=dates, columns=stocks).to_numpy(dtype=np.float32) for df in dfs], axis=0)
    fin = np.isfinite(stack)
    cnt = fin.sum(axis=0)
    acc = np.sum(np.where(fin, stack, np.float32(0.0)), axis=0, dtype=np.float32)
    min_c = len(dfs) // 2
    out = np.where(cnt >= min_c, acc / np.maximum(cnt, 1), np.float32(np.nan)).astype(np.float32)
    return pd.DataFrame(out, index=dates, columns=stocks)
