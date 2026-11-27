"""黑旋风超因子团可选增强模块：方案 A3 逐团前 20% 硬漏斗局部补强（生产级自包含版）。

核心原理：
  - 不改动主团后 80% 股票的原有排序骨架，只对每个主团筛出的前 20% 头部股票，
    用该团专属的「困难期补强因子 F2」在 [0.80, 1.00] 区间内局部重排；
  - 严格防止过拟合与多样性流失：
      1. 逐团定位其表现最差的 20% 困难周；
      2. 在全库中搜寻困难周内 ColdV2 与 10-Barra 双口径同向有效且全时段 IR < 3.0 的专属补强因子；
      3. 严格排除主团自身原始因子（若含伴星虚拟单因子则穿透排除其全部底层原始因子）；
      4. 跨团全局补强原始因子复用上限 <= 3，并与主团截面相关 <= 0.30、补强成员间相关 <= 0.45；
  - 兼容原版 50 视角（super_v2=False）、V2 双块 93 视角（super_v2=True）以及伴星虚拟扩展布局（super_hbs_experimental=True）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
import math
import time
from typing import Callable

import numba
import numpy as np

from .super_factor import ptr_f32, ptr_u8

IR_SQRT_G5 = math.sqrt(50.0)


@dataclass
class A3FunnelConfig:
    """方案 A3 逐团前 20% 硬漏斗局部补强配置。"""

    enabled: bool = False
    funnel_top_pct: float = 0.20          # 仅重排前 20% 头部股票（后 80% 保持原骨架不动）
    k_pick_per_squad: int = 4             # 每团挑选 4 个专属困难期补强视角等权合成 F2
    max_global_reuse: int = 3             # 跨全部团的全局原始因子复用上限（保住有效独立数 Neff）
    slump_q_pct: float = 20.0             # 定位该团最差 20% 困难周
    min_slump_ir: float = 2.0             # 困难周内 ColdV2 与 10-Barra 双口径同向最小绝对 IR 门槛
    max_full_ir: float = 3.0              # 过滤全天候顶级强单因子，专注困难期补强
    full_ir_penalty: float = 0.15         # 综合打分：sl_min_ir - 0.15 * abs_ir_all
    top_greedy_pool: int = 250            # 按综合得分取前 250 个候选原始因子做贪心去重
    max_cs_vs_sq: float = 0.30            # 补强成员与主团截面指纹相关绝对值上限
    max_cs_intra_rescue: float = 0.45     # 同团补强成员间截面指纹相关绝对值上限
    min_valid_ratio: float = 0.70         # 总有效周与困难周有效周占比下限
    min_stocks_per_day: int = 200         # 每日截面均匀排秩最低有效股票数
    pre_neu_basis: str = "coldv2"         # "coldv2"（统一单矩阵，推荐生产） | "barra10" | "none"
    rescue_face_scope: str = "auto"       # "auto"（自动跟随 93/50 面） | "v2_93" | "b0_50"

    def to_dict(self) -> dict:
        return asdict(self)


@numba.njit(parallel=True, cache=False)
def batch_rank_uniform_3d(
    mat_ktn: np.ndarray,
    tradable: np.ndarray,
    min_stocks_per_day: int = 200,
) -> np.ndarray:
    """对 (K, T, N) 因子矩阵每日截面并行均匀排秩，输出严格落在 (0, 1) 的 (rank + 0.5) / cnt。"""
    k_cnt, t_len, n_stocks = mat_ktn.shape
    out = np.full((k_cnt, t_len, n_stocks), np.nan, dtype=np.float32)
    tot = k_cnt * t_len
    for flat in numba.prange(tot):
        ki = flat // t_len
        ti = flat % t_len
        row = mat_ktn[ki, ti]
        tr = tradable[ti]
        cnt = 0
        for s in range(n_stocks):
            if tr[s] != 0 and np.isfinite(row[s]):
                cnt += 1
        if cnt < min_stocks_per_day:
            continue
        vals = np.empty(cnt, dtype=np.float64)
        idxs = np.empty(cnt, dtype=np.int32)
        p = 0
        for s in range(n_stocks):
            if tr[s] != 0 and np.isfinite(row[s]):
                vals[p] = float(row[s])
                idxs[p] = s
                p += 1
        ord_i = np.argsort(vals)
        inv_c = 1.0 / float(cnt)
        for rank_i in range(cnt):
            s = idxs[ord_i[rank_i]]
            out[ki, ti, s] = np.float32((float(rank_i) + 0.5) * inv_c)
    return out


def _orig_raw_id(m: int, stride_raw: int) -> int:
    return (int(m) // 50) % int(stride_raw)


def select_per_squad_rescues(
    squads: list[list[tuple[int, int, float]]],
    ic10: np.ndarray,
    icc2: np.ndarray,
    fp_i8: np.ndarray,
    fp_sc: np.ndarray,
    vd5: np.ndarray,
    n_raw: int,
    cfg: A3FunnelConfig,
    *,
    ir_sqrt: float = IR_SQRT_G5,
    squad_ic_c2: np.ndarray | None = None,
    n_raw_stride: int | None = None,
    lineage_mgr=None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[list[tuple[int, int, float]]], dict]:
    """为全部 K 个黑旋风团逐一挑选专属困难期补强因子（通用支持 50 面、93 面与 HBS 伴星扩展布局）。"""
    t0 = time.perf_counter()
    n_sq = len(squads)
    m_tot, n_t = icc2.shape
    stride_raw = int(n_raw_stride) if n_raw_stride is not None else int(n_raw)
    m_b0_native = int(n_raw) * 50
    m_b0_stride = stride_raw * 50
    has_b1 = (m_tot == 2 * m_b0_stride)
    if cfg.rescue_face_scope == "b0_50":
        use_b1 = False
    else:
        use_b1 = has_b1
    m_search = (2 * m_b0_stride) if use_b1 else m_b0_native

    d_fp = int(fp_i8.shape[1])
    fp_sub = np.arange(0, d_fp, max(1, d_fp // 6000), dtype=np.int32)

    idx_s = np.arange(m_search, dtype=np.int64)
    in_nat_b0 = idx_s < m_b0_native
    in_nat_b1 = (idx_s >= m_b0_stride) & (idx_s < m_b0_stride + m_b0_native) & ((idx_s % 50) < 43)
    slot_ok = in_nat_b0 | in_nat_b1
    valid_m = slot_ok & (vd5[:m_search] >= int(cfg.min_valid_ratio * n_t)) & (fp_sc[:m_search] > 1e-8)

    ic10_s = ic10[:m_search]
    icc2_s = icc2[:m_search]

    f_all = np.isfinite(icc2_s)
    c_all = np.maximum(f_all.sum(axis=1), 1)
    mu_all = np.sum(np.where(f_all, icc2_s, 0.0), axis=1, dtype=np.float64) / c_all
    var_all = np.maximum(
        np.sum(np.where(f_all, (icc2_s - mu_all[:, None]) ** 2, 0.0), axis=1, dtype=np.float64) / c_all,
        1e-10,
    )
    ir_all_c2 = np.where(valid_m, (mu_all / np.sqrt(var_all)) * float(ir_sqrt), 0.0)
    abs_ir_all = np.abs(ir_all_c2)
    del f_all, c_all, mu_all, var_all

    ar_raw = np.arange(n_raw, dtype=np.int64)
    global_raw_cnt: dict[int, int] = {}
    rescues_k: list[list[tuple[int, int, float]]] = []
    slump_irs_all: list[float] = []
    full_irs_all: list[float] = []
    n_from_b1 = 0
    n_fallback_relaxed = 0

    for sq_i, sq in enumerate(squads):
        if lineage_mgr is not None:
            sq_raws = set(int(r) for r in lineage_mgr.get_squad_lineages(sq) if int(r) < n_raw)
        else:
            sq_raws = {_orig_raw_id(m, stride_raw) for m, _, _ in sq}

        sq_ufp = np.zeros(len(fp_sub), dtype=np.float64)
        for m, s, w in sq:
            sq_ufp += fp_i8[m, fp_sub].astype(np.float64) * (float(s) * float(fp_sc[m]) * float(w))
        sq_ufp /= max(float(np.linalg.norm(sq_ufp)), 1e-8)

        if squad_ic_c2 is not None:
            sq_ic = np.asarray(squad_ic_c2[sq_i], dtype=np.float64)
        else:
            sq_ic = np.zeros(n_t, dtype=np.float64)
            for m, s, w in sq:
                sq_ic += np.where(np.isfinite(icc2[m]), icc2[m] * float(s) * float(w), 0.0)

        fin_sq = np.isfinite(sq_ic)
        q_cut = float(np.percentile(sq_ic[fin_sq], cfg.slump_q_pct))
        slump_m = fin_sq & (sq_ic <= q_cut)
        n_sl = int(slump_m.sum())

        sl_c2 = icc2_s[:, slump_m]
        fc2 = np.isfinite(sl_c2)
        cc2 = np.maximum(fc2.sum(axis=1), 1)
        mc2 = np.sum(np.where(fc2, sl_c2, 0.0), axis=1, dtype=np.float64) / cc2
        vc2 = np.maximum(
            np.sum(np.where(fc2, (sl_c2 - mc2[:, None]) ** 2, 0.0), axis=1, dtype=np.float64) / cc2,
            1e-10,
        )
        irc2_sl = np.where(valid_m & (cc2 >= int(cfg.min_valid_ratio * n_sl)), (mc2 / np.sqrt(vc2)) * float(ir_sqrt), 0.0)

        sl_10 = ic10_s[:, slump_m]
        f10 = np.isfinite(sl_10)
        c10 = np.maximum(f10.sum(axis=1), 1)
        m10 = np.sum(np.where(f10, sl_10, 0.0), axis=1, dtype=np.float64) / c10
        v10 = np.maximum(
            np.sum(np.where(f10, (sl_10 - m10[:, None]) ** 2, 0.0), axis=1, dtype=np.float64) / c10,
            1e-10,
        )
        ir10_sl = np.where(valid_m & (c10 >= int(cfg.min_valid_ratio * n_sl)), (m10 / np.sqrt(v10)) * float(ir_sqrt), 0.0)

        sl_min_ir = np.where((irc2_sl * ir10_sl) > 0.0, np.minimum(np.abs(irc2_sl), np.abs(ir10_sl)), 0.0)

        sl_b0 = sl_min_ir[:m_b0_native].reshape(n_raw, 50)
        loc0 = np.argmax(sl_b0, axis=1)
        val0 = sl_b0[ar_raw, loc0]
        m0 = ar_raw * 50 + loc0

        if use_b1:
            sl_b1 = sl_min_ir[m_b0_stride : m_b0_stride + m_b0_native].reshape(n_raw, 50)
            loc1 = np.argmax(sl_b1, axis=1)
            val1 = sl_b1[ar_raw, loc1]
            m1 = m_b0_stride + ar_raw * 50 + loc1
            cand_ms = np.where(val1 > val0, m1, m0)
        else:
            cand_ms = m0

        cand_sl = sl_min_ir[cand_ms]
        cand_full = abs_ir_all[cand_ms]

        ok_r = np.array(
            [(r not in sq_raws) and (global_raw_cnt.get(r, 0) < cfg.max_global_reuse) for r in range(n_raw)],
            dtype=bool,
        )

        picked: list[tuple[int, int, float]] = []
        picked_ufps: list[np.ndarray] = []

        thresholds = [(cfg.min_slump_ir, cfg.max_full_ir)]
        if cfg.min_slump_ir > 1.2:
            thresholds.append((max(1.2, cfg.min_slump_ir - 0.5), cfg.max_full_ir + 1.0))
        thresholds.append((0.5, cfg.max_full_ir + 3.0))
        thresholds.append((0.0, 1e9))

        for t_idx, (min_sl_th, max_fu_th) in enumerate(thresholds):
            if len(picked) >= cfg.k_pick_per_squad:
                break
            if t_idx > 0 and len(picked) > 0:
                break
            ok_c = ok_r & (cand_sl >= min_sl_th) & (cand_full < max_fu_th)
            top_r = np.flatnonzero(ok_c)
            if len(top_r) == 0:
                continue
            sc = cand_sl[top_r] - cfg.full_ir_penalty * cand_full[top_r]
            order_r = top_r[np.argsort(-sc)[: cfg.top_greedy_pool]]
            if t_idx > 0:
                n_fallback_relaxed += 1

            for r in order_r:
                if len(picked) >= cfg.k_pick_per_squad:
                    break
                ri = int(r)
                m = int(cand_ms[ri])
                if any(pm == m for pm, _, _ in picked):
                    continue
                sgn = 1 if float(irc2_sl[m]) >= 0.0 else -1
                ufp = fp_i8[m, fp_sub].astype(np.float64) * (float(sgn) * float(fp_sc[m]))
                ufp /= max(float(np.linalg.norm(ufp)), 1e-8)
                if abs(float(np.dot(ufp, sq_ufp))) > cfg.max_cs_vs_sq:
                    continue
                if picked_ufps and max(abs(float(np.dot(ufp, pr))) for pr in picked_ufps) > cfg.max_cs_intra_rescue:
                    continue
                picked.append((m, sgn, 1.0))
                picked_ufps.append(ufp)
                global_raw_cnt[ri] = global_raw_cnt.get(ri, 0) + 1
                slump_irs_all.append(float(sl_min_ir[m]))
                full_irs_all.append(float(ir_all_c2[m] * sgn))
                if m >= m_b0_stride:
                    n_from_b1 += 1

        assert len(picked) >= 1, f"第 {sq_i + 1} 团未找到专属困难期补强因子"
        rescues_k.append(picked)

    tot_slots = sum(len(x) for x in rescues_k)
    audit = {
        "enabled": True,
        "rescue_face_scope": "v2_93" if use_b1 else "b0_50",
        "funnel_top_pct": float(cfg.funnel_top_pct),
        "pre_neu_basis": str(cfg.pre_neu_basis),
        "n_squads": n_sq,
        "total_rescue_slots": int(tot_slots),
        "unique_rescue_raws": len(global_raw_cnt),
        "max_global_rescue_reuse": int(max(global_raw_cnt.values())) if global_raw_cnt else 0,
        "b1_new43_slots": int(n_from_b1),
        "b1_new43_ratio": round(n_from_b1 / max(tot_slots, 1), 4),
        "mean_slump_ir": round(float(np.mean(slump_irs_all)), 3) if slump_irs_all else 0.0,
        "mean_full_ir": round(float(np.mean(full_irs_all)), 3) if full_irs_all else 0.0,
        "n_fallback_relaxed": int(n_fallback_relaxed),
        "select_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if log_fn is not None:
        log_fn(
            f"  [A3 逐团补强筛选完成] scope={audit['rescue_face_scope']} n_sq={n_sq} "
            f"slots={tot_slots} uniq_raw={audit['unique_rescue_raws']} max_reuse={audit['max_global_rescue_reuse']} "
            f"new43占比={audit['b1_new43_ratio']*100:.1f}% slumpIR={audit['mean_slump_ir']:.2f} "
            f"fullIR={audit['mean_full_ir']:.2f} 耗时={audit['select_elapsed_sec']:.1f}s"
        )
    return rescues_k, audit


def apply_a3_hard_funnel_matrices(
    lib_sf: ctypes.CDLL,
    raw_f1_k: np.ndarray,
    raw_f2_k: np.ndarray,
    tradable: np.ndarray,
    style_q_pre: np.ndarray | None,
    *,
    funnel_top_pct: float = 0.20,
    min_stocks_per_day: int = 200,
) -> np.ndarray:
    """对 (K, T, N) 主团矩阵施加方案 A3 逐团头部硬漏斗重排，返回增强后的 (K, T, N) float32 矩阵。"""
    n_sq, t_len, n_stocks = raw_f1_k.shape
    assert raw_f2_k.shape == raw_f1_k.shape

    if style_q_pre is not None:
        n_basis = int(style_q_pre.shape[1])
        f1_use = np.empty_like(raw_f1_k, dtype=np.float32)
        f2_use = np.empty_like(raw_f2_k, dtype=np.float32)
        lib_sf.sf_neutralize_block(
            ptr_f32(np.ascontiguousarray(raw_f1_k, dtype=np.float32)), n_sq, t_len, n_stocks,
            ptr_u8(tradable), ptr_f32(style_q_pre), n_basis, ptr_f32(f1_use),
        )
        lib_sf.sf_neutralize_block(
            ptr_f32(np.ascontiguousarray(raw_f2_k, dtype=np.float32)), n_sq, t_len, n_stocks,
            ptr_u8(tradable), ptr_f32(style_q_pre), n_basis, ptr_f32(f2_use),
        )
    else:
        f1_use = np.ascontiguousarray(raw_f1_k, dtype=np.float32)
        f2_use = np.ascontiguousarray(raw_f2_k, dtype=np.float32)

    u1 = batch_rank_uniform_3d(f1_use, tradable, min_stocks_per_day)
    u2 = batch_rank_uniform_3d(f2_use, tradable, min_stocks_per_day)
    if style_q_pre is not None:
        del f1_use, f2_use

    cut = np.float32(1.0 - float(funnel_top_pct))
    top_w = np.float32(float(funnel_top_pct))
    fin_both = np.isfinite(u1) & np.isfinite(u2)
    u1_0 = np.where(fin_both, u1, np.float32(0.0))
    u2_0 = np.where(fin_both, u2, np.float32(0.0))
    out = np.where(u1_0 >= cut, cut + top_w * u2_0, u1_0).astype(np.float32)
    out[~fin_both] = np.float32(np.nan)
    del u1, u2, fin_both, u1_0, u2_0
    return np.ascontiguousarray(out, dtype=np.float32)


def _pack_raw_k_p1(panels_k: np.ndarray) -> np.ndarray:
    n_sq, t_len, n_s = panels_k.shape
    out = np.empty((n_sq + 1, t_len, n_s), dtype=np.float32)
    out[:n_sq] = panels_k
    min_c = n_sq // 2
    fin = np.isfinite(panels_k)
    cnt = fin.sum(axis=0)
    acc = np.where(fin, panels_k, np.float32(0.0)).sum(axis=0)
    out[n_sq] = np.where(cnt >= min_c, acc / np.maximum(cnt, 1), np.float32(np.nan))
    return out


def enhance_squads_with_a3(
    lib_sf: ctypes.CDLL,
    ctx_full: dict,
    provider_linear,
    raw_k_p1_f1: np.ndarray,
    selected_squads: list[tuple[str, list[tuple[int, int, float]]]],
    ic10: np.ndarray,
    icc2: np.ndarray,
    fp_i8: np.ndarray,
    fp_sc: np.ndarray,
    vd5: np.ndarray,
    n_raw: int,
    cfg: A3FunnelConfig,
    *,
    ir_sqrt: float = IR_SQRT_G5,
    squad_ic_c2: np.ndarray | None = None,
    n_raw_stride: int | None = None,
    lineage_mgr=None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, list[list[tuple[int, int, float]]], dict]:
    """对已选好的 K 个黑旋风因子团执行 A3 逐团头部硬漏斗重排，返回增强后的 (K+1, T, N) 矩阵与补强配方。"""
    from .super_factor_v2 import materialize_squads_full

    t0 = time.perf_counter()
    n_sq = len(selected_squads)
    sq_members_only = [sq for _, sq in selected_squads]

    rescues_k, audit = select_per_squad_rescues(
        sq_members_only, ic10, icc2, fp_i8, fp_sc, vd5,
        n_raw=n_raw, cfg=cfg, ir_sqrt=ir_sqrt, squad_ic_c2=squad_ic_c2,
        n_raw_stride=n_raw_stride, lineage_mgr=lineage_mgr, log_fn=log_fn,
    )

    rescues_tagged = [("A3_Rescue", sq) for sq in rescues_k]
    raw_f2_p1 = materialize_squads_full(
        lib_sf, ctx_full, provider_linear, None, rescues_tagged, use_turn3_b50=False,
    )
    raw_f2_k = raw_f2_p1[:n_sq]

    if cfg.pre_neu_basis == "coldv2":
        style_q_pre = ctx_full["style_q_c2_full"]
    elif cfg.pre_neu_basis in ("barra10", "10barra", "neu10"):
        style_q_pre = ctx_full["style_q_10_full"]
    elif cfg.pre_neu_basis == "none":
        style_q_pre = None
    else:
        raise ValueError(f"未知 pre_neu_basis: {cfg.pre_neu_basis}")

    enh_k = apply_a3_hard_funnel_matrices(
        lib_sf, raw_k_p1_f1[:n_sq], raw_f2_k, ctx_full["tradable"], style_q_pre,
        funnel_top_pct=cfg.funnel_top_pct, min_stocks_per_day=cfg.min_stocks_per_day,
    )
    del raw_f2_p1, raw_f2_k

    raw_k_p1_enh = _pack_raw_k_p1(enh_k)
    del enh_k
    audit["total_a3_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    if log_fn is not None:
        log_fn(
            f"  [A3 硬漏斗重排完成] top={cfg.funnel_top_pct*100:.0f}% pre_neu={cfg.pre_neu_basis} "
            f"总耗时={audit['total_a3_elapsed_sec']:.1f}s"
        )
    return raw_k_p1_enh, rescues_k, audit
