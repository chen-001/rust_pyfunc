from importlib import import_module

from rust_pyfunc.rust_pyfunc import *
from rust_pyfunc import *
from rust_pyfunc.rolling_future import RollingFutureAccessor
from rust_pyfunc.rolling_past import RollingPastAccessor

_LAZY_EXPORTS = {
    "prepare_anneal_cross_peer_v3_history_from_store": (".anneal_cross_peer_v3_history", "prepare_anneal_cross_peer_v3_history_from_store"),
    "prepare_anneal_cross_peer_v3_history_from_h5": (".anneal_cross_peer_v3_history", "prepare_anneal_cross_peer_v3_history_from_h5"),
    "factor_production_runtime": (".factor_production", "factor_production_runtime"),
    "write_selected_factor_base": (".factor_production", "write_selected_factor_base"),
    "write_selected_factor_db": (".factor_production", "write_selected_factor_db"),
    "write_selected_factor_final": (".factor_production", "write_selected_factor_final"),
    "observable_order_factor_names": (".factor_production", "observable_order_factor_names"),
    "corrwith": (".pandas_corrwith", "corrwith"),
    "rank_axis1_df": (".pandas_rank", "rank_axis1_df"),
    "rank_axis0_df": (".pandas_rank", "rank_axis0_df"),
    "fast_rank": (".pandas_rank", "fast_rank"),
    "fast_rank_axis1": (".pandas_rank", "fast_rank_axis1"),
    "fast_rank_axis0": (".pandas_rank", "fast_rank_axis0"),
    "fast_merge_df": (".pandas_merge", "fast_merge_df"),
    "fast_inner_join_df": (".pandas_merge", "fast_inner_join_df"),
    "fast_left_join_df": (".pandas_merge", "fast_left_join_df"),
    "fast_right_join_df": (".pandas_merge", "fast_right_join_df"),
    "fast_outer_join_df": (".pandas_merge", "fast_outer_join_df"),
    "fast_join": (".pandas_merge", "fast_join"),
    "fast_merge_dataframe": (".pandas_merge", "fast_merge_dataframe"),
    "fast_correlation_matrix_v2_df": (".pandas_correlation", "fast_correlation_matrix_v2_df"),
    "fast_corr_df": (".pandas_correlation", "fast_corr_df"),
    "correlation_matrix_df": (".pandas_correlation", "correlation_matrix_df"),
    "aggregate_agent_feature_triplets_to_daily_table": (".agent_trading_daily", "aggregate_agent_feature_triplets_to_daily_table"),
    "get_agent_daily_feature_column_groups_for_get_features_factors": (".agent_trading_daily", "get_agent_daily_feature_column_groups_for_get_features_factors"),
    "pack_agent_daily_feature_table_for_get_features_factors": (".agent_trading_daily", "pack_agent_daily_feature_table_for_get_features_factors"),
    "compute_agent_trading_daily_feature_table": (".agent_trading_daily", "compute_agent_trading_daily_feature_table"),
    "compute_agent_trading_daily_feature_table_multi": (".agent_trading_daily", "compute_agent_trading_daily_feature_table_multi"),
    "compute_agent_trading_daily_feature_table_for_get_features_factors": (".agent_trading_daily", "compute_agent_trading_daily_feature_table_for_get_features_factors"),
    "compute_agent_trading_daily_feature_table_multi_for_get_features_factors": (".agent_trading_daily", "compute_agent_trading_daily_feature_table_multi_for_get_features_factors"),
    "THEME_FEATURE_EXPANSION_MINUTE_FIELDS": (".theme_feature_expansion_data", "THEME_FEATURE_EXPANSION_MINUTE_FIELDS"),
    "THEME_FEATURE_VECTOR_DIMENSIONS": (".theme_feature_expansion_data", "THEME_FEATURE_VECTOR_DIMENSIONS"),
    "prepare_minute_data_for_theme_feature_expansion": (".theme_feature_expansion_data", "prepare_minute_data_for_theme_feature_expansion"),
    "compute_theme_feature_expansion_from_minute_raw": (".theme_feature_expansion_data", "compute_theme_feature_expansion_from_minute_raw"),
    "compute_theme_feature_expansion_from_date": (".theme_feature_expansion_data", "compute_theme_feature_expansion_from_date"),
    "adjust_afternoon": (".trading_data_utils", "adjust_afternoon"),
    "read_trade": (".trading_data_utils", "read_trade"),
    "read_market": (".trading_data_utils", "read_market"),
    "read_market_pair": (".trading_data_utils", "read_market_pair"),
    "get_features_factors_single": (".trading_data_utils", "get_features_factors_single"),
    "get_features_factors": (".trading_data_utils", "get_features_factors"),
    "get_features_names": (".trading_data_utils", "get_features_names"),
    "abm_step_two": (".abm_analysis", "abm_step_two"),
    "abm_generate_names": (".abm_analysis", "abm_generate_names"),
    "TradingDay": (".trading_day", "TradingDay"),
    "last_trading_day_tricky": (".trading_day", "last_trading_day_tricky"),
    "next_trading_day_tricky": (".trading_day", "next_trading_day_tricky"),
    "last_n_trading_date": (".trading_day", "last_n_trading_date"),
    "PriceTreeViz": (".treevisual", "PriceTreeViz"),
    "haha": (".treevisual", "haha"),
    "treevisual": (".treevisual", None),
    "read_minute_data": (".minute_data_reader", "read_minute_data"),
    "save_factor": (".factor_io_simple", "save_factor"),
    "save_factors_batch": (".factor_io_simple", "save_factors_batch"),
    "read_factor": (".factor_io_simple", "read_factor"),
    "get_abs": (".factor_io_simple", "get_abs"),
    "base_to_final": (".factor_io_simple", "base_to_final"),
    "get_factor_names": (".factor_io_simple", "get_factor_names"),
    "read_factor_from_colblk": (".factor_io_simple", "read_factor_from_colblk"),
    "read_factors_from_colblk_batch": (".factor_io_simple", "read_factors_from_colblk_batch"),
    "probe_update_window": (".factor_io_simple", "probe_update_window"),
    "cleanup_factor_store": (".factor_io_simple", "cleanup_factor_store"),
    "read_level2_list": (".factor_io_simple", "read_level2_list"),
    "load_super_factor_cdll": (".super_factor", "load_super_factor_cdll"),
    "screen_super_factors_from_context": (".super_factor", "screen_super_factors_from_context"),
    "materialize_super_recipes_from_store": (".super_factor", "materialize_super_recipes_from_store"),
    "screen_super_v2_or_ext_from_context": (".super_factor_v2", "screen_super_v2_or_ext_from_context"),
    "materialize_super_v2_recipes_from_store": (".super_factor_v2", "materialize_super_v2_recipes_from_store"),
    "super_factor_v2": (".super_factor_v2", None),
    "super_factor_a3": (".super_factor_a3", None),
    "super_factor_hbs": (".super_factor_hbs", None),
    "parse_squad_formula": (".super_v2_synth", "parse_squad_formula"),
    "prepare_super_v2_aux": (".super_v2_synth", "prepare_super_v2_aux"),
    "compute_super_v2_face": (".super_v2_synth", "compute_super_v2_face"),
    "build_squad_factor": (".super_v2_synth", "build_squad_factor"),
    "build_combo_factor": (".super_v2_synth", "build_combo_factor"),
    "super_v2_synth": (".super_v2_synth", None),
}

_LAZY_MODULE_EXPORTS = {
    "td": (".trading_day", "td"),
    "super_factor": (".super_factor", None),
}


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        module = import_module(module_path, __name__)
        value = module if attr is None else getattr(module, attr)
        globals()[name] = value
        return value
    if name in _LAZY_MODULE_EXPORTS:
        module_path, attr = _LAZY_MODULE_EXPORTS[name]
        module = import_module(module_path, __name__)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS) | set(_LAZY_MODULE_EXPORTS))


# ── 构建产物自检（防"无优化构建覆盖"事故，2026-09-01 加）──────────────
# 背景：裸跑 `maturin develop`（不带 --release/--profile）会安装 opt-level 0
# 的 dev 构建，数值内核比 release 慢 10~50 倍（曾导致 513MB debug .so 覆盖
# release 安装、回测整体变慢 40 倍的事故）。正常优化构建（release / release-fast
# / 加固后的 dev）都 <50MB；只有无优化 + debug 信息的构建会 >150MB。
import os as _os
import sys as _sys


def _check_build_artifact():
    try:
        pkg_dir = _os.path.dirname(_os.path.abspath(__file__))
        so_files = [
            _os.path.join(pkg_dir, f)
            for f in _os.listdir(pkg_dir)
            if f.startswith("rust_pyfunc") and f.endswith(".so")
        ]
        if not so_files:
            return
        biggest = max(so_files, key=_os.path.getsize)
        size_mb = _os.path.getsize(biggest) / 1024.0 / 1024.0
        if size_mb > 150:
            _sys.stderr.write(
                "\n⚠️  [rust_pyfunc] 检测到无优化/debug 构建（{name}: {size:.0f}MB，"
                "正常优化构建 <50MB）。\n"
                "    回测与因子计算性能将慢 10~50 倍！请重新构建：\n"
                "      cd /home/chenzongwei/rust_pyfunc && timeout 600s ./alter.sh\n"
                "      （默认 release-fast，约 1 分钟；正式发布需征得同意后用 ./alter.sh release）\n"
                "    原因：裸跑 `maturin develop` 会安装 dev 构建；maturin 守卫应已阻止。\n\n"
                .format(name=_os.path.basename(biggest), size=size_mb)
            )
    except Exception:
        pass


_check_build_artifact()
del _check_build_artifact
