#[allow(unused_imports)]
use pyo3::prelude::*;

pub mod backup_column_cache;
pub mod backup_reader;
pub mod backup_writer;
pub mod shm_ipc;
pub mod column_correlation;
pub mod data_paths;
pub mod difference_matrix;
pub mod effective_memory_length;
pub mod entropy_analysis;
pub mod error;
pub mod grouping;
pub mod hawkes_advisor;
pub mod hawkes_analysis;
pub mod limit_order_lifecycle;
pub mod limit_order_lifecycle_v2;
pub mod market_correlation;
pub mod order_contamination;
pub mod order_neighborhood;
pub mod order_price_statistics;
pub mod order_price_statistics_bucketed;
pub mod order_price_statistics_order_level;
pub mod order_records_ultra_sorted;
pub mod order_records_ultra_sorted_bucketed;
pub mod order_records_ultra_sorted_v2_optimized;
pub mod order_records_ultra_sorted_v3;
pub mod pandas_ext;
pub mod parallel_computing;
pub mod parallel_computing_date_only;
pub mod price_cycle_b_segments_enhanced;
pub mod sequence;
pub mod simple_parallel;
pub mod statistics;
pub mod text;
pub mod time_irreversibility;
pub mod time_series;
pub mod trade_peak_analysis;
pub mod trade_records_ultra_sorted;
pub mod tree;
pub mod vector_similarity;
pub mod vector_similarity_optimized;
pub mod yupei_dist;
pub mod yupei_gpt;
pub mod yupei_multi;
pub mod yupei_pair;
mod yupei_pair_mass_batch;
mod yupei_pair_scan_stats;
pub mod yupei_union_all;
pub mod yupei_union_trim;

pub mod cold_fast;
pub mod cross_stock_regression;
pub mod cross_stock_regression_fast;
pub mod cross_stock_regression_peak;
pub mod factor_neutralization_io_optimized;
pub mod factor_neutralize_std;
pub mod ghost_market_maker;

pub mod abnormal_asks_analyzer;
pub mod agent_simulator;
pub mod agent_trading_features;
pub mod agent_validation;
pub mod allo_microstructure;
pub mod allo_microstructure_v2;
pub mod allo_microstructure_v3;
pub mod copula;
pub mod corr_diff_features;
pub mod frontier_dist;
pub mod gp_correlation_dimension;
pub mod integer_small_peak_features;
pub mod lagged_regression;
pub mod lagged_regression_incremental;
pub mod lagged_regression_optimized;
pub mod lagged_regression_simd;
pub mod long_order_analysis;
pub mod lz_complexity;
pub mod lz_complexity_detailed;
pub mod microstructure_pattern_features;
pub mod microstructure_pattern_features_optimized;
pub mod microstructure_pattern_features_v2;
pub mod mutual_information;
pub mod mutual_information_2d;
pub mod mutual_information_2d_final;
pub mod mutual_information_2d_fixed;
pub mod order_pair_metrics;
pub mod orderflow_ctx_metrics;
pub mod orderflow_ctx_v2_metrics;
pub mod passive_order_features;
pub mod permutation_analysis_v0816_fixed;
pub mod personalized_meeting_features;
pub mod price_breakthrough_stats;
pub mod series_rank;
pub mod skewness;
pub mod tail_backtest_engine;
pub mod tail_v2_backtest_block;
pub mod tail_v2_block_neutralizer;
pub mod tail_v2_ic_corr_filter;
pub mod tlq_gate;
pub mod tail_rank_fill_roll;
pub mod tail_v2_rank_roll_factor;
pub mod tail_v4_fulltest_core;
pub mod tail_v4_fulltest_dataset;
pub mod tail_v4_fulltest_rust;
pub mod tail_v4_pipeline;
pub mod tail_v5_pipeline;
pub mod super_factor;
pub mod tail_shared_cache;
pub mod tail_v8_backtest;
pub mod tail_v8_neu_v3;
pub mod tail_v8_pipeline;
pub mod tail_v8_preflight;
pub mod tail_v8_roll;
pub mod tail_v8_selfcheck;
pub mod theme_cluster_factors;
pub mod theme_cluster_factors_batch;
pub mod theme_feature_expansion;
pub mod topk_corr_matrix;
pub mod switch_moment_metrics;
pub mod switch_moment_level2;

pub mod corr_contribution_factors;
pub mod dct_transform;
pub mod extreme_point_fit_metrics;
pub mod illusion_liquidity_distance;
pub mod orderbook_volume_cov_factors;
pub mod yand_affine_centroid;
pub mod yand_divergence;

pub mod distill_metrics;
pub mod distill_tick_metrics;
pub mod hhi_event_metrics;
pub mod etp_event_metrics;
pub mod fast_csv_reader;
pub mod hidden_arrange_metrics;
pub mod geffe_leak_metrics;
pub mod lfsr_leak_ext1_metrics;
pub mod lfsr_ext2_metrics;
mod hidden_arrange_names;
pub mod hot_stock_pool_metrics;
pub mod hot_pool_ind_metrics;

pub mod anneal_volume_market_metrics;
pub mod anneal_volume_metrics;
pub mod anneal_regime_diff_metrics;
pub mod anneal_order_profile_metrics;
pub mod anneal_order_profile_v2_metrics;
pub mod anneal_order_profile_v3_metrics;
pub mod anneal_regime_excess_metrics;
pub mod anneal_regime_raw_excess_metrics;
pub mod anneal_cross_peer_metrics;
pub mod anneal_cross_peer_v2_metrics;
pub mod anneal_cross_peer_v3_metrics;
pub mod genedp_common;
pub mod genedp_day_vs_day_align;
pub mod genedp_self_repeat_align;
pub mod genedp_mirror_align;
pub mod genedp_buysell_fold;
pub mod genedp_buysell_fold_slim;
pub mod huff1_dict;
pub mod huff2_book;
pub mod huff3_dual;
pub mod huff4_merge;
pub mod huff5_bit;
pub mod huff6_forest;
pub mod music_common;
pub mod music1_micro;
pub mod music2_macro;
pub mod music3_polyphony;
pub mod music4_orderbook;
pub mod music5_ensemble;
pub mod music6_harmonic;
pub mod genedp_d14_ts_tv;
pub mod genedp_d15_score_mat;
pub mod genedp_d10_vol_print;
pub mod genedp_d08_phylo_tree;
pub mod genedp_d09_hgt;
pub mod genedp_d07_msa;
pub mod genedp_d13_assembly;
pub mod genedp_d06_lead_lag;
pub mod relaynet_six_people;
pub mod cross_section_example_metrics;
pub mod dijkstra_metrics;
pub mod relaynet_metrics;
pub mod drop_event_metrics;
pub mod factor_pipeline;
pub mod worker_lifecycle;
pub mod factor_store_v5;
pub mod factor_store_segments;
pub mod storage_policy;
pub mod storage_read_cache;
pub mod dagpath_metrics;
pub mod features_f64;
pub mod features_core;
pub mod features;
pub mod individual_order_ratio_metrics;
pub mod long_order_cross_section_metrics;
pub mod microstructure_capm_metrics;
pub mod minute_capm_metrics;
pub mod minute_data_reader;
pub mod minute_example_metrics;
pub mod minute_qhsk_anneal_metrics;
pub mod multi_factor_capm_metrics;
pub mod multi_factor_route_timeseries;
pub mod observable_order_metrics;
pub mod okay_database;
pub mod order_pair_metrics_pipeline;
pub mod orderbook_imb_refactor_metrics;
pub mod pair_interaction_metrics;
pub mod pairwise_merge_metrics;
pub mod peaks_metrics;
pub mod peaks_regime;
pub mod urgency_metrics;
pub mod urgency_ext_cluster_metrics;
pub mod volume_segment_leadstock_metrics;
pub mod yhyb_metrics;
pub mod yhyb_network;
pub mod yhyb_indtop_metrics;

/// Formats the sum of two numbers as string.
#[pyfunction]
#[pyo3(signature = (a, b))]
fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
    Ok((a + b).to_string())
}

/// A Python module implemented in Rust.
#[pymodule]
fn rust_pyfunc(_py: Python, m: &PyModule) -> PyResult<()> {
    let _ = m.add_function(wrap_pyfunction!(sum_as_string, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::dtw_distance, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::fast_dtw_distance, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::super_dtw_distance, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::transfer_entropy, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::transfer_entropy_safe, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::ols, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::ols_predict, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::ols_residuals, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::min_range_loop, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::max_range_loop, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::rolling_volatility, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::rolling_cv, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::rolling_qcv, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression::cross_stock_autoreg_38,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression::cross_stock_crossvar_38,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_fast::cross_stock_autoreg_38_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_fast::cross_stock_crossvar_38_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_peak::cross_stock_autoreg_peak_38_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_peak::cross_stock_crossvar_peak_38_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_peak::find_density_peaks,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(text::vectorize_sentences, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_fast::cross_stock_autoreg_38_weighted,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        cross_stock_regression_fast::cross_stock_crossvar_38_weighted,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(text::vectorize_sentences_list, m)?);
    let _ = m.add_function(wrap_pyfunction!(text::jaccard_similarity, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::identify_segments, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::trend, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::trend_fast, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::trend_2d, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::find_max_range_product, m)?);
    let _ = m.add_function(wrap_pyfunction!(text::min_word_edit_distance, m)?);
    let _ = m.add_function(wrap_pyfunction!(text::check_string_proximity, m)?);
    let _ = m.add_function(wrap_pyfunction!(text::check_string_proximity_matrix, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        text::check_string_proximity_with_tolerance,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        text::check_string_proximity_matrix_with_tolerance,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::find_local_peaks_within_window,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(pandas_ext::rolling_window_stat, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        pandas_ext::rolling_window_stat_backward,
        m
    )?);
    let _ = m.add_class::<tree::PriceTree>()?;
    // m.add_function(wrap_pyfunction!(sequence::compute_top_eigenvalues, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(sequence::compute_max_eigenvalue, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::find_follow_volume_sum_same_price,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::find_follow_volume_sum_same_price_and_flag,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(time_series::mark_follow_groups, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::mark_follow_groups_with_flag,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(time_series::find_half_energy_time, m)?);
    let _ = m.add_function(wrap_pyfunction!(time_series::find_half_extreme_time, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::fast_extreme::fast_find_half_extreme_time,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::super_extreme::super_find_half_extreme_time,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::calculate_large_order_nearby_small_order_time_gap,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        sequence::calculate_shannon_entropy_change,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        sequence::calculate_shannon_entropy_change_at_low,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(sequence::calculate_base_entropy, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::calculate_window_entropy, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::brachistochrone_curve, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::brachistochrone_curve_v2, m)?);
    let _ = m.add_function(wrap_pyfunction!(statistics::dataframe_corrwith, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::dataframe_corrwith_single_thread,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(time_series::rolling_dtw_distance, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::segment_and_correlate, m)?);
    let _ = m.add_function(wrap_pyfunction!(sequence::test_function, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::retreat_advance::analyze_retreat_advance,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::retreat_advance_v2::analyze_retreat_advance_v2,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(pandas_ext::rank_axis1, m)?);
    let _ = m.add_function(wrap_pyfunction!(pandas_ext::fast_merge, m)?);
    let _ = m.add_function(wrap_pyfunction!(pandas_ext::fast_merge_mixed, m)?);
    let _ = m.add_function(wrap_pyfunction!(pandas_ext::fast_inner_join_dataframes, m)?);
    let _ = m.add_function(wrap_pyfunction!(grouping::factor_grouping, m)?);
    let _ = m.add_function(wrap_pyfunction!(grouping::factor_correlation_by_date, m)?);
    let _ = m.add_function(wrap_pyfunction!(parallel_computing::run_pools_queue, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        parallel_computing_date_only::run_pools_queue_date_only,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(simple_parallel::run_pools_simple, m)?);
    let _ = m.add_function(wrap_pyfunction!(backup_reader::query_backup, m)?);
    let _ = m.add_function(wrap_pyfunction!(backup_reader::query_backup_fast, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::query_backup_single_column,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::query_backup_single_column_with_filter,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::query_backup_columns_range_with_filter,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::query_backup_factor_only,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::query_backup_factor_only_with_filter,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::query_backup_factor_only_ultra_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_column_cache::build_backup_column_block_cache_single_thread,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_column_cache::query_backup_single_column_compact_cached,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_column_cache::query_backup_single_column_compact_cached_from_cache_dir,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_column_cache::query_backup_codebook_cached,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        backup_column_cache::query_backup_codebook_cached_from_cache_dir,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        backup_reader::convert_backup_v2_to_v3_inplace,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(backup_reader::convert_backup_v3_to_v4, m)?);
    // 列式因子存储 RPFBINV5（计算备份 + 回测读取统一格式）
    let _ = m.add_function(wrap_pyfunction!(factor_store_v5::factor_store_v5_open, m)?);
    let _ = m.add_function(wrap_pyfunction!(factor_store_v5::factor_store_v5_info, m)?);
    m.add_function(wrap_pyfunction!(storage_policy::factor_store_storage_profile, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_register_group,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_read_factor,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_read_factors_batch_matrix,
        m
    )?);
    m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_verify_online,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_project_v7,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_template,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_export_factors_parquet,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_verify_scatter_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_project_only,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_project_incremental,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_smoke_proj,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_decompress_inplace,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_store_v5::factor_store_v5_copy_subset,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_contamination::order_contamination,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_contamination::order_contamination_parallel,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_contamination::order_contamination_bilateral,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        trade_peak_analysis::trade_peak_analysis,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_neighborhood::order_neighborhood_analysis,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        trade_records_ultra_sorted::calculate_trade_time_gap_and_price_percentile_ultra_sorted,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_records_ultra_sorted::calculate_order_time_gap_and_price_percentile_ultra_sorted,
        m
    )?);
    // V6版本：大数据优化的订单时间间隔和价格分位数计算
    let _ = m.add_function(wrap_pyfunction!(
        order_records_ultra_sorted::calculate_order_time_gap_and_price_percentile_ultra_sorted_v6,
        m
    )?);
    //     order_records_ultra_sorted::calculate_order_time_gap_and_price_percentile_ultra_sorted_v4,
    //     m
    // )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_records_ultra_sorted_v3::calculate_order_time_gap_and_price_percentile_ultra_sorted_v3,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_records_ultra_sorted_bucketed::calculate_order_time_gap_and_price_percentile_ultra_sorted_bucketed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_records_ultra_sorted_bucketed::calculate_order_time_gap_and_price_percentile_ultra_sorted_v2_bucketed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_records_ultra_sorted_v2_optimized::calculate_order_time_gap_and_price_percentile_ultra_sorted_v2,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics::calculate_trade_price_statistics_by_volume,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics::calculate_trade_price_statistics_by_volume_v2,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics_order_level::calculate_trade_price_statistics_by_volume_order_level,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics::calculate_trade_price_statistics_by_volume_optimized,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics::calculate_trade_price_statistics_by_volume_ultra_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics::calculate_trade_price_statistics_by_volume_v3,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics_bucketed::calculate_trade_price_statistics_by_volume_bucketed,
        m
    )?);

    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics_bucketed::calculate_trade_price_statistics_by_volume_v2_bucketed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        order_price_statistics_bucketed::calculate_trade_price_statistics_by_volume_bucketed_v3,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_series::lyapunov::calculate_lyapunov_exponent,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::local_correlation::local_correlation,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::eigenvalue_analysis::matrix_eigenvalue_analysis,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::eigenvalue_analysis::matrix_eigenvalue_analysis_optimized,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::eigenvalue_analysis_modified::matrix_eigenvalue_analysis_modified,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::eigenvalue_analysis_modified::matrix_eigenvalue_analysis_modified_ultra,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::fast_correlation::fast_correlation_matrix,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::fast_correlation_v2::fast_correlation_matrix_v2,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::rolling_correlation_mean::rolling_correlation_mean,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::rolling_correlation_mean::rolling_correlation_skew,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::rolling_window_core_feature::rolling_window_core_feature,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::rolling_window_core_feature_optimized::rolling_window_core_feature_optimized,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::rolling_window_core_feature_simd::rolling_window_core_feature_simd,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::rolling_window_core_feature_ultra::rolling_window_core_feature_ultra,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        market_correlation::price_volume_orderbook_correlation,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(entropy_analysis::calculate_entropy_1d, m)?);
    let _ = m.add_function(wrap_pyfunction!(entropy_analysis::calculate_entropy_2d, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        entropy_analysis::calculate_entropy_discrete_1d,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        entropy_analysis::calculate_entropy_discrete_2d,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        entropy_analysis::calculate_binned_entropy_1d,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        entropy_analysis::calculate_binned_entropy_2d,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_neutralization_io_optimized::batch_factor_neutralization_io_optimized,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_backtest_block::tail_v2_backtest_block,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_backtest_block::tail_v2_backtest_block_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_block_neutralizer::tail_v2_neutralize_block,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_block_neutralizer::tail_v2_neutralize_block_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_block_neutralizer::tail_v2_neutralize_block_f32_out,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_block_neutralizer::tail_v4_neutralize_block_f32_out_legacy,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_block_neutralizer::tail_v4_neutralize_block_f64_out_legacy,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_rank_roll_factor::tail_v2_rank_roll_factor_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_rank_roll_factor::tail_v3_rank_roll_block_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_rank_fill_roll::tail_v5_rank_fill_roll_block_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_ic_corr_filter::tail_v2_select_by_ic_corr_abs_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_ic_corr_filter::tail_v2_select_by_ic_corr_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v2_ic_corr_filter::tail_v2_select_by_ic_corr_par_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(tlq_gate::tlq_gate_base_resid, m)?);
    let _ = m.add_function(wrap_pyfunction!(tlq_gate::tlq_gate_base_resid_batch, m)?);
    let _ = m.add_function(wrap_pyfunction!(tlq_gate::tlq_gate_rank_pct_rows, m)?);
    let _ = m.add_function(wrap_pyfunction!(tlq_gate::tlq_gate_interleave_styles, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_pipeline::tail_v4_run_candidates,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_pipeline::tail_v4_run_fulltest_queue,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_pipeline::tail_v4_neutralize_block_exact,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_neutralize_std::neutralize_std_block_py,
        m
    )?);
    let _ = m.add_class::<factor_neutralize_std::NeutralizeStdSharedHandle>()?;
    let _ = m.add_function(wrap_pyfunction!(
        factor_neutralize_std::neutralize_std_precompute_py,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_neutralize_std::neutralize_std_block_with_shared,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_neutralize_std::neutralize_std_slot_with_shared,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        factor_neutralize_std::neutralize_std_precompute_cached_py,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_project_out_2d, m)?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_project_out_3d, m)?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_build_heat_core, m)?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_build_v2_axes_core, m)?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_batched_ols_resid_3d, m)?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_project_out_multi_2d, m)?);
    let _ = m.add_function(wrap_pyfunction!(cold_fast::cold_project_out_multi_3d, m)?);
    let _ = m.add_class::<tail_v4_pipeline::TailV4LegacyStyleData>()?;
    // Tail V5：列式存储 + IO/CPU 分离（复制自 v4，支持 factor_store_v5）
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_v5_run_candidates,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_v5_run_candidates_online,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_v5_run_candidates_v7,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_v5_run_candidates_v7b,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_backtest_engine::tail_backtest_engine,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_v5_run_fulltest_queue,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_v5_neutralize_block_exact,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v5_pipeline::tail_brc_halves_f32,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v8_selfcheck::tail_v8_selfcheck,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_fulltest_rust::tail_v4_fulltest_rust,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_fulltest_rust::tail_v4_fulltest_rust_selfcheck,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_fulltest_core::tail_v4_fulltest_core_rust,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_fulltest_dataset::tail_v4_fulltest_dataset_rust,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        tail_v4_fulltest_dataset::tail_v4_fulltest_factor_rust,
        m
    )?);
    let _ = m.add_class::<tail_v5_pipeline::TailV5LegacyStyleData>()?;
    let _ = m.add_function(wrap_pyfunction!(
        permutation_analysis_v0816_fixed::analyze_sequence_permutations_v0816_fixed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        statistics::hmm_trend_prediction::hmm_trend_prediction,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(abnormal_asks_analyzer::analyze_asks, m)?);
    let _ = m.add_function(wrap_pyfunction!(series_rank::pandas_series_rank, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        price_breakthrough_stats::compute_non_breakthrough_stats,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_irreversibility::time_irreversibility_static_simple,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_irreversibility::time_irreversibility_static_detailed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_irreversibility::time_irreversibility_transfer_simple,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        time_irreversibility::time_irreversibility_transfer_detailed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        lagged_regression::rolling_lagged_regression,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        lagged_regression::rolling_lagged_regression_ridge,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        lagged_regression_optimized::rolling_lagged_regression_ridge_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        lagged_regression_simd::rolling_lagged_regression_ridge_simd,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        lagged_regression_incremental::rolling_lagged_regression_ridge_incremental,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        price_cycle_b_segments_enhanced::compute_price_cycle_features_b_segments_enhanced,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        vector_similarity_optimized::vector_similarity_matrices,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        vector_similarity_optimized::cosine_similarity_matrix,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        column_correlation::column_correlation_fast,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        column_correlation::column_correlation_batch,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(difference_matrix::difference_matrix, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        difference_matrix::difference_matrix_memory_efficient,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(lz_complexity::lz_complexity, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        lz_complexity_detailed::lz_complexity_detailed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        long_order_analysis::analyze_long_orders,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        long_order_analysis::analyze_long_orders_python,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        limit_order_lifecycle::reconstruct_limit_order_lifecycle,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        limit_order_lifecycle_v2::reconstruct_limit_order_lifecycle_v2,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        gp_correlation_dimension::gp_correlation_dimension_auto,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        gp_correlation_dimension::gp_correlation_dimension,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        gp_correlation_dimension::gp_create_default_options,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        gp_correlation_dimension::gp_create_options,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(frontier_dist::distances_to_frontier, m)?);
    let _ = m.add_function(wrap_pyfunction!(
        mutual_information::mutual_information_knn,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        mutual_information::mutual_information_knn_chebyshev,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        mutual_information_2d::mutual_information_2d_knn,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        mutual_information_2d::mutual_information_2d_knn_chebyshev,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        mutual_information_2d_fixed::mutual_information_2d_knn_fixed,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        mutual_information_2d_final::mutual_information_2d_knn_final,
        m
    )?);

    let _ = m.add_function(wrap_pyfunction!(hawkes_analysis::fit_hawkes_process, m)?);

    let _ = m.add_function(wrap_pyfunction!(
        hawkes_analysis::hawkes_event_indicators,
        m
    )?);

    let _ = m.add_function(wrap_pyfunction!(
        hawkes_advisor::analyze_hawkes_indicators,
        m
    )?);

    // m.add_function(wrap_pyfunction!(text::normalized_diff, m)?)?;

    let _ = m.add_function(wrap_pyfunction!(
        ghost_market_maker::calculate_ghost_market_maker_factor_py,
        m
    )?);

    let _ = m.add_function(wrap_pyfunction!(
        passive_order_features::calculate_passive_order_features,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        effective_memory_length::calculate_effective_memory_length,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        effective_memory_length::rolling_effective_memory_length,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        effective_memory_length::rolling_information_gain,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        effective_memory_length::rolling_information_gain_fast,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(skewness::skew_numba, m)?)?;

    let _ = m.add_function(wrap_pyfunction!(
        allo_microstructure::compute_allo_microstructure_features,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        allo_microstructure::compute_allo_microstructure_features_tris_expanded,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        allo_microstructure_v2::compute_allo_microstructure_features_tris_expanded_v2,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        allo_microstructure_v3::compute_allo_microstructure_features_tris_expanded_v3,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        microstructure_pattern_features::calculate_microstructure_pattern_features,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(
        microstructure_pattern_features_optimized::calculate_microstructure_pattern_features_optimized,
        m
    )?)?;

    m.add_function(wrap_pyfunction!(
        integer_small_peak_features::compute_integer_small_peak_features,
        m
    )?)?;

    m.add_function(wrap_pyfunction!(
        microstructure_pattern_features_v2::calculate_microstructure_pattern_features_v2,
        m
    )?)?;

    // Agent交易特征计算模块
    agent_trading_features::py_bindings::register_functions(m)?;

    // Agent交易模拟器模块
    agent_simulator::py_bindings::register_functions(m)?;

    agent_validation::py_bindings::register_functions(m)?;
    m.add_function(wrap_pyfunction!(
        order_pair_metrics::calculate_order_pair_metrics,
        m
    )?)?;

    // 订单配对指标计算（扩展版，包含复杂指标）
    m.add_function(wrap_pyfunction!(
        order_pair_metrics::calculate_order_pair_metrics_more,
        m
    )?)?;

    // 订单配对指标计算（V2版本：不区分买卖方向）
    m.add_function(wrap_pyfunction!(
        order_pair_metrics::calculate_order_pair_metrics_more_v2,
        m
    )?)?;

    // 订单配对指标计算（V2优化版本）
    m.add_function(wrap_pyfunction!(
        order_pair_metrics::calculate_order_pair_metrics_more_v2_faster,
        m
    )?)?;

    // 独立的分形维度和Hurst指数计算
    m.add_function(wrap_pyfunction!(
        order_pair_metrics::fractal_dimension_boxcount,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(order_pair_metrics::hurst_exponent_rs, m)?)?;

    // 高速 CSV 读取器（run_factor_pipeline 优化方案 Phase 1）
    m.add_function(wrap_pyfunction!(fast_csv_reader::read_trade_fast, m)?)?;
    m.add_function(wrap_pyfunction!(fast_csv_reader::read_trade_fast_us, m)?)?;
    m.add_function(wrap_pyfunction!(fast_csv_reader::read_market_fast, m)?)?;
    m.add_function(wrap_pyfunction!(fast_csv_reader::read_market_pair_fast, m)?)?;

    // order_pair_metrics 流水线版本的验证桥接（Phase 2，仅供一致性验证）
    m.add_function(wrap_pyfunction!(
        order_pair_metrics_pipeline::verify_order_pair_metrics_more,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        order_pair_metrics_pipeline::verify_order_pair_metrics_more_v2,
        m
    )?)?;

    // get_features_factors 纯 Rust 版本的验证桥接（Phase 2，仅供一致性验证）
    m.add_function(wrap_pyfunction!(
        features::verify_get_features_factors_rust,
        m
    )?)?;
    // 同一件事的 f64 版（hm0~hm92 那批 go 函数系列要用，见 src/features_f64.rs）
    m.add_function(wrap_pyfunction!(
        features_f64::verify_get_features_factors_rust,
        m
    )?)?;
    // f64 版 + 全部开关（with_max_min / with_lyapunov_exponent / append_for_corr）
    m.add_function(wrap_pyfunction!(
        features_f64::verify_get_features_factors_rust_ex,
        m
    )?)?;

    // 纯 Rust 因子流水线引擎（Phase 3 主入口）
    m.add_function(wrap_pyfunction!(factor_pipeline::run_factor_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(
        factor_pipeline::run_factor_pipeline_v6,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        factor_pipeline::read_level2_list_fast,
        m
    )?)?;

    // Copula函数模块
    m.add_function(wrap_pyfunction!(copula::gaussian_copula_cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gaussian_copula_pdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gaussian_copula_cdf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gaussian_copula_pdf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gaussian_copula_sample_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gaussian_copula_estimate, m)?)?;

    m.add_function(wrap_pyfunction!(copula::t_copula_cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::t_copula_pdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::t_copula_cdf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(copula::t_copula_sample_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::t_copula_estimate, m)?)?;

    m.add_function(wrap_pyfunction!(copula::clayton_copula_cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::clayton_copula_pdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::clayton_copula_cdf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(copula::clayton_copula_sample_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::clayton_copula_estimate, m)?)?;
    m.add_function(wrap_pyfunction!(
        copula::clayton_lower_tail_dependence_py,
        m
    )?)?;

    m.add_function(wrap_pyfunction!(copula::gumbel_copula_cdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gumbel_copula_pdf_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gumbel_copula_cdf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gumbel_copula_sample_py, m)?)?;
    m.add_function(wrap_pyfunction!(copula::gumbel_copula_estimate, m)?)?;
    m.add_function(wrap_pyfunction!(
        copula::gumbel_upper_tail_dependence_py,
        m
    )?)?;

    m.add_function(wrap_pyfunction!(copula::copula_kendall_tau, m)?)?;
    m.add_function(wrap_pyfunction!(copula::to_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(copula::estimate_all_copulas, m)?)?;
    m.add_function(wrap_pyfunction!(copula::empirical_tail_dependence, m)?)?;
    m.add_function(wrap_pyfunction!(copula::copula_analysis, m)?)?;

    // TopK相关系数矩阵计算
    m.add_function(wrap_pyfunction!(topk_corr_matrix::topk_corr_matrix, m)?)?;

    // 主题聚类因子
    m.add_function(wrap_pyfunction!(
        theme_cluster_factors::theme_cluster_factors,
        m
    )?)?;
    // 主题聚类因子批量计算
    m.add_function(wrap_pyfunction!(
        theme_cluster_factors_batch::theme_cluster_factors_batch,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        theme_cluster_factors_batch::theme_cluster_factors_batch_multi_segments,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        theme_cluster_factors_batch::theme_cluster_factors_from_minute,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        theme_cluster_factors_batch::get_theme_cluster_factor_names,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        theme_cluster_factors_batch::clear_theme_cluster_cache,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        theme_feature_expansion::compute_theme_feature_expansion_from_minute,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        personalized_meeting_features::personalized_meeting_feature_names,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        personalized_meeting_features::personalized_meeting_features,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dct_transform::dct_1d, m)?)?;
    m.add_function(wrap_pyfunction!(dct_transform::dct_2d, m)?)?;
    m.add_function(wrap_pyfunction!(
        orderbook_volume_cov_factors::orderbook_volume_cov_factors,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        illusion_liquidity_distance::illusion_liquidity_distance_factors,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        theme_feature_expansion::get_theme_cluster_scatter_3d,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        corr_diff_features::compute_corr_diff_features,
        m
    )?)?;
    // corr_contribution_factors 模块在 a5fbf2c 里加了 pub mod 与 .pyi 声明，但漏了这两行
    // add_function，函数一直没暴露给 Python：hm95 的 go 函数调 compute_corr_contribution_multi
    // 时报 module 'rust_pyfunc' has no attribute（2026-09-18 实测 2839/2843 个日期全失败）。
    m.add_function(wrap_pyfunction!(
        corr_contribution_factors::compute_corr_contribution_factors,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        corr_contribution_factors::compute_corr_contribution_multi,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(yand_divergence::debug_theta, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yand_divergence::debug_compare_thetas, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yand_divergence::compute_divergence, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yand_affine_centroid::compute_affine_centroid,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(yand_affine_centroid::compute_ts_stats, m)?)?;

    let _ = m.add_function(wrap_pyfunction!(
        observable_order_metrics::py_compute_observable_order_metrics,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        observable_order_metrics::py_observable_order_from_data,
        m
    )?)?;

    // hm0~hm92 旧框架因子复现：名字清单 + 单股单日 / 单日全市场调试入口
    let _ = m.add_function(wrap_pyfunction!(okay_database::okay_series_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(okay_database::okay_compute_stock, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(okay_database::okay_compute_cross, m)?)?;

    let _ = m.add_function(wrap_pyfunction!(
        orderbook_imb_refactor_metrics::py_compute_orderbook_imb_refactor,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_metrics::py_anneal_volume,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_metrics::py_anneal_volume_gpt,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_metrics::py_anneal_volume_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_metrics::py_anneal_volume_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hidden_arrange_metrics::py_hidden_arrange_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_market_metrics::py_anneal_volume_market,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_market_metrics::py_anneal_volume_market_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_volume_market_metrics::py_anneal_volume_market_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        orderbook_imb_refactor_metrics::py_orderbook_imb_refactor_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        extreme_point_fit_metrics::py_extreme_point_fit,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        dagpath_metrics::py_dagpath,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        dagpath_metrics::py_dagpath_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        dagpath_metrics::py_dagpath_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        extreme_point_fit_metrics::py_extreme_point_fit_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        extreme_point_fit_metrics::py_extreme_point_fit_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        individual_order_ratio_metrics::py_individual_order_ratio,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        individual_order_ratio_metrics::py_individual_order_ratio_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(distill_metrics::py_distill, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(distill_metrics::py_distill_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hidden_arrange_metrics::py_hidden_arrange,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(
        hidden_arrange_metrics::py_hidden_arrange_names,
        m
    )?);
    let _ = m.add_function(wrap_pyfunction!(geffe_leak_metrics::py_geffe_leak, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(geffe_leak_metrics::py_geffe_leak_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(lfsr_leak_ext1_metrics::py_lfsr_leak_ext1, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        lfsr_leak_ext1_metrics::py_lfsr_leak_ext1_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(lfsr_ext2_metrics::py_lfsr_ext2, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(lfsr_ext2_metrics::py_lfsr_ext2_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(distill_tick_metrics::py_distill_tick, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        distill_tick_metrics::py_distill_tick_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(hhi_event_metrics::py_hhi_event, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(hhi_event_metrics::py_hhi_event_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(etp_event_metrics::py_etp_event, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(etp_event_metrics::py_etp_event_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_data_reader::py_read_minute_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        factor_pipeline::run_factor_pipeline_minute,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        factor_pipeline::run_factor_pipeline_cross_section,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_multi::py_yupei_multi, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_multi::py_yupei_multi_v5, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_multi::py_yupei_multi_v5_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_multi::py_bench_split_mats, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_dist::compute::py_yupei_dist, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::compute::py_yupei_dist_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::compute::py_yupei_dist_emit_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::compute::py_yupei_dist_lite,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::compute::py_yupei_dist_lite_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_matrices,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_factors,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_read_matrix,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_read_stats,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_read_factors,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_verify,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_dist::matrix_store::yupei_dist_backup_matrix_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_pair::py_yupei_pair,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_pair::split::py_yupei_pair_split,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_pair::split::py_yupei_pair_split_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_union_all::py_yupei_union_all, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_union_all::py_yupei_union_all_names, m)?)?;
    m.add_function(wrap_pyfunction!(yupei_union_trim::py_yupei_union_trim, m)?)?;
    m.add_function(wrap_pyfunction!(yupei_union_trim::py_yupei_union_trim_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_gpt::py_yupei_gpt, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yupei_gpt::py_yupei_gpt_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_gpt::py_yupei_gpt_temporal,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        yupei_gpt::py_yupei_gpt_temporal_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        pairwise_merge_metrics::py_pairwise_merge_metrics,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(relaynet_six_people::py_relaynet_six_people, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(relaynet_six_people::py_relaynet_six_people_from_data, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(relaynet_six_people::py_relaynet_six_people_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        cross_section_example_metrics::py_cross_section_example,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        cross_section_example_metrics::py_cross_section_example_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        orderflow_ctx_metrics::py_orderflow_ctx,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        orderflow_ctx_metrics::py_orderflow_ctx_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        orderflow_ctx_v2_metrics::py_orderflow_ctx_v2,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        orderflow_ctx_v2_metrics::py_orderflow_ctx_v2_names,
        m
    )?)?;

    let _ = m.add_function(wrap_pyfunction!(dijkstra_metrics::py_dijkstra, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(dijkstra_metrics::py_dijkstra_from_data, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(dijkstra_metrics::py_dijkstra_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(relaynet_metrics::py_relaynet, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(relaynet_metrics::py_relaynet_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        pair_interaction_metrics::py_pair_interaction,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        pair_interaction_metrics::py_pair_interaction_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        cross_section_example_metrics::py_cross_section_example_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(peaks_metrics::py_peaks, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(peaks_metrics::py_peaks_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(peaks_metrics::py_peaks_from_data, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(peaks_regime::py_peaks_regime_fit, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(peaks_regime::py_state_read_row, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        factor_pipeline::run_factor_pipeline_regime,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_metrics::py_yhyb, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_metrics::py_yhyb_params, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_metrics::py_yhyb_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_metrics::py_yhyb_from_data, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_metrics::py_yhyb_events, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_indtop_metrics::py_yhyb_indtop, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(yhyb_indtop_metrics::py_yhyb_indtop_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        volume_segment_leadstock_metrics::py_vsld,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        volume_segment_leadstock_metrics::py_vsld_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        volume_segment_leadstock_metrics::py_vsld_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hot_stock_pool_metrics::py_hot_stock_pool,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hot_stock_pool_metrics::py_hot_stock_pool_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hot_stock_pool_metrics::py_hot_stock_pool_z_stats,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hot_stock_pool_metrics::py_hot_stock_pool_v2,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hot_pool_ind_metrics::py_hot_pool_ind,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        hot_pool_ind_metrics::py_hot_pool_ind_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        long_order_cross_section_metrics::py_long_order,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        long_order_cross_section_metrics::py_long_order_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        long_order_cross_section_metrics::py_long_order_raw,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        drop_event_metrics::py_compute_drop_event_features,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        drop_event_metrics::py_drop_event_feature_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(drop_event_metrics::py_drop_event, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        drop_event_metrics::py_drop_event_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        drop_event_metrics::py_drop_event_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(urgency_metrics::py_urgency, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(urgency_metrics::py_urgency_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(urgency_metrics::py_urgency_from_data, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        urgency_ext_cluster_metrics::py_urgency_ext,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        urgency_ext_cluster_metrics::py_urgency_ext_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        urgency_ext_cluster_metrics::py_urgency_ext_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_example_metrics::py_minute_example,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_example_metrics::py_minute_example_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_qhsk_anneal_metrics::py_qhsk_anneal,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_qhsk_anneal_metrics::py_qhsk_anneal_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(minute_capm_metrics::py_minute_capm, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_capm_metrics::py_minute_capm_all,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(minute_capm_metrics::py_minute_capm_at, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_capm_metrics::py_minute_capm_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_capm_metrics::py_minute_capm_all_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        minute_capm_metrics::py_minute_capm_at_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        microstructure_capm_metrics::py_microstructure_3s_features,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        microstructure_capm_metrics::py_microstructure_3s_feature_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        microstructure_capm_metrics::py_microstructure_capm,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        microstructure_capm_metrics::py_microstructure_capm_codes,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        microstructure_capm_metrics::py_microstructure_capm_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        microstructure_capm_metrics::py_microstructure_capm_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        switch_moment_metrics::py_switch_moment_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(switch_moment_metrics::py_switch_moment, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        multi_factor_capm_metrics::py_multi_factor_capm,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        multi_factor_capm_metrics::py_multi_factor_capm_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_diff_metrics::py_anneal_regime_diff,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_diff_metrics::py_anneal_regime_diff_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_diff_metrics::py_anneal_regime_diff_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_metrics::py_anneal_order_profile,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_metrics::py_anneal_order_profile_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_metrics::py_anneal_order_profile_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_v2_metrics::py_anneal_order_profile_v2,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_v2_metrics::py_anneal_order_profile_v2_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_v2_metrics::py_anneal_order_profile_v2_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_v3_metrics::py_anneal_order_profile_v3,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_v3_metrics::py_anneal_order_profile_v3_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_order_profile_v3_metrics::py_anneal_order_profile_v3_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_excess_metrics::py_anneal_regime_excess,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_excess_metrics::py_anneal_regime_excess_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_excess_metrics::py_anneal_regime_excess_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_raw_excess_metrics::py_anneal_regime_raw_excess,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_raw_excess_metrics::py_anneal_regime_raw_excess_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_regime_raw_excess_metrics::py_anneal_regime_raw_excess_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_metrics::py_anneal_cross_peer,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_metrics::py_anneal_cross_peer_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_metrics::py_anneal_cross_peer_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v2_metrics::py_anneal_cross_peer_v2,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v2_metrics::py_anneal_cross_peer_v2_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v2_metrics::py_anneal_cross_peer_v2_from_data,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v3_metrics::py_anneal_cross_peer_v3,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v3_metrics::py_anneal_cross_peer_v3_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_day_vs_day_align::py_genedp_day_vs_day_align,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_day_vs_day_align::py_genedp_day_vs_day_align_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_self_repeat_align::py_genedp_self_repeat_align,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_self_repeat_align::py_genedp_self_repeat_align_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_mirror_align::py_genedp_mirror_align,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_mirror_align::py_genedp_mirror_align_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_buysell_fold::py_genedp_buysell_fold,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_buysell_fold::py_genedp_buysell_fold_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_buysell_fold_slim::py_genedp_buysell_fold_slim,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        genedp_buysell_fold_slim::py_genedp_buysell_fold_slim_names,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(huff1_dict::py_huff1_dict, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff1_dict::py_huff1_dict_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff2_book::py_huff2_book, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff2_book::py_huff2_book_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff3_dual::py_huff3_dual, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff3_dual::py_huff3_dual_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff4_merge::py_huff4_merge, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff4_merge::py_huff4_merge_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff5_bit::py_huff5_bit, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff5_bit::py_huff5_bit_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff6_forest::py_huff6_forest, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(huff6_forest::py_huff6_forest_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music1_micro::py_music1_micro, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music1_micro::py_music1_micro_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music2_macro::py_music2_macro, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music2_macro::py_music2_macro_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music3_polyphony::py_music3_polyphony, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music3_polyphony::py_music3_polyphony_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music4_orderbook::py_music4_orderbook, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music4_orderbook::py_music4_orderbook_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music5_ensemble::py_music5_ensemble, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music5_ensemble::py_music5_ensemble_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music6_harmonic::py_music6_harmonic, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(music6_harmonic::py_music6_harmonic_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d14_ts_tv::py_genedp_d14_ts_tv, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d14_ts_tv::py_genedp_d14_ts_tv_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d15_score_mat::py_genedp_d15_score_mat, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d15_score_mat::py_genedp_d15_score_mat_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d10_vol_print::py_genedp_d10_vol_print, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d10_vol_print::py_genedp_d10_vol_print_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d08_phylo_tree::py_genedp_d08_phylo_tree, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d08_phylo_tree::py_genedp_d08_phylo_tree_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d09_hgt::py_genedp_d09_hgt, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d09_hgt::py_genedp_d09_hgt_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d07_msa::py_genedp_d07_msa, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d07_msa::py_genedp_d07_msa_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d13_assembly::py_genedp_d13_assembly, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d13_assembly::py_genedp_d13_assembly_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d06_lead_lag::py_genedp_d06_lead_lag, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(genedp_d06_lead_lag::py_genedp_d06_lead_lag_names, m)?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v3_metrics::py_anneal_cross_peer_v3_profile,
        m
    )?)?;
    let _ = m.add_function(wrap_pyfunction!(
        anneal_cross_peer_v3_metrics::py_anneal_cross_peer_v3_profile_names,
        m
    )?)?;
    Ok(())
}
