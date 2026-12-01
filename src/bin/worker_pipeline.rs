//! rust_pyfunc_worker —— 多进程因子流水线的 worker 二进制入口。
//!
//! 由主进程（run_factor_pipeline mode="multiprocess"）通过 Command::new spawn。
//! 通信协议：stdin/stdout pipe + 4字节长度前缀 + bincode。
//!
//! 生命周期：
//!   1. 启动时从环境变量 RUST_PYFUNC_CORE_AFFINITY_IDX 读取核绑定索引（可选）
//!   2. 读 Init 消息（获取 pipeline_name、params、trading_days），回复 Ready
//!   3. while loop { 读 Task → 按 pipeline_name 分发计算 → 写 Result }
//!   4. 收到 Shutdown（长度0）则退出
//!   5. 计算错误不 panic，回传 Error 消息（避免进程崩溃重启开销）
use rust_pyfunc::backup_reader::TaskResult;
use rust_pyfunc::factor_pipeline::pipeline_relaynet_six_people;
use rust_pyfunc::factor_pipeline::{
    ipc_read_task, ipc_write_result, pipeline_anneal_cross_peer,
    pipeline_anneal_cross_peer_v2,
    pipeline_anneal_cross_peer_v3, pipeline_anneal_cross_peer_v3_profile,
    pipeline_anneal_order_profile, pipeline_anneal_order_profile_v2, pipeline_anneal_order_profile_v3, pipeline_anneal_regime_diff, pipeline_anneal_regime_excess, pipeline_anneal_regime_raw_excess, pipeline_anneal_volume,
    pipeline_anneal_volume_market, pipeline_cross_section_example, pipeline_dagpath, pipeline_dijkstra, pipeline_distill,
    pipeline_distill_tick, pipeline_drop_event, pipeline_extreme_point_fit,
    pipeline_hhi_event, pipeline_lfsr_ext2, pipeline_lfsr_leak_ext1,
    pipeline_etp_event,
    pipeline_hot_pool_ind, pipeline_hot_stock_pool, pipeline_hot_stock_pool_v2,
    pipeline_individual_order_ratio,
    pipeline_long_order, pipeline_microstructure_capm, pipeline_multi_factor_capm,
    pipeline_observable_order, pipeline_order_pair_hm90, pipeline_orderbook_imb_refactor,
    pipeline_orderflow_ctx,
    pipeline_orderflow_ctx_v2,
    pipeline_pair_interaction, pipeline_peaks, pipeline_qhsk_anneal, pipeline_relaynet,
    pipeline_urgency,
    pipeline_urgency_ext_cluster, pipeline_vsld, pipeline_yhyb,
    pipeline_yhyb_indtop,
    pipeline_switch_moment,
    pipeline_yupei_dist, pipeline_yupei_dist_lite, pipeline_yupei_gpt,
    pipeline_yupei_gpt_temporal, pipeline_yupei_multi_v5, pipeline_yupei_pair_split,
    pipeline_yupei_union_all, pipeline_yupei_union_trim,
    ResultMessage,
    TaskMessage,
};
use std::io::{BufReader, BufWriter};

fn main() {
    let parent_pid = match rust_pyfunc::worker_lifecycle::bind_to_parent() {
        Ok(parent_pid) => parent_pid,
        Err(error) => {
            eprintln!("worker: 父进程退出保护初始化失败: {error}");
            std::process::exit(1);
        }
    };
    // 单核绑定或双路处理器 NUMA 芯片就近绑定（必须在任何 Rayon 线程池初始化之前执行）
    rust_pyfunc::shm_ipc::apply_worker_affinity_from_env();
    // 打开父进程创建的 /dev/shm 共享槽并立即 unlink 目录项（崩溃或 SIGKILL 零残留）
    let mut shm_slot = rust_pyfunc::shm_ipc::ShmWorkerSlot::open_from_env();

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    // IPC 优化：1MB 缓冲
    let mut reader = BufReader::with_capacity(1 << 20, stdin.lock());
    let mut writer = BufWriter::with_capacity(1 << 20, stdout.lock());

    // 1. 读 Init 消息
    let (pipeline_name, params, oo_params, trading_days, expected_len) =
        match ipc_read_task(&mut reader) {
            Ok(Some(TaskMessage::Init {
                pipeline_name,
                params,
                oo_params,
                trading_days,
                expected_len,
            })) => (pipeline_name, params, oo_params, trading_days, expected_len),
            _ => {
                eprintln!("worker: 未收到 Init 消息，退出");
                std::process::exit(1);
            }
        };

    // 回复 Ready
    let ready = match parent_pid {
        Some(parent_pid) => ResultMessage::ParentBoundReady { parent_pid },
        None => ResultMessage::Ready,
    };
    if ipc_write_result(&mut writer, &ready).is_err() {
        eprintln!("worker: 无法回复 Ready，退出");
        std::process::exit(1);
    }

    // 2. 主循环：读任务 → 按 pipeline_name 分发计算 → 写结果
    loop {
        // 分两种任务类型：Level2 per-(date,code) 和 分钟 per-date
        match ipc_read_task(&mut reader) {
            Ok(Some(TaskMessage::Task { date, code })) => {
                // ---- Level2 单股任务 ----
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if pipeline_name == "observable_order" {
                        pipeline_observable_order(
                            date,
                            &code,
                            &oo_params,
                            &trading_days,
                            expected_len,
                        )
                    } else if pipeline_name == "individual_order_ratio" {
                        pipeline_individual_order_ratio(
                            date,
                            &code,
                            &oo_params,
                            &trading_days,
                            expected_len,
                        )
                    } else if pipeline_name == "orderbook_imb_refactor" {
                        pipeline_orderbook_imb_refactor(
                            date,
                            &code,
                            &oo_params,
                            &trading_days,
                            expected_len,
                        )
                    } else if pipeline_name == "extreme_point_fit" {
                        pipeline_extreme_point_fit(
                            date,
                            &code,
                            &trading_days,
                            expected_len,
                            oo_params.with_curvature,
                        )
                    } else if pipeline_name == "distill" {
                        pipeline_distill(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "distill_tick" {
                        pipeline_distill_tick(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "hhi_event" {
                        pipeline_hhi_event(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "etp_event" {
                        pipeline_etp_event(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_volume" {
                        pipeline_anneal_volume(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_volume_market" {
                        pipeline_anneal_volume_market(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_regime_diff" {
                        pipeline_anneal_regime_diff(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_order_profile" {
                        pipeline_anneal_order_profile(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_order_profile_v2" {
                        pipeline_anneal_order_profile_v2(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_order_profile_v3" {
                        pipeline_anneal_order_profile_v3(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_regime_excess" {
                        pipeline_anneal_regime_excess(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "anneal_regime_raw_excess" {
                        pipeline_anneal_regime_raw_excess(date, &code, &trading_days, expected_len)
                    } else if pipeline_name == "hidden_arrange" {
                        match rust_pyfunc::hidden_arrange_metrics::compute_hidden_arrange_full(
                            &code, date,
                        ) {
                            Ok((_n, v)) => v,
                            Err(_) => vec![f32::NAN; expected_len],
                        }
                    } else if pipeline_name == "geffe_leak" {
                        match rust_pyfunc::geffe_leak_metrics::compute_geffe_leak_full(&code, date) {
                            Ok(v) => v,
                            Err(_) => vec![f32::NAN; expected_len],
                        }
                    } else if pipeline_name == "dagpath" {
                        pipeline_dagpath(date, &code, &trading_days, expected_len)
                    } else if let Some(series) = pipeline_name.strip_prefix("okay_") {
                        // hm0~hm92 旧框架因子的 Rust 复现（逐股系列）
                        rust_pyfunc::okay_database::dispatch_stock(
                            series, &code, date, expected_len,
                        )
                    } else {
                        pipeline_order_pair_hm90(date, &code, &params, &trading_days, expected_len)
                    }
                }));

                match result {
                    Ok(vals) => {
                        let msg = match shm_slot
                            .as_mut()
                            .and_then(|s| s.write_stock_f32(&vals).ok())
                        {
                            Some((slot_cap, n_floats)) => {
                                drop(vals);
                                ResultMessage::ShmResult {
                                    date,
                                    code,
                                    slot_cap,
                                    n_floats,
                                }
                            }
                            None => ResultMessage::Result(TaskResult {
                                date,
                                code,
                                timestamp: 0,
                                facs: vals,
                            }),
                        };
                        if ipc_write_result(&mut writer, &msg).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = ipc_write_result(
                            &mut writer,
                            &ResultMessage::Error {
                                date,
                                code,
                                msg: "panic".to_string(),
                            },
                        );
                    }
                }
            }
            Ok(Some(TaskMessage::MinuteTask { date })) => {
                // ---- 分钟 per-date 任务：一次算全市场（支持平坦矩阵直写 /dev/shm，消除拆拼 5,000 个 TaskResult） ----
                enum CrossOut {
                    Flat(Vec<String>, Vec<f32>),
                    Batch(Vec<TaskResult>),
                }
                let flat_from_res = |res: std::io::Result<(Vec<String>, Vec<f32>)>, n_cols: usize, tag: &str| -> CrossOut {
                    if expected_len != n_cols {
                        eprintln!("pipeline_{tag} expected_len错误 [{date}]: {expected_len} != {n_cols}");
                        return CrossOut::Batch(Vec::new());
                    }
                    match res {
                        Ok((codes, vals)) => CrossOut::Flat(codes, vals),
                        Err(e) => {
                            eprintln!("pipeline_{tag} error [{date}]: {e:?}");
                            CrossOut::Batch(Vec::new())
                        }
                    }
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> CrossOut {
                    if pipeline_name == "genedp_day_vs_day_align" {
                        flat_from_res(
                            rust_pyfunc::genedp_day_vs_day_align::compute_genedp_day_vs_day_align_full(date),
                            rust_pyfunc::genedp_day_vs_day_align::N_FACTORS,
                            "genedp_day_vs_day_align",
                        )
                    } else if pipeline_name == "genedp_self_repeat_align" {
                        let n = rust_pyfunc::genedp_self_repeat_align::genedp_self_repeat_align_names().len();
                        flat_from_res(
                            rust_pyfunc::genedp_self_repeat_align::compute_genedp_self_repeat_align_full(date),
                            n,
                            "genedp_self_repeat_align",
                        )
                    } else if pipeline_name == "genedp_mirror_align" {
                        let n = rust_pyfunc::genedp_mirror_align::genedp_mirror_align_names().len();
                        flat_from_res(
                            rust_pyfunc::genedp_mirror_align::compute_genedp_mirror_align_full(date),
                            n,
                            "genedp_mirror_align",
                        )
                    } else if pipeline_name == "genedp_buysell_fold" {
                        let n = rust_pyfunc::genedp_buysell_fold::genedp_buysell_fold_names().len();
                        flat_from_res(
                            rust_pyfunc::genedp_buysell_fold::compute_genedp_buysell_fold_full(date),
                            n,
                            "genedp_buysell_fold",
                        )
                    } else if pipeline_name == "genedp_buysell_fold_slim" {
                        flat_from_res(
                            rust_pyfunc::genedp_buysell_fold_slim::compute_genedp_buysell_fold_slim_full(date),
                            rust_pyfunc::genedp_buysell_fold_slim::N_FACTORS,
                            "genedp_buysell_fold_slim",
                        )
                    } else if pipeline_name == "huff1_dict" {
                        flat_from_res(
                            rust_pyfunc::huff1_dict::compute_huff1_dict_full(date),
                            rust_pyfunc::huff1_dict::N_FACTORS,
                            "huff1_dict",
                        )
                    } else if pipeline_name == "huff2_book" {
                        flat_from_res(
                            rust_pyfunc::huff2_book::compute_huff2_book_full(date),
                            rust_pyfunc::huff2_book::N_FACTORS,
                            "huff2_book",
                        )
                    } else if pipeline_name == "huff3_dual" {
                        flat_from_res(
                            rust_pyfunc::huff3_dual::compute_huff3_dual_full(date),
                            rust_pyfunc::huff3_dual::N_FACTORS,
                            "huff3_dual",
                        )
                    } else if pipeline_name == "huff4_merge" {
                        flat_from_res(
                            rust_pyfunc::huff4_merge::compute_huff4_merge_full(date),
                            rust_pyfunc::huff4_merge::N_FACTORS,
                            "huff4_merge",
                        )
                    } else if pipeline_name == "huff5_bit" {
                        flat_from_res(
                            rust_pyfunc::huff5_bit::compute_huff5_bit_full(date),
                            rust_pyfunc::huff5_bit::N_FACTORS,
                            "huff5_bit",
                        )
                    } else if pipeline_name == "huff6_forest" {
                        flat_from_res(
                            rust_pyfunc::huff6_forest::compute_huff6_forest_full(date),
                            rust_pyfunc::huff6_forest::N_FACTORS,
                            "huff6_forest",
                        )
                    } else if pipeline_name == "music1_micro" {
                        flat_from_res(
                            rust_pyfunc::music1_micro::compute_music1_micro_full(date),
                            rust_pyfunc::music1_micro::N_FACTORS,
                            "music1_micro",
                        )
                    } else if pipeline_name == "music2_macro" {
                        flat_from_res(
                            rust_pyfunc::music2_macro::compute_music2_macro_full(date),
                            rust_pyfunc::music2_macro::N_FACTORS,
                            "music2_macro",
                        )
                    } else if pipeline_name == "music3_polyphony" {
                        flat_from_res(
                            rust_pyfunc::music3_polyphony::compute_music3_polyphony_full(date),
                            rust_pyfunc::music3_polyphony::N_FACTORS,
                            "music3_polyphony",
                        )
                    } else if pipeline_name == "music4_orderbook" {
                        flat_from_res(
                            rust_pyfunc::music4_orderbook::compute_music4_orderbook_full(date),
                            rust_pyfunc::music4_orderbook::N_FACTORS,
                            "music4_orderbook",
                        )
                    } else if pipeline_name == "music5_ensemble" {
                        flat_from_res(
                            rust_pyfunc::music5_ensemble::compute_music5_ensemble_full(date),
                            rust_pyfunc::music5_ensemble::N_FACTORS,
                            "music5_ensemble",
                        )
                    } else if pipeline_name == "music6_harmonic" {
                        flat_from_res(
                            rust_pyfunc::music6_harmonic::compute_music6_harmonic_full(date),
                            rust_pyfunc::music6_harmonic::N_FACTORS,
                            "music6_harmonic",
                        )
                    } else if pipeline_name == "genedp_d14_ts_tv" {
                        flat_from_res(
                            rust_pyfunc::genedp_d14_ts_tv::compute_genedp_d14_ts_tv_full(date),
                            rust_pyfunc::genedp_d14_ts_tv::N_FACTORS,
                            "genedp_d14_ts_tv",
                        )
                    } else if pipeline_name == "genedp_d15_score_mat" {
                        flat_from_res(
                            rust_pyfunc::genedp_d15_score_mat::compute_genedp_d15_score_mat_full(date),
                            rust_pyfunc::genedp_d15_score_mat::N_FACTORS,
                            "genedp_d15_score_mat",
                        )
                    } else if pipeline_name == "genedp_d10_vol_print" {
                        flat_from_res(
                            rust_pyfunc::genedp_d10_vol_print::compute_genedp_d10_vol_print_full(date),
                            rust_pyfunc::genedp_d10_vol_print::N_FACTORS,
                            "genedp_d10_vol_print",
                        )
                    } else if pipeline_name == "genedp_d08_phylo_tree" {
                        flat_from_res(
                            rust_pyfunc::genedp_d08_phylo_tree::compute_genedp_d08_phylo_tree_full(date),
                            rust_pyfunc::genedp_d08_phylo_tree::N_FACTORS,
                            "genedp_d08_phylo_tree",
                        )
                    } else if pipeline_name == "genedp_d09_hgt" {
                        flat_from_res(
                            rust_pyfunc::genedp_d09_hgt::compute_genedp_d09_hgt_full(date),
                            rust_pyfunc::genedp_d09_hgt::N_FACTORS,
                            "genedp_d09_hgt",
                        )
                    } else if pipeline_name == "genedp_d07_msa" {
                        flat_from_res(
                            rust_pyfunc::genedp_d07_msa::compute_genedp_d07_msa_full(date),
                            rust_pyfunc::genedp_d07_msa::N_FACTORS,
                            "genedp_d07_msa",
                        )
                    } else if pipeline_name == "genedp_d13_assembly" {
                        flat_from_res(
                            rust_pyfunc::genedp_d13_assembly::compute_genedp_d13_assembly_full(date),
                            rust_pyfunc::genedp_d13_assembly::N_FACTORS,
                            "genedp_d13_assembly",
                        )
                    } else if pipeline_name == "genedp_d06_lead_lag" {
                        flat_from_res(
                            rust_pyfunc::genedp_d06_lead_lag::compute_genedp_d06_lead_lag_full(date),
                            rust_pyfunc::genedp_d06_lead_lag::N_FACTORS,
                            "genedp_d06_lead_lag",
                        )
                    } else if let Some(series) = pipeline_name.strip_prefix("okay_") {
                        match rust_pyfunc::okay_database::dispatch_cross(series, date) {
                            Some((codes, vals)) => CrossOut::Flat(codes, vals),
                            None => CrossOut::Batch(Vec::new()),
                        }
                    } else {
                        CrossOut::Batch(if pipeline_name == "minute_example" {
                            crate_logic::pipeline_minute_example(date, expected_len)
                        } else if pipeline_name == "minute_capm" {
                            crate_logic::pipeline_minute_capm(date, expected_len)
                        } else if pipeline_name == "relaynet_six_people" {
                            pipeline_relaynet_six_people(date, expected_len)
                        } else if pipeline_name == "cross_section_example" {
                            pipeline_cross_section_example(date, expected_len)
                        } else if pipeline_name == "lfsr_leak_ext1" {
                            pipeline_lfsr_leak_ext1(date, expected_len)
                        } else if pipeline_name == "lfsr_ext2" {
                            pipeline_lfsr_ext2(date, expected_len)
                        } else if pipeline_name == "orderflow_ctx" {
                            pipeline_orderflow_ctx(date, expected_len)
                        } else if pipeline_name == "orderflow_ctx_v2" {
                            pipeline_orderflow_ctx_v2(date, expected_len)
                        } else if pipeline_name == "relaynet" {
                            pipeline_relaynet(date, expected_len)
                        } else if pipeline_name == "dijkstra" {
                            pipeline_dijkstra(date, expected_len)
                        } else if pipeline_name == "peaks" {
                            pipeline_peaks(date, expected_len)
                        } else if pipeline_name == "pair_interaction" {
                            pipeline_pair_interaction(date, expected_len)
                        } else if pipeline_name == "yupei_dist" {
                            pipeline_yupei_dist(date, expected_len)
                        } else if pipeline_name == "yupei_dist_lite" {
                            pipeline_yupei_dist_lite(date, expected_len)
                        } else if pipeline_name == "yupei_pair_split" {
                            pipeline_yupei_pair_split(date, expected_len)
                        } else if pipeline_name == "yupei_gpt" {
                            pipeline_yupei_gpt(date, expected_len)
                        } else if pipeline_name == "yupei_gpt_temporal" {
                            pipeline_yupei_gpt_temporal(date, expected_len)
                        } else if pipeline_name == "yupei_multi_v5" {
                            pipeline_yupei_multi_v5(date, expected_len)
                        } else if pipeline_name == "yupei_union_all" {
                            pipeline_yupei_union_all(date, expected_len)
                        } else if pipeline_name == "yupei_union_trim" {
                            pipeline_yupei_union_trim(date, expected_len)
                        } else if pipeline_name == "yhyb" {
                            pipeline_yhyb(date, expected_len)
                        } else if pipeline_name == "yhyb_indtop" {
                            pipeline_yhyb_indtop(date, expected_len)
                        } else if pipeline_name == "long_order" {
                            pipeline_long_order(date, expected_len)
                        } else if pipeline_name == "microstructure_capm" {
                            pipeline_microstructure_capm(date, expected_len)
                        } else if pipeline_name == "switch_moment" {
                            pipeline_switch_moment(date, expected_len)
                        } else if pipeline_name == "multi_factor_capm" {
                            pipeline_multi_factor_capm(date, expected_len)
                        } else if pipeline_name == "urgency" {
                            pipeline_urgency(date, expected_len)
                        } else if pipeline_name == "urgency_ext_cluster" {
                            pipeline_urgency_ext_cluster(date, expected_len)
                        } else if pipeline_name == "qhsk_anneal" {
                            pipeline_qhsk_anneal(date, expected_len)
                        } else if pipeline_name == "drop_event" {
                            pipeline_drop_event(date, expected_len)
                        } else if pipeline_name == "hot_stock_pool" {
                            pipeline_hot_stock_pool(date, expected_len)
                        } else if pipeline_name == "hot_stock_pool_v2" {
                            pipeline_hot_stock_pool_v2(date, expected_len)
                        } else if pipeline_name == "hot_pool_ind" {
                            pipeline_hot_pool_ind(date, expected_len)
                        } else if pipeline_name == "vsld" {
                            pipeline_vsld(date, expected_len)
                        } else if pipeline_name == "anneal_cross_peer" {
                            pipeline_anneal_cross_peer(date, expected_len)
                        } else if pipeline_name == "anneal_cross_peer_v2" {
                            pipeline_anneal_cross_peer_v2(date, expected_len)
                        } else if pipeline_name == "anneal_cross_peer_v3_profile" {
                            pipeline_anneal_cross_peer_v3_profile(date, expected_len)
                        } else if pipeline_name == "anneal_cross_peer_v3" {
                            pipeline_anneal_cross_peer_v3(date, expected_len)
                        } else {
                            Vec::new()
                        })
                    }
                }));

                match result {
                    Ok(CrossOut::Flat(codes, vals)) => {
                        let shm_written = shm_slot
                            .as_mut()
                            .and_then(|s| s.write_day_flat(&codes, &vals, expected_len).ok().flatten());
                        let msg = match shm_written {
                            Some((slot_cap, used_bytes)) => {
                                drop(vals);
                                drop(codes);
                                ResultMessage::ShmMinuteBatch {
                                    date,
                                    slot_cap,
                                    used_bytes,
                                }
                            }
                            None => {
                                let batch: Vec<TaskResult> = vals
                                    .chunks(expected_len)
                                    .zip(codes.into_iter())
                                    .map(|(facs, code)| TaskResult {
                                        date,
                                        code,
                                        timestamp: 0,
                                        facs: facs.to_vec(),
                                    })
                                    .collect();
                                ResultMessage::MinuteBatch(batch)
                            }
                        };
                        if ipc_write_result(&mut writer, &msg).is_err() {
                            break;
                        }
                    }
                    Ok(CrossOut::Batch(batch)) => {
                        let shm_written = shm_slot
                            .as_mut()
                            .and_then(|s| s.write_day_batch(&batch, expected_len).ok().flatten());
                        let msg = match shm_written {
                            Some((slot_cap, used_bytes)) => {
                                drop(batch);
                                ResultMessage::ShmMinuteBatch {
                                    date,
                                    slot_cap,
                                    used_bytes,
                                }
                            }
                            None => ResultMessage::MinuteBatch(batch),
                        };
                        if ipc_write_result(&mut writer, &msg).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = ipc_write_result(
                            &mut writer,
                            &ResultMessage::Error {
                                date,
                                code: String::new(),
                                msg: "minute pipeline panic".to_string(),
                            },
                        );
                    }
                }
            }
            Ok(Some(TaskMessage::Shutdown)) | Ok(None) => break,
            Ok(Some(TaskMessage::Init { .. })) => {
                eprintln!("worker: 意外收到第二个 Init，忽略");
                continue;
            }
            Err(_) => {
                eprintln!("worker: 读取任务失败，退出");
                break;
            }
        }
    }
}

/// 分钟 pipeline 分发逻辑（内联在 worker 中，避免跨 crate 依赖具体因子模块）。
mod crate_logic {
    use rust_pyfunc::backup_reader::TaskResult;
    use rust_pyfunc::minute_capm_metrics;
    use rust_pyfunc::minute_example_metrics;

    /// 分钟示例因子：返回整天全市场的 TaskResult 列表。
    pub fn pipeline_minute_example(date: i64, expected_len: usize) -> Vec<TaskResult> {
        match minute_example_metrics::compute_minute_example_full(date) {
            Ok((codes, vals)) => {
                // fan-out: codes × vals → Vec<TaskResult>
                let n_factors = expected_len;
                vals.chunks(n_factors)
                    .zip(codes.iter())
                    .map(|(facs, code)| TaskResult {
                        date,
                        code: code.clone(),
                        timestamp: 0,
                        facs: facs.to_vec(),
                    })
                    .collect()
            }
            Err(e) => {
                eprintln!("minute_example error [{date}]: {e:?}");
                Vec::new()
            }
        }
    }

    /// 两阶段分钟 CAPM：返回全市场逐股日内均值。
    pub fn pipeline_minute_capm(date: i64, expected_len: usize) -> Vec<TaskResult> {
        if expected_len != minute_capm_metrics::N_FACTORS {
            eprintln!(
                "minute_capm expected_len 错误 [{date}]: {expected_len} != {}",
                minute_capm_metrics::N_FACTORS
            );
            return Vec::new();
        }
        match minute_capm_metrics::compute_minute_capm_full(date) {
            Ok((codes, vals)) => vals
                .chunks(expected_len)
                .zip(codes.iter())
                .map(|(facs, code)| TaskResult {
                    date,
                    code: code.clone(),
                    timestamp: 0,
                    facs: facs.to_vec(),
                })
                .collect(),
            Err(e) => {
                eprintln!("minute_capm error [{date}]: {e:?}");
                Vec::new()
            }
        }
    }
}
