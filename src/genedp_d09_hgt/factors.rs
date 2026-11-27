//! 全量 22,608 个基因水平转移（HGT）因子的命名、横截面供体匹配与逐股降维合成。
//! 全部降维合成 100% 在 Rust 内完成，与沙箱极限压速版逐位等价。

use super::hgt_dp::*;
use super::letters::*;
use crate::features_core;
use rayon::prelude::*;

pub const N_FEAT_TIME: usize = 48;
pub const N_FEAT_VOL: usize = 20;
pub const N_WIN_EXTRA: usize = 12; // 3 粒度 × 3 朴素对照 + 3 跨字母表综合
pub const PER_WIN: usize = N_TIME_STREAMS * N_FEAT_TIME + N_VOL_STREAMS * N_FEAT_VOL + N_WIN_EXTRA; // 1152 + 160 + 12 = 1324

pub const KEY_TIME_OFFS: [usize; 18] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 18, 19, 23, 30, 32, 40];
pub const KEY_VOL_OFFS: [usize; 10] = [0, 1, 2, 4, 7, 9, 10, 12, 13, 17];
pub const KEY_WIN_COUNT: usize = N_TIME_STREAMS * KEY_TIME_OFFS.len() + N_VOL_STREAMS * KEY_VOL_OFFS.len() + 3; // 432 + 80 + 3 = 515

pub const N_RAW_3WIN: usize = 3 * PER_WIN; // 3972
pub const N_DIFF_3WIN: usize = 3 * PER_WIN; // 3972
pub const N_CS_TRANS: usize = 6 * KEY_WIN_COUNT * 4; // 3090 * 4 = 12360
pub const N_D1_RAW: usize = 3 * N_STREAMS * 8; // 3 * 32 * 8 = 768
pub const N_D1_GRP: usize = N_D1_RAW * 2; // 1536
pub const N_FACTORS: usize = N_RAW_3WIN + N_DIFF_3WIN + N_CS_TRANS + N_D1_RAW + N_D1_GRP; // 22608

const _: () = assert!(N_FACTORS == 22_608);

pub const TIME_FEAT_NAMES: [&str; N_FEAT_TIME] = [
    // 模块A：纵向背离 × 横向吻合核心得分 (12)
    "vert_self_lc",
    "vert_ind_lc",
    "vert_gc_dev",
    "horz_ind_best",
    "horz_act_best",
    "horz_cap_best",
    "horz_top3_mean",
    "hgt_alien_self",
    "hgt_alien_ind",
    "hgt_alien_dual",
    "hgt_comp_syn",
    "hgt_dp_gain",
    // 模块B：严格空位对照与空位敏感度 (6)
    "tight_vert_self",
    "tight_horz_best",
    "tight_hgt_dual",
    "tight_isl_span",
    "gap_sens_horz",
    "gap_rate_best",
    // 模块C：外源基因岛空间分布与两档门槛统计 (12)
    "isl_m1_span",
    "isl_m1_turn_sh",
    "isl_m1_cnt",
    "isl_m1_max_len",
    "isl_m1_center",
    "isl_m2_span",
    "isl_m2_turn_sh",
    "isl_m2_max_len",
    "best_aln_span",
    "best_aln_ident",
    "best_aln_turn_sh",
    "best_aln_gc_loc",
    // 模块D：供体溯源、跨行业多样性熵与领先滞后时差 (10)
    "donor_ind_ent",
    "donor_top1_conc",
    "donor_lead_lag",
    "donor_lead_abs",
    "donor_w_lag",
    "donor_prior_sh",
    "donor_sync_sh",
    "donor_cap_diff",
    "donor_turn_diff",
    "cross_cap_excess",
    // 模块E：外源岛内外量价冲击差与横截面供体输出影响力 (8)
    "isl_imb_diff",
    "isl_ret_diff",
    "isl_amp_ratio",
    "isl_big_diff",
    "isl_ret_share",
    "as_donor_cnt",
    "as_donor_ind_ent",
    "net_rcpt_minus_donor",
];

pub const VOL_FEAT_NAMES: [&str; N_FEAT_VOL] = [
    "vert_self_lc",
    "vert_ind_lc",
    "vert_gc_dev",
    "horz_ind_best",
    "horz_act_best",
    "horz_cap_best",
    "horz_top3_mean",
    "hgt_alien_self",
    "hgt_alien_ind",
    "hgt_alien_dual",
    "hgt_comp_syn",
    "tight_hgt_dual",
    "isl_m1_span",
    "isl_m1_turn_sh",
    "isl_m2_span",
    "best_aln_span",
    "best_aln_ident",
    "donor_ind_ent",
    "donor_cap_diff",
    "net_rcpt_minus_donor",
];

pub const D1_FEAT_NAMES: [&str; 8] = [
    "d1_vert_ind_lc",
    "d1_horz_ind_best",
    "d1_hgt_alien_ind",
    "d1_isl_m1_span",
    "d1_isl_m1_turn_sh",
    "d1_donor_ind_ent",
    "d1_best_aln_ident",
    "d1_as_donor_cnt",
];

fn single_win_names(win_tag: &str, specs: &[StreamSpec; N_STREAMS]) -> Vec<String> {
    let mut v = Vec::with_capacity(PER_WIN);
    for si in 0..N_TIME_STREAMS {
        let st = stream_tag(specs[si]);
        for fnm in TIME_FEAT_NAMES {
            v.push(format!("{win_tag}_{st}_{fnm}"));
        }
    }
    for si in N_TIME_STREAMS..N_STREAMS {
        let st = stream_tag(specs[si]);
        for fnm in VOL_FEAT_NAMES {
            v.push(format!("{win_tag}_{st}_{fnm}"));
        }
    }
    for gi in 0..3 {
        let g = gi + 1;
        v.push(format!("{win_tag}_t{g}_naive_self_volcorr"));
        v.push(format!("{win_tag}_t{g}_naive_ind_retcorr"));
        v.push(format!("{win_tag}_t{g}_naive_xind_maxcorr"));
    }
    v.push(format!("{win_tag}_synth_multi_alpha_hgt_mean"));
    v.push(format!("{win_tag}_synth_multi_alpha_hgt_std"));
    v.push(format!("{win_tag}_synth_trade_book_isl_cooccur"));
    assert_eq!(v.len(), PER_WIN);
    v
}

pub fn key_offsets_in_win() -> Vec<usize> {
    let mut offs = Vec::with_capacity(KEY_WIN_COUNT);
    for si in 0..N_TIME_STREAMS {
        let base = si * N_FEAT_TIME;
        for &k in KEY_TIME_OFFS.iter() {
            offs.push(base + k);
        }
    }
    for vi in 0..N_VOL_STREAMS {
        let base = N_TIME_STREAMS * N_FEAT_TIME + vi * N_FEAT_VOL;
        for &k in KEY_VOL_OFFS.iter() {
            offs.push(base + k);
        }
    }
    let extra_base = N_TIME_STREAMS * N_FEAT_TIME + N_VOL_STREAMS * N_FEAT_VOL + 9;
    offs.push(extra_base);
    offs.push(extra_base + 1);
    offs.push(extra_base + 2);
    assert_eq!(offs.len(), KEY_WIN_COUNT);
    offs
}

pub fn factor_names() -> Vec<String> {
    let specs = stream_specs();
    let mut names = Vec::with_capacity(N_FACTORS);
    for &(w, _) in WINDOWS.iter() {
        names.extend(single_win_names(w, &specs));
    }
    let base_win0 = single_win_names("w", &specs);
    for dtag in ["pm_minus_all", "tail_minus_all", "tail_minus_pm"] {
        for item in &base_win0 {
            let rest = item.splitn(2, '_').nth(1).unwrap();
            names.push(format!("{dtag}_{rest}"));
        }
    }
    let koffs = key_offsets_in_win();
    for cstag in ["indx", "capx", "liqx", "csrk"] {
        for blk in 0..6 {
            let blk_base = blk * PER_WIN;
            for &ko in &koffs {
                names.push(format!("{}_{cstag}", names[blk_base + ko]));
            }
        }
    }
    let d1_start = names.len();
    for &(w, _) in WINDOWS.iter() {
        for si in 0..N_STREAMS {
            let st = stream_tag(specs[si]);
            for dn in D1_FEAT_NAMES {
                names.push(format!("{w}_{st}_{dn}"));
            }
        }
    }
    let d1_end = names.len();
    assert_eq!(d1_end - d1_start, N_D1_RAW);
    for gtag in ["indx", "liqx"] {
        for idx in d1_start..d1_end {
            names.push(format!("{}_{gtag}", names[idx]));
        }
    }
    assert_eq!(names.len(), N_FACTORS);
    names
}

/// 申万 1..=31 行业共识模板数据
struct IndTemplates {
    /// 每个行业 1..=31 在逐格 t 上的字母频数 [32][L][10]
    counts: Vec<Vec<[u16; ALPHA_CAP]>>,
    /// 预计算 O(1) 留一法辅助表：非静默总数、众数字母、众数频数、次众数频数
    tot_nz: Vec<Vec<u16>>,
    top1_a: Vec<Vec<u8>>,
    top1_c: Vec<Vec<u16>>,
    top2_c: Vec<Vec<u16>>,
    /// 每个行业的完整多数票模板（供异行业使用）
    full_tpl: [EncodedStream; 32],
    /// 预先按 (shock desc, li asc) 排好序的全部有效行业领航股 (gu, li)
    sorted_leaders: Vec<(usize, usize)>,
    ind_valid_cnt: [usize; 32],
}

fn fill_encoded_stats(seq: &[u8], out: &mut EncodedStream) {
    let mut counts = [0.5f64; 9];
    let mut active_cnt = 0usize;
    let mut prev_nz: u8 = 0;
    let (mut stay_a, mut stay_b, mut pairs) = (0.0f64, 0.0f64, 0.0f64);
    for &x in seq {
        if (1..=9).contains(&x) {
            active_cnt += 1;
            counts[(x - 1) as usize] += 1.0;
            if prev_nz >= 1 {
                let (pa, pb) = ((prev_nz - 1) / 3, (prev_nz - 1) % 3);
                let (ca, cb) = ((x - 1) / 3, (x - 1) % 3);
                if pa == ca {
                    stay_a += 1.0;
                }
                if pb == cb {
                    stay_b += 1.0;
                }
                pairs += 1.0;
            }
            prev_nz = x;
        }
    }
    let tot: f64 = counts.iter().sum();
    for k in 0..9 {
        out.bg_prob[k] = counts[k] / tot;
    }
    out.active_cnt = active_cnt;
    out.bg_stay_a = if pairs > 0.0 { stay_a / pairs } else { 1.0 / 3.0 };
    out.bg_stay_b = if pairs > 0.0 { stay_b / pairs } else { 1.0 / 3.0 };
}

fn build_encoded_from_seq(seq: Vec<u8>) -> EncodedStream {
    let mut out = EncodedStream {
        seq: Vec::new(),
        active_cnt: 0,
        bg_prob: [1.0 / 9.0; 9],
        bg_stay_a: 1.0 / 3.0,
        bg_stay_b: 1.0 / 3.0,
    };
    fill_encoded_stats(&seq, &mut out);
    out.seq = seq;
    out
}

fn build_ind_templates_slice<'a>(
    l: usize,
    ind: &[i32],
    active_mask: &[bool],
    shock_scores: &[f64],
    streams: &[Option<&'a EncodedStream>],
) -> IndTemplates {
    let mut counts = vec![vec![[0u16; ALPHA_CAP]; l]; 32];
    let mut leader_idx = [usize::MAX; 32];
    let mut leader_sc = [f64::NEG_INFINITY; 32];
    let mut ind_valid_cnt = [0usize; 32];

    for i in 0..streams.len() {
        let g = ind[i];
        if !(1..=31).contains(&g) || !active_mask[i] {
            continue;
        }
        let Some(es) = streams[i] else { continue };
        let gu = g as usize;
        ind_valid_cnt[gu] += 1;
        let cg = &mut counts[gu];
        let seq = &es.seq;
        for t in 0..l {
            let x = unsafe { *seq.get_unchecked(t) as usize };
            cg[t][x] = cg[t][x].saturating_add(1);
        }
        let sc = shock_scores[i];
        if sc.is_finite() && sc > leader_sc[gu] {
            leader_sc[gu] = sc;
            leader_idx[gu] = i;
        }
    }

    let mut tot_nz = vec![Vec::new(); 32];
    let mut top1_a = vec![Vec::new(); 32];
    let mut top1_c = vec![Vec::new(); 32];
    let mut top2_c = vec![Vec::new(); 32];

    let full_tpl: [EncodedStream; 32] = std::array::from_fn(|gu| {
        if gu == 0 || ind_valid_cnt[gu] < 3 {
            return EncodedStream::default();
        }
        let mut seq = vec![0u8; l];
        let mut t_nz = vec![0u16; l];
        let mut t_a1 = vec![1u8; l];
        let mut t_c1 = vec![0u16; l];
        let mut t_c2 = vec![0u16; l];
        let cg = &counts[gu];
        let vc = ind_valid_cnt[gu];
        for t in 0..l {
            let row = &cg[t];
            let mut nz_sum = 0u16;
            let mut best_a = 1u8;
            let mut best_c = 0u16;
            let mut sec_c = 0u16;
            for a in 1..ALPHA_CAP {
                let c = row[a];
                nz_sum += c;
                if c > best_c {
                    sec_c = best_c;
                    best_c = c;
                    best_a = a as u8;
                } else if c > sec_c {
                    sec_c = c;
                }
            }
            t_nz[t] = nz_sum;
            t_a1[t] = best_a;
            t_c1[t] = best_c;
            t_c2[t] = sec_c;
            if (nz_sum as usize) * 4 >= vc {
                seq[t] = best_a;
            }
        }
        tot_nz[gu] = t_nz;
        top1_a[gu] = t_a1;
        top1_c[gu] = t_c1;
        top2_c[gu] = t_c2;
        build_encoded_from_seq(seq)
    });

    let mut ldr_tmp: Vec<(f64, usize, usize)> = Vec::with_capacity(31);
    for gu in 1..=31 {
        let li = leader_idx[gu];
        if li != usize::MAX {
            ldr_tmp.push((shock_scores[li], li, gu));
        }
    }
    ldr_tmp.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let sorted_leaders: Vec<(usize, usize)> = ldr_tmp.into_iter().map(|(_, li, gu)| (gu, li)).collect();

    IndTemplates {
        counts,
        tot_nz,
        top1_a,
        top1_c,
        top2_c,
        full_tpl,
        sorted_leaders,
        ind_valid_cnt,
    }
}

/// 留一法生成目标股自身的行业常规模板（零堆分配复用 out，>98% 时刻 O(1) 众数判定）
#[inline]
fn make_loo_ind_tpl_into(tpls: &IndTemplates, gu: usize, own_seq: &[u8], out: &mut EncodedStream) {
    let l = own_seq.len();
    let n_other = tpls.ind_valid_cnt[gu].saturating_sub(1);
    if n_other < 3 {
        out.seq.clear();
        out.active_cnt = 0;
        return;
    }
    out.seq.resize(l, 0);
    let cnt_g = &tpls.counts[gu];
    let t_nz = &tpls.tot_nz[gu];
    let t_a1 = &tpls.top1_a[gu];
    let t_c1 = &tpls.top1_c[gu];
    let t_c2 = &tpls.top2_c[gu];
    for t in 0..l {
        let own_a = own_seq[t];
        let nz_sum = t_nz[t].saturating_sub(if own_a != 0 { 1 } else { 0 }) as usize;
        if nz_sum * 4 < n_other {
            out.seq[t] = 0;
        } else if own_a != t_a1[t] || t_c1[t] > t_c2[t] + 1 {
            out.seq[t] = t_a1[t];
        } else {
            let row = &cnt_g[t];
            let own_u = own_a as usize;
            let mut best_a = 1u8;
            let mut best_c = 0u16;
            for a in 1..ALPHA_CAP {
                let c = row[a].saturating_sub(if a == own_u { 1 } else { 0 });
                if c > best_c {
                    best_c = c;
                    best_a = a as u8;
                }
            }
            out.seq[t] = best_a;
        }
    }
    let mut counts = [0.5f64; 9];
    let mut active_cnt = 0usize;
    let mut prev_nz: u8 = 0;
    let (mut stay_a, mut stay_b, mut pairs) = (0.0f64, 0.0f64, 0.0f64);
    for &x in &out.seq {
        if (1..=9).contains(&x) {
            active_cnt += 1;
            counts[(x - 1) as usize] += 1.0;
            if prev_nz >= 1 {
                let (pa, pb) = ((prev_nz - 1) / 3, (prev_nz - 1) % 3);
                let (ca, cb) = ((x - 1) / 3, (x - 1) % 3);
                if pa == ca {
                    stay_a += 1.0;
                }
                if pb == cb {
                    stay_b += 1.0;
                }
                pairs += 1.0;
            }
            prev_nz = x;
        }
    }
    let tot: f64 = counts.iter().sum();
    for k in 0..9 {
        out.bg_prob[k] = counts[k] / tot;
    }
    out.active_cnt = active_cnt;
    out.bg_stay_a = if pairs > 0.0 { stay_a / pairs } else { 1.0 / 3.0 };
    out.bg_stay_b = if pairs > 0.0 { stay_b / pairs } else { 1.0 / 3.0 };
}

/// 单只股票在单条序列流上的输出 + 供体归约记录
#[derive(Clone)]
pub struct StreamStockOut {
    pub vals: Vec<f32>,         // 时间钟 48 列，成交量钟 20 列（昨日路径为空 Vec）
    pub d1_base: [f32; 8],      // 用于与昨日同指标相减构造跨日差
    pub isl_m1_mask: Vec<bool>, // 用于跨字母表岛共现计算（仅保留几个代表流）
    /// 向哪些异行业供体池股票贡献了有效外源引用（最多 8 条，定长零堆分配）
    pub donor_refs: [(u32, u8, f32); 8],
    pub donor_ref_len: u8,
}

impl Default for StreamStockOut {
    fn default() -> Self {
        Self {
            vals: Vec::new(),
            d1_base: [f32::NAN; 8],
            isl_m1_mask: Vec::new(),
            donor_refs: [(0, 0, 0.0); 8],
            donor_ref_len: 0,
        }
    }
}

#[derive(Default)]
struct StreamWorkerScratch {
    sw: SwScratch,
    hits: Vec<u16>,
    loo_stream: EncodedStream,
    mask_a: Vec<bool>,
    pos_horz: Vec<f32>,
    pos_vert: Vec<f32>,
    cand_buf: Vec<(usize, f64, bool)>, // (stock_idx, excess, is_cross_cap)
}

/// 选择当日该时段的异动供体池（最多 240 只：全市场综合异动 Top 160 + 大盘层 Top 40 + 小盘层 Top 40，升序稳定平局）
fn select_donor_pool(
    n_stocks: usize,
    active_mask: &[bool],
    ind: &[i32],
    cap_tier: &[i32],
    shock_scores: &[f64],
) -> Vec<usize> {
    let mut all_valid: Vec<usize> = (0..n_stocks)
        .filter(|&i| active_mask[i] && (1..=31).contains(&ind[i]) && shock_scores[i].is_finite())
        .collect();
    all_valid.sort_by(|&a, &b| shock_scores[b].total_cmp(&shock_scores[a]).then(a.cmp(&b)));

    let mut chosen = vec![false; n_stocks];
    let mut pool = Vec::with_capacity(240);
    for &idx in all_valid.iter().take(160) {
        chosen[idx] = true;
        pool.push(idx);
    }
    let mut big_cnt = 0usize;
    for &idx in &all_valid {
        if !chosen[idx] && cap_tier[idx] == 2 {
            chosen[idx] = true;
            pool.push(idx);
            big_cnt += 1;
            if big_cnt >= 40 {
                break;
            }
        }
    }
    let mut sml_cnt = 0usize;
    for &idx in &all_valid {
        if !chosen[idx] && cap_tier[idx] == 0 {
            chosen[idx] = true;
            pool.push(idx);
            sml_cnt += 1;
            if sml_cnt >= 40 {
                break;
            }
        }
    }
    pool.sort_unstable();
    pool
}

#[allow(clippy::too_many_arguments)]
fn compute_one_stream_all_stocks(
    wi: usize,
    si: usize,
    spec: StreamSpec,
    today_days: &[Option<StockDayPrepared>],
    yest_days: Option<&[Option<StockDayPrepared>]>, // 若为 None 表示正在计算昨日自身的单日横向特征（用于跨日差 d1_*）
    ind: &[i32],
    cap_tier: &[i32],
    cap_pct: &[f64],
    turn_pct: &[f64],
    cxl_ok: &[bool],
) -> Vec<StreamStockOut> {
    let n_stocks = today_days.len();
    let l = stream_len(wi, spec);
    let min_act = (l / 18).max(8);
    let n_feat = if !spec.is_vol_clock { N_FEAT_TIME } else { N_FEAT_VOL };

    let mut streams: Vec<Option<&EncodedStream>> = Vec::with_capacity(n_stocks);
    let mut active_mask = vec![false; n_stocks];
    let mut shock_scores = vec![f64::NAN; n_stocks];

    for i in 0..n_stocks {
        if spec.alpha == AL_CXL && !cxl_ok[i] {
            streams.push(None);
            continue;
        }
        if let Some(ref d) = today_days[i] {
            let es = &d.wins[wi].streams[si];
            let ok = es.active_cnt >= min_act;
            active_mask[i] = ok;
            shock_scores[i] = d.wins[wi].act_shock_score;
            streams.push(if ok { Some(es) } else { None });
        } else {
            streams.push(None);
        }
    }

    let tpls = build_ind_templates_slice(l, ind, &active_mask, &shock_scores, &streams);
    // 构建 31 个行业模板的 3-mer 索引（用于快速筛选 Top-16 异行业常规模板）
    let empty_slice: &[u8] = &[];
    let tpl_indices: Vec<usize> = (1..=31).collect();
    let tpl_seq_refs: Vec<&[u8]> = (0..32)
        .map(|gu| {
            if gu >= 1 && tpls.full_tpl[gu].active_cnt >= min_act / 2 {
                tpls.full_tpl[gu].seq.as_slice()
            } else {
                empty_slice
            }
        })
        .collect();
    let tpl_kmer_idx = KmerDonorIndex::build_from_seqs(&tpl_indices, &tpl_seq_refs);

    let donor_pool = select_donor_pool(n_stocks, &active_mask, ind, cap_tier, &shock_scores);
    let seq_refs: Vec<&[u8]> = (0..n_stocks)
        .map(|i| streams[i].map(|e| e.seq.as_slice()).unwrap_or(empty_slice))
        .collect();
    let kmer_idx = KmerDonorIndex::build_from_seqs(&donor_pool, &seq_refs);

    let is_today = yest_days.is_some();
    // 逐股计算闭包（大流使用嵌套 Rayon work-stealing 防长尾；小流直接顺序避免分发开销）
    let eval_stock = |w: &mut StreamWorkerScratch, i: usize| -> StreamStockOut {
        let mut out = StreamStockOut {
            vals: if is_today { vec![f32::NAN; n_feat] } else { Vec::new() },
            d1_base: [f32::NAN; 8],
            isl_m1_mask: Vec::new(),
            donor_refs: [(0, 0, 0.0); 8],
            donor_ref_len: 0,
        };
        let Some(es_today) = streams[i] else { return out };
        let my_ind = ind[i];
        if !(1..=31).contains(&my_ind) {
            return out;
        }
        let my_gu = my_ind as usize;
        let norm_scale = MAX_MATCH_SCORE * (l as f64);

        // 1. 纵向基线 A：自身昨日序列（仅当 yest_days 存在时）
        let mut vert_self_raw = f64::NAN;
        let mut vert_self_exc = 0.0f64;
        let mut tight_vert_self = f64::NAN;
        let mut vert_gc_dev = f64::NAN;
        let mut null_s_val = 0.0f64;
        w.pos_vert.clear();
        w.pos_vert.resize(l, 0.0);

        let mut yest_es_opt: Option<&EncodedStream> = None;
        if let Some(yd_slice) = yest_days {
            if let Some(Some(ref yd)) = yd_slice.get(i) {
                let ey = &yd.wins[wi].streams[si];
                if ey.active_cnt >= min_act {
                    yest_es_opt = Some(ey);
                    let aln1 = sw_local_trace(&es_today.seq, &ey.seq, None, OPEN_LOOSE, EXT_LOOSE, &mut w.sw, false);
                    let null_s = analytical_null_max(es_today, ey);
                    null_s_val = null_s;
                    vert_self_raw = (aln1.score as f64) / norm_scale;
                    vert_self_exc = ((aln1.score as f64) - null_s) / norm_scale;
                    if aln1.i1 > aln1.i0 {
                        let per_bar = (aln1.score as f32) / ((aln1.i1 - aln1.i0).max(1) as f32);
                        for p in aln1.i0..aln1.i1 {
                            if per_bar > w.pos_vert[p] {
                                w.pos_vert[p] = per_bar;
                            }
                        }
                        // 次优纵向岛回溯，确保全段纵向继承区间都被覆盖，不误把纵向延续段当外源岛
                        w.mask_a.clear();
                        w.mask_a.resize(l, false);
                        for p in aln1.i0..aln1.i1 {
                            w.mask_a[p] = true;
                        }
                        let aln2 = sw_local_trace(&es_today.seq, &ey.seq, Some(&w.mask_a), OPEN_LOOSE, EXT_LOOSE, &mut w.sw, false);
                        if (aln2.score as f64) > null_s && aln2.i1 > aln2.i0 {
                            let pb2 = (aln2.score as f32) / ((aln2.i1 - aln2.i0).max(1) as f32);
                            for p in aln2.i0..aln2.i1 {
                                if pb2 > w.pos_vert[p] {
                                    w.pos_vert[p] = pb2;
                                }
                            }
                        }
                    }
                    vert_gc_dev = compositional_gc_deviation(es_today, ey);
                }
            }
        }

        // 2. 纵向基线 B：留一法本行业常规共识模板（零堆分配 + O(1) 快速路径）
        make_loo_ind_tpl_into(&tpls, my_gu, &es_today.seq, &mut w.loo_stream);
        let mut vert_ind_raw = f64::NAN;
        let mut vert_ind_exc = 0.0f64;
        let mut tight_vert_ind = 0.0f64;
        let mut null_i_val = 0.0f64;
        let has_own_ind = w.loo_stream.active_cnt >= min_act / 2;
        if has_own_ind {
            let aln_ind = sw_local_trace(&es_today.seq, &w.loo_stream.seq, None, OPEN_LOOSE, EXT_LOOSE, &mut w.sw, false);
            let null_i = analytical_null_max(es_today, &w.loo_stream);
            null_i_val = null_i;
            vert_ind_raw = (aln_ind.score as f64) / norm_scale;
            vert_ind_exc = ((aln_ind.score as f64) - null_i) / norm_scale;
            if aln_ind.i1 > aln_ind.i0 {
                let pb = (aln_ind.score as f32) / ((aln_ind.i1 - aln_ind.i0).max(1) as f32);
                for p in aln_ind.i0..aln_ind.i1 {
                    if pb > w.pos_vert[p] {
                        w.pos_vert[p] = pb;
                    }
                }
            }
        }

        // 3 & 4. 合并横向外源供体池 ①（最多 16 异行业模板）+ ②③（最多 16 个体供体）为单趟 32 车道 AVX-512 batch32
        let mut tpl_hits = [0u16; 32];
        tpl_kmer_idx.score_candidates(&es_today.seq, &mut tpl_hits[..tpl_kmer_idx.donor_stock_idx.len()]);
        let mut tpl_cands = [(0u16, 0usize); 31];
        let mut n_tpl_cands = 0usize;
        for (slot, &gu) in tpl_kmer_idx.donor_stock_idx.iter().enumerate() {
            if gu != my_gu && tpls.full_tpl[gu].active_cnt >= min_act / 2 {
                tpl_cands[n_tpl_cands] = (tpl_hits[slot], gu);
                n_tpl_cands += 1;
            }
        }
        tpl_cands[..n_tpl_cands].sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let n_ind = n_tpl_cands.min(16);
        let mut ind_gus = [0usize; 16];
        let mut batch_seqs: [&[u8]; 32] = [empty_slice; 32];
        for k in 0..n_ind {
            let gu = tpl_cands[k].1;
            ind_gus[k] = gu;
            batch_seqs[k] = &tpls.full_tpl[gu].seq;
        }

        w.hits.resize(kmer_idx.donor_stock_idx.len(), 0);
        kmer_idx.score_candidates(&es_today.seq, &mut w.hits);

        let my_cap = cap_tier[i];
        // 栈数组维护有序 Top-8 (act) 和 Top-4 (cap)，利用 donor_stock_idx 严格递增免全排序与堆分配
        let mut top_act = [(0u16, 0usize); 8];
        let mut n_act = 0usize;
        let mut top_cap = [(0u16, 0usize); 4];
        let mut n_cap = 0usize;

        for (slot, &d_idx) in kmer_idx.donor_stock_idx.iter().enumerate() {
            if d_idx == i || ind[d_idx] == my_ind || ind[d_idx] < 1 {
                continue;
            }
            let h = w.hits[slot];
            if n_act < 8 || h > top_act[7].0 {
                let mut pos = if n_act < 8 { n_act } else { 7 };
                if n_act < 8 {
                    n_act += 1;
                }
                while pos > 0 && h > top_act[pos - 1].0 {
                    top_act[pos] = top_act[pos - 1];
                    pos -= 1;
                }
                top_act[pos] = (h, d_idx);
            }
            if my_cap >= 0 && cap_tier[d_idx] >= 0 && cap_tier[d_idx] != my_cap {
                if n_cap < 4 || h > top_cap[3].0 {
                    let mut pos = if n_cap < 4 { n_cap } else { 3 };
                    if n_cap < 4 {
                        n_cap += 1;
                    }
                    while pos > 0 && h > top_cap[pos - 1].0 {
                        top_cap[pos] = top_cap[pos - 1];
                        pos -= 1;
                    }
                    top_cap[pos] = (h, d_idx);
                }
            }
        }

        let mut eval_donors = [0usize; 16];
        let mut n_eval_raw = 0usize;
        for k in 0..n_act {
            let d_idx = top_act[k].1;
            if !eval_donors[..n_eval_raw].contains(&d_idx) {
                eval_donors[n_eval_raw] = d_idx;
                n_eval_raw += 1;
            }
        }
        for k in 0..n_cap {
            let d_idx = top_cap[k].1;
            if n_eval_raw < 16 && !eval_donors[..n_eval_raw].contains(&d_idx) {
                eval_donors[n_eval_raw] = d_idx;
                n_eval_raw += 1;
            }
        }
        let mut ldr_added = 0usize;
        for &(gu, li) in &tpls.sorted_leaders {
            if gu != my_gu && li != i && ind[li] != my_ind {
                if n_eval_raw < 16 && !eval_donors[..n_eval_raw].contains(&li) {
                    eval_donors[n_eval_raw] = li;
                    n_eval_raw += 1;
                }
                ldr_added += 1;
                if ldr_added >= 6 {
                    break;
                }
            }
        }

        let mut valid_eval_donors = [0usize; 16];
        let mut n_eval = 0usize;
        for k in 0..n_eval_raw {
            let d_idx = eval_donors[k];
            if let Some(es_d) = streams[d_idx] {
                valid_eval_donors[n_eval] = d_idx;
                batch_seqs[n_ind + n_eval] = &es_d.seq;
                n_eval += 1;
            }
        }
        if n_eval == 0 {
            return out;
        }
        let batch_scores = sw_score_batch32(
            &es_today.seq,
            &batch_seqs[..n_ind + n_eval],
            OPEN_LOOSE,
            EXT_LOOSE,
            &mut w.sw,
        );

        let mut horz_ind_best = f64::NEG_INFINITY;
        for k in 0..n_ind {
            let itpl = &tpls.full_tpl[ind_gus[k]];
            let exc = ((batch_scores[k] as f64) - analytical_null_max(es_today, itpl)) / norm_scale;
            if exc > horz_ind_best {
                horz_ind_best = exc;
            }
        }
        if !horz_ind_best.is_finite() {
            horz_ind_best = 0.0;
        }

        w.cand_buf.clear();
        let mut horz_act_best = f64::NEG_INFINITY;
        let mut horz_cap_best = f64::NEG_INFINITY;
        let mut same_cap_best = f64::NEG_INFINITY;

        for slot_k in 0..n_eval {
            let d_idx = valid_eval_donors[slot_k];
            let es_d = streams[d_idx].unwrap();
            let sc = batch_scores[n_ind + slot_k];
            let null_d = analytical_null_max(es_today, es_d);
            let exc = ((sc as f64) - null_d) / norm_scale;
            let is_xcap = my_cap >= 0 && cap_tier[d_idx] >= 0 && cap_tier[d_idx] != my_cap;
            if exc > horz_act_best {
                horz_act_best = exc;
            }
            if is_xcap {
                if exc > horz_cap_best {
                    horz_cap_best = exc;
                }
            } else if exc > same_cap_best {
                same_cap_best = exc;
            }
            w.cand_buf.push((d_idx, exc, is_xcap));
        }

        if w.cand_buf.is_empty() {
            return out;
        }
        // 按 excess 降序、股票索引升序严格全序排列
        w.cand_buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let top_n3 = w.cand_buf.len().min(3);
        let horz_top3_mean: f64 = w.cand_buf[..top_n3].iter().map(|x| x.1).sum::<f64>() / (top_n3 as f64);
        let horz_overall_best = horz_act_best.max(horz_ind_best);

        let hgt_alien_self = if yest_es_opt.is_some() {
            horz_overall_best - vert_self_exc
        } else {
            f64::NAN
        };
        let hgt_alien_ind = horz_overall_best - vert_ind_exc;
        let hgt_alien_dual = if yest_es_opt.is_some() {
            horz_overall_best - vert_self_exc.max(vert_ind_exc)
        } else {
            hgt_alien_ind
        };
        let hgt_comp_syn = if vert_gc_dev.is_finite() {
            hgt_alien_dual * vert_gc_dev
        } else {
            f64::NAN
        };

        // 5. 对最佳外源供体做精确回溯（今日回溯前 2 名 + 次优岛，昨日仅回溯第 1 名）
        w.pos_horz.clear();
        w.pos_horz.resize(l, 0.0);
        let top_trace_k = if is_today { w.cand_buf.len().min(2) } else { 1 };
        let mut best_aln = LocalAln::default();
        let mut best_donor_idx = w.cand_buf[0].0;
        let mut tight_horz_best = f64::NEG_INFINITY;
        let mut tight_isl_bars = 0usize;

        let mut lag_w_sum = 0.0f64;
        let mut lag_w_tot = 0.0f64;
        let mut prior_w = 0.0f64;
        let mut sync_w = 0.0f64;

        for rank_k in 0..top_trace_k {
            let (d_idx, exc_k, _) = w.cand_buf[rank_k];
            let es_d = streams[d_idx].unwrap();
            let aln = sw_local_trace(&es_today.seq, &es_d.seq, None, OPEN_LOOSE, EXT_LOOSE, &mut w.sw, false);
            if rank_k == 0 {
                best_aln = aln;
                best_donor_idx = d_idx;
            }
            if aln.i1 > aln.i0 {
                let pb = (aln.score as f32) / ((aln.i1 - aln.i0).max(1) as f32);
                for p in aln.i0..aln.i1 {
                    if pb > w.pos_horz[p] {
                        w.pos_horz[p] = pb;
                    }
                }
                // 对第一名供体（今日）额外提取次优非重叠岛，覆盖多段迁移
                if is_today && rank_k == 0 {
                    w.mask_a.clear();
                    w.mask_a.resize(l, false);
                    for p in aln.i0..aln.i1 {
                        w.mask_a[p] = true;
                    }
                    let aln_sub = sw_local_trace(&es_today.seq, &es_d.seq, Some(&w.mask_a), OPEN_LOOSE, EXT_LOOSE, &mut w.sw, false);
                    let null_d = analytical_null_max(es_today, es_d);
                    if (aln_sub.score as f64) > null_d * 0.85 && aln_sub.i1 > aln_sub.i0 {
                        let pb2 = (aln_sub.score as f32) / ((aln_sub.i1 - aln_sub.i0).max(1) as f32);
                        for p in aln_sub.i0..aln_sub.i1 {
                            if pb2 > w.pos_horz[p] {
                                w.pos_horz[p] = pb2;
                            }
                        }
                    }
                }
                if is_today {
                    let mid_i = 0.5 * ((aln.i0 + aln.i1) as f64) / (l as f64);
                    let mid_j = 0.5 * ((aln.j0 + aln.j1) as f64) / (l as f64);
                    let lag = mid_i - mid_j;
                    let wt = (exc_k + 0.05).max(0.005);
                    lag_w_sum += wt * lag;
                    lag_w_tot += wt;
                    if lag > 0.05 {
                        prior_w += wt;
                    } else if lag.abs() <= 0.05 {
                        sync_w += wt;
                    }
                }
            }
        }

        // 今日全部严格空位 (TIGHT) 评分（昨日自身 + 本行业模板 + Top-2 供体，最多 4 条）单趟 8 车道 SSE/AVX 完成
        if is_today {
            let t_n = w.cand_buf.len().min(2);
            let mut t_seqs: [&[u8]; 8] = [empty_slice; 8];
            let mut nt_lanes = 0usize;
            let slot_vs = if let Some(ey) = yest_es_opt {
                let s = nt_lanes;
                t_seqs[s] = &ey.seq;
                nt_lanes += 1;
                Some(s)
            } else {
                None
            };
            let slot_vi = if has_own_ind {
                let s = nt_lanes;
                t_seqs[s] = &w.loo_stream.seq;
                nt_lanes += 1;
                Some(s)
            } else {
                None
            };
            let slot_h0 = nt_lanes;
            for tk in 0..t_n {
                t_seqs[nt_lanes] = &streams[w.cand_buf[tk].0].unwrap().seq;
                nt_lanes += 1;
            }
            let t_scs = sw_score_batch8(&es_today.seq, &t_seqs[..nt_lanes], OPEN_TIGHT, EXT_TIGHT, &mut w.sw);
            if let Some(s) = slot_vs {
                tight_vert_self = ((t_scs[s] as f64) - null_s_val) / norm_scale;
            }
            if let Some(s) = slot_vi {
                tight_vert_ind = ((t_scs[s] as f64) - null_i_val) / norm_scale;
            }
            let mut best_tk = 0usize;
            for tk in 0..t_n {
                let nd = analytical_null_max(es_today, streams[w.cand_buf[tk].0].unwrap());
                let te = ((t_scs[slot_h0 + tk] as f64) - nd) / norm_scale;
                if te > tight_horz_best {
                    tight_horz_best = te;
                    best_tk = tk;
                }
            }
            if !spec.is_vol_clock && tight_horz_best > 0.0 {
                let aln_t = sw_local_trace(
                    &es_today.seq,
                    &streams[w.cand_buf[best_tk].0].unwrap().seq,
                    None,
                    OPEN_TIGHT,
                    EXT_TIGHT,
                    &mut w.sw,
                    false,
                );
                tight_isl_bars = aln_t.i1.saturating_sub(aln_t.i0);
            }
        }
        if !tight_horz_best.is_finite() {
            tight_horz_best = 0.0;
        }
        let tight_vert_base = if tight_vert_self.is_finite() {
            tight_vert_self.max(tight_vert_ind)
        } else {
            tight_vert_ind
        };
        let tight_hgt_dual = tight_horz_best - tight_vert_base;

        // 最佳供体的不许错位同位置比对增益（仅今日时间钟需要）
        let hgt_dp_gain = if is_today && !spec.is_vol_clock {
            let best_es_d = streams[best_donor_idx].unwrap();
            let ug_best_raw = ungapped_local_same_pos(&es_today.seq, &best_es_d.seq);
            ((best_aln.score - ug_best_raw) as f64) / norm_scale
        } else {
            0.0
        };

        // 6. 供体行业香农熵与输出引用登记（取前 8 个正超额或最高供体）
        let top_ent_k = w.cand_buf.len().min(8);
        let mut ind_wt = [0.0f64; 32];
        let mut wt_sum = 0.0f64;
        for rank_k in 0..top_ent_k {
            let (d_idx, exc_k, _) = w.cand_buf[rank_k];
            let pos_w = (exc_k + 0.04).max(0.0);
            if pos_w > 0.0 {
                let dg = ind[d_idx] as usize;
                ind_wt[dg] += pos_w;
                wt_sum += pos_w;
                if exc_k > 0.0 && hgt_alien_dual > 0.0 {
                    let rlen = out.donor_ref_len as usize;
                    out.donor_refs[rlen] = (d_idx as u32, my_gu as u8, exc_k as f32);
                    out.donor_ref_len = (rlen + 1) as u8;
                }
            }
        }
        let (donor_ind_ent, donor_top1_conc) = if wt_sum > 1e-9 {
            let mut ent = 0.0f64;
            let mut max_p = 0.0f64;
            for gu in 1..=31 {
                if ind_wt[gu] > 0.0 {
                    let p = ind_wt[gu] / wt_sum;
                    ent -= p * p.ln();
                    if p > max_p {
                        max_p = p;
                    }
                }
            }
            (ent / (top_ent_k.max(2) as f64).ln(), max_p)
        } else {
            (0.0, 1.0)
        };

        // 7. 逐格扫描外源基因岛（昨日仅需 m1_bars 和 m1_turn）
        let day_win = &today_days[i].as_ref().unwrap().wins[wi];
        let bs = if !spec.is_vol_clock {
            &day_win.time_bars[spec.grain_idx]
        } else {
            &day_win.vol_bars[spec.grain_idx]
        };
        let tot_turn = day_win.total_turn;
        let lf = l as f64;
        let best_ident = if best_aln.aligned_pairs > 0 {
            (best_aln.matches as f64) / (best_aln.aligned_pairs as f64)
        } else {
            0.0
        };

        if !is_today {
            let mut m1_bars = 0usize;
            let mut m1_turn = 0.0f64;
            for t in 0..l {
                let hz = w.pos_horz[t];
                let vt = w.pos_vert[t];
                if es_today.seq[t] != 0 && hz >= 0.75 && (hz - vt) >= 0.15 {
                    m1_bars += 1;
                    m1_turn += bs.turn[t];
                }
            }
            let isl_m1_span = (m1_bars as f64) / lf;
            let isl_m1_turn_sh = if tot_turn > 0.0 { m1_turn / tot_turn } else { 0.0 };
            out.d1_base = [
                vert_ind_raw as f32,
                horz_ind_best as f32,
                hgt_alien_ind as f32,
                isl_m1_span as f32,
                isl_m1_turn_sh as f32,
                donor_ind_ent as f32,
                best_ident as f32,
                0.0,
            ];
            return out;
        }

        let mut m1_bars = 0usize;
        let mut m1_turn = 0.0f64;
        let mut m1_cnt = 0usize;
        let mut m1_max_run = 0usize;
        let mut m1_cur_run = 0usize;
        let mut m1_pos_sum = 0.0f64;

        let mut m2_bars = 0usize;
        let mut m2_turn = 0.0f64;
        let mut m2_max_run = 0usize;
        let mut m2_cur_run = 0usize;

        let (mut in_buy, mut in_sell, mut out_buy, mut out_sell) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut in_ret, mut in_rn, mut out_ret, mut out_rn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut in_amp, mut in_an, mut all_amp, mut all_an) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut in_big, mut in_trn_b, mut out_big, mut out_trn_b) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut abs_ret_all = 0.0f64;

        let keep_mask = !spec.is_vol_clock
            && spec.grain_idx == 1
            && (spec.alpha == AL_VOLSIG || spec.alpha == AL_BOOKMUT);
        if keep_mask {
            out.isl_m1_mask.resize(l, false);
        }

        if !spec.is_vol_clock {
            for t in 0..l {
                let hz = w.pos_horz[t];
                let vt = w.pos_vert[t];
                let is_m1 = es_today.seq[t] != 0 && hz >= 0.75 && (hz - vt) >= 0.15;
                let is_m2 = es_today.seq[t] != 0 && hz >= 1.50 && (hz - vt) >= 0.75;
                if keep_mask {
                    out.isl_m1_mask[t] = is_m1;
                }
                if is_m1 {
                    if m1_cur_run == 0 {
                        m1_cnt += 1;
                    }
                    m1_cur_run += 1;
                    if m1_cur_run > m1_max_run {
                        m1_max_run = m1_cur_run;
                    }
                    m1_bars += 1;
                    m1_turn += bs.turn[t];
                    m1_pos_sum += t as f64;

                    in_buy += bs.buy_turn[t];
                    in_sell += bs.sell_turn[t];
                    if bs.ret[t].is_finite() {
                        in_ret += bs.ret[t];
                        in_rn += 1.0;
                    }
                    if bs.amp[t].is_finite() {
                        in_amp += bs.amp[t];
                        in_an += 1.0;
                    }
                    in_big += bs.big_turn[t];
                    in_trn_b += bs.turn[t];
                } else {
                    m1_cur_run = 0;
                    if es_today.seq[t] != 0 {
                        out_buy += bs.buy_turn[t];
                        out_sell += bs.sell_turn[t];
                        if bs.ret[t].is_finite() {
                            out_ret += bs.ret[t];
                            out_rn += 1.0;
                        }
                        out_big += bs.big_turn[t];
                        out_trn_b += bs.turn[t];
                    }
                }
                if bs.amp[t].is_finite() {
                    all_amp += bs.amp[t];
                    all_an += 1.0;
                }
                if bs.ret[t].is_finite() {
                    abs_ret_all += bs.ret[t].abs();
                }

                if is_m2 {
                    m2_cur_run += 1;
                    if m2_cur_run > m2_max_run {
                        m2_max_run = m2_cur_run;
                    }
                    m2_bars += 1;
                    m2_turn += bs.turn[t];
                } else {
                    m2_cur_run = 0;
                }
            }
        } else {
            for t in 0..l {
                let hz = w.pos_horz[t];
                let vt = w.pos_vert[t];
                if es_today.seq[t] != 0 {
                    if hz >= 0.75 && (hz - vt) >= 0.15 {
                        m1_bars += 1;
                        m1_turn += bs.turn[t];
                    }
                    if hz >= 1.50 && (hz - vt) >= 0.75 {
                        m2_bars += 1;
                    }
                }
            }
        }

        let isl_m1_span = (m1_bars as f64) / lf;
        let isl_m1_turn_sh = if tot_turn > 0.0 { m1_turn / tot_turn } else { 0.0 };
        let isl_m2_span = (m2_bars as f64) / lf;
        let isl_m2_turn_sh = if tot_turn > 0.0 { m2_turn / tot_turn } else { 0.0 };
        let best_span = (best_aln.i1.saturating_sub(best_aln.i0) as f64) / lf;
        let best_turn_sh = if tot_turn > 0.0 && best_aln.i1 > best_aln.i0 {
            bs.turn[best_aln.i0..best_aln.i1].iter().sum::<f64>() / tot_turn
        } else {
            0.0
        };
        let best_gc_loc = if let Some(ey) = yest_es_opt {
            segment_local_gc_dev(&es_today.seq, best_aln.i0, best_aln.i1, ey)
        } else {
            f64::NAN
        };

        let best_lag = if best_aln.i1 > best_aln.i0 {
            0.5 * ((best_aln.i0 + best_aln.i1) as f64) / lf - 0.5 * ((best_aln.j0 + best_aln.j1) as f64) / lf
        } else {
            0.0
        };
        let cap_diff = if cap_pct[best_donor_idx].is_finite() && cap_pct[i].is_finite() {
            cap_pct[best_donor_idx] - cap_pct[i]
        } else {
            f64::NAN
        };
        let turn_diff = if turn_pct[best_donor_idx].is_finite() && turn_pct[i].is_finite() {
            turn_pct[best_donor_idx] - turn_pct[i]
        } else {
            f64::NAN
        };
        let xcap_exc = if horz_cap_best.is_finite() && same_cap_best.is_finite() {
            horz_cap_best - same_cap_best
        } else {
            0.0
        };
        let horz_cap_val = if horz_cap_best.is_finite() { horz_cap_best } else { 0.0 };

        if !spec.is_vol_clock {
            let v = &mut out.vals;
            v[0] = vert_self_raw as f32;
            v[1] = vert_ind_raw as f32;
            v[2] = vert_gc_dev as f32;
            v[3] = horz_ind_best as f32;
            v[4] = horz_act_best as f32;
            v[5] = horz_cap_val as f32;
            v[6] = horz_top3_mean as f32;
            v[7] = hgt_alien_self as f32;
            v[8] = hgt_alien_ind as f32;
            v[9] = hgt_alien_dual as f32;
            v[10] = hgt_comp_syn as f32;
            v[11] = hgt_dp_gain as f32;

            v[12] = tight_vert_self as f32;
            v[13] = tight_horz_best as f32;
            v[14] = tight_hgt_dual as f32;
            v[15] = ((tight_isl_bars as f64) / lf) as f32;
            v[16] = (horz_overall_best - tight_horz_best) as f32;
            let tot_steps = (best_aln.aligned_pairs + best_aln.gaps).max(1) as f64;
            v[17] = ((best_aln.gaps as f64) / tot_steps) as f32;

            v[18] = isl_m1_span as f32;
            v[19] = isl_m1_turn_sh as f32;
            v[20] = ((m1_cnt as f64) / (lf * 0.1).max(1.0)) as f32;
            v[21] = ((m1_max_run as f64) / lf) as f32;
            v[22] = if m1_bars > 0 { (m1_pos_sum / (m1_bars as f64) / lf) as f32 } else { 0.5 };
            v[23] = isl_m2_span as f32;
            v[24] = isl_m2_turn_sh as f32;
            v[25] = ((m2_max_run as f64) / lf) as f32;
            v[26] = best_span as f32;
            v[27] = best_ident as f32;
            v[28] = best_turn_sh as f32;
            v[29] = best_gc_loc as f32;

            v[30] = donor_ind_ent as f32;
            v[31] = donor_top1_conc as f32;
            v[32] = best_lag as f32;
            v[33] = best_lag.abs() as f32;
            v[34] = if lag_w_tot > 0.0 { (lag_w_sum / lag_w_tot) as f32 } else { 0.0 };
            v[35] = if lag_w_tot > 0.0 { (prior_w / lag_w_tot) as f32 } else { 0.0 };
            v[36] = if lag_w_tot > 0.0 { (sync_w / lag_w_tot) as f32 } else { 0.0 };
            v[37] = cap_diff as f32;
            v[38] = turn_diff as f32;
            v[39] = xcap_exc as f32;

            let imb_in = if in_buy + in_sell > 0.0 { (in_buy - in_sell) / (in_buy + in_sell) } else { f64::NAN };
            let imb_out = if out_buy + out_sell > 0.0 { (out_buy - out_sell) / (out_buy + out_sell) } else { f64::NAN };
            v[40] = if imb_in.is_finite() && imb_out.is_finite() { (imb_in - imb_out) as f32 } else { 0.0 };
            v[41] = if in_rn >= 1.0 && out_rn >= 1.0 { (in_ret / in_rn - out_ret / out_rn) as f32 } else { 0.0 };
            v[42] = if in_an >= 1.0 && all_an >= 1.0 { (in_amp / in_an - all_amp / all_an) as f32 } else { 0.0 };
            v[43] = if in_trn_b > 0.0 && out_trn_b > 0.0 { (in_big / in_trn_b - out_big / out_trn_b) as f32 } else { 0.0 };
            v[44] = if abs_ret_all > 1e-9 { (in_ret / abs_ret_all) as f32 } else { 0.0 };
            // v[45..48] 由下方全横截面供体归约统一回填
        } else {
            let v = &mut out.vals;
            v[0] = vert_self_raw as f32;
            v[1] = vert_ind_raw as f32;
            v[2] = vert_gc_dev as f32;
            v[3] = horz_ind_best as f32;
            v[4] = horz_act_best as f32;
            v[5] = horz_cap_val as f32;
            v[6] = horz_top3_mean as f32;
            v[7] = hgt_alien_self as f32;
            v[8] = hgt_alien_ind as f32;
            v[9] = hgt_alien_dual as f32;
            v[10] = hgt_comp_syn as f32;
            v[11] = tight_hgt_dual as f32;
            v[12] = isl_m1_span as f32;
            v[13] = isl_m1_turn_sh as f32;
            v[14] = isl_m2_span as f32;
            v[15] = best_span as f32;
            v[16] = best_ident as f32;
            v[17] = donor_ind_ent as f32;
            v[18] = cap_diff as f32;
            // v[19] (net_rcpt_minus_donor) 由下方横截面回填
        }

        out.d1_base = [
            vert_ind_raw as f32,
            horz_ind_best as f32,
            hgt_alien_ind as f32,
            isl_m1_span as f32,
            isl_m1_turn_sh as f32,
            donor_ind_ent as f32,
            best_ident as f32,
            0.0, // d1_base[7] = as_donor_cnt 由下方回填
        ];

        out
    };
    let mut outs: Vec<StreamStockOut> = if l >= 180 {
        (0..n_stocks)
            .into_par_iter()
            .with_min_len(256)
            .map_init(StreamWorkerScratch::default, eval_stock)
            .collect()
    } else {
        let mut w = StreamWorkerScratch::default();
        (0..n_stocks).map(|i| eval_stock(&mut w, i)).collect()
    };

    // 确定性顺序归约：统计每只股票作为异行业供体向外输出的频次与跨行业辐射香农熵
    let mut out_cnt = vec![0u32; n_stocks];
    let mut n_valid_stream = 0usize;
    if !is_today {
        for i in 0..n_stocks {
            if active_mask[i] {
                n_valid_stream += 1;
            }
            let rlen = outs[i].donor_ref_len as usize;
            for r in 0..rlen {
                let (d_idx, _, _) = outs[i].donor_refs[r];
                out_cnt[d_idx as usize] += 1;
            }
        }
        let denom = n_valid_stream.max(1) as f32;
        for i in 0..n_stocks {
            if active_mask[i] && (1..=31).contains(&ind[i]) {
                outs[i].d1_base[7] = (out_cnt[i] as f32) / denom;
            }
        }
        return outs;
    }

    let mut out_ind_w = vec![[0.0f32; 32]; n_stocks];
    for i in 0..n_stocks {
        if active_mask[i] {
            n_valid_stream += 1;
        }
        let rlen = outs[i].donor_ref_len as usize;
        for r in 0..rlen {
            let (d_idx, rcpt_gu, w_sc) = outs[i].donor_refs[r];
            out_cnt[d_idx as usize] += 1;
            out_ind_w[d_idx as usize][rcpt_gu as usize] += w_sc.max(0.001);
        }
    }
    let denom = n_valid_stream.max(1) as f32;

    let mut rcpt_raw = vec![f32::NAN; n_stocks];
    let mut donor_raw = vec![f32::NAN; n_stocks];
    for i in 0..n_stocks {
        if !active_mask[i] || !(1..=31).contains(&ind[i]) {
            continue;
        }
        let cnt_norm = (out_cnt[i] as f32) / denom;
        donor_raw[i] = cnt_norm;
        rcpt_raw[i] = outs[i].vals[9]; // hgt_alien_dual
        outs[i].d1_base[7] = cnt_norm;
        if !spec.is_vol_clock {
            outs[i].vals[45] = cnt_norm;
            let tot_w: f32 = out_ind_w[i][1..=31].iter().sum();
            let out_ent = if tot_w > 1e-7 {
                let mut e = 0.0f64;
                for gu in 1..=31 {
                    let v = out_ind_w[i][gu];
                    if v > 0.0 {
                        let p = (v / tot_w) as f64;
                        e -= p * p.ln();
                    }
                }
                (e / (30.0f64).ln()) as f32
            } else {
                0.0
            };
            outs[i].vals[46] = out_ent;
        }
    }

    let rcpt_rk = pct_rank_f32(&rcpt_raw);
    let donor_rk = pct_rank_f32(&donor_raw);
    for i in 0..n_stocks {
        if rcpt_rk[i].is_finite() && donor_rk[i].is_finite() {
            let diff = rcpt_rk[i] - donor_rk[i];
            if !spec.is_vol_clock {
                outs[i].vals[47] = diff;
            } else {
                outs[i].vals[19] = diff;
            }
        }
    }

    outs
}

/// 均匀百分比秩 [0, 1]（带平局均值，NaN 保持 NaN，索引打破顺序确定性）
pub fn pct_rank_f32(col: &[f32]) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..col.len()).filter(|&i| col[i].is_finite()).collect();
    let mut out = vec![f32::NAN; col.len()];
    if idx.len() < 2 {
        return out;
    }
    idx.sort_unstable_by(|&a, &b| col[a].total_cmp(&col[b]).then(a.cmp(&b)));
    let n_m1 = (idx.len() - 1) as f64;
    let mut p = 0usize;
    while p < idx.len() {
        let mut q = p;
        let v0 = col[idx[p]];
        while q + 1 < idx.len() && col[idx[q + 1]] == v0 {
            q += 1;
        }
        let rk = (0.5 * ((p + q) as f64) / n_m1) as f32;
        for k in p..(q + 1) {
            out[idx[k]] = rk;
        }
        p = q + 1;
    }
    out
}

pub fn group_demean_f32(col: &[f32], grp: &[i32]) -> Vec<f32> {
    let mut sums = [0.0f64; 64];
    let mut cnts = [0u32; 64];
    for i in 0..col.len() {
        let g = grp[i];
        if g >= 0 && (g as usize) < 64 && col[i].is_finite() {
            sums[g as usize] += col[i] as f64;
            cnts[g as usize] += 1;
        }
    }
    let mut out = vec![f32::NAN; col.len()];
    for i in 0..col.len() {
        let g = grp[i];
        if g >= 0 && (g as usize) < 64 && col[i].is_finite() && cnts[g as usize] >= 5 {
            let mean = sums[g as usize] / (cnts[g as usize] as f64);
            out[i] = ((col[i] as f64) - mean) as f32;
        }
    }
    out
}

pub fn deciles_f64(vals: &[f64]) -> (Vec<i32>, Vec<f64>) {
    let mut idx: Vec<usize> = (0..vals.len()).filter(|&i| vals[i].is_finite()).collect();
    idx.sort_unstable_by(|&a, &b| vals[a].total_cmp(&vals[b]).then(a.cmp(&b)));
    let mut grp = vec![-1i32; vals.len()];
    let mut pct = vec![f64::NAN; vals.len()];
    let n = idx.len();
    if n >= 2 {
        for (r, &i) in idx.iter().enumerate() {
            grp[i] = ((r * 10) / n).min(9) as i32;
            pct[i] = (r as f64) / ((n - 1) as f64);
        }
    }
    (grp, pct)
}

pub fn cap_tiers_3(cap_pct: &[f64]) -> Vec<i32> {
    // 0: 小微市值 (后 40%), 1: 中市值 (40%~80%), 2: 大市值 (前 20%)
    cap_pct
        .iter()
        .map(|&p| {
            if !p.is_finite() {
                -1
            } else if p < 0.40 {
                0
            } else if p < 0.80 {
                1
            } else {
                2
            }
        })
        .collect()
}

fn pearson_f64(a: &[f64], b: &[f64]) -> f32 {
    let mut n = 0.0;
    let (mut sa, mut sb) = (0.0, 0.0);
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_finite() && y.is_finite() {
            sa += x;
            sb += y;
            n += 1.0;
        }
    }
    if n < 8.0 {
        return f32::NAN;
    }
    let (ma, mb) = (sa / n, sb / n);
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_finite() && y.is_finite() {
            let da = x - ma;
            let db = y - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
    }
    if va > 1e-18 && vb > 1e-18 {
        (cov / (va * vb).sqrt()) as f32
    } else {
        f32::NAN
    }
}

/// 朴素对照计算（利用 features_core::batch_corr_upper_row_major_f64 批量算个股与 31 个行业均值序列相关系数）
#[allow(clippy::too_many_arguments)]
fn compute_naive_and_synth_win(
    wi: usize,
    today_days: &[Option<StockDayPrepared>],
    yest_days: &[Option<StockDayPrepared>],
    ind: &[i32],
    win_mat: &mut [f32], // shape: [n_stocks, PER_WIN]
    isl_volsig_masks: &[Vec<bool>],
    isl_book_masks: &[Vec<bool>],
) {
    let n_stocks = today_days.len();
    let extra_off = N_TIME_STREAMS * N_FEAT_TIME + N_VOL_STREAMS * N_FEAT_VOL;

    for gi in 0..3 {
        let l = time_grain_len(wi, gi);
        // 1) 构建 31 个行业的等权分时成交额与分时涨跌序列
        let mut ind_vol = vec![vec![0.0f64; l]; 32];
        let mut ind_vcnt = vec![0u32; 32];
        let mut ind_ret = vec![vec![0.0f64; l]; 32];
        let mut ind_rcnt = vec![vec![0u32; l]; 32];

        for i in 0..n_stocks {
            let g = ind[i];
            if !(1..=31).contains(&g) {
                continue;
            }
            if let Some(ref d) = today_days[i] {
                let tb = &d.wins[wi].time_bars[gi];
                if d.wins[wi].total_turn > 0.0 {
                    let inv = 1.0 / d.wins[wi].total_turn;
                    ind_vcnt[g as usize] += 1;
                    for t in 0..l {
                        ind_vol[g as usize][t] += tb.turn[t] * inv;
                        if tb.ret[t].is_finite() {
                            ind_ret[g as usize][t] += tb.ret[t];
                            ind_rcnt[g as usize][t] += 1;
                        }
                    }
                }
            }
        }
        for gu in 1..=31 {
            if ind_vcnt[gu] > 0 {
                let inv = 1.0 / (ind_vcnt[gu] as f64);
                for t in 0..l {
                    ind_vol[gu][t] *= inv;
                }
            }
            for t in 0..l {
                if ind_rcnt[gu][t] > 0 {
                    ind_ret[gu][t] /= ind_rcnt[gu][t] as f64;
                }
            }
        }

        // 按每块 256 只股票 + 31 个行业并行调用 features_core::batch_corr_upper_row_major_f64，结果逐位恒等
        let chunk_sz = 256usize;
        let chunk_starts: Vec<usize> = (0..n_stocks).step_by(chunk_sz).collect();
        let chunk_corrs: Vec<Vec<[f64; 31]>> = chunk_starts
            .par_iter()
            .map(|&c_start| {
                let c_end = (c_start + chunk_sz).min(n_stocks);
                let m_stk = c_end - c_start;
                let n_cols = 31 + m_stk;
                let mut row_major = vec![f64::NAN; l * n_cols];
                for gu in 1..=31 {
                    if ind_vcnt[gu] >= 3 {
                        for t in 0..l {
                            row_major[t * n_cols + (gu - 1)] = ind_vol[gu][t];
                        }
                    }
                }
                for k_s in 0..m_stk {
                    let i = c_start + k_s;
                    if let Some(ref d) = today_days[i] {
                        if d.wins[wi].total_turn > 0.0 {
                            let tb = &d.wins[wi].time_bars[gi];
                            for t in 0..l {
                                row_major[t * n_cols + 31 + k_s] = tb.turn[t];
                            }
                        }
                    }
                }
                let mut upper = vec![f64::NAN; n_cols * (n_cols - 1) / 2];
                features_core::batch_corr_upper_row_major_f64(&row_major, l, n_cols, &mut upper);
                let mut local = vec![[f64::NAN; 31]; m_stk];
                for gu in 1..=31 {
                    let ca = gu - 1;
                    let row_off = ca * (2 * n_cols - ca - 1) / 2;
                    for k_s in 0..m_stk {
                        let cb = 31 + k_s;
                        local[k_s][ca] = upper[row_off + (cb - ca - 1)];
                    }
                }
                local
            })
            .collect();
        let mut stk_ind_corrs = vec![[f64::NAN; 31]; n_stocks];
        for (c_start, local) in chunk_starts.iter().zip(chunk_corrs.into_iter()) {
            stk_ind_corrs[*c_start..*c_start + local.len()].copy_from_slice(&local);
        }

        win_mat.par_chunks_mut(PER_WIN).enumerate().for_each(|(i, row)| {
            let slot = extra_off + gi * 3;
            if let Some(ref td) = today_days[i] {
                let tb = &td.wins[wi].time_bars[gi];
                if let Some(ref yd) = yest_days[i] {
                    let yb = &yd.wins[wi].time_bars[gi];
                    row[slot] = pearson_f64(&tb.turn, &yb.turn);
                }
                let g = ind[i];
                if (1..=31).contains(&g) {
                    let gu = g as usize;
                    row[slot + 1] = pearson_f64(&tb.ret, &ind_ret[gu]);
                    let own_c = stk_ind_corrs[i][gu - 1];
                    let mut best_x = f64::NEG_INFINITY;
                    for h in 1..=31 {
                        if h != gu {
                            let c = stk_ind_corrs[i][h - 1];
                            if c.is_finite() && c > best_x {
                                best_x = c;
                            }
                        }
                    }
                    if own_c.is_finite() && best_x.is_finite() {
                        row[slot + 2] = (best_x - own_c) as f32;
                    }
                }
            }
        });
    }

    // 跨字母表一致性综合指标 (3 列)
    for i in 0..n_stocks {
        let row = &mut win_mat[i * PER_WIN..(i + 1) * PER_WIN];
        let mut s = 0.0f64;
        let mut s2 = 0.0f64;
        let mut cnt = 0.0f64;
        // 汇总 gi=1（标准粒度）下除撤单外的 7 个字母表 hgt_alien_dual（不含 cxl 且不依赖撤单）
        for al in 0..8 {
            if al == AL_CXL {
                continue;
            }
            let si = 8 + al;
            let val = row[si * N_FEAT_TIME + 9] as f64;
            if val.is_finite() {
                s += val;
                s2 += val * val;
                cnt += 1.0;
            }
        }
        if cnt >= 3.0 {
            let m = s / cnt;
            let std = ((s2 / cnt - m * m).max(0.0)).sqrt();
            row[extra_off + 9] = m as f32;
            row[extra_off + 10] = std as f32;
        }
        let mv = &isl_volsig_masks[i];
        let mb = &isl_book_masks[i];
        if !mv.is_empty() && mv.len() == mb.len() {
            let (mut both, mut union_c) = (0usize, 0usize);
            for k in 0..mv.len() {
                if mv[k] && mb[k] {
                    both += 1;
                }
                if mv[k] || mb[k] {
                    union_c += 1;
                }
            }
            row[extra_off + 11] = if union_c > 0 {
                (both as f32) / (union_c as f32)
            } else {
                0.0
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn assemble_all_factors(
    codes: &[String],
    today_days: &[Option<StockDayPrepared>],
    yest_days: &[Option<StockDayPrepared>],
    ind: &[i32],
    prev_mv: &[f64],
    prev_turn: &[f64],
    date: i64,
    prev_date: i64,
) -> Vec<f32> {
    let n_stocks = codes.len();
    let specs = stream_specs();
    let cxl_ok: Vec<bool> = codes.iter().map(|c| cxl_available(c, date, prev_date)).collect();

    let (cap_dec, cap_pct) = deciles_f64(prev_mv);
    let (_, turn_pct) = deciles_f64(prev_turn);
    let cap_tier = cap_tiers_3(&cap_pct);
    let full_tr_cnts: Vec<f64> = today_days
        .iter()
        .map(|d| d.as_ref().map(|x| x.full_day_trades).unwrap_or(f64::NAN))
        .collect();
    let (liq_dec, _) = deciles_f64(&full_tr_cnts);

    // 昨日同口径流动性分位（供 d1_* 昨日横向基准用）
    let yest_tr_cnts: Vec<f64> = yest_days
        .iter()
        .map(|d| d.as_ref().map(|x| x.full_day_trades).unwrap_or(f64::NAN))
        .collect();
    let (_, yest_liq_pct) = deciles_f64(&yest_tr_cnts);

    let mut raw_3win = vec![f32::NAN; n_stocks * N_RAW_3WIN];
    let mut d1_today_base = vec![f32::NAN; n_stocks * N_D1_RAW];
    let mut d1_yest_base = vec![f32::NAN; n_stocks * N_D1_RAW];

    // 192 个独立流任务（3 时段 × 32 流 × 今日/昨日）按工作量 L² 降序外层并行，消除 192 次串行建模板/归约/同步屏障
    struct StreamTaskOut {
        wi: usize,
        si: usize,
        is_today: bool,
        outs: Vec<StreamStockOut>,
    }
    let mut stream_tasks: Vec<(usize, usize, bool, usize)> = Vec::with_capacity(3 * N_STREAMS * 2);
    for wi in 0..3 {
        for si in 0..N_STREAMS {
            let l = stream_len(wi, specs[si]);
            stream_tasks.push((wi, si, true, l * l * 2));
            stream_tasks.push((wi, si, false, l * l));
        }
    }
    stream_tasks.sort_unstable_by(|a, b| b.3.cmp(&a.3).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)).then(b.2.cmp(&a.2)));

    let task_results: Vec<StreamTaskOut> = stream_tasks
        .par_iter()
        .with_max_len(1)
        .map(|&(wi, si, is_today, _)| {
            let spec = specs[si];
            let outs = if is_today {
                compute_one_stream_all_stocks(
                    wi,
                    si,
                    spec,
                    today_days,
                    Some(yest_days),
                    ind,
                    &cap_tier,
                    &cap_pct,
                    &turn_pct,
                    &cxl_ok,
                )
            } else {
                compute_one_stream_all_stocks(
                    wi,
                    si,
                    spec,
                    yest_days,
                    None,
                    ind,
                    &cap_tier,
                    &cap_pct,
                    &yest_liq_pct,
                    &cxl_ok,
                )
            };
            StreamTaskOut { wi, si, is_today, outs }
        })
        .collect();

    // 按固定顺序组织 3 个时段的数据切片（零竞争、100% 确定性）
    let mut td_by_win: Vec<Vec<Option<Vec<StreamStockOut>>>> = (0..3)
        .map(|_| (0..N_STREAMS).map(|_| None).collect())
        .collect();
    let mut yd_by_win: Vec<Vec<Option<Vec<StreamStockOut>>>> = (0..3)
        .map(|_| (0..N_STREAMS).map(|_| None).collect())
        .collect();
    for r in task_results {
        if r.is_today {
            td_by_win[r.wi][r.si] = Some(r.outs);
        } else {
            yd_by_win[r.wi][r.si] = Some(r.outs);
        }
    }

    // 并行填充 raw_3win + d1_today_base + d1_yest_base，并 3 个时段并行算朴素对照与跨字母表综合
    let mut win_mats: Vec<Vec<f32>> = (0..3)
        .into_par_iter()
        .map(|wi| {
            let mut win_mat = vec![f32::NAN; n_stocks * PER_WIN];
            let mut isl_v_masks = vec![Vec::new(); n_stocks];
            let mut isl_b_masks = vec![Vec::new(); n_stocks];
            win_mat.par_chunks_mut(PER_WIN).enumerate().for_each(|(i, row)| {
                for si in 0..N_STREAMS {
                    let spec = specs[si];
                    let col_off = if !spec.is_vol_clock {
                        si * N_FEAT_TIME
                    } else {
                        N_TIME_STREAMS * N_FEAT_TIME + (si - N_TIME_STREAMS) * N_FEAT_VOL
                    };
                    let outs = td_by_win[wi][si].as_ref().unwrap();
                    row[col_off..col_off + outs[i].vals.len()].copy_from_slice(&outs[i].vals);
                }
            });
            let si_v = 8 + AL_VOLSIG;
            let si_b = 8 + AL_BOOKMUT;
            let outs_v = td_by_win[wi][si_v].as_ref().unwrap();
            let outs_b = td_by_win[wi][si_b].as_ref().unwrap();
            for i in 0..n_stocks {
                isl_v_masks[i] = outs_v[i].isl_m1_mask.clone();
                isl_b_masks[i] = outs_b[i].isl_m1_mask.clone();
            }
            compute_naive_and_synth_win(
                wi,
                today_days,
                yest_days,
                ind,
                &mut win_mat,
                &isl_v_masks,
                &isl_b_masks,
            );
            win_mat
        })
        .collect();

    raw_3win.par_chunks_mut(N_RAW_3WIN).enumerate().for_each(|(i, row)| {
        for wi in 0..3 {
            row[wi * PER_WIN..(wi + 1) * PER_WIN]
                .copy_from_slice(&win_mats[wi][i * PER_WIN..(i + 1) * PER_WIN]);
        }
    });
    win_mats.clear();

    d1_today_base.par_chunks_mut(N_D1_RAW).enumerate().for_each(|(i, row)| {
        for wi in 0..3 {
            for si in 0..N_STREAMS {
                let d1_off = (wi * N_STREAMS + si) * 8;
                let outs = td_by_win[wi][si].as_ref().unwrap();
                row[d1_off..d1_off + 8].copy_from_slice(&outs[i].d1_base);
            }
        }
    });
    d1_yest_base.par_chunks_mut(N_D1_RAW).enumerate().for_each(|(i, row)| {
        for wi in 0..3 {
            for si in 0..N_STREAMS {
                let d1_off = (wi * N_STREAMS + si) * 8;
                let outs = yd_by_win[wi][si].as_ref().unwrap();
                row[d1_off..d1_off + 8].copy_from_slice(&outs[i].d1_base);
            }
        }
    });
    drop(td_by_win);
    drop(yd_by_win);

    // 组装最终 [n_stocks, N_FACTORS] 行优先展平矩阵
    let mut full_mat = vec![f32::NAN; n_stocks * N_FACTORS];

    // 第一层(3972) + 第二层 3 个时段差(3972) + 第四层 跨日差原始列(768) 按股票并行填充
    let d1_raw_start = N_RAW_3WIN + N_DIFF_3WIN + N_CS_TRANS;
    full_mat
        .par_chunks_mut(N_FACTORS)
        .enumerate()
        .for_each(|(i, row)| {
            let r3 = &raw_3win[i * N_RAW_3WIN..(i + 1) * N_RAW_3WIN];
            row[..N_RAW_3WIN].copy_from_slice(r3);
            let mut off = N_RAW_3WIN;
            for (wa, wb) in [(1usize, 0usize), (2, 0), (2, 1)] {
                let sa = wa * PER_WIN;
                let sb = wb * PER_WIN;
                for c in 0..PER_WIN {
                    row[off + c] = r3[sa + c] - r3[sb + c];
                }
                off += PER_WIN;
            }
            let dt = &d1_today_base[i * N_D1_RAW..(i + 1) * N_D1_RAW];
            let dy = &d1_yest_base[i * N_D1_RAW..(i + 1) * N_D1_RAW];
            for c in 0..N_D1_RAW {
                row[d1_raw_start + c] = dt[c] - dy[c];
            }
        });
    drop(raw_3win);
    drop(d1_today_base);
    drop(d1_yest_base);

    // 第三层：对 6 * 515 = 3090 个关键特征并行计算 indx, capx, liqx, csrk 共 12,360 列
    let koffs = key_offsets_in_win();
    let src_cols: Vec<usize> = (0..6)
        .flat_map(|blk| koffs.iter().map(move |&ko| blk * PER_WIN + ko))
        .collect();
    assert_eq!(src_cols.len(), 6 * KEY_WIN_COUNT);

    let cs_cols: Vec<[Vec<f32>; 4]> = src_cols
        .par_iter()
        .map(|&sc| {
            let col: Vec<f32> = (0..n_stocks).map(|i| full_mat[i * N_FACTORS + sc]).collect();
            [
                group_demean_f32(&col, ind),
                group_demean_f32(&col, &cap_dec),
                group_demean_f32(&col, &liq_dec),
                pct_rank_f32(&col),
            ]
        })
        .collect();

    let cs_base = N_RAW_3WIN + N_DIFF_3WIN;
    let n_key_tot = src_cols.len(); // 3090
    full_mat.par_chunks_mut(N_FACTORS).enumerate().for_each(|(i, row)| {
        for mode_m in 0..4 {
            let dst_base = cs_base + mode_m * n_key_tot;
            for k_idx in 0..n_key_tot {
                row[dst_base + k_idx] = cs_cols[k_idx][mode_m][i];
            }
        }
    });
    drop(cs_cols);

    // 第五层：对 768 个跨日差列并行计算 indx, liqx 共 1,536 列
    let d1_grp_cols: Vec<[Vec<f32>; 2]> = (0..N_D1_RAW)
        .into_par_iter()
        .map(|c| {
            let sc = d1_raw_start + c;
            let col: Vec<f32> = (0..n_stocks).map(|i| full_mat[i * N_FACTORS + sc]).collect();
            [group_demean_f32(&col, ind), group_demean_f32(&col, &liq_dec)]
        })
        .collect();

    let d1_grp_base = d1_raw_start + N_D1_RAW;
    full_mat.par_chunks_mut(N_FACTORS).enumerate().for_each(|(i, row)| {
        for mode_m in 0..2 {
            let dst_base = d1_grp_base + mode_m * N_D1_RAW;
            for c in 0..N_D1_RAW {
                row[dst_base + c] = d1_grp_cols[c][mode_m][i];
            }
        }
    });

    full_mat
}
