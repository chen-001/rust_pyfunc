//! 支柱二：5000×5000 跨股微观霍夫曼家谱同构共振网络、4×16 列面板并行 `Z^T Z` + 64×64 L1 镜像、
//! 单趟三视野七压法降维（AVX-512 友好无分支 `ObsPrepared`）与多谱系共识提取。
use rayon::prelude::*;
use std::cmp::Ordering;

pub const N_FP: usize = 8;
pub const N_OBS: usize = 8;

pub const FP_NAMES: [&str; N_FP] = [
    "f1_act18_cnt",
    "f1_act18_amt",
    "f2_ob22_amt",
    "f2_ob22_chg",
    "f3_urg32_cnt",
    "f3_urg32_amt",
    "f4_ampm54_cnt",
    "f4_ampm54_amt",
];

pub const FP_DIMS: [usize; N_FP] = [18, 18, 22, 22, 32, 32, 54, 54];

pub const OBS_NAMES: [&str; N_OBS] = [
    "q1_ret_day",
    "q2_ret_tail30",
    "q3_net_buy_r",
    "q4_big_buy_r",
    "q5_seat_promo",
    "q6_bull_tree",
    "q7_stealth_buy",
    "q8_ind_lead",
];

pub const OBS_PERIODS: [&str; N_OBS] = [
    "full",
    "p6_tail30",
    "full",
    "full",
    "open2tail",
    "full",
    "full",
    "full",
];

pub const SCOPE_NAMES: [&str; 3] = ["all", "xind", "sind"];
pub const COMP_NAMES: [&str; 7] = [
    "top1_twin",
    "topk10",
    "topk30",
    "topk80",
    "thr70",
    "thr85",
    "simpos_w",
];

#[inline(always)]
fn cmp_peer_desc(a: &(f32, u16), b: &(f32, u16)) -> Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

#[derive(Clone, Copy)]
struct SyncMutF32Ptr(*mut f32);
unsafe impl Send for SyncMutF32Ptr {}
unsafe impl Sync for SyncMutF32Ptr {}

/// 并行 64×64 L1 分块将对称矩阵严格上三角镜像拷贝到严格下三角（零数据竞争，占栈 16 KB）。
pub fn mirror_upper_to_lower_f32_par(sym: &mut [f32], n: usize) {
    assert_eq!(sym.len(), n * n);
    if n < 2 {
        return;
    }
    const TILE: usize = 64;
    let n_tiles = (n + TILE - 1) / TILE;
    let base = SyncMutF32Ptr(sym.as_mut_ptr());

    (0..n_tiles).into_par_iter().for_each(|ti| {
        let base_ptr = base;
        let ptr = base_ptr.0;
        let i0 = ti * TILE;
        let i1 = (i0 + TILE).min(n);

        // 1. 对角块内部 (j < i)
        for i in i0..i1 {
            for j in i0..i {
                unsafe {
                    let v = *ptr.add(j * n + i);
                    *ptr.add(i * n + j) = v;
                }
            }
        }

        // 2. 严格下三角非对角块 (tj < ti => j < i 恒成立)
        let mut buf = [0.0f32; TILE * TILE]; // 16 KB，完全驻留 L1d
        for tj in 0..ti {
            let j0 = tj * TILE;
            let j1 = (j0 + TILE).min(n);
            let h = i1 - i0;
            let w = j1 - j0;
            for dj in 0..w {
                let src_row = (j0 + dj) * n + i0;
                for di in 0..h {
                    buf[di * TILE + dj] = unsafe { *ptr.add(src_row + di) };
                }
            }
            for di in 0..h {
                let dst_row = (i0 + di) * n + j0;
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr().add(di * TILE), ptr.add(dst_row), w);
                }
            }
        }
    });
}

#[inline]
fn pair_corr_f64_raw(row_major: &[f64], d: usize, n_cols: usize, c1: usize, c2: usize) -> f64 {
    let (mut s1, mut s2, mut cnt) = (0.0f64, 0.0f64, 0usize);
    for r in 0..d {
        let a = row_major[r * n_cols + c1];
        let b = row_major[r * n_cols + c2];
        if a.is_finite() && b.is_finite() {
            s1 += a;
            s2 += b;
            cnt += 1;
        }
    }
    if cnt < 2 {
        return f64::NAN;
    }
    let m1 = s1 / cnt as f64;
    let m2 = s2 / cnt as f64;
    let (mut cov, mut v1, mut v2) = (0.0f64, 0.0f64, 0.0f64);
    for r in 0..d {
        let a = row_major[r * n_cols + c1];
        let b = row_major[r * n_cols + c2];
        if a.is_finite() && b.is_finite() {
            let d1 = a - m1;
            let d2 = b - m2;
            cov += d1 * d2;
            v1 += d1 * d1;
            v2 += d2 * d2;
        }
    }
    if v1 == 0.0 || v2 == 0.0 {
        0.0
    } else {
        cov / (v1.sqrt() * v2.sqrt())
    }
}

/// 并行 4×16 列面板连续打包 `Z^T Z` 批量相关矩阵计算，直接输出对称 `f32` 矩阵并 64×64 镜像下三角
/// （零 L1 组冲突、动态负载均衡、自动向量化 AVX-512 / 标量便携回退、与 `features_core` 逐位一致）。
pub fn compute_corr_sym_par_into(
    row_major: &[f64],
    d_rows: usize,
    n_cols: usize,
    sym_out: &mut Vec<f32>,
) {
    assert_eq!(row_major.len(), d_rows * n_cols);
    let total = n_cols * n_cols;

    if sym_out.len() != total {
        sym_out.clear();
        sym_out.reserve_exact(total);
        {
            let spare = &mut sym_out.spare_capacity_mut()[..total];
            spare.par_chunks_mut(65536).for_each(|c| {
                for slot in c {
                    slot.write(f32::NAN);
                }
            });
        }
        unsafe {
            sym_out.set_len(total);
        }
    }

    if n_cols < 2 || d_rows < 2 {
        sym_out.par_chunks_mut(65536).for_each(|c| c.fill(f32::NAN));
        return;
    }

    // 1. 识别全有限列 / 全空列 / 部分缺失列
    let mut complete_cols: Vec<usize> = Vec::with_capacity(n_cols);
    let mut col_kind: Vec<u8> = vec![0u8; n_cols];
    let mut means: Vec<f64> = Vec::with_capacity(n_cols);
    let mut has_partial = false;

    for c in 0..n_cols {
        let mut sum = 0.0f64;
        let mut fin_cnt = 0usize;
        for r in 0..d_rows {
            let v = row_major[r * n_cols + c];
            if v.is_finite() {
                sum += v;
                fin_cnt += 1;
            }
        }
        if fin_cnt == d_rows {
            complete_cols.push(c);
            col_kind[c] = 1;
            means.push(sum / d_rows as f64);
        } else if fin_cnt > 0 {
            col_kind[c] = 2;
            has_partial = true;
        }
    }

    let m = complete_cols.len();
    let n_panels = (m + 15) / 16;

    // 仅当存在无效列时才并行清零 NAN（全部列有效时所有槽位均会被直接覆写）
    if m < n_cols {
        sym_out.par_chunks_mut(65536).for_each(|c| c.fill(f32::NAN));
    }

    if m >= 2 {
        // 2. 构建列面板打包矩阵 z_panels[panel * d_rows * 16 + t * 16 + l]
        let panel_stride = d_rows * 16;
        let mut z_panels = vec![0.0f64; n_panels * panel_stride];
        let mut sqrt_var = vec![0.0f64; m];

        z_panels
            .par_chunks_mut(panel_stride)
            .enumerate()
            .for_each(|(p, panel)| {
                let k0 = p * 16;
                let k_len = (m - k0).min(16);
                for t in 0..d_rows {
                    let src = &row_major[t * n_cols..(t + 1) * n_cols];
                    let dst = &mut panel[t * 16..t * 16 + 16];
                    for l in 0..k_len {
                        let k = k0 + l;
                        dst[l] = src[complete_cols[k]] - means[k];
                    }
                }
            });

        sqrt_var
            .par_chunks_mut(16)
            .enumerate()
            .for_each(|(p, sv_chunk)| {
                let panel = &z_panels[p * panel_stride..(p + 1) * panel_stride];
                let k_len = sv_chunk.len();
                let mut vars = [0.0f64; 16];
                for t in 0..d_rows {
                    let row = &panel[t * 16..t * 16 + 16];
                    for l in 0..16 {
                        vars[l] += row[l] * row[l];
                    }
                }
                for l in 0..k_len {
                    sv_chunk[l] = vars[l].sqrt();
                }
            });

        // 3. 按 4 行块切分输出切片并动态负载均衡执行 4×16 面板 Z^T Z
        let mut comp_sym_rows: Vec<&mut [f32]> = {
            let mut rest = sym_out.as_mut_slice();
            let mut v = Vec::with_capacity(m);
            let mut comp_ptr = 0usize;
            for i in 0..n_cols {
                let (head, tail) = rest.split_at_mut(n_cols);
                rest = tail;
                if comp_ptr < m && complete_cols[comp_ptr] == i {
                    v.push(head);
                    comp_ptr += 1;
                }
            }
            v
        };

        let zp = &z_panels[..];
        let cc = &complete_cols[..];
        let sv = &sqrt_var[..];

        comp_sym_rows
            .par_chunks_mut(4)
            .enumerate()
            .with_max_len(4)
            .for_each(|(b_idx, sc)| {
                let i0 = b_idx * 4;
                let ib = (m - i0).min(4);

                for ia in 0..ib {
                    let ci = cc[i0 + ia];
                    sc[ia][ci] = f32::NAN;
                }

                let p_i = i0 >> 4;
                let l_i = i0 & 15;
                let i_panel = &zp[p_i * panel_stride..(p_i + 1) * panel_stride];

                let mut a_stack = [[0.0f64; 4]; 64];
                let use_stack = d_rows <= 64;
                let mut a_heap: Vec<[f64; 4]> = if use_stack {
                    Vec::new()
                } else {
                    vec![[0.0; 4]; d_rows]
                };
                let a_buf: &mut [[f64; 4]] = if use_stack {
                    &mut a_stack[..d_rows]
                } else {
                    &mut a_heap[..d_rows]
                };
                for t in 0..d_rows {
                    let row = &i_panel[t * 16 + l_i..t * 16 + l_i + ib];
                    for ia in 0..ib {
                        a_buf[t][ia] = row[ia];
                    }
                }

                let p_start = i0 >> 4;
                for pj in p_start..n_panels {
                    let j0 = pj * 16;
                    if j0 + 16 <= i0 + 1 {
                        continue;
                    }
                    let b_panel = &zp[pj * panel_stride..(pj + 1) * panel_stride];
                    let mut acc0 = [0.0f64; 16];
                    let mut acc1 = [0.0f64; 16];
                    let mut acc2 = [0.0f64; 16];
                    let mut acc3 = [0.0f64; 16];

                    match ib {
                        4 => {
                            for t in 0..d_rows {
                                let a = a_buf[t];
                                let b: &[f64; 16] =
                                    b_panel[t * 16..t * 16 + 16].try_into().unwrap();
                                for l in 0..16 {
                                    let bv = b[l];
                                    acc0[l] += a[0] * bv;
                                    acc1[l] += a[1] * bv;
                                    acc2[l] += a[2] * bv;
                                    acc3[l] += a[3] * bv;
                                }
                            }
                        }
                        3 => {
                            for t in 0..d_rows {
                                let a = a_buf[t];
                                let b: &[f64; 16] =
                                    b_panel[t * 16..t * 16 + 16].try_into().unwrap();
                                for l in 0..16 {
                                    let bv = b[l];
                                    acc0[l] += a[0] * bv;
                                    acc1[l] += a[1] * bv;
                                    acc2[l] += a[2] * bv;
                                }
                            }
                        }
                        2 => {
                            for t in 0..d_rows {
                                let a = a_buf[t];
                                let b: &[f64; 16] =
                                    b_panel[t * 16..t * 16 + 16].try_into().unwrap();
                                for l in 0..16 {
                                    let bv = b[l];
                                    acc0[l] += a[0] * bv;
                                    acc1[l] += a[1] * bv;
                                }
                            }
                        }
                        _ => {
                            for t in 0..d_rows {
                                let a0 = a_buf[t][0];
                                let b: &[f64; 16] =
                                    b_panel[t * 16..t * 16 + 16].try_into().unwrap();
                                for l in 0..16 {
                                    acc0[l] += a0 * b[l];
                                }
                            }
                        }
                    }

                    let accs = [&acc0, &acc1, &acc2, &acc3];
                    let l_end = (m - j0).min(16);
                    for ia in 0..ib {
                        let ki = i0 + ia;
                        let svi = sv[ki];
                        let l_start = if j0 <= ki { ki - j0 + 1 } else { 0 };
                        if l_start >= l_end {
                            continue;
                        }
                        let sr = &mut sc[ia];
                        if svi == 0.0 {
                            for l in l_start..l_end {
                                let cj = cc[j0 + l];
                                sr[cj] = 0.0;
                            }
                        } else {
                            for l in l_start..l_end {
                                let kj = j0 + l;
                                let cj = cc[kj];
                                let svj = sv[kj];
                                sr[cj] = if svj == 0.0 {
                                    0.0
                                } else {
                                    (accs[ia][l] / (svi * svj)) as f32
                                };
                            }
                        }
                    }
                }
            });
    }

    if has_partial {
        for i in 0..n_cols {
            if col_kind[i] == 0 {
                continue;
            }
            let ki = col_kind[i];
            for j in (i + 1)..n_cols {
                let kj = col_kind[j];
                if kj == 0 || (ki == 1 && kj == 1 && m >= 2) {
                    continue;
                }
                let val = pair_corr_f64_raw(row_major, d_rows, n_cols, i, j);
                sym_out[i * n_cols + j] = val as f32;
            }
        }
    }

    mirror_upper_to_lower_f32_par(sym_out, n_cols);
}

/// 线程复用三路 peers 缓冲（随 `map_init` 生命周期自动释放，无常驻 TLS）。
struct PeersScratch {
    xind: Vec<(f32, u16)>,
    sind: Vec<(f32, u16)>,
    noind: Vec<(f32, u16)>,
    merged: Vec<(f32, u16)>,
}

impl PeersScratch {
    fn new(n: usize) -> Self {
        Self {
            xind: Vec::with_capacity(n),
            sind: Vec::with_capacity(512),
            noind: Vec::with_capacity(128),
            merged: Vec::with_capacity(256),
        }
    }
    #[inline]
    fn clear(&mut self) {
        self.xind.clear();
        self.sind.clear();
        self.noind.clear();
        self.merged.clear();
    }
}

#[inline]
fn select_top80_30_10(peers: &mut [(f32, u16)]) -> (usize, usize, usize) {
    let m = peers.len();
    let k80 = 80.min(m);
    if k80 < m {
        peers.select_nth_unstable_by(k80, cmp_peer_desc);
    }
    let k30 = 30.min(k80);
    if k30 < k80 {
        peers[..k80].select_nth_unstable_by(k30, cmp_peer_desc);
    }
    let k10 = 10.min(k30);
    if k10 < k30 {
        peers[..k30].select_nth_unstable_by(k10, cmp_peer_desc);
    }
    (k10, k30, k80)
}

/// 预打包的无分支 AVX-512 友好观测矩阵（8 × f64 = 恰好 1 个 ZMM 寄存器，零 NaN 分支）。
pub struct ObsPrepared {
    pub raw: Vec<[f32; N_OBS]>,
    pub val_f64: Vec<[f64; N_OBS]>,
    pub one_f64: Vec<[f64; N_OBS]>,
}

impl ObsPrepared {
    pub fn from_raw(raw: Vec<[f32; N_OBS]>) -> Self {
        let n = raw.len();
        let mut val_f64 = vec![[0.0f64; N_OBS]; n];
        let mut one_f64 = vec![[0.0f64; N_OBS]; n];
        for i in 0..n {
            for q in 0..N_OBS {
                if raw[i][q].is_finite() {
                    val_f64[i][q] = raw[i][q] as f64;
                    one_f64[i][q] = 1.0;
                }
            }
        }
        Self {
            raw,
            val_f64,
            one_f64,
        }
    }
}

/// 单张同构网络的完整每股输出（39 个孤立度/集中度特征 + 336 个同伴溢出/潜伏背离特征 + 8 个异业减同业溢出特征 = 383 列）。
pub const NET_OUT_COLS: usize = 39 + 336 + 8; // 383

#[derive(Clone, Copy)]
struct ScopeAcc {
    m: usize,
    sum_v: f64,
    sum_v2: f64,
    max_v: f32,
    max_j: usize,
    s70: f64,
    c70: usize,
    s85: f64,
    c85: usize,
    obs_thr70: [f64; N_OBS],
    cnt_thr70: [f64; N_OBS],
    obs_thr85: [f64; N_OBS],
    cnt_thr85: [f64; N_OBS],
    obs_wpos: [f64; N_OBS],
    wsum_pos: [f64; N_OBS],
}

impl ScopeAcc {
    #[inline(always)]
    fn new() -> Self {
        Self {
            m: 0,
            sum_v: 0.0,
            sum_v2: 0.0,
            max_v: f32::NEG_INFINITY,
            max_j: 0,
            s70: 0.0,
            c70: 0,
            s85: 0.0,
            c85: 0,
            obs_thr70: [0.0; N_OBS],
            cnt_thr70: [0.0; N_OBS],
            obs_thr85: [0.0; N_OBS],
            cnt_thr85: [0.0; N_OBS],
            obs_wpos: [0.0; N_OBS],
            wsum_pos: [0.0; N_OBS],
        }
    }

    /// 顺序扫描 `j = 0..n` 时更新单视野累加器（内层 8 路 f64 无分支 FMA）。
    #[inline(always)]
    fn push_ordered(&mut self, v: f32, j: usize, ov: &[f64; N_OBS], oo: &[f64; N_OBS]) {
        let vf = v as f64;
        self.m += 1;
        self.sum_v += vf;
        self.sum_v2 += vf * vf;
        if v > self.max_v {
            self.max_v = v;
            self.max_j = j;
        }
        if v > 0.0 {
            for q in 0..N_OBS {
                self.obs_wpos[q] += vf * ov[q];
                self.wsum_pos[q] += vf * oo[q];
            }
            if v > 0.70 {
                self.s70 += vf;
                self.c70 += 1;
                for q in 0..N_OBS {
                    self.obs_thr70[q] += ov[q];
                    self.cnt_thr70[q] += oo[q];
                }
                if v > 0.85 {
                    self.s85 += vf;
                    self.c85 += 1;
                    for q in 0..N_OBS {
                        self.obs_thr85[q] += ov[q];
                        self.cnt_thr85[q] += oo[q];
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn merge(&self, o: &Self) -> Self {
        let mut r = *self;
        r.m += o.m;
        r.sum_v += o.sum_v;
        r.sum_v2 += o.sum_v2;
        if o.m > 0
            && (self.m == 0 || o.max_v > r.max_v || (o.max_v == r.max_v && o.max_j < r.max_j))
        {
            r.max_v = o.max_v;
            r.max_j = o.max_j;
        }
        r.s70 += o.s70;
        r.c70 += o.c70;
        r.s85 += o.s85;
        r.c85 += o.c85;
        for q in 0..N_OBS {
            r.obs_thr70[q] += o.obs_thr70[q];
            r.cnt_thr70[q] += o.cnt_thr70[q];
            r.obs_thr85[q] += o.obs_thr85[q];
            r.cnt_thr85[q] += o.cnt_thr85[q];
            r.obs_wpos[q] += o.obs_wpos[q];
            r.wsum_pos[q] += o.wsum_pos[q];
        }
        r
    }
}

pub fn reduce_one_network(
    sym: &[f32],
    n: usize,
    ind: &[u8],
    obs: &ObsPrepared,
) -> Vec<[f32; NET_OUT_COLS]> {
    let obs_raw = &obs.raw[..];
    let obs_val = &obs.val_f64[..];
    let obs_one = &obs.one_f64[..];

    (0..n)
        .into_par_iter()
        .map_init(|| PeersScratch::new(n), |sc, i| {
            sc.clear();
            let mut out = [f32::NAN; NET_OUT_COLS];
            let row = &sym[i * n..(i + 1) * n];
            let gi = ind[i];
            let self_obs = obs_raw[i];

            let mut acc_xind = ScopeAcc::new();
            let mut acc_sind = ScopeAcc::new();
            let mut acc_noind = ScopeAcc::new();

            // 单趟顺序扫描 j = 0..n，同步分流 xind / sind / noind
            if gi >= 1 {
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let v = row[j];
                    if !v.is_finite() {
                        continue;
                    }
                    let gj = ind[j];
                    let ov = &obs_val[j];
                    let oo = &obs_one[j];
                    if gj == gi {
                        acc_sind.push_ordered(v, j, ov, oo);
                        sc.sind.push((v, j as u16));
                    } else if gj >= 1 {
                        acc_xind.push_ordered(v, j, ov, oo);
                        sc.xind.push((v, j as u16));
                    } else {
                        acc_noind.push_ordered(v, j, ov, oo);
                        sc.noind.push((v, j as u16));
                    }
                }
            } else {
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let v = row[j];
                    if !v.is_finite() {
                        continue;
                    }
                    let ov = &obs_val[j];
                    let oo = &obs_one[j];
                    acc_noind.push_ordered(v, j, ov, oo);
                    sc.noind.push((v, j as u16));
                }
            }

            let acc_all = acc_xind.merge(&acc_sind).merge(&acc_noind);

            let (k10_x, k30_x, k80_x) = select_top80_30_10(&mut sc.xind);
            let (k10_s, k30_s, k80_s) = select_top80_30_10(&mut sc.sind);
            let k80_n = 80.min(sc.noind.len());
            if k80_n < sc.noind.len() {
                sc.noind.select_nth_unstable_by(k80_n, cmp_peer_desc);
            }
            sc.merged.extend_from_slice(&sc.xind[..k80_x]);
            sc.merged.extend_from_slice(&sc.sind[..k80_s]);
            sc.merged.extend_from_slice(&sc.noind[..k80_n]);
            let (k10_a, k30_a, k80_a) = select_top80_30_10(&mut sc.merged);

            let mut iso_sc = [[f32::NAN; 11]; 3];
            let mut top30_spill_sc = [[f32::NAN; N_OBS]; 3];

            let scopes: [(usize, &ScopeAcc, &[(f32, u16)], usize, usize, usize); 3] = [
                (0, &acc_all, &sc.merged, k10_a, k30_a, k80_a),
                (1, &acc_xind, &sc.xind, k10_x, k30_x, k80_x),
                (2, &acc_sind, &sc.sind, k10_s, k30_s, k80_s),
            ];

            for &(sc_idx, acc, peers, k10, k30, k80) in &scopes {
                let m = acc.m;
                if m < 2 {
                    continue;
                }
                let mf = m as f64;
                let mean_v = acc.sum_v / mf;
                let std_v = ((acc.sum_v2 - mf * mean_v * mean_v) / (mf - 1.0))
                    .max(0.0)
                    .sqrt();

                let mut sk10 = 0.0f64;
                let mut obs_k10 = [0.0f64; N_OBS];
                let mut cnt_k10 = [0.0f64; N_OBS];
                for p in 0..k10 {
                    sk10 += peers[p].0 as f64;
                    let idx = peers[p].1 as usize;
                    let ov = &obs_val[idx];
                    let oo = &obs_one[idx];
                    for q in 0..N_OBS {
                        obs_k10[q] += ov[q];
                        cnt_k10[q] += oo[q];
                    }
                }

                let mut sk30 = sk10;
                let mut obs_k30 = obs_k10;
                let mut cnt_k30 = cnt_k10;
                for p in k10..k30 {
                    sk30 += peers[p].0 as f64;
                    let idx = peers[p].1 as usize;
                    let ov = &obs_val[idx];
                    let oo = &obs_one[idx];
                    for q in 0..N_OBS {
                        obs_k30[q] += ov[q];
                        cnt_k30[q] += oo[q];
                    }
                }

                let mut sk80 = sk30;
                let mut obs_k80 = obs_k30;
                let mut cnt_k80 = cnt_k30;
                for p in k30..k80 {
                    sk80 += peers[p].0 as f64;
                    let idx = peers[p].1 as usize;
                    let ov = &obs_val[idx];
                    let oo = &obs_one[idx];
                    for q in 0..N_OBS {
                        obs_k80[q] += ov[q];
                        cnt_k80[q] += oo[q];
                    }
                }

                let top10_sim = (sk10 / k10 as f64) as f32;
                let top30_sim = (sk30 / k30 as f64) as f32;
                let top80_sim = (sk80 / k80 as f64) as f32;
                let thr70_sim = if acc.c70 > 0 {
                    (acc.s70 / acc.c70 as f64) as f32
                } else {
                    f32::NAN
                };
                let thr85_sim = if acc.c85 > 0 {
                    (acc.s85 / acc.c85 as f64) as f32
                } else {
                    f32::NAN
                };
                let thr70_r = acc.c70 as f32 / m as f32;
                let thr85_r = acc.c85 as f32 / m as f32;
                let row_mean_f32 = mean_v as f32;

                iso_sc[sc_idx] = [
                    row_mean_f32,
                    acc.max_v,
                    std_v as f32,
                    top10_sim,
                    top30_sim,
                    top80_sim,
                    thr70_sim,
                    thr85_sim,
                    thr70_r,
                    thr85_r,
                    top10_sim - row_mean_f32,
                ];
                let iso_off = sc_idx * 11;
                for idx_s in 0..11 {
                    out[iso_off + idx_s] = iso_sc[sc_idx][idx_s];
                }

                let twin_obs = obs_raw[acc.max_j];
                for q in 0..N_OBS {
                    let pm_vals: [f32; 7] = [
                        twin_obs[q],
                        if cnt_k10[q] > 0.5 { (obs_k10[q] / cnt_k10[q]) as f32 } else { f32::NAN },
                        if cnt_k30[q] > 0.5 { (obs_k30[q] / cnt_k30[q]) as f32 } else { f32::NAN },
                        if cnt_k80[q] > 0.5 { (obs_k80[q] / cnt_k80[q]) as f32 } else { f32::NAN },
                        if acc.cnt_thr70[q] > 0.5 {
                            (acc.obs_thr70[q] / acc.cnt_thr70[q]) as f32
                        } else {
                            f32::NAN
                        },
                        if acc.cnt_thr85[q] > 0.5 {
                            (acc.obs_thr85[q] / acc.cnt_thr85[q]) as f32
                        } else {
                            f32::NAN
                        },
                        if acc.wsum_pos[q] > 1e-12 {
                            (acc.obs_wpos[q] / acc.wsum_pos[q]) as f32
                        } else {
                            f32::NAN
                        },
                    ];
                    top30_spill_sc[sc_idx][q] = pm_vals[2];
                    let sq = self_obs[q];
                    let sq_fin = sq.is_finite();
                    for cp in 0..7 {
                        let pm = pm_vals[cp];
                        let dv = if sq_fin && pm.is_finite() { sq - pm } else { f32::NAN };
                        let base = 39 + ((sc_idx * 7 + cp) * N_OBS + q) * 2;
                        out[base] = pm;
                        out[base + 1] = dv;
                    }
                }
            }

            // 异业减同业孤立度对比（6列）
            let contrast_idx = [0usize, 1, 3, 4, 8, 9];
            for (ci_pos, &si) in contrast_idx.iter().enumerate() {
                let a = iso_sc[1][si];
                let b = iso_sc[2][si];
                out[33 + ci_pos] = if a.is_finite() && b.is_finite() { a - b } else { f32::NAN };
            }

            // 异业减同业 topk30 同伴溢出对比（8列）
            for q in 0..N_OBS {
                let a = top30_spill_sc[1][q];
                let b = top30_spill_sc[2][q];
                out[39 + 336 + q] = if a.is_finite() && b.is_finite() { a - b } else { f32::NAN };
            }

            out
        })
        .collect()
}

pub fn generate_one_network_base_names(fp_name: &str) -> Vec<String> {
    let mut names = Vec::with_capacity(NET_OUT_COLS);
    let iso_specs: [(&str, &str); 11] = [
        ("row_all", "sim_mean"),
        ("row_max", "sim_max"),
        ("row_all", "sim_std"),
        ("topk10", "sim_mean"),
        ("topk30", "sim_mean"),
        ("topk80", "sim_mean"),
        ("thr70", "sim_mean"),
        ("thr85", "sim_mean"),
        ("thr70", "cnt_ratio"),
        ("thr85", "cnt_ratio"),
        ("topk10", "top10_excess"),
    ];
    for sc in 0..3 {
        for &(prm, st) in &iso_specs {
            names.push(format!("p2_iso__{}__{}__{}__full__{}", fp_name, SCOPE_NAMES[sc], prm, st));
        }
    }
    let contrast_idx = [0usize, 1, 3, 4, 8, 9];
    for &si in &contrast_idx {
        let (prm, st) = iso_specs[si];
        names.push(format!("p2_iso__{}__xind_m_sind__{}__full__{}", fp_name, prm, st));
    }
    for sc in 0..3 {
        for cp in 0..7 {
            for q in 0..N_OBS {
                names.push(format!(
                    "p2_spill__{}__{}__{}__{}__{}",
                    fp_name, SCOPE_NAMES[sc], COMP_NAMES[cp], OBS_PERIODS[q], OBS_NAMES[q]
                ));
                names.push(format!(
                    "p2_div__{}__{}__{}__{}__{}",
                    fp_name, SCOPE_NAMES[sc], COMP_NAMES[cp], OBS_PERIODS[q], OBS_NAMES[q]
                ));
            }
        }
    }
    for q in 0..N_OBS {
        names.push(format!(
            "p2_xscope__{}__xind_m_sind__topk30__{}__{}",
            fp_name, OBS_PERIODS[q], OBS_NAMES[q]
        ));
    }
    assert_eq!(names.len(), NET_OUT_COLS);
    names
}

/// 跨 8 张微观家谱网络提取多谱系共识与分歧（均值、离散度、金额谱减笔数谱、盘口谱减逐笔谱），共 176 列基础特征。
pub const CONSENSUS_COLS: usize = 48 + 128; // 176

pub fn compute_multi_fp_consensus(
    net_outs: &[Vec<[f32; NET_OUT_COLS]>; N_FP],
    n: usize,
) -> Vec<[f32; CONSENSUS_COLS]> {
    (0..n)
        .into_par_iter()
        .map(|i| {
            let mut out = [f32::NAN; CONSENSUS_COLS];
            let mut pos = 0usize;

            let summarize8 = |vals: [f32; N_FP]| -> [f32; 4] {
                let (mut s, mut cnt) = (0.0f32, 0usize);
                for &v in &vals {
                    if v.is_finite() {
                        s += v;
                        cnt += 1;
                    }
                }
                let mean = if cnt > 0 { s / cnt as f32 } else { f32::NAN };
                let std = if cnt >= 2 {
                    let mut v2 = 0.0f32;
                    for &v in &vals {
                        if v.is_finite() {
                            let d = v - mean;
                            v2 += d * d;
                        }
                    }
                    (v2 / (cnt - 1) as f32).sqrt()
                } else {
                    f32::NAN
                };
                let (mut sa, mut ca, mut sc_cnt, mut cc) = (0.0f32, 0usize, 0.0f32, 0usize);
                for &idx in &[1usize, 5, 7] {
                    if vals[idx].is_finite() {
                        sa += vals[idx];
                        ca += 1;
                    }
                }
                for &idx in &[0usize, 4, 6] {
                    if vals[idx].is_finite() {
                        sc_cnt += vals[idx];
                        cc += 1;
                    }
                }
                let amt_m_cnt = if ca > 0 && cc > 0 {
                    sa / ca as f32 - sc_cnt / cc as f32
                } else {
                    f32::NAN
                };
                let (mut sob, mut cob, mut strd, mut ctrd) = (0.0f32, 0usize, 0.0f32, 0usize);
                for &idx in &[2usize, 3] {
                    if vals[idx].is_finite() {
                        sob += vals[idx];
                        cob += 1;
                    }
                }
                for &idx in &[0usize, 1, 4, 5, 6, 7] {
                    if vals[idx].is_finite() {
                        strd += vals[idx];
                        ctrd += 1;
                    }
                }
                let ob_m_trd = if cob > 0 && ctrd > 0 {
                    sob / cob as f32 - strd / ctrd as f32
                } else {
                    f32::NAN
                };
                [mean, std, amt_m_cnt, ob_m_trd]
            };

            let iso_sel = [0usize, 1, 3, 4];
            for sc in 0..3 {
                for &si in &iso_sel {
                    let col_idx = sc * 11 + si;
                    let mut v8 = [f32::NAN; N_FP];
                    for f in 0..N_FP {
                        v8[f] = net_outs[f][i][col_idx];
                    }
                    let s4 = summarize8(v8);
                    for k in 0..4 {
                        out[pos] = s4[k];
                        pos += 1;
                    }
                }
            }

            for sc in 0..2 {
                let cp = 2usize;
                for q in 0..N_OBS {
                    let base = 39 + ((sc * 7 + cp) * N_OBS + q) * 2;
                    for sd in 0..2 {
                        let mut v8 = [f32::NAN; N_FP];
                        for f in 0..N_FP {
                            v8[f] = net_outs[f][i][base + sd];
                        }
                        let s4 = summarize8(v8);
                        for k in 0..4 {
                            out[pos] = s4[k];
                            pos += 1;
                        }
                    }
                }
            }

            assert_eq!(pos, CONSENSUS_COLS);
            out
        })
        .collect()
}

pub fn generate_consensus_base_names() -> Vec<String> {
    let mut names = Vec::with_capacity(CONSENSUS_COLS);
    let prm_4 = ["fp_mean", "fp_std", "amt_m_cnt", "ob_m_trd"];
    let iso_sel_names = [
        "sim_row_mean",
        "sim_row_max",
        "sim_topk10",
        "sim_topk30",
    ];
    for sc in 0..3 {
        for &st in &iso_sel_names {
            for &pm in &prm_4 {
                names.push(format!("p2_cons__fp8_all__{}__{}__full__{}", SCOPE_NAMES[sc], pm, st));
            }
        }
    }
    for sc in 0..2 {
        for q in 0..N_OBS {
            for logic_tag in ["p2_cons_spill", "p2_cons_div"] {
                for &pm in &prm_4 {
                    names.push(format!(
                        "{}__fp8_all__{}__{}__{}__{}",
                        logic_tag, SCOPE_NAMES[sc], pm, OBS_PERIODS[q], OBS_NAMES[q]
                    ));
                }
            }
        }
    }
    assert_eq!(names.len(), CONSENSUS_COLS);
    names
}
