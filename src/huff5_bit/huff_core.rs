//! 核心霍夫曼“0-1 电报带”建树（热门贴 1、冷门贴 0）、位并行 u64 压缩流、无分支 cmov 逆向自同步 DP 与单趟 48 桶密码学引擎。
//! 严禁使用闭区间 `..=`。

pub const MAX_ALPHA: usize = 18;
const MAX_NODES: usize = 2 * MAX_ALPHA - 1; // 35
const LUT_BITS: usize = 12;
const LUT_SIZE: usize = 1 << LUT_BITS; // 4096
const HIST_RUN_CAP: usize = 128;
const SYNC_CAP_256: usize = 256;
const SYNC_CAP_64: usize = 64;
const GARBLE_TRD_CAP: usize = 64;

/// S1_trd18 / S4_9 符号是否跳价查找表：sym9 = dp*3 + size_tier，dp != 1 即跳价
pub const IS_JUMP_S1: [u8; 18] = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1];

/// 6-bit 反转查表（将 LSB-first 6-mer 索引映射回原 MSB-first reg 索引）
const REV6: [u8; 64] = [
    0, 32, 16, 48, 8, 40, 24, 56, 4, 36, 20, 52, 12, 44, 28, 60,
    2, 34, 18, 50, 10, 42, 26, 58, 6, 38, 22, 54, 14, 46, 30, 62,
    1, 33, 17, 49, 9, 41, 25, 57, 5, 37, 21, 53, 13, 45, 29, 61,
    3, 35, 19, 51, 11, 43, 27, 59, 7, 39, 23, 55, 15, 47, 31, 63,
];
const REV4: [u8; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
const REV3: [u8; 8] = [0, 4, 2, 6, 1, 5, 3, 7];

/// 规范热门贴 `1`、冷门贴 `0` 霍夫曼树与单表 4KB 12-bit O(1) 解码查表。
#[derive(Clone)]
pub struct HuffmanBook {
    pub root: u8,
    pub child0: [u8; MAX_NODES], // 冷门分支固定贴 0
    pub child1: [u8; MAX_NODES], // 热门分支固定贴 1
    pub sym_of: [u8; MAX_NODES], // 叶子对应符号，内部节点为 u8::MAX
    pub code_len: [u8; MAX_ALPHA],
    pub code_bits: [u32; MAX_ALPHA], // 高位在前
    /// 打包编码查找表：`(code_len << 32) | code_bits_lsb`，单次加载完成位流编码
    pub code_enc: [u64; MAX_ALPHA],
    /// 打包事件层属性查找表：`len | (zeros << 8) | (first_bit << 16) | (last_bit << 24)`
    pub sym_pack: [u32; MAX_ALPHA],
    pub first_bit: [u8; MAX_ALPHA],
    pub last_bit: [u8; MAX_ALPHA],
    pub max_code_len: u8,
    /// 单表 4KB (LSB-first 12-bit 索引):
    /// - bit7 == 0: 叶子直达步长 (1..=12)
    /// - bit7 == 1: 走满 12 步后所处内部节点编号 (val & 0x7F)
    pub lut_lsb: [u8; LUT_SIZE],
}

impl HuffmanBook {
    #[inline(never)]
    pub fn build(counts: &[u64], alpha: usize, min_events: u64) -> Option<Self> {
        assert!(alpha >= 2 && alpha <= MAX_ALPHA);
        let mut tot = 0u64;
        for s in 0..alpha {
            tot = tot.saturating_add(counts[s]);
        }
        if tot < min_events {
            return None;
        }

        let mut weights = [0u64; MAX_NODES];
        let mut min_sym = [0u8; MAX_NODES];
        let mut child0 = [u8::MAX; MAX_NODES];
        let mut child1 = [u8::MAX; MAX_NODES];
        let mut sym_of = [u8::MAX; MAX_NODES];
        let mut active = [0usize; MAX_ALPHA];

        for s in 0..alpha {
            weights[s] = counts[s].saturating_mul(1024).saturating_add(1);
            min_sym[s] = s as u8;
            sym_of[s] = s as u8;
            active[s] = s;
        }

        let mut m = alpha;
        let mut next_id = alpha;
        while m > 1 {
            active[0..m].sort_by(|&a, &b| {
                weights[a]
                    .cmp(&weights[b])
                    .then_with(|| min_sym[a].cmp(&min_sym[b]))
            });
            let cold = active[0];
            let hot = active[1];
            let p = next_id;
            next_id += 1;

            child0[p] = cold as u8;
            child1[p] = hot as u8;
            weights[p] = weights[cold].saturating_add(weights[hot]);
            min_sym[p] = min_sym[cold].min(min_sym[hot]);

            active[0] = p;
            for k in 2..m {
                active[k - 1] = active[k];
            }
            m -= 1;
        }

        let root = active[0] as u8;
        let mut code_len = [0u8; MAX_ALPHA];
        let mut code_bits = [0u32; MAX_ALPHA];
        let mut code_enc = [0u64; MAX_ALPHA];
        let mut sym_pack = [0u32; MAX_ALPHA];
        let mut first_bit = [0u8; MAX_ALPHA];
        let mut last_bit = [0u8; MAX_ALPHA];
        let mut max_code_len = 0u8;

        let mut stack = [(root, 0u8, 0u32, 0u32); MAX_NODES];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (u, depth, bits_msb, bits_lsb) = stack[sp];
            let ui = u as usize;
            if sym_of[ui] != u8::MAX {
                let s = sym_of[ui] as usize;
                let zeros = depth - (bits_msb.count_ones() as u8);
                let fb = (bits_lsb & 1) as u8;
                let lb = (bits_msb & 1) as u8;
                code_len[s] = depth;
                code_bits[s] = bits_msb;
                code_enc[s] = ((depth as u64) << 32) | (bits_lsb as u64);
                sym_pack[s] = (depth as u32)
                    | ((zeros as u32) << 8)
                    | ((fb as u32) << 16)
                    | ((lb as u32) << 24);
                first_bit[s] = fb;
                last_bit[s] = lb;
                if depth > max_code_len {
                    max_code_len = depth;
                }
            } else {
                let c0 = child0[ui];
                let c1 = child1[ui];
                stack[sp] = (
                    c1,
                    depth + 1,
                    (bits_msb << 1) | 1,
                    bits_lsb | (1u32 << depth),
                );
                sp += 1;
                stack[sp] = (c0, depth + 1, bits_msb << 1, bits_lsb);
                sp += 1;
            }
        }

        // 严格核验 Kraft 等式 sum 2^(24 - L_s) == 2^24
        let mut kraft_num = 0u64;
        for s in 0..alpha {
            let l = code_len[s] as u32;
            assert!(l >= 1 && l < 24, "invalid Huffman codeword length {l}");
            kraft_num += 1u64 << (24 - l);
        }
        assert_eq!(kraft_num, 1u64 << 24, "Kraft equality violated");

        // O(4096) DFS 直接填充 4KB 12-bit LSB-first 快速查表
        let mut lut_lsb = [0u8; LUT_SIZE];
        let mut lstack = [(root, 0u8, 0usize); MAX_NODES];
        let mut lsp = 1usize;
        while lsp > 0 {
            lsp -= 1;
            let (u, depth, pat) = lstack[lsp];
            let ui = u as usize;
            if sym_of[ui] != u8::MAX {
                let step = 1usize << depth;
                let mut idx = pat;
                while idx < LUT_SIZE {
                    lut_lsb[idx] = depth;
                    idx += step;
                }
            } else if (depth as usize) == LUT_BITS {
                lut_lsb[pat] = 0x80 | u;
            } else {
                let bit = 1usize << depth;
                lstack[lsp] = (child1[ui], depth + 1, pat | bit);
                lsp += 1;
                lstack[lsp] = (child0[ui], depth + 1, pat);
                lsp += 1;
            }
        }

        Some(Self {
            root,
            child0,
            child1,
            sym_of,
            code_len,
            code_bits,
            code_enc,
            sym_pack,
            first_bit,
            last_bit,
            max_code_len,
            lut_lsb,
        })
    }

    #[inline]
    pub fn codeword_string(&self, s: usize) -> String {
        let len = self.code_len[s] as usize;
        let bits = self.code_bits[s];
        let mut out = String::with_capacity(len);
        for k in 0..len {
            let b = (bits >> (len - 1 - k)) & 1;
            out.push(if b == 0 { '0' } else { '1' });
        }
        out
    }

    /// 朴素前向逐位模拟盲解（专用于冒烟测试与单股全量逐笔对账核验）
    pub fn simulate_resync_forward(&self, sc: &TapeScratch, start_pos: usize) -> (u32, u32) {
        let m = sc.m_bits;
        let n = sc.word_start.len().saturating_sub(1);
        if start_pos > m {
            return (u32::MAX, u32::MAX);
        }
        let mut p = start_pos;
        loop {
            if let Ok(tid) = sc.word_start[0..(n + 1)].binary_search(&(p as u32)) {
                return (p as u32, tid as u32);
            }
            if p >= m {
                return (u32::MAX, u32::MAX);
            }
            let mut u = self.root as usize;
            while self.sym_of[u] == u8::MAX {
                if p >= m {
                    return (u32::MAX, u32::MAX);
                }
                u = if sc.get_bit(p) == 0 {
                    self.child0[u] as usize
                } else {
                    self.child1[u] as usize
                };
                p += 1;
            }
        }
    }
}

/// 紧凑位流电报带工作缓冲（8x 压缩内存，免 boundary_trade_id，acc_sub/acc_p0 堆驻留防栈膨胀）
pub struct TapeScratch {
    pub bits_u64: Vec<u64>,
    pub m_bits: usize,
    pub word_start: Vec<u32>,
    /// next_sync_tid[p] = 从 bit 位置 p 盲解首次撞上真实词边界对应的局部交易号 (0..=n)，未重同步为 u32::MAX
    pub next_sync_tid: Vec<u32>,
    pub acc_sub: Box<SliceAcc>,
    pub acc_p0: Box<SliceAcc>,
}

impl Default for TapeScratch {
    fn default() -> Self {
        Self {
            bits_u64: Vec::new(),
            m_bits: 0,
            word_start: Vec::new(),
            next_sync_tid: Vec::new(),
            acc_sub: SliceAcc::new_boxed(),
            acc_p0: SliceAcc::new_boxed(),
        }
    }
}

impl TapeScratch {
    #[inline(always)]
    pub fn get_bit(&self, p: usize) -> u8 {
        ((unsafe { *self.bits_u64.get_unchecked(p >> 6) } >> (p & 63)) & 1) as u8
    }

    #[inline(always)]
    pub fn sync_pos_and_tid(&self, p: usize) -> (u32, u32) {
        let tid = self.next_sync_tid[p];
        if tid == u32::MAX {
            (u32::MAX, u32::MAX)
        } else {
            (self.word_start[tid as usize], tid)
        }
    }

    /// 编译符号切片 `syms[0..n]` 为 LSB-first 紧凑 `u64` 位流，并执行无分支 cmov 逆向自同步 DP
    #[inline(never)]
    pub fn compile_and_solve_sync(&mut self, syms: &[u8], book: &HuffmanBook) {
        let n = syms.len();
        self.word_start.clear();
        self.word_start.reserve(n + 1);
        self.bits_u64.clear();
        self.bits_u64.reserve((n * 5) / 64 + 4);

        let mut acc = 0u64;
        let mut nbits = 0u32;
        let mut bit_pos = 0u32;
        let enc = &book.code_enc;

        for &sym in syms {
            self.word_start.push(bit_pos);
            let packed = unsafe { *enc.get_unchecked(sym as usize) };
            let len = (packed >> 32) as u32;
            let cw = packed & 0xFFFF_FFFF;
            bit_pos += len;
            acc |= cw << nbits;
            let new_nbits = nbits + len;
            if new_nbits >= 64 {
                self.bits_u64.push(acc);
                acc = cw >> (64 - nbits);
                nbits = new_nbits - 64;
            } else {
                nbits = new_nbits;
            }
        }
        let m = bit_pos as usize;
        self.m_bits = m;
        self.word_start.push(bit_pos);
        if nbits > 0 {
            self.bits_u64.push(acc);
        }
        // 尾部追加 2 个零 u64 哨兵（16 字节），确保任意 idx < m 的 u32/u64 非对齐读永不越界
        self.bits_u64.push(0);
        self.bits_u64.push(0);

        if self.next_sync_tid.len() < m + 1 {
            self.next_sync_tid.resize(m + 1, u32::MAX);
        }
        self.next_sync_tid[m] = n as u32;
        if m == 0 || n == 0 {
            return;
        }

        let nst = self.next_sync_tid.as_mut_ptr();
        let ws_ptr = self.word_start.as_ptr();
        let byte_ptr = self.bits_u64.as_ptr() as *const u8;
        let lut = &book.lut_lsb;

        // 找到最大的 trade 下标 fast_t 使得 word_start[fast_t] <= m.saturating_sub(12)
        let fast_limit = m.saturating_sub(LUT_BITS);
        let mut fast_t = n;
        while fast_t > 0 && (self.word_start[fast_t] as usize) > fast_limit {
            fast_t -= 1;
        }

        // 1. 尾部交易 [fast_t .. n)：直接走树处理，严格避开越界
        let mut t = n;
        let mut we = m;
        while t > fast_t {
            t -= 1;
            let ws = unsafe { *ws_ptr.add(t) } as usize;
            let mut idx = we;
            while idx > ws + 1 {
                idx -= 1;
                let mut u = book.root as usize;
                let mut q = idx;
                let mut hit_leaf = false;
                while q < m {
                    let b = (unsafe { *self.bits_u64.get_unchecked(q >> 6) } >> (q & 63)) & 1;
                    u = if b == 0 {
                        book.child0[u] as usize
                    } else {
                        book.child1[u] as usize
                    };
                    q += 1;
                    if book.sym_of[u] != u8::MAX {
                        hit_leaf = true;
                        break;
                    }
                }
                unsafe {
                    *nst.add(idx) = if hit_leaf { *nst.add(q) } else { u32::MAX };
                }
            }
            unsafe {
                *nst.add(ws) = t as u32;
            }
            we = ws;
        }

        // 2. 主干交易 [0 .. fast_t)：跳过全部词边界位（零边界查表、单指令 4B 读 + 4KB LUT，仅载 1 次 word_start）
        if book.max_code_len as usize <= LUT_BITS {
            let mut t = fast_t;
            while t > 0 {
                t -= 1;
                let ws = unsafe { *ws_ptr.add(t) } as usize;
                let mut idx = we;
                while idx > ws + 1 {
                    idx -= 1;
                    let raw = unsafe { (byte_ptr.add(idx >> 3) as *const u32).read_unaligned() };
                    let pat = ((raw >> (idx & 7)) & 0xFFF) as usize;
                    let step = unsafe { *lut.get_unchecked(pat) } as usize;
                    unsafe {
                        *nst.add(idx) = *nst.add(idx + step);
                    }
                }
                unsafe {
                    *nst.add(ws) = t as u32;
                }
                we = ws;
            }
        } else {
            let mut t = fast_t;
            while t > 0 {
                t -= 1;
                let ws = unsafe { *ws_ptr.add(t) } as usize;
                let mut idx = we;
                while idx > ws + 1 {
                    idx -= 1;
                    let raw = unsafe { (byte_ptr.add(idx >> 3) as *const u32).read_unaligned() };
                    let pat = ((raw >> (idx & 7)) & 0xFFF) as usize;
                    let entry = unsafe { *lut.get_unchecked(pat) };
                    let val = if entry < 0x80 {
                        unsafe { *nst.add(idx + (entry as usize)) }
                    } else {
                        let mut u = (entry & 0x7F) as usize;
                        let mut qq = idx + LUT_BITS;
                        while qq < m && book.sym_of[u] == u8::MAX {
                            let b =
                                (unsafe { *self.bits_u64.get_unchecked(qq >> 6) } >> (qq & 63)) & 1;
                            u = if b == 0 {
                                book.child0[u] as usize
                            } else {
                                book.child1[u] as usize
                            };
                            qq += 1;
                        }
                        if book.sym_of[u] != u8::MAX {
                            unsafe { *nst.add(qq) }
                        } else {
                            u32::MAX
                        }
                    };
                    unsafe {
                        *nst.add(idx) = val;
                    }
                }
                unsafe {
                    *nst.add(ws) = t as u32;
                }
                we = ws;
            }
        }
    }
}

/// 紧凑栈上 12B/状态 后缀自动机 + 零基数排序 select_nth_unstable 精确 LZ 复杂度（与 features_core::lz_complexity_1d 逐位一致）
#[derive(Clone, Copy)]
struct SamState16 {
    len: u16,
    link: u16,
    trans: [u16; 4],
}

impl SamState16 {
    #[inline(always)]
    const fn new(len: u16) -> Self {
        Self {
            len,
            link: u16::MAX,
            trans: [u16::MAX; 4],
        }
    }
}

#[inline]
fn lz_complexity_simple_stack(seq: &[u8]) -> usize {
    let n = seq.len();
    if n == 0 {
        return 0;
    }
    let mut complexity = 0usize;
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j <= n {
            let sub_len = j - i;
            let search_end = j - 1;
            if search_end < sub_len {
                break;
            }
            let mut found = false;
            let limit = search_end - sub_len + 1;
            for start_pos in 0..limit {
                if seq[start_pos..start_pos + sub_len] == seq[i..j] {
                    found = true;
                    break;
                }
            }
            if found && j < n {
                j += 1;
            } else {
                break;
            }
        }
        complexity += 1;
        i = j;
    }
    complexity
}

#[inline(never)]
fn lz_complexity_sam16_stack(seq: &[u8]) -> usize {
    let n = seq.len();
    if n <= 64 {
        return lz_complexity_simple_stack(seq);
    }
    // n <= 256 => 最多 2*n <= 512 状态，6 KB 栈驻留 L1
    let mut states = [SamState16::new(0); 512];
    let mut n_states = 1usize;
    let mut last = 0usize;
    let mut complexity = 0usize;
    let mut i = 0usize;
    while i < n {
        let mut state = 0usize;
        let mut j = i;
        while j < n {
            let nxt = unsafe { states.get_unchecked(state).trans[*seq.get_unchecked(j) as usize] };
            if nxt != u16::MAX {
                state = nxt as usize;
                j += 1;
            } else {
                break;
            }
        }
        if j == n {
            complexity += 1;
            break;
        }
        complexity += 1;
        let phrase_end = j + 1;
        for &c_u8 in &seq[i..phrase_end] {
            let c = c_u8 as usize;
            let cur_index = n_states;
            n_states += 1;
            let cur_len = states[last].len + 1;
            states[cur_index] = SamState16::new(cur_len);
            let mut p = last as u16;
            while p != u16::MAX {
                let pi = p as usize;
                if states[pi].trans[c] != u16::MAX {
                    break;
                }
                states[pi].trans[c] = cur_index as u16;
                p = states[pi].link;
            }
            if p != u16::MAX {
                let pi = p as usize;
                let q = states[pi].trans[c];
                let qi = q as usize;
                if states[pi].len + 1 == states[qi].len {
                    states[cur_index].link = q;
                } else {
                    let clone_idx = n_states;
                    n_states += 1;
                    let mut cloned = states[qi];
                    cloned.len = states[pi].len + 1;
                    states[clone_idx] = cloned;
                    states[qi].link = clone_idx as u16;
                    states[cur_index].link = clone_idx as u16;
                    let mut cur_p = p;
                    while cur_p != u16::MAX {
                        let cpi = cur_p as usize;
                        if states[cpi].trans[c] == q {
                            states[cpi].trans[c] = clone_idx as u16;
                            cur_p = states[cpi].link;
                        } else {
                            break;
                        }
                    }
                }
            } else {
                states[cur_index].link = 0;
            }
            last = cur_index;
        }
        i = phrase_end;
    }
    complexity
}

/// 专供分块零计数数组 `zeros[0..n]`（`8 <= n <= 256`）的高速精确 LZ 复杂度（零浮点除法、零基数排序、零堆分配）
#[inline(never)]
fn blk_zeros_lz_complexity(zeros: &[u32]) -> f32 {
    let n = zeros.len();
    debug_assert!(n >= 8 && n <= 256);
    let mut tmp = [0u32; 256];
    tmp[0..n].copy_from_slice(zeros);
    let idx0 = ((n - 1) as f32 * 0.33f32) as usize;
    let idx1 = ((n - 1) as f32 * 0.66f32) as usize;
    let (_, t0_ref, right) = tmp[0..n].select_nth_unstable(idx0);
    let t0 = *t0_ref;
    let t1 = if idx1 > idx0 {
        *right.select_nth_unstable(idx1 - idx0 - 1).1
    } else {
        t0
    };

    let mut disc = [0u8; 256];
    let mut seen_mask = 0u8;
    for i in 0..n {
        let v = zeros[i];
        let sym = if v <= t0 {
            1u8
        } else if v <= t1 {
            2u8
        } else {
            3u8
        };
        seen_mask |= 1u8 << sym;
        disc[i] = sym;
    }
    // seen_mask == 0b1110 (14) 当且仅当 1, 2, 3 三种符号全部出现，否则直接返回 NaN 免建 SAM！
    if seen_mask != 0b1110 {
        return f32::NAN;
    }
    let complexity = lz_complexity_sam16_stack(&disc[0..n]);
    let log_n_base_k = (n as f32).ln() / 3.0f32.ln();
    (complexity as f32) * log_n_base_k / (n as f32)
}

/// 整数游程直方图（`1..HIST_RUN_CAP` 原地计数 + 超长极值小数组）精确矩与分位数计算，O(128) 零大数组排序。
struct IntRunStats {
    count: u64,
    mean: f64,
    std: f64,
    skew: f64,
    p95: f64,
    p99: f64,
    max: u32,
}

impl IntRunStats {
    const EMPTY: Self = Self {
        count: 0,
        mean: f64::NAN,
        std: f64::NAN,
        skew: f64::NAN,
        p95: f64::NAN,
        p99: f64::NAN,
        max: 0,
    };
}

fn summarize_run_hist(hist: &[u32; HIST_RUN_CAP], overflow: &mut Vec<u32>) -> IntRunStats {
    let mut n = 0u64;
    let mut sum = 0.0f64;
    let mut max_v = 0u32;
    for r in 1..HIST_RUN_CAP {
        let c = hist[r] as u64;
        if c > 0 {
            n += c;
            sum += (c as f64) * (r as f64);
            max_v = r as u32;
        }
    }
    if !overflow.is_empty() {
        overflow.sort_unstable();
        for &v in overflow.iter() {
            n += 1;
            sum += v as f64;
            if v > max_v {
                max_v = v;
            }
        }
    }
    if n == 0 {
        return IntRunStats::EMPTY;
    }
    let nf = n as f64;
    let mean = sum / nf;
    let (mut s2, mut s3) = (0.0f64, 0.0f64);
    for r in 1..HIST_RUN_CAP {
        let c = hist[r];
        if c > 0 {
            let d = (r as f64) - mean;
            let d2 = d * d;
            s2 += (c as f64) * d2;
            s3 += (c as f64) * d2 * d;
        }
    }
    for &v in overflow.iter() {
        let d = (v as f64) - mean;
        let d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
    }
    let std = if n >= 2 {
        (s2 / (nf - 1.0)).sqrt()
    } else {
        f64::NAN
    };
    let skew = if n < 3 {
        f64::NAN
    } else {
        let k2 = s2 / (nf - 1.0);
        if k2.abs() < 1e-30 {
            0.0
        } else {
            let k3 = nf * s3 / ((nf - 1.0) * (nf - 2.0));
            k3 / k2.powf(1.5)
        }
    };

    let at_idx = |target_idx: u64| -> f64 {
        let mut cum = 0u64;
        for r in 1..HIST_RUN_CAP {
            let c = hist[r] as u64;
            if cum + c > target_idx {
                return r as f64;
            }
            cum += c;
        }
        let off = (target_idx - cum) as usize;
        overflow[off.min(overflow.len().saturating_sub(1))] as f64
    };
    let quantile = |q: f64| -> f64 {
        if n == 1 {
            return max_v as f64;
        }
        let pos = q * ((n - 1) as f64);
        let lo = pos.floor() as u64;
        let hi = (lo + 1).min(n - 1);
        let frac = pos - (lo as f64);
        if lo == hi {
            at_idx(lo)
        } else {
            at_idx(lo) * (1.0 - frac) + at_idx(hi) * frac
        }
    };

    IntRunStats {
        count: n,
        mean,
        std,
        skew,
        p95: quantile(0.95),
        p99: quantile(0.99),
        max: max_v,
    }
}

fn quantile_bounded_hist(hist: &[u32], n: u64, q: f64) -> f64 {
    if n == 0 {
        return f64::NAN;
    }
    let at_idx = |target: u64| -> f64 {
        let mut cum = 0u64;
        for i in 0..hist.len() {
            let c = hist[i] as u64;
            if cum + c > target {
                return i as f64;
            }
            cum += c;
        }
        (hist.len() - 1) as f64
    };
    if n == 1 {
        return at_idx(0);
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as u64;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    if lo == hi {
        at_idx(lo)
    } else {
        at_idx(lo) * (1.0 - frac) + at_idx(hi) * frac
    }
}

pub const N_SLICE_METRICS: usize = 64;
pub const N_CORE_5M_METRICS: usize = 12;
pub const N_CAMP_SLICE_METRICS: usize = 40;
pub const N_CAMP_5M_METRICS: usize = 8;

/// 单段可拼接统计累加器（保存首尾游程与内部精确直方图/脉冲间距，实现 48 桶单趟扫完并无损拼接成 40m 时段与全天时段）
pub struct SliceAcc {
    pub t0: usize,
    pub t1: usize,
    pub p0: usize,
    pub p1: usize,
    // 比特层
    pub zero_cnt: usize,
    pub cnt6_rev: [u32; 64],
    pub n_runs: usize,
    pub head_val: u8,
    pub head_len: usize,
    pub tail_val: u8,
    pub tail_len: usize,
    pub hist_r0: [u32; HIST_RUN_CAP],
    pub hist_r1: [u32; HIST_RUN_CAP],
    pub r0_overflow: Vec<u32>,
    pub r1_overflow: Vec<u32>,
    pub pulse_cnt: [u64; 3],
    pub pulse_bits: [u64; 3],
    pub first_pulse_start: [usize; 3],
    pub last_pulse_end: [usize; 3],
    pub w_cnt: [u64; 3],
    pub w_sum: [u64; 3],
    pub w_sum2: [u128; 3],
    // 事件层
    pub sum_l: u64,
    pub sum_l2: u64,
    pub cnt_len_short: usize,
    pub cnt_len_deep: usize,
    pub tot_wanyuan: f64,
    pub jump_bits: usize,
    pub jump_evts: usize,
    pub jump_zeros: usize,
    pub jump_dt: f64,
    pub flat_bits: usize,
    pub flat_evts: usize,
    pub flat_zeros: usize,
    pub flat_dt: f64,
    pub hist_sync: [u32; SYNC_CAP_256 + 1],
    pub sync_n: u64,
    pub sync_sum: u64,
    pub sync_sum2: u64,
    pub uncensored_256_n: u64,
    pub lockloss_256_cnt: u64,
    pub uncensored_64_n: u64,
    pub lockloss_64_cnt: u64,
    pub instant_heal_cnt: u64,
    pub mid_hist_sync: [u32; SYNC_CAP_256 + 1],
    pub mid_n: u64,
    pub mid_sum: u64,
    pub hist_garble: [u32; GARBLE_TRD_CAP + 1],
    pub garble_n: u64,
    pub garble_sum: u64,
    pub qtot_gn: u64,
    pub qtot_gsum: u64,
    pub x_cnt: [u64; 4],
    pub first_bit_zero_cnt: usize,
}

impl Default for SliceAcc {
    fn default() -> Self {
        Self {
            t0: 0,
            t1: 0,
            p0: 0,
            p1: 0,
            zero_cnt: 0,
            cnt6_rev: [0; 64],
            n_runs: 0,
            head_val: 0,
            head_len: 0,
            tail_val: 0,
            tail_len: 0,
            hist_r0: [0; HIST_RUN_CAP],
            hist_r1: [0; HIST_RUN_CAP],
            r0_overflow: Vec::new(),
            r1_overflow: Vec::new(),
            pulse_cnt: [0; 3],
            pulse_bits: [0; 3],
            first_pulse_start: [usize::MAX; 3],
            last_pulse_end: [usize::MAX; 3],
            w_cnt: [0; 3],
            w_sum: [0; 3],
            w_sum2: [0; 3],
            sum_l: 0,
            sum_l2: 0,
            cnt_len_short: 0,
            cnt_len_deep: 0,
            tot_wanyuan: 0.0,
            jump_bits: 0,
            jump_evts: 0,
            jump_zeros: 0,
            jump_dt: 0.0,
            flat_bits: 0,
            flat_evts: 0,
            flat_zeros: 0,
            flat_dt: 0.0,
            hist_sync: [0; SYNC_CAP_256 + 1],
            sync_n: 0,
            sync_sum: 0,
            sync_sum2: 0,
            uncensored_256_n: 0,
            lockloss_256_cnt: 0,
            uncensored_64_n: 0,
            lockloss_64_cnt: 0,
            instant_heal_cnt: 0,
            mid_hist_sync: [0; SYNC_CAP_256 + 1],
            mid_n: 0,
            mid_sum: 0,
            hist_garble: [0; GARBLE_TRD_CAP + 1],
            garble_n: 0,
            garble_sum: 0,
            qtot_gn: 0,
            qtot_gsum: 0,
            x_cnt: [0; 4],
            first_bit_zero_cnt: 0,
        }
    }
}

impl SliceAcc {
    #[inline(never)]
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }

    pub fn reset(&mut self) {
        self.t0 = 0;
        self.t1 = 0;
        self.p0 = 0;
        self.p1 = 0;
        self.zero_cnt = 0;
        self.cnt6_rev.fill(0);
        self.n_runs = 0;
        self.head_val = 0;
        self.head_len = 0;
        self.tail_val = 0;
        self.tail_len = 0;
        self.hist_r0.fill(0);
        self.hist_r1.fill(0);
        self.r0_overflow.clear();
        self.r1_overflow.clear();
        self.pulse_cnt = [0; 3];
        self.pulse_bits = [0; 3];
        self.first_pulse_start = [usize::MAX; 3];
        self.last_pulse_end = [usize::MAX; 3];
        self.w_cnt = [0; 3];
        self.w_sum = [0; 3];
        self.w_sum2 = [0; 3];
        self.sum_l = 0;
        self.sum_l2 = 0;
        self.cnt_len_short = 0;
        self.cnt_len_deep = 0;
        self.tot_wanyuan = 0.0;
        self.jump_bits = 0;
        self.jump_evts = 0;
        self.jump_zeros = 0;
        self.jump_dt = 0.0;
        self.flat_bits = 0;
        self.flat_evts = 0;
        self.flat_zeros = 0;
        self.flat_dt = 0.0;
        self.hist_sync.fill(0);
        self.sync_n = 0;
        self.sync_sum = 0;
        self.sync_sum2 = 0;
        self.uncensored_256_n = 0;
        self.lockloss_256_cnt = 0;
        self.uncensored_64_n = 0;
        self.lockloss_64_cnt = 0;
        self.instant_heal_cnt = 0;
        self.mid_hist_sync.fill(0);
        self.mid_n = 0;
        self.mid_sum = 0;
        self.hist_garble.fill(0);
        self.garble_n = 0;
        self.garble_sum = 0;
        self.qtot_gn = 0;
        self.qtot_gsum = 0;
        self.x_cnt = [0; 4];
        self.first_bit_zero_cnt = 0;
    }

    #[inline(always)]
    fn push_interior_run_0(&mut self, len: usize, run_start: usize, run_end: usize) {
        if len < HIST_RUN_CAP {
            unsafe {
                *self.hist_r0.get_unchecked_mut(len) += 1;
            }
        } else {
            self.r0_overflow.push(len as u32);
        }
        if len >= 4 {
            let ks = [4usize, 6usize, 8usize];
            for ki in 0..3 {
                if len >= ks[ki] {
                    self.pulse_cnt[ki] += 1;
                    self.pulse_bits[ki] += len as u64;
                    if self.first_pulse_start[ki] == usize::MAX {
                        self.first_pulse_start[ki] = run_start;
                    } else {
                        let wait = (run_start - self.last_pulse_end[ki]) as u64;
                        self.w_cnt[ki] += 1;
                        self.w_sum[ki] += wait;
                        self.w_sum2[ki] += (wait as u128) * (wait as u128);
                    }
                    self.last_pulse_end[ki] = run_end;
                } else {
                    break;
                }
            }
        }
    }

    #[inline(always)]
    fn push_interior_run_1(&mut self, len: usize) {
        if len < HIST_RUN_CAP {
            unsafe {
                *self.hist_r1.get_unchecked_mut(len) += 1;
            }
        } else {
            self.r1_overflow.push(len as u32);
        }
    }

    #[inline(always)]
    fn push_interior_run(&mut self, val: u8, len: usize, run_start: usize, run_end: usize) {
        if val == 0 {
            self.push_interior_run_0(len, run_start, run_end);
        } else {
            self.push_interior_run_1(len);
        }
    }

    #[inline(always)]
    fn append_run_general(&mut self, val: u8, len: usize, run_start: usize) {
        if self.n_runs == 0 {
            self.n_runs = 1;
            self.head_val = val;
            self.head_len = len;
            self.tail_val = val;
            self.tail_len = len;
        } else if self.n_runs == 1 {
            if val == self.head_val {
                self.head_len += len;
                self.tail_len = self.head_len;
            } else {
                self.n_runs = 2;
                self.tail_val = val;
                self.tail_len = len;
            }
        } else if val == self.tail_val {
            self.tail_len += len;
        } else {
            let old_val = self.tail_val;
            let old_len = self.tail_len;
            self.push_interior_run(old_val, old_len, run_start - old_len, run_start);
            self.tail_val = val;
            self.tail_len = len;
            self.n_runs += 1;
        }
    }

    /// 专供严格交替内循环：已知 `self.n_runs >= 2 && self.tail_val == 1`，追加新 0-游程
    #[inline(always)]
    fn append_alt_run_0(&mut self, len: usize) {
        let old_len = self.tail_len;
        self.push_interior_run_1(old_len);
        self.tail_val = 0;
        self.tail_len = len;
        self.n_runs += 1;
    }

    /// 专供严格交替内循环：已知 `self.n_runs >= 2 && self.tail_val == 0`，追加新 1-游程（`run_start` 是本 1-游程起点，即前 0-游程终点）
    #[inline(always)]
    fn append_alt_run_1(&mut self, len: usize, run_start: usize) {
        let old_len = self.tail_len;
        self.push_interior_run_0(old_len, run_start - old_len, run_start);
        self.tail_val = 1;
        self.tail_len = len;
        self.n_runs += 1;
    }

    /// 将紧邻右段 `b`（已扫描完的 40m 子时段）无损并入左段 `self`（全天累加器 `acc_p0`）
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn merge_right<const JUMP_IS_S1_SYM: bool>(
        &mut self,
        b: &SliceAcc,
        bits_u64: &[u64],
        syms: &[u8],
        book: &HuffmanBook,
        evt_time_sec: &[f32],
        jump_src: &[u8],
    ) {
        if b.t1 <= b.t0 {
            return;
        }
        if self.t1 <= self.t0 {
            self.t0 = b.t0;
            self.t1 = b.t1;
            self.p0 = b.p0;
            self.p1 = b.p1;
            self.zero_cnt = b.zero_cnt;
            self.cnt6_rev = b.cnt6_rev;
            self.n_runs = b.n_runs;
            self.head_val = b.head_val;
            self.head_len = b.head_len;
            self.tail_val = b.tail_val;
            self.tail_len = b.tail_len;
            self.hist_r0 = b.hist_r0;
            self.hist_r1 = b.hist_r1;
            self.r0_overflow.clear();
            self.r0_overflow.extend_from_slice(&b.r0_overflow);
            self.r1_overflow.clear();
            self.r1_overflow.extend_from_slice(&b.r1_overflow);
            self.pulse_cnt = b.pulse_cnt;
            self.pulse_bits = b.pulse_bits;
            self.first_pulse_start = b.first_pulse_start;
            self.last_pulse_end = b.last_pulse_end;
            self.w_cnt = b.w_cnt;
            self.w_sum = b.w_sum;
            self.w_sum2 = b.w_sum2;
            self.sum_l = b.sum_l;
            self.sum_l2 = b.sum_l2;
            self.cnt_len_short = b.cnt_len_short;
            self.cnt_len_deep = b.cnt_len_deep;
            self.tot_wanyuan = b.tot_wanyuan;
            self.jump_bits = b.jump_bits;
            self.jump_evts = b.jump_evts;
            self.jump_zeros = b.jump_zeros;
            self.jump_dt = b.jump_dt;
            self.flat_bits = b.flat_bits;
            self.flat_evts = b.flat_evts;
            self.flat_zeros = b.flat_zeros;
            self.flat_dt = b.flat_dt;
            self.hist_sync = b.hist_sync;
            self.sync_n = b.sync_n;
            self.sync_sum = b.sync_sum;
            self.sync_sum2 = b.sync_sum2;
            self.uncensored_256_n = b.uncensored_256_n;
            self.lockloss_256_cnt = b.lockloss_256_cnt;
            self.uncensored_64_n = b.uncensored_64_n;
            self.lockloss_64_cnt = b.lockloss_64_cnt;
            self.instant_heal_cnt = b.instant_heal_cnt;
            self.mid_hist_sync = b.mid_hist_sync;
            self.mid_n = b.mid_n;
            self.mid_sum = b.mid_sum;
            self.hist_garble = b.hist_garble;
            self.garble_n = b.garble_n;
            self.garble_sum = b.garble_sum;
            self.qtot_gn = b.qtot_gn;
            self.qtot_gsum = b.qtot_gsum;
            self.x_cnt = b.x_cnt;
            self.first_bit_zero_cnt = b.first_bit_zero_cnt;
            return;
        }

        // 1. 跨边界 6-mer 补齐（至多 5 个）
        let a_p0 = self.p0;
        let a_p1 = self.p1;
        let b_p1 = b.p1;
        let byte_ptr = bits_u64.as_ptr() as *const u8;
        let cross_lo = a_p0.max(a_p1.saturating_sub(5));
        let cross_hi = a_p1.min(b_p1.saturating_sub(5));
        for pos in cross_lo..cross_hi {
            let raw = unsafe { (byte_ptr.add(pos >> 3) as *const u32).read_unaligned() };
            let pat6 = ((raw >> (pos & 7)) & 63) as usize;
            self.cnt6_rev[pat6] += 1;
        }
        for g in 0..64 {
            self.cnt6_rev[g] += b.cnt6_rev[g];
        }
        self.zero_cnt += b.zero_cnt;

        // 2. 跨边界游程与脉冲拼接
        let mut merge_b_interior = false;
        if self.n_runs == 1 && b.n_runs == 1 {
            if self.head_val == b.head_val {
                self.head_len += b.head_len;
                self.tail_len = self.head_len;
            } else {
                self.tail_val = b.head_val;
                self.tail_len = b.head_len;
                self.n_runs = 2;
            }
        } else if self.n_runs == 1 && b.n_runs >= 2 {
            if self.head_val == b.head_val {
                self.head_len += b.head_len;
                self.n_runs = b.n_runs;
            } else {
                self.push_interior_run(b.head_val, b.head_len, b.p0, b.p0 + b.head_len);
                self.n_runs = 1 + b.n_runs;
            }
            merge_b_interior = true;
            self.tail_val = b.tail_val;
            self.tail_len = b.tail_len;
        } else if self.n_runs >= 2 && b.n_runs == 1 {
            if self.tail_val == b.head_val {
                self.tail_len += b.head_len;
            } else {
                let tv = self.tail_val;
                let tl = self.tail_len;
                self.push_interior_run(tv, tl, a_p1 - tl, a_p1);
                self.tail_val = b.head_val;
                self.tail_len = b.head_len;
                self.n_runs += 1;
            }
        } else if self.n_runs >= 2 && b.n_runs >= 2 {
            if self.tail_val == b.head_val {
                let tv = self.tail_val;
                let tl = self.tail_len;
                self.push_interior_run(tv, tl + b.head_len, a_p1 - tl, b.p0 + b.head_len);
                self.n_runs = self.n_runs + b.n_runs - 1;
            } else {
                let tv = self.tail_val;
                let tl = self.tail_len;
                self.push_interior_run(tv, tl, a_p1 - tl, a_p1);
                self.push_interior_run(b.head_val, b.head_len, b.p0, b.p0 + b.head_len);
                self.n_runs += b.n_runs;
            }
            merge_b_interior = true;
            self.tail_val = b.tail_val;
            self.tail_len = b.tail_len;
        }

        if merge_b_interior {
            for r in 1..HIST_RUN_CAP {
                self.hist_r0[r] += b.hist_r0[r];
                self.hist_r1[r] += b.hist_r1[r];
            }
            if !b.r0_overflow.is_empty() {
                self.r0_overflow.extend_from_slice(&b.r0_overflow);
            }
            if !b.r1_overflow.is_empty() {
                self.r1_overflow.extend_from_slice(&b.r1_overflow);
            }
            for ki in 0..3 {
                if b.pulse_cnt[ki] > 0 {
                    if self.pulse_cnt[ki] == 0 {
                        self.first_pulse_start[ki] = b.first_pulse_start[ki];
                    } else {
                        let wait = (b.first_pulse_start[ki] - self.last_pulse_end[ki]) as u64;
                        self.w_cnt[ki] += 1;
                        self.w_sum[ki] += wait;
                        self.w_sum2[ki] += (wait as u128) * (wait as u128);
                    }
                    self.pulse_cnt[ki] += b.pulse_cnt[ki];
                    self.pulse_bits[ki] += b.pulse_bits[ki];
                    self.w_cnt[ki] += b.w_cnt[ki];
                    self.w_sum[ki] += b.w_sum[ki];
                    self.w_sum2[ki] += b.w_sum2[ki];
                    self.last_pulse_end[ki] = b.last_pulse_end[ki];
                }
            }
        }

        // 3. 事件层跨边界 1 笔衔接 + 精确可加汇总
        let bt0 = b.t0;
        let dt_s = (evt_time_sec[bt0] - evt_time_sec[bt0 - 1]).clamp(0.0, 60.0) as f64;
        let is_jmp = if JUMP_IS_S1_SYM {
            IS_JUMP_S1[jump_src[bt0] as usize] != 0
        } else {
            jump_src[bt0] != 0
        };
        if is_jmp {
            self.jump_dt += dt_s;
        } else {
            self.flat_dt += dt_s;
        }
        let prev_last = book.last_bit[syms[bt0 - 1] as usize] as usize;
        let cur_first = book.first_bit[syms[bt0] as usize] as usize;
        self.x_cnt[(prev_last << 1) | cur_first] += 1;

        self.t1 = b.t1;
        self.p1 = b.p1;
        self.sum_l += b.sum_l;
        self.sum_l2 += b.sum_l2;
        self.cnt_len_short += b.cnt_len_short;
        self.cnt_len_deep += b.cnt_len_deep;
        self.tot_wanyuan += b.tot_wanyuan;
        self.jump_bits += b.jump_bits;
        self.jump_evts += b.jump_evts;
        self.jump_zeros += b.jump_zeros;
        self.jump_dt += b.jump_dt;
        self.flat_bits += b.flat_bits;
        self.flat_evts += b.flat_evts;
        self.flat_zeros += b.flat_zeros;
        self.flat_dt += b.flat_dt;
        for i in 0..(SYNC_CAP_256 + 1) {
            self.hist_sync[i] += b.hist_sync[i];
            self.mid_hist_sync[i] += b.mid_hist_sync[i];
        }
        self.sync_n += b.sync_n;
        self.sync_sum += b.sync_sum;
        self.sync_sum2 += b.sync_sum2;
        self.uncensored_256_n += b.uncensored_256_n;
        self.lockloss_256_cnt += b.lockloss_256_cnt;
        self.uncensored_64_n += b.uncensored_64_n;
        self.lockloss_64_cnt += b.lockloss_64_cnt;
        self.instant_heal_cnt += b.instant_heal_cnt;
        self.mid_n += b.mid_n;
        self.mid_sum += b.mid_sum;
        for i in 0..(GARBLE_TRD_CAP + 1) {
            self.hist_garble[i] += b.hist_garble[i];
        }
        self.garble_n += b.garble_n;
        self.garble_sum += b.garble_sum;
        self.qtot_gn += b.qtot_gn;
        self.qtot_gsum += b.qtot_gsum;
        for i in 0..4 {
            self.x_cnt[i] += b.x_cnt[i];
        }
        self.first_bit_zero_cnt += b.first_bit_zero_cnt;
    }

    /// 非破坏性输出 64 维指标与多空阵营汇总 `(m_bits, zero_cnt, pulse6_cnt, qtot_gm)`
    #[inline(never)]
    pub fn finalize_64(
        &mut self,
        bits_u64: &[u64],
        evt_time_sec: &[f32],
        nominal_span_sec: f64,
        out: &mut [f32; N_SLICE_METRICS],
    ) -> (usize, usize, u64, f64) {
        out.fill(f32::NAN);
        let n_evts = self.t1.saturating_sub(self.t0);
        let m_bits = self.p1.saturating_sub(self.p0);

        let mut p_cnt = self.pulse_cnt;
        let mut p_bits = self.pulse_bits;
        let mut w_cnt = self.w_cnt;
        let mut w_sum = self.w_sum;
        let mut w_sum2 = self.w_sum2;
        let ks = [4usize, 6usize, 8usize];

        let mut head_r0_ov = false;
        let mut head_r1_ov = false;
        let mut tail_r0_ov = false;
        let mut tail_r1_ov = false;

        if self.n_runs >= 1 {
            if self.head_val == 0 {
                let hl = self.head_len;
                if hl < HIST_RUN_CAP {
                    self.hist_r0[hl] += 1;
                } else {
                    self.r0_overflow.push(hl as u32);
                    head_r0_ov = true;
                }
                if hl >= 4 {
                    let h_end = self.p0 + hl;
                    for ki in 0..3 {
                        if hl >= ks[ki] {
                            p_cnt[ki] += 1;
                            p_bits[ki] += hl as u64;
                            if self.first_pulse_start[ki] != usize::MAX {
                                let wait = (self.first_pulse_start[ki] - h_end) as u64;
                                w_cnt[ki] += 1;
                                w_sum[ki] += wait;
                                w_sum2[ki] += (wait as u128) * (wait as u128);
                            }
                        } else {
                            break;
                        }
                    }
                }
            } else if self.head_len < HIST_RUN_CAP {
                self.hist_r1[self.head_len] += 1;
            } else {
                self.r1_overflow.push(self.head_len as u32);
                head_r1_ov = true;
            }
        }
        if self.n_runs >= 2 {
            if self.tail_val == 0 {
                let tl = self.tail_len;
                if tl < HIST_RUN_CAP {
                    self.hist_r0[tl] += 1;
                } else {
                    self.r0_overflow.push(tl as u32);
                    tail_r0_ov = true;
                }
                if tl >= 4 {
                    let t_start = self.p1 - tl;
                    for ki in 0..3 {
                        if tl >= ks[ki] {
                            let prev_end = if self.last_pulse_end[ki] != usize::MAX {
                                self.last_pulse_end[ki]
                            } else if self.head_val == 0 && self.head_len >= ks[ki] {
                                self.p0 + self.head_len
                            } else {
                                usize::MAX
                            };
                            p_cnt[ki] += 1;
                            p_bits[ki] += tl as u64;
                            if prev_end != usize::MAX {
                                let wait = (t_start - prev_end) as u64;
                                w_cnt[ki] += 1;
                                w_sum[ki] += wait;
                                w_sum2[ki] += (wait as u128) * (wait as u128);
                            }
                        } else {
                            break;
                        }
                    }
                }
            } else if self.tail_len < HIST_RUN_CAP {
                self.hist_r1[self.tail_len] += 1;
            } else {
                self.r1_overflow.push(self.tail_len as u32);
                tail_r1_ov = true;
            }
        }

        let qtot_gm = if self.qtot_gn > 0 {
            (self.qtot_gsum as f64) / (self.qtot_gn as f64)
        } else {
            f64::NAN
        };
        let camp_totals = (m_bits, self.zero_cnt, p_cnt[1], qtot_gm);

        if n_evts >= 8 && m_bits >= 12 {
            let mf = m_bits as f64;
            let nf = n_evts as f64;

            let r0_st = summarize_run_hist(&self.hist_r0, &mut self.r0_overflow);
            let r1_st = summarize_run_hist(&self.hist_r1, &mut self.r1_overflow);

            let zero_density = (self.zero_cnt as f64) / mf;
            out[0] = zero_density as f32;
            out[1] = r0_st.mean as f32;
            out[2] = r0_st.std as f32;
            out[3] = r0_st.skew as f32;
            out[4] = r0_st.p95 as f32;
            out[5] = r0_st.p99 as f32;
            out[6] = if r0_st.count > 0 {
                ((r0_st.max as f64) - mf.log2()) as f32
            } else {
                f32::NAN
            };

            out[7] = r1_st.mean as f32;
            out[8] = r1_st.std as f32;
            out[9] = r1_st.p95 as f32;
            out[10] = if r0_st.mean.is_finite() && r1_st.mean.is_finite() {
                (r0_st.mean / (r1_st.mean + 1e-6)) as f32
            } else {
                f32::NAN
            };
            out[11] = if r0_st.p95.is_finite() && r1_st.p95.is_finite() {
                (r0_st.p95 / (r1_st.p95 + 1e-6)) as f32
            } else {
                f32::NAN
            };
            out[12] = if r0_st.count > 0 && r1_st.count > 0 {
                (r0_st.max as f32) - (r1_st.max as f32)
            } else {
                f32::NAN
            };

            for ki in 0..3 {
                let base = 13 + ki * 4;
                out[base] = if r0_st.count > 0 {
                    (p_cnt[ki] as f64 / (r0_st.count as f64)) as f32
                } else {
                    f32::NAN
                };
                out[base + 1] = ((p_bits[ki] as f64) / mf) as f32;
                if w_cnt[ki] >= 3 {
                    let wn = w_cnt[ki] as f64;
                    let mu = (w_sum[ki] as f64) / wn;
                    let var = (((w_sum2[ki] as f64) - wn * mu * mu) / (wn - 1.0)).max(0.0);
                    let sd = var.sqrt();
                    out[base + 2] = (sd / (mu + 1e-6)) as f32;
                    out[base + 3] = ((sd - mu) / (sd + mu + 1e-9)) as f32;
                }
            }

            let active_sec = ((evt_time_sec[self.t1 - 1] - evt_time_sec[self.t0]) as f64).max(1.0);
            let bpe = (self.sum_l as f64) / nf;
            let code_len_std = if n_evts >= 2 {
                (((self.sum_l2 as f64) - nf * bpe * bpe) / (nf - 1.0))
                    .max(0.0)
                    .sqrt()
            } else {
                f64::NAN
            };

            out[25] = (mf / active_sec) as f32;
            out[26] = (mf / nominal_span_sec.max(1.0)) as f32;
            out[27] = bpe as f32;
            out[28] = code_len_std as f32;
            out[29] = ((self.cnt_len_short as f64) / nf) as f32;
            out[30] = ((self.cnt_len_deep as f64) / nf) as f32;
            out[31] = if self.tot_wanyuan > 1e-4 {
                (mf / self.tot_wanyuan) as f32
            } else {
                f32::NAN
            };
            out[32] = if self.tot_wanyuan > 1e-4 {
                (self.tot_wanyuan / ((self.zero_cnt as f64) + 1.0)) as f32
            } else {
                f32::NAN
            };
            out[33] = if self.jump_evts >= 3 && self.flat_evts >= 3 {
                let j_bpe = (self.jump_bits as f64) / (self.jump_evts as f64);
                let f_bpe = (self.flat_bits as f64) / (self.flat_evts as f64);
                (j_bpe / (f_bpe + 1e-6)) as f32
            } else {
                f32::NAN
            };
            out[34] = ((self.jump_bits as f64) / mf) as f32;
            out[35] = if self.jump_bits >= 8 && self.flat_bits >= 8 {
                let jz = (self.jump_zeros as f64) / (self.jump_bits as f64);
                let fz = (self.flat_zeros as f64) / (self.flat_bits as f64);
                (jz - fz) as f32
            } else {
                f32::NAN
            };
            out[36] = if self.jump_dt > 0.5 && self.flat_dt > 0.5 {
                let jr = (self.jump_bits as f64) / self.jump_dt;
                let fr = (self.flat_bits as f64) / self.flat_dt;
                (jr / (fr + 1e-3)) as f32
            } else {
                f32::NAN
            };

            if self.sync_n >= 5 {
                let snf = self.sync_n as f64;
                let smean = (self.sync_sum as f64) / snf;
                let sstd = (((self.sync_sum2 as f64) - snf * smean * smean) / (snf - 1.0))
                    .max(0.0)
                    .sqrt();
                out[37] = smean as f32;
                out[38] = sstd as f32;
                out[39] = quantile_bounded_hist(&self.hist_sync, self.sync_n, 0.90) as f32;
                out[40] = quantile_bounded_hist(&self.hist_sync, self.sync_n, 0.99) as f32;
                out[41] = if self.uncensored_256_n >= 5 {
                    ((self.lockloss_256_cnt as f64) / (self.uncensored_256_n as f64)) as f32
                } else {
                    f32::NAN
                };
                out[42] = if self.uncensored_64_n >= 5 {
                    ((self.lockloss_64_cnt as f64) / (self.uncensored_64_n as f64)) as f32
                } else {
                    f32::NAN
                };
                out[43] = ((self.instant_heal_cnt as f64) / snf) as f32;
                if self.mid_n >= 5 {
                    out[44] = ((self.mid_sum as f64) / (self.mid_n as f64)) as f32;
                    out[45] = quantile_bounded_hist(&self.mid_hist_sync, self.mid_n, 0.95) as f32;
                }
                if self.garble_n >= 5 {
                    out[46] = ((self.garble_sum as f64) / (self.garble_n as f64)) as f32;
                    out[47] = quantile_bounded_hist(&self.hist_garble, self.garble_n, 0.95) as f32;
                }
                out[48] = (smean / (bpe + 1e-6)) as f32;
            }

            let [x_n00, x_n01, x_n10, x_n11] = self.x_cnt;
            let x_tot = x_n00 + x_n01 + x_n10 + x_n11;
            if x_tot >= 8 {
                let tf = x_tot as f64;
                let r0 = x_n00 + x_n01;
                let r1 = x_n10 + x_n11;
                let p00_cond = if r0 >= 3 {
                    (x_n00 as f64) / (r0 as f64)
                } else {
                    f64::NAN
                };
                let p11_cond = if r1 >= 3 {
                    (x_n11 as f64) / (r1 as f64)
                } else {
                    f64::NAN
                };
                out[49] = p00_cond as f32;
                out[50] = p11_cond as f32;
                out[51] = if p00_cond.is_finite() && p11_cond.is_finite() {
                    (p00_cond + p11_cond - 1.0) as f32
                } else {
                    f32::NAN
                };
                let pa = [(x_n00 + x_n01) as f64 / tf, (x_n10 + x_n11) as f64 / tf];
                let pb = [(x_n00 + x_n10) as f64 / tf, (x_n01 + x_n11) as f64 / tf];
                let pmat = [
                    [x_n00 as f64 / tf, x_n01 as f64 / tf],
                    [x_n10 as f64 / tf, x_n11 as f64 / tf],
                ];
                let mut mi = 0.0f64;
                for a in 0..2 {
                    for b in 0..2 {
                        let pij = pmat[a][b];
                        let denom = pa[a] * pb[b];
                        if pij > 1e-15 && denom > 1e-15 {
                            mi += pij * (pij / denom).log2();
                        }
                    }
                }
                out[52] = mi.max(0.0) as f32;
            }
            out[53] = ((self.first_bit_zero_cnt as f64) / nf) as f32;

            let mut cnt6 = [0u32; 64];
            for g in 0..64 {
                cnt6[REV6[g] as usize] = self.cnt6_rev[g];
            }
            let mut cnt4 = [0u32; 16];
            for x in 0..16 {
                cnt4[x] = cnt6[x] + cnt6[16 + x] + cnt6[32 + x] + cnt6[48 + x];
            }
            let mut cnt3 = [0u32; 8];
            for x in 0..8 {
                cnt3[x] = cnt4[x] + cnt4[8 + x];
            }
            let byte_ptr = bits_u64.as_ptr() as *const u8;
            let raw0 = unsafe { (byte_ptr.add(self.p0 >> 3) as *const u32).read_unaligned() }
                >> (self.p0 & 7);
            cnt3[REV3[(raw0 & 7) as usize] as usize] += 1;
            cnt3[REV3[((raw0 >> 1) & 7) as usize] as usize] += 1;
            cnt3[REV3[((raw0 >> 2) & 7) as usize] as usize] += 1;
            cnt4[REV4[(raw0 & 15) as usize] as usize] += 1;
            cnt4[REV4[((raw0 >> 1) & 15) as usize] as usize] += 1;

            let n3 = (m_bits.saturating_sub(2)) as f64;
            if n3 >= 10.0 {
                let mut ent3 = 0.0f64;
                let mut max3 = 0u32;
                for g in 0..8 {
                    let c = cnt3[g];
                    if c > max3 {
                        max3 = c;
                    }
                    if c > 0 {
                        let p = (c as f64) / n3;
                        ent3 -= p * p.log2();
                    }
                }
                let p000 = (cnt3[0] as f64) / n3;
                let p0_cube = zero_density * zero_density * zero_density;
                out[54] = (ent3 / 3.0) as f32;
                out[55] = ((max3 as f64) / n3) as f32;
                out[56] = (p000 - p0_cube) as f32;
            }

            let n4 = (m_bits.saturating_sub(3)) as f64;
            if n4 >= 12.0 {
                let mut ent4 = 0.0f64;
                let mut max4 = 0u32;
                for g in 0..16 {
                    let c = cnt4[g];
                    if c > max4 {
                        max4 = c;
                    }
                    if c > 0 {
                        let p = (c as f64) / n4;
                        ent4 -= p * p.log2();
                    }
                }
                let alt4 = ((cnt4[0b0101] + cnt4[0b1010]) as f64) / n4;
                out[57] = (ent4 / 4.0) as f32;
                out[58] = ((max4 as f64) / n4) as f32;
                out[59] = alt4 as f32;
            }

            let n6 = (m_bits.saturating_sub(5)) as f64;
            if n6 >= 20.0 {
                let mut ent6 = 0.0f64;
                let mut hhi6 = 0.0f64;
                let mut top1 = 0u32;
                let mut top2 = 0u32;
                let mut top3 = 0u32;
                for g in 0..64 {
                    let c = cnt6[g];
                    if c >= top1 {
                        top3 = top2;
                        top2 = top1;
                        top1 = c;
                    } else if c >= top2 {
                        top3 = top2;
                        top2 = c;
                    } else if c > top3 {
                        top3 = c;
                    }
                    if c > 0 {
                        let p = (c as f64) / n6;
                        ent6 -= p * p.log2();
                        hhi6 += p * p;
                    }
                }
                out[60] = (ent6 / 6.0) as f32;
                out[61] = (((top1 + top2 + top3) as f64) / n6) as f32;
                out[62] = hhi6 as f32;
            }

            // 分块零密度 LZ 复杂度：纯栈 u32 零计数 + select_nth_unstable + 12B/状态 u16 SAM
            let blk_w = (m_bits / 192).max(16);
            let n_blks = m_bits / blk_w;
            if n_blks >= 8 {
                let mut blk_zeros = [0u32; 256];
                let mut bpos = self.p0;
                for k in 0..n_blks {
                    let ones = popcnt_bit_range(bits_u64, bpos, bpos + blk_w);
                    blk_zeros[k] = (blk_w - ones) as u32;
                    bpos += blk_w;
                }
                out[63] = blk_zeros_lz_complexity(&blk_zeros[0..n_blks]);
            }
        }

        // 严格还原 head / tail 临时修改
        if self.n_runs >= 1 {
            if self.head_val == 0 {
                if self.head_len < HIST_RUN_CAP {
                    self.hist_r0[self.head_len] -= 1;
                } else if head_r0_ov {
                    if let Some(pos) = self
                        .r0_overflow
                        .iter()
                        .rposition(|&v| v == self.head_len as u32)
                    {
                        self.r0_overflow.swap_remove(pos);
                    }
                }
            } else if self.head_len < HIST_RUN_CAP {
                self.hist_r1[self.head_len] -= 1;
            } else if head_r1_ov {
                if let Some(pos) = self
                    .r1_overflow
                    .iter()
                    .rposition(|&v| v == self.head_len as u32)
                {
                    self.r1_overflow.swap_remove(pos);
                }
            }
        }
        if self.n_runs >= 2 {
            if self.tail_val == 0 {
                if self.tail_len < HIST_RUN_CAP {
                    self.hist_r0[self.tail_len] -= 1;
                } else if tail_r0_ov {
                    if let Some(pos) = self
                        .r0_overflow
                        .iter()
                        .rposition(|&v| v == self.tail_len as u32)
                    {
                        self.r0_overflow.swap_remove(pos);
                    }
                }
            } else if self.tail_len < HIST_RUN_CAP {
                self.hist_r1[self.tail_len] -= 1;
            } else if tail_r1_ov {
                if let Some(pos) = self
                    .r1_overflow
                    .iter()
                    .rposition(|&v| v == self.tail_len as u32)
                {
                    self.r1_overflow.swap_remove(pos);
                }
            }
        }

        camp_totals
    }
}

/// 统计紧凑 `bits_u64` 在位区间 `[lo..hi)` 内的 1 比特个数（硬件 POPCNT）
#[inline(always)]
fn popcnt_bit_range(bits_u64: &[u64], lo: usize, hi: usize) -> usize {
    if lo >= hi {
        return 0;
    }
    let w_lo = lo >> 6;
    let b_lo = lo & 63;
    let last = hi - 1;
    let w_hi = last >> 6;
    let b_hi = last & 63;
    let hi_mask = u64::MAX >> (63 - b_hi);
    if w_lo == w_hi {
        let mask = (u64::MAX << b_lo) & hi_mask;
        return (unsafe { *bits_u64.get_unchecked(w_lo) } & mask).count_ones() as usize;
    }
    let mut ones = (unsafe { *bits_u64.get_unchecked(w_lo) } >> b_lo).count_ones() as usize;
    for wi in (w_lo + 1)..w_hi {
        ones += unsafe { *bits_u64.get_unchecked(wi) }.count_ones() as usize;
    }
    ones += (unsafe { *bits_u64.get_unchecked(w_hi) } & hi_mask).count_ones() as usize;
    ones
}

/// 4 路展开无分支统计位区间 `[p0..p1)` 内所有 6-mer (LSB-first) 到 `out[64]`
#[inline]
fn scan_cnt6_rev(bits_u64: &[u64], p0: usize, p1: usize, out: &mut [u32; 64]) {
    if p1.saturating_sub(p0) < 6 {
        return;
    }
    let byte_ptr = bits_u64.as_ptr() as *const u8;
    let mut c0 = [0u32; 64];
    let mut c1 = [0u32; 64];
    let mut c2 = [0u32; 64];
    let mut c3 = [0u32; 64];
    let mut pos = p0;
    let end = p1 - 5;
    let shift0 = pos & 7;
    while pos + 48 <= end {
        let mut v = unsafe { (byte_ptr.add(pos >> 3) as *const u64).read_unaligned() } >> shift0;
        for _ in 0..12 {
            c0[(v & 63) as usize] += 1;
            c1[((v >> 1) & 63) as usize] += 1;
            c2[((v >> 2) & 63) as usize] += 1;
            c3[((v >> 3) & 63) as usize] += 1;
            v >>= 4;
        }
        pos += 48;
    }
    if pos < end {
        let rem = end - pos;
        let mut v = unsafe { (byte_ptr.add(pos >> 3) as *const u64).read_unaligned() } >> shift0;
        for _ in 0..rem {
            c0[(v & 63) as usize] += 1;
            v >>= 1;
        }
    }
    for g in 0..64 {
        out[g] += c0[g] + c1[g] + c2[g] + c3[g];
    }
}

/// 位并行 `u64` 游程直驱 `acc_sub` + 5m 标量（内层严格交替 0/1 零 `n_runs`/`tail_val` 分支）
#[inline]
fn scan_runs_into_acc<const TRACK_DIAG: bool>(
    bits_u64: &[u64],
    p0: usize,
    p1: usize,
    acc_sub: &mut SliceAcc,
    diag_trk: &mut TapeDiagTracker,
) -> (usize, u64, usize, u64) {
    let mut b_zero = 0usize;
    let mut b_r0_cnt = 0u64;
    let mut b_r0_max = 0usize;
    let mut b_k4_bits = 0u64;

    if p0 >= p1 {
        return (0, 0, 0, 0);
    }

    let mut pos = p0;
    let mut wi = pos >> 6;
    let bo = (pos & 63) as u32;
    let mut w = unsafe { *bits_u64.get_unchecked(wi) } >> bo;
    let mut w_rem = (64 - bo).min((p1 - pos) as u32);
    let mut cur_val = (w & 1) as u8;
    let mut cur_run = 0usize;
    let mut run_start = pos;

    macro_rules! emit_0_general {
        ($len:expr, $rstart:expr) => {{
            let l = $len;
            b_zero += l;
            b_r0_cnt += 1;
            if l > b_r0_max {
                b_r0_max = l;
            }
            if l >= 4 {
                b_k4_bits += l as u64;
            }
            acc_sub.append_run_general(0, l, $rstart);
            if TRACK_DIAG {
                if diag_trk.cur_r0 == 0 {
                    diag_trk.cur_r0_start = $rstart;
                }
                diag_trk.cur_r0 += l;
                if diag_trk.cur_r0 > diag_trk.best_r0 {
                    diag_trk.best_r0 = diag_trk.cur_r0;
                    diag_trk.best_bit_start = diag_trk.cur_r0_start;
                }
            }
        }};
    }
    macro_rules! emit_1_general {
        ($len:expr, $rstart:expr) => {{
            acc_sub.append_run_general(1, $len, $rstart);
            if TRACK_DIAG {
                diag_trk.cur_r0 = 0;
            }
        }};
    }

    loop {
        if cur_val == 0 {
            let span = w.trailing_zeros().min(w_rem);
            cur_run += span as usize;
            pos += span as usize;
            w_rem -= span;
            if w_rem == 0 {
                if pos >= p1 {
                    break;
                }
                wi += 1;
                w = unsafe { *bits_u64.get_unchecked(wi) };
                w_rem = (p1 - pos).min(64) as u32;
                continue;
            }
            emit_0_general!(cur_run, run_start);
            w >>= span;
            run_start = pos;
            cur_val = 1;
        } else {
            let span = (!w).trailing_zeros().min(w_rem);
            cur_run += span as usize;
            pos += span as usize;
            w_rem -= span;
            if w_rem == 0 {
                if pos >= p1 {
                    break;
                }
                wi += 1;
                w = unsafe { *bits_u64.get_unchecked(wi) };
                w_rem = (p1 - pos).min(64) as u32;
                continue;
            }
            emit_1_general!(cur_run, run_start);
            w >>= span;
            run_start = pos;
            cur_val = 0;
        }

        if cur_val == 1 {
            let o = (!w).trailing_zeros().min(w_rem);
            pos += o as usize;
            w_rem -= o;
            if w_rem == 0 {
                cur_run = o as usize;
                if pos >= p1 {
                    break;
                }
                wi += 1;
                w = unsafe { *bits_u64.get_unchecked(wi) };
                w_rem = (p1 - pos).min(64) as u32;
                continue;
            }
            emit_1_general!(o as usize, run_start);
            w >>= o;
            run_start = pos;
        }

        // 此时下一个游程严格为 0-游程，且前一个刚刷完的游程严格为 1-游程！
        // 若 acc_sub.n_runs >= 2（99.8% 情况），走零分发快路径直接推入直方图！
        if acc_sub.n_runs >= 2 {
            loop {
                let z = w.trailing_zeros().min(w_rem);
                pos += z as usize;
                w_rem -= z;
                if w_rem == 0 {
                    cur_val = 0;
                    cur_run = z as usize;
                    break;
                }
                let zl = z as usize;
                b_zero += zl;
                b_r0_cnt += 1;
                if zl > b_r0_max {
                    b_r0_max = zl;
                }
                if zl >= 4 {
                    b_k4_bits += zl as u64;
                }
                acc_sub.append_alt_run_0(zl);
                if TRACK_DIAG {
                    diag_trk.cur_r0 = zl;
                    diag_trk.cur_r0_start = run_start;
                    if zl > diag_trk.best_r0 {
                        diag_trk.best_r0 = zl;
                        diag_trk.best_bit_start = run_start;
                    }
                }
                w >>= z;
                run_start = pos;

                let o = (!w).trailing_zeros().min(w_rem);
                pos += o as usize;
                w_rem -= o;
                if w_rem == 0 {
                    cur_val = 1;
                    cur_run = o as usize;
                    break;
                }
                acc_sub.append_alt_run_1(o as usize, run_start);
                if TRACK_DIAG {
                    diag_trk.cur_r0 = 0;
                }
                w >>= o;
                run_start = pos;
            }
        } else {
            loop {
                let z = w.trailing_zeros().min(w_rem);
                pos += z as usize;
                w_rem -= z;
                if w_rem == 0 {
                    cur_val = 0;
                    cur_run = z as usize;
                    break;
                }
                emit_0_general!(z as usize, run_start);
                w >>= z;
                run_start = pos;

                let o = (!w).trailing_zeros().min(w_rem);
                pos += o as usize;
                w_rem -= o;
                if w_rem == 0 {
                    cur_val = 1;
                    cur_run = o as usize;
                    break;
                }
                emit_1_general!(o as usize, run_start);
                w >>= o;
                run_start = pos;
            }
        }

        if pos >= p1 {
            break;
        }
        wi += 1;
        w = unsafe { *bits_u64.get_unchecked(wi) };
        w_rem = (p1 - pos).min(64) as u32;
    }

    if cur_run > 0 {
        if cur_val == 0 {
            emit_0_general!(cur_run, run_start);
        } else {
            emit_1_general!(cur_run, run_start);
        }
    }

    (b_zero, b_r0_cnt, b_r0_max, b_k4_bits)
}

#[derive(Default, Clone, Copy)]
pub struct TapeDiagTracker {
    pub cur_r0: usize,
    pub cur_r0_start: usize,
    pub best_r0: usize,
    pub best_bit_start: usize,
    pub max_sync_d: u32,
    pub max_garble_t: u32,
}

/// 单趟扫描一个 5m 桶 `[t0..t1)`：无分支事件循环 + 批量免截断快路径 + 位并行游程与 6-mer 扫描
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn scan_bucket_into_sub_and_5m<const TRACK_DIAG: bool, const JUMP_IS_S1_SYM: bool>(
    bits_u64: &[u64],
    m_total: usize,
    word_start: &[u32],
    next_sync_tid: &[u32],
    start_t: usize,
    syms: &[u8],
    book: &HuffmanBook,
    evt_time_sec: &[f32],
    evt_wanyuan: &[f32],
    jump_src: &[u8],
    t0: usize,
    t1: usize,
    acc_sub: &mut SliceAcc,
    diag_trk: &mut TapeDiagTracker,
    out_5m: &mut [f32; N_CORE_5M_METRICS],
) -> (usize, usize) {
    out_5m.fill(f32::NAN);
    if t1 <= t0 {
        return (0, 0);
    }
    let lt0 = t0 - start_t;
    let lt1 = t1 - start_t;
    let p0 = word_start[lt0] as usize;
    let p1 = word_start[lt1] as usize;
    let m_b = p1.saturating_sub(p0);
    let n_evts = t1 - t0;
    if m_b == 0 {
        return (0, 0);
    }

    // 衔接 acc_sub 跨桶的 5 个跨界 6-mer 与首笔事件边界
    let sub_had_evts = acc_sub.t1 > acc_sub.t0;
    if !sub_had_evts {
        acc_sub.t0 = t0;
        acc_sub.p0 = p0;
    } else {
        let byte_ptr = bits_u64.as_ptr() as *const u8;
        let cross_lo = acc_sub.p0.max(p0.saturating_sub(5));
        let cross_hi = p0.min(p1.saturating_sub(5));
        for pos in cross_lo..cross_hi {
            let raw = unsafe { (byte_ptr.add(pos >> 3) as *const u32).read_unaligned() };
            let pat6 = ((raw >> (pos & 7)) & 63) as usize;
            acc_sub.cnt6_rev[pat6] += 1;
        }
        let dt_s = (evt_time_sec[t0] - evt_time_sec[t0 - 1]).clamp(0.0, 60.0) as f64;
        let is_jmp = if JUMP_IS_S1_SYM {
            IS_JUMP_S1[jump_src[t0] as usize] != 0
        } else {
            jump_src[t0] != 0
        };
        if is_jmp {
            acc_sub.jump_dt += dt_s;
        } else {
            acc_sub.flat_dt += dt_s;
        }
        let prev_last = book.last_bit[syms[t0 - 1] as usize] as usize;
        let cur_first = book.first_bit[syms[t0] as usize] as usize;
        acc_sub.x_cnt[(prev_last << 1) | cur_first] += 1;
    }
    acc_sub.t1 = t1;
    acc_sub.p1 = p1;

    // 1. 比特层单趟：位并行 u64 游程直驱
    let (b_zero, b_r0_cnt, b_r0_max, b_k4_bits) =
        scan_runs_into_acc::<TRACK_DIAG>(bits_u64, p0, p1, acc_sub, diag_trk);
    acc_sub.zero_cnt += b_zero;

    // 2. 桶内 6-mer 扫描（4 路展开无分支）
    let mut b_cnt6_rev = [0u32; 64];
    scan_cnt6_rev(bits_u64, p0, p1, &mut b_cnt6_rev);
    for g in 0..64 {
        acc_sub.cnt6_rev[g] += b_cnt6_rev[g];
    }

    // 3. 事件层单趟无分支扫描（剥离首笔 t0 + 批量免尾部截断检查快路径）
    let mut b_tot_wy = 0.0f64;
    let mut e_bits = [0usize; 2];
    let mut e_evts = [0usize; 2];
    let mut e_zeros = [0usize; 2];
    let mut e_dt = [0.0f64; 2];

    let mut s_sum_l = 0u64;
    let mut s_sum_l2 = 0u64;
    let mut s_short = 0usize;
    let mut s_deep = 0usize;
    let mut b_sync_n = 0u64;
    let mut b_sync_sum = 0u64;
    let mut s_sync_sum2 = 0u64;
    let mut s_u256 = 0u64;
    let mut s_ll256 = 0u64;
    let mut s_u64 = 0u64;
    let mut s_ll64 = 0u64;
    let mut s_inst = 0u64;
    let mut s_mid_n = 0u64;
    let mut s_mid_sum = 0u64;
    let mut b_garble_sum = 0u64;
    let mut s_qtot_gn = 0u64;
    let mut s_qtot_gsum = 0u64;
    let mut s_x_cnt = [0u64; 4];
    let mut s_fbz = 0usize;

    let sym_pack = &book.sym_pack;
    let hist_sync = &mut acc_sub.hist_sync;
    let mid_hist_sync = &mut acc_sub.mid_hist_sync;
    let hist_garble = &mut acc_sub.hist_garble;

    // 98% 的桶严格满足 p1 + 256 < m_total（全桶免 rem_bits / drop_pos 越界分支！）
    let bulk_uncensored = p1 + SYNC_CAP_256 < m_total;

    macro_rules! get_jump_idx {
        ($t:expr) => {{
            if JUMP_IS_S1_SYM {
                unsafe { *IS_JUMP_S1.get_unchecked(*jump_src.get_unchecked($t) as usize) as usize }
            } else {
                (unsafe { *jump_src.get_unchecked($t) } != 0) as usize
            }
        }};
    }

    macro_rules! process_sync_bulk {
        ($lt:expr, $l:expr) => {{
            let ws = unsafe { *word_start.get_unchecked($lt) } as usize;
            let drop_pos = ws + 1;
            let sync_ltid = unsafe { *next_sync_tid.get_unchecked(drop_pos) };
            if sync_ltid != u32::MAX {
                let q = unsafe { *word_start.get_unchecked(sync_ltid as usize) } as usize;
                let raw_d = q - drop_pos;
                let raw_g = (sync_ltid as usize).saturating_sub($lt);
                if TRACK_DIAG {
                    let rd32 = raw_d as u32;
                    if rd32 > diag_trk.max_sync_d {
                        diag_trk.max_sync_d = rd32;
                    }
                    let rg32 = raw_g as u32;
                    if rg32 > diag_trk.max_garble_t {
                        diag_trk.max_garble_t = rg32;
                    }
                }
                s_ll256 += (raw_d > SYNC_CAP_256) as u64;
                s_ll64 += (raw_d > SYNC_CAP_64) as u64;
                let d = raw_d.min(SYNC_CAP_256);
                let g_trd = raw_g.min(GARBLE_TRD_CAP);
                let is_mid = ($l >= 2) as u32;
                unsafe {
                    *hist_sync.get_unchecked_mut(d) += 1;
                    *hist_garble.get_unchecked_mut(g_trd) += 1;
                    *mid_hist_sync.get_unchecked_mut(d) += is_mid;
                }
                b_sync_n += 1;
                let du = d as u64;
                b_sync_sum += du;
                s_sync_sum2 += du * du;
                s_inst += (d <= 4) as u64;
                s_mid_n += is_mid as u64;
                s_mid_sum += (is_mid as u64) * du;
                b_garble_sum += g_trd as u64;
                s_qtot_gn += 1;
                s_qtot_gsum += g_trd as u64;
            } else {
                let rem_bits = m_total - drop_pos;
                if TRACK_DIAG {
                    let rd32 = rem_bits as u32;
                    if rd32 > diag_trk.max_sync_d {
                        diag_trk.max_sync_d = rd32;
                    }
                }
                s_ll256 += 1;
                s_ll64 += 1;
                let is_mid = ($l >= 2) as u32;
                hist_sync[SYNC_CAP_256] += 1;
                hist_garble[GARBLE_TRD_CAP] += 1;
                mid_hist_sync[SYNC_CAP_256] += is_mid;
                b_sync_n += 1;
                let du = SYNC_CAP_256 as u64;
                b_sync_sum += du;
                s_sync_sum2 += du * du;
                s_mid_n += is_mid as u64;
                s_mid_sum += (is_mid as u64) * du;
                b_garble_sum += GARBLE_TRD_CAP as u64;
            }
        }};
    }

    macro_rules! process_sync_tail {
        ($lt:expr, $l:expr) => {{
            let ws = unsafe { *word_start.get_unchecked($lt) } as usize;
            let drop_pos = ws + 1;
            if drop_pos <= m_total {
                let rem_bits = m_total - drop_pos;
                let sync_ltid = unsafe { *next_sync_tid.get_unchecked(drop_pos) };
                if sync_ltid != u32::MAX {
                    let q = unsafe { *word_start.get_unchecked(sync_ltid as usize) } as usize;
                    let raw_d = q - drop_pos;
                    let raw_g = (sync_ltid as usize).saturating_sub($lt);
                    if TRACK_DIAG && drop_pos < m_total {
                        let rd32 = raw_d as u32;
                        if rd32 > diag_trk.max_sync_d {
                            diag_trk.max_sync_d = rd32;
                        }
                        let rg32 = raw_g as u32;
                        if rg32 > diag_trk.max_garble_t {
                            diag_trk.max_garble_t = rg32;
                        }
                    }
                    if rem_bits > SYNC_CAP_256 {
                        s_u256 += 1;
                        s_ll256 += (raw_d > SYNC_CAP_256) as u64;
                    }
                    if rem_bits > SYNC_CAP_64 {
                        s_u64 += 1;
                        s_ll64 += (raw_d > SYNC_CAP_64) as u64;
                    }
                    let d = raw_d.min(SYNC_CAP_256);
                    let g_trd = raw_g.min(GARBLE_TRD_CAP);
                    let is_mid = ($l >= 2) as u32;
                    unsafe {
                        *hist_sync.get_unchecked_mut(d) += 1;
                        *hist_garble.get_unchecked_mut(g_trd) += 1;
                        *mid_hist_sync.get_unchecked_mut(d) += is_mid;
                    }
                    b_sync_n += 1;
                    let du = d as u64;
                    b_sync_sum += du;
                    s_sync_sum2 += du * du;
                    s_inst += (d <= 4) as u64;
                    s_mid_n += is_mid as u64;
                    s_mid_sum += (is_mid as u64) * du;
                    b_garble_sum += g_trd as u64;
                    s_qtot_gn += 1;
                    s_qtot_gsum += g_trd as u64;
                } else {
                    if TRACK_DIAG && drop_pos < m_total && rem_bits > SYNC_CAP_256 {
                        let rd32 = rem_bits as u32;
                        if rd32 > diag_trk.max_sync_d {
                            diag_trk.max_sync_d = rd32;
                        }
                    }
                    if rem_bits > SYNC_CAP_256 {
                        s_u256 += 1;
                        s_ll256 += 1;
                        s_u64 += 1;
                        s_ll64 += 1;
                        let is_mid = ($l >= 2) as u32;
                        hist_sync[SYNC_CAP_256] += 1;
                        hist_garble[GARBLE_TRD_CAP] += 1;
                        mid_hist_sync[SYNC_CAP_256] += is_mid;
                        b_sync_n += 1;
                        let du = SYNC_CAP_256 as u64;
                        b_sync_sum += du;
                        s_sync_sum2 += du * du;
                        s_mid_n += is_mid as u64;
                        s_mid_sum += (is_mid as u64) * du;
                        b_garble_sum += GARBLE_TRD_CAP as u64;
                    } else if rem_bits > SYNC_CAP_64 {
                        s_u64 += 1;
                        s_ll64 += 1;
                    }
                }
            }
        }};
    }

    // 剥离首笔 t0（无 dt_s、无跨字对）
    let mut prev_last: usize;
    {
        let sp = unsafe { *sym_pack.get_unchecked(*syms.get_unchecked(t0) as usize) };
        let l = (sp & 0xFF) as usize;
        let z_in_w = ((sp >> 8) & 0xFF) as usize;
        let cur_first = ((sp >> 16) & 0xFF) as usize;
        prev_last = (sp >> 24) as usize;

        let lu = l as u64;
        s_sum_l += lu;
        s_sum_l2 += lu * lu;
        s_short += (l <= 3) as usize;
        s_deep += (l >= 5) as usize;
        b_tot_wy += unsafe { *evt_wanyuan.get_unchecked(t0) } as f64;
        s_fbz += 1 - cur_first;
        let j = get_jump_idx!(t0);
        e_bits[j] += l;
        e_evts[j] += 1;
        e_zeros[j] += z_in_w;

        if bulk_uncensored {
            process_sync_bulk!(lt0, l);
        } else {
            process_sync_tail!(lt0, l);
        }
    }

    let mut prev_ts = unsafe { *evt_time_sec.get_unchecked(t0) };
    if bulk_uncensored {
        s_u256 = n_evts as u64;
        s_u64 = n_evts as u64;
        for t in (t0 + 1)..t1 {
            let lt = t - start_t;
            let sp = unsafe { *sym_pack.get_unchecked(*syms.get_unchecked(t) as usize) };
            let l = (sp & 0xFF) as usize;
            let z_in_w = ((sp >> 8) & 0xFF) as usize;
            let cur_first = ((sp >> 16) & 0xFF) as usize;
            let cur_last = (sp >> 24) as usize;

            let lu = l as u64;
            s_sum_l += lu;
            s_sum_l2 += lu * lu;
            s_short += (l <= 3) as usize;
            s_deep += (l >= 5) as usize;
            b_tot_wy += unsafe { *evt_wanyuan.get_unchecked(t) } as f64;
            s_fbz += 1 - cur_first;
            s_x_cnt[(prev_last << 1) | cur_first] += 1;
            prev_last = cur_last;

            let cur_ts = unsafe { *evt_time_sec.get_unchecked(t) };
            let dt_s = (cur_ts - prev_ts).clamp(0.0, 60.0) as f64;
            prev_ts = cur_ts;
            let j = get_jump_idx!(t);
            e_bits[j] += l;
            e_evts[j] += 1;
            e_zeros[j] += z_in_w;
            e_dt[j] += dt_s;

            process_sync_bulk!(lt, l);
        }
    } else {
        for t in (t0 + 1)..t1 {
            let lt = t - start_t;
            let sp = unsafe { *sym_pack.get_unchecked(*syms.get_unchecked(t) as usize) };
            let l = (sp & 0xFF) as usize;
            let z_in_w = ((sp >> 8) & 0xFF) as usize;
            let cur_first = ((sp >> 16) & 0xFF) as usize;
            let cur_last = (sp >> 24) as usize;

            let lu = l as u64;
            s_sum_l += lu;
            s_sum_l2 += lu * lu;
            s_short += (l <= 3) as usize;
            s_deep += (l >= 5) as usize;
            b_tot_wy += unsafe { *evt_wanyuan.get_unchecked(t) } as f64;
            s_fbz += 1 - cur_first;
            s_x_cnt[(prev_last << 1) | cur_first] += 1;
            prev_last = cur_last;

            let cur_ts = unsafe { *evt_time_sec.get_unchecked(t) };
            let dt_s = (cur_ts - prev_ts).clamp(0.0, 60.0) as f64;
            prev_ts = cur_ts;
            let j = get_jump_idx!(t);
            e_bits[j] += l;
            e_evts[j] += 1;
            e_zeros[j] += z_in_w;
            e_dt[j] += dt_s;

            process_sync_tail!(lt, l);
        }
    }

    // 归并标量至 acc_sub
    acc_sub.sum_l += s_sum_l;
    acc_sub.sum_l2 += s_sum_l2;
    acc_sub.cnt_len_short += s_short;
    acc_sub.cnt_len_deep += s_deep;
    acc_sub.tot_wanyuan += b_tot_wy;
    acc_sub.flat_bits += e_bits[0];
    acc_sub.flat_evts += e_evts[0];
    acc_sub.flat_zeros += e_zeros[0];
    acc_sub.flat_dt += e_dt[0];
    acc_sub.jump_bits += e_bits[1];
    acc_sub.jump_evts += e_evts[1];
    acc_sub.jump_zeros += e_zeros[1];
    acc_sub.jump_dt += e_dt[1];
    acc_sub.sync_n += b_sync_n;
    acc_sub.sync_sum += b_sync_sum;
    acc_sub.sync_sum2 += s_sync_sum2;
    acc_sub.uncensored_256_n += s_u256;
    acc_sub.lockloss_256_cnt += s_ll256;
    acc_sub.uncensored_64_n += s_u64;
    acc_sub.lockloss_64_cnt += s_ll64;
    acc_sub.instant_heal_cnt += s_inst;
    acc_sub.mid_n += s_mid_n;
    acc_sub.mid_sum += s_mid_sum;
    acc_sub.garble_n += b_sync_n;
    acc_sub.garble_sum += b_garble_sum;
    acc_sub.qtot_gn += s_qtot_gn;
    acc_sub.qtot_gsum += s_qtot_gsum;
    for i in 0..4 {
        acc_sub.x_cnt[i] += s_x_cnt[i];
    }
    acc_sub.first_bit_zero_cnt += s_fbz;

    // 4. 产出该 5m 桶的 12 维核心指标
    if n_evts >= 4 && m_b >= 6 {
        let mf = m_b as f64;
        let nf = n_evts as f64;
        let active_sec = ((evt_time_sec[t1 - 1] - evt_time_sec[t0]) as f64).max(1.0);
        out_5m[0] = ((b_zero as f64) / mf) as f32;
        out_5m[1] = if b_r0_cnt > 0 {
            ((b_zero as f64) / (b_r0_cnt as f64)) as f32
        } else {
            0.0
        };
        out_5m[2] = if b_r0_cnt > 0 {
            ((b_r0_max as f64) - mf.log2()) as f32
        } else {
            f32::NAN
        };
        out_5m[3] = ((b_k4_bits as f64) / mf) as f32;
        out_5m[4] = (mf / active_sec) as f32;
        out_5m[5] = (mf / nf) as f32;
        out_5m[6] = if b_tot_wy > 1e-4 {
            (mf / b_tot_wy) as f32
        } else {
            f32::NAN
        };
        out_5m[7] = if e_bits[1] >= 4 && e_bits[0] >= 4 {
            (((e_zeros[1] as f64) / (e_bits[1] as f64))
                - ((e_zeros[0] as f64) / (e_bits[0] as f64))) as f32
        } else {
            f32::NAN
        };
        if b_sync_n >= 3 {
            out_5m[8] = ((b_sync_sum as f64) / (b_sync_n as f64)) as f32;
            out_5m[9] = ((b_garble_sum as f64) / (b_sync_n as f64)) as f32;
        }
        let r0_x = s_x_cnt[0] + s_x_cnt[1];
        if r0_x >= 2 {
            out_5m[10] = ((s_x_cnt[0] as f64) / (r0_x as f64)) as f32;
        }
        let n4 = (m_b.saturating_sub(3)) as f64;
        if n4 >= 6.0 {
            let mut cnt4 = [0u32; 16];
            for hi4 in 0..16 {
                let base = hi4 << 2;
                cnt4[REV4[hi4] as usize] = b_cnt6_rev[base]
                    + b_cnt6_rev[base + 1]
                    + b_cnt6_rev[base + 2]
                    + b_cnt6_rev[base + 3];
            }
            let byte_ptr = bits_u64.as_ptr() as *const u8;
            let raw0 = unsafe { (byte_ptr.add(p0 >> 3) as *const u32).read_unaligned() } >> (p0 & 7);
            cnt4[REV4[(raw0 & 15) as usize] as usize] += 1;
            cnt4[REV4[((raw0 >> 1) & 15) as usize] as usize] += 1;

            let mut ent4 = 0.0f64;
            for g in 0..16 {
                let c = cnt4[g];
                if c > 0 {
                    let p = (c as f64) / n4;
                    ent4 -= p * p.log2();
                }
            }
            out_5m[11] = (ent4 / 4.0) as f32;
        }
    }

    (m_b, b_zero)
}

/// 逻辑 E (`L5_camp`)：多头电报带 vs 空头电报带 40 维密码差与对称不平衡比
pub const CAMP_18_IDX: [usize; 18] = [
    0,  // zero_density
    1,  // r0_mean
    4,  // r0_p95
    6,  // r0_max_cal
    13, // k4_trig_rate
    16, // k4_burstiness
    18, // k6_bit_share
    25, // bits_per_sec
    27, // bits_per_evt
    31, // bits_per_wanyuan
    35, // jump_zero_excess
    37, // sync_bits_mean
    42, // lockloss_r64
    44, // mid_sync_mean
    49, // xword_p0_to_0
    52, // xword_mi
    60, // ent6_norm
    63, // blk_lz
];

#[allow(clippy::too_many_arguments)]
pub fn compute_camp_slice_40(
    buy_64: &[f32; N_SLICE_METRICS],
    sell_64: &[f32; N_SLICE_METRICS],
    m_buy: usize,
    z_buy: usize,
    p6_buy: u64,
    g_buy: f64,
    m_sell: usize,
    z_sell: usize,
    p6_sell: u64,
    g_sell: f64,
    out: &mut [f32; N_CAMP_SLICE_METRICS],
) {
    out.fill(f32::NAN);
    for k in 0..18 {
        let idx = CAMP_18_IDX[k];
        let a = buy_64[idx] as f64;
        let b = sell_64[idx] as f64;
        if a.is_finite() && b.is_finite() {
            out[k] = (a - b) as f32;
            out[18 + k] = ((a - b) / (a.abs() + b.abs() + 1e-6)) as f32;
        }
    }
    if m_buy >= 12 && m_sell >= 12 {
        let mb = m_buy as f64;
        let ms = m_sell as f64;
        out[36] = ((mb - ms) / (mb + ms)) as f32;
        let zb = z_buy as f64;
        let zs = z_sell as f64;
        if zb + zs > 0.0 {
            out[37] = ((zb - zs) / (zb + zs)) as f32;
        }
        let pb = p6_buy as f64;
        let ps = p6_sell as f64;
        out[38] = ((pb - ps) / (pb + ps + 1.0)) as f32;
        if g_buy.is_finite() && g_sell.is_finite() {
            out[39] = ((g_buy - g_sell) / (g_buy + g_sell + 1e-3)) as f32;
        }
    }
}

/// 5分钟多空电报带 8 维核心密码差序列
pub fn compute_camp_5m_8(
    buy_12: &[f32; N_CORE_5M_METRICS],
    sell_12: &[f32; N_CORE_5M_METRICS],
    m_buy: usize,
    z_buy: usize,
    m_sell: usize,
    z_sell: usize,
    out: &mut [f32; N_CAMP_5M_METRICS],
) {
    out.fill(f32::NAN);
    let pick = [0usize, 2, 3, 6, 8, 10];
    for k in 0..6 {
        let a = buy_12[pick[k]];
        let b = sell_12[pick[k]];
        if a.is_finite() && b.is_finite() {
            out[k] = a - b;
        }
    }
    if m_buy >= 6 && m_sell >= 6 {
        let mb = m_buy as f64;
        let ms = m_sell as f64;
        out[6] = ((mb - ms) / (mb + ms)) as f32;
        let zb = z_buy as f64;
        let zs = z_sell as f64;
        if zb + zs > 0.0 {
            out[7] = ((zb - zs) / (zb + zs)) as f32;
        }
    }
}
