//! 纯内存 CSV 字节扫描辅助（AVX2 加速 + 标量安全回退，零文件 I/O、零全局状态）。

/// 单字节前向搜索（AVX2 32 字节并行 + 非 AVX2 标量回退）。
#[inline(always)]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { find_byte_avx2(haystack, needle) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        haystack.iter().position(|&b| b == needle)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn find_byte_avx2(haystack: &[u8], needle: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let mut i = 0usize;
    let v_needle = _mm256_set1_epi8(needle as i8);
    while i + 32 <= len {
        let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let cmp = _mm256_cmpeq_epi8(chunk, v_needle);
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    while i < len {
        if *ptr.add(i) == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// 一次性定位单行前 `K` 个逗号偏移（返回实际找到的逗号数，最多 `K`）。
#[inline(always)]
pub fn find_commas_up_to<const K: usize>(line: &[u8], out: &mut [usize; K]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { find_commas_up_to_avx2(line, out) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut cnt = 0usize;
        for (i, &b) in line.iter().enumerate() {
            if b == b',' {
                out[cnt] = i;
                cnt += 1;
                if cnt == K {
                    return cnt;
                }
            }
        }
        cnt
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn find_commas_up_to_avx2<const K: usize>(line: &[u8], out: &mut [usize; K]) -> usize {
    use std::arch::x86_64::*;
    let len = line.len();
    let ptr = line.as_ptr();
    let v_comma = _mm256_set1_epi8(b',' as i8);
    let mut i = 0usize;
    let mut cnt = 0usize;
    while i + 32 <= len {
        let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let mut mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_comma)) as u32;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            *out.get_unchecked_mut(cnt) = i + tz;
            cnt += 1;
            if cnt == K {
                return cnt;
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    while i < len {
        if *ptr.add(i) == b',' {
            *out.get_unchecked_mut(cnt) = i;
            cnt += 1;
            if cnt == K {
                return cnt;
            }
        }
        i += 1;
    }
    cnt
}
