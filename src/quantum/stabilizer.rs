//! Exact Aaronson-Gottesman CHP Stabilizer Tableau simulator with 64-bit SWAR bit-parallel
//! rowsum phase accumulation and zero-allocation F_2 entanglement entropy computation.
//!
//! SCIENTIFIC LIMITATION (Gottesman-Knill Theorem):
//! A stabilizer tableau efficiently and exactly simulates Clifford circuits + Pauli measurements,
//! but cannot represent non-Clifford states (e.g., arbitrary T/Rz magic states) without exponential
//! stabilizer-rank overhead.

use crate::error::{QResult, QmorphError};
use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilizerTableau {
    n: usize,
    words: usize,
    /// `2n + 1` rows (0..n destabilizers, n..2n stabilizers, 2n scratch), `words` u64 per row.
    x: Vec<u64>,
    z: Vec<u64>,
    /// Phase bit r[row] in {0, 1}, representing (+1) or (-1).
    r: Vec<u8>,
}

impl StabilizerTableau {
    pub fn new(num_qubits: usize) -> QResult<Self> {
        if num_qubits == 0 || num_qubits > 2048 {
            return Err(QmorphError::InvalidArgument(format!(
                "stabilizer qubit count {} out of supported range [1..2048]",
                num_qubits
            )));
        }
        let words = (num_qubits + 63) / 64;
        let rows = 2 * num_qubits + 1;
        let mut tab = Self {
            n: num_qubits,
            words,
            x: vec![0u64; rows * words],
            z: vec![0u64; rows * words],
            r: vec![0u8; rows],
        };
        for i in 0..num_qubits {
            tab.set_x(i, i, 1);
            tab.set_z(num_qubits + i, i, 1);
        }
        Ok(tab)
    }

    #[inline]
    pub fn num_qubits(&self) -> usize {
        self.n
    }

    #[inline]
    fn idx(&self, row: usize, word: usize) -> usize {
        row * self.words + word
    }

    #[allow(dead_code)]
    #[inline]
    fn get_x(&self, row: usize, q: usize) -> u8 {
        ((self.x[self.idx(row, q / 64)] >> (q % 64)) & 1) as u8
    }

    #[allow(dead_code)]
    #[inline]
    fn get_z(&self, row: usize, q: usize) -> u8 {
        ((self.z[self.idx(row, q / 64)] >> (q % 64)) & 1) as u8
    }

    #[inline]
    fn set_x(&mut self, row: usize, q: usize, val: u8) {
        let i = self.idx(row, q / 64);
        let mask = 1u64 << (q % 64);
        if val & 1 == 1 {
            self.x[i] |= mask;
        } else {
            self.x[i] &= !mask;
        }
    }

    #[inline]
    fn set_z(&mut self, row: usize, q: usize, val: u8) {
        let i = self.idx(row, q / 64);
        let mask = 1u64 << (q % 64);
        if val & 1 == 1 {
            self.z[i] |= mask;
        } else {
            self.z[i] &= !mask;
        }
    }

    #[inline]
    fn check_qubit(&self, q: usize) -> QResult<()> {
        if q >= self.n {
            Err(QmorphError::InvalidArgument(format!(
                "qubit index {} >= num_qubits {}",
                q, self.n
            )))
        } else {
            Ok(())
        }
    }

    /// 64-qubit SWAR bit-parallel rowsum: left-multiply row `h` by row `i` (`row_h <- row_i * row_h`).
    /// Computes exact Aaronson-Gottesman phase exponent `g(x1, z1, x2, z2)` across 64 qubits per word
    /// using branchless bitwise algebra + hardware `popcnt` (`count_ones`).
    #[inline]
    fn rowsum(&mut self, h: usize, i: usize) {
        let mut sum: i32 = 2 * (self.r[h] as i32) + 2 * (self.r[i] as i32);
        let h_base = h * self.words;
        let i_base = i * self.words;

        for w in 0..self.words {
            let x1 = self.x[i_base + w];
            let z1 = self.z[i_base + w];
            let x2 = self.x[h_base + w];
            let z2 = self.z[h_base + w];

            // Exact truth table of g(x1, z1, x2, z2) in {-1, 0, +1}:
            // +1 iff (1,1,0,1) | (1,0,1,1) | (0,1,1,0)
            // -1 iff (1,1,1,0) | (1,0,0,1) | (0,1,1,1)
            let pos = (x1 & z1 & !x2 & z2) | (x1 & !z1 & x2 & z2) | (!x1 & z1 & x2 & !z2);
            let neg = (x1 & z1 & x2 & !z2) | (x1 & !z1 & !x2 & z2) | (!x1 & z1 & x2 & z2);
            sum += pos.count_ones() as i32 - neg.count_ones() as i32;

            self.x[h_base + w] = x2 ^ x1;
            self.z[h_base + w] = z2 ^ z1;
        }

        let rem = sum.rem_euclid(4);
        debug_assert!(rem == 0 || rem == 2, "invalid symplectic phase sum {}", rem);
        self.r[h] = if rem == 0 { 0 } else { 1 };
    }

    /// Hadamard gate H on qubit `a` (hoisted word/mask loop).
    pub fn h(&mut self, a: usize) -> QResult<()> {
        self.check_qubit(a)?;
        let w = a / 64;
        let shift = a % 64;
        let mask = 1u64 << shift;
        let words = self.words;
        let rows = 2 * self.n;
        for i in 0..rows {
            let off = i * words + w;
            let xw = self.x[off];
            let zw = self.z[off];
            let xb = (xw >> shift) & 1;
            let zb = (zw >> shift) & 1;
            self.r[i] ^= (xb & zb) as u8;
            let diff = xb ^ zb;
            if diff != 0 {
                self.x[off] = xw ^ mask;
                self.z[off] = zw ^ mask;
            }
        }
        Ok(())
    }

    /// Phase gate S = diag(1, i) on qubit `a`.
    pub fn s(&mut self, a: usize) -> QResult<()> {
        self.check_qubit(a)?;
        let w = a / 64;
        let shift = a % 64;
        let mask = 1u64 << shift;
        let words = self.words;
        let rows = 2 * self.n;
        for i in 0..rows {
            let off = i * words + w;
            let xb = (self.x[off] >> shift) & 1;
            if xb != 0 {
                let zb = (self.z[off] >> shift) & 1;
                self.r[i] ^= zb as u8;
                self.z[off] ^= mask;
            }
        }
        Ok(())
    }

    /// Inverse Phase gate S^dagger = diag(1, -i) on qubit `a`.
    pub fn sdg(&mut self, a: usize) -> QResult<()> {
        self.check_qubit(a)?;
        let w = a / 64;
        let shift = a % 64;
        let mask = 1u64 << shift;
        let words = self.words;
        let rows = 2 * self.n;
        for i in 0..rows {
            let off = i * words + w;
            let xb = (self.x[off] >> shift) & 1;
            if xb != 0 {
                self.z[off] ^= mask;
                let zb = (self.z[off] >> shift) & 1;
                self.r[i] ^= zb as u8;
            }
        }
        Ok(())
    }

    /// Pauli-X gate on qubit `a`.
    pub fn x(&mut self, a: usize) -> QResult<()> {
        self.check_qubit(a)?;
        let w = a / 64;
        let shift = a % 64;
        let words = self.words;
        let rows = 2 * self.n;
        for i in 0..rows {
            self.r[i] ^= ((self.z[i * words + w] >> shift) & 1) as u8;
        }
        Ok(())
    }

    /// Pauli-Z gate on qubit `a`.
    pub fn z(&mut self, a: usize) -> QResult<()> {
        self.check_qubit(a)?;
        let w = a / 64;
        let shift = a % 64;
        let words = self.words;
        let rows = 2 * self.n;
        for i in 0..rows {
            self.r[i] ^= ((self.x[i * words + w] >> shift) & 1) as u8;
        }
        Ok(())
    }

    /// Pauli-Y gate on qubit `a`.
    pub fn y(&mut self, a: usize) -> QResult<()> {
        self.check_qubit(a)?;
        let w = a / 64;
        let shift = a % 64;
        let words = self.words;
        let rows = 2 * self.n;
        for i in 0..rows {
            let off = i * words + w;
            self.r[i] ^= (((self.x[off] ^ self.z[off]) >> shift) & 1) as u8;
        }
        Ok(())
    }

    /// Controlled-NOT gate with control `a` and target `b` (hoisted word/mask loop).
    pub fn cnot(&mut self, a: usize, b: usize) -> QResult<()> {
        self.check_qubit(a)?;
        self.check_qubit(b)?;
        if a == b {
            return Err(QmorphError::InvalidArgument(
                "CNOT control and target must be distinct".into(),
            ));
        }
        let wa = a / 64;
        let sa = a % 64;
        let ma = 1u64 << sa;
        let wb = b / 64;
        let sb = b % 64;
        let mb = 1u64 << sb;
        let words = self.words;
        let rows = 2 * self.n;

        for i in 0..rows {
            let base = i * words;
            let xa = (self.x[base + wa] >> sa) & 1;
            let zb = (self.z[base + wb] >> sb) & 1;
            if (xa | zb) == 0 {
                continue;
            }
            if (xa & zb) != 0 {
                let za = (self.z[base + wa] >> sa) & 1;
                let xb = (self.x[base + wb] >> sb) & 1;
                self.r[i] ^= (xb ^ za ^ 1) as u8;
            }
            if xa != 0 {
                self.x[base + wb] ^= mb;
            }
            if zb != 0 {
                self.z[base + wa] ^= ma;
            }
        }
        Ok(())
    }

    /// Controlled-Z gate on qubits `a` and `b`.
    pub fn cz(&mut self, a: usize, b: usize) -> QResult<()> {
        self.h(b)?;
        self.cnot(a, b)?;
        self.h(b)
    }

    /// SWAP gate on qubits `a` and `b`.
    pub fn swap(&mut self, a: usize, b: usize) -> QResult<()> {
        if a == b {
            return self.check_qubit(a);
        }
        self.cnot(a, b)?;
        self.cnot(b, a)?;
        self.cnot(a, b)
    }

    /// Projective computational-basis (Z) measurement on qubit `a`.
    /// Returns `(outcome in {0, 1}, was_random)`.
    pub fn measure_z(&mut self, a: usize, rng: &mut DeterministicRng) -> QResult<(u8, bool)> {
        self.check_qubit(a)?;
        let n = self.n;
        let rows = 2 * n;
        let w = a / 64;
        let mask = 1u64 << (a % 64);
        let words = self.words;

        let mut p_opt = None;
        for p in n..rows {
            if (self.x[p * words + w] & mask) != 0 {
                p_opt = Some(p);
                break;
            }
        }

        if let Some(p) = p_opt {
            // Note: destabilizer `p - n` uniquely anticommutes with stabilizer `p` and is
            // immediately overwritten by `p` below per Aaronson-Gottesman (2004), so skip `i == p - n`.
            let paired_destab = p - n;
            for i in 0..rows {
                if i != p && i != paired_destab && (self.x[i * words + w] & mask) != 0 {
                    self.rowsum(i, p);
                }
            }
            let src = p * words;
            let dst = (p - n) * words;
            for k in 0..words {
                self.x[dst + k] = self.x[src + k];
                self.z[dst + k] = self.z[src + k];
            }
            self.r[p - n] = self.r[p];

            for k in 0..words {
                self.x[src + k] = 0;
                self.z[src + k] = 0;
            }
            self.z[src + w] = mask;
            let outcome = (rng.next_u64() & 1) as u8;
            self.r[p] = outcome;
            Ok((outcome, true))
        } else {
            let outcome = self.deterministic_z_outcome(a);
            Ok((outcome, false))
        }
    }

    fn deterministic_z_outcome(&mut self, a: usize) -> u8 {
        let n = self.n;
        let scratch = 2 * n;
        let words = self.words;
        let base = scratch * words;
        for k in 0..words {
            self.x[base + k] = 0;
            self.z[base + k] = 0;
        }
        self.r[scratch] = 0;

        let w = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..n {
            if (self.x[i * words + w] & mask) != 0 {
                self.rowsum(scratch, i + n);
            }
        }
        self.r[scratch]
    }

    /// Exact expectation value <Z_a> in {-1.0, 0.0, +1.0} without collapsing the state.
    pub fn expect_z(&mut self, a: usize) -> QResult<f64> {
        self.check_qubit(a)?;
        let n = self.n;
        let w = a / 64;
        let mask = 1u64 << (a % 64);
        for p in n..(2 * n) {
            if (self.x[p * self.words + w] & mask) != 0 {
                return Ok(0.0);
            }
        }
        let outcome = self.deterministic_z_outcome(a);
        Ok(if outcome == 0 { 1.0 } else { -1.0 })
    }

    /// Exact expectation value <X_a> in {-1.0, 0.0, +1.0} without collapsing or altering the state.
    pub fn expect_x(&mut self, a: usize) -> QResult<f64> {
        self.h(a)?;
        let v = self.expect_z(a)?;
        self.h(a)?;
        Ok(v)
    }

    /// Exact expectation value <Y_a> in {-1.0, 0.0, +1.0} without collapsing or altering the state.
    pub fn expect_y(&mut self, a: usize) -> QResult<f64> {
        self.sdg(a)?;
        self.h(a)?;
        let v = self.expect_z(a)?;
        self.h(a)?;
        self.s(a)?;
        Ok(v)
    }

    /// Symplectic inner product <row_a, row_b> mod 2 over F_2 (0 = commute, 1 = anticommute).
    #[inline]
    fn symplectic_inner_product(&self, row_a: usize, row_b: usize) -> u8 {
        let a_base = row_a * self.words;
        let b_base = row_b * self.words;
        let mut parity = 0u64;
        for w in 0..self.words {
            parity ^= (self.x[a_base + w] & self.z[b_base + w])
                ^ (self.z[a_base + w] & self.x[b_base + w]);
        }
        (parity.count_ones() & 1) as u8
    }

    /// Verify all Aaronson-Gottesman CHP symplectic invariants:
    /// 1. Stabilizers pairwise commute: <s_i, s_j> = 0 for all i, j.
    /// 2. Destabilizers pairwise commute: <d_i, d_j> = 0 for all i, j.
    /// 3. Canonical pairing: <d_i, s_j> = delta_{i, j}.
    /// 4. Phase bits r[row] in {0, 1} and unused high bits in last word are strictly zero.
    pub fn verify_symplectic_invariants(&self) -> QResult<()> {
        let n = self.n;
        let rem_bits = n % 64;
        let tail_mask = if rem_bits == 0 { 0u64 } else { !((1u64 << rem_bits) - 1) };
        for row in 0..(2 * n) {
            if self.r[row] > 1 {
                return Err(QmorphError::NumericInstability(format!(
                    "stabilizer row {} has invalid phase bit {}",
                    row, self.r[row]
                )));
            }
            if tail_mask != 0 {
                let last_idx = row * self.words + (self.words - 1);
                if (self.x[last_idx] & tail_mask) != 0 || (self.z[last_idx] & tail_mask) != 0 {
                    return Err(QmorphError::NumericInstability(format!(
                        "stabilizer row {} has dirty padding bits",
                        row
                    )));
                }
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if self.symplectic_inner_product(n + i, n + j) != 0 {
                    return Err(QmorphError::NumericInstability(format!(
                        "stabilizers {} and {} fail to commute",
                        i, j
                    )));
                }
                if self.symplectic_inner_product(i, j) != 0 {
                    return Err(QmorphError::NumericInstability(format!(
                        "destabilizers {} and {} fail to commute",
                        i, j
                    )));
                }
            }
            for j in 0..n {
                let expected = if i == j { 1 } else { 0 };
                if self.symplectic_inner_product(i, n + j) != expected {
                    return Err(QmorphError::NumericInstability(format!(
                        "canonical symplectic pairing violated at (d_{}, s_{})",
                        i, j
                    )));
                }
            }
        }
        Ok(())
    }

    /// Measure all qubits into a compact `u128` bitmask (for `n <= 128`).
    pub fn measure_all_u128(&mut self, rng: &mut DeterministicRng) -> QResult<u128> {
        let count = self.n.min(128);
        let mut bits = 0u128;
        for q in 0..count {
            let (b, _) = self.measure_z(q, rng)?;
            bits |= (b as u128) << q;
        }
        Ok(bits)
    }

    /// Exact bipartite von Neumann entanglement entropy S_A (in ebits) for pure stabilizer states:
    /// `S_A = rank_{F_2}(G_A) - |A|`.
    /// Uses a zero-allocation stack matrix for `n * col_words <= 512` (covers up to 128-qubit half-cuts!).
    pub fn bipartite_entanglement_entropy(&self, partition_a: &[usize]) -> QResult<f64> {
        if partition_a.is_empty() {
            return Ok(0.0);
        }
        for &q in partition_a {
            self.check_qubit(q)?;
        }
        let m = partition_a.len();
        let cols = 2 * m;
        let col_words = (cols + 63) / 64;
        let total_words = self.n * col_words;

        let mut stack_buf = [0u64; 512];
        let mut heap_buf: Vec<u64>;
        let mat: &mut [u64] = if total_words <= stack_buf.len() {
            &mut stack_buf[..total_words]
        } else {
            heap_buf = vec![0u64; total_words];
            &mut heap_buf[..]
        };

        // Precompute word/shift indices for partition_a once outside the n-row loop
        let mut q_words_stack = [(0usize, 0u32, 0usize, 0u64, 0usize, 0u64); 128];
        let mut q_words_heap: Vec<(usize, u32, usize, u64, usize, u64)>;
        let q_map: &mut [(usize, u32, usize, u64, usize, u64)] = if m <= q_words_stack.len() {
            &mut q_words_stack[..m]
        } else {
            q_words_heap = vec![(0, 0, 0, 0, 0, 0); m];
            &mut q_words_heap[..]
        };
        for (j, &q) in partition_a.iter().enumerate() {
            let cx = 2 * j;
            let cz = cx + 1;
            q_map[j] = (
                q / 64,
                (q % 64) as u32,
                cx / 64,
                1u64 << (cx % 64),
                cz / 64,
                1u64 << (cz % 64),
            );
        }

        // Populate flat n x col_words F_2 matrix from stabilizer rows n..2n
        let words = self.words;
        for r in 0..self.n {
            let src_base = (self.n + r) * words;
            let dst_base = r * col_words;
            for &(qw, qsh, xw, xmask, zw, zmask) in q_map.iter() {
                if ((self.x[src_base + qw] >> qsh) & 1) != 0 {
                    mat[dst_base + xw] |= xmask;
                }
                if ((self.z[src_base + qw] >> qsh) & 1) != 0 {
                    mat[dst_base + zw] |= zmask;
                }
            }
        }

        // In-place flat Gaussian elimination over F_2 (zero allocations, cache-contiguous)
        let mut rank = 0usize;
        for col in 0..cols {
            let w = col / 64;
            let mask = 1u64 << (col % 64);
            let mut pivot = None;
            for r in rank..self.n {
                if (mat[r * col_words + w] & mask) != 0 {
                    pivot = Some(r);
                    break;
                }
            }
            if let Some(p) = pivot {
                if p != rank {
                    for k in 0..col_words {
                        mat.swap(rank * col_words + k, p * col_words + k);
                    }
                }
                let piv_base = rank * col_words;
                for r in (rank + 1)..self.n {
                    let r_base = r * col_words;
                    if (mat[r_base + w] & mask) != 0 {
                        for k in 0..col_words {
                            mat[r_base + k] ^= mat[piv_base + k];
                        }
                    }
                }
                rank += 1;
                if rank == self.n {
                    break;
                }
            }
        }

        Ok((rank as isize - m as isize).max(0) as f64)
    }

    /// Return whether qubit `a` is entangled with the rest of the register (S_{a} == 1 ebit).
    pub fn is_qubit_entangled(&self, a: usize) -> QResult<bool> {
        Ok(self.bipartite_entanglement_entropy(&[a])? > 0.5)
    }
}
