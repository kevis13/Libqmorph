//! Exact dense state-vector quantum simulator for small registers (`n <= 16`).
//! Provides exact amplitudes, phases, Born-rule measurements, universal gates (Clifford + T/rotations),
//! and serves as the mathematical verification oracle for the Stabilizer Tableau and Feynman simulator.

use crate::error::{QResult, QmorphError};
use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_1_SQRT_2;

pub const MAX_STATEVEC_QUBITS: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// Verify that a 2x2 complex matrix `m` satisfies unitarity `m^dagger * m = I` within `tol`.
pub fn is_unitary_2x2(m: [[Complex64; 2]; 2], tol: f64) -> bool {
    if !tol.is_finite() || tol < 0.0 {
        return false;
    }
    for row in &m {
        for c in row {
            if !c.is_finite() {
                return false;
            }
        }
    }
    // (m^dagger * m)[r][c] = sum_k conj(m[k][r]) * m[k][c]
    for r in 0..2 {
        for c in 0..2 {
            let entry = m[0][r].conj().mul(m[0][c]).add(m[1][r].conj().mul(m[1][c]));
            let target = if r == c { Complex64::ONE } else { Complex64::ZERO };
            if (entry.re - target.re).abs() > tol || (entry.im - target.im).abs() > tol {
                return false;
            }
        }
    }
    true
}

#[derive(Debug, Clone)]
pub struct StateVector {
    n: usize,
    amps: Vec<Complex64>,
}

impl StateVector {
    pub fn new(num_qubits: usize) -> QResult<Self> {
        if num_qubits == 0 || num_qubits > MAX_STATEVEC_QUBITS {
            return Err(QmorphError::InvalidArgument(format!(
                "statevector qubit count {} exceeds exact limit [1..{}]",
                num_qubits, MAX_STATEVEC_QUBITS
            )));
        }
        let dim = 1usize << num_qubits;
        let mut amps = vec![Complex64::ZERO; dim];
        amps[0] = Complex64::ONE;
        Ok(Self { n: num_qubits, amps })
    }

    pub fn from_basis(num_qubits: usize, basis: usize) -> QResult<Self> {
        let mut sv = Self::new(num_qubits)?;
        let dim = 1usize << num_qubits;
        if basis >= dim {
            return Err(QmorphError::InvalidArgument(format!(
                "basis state {} >= 2^{}",
                basis, num_qubits
            )));
        }
        sv.amps[0] = Complex64::ZERO;
        sv.amps[basis] = Complex64::ONE;
        Ok(sv)
    }

    #[inline]
    pub fn num_qubits(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amps
    }

    #[inline]
    pub fn amplitude(&self, basis: usize) -> Complex64 {
        self.amps[basis]
    }

    #[inline]
    pub fn probability(&self, basis: usize) -> f64 {
        self.amps[basis].norm_sq()
    }

    #[inline]
    pub fn phase(&self, basis: usize) -> f64 {
        self.amps[basis].arg()
    }

    pub fn norm_sq(&self) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if self.amps.len() >= 16 && crate::science::simd::host_has_avx2_fma() {
            return unsafe { statevector_norm_sq_avx2(&self.amps) };
        }
        // Neumaier compensated sum for high-precision 16-qubit norm tracking
        let mut sum = 0.0f64;
        let mut comp = 0.0f64;
        for c in &self.amps {
            let v = c.norm_sq();
            let t = sum + v;
            if sum.abs() >= v.abs() {
                comp += (sum - t) + v;
            } else {
                comp += (v - t) + sum;
            }
            sum = t;
        }
        sum + comp
    }

    /// Absolute deviation from unit normalization `| <psi|psi> - 1 |`.
    #[inline]
    pub fn normalization_error(&self) -> f64 {
        (self.norm_sq() - 1.0).abs()
    }

    /// Renormalize the state vector to unit L2 norm, returning the previous norm.
    pub fn renormalize(&mut self) -> QResult<f64> {
        let n2 = self.norm_sq();
        if !n2.is_finite() || n2 <= 1e-30 {
            return Err(QmorphError::NumericInstability(
                "cannot renormalize zero or non-finite statevector".into(),
            ));
        }
        let norm = n2.sqrt();
        let inv = 1.0 / norm;
        for a in &mut self.amps {
            *a = a.scale(inv);
        }
        Ok(norm)
    }

    /// Return the full computational-basis Born-rule probability distribution.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amps.iter().map(|c| c.norm_sq()).collect()
    }

    fn check_q(&self, q: usize) -> QResult<()> {
        if q >= self.n {
            Err(QmorphError::InvalidArgument(format!("qubit {} >= {}", q, self.n)))
        } else {
            Ok(())
        }
    }

    /// Apply a single-qubit gate after validating unitarity `U^dagger U = I` within `tol`.
    pub fn apply_unitary_checked(
        &mut self,
        q: usize,
        m: [[Complex64; 2]; 2],
        tol: f64,
    ) -> QResult<()> {
        if !is_unitary_2x2(m, tol) {
            return Err(QmorphError::InvalidArgument(
                "single-qubit matrix failed unitarity check U^dagger U = I".into(),
            ));
        }
        self.apply_single_qubit(q, m)
    }

    pub fn apply_single_qubit(&mut self, q: usize, m: [[Complex64; 2]; 2]) -> QResult<()> {
        self.check_q(q)?;
        if !(m[0][0].is_finite() && m[0][1].is_finite() && m[1][0].is_finite() && m[1][1].is_finite()) {
            return Err(QmorphError::InvalidArgument(
                "non-finite entry in single-qubit gate matrix".into(),
            ));
        }
        let bit = 1usize << q;
        let dim = self.amps.len();
        #[cfg(target_arch = "x86_64")]
        if bit >= 2 && crate::science::simd::host_has_avx2_fma() {
            unsafe {
                apply_single_qubit_avx2(&mut self.amps, bit, m);
            }
            return Ok(());
        }
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let i0 = i + j;
                let i1 = i0 + bit;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                self.amps[i0] = m[0][0].mul(a0).add(m[0][1].mul(a1));
                self.amps[i1] = m[1][0].mul(a0).add(m[1][1].mul(a1));
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn h(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let dim = self.amps.len();
        #[cfg(target_arch = "x86_64")]
        if bit >= 2 && crate::science::simd::host_has_avx2_fma() {
            unsafe {
                apply_hadamard_avx2(&mut self.amps, bit);
            }
            return Ok(());
        }
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let i0 = i + j;
                let i1 = i0 + bit;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                self.amps[i0] = Complex64::new(
                    (a0.re + a1.re) * FRAC_1_SQRT_2,
                    (a0.im + a1.im) * FRAC_1_SQRT_2,
                );
                self.amps[i1] = Complex64::new(
                    (a0.re - a1.re) * FRAC_1_SQRT_2,
                    (a0.im - a1.im) * FRAC_1_SQRT_2,
                );
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn x(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                self.amps.swap(i + j, i + j + bit);
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn y(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let i0 = i + j;
                let i1 = i0 + bit;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                // Y|0> = i|1>, Y|1> = -i|0> => new_a0 = -i*a1 = (a1.im, -a1.re), new_a1 = i*a0 = (-a0.im, a0.re)
                self.amps[i0] = Complex64::new(a1.im, -a1.re);
                self.amps[i1] = Complex64::new(-a0.im, a0.re);
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn z(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let a = &mut self.amps[i + j + bit];
                a.re = -a.re;
                a.im = -a.im;
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn s(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let a = self.amps[i + j + bit];
                self.amps[i + j + bit] = Complex64::new(-a.im, a.re);
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn sdg(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let a = self.amps[i + j + bit];
                self.amps[i + j + bit] = Complex64::new(a.im, -a.re);
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn t(&mut self, q: usize) -> QResult<()> {
        self.check_q(q)?;
        let p = Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4);
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let idx = i + j + bit;
                self.amps[idx] = self.amps[idx].mul(p);
            }
            i += bit << 1;
        }
        Ok(())
    }

    pub fn rx(&mut self, q: usize, theta: f64) -> QResult<()> {
        if !theta.is_finite() {
            return Err(QmorphError::InvalidArgument("Rx angle must be finite".into()));
        }
        let c = Complex64::new((theta * 0.5).cos(), 0.0);
        let s = Complex64::new(0.0, -(theta * 0.5).sin());
        self.apply_single_qubit(q, [[c, s], [s, c]])
    }

    pub fn ry(&mut self, q: usize, theta: f64) -> QResult<()> {
        if !theta.is_finite() {
            return Err(QmorphError::InvalidArgument("Ry angle must be finite".into()));
        }
        let c = Complex64::new((theta * 0.5).cos(), 0.0);
        let s = Complex64::new((theta * 0.5).sin(), 0.0);
        let ns = Complex64::new(-(theta * 0.5).sin(), 0.0);
        self.apply_single_qubit(q, [[c, ns], [s, c]])
    }

    pub fn rz(&mut self, q: usize, theta: f64) -> QResult<()> {
        if !theta.is_finite() {
            return Err(QmorphError::InvalidArgument("Rz angle must be finite".into()));
        }
        self.check_q(q)?;
        let p0 = Complex64::from_polar(1.0, -theta * 0.5);
        let p1 = Complex64::from_polar(1.0, theta * 0.5);
        let bit = 1usize << q;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            for j in 0..bit {
                let i0 = i + j;
                let i1 = i0 + bit;
                self.amps[i0] = self.amps[i0].mul(p0);
                self.amps[i1] = self.amps[i1].mul(p1);
            }
            i += bit << 1;
        }
        Ok(())
    }

    /// Controlled arbitrary 2x2 unitary gate C-U(ctrl, tgt, m).
    pub fn c_u(&mut self, ctrl: usize, tgt: usize, m: [[Complex64; 2]; 2]) -> QResult<()> {
        self.check_q(ctrl)?;
        self.check_q(tgt)?;
        if ctrl == tgt {
            return Err(QmorphError::InvalidArgument("C-U ctrl == tgt".into()));
        }
        if !is_unitary_2x2(m, 1e-9) {
            return Err(QmorphError::InvalidArgument("C-U matrix is not unitary".into()));
        }
        let cmask = 1usize << ctrl;
        let tmask = 1usize << tgt;
        let dim = self.amps.len();
        for i in 0..dim {
            if (i & cmask) != 0 && (i & tmask) == 0 {
                let i0 = i;
                let i1 = i | tmask;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                self.amps[i0] = m[0][0].mul(a0).add(m[0][1].mul(a1));
                self.amps[i1] = m[1][0].mul(a0).add(m[1][1].mul(a1));
            }
        }
        Ok(())
    }

    /// Controlled-Phase gate: multiplies |11> amplitude by exp(i * theta).
    pub fn cphase(&mut self, ctrl: usize, tgt: usize, theta: f64) -> QResult<()> {
        self.check_q(ctrl)?;
        self.check_q(tgt)?;
        if ctrl == tgt {
            return Err(QmorphError::InvalidArgument("CPhase ctrl == tgt".into()));
        }
        if !theta.is_finite() {
            return Err(QmorphError::InvalidArgument("CPhase angle must be finite".into()));
        }
        let phase = Complex64::from_polar(1.0, theta);
        let mask = (1usize << ctrl) | (1usize << tgt);
        for i in 0..self.amps.len() {
            if (i & mask) == mask {
                self.amps[i] = self.amps[i].mul(phase);
            }
        }
        Ok(())
    }

    /// Controlled-SWAP (Fredkin) gate.
    pub fn fredkin(&mut self, ctrl: usize, a: usize, b: usize) -> QResult<()> {
        self.check_q(ctrl)?;
        self.check_q(a)?;
        self.check_q(b)?;
        if ctrl == a || ctrl == b || a == b {
            return Err(QmorphError::InvalidArgument("Fredkin qubits must be distinct".into()));
        }
        let cm = 1usize << ctrl;
        let am = 1usize << a;
        let bm = 1usize << b;
        for i in 0..self.amps.len() {
            if (i & cm) != 0 && (i & am) != 0 && (i & bm) == 0 {
                self.amps.swap(i, (i & !am) | bm);
            }
        }
        Ok(())
    }

    pub fn cnot(&mut self, ctrl: usize, tgt: usize) -> QResult<()> {
        self.check_q(ctrl)?;
        self.check_q(tgt)?;
        if ctrl == tgt {
            return Err(QmorphError::InvalidArgument("CNOT ctrl == tgt".into()));
        }
        let cmask = 1usize << ctrl;
        let tmask = 1usize << tgt;
        for i in 0..self.amps.len() {
            if (i & cmask) != 0 && (i & tmask) == 0 {
                self.amps.swap(i, i | tmask);
            }
        }
        Ok(())
    }

    pub fn cz(&mut self, a: usize, b: usize) -> QResult<()> {
        self.check_q(a)?;
        self.check_q(b)?;
        if a == b {
            return Err(QmorphError::InvalidArgument("CZ a == b".into()));
        }
        let mask = (1usize << a) | (1usize << b);
        for i in 0..self.amps.len() {
            if (i & mask) == mask {
                self.amps[i] = self.amps[i].scale(-1.0);
            }
        }
        Ok(())
    }

    pub fn swap(&mut self, a: usize, b: usize) -> QResult<()> {
        self.check_q(a)?;
        self.check_q(b)?;
        if a == b {
            return Ok(());
        }
        let am = 1usize << a;
        let bm = 1usize << b;
        for i in 0..self.amps.len() {
            if (i & am) != 0 && (i & bm) == 0 {
                self.amps.swap(i, (i & !am) | bm);
            }
        }
        Ok(())
    }

    pub fn toffoli(&mut self, c1: usize, c2: usize, tgt: usize) -> QResult<()> {
        self.check_q(c1)?;
        self.check_q(c2)?;
        self.check_q(tgt)?;
        if c1 == c2 || c1 == tgt || c2 == tgt {
            return Err(QmorphError::InvalidArgument("Toffoli qubits must be distinct".into()));
        }
        let cm = (1usize << c1) | (1usize << c2);
        let tm = 1usize << tgt;
        for i in 0..self.amps.len() {
            if (i & cm) == cm && (i & tm) == 0 {
                self.amps.swap(i, i | tm);
            }
        }
        Ok(())
    }

    /// Exact expectation value <Z_q> in [-1, 1].
    pub fn expect_z(&self, q: usize) -> QResult<f64> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let mut exp = 0.0;
        for (i, amp) in self.amps.iter().enumerate() {
            let p = amp.norm_sq();
            if (i & bit) == 0 {
                exp += p;
            } else {
                exp -= p;
            }
        }
        Ok(exp)
    }

    /// Born-rule projective Z measurement on qubit `q` with state collapse.
    pub fn measure_z(&mut self, q: usize, rng: &mut DeterministicRng) -> QResult<u8> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        for (i, amp) in self.amps.iter().enumerate() {
            if (i & bit) == 0 {
                p0 += amp.norm_sq();
            } else {
                p1 += amp.norm_sq();
            }
        }
        let total = (p0 + p1).max(1e-30);
        let prob0 = (p0 / total).clamp(0.0, 1.0);
        let outcome = if prob0 <= 0.0 {
            1u8
        } else if prob0 >= 1.0 {
            0u8
        } else if rng.next_f64() < prob0 {
            0u8
        } else {
            1u8
        };
        let norm = if outcome == 0 { p0.max(1e-30).sqrt() } else { p1.max(1e-30).sqrt() };
        let inv = 1.0 / norm;
        for (i, amp) in self.amps.iter_mut().enumerate() {
            let matches = ((i & bit) != 0) as u8 == outcome;
            if matches {
                *amp = amp.scale(inv);
            } else {
                *amp = Complex64::ZERO;
            }
        }
        Ok(outcome)
    }

    /// Full-register Born-rule computational-basis measurement with collapse.
    pub fn sample_measurement(&mut self, rng: &mut DeterministicRng) -> usize {
        let total = self.norm_sq().max(1e-30);
        let target = rng.next_f64() * total;
        let mut cdf = 0.0;
        let mut outcome = self.amps.len() - 1;
        for (i, amp) in self.amps.iter().enumerate() {
            cdf += amp.norm_sq();
            if target < cdf {
                outcome = i;
                break;
            }
        }
        self.amps.fill(Complex64::ZERO);
        self.amps[outcome] = Complex64::ONE;
        outcome
    }

    /// Von Neumann entanglement entropy (in bits) of single qubit `q` with the rest of the register.
    pub fn single_qubit_entropy(&self, q: usize) -> QResult<f64> {
        self.check_q(q)?;
        let bit = 1usize << q;
        let mut rho00 = 0.0;
        let mut rho11 = 0.0;
        let mut rho01 = Complex64::ZERO;
        for i in 0..self.amps.len() {
            if (i & bit) == 0 {
                let a0 = self.amps[i];
                let a1 = self.amps[i | bit];
                rho00 += a0.norm_sq();
                rho11 += a1.norm_sq();
                rho01 = rho01.add(a0.mul(a1.conj()));
            }
        }
        let diff = rho00 - rho11;
        let disc = (diff * diff + 4.0 * rho01.norm_sq()).sqrt();
        let l1 = (0.5 * (rho00 + rho11 + disc)).clamp(0.0, 1.0);
        let l2 = (0.5 * (rho00 + rho11 - disc)).clamp(0.0, 1.0);
        let h = |x: f64| if x <= 1e-15 { 0.0 } else { -x * x.log2() };
        Ok(h(l1) + h(l2))
    }

    /// Exact multi-qubit bipartite von Neumann entanglement entropy S(rho_A) in bits (ebits)
    /// for pure state |psi> via reduced density matrix `rho_A = Tr_B(|psi><psi|)` and
    /// Hermitian Jacobi eigendecomposition (supports `|A| <= 6` or `|B| <= 6` via Schmidt symmetry).
    pub fn bipartite_entanglement_entropy(&self, partition_a: &[usize]) -> QResult<f64> {
        if partition_a.is_empty() || partition_a.len() == self.n {
            for &q in partition_a {
                self.check_q(q)?;
            }
            return Ok(0.0);
        }
        let mut in_a = vec![false; self.n];
        for &q in partition_a {
            self.check_q(q)?;
            if in_a[q] {
                return Err(QmorphError::InvalidArgument("duplicate qubit in partition_a".into()));
            }
            in_a[q] = true;
        }
        // Exploit pure-state Schmidt symmetry S(A) == S(B) to always diagonalize the smaller subsystem
        let a_qubits: Vec<usize> = if partition_a.len() <= self.n - partition_a.len() {
            partition_a.to_vec()
        } else {
            (0..self.n).filter(|q| !in_a[*q]).collect()
        };
        if a_qubits.len() == 1 {
            return self.single_qubit_entropy(a_qubits[0]);
        }
        if a_qubits.len() > 6 {
            return Err(QmorphError::InvalidArgument(format!(
                "bipartite entropy smaller subsystem size {} exceeds dense RDM limit 6",
                a_qubits.len()
            )));
        }
        let b_qubits: Vec<usize> = (0..self.n).filter(|q| !a_qubits.contains(q)).collect();
        let da = 1usize << a_qubits.len();
        let db = 1usize << b_qubits.len();

        // Build reduced density matrix rho_A[r * da + c] = sum_b psi(r,b) * conj(psi(c,b))
        // Represented as a real symmetric 2*da x 2*da matrix [[Re(rho), -Im(rho)], [Im(rho), Re(rho)]]
        // whose eigenvalues are exact duplicates of rho's real eigenvalues!
        let mut rho_re = vec![0.0f64; da * da];
        let mut rho_im = vec![0.0f64; da * da];
        let mut a_masks = vec![0usize; da];
        for a_idx in 0..da {
            let mut m = 0usize;
            for (k, &q) in a_qubits.iter().enumerate() {
                if ((a_idx >> k) & 1) != 0 {
                    m |= 1usize << q;
                }
            }
            a_masks[a_idx] = m;
        }
        for b_idx in 0..db {
            let mut bm = 0usize;
            for (k, &q) in b_qubits.iter().enumerate() {
                if ((b_idx >> k) & 1) != 0 {
                    bm |= 1usize << q;
                }
            }
            for r in 0..da {
                let ar = self.amps[a_masks[r] | bm];
                if ar.norm_sq() == 0.0 {
                    continue;
                }
                for c in r..da {
                    let ac = self.amps[a_masks[c] | bm];
                    let prod = ar.mul(ac.conj());
                    rho_re[r * da + c] += prod.re;
                    rho_im[r * da + c] += prod.im;
                }
            }
        }
        for r in 0..da {
            for c in (r + 1)..da {
                rho_re[c * da + r] = rho_re[r * da + c];
                rho_im[c * da + r] = -rho_im[r * da + c];
            }
        }

        // Embed Hermitian da x da matrix into real symmetric 2*da x 2*da block matrix
        let m = 2 * da;
        let mut sym = vec![0.0f64; m * m];
        for r in 0..da {
            for c in 0..da {
                let re = rho_re[r * da + c];
                let im = rho_im[r * da + c];
                sym[r * m + c] = re;
                sym[r * m + (da + c)] = -im;
                sym[(da + r) * m + c] = im;
                sym[(da + r) * m + (da + c)] = re;
            }
        }

        // Classical cyclic Jacobi eigendecomposition for real symmetric matrix
        let max_sweeps = 64;
        for _ in 0..max_sweeps {
            let mut max_off = 0.0f64;
            for p in 0..m {
                for q in (p + 1)..m {
                    let apq = sym[p * m + q];
                    if apq.abs() > max_off {
                        max_off = apq.abs();
                    }
                    if apq.abs() < 1e-14 {
                        continue;
                    }
                    let app = sym[p * m + p];
                    let aqq = sym[q * m + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    sym[p * m + p] = app - t * apq;
                    sym[q * m + q] = aqq + t * apq;
                    sym[p * m + q] = 0.0;
                    sym[q * m + p] = 0.0;

                    for k in 0..m {
                        if k == p || k == q {
                            continue;
                        }
                        let akp = sym[k * m + p];
                        let akq = sym[k * m + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        sym[k * m + p] = np;
                        sym[p * m + k] = np;
                        sym[k * m + q] = nq;
                        sym[q * m + k] = nq;
                    }
                }
            }
            if max_off < 1e-13 {
                break;
            }
        }

        // Each eigenvalue of rho_A appears twice in `sym`, so divide total entropy by 2.0
        let mut ent2 = 0.0f64;
        for i in 0..m {
            let lam = sym[i * m + i];
            if lam > 1e-15 {
                ent2 += -lam * lam.log2();
            }
        }
        Ok((0.5 * ent2).max(0.0))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn statevector_norm_sq_avx2(amps: &[Complex64]) -> f64 {
    use std::arch::x86_64::*;
    // Each Complex64 is [re: f64, im: f64] (16 bytes), so 2 Complex64 = 4 f64 per YMM
    let ptr = amps.as_ptr() as *const f64;
    let nf64 = amps.len() * 2;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= nf64 {
        let v0 = _mm256_loadu_pd(ptr.add(i));
        let v1 = _mm256_loadu_pd(ptr.add(i + 4));
        let v2 = _mm256_loadu_pd(ptr.add(i + 8));
        let v3 = _mm256_loadu_pd(ptr.add(i + 12));
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
        acc2 = _mm256_fmadd_pd(v2, v2, acc2);
        acc3 = _mm256_fmadd_pd(v3, v3, acc3);
        i += 16;
    }
    let acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while i < nf64 {
        let v = *ptr.add(i);
        sum += v * v;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_hadamard_avx2(amps: &mut [Complex64], bit: usize) {
    use std::arch::x86_64::*;
    let dim = amps.len();
    let ptr = amps.as_mut_ptr() as *mut f64;
    let vs = _mm256_set1_pd(FRAC_1_SQRT_2);
    let mut i = 0usize;
    while i < dim {
        let mut j = 0usize;
        while j + 2 <= bit {
            let p0 = ptr.add((i + j) * 2);
            let p1 = ptr.add((i + j + bit) * 2);
            let v0 = _mm256_loadu_pd(p0);
            let v1 = _mm256_loadu_pd(p1);
            let sum = _mm256_mul_pd(_mm256_add_pd(v0, v1), vs);
            let diff = _mm256_mul_pd(_mm256_sub_pd(v0, v1), vs);
            _mm256_storeu_pd(p0, sum);
            _mm256_storeu_pd(p1, diff);
            j += 2;
        }
        i += bit << 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_single_qubit_avx2(amps: &mut [Complex64], bit: usize, m: [[Complex64; 2]; 2]) {
    use std::arch::x86_64::*;
    let dim = amps.len();
    let ptr = amps.as_mut_ptr() as *mut f64;

    // Broadcast real and imaginary parts of 2x2 gate entries across 4 f64 lanes
    let m00_re = _mm256_set1_pd(m[0][0].re);
    let m00_im = _mm256_set1_pd(m[0][0].im);
    let m01_re = _mm256_set1_pd(m[0][1].re);
    let m01_im = _mm256_set1_pd(m[0][1].im);
    let m10_re = _mm256_set1_pd(m[1][0].re);
    let m10_im = _mm256_set1_pd(m[1][0].im);
    let m11_re = _mm256_set1_pd(m[1][1].re);
    let m11_im = _mm256_set1_pd(m[1][1].im);

    // Complex multiply helper using AVX2 addsubpd:
    // Given v = [r0, i0, r1, i1] and swapped v_sw = [i0, r0, i1, r1]:
    // (a + bi) * (r + ii) = [a*r - b*i, a*i + b*r] = addsubpd(a*v, b*v_sw)
    let mut i = 0usize;
    while i < dim {
        let mut j = 0usize;
        while j + 2 <= bit {
            let p0 = ptr.add((i + j) * 2);
            let p1 = ptr.add((i + j + bit) * 2);
            let a0 = _mm256_loadu_pd(p0);
            let a1 = _mm256_loadu_pd(p1);
            let a0_sw = _mm256_permute_pd(a0, 0b0101);
            let a1_sw = _mm256_permute_pd(a1, 0b0101);

            let t00 = _mm256_addsub_pd(_mm256_mul_pd(m00_re, a0), _mm256_mul_pd(m00_im, a0_sw));
            let t01 = _mm256_addsub_pd(_mm256_mul_pd(m01_re, a1), _mm256_mul_pd(m01_im, a1_sw));
            let r0 = _mm256_add_pd(t00, t01);

            let t10 = _mm256_addsub_pd(_mm256_mul_pd(m10_re, a0), _mm256_mul_pd(m10_im, a0_sw));
            let t11 = _mm256_addsub_pd(_mm256_mul_pd(m11_re, a1), _mm256_mul_pd(m11_im, a1_sw));
            let r1 = _mm256_add_pd(t10, t11);

            _mm256_storeu_pd(p0, r0);
            _mm256_storeu_pd(p1, r1);
            j += 2;
        }
        i += bit << 1;
    }
}
