//! Feynman path-integral sum-over-histories transition amplitude computation.
//! Computes `<final_basis | U_m ... U_1 | init_basis>` in O(depth) memory by branching only
//! on superposition-creating gates (H, Rx, Ry), with both exact traversal (for bounded branching)
//! and unbiased Monte Carlo path sampling for deeper circuits.

use crate::error::{QResult, QmorphError};
use crate::quantum::statevector::Complex64;
use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum QuantumGate {
    H(usize),
    X(usize),
    Y(usize),
    Z(usize),
    S(usize),
    Sdg(usize),
    T(usize),
    Rx(usize, f64),
    Ry(usize, f64),
    Rz(usize, f64),
    Cnot(usize, usize),
    Cz(usize, usize),
}

impl QuantumGate {
    /// Validate gate qubit bounds (`< 128`), distinct two-qubit indices, and finite rotation angles.
    pub fn validate(self) -> QResult<()> {
        let check_q = |q: usize| -> QResult<()> {
            if q >= 128 {
                Err(QmorphError::InvalidArgument(format!(
                    "Feynman gate qubit index {} exceeds u128 register limit (<128)",
                    q
                )))
            } else {
                Ok(())
            }
        };
        let check_theta = |theta: f64| -> QResult<()> {
            if !theta.is_finite() {
                Err(QmorphError::InvalidArgument(
                    "quantum rotation angle must be finite".into(),
                ))
            } else {
                Ok(())
            }
        };
        match self {
            QuantumGate::H(q)
            | QuantumGate::X(q)
            | QuantumGate::Y(q)
            | QuantumGate::Z(q)
            | QuantumGate::S(q)
            | QuantumGate::Sdg(q)
            | QuantumGate::T(q) => check_q(q),
            QuantumGate::Rx(q, t) | QuantumGate::Ry(q, t) | QuantumGate::Rz(q, t) => {
                check_q(q)?;
                check_theta(t)
            }
            QuantumGate::Cnot(a, b) | QuantumGate::Cz(a, b) => {
                check_q(a)?;
                check_q(b)?;
                if a == b {
                    return Err(QmorphError::InvalidArgument(
                        "two-qubit gate control and target must be distinct".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Apply single-step gate transition to basis `state`.
    /// Returns either 1 branch or 2 branches `(next_state, weight)`.
    #[inline]
    fn transition(self, state: u128) -> ([(u128, Complex64); 2], usize) {
        match self {
            QuantumGate::X(q) => ([(state ^ (1u128 << q), Complex64::ONE), (0, Complex64::ZERO)], 1),
            QuantumGate::Y(q) => {
                let bit = (state >> q) & 1;
                let phase = if bit == 0 {
                    Complex64::I
                } else {
                    Complex64::new(0.0, -1.0)
                };
                ([(state ^ (1u128 << q), phase), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::Z(q) => {
                let phase = if ((state >> q) & 1) == 1 {
                    Complex64::new(-1.0, 0.0)
                } else {
                    Complex64::ONE
                };
                ([(state, phase), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::S(q) => {
                let phase = if ((state >> q) & 1) == 1 {
                    Complex64::I
                } else {
                    Complex64::ONE
                };
                ([(state, phase), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::Sdg(q) => {
                let phase = if ((state >> q) & 1) == 1 {
                    Complex64::new(0.0, -1.0)
                } else {
                    Complex64::ONE
                };
                ([(state, phase), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::T(q) => {
                let phase = if ((state >> q) & 1) == 1 {
                    Complex64::from_polar(1.0, FRAC_PI_4)
                } else {
                    Complex64::ONE
                };
                ([(state, phase), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::Rz(q, theta) => {
                let angle = if ((state >> q) & 1) == 0 {
                    -0.5 * theta
                } else {
                    0.5 * theta
                };
                ([(state, Complex64::from_polar(1.0, angle)), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::Cnot(c, t) => {
                let next = if ((state >> c) & 1) == 1 {
                    state ^ (1u128 << t)
                } else {
                    state
                };
                ([(next, Complex64::ONE), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::Cz(a, b) => {
                let phase = if (((state >> a) & 1) & ((state >> b) & 1)) == 1 {
                    Complex64::new(-1.0, 0.0)
                } else {
                    Complex64::ONE
                };
                ([(state, phase), (0, Complex64::ZERO)], 1)
            }
            QuantumGate::H(q) => {
                let bit = (state >> q) & 1;
                let s0 = state & !(1u128 << q);
                let s1 = state | (1u128 << q);
                let w0 = Complex64::new(FRAC_1_SQRT_2, 0.0);
                let w1 = if bit == 0 {
                    Complex64::new(FRAC_1_SQRT_2, 0.0)
                } else {
                    Complex64::new(-FRAC_1_SQRT_2, 0.0)
                };
                ([(s0, w0), (s1, w1)], 2)
            }
            QuantumGate::Rx(q, theta) => {
                let c = Complex64::new((0.5 * theta).cos(), 0.0);
                let s = Complex64::new(0.0, -(0.5 * theta).sin());
                ([(state, c), (state ^ (1u128 << q), s)], 2)
            }
            QuantumGate::Ry(q, theta) => {
                let bit = (state >> q) & 1;
                let c = Complex64::new((0.5 * theta).cos(), 0.0);
                let s = if bit == 0 {
                    Complex64::new((0.5 * theta).sin(), 0.0)
                } else {
                    Complex64::new(-(0.5 * theta).sin(), 0.0)
                };
                ([(state, c), (state ^ (1u128 << q), s)], 2)
            }
        }
    }
}

/// Exact Feynman sum-over-histories transition amplitude `<final_basis | U | init_basis>`.
/// Enforces `max_paths` to prevent exponential blowup on deep non-diagonal circuits.
pub fn feynman_amplitude_exact(
    gates: &[QuantumGate],
    init_basis: u128,
    final_basis: u128,
    max_paths: usize,
) -> QResult<Complex64> {
    let mut branching_gates = 0u32;
    for g in gates {
        g.validate()?;
        if matches!(g, QuantumGate::H(_) | QuantumGate::Rx(_, _) | QuantumGate::Ry(_, _)) {
            branching_gates += 1;
        }
    }
    let total_paths = 1usize.checked_shl(branching_gates).unwrap_or(usize::MAX);
    if total_paths > max_paths {
        return Err(QmorphError::InvalidArgument(format!(
            "exact Feynman path count {} exceeds max_paths {}",
            total_paths, max_paths
        )));
    }

    let mut stack: Vec<(usize, u128, Complex64)> = Vec::with_capacity(gates.len() + 1);
    stack.push((0, init_basis, Complex64::ONE));
    // Neumaier compensated complex summation to suppress cancellation drift on interfering paths
    let mut sum_re = 0.0f64;
    let mut comp_re = 0.0f64;
    let mut sum_im = 0.0f64;
    let mut comp_im = 0.0f64;

    while let Some((step, state, amp)) = stack.pop() {
        if step == gates.len() {
            if state == final_basis {
                let t_re = sum_re + amp.re;
                if sum_re.abs() >= amp.re.abs() {
                    comp_re += (sum_re - t_re) + amp.re;
                } else {
                    comp_re += (amp.re - t_re) + sum_re;
                }
                sum_re = t_re;

                let t_im = sum_im + amp.im;
                if sum_im.abs() >= amp.im.abs() {
                    comp_im += (sum_im - t_im) + amp.im;
                } else {
                    comp_im += (amp.im - t_im) + sum_im;
                }
                sum_im = t_im;
            }
            continue;
        }
        let (branches, count) = gates[step].transition(state);
        for &(next_state, weight) in &branches[..count] {
            let next_amp = amp.mul(weight);
            if next_amp.norm_sq() > 1e-30 {
                stack.push((step + 1, next_state, next_amp));
            }
        }
    }

    Ok(Complex64::new(sum_re + comp_re, sum_im + comp_im))
}

/// Unbiased Monte Carlo importance-sampled Feynman path-integral estimator.
/// Returns `(estimated_amplitude, standard_error)`.
pub fn feynman_amplitude_sampled(
    gates: &[QuantumGate],
    init_basis: u128,
    final_basis: u128,
    num_samples: usize,
    rng: &mut DeterministicRng,
) -> QResult<(Complex64, f64)> {
    if num_samples == 0 {
        return Err(QmorphError::InvalidArgument("num_samples must be > 0".into()));
    }
    for g in gates {
        g.validate()?;
    }

    let mut sum = Complex64::ZERO;
    let mut sum_sq = 0.0f64;

    for _ in 0..num_samples {
        let mut state = init_basis;
        let mut amp = Complex64::ONE;
        for &g in gates {
            let (branches, count) = g.transition(state);
            if count == 1 {
                state = branches[0].0;
                amp = amp.mul(branches[0].1);
            } else {
                // Importance sample proportional to |w_i| (minimum variance)
                let a0 = branches[0].1.abs();
                let a1 = branches[1].1.abs();
                let norm = a0 + a1;
                if norm <= 1e-30 {
                    amp = Complex64::ZERO;
                    break;
                }
                let p0 = a0 / norm;
                if rng.next_f64() < p0 {
                    state = branches[0].0;
                    amp = amp.mul(branches[0].1.scale(1.0 / p0));
                } else {
                    let p1 = 1.0 - p0;
                    state = branches[1].0;
                    amp = amp.mul(branches[1].1.scale(1.0 / p1));
                }
            }
        }
        let sample = if state == final_basis {
            amp
        } else {
            Complex64::ZERO
        };
        sum = sum.add(sample);
        sum_sq += sample.norm_sq();
    }

    let n = num_samples as f64;
    let mean = sum.scale(1.0 / n);
    let var = (sum_sq / n - mean.norm_sq()).max(0.0);
    let stderr = (var / n).sqrt();
    Ok((mean, stderr))
}
