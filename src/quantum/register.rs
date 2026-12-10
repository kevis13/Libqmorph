//! Compact 64-bit and 128-bit bit-packed computational registers and DNA base-pair encoding.
//!
//! SCIENTIFIC CONSTRAINT:
//! `QuantumReg64` and `QuantumReg128` store classical computational basis bitstrings and
//! 2-bit DNA base-pair sequences (`A=00, C=01, G=10, T=11`). They do NOT represent an
//! arbitrary 64- or 128-qubit quantum superposition (which requires 2^64 or 2^128 complex
//! amplitudes). Use `StabilizerTableau` for Clifford quantum states or `StateVector` for
//! exact small-qubit universal states.

use crate::error::{QResult, QmorphError};
use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DnaBase {
    A = 0b00,
    C = 0b01,
    G = 0b10,
    T = 0b11,
}

impl DnaBase {
    #[inline]
    pub fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0b00 => DnaBase::A,
            0b01 => DnaBase::C,
            0b10 => DnaBase::G,
            _ => DnaBase::T,
        }
    }

    #[inline]
    pub fn from_char(c: char) -> QResult<Self> {
        match c.to_ascii_uppercase() {
            'A' => Ok(DnaBase::A),
            'C' => Ok(DnaBase::C),
            'G' => Ok(DnaBase::G),
            'T' => Ok(DnaBase::T),
            other => Err(QmorphError::InvalidArgument(format!(
                "invalid DNA base character '{}'",
                other
            ))),
        }
    }

    #[inline]
    pub fn to_char(self) -> char {
        match self {
            DnaBase::A => 'A',
            DnaBase::C => 'C',
            DnaBase::G => 'G',
            DnaBase::T => 'T',
        }
    }

    /// Watson-Crick base-pair complement (A<->T, C<->G).
    #[inline]
    pub fn complement(self) -> Self {
        Self::from_bits((self as u8) ^ 0b11)
    }
}

/// Compact 64-bit computational basis / 32-base-pair DNA register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuantumReg64(pub u64);

impl QuantumReg64 {
    pub const MAX_QUBITS: usize = 64;
    pub const MAX_BASES: usize = 32;

    #[inline]
    pub fn new(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub fn get_bit(self, q: usize) -> u8 {
        debug_assert!(q < 64);
        ((self.0 >> q) & 1) as u8
    }

    #[inline]
    pub fn apply_x(&mut self, q: usize) {
        if q < 64 {
            self.0 ^= 1u64 << q;
        }
    }

    #[inline]
    pub fn apply_cnot(&mut self, ctrl: usize, tgt: usize) {
        if ctrl < 64 && tgt < 64 && ctrl != tgt && ((self.0 >> ctrl) & 1) == 1 {
            self.0 ^= 1u64 << tgt;
        }
    }

    #[inline]
    pub fn apply_toffoli(&mut self, c1: usize, c2: usize, tgt: usize) {
        if c1 < 64 && c2 < 64 && tgt < 64 && c1 != tgt && c2 != tgt && c1 != c2 {
            if (((self.0 >> c1) & 1) & ((self.0 >> c2) & 1)) == 1 {
                self.0 ^= 1u64 << tgt;
            }
        }
    }

    #[inline]
    pub fn apply_swap(&mut self, a: usize, b: usize) {
        if a < 64 && b < 64 && a != b {
            let diff = ((self.0 >> a) ^ (self.0 >> b)) & 1;
            self.0 ^= (diff << a) | (diff << b);
        }
    }

    #[inline]
    pub fn hamming_distance(self, other: Self) -> u32 {
        (self.0 ^ other.0).count_ones()
    }

    #[inline]
    pub fn parity(self) -> u8 {
        (self.0.count_ones() & 1) as u8
    }

    pub fn encode_dna(seq: &str) -> QResult<Self> {
        if seq.len() > Self::MAX_BASES {
            return Err(QmorphError::InvalidArgument(format!(
                "DNA sequence length {} exceeds 32-base u64 capacity",
                seq.len()
            )));
        }
        let mut bits = 0u64;
        for (i, ch) in seq.chars().enumerate() {
            let b = DnaBase::from_char(ch)? as u64;
            bits |= b << (2 * i);
        }
        Ok(Self(bits))
    }

    pub fn decode_dna(self, len: usize) -> String {
        let n = len.min(Self::MAX_BASES);
        let mut s = String::with_capacity(n);
        for i in 0..n {
            let b = DnaBase::from_bits(((self.0 >> (2 * i)) & 0b11) as u8);
            s.push(b.to_char());
        }
        s
    }

    #[inline]
    pub fn get_base(self, idx: usize) -> DnaBase {
        DnaBase::from_bits(((self.0 >> (2 * idx)) & 0b11) as u8)
    }

    #[inline]
    pub fn set_base(&mut self, idx: usize, base: DnaBase) {
        if idx < Self::MAX_BASES {
            let shift = 2 * idx;
            self.0 = (self.0 & !(0b11u64 << shift)) | ((base as u64) << shift);
        }
    }

    #[inline]
    pub fn dna_complement(self) -> Self {
        Self(!self.0)
    }

    /// Environmental mutation channel driven by base rate, fluid shear, and thermal stress.
    pub fn apply_environmental_mutation(
        &mut self,
        base_rate: f64,
        shear: f64,
        heat: f64,
        rng: &mut DeterministicRng,
    ) -> u32 {
        let eff_prob = (base_rate * (1.0 + 2.0 * shear.max(0.0) + 0.5 * heat.max(0.0))).clamp(0.0, 0.5);
        let mut mutations = 0u32;
        for i in 0..Self::MAX_BASES {
            if rng.next_bool(eff_prob) {
                let cur = self.get_base(i) as u8;
                let offset = 1 + (rng.next_u64() % 3) as u8;
                self.set_base(i, DnaBase::from_bits((cur + offset) & 0b11));
                mutations += 1;
            }
        }
        mutations
    }
}

/// Compact 128-bit computational basis / 64-base-pair DNA register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuantumReg128(pub u128);

impl QuantumReg128 {
    pub const MAX_QUBITS: usize = 128;
    pub const MAX_BASES: usize = 64;

    #[inline]
    pub fn new(bits: u128) -> Self {
        Self(bits)
    }

    #[inline]
    pub fn get_bit(self, q: usize) -> u8 {
        debug_assert!(q < 128);
        ((self.0 >> q) & 1) as u8
    }

    #[inline]
    pub fn apply_x(&mut self, q: usize) {
        if q < 128 {
            self.0 ^= 1u128 << q;
        }
    }

    #[inline]
    pub fn apply_cnot(&mut self, ctrl: usize, tgt: usize) {
        if ctrl < 128 && tgt < 128 && ctrl != tgt && ((self.0 >> ctrl) & 1) == 1 {
            self.0 ^= 1u128 << tgt;
        }
    }

    #[inline]
    pub fn apply_toffoli(&mut self, c1: usize, c2: usize, tgt: usize) {
        if c1 < 128 && c2 < 128 && tgt < 128 && c1 != tgt && c2 != tgt && c1 != c2 {
            if (((self.0 >> c1) & 1) & ((self.0 >> c2) & 1)) == 1 {
                self.0 ^= 1u128 << tgt;
            }
        }
    }

    #[inline]
    pub fn apply_swap(&mut self, a: usize, b: usize) {
        if a < 128 && b < 128 && a != b {
            let diff = ((self.0 >> a) ^ (self.0 >> b)) & 1;
            self.0 ^= (diff << a) | (diff << b);
        }
    }

    #[inline]
    pub fn hamming_distance(self, other: Self) -> u32 {
        (self.0 ^ other.0).count_ones()
    }

    #[inline]
    pub fn parity(self) -> u8 {
        (self.0.count_ones() & 1) as u8
    }

    pub fn encode_dna(seq: &str) -> QResult<Self> {
        if seq.len() > Self::MAX_BASES {
            return Err(QmorphError::InvalidArgument(format!(
                "DNA sequence length {} exceeds 64-base u128 capacity",
                seq.len()
            )));
        }
        let mut bits = 0u128;
        for (i, ch) in seq.chars().enumerate() {
            let b = DnaBase::from_char(ch)? as u128;
            bits |= b << (2 * i);
        }
        Ok(Self(bits))
    }

    pub fn decode_dna(self, len: usize) -> String {
        let n = len.min(Self::MAX_BASES);
        let mut s = String::with_capacity(n);
        for i in 0..n {
            let b = DnaBase::from_bits(((self.0 >> (2 * i)) & 0b11) as u8);
            s.push(b.to_char());
        }
        s
    }

    #[inline]
    pub fn get_base(self, idx: usize) -> DnaBase {
        DnaBase::from_bits(((self.0 >> (2 * idx)) & 0b11) as u8)
    }

    #[inline]
    pub fn set_base(&mut self, idx: usize, base: DnaBase) {
        if idx < Self::MAX_BASES {
            let shift = 2 * idx;
            self.0 = (self.0 & !(0b11u128 << shift)) | ((base as u128) << shift);
        }
    }

    #[inline]
    pub fn dna_complement(self) -> Self {
        Self(!self.0)
    }

    pub fn apply_environmental_mutation(
        &mut self,
        base_rate: f64,
        shear: f64,
        heat: f64,
        rng: &mut DeterministicRng,
    ) -> u32 {
        let eff_prob = (base_rate * (1.0 + 2.0 * shear.max(0.0) + 0.5 * heat.max(0.0))).clamp(0.0, 0.5);
        let mut mutations = 0u32;
        for i in 0..Self::MAX_BASES {
            if rng.next_bool(eff_prob) {
                let cur = self.get_base(i) as u8;
                let offset = 1 + (rng.next_u64() % 3) as u8;
                self.set_base(i, DnaBase::from_bits((cur + offset) & 0b11));
                mutations += 1;
            }
        }
        mutations
    }
}
