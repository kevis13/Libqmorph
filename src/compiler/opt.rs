//! SSA Optimization Passes: Constant Folding, Algebraic Simplification, FMA Fusion,
//! Dead-Code Elimination (DCE), and Quantum Gate Fusion.

use crate::compiler::ir::{SsaFunction, SsaOp, ValueId};
use crate::quantum::QuantumGate;
use std::collections::HashMap;

#[derive(Debug, Default, Clone, Copy)]
pub struct OptStats {
    pub constants_folded: usize,
    pub algebraic_simplified: usize,
    pub fmas_fused: usize,
    pub cse_eliminated: usize,
    pub dead_insts_removed: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CseKey {
    Param(usize),
    Const(u64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Fma(usize, usize, usize),
    Min(usize, usize),
    Max(usize, usize),
    Abs(usize),
    Sqrt(usize),
    Neg(usize),
}

fn cse_key(op: &SsaOp) -> Option<CseKey> {
    let ord = |a: ValueId, b: ValueId| if a.0 <= b.0 { (a.0, b.0) } else { (b.0, a.0) };
    match *op {
        SsaOp::Param(p) => Some(CseKey::Param(p as usize)),
        SsaOp::Const(v) => Some(CseKey::Const(v.to_bits())),
        SsaOp::Add(a, b) => {
            let (x, y) = ord(a, b);
            Some(CseKey::Add(x, y))
        }
        SsaOp::Sub(a, b) => Some(CseKey::Sub(a.0, b.0)),
        SsaOp::Mul(a, b) => {
            let (x, y) = ord(a, b);
            Some(CseKey::Mul(x, y))
        }
        SsaOp::Div(a, b) => Some(CseKey::Div(a.0, b.0)),
        SsaOp::Fma(a, b, c) => {
            let (x, y) = ord(a, b);
            Some(CseKey::Fma(x, y, c.0))
        }
        SsaOp::Min(a, b) => {
            let (x, y) = ord(a, b);
            Some(CseKey::Min(x, y))
        }
        SsaOp::Max(a, b) => {
            let (x, y) = ord(a, b);
            Some(CseKey::Max(x, y))
        }
        SsaOp::Abs(a) => Some(CseKey::Abs(a.0)),
        SsaOp::Sqrt(a) => Some(CseKey::Sqrt(a.0)),
        SsaOp::Neg(a) => Some(CseKey::Neg(a.0)),
        SsaOp::IterAffine { .. } => None,
    }
}

pub fn optimize_ssa(func: &mut SsaFunction) -> OptStats {
    let mut stats = OptStats::default();
    let n = func.insts.len();
    let mut alias: Vec<ValueId> = (0..n).map(ValueId).collect();

    let resolve = |mut v: ValueId, alias: &[ValueId]| -> ValueId {
        while alias[v.0] != v {
            v = alias[v.0];
        }
        v
    };

    // Pass 1: Constant folding + algebraic identities + FMA formation + Common Subexpression Elimination (CSE)
    let mut cse_table: HashMap<CseKey, ValueId> = HashMap::with_capacity(n);
    for i in 0..n {
        let cur = func.insts[i].clone();
        let next = match cur {
            SsaOp::Add(a, b) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                match (&func.insts[a.0], &func.insts[b.0]) {
                    (SsaOp::Const(x), SsaOp::Const(y)) => {
                        stats.constants_folded += 1;
                        SsaOp::Const(x + y)
                    }
                    (SsaOp::Const(0.0), _) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = b;
                        SsaOp::Add(a, b)
                    }
                    (_, SsaOp::Const(0.0)) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = a;
                        SsaOp::Add(a, b)
                    }
                    (SsaOp::Mul(m1, m2), _) => {
                        stats.fmas_fused += 1;
                        SsaOp::Fma(*m1, *m2, b)
                    }
                    (_, SsaOp::Mul(m1, m2)) => {
                        stats.fmas_fused += 1;
                        SsaOp::Fma(*m1, *m2, a)
                    }
                    _ => SsaOp::Add(a, b),
                }
            }
            SsaOp::Sub(a, b) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                match (&func.insts[a.0], &func.insts[b.0]) {
                    (SsaOp::Const(x), SsaOp::Const(y)) => {
                        stats.constants_folded += 1;
                        SsaOp::Const(x - y)
                    }
                    (_, SsaOp::Const(0.0)) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = a;
                        SsaOp::Sub(a, b)
                    }
                    _ if a == b => {
                        stats.algebraic_simplified += 1;
                        SsaOp::Const(0.0)
                    }
                    _ => SsaOp::Sub(a, b),
                }
            }
            SsaOp::Mul(a, b) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                match (&func.insts[a.0], &func.insts[b.0]) {
                    (SsaOp::Const(x), SsaOp::Const(y)) => {
                        stats.constants_folded += 1;
                        SsaOp::Const(x * y)
                    }
                    (SsaOp::Const(0.0), _) | (_, SsaOp::Const(0.0)) => {
                        stats.algebraic_simplified += 1;
                        SsaOp::Const(0.0)
                    }
                    (SsaOp::Const(1.0), _) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = b;
                        SsaOp::Mul(a, b)
                    }
                    (_, SsaOp::Const(1.0)) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = a;
                        SsaOp::Mul(a, b)
                    }
                    _ => SsaOp::Mul(a, b),
                }
            }
            SsaOp::Div(a, b) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                match (&func.insts[a.0], &func.insts[b.0]) {
                    (SsaOp::Const(x), SsaOp::Const(y)) if *y != 0.0 => {
                        stats.constants_folded += 1;
                        SsaOp::Const(x / y)
                    }
                    (_, SsaOp::Const(1.0)) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = a;
                        SsaOp::Div(a, b)
                    }
                    _ => SsaOp::Div(a, b),
                }
            }
            SsaOp::Fma(a, b, c) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                let c = resolve(c, &alias);
                if let (SsaOp::Const(x), SsaOp::Const(y), SsaOp::Const(z)) =
                    (&func.insts[a.0], &func.insts[b.0], &func.insts[c.0])
                {
                    stats.constants_folded += 1;
                    SsaOp::Const(x.mul_add(*y, *z))
                } else {
                    SsaOp::Fma(a, b, c)
                }
            }
            SsaOp::Min(a, b) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                if let (SsaOp::Const(x), SsaOp::Const(y)) = (&func.insts[a.0], &func.insts[b.0]) {
                    stats.constants_folded += 1;
                    SsaOp::Const(x.min(*y))
                } else {
                    SsaOp::Min(a, b)
                }
            }
            SsaOp::Max(a, b) => {
                let a = resolve(a, &alias);
                let b = resolve(b, &alias);
                if let (SsaOp::Const(x), SsaOp::Const(y)) = (&func.insts[a.0], &func.insts[b.0]) {
                    stats.constants_folded += 1;
                    SsaOp::Const(x.max(*y))
                } else {
                    SsaOp::Max(a, b)
                }
            }
            SsaOp::Abs(a) => {
                let a = resolve(a, &alias);
                if let SsaOp::Const(x) = func.insts[a.0] {
                    stats.constants_folded += 1;
                    SsaOp::Const(x.abs())
                } else {
                    SsaOp::Abs(a)
                }
            }
            SsaOp::Sqrt(a) => {
                let a = resolve(a, &alias);
                if let SsaOp::Const(x) = func.insts[a.0] {
                    if x >= 0.0 {
                        stats.constants_folded += 1;
                        SsaOp::Const(x.sqrt())
                    } else {
                        SsaOp::Sqrt(a)
                    }
                } else {
                    SsaOp::Sqrt(a)
                }
            }
            SsaOp::Neg(a) => {
                let a = resolve(a, &alias);
                match func.insts[a.0] {
                    SsaOp::Const(x) => {
                        stats.constants_folded += 1;
                        SsaOp::Const(-x)
                    }
                    SsaOp::Neg(inner) => {
                        stats.algebraic_simplified += 1;
                        alias[i] = inner;
                        SsaOp::Neg(a)
                    }
                    _ => SsaOp::Neg(a),
                }
            }
            SsaOp::IterAffine { count, init, scale, bias } => {
                let init = resolve(init, &alias);
                SsaOp::IterAffine { count, init, scale, bias }
            }
            other => other,
        };
        func.insts[i] = next;
        // Hash-consed Common Subexpression Elimination (only if not already aliased away)
        if alias[i] == ValueId(i) {
            if let Some(key) = cse_key(&func.insts[i]) {
                if let Some(&existing) = cse_table.get(&key) {
                    alias[i] = existing;
                    stats.cse_eliminated += 1;
                } else {
                    cse_table.insert(key, ValueId(i));
                }
            }
        }
    }
    func.return_val = resolve(func.return_val, &alias);

    // Pass 2: Dead-Code Elimination (backward reachability from return_val)
    let mut live = vec![false; n];
    let mut worklist = vec![func.return_val.0];
    while let Some(idx) = worklist.pop() {
        if live[idx] {
            continue;
        }
        live[idx] = true;
        match func.insts[idx] {
            SsaOp::Param(_) | SsaOp::Const(_) => {}
            SsaOp::Add(a, b)
            | SsaOp::Sub(a, b)
            | SsaOp::Mul(a, b)
            | SsaOp::Div(a, b)
            | SsaOp::Min(a, b)
            | SsaOp::Max(a, b) => {
                worklist.push(a.0);
                worklist.push(b.0);
            }
            SsaOp::Fma(a, b, c) => {
                worklist.push(a.0);
                worklist.push(b.0);
                worklist.push(c.0);
            }
            SsaOp::Abs(a) | SsaOp::Sqrt(a) | SsaOp::Neg(a) => {
                worklist.push(a.0);
            }
            SsaOp::IterAffine { init, .. } => {
                worklist.push(init.0);
            }
        }
    }

    let mut remap = vec![ValueId(0); n];
    let mut new_insts = Vec::with_capacity(n);
    for i in 0..n {
        if !live[i] {
            stats.dead_insts_removed += 1;
            continue;
        }
        let new_id = ValueId(new_insts.len());
        remap[i] = new_id;
        let remapped = match func.insts[i] {
            SsaOp::Param(p) => SsaOp::Param(p),
            SsaOp::Const(v) => SsaOp::Const(v),
            SsaOp::Add(a, b) => SsaOp::Add(remap[a.0], remap[b.0]),
            SsaOp::Sub(a, b) => SsaOp::Sub(remap[a.0], remap[b.0]),
            SsaOp::Mul(a, b) => SsaOp::Mul(remap[a.0], remap[b.0]),
            SsaOp::Div(a, b) => SsaOp::Div(remap[a.0], remap[b.0]),
            SsaOp::Fma(a, b, c) => SsaOp::Fma(remap[a.0], remap[b.0], remap[c.0]),
            SsaOp::Min(a, b) => SsaOp::Min(remap[a.0], remap[b.0]),
            SsaOp::Max(a, b) => SsaOp::Max(remap[a.0], remap[b.0]),
            SsaOp::Abs(a) => SsaOp::Abs(remap[a.0]),
            SsaOp::Sqrt(a) => SsaOp::Sqrt(remap[a.0]),
            SsaOp::Neg(a) => SsaOp::Neg(remap[a.0]),
            SsaOp::IterAffine { count, init, scale, bias } => SsaOp::IterAffine {
                count,
                init: remap[init.0],
                scale,
                bias,
            },
        };
        new_insts.push(remapped);
    }

    func.return_val = remap[func.return_val.0];
    func.insts = new_insts;
    stats
}

fn gate_qubits(g: QuantumGate) -> (usize, Option<usize>) {
    match g {
        QuantumGate::H(q)
        | QuantumGate::X(q)
        | QuantumGate::Y(q)
        | QuantumGate::Z(q)
        | QuantumGate::S(q)
        | QuantumGate::Sdg(q)
        | QuantumGate::T(q)
        | QuantumGate::Rx(q, _)
        | QuantumGate::Ry(q, _)
        | QuantumGate::Rz(q, _) => (q, None),
        QuantumGate::Cnot(a, b) | QuantumGate::Cz(a, b) => (a, Some(b)),
    }
}

fn shares_qubit(g1: QuantumGate, g2: QuantumGate) -> bool {
    let (a1, b1) = gate_qubits(g1);
    let (a2, b2) = gate_qubits(g2);
    a1 == a2 || Some(a1) == b2 || b1 == Some(a2) || (b1.is_some() && b1 == b2)
}

/// Quantum gate fusion & algebraic cancellation pass.
/// Returns the number of gates eliminated/fused.
pub fn optimize_quantum_circuit(gates: &mut Vec<QuantumGate>) -> usize {
    let orig_len = gates.len();
    loop {
        let mut changed = false;
        let mut i = 0;
        while i < gates.len() {
            // Check 3-gate conjugation identities (H-Z-H -> X, H-X-H -> Z) even across commuting disjoint-qubit gates
            if let QuantumGate::H(q1) = gates[i] {
                let mut mid = i + 1;
                while mid < gates.len() && !shares_qubit(gates[i], gates[mid]) {
                    mid += 1;
                }
                if mid < gates.len() {
                    let conj_target = match gates[mid] {
                        QuantumGate::Z(q2) if q2 == q1 => Some(QuantumGate::X(q1)),
                        QuantumGate::X(q2) if q2 == q1 => Some(QuantumGate::Z(q1)),
                        _ => None,
                    };
                    if let Some(rep) = conj_target {
                        let mut end = mid + 1;
                        while end < gates.len() && !shares_qubit(gates[i], gates[end]) {
                            end += 1;
                        }
                        if end < gates.len() && matches!(gates[end], QuantumGate::H(q3) if q3 == q1) {
                            gates.remove(end);
                            gates[mid] = rep;
                            gates.remove(i);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Look ahead past commuting disjoint-qubit gates to find next gate touching same qubit(s)
            let mut j = i + 1;
            while j < gates.len() && !shares_qubit(gates[i], gates[j]) {
                j += 1;
            }
            if j < gates.len() {
                let fused = match (gates[i], gates[j]) {
                    (QuantumGate::H(a), QuantumGate::H(b)) if a == b => Some(None),
                    (QuantumGate::X(a), QuantumGate::X(b)) if a == b => Some(None),
                    (QuantumGate::Y(a), QuantumGate::Y(b)) if a == b => Some(None),
                    (QuantumGate::Z(a), QuantumGate::Z(b)) if a == b => Some(None),
                    (QuantumGate::T(a), QuantumGate::T(b)) if a == b => Some(Some(QuantumGate::S(a))),
                    (QuantumGate::S(a), QuantumGate::S(b)) if a == b => Some(Some(QuantumGate::Z(a))),
                    (QuantumGate::Sdg(a), QuantumGate::Sdg(b)) if a == b => Some(Some(QuantumGate::Z(a))),
                    (QuantumGate::S(a), QuantumGate::Z(b))
                    | (QuantumGate::Z(a), QuantumGate::S(b))
                        if a == b =>
                    {
                        Some(Some(QuantumGate::Sdg(a)))
                    }
                    (QuantumGate::Sdg(a), QuantumGate::Z(b))
                    | (QuantumGate::Z(a), QuantumGate::Sdg(b))
                        if a == b =>
                    {
                        Some(Some(QuantumGate::S(a)))
                    }
                    (QuantumGate::S(a), QuantumGate::Sdg(b))
                    | (QuantumGate::Sdg(a), QuantumGate::S(b))
                        if a == b =>
                    {
                        Some(None)
                    }
                    (QuantumGate::Cnot(a1, b1), QuantumGate::Cnot(a2, b2))
                        if a1 == a2 && b1 == b2 =>
                    {
                        Some(None)
                    }
                    (QuantumGate::Cz(a1, b1), QuantumGate::Cz(a2, b2))
                        if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
                    {
                        Some(None)
                    }
                    // Preserve exact global phase: R(theta + 4*pi) = +R(theta), whereas R(2*pi) = -I.
                    (QuantumGate::Rz(a, t1), QuantumGate::Rz(b, t2)) if a == b => {
                        let period = 2.0 * std::f64::consts::TAU;
                        let sum = (t1 + t2).rem_euclid(period);
                        if sum.abs() < 1e-12 || (period - sum).abs() < 1e-12 {
                            Some(None)
                        } else {
                            Some(Some(QuantumGate::Rz(a, sum)))
                        }
                    }
                    (QuantumGate::Rx(a, t1), QuantumGate::Rx(b, t2)) if a == b => {
                        let period = 2.0 * std::f64::consts::TAU;
                        let sum = (t1 + t2).rem_euclid(period);
                        if sum.abs() < 1e-12 || (period - sum).abs() < 1e-12 {
                            Some(None)
                        } else {
                            Some(Some(QuantumGate::Rx(a, sum)))
                        }
                    }
                    (QuantumGate::Ry(a, t1), QuantumGate::Ry(b, t2)) if a == b => {
                        let period = 2.0 * std::f64::consts::TAU;
                        let sum = (t1 + t2).rem_euclid(period);
                        if sum.abs() < 1e-12 || (period - sum).abs() < 1e-12 {
                            Some(None)
                        } else {
                            Some(Some(QuantumGate::Ry(a, sum)))
                        }
                    }
                    _ => None,
                };
                if let Some(replacement) = fused {
                    gates.remove(j);
                    match replacement {
                        None => {
                            gates.remove(i);
                        }
                        Some(new_gate) => {
                            gates[i] = new_gate;
                        }
                    }
                    changed = true;
                    continue;
                }
            }
            i += 1;
        }
        if !changed {
            break;
        }
    }
    orig_len.saturating_sub(gates.len())
}
