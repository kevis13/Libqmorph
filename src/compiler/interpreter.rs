//! Deterministic reference SSA interpreter with zero-allocation stack evaluation for functions
//! up to 256 SSA instructions.

use crate::compiler::ir::{SsaFunction, SsaOp};

pub struct Interpreter;

impl Interpreter {
    #[inline]
    pub fn eval(func: &SsaFunction, args: [f64; 4]) -> f64 {
        let len = func.insts.len();
        if len <= 256 {
            let mut vals = [0.0f64; 256];
            eval_into(func, args, &mut vals[..len])
        } else {
            let mut vals = vec![0.0f64; len];
            eval_into(func, args, &mut vals)
        }
    }

    pub fn eval_batch(func: &SsaFunction, input: &[f64], output: &mut [f64], extra: [f64; 3]) {
        let n = input.len().min(output.len());
        let len = func.insts.len();
        if len <= 256 {
            let mut vals = [0.0f64; 256];
            for i in 0..n {
                output[i] = eval_into(func, [input[i], extra[0], extra[1], extra[2]], &mut vals[..len]);
            }
        } else {
            let mut vals = vec![0.0f64; len];
            for i in 0..n {
                output[i] = eval_into(func, [input[i], extra[0], extra[1], extra[2]], &mut vals);
            }
        }
    }
}

#[inline]
fn eval_into(func: &SsaFunction, args: [f64; 4], vals: &mut [f64]) -> f64 {
    for (i, op) in func.insts.iter().enumerate() {
        vals[i] = match *op {
            SsaOp::Param(p) => args[p as usize],
            SsaOp::Const(v) => v,
            SsaOp::Add(a, b) => vals[a.0] + vals[b.0],
            SsaOp::Sub(a, b) => vals[a.0] - vals[b.0],
            SsaOp::Mul(a, b) => vals[a.0] * vals[b.0],
            SsaOp::Div(a, b) => vals[a.0] / vals[b.0],
            SsaOp::Fma(a, b, c) => vals[a.0].mul_add(vals[b.0], vals[c.0]),
            SsaOp::Min(a, b) => vals[a.0].min(vals[b.0]),
            SsaOp::Max(a, b) => vals[a.0].max(vals[b.0]),
            SsaOp::Abs(a) => vals[a.0].abs(),
            SsaOp::Sqrt(a) => vals[a.0].sqrt(),
            SsaOp::Neg(a) => -vals[a.0],
            SsaOp::IterAffine {
                count,
                init,
                scale,
                bias,
            } => {
                let mut acc = vals[init.0];
                for _ in 0..count {
                    acc = acc.mul_add(scale, bias);
                }
                acc
            }
        };
    }
    vals[func.return_val.0]
}
