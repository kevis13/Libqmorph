//! Typed Static Single Assignment (SSA) Intermediate Representation and AST lowering.

use crate::compiler::dsl::{BinOp, Expr, FnAst, Stmt, UnaryOp};
use crate::error::{QResult, QmorphError};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub usize);

#[derive(Debug, Clone, PartialEq)]
pub enum SsaOp {
    Param(u8),
    Const(f64),
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Div(ValueId, ValueId),
    /// Fused multiply-add: a * b + c
    Fma(ValueId, ValueId, ValueId),
    Min(ValueId, ValueId),
    Max(ValueId, ValueId),
    Abs(ValueId),
    Sqrt(ValueId),
    Neg(ValueId),
    /// Bounded counted affine recurrence: acc = init; for _ in 0..count { acc = acc * scale + bias; }
    IterAffine {
        count: u32,
        init: ValueId,
        scale: f64,
        bias: f64,
    },
}

#[derive(Debug, Clone)]
pub struct SsaFunction {
    pub name: String,
    pub num_params: u8,
    pub insts: Vec<SsaOp>,
    pub return_val: ValueId,
}

impl SsaFunction {
    pub fn lower_from_ast(ast: &FnAst) -> QResult<Self> {
        let mut insts = Vec::new();
        let mut env: HashMap<String, ValueId> = HashMap::new();

        for (idx, p) in ast.params.iter().enumerate() {
            let id = ValueId(insts.len());
            insts.push(SsaOp::Param(idx as u8));
            env.insert(p.clone(), id);
        }

        let mut return_val = None;
        for stmt in &ast.body {
            match stmt {
                Stmt::Let { name, expr } => {
                    let v = lower_expr(expr, &env, &mut insts)?;
                    env.insert(name.clone(), v);
                }
                Stmt::Return(expr) => {
                    let v = lower_expr(expr, &env, &mut insts)?;
                    return_val = Some(v);
                    break;
                }
            }
        }

        let ret = return_val.ok_or_else(|| {
            QmorphError::JitRejected(format!("function '{}' missing return statement", ast.name))
        })?;

        Ok(Self {
            name: ast.name.clone(),
            num_params: ast.params.len() as u8,
            insts,
            return_val: ret,
        })
    }

    pub fn hash_ir(&self) -> u64 {
        // Deterministic FNV-1a 64-bit hash of the SSA IR
        let mut h = 0xcbf29ce484222325u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&mut h, self.name.as_bytes());
        mix(&mut h, &[self.num_params]);
        mix(&mut h, &self.return_val.0.to_le_bytes());
        for inst in &self.insts {
            match *inst {
                SsaOp::Param(p) => { mix(&mut h, &[1, p]); }
                SsaOp::Const(v) => { mix(&mut h, &[2]); mix(&mut h, &v.to_bits().to_le_bytes()); }
                SsaOp::Add(a, b) => { mix(&mut h, &[3]); mix(&mut h, &a.0.to_le_bytes()); mix(&mut h, &b.0.to_le_bytes()); }
                SsaOp::Sub(a, b) => { mix(&mut h, &[4]); mix(&mut h, &a.0.to_le_bytes()); mix(&mut h, &b.0.to_le_bytes()); }
                SsaOp::Mul(a, b) => { mix(&mut h, &[5]); mix(&mut h, &a.0.to_le_bytes()); mix(&mut h, &b.0.to_le_bytes()); }
                SsaOp::Div(a, b) => { mix(&mut h, &[6]); mix(&mut h, &a.0.to_le_bytes()); mix(&mut h, &b.0.to_le_bytes()); }
                SsaOp::Fma(a, b, c) => {
                    mix(&mut h, &[7]);
                    mix(&mut h, &a.0.to_le_bytes());
                    mix(&mut h, &b.0.to_le_bytes());
                    mix(&mut h, &c.0.to_le_bytes());
                }
                SsaOp::Min(a, b) => { mix(&mut h, &[8]); mix(&mut h, &a.0.to_le_bytes()); mix(&mut h, &b.0.to_le_bytes()); }
                SsaOp::Max(a, b) => { mix(&mut h, &[9]); mix(&mut h, &a.0.to_le_bytes()); mix(&mut h, &b.0.to_le_bytes()); }
                SsaOp::Abs(a) => { mix(&mut h, &[10]); mix(&mut h, &a.0.to_le_bytes()); }
                SsaOp::Sqrt(a) => { mix(&mut h, &[11]); mix(&mut h, &a.0.to_le_bytes()); }
                SsaOp::Neg(a) => { mix(&mut h, &[12]); mix(&mut h, &a.0.to_le_bytes()); }
                SsaOp::IterAffine { count, init, scale, bias } => {
                    mix(&mut h, &[13]);
                    mix(&mut h, &count.to_le_bytes());
                    mix(&mut h, &init.0.to_le_bytes());
                    mix(&mut h, &scale.to_bits().to_le_bytes());
                    mix(&mut h, &bias.to_bits().to_le_bytes());
                }
            }
        }
        h
    }
}

fn lower_expr(
    expr: &Expr,
    env: &HashMap<String, ValueId>,
    insts: &mut Vec<SsaOp>,
) -> QResult<ValueId> {
    let op = match expr {
        Expr::Number(v) => SsaOp::Const(*v),
        Expr::Var(name) => {
            return env.get(name).copied().ok_or_else(|| {
                QmorphError::JitRejected(format!("undefined variable '{}'", name))
            });
        }
        Expr::Unary { op: UnaryOp::Neg, expr } => {
            let v = lower_expr(expr, env, insts)?;
            SsaOp::Neg(v)
        }
        Expr::Binary { op, lhs, rhs } => {
            let l = lower_expr(lhs, env, insts)?;
            let r = lower_expr(rhs, env, insts)?;
            match op {
                BinOp::Add => SsaOp::Add(l, r),
                BinOp::Sub => SsaOp::Sub(l, r),
                BinOp::Mul => SsaOp::Mul(l, r),
                BinOp::Div => SsaOp::Div(l, r),
            }
        }
        Expr::Call { name, args } => match name.as_str() {
            "abs" if args.len() == 1 => SsaOp::Abs(lower_expr(&args[0], env, insts)?),
            "sqrt" if args.len() == 1 => SsaOp::Sqrt(lower_expr(&args[0], env, insts)?),
            "min" if args.len() == 2 => {
                let a = lower_expr(&args[0], env, insts)?;
                let b = lower_expr(&args[1], env, insts)?;
                SsaOp::Min(a, b)
            }
            "max" if args.len() == 2 => {
                let a = lower_expr(&args[0], env, insts)?;
                let b = lower_expr(&args[1], env, insts)?;
                SsaOp::Max(a, b)
            }
            "fma" if args.len() == 3 => {
                let a = lower_expr(&args[0], env, insts)?;
                let b = lower_expr(&args[1], env, insts)?;
                let c = lower_expr(&args[2], env, insts)?;
                SsaOp::Fma(a, b, c)
            }
            other => {
                return Err(QmorphError::JitRejected(format!(
                    "disallowed builtin call '{}' with {} args",
                    other,
                    args.len()
                )));
            }
        },
        Expr::Repeat { count, init, scale, bias } => {
            let iv = lower_expr(init, env, insts)?;
            SsaOp::IterAffine {
                count: *count,
                init: iv,
                scale: *scale,
                bias: *bias,
            }
        }
    };
    let id = ValueId(insts.len());
    insts.push(op);
    Ok(id)
}
