pub mod cache;
pub mod codegen_arm64;
pub mod codegen_x86_64;
pub mod dsl;
pub mod exec_mem;
pub mod interpreter;
pub mod ir;
pub mod opt;
pub mod verifier;

pub use cache::{CompiledKernel, JitEngine};
pub use dsl::{parse_dsl, ProgramAst};
pub use interpreter::Interpreter;
pub use ir::{SsaFunction, SsaOp, ValueId};
pub use opt::{optimize_quantum_circuit, optimize_ssa, OptStats};
pub use verifier::{verify_machine_code, verify_patch_bounds, verify_ssa, TargetArch};
