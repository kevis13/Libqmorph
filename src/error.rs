use std::fmt;

pub const QM_OK: i32 = 0;
pub const QM_ERR_NULL_PTR: i32 = -1;
pub const QM_ERR_INVALID_ARG: i32 = -2;
pub const QM_ERR_OUT_OF_MEMORY: i32 = -3;
pub const QM_ERR_JIT_REJECTED: i32 = -4;
pub const QM_ERR_NUMERIC_INSTABILITY: i32 = -5;
pub const QM_ERR_OPERATOR_REJECTED: i32 = -6;
pub const QM_ERR_MESH_INVALID: i32 = -7;
pub const QM_ERR_IO: i32 = -8;
pub const QM_ERR_NOT_AVAILABLE: i32 = -9;
pub const QM_ERR_INTERNAL_PANIC: i32 = -99;

#[derive(Debug, Clone, PartialEq)]
pub enum QmorphError {
    NullPointer(&'static str),
    InvalidArgument(String),
    OutOfMemory { requested: usize, budget: usize },
    JitRejected(String),
    NumericInstability(String),
    OperatorRejected(String),
    MeshInvalid(String),
    Io(String),
    NotAvailable(String),
}

impl QmorphError {
    pub fn code(&self) -> i32 {
        match self {
            QmorphError::NullPointer(_) => QM_ERR_NULL_PTR,
            QmorphError::InvalidArgument(_) => QM_ERR_INVALID_ARG,
            QmorphError::OutOfMemory { .. } => QM_ERR_OUT_OF_MEMORY,
            QmorphError::JitRejected(_) => QM_ERR_JIT_REJECTED,
            QmorphError::NumericInstability(_) => QM_ERR_NUMERIC_INSTABILITY,
            QmorphError::OperatorRejected(_) => QM_ERR_OPERATOR_REJECTED,
            QmorphError::MeshInvalid(_) => QM_ERR_MESH_INVALID,
            QmorphError::Io(_) => QM_ERR_IO,
            QmorphError::NotAvailable(_) => QM_ERR_NOT_AVAILABLE,
        }
    }
}

impl fmt::Display for QmorphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QmorphError::NullPointer(name) => write!(f, "null pointer argument: {}", name),
            QmorphError::InvalidArgument(msg) => write!(f, "invalid argument: {}", msg),
            QmorphError::OutOfMemory { requested, budget } => {
                write!(f, "memory budget exceeded: requested {} bytes, budget {} bytes", requested, budget)
            }
            QmorphError::JitRejected(msg) => write!(f, "JIT validation rejected: {}", msg),
            QmorphError::NumericInstability(msg) => write!(f, "numerical instability: {}", msg),
            QmorphError::OperatorRejected(msg) => write!(f, "operator proposal rejected: {}", msg),
            QmorphError::MeshInvalid(msg) => write!(f, "mesh validation failed: {}", msg),
            QmorphError::Io(msg) => write!(f, "I/O error: {}", msg),
            QmorphError::NotAvailable(msg) => write!(f, "feature unavailable: {}", msg),
        }
    }
}

impl std::error::Error for QmorphError {}

impl From<std::io::Error> for QmorphError {
    fn from(e: std::io::Error) -> Self {
        QmorphError::Io(e.to_string())
    }
}

pub type QResult<T> = Result<T, QmorphError>;
