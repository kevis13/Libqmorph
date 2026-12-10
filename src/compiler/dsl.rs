//! Compact DSL lexer and recursive-descent parser for simulation kernels and quantum circuits.
//! Enforces strict token and recursion limits for fuzzing and untrusted-input safety.

use crate::error::{QResult, QmorphError};
use crate::quantum::QuantumGate;

pub const MAX_TOKENS: usize = 4096;
pub const MAX_RECURSION_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Fn,
    Let,
    Return,
    Circuit,
    Repeat,
    Ident(String),
    Number(f64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semicolon,
    Eq,
    Plus,
    Minus,
    Star,
    Slash,
    Eof,
}

pub fn tokenize(src: &str) -> QResult<Vec<Token>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        if tokens.len() >= MAX_TOKENS {
            return Err(QmorphError::JitRejected(format!(
                "DSL token count exceeded maximum {}",
                MAX_TOKENS
            )));
        }
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment //
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => { tokens.push(Token::LParen); i += 1; }
            b')' => { tokens.push(Token::RParen); i += 1; }
            b'{' => { tokens.push(Token::LBrace); i += 1; }
            b'}' => { tokens.push(Token::RBrace); i += 1; }
            b',' => { tokens.push(Token::Comma); i += 1; }
            b';' => { tokens.push(Token::Semicolon); i += 1; }
            b'=' => { tokens.push(Token::Eq); i += 1; }
            b'+' => { tokens.push(Token::Plus); i += 1; }
            b'-' => { tokens.push(Token::Minus); i += 1; }
            b'*' => { tokens.push(Token::Star); i += 1; }
            b'/' => { tokens.push(Token::Slash); i += 1; }
            c if c.is_ascii_digit() || c == b'.' => {
                let start = i;
                let mut seen_dot = c == b'.';
                i += 1;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch.is_ascii_digit() {
                        i += 1;
                    } else if ch == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else if ch == b'e' || ch == b'E' {
                        i += 1;
                        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                let s = &src[start..i];
                let val: f64 = s.parse().map_err(|_| {
                    QmorphError::JitRejected(format!("invalid numeric literal '{}'", s))
                })?;
                if !val.is_finite() {
                    return Err(QmorphError::JitRejected(format!(
                        "non-finite numeric literal '{}'",
                        s
                    )));
                }
                tokens.push(Token::Number(val));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &src[start..i];
                let tok = match word {
                    "fn" => Token::Fn,
                    "let" => Token::Let,
                    "return" => Token::Return,
                    "circuit" => Token::Circuit,
                    "repeat" => Token::Repeat,
                    _ => Token::Ident(word.to_string()),
                };
                tokens.push(tok);
            }
            other => {
                return Err(QmorphError::JitRejected(format!(
                    "unexpected character '{}' at byte {}",
                    other as char, i
                )));
            }
        }
    }
    tokens.push(Token::Eof);
    Ok(tokens)
}

#[derive(Debug, Clone)]
pub enum Expr {
    Number(f64),
    Var(String),
    Unary { op: UnaryOp, expr: Box<Expr> },
    Binary { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Call { name: String, args: Vec<Expr> },
    Repeat { count: u32, init: Box<Expr>, scale: f64, bias: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let { name: String, expr: Expr },
    Return(Expr),
}

#[derive(Debug, Clone)]
pub struct FnAst {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub enum ProgramAst {
    Kernel(FnAst),
    Circuit(Vec<QuantumGate>),
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::Eof)
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &Token) -> QResult<()> {
        let got = self.bump();
        if &got == expected {
            Ok(())
        } else {
            Err(QmorphError::JitRejected(format!(
                "expected {:?}, got {:?}",
                expected, got
            )))
        }
    }

    fn parse_program(&mut self) -> QResult<ProgramAst> {
        match self.peek() {
            Token::Fn => Ok(ProgramAst::Kernel(self.parse_fn()?)),
            Token::Circuit => Ok(ProgramAst::Circuit(self.parse_circuit()?)),
            other => Err(QmorphError::JitRejected(format!(
                "program must start with 'fn' or 'circuit', got {:?}",
                other
            ))),
        }
    }

    fn parse_fn(&mut self) -> QResult<FnAst> {
        self.expect(&Token::Fn)?;
        let name = match self.bump() {
            Token::Ident(s) => s,
            other => {
                return Err(QmorphError::JitRejected(format!(
                    "expected function name, got {:?}",
                    other
                )))
            }
        };
        self.expect(&Token::LParen)?;
        let mut params = Vec::new();
        if self.peek() != &Token::RParen {
            loop {
                match self.bump() {
                    Token::Ident(p) => params.push(p),
                    other => {
                        return Err(QmorphError::JitRejected(format!(
                            "expected parameter name, got {:?}",
                            other
                        )))
                    }
                }
                if self.peek() == &Token::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&Token::RParen)?;
        if params.len() > 4 {
            return Err(QmorphError::JitRejected(
                "kernel functions accept at most 4 f64 parameters".into(),
            ));
        }
        self.expect(&Token::LBrace)?;
        let mut body = Vec::new();
        while self.peek() != &Token::RBrace && self.peek() != &Token::Eof {
            match self.peek() {
                Token::Let => {
                    self.bump();
                    let vname = match self.bump() {
                        Token::Ident(s) => s,
                        other => {
                            return Err(QmorphError::JitRejected(format!(
                                "expected identifier after 'let', got {:?}",
                                other
                            )))
                        }
                    };
                    self.expect(&Token::Eq)?;
                    let expr = self.parse_expr()?;
                    self.expect(&Token::Semicolon)?;
                    body.push(Stmt::Let { name: vname, expr });
                }
                Token::Return => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    self.expect(&Token::Semicolon)?;
                    body.push(Stmt::Return(expr));
                }
                other => {
                    return Err(QmorphError::JitRejected(format!(
                        "unexpected token in function body: {:?}",
                        other
                    )))
                }
            }
        }
        self.expect(&Token::RBrace)?;
        Ok(FnAst { name, params, body })
    }

    fn parse_expr(&mut self) -> QResult<Expr> {
        self.depth += 1;
        if self.depth > MAX_RECURSION_DEPTH {
            return Err(QmorphError::JitRejected(
                "expression recursion depth limit exceeded".into(),
            ));
        }
        let res = self.parse_additive();
        self.depth -= 1;
        res
    }

    fn parse_additive(&mut self) -> QResult<Expr> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            match self.peek() {
                Token::Plus => {
                    self.bump();
                    let rhs = self.parse_multiplicative()?;
                    lhs = Expr::Binary {
                        op: BinOp::Add,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                Token::Minus => {
                    self.bump();
                    let rhs = self.parse_multiplicative()?;
                    lhs = Expr::Binary {
                        op: BinOp::Sub,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self) -> QResult<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Token::Star => {
                    self.bump();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::Binary {
                        op: BinOp::Mul,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                Token::Slash => {
                    self.bump();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::Binary {
                        op: BinOp::Div,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> QResult<Expr> {
        if self.peek() == &Token::Minus {
            self.bump();
            let e = self.parse_unary()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(e),
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> QResult<Expr> {
        match self.bump() {
            Token::Number(v) => Ok(Expr::Number(v)),
            Token::Repeat => {
                // repeat(count, init_expr, scale_const, bias_const)
                self.expect(&Token::LParen)?;
                let count = match self.bump() {
                    Token::Number(n) if n >= 1.0 && n <= 65536.0 && n.fract() == 0.0 => n as u32,
                    other => {
                        return Err(QmorphError::JitRejected(format!(
                            "repeat count must be integer in [1..65536], got {:?}",
                            other
                        )))
                    }
                };
                self.expect(&Token::Comma)?;
                let init = self.parse_expr()?;
                self.expect(&Token::Comma)?;
                let scale = self.parse_signed_number()?;
                self.expect(&Token::Comma)?;
                let bias = self.parse_signed_number()?;
                self.expect(&Token::RParen)?;
                Ok(Expr::Repeat {
                    count,
                    init: Box::new(init),
                    scale,
                    bias,
                })
            }
            Token::Ident(name) => {
                if self.peek() == &Token::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    if self.peek() != &Token::RParen {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek() == &Token::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Token::RParen)?;
                    Ok(Expr::Call { name, args })
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Token::LParen => {
                let e = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(e)
            }
            other => Err(QmorphError::JitRejected(format!(
                "unexpected token in expression: {:?}",
                other
            ))),
        }
    }

    fn parse_signed_number(&mut self) -> QResult<f64> {
        let sign = if self.peek() == &Token::Minus {
            self.bump();
            -1.0
        } else {
            1.0
        };
        match self.bump() {
            Token::Number(n) => Ok(sign * n),
            other => Err(QmorphError::JitRejected(format!(
                "expected numeric literal, got {:?}",
                other
            ))),
        }
    }

    fn parse_usize(&mut self) -> QResult<usize> {
        match self.bump() {
            Token::Number(n) if n >= 0.0 && n <= 2048.0 && n.fract() == 0.0 => Ok(n as usize),
            other => Err(QmorphError::JitRejected(format!(
                "expected non-negative qubit index, got {:?}",
                other
            ))),
        }
    }

    fn parse_circuit(&mut self) -> QResult<Vec<QuantumGate>> {
        self.expect(&Token::Circuit)?;
        self.expect(&Token::LBrace)?;
        let mut gates = Vec::new();
        while self.peek() != &Token::RBrace && self.peek() != &Token::Eof {
            let name = match self.bump() {
                Token::Ident(s) => s.to_ascii_lowercase(),
                other => {
                    return Err(QmorphError::JitRejected(format!(
                        "expected gate name, got {:?}",
                        other
                    )))
                }
            };
            let gate = match name.as_str() {
                "h" => QuantumGate::H(self.parse_usize()?),
                "x" => QuantumGate::X(self.parse_usize()?),
                "y" => QuantumGate::Y(self.parse_usize()?),
                "z" => QuantumGate::Z(self.parse_usize()?),
                "s" => QuantumGate::S(self.parse_usize()?),
                "sdg" => QuantumGate::Sdg(self.parse_usize()?),
                "t" => QuantumGate::T(self.parse_usize()?),
                "rx" => {
                    let q = self.parse_usize()?;
                    self.expect(&Token::Comma)?;
                    let theta = self.parse_signed_number()?;
                    QuantumGate::Rx(q, theta)
                }
                "ry" => {
                    let q = self.parse_usize()?;
                    self.expect(&Token::Comma)?;
                    let theta = self.parse_signed_number()?;
                    QuantumGate::Ry(q, theta)
                }
                "rz" => {
                    let q = self.parse_usize()?;
                    self.expect(&Token::Comma)?;
                    let theta = self.parse_signed_number()?;
                    QuantumGate::Rz(q, theta)
                }
                "cnot" | "cx" => {
                    let a = self.parse_usize()?;
                    self.expect(&Token::Comma)?;
                    let b = self.parse_usize()?;
                    QuantumGate::Cnot(a, b)
                }
                "cz" => {
                    let a = self.parse_usize()?;
                    self.expect(&Token::Comma)?;
                    let b = self.parse_usize()?;
                    QuantumGate::Cz(a, b)
                }
                other => {
                    return Err(QmorphError::JitRejected(format!(
                        "disallowed or unknown quantum gate '{}'",
                        other
                    )))
                }
            };
            self.expect(&Token::Semicolon)?;
            gates.push(gate);
        }
        self.expect(&Token::RBrace)?;
        Ok(gates)
    }
}

pub fn parse_dsl(src: &str) -> QResult<ProgramAst> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens);
    let ast = parser.parse_program()?;
    if parser.peek() != &Token::Eof {
        return Err(QmorphError::JitRejected(format!(
            "trailing tokens after program: {:?}",
            parser.peek()
        )));
    }
    Ok(ast)
}
