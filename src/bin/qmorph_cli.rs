//! Headless native CLI for libqmorph: simulation stepping, capability probe,
//! telemetry trace generation (for Needle 3 training), state persistence, and mesh export.

use qmorph::engine::{EngineConfig, QmorphEngine};
use qmorph::platform::HardwareCapabilities;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("info");

    match cmd {
        "info" => {
            let caps = HardwareCapabilities::detect();
            println!("{}", serde_json::to_string_pretty(&caps).unwrap());
        }
        "run" => {
            let mut cfg = EngineConfig::default();
            let mut ticks = 50u32;
            let mut export_glb_path: Option<PathBuf> = None;
            let mut export_trace_path: Option<PathBuf> = None;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--ticks" if i + 1 < args.len() => {
                        ticks = args[i + 1].parse().unwrap_or(50);
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        cfg.seed = args[i + 1].parse().unwrap_or(cfg.seed);
                        i += 2;
                    }
                    "--grid" if i + 1 < args.len() => {
                        let g: usize = args[i + 1].parse().unwrap_or(12);
                        cfg.grid_nx = g;
                        cfg.grid_ny = g;
                        cfg.grid_nz = g;
                        i += 2;
                    }
                    "--pop" if i + 1 < args.len() => {
                        cfg.initial_population = args[i + 1].parse().unwrap_or(64);
                        i += 2;
                    }
                    "--operator-interval" if i + 1 < args.len() => {
                        cfg.operator_interval = args[i + 1].parse().unwrap_or(0);
                        i += 2;
                    }
                    "--needle-lib" if i + 1 < args.len() => {
                        cfg.needle_lib_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--needle-cact" if i + 1 < args.len() => {
                        cfg.needle_cact_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--export-glb" if i + 1 < args.len() => {
                        export_glb_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--trace-jsonl" if i + 1 < args.len() => {
                        export_trace_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    _ => i += 1,
                }
            }

            let mut eng = QmorphEngine::new(cfg).expect("engine init failed");
            let t0 = Instant::now();
            let mut trace_lines = Vec::new();

            for _ in 0..ticks {
                let tel = eng.step(1).expect("step failed");
                if export_trace_path.is_some() {
                    trace_lines.push(serde_json::to_string(&tel).unwrap());
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Completed {} ticks in {:.2} ms ({:.2} ms/tick)",
                ticks,
                elapsed_ms,
                elapsed_ms / (ticks.max(1) as f64)
            );
            println!("{}", serde_json::to_string_pretty(&eng.telemetry).unwrap());

            if let Some(p) = export_trace_path {
                std::fs::write(&p, trace_lines.join("\n") + "\n").expect("trace write failed");
            }
            if let Some(p) = export_glb_path {
                let (bytes, rep) = eng.export_mesh_bytes(20, 0).expect("mesh export failed");
                std::fs::write(&p, &bytes).expect("glb write failed");
                println!(
                    "Exported GLB ({} bytes, {} verts, {} tris, watertight={})",
                    bytes.len(),
                    rep.vertex_count,
                    rep.triangle_count,
                    rep.is_watertight
                );
            }
        }
        other => {
            eprintln!("Unknown command '{}'. Usage: qmorph_cli [info | run --ticks N --seed S ...]", other);
            std::process::exit(2);
        }
    }
}
