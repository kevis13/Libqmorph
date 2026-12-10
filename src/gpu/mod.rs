//! Real Headless Vulkan GPU Compute Backend for `libqmorph` via `wgpu` (Vulkan + WGSL).
//!
//! Strictly headless compute-only (zero windowing, zero surface, zero GUI).
//! Automatically selects the highest-performance Vulkan adapter (e.g., discrete NVIDIA GPU),
//! runs a live numerical self-test dispatch on startup, and gracefully falls back to CPU
//! if no functional Vulkan compute device is available.

pub mod shaders;

use crate::error::{QResult, QmorphError};
use crate::geometry::{SdfPrimitive, SdfScene};
use crate::science::BoundaryCondition;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Instant;
use wgpu::util::DeviceExt;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_storage_buffer_binding_size: u32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GpuTiming {
    pub upload_us: f64,
    pub compute_us: f64,
    pub readback_us: f64,
    pub total_us: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DiffuseParams {
    nx: u32,
    ny: u32,
    nz: u32,
    bc_mode: u32,
    coeff: f32,
    dirichlet_val: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GsParams {
    nx: u32,
    ny: u32,
    nz: u32,
    _pad: u32,
    du_c: f32,
    dv_c: f32,
    feed: f32,
    fk: f32,
    sub_dt: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdvectParams {
    nx: u32,
    ny: u32,
    nz: u32,
    periodic: u32,
    dx: f32,
    dt: f32,
    _p0: f32,
    _p1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PbdParams {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    dt: f32,
    drag: f32,
    dom_x: f32,
    dom_y: f32,
    dom_z: f32,
    _p3: f32,
    _p4: f32,
    _p5: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct GpuParticleState {
    pub pos_r: [f32; 4],
    pub vel_im: [f32; 4],
    pub force: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FeynmanParams {
    num_paths: u32,
    num_qubits: u32,
    target_state: u32,
    num_gates: u32,
    norm_factor: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct GpuFeynmanGate {
    pub qubit: u32,
    pub partner: u32,
    /// 0 = Rz(angle), 1 = CZ(qubit, partner)
    pub kind: u32,
    pub angle: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SdfParams {
    dim: u32,
    num_prims: u32,
    _p0: u32,
    _p1: u32,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    step: f32,
    smooth_k: f32,
    _p2: f32,
    _p3: f32,
    _p4: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSdfPrimitive {
    p0: [f32; 4],
    p1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DcParams {
    res: u32,
    dim: u32,
    _p0: u32,
    _p1: u32,
}

pub struct GpuContext {
    pub info: GpuAdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    diffuse_pipeline: wgpu::ComputePipeline,
    gray_scott_pipeline: wgpu::ComputePipeline,
    fluid_advect_pipeline: wgpu::ComputePipeline,
    pbd_integrate_pipeline: wgpu::ComputePipeline,
    feynman_pipeline: wgpu::ComputePipeline,
    sdf_eval_pipeline: wgpu::ComputePipeline,
    dc_classify_pipeline: wgpu::ComputePipeline,
}

static GLOBAL_GPU: OnceLock<Option<GpuContext>> = OnceLock::new();

impl GpuContext {
    /// Returns the process-wide verified Vulkan compute context, initializing it once on demand.
    /// Returns `None` cleanly (without panicking) if Vulkan or a compute-capable GPU is absent.
    pub fn global() -> Option<&'static GpuContext> {
        GLOBAL_GPU
            .get_or_init(|| {
                std::panic::catch_unwind(Self::try_init)
                    .ok()
                    .and_then(|res| res.ok())
            })
            .as_ref()
    }

    /// Initialize a fresh headless Vulkan compute context and verify live compute execution.
    pub fn try_init() -> QResult<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| QmorphError::InvalidArgument("no Vulkan compute adapter found".into()))?;

        let raw_info = adapter.get_info();
        let limits = adapter.limits();

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("libqmorph_vulkan_compute"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(limits.clone()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| QmorphError::InvalidArgument(format!("Vulkan device init failed: {}", e)))?;

        let make_pipeline = |label: &str, src: &str| -> wgpu::ComputePipeline {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let ctx = Self {
            info: GpuAdapterInfo {
                name: raw_info.name,
                vendor: raw_info.vendor,
                device: raw_info.device,
                device_type: format!("{:?}", raw_info.device_type),
                backend: format!("{:?}", raw_info.backend),
                driver: raw_info.driver,
                driver_info: raw_info.driver_info,
                max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            },
            diffuse_pipeline: make_pipeline("diffuse_3d", shaders::DIFFUSE_3D_WGSL),
            gray_scott_pipeline: make_pipeline("gray_scott_3d", shaders::GRAY_SCOTT_3D_WGSL),
            fluid_advect_pipeline: make_pipeline("fluid_advect_3d", shaders::FLUID_ADVECT_3D_WGSL),
            pbd_integrate_pipeline: make_pipeline("pbd_integrate", shaders::PBD_INTEGRATE_WGSL),
            feynman_pipeline: make_pipeline("feynman_paths", shaders::FEYNMAN_PATHS_WGSL),
            sdf_eval_pipeline: make_pipeline("sdf_eval_3d", shaders::SDF_EVAL_3D_WGSL),
            dc_classify_pipeline: make_pipeline("dc_classify_3d", shaders::DC_CLASSIFY_3D_WGSL),
            device,
            queue,
        };

        // Live numerical self-test dispatch to verify real GPU execution before reporting enabled
        let mut test_grid = vec![0.0f32; 64];
        test_grid[(2 * 4 + 2) * 4 + 2] = 1.0;
        let (out, _) = ctx.diffuse_3d(
            &test_grid,
            4,
            4,
            4,
            0.1,
            1,
            BoundaryCondition::Neumann,
        )?;
        let center_after = out[(2 * 4 + 2) * 4 + 2];
        if (center_after - 0.4).abs() > 1e-4 {
            return Err(QmorphError::NumericInstability(format!(
                "Vulkan compute self-test mismatch: expected 0.4, got {}",
                center_after
            )));
        }

        Ok(ctx)
    }

    fn readback_buffer<T: Pod>(&self, src_buf: &wgpu::Buffer, count: usize) -> QResult<Vec<T>> {
        let byte_size = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_readback"),
            size: byte_size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_enc"),
            });
        encoder.copy_buffer_to_buffer(src_buf, 0, &staging, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| QmorphError::InvalidArgument("GPU readback channel closed".into()))?
            .map_err(|e| QmorphError::InvalidArgument(format!("GPU buffer map failed: {:?}", e)))?;

        let data = slice.get_mapped_range();
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// 1. Multi-step 3D scalar diffusion with on-GPU ping-pong (zero intermediate CPU copies).
    pub fn diffuse_3d(
        &self,
        initial: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        coeff: f32,
        steps: usize,
        bc: BoundaryCondition,
    ) -> QResult<(Vec<f32>, GpuTiming)> {
        let len = nx * ny * nz;
        if initial.len() != len || steps == 0 {
            return Err(QmorphError::InvalidArgument("diffuse_3d buffer/steps mismatch".into()));
        }
        let t0 = Instant::now();
        let (bc_mode, dirichlet_val) = match bc {
            BoundaryCondition::Neumann => (0u32, 0.0f32),
            BoundaryCondition::Dirichlet(v) => (1u32, v),
            BoundaryCondition::Periodic => (2u32, 0.0f32),
        };
        let params = DiffuseParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            bc_mode,
            coeff,
            dirichlet_val,
            _pad0: 0,
            _pad1: 0,
        };
        let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diffuse_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buf_a = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diffuse_a"),
            contents: bytemuck::cast_slice(initial),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let buf_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diffuse_b"),
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bgl = self.diffuse_pipeline.get_bind_group_layout(0);
        let bg_ab = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diffuse_ab"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
            ],
        });
        let bg_ba = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diffuse_ba"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_a.as_entire_binding() },
            ],
        });
        let t_upload = Instant::now();

        let wg_x = (nx as u32 + 7) / 8;
        let wg_y = (ny as u32 + 7) / 8;
        let wg_z = (nz as u32 + 3) / 4;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("diffuse_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diffuse_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.diffuse_pipeline);
            for s in 0..steps {
                pass.set_bind_group(0, if s % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let t_compute = Instant::now();

        let result_buf = if steps % 2 == 1 { &buf_b } else { &buf_a };
        let out = self.readback_buffer::<f32>(result_buf, len)?;
        let t_end = Instant::now();

        Ok((
            out,
            GpuTiming {
                upload_us: t_upload.duration_since(t0).as_secs_f64() * 1e6,
                compute_us: t_compute.duration_since(t_upload).as_secs_f64() * 1e6,
                readback_us: t_end.duration_since(t_compute).as_secs_f64() * 1e6,
                total_us: t_end.duration_since(t0).as_secs_f64() * 1e6,
            },
        ))
    }

    /// 2. Multi-step 3D Gray-Scott Reaction-Diffusion with on-GPU ping-pong.
    pub fn gray_scott_3d(
        &self,
        u_init: &[f32],
        v_init: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        du: f32,
        dv: f32,
        feed: f32,
        kill: f32,
        sub_dt: f32,
        steps: usize,
    ) -> QResult<(Vec<f32>, Vec<f32>, GpuTiming)> {
        let len = nx * ny * nz;
        if u_init.len() != len || v_init.len() != len || steps == 0 {
            return Err(QmorphError::InvalidArgument("gray_scott_3d buffer/steps mismatch".into()));
        }
        let t0 = Instant::now();
        let inv_dx2 = 1.0 / (dx * dx);
        let params = GsParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            _pad: 0,
            du_c: sub_dt * du * inv_dx2,
            dv_c: sub_dt * dv * inv_dx2,
            feed,
            fk: feed + kill,
            sub_dt,
            _p1: 0.0,
            _p2: 0.0,
            _p3: 0.0,
        };
        let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gs_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let u_a = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gs_ua"),
            contents: bytemuck::cast_slice(u_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let v_a = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gs_va"),
            contents: bytemuck::cast_slice(v_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let u_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs_ub"),
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let v_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs_vb"),
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bgl = self.gray_scott_pipeline.get_bind_group_layout(0);
        let bg_ab = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs_ab"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: u_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: v_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: u_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: v_b.as_entire_binding() },
            ],
        });
        let bg_ba = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs_ba"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: u_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: v_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: u_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: v_a.as_entire_binding() },
            ],
        });
        let t_upload = Instant::now();

        let wg_x = (nx as u32 + 7) / 8;
        let wg_y = (ny as u32 + 7) / 8;
        let wg_z = (nz as u32 + 3) / 4;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gs_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gs_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gray_scott_pipeline);
            for s in 0..steps {
                pass.set_bind_group(0, if s % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let t_compute = Instant::now();

        let (u_res, v_res) = if steps % 2 == 1 { (&u_b, &v_b) } else { (&u_a, &v_a) };
        let u_out = self.readback_buffer::<f32>(u_res, len)?;
        let v_out = self.readback_buffer::<f32>(v_res, len)?;
        let t_end = Instant::now();

        Ok((
            u_out,
            v_out,
            GpuTiming {
                upload_us: t_upload.duration_since(t0).as_secs_f64() * 1e6,
                compute_us: t_compute.duration_since(t_upload).as_secs_f64() * 1e6,
                readback_us: t_end.duration_since(t_compute).as_secs_f64() * 1e6,
                total_us: t_end.duration_since(t0).as_secs_f64() * 1e6,
            },
        ))
    }

    /// 3. 3D Semi-Lagrangian Fluid Velocity Advection.
    pub fn fluid_advect_3d(
        &self,
        ux: &[f32],
        uy: &[f32],
        uz: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        dt: f32,
        periodic: bool,
    ) -> QResult<(Vec<f32>, Vec<f32>, Vec<f32>, GpuTiming)> {
        let len = nx * ny * nz;
        if ux.len() != len || uy.len() != len || uz.len() != len {
            return Err(QmorphError::InvalidArgument("fluid_advect_3d buffer mismatch".into()));
        }
        let t0 = Instant::now();
        let params = AdvectParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            periodic: u32::from(periodic),
            dx,
            dt,
            _p0: 0.0,
            _p1: 0.0,
        };
        let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ux_in = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adv_uxi"),
            contents: bytemuck::cast_slice(ux),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uy_in = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adv_uyi"),
            contents: bytemuck::cast_slice(uy),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uz_in = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("adv_uzi"),
            contents: bytemuck::cast_slice(uz),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bytes = (len * 4) as u64;
        let ux_out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adv_uxo"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uy_out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adv_uyo"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uz_out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adv_uzo"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bgl = self.fluid_advect_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("adv_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ux_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: uy_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: uz_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ux_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: uy_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: uz_out.as_entire_binding() },
            ],
        });
        let t_upload = Instant::now();

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("adv_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("adv_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fluid_advect_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                (nx as u32 + 7) / 8,
                (ny as u32 + 7) / 8,
                (nz as u32 + 3) / 4,
            );
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let t_compute = Instant::now();

        let ox = self.readback_buffer::<f32>(&ux_out, len)?;
        let oy = self.readback_buffer::<f32>(&uy_out, len)?;
        let oz = self.readback_buffer::<f32>(&uz_out, len)?;
        let t_end = Instant::now();

        Ok((
            ox,
            oy,
            oz,
            GpuTiming {
                upload_us: t_upload.duration_since(t0).as_secs_f64() * 1e6,
                compute_us: t_compute.duration_since(t_upload).as_secs_f64() * 1e6,
                readback_us: t_end.duration_since(t_compute).as_secs_f64() * 1e6,
                total_us: t_end.duration_since(t0).as_secs_f64() * 1e6,
            },
        ))
    }

    /// 4. Parallel PBD Particle Integration (supports multi-substep execution on GPU).
    pub fn pbd_integrate(
        &self,
        particles: &[GpuParticleState],
        dt: f32,
        drag: f32,
        domain: [f32; 3],
        substeps: usize,
    ) -> QResult<(Vec<GpuParticleState>, GpuTiming)> {
        if particles.is_empty() || substeps == 0 {
            return Err(QmorphError::InvalidArgument("pbd_integrate empty input".into()));
        }
        let t0 = Instant::now();
        let params = PbdParams {
            count: particles.len() as u32,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            dt,
            drag,
            dom_x: domain[0],
            dom_y: domain[1],
            dom_z: domain[2],
            _p3: 0.0,
            _p4: 0.0,
            _p5: 0.0,
        };
        let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pbd_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let part_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pbd_particles"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bgl = self.pbd_integrate_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pbd_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: part_buf.as_entire_binding() },
            ],
        });
        let t_upload = Instant::now();

        let wg = (particles.len() as u32 + 255) / 256;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pbd_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pbd_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pbd_integrate_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            for _ in 0..substeps {
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let t_compute = Instant::now();

        let out = self.readback_buffer::<GpuParticleState>(&part_buf, particles.len())?;
        let t_end = Instant::now();
        Ok((
            out,
            GpuTiming {
                upload_us: t_upload.duration_since(t0).as_secs_f64() * 1e6,
                compute_us: t_compute.duration_since(t_upload).as_secs_f64() * 1e6,
                readback_us: t_end.duration_since(t_compute).as_secs_f64() * 1e6,
                total_us: t_end.duration_since(t0).as_secs_f64() * 1e6,
            },
        ))
    }

    /// 5. Parallel Independent Feynman Quantum Path-Integral Evaluation.
    /// Computes `<target_state | H^{\otimes n} U_{diag} H^{\otimes n} | 0..0>` across all `2^n` paths in parallel on GPU.
    pub fn feynman_iqp_amplitude(
        &self,
        num_qubits: u32,
        target_state: u32,
        gates: &[GpuFeynmanGate],
    ) -> QResult<([f64; 2], GpuTiming)> {
        if num_qubits == 0 || num_qubits > 22 {
            return Err(QmorphError::InvalidArgument(
                "feynman GPU num_qubits must be in 1..=22".into(),
            ));
        }
        let num_paths = 1u32 << num_qubits;
        let norm_factor = 1.0f32 / (num_paths as f32);
        let t0 = Instant::now();

        let params = FeynmanParams {
            num_paths,
            num_qubits,
            target_state,
            num_gates: gates.len() as u32,
            norm_factor,
            _p0: 0.0,
            _p1: 0.0,
            _p2: 0.0,
        };
        let fallback_gate = [GpuFeynmanGate {
            qubit: 0,
            partner: 0,
            kind: 0,
            angle: 0.0,
        }];
        let gate_slice = if gates.is_empty() {
            &fallback_gate[..]
        } else {
            gates
        };

        let param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("feyn_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let gate_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("feyn_gates"),
            contents: bytemuck::cast_slice(gate_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("feyn_out"),
            size: (num_paths as u64) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bgl = self.feynman_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("feyn_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gate_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });
        let t_upload = Instant::now();

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("feyn_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("feyn_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.feynman_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((num_paths + 255) / 256, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let t_compute = Instant::now();

        let amps = self.readback_buffer::<[f32; 2]>(&out_buf, num_paths as usize)?;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for a in amps {
            re += a[0] as f64;
            im += a[1] as f64;
        }
        let t_end = Instant::now();

        Ok((
            [re, im],
            GpuTiming {
                upload_us: t_upload.duration_since(t0).as_secs_f64() * 1e6,
                compute_us: t_compute.duration_since(t_upload).as_secs_f64() * 1e6,
                readback_us: t_end.duration_since(t_compute).as_secs_f64() * 1e6,
                total_us: t_end.duration_since(t0).as_secs_f64() * 1e6,
            },
        ))
    }

    /// 6 & 7. Parallel 3D Smooth-Min SDF Evaluation + Dual Contouring Stage-1 Cell Classification.
    /// Runs both shaders back-to-back in one GPU command buffer without intermediate CPU readback!
    pub fn sdf_and_dc_classify_3d(
        &self,
        scene: &SdfScene,
        origin: [f32; 3],
        step: f32,
        res: usize,
    ) -> QResult<(Vec<f32>, Vec<u32>, GpuTiming)> {
        if res < 4 || res > 128 {
            return Err(QmorphError::InvalidArgument("GPU DC resolution must be in 4..=128".into()));
        }
        let dim = res + 1;
        let num_corners = dim * dim * dim;
        let num_cells = res * res * res;
        let t0 = Instant::now();

        let gpu_prims: Vec<GpuSdfPrimitive> = scene
            .primitives
            .iter()
            .map(|p| match *p {
                SdfPrimitive::Sphere { center, radius } => GpuSdfPrimitive {
                    p0: [center[0], center[1], center[2], 0.0],
                    p1: [0.0, 0.0, 0.0, radius],
                },
                SdfPrimitive::Capsule { a, b, radius } => GpuSdfPrimitive {
                    p0: [a[0], a[1], a[2], 1.0],
                    p1: [b[0], b[1], b[2], radius],
                },
                SdfPrimitive::Box {
                    center,
                    half_extents,
                } => GpuSdfPrimitive {
                    p0: [center[0], center[1], center[2], 2.0],
                    p1: [half_extents[0], half_extents[1], half_extents[2], 0.0],
                },
            })
            .collect();
        let fallback_prim = [GpuSdfPrimitive {
            p0: [0.0; 4],
            p1: [0.0; 4],
        }];
        let prim_slice = if gpu_prims.is_empty() {
            &fallback_prim[..]
        } else {
            &gpu_prims[..]
        };

        let sdf_params = SdfParams {
            dim: dim as u32,
            num_prims: gpu_prims.len() as u32,
            _p0: 0,
            _p1: 0,
            origin_x: origin[0],
            origin_y: origin[1],
            origin_z: origin[2],
            step,
            smooth_k: scene.smooth_k,
            _p2: 0.0,
            _p3: 0.0,
            _p4: 0.0,
        };
        let dc_params = DcParams {
            res: res as u32,
            dim: dim as u32,
            _p0: 0,
            _p1: 0,
        };

        let sdf_param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_params"),
            contents: bytemuck::bytes_of(&sdf_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dc_param_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dc_params"),
            contents: bytemuck::bytes_of(&dc_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let prim_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sdf_prims"),
            contents: bytemuck::cast_slice(prim_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let sdf_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf_corners"),
            size: (num_corners * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mask_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc_masks"),
            size: (num_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let sdf_bgl = self.sdf_eval_pipeline.get_bind_group_layout(0);
        let sdf_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf_bg"),
            layout: &sdf_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sdf_param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: prim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sdf_buf.as_entire_binding() },
            ],
        });
        let dc_bgl = self.dc_classify_pipeline.get_bind_group_layout(0);
        let dc_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dc_bg"),
            layout: &dc_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dc_param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sdf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mask_buf.as_entire_binding() },
            ],
        });
        let t_upload = Instant::now();

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdf_dc_enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdf_dc_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sdf_eval_pipeline);
            pass.set_bind_group(0, &sdf_bg, &[]);
            pass.dispatch_workgroups(
                (dim as u32 + 7) / 8,
                (dim as u32 + 7) / 8,
                (dim as u32 + 3) / 4,
            );
            pass.set_pipeline(&self.dc_classify_pipeline);
            pass.set_bind_group(0, &dc_bg, &[]);
            pass.dispatch_workgroups(
                (res as u32 + 7) / 8,
                (res as u32 + 7) / 8,
                (res as u32 + 3) / 4,
            );
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let t_compute = Instant::now();

        let sdf_out = self.readback_buffer::<f32>(&sdf_buf, num_corners)?;
        let masks_out = self.readback_buffer::<u32>(&mask_buf, num_cells)?;
        let t_end = Instant::now();

        Ok((
            sdf_out,
            masks_out,
            GpuTiming {
                upload_us: t_upload.duration_since(t0).as_secs_f64() * 1e6,
                compute_us: t_compute.duration_since(t_upload).as_secs_f64() * 1e6,
                readback_us: t_end.duration_since(t_compute).as_secs_f64() * 1e6,
                total_us: t_end.duration_since(t0).as_secs_f64() * 1e6,
            },
        ))
    }
}
