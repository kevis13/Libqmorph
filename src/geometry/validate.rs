//! Strict mesh topology, geometry, normal, watertightness, and GLB binary validation.

use crate::error::{QResult, QmorphError};
use crate::geometry::dual_contouring::Mesh;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct MeshValidationReport {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub nan_or_inf_count: usize,
    pub invalid_index_count: usize,
    pub degenerate_triangle_count: usize,
    pub invalid_normal_count: usize,
    pub non_manifold_edge_count: usize,
    pub boundary_edge_count: usize,
    pub orientation_mismatch_count: usize,
    pub euler_characteristic: i64,
    pub is_valid: bool,
    pub is_watertight: bool,
}

pub fn validate_mesh(mesh: &Mesh) -> MeshValidationReport {
    let v_count = mesh.positions.len();
    let t_count = mesh.indices.len() / 3;
    let mut nan_or_inf_count = 0usize;
    let mut invalid_normal_count = 0usize;
    let mut invalid_index_count = 0usize;
    let mut degenerate_triangle_count = 0usize;

    for p in &mesh.positions {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            nan_or_inf_count += 1;
        }
    }

    if mesh.normals.len() != v_count {
        invalid_normal_count += v_count.abs_diff(mesh.normals.len());
    }
    for n in &mesh.normals {
        if !n[0].is_finite() || !n[1].is_finite() || !n[2].is_finite() {
            invalid_normal_count += 1;
        } else {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if (len - 1.0).abs() > 0.05 {
                invalid_normal_count += 1;
            }
        }
    }

    // Track directed half-edges and undirected edges
    let mut undirected_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let mut directed_counts: HashMap<(u32, u32), usize> = HashMap::new();

    for tri in mesh.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= v_count || i1 >= v_count || i2 >= v_count || i0 == i1 || i1 == i2 || i2 == i0 {
            invalid_index_count += 1;
            continue;
        }
        let p0 = mesh.positions[i0];
        let p1 = mesh.positions[i1];
        let p2 = mesh.positions[i2];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let area2 = (cx * cx + cy * cy + cz * cz).sqrt();
        if !area2.is_finite() || area2 <= 1e-10 {
            degenerate_triangle_count += 1;
        }

        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *undirected_counts.entry(key).or_insert(0) += 1;
            *directed_counts.entry((a, b)).or_insert(0) += 1;
        }
    }

    let mut non_manifold_edge_count = 0usize;
    let mut boundary_edge_count = 0usize;
    let mut orientation_mismatch_count = 0usize;

    for (&(a, b), &cnt) in &undirected_counts {
        if cnt == 1 {
            boundary_edge_count += 1;
        } else if cnt > 2 {
            non_manifold_edge_count += 1;
        } else {
            let ab = directed_counts.get(&(a, b)).copied().unwrap_or(0);
            let ba = directed_counts.get(&(b, a)).copied().unwrap_or(0);
            if !(ab == 1 && ba == 1) {
                orientation_mismatch_count += 1;
            }
        }
    }

    let e_count = undirected_counts.len();
    let euler = (v_count as i64) - (e_count as i64) + (t_count as i64);

    let is_valid = v_count > 0
        && t_count > 0
        && mesh.indices.len() % 3 == 0
        && nan_or_inf_count == 0
        && invalid_index_count == 0
        && degenerate_triangle_count == 0
        && invalid_normal_count == 0;

    let is_watertight = is_valid
        && boundary_edge_count == 0
        && non_manifold_edge_count == 0
        && orientation_mismatch_count == 0;

    MeshValidationReport {
        vertex_count: v_count,
        triangle_count: t_count,
        nan_or_inf_count,
        invalid_index_count,
        degenerate_triangle_count,
        invalid_normal_count,
        non_manifold_edge_count,
        boundary_edge_count,
        orientation_mismatch_count,
        euler_characteristic: euler,
        is_valid,
        is_watertight,
    }
}

/// Validate a binary glTF 2.0 (GLB) byte buffer per the Khronos glTF 2.0 specification.
pub fn validate_glb_bytes(glb: &[u8]) -> QResult<()> {
    if glb.len() < 20 {
        return Err(QmorphError::MeshInvalid("GLB smaller than header".into()));
    }
    if &glb[0..4] != b"glTF" {
        return Err(QmorphError::MeshInvalid("invalid GLB magic".into()));
    }
    let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
    if version != 2 {
        return Err(QmorphError::MeshInvalid(format!(
            "unsupported GLB version {}",
            version
        )));
    }
    let total_len = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
    if total_len != glb.len() || total_len % 4 != 0 {
        return Err(QmorphError::MeshInvalid(format!(
            "GLB length mismatch: header={}, actual={}",
            total_len,
            glb.len()
        )));
    }

    // Chunk 0: JSON (0x4E4F534A)
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let json_type = u32::from_le_bytes([glb[16], glb[17], glb[18], glb[19]]);
    if json_type != 0x4E4F_534A || json_len % 4 != 0 || 20 + json_len > glb.len() {
        return Err(QmorphError::MeshInvalid("invalid GLB JSON chunk".into()));
    }
    let json_str = std::str::from_utf8(&glb[20..20 + json_len])
        .map_err(|_| QmorphError::MeshInvalid("GLB JSON not valid UTF-8".into()))?;
    let val: serde_json::Value = serde_json::from_str(json_str)
        .map_err(|e| QmorphError::MeshInvalid(format!("GLB JSON parse error: {}", e)))?;

    if val.get("asset").and_then(|a| a.get("version")).and_then(|v| v.as_str()) != Some("2.0") {
        return Err(QmorphError::MeshInvalid("GLB missing asset.version 2.0".into()));
    }

    // Chunk 1: BIN (0x004E4942)
    let bin_off = 20 + json_len;
    if bin_off + 8 > glb.len() {
        return Err(QmorphError::MeshInvalid("GLB missing BIN chunk".into()));
    }
    let bin_len = u32::from_le_bytes([glb[bin_off], glb[bin_off + 1], glb[bin_off + 2], glb[bin_off + 3]]) as usize;
    let bin_type = u32::from_le_bytes([glb[bin_off + 4], glb[bin_off + 5], glb[bin_off + 6], glb[bin_off + 7]]);
    if bin_type != 0x004E_4942 || bin_len % 4 != 0 || bin_off + 8 + bin_len != glb.len() {
        return Err(QmorphError::MeshInvalid("invalid GLB BIN chunk".into()));
    }

    Ok(())
}
