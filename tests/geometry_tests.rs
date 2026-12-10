use qmorph::geometry::{
    export_glb, export_obj, extract_dual_contouring, validate_glb_bytes, validate_mesh,
    MorphogeneticTree, SdfPrimitive, SdfScene,
};

#[test]
fn dual_contouring_sphere_is_watertight_manifold_with_euler_2() {
    let mut scene = SdfScene::new(0.0);
    scene.push(SdfPrimitive::Sphere {
        center: [0.0, 0.0, 0.0],
        radius: 1.5,
    });

    let mesh = extract_dual_contouring(&scene, 18).unwrap();
    let rep = validate_mesh(&mesh);

    assert!(rep.is_valid, "mesh invalid: {:?}", rep);
    assert!(rep.is_watertight, "sphere mesh must be watertight: {:?}", rep);
    assert_eq!(rep.nan_or_inf_count, 0);
    assert_eq!(rep.invalid_index_count, 0);
    assert_eq!(rep.degenerate_triangle_count, 0);
    assert_eq!(rep.invalid_normal_count, 0);
    assert_eq!(rep.boundary_edge_count, 0);
    assert_eq!(rep.non_manifold_edge_count, 0);
    assert_eq!(rep.orientation_mismatch_count, 0);
    assert_eq!(
        rep.euler_characteristic, 2,
        "closed sphere must satisfy V - E + F = 2, got {}",
        rep.euler_characteristic
    );

    let glb = export_glb(&mesh).unwrap();
    validate_glb_bytes(&glb).unwrap();

    let obj = export_obj(&mesh).unwrap();
    let obj_str = std::str::from_utf8(&obj).unwrap();
    assert!(obj_str.contains("v ") && obj_str.contains("vn ") && obj_str.contains("f "));
}

#[test]
fn lsystem_stress_propagation_thickens_loaded_branches_and_exports_valid_glb() {
    let mut tree_unloaded = MorphogeneticTree::generate_lsystem([0.0, 0.0, 0.0], 3, 1.2, 0.3, 0.5);
    let mut tree_loaded = tree_unloaded.clone();

    tree_unloaded.propagate_mechanical_stress([0.0, 0.0, 0.0]);
    tree_unloaded.apply_load_bearing_growth(0.3);

    tree_loaded.propagate_mechanical_stress([3.0, -2.0, 1.0]);
    tree_loaded.apply_load_bearing_growth(0.3);

    // Root segment carries cumulative load -> strictly thicker under mechanical stress
    assert!(
        tree_loaded.segments[0].stress > tree_unloaded.segments[0].stress,
        "loaded root must experience higher stress"
    );
    assert!(
        tree_loaded.segments[0].radius > tree_unloaded.segments[0].radius,
        "loaded root must thicken via Wolff's law"
    );

    let scene = tree_loaded.to_sdf_scene(0.25);
    let mesh = extract_dual_contouring(&scene, 18).unwrap();
    let rep = validate_mesh(&mesh);
    assert!(rep.is_valid, "L-system mesh invalid: {:?}", rep);
    assert!(rep.is_watertight, "L-system mesh should be watertight: {:?}", rep);

    let glb = export_glb(&mesh).unwrap();
    validate_glb_bytes(&glb).unwrap();
}


#[test]
fn dual_contouring_multi_resolution_16_24_32_watertight() {
    let mut scene = SdfScene::new(0.15);
    scene.push(SdfPrimitive::Sphere { center: [0.0, 0.0, 0.0], radius: 1.0 });
    scene.push(SdfPrimitive::Capsule { a: [-0.8, 0.0, 0.0], b: [0.8, 0.0, 0.0], radius: 0.45 });

    let mut prev_tris = 0usize;
    for &res in &[16usize, 24, 32] {
        let mesh = extract_dual_contouring(&scene, res).unwrap();
        let rep = validate_mesh(&mesh);
        assert!(rep.is_valid && rep.is_watertight, "res={} invalid: {:?}", res, rep);
        assert_eq!(rep.non_manifold_edge_count, 0);
        assert_eq!(rep.euler_characteristic, 2);
        assert!(mesh.triangle_count() > prev_tris);
        prev_tris = mesh.triangle_count();
    }
}

#[test]
fn dual_contouring_blended_multi_primitive_organic_form() {
    let mut scene = SdfScene::new(0.25);
    scene.push(SdfPrimitive::Sphere { center: [0.0, 0.0, 0.0], radius: 0.8 });
    scene.push(SdfPrimitive::Box { center: [0.6, 0.0, 0.0], half_extents: [0.4, 0.4, 0.4] });
    scene.push(SdfPrimitive::Capsule { a: [0.0, 0.0, 0.0], b: [0.0, 1.2, 0.3], radius: 0.35 });
    scene.push(SdfPrimitive::Capsule { a: [0.0, 0.0, 0.0], b: [-0.9, -0.7, -0.2], radius: 0.35 });

    let mesh = extract_dual_contouring(&scene, 24).unwrap();
    let rep = validate_mesh(&mesh);
    assert!(rep.is_valid && rep.is_watertight, "organic blend invalid: {:?}", rep);
    assert_eq!(rep.non_manifold_edge_count, 0);
    let glb = export_glb(&mesh).unwrap();
    validate_glb_bytes(&glb).unwrap();
}

#[test]
fn dual_contouring_ring_torus_genus_1_euler_zero() {
    // Closed ring of 12 overlapping capsules forms a genus-1 torus -> Euler characteristic == 0
    let mut scene = SdfScene::new(0.12);
    let n_seg = 12;
    let r_major = 1.6f32;
    let r_tube = 0.45f32;
    for i in 0..n_seg {
        let a0 = (i as f32) * std::f32::consts::TAU / (n_seg as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (n_seg as f32);
        scene.push(SdfPrimitive::Capsule {
            a: [r_major * a0.cos(), r_major * a0.sin(), 0.0],
            b: [r_major * a1.cos(), r_major * a1.sin(), 0.0],
            radius: r_tube,
        });
    }
    let mesh = extract_dual_contouring(&scene, 26).unwrap();
    let rep = validate_mesh(&mesh);
    assert!(rep.is_valid && rep.is_watertight, "torus invalid: {:?}", rep);
    assert_eq!(rep.non_manifold_edge_count, 0);
    assert_eq!(
        rep.euler_characteristic, 0,
        "genus-1 torus must satisfy V - E + F = 0, got {}",
        rep.euler_characteristic
    );
}

#[test]
fn dual_contouring_invalid_resolution_and_empty_scene_rejected() {
    let empty = SdfScene::new(0.1);
    assert!(extract_dual_contouring(&empty, 16).is_err());
    let mut s = SdfScene::new(0.0);
    s.push(SdfPrimitive::Sphere { center: [0.0; 3], radius: 1.0 });
    assert!(extract_dual_contouring(&s, 2).is_err());
    assert!(extract_dual_contouring(&s, 256).is_err());
}

#[test]
fn glb_validator_rejects_corrupted_truncated_magic_bytes() {
    assert!(validate_glb_bytes(&[]).is_err());
    assert!(validate_glb_bytes(&[0u8; 16]).is_err());
    assert!(validate_glb_bytes(b"BAD!12345678901234567890").is_err());
}

#[test]
fn obj_export_vertex_and_face_indices_strictly_in_bounds() {
    let mut s = SdfScene::new(0.0);
    s.push(SdfPrimitive::Box { center: [0.0; 3], half_extents: [0.7, 0.7, 0.7] });
    let mesh = extract_dual_contouring(&s, 16).unwrap();
    let obj = export_obj(&mesh).unwrap();
    let text = std::str::from_utf8(&obj).unwrap();
    let v_count = text.lines().filter(|l| l.starts_with("v ")).count();
    let f_count = text.lines().filter(|l| l.starts_with("f ")).count();
    assert_eq!(v_count, mesh.positions.len());
    assert_eq!(f_count, mesh.triangle_count());
    for line in text.lines().filter(|l| l.starts_with("f ")) {
        for tok in line.split_whitespace().skip(1) {
            let idx: usize = tok.split("//").next().unwrap().parse().unwrap();
            assert!(idx >= 1 && idx <= v_count);
        }
    }
}
