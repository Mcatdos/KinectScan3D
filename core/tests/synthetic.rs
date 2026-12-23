//! Prueba de extremo a extremo con una escena sintética: el cámara orbita el
//! objeto, se fusiona, se extrae la malla, se limpia, se decima y se exporta.

use std::collections::HashMap;
use std::time::Instant;

use scan_core::decimate::DecimateOptions;
use scan_core::mesh::CleanOptions;
use scan_core::synth;
use scan_core::{build_mesh, save_mesh, Formats, Fusion, Mesh, MeshOptions, Preset};

fn out_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join("kinectscan_tests").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn png(w: usize, h: usize, rgb: &[u8]) -> std::io::Result<Vec<u8>> {
    scan_core::png::encode_png(w, h, 3, rgb)
}

#[test]
fn orbit_reconstruction() {
    let mut cfg = Preset::SmallObject.config();
    cfg.voxel_size = 0.002; // un poco más grueso para que la prueba sea rápida
    cfg.center_distance = synth::CENTER.z;
    let intr = cfg.intrinsics;
    let mut fusion = Fusion::new(cfg.clone());

    let frames = 120;
    let total_angle = 150f32.to_radians();
    let mut max_t_err = 0f32;
    let mut max_r_err = 0f32;
    let mut lost = 0;
    let t0 = Instant::now();
    for k in 0..frames {
        let a = total_angle * k as f32 / (frames - 1) as f32;
        let tilt = 0.12 * (k as f32 * 0.07).sin();
        let gt = synth::orbit_pose(a, tilt);
        let f = synth::render(&intr, &gt, 1.0, k as u64 + 7);
        let st = fusion.process(&f.depth_mm, Some(&f.rgb));
        if !st.tracked {
            lost += 1;
        }
        // La primera pose es la identidad; la verdad de campo también.
        let est = fusion.pose;
        let e = est.compose(&gt.inverse());
        max_t_err = max_t_err.max((e.transform(synth::CENTER) - synth::CENTER).norm());
        max_r_err = max_r_err.max(est.rotation_to(&gt).to_degrees());
    }
    let secs = t0.elapsed().as_secs_f32();
    println!(
        "fusión: {frames} fotogramas en {secs:.1}s ({:.1} fps) | perdidos {lost} | error máx {:.1} mm / {:.2}° | keyframes {}",
        frames as f32 / secs,
        max_t_err * 1000.0,
        max_r_err,
        fusion.keyframes.len()
    );
    assert!(lost <= 3, "demasiados fotogramas perdidos: {lost}");
    assert!(max_t_err < 0.0015, "deriva de traslación {max_t_err}");
    assert!(max_r_err < 1.2, "deriva de rotación {max_r_err}");
    assert!(fusion.keyframes.len() >= 8);

    // ---- Malla ----
    let t1 = Instant::now();
    let raw = fusion.extract_mesh();
    println!(
        "malla cruda: {} triángulos ({:.2}s)",
        raw.triangle_count(),
        t1.elapsed().as_secs_f32()
    );
    assert!(raw.triangle_count() > 10_000);

    let opts = MeshOptions {
        clean: CleanOptions {
            smooth_iterations: 3,
            fill_holes_max_edges: 150,
            ..Default::default()
        },
        decimate: DecimateOptions {
            max_error: 0.0004,
            target_triangles: 0,
            preserve_boundary: true,
        },
    };
    let res = build_mesh(raw, &opts, cfg.voxel_size, fusion.scan_id);
    println!(
        "limpia: {} tris → decimada: {} tris ({:.1}% ) en {:.2}s (limpieza {:.2}s)",
        res.dense.triangle_count(),
        res.fine.triangle_count(),
        100.0 * res.fine.triangle_count() as f32 / res.dense.triangle_count() as f32,
        res.seconds,
        res.clean_seconds
    );
    assert!(res.fine.triangle_count() < res.dense.triangle_count() / 3);

    // Precisión: distancia de los vértices finales a la superficie real.
    let errs: Vec<f32> = res
        .fine
        .positions
        .iter()
        .map(|&p| synth::scene_distance(p).abs())
        .collect();
    let mean = errs.iter().sum::<f32>() / errs.len() as f32;
    let mut sorted = errs.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p95 = sorted[(sorted.len() as f32 * 0.95) as usize];
    let dense_mean = res
        .dense
        .positions
        .iter()
        .map(|&p| synth::scene_distance(p).abs())
        .sum::<f32>()
        / res.dense.positions.len() as f32;
    println!(
        "error a la superficie real: densa media {:.2} mm | final media {:.2} mm, p95 {:.2} mm",
        dense_mean * 1000.0,
        mean * 1000.0,
        p95 * 1000.0
    );
    assert!(mean < 0.0007, "error medio {mean}");
    assert!(p95 < 0.002, "p95 {p95}");

    // Orientación: las normales deben apuntar hacia afuera de la escena.
    let mut outward = 0;
    let mut checked = 0;
    for (i, &p) in res.fine.positions.iter().enumerate().step_by(37) {
        let n = res.fine.normals[i];
        let d_out = synth::scene_distance(p + n * 0.003);
        let d_in = synth::scene_distance(p - n * 0.003);
        checked += 1;
        if d_out > d_in {
            outward += 1;
        }
    }
    println!("normales hacia afuera: {outward}/{checked}");
    assert!(outward as f32 > checked as f32 * 0.95);

    // ---- Exportación ----
    let dir = out_dir("orbit");
    let files = save_mesh(
        &res,
        &dir,
        "prueba",
        Formats {
            ply: true,
            glb: true,
            obj: true,
            stl: true,
        },
        png,
    )
    .unwrap();
    assert_eq!(files.len(), 6, "ply, glb, stl y obj con mtl y png");
    // Guardar otra vez con el mismo nombre no pisa lo anterior.
    let again = save_mesh(&res, &dir, "prueba", Formats::default(), png).unwrap();
    assert!(again.iter().all(|p| !files.contains(p)));
    let glb = std::fs::read(dir.join("prueba.glb")).unwrap();
    assert_eq!(&glb[0..4], b"glTF");
    let total = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
    assert_eq!(total, glb.len());
    let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json = std::str::from_utf8(&glb[20..20 + jlen]).unwrap();
    assert!(json.contains("\"TEXCOORD_0\":2"));
    let stl = std::fs::read(dir.join("prueba.stl")).unwrap();
    assert_eq!(stl.len(), 84 + 50 * res.fine.triangle_count());

    // Marco de exportación: Y arriba y apoyado en el piso.
    let em = res.export_mesh();
    let (lo, hi) = em.bounds();
    assert!(lo.y.abs() < 1e-4, "base en y=0");
    assert!(hi.y > 0.15, "altura positiva: {}", hi.y);

    // ---- Splats y dataset ----
    let n = scan_core::splat::write_initial_splats(
        &res.dense,
        &res.frame,
        &dir.join("splats.ply"),
        &Default::default(),
    )
    .unwrap();
    assert!(n > 1000);
    let kfs = scan_core::splat::write_dataset(
        &dir.join("dataset"),
        &fusion.keyframes,
        &intr,
        &res.frame,
        Some(&res.dense),
        "png",
        |p, w, h, rgb| scan_core::png::write_png(p, w, h, 3, rgb),
    )
    .unwrap();
    assert_eq!(kfs, fusion.keyframes.len());
    let tj = std::fs::read_to_string(dir.join("dataset/transforms.json")).unwrap();
    assert!(tj.contains("\"frames\""));
    println!("archivos en {}", dir.display());
}

#[test]
fn nerfstudio_pose_points_at_object() {
    // La cámara de un fotograma clave debe mirar (‑Z en convención GL) al objeto.
    use scan_core::splat::nerfstudio_c2w;
    use scan_core::{ExportFrame, Vec3};
    let frame = ExportFrame::identity();
    let pose = synth::orbit_pose(0.8, 0.1);
    let m = nerfstudio_c2w(&pose, &frame);
    let cam = Vec3::new(m[0][3], m[1][3], m[2][3]);
    let back = Vec3::new(m[0][2], m[1][2], m[2][2]); // eje +Z de la cámara GL
    let obj = frame.point(synth::CENTER);
    let to_obj = (obj - cam).normalized();
    assert!(to_obj.dot(-back) > 0.999, "la cámara no mira al objeto");
}

#[test]
fn decimation_preserves_flat_and_detail() {
    // Un plano denso debe reducirse muchísimo; una esfera, menos.
    use scan_core::decimate::decimate;
    use scan_core::Vec3;
    let n = 80;
    let mut plane = Mesh::default();
    for y in 0..=n {
        for x in 0..=n {
            plane
                .positions
                .push(Vec3::new(x as f32 * 0.002, y as f32 * 0.002, 0.0));
            plane.colors.push([200, 200, 200]);
        }
    }
    for y in 0..n {
        for x in 0..n {
            let i = (y * (n + 1) + x) as u32;
            let w = (n + 1) as u32;
            plane.indices.push([i, i + 1, i + w + 1]);
            plane.indices.push([i, i + w + 1, i + w]);
        }
    }
    let before = plane.triangle_count();
    let out = decimate(
        &plane,
        &DecimateOptions {
            max_error: 0.0002,
            ..Default::default()
        },
    );
    println!("plano: {before} → {}", out.triangle_count());
    assert!(out.triangle_count() < before / 20);
    let (lo, hi) = out.bounds();
    assert!((hi.x - lo.x - 0.16).abs() < 1e-3, "el borde se conservó");
    assert!((hi.y - lo.y - 0.16).abs() < 1e-3);
}

/// (aristas abiertas, aristas con más de dos triángulos)
fn topology(m: &Mesh) -> (usize, usize) {
    let mut c: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.indices {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *c.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let count = |f: fn(u32) -> bool| c.values().filter(|&&v| f(v)).count();
    (count(|v| v == 1), count(|v| v > 2))
}

/// Escaneo de una vuelta con los defectos de un Kinect real.
fn sensor_scan(frames: usize) -> Fusion {
    let mut cfg = Preset::SmallObject.config();
    cfg.voxel_size = 0.002;
    cfg.center_distance = synth::CENTER.z;
    let intr = cfg.intrinsics;
    let mut f = Fusion::new(cfg);
    for k in 0..frames {
        let a = std::f32::consts::TAU * k as f32 / (frames - 1) as f32;
        let gt = synth::orbit_pose(a, 0.25 * (a * 1.7).sin());
        let fr = synth::render_sensor(&intr, &gt, 1.2, k as u64 + 7);
        assert!(
            f.process(&fr.depth_mm, Some(&fr.rgb)).tracked,
            "perdido en {k}"
        );
    }
    f
}

#[test]
fn full_turn_with_real_sensor_defects() {
    let f = sensor_scan(80);
    let voxel = f.cfg.voxel_size;
    let mut opts = MeshOptions::default();
    let open = build_mesh(f.extract_mesh(), &opts, voxel, f.scan_id);
    let err = |m: &Mesh| {
        m.positions
            .iter()
            .map(|&p| synth::scene_distance(p).abs())
            .sum::<f32>()
            / m.positions.len() as f32
    };
    assert!(err(&open.dense) < 0.0007, "error {}", err(&open.dense));
    assert_eq!(topology(&open.dense).1, 0, "densa no-manifold");
    assert_eq!(topology(&open.fine).1, 0, "final no-manifold");

    // El color no debe oscurecerse (se promediaba con negro).
    let luma = |c: [u8; 3]| c.iter().map(|&v| v as u32).sum::<u32>();
    let dark = open
        .fine
        .positions
        .iter()
        .zip(&open.fine.colors)
        .filter(|(&p, &c)| luma(c) * 2 < luma(synth::scene_color(p)))
        .count();
    assert!(
        dark * 200 < open.fine.positions.len(),
        "{dark} vértices oscuros"
    );

    // La textura conserva el patrón que la malla simplificada no puede.
    let tex = open.texture.as_ref().expect("textura");
    let (mut sum, mut n) = (0f32, 0f32);
    for (t, uv) in open.fine.indices.iter().zip(&tex.uv) {
        let [a, b, c] = t.map(|v| open.fine.positions[v as usize]);
        let p = (a + b + c) * (1.0 / 3.0);
        let k = |i: usize| (uv[0][i] + uv[1][i] + uv[2][i]) / 3.0;
        let (got, want) = (tex.at(k(0), k(1)), synth::scene_color(p));
        sum += (0..3).map(|i| got[i].abs_diff(want[i]) as f32).sum::<f32>() / 3.0;
        n += 1.0;
    }
    assert!(sum / n < 10.0, "color de la textura: {}", sum / n);

    // El tope de triángulos nunca debe dar MÁS que la tolerancia sola.
    opts.decimate.target_triangles = 50_000;
    let capped = build_mesh(f.extract_mesh(), &opts, voxel, 0);
    assert_eq!(capped.fine.triangle_count(), open.fine.triangle_count());
    opts.decimate.target_triangles = 1_000;
    let capped = build_mesh(f.extract_mesh(), &opts, voxel, 0);
    assert!(capped.fine.triangle_count() <= 1_000);

    // "Cerrar todo" para imprimir: sin una sola arista abierta.
    opts.clean.fill_holes_max_edges = 20_000;
    opts.decimate.target_triangles = 0;
    let closed = build_mesh(f.extract_mesh(), &opts, voxel, 0);
    assert_eq!(topology(&closed.dense), (0, 0), "densa cerrada");
    assert_eq!(topology(&closed.fine), (0, 0), "final cerrada");
}

#[test]
fn recovers_after_getting_lost() {
    let mut f = sensor_scan(80);
    let intr = f.cfg.intrinsics;
    // Taparon el sensor y al volver la cámara está en otro lado.
    for _ in 0..5 {
        assert!(!f.process(&vec![0u16; 640 * 480], None).tracked);
    }
    let gt = synth::orbit_pose(2.0, 0.05);
    let ok = (0..30).any(|k| {
        let fr = synth::render_sensor(&intr, &gt, 1.2, 900 + k);
        f.process(&fr.depth_mm, Some(&fr.rgb)).relocalized
    });
    assert!(ok, "no se recuperó");
    let e = f.pose.compose(&gt.inverse());
    assert!(
        e.r.angle().to_degrees() < 1.5,
        "{}°",
        e.r.angle().to_degrees()
    );
    assert!((e.transform(synth::CENTER) - synth::CENTER).norm() < 0.002);
}

#[test]
fn background_erases_floating_noise() {
    let mut cfg = Preset::SmallObject.config();
    cfg.voxel_size = 0.003;
    cfg.center_distance = synth::CENTER.z;
    let intr = cfg.intrinsics;
    let mut f = Fusion::new(cfg);
    let ghost = scan_core::Vec3::new(0.0, -0.14, 0.6);
    for k in 0..40u64 {
        let mut fr = synth::render_sensor(&intr, &synth::orbit_pose(0.0, 0.0), 1.0, k);
        if k < 4 {
            // Algo pasa volando sobre el objeto unos instantes (una mano).
            for v in 90..150 {
                for u in 290..350 {
                    fr.depth_mm[v * 640 + u] = 600;
                }
            }
        }
        f.process(&fr.depth_mm, Some(&fr.rgb));
    }
    let near = |m: &Mesh| {
        m.positions
            .iter()
            .filter(|&&p| (p - ghost).norm() < 0.03)
            .count()
    };
    assert_eq!(near(&f.extract_mesh()), 0, "quedó un fantasma flotando");
}

#[test]
fn keyframes_cover_long_scans() {
    let mut cfg = Preset::SmallObject.config();
    cfg.voxel_size = 0.004;
    cfg.center_distance = synth::CENTER.z;
    cfg.max_keyframes = 12;
    let intr = cfg.intrinsics;
    let mut f = Fusion::new(cfg);
    for k in 0..90 {
        let gt = synth::orbit_pose(std::f32::consts::TAU * k as f32 / 89.0, 0.0);
        let fr = synth::render(&intr, &gt, 1.0, k);
        f.process(&fr.depth_mm, Some(&fr.rgb));
    }
    assert!(f.keyframes.len() <= 12);
    let last = f.keyframes.last().unwrap().frame_index;
    assert!(last > 60, "las fotos se quedaron en el fotograma {last}");
}

#[test]
fn small_relief_survives_next_to_big_plane() {
    use scan_core::{decimate::decimate, Vec3};
    // Pared de 30 cm con un botón de 2 mm de alto y 6 mm de ancho.
    let n = 200;
    let mut m = Mesh::default();
    for y in 0..=n {
        for x in 0..=n {
            let (px, py) = (x as f32 * 0.0015, y as f32 * 0.0015);
            let r = ((px - 0.15).powi(2) + (py - 0.15).powi(2)).sqrt();
            m.positions
                .push(Vec3::new(px, py, if r < 0.003 { 0.002 } else { 0.0 }));
        }
    }
    for y in 0..n {
        for x in 0..n {
            let (i, w) = ((y * (n + 1) + x) as u32, n as u32 + 1);
            m.indices.push([i, i + 1, i + w + 1]);
            m.indices.push([i, i + w + 1, i + w]);
        }
    }
    let d = decimate(&m, &DecimateOptions::default());
    let top = d.positions.iter().map(|p| p.z).fold(0.0, f32::max);
    assert!(top > 0.0015, "el relieve quedó en {} mm", top * 1000.0);
    assert!(
        d.triangle_count() < 300,
        "{} triángulos",
        d.triangle_count()
    );
}
