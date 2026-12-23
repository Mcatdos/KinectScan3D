//! Escanea la escena sintética con defectos de sensor y dibuja la malla final.
//! `cargo run --release --example preview -- <carpeta>`
use scan_core::render::{render_mesh, ViewParams};
use scan_core::{build_mesh, synth, Fusion, MeshOptions, Preset};

fn main() {
    let out = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or("/tmp".into()));
    let mut cfg = Preset::SmallObject.config();
    cfg.center_distance = synth::CENTER.z;
    let intr = cfg.intrinsics;
    let mut f = Fusion::new(cfg);
    for k in 0..120 {
        let a = 360f32.to_radians() * k as f32 / 119.0;
        let gt = synth::orbit_pose(a, 0.25 * (a * 1.7).sin());
        let fr = synth::render_sensor(&intr, &gt, 1.2, k as u64);
        f.process(&fr.depth_mm, Some(&fr.rgb));
    }
    let raw = f.extract_mesh();
    let res = build_mesh(raw, &MeshOptions::default(), 0.0015, 0);
    let em = res.export_mesh();
    let mut loops: Vec<usize> = res.dense.boundary_loops().iter().map(|l| l.len()).collect();
    loops.sort_unstable_by(|a, b| b.cmp(a));
    println!(
        "densa {} → final {} tris; huecos abiertos {loops:?}",
        res.dense.triangle_count(),
        res.fine.triangle_count()
    );
    let t = res.texture.as_ref().unwrap();
    println!("textura {}x{}, malla en {:.1}s", t.w, t.h, res.seconds);
    scan_core::png::write_png(&out.join("textura.png"), t.w, t.h, 3, &t.rgb).unwrap();
    let todo = scan_core::Formats {
        ply: true,
        glb: true,
        obj: true,
        stl: true,
    };
    scan_core::save_mesh(&res, &out, "escena", todo, |w, h, d| {
        scan_core::png::encode_png(w, h, 3, d)
    })
    .unwrap();
    let (w, h) = (640, 480);
    for (i, (yaw, pitch)) in [(0.7, 0.5), (3.5, 0.4), (0.7, -0.6)]
        .into_iter()
        .enumerate()
    {
        for wire in [false, true] {
            let v = ViewParams {
                yaw,
                pitch,
                zoom: 2.2,
                wireframe: wire,
                use_color: !wire,
            };
            let name = format!("vista{i}{}.png", if wire { "_poligonos" } else { "" });
            scan_core::png::write_png(
                &out.join(name),
                w,
                h,
                3,
                &render_mesh(em, res.texture.as_ref(), &v, w, h),
            )
            .unwrap();
        }
    }
}
