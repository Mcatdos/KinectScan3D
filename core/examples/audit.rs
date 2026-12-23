//! Banco de auditoría: mide geometría, topología, color y seguimiento con una
//! simulación del sensor real. `cargo run --release --example audit [caso]`
use scan_core::{build_mesh, synth, Fusion, Mesh, MeshOptions, Preset};
use std::collections::HashMap;
use std::time::Instant;

fn topo(m: &Mesh) -> (usize, usize) {
    let mut c: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.indices {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *c.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    (
        c.values().filter(|&&v| v == 1).count(),
        c.values().filter(|&&v| v > 2).count(),
    )
}

fn geo(m: &Mesh) -> String {
    let mut e: Vec<f32> = m
        .positions
        .iter()
        .map(|&p| synth::scene_distance(p).abs() * 1000.0)
        .collect();
    e.sort_by(|a, b| a.total_cmp(b));
    let n = e.len().max(1);
    let far = e.iter().filter(|&&x| x > 5.0).count();
    format!(
        "media {:.2} p95 {:.2} máx {:.1} mm, >5mm {:.2}%",
        e.iter().sum::<f32>() / n as f32,
        e[n * 95 / 100],
        e[n - 1],
        100.0 * far as f32 / n as f32
    )
}

fn color(m: &Mesh) -> String {
    let (mut s, mut dark, mut n) = (0f64, 0, 0);
    for (i, &p) in m.positions.iter().enumerate() {
        if synth::scene_distance(p).abs() > 0.003 {
            continue;
        }
        let (a, b) = (m.colors[i], synth::scene_color(p));
        let d = (0..3)
            .map(|k| (a[k] as f64 - b[k] as f64).abs())
            .sum::<f64>()
            / 3.0;
        let (la, lb) = (
            a.iter().map(|&x| x as u32).sum::<u32>(),
            b.iter().map(|&x| x as u32).sum::<u32>(),
        );
        if la * 2 < lb {
            dark += 1;
        }
        s += d;
        n += 1;
    }
    format!(
        "error {:.1}/255, vértices ennegrecidos {:.1}%",
        s / n as f64,
        100.0 * dark as f64 / n as f64
    )
}

/// Distancia de puntos de la malla densa a la final: detalle perdido.
fn detail_loss(d: &Mesh, m: &Mesh) -> String {
    let tris: Vec<[[f32; 3]; 3]> = m
        .indices
        .iter()
        .map(|t| t.map(|v| m.positions[v as usize].to_array()))
        .collect();
    let v = |a: [f32; 3]| scan_core::Vec3::new(a[0], a[1], a[2]);
    let dist = |p: scan_core::Vec3, t: &[[f32; 3]; 3]| {
        // Muestreo por proyección sobre los lados e interior (Ericson, resumido).
        let (a, b, c) = (v(t[0]), v(t[1]), v(t[2]));
        let n = (b - a).cross(c - a);
        let inside = [(a, b), (b, c), (c, a)]
            .iter()
            .all(|&(s, e)| (e - s).cross(p - s).dot(n) >= 0.0);
        if inside && n.norm() > 0.0 {
            return ((p - a).dot(n) / n.norm()).abs();
        }
        [(a, b), (b, c), (c, a)]
            .iter()
            .map(|&(s, e)| {
                let k = ((p - s).dot(e - s) / (e - s).norm2().max(1e-20)).clamp(0.0, 1.0);
                (p - s - (e - s) * k).norm()
            })
            .fold(f32::MAX, f32::min)
    };
    let step = (d.positions.len() / 3000).max(1);
    let mut e: Vec<f32> = d
        .positions
        .iter()
        .step_by(step)
        .map(|&p| tris.iter().map(|t| dist(p, t)).fold(f32::MAX, f32::min) * 1000.0)
        .collect();
    e.sort_by(|a, b| a.total_cmp(b));
    format!(
        "media {:.2} p95 {:.2} máx {:.2} mm",
        e.iter().sum::<f32>() / e.len() as f32,
        e[e.len() * 95 / 100],
        e[e.len() - 1]
    )
}

fn scan(name: &str, frames: usize, deg: f32, sensor: bool, half: bool) {
    let mut cfg = Preset::SmallObject.config();
    cfg.voxel_size = 0.002;
    cfg.center_distance = synth::CENTER.z;
    cfg.track_full_res = !half;
    let intr = cfg.intrinsics;
    let mut f = Fusion::new(cfg);
    let (mut lost, mut et, mut er, mut busy) = (0, 0f32, 0f32, 0f32);
    for k in 0..frames {
        let a = deg.to_radians() * k as f32 / (frames - 1) as f32;
        let gt = synth::orbit_pose(a, 0.25 * (a * 1.7).sin());
        let fr = if sensor {
            synth::render_sensor(&intr, &gt, 1.2, k as u64 + 7)
        } else {
            synth::render(&intr, &gt, 1.0, k as u64 + 7)
        };
        let t = Instant::now();
        let st = f.process(&fr.depth_mm, Some(&fr.rgb));
        busy += t.elapsed().as_secs_f32();
        lost += !st.tracked as usize;
        let e = f.pose.compose(&gt.inverse());
        et = et.max((e.transform(synth::CENTER) - synth::CENTER).norm() * 1000.0);
        er = er.max(f.pose.rotation_to(&gt).to_degrees());
    }
    println!("== {name}: {:.1} fps, perdidos {lost}/{frames}, deriva del objeto {et:.1} mm {er:.2}°, fotos {}", frames as f32 / busy, f.keyframes.len());
    let r = build_mesh(f.extract_mesh(), &MeshOptions::default(), 0.002, 0);
    let (d, m) = (topo(&r.dense), topo(&r.fine));
    println!(
        "   densa {} tris | {} | color {}",
        r.dense.triangle_count(),
        geo(&r.dense),
        color(&r.dense)
    );
    println!(
        "   final {} tris | {} | color {}",
        r.fine.triangle_count(),
        geo(&r.fine),
        color(&r.fine)
    );
    println!(
        "   detalle perdido al simplificar: {}",
        detail_loss(&r.dense, &r.fine)
    );
    println!("   bordes abiertos densa {} final {} | aristas no-manifold densa {} final {} | malla en {:.1}s", d.0, m.0, d.1, m.1, r.seconds);
}

fn main() {
    let c = std::env::args().nth(1).unwrap_or_default();
    let on = |s: &str| c.is_empty() || c == s;
    if on("limpio") {
        scan("limpio 360°", 200, 360.0, false, false);
    }
    if on("sensor") {
        scan("sensor real 360°", 200, 360.0, true, false);
    }
    if on("rapido") {
        scan("rápido 4°/fotograma", 90, 360.0, true, false);
    }
    if on("muyrapido") {
        scan("muy rápido 7°/fotograma", 52, 360.0, true, false);
    }
    if on("media") {
        scan("media resolución", 200, 360.0, true, true);
    }
    if on("tope") {
        let mut cfg = Preset::SmallObject.config();
        cfg.voxel_size = 0.002;
        cfg.center_distance = synth::CENTER.z;
        let intr = cfg.intrinsics;
        let mut f = Fusion::new(cfg);
        for k in 0..20 {
            let fr = synth::render(
                &intr,
                &synth::orbit_pose(0.02 * k as f32, 0.0),
                1.0,
                k as u64,
            );
            f.process(&fr.depth_mm, Some(&fr.rgb));
        }
        for cap in [0usize, 50_000] {
            let mut o = MeshOptions::default();
            o.decimate.target_triangles = cap;
            println!(
                "== tope {cap}: {} triángulos",
                build_mesh(f.extract_mesh(), &o, 0.002, 0)
                    .fine
                    .triangle_count()
            );
        }
    }
}
