//! Escena sintética para probar todo el flujo sin Kinect (modo demo y pruebas).

use crate::camera::Intrinsics;
use crate::math::{Mat3, Pose, Vec3};
use crate::par::par_rows2;

/// Centro del objeto de prueba (en el marco de la primera cámara).
pub const CENTER: Vec3 = Vec3::new(0.0, 0.0, 0.7);

fn sd_box(p: Vec3, b: Vec3) -> f32 {
    let q = Vec3::new(p.x.abs() - b.x, p.y.abs() - b.y, p.z.abs() - b.z);
    let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).norm();
    outside + q.x.max(q.y).max(q.z).min(0.0)
}

/// SDF de la escena y un identificador de material.
fn scene(p: Vec3) -> (f32, u8) {
    let q = p - CENTER;
    let sphere = q.norm() - 0.085;
    let cube = sd_box(
        q - Vec3::new(0.075, -0.045, -0.01),
        Vec3::new(0.035, 0.035, 0.035),
    ) - 0.004;
    // Cilindro vertical (Y) a la izquierda.
    let c = q - Vec3::new(-0.08, 0.02, 0.0);
    let cyl = (Vec3::new(c.x, 0.0, c.z).norm() - 0.028).max(c.y.abs() - 0.075);
    // Pequeños relieves para probar detalle fino.
    let bumps = (q - Vec3::new(0.0, -0.02, -0.088)).norm() - 0.012;
    let base = sd_box(q - Vec3::new(0.0, 0.1, 0.0), Vec3::new(0.12, 0.012, 0.09));
    let mut d = sphere;
    let mut id = 0;
    for (dd, i) in [(cube, 1), (cyl, 2), (bumps, 3), (base, 4)] {
        if dd < d {
            d = dd;
            id = i;
        }
    }
    (d, id)
}

fn material_color(p: Vec3, id: u8) -> [u8; 3] {
    let q = p - CENTER;
    let checker = (((q.x * 60.0).floor() + (q.y * 60.0).floor() + (q.z * 60.0).floor()) as i32) & 1;
    let k = if checker == 0 { 1.0 } else { 0.8 };
    let base: [f32; 3] = match id {
        0 => [220.0, 120.0, 60.0],
        1 => [70.0, 140.0, 220.0],
        2 => [90.0, 200.0, 110.0],
        3 => [240.0, 220.0, 80.0],
        _ => [170.0, 170.0, 170.0],
    };
    [
        (base[0] * k) as u8,
        (base[1] * k) as u8,
        (base[2] * k) as u8,
    ]
}

/// Pose de cámara orbitando el objeto: ángulo (rad) alrededor del eje vertical.
pub fn orbit_pose(angle: f32, tilt: f32) -> Pose {
    let r = Mat3::rot_y(angle).mul(&Mat3::rot_x(tilt));
    let offset = r.mul_vec(Vec3::new(0.0, 0.0, -CENTER.z));
    Pose::new(r, CENTER + offset)
}

pub struct SynthFrame {
    pub depth_mm: Vec<u16>,
    pub rgb: Vec<u8>,
}

/// Renderiza profundidad (mm) y color con trazado de esferas sobre la SDF.
/// `noise_mm` añade ruido gaussiano aproximado (como el sensor real).
pub fn render(intr: &Intrinsics, pose: &Pose, noise_mm: f32, seed: u64) -> SynthFrame {
    let (w, h) = (intr.width, intr.height);
    let mut depth = vec![0u16; w * h];
    let mut rgb = vec![0u8; w * h * 3];
    let mut rgb_px: Vec<[u8; 3]> = vec![[0; 3]; w * h];
    par_rows2(&mut depth, &mut rgb_px, w, |y0, drows, crows| {
        let mut rng = seed ^ ((y0 as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f32 / (1u64 << 53) as f32
        };
        for i in 0..drows.len() {
            let (u, v) = (i % w, y0 + i / w);
            let dc = Vec3::new(
                (u as f32 - intr.cx) / intr.fx,
                (v as f32 - intr.cy) / intr.fy,
                1.0,
            );
            let dir = pose.rotate(dc.normalized());
            let mut t = 0.3f32;
            let mut hit = None;
            for _ in 0..160 {
                let p = pose.t + dir * t;
                let (d, id) = scene(p);
                if d < 0.0002 {
                    hit = Some((t, id, p));
                    break;
                }
                t += d * 0.9;
                if t > 2.0 {
                    break;
                }
            }
            if let Some((t, id, p)) = hit {
                // Profundidad = componente z en la cámara.
                let z = t * dc.normalized().z;
                let n = if noise_mm > 0.0 {
                    let g = (0..4).map(|_| rand()).sum::<f32>() - 2.0;
                    g * noise_mm * 1.7 * (z / 0.7).powi(2)
                } else {
                    0.0
                };
                drows[i] = ((z * 1000.0 + n).round().max(1.0)) as u16;
                crows[i] = material_color(p, id);
            } else {
                crows[i] = [40, 40, 50];
            }
        }
    });
    for (i, c) in rgb_px.iter().enumerate() {
        rgb[i * 3..i * 3 + 3].copy_from_slice(c);
    }
    SynthFrame {
        depth_mm: depth,
        rgb,
    }
}

/// Distancia con signo a la escena (para medir el error de la reconstrucción).
pub fn scene_distance(p: Vec3) -> f32 {
    scene(p).0
}

/// Color real de la escena en un punto de su superficie (para medir el color).
pub fn scene_color(p: Vec3) -> [u8; 3] {
    let (_, id) = scene(p);
    material_color(p, id)
}

/// Imita los defectos de un Kinect real sobre la escena sintética:
/// * cuarto de fondo (esfera de 1.3 m alrededor del objeto),
/// * píxeles "voladores" que mezclan objeto y fondo en las siluetas,
/// * sombra infrarroja (banda sin dato a un lado del objeto),
/// * cuantización que crece con la distancia y huecos sueltos.
pub fn render_sensor(intr: &Intrinsics, pose: &Pose, noise_mm: f32, seed: u64) -> SynthFrame {
    let mut f = render(intr, pose, noise_mm, seed);
    let (w, h) = (intr.width, intr.height);
    let mut rng = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
    let mut rand = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f32 / (1u64 << 53) as f32
    };
    // Fondo.
    let room = 1.3f32;
    let oc = pose.t - CENTER;
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            if f.depth_mm[i] != 0 {
                continue;
            }
            let dc = intr.unproject(u as f32, v as f32, 1.0).normalized();
            let dir = pose.rotate(dc);
            let b = oc.dot(dir);
            let c = oc.norm2() - room * room;
            let t = -b + (b * b - c).max(0.0).sqrt();
            f.depth_mm[i] = (t * dc.z * 1000.0) as u16;
        }
    }
    let clean = f.depth_mm.clone();
    for v in 1..h - 1 {
        for u in 9..w - 9 {
            let i = v * w + u;
            let d = clean[i] as f32;
            // Borde: el vecino está mucho más lejos o más cerca.
            for j in [i - 1, i + 1, i - w, i + w] {
                let n = clean[j] as f32;
                if (n - d).abs() > 60.0 && rand() < 0.35 {
                    let k = rand();
                    f.depth_mm[i] = (d + (n - d) * k) as u16;
                }
            }
            // Sombra IR: fondo justo a la derecha de un objeto cercano.
            if (1..8).any(|k| d - clean[i - k] as f32 > 60.0) {
                f.depth_mm[i] = 0;
            }
            if rand() < 0.002 {
                f.depth_mm[i] = 0;
            }
        }
    }
    // Paso de cuantización del Kinect ≈ 2.85e-6 · z² (mm).
    for d in f.depth_mm.iter_mut() {
        if *d > 0 {
            let z = *d as f32;
            let q = (2.85e-6 * z * z).max(1.0);
            *d = ((z / q).round() * q) as u16;
        }
    }
    f
}
