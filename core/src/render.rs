//! Rasterizador por software para el visor de mallas (sin depender de la GPU).

use crate::math::Vec3;
use crate::mesh::Mesh;
use crate::texture::Texture;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewParams {
    /// Giro horizontal (radianes).
    pub yaw: f32,
    /// Inclinación (radianes).
    pub pitch: f32,
    /// Distancia en múltiplos del radio de la malla.
    pub zoom: f32,
    pub wireframe: bool,
    pub use_color: bool,
}

impl Default for ViewParams {
    fn default() -> Self {
        ViewParams {
            yaw: 0.6,
            pitch: 0.25,
            zoom: 2.6,
            wireframe: false,
            use_color: true,
        }
    }
}

/// Dibuja la malla (en marco Y-arriba) orbitando alrededor de su centro.
/// Devuelve RGB de `w x h`.
pub fn render_mesh(
    mesh: &Mesh,
    tex: Option<&Texture>,
    view: &ViewParams,
    w: usize,
    h: usize,
) -> Vec<u8> {
    let mut img = vec![0u8; w * h * 3];
    for y in 0..h {
        let g = 34 + (y * 26 / h.max(1)) as u8;
        for x in 0..w {
            let i = (y * w + x) * 3;
            img[i] = g;
            img[i + 1] = g;
            img[i + 2] = g + 8;
        }
    }
    if mesh.is_empty() || w < 4 || h < 4 {
        return img;
    }
    let (lo, hi) = mesh.bounds();
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).norm() * 0.5).max(1e-4);
    let (sy, cy) = view.yaw.sin_cos();
    let (sp, cp) = view.pitch.clamp(-1.5, 1.5).sin_cos();
    let eye = center + Vec3::new(sy * cp, sp, cy * cp) * (radius * view.zoom.max(0.3));
    let fwd = (center - eye).normalized();
    let right = fwd.cross(Vec3::new(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(fwd);
    let focal = h as f32 * 1.2;
    let (hw, hh) = (w as f32 * 0.5, h as f32 * 0.5);
    let near = radius * 0.01;

    let proj: Vec<(f32, f32, f32)> = mesh
        .positions
        .iter()
        .map(|&p| {
            let d = p - eye;
            let z = d.dot(fwd);
            if z <= near {
                return (f32::NAN, f32::NAN, f32::NAN);
            }
            (hw + focal * d.dot(right) / z, hh - focal * d.dot(up) / z, z)
        })
        .collect();

    let mut zbuf = vec![f32::INFINITY; w * h];
    let light = (-fwd + up * 0.5 + right * 0.3).normalized();
    let tex = tex.filter(|x| view.use_color && x.uv.len() == mesh.indices.len());
    for (ti, t) in mesh.indices.iter().enumerate() {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (p0, p1, p2) = (proj[a], proj[b], proj[c]);
        if !(p0.2.is_finite() && p1.2.is_finite() && p2.2.is_finite()) {
            continue;
        }
        let area = (p1.0 - p0.0) * (p2.1 - p0.1) - (p2.0 - p0.0) * (p1.1 - p0.1);
        if area.abs() < 1e-8 {
            continue;
        }
        let fnrm = (mesh.positions[b] - mesh.positions[a])
            .cross(mesh.positions[c] - mesh.positions[a])
            .normalized();
        let lit = 0.22 + 0.78 * fnrm.dot(light).abs();
        let base = if view.use_color && mesh.colors.len() == mesh.positions.len() {
            let (ca, cb, cc) = (mesh.colors[a], mesh.colors[b], mesh.colors[c]);
            [
                (ca[0] as f32 + cb[0] as f32 + cc[0] as f32) / 3.0,
                (ca[1] as f32 + cb[1] as f32 + cc[1] as f32) / 3.0,
                (ca[2] as f32 + cb[2] as f32 + cc[2] as f32) / 3.0,
            ]
        } else {
            [200.0, 196.0, 188.0]
        };
        let col = [
            (base[0] * lit).min(255.0) as u8,
            (base[1] * lit).min(255.0) as u8,
            (base[2] * lit).min(255.0) as u8,
        ];
        let minx = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
        let maxx = p0.0.max(p1.0).max(p2.0).ceil().min(w as f32 - 1.0) as i32;
        let miny = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as i32;
        let maxy = p0.1.max(p1.1).max(p2.1).ceil().min(h as f32 - 1.0) as i32;
        if minx > maxx || miny > maxy {
            continue;
        }
        let inv_area = 1.0 / area;
        for y in miny..=maxy {
            let py = y as f32 + 0.5;
            for x in minx..=maxx {
                let px = x as f32 + 0.5;
                let w0 = ((p1.0 - px) * (p2.1 - py) - (p2.0 - px) * (p1.1 - py)) * inv_area;
                let w1 = ((p2.0 - px) * (p0.1 - py) - (p0.0 - px) * (p2.1 - py)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                let i = y as usize * w + x as usize;
                if z < zbuf[i] {
                    zbuf[i] = z;
                    let px = match tex {
                        Some(x) => {
                            // Corrección de perspectiva: pesos sobre 1/z.
                            let q = [w0 / p0.2, w1 / p1.2, w2 / p2.2];
                            let s = 1.0 / (q[0] + q[1] + q[2]);
                            let uv = &x.uv[ti];
                            let at = |k: usize| {
                                (q[0] * uv[0][k] + q[1] * uv[1][k] + q[2] * uv[2][k]) * s
                            };
                            x.at(at(0), at(1)).map(|v| (v as f32 * lit) as u8)
                        }
                        None => col,
                    };
                    img[i * 3..i * 3 + 3].copy_from_slice(&px);
                }
            }
        }
    }

    if view.wireframe {
        let edge_col = [20u8, 120, 200];
        for t in &mesh.indices {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                if a > b {
                    continue;
                }
                draw_line(&mut img, &zbuf, w, h, proj[a], proj[b], edge_col);
            }
        }
    }
    img
}

fn draw_line(
    img: &mut [u8],
    zbuf: &[f32],
    w: usize,
    h: usize,
    p0: (f32, f32, f32),
    p1: (f32, f32, f32),
    col: [u8; 3],
) {
    if !(p0.2.is_finite() && p1.2.is_finite()) {
        return;
    }
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let steps = dx.abs().max(dy.abs()).ceil().clamp(1.0, 4000.0) as usize;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let x = p0.0 + dx * t;
        let y = p0.1 + dy * t;
        if x < 0.0 || y < 0.0 || x >= w as f32 || y >= h as f32 {
            continue;
        }
        let z = p0.2 + (p1.2 - p0.2) * t;
        let i = y as usize * w + x as usize;
        if z <= zbuf[i] * 1.002 {
            img[i * 3..i * 3 + 3].copy_from_slice(&col);
        }
    }
}

/// Mapa de color para visualizar profundidad en milímetros.
pub fn colorize_depth(mm: &[u16], near_mm: u16, far_mm: u16) -> Vec<u8> {
    let mut out = vec![0u8; mm.len() * 3];
    let range = (far_mm.saturating_sub(near_mm)).max(1) as f32;
    for (i, &d) in mm.iter().enumerate() {
        if d == 0 {
            continue;
        }
        let t = ((d.saturating_sub(near_mm)) as f32 / range).clamp(0.0, 1.0);
        // Rampa tipo "turbo" simplificada: cerca = cálido, lejos = frío.
        let r = (255.0 * (1.5 - (4.0 * t - 1.0).abs()).clamp(0.0, 1.0)) as u8;
        let g = (255.0 * (1.5 - (4.0 * t - 2.0).abs()).clamp(0.0, 1.0)) as u8;
        let b = (255.0 * (1.5 - (4.0 * t - 3.0).abs()).clamp(0.0, 1.0)) as u8;
        out[i * 3] = r;
        out[i * 3 + 1] = g;
        out[i * 3 + 2] = b;
    }
    out
}
