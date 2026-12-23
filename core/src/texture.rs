//! Textura horneada: la malla simplificada conserva el color de la densa.
//!
//! El color por vértice se pierde al simplificar (una pared pintada queda en
//! dos triángulos). Aquí la malla final se corta en parches casi planos, se
//! acomodan en una imagen y cada texel toma el color de la malla densa.

use std::collections::HashMap;

use crate::math::Vec3;
use crate::mesh::Mesh;
use crate::par::par_rows;
use crate::tsdf::NO_COLOR;

/// Coseno mínimo entre un triángulo y la dirección de su parche.
const MIN_FACING: f32 = 0.6;
/// Margen entre parches, en texels (evita que se mezclen al filtrar).
const PAD: usize = 2;
const MAX_SIZE: usize = 4096;

#[derive(Clone, Debug, Default)]
pub struct Texture {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
    /// Coordenada de textura por esquina, paralela a `mesh.indices`
    /// (origen arriba a la izquierda, como en glTF).
    pub uv: Vec<[[f32; 2]; 3]>,
}

/// Búsqueda del color de la malla densa cerca de un punto.
pub struct ColorField<'a> {
    mesh: &'a Mesh,
    cell: f32,
    grid: HashMap<[i32; 3], Vec<u32>>,
}

impl<'a> ColorField<'a> {
    pub fn new(mesh: &'a Mesh, cell: f32) -> Self {
        let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, &p) in mesh.positions.iter().enumerate() {
            grid.entry(key(p, cell)).or_default().push(i as u32);
        }
        ColorField { mesh, cell, grid }
    }

    /// Promedio de los vértices vecinos, con más peso a los más cercanos.
    pub fn sample(&self, p: Vec3) -> Option<[u8; 3]> {
        let k = key(p, self.cell);
        for r in 1..=4i32 {
            let (mut acc, mut wsum) = ([0f32; 3], 0f32);
            let soft = (self.cell * 0.25).powi(2);
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        let Some(l) = self.grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) else {
                            continue;
                        };
                        for &i in l {
                            let d2 = (self.mesh.positions[i as usize] - p).norm2();
                            let w = 1.0 / (d2 + soft).powi(2);
                            let c = self.mesh.colors[i as usize];
                            for (a, &v) in acc.iter_mut().zip(&c) {
                                *a += v as f32 * w;
                            }
                            wsum += w;
                        }
                    }
                }
            }
            if wsum > 0.0 {
                return Some(acc.map(|a| (a / wsum + 0.5) as u8));
            }
        }
        None
    }
}

fn key(p: Vec3, cell: f32) -> [i32; 3] {
    [p.x, p.y, p.z].map(|v| (v / cell).floor() as i32)
}

struct Chart {
    tris: Vec<u32>,
    /// Posición de cada esquina en el plano del parche (m), desde su mínimo.
    flat: Vec<[[f32; 2]; 3]>,
    size: [f32; 2],
}

/// Agrupa triángulos vecinos que miran hacia el mismo lado.
fn charts(mesh: &Mesh) -> Vec<Chart> {
    let normal = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
        (b - a).cross(c - a)
    };
    let raw: Vec<Vec3> = mesh.indices.iter().map(normal).collect();
    let mut by_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (ti, t) in mesh.indices.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            by_edge
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(ti as u32);
        }
    }
    let mut order: Vec<u32> = (0..mesh.indices.len() as u32).collect();
    order.sort_by(|&a, &b| raw[b as usize].norm2().total_cmp(&raw[a as usize].norm2()));
    let mut done = vec![false; mesh.indices.len()];
    let mut out = Vec::new();
    for seed in order {
        if done[seed as usize] {
            continue;
        }
        done[seed as usize] = true;
        let axis = raw[seed as usize].normalized();
        let mut tris = vec![seed];
        let mut k = 0;
        while k < tris.len() {
            let t = mesh.indices[tris[k] as usize];
            k += 1;
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                for &n in &by_edge[&(a.min(b), a.max(b))] {
                    if !done[n as usize] && raw[n as usize].normalized().dot(axis) > MIN_FACING {
                        done[n as usize] = true;
                        tris.push(n);
                    }
                }
            }
        }
        // Base del plano.
        let helper = if axis.x.abs() < 0.8 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let u = helper.cross(axis).normalized();
        let v = axis.cross(u);
        let mut flat: Vec<[[f32; 2]; 3]> = tris
            .iter()
            .map(|&t| {
                mesh.indices[t as usize].map(|i| {
                    let p = mesh.positions[i as usize];
                    [p.dot(u), p.dot(v)]
                })
            })
            .collect();
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for c in flat.iter().flatten() {
            for a in 0..2 {
                lo[a] = lo[a].min(c[a]);
                hi[a] = hi[a].max(c[a]);
            }
        }
        for c in flat.iter_mut().flatten() {
            for a in 0..2 {
                c[a] -= lo[a];
            }
        }
        out.push(Chart {
            tris,
            flat,
            size: [hi[0] - lo[0], hi[1] - lo[1]],
        });
    }
    out
}

/// Acomoda los parches por estantes. Devuelve sus esquinas y el tamaño total.
fn pack(charts: &[Chart], texel: f32) -> (Vec<[usize; 2]>, usize, usize) {
    let dims: Vec<[usize; 2]> = charts
        .iter()
        .map(|c| c.size.map(|s| (s / texel).ceil() as usize + 1 + 2 * PAD))
        .collect();
    let area: usize = dims.iter().map(|d| d[0] * d[1]).sum();
    let widest = dims.iter().map(|d| d[0]).max().unwrap_or(1);
    let w = widest.max(((area as f32 * 1.15).sqrt() as usize).next_multiple_of(4));
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(dims[i][1]), i));
    let mut at = vec![[0usize; 2]; charts.len()];
    let (mut x, mut y, mut shelf) = (0, 0, 0);
    for i in order {
        let [cw, ch] = dims[i];
        if x + cw > w {
            x = 0;
            y += shelf;
            shelf = 0;
        }
        at[i] = [x, y];
        x += cw;
        shelf = shelf.max(ch);
    }
    (at, w, (y + shelf).next_multiple_of(4))
}

/// Hornea la textura de `mesh` con los colores de `field`. `texel` es el lado
/// de un texel en metros; crece si la imagen no cabe en 4096 px.
pub fn bake(mesh: &Mesh, field: &ColorField, texel: f32) -> Option<Texture> {
    if mesh.is_empty() {
        return None;
    }
    let charts = charts(mesh);
    let mut texel = texel;
    let (at, w, h) = loop {
        let r = pack(&charts, texel);
        if r.1 <= MAX_SIZE && r.2 <= MAX_SIZE {
            break r;
        }
        texel *= 1.25;
        if texel > 1.0 {
            return None;
        }
    };
    let mut uv = vec![[[0f32; 2]; 3]; mesh.indices.len()];
    // Punto de la superficie que corresponde a cada texel.
    let mut points = vec![Vec3::NAN; w * h];
    for (c, o) in charts.iter().zip(&at) {
        for (&t, flat) in c.tris.iter().zip(&c.flat) {
            let px = flat.map(|p| {
                [
                    o[0] as f32 + PAD as f32 + 0.5 + p[0] / texel,
                    o[1] as f32 + PAD as f32 + 0.5 + p[1] / texel,
                ]
            });
            uv[t as usize] = px.map(|p| [p[0] / w as f32, p[1] / h as f32]);
            let pos = mesh.indices[t as usize].map(|i| mesh.positions[i as usize]);
            raster(&px, w, h, |i, b, inside| {
                if inside || !points[i].is_finite() {
                    points[i] = pos[0] * b[0] + pos[1] * b[1] + pos[2] * b[2];
                }
            });
        }
    }
    let mut rgb = vec![0u8; w * h * 3];
    par_rows(&mut rgb, w * 3, |y0, rows| {
        for (i, o) in rows.chunks_mut(3).enumerate() {
            let p = points[y0 * w + i];
            let c = p.is_finite().then(|| field.sample(p)).flatten();
            o.copy_from_slice(&c.unwrap_or(NO_COLOR));
        }
    });
    Some(Texture { w, h, rgb, uv })
}

/// Recorre los texels del triángulo más un margen de ~1 px (así los bordes del
/// parche tienen color al interpolar). Da las baricéntricas ya acotadas.
fn raster(p: &[[f32; 2]; 3], w: usize, h: usize, mut f: impl FnMut(usize, [f32; 3], bool)) {
    let area =
        (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
    let range = |a: usize, max: usize| {
        let lo = p.iter().map(|c| c[a]).fold(f32::MAX, f32::min);
        let hi = p.iter().map(|c| c[a]).fold(f32::MIN, f32::max);
        (
            (lo - 1.5).max(0.0) as usize,
            ((hi + 1.5).max(0.0) as usize + 1).min(max),
        )
    };
    let ((x0, x1), (y0, y1)) = (range(0, w), range(1, h));
    for y in y0..y1 {
        for x in x0..x1 {
            let q = [x as f32 + 0.5, y as f32 + 0.5];
            let edge = |a: [f32; 2], b: [f32; 2]| {
                (a[0] - q[0]) * (b[1] - q[1]) - (b[0] - q[0]) * (a[1] - q[1])
            };
            let mut b = if area.abs() > 1e-9 {
                [
                    edge(p[1], p[2]) / area,
                    edge(p[2], p[0]) / area,
                    edge(p[0], p[1]) / area,
                ]
            } else {
                [1.0 / 3.0; 3]
            };
            let inside = b.iter().all(|&v| v >= 0.0);
            if !inside {
                b = b.map(|v| v.max(0.0));
                let s: f32 = b.iter().sum();
                b = b.map(|v| v / s);
                let near = [0, 1].map(|a| b[0] * p[0][a] + b[1] * p[1][a] + b[2] * p[2][a]);
                if (near[0] - q[0]).powi(2) + (near[1] - q[1]).powi(2) > 2.6 {
                    continue;
                }
            }
            f(y * w + x, b, inside);
        }
    }
}

impl Texture {
    /// Color en una coordenada (texel más cercano), para el visor.
    #[inline]
    pub fn at(&self, u: f32, v: f32) -> [u8; 3] {
        let x = ((u * self.w as f32) as usize).min(self.w - 1);
        let y = ((v * self.h as f32) as usize).min(self.h - 1);
        let i = (y * self.w + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }
}
