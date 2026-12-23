//! Preprocesado de imágenes de profundidad.

use crate::camera::Intrinsics;
use crate::math::{Pose, Vec3};
use crate::par::par_rows;

/// Imagen de profundidad en metros. 0 = inválido.
#[derive(Clone, Debug)]
pub struct DepthImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl DepthImage {
    /// Convierte milímetros a metros recortando al rango [near, far].
    pub fn from_mm(mm: &[u16], w: usize, h: usize, near: f32, far: f32) -> Self {
        assert!(mm.len() >= w * h, "imagen de profundidad incompleta");
        let data = mm[..w * h]
            .iter()
            .map(|&d| {
                let m = d as f32 * 0.001;
                if d == 0 || m < near || m > far {
                    0.0
                } else {
                    m
                }
            })
            .collect();
        DepthImage { w, h, data }
    }

    pub fn valid_count(&self) -> usize {
        self.data.iter().filter(|&&d| d > 0.0).count()
    }

    /// Invalida los puntos que, vistos desde `pose`, caen fuera de la caja dada.
    pub fn clip_to_box(&mut self, intr: &Intrinsics, pose: &Pose, bmin: Vec3, bmax: Vec3) {
        let w = self.w;
        par_rows(&mut self.data, w, |y0, rows| {
            for (ry, row) in rows.chunks_mut(w).enumerate() {
                let v = (y0 + ry) as f32;
                for (u, d) in row.iter_mut().enumerate() {
                    if *d <= 0.0 {
                        continue;
                    }
                    let p = pose.transform(intr.unproject(u as f32, v, *d));
                    if p.x < bmin.x
                        || p.y < bmin.y
                        || p.z < bmin.z
                        || p.x > bmax.x
                        || p.y > bmax.y
                        || p.z > bmax.z
                    {
                        *d = 0.0;
                    }
                }
            }
        });
    }

    /// Elimina "píxeles voladores": puntos en bordes de discontinuidad que
    /// quedan a media distancia entre el objeto y el fondo.
    pub fn remove_flying_pixels(&mut self, rel_thresh: f32) {
        let (w, h) = (self.w, self.h);
        let src = self.data.clone();
        par_rows(&mut self.data, w, |y0, rows| {
            for (ry, row) in rows.chunks_mut(w).enumerate() {
                let y = y0 + ry;
                for (x, d) in row.iter_mut().enumerate() {
                    let c = src[y * w + x];
                    if c <= 0.0 {
                        continue;
                    }
                    let th = rel_thresh * c;
                    let mut bad = false;
                    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            continue;
                        }
                        let n = src[ny as usize * w + nx as usize];
                        if n > 0.0 && (n - c).abs() > th {
                            bad = true;
                            break;
                        }
                    }
                    if bad {
                        *d = 0.0;
                    }
                }
            }
        });
    }

    /// Erosiona la máscara de validez: borra píxeles junto a huecos. Los bordes
    /// de siluetas en el Kinect suelen tener profundidad poco fiable.
    pub fn erode_invalid(&mut self, radius: usize) {
        if radius == 0 {
            return;
        }
        let (w, h) = (self.w, self.h);
        let src = self.data.clone();
        let r = radius as i32;
        par_rows(&mut self.data, w, |y0, rows| {
            for (ry, row) in rows.chunks_mut(w).enumerate() {
                let y = (y0 + ry) as i32;
                for (x, d) in row.iter_mut().enumerate() {
                    if *d <= 0.0 {
                        continue;
                    }
                    'outer: for dy in -r..=r {
                        for dx in -r..=r {
                            let nx = x as i32 + dx;
                            let ny = y + dy;
                            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                                continue;
                            }
                            if src[ny as usize * w + nx as usize] <= 0.0 {
                                *d = 0.0;
                                break 'outer;
                            }
                        }
                    }
                }
            }
        });
    }

    /// Hasta dónde está libre cada rayo según la profundidad cruda: el mínimo
    /// de su vecindad 5x5, para no morder el borde del objeto. 0 = sin dato.
    pub fn free_space(mm: &[u16], w: usize, h: usize) -> Self {
        let min5 = |a: [u16; 5]| a.into_iter().filter(|&d| d > 0).min().unwrap_or(0);
        let mut tmp = vec![0u16; w * h];
        par_rows(&mut tmp, w, |y0, rows| {
            for (ry, row) in rows.chunks_mut(w).enumerate() {
                let src = &mm[(y0 + ry) * w..(y0 + ry + 1) * w];
                for (x, o) in row.iter_mut().enumerate() {
                    let at = |k: usize| src[(x + k).saturating_sub(2).min(w - 1)];
                    *o = min5([at(0), at(1), at(2), at(3), at(4)]);
                }
            }
        });
        let mut data = vec![0f32; w * h];
        par_rows(&mut data, w, |y0, rows| {
            for (ry, row) in rows.chunks_mut(w).enumerate() {
                let y = y0 + ry;
                for (x, o) in row.iter_mut().enumerate() {
                    if mm[y * w + x] == 0 {
                        continue;
                    }
                    let at = |k: usize| tmp[(y + k).saturating_sub(2).min(h - 1) * w + x];
                    *o = min5([at(0), at(1), at(2), at(3), at(4)]) as f32 * 0.001;
                }
            }
        });
        DepthImage { w, h, data }
    }

    /// Filtro bilateral: suaviza el ruido sin borrar los bordes.
    pub fn bilateral(&self, radius: i32, sigma_px: f32, sigma_m: f32) -> DepthImage {
        let (w, h) = (self.w, self.h);
        let mut out = vec![0.0f32; w * h];
        let inv_s = -0.5 / (sigma_px * sigma_px);
        let inv_d = -0.5 / (sigma_m * sigma_m);
        let src = &self.data;
        par_rows(&mut out, w, |y0, rows| {
            for (ry, row) in rows.chunks_mut(w).enumerate() {
                let y = (y0 + ry) as i32;
                for (x, o) in row.iter_mut().enumerate() {
                    let c = src[y as usize * w + x];
                    if c <= 0.0 {
                        continue;
                    }
                    let mut sum = 0.0;
                    let mut wsum = 0.0;
                    for dy in -radius..=radius {
                        let ny = y + dy;
                        if ny < 0 || ny >= h as i32 {
                            continue;
                        }
                        for dx in -radius..=radius {
                            let nx = x as i32 + dx;
                            if nx < 0 || nx >= w as i32 {
                                continue;
                            }
                            let n = src[ny as usize * w + nx as usize];
                            if n <= 0.0 {
                                continue;
                            }
                            let dd = n - c;
                            let wgt = ((dx * dx + dy * dy) as f32 * inv_s + dd * dd * inv_d).exp();
                            sum += n * wgt;
                            wsum += wgt;
                        }
                    }
                    *o = sum / wsum;
                }
            }
        });
        DepthImage { w, h, data: out }
    }

    /// Reduce a la mitad promediando solo vecinos de profundidad parecida.
    pub fn downsample(&self) -> DepthImage {
        let (w2, h2) = (self.w / 2, self.h / 2);
        let mut data = vec![0.0f32; w2 * h2];
        for y in 0..h2 {
            for x in 0..w2 {
                let mut vals = [0.0f32; 4];
                let mut n = 0;
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let d = self.data[(2 * y + dy) * self.w + 2 * x + dx];
                    if d > 0.0 {
                        vals[n] = d;
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                let reference = vals[..n].iter().cloned().fold(f32::MAX, f32::min);
                let th = 0.03 * reference;
                let (mut s, mut c) = (0.0, 0);
                for &v in &vals[..n] {
                    if v - reference <= th {
                        s += v;
                        c += 1;
                    }
                }
                data[y * w2 + x] = s / c as f32;
            }
        }
        DepthImage { w: w2, h: h2, data }
    }

    /// Mapa de vértices en coordenadas de cámara (NaN = inválido).
    pub fn vertex_map(&self, intr: &Intrinsics) -> Vec<Vec3> {
        let mut out = vec![Vec3::NAN; self.w * self.h];
        let w = self.w;
        par_rows(&mut out, w, |y0, rows| {
            for (i, o) in rows.iter_mut().enumerate() {
                let d = self.data[y0 * w + i];
                if d > 0.0 {
                    *o = intr.unproject((i % w) as f32, (y0 + i / w) as f32, d);
                }
            }
        });
        out
    }
}

/// Normales por diferencias centrales, orientadas hacia la cámara.
pub fn normal_map(verts: &[Vec3], w: usize, h: usize) -> Vec<Vec3> {
    let mut out = vec![Vec3::NAN; w * h];
    if w < 3 || h < 3 {
        return out;
    }
    par_rows(&mut out, w, |y0, rows| {
        for (i, o) in rows.iter_mut().enumerate() {
            let (x, y) = (i % w, y0 + i / w);
            if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                continue;
            }
            let c = verts[y * w + x];
            if !c.is_finite() {
                continue;
            }
            let l = verts[y * w + x - 1];
            let r = verts[y * w + x + 1];
            let u = verts[(y - 1) * w + x];
            let d = verts[(y + 1) * w + x];
            if !(l.is_finite() && r.is_finite() && u.is_finite() && d.is_finite()) {
                continue;
            }
            let lim = 0.05 * c.z;
            if (r - l).norm() > 2.0 * lim || (d - u).norm() > 2.0 * lim {
                continue;
            }
            let mut n = (r - l).cross(d - u).normalized();
            if n.norm2() < 0.5 {
                continue;
            }
            if n.dot(c) > 0.0 {
                n = -n;
            }
            *o = n;
        }
    });
    out
}

/// Nitidez de una imagen RGB (varianza del laplaciano sobre la imagen a mitad
/// de resolución). Sirve para escoger los fotogramas menos borrosos.
pub fn sharpness(rgb: &[u8], w: usize, h: usize) -> f32 {
    let (w2, h2) = (w / 2, h / 2);
    if w2 < 3 || h2 < 3 || rgb.len() < w * h * 3 {
        return 0.0;
    }
    let mut g = vec![0.0f32; w2 * h2];
    for y in 0..h2 {
        for x in 0..w2 {
            let i = ((2 * y) * w + 2 * x) * 3;
            g[y * w2 + x] =
                0.299 * rgb[i] as f32 + 0.587 * rgb[i + 1] as f32 + 0.114 * rgb[i + 2] as f32;
        }
    }
    let (mut s, mut s2, mut n) = (0.0f64, 0.0f64, 0usize);
    for y in 1..h2 - 1 {
        for x in 1..w2 - 1 {
            let c = g[y * w2 + x];
            let lap =
                g[y * w2 + x - 1] + g[y * w2 + x + 1] + g[(y - 1) * w2 + x] + g[(y + 1) * w2 + x]
                    - 4.0 * c;
            s += lap as f64;
            s2 += (lap * lap) as f64;
            n += 1;
        }
    }
    let mean = s / n as f64;
    (s2 / n as f64 - mean * mean) as f32
}
