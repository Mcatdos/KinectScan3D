//! Volumen TSDF (función de distancia con signo truncada) con color por vóxel.

use crate::camera::Intrinsics;
use crate::depth::DepthImage;
use crate::math::{Pose, Vec3};
use crate::par::num_threads;
use std::sync::atomic::{AtomicBool, Ordering};

pub const TSDF_SCALE: f32 = 32767.0;
/// Peso que aporta una observación completa.
pub const WEIGHT_ONE: f32 = 64.0;
/// Peso de "aquí no hay nada" cuando lo dice el fondo.
const FREE_WEIGHT: f32 = 1.5 * WEIGHT_ONE;
/// Tope del promedio de color: con 8 bits, promediar más frena cualquier cambio.
const MAX_COLOR_WEIGHT: u8 = 24;

/// Rango de `x` de una fila de vóxeles que puede proyectarse en la imagen.
fn visible_span(p0: Vec3, dx: Vec3, nx: usize, intr: &Intrinsics) -> Option<(usize, usize)> {
    let (mut lo, mut hi) = (0.0f32, nx as f32);
    // Cada borde de la imagen es un semiespacio  a·p >= 0  (con 1 px de margen).
    let (w, h) = (intr.width as f32, intr.height as f32);
    let planes = [
        Vec3::new(intr.fx, 0.0, intr.cx + 1.5),
        Vec3::new(-intr.fx, 0.0, w + 0.5 - intr.cx),
        Vec3::new(0.0, intr.fy, intr.cy + 1.5),
        Vec3::new(0.0, -intr.fy, h + 0.5 - intr.cy),
    ];
    for a in planes {
        let (v0, dv) = (a.dot(p0), a.dot(dx));
        if dv.abs() < 1e-9 {
            if v0 < 0.0 {
                return None;
            }
        } else if dv > 0.0 {
            lo = lo.max(-v0 / dv);
        } else {
            hi = hi.min(-v0 / dv);
        }
    }
    let a = (lo - 1.0).max(0.0) as usize;
    let b = ((hi + 2.0).max(0.0) as usize).min(nx);
    (a < b).then_some((a, b))
}

pub struct TsdfVolume {
    pub dims: [usize; 3],
    pub voxel: f32,
    pub origin: Vec3,
    pub trunc: f32,
    pub max_weight: u16,
    pub tsdf: Vec<i16>,
    pub weight: Vec<u16>,
    /// RGB + número de observaciones de color (0 = sin color).
    pub color: Vec<[u8; 4]>,
    /// Bloques de `BRICK`³ vóxeles que alguna vez tuvieron superficie cerca;
    /// el raycast se salta los demás de un paso.
    bricks: Vec<AtomicBool>,
}

const BRICK: usize = 8;

impl TsdfVolume {
    pub fn new(dims: [usize; 3], voxel: f32, origin: Vec3, trunc: f32, max_weight: u16) -> Self {
        let n = dims[0] * dims[1] * dims[2];
        TsdfVolume {
            dims,
            voxel,
            origin,
            trunc,
            max_weight: (max_weight.max(1) as f32 * WEIGHT_ONE).min(65_535.0) as u16,
            tsdf: vec![TSDF_SCALE as i16; n],
            weight: vec![0; n],
            color: vec![[0; 4]; n],
            bricks: (0..dims.iter().map(|d| d.div_ceil(BRICK)).product())
                .map(|_| AtomicBool::new(false))
                .collect(),
        }
    }

    /// Memoria aproximada en bytes para unas dimensiones.
    pub fn memory_bytes(dims: [usize; 3]) -> usize {
        dims[0] * dims[1] * dims[2] * (2 + 2 + 4)
    }

    pub fn reset(&mut self) {
        self.tsdf.fill(TSDF_SCALE as i16);
        self.weight.fill(0);
        self.color.fill([0; 4]);
        for b in self.bricks.iter_mut() {
            *b.get_mut() = false;
        }
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.dims[0] * (y + self.dims[1] * z)
    }

    pub fn size_m(&self) -> Vec3 {
        Vec3::new(
            self.dims[0] as f32 * self.voxel,
            self.dims[1] as f32 * self.voxel,
            self.dims[2] as f32 * self.voxel,
        )
    }

    pub fn aabb(&self) -> (Vec3, Vec3) {
        (self.origin, self.origin + self.size_m())
    }

    /// Centro (en mundo) del vóxel de rejilla (x, y, z).
    #[inline]
    pub fn voxel_center(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.origin
            + Vec3::new(
                (x as f32 + 0.5) * self.voxel,
                (y as f32 + 0.5) * self.voxel,
                (z as f32 + 0.5) * self.voxel,
            )
    }

    /// Vóxeles observados cerca de la superficie (|tsdf| < 0.5): mide cuánta
    /// superficie se ha capturado, sin contar el espacio vacío.
    pub fn surface_voxels(&self) -> usize {
        let lim = (0.5 * TSDF_SCALE) as i16;
        self.tsdf
            .iter()
            .zip(self.weight.iter())
            .filter(|(&t, &w)| w > 0 && t.abs() < lim)
            .count()
    }

    pub fn observed_voxels(&self) -> usize {
        self.weight.iter().filter(|&&w| w > 0).count()
    }

    /// Integra un fotograma de profundidad (y opcionalmente color alineado).
    ///
    /// `background` es la distancia hasta la que el rayo está libre donde
    /// `depth` no tiene objeto (ver `DepthImage::free_space`): borra el ruido
    /// flotante que quedó delante del fondo.
    pub fn integrate(
        &mut self,
        depth: &DepthImage,
        background: Option<&DepthImage>,
        rgb: Option<&[u8]>,
        intr: &Intrinsics,
        cam_to_world: &Pose,
    ) {
        let [nx, ny, nz] = self.dims;
        let slice = nx * ny;
        let nt = num_threads().min(nz.max(1));
        let zs_per = nz.div_ceil(nt).max(1);
        let w2c = cam_to_world.inverse();
        let dx = w2c.r.col(0) * self.voxel;
        let (voxel, origin, trunc, maxw) = (self.voxel, self.origin, self.trunc, self.max_weight);
        let rgb = rgb.filter(|c| c.len() >= depth.w * depth.h * 3);
        let (dw, dh) = (depth.w, depth.h);
        let (fx, fy, cx, cy) = (intr.fx, intr.fy, intr.cx, intr.cy);
        let ddata = &depth.data;
        let bg = background.map(|b| &b.data[..]);
        let bricks = &self.bricks[..];
        let (bnx, bny) = (nx.div_ceil(BRICK), ny.div_ceil(BRICK));
        let inv_trunc = 1.0 / trunc;
        let color_band = trunc * 0.6;
        // Detrás de la superficie el peso cae hasta casi cero: así la cara
        // trasera de una pieza delgada no se come a la delantera.
        let solid = trunc * 0.4;
        let inv_fade = 1.0 / (trunc - solid);

        std::thread::scope(|s| {
            for (ci, ((ts, ws), cs)) in self
                .tsdf
                .chunks_mut(slice * zs_per)
                .zip(self.weight.chunks_mut(slice * zs_per))
                .zip(self.color.chunks_mut(slice * zs_per))
                .enumerate()
            {
                s.spawn(move || {
                    let z0 = ci * zs_per;
                    let zcount = ts.len() / slice;
                    for zl in 0..zcount {
                        let z = z0 + zl;
                        for y in 0..ny {
                            let pw0 = origin
                                + Vec3::new(
                                    0.5 * voxel,
                                    (y as f32 + 0.5) * voxel,
                                    (z as f32 + 0.5) * voxel,
                                );
                            let pc0 = w2c.transform(pw0);
                            // Tramo de la fila que cae dentro de la imagen.
                            let Some((xa, xb)) = visible_span(pc0, dx, nx, intr) else {
                                continue;
                            };
                            let row = zl * slice + y * nx;
                            for x in xa..xb {
                                let p = pc0 + dx * x as f32;
                                if p.z <= 0.05 {
                                    continue;
                                }
                                let inv_z = 1.0 / p.z;
                                let uf = fx * p.x * inv_z + cx;
                                let vf = fy * p.y * inv_z + cy;
                                if uf < -0.5 || vf < -0.5 {
                                    continue;
                                }
                                let u = (uf + 0.5) as usize;
                                let v = (vf + 0.5) as usize;
                                if u >= dw || v >= dh {
                                    continue;
                                }
                                let pix = v * dw + u;
                                let i = row + x;
                                let d = ddata[pix];
                                let (tnew, wnew, sdf) = if d > 0.0 {
                                    let sdf = d - p.z;
                                    if sdf < -trunc {
                                        continue;
                                    }
                                    let k = if sdf < -solid {
                                        ((sdf + trunc) * inv_fade).max(0.05)
                                    } else {
                                        1.0
                                    };
                                    ((sdf * inv_trunc).min(1.0), k * WEIGHT_ONE, sdf)
                                } else {
                                    let Some(bg) = bg else { continue };
                                    if p.z >= bg[pix] - trunc {
                                        continue;
                                    }
                                    (1.0, FREE_WEIGHT, f32::MAX)
                                };
                                let w_old = ws[i] as f32;
                                if tnew >= 1.0 && ts[i] == TSDF_SCALE as i16 {
                                    // Espacio que ya estaba vacío: la mayoría.
                                    if ws[i] < maxw {
                                        ws[i] = (w_old + wnew + 0.5).min(maxw as f32) as u16;
                                    }
                                    continue;
                                }
                                let t_old = ts[i] as f32 * (1.0 / TSDF_SCALE);
                                let w_sum = w_old + wnew;
                                let t = (t_old * w_old + tnew * wnew) / w_sum;
                                ts[i] = (t * TSDF_SCALE).round() as i16;
                                bricks[x / BRICK + bnx * (y / BRICK + bny * (z / BRICK))]
                                    .store(true, Ordering::Relaxed);
                                ws[i] = (w_sum + 0.5).min(maxw as f32) as u16;
                                if let Some(rgb) = rgb {
                                    if sdf.abs() < color_band {
                                        // El color lleva su propio peso: el de la
                                        // distancia incluye fotogramas en los que
                                        // este vóxel aún no tenía color.
                                        let c = &rgb[pix * 3..pix * 3 + 3];
                                        let o = &mut cs[i];
                                        let cw = o[3] as f32;
                                        for k in 0..3 {
                                            o[k] = ((o[k] as f32 * cw + c[k] as f32) / (cw + 1.0)
                                                + 0.5)
                                                as u8;
                                        }
                                        o[3] = o[3].saturating_add(1).min(MAX_COLOR_WEIGHT);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    /// Coordenadas continuas de rejilla para un punto del mundo.
    #[inline]
    fn grid(&self, p: Vec3) -> Vec3 {
        (p - self.origin) * (1.0 / self.voxel) - Vec3::splat(0.5)
    }

    #[inline]
    pub fn value_at(&self, i: usize) -> Option<f32> {
        if self.weight[i] > 0 {
            Some(self.tsdf[i] as f32 * (1.0 / TSDF_SCALE))
        } else {
            None
        }
    }

    #[inline]
    pub fn sample_nearest(&self, p: Vec3) -> Option<f32> {
        let g = self.grid(p);
        let (x, y, z) = (g.x + 0.5, g.y + 0.5, g.z + 0.5);
        if x < 0.0 || y < 0.0 || z < 0.0 {
            return None;
        }
        let (x, y, z) = (x as usize, y as usize, z as usize);
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return None;
        }
        self.value_at(self.idx(x, y, z))
    }

    /// Si `p` está en un bloque sin superficie, distancia sobre `dir` (unitario)
    /// hasta salir de él.
    #[inline]
    pub fn empty_skip(&self, p: Vec3, dir: Vec3) -> Option<f32> {
        let g = (p - self.origin) * (1.0 / self.voxel);
        if g.x < 0.0 || g.y < 0.0 || g.z < 0.0 {
            return None;
        }
        let v = [g.x as usize, g.y as usize, g.z as usize];
        if (0..3).any(|a| v[a] >= self.dims[a]) {
            return None;
        }
        let b = v.map(|c| c / BRICK);
        let (bnx, bny) = (self.dims[0].div_ceil(BRICK), self.dims[1].div_ceil(BRICK));
        if self.bricks[b[0] + bnx * (b[1] + bny * b[2])].load(Ordering::Relaxed) {
            return None;
        }
        let mut t = f32::MAX;
        for (a, &cell) in b.iter().enumerate() {
            let d = dir.get(a);
            if d.abs() > 1e-9 {
                let edge = if d > 0.0 { cell + 1 } else { cell } * BRICK;
                t = t.min((edge as f32 - g.get(a)) / d);
            }
        }
        Some((t * self.voxel).max(0.0))
    }

    /// Interpolación trilineal; None si algún vecino no fue observado.
    pub fn sample_trilinear(&self, p: Vec3) -> Option<f32> {
        let g = self.grid(p);
        if g.x < 0.0 || g.y < 0.0 || g.z < 0.0 {
            return None;
        }
        let (x0, y0, z0) = (g.x as usize, g.y as usize, g.z as usize);
        if x0 + 1 >= self.dims[0] || y0 + 1 >= self.dims[1] || z0 + 1 >= self.dims[2] {
            return None;
        }
        let (fx, fy, fz) = (g.x - x0 as f32, g.y - y0 as f32, g.z - z0 as f32);
        let mut acc = 0.0;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let v = self.value_at(self.idx(x0 + dx, y0 + dy, z0 + dz))?;
                    let wx = if dx == 1 { fx } else { 1.0 - fx };
                    let wy = if dy == 1 { fy } else { 1.0 - fy };
                    let wz = if dz == 1 { fz } else { 1.0 - fz };
                    acc += v * wx * wy * wz;
                }
            }
        }
        Some(acc)
    }

    /// Gradiente de la TSDF (apunta hacia afuera de la superficie).
    pub fn gradient(&self, p: Vec3) -> Option<Vec3> {
        let h = self.voxel;
        let gx = self.sample_trilinear(p + Vec3::new(h, 0.0, 0.0))?
            - self.sample_trilinear(p - Vec3::new(h, 0.0, 0.0))?;
        let gy = self.sample_trilinear(p + Vec3::new(0.0, h, 0.0))?
            - self.sample_trilinear(p - Vec3::new(0.0, h, 0.0))?;
        let gz = self.sample_trilinear(p + Vec3::new(0.0, 0.0, h))?
            - self.sample_trilinear(p - Vec3::new(0.0, 0.0, h))?;
        Some(Vec3::new(gx, gy, gz))
    }

    /// Color interpolado usando solo los vóxeles que sí recibieron color.
    pub fn sample_color(&self, p: Vec3) -> [u8; 3] {
        let g = self.grid(p);
        let (bx, by, bz) = (g.x.floor(), g.y.floor(), g.z.floor());
        let (mut acc, mut wsum) = ([0f32; 3], 0f32);
        for c in 0..8 {
            let (x, y, z) = (
                bx + (c & 1) as f32,
                by + ((c >> 1) & 1) as f32,
                bz + ((c >> 2) & 1) as f32,
            );
            if x < 0.0 || y < 0.0 || z < 0.0 {
                continue;
            }
            let (xi, yi, zi) = (x as usize, y as usize, z as usize);
            if xi >= self.dims[0] || yi >= self.dims[1] || zi >= self.dims[2] {
                continue;
            }
            let v = self.color[self.idx(xi, yi, zi)];
            if v[3] == 0 {
                continue;
            }
            let w =
                (1.0 - (g.x - x).abs()) * (1.0 - (g.y - y).abs()) * (1.0 - (g.z - z).abs()) + 1e-4;
            for k in 0..3 {
                acc[k] += v[k] as f32 * w;
            }
            wsum += w;
        }
        if wsum <= 0.0 {
            return NO_COLOR;
        }
        acc.map(|a| (a / wsum + 0.5) as u8)
    }
}

/// Gris para la superficie que nunca recibió color.
pub const NO_COLOR: [u8; 3] = [150, 150, 150];
