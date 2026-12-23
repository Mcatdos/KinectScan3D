//! Raycasting del volumen TSDF: genera los mapas del modelo para el ICP y la
//! vista previa sombreada.

use crate::camera::Intrinsics;
use crate::math::{Pose, Vec3};
use crate::par::num_threads;
use crate::tsdf::TsdfVolume;

pub struct RaycastResult {
    pub intr: Intrinsics,
    pub pose: Pose,
    /// Puntos de superficie en coordenadas de mundo (NaN = sin impacto).
    pub vertices: Vec<Vec3>,
    /// Normales en mundo.
    pub normals: Vec<Vec3>,
    pub colors: Vec<[u8; 3]>,
}

/// Punto exacto del cruce por cero cerca de `[t0, t1]`. El vóxel más cercano
/// solo dice que hay un cruce por ahí; se camina sobre la distancia
/// interpolada hasta encerrarlo y se resuelve la recta.
fn refine(vol: &TsdfVolume, o: Vec3, dir: Vec3, t0: f32, t1: f32) -> Option<f32> {
    let h = vol.voxel * 0.5;
    let at = |t: f32| vol.sample_trilinear(o + dir * t);
    let mut prev: Option<(f32, f32)> = None;
    let mut t = t0.max(t1 - 3.0 * vol.voxel) - vol.voxel;
    while t <= t1 + 2.0 * vol.voxel {
        let v = at(t);
        if let (Some((pt, pv)), Some(v)) = (prev, v) {
            if pv >= 0.0 && v < 0.0 {
                return Some(pt + (t - pt) * pv / (pv - v));
            }
        }
        prev = v.map(|v| (t, v));
        t += h;
    }
    None
}

pub fn raycast(
    vol: &TsdfVolume,
    intr: &Intrinsics,
    pose: &Pose,
    with_color: bool,
) -> RaycastResult {
    let (w, h) = (intr.width, intr.height);
    let n = w * h;
    let mut vertices = vec![Vec3::NAN; n];
    let mut normals = vec![Vec3::NAN; n];
    let mut colors = if with_color {
        vec![[0u8; 3]; n]
    } else {
        Vec::new()
    };

    let (mut bmin, mut bmax) = vol.aabb();
    // Margen para que la interpolación trilineal no salga del volumen.
    let m = Vec3::splat(vol.voxel * 1.5);
    bmin += m;
    bmax -= m;
    let trunc = vol.trunc;
    let voxel = vol.voxel;
    let o = pose.t;

    let nt = num_threads().min(h.max(1));
    let rows_per = h.div_ceil(nt).max(1);
    let chunk = rows_per * w;

    let trace = |u: usize, v: usize| -> Option<(Vec3, Vec3)> {
        let dc = Vec3::new(
            (u as f32 - intr.cx) / intr.fx,
            (v as f32 - intr.cy) / intr.fy,
            1.0,
        )
        .normalized();
        let dir = pose.rotate(dc);
        // Intersección rayo-caja (método de slabs).
        let mut t0 = 0.0f32;
        let mut t1 = f32::MAX;
        for a in 0..3 {
            let d = dir.get(a);
            let (lo, hi, oo) = (bmin.get(a), bmax.get(a), o.get(a));
            if d.abs() < 1e-9 {
                if oo < lo || oo > hi {
                    return None;
                }
                continue;
            }
            let inv = 1.0 / d;
            let (mut ta, mut tb) = ((lo - oo) * inv, (hi - oo) * inv);
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
        }
        if t1 <= t0 {
            return None;
        }
        let mut t = t0.max(0.1);
        let mut prev: Option<f32> = None;
        let mut prev_t = t;
        while t < t1 {
            let p = o + dir * t;
            if let Some(skip) = vol.empty_skip(p, dir) {
                t += skip;
                // Libre u observado, según el último vóxel antes de salir: lo
                // no observado no puede contar como "afuera".
                prev = vol.sample_nearest(o + dir * (t - voxel * 0.05));
                prev_t = t;
                t += voxel * 0.05;
                continue;
            }
            let val = vol.sample_nearest(p);
            if let (Some(pv), Some(cv)) = (prev, val) {
                if pv > 0.0 && cv < 0.0 {
                    let th = refine(vol, o, dir, prev_t, t)?;
                    let hit = o + dir * th;
                    let g = vol.gradient(hit)?;
                    let nrm = g.normalized();
                    if nrm.norm2() < 0.5 || nrm.dot(dir) > 0.0 {
                        return None;
                    }
                    return Some((hit, nrm));
                }
                if pv < 0.0 && cv > 0.0 {
                    // Cara trasera: no hay superficie visible.
                    return None;
                }
            }
            let step = match val {
                Some(v) if v > 0.0 => (v * trunc * 0.8).max(voxel * 0.5),
                Some(_) => voxel * 0.5,
                None => trunc * 0.8,
            };
            prev = val;
            prev_t = t;
            t += step;
        }
        None
    };

    std::thread::scope(|s| {
        let mut col_chunks: Vec<Option<&mut [[u8; 3]]>> = if with_color {
            colors.chunks_mut(chunk).map(Some).collect()
        } else {
            (0..nt).map(|_| None).collect()
        };
        for (ci, (vs, ns)) in vertices
            .chunks_mut(chunk)
            .zip(normals.chunks_mut(chunk))
            .enumerate()
        {
            let cs = col_chunks.get_mut(ci).and_then(|c| c.take());
            let trace = &trace;
            s.spawn(move || {
                let mut cs = cs;
                let y0 = ci * rows_per;
                for i in 0..vs.len() {
                    let (u, v) = (i % w, y0 + i / w);
                    if let Some((p, nrm)) = trace(u, v) {
                        vs[i] = p;
                        ns[i] = nrm;
                        if let Some(cs) = cs.as_deref_mut() {
                            cs[i] = vol.sample_color(p);
                        }
                    }
                }
            });
        }
    });

    RaycastResult {
        intr: *intr,
        pose: *pose,
        vertices,
        normals,
        colors,
    }
}

/// Imagen RGB sombreada a partir de un raycast (vista previa tipo KinectFusion).
pub fn shade(rc: &RaycastResult, use_color: bool) -> Vec<u8> {
    let n = rc.vertices.len();
    let mut out = vec![0u8; n * 3];
    let cam = rc.pose.t;
    let light = cam + rc.pose.rotate(Vec3::new(0.3, -0.5, 0.0));
    for i in 0..n {
        let p = rc.vertices[i];
        let o = &mut out[i * 3..i * 3 + 3];
        if !p.is_finite() {
            let y = i / rc.intr.width;
            let g = 26 + (y * 20 / rc.intr.height.max(1)) as u8;
            o.copy_from_slice(&[g, g, g + 6]);
            continue;
        }
        let nrm = rc.normals[i];
        let l = (light - p).normalized();
        let diff = nrm.dot(l).max(0.0);
        let view = (cam - p).normalized();
        let half = (l + view).normalized();
        let spec = nrm.dot(half).max(0.0).powf(24.0) * 0.25;
        let base = if use_color && !rc.colors.is_empty() {
            let c = rc.colors[i];
            [c[0] as f32, c[1] as f32, c[2] as f32]
        } else {
            [205.0, 200.0, 190.0]
        };
        let k = 0.25 + 0.75 * diff;
        for c in 0..3 {
            o[c] = (base[c] * k + 255.0 * spec).min(255.0) as u8;
        }
    }
    out
}
