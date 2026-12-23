//! Seguimiento de la cámara con ICP punto-a-plano (fotograma contra modelo),
//! con asociación proyectiva y pirámide de resolución.

use crate::camera::Intrinsics;
use crate::depth::{normal_map, DepthImage};
use crate::math::{solve6, Pose, Vec3};
use crate::par::par_reduce;
use crate::raycast::RaycastResult;

pub struct FrameLevel {
    pub intr: Intrinsics,
    pub vertices: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

impl FrameLevel {
    pub fn from_depth(depth: &DepthImage, intr: &Intrinsics) -> Self {
        let vertices = depth.vertex_map(intr);
        let normals = normal_map(&vertices, depth.w, depth.h);
        FrameLevel {
            intr: *intr,
            vertices,
            normals,
        }
    }
    pub fn valid_count(&self) -> usize {
        self.normals.iter().filter(|n| n.is_finite()).count()
    }
}

#[derive(Clone, Debug)]
pub struct IcpParams {
    /// Iteraciones por nivel, del más fino al más grueso.
    pub iterations: [usize; 3],
    /// Distancia máxima de correspondencia en el nivel fino (m).
    pub dist_thresh: f32,
    pub angle_thresh_deg: f32,
    /// Umbral de Huber (m).
    pub huber: f32,
    /// Fracción mínima de puntos que deben encajar con el modelo.
    pub min_overlap: f32,
    /// Error máximo aceptado (m). Fusionar una pose mala arruina el modelo.
    pub max_rmse: f32,
}

const LM_DAMPING: f64 = 1e-4;

/// Centro y radio (RMS) de los puntos visibles, en el mundo.
fn extent(level: &FrameLevel, pose: &Pose) -> (Vec3, f32) {
    let pts = || level.vertices.iter().filter(|v| v.is_finite());
    let n = pts().count().max(1) as f32;
    let c = pts().fold(Vec3::ZERO, |a, &v| a + v) * (1.0 / n);
    let r2 = pts().map(|&v| (v - c).norm2()).sum::<f32>() / n;
    (pose.transform(c), r2.sqrt().max(0.01))
}

impl Default for IcpParams {
    fn default() -> Self {
        IcpParams {
            iterations: [8, 6, 5],
            dist_thresh: 0.04,
            angle_thresh_deg: 35.0,
            huber: 0.008,
            min_overlap: 0.3,
            max_rmse: 0.012,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IcpResult {
    pub pose: Pose,
    pub inliers: usize,
    pub valid: usize,
    pub rmse: f32,
    pub ok: bool,
}

impl IcpResult {
    pub fn overlap(&self) -> f32 {
        self.inliers as f32 / self.valid.max(1) as f32
    }
}

struct Acc {
    ata: [[f64; 6]; 6],
    atb: [f64; 6],
    err: f64,
    n: usize,
}

impl Acc {
    fn new() -> Self {
        Acc {
            ata: [[0.0; 6]; 6],
            atb: [0.0; 6],
            err: 0.0,
            n: 0,
        }
    }
    fn merge(mut self, o: Acc) -> Acc {
        for i in 0..6 {
            for j in 0..6 {
                self.ata[i][j] += o.ata[i][j];
            }
            self.atb[i] += o.atb[i];
        }
        self.err += o.err;
        self.n += o.n;
        self
    }
}

/// `levels[0]` es el nivel más fino. `init` es la estimación inicial de la pose.
pub fn track(
    levels: &[FrameLevel],
    model: &RaycastResult,
    init: Pose,
    params: &IcpParams,
) -> IcpResult {
    let mut pose = init;
    let model_w2c = model.pose.inverse();
    let cos_th = params.angle_thresh_deg.to_radians().cos();
    let mut last = Acc::new();
    let mut valid_fine = 0;
    // Girar alrededor del objeto (no del origen) y medir el giro en su escala
    // deja el sistema bien condicionado.
    let (center, radius) = extent(&levels[levels.len() - 1], &init);

    for lvl in (0..levels.len().min(3)).rev() {
        let level = &levels[lvl];
        let dist_th = params.dist_thresh * (1.0 + 0.5 * lvl as f32);
        let iters = params.iterations[lvl];
        let n = level.vertices.len();
        if lvl == 0 {
            valid_fine = level.valid_count();
        }
        for _ in 0..iters {
            let cur = pose;
            let acc = par_reduce(
                n,
                Acc::new,
                |acc, i| {
                    let v = level.vertices[i];
                    let nc = level.normals[i];
                    if !nc.is_finite() || !v.is_finite() {
                        return;
                    }
                    let p = cur.transform(v);
                    let nw = cur.rotate(nc);
                    let pm = model_w2c.transform(p);
                    let Some(j) = model.intr.project_px(pm) else {
                        return;
                    };
                    let q = model.vertices[j];
                    if !q.is_finite() {
                        return;
                    }
                    let nq = model.normals[j];
                    let diff = p - q;
                    if diff.norm2() > dist_th * dist_th || nw.dot(nq) < cos_th {
                        return;
                    }
                    let e = nq.dot(diff) as f64;
                    let c = ((p - center) * (1.0 / radius)).cross(nq);
                    let jrow = [
                        c.x as f64,
                        c.y as f64,
                        c.z as f64,
                        nq.x as f64,
                        nq.y as f64,
                        nq.z as f64,
                    ];
                    let k = params.huber as f64;
                    let wgt = if e.abs() <= k { 1.0 } else { k / e.abs() };
                    for a in 0..6 {
                        let wa = wgt * jrow[a];
                        for b in a..6 {
                            acc.ata[a][b] += wa * jrow[b];
                        }
                        acc.atb[a] -= wa * e;
                    }
                    acc.err += e * e;
                    acc.n += 1;
                },
                Acc::merge,
            );
            let mut acc = acc;
            for a in 0..6 {
                for b in 0..a {
                    acc.ata[a][b] = acc.ata[b][a];
                }
            }
            if acc.n < 50 {
                last = acc;
                break;
            }
            // Levenberg-Marquardt: en superficies lisas (pared, esfera, cilindro)
            // hay direcciones sin información; sin esto el ruido las arrastra.
            let lambda = LM_DAMPING * acc.n as f64;
            for a in 0..6 {
                acc.ata[a][a] += lambda;
            }
            let Some(mut xi) = solve6(&acc.ata, &acc.atb) else {
                last = acc;
                break;
            };
            for v in xi.iter_mut().take(3) {
                *v /= radius as f64;
            }
            // Rotación alrededor de `center`: T(c) · exp · T(-c).
            let mut delta = Pose::exp(xi);
            delta.t += center - delta.rotate(center);
            pose = delta.compose(&pose);
            pose.r = pose.r.orthonormalized();
            let step = xi.iter().map(|v| v * v).sum::<f64>().sqrt();
            last = acc;
            if step < 1e-6 {
                break;
            }
        }
    }

    let rmse = if last.n > 0 {
        (last.err / last.n as f64).sqrt() as f32
    } else {
        f32::INFINITY
    };
    let ratio = if valid_fine > 0 {
        last.n as f32 / valid_fine as f32
    } else {
        0.0
    };
    let moved_t = pose.translation_to(&init);
    let moved_r = pose.rotation_to(&init);
    let ok = last.n >= 300
        && ratio > params.min_overlap
        && rmse < params.max_rmse
        && moved_t < 0.15
        && moved_r < 25f32.to_radians()
        && pose.t.is_finite();
    IcpResult {
        pose,
        inliers: last.n,
        valid: valid_fine,
        rmse,
        ok,
    }
}
