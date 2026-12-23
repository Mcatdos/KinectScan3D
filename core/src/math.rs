//! Álgebra lineal mínima: vectores 3D, matrices 3x3 y poses rígidas.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const NAN: Vec3 = Vec3 {
        x: f32::NAN,
        y: f32::NAN,
        z: f32::NAN,
    };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }
    #[inline]
    pub fn splat(v: f32) -> Self {
        Vec3::new(v, v, v)
    }
    #[inline]
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn norm2(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn norm(self) -> f32 {
        self.norm2().sqrt()
    }
    #[inline]
    pub fn normalized(self) -> Vec3 {
        let n = self.norm();
        if n > 1e-12 {
            self * (1.0 / n)
        } else {
            Vec3::ZERO
        }
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    #[inline]
    pub fn min(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    #[inline]
    pub fn max(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    #[inline]
    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        self + (o - self) * t
    }
    #[inline]
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
    #[inline]
    pub fn to_f64(self) -> [f64; 3] {
        [self.x as f64, self.y as f64, self.z as f64]
    }
    #[inline]
    pub fn get(self, i: usize) -> f32 {
        match i {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    #[inline]
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}
impl Div<f32> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn div(self, s: f32) -> Vec3 {
        self * (1.0 / s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    #[inline]
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}
impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Vec3) {
        *self = *self + o;
    }
}
impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Vec3) {
        *self = *self - o;
    }
}

/// Matriz 3x3 por filas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub m: [[f32; 3]; 3],
}

impl Mat3 {
    pub const IDENTITY: Mat3 = Mat3 {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    pub fn from_cols(a: Vec3, b: Vec3, c: Vec3) -> Mat3 {
        Mat3 {
            m: [[a.x, b.x, c.x], [a.y, b.y, c.y], [a.z, b.z, c.z]],
        }
    }
    pub fn diag(a: f32, b: f32, c: f32) -> Mat3 {
        Mat3 {
            m: [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]],
        }
    }
    #[inline]
    pub fn col(&self, i: usize) -> Vec3 {
        Vec3::new(self.m[0][i], self.m[1][i], self.m[2][i])
    }
    #[inline]
    pub fn mul_vec(&self, v: Vec3) -> Vec3 {
        let m = &self.m;
        Vec3::new(
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        )
    }
    pub fn mul(&self, o: &Mat3) -> Mat3 {
        let mut r = [[0.0f32; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = (0..3).map(|k| self.m[i][k] * o.m[k][j]).sum();
            }
        }
        Mat3 { m: r }
    }
    pub fn transpose(&self) -> Mat3 {
        let m = &self.m;
        Mat3 {
            m: [
                [m[0][0], m[1][0], m[2][0]],
                [m[0][1], m[1][1], m[2][1]],
                [m[0][2], m[1][2], m[2][2]],
            ],
        }
    }
    /// Rotación a partir de un vector eje-ángulo (fórmula de Rodrigues).
    pub fn rodrigues(w: [f64; 3]) -> Mat3 {
        let theta = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        if theta < 1e-12 {
            // Aproximación de primer orden.
            return Mat3 {
                m: [
                    [1.0, -w[2] as f32, w[1] as f32],
                    [w[2] as f32, 1.0, -w[0] as f32],
                    [-w[1] as f32, w[0] as f32, 1.0],
                ],
            }
            .orthonormalized();
        }
        let k = [w[0] / theta, w[1] / theta, w[2] / theta];
        let (s, c) = theta.sin_cos();
        let v = 1.0 - c;
        let m = [
            [
                c + k[0] * k[0] * v,
                k[0] * k[1] * v - k[2] * s,
                k[0] * k[2] * v + k[1] * s,
            ],
            [
                k[1] * k[0] * v + k[2] * s,
                c + k[1] * k[1] * v,
                k[1] * k[2] * v - k[0] * s,
            ],
            [
                k[2] * k[0] * v - k[1] * s,
                k[2] * k[1] * v + k[0] * s,
                c + k[2] * k[2] * v,
            ],
        ];
        let mut r = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = m[i][j] as f32;
            }
        }
        Mat3 { m: r }
    }
    pub fn rot_y(angle: f32) -> Mat3 {
        let (s, c) = angle.sin_cos();
        Mat3 {
            m: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        }
    }
    pub fn rot_x(angle: f32) -> Mat3 {
        let (s, c) = angle.sin_cos();
        Mat3 {
            m: [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        }
    }
    /// Re-ortonormaliza las columnas (Gram-Schmidt) para evitar deriva numérica.
    pub fn orthonormalized(&self) -> Mat3 {
        let a = self.col(0).normalized();
        let mut b = self.col(1);
        b = (b - a * a.dot(b)).normalized();
        let c = a.cross(b);
        Mat3::from_cols(a, b, c)
    }
    /// Ángulo de rotación (radianes) de esta matriz.
    pub fn angle(&self) -> f32 {
        let tr = self.m[0][0] + self.m[1][1] + self.m[2][2];
        ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
    }
}

/// Transformación rígida. En este proyecto, `Pose` de cámara = cámara -> mundo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub r: Mat3,
    pub t: Vec3,
}

impl Default for Pose {
    fn default() -> Self {
        Pose::IDENTITY
    }
}

impl Pose {
    pub const IDENTITY: Pose = Pose {
        r: Mat3::IDENTITY,
        t: Vec3::ZERO,
    };

    pub fn new(r: Mat3, t: Vec3) -> Pose {
        Pose { r, t }
    }
    #[inline]
    pub fn transform(&self, p: Vec3) -> Vec3 {
        self.r.mul_vec(p) + self.t
    }
    #[inline]
    pub fn rotate(&self, v: Vec3) -> Vec3 {
        self.r.mul_vec(v)
    }
    pub fn inverse(&self) -> Pose {
        let rt = self.r.transpose();
        Pose {
            r: rt,
            t: -rt.mul_vec(self.t),
        }
    }
    /// self * o
    pub fn compose(&self, o: &Pose) -> Pose {
        Pose {
            r: self.r.mul(&o.r),
            t: self.r.mul_vec(o.t) + self.t,
        }
    }
    /// Incremento rígido a partir de un twist [wx, wy, wz, vx, vy, vz].
    pub fn exp(xi: [f64; 6]) -> Pose {
        Pose {
            r: Mat3::rodrigues([xi[0], xi[1], xi[2]]),
            t: Vec3::new(xi[3] as f32, xi[4] as f32, xi[5] as f32),
        }
    }
    pub fn translation_to(&self, o: &Pose) -> f32 {
        (self.t - o.t).norm()
    }
    pub fn rotation_to(&self, o: &Pose) -> f32 {
        self.r.transpose().mul(&o.r).angle()
    }
    pub fn to_mat4(&self) -> [[f32; 4]; 4] {
        let m = &self.r.m;
        [
            [m[0][0], m[0][1], m[0][2], self.t.x],
            [m[1][0], m[1][1], m[1][2], self.t.y],
            [m[2][0], m[2][1], m[2][2], self.t.z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
}

/// Resuelve el sistema simétrico 6x6 A x = b por Cholesky (con amortiguamiento leve).
pub fn solve6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
    let mut l = [[0.0f64; 6]; 6];
    let trace: f64 = (0..6).map(|i| a[i][i]).sum();
    if !(trace.is_finite()) || trace <= 0.0 {
        return None;
    }
    let damping = trace * 1e-9;
    for i in 0..6 {
        for j in 0..=i {
            let mut s = a[i][j];
            if i == j {
                s += damping;
            }
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0f64; 6];
    for i in 0..6 {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0.0f64; 6];
    for i in (0..6).rev() {
        let mut s = y[i];
        for k in i + 1..6 {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_inverse_roundtrip() {
        let p = Pose::new(Mat3::rodrigues([0.1, -0.3, 0.2]), Vec3::new(0.5, -0.2, 1.0));
        let q = p.compose(&p.inverse());
        assert!(q.t.norm() < 1e-5);
        assert!(q.r.angle() < 1e-3);
    }

    #[test]
    fn solve_identity() {
        let mut a = [[0.0; 6]; 6];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 2.0;
        }
        let x = solve6(&a, &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]).unwrap();
        for (i, v) in x.iter().enumerate() {
            assert!((v - (i as f64 + 1.0)).abs() < 1e-6);
        }
    }
}
