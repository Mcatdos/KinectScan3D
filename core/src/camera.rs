//! Modelo de cámara pinhole.

use crate::math::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intrinsics {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub width: usize,
    pub height: usize,
}

impl Intrinsics {
    /// Valores típicos de la cámara RGB del Kinect de Xbox 360. Con el modo de
    /// profundidad "registrada" de libfreenect la profundidad queda alineada a
    /// esta cámara, así que estos mismos parámetros sirven para ambas imágenes.
    pub fn kinect_rgb() -> Self {
        Intrinsics {
            fx: 525.0,
            fy: 525.0,
            cx: 319.5,
            cy: 239.5,
            width: 640,
            height: 480,
        }
    }

    /// Intrínsecos para la imagen reducida a la mitad.
    pub fn downscaled(&self) -> Self {
        Intrinsics {
            fx: self.fx * 0.5,
            fy: self.fy * 0.5,
            cx: (self.cx + 0.5) * 0.5 - 0.5,
            cy: (self.cy + 0.5) * 0.5 - 0.5,
            width: self.width / 2,
            height: self.height / 2,
        }
    }

    #[inline]
    pub fn unproject(&self, u: f32, v: f32, z: f32) -> Vec3 {
        Vec3::new((u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z)
    }

    /// Proyecta un punto en coordenadas de cámara al píxel más cercano.
    #[inline]
    pub fn project_px(&self, p: Vec3) -> Option<usize> {
        if p.z <= 1e-4 {
            return None;
        }
        let u = self.fx * p.x / p.z + self.cx;
        let v = self.fy * p.y / p.z + self.cy;
        if u < -0.5 || v < -0.5 {
            return None;
        }
        let ui = (u + 0.5) as usize;
        let vi = (v + 0.5) as usize;
        if ui >= self.width || vi >= self.height {
            return None;
        }
        Some(vi * self.width + ui)
    }

    /// Campo de visión vertical en radianes.
    pub fn fov_y(&self) -> f32 {
        2.0 * ((self.height as f32 * 0.5) / self.fy).atan()
    }
}
