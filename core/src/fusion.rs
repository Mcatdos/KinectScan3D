//! Pipeline de reconstrucción en tiempo real (estilo KinectFusion).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::camera::Intrinsics;
use crate::depth::{sharpness, DepthImage};
use crate::icp::{track, FrameLevel, IcpParams, IcpResult};
use crate::math::{Pose, Vec3};
use crate::mesh::Mesh;
use crate::raycast::{raycast, shade, RaycastResult};
use crate::tetra;
use crate::tsdf::{TsdfVolume, WEIGHT_ONE};

#[derive(Clone, Debug)]
pub struct FusionConfig {
    /// Tamaño del volumen en metros (ancho, alto, profundidad).
    pub volume_size: [f32; 3],
    /// Tamaño de vóxel en metros.
    pub voxel_size: f32,
    /// Distancia de la cámara al centro del volumen (m).
    pub center_distance: f32,
    /// Desplazamiento vertical del centro del volumen (m, positivo = arriba).
    pub center_height: f32,
    /// Truncamiento en múltiplos del vóxel.
    pub trunc_voxels: f32,
    /// Truncamiento mínimo (m); el ruido del Kinect manda en vóxeles chicos.
    pub min_trunc: f32,
    pub near: f32,
    pub far: f32,
    pub max_weight: u16,
    pub intrinsics: Intrinsics,
    /// Ignorar lo que cae fuera del volumen (fondo, piso, paredes).
    pub clip_to_volume: bool,
    /// Seguimiento a 640x480 (más preciso, más lento) o a 320x240.
    pub track_full_res: bool,
    pub remove_flying_pixels: bool,
    pub erode_edges: bool,
    pub icp: IcpParams,
    /// Distancia y ángulo mínimos entre fotogramas clave (para splats).
    pub keyframe_trans: f32,
    pub keyframe_rot_deg: f32,
    pub max_keyframes: usize,
}

impl Default for FusionConfig {
    fn default() -> Self {
        FusionConfig {
            volume_size: [0.6, 0.6, 0.6],
            voxel_size: 0.0025,
            center_distance: 0.9,
            center_height: 0.0,
            trunc_voxels: 4.0,
            min_trunc: 0.008,
            near: 0.4,
            far: 1.5,
            max_weight: 64,
            intrinsics: Intrinsics::kinect_rgb(),
            clip_to_volume: true,
            track_full_res: true,
            remove_flying_pixels: true,
            erode_edges: true,
            icp: IcpParams::default(),
            keyframe_trans: 0.05,
            keyframe_rot_deg: 8.0,
            max_keyframes: 200,
        }
    }
}

impl FusionConfig {
    pub fn dims(&self) -> [usize; 3] {
        let f = |s: f32| ((s / self.voxel_size).round() as usize).max(8);
        [
            f(self.volume_size[0]),
            f(self.volume_size[1]),
            f(self.volume_size[2]),
        ]
    }
    pub fn trunc(&self) -> f32 {
        (self.trunc_voxels * self.voxel_size).max(self.min_trunc)
    }
    pub fn memory_bytes(&self) -> usize {
        TsdfVolume::memory_bytes(self.dims())
    }
    /// Origen del volumen relativo a la primera pose de cámara (eje Y hacia abajo).
    pub fn volume_origin(&self) -> Vec3 {
        let s = Vec3::new(
            self.volume_size[0],
            self.volume_size[1],
            self.volume_size[2],
        );
        let center = Vec3::new(0.0, -self.center_height, self.center_distance);
        center - s * 0.5
    }
}

pub struct Keyframe {
    pub pose: Pose,
    pub rgb: Vec<u8>,
    /// 255 = objeto, 0 = fondo.
    pub mask: Vec<u8>,
    pub sharpness: f32,
    pub frame_index: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub frame_index: usize,
    pub first: bool,
    pub tracked: bool,
    pub integrated: bool,
    pub valid_pixels: usize,
    pub inliers: usize,
    /// Fracción (0..1) de los puntos seguidos que encajan con el modelo.
    pub overlap: f32,
    /// La posición se recuperó tras haberse perdido.
    pub relocalized: bool,
    pub rmse: f32,
    pub ms_total: f32,
}

/// Cada cuántos fotogramas se usa el fondo para borrar ruido flotante.
const FREE_EVERY: usize = 3;
/// Puntos mínimos para considerar que hay algo que seguir.
const MIN_PIXELS: usize = 1500;
/// Fotogramas perdidos antes de intentar recuperar la posición.
const RELOC_AFTER: usize = 3;
/// Poses conocidas que se prueban por fotograma al relocalizar.
const RELOC_TRIES: usize = 2;
const RELOC_MIN_SHAPE: f32 = 0.75;
const RELOC_MAX_COLOR: f32 = 45.0;

fn next_scan_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

pub struct Fusion {
    /// Identifica el escaneo: cambia al reiniciar o al aplicar ajustes.
    pub scan_id: u64,
    pub cfg: FusionConfig,
    pub volume: TsdfVolume,
    pub pose: Pose,
    pub frame_count: usize,
    pub integrated_count: usize,
    pub lost_streak: usize,
    pub keyframes: Vec<Arc<Keyframe>>,
    /// Poses bien seguidas y separadas entre sí; sirven para relocalizar.
    anchors: Vec<Pose>,
    reloc_cursor: usize,
    kf_spacing: f32,
    model: Option<RaycastResult>,
    last_kf_pose: Option<Pose>,
    kf_candidate: Option<Keyframe>,
}

impl Fusion {
    pub fn new(cfg: FusionConfig) -> Self {
        let volume = TsdfVolume::new(
            cfg.dims(),
            cfg.voxel_size,
            cfg.volume_origin(),
            cfg.trunc(),
            cfg.max_weight,
        );
        Fusion {
            scan_id: next_scan_id(),
            cfg,
            volume,
            pose: Pose::IDENTITY,
            frame_count: 0,
            integrated_count: 0,
            lost_streak: 0,
            keyframes: Vec::new(),
            anchors: Vec::new(),
            reloc_cursor: 0,
            kf_spacing: 1.0,
            model: None,
            last_kf_pose: None,
            kf_candidate: None,
        }
    }

    pub fn reset(&mut self) {
        self.volume.reset();
        self.scan_id = next_scan_id();
        self.pose = Pose::IDENTITY;
        self.frame_count = 0;
        self.integrated_count = 0;
        self.lost_streak = 0;
        self.keyframes.clear();
        self.anchors.clear();
        self.reloc_cursor = 0;
        self.kf_spacing = 1.0;
        self.model = None;
        self.last_kf_pose = None;
        self.kf_candidate = None;
    }

    /// Cambia los ajustes y empieza de cero. Libera el volumen anterior antes
    /// de reservar el nuevo: juntos pueden no caber en 8 GB.
    pub fn reconfigure(&mut self, cfg: FusionConfig) {
        self.reset();
        self.volume = TsdfVolume::new([1; 3], 1.0, Vec3::ZERO, 1.0, 1);
        *self = Fusion::new(cfg);
    }

    pub fn is_lost(&self) -> bool {
        self.lost_streak > 0
    }

    /// Profundidad limpia tal como se vería desde `pose`.
    fn clean_depth(&self, depth_mm: &[u16], pose: &Pose) -> DepthImage {
        let intr = &self.cfg.intrinsics;
        let mut depth =
            DepthImage::from_mm(depth_mm, intr.width, intr.height, self.cfg.near, f32::MAX);
        // Los bordes se detectan antes de recortar: el salto entre el objeto y
        // el fondo desaparece en cuanto el fondo se borra.
        if self.cfg.remove_flying_pixels {
            depth.remove_flying_pixels(0.03);
        }
        for d in depth.data.iter_mut().filter(|d| **d > self.cfg.far) {
            *d = 0.0;
        }
        if self.cfg.clip_to_volume {
            let (bmin, bmax) = self.volume.aabb();
            let margin = Vec3::splat(self.volume.trunc);
            depth.clip_to_box(intr, pose, bmin - margin, bmax + margin);
        }
        if self.cfg.erode_edges {
            depth.erode_invalid(1);
        }
        depth
    }

    /// Pirámide para el seguimiento (con filtro bilateral).
    fn pyramid(&self, depth: &DepthImage) -> Vec<FrameLevel> {
        let intr = self.cfg.intrinsics;
        let filtered = depth.bilateral(2, 1.5, 0.012);
        let (mut d, mut li) = if self.cfg.track_full_res {
            (filtered, intr)
        } else {
            (filtered.downsample(), intr.downscaled())
        };
        let mut levels = Vec::with_capacity(3);
        for k in 0..3 {
            levels.push(FrameLevel::from_depth(&d, &li));
            if k < 2 {
                d = d.downsample();
                li = li.downscaled();
            }
        }
        levels
    }

    /// Busca la posición probando poses por las que ya se pasó, empezando por
    /// las más recientes y siguiendo donde se quedó el fotograma anterior.
    fn relocalize(
        &mut self,
        depth_mm: &[u16],
        rgb: Option<&[u8]>,
    ) -> Option<(IcpResult, DepthImage)> {
        let n = self.anchors.len();
        let mut params = self.cfg.icp.clone();
        params.dist_thresh *= 1.5;
        params.iterations = [8, 10, 12];
        // Más estricto que el seguimiento normal: aquí se parte de una suposición.
        params.min_overlap = 0.6;
        params.max_rmse *= 0.6;
        for _ in 0..RELOC_TRIES.min(n) {
            let guess = self.anchors[n - 1 - self.reloc_cursor % n];
            self.reloc_cursor += 1;
            let depth = self.clean_depth(depth_mm, &guess);
            if depth.valid_count() < MIN_PIXELS {
                continue;
            }
            let model = raycast(
                &self.volume,
                &self.cfg.intrinsics.downscaled(),
                &guess,
                false,
            );
            let res = track(&self.pyramid(&depth), &model, guess, &params);
            if !res.ok {
                continue;
            }
            // Un objeto casi simétrico encaja girado 180°. Antes de creerle, el
            // modelo visto desde la pose nueva debe explicar todo el fotograma.
            let depth = self.clean_depth(depth_mm, &res.pose);
            let (shape, color) = self.agreement(&depth, rgb, &res.pose);
            if shape > RELOC_MIN_SHAPE && color < RELOC_MAX_COLOR {
                return Some((res, depth));
            }
        }
        None
    }

    /// Qué tanto coincide el modelo visto desde `pose` con el fotograma:
    /// fracción de la silueta conjunta con la misma profundidad, y diferencia
    /// media de color (0..255) donde coincide.
    fn agreement(&self, depth: &DepthImage, rgb: Option<&[u8]>, pose: &Pose) -> (f32, f32) {
        let intr = self.cfg.intrinsics.downscaled();
        let model = raycast(&self.volume, &intr, pose, rgb.is_some());
        let w2c = pose.inverse();
        let (mut same, mut union, mut diff) = (0usize, 0usize, 0f32);
        for (i, p) in model.vertices.iter().enumerate() {
            let j = (i / intr.width * 2) * depth.w + i % intr.width * 2;
            let d = depth.data[j];
            if !p.is_finite() && d <= 0.0 {
                continue;
            }
            union += 1;
            if p.is_finite() && d > 0.0 && (w2c.transform(*p).z - d).abs() < 0.012 * self.slack() {
                same += 1;
                if let Some(rgb) = rgb {
                    diff += (0..3)
                        .map(|k| rgb[j * 3 + k].abs_diff(model.colors[i][k]) as f32)
                        .sum::<f32>()
                        / 3.0;
                }
            }
        }
        (same as f32 / union.max(1) as f32, diff / same.max(1) as f32)
    }

    /// El ruido del Kinect crece con el cuadrado de la distancia.
    fn slack(&self) -> f32 {
        (self.cfg.center_distance / 0.9).powi(2).max(1.0)
    }

    /// Procesa un par profundidad (mm, 640x480 registrada) + color RGB.
    pub fn process(&mut self, depth_mm: &[u16], rgb: Option<&[u8]>) -> FrameStats {
        let t0 = Instant::now();
        let intr = self.cfg.intrinsics;
        let (w, h) = (intr.width, intr.height);
        let mut stats = FrameStats {
            frame_index: self.frame_count,
            ..Default::default()
        };
        self.frame_count += 1;

        let mut depth = self.clean_depth(depth_mm, &self.pose);
        stats.valid_pixels = depth.valid_count();
        let enough = stats.valid_pixels >= MIN_PIXELS;
        if let Some(model) = &self.model {
            let mut found = None;
            if enough {
                let res = track(&self.pyramid(&depth), model, self.pose, &self.cfg.icp);
                (stats.inliers, stats.rmse) = (res.inliers, res.rmse);
                stats.overlap = res.overlap();
                found = res.ok.then_some(res);
            }
            if found.is_none() && self.lost_streak >= RELOC_AFTER {
                if let Some((res, d)) = self.relocalize(depth_mm, rgb) {
                    depth = d;
                    stats.valid_pixels = depth.valid_count();
                    stats.relocalized = true;
                    found = Some(res);
                }
            }
            if let Some(res) = found {
                self.pose = res.pose;
                (stats.inliers, stats.rmse) = (res.inliers, res.rmse);
                stats.overlap = res.overlap();
                stats.tracked = true;
            }
        } else if enough {
            stats.first = true;
            stats.tracked = true;
            stats.overlap = 1.0;
        }

        if stats.tracked {
            self.lost_streak = 0;
            self.reloc_cursor = 0;
            // Borrar con el fondo toca casi todo el volumen: basta de vez en cuando.
            let free = (self.integrated_count % FREE_EVERY == 0)
                .then(|| DepthImage::free_space(depth_mm, w, h));
            self.volume
                .integrate(&depth, free.as_ref(), rgb, &intr, &self.pose);
            self.integrated_count += 1;
            stats.integrated = true;
            self.model = Some(raycast(&self.volume, &intr.downscaled(), &self.pose, true));
            if self.anchors.iter().all(|a| {
                a.rotation_to(&self.pose) > 0.2
                    || a.translation_to(&self.pose) > 0.12 * self.cfg.center_distance
            }) {
                self.anchors.push(self.pose);
            }
            if let Some(rgb) = rgb {
                self.update_keyframes(rgb, &depth, stats.frame_index);
            }
        } else if self.model.is_some() {
            self.lost_streak += 1;
        }
        stats.ms_total = t0.elapsed().as_secs_f32() * 1000.0;
        stats
    }

    fn update_keyframes(&mut self, rgb: &[u8], depth: &DepthImage, frame_index: usize) {
        let (w, h) = (depth.w, depth.h);
        let sharp = sharpness(rgb, w, h);
        let better = match &self.kf_candidate {
            None => true,
            Some(c) => sharp > c.sharpness,
        };
        if better {
            self.kf_candidate = Some(Keyframe {
                pose: self.pose,
                rgb: rgb[..w * h * 3].to_vec(),
                mask: make_mask(depth, 3),
                sharpness: sharp,
                frame_index,
            });
        }
        let need = match &self.last_kf_pose {
            None => true,
            Some(p) => {
                p.translation_to(&self.pose) > self.cfg.keyframe_trans * self.kf_spacing
                    || p.rotation_to(&self.pose)
                        > self.cfg.keyframe_rot_deg.to_radians() * self.kf_spacing
            }
        };
        if need {
            if let Some(kf) = self.kf_candidate.take() {
                self.last_kf_pose = Some(self.pose);
                self.keyframes.push(Arc::new(kf));
                if self.keyframes.len() >= self.cfg.max_keyframes {
                    // Lleno: quedarse con una de cada dos y espaciar más, para
                    // que un escaneo largo siga cubriendo toda la vuelta.
                    let mut k = 0;
                    self.keyframes.retain(|_| {
                        k += 1;
                        k % 2 == 1
                    });
                    self.kf_spacing *= 2.0;
                }
            }
        }
    }

    /// Vista previa sombreada del modelo desde la pose actual.
    pub fn preview(&self, use_color: bool) -> Option<(usize, usize, Vec<u8>)> {
        let m = self.model.as_ref()?;
        Some((m.intr.width, m.intr.height, shade(m, use_color)))
    }

    /// Vista previa a resolución completa desde una pose arbitraria.
    pub fn render_view(&self, pose: &Pose, use_color: bool) -> (usize, usize, Vec<u8>) {
        let intr = self.cfg.intrinsics;
        let rc = raycast(&self.volume, &intr, pose, use_color);
        (intr.width, intr.height, shade(&rc, use_color))
    }

    /// Malla cruda (sin limpiar) de la superficie actual.
    pub fn extract_mesh(&self) -> Mesh {
        // Lo visto una sola vez suele ser ruido; con pocos fotogramas (una sola
        // toma) no hay más remedio que usarlo.
        let frames = if self.integrated_count >= 10 {
            2.0
        } else {
            0.0
        };
        tetra::extract(&self.volume, (frames * WEIGHT_ONE) as u16)
    }
}

/// Máscara del objeto a partir de la profundidad válida, dilatada `r` píxeles.
fn make_mask(depth: &DepthImage, r: i32) -> Vec<u8> {
    let (w, h) = (depth.w, depth.h);
    let mut m = vec![0u8; w * h];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            if depth.data[y as usize * w + x as usize] <= 0.0 {
                continue;
            }
            for dy in -r..=r {
                for dx in -r..=r {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 {
                        m[ny as usize * w + nx as usize] = 255;
                    }
                }
            }
        }
    }
    m
}
