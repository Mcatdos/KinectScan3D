//! Exportación para Gaussian Splatting.
//!
//! 1. `write_initial_splats`: convierte la superficie fusionada en gaussianas
//!    planas (surfels) en el formato .ply estándar de 3DGS (SuperSplat, Brush...).
//! 2. `write_dataset`: guarda fotogramas clave nítidos + poses del ICP en formato
//!    Nerfstudio (transforms.json) para entrenar splats realistas con Brush.

use std::fs::{self, File};
use std::io::{BufWriter, Result, Write};
use std::path::Path;
use std::sync::Arc;

use crate::camera::Intrinsics;
use crate::fusion::Keyframe;
use crate::math::{Mat3, Pose, Vec3};
use crate::mesh::{ExportFrame, Mesh};

const SH_C0: f32 = 0.282_094_8;

#[derive(Clone, Debug)]
pub struct SplatOptions {
    /// Radio tangencial de cada gaussiana en múltiplos del espaciado medio.
    pub tangent_scale: f32,
    /// Grosor (eje de la normal) en metros.
    pub thickness: f32,
    pub opacity: f32,
}

impl Default for SplatOptions {
    fn default() -> Self {
        SplatOptions {
            tangent_scale: 0.75,
            thickness: 0.0003,
            opacity: 0.92,
        }
    }
}

/// Cuaternión (w, x, y, z) que lleva el eje Z local a la normal `n`.
fn quat_z_to(n: Vec3) -> [f32; 4] {
    let n = n.normalized();
    if n.z < -0.999_999 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let w = 1.0 + n.z;
    let (x, y, z) = (-n.y, n.x, 0.0);
    let l = (w * w + x * x + y * y + z * z).sqrt();
    [w / l, x / l, y / l, z / l]
}

/// `mesh` debe estar en coordenadas del escáner con normales y color; se
/// transforma con `frame` para quedar alineado con la malla exportada.
pub fn write_initial_splats(
    mesh: &Mesh,
    frame: &ExportFrame,
    path: &Path,
    opts: &SplatOptions,
) -> Result<usize> {
    let mut m = mesh.clone();
    if m.normals.len() != m.positions.len() {
        m.compute_normals();
    }
    // Espaciado local: longitud media de aristas incidentes por vértice.
    let nv = m.positions.len();
    let mut sum = vec![0f32; nv];
    let mut cnt = vec![0u32; nv];
    for t in &m.indices {
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            let l = (m.positions[a] - m.positions[b]).norm();
            sum[a] += l;
            sum[b] += l;
            cnt[a] += 1;
            cnt[b] += 1;
        }
    }
    let used: Vec<usize> = (0..nv)
        .filter(|&i| cnt[i] > 0 && m.normals[i].norm2() > 0.5)
        .collect();

    let mut f = BufWriter::new(File::create(path)?);
    write!(
        f,
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\n\
         property float x\nproperty float y\nproperty float z\n\
         property float nx\nproperty float ny\nproperty float nz\n\
         property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
         property float opacity\n\
         property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
         property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
         end_header\n",
        used.len()
    )?;
    let op = opts.opacity.clamp(0.01, 0.999);
    let logit = (op / (1.0 - op)).ln();
    let thick = opts.thickness.max(1e-5).ln();
    for &i in &used {
        let p = frame.point(m.positions[i]);
        let n = frame.vector(m.normals[i]).normalized();
        let c = m.colors.get(i).copied().unwrap_or([200, 200, 200]);
        let spacing = sum[i] / cnt[i] as f32;
        let s = (spacing * opts.tangent_scale).max(1e-5).ln();
        let q = quat_z_to(n);
        let vals = [
            p.x,
            p.y,
            p.z,
            n.x,
            n.y,
            n.z,
            (c[0] as f32 / 255.0 - 0.5) / SH_C0,
            (c[1] as f32 / 255.0 - 0.5) / SH_C0,
            (c[2] as f32 / 255.0 - 0.5) / SH_C0,
            logit,
            s,
            s,
            thick,
            q[0],
            q[1],
            q[2],
            q[3],
        ];
        for v in vals {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    Ok(used.len())
}

/// Pose cámara->mundo convertida al marco de exportación y a la convención de
/// cámara de OpenGL/Nerfstudio (X derecha, Y arriba, Z hacia atrás).
pub fn nerfstudio_c2w(pose: &Pose, frame: &ExportFrame) -> [[f32; 4]; 4] {
    let flip = Mat3::diag(1.0, -1.0, -1.0);
    // Rotación: F * R * F (F en el mundo y F en los ejes de cámara).
    let r = flip.mul(&pose.r).mul(&flip);
    let t = frame.point(pose.t);
    let m = &r.m;
    [
        [m[0][0], m[0][1], m[0][2], t.x],
        [m[1][0], m[1][1], m[1][2], t.y],
        [m[2][0], m[2][1], m[2][2], t.z],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Guarda el dataset. `write_image(path, w, h, rgb)` permite a la app usar JPEG;
/// las rutas deben terminar con la extensión que devuelve `image_ext`.
pub fn write_dataset<F>(
    dir: &Path,
    keyframes: &[Arc<Keyframe>],
    intr: &Intrinsics,
    frame: &ExportFrame,
    init_points: Option<&Mesh>,
    image_ext: &str,
    mut write_image: F,
) -> Result<usize>
where
    F: FnMut(&Path, usize, usize, &[u8]) -> Result<()>,
{
    fs::create_dir_all(dir.join("images"))?;
    fs::create_dir_all(dir.join("masks"))?;
    let (w, h) = (intr.width, intr.height);
    let mut frames_json = Vec::new();
    for (k, kf) in keyframes.iter().enumerate() {
        let name = format!("frame_{:05}.{}", k + 1, image_ext);
        let mask_name = format!("frame_{:05}.png", k + 1);
        write_image(&dir.join("images").join(&name), w, h, &kf.rgb)?;
        crate::png::write_png(&dir.join("masks").join(&mask_name), w, h, 1, &kf.mask)?;
        let m = nerfstudio_c2w(&kf.pose, frame);
        let rows: Vec<String> = m
            .iter()
            .map(|r| format!("[{:.7},{:.7},{:.7},{:.7}]", r[0], r[1], r[2], r[3]))
            .collect();
        frames_json.push(format!(
            "    {{\"file_path\":\"images/{name}\",\"mask_path\":\"masks/{mask_name}\",\"transform_matrix\":[{}]}}",
            rows.join(",")
        ));
    }
    let mut ply_line = String::new();
    if let Some(mesh) = init_points {
        write_points_ply(mesh, frame, &dir.join("points3D.ply"))?;
        ply_line = "  \"ply_file_path\": \"points3D.ply\",\n".to_string();
    }
    let json = format!(
        "{{\n  \"camera_model\": \"OPENCV\",\n  \"fl_x\": {:.4},\n  \"fl_y\": {:.4},\n  \"cx\": {:.4},\n  \"cy\": {:.4},\n  \"w\": {},\n  \"h\": {},\n  \"k1\": 0.0,\n  \"k2\": 0.0,\n  \"p1\": 0.0,\n  \"p2\": 0.0,\n{}  \"frames\": [\n{}\n  ]\n}}\n",
        intr.fx,
        intr.fy,
        intr.cx,
        intr.cy,
        w,
        h,
        ply_line,
        frames_json.join(",\n")
    );
    fs::write(dir.join("transforms.json"), json)?;
    Ok(keyframes.len())
}

/// Nube de puntos coloreada (inicialización de los splats en Brush/Nerfstudio).
pub fn write_points_ply(mesh: &Mesh, frame: &ExportFrame, path: &Path) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    // Con ~300 mil puntos basta para inicializar; más solo alarga el entrenamiento.
    let stride = mesh.positions.len().div_ceil(300_000).max(1);
    let idx: Vec<usize> = (0..mesh.positions.len()).step_by(stride).collect();
    let n = idx.len();
    write!(
        f,
        "ply\nformat binary_little_endian 1.0\nelement vertex {n}\n\
         property float x\nproperty float y\nproperty float z\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )?;
    for i in idx {
        let p = frame.point(mesh.positions[i]);
        for v in [p.x, p.y, p.z] {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(&mesh.colors.get(i).copied().unwrap_or([200, 200, 200]))?;
    }
    f.flush()
}
