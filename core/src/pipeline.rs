//! Flujo completo de generación de malla y guardado.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::decimate::{decimate, DecimateOptions};
use crate::export;
use crate::math::Vec3;
use crate::mesh::{CleanOptions, ExportFrame, Mesh};
use crate::texture::{bake, ColorField, Texture};

#[derive(Clone, Debug, Default)]
pub struct MeshOptions {
    pub clean: CleanOptions,
    pub decimate: DecimateOptions,
}

pub struct MeshResult {
    /// Malla limpia y suavizada antes de decimar (coordenadas del escáner).
    pub dense: Mesh,
    /// Malla final decimada (coordenadas del escáner).
    pub fine: Mesh,
    /// La malla final lista para guardar o mostrar: Y arriba, apoyada en y = 0.
    export: Mesh,
    pub texture: Option<Texture>,
    pub frame: ExportFrame,
    /// Escaneo del que salió (`Fusion::scan_id`).
    pub scan_id: u64,
    pub raw_triangles: usize,
    pub seconds: f32,
    pub clean_seconds: f32,
}

impl MeshResult {
    pub fn export_mesh(&self) -> &Mesh {
        &self.export
    }
}

/// `voxel` es el tamaño de vóxel del escaneo: fija la resolución de la textura.
pub fn build_mesh(raw: Mesh, opts: &MeshOptions, voxel: f32, scan_id: u64) -> MeshResult {
    let t0 = Instant::now();
    let raw_triangles = raw.triangle_count();
    let mut dense = raw;
    dense.clean(&opts.clean);
    let clean_seconds = t0.elapsed().as_secs_f32();
    let mut fine = decimate(&dense, &opts.decimate);
    // El color sale siempre de la malla densa: el que arrastra la decimación
    // es una mezcla de zonas lejanas.
    let field = ColorField::new(&dense, voxel);
    for (c, &p) in fine.colors.iter_mut().zip(&fine.positions) {
        *c = field.sample(p).unwrap_or(*c);
    }
    let texture = bake(&fine, &field, voxel * 0.7);
    let frame = ExportFrame::for_mesh(&fine);
    MeshResult {
        export: frame.apply_mesh(&fine),
        dense,
        fine,
        texture,
        frame,
        scan_id,
        raw_triangles,
        seconds: t0.elapsed().as_secs_f32(),
        clean_seconds,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Formats {
    pub ply: bool,
    pub glb: bool,
    pub obj: bool,
    pub stl: bool,
}

impl Default for Formats {
    fn default() -> Self {
        Formats {
            ply: true,
            glb: true,
            obj: false,
            stl: false,
        }
    }
}

/// Codificador PNG: `(ancho, alto, rgb) -> archivo`. El núcleo trae uno sin
/// compresión (`png::encode_png`); la app pasa uno que sí comprime.
pub type PngEncoder = fn(usize, usize, &[u8]) -> std::io::Result<Vec<u8>>;

/// `base`, o `base_2`, `base_3`… si ya hay algo guardado con ese nombre.
pub fn free_name(dir: &Path, base: &str, suffixes: &[&str]) -> String {
    let taken = |b: &str| {
        suffixes
            .iter()
            .any(|s| dir.join(format!("{b}{s}")).exists())
    };
    let mut name = base.to_string();
    let mut n = 2;
    while taken(&name) {
        name = format!("{base}_{n}");
        n += 1;
    }
    name
}

/// Guarda la malla en los formatos elegidos sin pisar archivos anteriores;
/// devuelve las rutas escritas.
pub fn save_mesh(
    result: &MeshResult,
    dir: &Path,
    base: &str,
    formats: Formats,
    encode: PngEncoder,
) -> std::io::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let base = free_name(dir, base, &[".ply", ".glb", ".obj", ".mtl", ".png", ".stl"]);
    let at = |ext: &str| dir.join(format!("{base}.{ext}"));
    let m = result.export_mesh();
    let png = match &result.texture {
        Some(t) if formats.glb || formats.obj => Some(encode(t.w, t.h, &t.rgb)?),
        _ => None,
    };
    let tex = result.texture.as_ref().zip(png.as_deref());
    let mut written = Vec::new();
    if formats.ply {
        export::write_ply(m, &at("ply"))?;
        written.push(at("ply"));
    }
    if formats.glb {
        export::write_glb(m, tex, &at("glb"), &base)?;
        written.push(at("glb"));
    }
    if formats.obj {
        written.extend(export::write_obj(m, tex, &at("obj"))?);
    }
    if formats.stl {
        // Para impresión 3D en milímetros (los slicers asumen mm) y con Z
        // hacia arriba, que es como acomodan la cama.
        let mut mm = m.clone();
        for v in mm.positions.iter_mut() {
            *v = Vec3::new(v.x, -v.z, v.y) * 1000.0;
        }
        export::write_stl(&mm, &at("stl"))?;
        written.push(at("stl"));
    }
    Ok(written)
}
