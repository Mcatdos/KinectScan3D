//! Trabajos en segundo plano: generar malla, guardar, splats y dataset.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use scan_core::pipeline::free_name;
use scan_core::splat::{write_dataset, write_initial_splats, SplatOptions};
use scan_core::{build_mesh, save_mesh, Formats, MeshOptions, MeshResult};

use crate::engine::{Lock, Shared};
use crate::session::{encode_png, jpeg_writer};

#[derive(Clone, Debug, Default)]
pub enum JobState {
    #[default]
    Idle,
    Running(String),
    Done(String),
    Failed(String),
}

#[derive(Clone)]
pub struct Jobs {
    pub state: Arc<Mutex<JobState>>,
    pub mesh: Arc<Mutex<Option<Arc<MeshResult>>>>,
    /// Cambia cada vez que hay una malla nueva (para refrescar el visor).
    pub mesh_version: Arc<AtomicU64>,
    busy: Arc<AtomicBool>,
}

impl Default for Jobs {
    fn default() -> Self {
        Jobs {
            state: Arc::new(Mutex::new(JobState::Idle)),
            mesh: Arc::new(Mutex::new(None)),
            mesh_version: Arc::new(AtomicU64::new(0)),
            busy: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Jobs {
    pub fn busy(&self) -> bool {
        self.busy.load(Ordering::SeqCst)
    }

    pub fn current_mesh(&self) -> Option<Arc<MeshResult>> {
        self.mesh.lk().clone()
    }

    fn spawn<F>(&self, label: &str, f: F)
    where
        F: FnOnce(&Jobs) -> Result<String, String> + Send + 'static,
    {
        if self.busy.swap(true, Ordering::SeqCst) {
            return;
        }
        *self.state.lk() = JobState::Running(label.to_string());
        let me = self.clone();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&me)));
            let st = match r {
                Ok(Ok(msg)) => JobState::Done(msg),
                Ok(Err(e)) => JobState::Failed(e),
                Err(_) => JobState::Failed("Error interno al procesar (pánico).".into()),
            };
            *me.state.lk() = st;
            me.busy.store(false, Ordering::SeqCst);
        });
    }

    pub fn build_mesh(&self, shared: Arc<Shared>, opts: MeshOptions) {
        self.spawn("Generando malla…", move |jobs| {
            let (raw, voxel, scan_id) = {
                let f = shared.fusion.lk();
                if f.integrated_count == 0 {
                    return Err("Todavía no hay nada escaneado.".into());
                }
                (f.extract_mesh(), f.cfg.voxel_size, f.scan_id)
            };
            if raw.is_empty() {
                return Err(
                    "La superficie está vacía: escanea un poco más o revisa el volumen.".into(),
                );
            }
            let res = build_mesh(raw, &opts, voxel, scan_id);
            if res.fine.is_empty() {
                return Err(
                    "La limpieza dejó la malla vacía (prueba sin \"solo la pieza mayor\").".into(),
                );
            }
            let msg = format!(
                "Malla lista: {} triángulos (de {} originales, {:.1}%) en {:.1} s",
                res.fine.triangle_count(),
                res.raw_triangles,
                100.0 * res.fine.triangle_count() as f32 / res.raw_triangles.max(1) as f32,
                res.seconds
            );
            *jobs.mesh.lk() = Some(Arc::new(res));
            jobs.mesh_version.fetch_add(1, Ordering::SeqCst);
            Ok(msg)
        });
    }

    pub fn save(&self, dir: PathBuf, base: String, formats: Formats) {
        self.spawn("Guardando malla…", move |jobs| {
            let Some(m) = jobs.current_mesh() else {
                return Err("Primero genera la malla.".into());
            };
            let files = save_mesh(&m, &dir, &base, formats, encode_png)
                .map_err(|e| format!("No se pudo guardar: {e}"))?;
            Ok(format!(
                "Guardado: {}",
                files
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        });
    }

    pub fn splats(&self, dir: PathBuf, base: String) {
        self.spawn("Exportando splats…", move |jobs| {
            let Some(m) = jobs.current_mesh() else {
                return Err(
                    "Primero genera la malla (los splats salen de la superficie densa).".into(),
                );
            };
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let base = free_name(&dir, &base, &["_splats.ply"]);
            let path = dir.join(format!("{base}_splats.ply"));
            let n = write_initial_splats(&m.dense, &m.frame, &path, &SplatOptions::default())
                .map_err(|e| format!("No se pudo guardar: {e}"))?;
            Ok(format!("{n} splats guardados en {}", path.display()))
        });
    }

    pub fn dataset(&self, shared: Arc<Shared>, dir: PathBuf, base: String) {
        self.spawn("Exportando dataset…", move |jobs| {
            // Solo se copian referencias: el escaneo sigue mientras se guarda.
            let (keyframes, intr, scan_id) = {
                let f = shared.fusion.lk();
                (f.keyframes.clone(), f.cfg.intrinsics, f.scan_id)
            };
            if keyframes.len() < 5 {
                return Err(format!(
                    "Solo hay {} fotogramas clave; mueve más la cámara alrededor del objeto.",
                    keyframes.len()
                ));
            }
            let mesh = jobs.current_mesh();
            if mesh.as_ref().is_some_and(|m| m.scan_id != scan_id) {
                return Err(
                    "La malla es de un escaneo anterior: pulsa \"Generar malla\" y exporta otra vez.".into(),
                );
            }
            let base = free_name(&dir, &base, &["_dataset"]);
            let out = dir.join(format!("{base}_dataset"));
            let frame = mesh
                .as_ref()
                .map(|m| m.frame)
                .unwrap_or_else(scan_core::ExportFrame::identity);
            let n = write_dataset(
                &out,
                &keyframes,
                &intr,
                &frame,
                mesh.as_ref().map(|m| &m.dense),
                "jpg",
                jpeg_writer,
            )
            .map_err(|e| format!("No se pudo guardar: {e}"))?;
            Ok(format!(
                "Dataset con {n} imágenes en {} — ábrelo con Brush para entrenar los splats",
                out.display()
            ))
        });
    }
}
