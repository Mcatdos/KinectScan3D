//! KinectScan 3D — escáner 3D con el Kinect de Xbox 360.

mod engine;
mod jobs;
mod session;

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use egui::{Color32, RichText};

use scan_core::decimate::DecimateOptions;
use scan_core::freenect;
use scan_core::render::{colorize_depth, render_mesh, ViewParams};
use scan_core::{CleanOptions, Formats, FusionConfig, MeshOptions, Preset, Vec3};

use engine::{Engine, Lock, Shared, Source};
use jobs::{JobState, Jobs};

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title(concat!("KinectScan 3D ", env!("CARGO_PKG_VERSION"))),
        ..Default::default()
    };
    eframe::run_native(
        "KinectScan 3D",
        options,
        Box::new(|cc| Ok(Box::new(ScanApp::new(cc)))),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Live,
    Mesh,
}

struct ScanApp {
    shared: Arc<Shared>,
    engine: Option<Engine>,
    last_source: Option<Source>,
    lib_status: Result<String, String>,
    device_count: usize,
    device_index: usize,

    preset: Preset,
    cfg: FusionConfig,
    cfg_dirty: bool,
    tilt: i32,

    // Malla
    smooth: usize,
    tolerance_mm: f32,
    max_tris_k: u32,
    remove_islands: bool,
    keep_largest: bool,
    fill_holes: bool,
    hole_edges: usize,
    formats: Formats,

    out_dir: String,
    base_name: String,
    session_dir: String,
    record: bool,

    tab: Tab,
    view: ViewParams,
    tex_rgb: Option<egui::TextureHandle>,
    tex_depth: Option<egui::TextureHandle>,
    tex_recon: Option<egui::TextureHandle>,
    tex_mesh: Option<egui::TextureHandle>,
    last_view_version: u64,
    mesh_key: Option<(ViewParams, u64, [usize; 2])>,
    jobs: Jobs,
}

fn home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Carpeta escrita por el usuario; entiende `~` como lo haría la terminal.
fn user_path(text: &str) -> PathBuf {
    let t = text.trim();
    match t.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None if t == "~" => home(),
        None => PathBuf::from(t),
    }
}

/// Nombre de archivo seguro (las diagonales crearían carpetas y los espacios
/// rompen la referencia de textura del OBJ).
fn file_name(text: &str) -> String {
    let s: String = text
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let s = s.trim_start_matches('.');
    if s.is_empty() {
        format!("escaneo_{}", timestamp())
    } else {
        s.to_string()
    }
}

/// Segundos que hay que sumar a UTC para la hora local del sistema.
fn utc_offset(now: i64) -> i64 {
    // `struct tm` de glibc en Linux de 64 bits.
    #[repr(C)]
    struct Tm {
        fields: [i32; 9],
        gmtoff: i64,
        zone: *const u8,
    }
    extern "C" {
        fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
    let mut tm = Tm {
        fields: [0; 9],
        gmtoff: 0,
        zone: std::ptr::null(),
    };
    // SAFETY: ambos punteros son válidos durante la llamada.
    let ok = unsafe { !localtime_r(&now, &mut tm).is_null() };
    if ok {
        tm.gmtoff
    } else {
        0
    }
}

/// Fecha y hora local tipo 20261027-213045.
fn timestamp() -> String {
    let utc = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let secs = utc + utc_offset(utc);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Algoritmo civil_from_days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

fn upload(
    ctx: &egui::Context,
    slot: &mut Option<egui::TextureHandle>,
    name: &str,
    w: usize,
    h: usize,
    rgb: &[u8],
) {
    if rgb.len() < w * h * 3 || w == 0 || h == 0 {
        return;
    }
    let img = egui::ColorImage::from_rgb([w, h], &rgb[..w * h * 3]);
    match slot {
        Some(t) => t.set(img, egui::TextureOptions::LINEAR),
        None => *slot = Some(ctx.load_texture(name, img, egui::TextureOptions::LINEAR)),
    }
}

fn placeholder(ui: &mut egui::Ui, size: egui::Vec2, text: &str) -> egui::Rect {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter().rect_filled(rect, 6.0, Color32::from_gray(38));
    ui.painter().rect_stroke(
        rect,
        6.0,
        egui::Stroke::new(1.0_f32, Color32::from_gray(70)),
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        text,
        egui::FontId::proportional(14.0),
        Color32::from_gray(175),
    );
    rect
}

fn dot(ui: &mut egui::Ui, color: Color32) {
    let (r, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
    ui.painter().circle_filled(r.center(), 6.0, color);
}

const GREEN: Color32 = Color32::from_rgb(110, 210, 120);
const YELLOW: Color32 = Color32::from_rgb(235, 190, 60);
const RED: Color32 = Color32::from_rgb(240, 80, 60);

impl ScanApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let preset = Preset::MediumObject;
        let cfg = preset.config();
        let lib_status = freenect::library_status();
        let device_count = if lib_status.is_ok() {
            freenect::count_devices().unwrap_or(0)
        } else {
            0
        };
        ScanApp {
            shared: Shared::new(cfg.clone()),
            engine: None,
            last_source: None,
            lib_status,
            device_count,
            device_index: 0,
            preset,
            cfg,
            cfg_dirty: false,
            tilt: 0,
            smooth: 3,
            tolerance_mm: preset.suggested_error() * 1000.0,
            max_tris_k: 0,
            remove_islands: true,
            keep_largest: false,
            fill_holes: true,
            hole_edges: 150,
            formats: Formats::default(),
            out_dir: home().join("KinectScans").display().to_string(),
            base_name: format!("escaneo_{}", timestamp()),
            session_dir: String::new(),
            record: false,
            tab: Tab::Live,
            view: ViewParams::default(),
            tex_rgb: None,
            tex_depth: None,
            tex_recon: None,
            tex_mesh: None,
            last_view_version: 0,
            mesh_key: None,
            jobs: Jobs::default(),
        }
    }

    fn apply_config(&mut self) {
        self.shared.fusion.lk().reconfigure(self.cfg.clone());
        self.cfg_dirty = false;
        self.new_scan();
    }

    /// Lo que cambia en la ventana al empezar otro escaneo.
    fn new_scan(&mut self) {
        {
            let mut st = self.shared.status.lk();
            st.last = Default::default();
            st.lost = false;
            st.integrated = 0;
            st.keyframes = 0;
            st.observed_voxels = 0;
        }
        // Un nombre automático se renueva: el objeto nuevo no es el anterior.
        if self.base_name.starts_with("escaneo_") {
            self.base_name = format!("escaneo_{}", timestamp());
        }
        self.shared.view.lk().recon = None;
        self.tex_recon = None;
    }

    fn reset_scan(&mut self) {
        self.shared.fusion.lk().reset();
        self.new_scan();
    }

    fn start_source(&mut self, src: Source) {
        if let Some(mut e) = self.engine.take() {
            e.stop();
        }
        if src == Source::Demo {
            // La escena sintética está a 70 cm: usar el volumen de objeto pequeño.
            self.preset = Preset::SmallObject;
            self.cfg = Preset::SmallObject.config();
            self.cfg.center_distance = scan_core::synth::CENTER.z;
            self.tolerance_mm = Preset::SmallObject.suggested_error() * 1000.0;
            self.cfg_dirty = true;
        }
        if self.cfg_dirty {
            self.apply_config();
        }
        // Reconectar el mismo Kinect continúa el escaneo; cualquier otra fuente
        // empieza uno nuevo (si no, se seguiría contra el modelo de la anterior).
        if matches!(src, Source::Session(_)) || self.last_source.as_ref() != Some(&src) {
            self.reset_scan();
        }
        self.last_source = Some(src.clone());
        // Que no queden imágenes viejas de otra fuente.
        self.tex_rgb = None;
        self.tex_depth = None;
        {
            let mut v = self.shared.view.lk();
            v.rgb = None;
            v.depth_mm = None;
        }
        self.engine = Some(Engine::start(self.shared.clone(), src));
    }

    fn stop_source(&mut self) {
        if let Some(mut e) = self.engine.take() {
            e.stop();
        }
        self.shared.scanning.store(false, Ordering::SeqCst);
        self.record = false;
        self.set_recording(false);
    }

    fn set_recording(&mut self, on: bool) {
        let mut rec = self.shared.recorder.lk();
        if on && rec.is_none() {
            let dir = user_path(&self.out_dir).join(format!("sesion_{}", timestamp()));
            let i = self.cfg.intrinsics;
            match session::SessionWriter::create(&dir, i.fx, i.fy, i.cx, i.cy) {
                Ok(w) => {
                    self.session_dir = dir.display().to_string();
                    *rec = Some(w);
                }
                Err(e) => {
                    *self.jobs.state.lk() =
                        JobState::Failed(format!("No se pudo crear la sesión: {e}"));
                    self.record = false;
                }
            }
        } else if !on {
            if let Some(mut w) = rec.take() {
                w.finish();
            }
        }
    }

    fn mesh_options(&self) -> MeshOptions {
        MeshOptions {
            clean: CleanOptions {
                min_component_fraction: if self.remove_islands { 0.05 } else { 0.0 },
                keep_largest_only: self.keep_largest,
                fill_holes_max_edges: if self.fill_holes { self.hole_edges } else { 0 },
                smooth_iterations: self.smooth,
            },
            decimate: DecimateOptions {
                max_error: self.tolerance_mm / 1000.0,
                target_triangles: self.max_tris_k as usize * 1000,
                preserve_boundary: true,
            },
        }
    }

    /// Copia las imágenes nuevas del motor a texturas.
    fn poll(&mut self, ctx: &egui::Context) {
        let (rgb, depth, recon, version) = {
            let v = self.shared.view.lk();
            if v.version == self.last_view_version {
                return;
            }
            (
                v.rgb.clone(),
                v.depth_mm.clone(),
                v.recon.clone(),
                v.version,
            )
        };
        self.last_view_version = version;
        let (w, h) = (freenect::WIDTH, freenect::HEIGHT);
        if let Some(rgb) = rgb {
            upload(ctx, &mut self.tex_rgb, "rgb", w, h, &rgb);
        }
        if let Some(d) = depth {
            let near = (self.cfg.near * 1000.0) as u16;
            let far = (self.cfg.far * 1000.0) as u16;
            let img = colorize_depth(&d, near, far);
            upload(ctx, &mut self.tex_depth, "depth", w, h, &img);
        }
        if let Some((rw, rh, img)) = recon {
            upload(ctx, &mut self.tex_recon, "recon", rw, rh, &img);
        }
    }

    // ------------------------------------------------------------------ UI

    fn controls(&mut self, ui: &mut egui::Ui) {
        let status = self.shared.status.lk().clone();
        let running = self
            .engine
            .as_ref()
            .map(|e| !e.is_finished())
            .unwrap_or(false);

        egui::CollapsingHeader::new(RichText::new("Fuente").strong())
            .default_open(true)
            .show(ui, |ui| {
                match &self.lib_status {
                    Ok(p) => {
                        ui.small(format!("libfreenect: {p}"));
                    }
                    Err(e) => {
                        ui.colored_label(
                            Color32::from_rgb(230, 160, 60),
                            "libfreenect no disponible",
                        );
                        ui.small(e.lines().next().unwrap_or(""));
                    }
                }
                ui.horizontal(|ui| {
                    ui.label(format!("Kinect detectados: {}", self.device_count));
                    if ui
                        .small_button("↻")
                        .on_hover_text("Volver a buscar")
                        .clicked()
                    {
                        self.lib_status = freenect::library_status();
                        self.device_count = freenect::count_devices().unwrap_or(0);
                    }
                });
                if self.device_count > 1 {
                    egui::ComboBox::from_label("Usar")
                        .selected_text(format!("Kinect #{}", self.device_index + 1))
                        .show_ui(ui, |ui| {
                            for i in 0..self.device_count {
                                ui.selectable_value(
                                    &mut self.device_index,
                                    i,
                                    format!("Kinect #{}", i + 1),
                                );
                            }
                        });
                }
                ui.horizontal_wrapped(|ui| {
                    if running {
                        if ui.button("⏹ Desconectar").clicked() {
                            self.stop_source();
                        }
                    } else {
                        let can = self.lib_status.is_ok();
                        if ui
                            .add_enabled(can, egui::Button::new("🔌 Conectar Kinect"))
                            .clicked()
                        {
                            self.start_source(Source::Kinect(self.device_index));
                        }
                        if ui
                            .button("🧪 Demo")
                            .on_hover_text("Escena sintética para probar sin Kinect")
                            .clicked()
                        {
                            self.start_source(Source::Demo);
                        }
                    }
                });
                if let Some(e) = &status.error {
                    ui.colored_label(Color32::from_rgb(235, 90, 70), e);
                }
                egui::CollapsingHeader::new("Diagnóstico")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.small(format!(
                            "Recibidos: {} de profundidad, {} de color",
                            status.total_depth_frames, status.total_color_frames
                        ));
                        if status.logs.is_empty() {
                            ui.small("Sin mensajes de libfreenect.");
                        }
                        for l in status.logs.iter().rev().take(15) {
                            ui.small(l);
                        }
                    });
                if running && status.motor {
                    let r =
                        ui.add(egui::Slider::new(&mut self.tilt, -27..=27).text("Inclinación (°)"));
                    if r.drag_stopped() || (r.changed() && !r.dragged()) {
                        if let Some(k) = self.engine.as_ref().and_then(|e| e.kinect.as_ref()) {
                            k.set_tilt(self.tilt);
                        }
                    }
                }
            });

        egui::CollapsingHeader::new(RichText::new("Qué vas a escanear").strong())
            .default_open(true)
            .show(ui, |ui| {
                let mut chosen = None;
                egui::ComboBox::from_label("Tipo")
                    .selected_text(self.preset.label())
                    .width(230.0)
                    .show_ui(ui, |ui| {
                        for p in Preset::ALL {
                            if ui.selectable_label(self.preset == p, p.label()).clicked() {
                                chosen = Some(p);
                            }
                        }
                    });
                if let Some(p) = chosen {
                    if p != self.preset {
                        self.preset = p;
                        self.cfg = p.config();
                        self.tolerance_mm = p.suggested_error() * 1000.0;
                        self.cfg_dirty = true;
                    }
                }
                ui.small(self.preset.tip());
            });

        egui::CollapsingHeader::new(RichText::new("Volumen y calidad").strong())
            .default_open(false)
            .show(ui, |ui| {
                let mut ch = false;
                ch |= ui.add(egui::Slider::new(&mut self.cfg.volume_size[0], 0.1..=2.5).step_by(0.01).text("Ancho (m)")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.cfg.volume_size[1], 0.1..=2.5).step_by(0.01).text("Alto (m)")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.cfg.volume_size[2], 0.1..=2.5).step_by(0.01).text("Fondo (m)")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.cfg.center_distance, 0.5..=4.0).step_by(0.01).text("Distancia al centro (m)")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.cfg.center_height, -1.0..=1.0).step_by(0.01).text("Altura del centro (m)")).changed();
                let mut voxel_mm = self.cfg.voxel_size * 1000.0;
                if ui.add(egui::Slider::new(&mut voxel_mm, 1.0..=10.0).step_by(0.1).text("Vóxel (mm)")).changed() {
                    self.cfg.voxel_size = voxel_mm / 1000.0;
                    ch = true;
                }
                ch |= ui.add(egui::Slider::new(&mut self.cfg.near, 0.4..=2.0).step_by(0.01).text("Mínimo (m)")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.cfg.far, 0.6..=4.5).step_by(0.01).text("Máximo (m)")).changed();
                ch |= ui.checkbox(&mut self.cfg.clip_to_volume, "Ignorar todo lo que esté fuera del volumen").changed();
                ch |= ui.checkbox(&mut self.cfg.track_full_res, "Seguimiento a 640×480 (más preciso)").changed();
                ch |= ui.checkbox(&mut self.cfg.erode_edges, "Recortar bordes ruidosos").changed();
                if ch {
                    self.cfg_dirty = true;
                }
                let dims = self.cfg.dims();
                let mb = self.cfg.memory_bytes() as f32 / (1024.0 * 1024.0);
                let txt = format!("Rejilla {}×{}×{} ≈ {:.0} MB de RAM", dims[0], dims[1], dims[2], mb);
                if mb > 2500.0 {
                    ui.colored_label(Color32::from_rgb(235, 90, 70), format!("{txt} — demasiado, sube el vóxel"));
                } else {
                    ui.small(txt);
                }
                ui.small("El Kinect 360 mide con ~1–3 mm de ruido a 0.7 m: vóxeles menores a 1.5 mm casi no agregan detalle.");
            });
        if self.cfg_dirty {
            let too_big = self.cfg.memory_bytes() > 2500 * 1024 * 1024;
            ui.horizontal(|ui| {
                ui.colored_label(Color32::from_rgb(230, 180, 60), "Ajustes sin aplicar");
                if ui
                    .add_enabled(!too_big, egui::Button::new("Aplicar (reinicia el escaneo)"))
                    .clicked()
                {
                    self.apply_config();
                }
            });
        }

        ui.separator();
        ui.label(RichText::new("Escaneo").strong());
        let scanning = self.shared.scanning.load(Ordering::SeqCst);
        ui.horizontal_wrapped(|ui| {
            let label = if scanning {
                "⏸ Pausar"
            } else {
                "▶ Escanear"
            };
            if ui
                .add_enabled(
                    running && !self.cfg_dirty,
                    egui::Button::new(RichText::new(label).strong()),
                )
                .clicked()
            {
                self.shared.scanning.store(!scanning, Ordering::SeqCst);
            }
            if ui.button("↺ Reiniciar").clicked() {
                self.reset_scan();
            }
            let mut color = self.shared.color_preview.load(Ordering::Relaxed);
            if ui.checkbox(&mut color, "Color").changed() {
                self.shared.color_preview.store(color, Ordering::Relaxed);
            }
        });
        let live_source = running
            && self
                .engine
                .as_ref()
                .map(|e| !matches!(e.source, Source::Session(_)))
                .unwrap_or(false);
        if ui
            .add_enabled(
                live_source || self.record,
                egui::Checkbox::new(
                    &mut self.record,
                    "⏺ Grabar sesión (para reconstruir después)",
                ),
            )
            .changed()
        {
            let on = self.record;
            self.set_recording(on);
        }
        if self.record {
            ui.small(format!(
                "Grabados {} fotogramas{}",
                status.recorded,
                if status.record_dropped > 0 {
                    format!(" ({} descartados: disco lento)", status.record_dropped)
                } else {
                    String::new()
                }
            ));
        }
        egui::CollapsingHeader::new("Reconstruir una sesión grabada")
            .default_open(false)
            .show(ui, |ui| {
                ui.text_edit_singleline(&mut self.session_dir);
                ui.small(
                    "Carpeta que contiene depth/ y rgb/. Usa los ajustes de volumen actuales.",
                );
                if ui
                    .add_enabled(
                        !self.session_dir.trim().is_empty(),
                        egui::Button::new("Reconstruir"),
                    )
                    .clicked()
                {
                    self.record = false;
                    self.set_recording(false);
                    let p = user_path(&self.session_dir);
                    self.start_source(Source::Session(p));
                }
                if let Some((done, total)) = status.session_progress {
                    ui.add(
                        egui::ProgressBar::new(done as f32 / total.max(1) as f32)
                            .text(format!("{done}/{total}")),
                    );
                }
            });

        ui.separator();
        egui::CollapsingHeader::new(RichText::new("Malla 3D").strong())
            .default_open(true)
            .show(ui, |ui| {
                ui.add(egui::Slider::new(&mut self.tolerance_mm, 0.05..=3.0).logarithmic(true).text("Tolerancia (mm)"))
                    .on_hover_text("Error máximo permitido al simplificar. Menor = más detalle y más polígonos.");
                ui.add(egui::Slider::new(&mut self.max_tris_k, 0..=1000).text("Máx. triángulos (miles, 0 = sin límite)"));
                ui.add(egui::Slider::new(&mut self.smooth, 0..=15).text("Suavizado"))
                    .on_hover_text("Quita el escalonado y el ruido sin encoger la pieza. 2–4 es buen punto de partida.");
                ui.checkbox(&mut self.remove_islands, "Quitar piezas sueltas (ruido flotante)");
                ui.checkbox(&mut self.keep_largest, "Conservar solo la pieza más grande");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.fill_holes, "Rellenar huecos de hasta");
                    ui.add_enabled(
                        self.fill_holes,
                        egui::DragValue::new(&mut self.hole_edges).speed(5.0),
                    );
                    ui.label("aristas");
                });
                if self.hole_edges > 20_000 {
                    self.hole_edges = 20_000;
                }
                ui.small("Para cerrar por completo una pieza (impresión 3D) sube el límite a ~5000.");
                let busy = self.jobs.busy();
                if ui
                    .add_enabled(!busy, egui::Button::new(RichText::new("🔺 Generar malla").strong()))
                    .clicked()
                {
                    self.jobs.build_mesh(self.shared.clone(), self.mesh_options());
                    self.tab = Tab::Mesh;
                }
                if let Some(m) = self.jobs.current_mesh() {
                    ui.small(format!(
                        "Actual: {} triángulos · {} vértices",
                        m.fine.triangle_count(),
                        m.fine.vertex_count()
                    ));
                }
            });

        egui::CollapsingHeader::new(RichText::new("Guardar").strong())
            .default_open(true)
            .show(ui, |ui| {
                ui.label("Carpeta");
                ui.text_edit_singleline(&mut self.out_dir);
                ui.label("Nombre");
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.base_name);
                    if ui.small_button("🕑").on_hover_text("Nuevo nombre con la hora").clicked() {
                        self.base_name = format!("escaneo_{}", timestamp());
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.formats.ply, "PLY");
                    ui.checkbox(&mut self.formats.glb, "GLB");
                    ui.checkbox(&mut self.formats.obj, "OBJ + textura");
                    ui.checkbox(&mut self.formats.stl, "STL (mm)");
                });
                let has_mesh = self.jobs.current_mesh().is_some();
                let busy = self.jobs.busy();
                if ui
                    .add_enabled(has_mesh && !busy, egui::Button::new("💾 Guardar malla"))
                    .clicked()
                {
                    self.jobs.save(user_path(&self.out_dir), file_name(&self.base_name), self.formats);
                }
                ui.separator();
                ui.label(RichText::new("Gaussian Splatting").strong());
                if ui
                    .add_enabled(has_mesh && !busy, egui::Button::new("✨ Splats iniciales (.ply)"))
                    .on_hover_text("Gaussianas planas sobre la superficie. Se ven en SuperSplat o Brush sin entrenar.")
                    .clicked()
                {
                    self.jobs.splats(user_path(&self.out_dir), file_name(&self.base_name));
                }
                if ui
                    .add_enabled(!busy && status.keyframes >= 5, egui::Button::new("📷 Dataset para entrenar (Brush)"))
                    .on_hover_text("Fotogramas nítidos + poses del escaneo en formato Nerfstudio. Genera la malla antes para alinearlo y darle nube inicial.")
                    .clicked()
                {
                    self.jobs.dataset(self.shared.clone(), user_path(&self.out_dir), file_name(&self.base_name));
                }
                ui.small(format!("Fotogramas clave guardados: {}", status.keyframes));
            });
    }

    fn draw_volume_box(&self, ui: &egui::Ui, rect: egui::Rect, status: &engine::EngineStatus) {
        let (lo, hi) = (status.volume_min, status.volume_max);
        if !(lo.is_finite() && hi.is_finite()) || (hi - lo).norm() < 1e-6 {
            return;
        }
        let intr = self.cfg.intrinsics;
        let w2c = status.pose.inverse();
        let corners: Vec<Option<egui::Pos2>> = (0..8)
            .map(|i| {
                let p = Vec3::new(
                    if i & 1 == 0 { lo.x } else { hi.x },
                    if i & 2 == 0 { lo.y } else { hi.y },
                    if i & 4 == 0 { lo.z } else { hi.z },
                );
                let c = w2c.transform(p);
                if c.z < 0.05 {
                    return None;
                }
                let u = intr.fx * c.x / c.z + intr.cx;
                let v = intr.fy * c.y / c.z + intr.cy;
                Some(egui::pos2(
                    rect.min.x + u / intr.width as f32 * rect.width(),
                    rect.min.y + v / intr.height as f32 * rect.height(),
                ))
            })
            .collect();
        let painter = ui.painter().with_clip_rect(rect);
        let stroke = egui::Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(255, 220, 60, 200));
        for (a, b) in [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ] {
            if let (Some(p), Some(q)) = (corners[a], corners[b]) {
                painter.line_segment([p, q], stroke);
            }
        }
    }

    fn status_card(&self, ui: &mut egui::Ui, status: &engine::EngineStatus, scanning: bool) {
        let running = self
            .engine
            .as_ref()
            .map(|e| !e.is_finished())
            .unwrap_or(false);
        let is_kinect = matches!(
            self.engine.as_ref().map(|e| &e.source),
            Some(Source::Kinect(_))
        );
        let t = ui.input(|i| i.time);
        let pulse = (0.55 + 0.45 * (t * 5.0).sin()) as f32;
        egui::Frame::group(ui.style())
            .fill(Color32::from_gray(30))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    // --- Fuente ---
                    let no_frames = running && !status.connecting && status.since_frame > 3.0;
                    let (col, txt) = if !running {
                        if status.error.is_some() {
                            (RED, "No se pudo conectar (detalles en el panel izquierdo)".to_string())
                        } else {
                            (Color32::from_gray(130), "Sin fuente: pulsa \"Conectar Kinect\" o \"Demo\"".to_string())
                        }
                    } else if status.connecting {
                        (YELLOW, "Conectando con el Kinect…".to_string())
                    } else if no_frames {
                        (RED, "Conectado, pero NO llegan imágenes".to_string())
                    } else if is_kinect {
                        (
                            GREEN,
                            format!(
                                "Kinect enviando: profundidad {:.0} fps · color {:.0} fps",
                                status.depth_fps, status.color_fps
                            ),
                        )
                    } else {
                        (GREEN, format!("{} · {:.0} fps", status.source_text, status.fps))
                    };
                    dot(ui, col);
                    ui.label(RichText::new(txt).strong());
                    ui.separator();
                    // --- Escaneo ---
                    if scanning && running {
                        let c = Color32::from_rgba_unmultiplied(240, 60, 50, (255.0 * pulse) as u8);
                        dot(ui, c);
                        let secs = status.scan_seconds as u32;
                        ui.label(
                            RichText::new(format!("ESCANEANDO {:02}:{:02}", secs / 60, secs % 60))
                                .strong()
                                .color(RED),
                        );
                        ui.label(format!("· {} fotogramas fusionados", status.integrated));
                    } else if running {
                        ui.label(RichText::new("⏸ En pausa — pulsa ▶ Escanear (o Espacio)").color(YELLOW));
                    }
                });

                // --- Barras de progreso mientras escanea ---
                if scanning && running && status.integrated > 0 {
                    ui.horizontal(|ui| {
                        let q = status.track_quality;
                        let qcol = if status.lost {
                            RED
                        } else if q > 0.5 {
                            GREEN
                        } else {
                            YELLOW
                        };
                        ui.label("Seguimiento");
                        ui.add(
                            egui::ProgressBar::new(if status.lost { 0.0 } else { q })
                                .desired_width(160.0)
                                .fill(qcol)
                                .text(if status.lost {
                                    "PERDIDO".to_string()
                                } else {
                                    format!("{:.0}%", q * 100.0)
                                }),
                        );
                        ui.label(format!(
                            "Superficie capturada: {:.1} mil puntos · fotos clave: {}",
                            status.observed_voxels as f32 / 1000.0,
                            status.keyframes
                        ));
                    });
                }

                // --- Avisos ---
                if running && is_kinect && !status.connecting && status.since_frame > 3.0 {
                    ui.colored_label(RED, format!(
                        "Fotogramas recibidos: {} de profundidad, {} de color. Causas comunes:",
                        status.total_depth_frames, status.total_color_frames
                    ));
                    ui.small("• Falta el adaptador de corriente del Kinect (en lsusb solo aparece \"Xbox NUI Motor\").");
                    ui.small("• Puerto USB 3.0 (azul): libfreenect suele fallar ahí. Prueba un puerto USB 2.0 (negro), sin hub.");
                    ui.small("• Otro programa usa el Kinect (una app de cámara o el módulo gspca_kinect): ciérralo y reconecta.");
                    ui.small("• Revisa \"Diagnóstico\" en el panel izquierdo para ver los mensajes de libfreenect.");
                } else if running && status.has_rgb && !status.has_depth && status.since_frame < 3.0 {
                    ui.colored_label(YELLOW, "Llega color pero NO profundidad: sin profundidad no se puede escanear. Suele ser falta de corriente o el puerto USB 3.0.");
                } else if running && status.has_depth && status.in_range_pct < 2.0 {
                    ui.colored_label(YELLOW, format!(
                        "Casi nada está entre {:.2} y {:.2} m: acerca el objeto (o ajusta \"Volumen y calidad\").",
                        self.cfg.near, self.cfg.far
                    ));
                } else if scanning && status.lost {
                    ui.colored_label(RED, RichText::new("⚠ Seguimiento perdido: apunta a una zona ya escaneada y quédate quieto; se recupera solo").strong());
                }
            });
    }

    fn live_view(&mut self, ui: &mut egui::Ui) {
        let status = self.shared.status.lk().clone();
        let scanning = self.shared.scanning.load(Ordering::SeqCst);
        self.status_card(ui, &status, scanning);
        ui.add_space(6.0);
        let avail = ui.available_size();
        let big_w = (avail.x * 0.62).max(240.0);
        let big_h = (big_w * 0.75).min(avail.y - 30.0).max(180.0);
        let big_w = big_h / 0.75;
        let small_w = (avail.x - big_w - 18.0).max(160.0);
        let small_h = (small_w * 0.75).min((avail.y - 50.0) / 2.0);
        let small_w = small_h / 0.75;
        let t = ui.input(|i| i.time);
        let pulse = (0.55 + 0.45 * (t * 5.0).sin()) as f32;

        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                let size = egui::vec2(big_w, big_h);
                let rect = match &self.tex_recon {
                    Some(t) => ui.image((t.id(), size)).rect,
                    None => {
                        let msg = if scanning && !status.has_depth {
                            "Escaneando, pero el Kinect no envía profundidad"
                        } else if scanning {
                            "Escaneando… esperando superficie dentro de la caja amarilla"
                        } else {
                            "Aquí aparece el modelo 3D mientras escaneas"
                        };
                        placeholder(ui, size, msg)
                    }
                };
                let painter = ui.painter();
                if scanning {
                    let a = (255.0 * pulse) as u8;
                    painter.rect_stroke(
                        rect,
                        6.0,
                        egui::Stroke::new(3.0_f32, Color32::from_rgba_unmultiplied(240, 60, 50, a)),
                    );
                    painter.circle_filled(
                        rect.left_top() + egui::vec2(18.0, 18.0),
                        7.0,
                        Color32::from_rgba_unmultiplied(240, 60, 50, a),
                    );
                    painter.text(
                        rect.left_top() + egui::vec2(32.0, 18.0),
                        egui::Align2::LEFT_CENTER,
                        "REC",
                        egui::FontId::proportional(15.0),
                        Color32::WHITE,
                    );
                }
                painter.text(
                    rect.left_bottom() + egui::vec2(10.0, -10.0),
                    egui::Align2::LEFT_BOTTOM,
                    "Reconstrucción 3D (vista desde el Kinect)",
                    egui::FontId::proportional(12.0),
                    Color32::from_gray(200),
                );
            });
            ui.vertical(|ui| {
                let size = egui::vec2(small_w, small_h);
                let r = match &self.tex_rgb {
                    Some(t) => ui.image((t.id(), size)).rect,
                    None => placeholder(ui, size, "Cámara de color: sin imagen"),
                };
                if self.tex_rgb.is_some() {
                    self.draw_volume_box(ui, r, &status);
                }
                ui.painter().text(
                    r.left_top() + egui::vec2(8.0, 6.0),
                    egui::Align2::LEFT_TOP,
                    "Color",
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
                let r2 = match &self.tex_depth {
                    Some(t) => ui.image((t.id(), size)).rect,
                    None => placeholder(ui, size, "Profundidad: sin imagen"),
                };
                if self.tex_depth.is_some() {
                    self.draw_volume_box(ui, r2, &status);
                }
                ui.painter().text(
                    r2.left_top() + egui::vec2(8.0, 6.0),
                    egui::Align2::LEFT_TOP,
                    format!("Profundidad · {:.0}% en rango", status.in_range_pct),
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
                ui.small(
                    "La caja amarilla es el volumen de escaneo: el objeto debe quedar adentro.",
                );
            });
        });
    }

    fn mesh_view(&mut self, ui: &mut egui::Ui) {
        let mesh = self.jobs.current_mesh();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.view.wireframe, "Ver polígonos");
            ui.checkbox(&mut self.view.use_color, "Color");
            if ui.button("Vista inicial").clicked() {
                let wf = self.view.wireframe;
                let c = self.view.use_color;
                self.view = ViewParams::default();
                self.view.wireframe = wf;
                self.view.use_color = c;
            }
            if let Some(m) = &mesh {
                let (lo, hi) = m.export_mesh().bounds();
                let s = hi - lo;
                ui.label(format!(
                    "{} triángulos · {:.1} × {:.1} × {:.1} cm",
                    m.fine.triangle_count(),
                    s.x * 100.0,
                    s.y * 100.0,
                    s.z * 100.0
                ));
            }
        });
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
        let Some(m) = mesh else {
            ui.painter().rect_filled(rect, 6.0, Color32::from_gray(28));
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                if self.jobs.busy() {
                    "Generando…"
                } else {
                    "Pulsa \"Generar malla\" para verla aquí"
                },
                egui::FontId::proportional(15.0),
                Color32::from_gray(140),
            );
            return;
        };
        if resp.dragged() {
            let d = resp.drag_delta();
            self.view.yaw -= d.x * 0.01;
            self.view.pitch = (self.view.pitch + d.y * 0.01).clamp(-1.45, 1.45);
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.view.zoom = (self.view.zoom * (1.0 - scroll * 0.0015)).clamp(0.5, 12.0);
            }
        }
        let ppp = ui.ctx().pixels_per_point();
        let w = ((rect.width() * ppp) as usize).clamp(16, 1600);
        let h = ((rect.height() * ppp) as usize).clamp(16, 1200);
        let version = self.jobs.mesh_version.load(Ordering::SeqCst);
        let key = (self.view, version, [w, h]);
        if self.mesh_key != Some(key) || self.tex_mesh.is_none() {
            let img = render_mesh(m.export_mesh(), m.texture.as_ref(), &self.view, w, h);
            upload(ui.ctx(), &mut self.tex_mesh, "mesh", w, h, &img);
            self.mesh_key = Some(key);
        }
        if let Some(t) = &self.tex_mesh {
            ui.painter().image(
                t.id(),
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        ui.painter().text(
            rect.left_bottom() + egui::vec2(10.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            "Arrastra para girar · rueda para acercar",
            egui::FontId::proportional(12.0),
            Color32::from_gray(150),
        );
    }
}

impl eframe::App for ScanApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
        let status = self.shared.status.lk().clone();

        if ctx.input(|i| i.key_pressed(egui::Key::Space)) && !ctx.wants_keyboard_input() {
            let s = self.shared.scanning.load(Ordering::SeqCst);
            if status.running && !self.cfg_dirty {
                self.shared.scanning.store(!s, Ordering::SeqCst);
            }
        }

        egui::TopBottomPanel::top("barra").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("KinectScan 3D");
                ui.separator();
                if status.running {
                    ui.label(format!("{} · {:.1} fps", status.source_text, status.fps));
                    ui.separator();
                    ui.label(format!(
                        "Integrados {} · puntos válidos {} · inliers ICP {} · error {:.1} mm",
                        status.integrated,
                        status.last.valid_pixels,
                        status.last.inliers,
                        if status.last.rmse.is_finite() {
                            status.last.rmse * 1000.0
                        } else {
                            0.0
                        }
                    ));
                } else {
                    ui.label("Sin fuente activa");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.selectable_value(&mut self.tab, Tab::Mesh, "🔺 Malla");
                    ui.selectable_value(&mut self.tab, Tab::Live, "📡 En vivo");
                });
            });
        });

        egui::TopBottomPanel::bottom("estado").show(ctx, |ui| {
            let st = self.jobs.state.lk().clone();
            ui.horizontal(|ui| match st {
                JobState::Idle => {
                    ui.small("Espacio = escanear/pausar");
                }
                JobState::Running(s) => {
                    ui.spinner();
                    ui.label(s);
                }
                JobState::Done(s) => {
                    ui.colored_label(Color32::from_rgb(120, 210, 120), s);
                }
                JobState::Failed(s) => {
                    ui.colored_label(Color32::from_rgb(235, 90, 70), s);
                }
            });
        });

        egui::SidePanel::left("controles")
            .resizable(true)
            .default_width(340.0)
            .min_width(280.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.controls(ui);
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
            Tab::Live => self.live_view(ui),
            Tab::Mesh => self.mesh_view(ui),
        });

        ctx.request_repaint_after(Duration::from_millis(33));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_source();
    }
}
