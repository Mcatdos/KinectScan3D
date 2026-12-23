//! Hilo de captura + fusión. Fuentes: Kinect, demo sintética o sesión grabada.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use scan_core::freenect::{self, KinectStatus, KinectStream};
use scan_core::{synth, FrameStats, Fusion, FusionConfig, Pose, Vec3};

use crate::session::{SessionReader, SessionWriter};

/// `lock()` que sobrevive a un pánico en otro hilo: un error al procesar un
/// fotograma o una malla no debe tumbar la ventana con el escaneo adentro.
pub trait Lock<T> {
    fn lk(&self) -> MutexGuard<'_, T>;
}

impl<T> Lock<T> for Mutex<T> {
    fn lk(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Kinect(usize),
    Demo,
    Session(std::path::PathBuf),
}

#[derive(Default)]
pub struct LiveView {
    pub rgb: Option<Vec<u8>>,
    pub depth_mm: Option<Vec<u16>>,
    pub recon: Option<(usize, usize, Vec<u8>)>,
    pub version: u64,
}

#[derive(Clone, Default)]
pub struct EngineStatus {
    pub running: bool,
    pub source_text: String,
    pub error: Option<String>,
    pub fps: f32,
    pub last: FrameStats,
    pub lost: bool,
    pub integrated: usize,
    pub keyframes: usize,
    pub pose: Pose,
    pub volume_min: Vec3,
    pub volume_max: Vec3,
    pub recorded: usize,
    pub record_dropped: usize,
    pub session_progress: Option<(usize, usize)>,
    pub motor: bool,
    /// El Kinect se está abriendo todavía.
    pub connecting: bool,
    /// Fotogramas por segundo que entrega el Kinect (profundidad, color).
    pub depth_fps: f32,
    pub color_fps: f32,
    pub total_depth_frames: u64,
    pub total_color_frames: u64,
    /// Segundos desde el último fotograma (infinito si nunca llegó).
    pub since_frame: f32,
    pub has_depth: bool,
    pub has_rgb: bool,
    /// Porcentaje de la imagen con profundidad dentro del rango mínimo/máximo.
    pub in_range_pct: f32,
    /// Segundos escaneando.
    pub scan_seconds: f32,
    /// Vóxeles con datos (cuánto del volumen ya se capturó).
    pub observed_voxels: usize,
    pub total_voxels: usize,
    /// Calidad del seguimiento 0..1 (fracción de puntos que encajan con el modelo).
    pub track_quality: f32,
    pub logs: Vec<String>,
}

pub struct Shared {
    pub fusion: Mutex<Fusion>,
    pub view: Mutex<LiveView>,
    pub status: Mutex<EngineStatus>,
    pub scanning: AtomicBool,
    pub color_preview: AtomicBool,
    pub recorder: Mutex<Option<SessionWriter>>,
}

impl Shared {
    pub fn new(cfg: FusionConfig) -> Arc<Self> {
        Arc::new(Shared {
            fusion: Mutex::new(Fusion::new(cfg)),
            view: Mutex::new(LiveView::default()),
            status: Mutex::new(EngineStatus::default()),
            scanning: AtomicBool::new(false),
            color_preview: AtomicBool::new(true),
            recorder: Mutex::new(None),
        })
    }
}

pub struct Engine {
    pub source: Source,
    pub kinect: Option<Arc<KinectStream>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Engine {
    pub fn start(shared: Arc<Shared>, source: Source) -> Engine {
        let stop = Arc::new(AtomicBool::new(false));
        let kinect = match &source {
            Source::Kinect(i) => Some(Arc::new(KinectStream::start(*i))),
            _ => None,
        };
        let th_stop = stop.clone();
        let th_kinect = kinect.clone();
        let th_source = source.clone();
        let thread = std::thread::Builder::new()
            .name("motor".into())
            .spawn(move || run(shared, th_source, th_kinect, th_stop))
            .ok();
        Engine {
            source,
            kinect,
            stop,
            thread,
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.kinect = None;
    }

    pub fn is_finished(&self) -> bool {
        self.thread
            .as_ref()
            .map(|t| t.is_finished())
            .unwrap_or(true)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn set_error(shared: &Shared, msg: String) {
    let mut st = shared.status.lk();
    st.error = Some(msg);
    st.running = false;
    drop(st);
    // Al reconectar, que el escaneo no arranque solo.
    shared.scanning.store(false, Ordering::SeqCst);
}

fn run(
    shared: Arc<Shared>,
    source: Source,
    kinect: Option<Arc<KinectStream>>,
    stop: Arc<AtomicBool>,
) {
    {
        let mut st = shared.status.lk();
        st.error = None;
        st.running = true;
        st.session_progress = None;
        st.connecting = matches!(source, Source::Kinect(_));
        st.since_frame = f32::INFINITY;
        st.total_depth_frames = 0;
        st.total_color_frames = 0;
        st.depth_fps = 0.0;
        st.color_fps = 0.0;
        st.has_depth = false;
        st.has_rgb = false;
        st.source_text = match &source {
            Source::Kinect(i) => format!("Kinect #{}", i + 1),
            Source::Demo => "Demo sintética".into(),
            Source::Session(p) => format!("Sesión {}", p.display()),
        };
    }
    let mut reader = match &source {
        Source::Session(p) => match SessionReader::open(p) {
            Ok(r) => Some(r),
            Err(e) => return set_error(&shared, e),
        },
        _ => None,
    };
    let intr = shared.fusion.lk().cfg.intrinsics;
    let mut last_seq = 0u64;
    let mut demo_k = 0usize;
    let mut fps_t = Instant::now();
    let mut fps_n = 0usize;
    let mut announced = false;
    let mut last_frame: Option<Instant> = None;
    let mut cnt_t = Instant::now();
    let mut last_counts = (0u64, 0u64);
    let mut scan_secs = 0f32;
    let mut scan_tick = Instant::now();
    let mut voxel_tick = 0usize;

    while !stop.load(Ordering::SeqCst) {
        // ---- 0. Estado de la conexión (aunque no lleguen imágenes) ----
        if let Some(k) = kinect.as_ref() {
            let el = cnt_t.elapsed().as_secs_f32();
            if el >= 0.5 {
                let (d, c) = k.counters();
                let mut st = shared.status.lk();
                st.depth_fps = (d - last_counts.0) as f32 / el;
                st.color_fps = (c - last_counts.1) as f32 / el;
                st.total_depth_frames = d;
                st.total_color_frames = c;
                st.since_frame = last_frame
                    .map(|t| t.elapsed().as_secs_f32())
                    .unwrap_or(f32::INFINITY);
                st.logs = freenect::recent_logs();
                last_counts = (d, c);
                cnt_t = Instant::now();
            }
        }

        // ---- 1. Obtener fotograma ----
        let frame: Option<(Vec<u16>, Vec<u8>, bool, bool)> = match &source {
            Source::Kinect(_) => {
                let k = kinect.as_ref().expect("kinect");
                match k.status() {
                    KinectStatus::Failed(e) => {
                        let mut st = shared.status.lk();
                        st.connecting = false;
                        st.logs = freenect::recent_logs();
                        drop(st);
                        return set_error(&shared, e);
                    }
                    KinectStatus::Streaming { motor, .. } if !announced => {
                        announced = true;
                        let mut st = shared.status.lk();
                        st.motor = motor;
                        st.connecting = false;
                    }
                    _ => {}
                }
                k.wait_frame(last_seq, Duration::from_millis(200)).map(|p| {
                    last_seq = p.seq;
                    (p.depth_mm, p.rgb, p.has_depth, p.has_rgb)
                })
            }
            Source::Demo => {
                let t0 = Instant::now();
                let a = (demo_k as f32 * 1.2).to_radians();
                let tilt = 0.12 * (demo_k as f32 * 0.04).sin();
                demo_k += 1;
                let f = synth::render(&intr, &synth::orbit_pose(a, tilt), 1.2, demo_k as u64);
                let el = t0.elapsed();
                if el < Duration::from_millis(66) {
                    std::thread::sleep(Duration::from_millis(66) - el);
                }
                Some((f.depth_mm, f.rgb, true, true))
            }
            Source::Session(_) => {
                let r = reader.as_mut().expect("lector");
                let total = r.len();
                match r.next_frame() {
                    Some((d, c)) => {
                        shared.status.lk().session_progress = Some((r.position(), total));
                        Some((d, c, true, true))
                    }
                    None => {
                        let mut st = shared.status.lk();
                        st.session_progress = Some((total, total));
                        st.running = false;
                        return;
                    }
                }
            }
        };
        let Some((depth, rgb, has_depth, has_rgb)) = frame else {
            continue;
        };
        last_frame = Some(Instant::now());

        // ---- 2. Vista en vivo y grabación ----
        let (near, far) = {
            let f = shared.fusion.lk();
            ((f.cfg.near * 1000.0) as u16, (f.cfg.far * 1000.0) as u16)
        };
        let in_range = if has_depth {
            depth.iter().filter(|&&d| d >= near && d <= far).count() as f32 * 100.0
                / depth.len().max(1) as f32
        } else {
            0.0
        };
        {
            let mut v = shared.view.lk();
            if has_depth {
                v.depth_mm = Some(depth.clone());
            }
            if has_rgb {
                v.rgb = Some(rgb.clone());
            }
            v.version += 1;
        }
        {
            let mut st = shared.status.lk();
            st.has_depth = has_depth;
            st.has_rgb = has_rgb;
            st.in_range_pct = in_range;
            st.since_frame = 0.0;
            st.connecting = false;
        }
        if !matches!(source, Source::Session(_)) && has_depth && has_rgb {
            let mut rec = shared.recorder.lk();
            if let Some(w) = rec.as_mut() {
                w.push(&depth, &rgb);
                let mut st = shared.status.lk();
                st.recorded = w.written.load(Ordering::Relaxed);
                st.record_dropped = w.dropped;
            }
        }

        // ---- 3. Fusión ----
        let scanning =
            shared.scanning.load(Ordering::SeqCst) || matches!(source, Source::Session(_));
        if scanning {
            scan_secs += scan_tick.elapsed().as_secs_f32().min(1.0);
        }
        scan_tick = Instant::now();
        if scanning && has_depth {
            let color = shared.color_preview.load(Ordering::Relaxed);
            let (stats, preview, pose, kfs, integrated, lost, aabb, voxels) = {
                let mut f = shared.fusion.lk();
                let stats = f.process(&depth, if has_rgb { Some(&rgb[..]) } else { None });
                voxel_tick += 1;
                let voxels = if voxel_tick % 15 == 1 {
                    Some((f.volume.surface_voxels(), f.volume.weight.len()))
                } else {
                    None
                };
                (
                    stats,
                    f.preview(color),
                    f.pose,
                    f.keyframes.len(),
                    f.integrated_count,
                    f.is_lost(),
                    f.volume.aabb(),
                    voxels,
                )
            };
            if let Some(p) = preview {
                let mut v = shared.view.lk();
                v.recon = Some(p);
                v.version += 1;
            }
            let mut st = shared.status.lk();
            st.last = stats;
            st.pose = pose;
            st.keyframes = kfs;
            st.integrated = integrated;
            st.lost = lost;
            st.volume_min = aabb.0;
            st.volume_max = aabb.1;
            if integrated <= 1 {
                scan_secs = 0.0;
            }
            st.scan_seconds = scan_secs;
            st.track_quality = stats.overlap;
            if let Some((o, t)) = voxels {
                st.observed_voxels = o;
                st.total_voxels = t;
            }
        } else {
            let f = shared.fusion.lk();
            let aabb = f.volume.aabb();
            let mut st = shared.status.lk();
            st.pose = f.pose;
            st.volume_min = aabb.0;
            st.volume_max = aabb.1;
        }

        fps_n += 1;
        let el = fps_t.elapsed().as_secs_f32();
        if el >= 1.0 {
            shared.status.lk().fps = fps_n as f32 / el;
            fps_n = 0;
            fps_t = Instant::now();
        }
    }
    shared.status.lk().running = false;
}
