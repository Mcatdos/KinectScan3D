//! Acceso al Kinect de Xbox 360 mediante libfreenect cargada con `dlopen`.
//!
//! Se carga en tiempo de ejecución para que la app abra aunque la biblioteca
//! falte (modo demo / sesiones grabadas) y para poder llevarla dentro del
//! AppImage. Se usa el modo de profundidad "registrada": milímetros alineados
//! a la cámara RGB, 640x480 a 30 fps.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

pub const WIDTH: usize = 640;
pub const HEIGHT: usize = 480;

// ---- Tipos de libfreenect.h -------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FrameMode {
    reserved: u32,
    resolution: c_int,
    format: c_int,
    bytes: i32,
    width: i16,
    height: i16,
    data_bits_per_pixel: i8,
    padding_bits_per_pixel: i8,
    framerate: i8,
    is_valid: i8,
}

#[repr(C)]
struct TimeVal {
    tv_sec: i64,
    tv_usec: i64,
}

const RES_MEDIUM: c_int = 1;
const VIDEO_RGB: c_int = 0;
const DEPTH_REGISTERED: c_int = 4;
const DEPTH_MM: c_int = 5;
const DEVICE_MOTOR: c_int = 0x01;
const DEVICE_CAMERA: c_int = 0x02;
const LOG_ERROR: c_int = 1;
const LOG_WARNING: c_int = 2;
const LED_GREEN: c_int = 1;
const LED_BLINK_GREEN: c_int = 4;

type Ctx = c_void;
type Dev = c_void;
type FrameCb = extern "C" fn(*mut Dev, *mut c_void, u32);

#[allow(dead_code)]
struct Lib {
    path: String,
    init: unsafe extern "C" fn(*mut *mut Ctx, *mut c_void) -> c_int,
    shutdown: unsafe extern "C" fn(*mut Ctx) -> c_int,
    set_log_level: unsafe extern "C" fn(*mut Ctx, c_int),
    num_devices: unsafe extern "C" fn(*mut Ctx) -> c_int,
    select_subdevices: unsafe extern "C" fn(*mut Ctx, c_int),
    open_device: unsafe extern "C" fn(*mut Ctx, *mut *mut Dev, c_int) -> c_int,
    close_device: unsafe extern "C" fn(*mut Dev) -> c_int,
    set_user: unsafe extern "C" fn(*mut Dev, *mut c_void),
    get_user: unsafe extern "C" fn(*mut Dev) -> *mut c_void,
    set_depth_callback: unsafe extern "C" fn(*mut Dev, FrameCb),
    set_video_callback: unsafe extern "C" fn(*mut Dev, FrameCb),
    find_video_mode: unsafe extern "C" fn(c_int, c_int) -> FrameMode,
    find_depth_mode: unsafe extern "C" fn(c_int, c_int) -> FrameMode,
    set_video_mode: unsafe extern "C" fn(*mut Dev, FrameMode) -> c_int,
    set_depth_mode: unsafe extern "C" fn(*mut Dev, FrameMode) -> c_int,
    start_depth: unsafe extern "C" fn(*mut Dev) -> c_int,
    start_video: unsafe extern "C" fn(*mut Dev) -> c_int,
    stop_depth: unsafe extern "C" fn(*mut Dev) -> c_int,
    stop_video: unsafe extern "C" fn(*mut Dev) -> c_int,
    process_events_timeout: unsafe extern "C" fn(*mut Ctx, *mut TimeVal) -> c_int,
    set_tilt_degs: unsafe extern "C" fn(*mut Dev, f64) -> c_int,
    set_led: unsafe extern "C" fn(*mut Dev, c_int) -> c_int,
    set_log_callback: unsafe extern "C" fn(*mut Ctx, LogCb),
}

type LogCb = extern "C" fn(*mut Ctx, c_int, *const c_char);

static LOGS: Mutex<std::collections::VecDeque<String>> =
    Mutex::new(std::collections::VecDeque::new());

fn push_log(msg: String) {
    if let Ok(mut l) = LOGS.lock() {
        if l.back() == Some(&msg) {
            return;
        }
        l.push_back(msg);
        while l.len() > 40 {
            l.pop_front();
        }
    }
}

extern "C" fn log_cb(_ctx: *mut Ctx, level: c_int, msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    let text = unsafe { CStr::from_ptr(msg) }
        .to_string_lossy()
        .trim()
        .to_string();
    let tag = match level {
        0 => "FATAL",
        1 => "ERROR",
        2 => "AVISO",
        _ => "INFO",
    };
    push_log(format!("[{tag}] {text}"));
}

/// Últimos mensajes de libfreenect (para diagnóstico).
pub fn recent_logs() -> Vec<String> {
    LOGS.lock()
        .map(|l| l.iter().cloned().collect())
        .unwrap_or_default()
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}
const RTLD_NOW: c_int = 2;

static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();

fn candidate_paths() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("KINECTSCAN_FREENECT") {
        v.push(p);
    }
    if let Ok(appdir) = std::env::var("APPDIR") {
        v.push(format!("{appdir}/usr/lib/libfreenect.so.0"));
        v.push(format!("{appdir}/usr/lib/libfreenect.so"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            v.push(dir.join("../lib/libfreenect.so.0").display().to_string());
            v.push(dir.join("libfreenect.so.0").display().to_string());
        }
    }
    for p in [
        "libfreenect.so.0",
        "libfreenect.so",
        "/usr/lib/libfreenect.so.0",
        "/usr/local/lib/libfreenect.so.0",
        "/usr/local/lib64/libfreenect.so.0",
        "/usr/lib/x86_64-linux-gnu/libfreenect.so.0",
    ] {
        v.push(p.to_string());
    }
    v
}

fn load() -> &'static Result<Lib, String> {
    LIB.get_or_init(|| unsafe {
        let mut errors = Vec::new();
        for path in candidate_paths() {
            let c = CString::new(path.clone()).unwrap();
            let h = dlopen(c.as_ptr(), RTLD_NOW);
            if h.is_null() {
                let e = dlerror();
                if !e.is_null() {
                    errors.push(CStr::from_ptr(e).to_string_lossy().into_owned());
                }
                continue;
            }
            let sym = |name: &str| -> Result<*mut c_void, String> {
                let c = CString::new(name).unwrap();
                let p = dlsym(h, c.as_ptr());
                if p.is_null() {
                    Err(format!("{path}: falta el símbolo {name}"))
                } else {
                    Ok(p)
                }
            };
            macro_rules! f {
                ($name:expr) => {
                    match sym($name) {
                        Ok(p) => std::mem::transmute::<*mut c_void, _>(p),
                        Err(e) => {
                            errors.push(e);
                            continue;
                        }
                    }
                };
            }
            let lib = Lib {
                path: path.clone(),
                init: f!("freenect_init"),
                shutdown: f!("freenect_shutdown"),
                set_log_level: f!("freenect_set_log_level"),
                num_devices: f!("freenect_num_devices"),
                select_subdevices: f!("freenect_select_subdevices"),
                open_device: f!("freenect_open_device"),
                close_device: f!("freenect_close_device"),
                set_user: f!("freenect_set_user"),
                get_user: f!("freenect_get_user"),
                set_depth_callback: f!("freenect_set_depth_callback"),
                set_video_callback: f!("freenect_set_video_callback"),
                find_video_mode: f!("freenect_find_video_mode"),
                find_depth_mode: f!("freenect_find_depth_mode"),
                set_video_mode: f!("freenect_set_video_mode"),
                set_depth_mode: f!("freenect_set_depth_mode"),
                start_depth: f!("freenect_start_depth"),
                start_video: f!("freenect_start_video"),
                stop_depth: f!("freenect_stop_depth"),
                stop_video: f!("freenect_stop_video"),
                process_events_timeout: f!("freenect_process_events_timeout"),
                set_tilt_degs: f!("freenect_set_tilt_degs"),
                set_led: f!("freenect_set_led"),
                set_log_callback: f!("freenect_set_log_callback"),
            };
            return Ok(lib);
        }
        Err(format!(
            "No se encontró libfreenect. Instálala (paru -S libfreenect) o usa el AppImage que la incluye.\n{}",
            errors.join("\n")
        ))
    })
}

/// Ruta de la biblioteca cargada o el error.
pub fn library_status() -> Result<String, String> {
    match load() {
        Ok(l) => Ok(l.path.clone()),
        Err(e) => Err(e.clone()),
    }
}

/// Número de Kinect conectados (cuenta las unidades detectadas por libfreenect).
pub fn count_devices() -> Result<usize, String> {
    let lib = load().as_ref().map_err(|e| e.clone())?;
    unsafe {
        let mut ctx: *mut Ctx = std::ptr::null_mut();
        if (lib.init)(&mut ctx, std::ptr::null_mut()) < 0 || ctx.is_null() {
            return Err("freenect_init falló (¿permisos USB?)".into());
        }
        (lib.set_log_level)(ctx, LOG_ERROR);
        let n = (lib.num_devices)(ctx);
        (lib.shutdown)(ctx);
        Ok(n.max(0) as usize)
    }
}

// ---- Flujo de fotogramas -----------------------------------------------------

#[derive(Clone)]
pub struct FramePair {
    /// Profundidad en mm alineada a la cámara RGB (0 = sin dato).
    pub depth_mm: Vec<u16>,
    pub rgb: Vec<u8>,
    pub seq: u64,
    /// false = el Kinect aún no envía profundidad (la imagen viene en ceros).
    pub has_depth: bool,
    /// false = el Kinect aún no envía color.
    pub has_rgb: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum KinectStatus {
    Starting,
    Streaming { registered: bool, motor: bool },
    Failed(String),
    Stopped,
}

struct Inner {
    frame: Mutex<Option<FramePair>>,
    cond: Condvar,
    status: Mutex<KinectStatus>,
    stop: AtomicBool,
    tilt: AtomicI32,
    seq: AtomicU64,
    depth_frames: AtomicU64,
    video_frames: AtomicU64,
}

struct DevUser {
    inner: Arc<Inner>,
    rgb: Vec<u8>,
    depth: Vec<u16>,
    has_rgb: bool,
    has_depth: bool,
    /// Fotogramas de color seguidos sin profundidad, y al revés.
    video_since_depth: u32,
    depth_since_video: u32,
}

/// Fotogramas de una cámara sin noticias de la otra para darla por muerta
/// (~1/3 s). Lo último que mandó ya no cuenta: fusionarlo como si fuera nuevo
/// ensucia el modelo.
const STALE_AFTER: u32 = 10;

fn publish(user: &mut DevUser) {
    let seq = user.inner.seq.fetch_add(1, Ordering::SeqCst) + 1;
    let pair = FramePair {
        depth_mm: user.depth.clone(),
        rgb: user.rgb.clone(),
        seq,
        has_depth: user.has_depth,
        has_rgb: user.has_rgb,
    };
    if let Ok(mut f) = user.inner.frame.lock() {
        *f = Some(pair);
    }
    user.inner.cond.notify_all();
}

extern "C" fn depth_cb(dev: *mut Dev, data: *mut c_void, _ts: u32) {
    let Ok(lib) = load() else { return };
    unsafe {
        let user = (lib.get_user)(dev) as *mut DevUser;
        if user.is_null() || data.is_null() {
            return;
        }
        let user = &mut *user;
        let src = std::slice::from_raw_parts(data as *const u16, WIDTH * HEIGHT);
        user.depth.copy_from_slice(src);
        user.has_depth = true;
        user.video_since_depth = 0;
        user.depth_since_video += 1;
        if user.depth_since_video > STALE_AFTER {
            user.has_rgb = false;
        }
        user.inner.depth_frames.fetch_add(1, Ordering::Relaxed);
        publish(user);
    }
}

extern "C" fn video_cb(dev: *mut Dev, data: *mut c_void, _ts: u32) {
    let Ok(lib) = load() else { return };
    unsafe {
        let user = (lib.get_user)(dev) as *mut DevUser;
        if user.is_null() || data.is_null() {
            return;
        }
        let user = &mut *user;
        let src = std::slice::from_raw_parts(data as *const u8, WIDTH * HEIGHT * 3);
        user.rgb.copy_from_slice(src);
        user.has_rgb = true;
        user.depth_since_video = 0;
        user.inner.video_frames.fetch_add(1, Ordering::Relaxed);
        // Si la profundidad no llega, publicar igual para ver el color.
        user.video_since_depth += 1;
        if user.video_since_depth > STALE_AFTER {
            user.has_depth = false;
            publish(user);
        }
    }
}

pub struct KinectStream {
    inner: Arc<Inner>,
    thread: Option<JoinHandle<()>>,
}

impl KinectStream {
    /// Abre el Kinect número `index` en un hilo propio.
    pub fn start(index: usize) -> KinectStream {
        let inner = Arc::new(Inner {
            frame: Mutex::new(None),
            cond: Condvar::new(),
            status: Mutex::new(KinectStatus::Starting),
            stop: AtomicBool::new(false),
            tilt: AtomicI32::new(i32::MIN),
            seq: AtomicU64::new(0),
            depth_frames: AtomicU64::new(0),
            video_frames: AtomicU64::new(0),
        });
        let th_inner = inner.clone();
        let thread = std::thread::Builder::new()
            .name("kinect".into())
            .spawn(move || {
                let result = run_device(index, th_inner.clone());
                let mut st = th_inner.status.lock().unwrap();
                *st = match result {
                    Ok(()) => KinectStatus::Stopped,
                    Err(e) => KinectStatus::Failed(e),
                };
                th_inner.cond.notify_all();
            })
            .ok();
        KinectStream { inner, thread }
    }

    pub fn status(&self) -> KinectStatus {
        self.inner.status.lock().unwrap().clone()
    }

    /// Espera un fotograma más nuevo que `last_seq`.
    pub fn wait_frame(&self, last_seq: u64, timeout: Duration) -> Option<FramePair> {
        let guard = self.inner.frame.lock().unwrap();
        let (guard, _) = self
            .inner
            .cond
            .wait_timeout_while(guard, timeout, |f| {
                f.as_ref().map(|p| p.seq <= last_seq).unwrap_or(true)
                    && !self.inner.stop.load(Ordering::SeqCst)
            })
            .unwrap();
        guard.as_ref().filter(|p| p.seq > last_seq).cloned()
    }

    /// Fotogramas recibidos desde que se abrió: (profundidad, color).
    pub fn counters(&self) -> (u64, u64) {
        (
            self.inner.depth_frames.load(Ordering::Relaxed),
            self.inner.video_frames.load(Ordering::Relaxed),
        )
    }

    /// Inclinación del motor en grados (-27 a 27).
    pub fn set_tilt(&self, degrees: i32) {
        self.inner
            .tilt
            .store(degrees.clamp(-27, 27), Ordering::SeqCst);
    }

    pub fn stop(&mut self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        self.inner.cond.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for KinectStream {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_device(index: usize, inner: Arc<Inner>) -> Result<(), String> {
    let lib = load().as_ref().map_err(|e| e.clone())?;
    unsafe {
        let mut ctx: *mut Ctx = std::ptr::null_mut();
        if (lib.init)(&mut ctx, std::ptr::null_mut()) < 0 || ctx.is_null() {
            return Err("No se pudo iniciar libfreenect.".into());
        }
        (lib.set_log_callback)(ctx, log_cb);
        (lib.set_log_level)(ctx, LOG_WARNING);
        let n = (lib.num_devices)(ctx);
        if n <= 0 {
            (lib.shutdown)(ctx);
            return Err(
                "No se detectó ningún Kinect. Revisa el cable USB y el adaptador de corriente."
                    .into(),
            );
        }
        if index as c_int >= n {
            (lib.shutdown)(ctx);
            return Err(format!(
                "Solo hay {n} Kinect(s); el índice {index} no existe."
            ));
        }
        let mut dev: *mut Dev = std::ptr::null_mut();
        let mut motor = true;
        (lib.select_subdevices)(ctx, DEVICE_CAMERA | DEVICE_MOTOR);
        if (lib.open_device)(ctx, &mut dev, index as c_int) < 0 || dev.is_null() {
            motor = false;
            (lib.select_subdevices)(ctx, DEVICE_CAMERA);
            if (lib.open_device)(ctx, &mut dev, index as c_int) < 0 || dev.is_null() {
                (lib.shutdown)(ctx);
                return Err(concat!(
                    "No se pudo abrir la cámara del Kinect.\n",
                    "• Si en lsusb solo aparece \"Xbox NUI Motor\", falta la corriente: ",
                    "el Kinect 1414 necesita su adaptador de 12 V.\n",
                    "• Permisos: instala la regla udev incluida (51-kinect.rules) y reconecta.\n",
                    "• Si el módulo gspca_kinect tomó la cámara: sudo modprobe -r gspca_kinect"
                )
                .into());
            }
        }

        let mut user = Box::new(DevUser {
            inner: inner.clone(),
            rgb: vec![0u8; WIDTH * HEIGHT * 3],
            depth: vec![0u16; WIDTH * HEIGHT],
            has_rgb: false,
            has_depth: false,
            video_since_depth: 0,
            depth_since_video: 0,
        });
        let user_ptr: *mut DevUser = &mut *user;
        (lib.set_user)(dev, user_ptr as *mut c_void);
        (lib.set_depth_callback)(dev, depth_cb);
        (lib.set_video_callback)(dev, video_cb);

        let vmode = (lib.find_video_mode)(RES_MEDIUM, VIDEO_RGB);
        let mut registered = true;
        let mut dmode = (lib.find_depth_mode)(RES_MEDIUM, DEPTH_REGISTERED);
        if dmode.is_valid == 0 {
            registered = false;
            dmode = (lib.find_depth_mode)(RES_MEDIUM, DEPTH_MM);
        }
        let cleanup = |msg: &str| -> Result<(), String> {
            (lib.close_device)(dev);
            (lib.shutdown)(ctx);
            Err(msg.to_string())
        };
        if vmode.is_valid == 0 || dmode.is_valid == 0 {
            return cleanup("libfreenect no ofrece los modos RGB/profundidad necesarios.");
        }
        if (lib.set_video_mode)(dev, vmode) < 0 || (lib.set_depth_mode)(dev, dmode) < 0 {
            return cleanup("No se pudo configurar el modo de video/profundidad.");
        }
        if (lib.start_video)(dev) < 0 || (lib.start_depth)(dev) < 0 {
            return cleanup("No se pudo iniciar la transmisión (¿otro programa usa el Kinect?).");
        }
        if motor {
            (lib.set_led)(dev, LED_GREEN);
        }
        *inner.status.lock().unwrap() = KinectStatus::Streaming { registered, motor };

        let mut fails = 0;
        while !inner.stop.load(Ordering::SeqCst) {
            let mut tv = TimeVal {
                tv_sec: 0,
                tv_usec: 20_000,
            };
            let r = (lib.process_events_timeout)(ctx, &mut tv);
            if r < 0 {
                fails += 1;
                push_log(format!(
                    "[ERROR] freenect_process_events devolvió {r} (fallo USB)"
                ));
                if fails > 50 {
                    (lib.stop_depth)(dev);
                    (lib.stop_video)(dev);
                    return cleanup("Se perdió la conexión con el Kinect.");
                }
            } else {
                fails = 0;
            }
            let t = inner.tilt.swap(i32::MIN, Ordering::SeqCst);
            if t != i32::MIN && motor {
                (lib.set_tilt_degs)(dev, t as f64);
            }
        }
        (lib.stop_depth)(dev);
        (lib.stop_video)(dev);
        if motor {
            (lib.set_led)(dev, LED_BLINK_GREEN);
        }
        (lib.close_device)(dev);
        (lib.shutdown)(ctx);
        drop(user);
        Ok(())
    }
}
