//! Grabación y lectura de sesiones (profundidad PNG de 16 bits + color JPEG),
//! para reconstruir después con más calidad o con otros ajustes.

use std::fs;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;

use scan_core::freenect::{HEIGHT, WIDTH};

pub struct SessionWriter {
    tx: Option<SyncSender<(usize, Vec<u16>, Vec<u8>)>>,
    thread: Option<JoinHandle<()>>,
    pub written: Arc<AtomicUsize>,
    pub dropped: usize,
    next_index: usize,
}

fn write_jpeg(path: &Path, rgb: &[u8], w: u32, h: u32, quality: u8) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(file);
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode(rgb, w, h, image::ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())
}

/// Escritor de imágenes JPEG reutilizable (también para el dataset de splats).
pub fn jpeg_writer(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    write_jpeg(path, rgb, w as u32, h as u32, 95).map_err(std::io::Error::other)
}

/// PNG comprimido para las texturas.
pub fn encode_png(w: usize, h: usize, rgb: &[u8]) -> std::io::Result<Vec<u8>> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
        .map_err(std::io::Error::other)?;
    Ok(out)
}

impl SessionWriter {
    pub fn create(dir: &Path, fx: f32, fy: f32, cx: f32, cy: f32) -> Result<Self, String> {
        fs::create_dir_all(dir.join("depth")).map_err(|e| e.to_string())?;
        fs::create_dir_all(dir.join("rgb")).map_err(|e| e.to_string())?;
        let meta = format!(
            "{{\n  \"app\": \"KinectScan 3D\",\n  \"width\": {WIDTH},\n  \"height\": {HEIGHT},\n  \"fx\": {fx},\n  \"fy\": {fy},\n  \"cx\": {cx},\n  \"cy\": {cy},\n  \"depth\": \"PNG 16 bits, milímetros, registrada a RGB\"\n}}\n"
        );
        fs::write(dir.join("session.json"), meta).map_err(|e| e.to_string())?;
        let (tx, rx) = sync_channel::<(usize, Vec<u16>, Vec<u8>)>(12);
        let written = Arc::new(AtomicUsize::new(0));
        let w2 = written.clone();
        let d2 = dir.to_path_buf();
        let thread = std::thread::Builder::new()
            .name("grabador".into())
            .spawn(move || {
                for (i, depth, rgb) in rx {
                    let dpath = d2.join("depth").join(format!("{i:06}.png"));
                    let cpath = d2.join("rgb").join(format!("{i:06}.jpg"));
                    if let Some(img) = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(
                        WIDTH as u32,
                        HEIGHT as u32,
                        depth,
                    ) {
                        if img.save(&dpath).is_err() {
                            continue;
                        }
                    }
                    if write_jpeg(&cpath, &rgb, WIDTH as u32, HEIGHT as u32, 92).is_ok() {
                        w2.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(SessionWriter {
            tx: Some(tx),
            thread: Some(thread),
            written,
            dropped: 0,
            next_index: 1,
        })
    }

    /// Encola un fotograma; si el disco no alcanza, se descarta (no bloquea).
    pub fn push(&mut self, depth: &[u16], rgb: &[u8]) {
        if let Some(tx) = &self.tx {
            match tx.try_send((self.next_index, depth.to_vec(), rgb.to_vec())) {
                Ok(()) => self.next_index += 1,
                Err(TrySendError::Full(_)) => self.dropped += 1,
                Err(TrySendError::Disconnected(_)) => {}
            }
        }
    }

    pub fn finish(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for SessionWriter {
    fn drop(&mut self) {
        self.finish();
    }
}

pub struct SessionReader {
    pub dir: PathBuf,
    pub frames: Vec<String>,
    pos: usize,
}

impl SessionReader {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let ddir = dir.join("depth");
        let mut frames: Vec<String> = fs::read_dir(&ddir)
            .map_err(|e| format!("No se pudo leer {}: {e}", ddir.display()))?
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.strip_suffix(".png").map(|s| s.to_string())
            })
            .collect();
        frames.sort();
        if frames.is_empty() {
            return Err("La carpeta de sesión no tiene fotogramas (depth/*.png).".into());
        }
        Ok(SessionReader {
            dir: dir.to_path_buf(),
            frames,
            pos: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Siguiente fotograma (profundidad mm, RGB). Salta los dañados.
    pub fn next_frame(&mut self) -> Option<(Vec<u16>, Vec<u8>)> {
        while self.pos < self.frames.len() {
            let name = &self.frames[self.pos];
            self.pos += 1;
            let d = image::open(self.dir.join("depth").join(format!("{name}.png")));
            let c = image::open(self.dir.join("rgb").join(format!("{name}.jpg")));
            if let (Ok(d), Ok(c)) = (d, c) {
                let d = d.into_luma16();
                let c = c.into_rgb8();
                if d.width() as usize == WIDTH
                    && d.height() as usize == HEIGHT
                    && c.width() as usize == WIDTH
                    && c.height() as usize == HEIGHT
                {
                    return Some((d.into_raw(), c.into_raw()));
                }
            }
        }
        None
    }
}
