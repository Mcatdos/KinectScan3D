//! Escritor PNG mínimo (sin compresión: bloques "stored" de zlib). Sirve para
//! que el núcleo pueda guardar imágenes sin dependencias; la app usa JPEG.

use std::io::{Result, Write};
use std::path::Path;

fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for (n, e) in t.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *e = c;
    }
    t
}

fn crc32(table: &[u32; 256], parts: &[&[u8]]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for p in parts {
        for &b in *p {
            c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
        }
    }
    c ^ 0xFFFF_FFFF
}

fn chunk(w: &mut impl Write, table: &[u32; 256], kind: &[u8; 4], data: &[u8]) -> Result<()> {
    w.write_all(&(data.len() as u32).to_be_bytes())?;
    w.write_all(kind)?;
    w.write_all(data)?;
    w.write_all(&crc32(table, &[kind, data]).to_be_bytes())
}

/// Guarda un PNG. Ver `encode_png`.
pub fn write_png(path: &Path, w: usize, h: usize, channels: usize, data: &[u8]) -> Result<()> {
    std::fs::write(path, encode_png(w, h, channels, data)?)
}

/// PNG en memoria. `channels`: 1 (gris), 3 (RGB) o 4 (RGBA), 8 bits.
pub fn encode_png(w: usize, h: usize, channels: usize, data: &[u8]) -> Result<Vec<u8>> {
    assert!(data.len() >= w * h * channels);
    let color_type = match channels {
        1 => 0u8,
        3 => 2,
        4 => 6,
        _ => panic!("canales no soportados"),
    };
    let table = crc_table();
    // Datos crudos con byte de filtro 0 por fila.
    let row = w * channels;
    let mut raw = Vec::with_capacity((row + 1) * h);
    for y in 0..h {
        raw.push(0);
        raw.extend_from_slice(&data[y * row..(y + 1) * row]);
    }
    let mut z = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    z.extend_from_slice(&[0x78, 0x01]);
    let mut chunks = raw.chunks(65535).peekable();
    while let Some(c) = chunks.next() {
        let last = chunks.peek().is_none();
        z.push(if last { 1 } else { 0 });
        let len = c.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut f = Vec::with_capacity(z.len() + 64);
    f.write_all(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])?;
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
    chunk(&mut f, &table, b"IHDR", &ihdr)?;
    chunk(&mut f, &table, b"IDAT", &z)?;
    chunk(&mut f, &table, b"IEND", &[])?;
    Ok(f)
}
