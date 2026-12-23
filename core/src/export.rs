//! Exportadores de malla: PLY (con color), GLB (glTF binario), OBJ y STL.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Result, Write};
use std::path::{Path, PathBuf};

use crate::math::Vec3;
use crate::mesh::Mesh;
use crate::texture::Texture;

fn ensure_normals(mesh: &Mesh) -> std::borrow::Cow<'_, Mesh> {
    if mesh.normals.len() == mesh.positions.len() {
        std::borrow::Cow::Borrowed(mesh)
    } else {
        let mut m = mesh.clone();
        m.compute_normals();
        std::borrow::Cow::Owned(m)
    }
}

fn color_of(mesh: &Mesh, i: usize) -> [u8; 3] {
    mesh.colors.get(i).copied().unwrap_or([200, 200, 200])
}

/// PLY binario con normales y color por vértice (MeshLab, Blender, CloudCompare).
pub fn write_ply(mesh: &Mesh, path: &Path) -> Result<()> {
    let mesh = ensure_normals(mesh);
    let mut f = BufWriter::new(File::create(path)?);
    write!(
        f,
        "ply\nformat binary_little_endian 1.0\ncomment KinectScan 3D\n\
         element vertex {}\nproperty float x\nproperty float y\nproperty float z\n\
         property float nx\nproperty float ny\nproperty float nz\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\n\
         element face {}\nproperty list uchar int vertex_indices\nend_header\n",
        mesh.positions.len(),
        mesh.indices.len()
    )?;
    for (i, p) in mesh.positions.iter().enumerate() {
        let n = mesh.normals[i];
        for v in [p.x, p.y, p.z, n.x, n.y, n.z] {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(&color_of(&mesh, i))?;
    }
    for t in &mesh.indices {
        f.write_all(&[3u8])?;
        for &v in t {
            f.write_all(&(v as i32).to_le_bytes())?;
        }
    }
    f.flush()
}

/// STL binario (para impresión 3D; no guarda color).
pub fn write_stl(mesh: &Mesh, path: &Path) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    let mut header = [0u8; 80];
    let tag = b"KinectScan 3D binary STL";
    header[..tag.len()].copy_from_slice(tag);
    f.write_all(&header)?;
    f.write_all(&(mesh.indices.len() as u32).to_le_bytes())?;
    for t in &mesh.indices {
        let (a, b, c) = (
            mesh.positions[t[0] as usize],
            mesh.positions[t[1] as usize],
            mesh.positions[t[2] as usize],
        );
        let n = (b - a).cross(c - a).normalized();
        for v in [n, a, b, c] {
            for x in [v.x, v.y, v.z] {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        f.write_all(&[0u8, 0u8])?;
    }
    f.flush()
}

/// OBJ con color por vértice (extensión "v x y z r g b" que leen Blender y
/// MeshLab). Con textura escribe además el `.mtl` y el `.png` junto al OBJ; los
/// triángulos siguen compartiendo vértices, así que en Blender llega soldado.
/// Devuelve los archivos escritos.
pub fn write_obj(mesh: &Mesh, tex: Option<(&Texture, &[u8])>, path: &Path) -> Result<Vec<PathBuf>> {
    let mesh = ensure_normals(mesh);
    let mut files = vec![path.to_path_buf()];
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "# KinectScan 3D")?;
    if let Some((_, png)) = tex {
        let (mtl, img) = (path.with_extension("mtl"), path.with_extension("png"));
        let name = |p: &Path| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        std::fs::write(&img, png)?;
        std::fs::write(
            &mtl,
            format!(
                "newmtl escaneo\nKa 0 0 0\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {}\n",
                name(&img)
            ),
        )?;
        writeln!(f, "mtllib {}\nusemtl escaneo", name(&mtl))?;
        files.extend([mtl, img]);
    }
    for (i, p) in mesh.positions.iter().enumerate() {
        let c = color_of(&mesh, i).map(|v| v as f32 / 255.0);
        writeln!(
            f,
            "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
            p.x, p.y, p.z, c[0], c[1], c[2]
        )?;
    }
    for n in &mesh.normals {
        writeln!(f, "vn {:.5} {:.5} {:.5}", n.x, n.y, n.z)?;
    }
    if let Some((t, _)) = tex {
        // OBJ mide V desde abajo.
        for c in t.uv.iter().flatten() {
            writeln!(f, "vt {:.6} {:.6}", c[0], 1.0 - c[1])?;
        }
    }
    for (ti, t) in mesh.indices.iter().enumerate() {
        let [a, b, c] = t.map(|v| v + 1);
        if tex.is_some() {
            let k = ti * 3 + 1;
            writeln!(f, "f {a}/{}/{a} {b}/{}/{b} {c}/{}/{c}", k, k + 1, k + 2)?;
        } else {
            writeln!(f, "f {a}//{a} {b}//{b} {c}//{c}")?;
        }
    }
    f.flush()?;
    Ok(files)
}

/// glTF guarda el color por vértice en espacio lineal. Con 16 bits los tonos
/// oscuros no se escalonan.
fn srgb_to_linear_u16(c: u8) -> u16 {
    let s = c as f32 / 255.0;
    let l = if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    };
    (l * 65535.0 + 0.5) as u16
}

/// glTF 2.0 binario (.glb) con normales y, si hay, textura incrustada; si no,
/// color por vértice.
pub fn write_glb(
    mesh: &Mesh,
    tex: Option<(&Texture, &[u8])>,
    path: &Path,
    name: &str,
) -> Result<()> {
    let mesh = ensure_normals(mesh);
    // En glTF cada vértice lleva una sola coordenada de textura: los que caen
    // en la costura entre dos parches se duplican.
    let mut verts: Vec<(u32, [f32; 2])> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(mesh.indices.len() * 3);
    if let Some((t, _)) = tex {
        let mut seen: HashMap<(u32, [u32; 2]), u32> = HashMap::new();
        for (tri, uv) in mesh.indices.iter().zip(&t.uv) {
            for (&v, &c) in tri.iter().zip(uv) {
                let id = *seen.entry((v, c.map(f32::to_bits))).or_insert_with(|| {
                    verts.push((v, c));
                    verts.len() as u32 - 1
                });
                indices.push(id);
            }
        }
    } else {
        verts.extend((0..mesh.positions.len() as u32).map(|v| (v, [0.0; 2])));
        indices.extend(mesh.indices.iter().flatten());
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<String> = Vec::new();
    let mut close = |bin: &mut Vec<u8>, start: usize, target: &str| {
        views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{start},\"byteLength\":{}{target}}}",
            bin.len() - start
        ));
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        bin.len()
    };
    let floats = |bin: &mut Vec<u8>, v: &[f32]| {
        for x in v {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    };
    const VERTEX: &str = ",\"target\":34962";
    for (v, _) in &verts {
        floats(&mut bin, &mesh.positions[*v as usize].to_array());
    }
    let mut at = close(&mut bin, 0, VERTEX);
    for (v, _) in &verts {
        let n = mesh.normals[*v as usize];
        let n = if n.norm2() > 0.5 {
            n
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        floats(&mut bin, &n.to_array());
    }
    at = close(&mut bin, at, VERTEX);
    for (v, uv) in &verts {
        if tex.is_some() {
            floats(&mut bin, uv);
        } else {
            for c in color_of(&mesh, *v as usize) {
                bin.extend_from_slice(&srgb_to_linear_u16(c).to_le_bytes());
            }
            bin.extend_from_slice(&u16::MAX.to_le_bytes());
        }
    }
    at = close(&mut bin, at, VERTEX);
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    at = close(&mut bin, at, ",\"target\":34963");
    if let Some((_, png)) = tex {
        bin.extend_from_slice(png);
        close(&mut bin, at, "");
    }

    let safe_name: String = name
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | ' '))
        .collect();
    let (attr, accessor, images, base) = if tex.is_some() {
        (
            "TEXCOORD_0",
            "\"componentType\":5126,\"type\":\"VEC2\"",
            ",\"images\":[{\"bufferView\":4,\"mimeType\":\"image/png\"}],\
             \"samplers\":[{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":33071,\"wrapT\":33071}],\
             \"textures\":[{\"source\":0,\"sampler\":0}]",
            "\"baseColorTexture\":{\"index\":0},",
        )
    } else {
        (
            "COLOR_0",
            "\"componentType\":5123,\"normalized\":true,\"type\":\"VEC4\"",
            "",
            "",
        )
    };
    let (lo, hi) = mesh.bounds();
    let vec = |v: Vec3| format!("[{},{},{}]", fmt_f(v.x), fmt_f(v.y), fmt_f(v.z));
    let nv = verts.len();
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"KinectScan 3D\"}},\
         \"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\
         \"nodes\":[{{\"mesh\":0,\"name\":\"{safe_name}\"}}],\
         \"meshes\":[{{\"name\":\"{safe_name}\",\"primitives\":[{{\"attributes\":\
         {{\"POSITION\":0,\"NORMAL\":1,\"{attr}\":2}},\"indices\":3,\"material\":0,\"mode\":4}}]}}],\
         \"materials\":[{{\"name\":\"escaneo\",\"pbrMetallicRoughness\":{{{base}\
         \"metallicFactor\":0,\"roughnessFactor\":0.9}},\"doubleSided\":true}}]{images},\
         \"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{}],\"accessors\":[\
         {{\"bufferView\":0,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\",\"min\":{},\"max\":{}}},\
         {{\"bufferView\":1,\"componentType\":5126,\"count\":{nv},\"type\":\"VEC3\"}},\
         {{\"bufferView\":2,{accessor},\"count\":{nv}}},\
         {{\"bufferView\":3,\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}]}}",
        bin.len(),
        views.join(","),
        vec(lo),
        vec(hi),
        indices.len(),
    );
    let mut json = json.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut f = BufWriter::new(File::create(path)?);
    for v in [
        0x4654_6C67u32,
        2,
        total as u32,
        json.len() as u32,
        0x4E4F_534A,
    ] {
        f.write_all(&v.to_le_bytes())?;
    }
    f.write_all(&json)?;
    f.write_all(&(bin.len() as u32).to_le_bytes())?;
    f.write_all(&0x004E_4942u32.to_le_bytes())?;
    f.write_all(&bin)?;
    f.flush()
}

/// JSON no admite NaN/inf, y el redondeo a 6 decimales dejaría vértices fuera
/// de la caja declarada: se escribe el valor exacto.
fn fmt_f(v: f32) -> String {
    if v.is_finite() {
        v.to_string()
    } else {
        "0".to_string()
    }
}
