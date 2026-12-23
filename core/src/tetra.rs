//! Extracción de superficie con "marching tetrahedra" sobre la triangulación de
//! Kuhn (6 tetraedros por cubo). Es estanca, sin casos ambiguos y coloca los
//! vértices exactamente en el cruce por cero de la TSDF. Genera más triángulos
//! que marching cubes, pero la decimación QEM los reduce después.

use std::collections::HashMap;

use crate::math::Vec3;
use crate::mesh::Mesh;
use crate::tsdf::{TsdfVolume, TSDF_SCALE};

/// Los 6 tetraedros de Kuhn: caminos de la esquina 0 a la 7 sumando un eje a la
/// vez (bit 1 = x, bit 2 = y, bit 4 = z).
const TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

pub fn extract(vol: &TsdfVolume, min_weight: u16) -> Mesh {
    let [nx, ny, nz] = vol.dims;
    let mut mesh = Mesh::default();
    let mut cache: HashMap<u64, u32> = HashMap::new();
    let min_weight = min_weight.max(1);
    let corner_off = |c: usize| -> (usize, usize, usize) { (c & 1, (c >> 1) & 1, (c >> 2) & 1) };

    let mut vals = [0f32; 8];
    let mut gidx = [0usize; 8];
    for z in 0..nz.saturating_sub(1) {
        for y in 0..ny.saturating_sub(1) {
            'cell: for x in 0..nx.saturating_sub(1) {
                let mut any_neg = false;
                let mut any_pos = false;
                let mut observed = 0u8;
                for c in 0..8 {
                    let (dx, dy, dz) = corner_off(c);
                    let i = vol.idx(x + dx, y + dy, z + dz);
                    gidx[c] = i;
                    if vol.weight[i] < min_weight {
                        vals[c] = f32::NAN;
                        continue;
                    }
                    observed |= 1 << c;
                    let v = vol.tsdf[i] as f32 / TSDF_SCALE;
                    vals[c] = v;
                    if v < 0.0 {
                        any_neg = true;
                    } else {
                        any_pos = true;
                    }
                }
                if !(any_neg && any_pos) {
                    continue 'cell;
                }
                for tet in TETS.iter() {
                    // Cada tetraedro solo necesita sus 4 esquinas observadas.
                    if tet.iter().any(|&c| observed & (1 << c) == 0) {
                        continue;
                    }
                    polygonize_tet(vol, tet, &vals, &gidx, x, y, z, &mut mesh, &mut cache);
                }
            }
        }
    }
    mesh
}

#[allow(clippy::too_many_arguments)]
fn polygonize_tet(
    vol: &TsdfVolume,
    tet: &[usize; 4],
    vals: &[f32; 8],
    gidx: &[usize; 8],
    x: usize,
    y: usize,
    z: usize,
    mesh: &mut Mesh,
    cache: &mut HashMap<u64, u32>,
) {
    let s: [f32; 4] = [vals[tet[0]], vals[tet[1]], vals[tet[2]], vals[tet[3]]];
    let inside: Vec<usize> = (0..4).filter(|&i| s[i] < 0.0).collect();
    let outside: Vec<usize> = (0..4).filter(|&i| s[i] >= 0.0).collect();
    if inside.is_empty() || outside.is_empty() {
        return;
    }
    // Descarta cruces falsos entre regiones truncadas (+1 contra -1).
    // (La TSDF proyectiva no es una distancia exacta: en ángulos rasantes dos
    // vóxeles vecinos pueden diferir bastante sin ser un cruce falso.)
    for &a in &inside {
        for &b in &outside {
            if s[a] < -0.9 && s[b] > 0.9 {
                return;
            }
        }
    }
    let corner_pos = |c: usize| -> Vec3 {
        vol.voxel_center(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1))
    };
    let mut edge_vertex = |a: usize, b: usize, mesh: &mut Mesh| -> u32 {
        // a, b son índices locales del tetraedro; ordenar por la esquina menor.
        let (ca, cb) = (tet[a], tet[b]);
        let (lo, hi) = if ca < cb { (ca, cb) } else { (cb, ca) };
        let key = (gidx[lo] as u64) * 8 + ((lo ^ hi) as u64);
        if let Some(&id) = cache.get(&key) {
            return id;
        }
        let (va, vb) = (vals[ca], vals[cb]);
        // Un cruce justo en una esquina juntaría varios vértices en un punto
        // (triángulos nulos y aristas no-manifold). 2% de vóxel es ~0.03 mm.
        let t = (va / (va - vb)).clamp(0.02, 0.98);
        let p = corner_pos(ca).lerp(corner_pos(cb), t);
        let c = vol.sample_color(p);
        let id = mesh.positions.len() as u32;
        mesh.positions.push(p);
        mesh.colors.push(c);
        cache.insert(key, id);
        id
    };

    // Dirección "hacia afuera" = de las esquinas negativas a las positivas.
    let centroid = |idx: &[usize]| -> Vec3 {
        let mut acc = Vec3::ZERO;
        for &i in idx {
            acc += corner_pos(tet[i]);
        }
        acc * (1.0 / idx.len() as f32)
    };
    let outward = centroid(&outside) - centroid(&inside);

    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(2);
    match inside.len() {
        1 => {
            let i = inside[0];
            tris.push([
                edge_vertex(i, outside[0], mesh),
                edge_vertex(i, outside[1], mesh),
                edge_vertex(i, outside[2], mesh),
            ]);
        }
        3 => {
            let o = outside[0];
            tris.push([
                edge_vertex(o, inside[0], mesh),
                edge_vertex(o, inside[1], mesh),
                edge_vertex(o, inside[2], mesh),
            ]);
        }
        _ => {
            let (a, b) = (inside[0], inside[1]);
            let (c, d) = (outside[0], outside[1]);
            let ac = edge_vertex(a, c, mesh);
            let ad = edge_vertex(a, d, mesh);
            let bd = edge_vertex(b, d, mesh);
            let bc = edge_vertex(b, c, mesh);
            tris.push([ac, ad, bd]);
            tris.push([ac, bd, bc]);
        }
    }
    // Orientar con la normal hacia afuera; el quad comparte orientación.
    let t0 = tris[0];
    let p = &mesh.positions;
    let n = (p[t0[1] as usize] - p[t0[0] as usize]).cross(p[t0[2] as usize] - p[t0[0] as usize]);
    let flip = n.dot(outward) < 0.0;
    for mut t in tris {
        if flip {
            t.swap(1, 2);
        }
        if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
            mesh.indices.push(t);
        }
    }
}
