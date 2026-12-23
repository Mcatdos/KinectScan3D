//! Decimación por métricas de error cuadrático (Garland-Heckbert).
//!
//! Es adaptativa: en zonas planas colapsa muchos triángulos y donde hay
//! detalle (curvatura, bordes) los conserva. El límite principal es un error
//! geométrico en milímetros, así quedan "solo los polígonos necesarios".

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::math::Vec3;
use crate::mesh::Mesh;

#[derive(Clone, Debug)]
pub struct DecimateOptions {
    /// Error máximo permitido (RMS a los planos originales), en metros.
    pub max_error: f32,
    /// Número objetivo de triángulos (0 = sin límite, solo manda el error).
    pub target_triangles: usize,
    /// Penalizar el movimiento de los bordes abiertos.
    pub preserve_boundary: bool,
}

impl Default for DecimateOptions {
    fn default() -> Self {
        DecimateOptions {
            max_error: 0.0005,
            target_triangles: 0,
            preserve_boundary: true,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Quadric {
    q: [f64; 10],
    area: f64,
}

impl Quadric {
    fn plane(n: [f64; 3], d: f64, w: f64) -> Quadric {
        let [a, b, c] = n;
        Quadric {
            q: [
                a * a * w,
                a * b * w,
                a * c * w,
                a * d * w,
                b * b * w,
                b * c * w,
                b * d * w,
                c * c * w,
                c * d * w,
                d * d * w,
            ],
            area: w,
        }
    }
    fn add(&self, o: &Quadric) -> Quadric {
        let mut q = [0.0; 10];
        for (i, v) in q.iter_mut().enumerate() {
            *v = self.q[i] + o.q[i];
        }
        Quadric {
            q,
            area: self.area + o.area,
        }
    }
    fn eval(&self, p: [f64; 3]) -> f64 {
        let q = &self.q;
        let [x, y, z] = p;
        q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }
    /// Error normalizado (distancia cuadrática media a los planos).
    fn cost(&self, p: [f64; 3]) -> f64 {
        (self.eval(p) / self.area.max(1e-30)).max(0.0)
    }
    fn optimal(&self) -> Option<[f64; 3]> {
        let q = &self.q;
        let m = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
        let b = [-q[3], -q[6], -q[8]];
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let scale = (m[0][0] + m[1][1] + m[2][2]).abs().max(1e-30);
        if det.abs() < 1e-9 * scale * scale * scale {
            return None;
        }
        let inv = 1.0 / det;
        let x = [
            (b[0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (b[1] * m[2][2] - m[1][2] * b[2])
                + m[0][2] * (b[1] * m[2][1] - m[1][1] * b[2]))
                * inv,
            (m[0][0] * (b[1] * m[2][2] - m[1][2] * b[2])
                - b[0] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * b[2] - b[1] * m[2][0]))
                * inv,
            (m[0][0] * (m[1][1] * b[2] - b[1] * m[2][1])
                - m[0][1] * (m[1][0] * b[2] - b[1] * m[2][0])
                + b[0] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
                * inv,
        ];
        if x.iter().all(|v| v.is_finite()) {
            Some(x)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Cand {
    cost: f64,
    a: u32,
    b: u32,
    sa: u32,
    sb: u32,
    pos: [f64; 3],
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        // Desempate por índices: el mismo escaneo da siempre la misma malla.
        (self.cost.total_cmp(&o.cost)).then_with(|| (self.a, self.b).cmp(&(o.a, o.b)))
    }
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn len(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub fn decimate(mesh: &Mesh, opts: &DecimateOptions) -> Mesh {
    let nv = mesh.positions.len();
    if nv == 0 || mesh.indices.is_empty() {
        return mesh.clone();
    }
    let mut pos: Vec<[f64; 3]> = mesh.positions.iter().map(|p| p.to_f64()).collect();
    let mut col: Vec<[f32; 3]> = if mesh.colors.len() == nv {
        mesh.colors
            .iter()
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
            .collect()
    } else {
        vec![[180.0; 3]; nv]
    };
    let mut tris: Vec<[u32; 3]> = mesh.indices.clone();
    let mut tri_alive = vec![true; tris.len()];
    let mut live_tris = tris.len();
    let mut vert_alive = vec![true; nv];
    let mut stamp = vec![0u32; nv];
    let mut vert_tris: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut quad = vec![Quadric::default(); nv];

    for (ti, t) in tris.iter().enumerate() {
        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let n = cross(sub(b, a), sub(c, a));
        let l = len(n);
        if l < 1e-20 {
            for &v in t {
                vert_tris[v as usize].push(ti as u32);
            }
            continue;
        }
        let area = 0.5 * l;
        let nn = [n[0] / l, n[1] / l, n[2] / l];
        let d = -dot(nn, a);
        let q = Quadric::plane(nn, d, area);
        for &v in t {
            quad[v as usize] = quad[v as usize].add(&q);
            vert_tris[v as usize].push(ti as u32);
        }
    }

    let mut border: HashSet<(u32, u32)> = HashSet::new();
    {
        let mut edge_count: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                let e = edge_count.entry(key).or_insert((0, ti as u32));
                e.0 += 1;
            }
        }
        let mut edges: Vec<_> = edge_count.into_iter().collect();
        edges.sort_unstable();
        for ((a, b), (count, ti)) in edges {
            if count != 1 {
                continue;
            }
            border.insert((b, a));
            if !opts.preserve_boundary {
                continue;
            }
            let t = tris[ti as usize];
            let (pa, pb, pc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let fnrm = cross(sub(pb, pa), sub(pc, pa));
            let e = sub(pos[b as usize], pos[a as usize]);
            let n = cross(e, fnrm);
            let l = len(n);
            if l < 1e-20 {
                continue;
            }
            let nn = [n[0] / l, n[1] / l, n[2] / l];
            let d = -dot(nn, pos[a as usize]);
            let el = len(e);
            // Peso alto pero sin área (no cambia la normalización).
            let mut q = Quadric::plane(nn, d, el * el * 10.0);
            q.area = 0.0;
            quad[a as usize] = quad[a as usize].add(&q);
            quad[b as usize] = quad[b as usize].add(&q);
        }
    }

    let candidate = |a: u32, b: u32, pos: &[[f64; 3]], quad: &[Quadric], stamp: &[u32]| -> Cand {
        let (qa, qb) = (&quad[a as usize], &quad[b as usize]);
        let q = qa.add(qb);
        // El error de cada lado se mide contra su propia área: promediado con
        // una pared grande, un relieve pequeño parecería gratis de borrar.
        let cost = |p: [f64; 3]| qa.cost(p).max(qb.cost(p));
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let mid = [
            (pa[0] + pb[0]) * 0.5,
            (pa[1] + pb[1]) * 0.5,
            (pa[2] + pb[2]) * 0.5,
        ];
        let elen = len(sub(pb, pa));
        let mut best = mid;
        let mut best_cost = cost(mid);
        if let Some(o) = q.optimal() {
            if len(sub(o, mid)) <= elen * 1.5 {
                let c = cost(o);
                if c < best_cost {
                    best = o;
                    best_cost = c;
                }
            }
        }
        for p in [pa, pb] {
            let c = cost(p);
            if c < best_cost {
                best = p;
                best_cost = c;
            }
        }
        Cand {
            cost: best_cost,
            a,
            b,
            sa: stamp[a as usize],
            sb: stamp[b as usize],
            pos: best,
        }
    };

    let mut heap: BinaryHeap<Reverse<Cand>> = BinaryHeap::new();
    for t in &tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            // Una vez por arista: las interiores aparecen en ambos sentidos.
            if a < b || border.contains(&(a, b)) {
                heap.push(Reverse(candidate(a.min(b), a.max(b), &pos, &quad, &stamp)));
            }
        }
    }

    let max_cost = (opts.max_error as f64).powi(2);
    let target = opts.target_triangles;
    let mut nb_a: Vec<u32> = Vec::new();
    let mut nb_b: Vec<u32> = Vec::new();

    while let Some(Reverse(c)) = heap.pop() {
        // Manda la tolerancia; el tope solo obliga a seguir si aún sobran.
        if c.cost > max_cost && (target == 0 || live_tris <= target) {
            break;
        }
        let (a, b) = (c.a, c.b);
        if !vert_alive[a as usize]
            || !vert_alive[b as usize]
            || stamp[a as usize] != c.sa
            || stamp[b as usize] != c.sb
        {
            continue;
        }
        // Condición de enlace: los vecinos comunes deben ser exactamente los
        // vértices opuestos de los triángulos que comparten la arista.
        let gather =
            |v: u32, out: &mut Vec<u32>, tris: &[[u32; 3]], tri_alive: &[bool], vt: &[Vec<u32>]| {
                out.clear();
                for &ti in &vt[v as usize] {
                    if !tri_alive[ti as usize] {
                        continue;
                    }
                    for &u in &tris[ti as usize] {
                        if u != v {
                            out.push(u);
                        }
                    }
                }
                out.sort_unstable();
                // En un vértice interior cada vecino sale dos veces (uno por
                // triángulo); si alguno sale una sola, está en un borde.
                let n = out.len();
                out.dedup();
                n != 2 * out.len()
            };
        let border_a = gather(a, &mut nb_a, &tris, &tri_alive, &vert_tris);
        let border_b = gather(b, &mut nb_b, &tris, &tri_alive, &vert_tris);
        let common = nb_a
            .iter()
            .filter(|v| nb_b.binary_search(v).is_ok())
            .count();
        let shared = vert_tris[a as usize]
            .iter()
            .filter(|&&ti| tri_alive[ti as usize] && tris[ti as usize].contains(&b))
            .count();
        if shared == 0 || common != shared {
            continue;
        }
        // Unir dos puntos de borde a través del interior estrangula la malla.
        if border_a && border_b && shared != 1 {
            continue;
        }
        // Evitar triángulos invertidos o degenerados.
        let newp = c.pos;
        let mut flips = false;
        'check: for &v in &[a, b] {
            for &ti in &vert_tris[v as usize] {
                if !tri_alive[ti as usize] {
                    continue;
                }
                let t = tris[ti as usize];
                if t.contains(&a) && t.contains(&b) {
                    continue;
                }
                let p = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                let old_n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
                let mut q = [p[0], p[1], p[2]];
                for k in 0..3 {
                    if t[k] == v {
                        q[k] = newp;
                    }
                }
                let new_n = cross(sub(q[1], q[0]), sub(q[2], q[0]));
                let (lo, ln) = (len(old_n), len(new_n));
                if ln < 1e-14 || dot(old_n, new_n) < 0.3 * lo * ln {
                    flips = true;
                    break 'check;
                }
            }
        }
        if flips {
            continue;
        }

        // Colapsar b -> a.
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let e = sub(pb, pa);
        let el2 = dot(e, e);
        let t = if el2 > 0.0 {
            (dot(sub(newp, pa), e) / el2).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let (ca, cb) = (col[a as usize], col[b as usize]);
        col[a as usize] = [
            ca[0] + (cb[0] - ca[0]) * t,
            ca[1] + (cb[1] - ca[1]) * t,
            ca[2] + (cb[2] - ca[2]) * t,
        ];
        pos[a as usize] = newp;
        quad[a as usize] = quad[a as usize].add(&quad[b as usize]);
        let bt = std::mem::take(&mut vert_tris[b as usize]);
        for ti in bt {
            if !tri_alive[ti as usize] {
                continue;
            }
            let tr = &mut tris[ti as usize];
            if tr.contains(&a) {
                tri_alive[ti as usize] = false;
                live_tris -= 1;
            } else {
                for v in tr.iter_mut() {
                    if *v == b {
                        *v = a;
                    }
                }
                vert_tris[a as usize].push(ti);
            }
        }
        vert_alive[b as usize] = false;
        vert_tris[a as usize].retain(|&ti| tri_alive[ti as usize]);
        stamp[a as usize] = stamp[a as usize].wrapping_add(1);

        // Solo cambian el costo y la posición de las aristas que tocan `a`
        // (las demás dependen de cuádricas que no se movieron).
        gather(a, &mut nb_a, &tris, &tri_alive, &vert_tris);
        for &n in nb_a.iter() {
            heap.push(Reverse(candidate(a.min(n), a.max(n), &pos, &quad, &stamp)));
        }
    }

    let mut out = Mesh {
        positions: pos
            .iter()
            .map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
            .collect(),
        colors: col
            .iter()
            .map(|c| {
                [
                    c[0].round().clamp(0.0, 255.0) as u8,
                    c[1].round().clamp(0.0, 255.0) as u8,
                    c[2].round().clamp(0.0, 255.0) as u8,
                ]
            })
            .collect(),
        normals: Vec::new(),
        indices: tris
            .iter()
            .zip(tri_alive.iter())
            .filter(|(_, &alive)| alive)
            .map(|(t, _)| *t)
            .collect(),
    };
    out.remove_degenerate();
    out.compute_normals();
    out
}
