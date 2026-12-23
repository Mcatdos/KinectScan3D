//! Malla triangular y operaciones de limpieza.

use std::collections::{HashMap, HashSet};

use crate::math::Vec3;

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub colors: Vec<[u8; 3]>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
}

#[derive(Clone, Debug)]
pub struct CleanOptions {
    /// Quitar piezas sueltas con menos de esta fracción de triángulos de la pieza mayor.
    pub min_component_fraction: f32,
    /// Conservar solo la pieza más grande.
    pub keep_largest_only: bool,
    /// Rellenar huecos cuyo borde tenga como máximo este número de aristas (0 = no).
    pub fill_holes_max_edges: usize,
    /// Iteraciones de suavizado Taubin (no encoge la malla).
    pub smooth_iterations: usize,
}

impl Default for CleanOptions {
    fn default() -> Self {
        CleanOptions {
            min_component_fraction: 0.05,
            keep_largest_only: false,
            fill_holes_max_edges: 300,
            smooth_iterations: 4,
        }
    }
}

impl Mesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for &p in &self.positions {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        (lo, hi)
    }

    fn ensure_colors(&mut self) {
        if self.colors.len() != self.positions.len() {
            self.colors.resize(self.positions.len(), [180, 180, 180]);
        }
    }

    /// Normales por vértice ponderadas por área.
    pub fn compute_normals(&mut self) {
        let mut n = vec![Vec3::ZERO; self.positions.len()];
        for t in &self.indices {
            let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
            let fnrm = (self.positions[b] - self.positions[a])
                .cross(self.positions[c] - self.positions[a]);
            n[a] += fnrm;
            n[b] += fnrm;
            n[c] += fnrm;
        }
        for v in n.iter_mut() {
            *v = v.normalized();
        }
        self.normals = n;
    }

    /// Quita triángulos con índices repetidos y vértices sin usar.
    /// (No borra por área: eso abriría grietas.)
    pub fn remove_degenerate(&mut self) {
        self.indices
            .retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        self.compact();
    }

    /// Separa los vértices donde dos trozos de superficie se tocan solo en un
    /// punto (forma de moño). Después cada vértice tiene un único abanico de
    /// triángulos y los bordes son lazos simples.
    pub fn split_bowties(&mut self) -> usize {
        self.ensure_colors();
        let nv = self.positions.len();
        let mut incident: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (ti, t) in self.indices.iter().enumerate() {
            for &v in t {
                incident[v as usize].push(ti as u32);
            }
        }
        let mut splits = 0;
        for (v, list) in incident.iter_mut().enumerate() {
            let mut first = true;
            while let Some(seed) = list.pop() {
                // Abanico: triángulos unidos a `seed` por aristas que tocan `v`.
                let mut fan = vec![seed];
                let mut k = 0;
                while k < fan.len() {
                    let cur = self.indices[fan[k] as usize];
                    k += 1;
                    list.retain(|&o| {
                        let joined = self.indices[o as usize]
                            .iter()
                            .any(|&u| u != v as u32 && cur.contains(&u));
                        if joined {
                            fan.push(o);
                        }
                        !joined
                    });
                }
                if !first {
                    let id = self.positions.len() as u32;
                    self.positions.push(self.positions[v]);
                    self.colors.push(self.colors[v]);
                    for &ti in &fan {
                        for u in self.indices[ti as usize].iter_mut() {
                            if *u == v as u32 {
                                *u = id;
                            }
                        }
                    }
                    splits += 1;
                }
                first = false;
            }
        }
        self.normals.clear();
        splits
    }

    /// Reindexa quitando vértices que ningún triángulo usa.
    pub fn compact(&mut self) {
        self.ensure_colors();
        let mut remap = vec![u32::MAX; self.positions.len()];
        let mut pos = Vec::new();
        let mut col = Vec::new();
        let mut nrm = Vec::new();
        let has_n = self.normals.len() == self.positions.len();
        for t in self.indices.iter_mut() {
            for v in t.iter_mut() {
                let old = *v as usize;
                if remap[old] == u32::MAX {
                    remap[old] = pos.len() as u32;
                    pos.push(self.positions[old]);
                    col.push(self.colors[old]);
                    if has_n {
                        nrm.push(self.normals[old]);
                    }
                }
                *v = remap[old];
            }
        }
        self.positions = pos;
        self.colors = col;
        self.normals = nrm;
    }

    /// Quita piezas sueltas (ruido flotante) por componentes conexas.
    pub fn remove_small_components(&mut self, min_fraction: f32, keep_largest_only: bool) {
        let nv = self.positions.len();
        if nv == 0 {
            return;
        }
        let mut parent: Vec<u32> = (0..nv as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        for t in &self.indices {
            let a = find(&mut parent, t[0]);
            for &v in &t[1..] {
                let b = find(&mut parent, v);
                if a != b {
                    parent[b as usize] = a;
                }
            }
        }
        let mut count: HashMap<u32, usize> = HashMap::new();
        let roots: Vec<u32> = self
            .indices
            .iter()
            .map(|t| find(&mut parent, t[0]))
            .collect();
        for &r in &roots {
            *count.entry(r).or_insert(0) += 1;
        }
        let (largest_root, largest) = count
            .iter()
            .max_by_key(|(_, &c)| c)
            .map(|(&r, &c)| (r, c))
            .unwrap_or((0, 0));
        let min_tris = (largest as f32 * min_fraction).ceil() as usize;
        let mut keep = roots.iter();
        self.indices.retain(|_| {
            let r = *keep.next().unwrap();
            if keep_largest_only {
                r == largest_root
            } else {
                count[&r] >= min_tris.max(1)
            }
        });
        self.compact();
    }

    /// Lista de vecinos por vértice (sin repetir).
    pub fn neighbors(&self) -> Vec<Vec<u32>> {
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); self.positions.len()];
        for t in &self.indices {
            for k in 0..3 {
                let a = t[k];
                let b = t[(k + 1) % 3];
                nb[a as usize].push(b);
                nb[b as usize].push(a);
            }
        }
        for l in nb.iter_mut() {
            l.sort_unstable();
            l.dedup();
        }
        nb
    }

    /// Suavizado de Taubin (λ|μ): quita el escalonado de vóxeles sin encoger.
    /// Los bordes abiertos solo se promedian a lo largo del propio borde; con
    /// los vecinos de adentro se irían comiendo la pieza.
    pub fn taubin_smooth(&mut self, iterations: usize) {
        if iterations == 0 || self.positions.is_empty() {
            return;
        }
        let mut nb = self.neighbors();
        let next = self.boundary_next();
        for (v, &n) in next.iter().enumerate() {
            if n != u32::MAX {
                nb[v].clear();
            }
        }
        for (v, &n) in next.iter().enumerate() {
            if n != u32::MAX {
                nb[v].push(n);
                nb[n as usize].push(v as u32);
            }
        }
        let (lambda, mu) = (0.5f32, -0.53f32);
        let mut tmp = self.positions.clone();
        for _ in 0..iterations {
            for &factor in &[lambda, mu] {
                for (i, l) in nb.iter().enumerate() {
                    if l.is_empty() {
                        tmp[i] = self.positions[i];
                        continue;
                    }
                    let mut avg = Vec3::ZERO;
                    for &j in l {
                        avg += self.positions[j as usize];
                    }
                    avg = avg * (1.0 / l.len() as f32);
                    tmp[i] = self.positions[i] + (avg - self.positions[i]) * factor;
                }
                std::mem::swap(&mut self.positions, &mut tmp);
            }
        }
    }

    /// Para cada vértice de borde, el siguiente a lo largo del hueco
    /// (`u32::MAX` = vértice interior). Requiere `split_bowties`.
    fn boundary_next(&self) -> Vec<u32> {
        let mut edges: HashSet<(u32, u32)> = HashSet::with_capacity(self.indices.len() * 3);
        for t in &self.indices {
            for k in 0..3 {
                edges.insert((t[k], t[(k + 1) % 3]));
            }
        }
        let mut next = vec![u32::MAX; self.positions.len()];
        for t in &self.indices {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if !edges.contains(&(b, a)) {
                    // Al revés que el triángulo, para que el parche quede con
                    // la misma orientación.
                    next[b as usize] = a;
                }
            }
        }
        next
    }

    /// Lazos de borde (contornos de los huecos), orientados para rellenarlos.
    pub fn boundary_loops(&self) -> Vec<Vec<u32>> {
        let mut next = self.boundary_next();
        let mut loops = Vec::new();
        for s in 0..next.len() {
            let mut lp = Vec::new();
            let mut cur = s;
            while next[cur] != u32::MAX {
                lp.push(cur as u32);
                cur = std::mem::replace(&mut next[cur], u32::MAX) as usize;
            }
            if cur == s && lp.len() >= 3 {
                loops.push(lp);
            }
        }
        loops
    }

    /// Rellena huecos pequeños con un parche de anillos concéntricos que luego
    /// se relaja (superficie mínima), así no quedan conos ni picos.
    pub fn fill_holes(&mut self, max_edges: usize) -> usize {
        if max_edges < 3 {
            return 0;
        }
        self.ensure_colors();
        let loops = self.boundary_loops();
        // El borde más largo suele ser el contorno abierto principal (por
        // ejemplo la base de un busto); solo se rellena si cabe en el límite.
        let mut filled = 0;
        let mut all_patch: Vec<u32> = Vec::new();
        for lp in loops {
            let n = lp.len();
            if n > max_edges {
                continue;
            }
            filled += 1;
            if n == 3 {
                self.indices.push([lp[0], lp[1], lp[2]]);
                continue;
            }
            let ring0 = lp;
            let mut centroid = Vec3::ZERO;
            let mut ccol = [0f32; 3];
            for &v in &ring0 {
                centroid += self.positions[v as usize];
                let c = self.colors[v as usize];
                for k in 0..3 {
                    ccol[k] += c[k] as f32;
                }
            }
            centroid = centroid * (1.0 / n as f32);
            let ccol = [
                (ccol[0] / n as f32) as u8,
                (ccol[1] / n as f32) as u8,
                (ccol[2] / n as f32) as u8,
            ];
            let rings = ((n as f32).sqrt() / 2.0).ceil() as usize;
            let mut patch_vertices: Vec<u32> = Vec::new();
            let mut prev = ring0.clone();
            for r in 1..=rings {
                let t = r as f32 / (rings as f32 + 1.0);
                let mut ring = Vec::with_capacity(n);
                for &v in &ring0 {
                    let p = self.positions[v as usize].lerp(centroid, t);
                    let c0 = self.colors[v as usize];
                    let mut c = [0u8; 3];
                    for k in 0..3 {
                        c[k] = (c0[k] as f32 * (1.0 - t) + ccol[k] as f32 * t) as u8;
                    }
                    let id = self.positions.len() as u32;
                    self.positions.push(p);
                    self.colors.push(c);
                    ring.push(id);
                    patch_vertices.push(id);
                }
                for i in 0..n {
                    let j = (i + 1) % n;
                    self.indices.push([prev[i], prev[j], ring[j]]);
                    self.indices.push([prev[i], ring[j], ring[i]]);
                }
                prev = ring;
            }
            let cid = self.positions.len() as u32;
            self.positions.push(centroid);
            self.colors.push(ccol);
            patch_vertices.push(cid);
            for i in 0..n {
                let j = (i + 1) % n;
                self.indices.push([prev[i], prev[j], cid]);
            }
            all_patch.extend_from_slice(&patch_vertices);
        }
        self.relax_vertices(&all_patch, 40);
        self.normals.clear();
        filled
    }

    /// Laplaciano solo sobre ciertos vértices (el resto queda fijo).
    fn relax_vertices(&mut self, verts: &[u32], iterations: usize) {
        let set: HashSet<u32> = verts.iter().cloned().collect();
        let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
        for t in self.indices.iter().rev() {
            if !t.iter().any(|v| set.contains(v)) {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if set.contains(&a) {
                    nb.entry(a).or_default().push(b);
                }
                if set.contains(&b) {
                    nb.entry(b).or_default().push(a);
                }
            }
        }
        for _ in 0..iterations {
            for &v in verts {
                if let Some(l) = nb.get(&v) {
                    let mut avg = Vec3::ZERO;
                    for &j in l {
                        avg += self.positions[j as usize];
                    }
                    self.positions[v as usize] = avg * (1.0 / l.len() as f32);
                }
            }
        }
    }

    /// Limpieza completa previa a la decimación.
    pub fn clean(&mut self, opts: &CleanOptions) {
        self.remove_degenerate();
        self.split_bowties();
        self.remove_small_components(opts.min_component_fraction, opts.keep_largest_only);
        if opts.fill_holes_max_edges >= 3 {
            self.fill_holes(opts.fill_holes_max_edges);
        }
        self.taubin_smooth(opts.smooth_iterations);
        self.remove_degenerate();
        self.compute_normals();
    }
}

/// Marco de exportación: Y hacia arriba, objeto centrado y apoyado en y = 0.
/// La cámara del Kinect usa X derecha, Y abajo, Z adelante.
#[derive(Clone, Copy, Debug)]
pub struct ExportFrame {
    pub offset: Vec3,
}

impl ExportFrame {
    pub fn identity() -> Self {
        ExportFrame { offset: Vec3::ZERO }
    }
    /// Calcula el desplazamiento a partir de la malla (en coordenadas del escáner).
    pub fn for_mesh(mesh: &Mesh) -> Self {
        if mesh.positions.is_empty() {
            return Self::identity();
        }
        let (lo, hi) = mesh.bounds();
        let a = flip(lo);
        let b = flip(hi);
        let (lo2, hi2) = (a.min(b), a.max(b));
        ExportFrame {
            offset: Vec3::new((lo2.x + hi2.x) * 0.5, lo2.y, (lo2.z + hi2.z) * 0.5),
        }
    }
    #[inline]
    pub fn point(&self, p: Vec3) -> Vec3 {
        flip(p) - self.offset
    }
    #[inline]
    pub fn vector(&self, v: Vec3) -> Vec3 {
        flip(v)
    }
    pub fn apply_mesh(&self, mesh: &Mesh) -> Mesh {
        let mut out = mesh.clone();
        for p in out.positions.iter_mut() {
            *p = self.point(*p);
        }
        for n in out.normals.iter_mut() {
            *n = self.vector(*n);
        }
        // Voltear dos ejes conserva la orientación de los triángulos.
        out
    }
}

#[inline]
fn flip(p: Vec3) -> Vec3 {
    Vec3::new(p.x, -p.y, -p.z)
}
