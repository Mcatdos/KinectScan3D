//! Paralelismo simple con hilos de la biblioteca estándar (sin rayon).

use std::sync::OnceLock;

pub fn num_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 64)
    })
}

/// Divide `data` en bloques de filas completas (`row_len` elementos por fila)
/// y llama a `f(primera_fila, bloque)` en paralelo.
pub fn par_rows<T: Send, F>(data: &mut [T], row_len: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    if data.is_empty() || row_len == 0 {
        return;
    }
    let rows = data.len() / row_len;
    let nt = num_threads().min(rows.max(1));
    let rows_per = rows.div_ceil(nt).max(1);
    if nt == 1 {
        f(0, data);
        return;
    }
    std::thread::scope(|s| {
        for (i, chunk) in data.chunks_mut(rows_per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || f(i * rows_per, chunk));
        }
    });
}

/// Igual que `par_rows` pero con dos salidas paralelas del mismo tamaño.
pub fn par_rows2<A: Send, B: Send, F>(a: &mut [A], b: &mut [B], row_len: usize, f: F)
where
    F: Fn(usize, &mut [A], &mut [B]) + Sync,
{
    assert_eq!(a.len(), b.len());
    if a.is_empty() || row_len == 0 {
        return;
    }
    let rows = a.len() / row_len;
    let nt = num_threads().min(rows.max(1));
    let rows_per = rows.div_ceil(nt).max(1);
    std::thread::scope(|s| {
        for (i, (ca, cb)) in a
            .chunks_mut(rows_per * row_len)
            .zip(b.chunks_mut(rows_per * row_len))
            .enumerate()
        {
            let f = &f;
            s.spawn(move || f(i * rows_per, ca, cb));
        }
    });
}

/// Map-reduce paralelo sobre el rango `0..n`.
pub fn par_reduce<A, I, F, R>(n: usize, init: I, f: F, reduce: R) -> A
where
    A: Send,
    I: Fn() -> A + Sync,
    F: Fn(&mut A, usize) + Sync,
    R: Fn(A, A) -> A,
{
    let nt = num_threads().min(n.max(1));
    let per = n.div_ceil(nt).max(1);
    let parts: Vec<A> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..nt)
            .map(|t| {
                let (init, f) = (&init, &f);
                s.spawn(move || {
                    let mut acc = init();
                    let start = t * per;
                    let end = ((t + 1) * per).min(n);
                    for i in start..end {
                        f(&mut acc, i);
                    }
                    acc
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut it = parts.into_iter();
    let first = it.next().unwrap_or_else(&init);
    it.fold(first, reduce)
}
