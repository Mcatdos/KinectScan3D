//! Prueba del FFI de libfreenect contra una biblioteca falsa en C.
//! Se ejecuta solo si `KINECTSCAN_FREENECT` apunta al .so falso (lo compila
//! `cc -shared -fPIC tests/mock_freenect.c -o libfreenect_mock.so`).

use std::time::Duration;

use scan_core::freenect::{self, KinectStatus, KinectStream, HEIGHT, WIDTH};

#[test]
fn stream_from_mock_library() {
    let Ok(path) = std::env::var("KINECTSCAN_FREENECT") else {
        eprintln!("(omitido: define KINECTSCAN_FREENECT con la biblioteca falsa)");
        return;
    };
    let lib = freenect::library_status().expect("cargar biblioteca");
    assert_eq!(lib, path);
    assert_eq!(freenect::count_devices().unwrap(), 1);

    let mut stream = KinectStream::start(0);
    let frame = stream
        .wait_frame(0, Duration::from_secs(3))
        .expect("debería llegar un fotograma");
    assert_eq!(frame.depth_mm.len(), WIDTH * HEIGHT);
    assert_eq!(frame.rgb.len(), WIDTH * HEIGHT * 3);
    assert_eq!(frame.depth_mm[0], 700);
    assert_eq!(frame.depth_mm[639], 763);
    assert_eq!(frame.rgb[2], 7);
    assert!(frame.has_depth && frame.has_rgb);
    assert!(freenect::recent_logs().iter().any(|l| l.contains("mock")));
    let (d, v) = stream.counters();
    assert!(d >= 1 && v >= 1);
    match stream.status() {
        KinectStatus::Streaming { registered, motor } => {
            assert!(registered, "debe usar profundidad registrada");
            assert!(motor);
        }
        s => panic!("estado inesperado: {s:?}"),
    }
    let next = stream
        .wait_frame(frame.seq, Duration::from_secs(3))
        .expect("segundo fotograma");
    assert!(next.seq > frame.seq);
    stream.set_tilt(15);
    std::thread::sleep(Duration::from_millis(200));
    stream.stop();
    assert_eq!(stream.status(), KinectStatus::Stopped);

    // Si la profundidad se corta, no se debe seguir entregando la vieja.
    std::env::set_var("MOCK_MODE", "depthdies");
    let stream = KinectStream::start(0);
    let (mut seq, mut had_depth) = (0, false);
    let died = (0..60).any(|_| {
        let Some(f) = stream.wait_frame(seq, Duration::from_secs(1)) else {
            return false;
        };
        seq = f.seq;
        had_depth |= f.has_depth;
        had_depth && !f.has_depth && f.has_rgb
    });
    assert!(died, "la profundidad muerta siguió contando como buena");
}
