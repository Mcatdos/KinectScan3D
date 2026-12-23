//! Núcleo de KinectScan 3D.
//!
//! Flujo: profundidad del Kinect → filtro → ICP (seguimiento de cámara) →
//! integración en un volumen TSDF → superficie (marching tetrahedra) →
//! limpieza + decimación QEM → PLY/GLB/OBJ/STL, splats 3DGS y dataset.

pub mod camera;
pub mod decimate;
pub mod depth;
pub mod export;
pub mod freenect;
pub mod fusion;
pub mod icp;
pub mod math;
pub mod mesh;
pub mod par;
pub mod pipeline;
pub mod png;
pub mod presets;
pub mod raycast;
pub mod render;
pub mod splat;
pub mod synth;
pub mod tetra;
pub mod texture;
pub mod tsdf;

pub use camera::Intrinsics;
pub use fusion::{FrameStats, Fusion, FusionConfig, Keyframe};
pub use math::{Mat3, Pose, Vec3};
pub use mesh::{CleanOptions, ExportFrame, Mesh};
pub use pipeline::{build_mesh, save_mesh, Formats, MeshOptions, MeshResult};
pub use presets::Preset;
