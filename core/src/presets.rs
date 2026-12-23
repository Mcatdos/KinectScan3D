//! Configuraciones predefinidas según lo que se va a escanear.

use crate::fusion::FusionConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    SmallObject,
    MediumObject,
    Face,
    Body,
}

impl Preset {
    pub const ALL: [Preset; 4] = [
        Preset::SmallObject,
        Preset::MediumObject,
        Preset::Face,
        Preset::Body,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Preset::SmallObject => "Objeto pequeño (hasta ~25 cm)",
            Preset::MediumObject => "Objeto mediano (hasta ~55 cm)",
            Preset::Face => "Cara / busto",
            Preset::Body => "Cuerpo completo",
        }
    }

    pub fn tip(&self) -> &'static str {
        match self {
            Preset::SmallObject => {
                "Pon el objeto a ~65 cm sobre algo giratorio o camina alrededor despacio. \
                 Agrega objetos con textura cerca si es muy liso o simétrico."
            }
            Preset::MediumObject => "Objeto a ~90 cm. Gira el objeto o rodéalo despacio.",
            Preset::Face => {
                "Siéntate en una silla giratoria a ~70 cm y gira MUY despacio sin mover la cara. \
                 Cabello negro o brillante puede salir con huecos."
            }
            Preset::Body => {
                "La persona a ~2.6 m, quieta en postura A. Gira despacio sobre sí misma o \
                 que otra persona mueva el Kinect alrededor."
            }
        }
    }

    pub fn config(&self) -> FusionConfig {
        let mut c = FusionConfig::default();
        match self {
            Preset::SmallObject => {
                c.volume_size = [0.36, 0.36, 0.36];
                c.voxel_size = 0.0015;
                c.center_distance = 0.68;
                c.center_height = 0.0;
                c.near = 0.42;
                c.far = 1.05;
                c.keyframe_trans = 0.03;
                c.keyframe_rot_deg = 6.0;
            }
            Preset::MediumObject => {
                c.volume_size = [0.6, 0.6, 0.6];
                c.voxel_size = 0.0025;
                c.center_distance = 0.95;
                c.near = 0.5;
                c.far = 1.5;
            }
            Preset::Face => {
                c.volume_size = [0.42, 0.5, 0.42];
                c.voxel_size = 0.0017;
                c.center_distance = 0.72;
                c.center_height = -0.04;
                c.near = 0.45;
                c.far = 1.1;
                c.keyframe_trans = 0.03;
                c.keyframe_rot_deg = 6.0;
            }
            Preset::Body => {
                c.volume_size = [1.1, 2.0, 1.1];
                c.voxel_size = 0.005;
                c.center_distance = 2.6;
                c.center_height = 0.0;
                c.near = 1.0;
                c.far = 3.5;
                c.min_trunc = 0.02;
                c.icp.dist_thresh = 0.08;
                c.icp.max_rmse = 0.025;
                c.keyframe_trans = 0.1;
                c.keyframe_rot_deg = 8.0;
            }
        }
        c
    }

    /// Tolerancia de decimación sugerida (m).
    pub fn suggested_error(&self) -> f32 {
        match self {
            Preset::SmallObject => 0.0003,
            Preset::MediumObject => 0.0005,
            Preset::Face => 0.0004,
            Preset::Body => 0.0015,
        }
    }
}
