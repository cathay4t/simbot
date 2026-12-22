//! Test-and-evaluation-only cube facelet oracle.
//!
//! This module reads the 54 facelets from simulated cubelet transforms. It is
//! deliberately separate from [`crate::state::StateSnapshot`] and from the
//! pure domain crate `simbot-core`: task, planner, and DeepSeek interfaces
//! must never consume oracle output.
//!
//! Face order is standard Singmaster `U, R, F, D, L, B`, with each face laid
//! out row-major as viewed from outside the cube:
//!
//! - `U` (+Z): top is back (+Y), bottom is front (-Y), left is -X.
//! - `R` (+X): top is +Z, bottom is -Z, left is front (-Y).
//! - `F` (-Y): top is +Z, bottom is -Z, left is -X.
//! - `D` (-Z): top is front (-Y), bottom is back (+Y), left is -X.
//! - `L` (-X): top is +Z, bottom is -Z, left is back (+Y).
//! - `B` (+Y): top is +Z, bottom is -Z, left is +X.
//!
//! Canonical colors: `U` white, `R` red, `F` green, `D` yellow, `L` orange,
//! `B` blue.

use thiserror::Error;

use crate::{
    ffi::{MujocoData, MujocoModel},
    model::World,
};

/// One cube face in Singmaster order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Face {
    /// Up (+Z), white.
    U = 0,
    /// Right (+X), red.
    R = 1,
    /// Front (-Y), green.
    F = 2,
    /// Down (-Z), yellow.
    D = 3,
    /// Left (-X), orange.
    L = 4,
    /// Back (+Y), blue.
    B = 5,
}

impl Face {
    /// All faces in standard order.
    pub const ALL: [Face; 6] =
        [Face::U, Face::R, Face::F, Face::D, Face::L, Face::B];

    /// Stable uppercase face letter.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::U => "U",
            Self::R => "R",
            Self::F => "F",
            Self::D => "D",
            Self::L => "L",
            Self::B => "B",
        }
    }

    /// Solved center color for this face.
    pub fn solved_color(self) -> StickerColor {
        match self {
            Self::U => StickerColor::White,
            Self::R => StickerColor::Red,
            Self::F => StickerColor::Green,
            Self::D => StickerColor::Yellow,
            Self::L => StickerColor::Orange,
            Self::B => StickerColor::Blue,
        }
    }

    fn normal(self) -> [f64; 3] {
        match self {
            Self::U => [0.0, 0.0, 1.0],
            Self::R => [1.0, 0.0, 0.0],
            Self::F => [0.0, -1.0, 0.0],
            Self::D => [0.0, 0.0, -1.0],
            Self::L => [-1.0, 0.0, 0.0],
            Self::B => [0.0, 1.0, 0.0],
        }
    }

    /// Right vector on the face as viewed from outside.
    fn right(self) -> [f64; 3] {
        match self {
            Self::U => [1.0, 0.0, 0.0],
            Self::R => [0.0, 1.0, 0.0],
            Self::F => [1.0, 0.0, 0.0],
            Self::D => [1.0, 0.0, 0.0],
            Self::L => [0.0, -1.0, 0.0],
            Self::B => [-1.0, 0.0, 0.0],
        }
    }

    /// Down vector on the face as viewed from outside.
    fn down(self) -> [f64; 3] {
        match self {
            Self::U => [0.0, -1.0, 0.0],
            Self::R => [0.0, 0.0, -1.0],
            Self::F => [0.0, 0.0, -1.0],
            Self::D => [0.0, 1.0, 0.0],
            Self::L => [0.0, 0.0, -1.0],
            Self::B => [0.0, 0.0, -1.0],
        }
    }
}

/// One of the six canonical sticker colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StickerColor {
    /// White (U).
    White,
    /// Yellow (D).
    Yellow,
    /// Green (F).
    Green,
    /// Blue (B).
    Blue,
    /// Red (R).
    Red,
    /// Orange (L).
    Orange,
}

impl StickerColor {
    /// Stable lowercase color name used in logs and tests.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::White => "white",
            Self::Yellow => "yellow",
            Self::Green => "green",
            Self::Blue => "blue",
            Self::Red => "red",
            Self::Orange => "orange",
        }
    }
}

/// All 54 facelets of the simulated cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeFacelets {
    faces: [[StickerColor; 9]; 6],
}

impl CubeFacelets {
    /// Return one face's nine stickers in row-major order.
    pub fn face(&self, face: Face) -> &[StickerColor; 9] {
        &self.faces[face as usize]
    }

    /// Return all six faces in `U, R, F, D, L, B` order.
    pub fn faces(&self) -> &[[StickerColor; 9]; 6] {
        &self.faces
    }

    /// True when every face is uniformly its canonical solved color.
    pub fn is_solved(&self) -> bool {
        Face::ALL.iter().all(|&face| {
            let expected = face.solved_color();
            self.faces[face as usize]
                .iter()
                .all(|color| *color == expected)
        })
    }

    /// Render each face as three rows of single-letter color codes.
    pub fn to_rows(&self) -> [[[char; 3]; 3]; 6] {
        let mut rows = [[['?'; 3]; 3]; 6];
        for face in Face::ALL {
            let stickers = &self.faces[face as usize];
            for row in 0..3 {
                for col in 0..3 {
                    rows[face as usize][row][col] =
                        color_code(stickers[row * 3 + col]);
                }
            }
        }
        rows
    }
}

/// Facelet extraction failure.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum OracleError {
    /// The cube is not at rest on a face grid (a sticker normal is tilted).
    #[error(
        "cubelet {body} sticker {color} is tilted away from face axes \
         (best alignment {alignment:.4})"
    )]
    TiltedCubelet {
        /// Cubelet body name.
        body: String,
        /// Sticker color.
        color: &'static str,
        /// Best dot product with a cube axis.
        alignment: f64,
    },
    /// Two stickers claimed the same facelet cell.
    #[error("duplicate facelet on face {face} at cell {cell}")]
    DuplicateFacelet {
        /// Face letter.
        face: &'static str,
        /// Row-major cell index.
        cell: usize,
    },
    /// A facelet cell remained empty after reading all stickers.
    #[error("missing facelet on face {face} at cell {cell}")]
    MissingFacelet {
        /// Face letter.
        face: &'static str,
        /// Row-major cell index.
        cell: usize,
    },
    /// A cubelet body name could not be parsed as signed axes.
    #[error("unsupported cubelet body name `{0}`")]
    UnsupportedCubelet(String),
    /// The cube geometry did not produce a usable piece offset.
    #[error("cube geometry did not produce a usable piece offset")]
    InvalidGeometry,
}

/// Extract the 54 facelets from the current simulated cubelet transforms.
///
/// This is a test, evaluation, and failure-analysis helper. It must never be
/// used to choose solve moves or as DeepSeek input.
pub fn extract_facelets(world: &World) -> Result<CubeFacelets, OracleError> {
    extract_from_model(
        world.model(),
        world.data(),
        world.core_body_id(),
        world.cubelet_body_ids(),
    )
}

/// Internal extraction helper shared with crate-local fixture tests.
pub(crate) fn extract_from_model(
    model: &MujocoModel,
    data: &MujocoData,
    core: usize,
    cubelet_bodies: &[usize],
) -> Result<CubeFacelets, OracleError> {
    let core_pos = data
        .body_position(model, core)
        .ok_or(OracleError::InvalidGeometry)?;
    let core_rot = data
        .body_rotation(model, core)
        .ok_or(OracleError::InvalidGeometry)?;

    let mut pieces = Vec::with_capacity(cubelet_bodies.len());
    let mut max_offset: f64 = 0.0;
    for &body in cubelet_bodies {
        let name = model.body_name(body).ok_or(OracleError::InvalidGeometry)?;
        let stickers = parse_cubelet_stickers(&name)?;
        let body_pos = data
            .body_com_position(model, body)
            .ok_or(OracleError::InvalidGeometry)?;
        let body_rot = data
            .body_rotation(model, body)
            .ok_or(OracleError::InvalidGeometry)?;
        let delta = [
            body_pos[0] - core_pos[0],
            body_pos[1] - core_pos[1],
            body_pos[2] - core_pos[2],
        ];
        let center = rotate_vec3(transpose3(core_rot), delta);
        for axis in center {
            max_offset = max_offset.max(axis.abs());
        }
        let relative_rot = multiply3(transpose3(core_rot), body_rot);
        pieces.push((name, center, relative_rot, stickers));
    }

    if !max_offset.is_finite() || max_offset <= 0.0 {
        return Err(OracleError::InvalidGeometry);
    }

    let mut cells: [[Option<StickerColor>; 9]; 6] = [[None; 9]; 6];

    for (name, center, relative_rot, stickers) in pieces {
        for sticker in stickers {
            let normal = rotate_vec3(relative_rot, sticker.local_normal);
            let mut best_face = Face::U;
            let mut best_alignment = f64::NEG_INFINITY;
            for face in Face::ALL {
                let alignment = dot3(normal, face.normal());
                if alignment > best_alignment {
                    best_alignment = alignment;
                    best_face = face;
                }
            }
            if best_alignment < 0.996 {
                return Err(OracleError::TiltedCubelet {
                    body: name,
                    color: sticker.color.as_str(),
                    alignment: best_alignment,
                });
            }

            let col = grid_index(dot3(center, best_face.right()), max_offset);
            let row = grid_index(dot3(center, best_face.down()), max_offset);
            let cell = row * 3 + col;
            if cells[best_face as usize][cell].is_some() {
                return Err(OracleError::DuplicateFacelet {
                    face: best_face.as_str(),
                    cell,
                });
            }
            cells[best_face as usize][cell] = Some(sticker.color);
        }
    }

    let mut faces = [[StickerColor::White; 9]; 6];
    for face in Face::ALL {
        for cell in 0..9 {
            let Some(color) = cells[face as usize][cell] else {
                return Err(OracleError::MissingFacelet {
                    face: face.as_str(),
                    cell,
                });
            };
            faces[face as usize][cell] = color;
        }
    }

    Ok(CubeFacelets { faces })
}

#[derive(Debug, Clone, Copy)]
struct Sticker {
    local_normal: [f64; 3],
    color: StickerColor,
}

fn parse_cubelet_stickers(name: &str) -> Result<Vec<Sticker>, OracleError> {
    let mut stickers = Vec::new();
    for token in name.split('_') {
        let bytes = token.as_bytes();
        if bytes.len() != 2 {
            return Err(OracleError::UnsupportedCubelet(name.to_owned()));
        }
        let sign = match bytes[0] {
            b'p' => 1.0,
            b'n' => -1.0,
            _ => return Err(OracleError::UnsupportedCubelet(name.to_owned())),
        };
        let (normal, color) = match bytes[1] {
            b'X' => (
                [sign, 0.0, 0.0],
                if sign > 0.0 {
                    StickerColor::Red
                } else {
                    StickerColor::Orange
                },
            ),
            b'Y' => (
                [0.0, sign, 0.0],
                if sign > 0.0 {
                    StickerColor::Blue
                } else {
                    StickerColor::Green
                },
            ),
            b'Z' => (
                [0.0, 0.0, sign],
                if sign > 0.0 {
                    StickerColor::White
                } else {
                    StickerColor::Yellow
                },
            ),
            _ => return Err(OracleError::UnsupportedCubelet(name.to_owned())),
        };
        stickers.push(Sticker {
            local_normal: normal,
            color,
        });
    }
    if stickers.is_empty() {
        return Err(OracleError::UnsupportedCubelet(name.to_owned()));
    }
    Ok(stickers)
}

fn grid_index(value: f64, offset: f64) -> usize {
    let normalized = value / offset;
    if normalized < -0.5 {
        0
    } else if normalized > 0.5 {
        2
    } else {
        1
    }
}

fn color_code(color: StickerColor) -> char {
    match color {
        StickerColor::White => 'W',
        StickerColor::Yellow => 'Y',
        StickerColor::Green => 'G',
        StickerColor::Blue => 'B',
        StickerColor::Red => 'R',
        StickerColor::Orange => 'O',
    }
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn rotate_vec3(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * vector[0]
            + matrix[0][1] * vector[1]
            + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0]
            + matrix[1][1] * vector[1]
            + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0]
            + matrix[2][1] * vector[1]
            + matrix[2][2] * vector[2],
    ]
}

fn transpose3(matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn multiply3(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = (0..3).map(|k| left[row][k] * right[k][col]).sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root")
    }

    #[test]
    fn known_two_turn_fixture_matches_oracle() {
        use crate::ffi::{MujocoData, MujocoModel};

        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/cube_3x3x3_upstream.xml");
        let model = MujocoModel::load_xml(&fixture).expect("load upstream");
        let mut data = MujocoData::new(&model).expect("data");
        data.reset(&model);
        for i in 0..model.nu() {
            data.set_ctrl(&model, i, 0.0);
        }
        for _ in 0..250 {
            data.step(&model);
        }
        let core = model.find_body("core").expect("core");
        let cubelets: Vec<usize> = (1..model.nbody())
            .filter(|&body| model.body_parent(body) == Some(core))
            .collect();
        assert_eq!(cubelets.len(), 26);

        // Fixed test fixture: +90 degrees about +Z, then +90 degrees about
        // +X. These two rotations are test data, not a solver.
        for (joint_name, motor_name) in [("pZ", "white"), ("pX", "red")] {
            let joint = model.find_joint(joint_name).expect("joint");
            let motor = model.find_actuator(motor_name).expect("motor");
            let qadr = model.joint_qposadr(joint).expect("qadr");
            let dadr = model.joint_dofadr(joint).expect("dadr");
            let target = std::f64::consts::FRAC_PI_2;
            for _ in 0..2000 {
                let qpos = data.qpos(&model)[qadr];
                let qvel = data.qvel(&model)[dadr];
                let torque =
                    (8.0 * (target - qpos) - 0.05 * qvel).clamp(-0.45, 0.45);
                data.set_ctrl(&model, motor, torque);
                data.step(&model);
            }
            data.set_ctrl(&model, motor, 0.0);
            for _ in 0..500 {
                data.step(&model);
            }
            let settled = data.qpos(&model)[qadr].to_degrees();
            assert!(
                (settled - 90.0).abs() < 0.5,
                "{joint_name} did not capture near 90 degrees: {settled}"
            );
        }

        let facelets =
            extract_from_model(&model, &data, core, &cubelets).expect("oracle");
        let expected = [
            [['W', 'W', 'B'], ['W', 'W', 'B'], ['W', 'W', 'R']],
            [['G', 'R', 'R'], ['G', 'R', 'R'], ['G', 'R', 'R']],
            [['O', 'O', 'W'], ['G', 'G', 'W'], ['G', 'G', 'W']],
            [['Y', 'Y', 'O'], ['Y', 'Y', 'G'], ['Y', 'Y', 'G']],
            [['B', 'B', 'B'], ['O', 'O', 'O'], ['O', 'O', 'O']],
            [['Y', 'R', 'R'], ['Y', 'B', 'B'], ['Y', 'B', 'B']],
        ];
        assert_eq!(facelets.to_rows(), expected);
        assert!(!facelets.is_solved());
    }

    #[test]
    fn solved_scene_extracts_54_canonical_facelets() {
        let scene = workspace_root().join("assets/cube/scene.xml");
        let world = World::load_scene(&scene, 1).expect("load scene");

        let facelets = extract_facelets(&world).expect("oracle");

        assert!(facelets.is_solved());
        for face in Face::ALL {
            for color in facelets.face(face) {
                assert_eq!(*color, face.solved_color());
            }
        }
    }
}
