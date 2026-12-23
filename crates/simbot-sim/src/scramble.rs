//! Deterministic legal scrambles for cube startup setup.
//!
//! The runtime cube has no actuators, so a scramble is applied as an initial
//! joint-space state before the first control tick. The solver never consumes
//! this module: it only prepares the physical cube for observation.

use std::fmt;

use simbot_core::deepseek::protocol::{CubeMove, Face};
use thiserror::Error;

use crate::{
    ffi::{JOINT_BALL, JOINT_HINGE, MujocoModel},
    rng::DeterministicRng,
};

/// Default number of random face turns used by `simbot up`.
pub const DEFAULT_SCRAMBLE_MOVES: usize = 20;

/// One deterministic, legal cube scramble.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeScramble {
    moves: Vec<CubeMove>,
}

impl CubeScramble {
    /// Moves in application order.
    pub fn moves(&self) -> &[CubeMove] {
        &self.moves
    }

    /// Space-separated Singmaster notation.
    pub fn notation(&self) -> String {
        self.moves
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl fmt::Display for CubeScramble {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.notation())
    }
}

/// Cube scramble generation or setup failure.
#[derive(Debug, Error)]
pub enum ScrambleError {
    /// A cubelet body name was not made of signed axis tokens.
    #[error("unsupported cubelet body name `{0}`")]
    UnsupportedCubelet(String),
    /// A cubelet body did not carry exactly one joint.
    #[error("cubelet `{body}` has {count} joints; expected exactly one")]
    JointCount {
        /// Cubelet body name.
        body: String,
        /// Number of joints found on the body.
        count: usize,
    },
    /// A cubelet joint had an unexpected type.
    #[error("cubelet `{body}` uses unsupported joint type {joint_type}")]
    UnsupportedJoint {
        /// Cubelet body name.
        body: String,
        /// MuJoCo joint type value.
        joint_type: i32,
    },
}

/// Joint targets produced from one scramble.
pub(crate) struct ScrambledCube {
    /// Scramble to report and replay.
    pub scramble: CubeScramble,
    /// Joint id and exact qpos values to apply.
    pub joints: Vec<(usize, Vec<f64>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceKind {
    Center,
    Ball,
}

#[derive(Debug, Clone)]
struct Piece {
    joint: usize,
    kind: PieceKind,
    solved_position: [i8; 3],
    current_position: [i8; 3],
    rotation: [[f64; 3]; 3],
    hinge_angle_rad: f64,
}

/// Generate a legal scramble and the cubelet joint qpos values that realize it.
pub(crate) fn scramble_joint_targets(
    model: &MujocoModel,
    cubelet_bodies: &[usize],
    seed: u64,
    move_count: usize,
) -> Result<ScrambledCube, ScrambleError> {
    let mut moves = generate_moves(seed, move_count.max(1));
    let mut pieces = build_pieces(model, cubelet_bodies)?;
    apply_moves(&mut pieces, &moves);
    if cube_is_solved(&pieces) {
        let last = moves.last().map(|cube_move| cube_move.face);
        let face = Face::ALL
            .into_iter()
            .find(|face| Some(*face) != last)
            .expect("at least one face differs from the last move");
        let extra =
            CubeMove::new(face, 1).expect("single turn is a valid cube move");
        apply_moves(&mut pieces, &[extra]);
        moves.push(extra);
    }

    Ok(ScrambledCube {
        joints: joint_targets(pieces),
        scramble: CubeScramble { moves },
    })
}

#[cfg(test)]
pub(crate) fn joint_targets_for_moves(
    model: &MujocoModel,
    cubelet_bodies: &[usize],
    moves: &[CubeMove],
) -> Result<ScrambledCube, ScrambleError> {
    let mut pieces = build_pieces(model, cubelet_bodies)?;
    apply_moves(&mut pieces, moves);
    Ok(ScrambledCube {
        joints: joint_targets(pieces),
        scramble: CubeScramble {
            moves: moves.to_vec(),
        },
    })
}

fn joint_targets(pieces: Vec<Piece>) -> Vec<(usize, Vec<f64>)> {
    pieces
        .into_iter()
        .map(|piece| match piece.kind {
            PieceKind::Center => {
                (piece.joint, vec![wrap_angle(piece.hinge_angle_rad)])
            }
            PieceKind::Ball => {
                (piece.joint, rotation_to_quaternion(piece.rotation).to_vec())
            }
        })
        .collect()
}

fn build_pieces(
    model: &MujocoModel,
    cubelet_bodies: &[usize],
) -> Result<Vec<Piece>, ScrambleError> {
    let mut pieces = Vec::with_capacity(cubelet_bodies.len());
    for &body in cubelet_bodies {
        let name = model.body_name(body).ok_or_else(|| {
            ScrambleError::UnsupportedCubelet(body.to_string())
        })?;
        let position = parse_position(&name)?;
        let count = model.body_jntnum(body).unwrap_or(0);
        if count != 1 {
            return Err(ScrambleError::JointCount { body: name, count });
        }
        let joint = model.body_jntadr(body).ok_or_else(|| {
            ScrambleError::JointCount {
                body: name.clone(),
                count: 0,
            }
        })?;
        let joint_type = model.joint_type(joint).unwrap_or(-1);
        let kind = if joint_type == JOINT_HINGE {
            PieceKind::Center
        } else if joint_type == JOINT_BALL {
            PieceKind::Ball
        } else {
            return Err(ScrambleError::UnsupportedJoint {
                body: name,
                joint_type,
            });
        };
        let axes = position.iter().filter(|axis| **axis != 0).count();
        match (kind, axes) {
            (PieceKind::Center, 1)
            | (PieceKind::Ball, 2)
            | (PieceKind::Ball, 3) => {}
            _ => {
                return Err(ScrambleError::UnsupportedCubelet(name));
            }
        }
        pieces.push(Piece {
            joint,
            kind,
            solved_position: position,
            current_position: position,
            rotation: identity3(),
            hinge_angle_rad: 0.0,
        });
    }
    Ok(pieces)
}

fn generate_moves(seed: u64, move_count: usize) -> Vec<CubeMove> {
    let mut rng = DeterministicRng::new(seed ^ 0x51_4d_42_4f_54_53_43_52);
    let mut moves = Vec::with_capacity(move_count);
    let mut last_face = None;
    while moves.len() < move_count {
        let face =
            Face::ALL[(rng.next_u64() % Face::ALL.len() as u64) as usize];
        if Some(face) == last_face {
            continue;
        }
        let turns = 1 + (rng.next_u64() % 3) as u8;
        moves.push(CubeMove::new(face, turns).expect("turns are in 1..=3"));
        last_face = Some(face);
    }
    moves
}

fn apply_moves(pieces: &mut [Piece], moves: &[CubeMove]) {
    for cube_move in moves {
        let axis = cube_move.face.normal();
        let angle = -f64::from(cube_move.turns) * std::f64::consts::FRAC_PI_2;
        let rotation = axis_angle(axis, angle);
        for piece in pieces.iter_mut() {
            if dot_i8(piece.current_position, axis) <= 0 {
                continue;
            }
            match piece.kind {
                PieceKind::Center => {
                    piece.hinge_angle_rad =
                        wrap_angle(piece.hinge_angle_rad + angle);
                }
                PieceKind::Ball => {
                    piece.current_position =
                        rotate_position(piece.current_position, rotation);
                    piece.rotation = multiply3(rotation, piece.rotation);
                }
            }
        }
    }
}

fn cube_is_solved(pieces: &[Piece]) -> bool {
    pieces.iter().all(|piece| match piece.kind {
        PieceKind::Center => true,
        PieceKind::Ball => {
            piece.current_position == piece.solved_position
                && matrix_is_identity(piece.rotation)
        }
    })
}

fn parse_position(name: &str) -> Result<[i8; 3], ScrambleError> {
    let mut position = [0_i8; 3];
    let mut axes = 0_u8;
    for token in name.split('_') {
        let bytes = token.as_bytes();
        if bytes.len() != 2 {
            return Err(ScrambleError::UnsupportedCubelet(name.to_owned()));
        }
        let sign = match bytes[0] {
            b'p' => 1,
            b'n' => -1,
            _ => {
                return Err(ScrambleError::UnsupportedCubelet(name.to_owned()));
            }
        };
        let axis = match bytes[1] {
            b'X' => 0,
            b'Y' => 1,
            b'Z' => 2,
            _ => {
                return Err(ScrambleError::UnsupportedCubelet(name.to_owned()));
            }
        };
        let bit = 1_u8 << axis;
        if axes & bit != 0 {
            return Err(ScrambleError::UnsupportedCubelet(name.to_owned()));
        }
        axes |= bit;
        position[axis] = sign;
    }
    if position.iter().all(|axis| *axis == 0) {
        return Err(ScrambleError::UnsupportedCubelet(name.to_owned()));
    }
    Ok(position)
}

fn axis_angle(axis: [i32; 3], angle: f64) -> [[f64; 3]; 3] {
    let norm = ((axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        as f64)
        .sqrt();
    let [x, y, z] = [
        f64::from(axis[0]) / norm,
        f64::from(axis[1]) / norm,
        f64::from(axis[2]) / norm,
    ];
    let (sin, cos) = angle.sin_cos();
    let one_minus_cos = 1.0 - cos;
    [
        [
            cos + x * x * one_minus_cos,
            x * y * one_minus_cos - z * sin,
            x * z * one_minus_cos + y * sin,
        ],
        [
            y * x * one_minus_cos + z * sin,
            cos + y * y * one_minus_cos,
            y * z * one_minus_cos - x * sin,
        ],
        [
            z * x * one_minus_cos - y * sin,
            z * y * one_minus_cos + x * sin,
            cos + z * z * one_minus_cos,
        ],
    ]
}

fn rotate_position(position: [i8; 3], rotation: [[f64; 3]; 3]) -> [i8; 3] {
    let vector = [
        f64::from(position[0]),
        f64::from(position[1]),
        f64::from(position[2]),
    ];
    let rotated = [
        rotation[0][0] * vector[0]
            + rotation[0][1] * vector[1]
            + rotation[0][2] * vector[2],
        rotation[1][0] * vector[0]
            + rotation[1][1] * vector[1]
            + rotation[1][2] * vector[2],
        rotation[2][0] * vector[0]
            + rotation[2][1] * vector[1]
            + rotation[2][2] * vector[2],
    ];
    [
        rotated[0].round() as i8,
        rotated[1].round() as i8,
        rotated[2].round() as i8,
    ]
}

fn rotation_to_quaternion(rotation: [[f64; 3]; 3]) -> [f64; 4] {
    let trace = rotation[0][0] + rotation[1][1] + rotation[2][2];
    let mut quaternion = if trace > 0.0 {
        let scale = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * scale,
            (rotation[2][1] - rotation[1][2]) / scale,
            (rotation[0][2] - rotation[2][0]) / scale,
            (rotation[1][0] - rotation[0][1]) / scale,
        ]
    } else if rotation[0][0] > rotation[1][1] && rotation[0][0] > rotation[2][2]
    {
        let scale = (1.0 + rotation[0][0] - rotation[1][1] - rotation[2][2])
            .sqrt()
            * 2.0;
        [
            (rotation[2][1] - rotation[1][2]) / scale,
            0.25 * scale,
            (rotation[0][1] + rotation[1][0]) / scale,
            (rotation[0][2] + rotation[2][0]) / scale,
        ]
    } else if rotation[1][1] > rotation[2][2] {
        let scale = (1.0 + rotation[1][1] - rotation[0][0] - rotation[2][2])
            .sqrt()
            * 2.0;
        [
            (rotation[0][2] - rotation[2][0]) / scale,
            (rotation[0][1] + rotation[1][0]) / scale,
            0.25 * scale,
            (rotation[1][2] + rotation[2][1]) / scale,
        ]
    } else {
        let scale = (1.0 + rotation[2][2] - rotation[0][0] - rotation[1][1])
            .sqrt()
            * 2.0;
        [
            (rotation[1][0] - rotation[0][1]) / scale,
            (rotation[0][2] + rotation[2][0]) / scale,
            (rotation[1][2] + rotation[2][1]) / scale,
            0.25 * scale,
        ]
    };
    let norm = quaternion
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    for value in &mut quaternion {
        *value /= norm;
    }
    if quaternion[0] < 0.0 {
        for value in &mut quaternion {
            *value = -*value;
        }
    }
    quaternion
}

fn dot_i8(left: [i8; 3], right: [i32; 3]) -> i32 {
    i32::from(left[0]) * right[0]
        + i32::from(left[1]) * right[1]
        + i32::from(left[2]) * right[2]
}

fn identity3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn multiply3(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = (0..3)
                .map(|index| left[row][index] * right[index][col])
                .sum();
        }
    }
    out
}

fn matrix_is_identity(matrix: [[f64; 3]; 3]) -> bool {
    matrix.iter().enumerate().all(|(row, values)| {
        values
            .iter()
            .enumerate()
            .all(|(col, value)| (*value - f64::from(row == col)).abs() < 1.0e-9)
    })
}

fn wrap_angle(angle: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    (angle + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_scrambles_are_deterministic_and_legal_shape() {
        let first = generate_moves(42, DEFAULT_SCRAMBLE_MOVES);
        assert_eq!(first, generate_moves(42, DEFAULT_SCRAMBLE_MOVES));
        assert_ne!(first, generate_moves(43, DEFAULT_SCRAMBLE_MOVES));
        assert_eq!(first.len(), DEFAULT_SCRAMBLE_MOVES);
        for pair in first.windows(2) {
            assert_ne!(pair[0].face, pair[1].face);
        }
        assert!(
            first
                .iter()
                .all(|cube_move| (1..=3).contains(&cube_move.turns))
        );
    }

    #[test]
    fn one_clockwise_up_move_rotates_the_top_layer() {
        let mut pieces = vec![
            Piece {
                joint: 0,
                kind: PieceKind::Ball,
                solved_position: [1, 0, 1],
                current_position: [1, 0, 1],
                rotation: identity3(),
                hinge_angle_rad: 0.0,
            },
            Piece {
                joint: 1,
                kind: PieceKind::Center,
                solved_position: [0, 0, 1],
                current_position: [0, 0, 1],
                rotation: identity3(),
                hinge_angle_rad: 0.0,
            },
        ];
        apply_moves(&mut pieces, &[CubeMove::new(Face::U, 1).expect("U")]);
        assert_eq!(pieces[0].current_position, [0, -1, 1]);
        assert_eq!(pieces[1].hinge_angle_rad, -std::f64::consts::FRAC_PI_2);
    }
}
