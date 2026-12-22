//! Offline observation scoring against simulator ground truth.
//!
//! This module is for evaluation and tests only. It is never called from the
//! request builder, the DeepSeek client, or any solve-loop interface.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::deepseek::protocol::{
    CubeFaceGrids, CubeObservation, CubeOrientation, Face, StickerColor,
};

/// Test/evaluation-only canonical cube state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundTruthCube {
    /// Canonical 3x3 face grids.
    pub faces: CubeFaceGrids,
    /// Center colors on the robot-facing top, front, and right.
    pub orientation: CubeOrientation,
}

/// Accuracy for one canonical face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FaceAccuracy {
    /// Stickers read correctly.
    pub correct: usize,
    /// Known stickers read incorrectly.
    pub wrong: usize,
    /// Stickers reported as `unknown`.
    pub unknown: usize,
    /// Total stickers on the face.
    pub total: usize,
}

/// Accuracy of the reported orientation triad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OrientationAccuracy {
    /// Whether `top` matched.
    pub top: bool,
    /// Whether `front` matched.
    pub front: bool,
    /// Whether `right` matched.
    pub right: bool,
    /// Number of matching fields.
    pub correct: usize,
    /// Total fields (3).
    pub total: usize,
    /// True when all three fields matched.
    pub exact: bool,
}

/// Separate facelet and orientation accuracy report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ObservationScore {
    /// Total facelets (54).
    pub total_facelets: usize,
    /// Facelets read correctly.
    pub correct_facelets: usize,
    /// Known facelets read incorrectly.
    pub wrong_facelets: usize,
    /// Facelets reported as `unknown`.
    pub unknown_facelets: usize,
    /// `correct_facelets / 54`.
    pub facelet_accuracy: f64,
    /// `correct / (correct + wrong)`, excluding `unknown`.
    pub known_accuracy: Option<f64>,
    /// Per-face breakdown keyed `U, D, F, B, R, L`.
    pub per_face: BTreeMap<String, FaceAccuracy>,
    /// Number of canonical face centers read correctly (out of 6).
    pub center_correct: usize,
    /// Orientation field accuracy.
    pub orientation: OrientationAccuracy,
    /// `orientation.correct / 3`.
    pub orientation_accuracy: f64,
}

/// Compare a parsed observation against ground truth.
///
/// This function is deterministic and performs no recognition or solving. The
/// oracle data is supplied only by offline evaluation tests.
pub fn score_observation(
    observed: &CubeObservation,
    truth: &GroundTruthCube,
) -> ObservationScore {
    let mut correct = 0usize;
    let mut wrong = 0usize;
    let mut unknown = 0usize;
    let mut per_face = BTreeMap::new();
    for face in Face::ALL {
        let observed_grid = observed.faces.face(face);
        let truth_grid = truth.faces.face(face);
        let mut face_correct = 0usize;
        let mut face_wrong = 0usize;
        let mut face_unknown = 0usize;
        for row in 0..3 {
            for col in 0..3 {
                let observed_color = observed_grid[row][col];
                let truth_color = truth_grid[row][col];
                if observed_color == StickerColor::Unknown {
                    face_unknown += 1;
                } else if observed_color == truth_color {
                    face_correct += 1;
                } else {
                    face_wrong += 1;
                }
            }
        }
        correct += face_correct;
        wrong += face_wrong;
        unknown += face_unknown;
        per_face.insert(
            face.as_str().to_owned(),
            FaceAccuracy {
                correct: face_correct,
                wrong: face_wrong,
                unknown: face_unknown,
                total: 9,
            },
        );
    }
    let total_facelets = 54usize;
    let known = correct + wrong;
    let center_correct = Face::ALL
        .into_iter()
        .filter(|&face| observed.faces.center(face) == truth.faces.center(face))
        .count();
    let top = observed.orientation.top == truth.orientation.top;
    let front = observed.orientation.front == truth.orientation.front;
    let right = observed.orientation.right == truth.orientation.right;
    let orientation_correct =
        usize::from(top) + usize::from(front) + usize::from(right);
    ObservationScore {
        total_facelets,
        correct_facelets: correct,
        wrong_facelets: wrong,
        unknown_facelets: unknown,
        facelet_accuracy: correct as f64 / total_facelets as f64,
        known_accuracy: (known > 0).then_some(correct as f64 / known as f64),
        per_face,
        center_correct,
        orientation: OrientationAccuracy {
            top,
            front,
            right,
            correct: orientation_correct,
            total: 3,
            exact: orientation_correct == 3,
        },
        orientation_accuracy: orientation_correct as f64 / 3.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::protocol::OBSERVATION_SCHEMA_VERSION;

    fn solved_faces() -> CubeFaceGrids {
        CubeFaceGrids {
            u: [[StickerColor::White; 3]; 3],
            d: [[StickerColor::Yellow; 3]; 3],
            f: [[StickerColor::Green; 3]; 3],
            b: [[StickerColor::Blue; 3]; 3],
            r: [[StickerColor::Red; 3]; 3],
            l: [[StickerColor::Orange; 3]; 3],
        }
    }

    fn truth() -> GroundTruthCube {
        GroundTruthCube {
            faces: solved_faces(),
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
        }
    }

    fn observation(faces: CubeFaceGrids) -> CubeObservation {
        CubeObservation {
            schema_version: OBSERVATION_SCHEMA_VERSION,
            observation_id: "obs".to_owned(),
            faces,
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
            confidence: 0.9,
            ambiguous_views: Vec::new(),
            needs_more_views: false,
            requested_views: Vec::new(),
        }
    }

    #[test]
    fn exact_observation_scores_full_accuracy() {
        let score = score_observation(&observation(solved_faces()), &truth());
        assert_eq!(score.correct_facelets, 54);
        assert_eq!(score.wrong_facelets, 0);
        assert_eq!(score.unknown_facelets, 0);
        assert_eq!(score.facelet_accuracy, 1.0);
        assert_eq!(score.known_accuracy, Some(1.0));
        assert_eq!(score.center_correct, 6);
        assert_eq!(score.orientation.correct, 3);
        assert!(score.orientation.exact);
        assert_eq!(score.orientation_accuracy, 1.0);
    }

    #[test]
    fn facelet_and_orientation_errors_are_reported_separately() {
        let mut faces = solved_faces();
        faces.f[0][0] = StickerColor::Unknown;
        faces.f[0][1] = StickerColor::Blue;
        let mut obs = observation(faces);
        obs.orientation.front = StickerColor::Red;

        let score = score_observation(&obs, &truth());
        assert_eq!(score.correct_facelets, 52);
        assert_eq!(score.wrong_facelets, 1);
        assert_eq!(score.unknown_facelets, 1);
        assert_eq!(score.per_face["F"].correct, 7);
        assert_eq!(score.per_face["F"].wrong, 1);
        assert_eq!(score.per_face["F"].unknown, 1);
        assert_eq!(score.center_correct, 6);
        assert_eq!(score.orientation.correct, 2);
        assert!(!score.orientation.exact);
        assert_eq!(score.orientation_accuracy, 2.0 / 3.0);
        assert!(
            (score.known_accuracy.expect("known") - 52.0 / 53.0).abs() < 1e-12
        );
    }
}
