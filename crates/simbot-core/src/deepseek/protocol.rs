//! Cube observation and solve-plan protocol types and deterministic
//! validation.
//!
//! Face grids use the canonical cube labeling defined by the design:
//! `U` is the white-centered face, `D` yellow, `F` green, `B` blue, `R` red,
//! and `L` orange. Each grid is row-major as viewed directly at that face in
//! the canonical orientation (U white on top, F green in front). The
//! `orientation` field reports which center colors are physically on the
//! robot-facing top, front, and right of the cube.
//!
//! Validation is strict and deterministic. It rejects malformed or
//! inconsistent model output and never repairs it or computes a solution.

use std::{fmt, str::FromStr};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::config::DeepSeekValidationConfig;

/// Schema version accepted for `CubeObservation` documents.
pub const OBSERVATION_SCHEMA_VERSION: u32 = 1;
/// Schema version accepted for `SolvePlan` documents.
pub const PLAN_SCHEMA_VERSION: u32 = 1;

/// One 3x3 face grid in row-major order.
pub type FaceGrid = [[StickerColor; 3]; 3];

/// One of the six canonical sticker colors, or `unknown` when unreadable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StickerColor {
    /// White, the canonical `U` center.
    White,
    /// Yellow, the canonical `D` center.
    Yellow,
    /// Green, the canonical `F` center.
    Green,
    /// Blue, the canonical `B` center.
    Blue,
    /// Red, the canonical `R` center.
    Red,
    /// Orange, the canonical `L` center.
    Orange,
    /// Sticker could not be determined from the supplied views.
    Unknown,
}

impl fmt::Display for StickerColor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl StickerColor {
    /// All known colors in canonical order.
    pub const KNOWN: [StickerColor; 6] = [
        Self::White,
        Self::Yellow,
        Self::Green,
        Self::Blue,
        Self::Red,
        Self::Orange,
    ];

    /// Stable lowercase color name used in protocol JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::White => "white",
            Self::Yellow => "yellow",
            Self::Green => "green",
            Self::Blue => "blue",
            Self::Red => "red",
            Self::Orange => "orange",
            Self::Unknown => "unknown",
        }
    }

    /// True for all colors except `unknown`.
    pub fn is_known(self) -> bool {
        self != Self::Unknown
    }

    /// Canonical opposite color on a standard 3x3 cube.
    pub fn opposite(self) -> Option<Self> {
        match self {
            Self::White => Some(Self::Yellow),
            Self::Yellow => Some(Self::White),
            Self::Green => Some(Self::Blue),
            Self::Blue => Some(Self::Green),
            Self::Red => Some(Self::Orange),
            Self::Orange => Some(Self::Red),
            Self::Unknown => None,
        }
    }

    /// Canonical face whose center has this color.
    pub fn canonical_face(self) -> Option<Face> {
        match self {
            Self::White => Some(Face::U),
            Self::Yellow => Some(Face::D),
            Self::Green => Some(Face::F),
            Self::Blue => Some(Face::B),
            Self::Red => Some(Face::R),
            Self::Orange => Some(Face::L),
            Self::Unknown => None,
        }
    }
}

/// One canonical cube face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Face {
    /// Up (white center).
    U,
    /// Down (yellow center).
    D,
    /// Front (green center).
    F,
    /// Back (blue center).
    B,
    /// Right (red center).
    R,
    /// Left (orange center).
    L,
}

impl fmt::Display for Face {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl Face {
    /// Canonical face order used by protocol JSON and reports.
    pub const ALL: [Face; 6] =
        [Face::U, Face::D, Face::F, Face::B, Face::R, Face::L];

    /// Canonical uppercase face letter.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::U => "U",
            Self::D => "D",
            Self::F => "F",
            Self::B => "B",
            Self::R => "R",
            Self::L => "L",
        }
    }

    /// Index in [`Face::ALL`].
    pub fn index(self) -> usize {
        match self {
            Self::U => 0,
            Self::D => 1,
            Self::F => 2,
            Self::B => 3,
            Self::R => 4,
            Self::L => 5,
        }
    }

    /// Canonical solved center color for this face.
    pub fn solved_color(self) -> StickerColor {
        match self {
            Self::U => StickerColor::White,
            Self::D => StickerColor::Yellow,
            Self::F => StickerColor::Green,
            Self::B => StickerColor::Blue,
            Self::R => StickerColor::Red,
            Self::L => StickerColor::Orange,
        }
    }

    /// Canonical local outward normal, used only for orientation validation.
    pub fn normal(self) -> [i32; 3] {
        match self {
            Self::U => [0, 0, 1],
            Self::D => [0, 0, -1],
            Self::F => [0, -1, 0],
            Self::B => [0, 1, 0],
            Self::R => [1, 0, 0],
            Self::L => [-1, 0, 0],
        }
    }

    fn from_letter(letter: u8) -> Option<Self> {
        match letter {
            b'U' => Some(Self::U),
            b'D' => Some(Self::D),
            b'F' => Some(Self::F),
            b'B' => Some(Self::B),
            b'R' => Some(Self::R),
            b'L' => Some(Self::L),
            _ => None,
        }
    }
}

/// All six canonical 3x3 face grids.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CubeFaceGrids {
    /// Up (white center).
    #[serde(rename = "U")]
    pub u: FaceGrid,
    /// Down (yellow center).
    #[serde(rename = "D")]
    pub d: FaceGrid,
    /// Front (green center).
    #[serde(rename = "F")]
    pub f: FaceGrid,
    /// Back (blue center).
    #[serde(rename = "B")]
    pub b: FaceGrid,
    /// Right (red center).
    #[serde(rename = "R")]
    pub r: FaceGrid,
    /// Left (orange center).
    #[serde(rename = "L")]
    pub l: FaceGrid,
}

impl CubeFaceGrids {
    /// Borrow one canonical face grid.
    pub fn face(&self, face: Face) -> &FaceGrid {
        match face {
            Face::U => &self.u,
            Face::D => &self.d,
            Face::F => &self.f,
            Face::B => &self.b,
            Face::R => &self.r,
            Face::L => &self.l,
        }
    }

    /// Mutably borrow one canonical face grid.
    pub fn face_mut(&mut self, face: Face) -> &mut FaceGrid {
        match face {
            Face::U => &mut self.u,
            Face::D => &mut self.d,
            Face::F => &mut self.f,
            Face::B => &mut self.b,
            Face::R => &mut self.r,
            Face::L => &mut self.l,
        }
    }

    /// Center sticker of one face.
    pub fn center(&self, face: Face) -> StickerColor {
        self.face(face)[1][1]
    }

    /// Iterate all 54 stickers in `Face::ALL` order, row-major.
    pub fn stickers(
        &self,
    ) -> impl Iterator<Item = (Face, usize, StickerColor)> + '_ {
        Face::ALL.into_iter().flat_map(|face| {
            let grid = self.face(face);
            (0..9).map(move |cell| (face, cell, grid[cell / 3][cell % 3]))
        })
    }
}

/// Center colors currently on the top, front, and right of the cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CubeOrientation {
    /// Center color on the cube's top face in the reference view.
    pub top: StickerColor,
    /// Center color on the face toward the robot in the reference view.
    pub front: StickerColor,
    /// Center color on the right in the reference view.
    pub right: StickerColor,
}

/// Structured cube observation returned by `ObserveCube`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CubeObservation {
    /// Protocol schema version; must be [`OBSERVATION_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Identifier echoed by the planner in `SolvePlan`.
    pub observation_id: String,
    /// Six canonical 3x3 face grids.
    pub faces: CubeFaceGrids,
    /// Top/front/right center colors in the reference view.
    pub orientation: CubeOrientation,
    /// Overall model confidence in `0.0..=1.0`.
    pub confidence: f64,
    /// View ids whose cube faces were unclear.
    pub ambiguous_views: Vec<String>,
    /// Whether the model requires additional views before planning.
    pub needs_more_views: bool,
    /// Face or view requests for additional captures.
    pub requested_views: Vec<String>,
}

/// A single Singmaster move: one face letter with an optional `2` or `'`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMove {
    /// Canonical face to turn.
    pub face: Face,
    /// 1 = 90 degrees clockwise, 2 = 180 degrees, 3 = 90 degrees
    /// counter-clockwise.
    pub turns: u8,
}

impl CubeMove {
    /// Construct a validated move.
    pub fn new(face: Face, turns: u8) -> Result<Self, MoveParseError> {
        if !(1..=3).contains(&turns) {
            return Err(MoveParseError::InvalidTurns(turns));
        }
        Ok(Self { face, turns })
    }

    /// Parse a token matching `^[UDLRFB](2|')?$`.
    pub fn parse(token: &str) -> Result<Self, MoveParseError> {
        if token.is_empty() {
            return Err(MoveParseError::Empty);
        }
        let bytes = token.as_bytes();
        let Some(face) = Face::from_letter(bytes[0]) else {
            return Err(MoveParseError::Invalid(token.to_owned()));
        };
        let turns = match bytes.len() {
            1 => 1,
            2 => match bytes[1] {
                b'2' => 2,
                b'\'' => 3,
                _ => return Err(MoveParseError::Invalid(token.to_owned())),
            },
            _ => return Err(MoveParseError::Invalid(token.to_owned())),
        };
        Ok(Self { face, turns })
    }

    /// Canonical Singmaster token for this move.
    pub fn token(self) -> String {
        match self.turns {
            1 => self.face.as_str().to_owned(),
            2 => format!("{}2", self.face.as_str()),
            3 => format!("{}'", self.face.as_str()),
            _ => unreachable!("CubeMove turns are validated to 1..=3"),
        }
    }
}

impl fmt::Display for CubeMove {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.token())
    }
}

impl FromStr for CubeMove {
    type Err = MoveParseError;

    fn from_str(token: &str) -> Result<Self, Self::Err> {
        Self::parse(token)
    }
}

impl Serialize for CubeMove {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.token())
    }
}

impl<'de> Deserialize<'de> for CubeMove {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let token = String::deserialize(deserializer)?;
        Self::parse(&token).map_err(|error| D::Error::custom(error.to_string()))
    }
}

/// Move-token parsing failure.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MoveParseError {
    /// Empty string was supplied.
    #[error("empty move token")]
    Empty,
    /// Token did not match the Singmaster grammar.
    #[error("invalid move token `{0}`; expected ^[UDLRFB](2|')?$")]
    Invalid(String),
    /// Turn count outside `1..=3`.
    #[error("invalid turn count {0}; expected 1, 2, or 3")]
    InvalidTurns(u8),
}

/// Structured solve plan returned by `PlanSolve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolvePlan {
    /// Protocol schema version; must be [`PLAN_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Must match the validated observation id.
    pub observation_id: String,
    /// Legal Singmaster moves within the requested budget.
    pub moves: Vec<CubeMove>,
    /// Overall planner confidence in `0.0..=1.0`.
    pub confidence: f64,
    /// Whether the planner requires more views before planning.
    pub needs_more_views: bool,
    /// Optional short free-form note.
    #[serde(default)]
    pub notes: Option<String>,
}

/// Validation thresholds derived from `deepseek.toml`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidationPolicy {
    /// Minimum accepted observation or plan confidence.
    pub min_confidence: f64,
    /// Maximum moves accepted in one plan.
    pub max_moves_per_plan: usize,
}

impl ValidationPolicy {
    /// Build a policy from the DeepSeek validation configuration.
    pub fn from_config(config: &DeepSeekValidationConfig) -> Self {
        Self {
            min_confidence: config.min_confidence,
            max_moves_per_plan: config.max_moves_per_plan as usize,
        }
    }
}

/// Why a `CubeObservation` was rejected.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum ObservationValidationError {
    /// The response content was not valid protocol JSON.
    #[error("invalid observation JSON: {0}")]
    Json(String),
    /// Schema version was not supported.
    #[error(
        "unsupported observation schema_version {found}; expected {expected}"
    )]
    UnsupportedSchemaVersion {
        /// Version found in the document.
        found: u32,
        /// Supported version.
        expected: u32,
    },
    /// Observation id was empty.
    #[error("observation_id must not be empty")]
    EmptyObservationId,
    /// Confidence was not a finite value in `0.0..=1.0`.
    #[error("observation confidence {0} is outside 0.0..=1.0")]
    InvalidConfidence(f64),
    /// Confidence did not meet the configured threshold.
    #[error(
        "observation confidence {confidence:.3} is below threshold {threshold:.3}"
    )]
    LowConfidence {
        /// Model confidence.
        confidence: f64,
        /// Configured threshold.
        threshold: f64,
    },
    /// The model explicitly requested more views.
    #[error("observation needs more views: {requested_views:?}")]
    NeedsMoreViews {
        /// Views requested by the model.
        requested_views: Vec<String>,
    },
    /// One or more views were marked ambiguous.
    #[error("observation has ambiguous views: {0:?}")]
    AmbiguousViews(Vec<String>),
    /// A view id or requested view string was empty.
    #[error("view identifier must not be empty")]
    EmptyViewId,
    /// A face center was `unknown`.
    #[error("face {face} center is unknown")]
    UnknownCenter {
        /// Face with an unknown center.
        face: Face,
    },
    /// Two faces reported the same center color.
    #[error("face centers are not distinct: duplicate {color}")]
    DuplicateCenters {
        /// Duplicated center color.
        color: StickerColor,
    },
    /// A face center did not match its canonical color.
    #[error("face {face} center is {found}; expected canonical {expected}")]
    CenterMismatch {
        /// Face whose center disagreed.
        face: Face,
        /// Canonical expected center.
        expected: StickerColor,
        /// Reported center.
        found: StickerColor,
    },
    /// An orientation color was `unknown`.
    #[error("orientation.{field} is unknown")]
    UnknownOrientationColor {
        /// Field name (`top`, `front`, or `right`).
        field: &'static str,
    },
    /// Orientation colors did not form a valid right-handed cube orientation.
    #[error(
        "invalid cube orientation: top={top}, front={front}, right={right}"
    )]
    InvalidOrientation {
        /// Top center color.
        top: StickerColor,
        /// Front center color.
        front: StickerColor,
        /// Right center color.
        right: StickerColor,
    },
    /// One or more stickers were `unknown`.
    #[error("observation contains {count} unknown facelets")]
    IncompleteFacelets {
        /// Number of `unknown` stickers.
        count: usize,
    },
    /// A color occurred an invalid number of times.
    #[error("color {color} occurs {count} times; expected exactly {expected}")]
    InvalidColorCounts {
        /// Offending color.
        color: StickerColor,
        /// Observed count.
        count: usize,
        /// Expected count.
        expected: usize,
    },
}

/// Why a `SolvePlan` was rejected.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum PlanValidationError {
    /// The response content was not valid protocol JSON.
    #[error("invalid plan JSON: {0}")]
    Json(String),
    /// Schema version was not supported.
    #[error("unsupported plan schema_version {found}; expected {expected}")]
    UnsupportedSchemaVersion {
        /// Version found in the document.
        found: u32,
        /// Supported version.
        expected: u32,
    },
    /// Observation id was empty.
    #[error("plan observation_id must not be empty")]
    EmptyObservationId,
    /// Plan did not refer to the validated observation.
    #[error(
        "plan observation_id `{found}` does not match observation `{expected}`"
    )]
    ObservationIdMismatch {
        /// Observation id from the validated observation.
        expected: String,
        /// Observation id returned by the planner.
        found: String,
    },
    /// The model requested more views instead of planning.
    #[error("plan needs more views")]
    NeedsMoreViews,
    /// Confidence was not a finite value in `0.0..=1.0`.
    #[error("plan confidence {0} is outside 0.0..=1.0")]
    InvalidConfidence(f64),
    /// Confidence did not meet the configured threshold.
    #[error(
        "plan confidence {confidence:.3} is below threshold {threshold:.3}"
    )]
    LowConfidence {
        /// Model confidence.
        confidence: f64,
        /// Configured threshold.
        threshold: f64,
    },
    /// A move token was not valid Singmaster notation.
    #[error("illegal move token `{token}`; expected ^[UDLRFB](2|')?$")]
    IllegalMove {
        /// Rejected token.
        token: String,
    },
    /// Plan exceeded the configured move budget.
    #[error("plan has {count} moves; maximum is {maximum}")]
    TooManyMoves {
        /// Returned move count.
        count: usize,
        /// Maximum allowed move count.
        maximum: usize,
    },
}

/// A `CubeObservation` that passed all deterministic checks.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedCubeObservation(CubeObservation);

impl ValidatedCubeObservation {
    /// Parse and validate protocol JSON.
    pub fn from_json(
        json: &str,
        policy: &ValidationPolicy,
    ) -> Result<Self, ObservationValidationError> {
        let observation: CubeObservation =
            serde_json::from_str(json).map_err(|error| {
                ObservationValidationError::Json(error.to_string())
            })?;
        Self::new(observation, policy)
    }

    /// Validate an already parsed observation.
    pub fn new(
        observation: CubeObservation,
        policy: &ValidationPolicy,
    ) -> Result<Self, ObservationValidationError> {
        validate_observation(&observation, policy)?;
        Ok(Self(observation))
    }

    /// Borrow the validated observation.
    pub fn observation(&self) -> &CubeObservation {
        &self.0
    }

    /// Consume the wrapper.
    pub fn into_inner(self) -> CubeObservation {
        self.0
    }

    /// Observation identifier used to bind the plan.
    pub fn observation_id(&self) -> &str {
        &self.0.observation_id
    }

    /// Compact JSON representation safe to send to `PlanSolve`.
    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.0)
    }

    /// Pretty JSON representation for local reports.
    pub fn to_pretty_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.0)
    }
}

/// A `SolvePlan` that passed all deterministic checks.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedSolvePlan(SolvePlan);

impl ValidatedSolvePlan {
    /// Parse and validate plan JSON against the expected observation and
    /// policy.
    pub fn from_json(
        json: &str,
        expected_observation_id: &str,
        policy: &ValidationPolicy,
    ) -> Result<Self, PlanValidationError> {
        let raw: RawSolvePlan = serde_json::from_str(json)
            .map_err(|error| PlanValidationError::Json(error.to_string()))?;
        if raw.schema_version != PLAN_SCHEMA_VERSION {
            return Err(PlanValidationError::UnsupportedSchemaVersion {
                found: raw.schema_version,
                expected: PLAN_SCHEMA_VERSION,
            });
        }
        if raw.observation_id.trim().is_empty() {
            return Err(PlanValidationError::EmptyObservationId);
        }
        if raw.observation_id != expected_observation_id {
            return Err(PlanValidationError::ObservationIdMismatch {
                expected: expected_observation_id.to_owned(),
                found: raw.observation_id,
            });
        }
        if raw.needs_more_views {
            return Err(PlanValidationError::NeedsMoreViews);
        }
        validate_confidence(raw.confidence, policy.min_confidence)?;
        let mut moves = Vec::with_capacity(raw.moves.len());
        for token in raw.moves {
            let parsed = CubeMove::parse(&token)
                .map_err(|_| PlanValidationError::IllegalMove { token })?;
            moves.push(parsed);
        }
        if moves.len() > policy.max_moves_per_plan {
            return Err(PlanValidationError::TooManyMoves {
                count: moves.len(),
                maximum: policy.max_moves_per_plan,
            });
        }
        let plan = SolvePlan {
            schema_version: raw.schema_version,
            observation_id: raw.observation_id,
            moves,
            confidence: raw.confidence,
            needs_more_views: raw.needs_more_views,
            notes: raw.notes,
        };
        Ok(Self(plan))
    }

    /// Validate an already typed plan against the expected observation and
    /// policy.
    pub fn new(
        plan: SolvePlan,
        expected_observation_id: &str,
        policy: &ValidationPolicy,
    ) -> Result<Self, PlanValidationError> {
        if plan.schema_version != PLAN_SCHEMA_VERSION {
            return Err(PlanValidationError::UnsupportedSchemaVersion {
                found: plan.schema_version,
                expected: PLAN_SCHEMA_VERSION,
            });
        }
        if plan.observation_id.trim().is_empty() {
            return Err(PlanValidationError::EmptyObservationId);
        }
        if plan.observation_id != expected_observation_id {
            return Err(PlanValidationError::ObservationIdMismatch {
                expected: expected_observation_id.to_owned(),
                found: plan.observation_id,
            });
        }
        if plan.needs_more_views {
            return Err(PlanValidationError::NeedsMoreViews);
        }
        validate_confidence(plan.confidence, policy.min_confidence)?;
        if plan.moves.len() > policy.max_moves_per_plan {
            return Err(PlanValidationError::TooManyMoves {
                count: plan.moves.len(),
                maximum: policy.max_moves_per_plan,
            });
        }
        Ok(Self(plan))
    }

    /// Borrow the validated plan.
    pub fn plan(&self) -> &SolvePlan {
        &self.0
    }

    /// Consume the wrapper.
    pub fn into_inner(self) -> SolvePlan {
        self.0
    }

    /// Validated moves.
    pub fn moves(&self) -> &[CubeMove] {
        &self.0.moves
    }

    /// Render validated moves as Singmaster tokens.
    pub fn move_tokens(&self) -> Vec<String> {
        self.0.moves.iter().map(|mv| mv.token()).collect()
    }

    /// Pretty JSON representation for local reports.
    pub fn to_pretty_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.0)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSolvePlan {
    schema_version: u32,
    observation_id: String,
    moves: Vec<String>,
    confidence: f64,
    needs_more_views: bool,
    #[serde(default)]
    notes: Option<String>,
}

fn validate_observation(
    observation: &CubeObservation,
    policy: &ValidationPolicy,
) -> Result<(), ObservationValidationError> {
    if observation.schema_version != OBSERVATION_SCHEMA_VERSION {
        return Err(ObservationValidationError::UnsupportedSchemaVersion {
            found: observation.schema_version,
            expected: OBSERVATION_SCHEMA_VERSION,
        });
    }
    if observation.observation_id.trim().is_empty() {
        return Err(ObservationValidationError::EmptyObservationId);
    }
    if !observation.confidence.is_finite()
        || !(0.0..=1.0).contains(&observation.confidence)
    {
        return Err(ObservationValidationError::InvalidConfidence(
            observation.confidence,
        ));
    }
    for view in observation
        .ambiguous_views
        .iter()
        .chain(observation.requested_views.iter())
    {
        if view.trim().is_empty() {
            return Err(ObservationValidationError::EmptyViewId);
        }
    }
    if observation.needs_more_views {
        return Err(ObservationValidationError::NeedsMoreViews {
            requested_views: observation.requested_views.clone(),
        });
    }
    if !observation.ambiguous_views.is_empty() {
        return Err(ObservationValidationError::AmbiguousViews(
            observation.ambiguous_views.clone(),
        ));
    }

    let mut seen_centers = Vec::with_capacity(6);
    for face in Face::ALL {
        let center = observation.faces.center(face);
        if center == StickerColor::Unknown {
            return Err(ObservationValidationError::UnknownCenter { face });
        }
        if seen_centers.contains(&center) {
            return Err(ObservationValidationError::DuplicateCenters {
                color: center,
            });
        }
        seen_centers.push(center);
    }
    for face in Face::ALL {
        let center = observation.faces.center(face);
        let expected = face.solved_color();
        if center != expected {
            return Err(ObservationValidationError::CenterMismatch {
                face,
                expected,
                found: center,
            });
        }
    }
    validate_orientation(&observation.orientation)?;

    let mut counts = [0usize; 7];
    for (_, _, color) in observation.faces.stickers() {
        counts[color_index(color)] += 1;
    }
    let unknown = counts[color_index(StickerColor::Unknown)];
    if unknown > 0 {
        return Err(ObservationValidationError::IncompleteFacelets {
            count: unknown,
        });
    }
    for color in StickerColor::KNOWN {
        let count = counts[color_index(color)];
        if count != 9 {
            return Err(ObservationValidationError::InvalidColorCounts {
                color,
                count,
                expected: 9,
            });
        }
    }
    if observation.confidence < policy.min_confidence {
        return Err(ObservationValidationError::LowConfidence {
            confidence: observation.confidence,
            threshold: policy.min_confidence,
        });
    }
    Ok(())
}

fn validate_orientation(
    orientation: &CubeOrientation,
) -> Result<(), ObservationValidationError> {
    if !orientation.top.is_known() {
        return Err(ObservationValidationError::UnknownOrientationColor {
            field: "top",
        });
    }
    if !orientation.front.is_known() {
        return Err(ObservationValidationError::UnknownOrientationColor {
            field: "front",
        });
    }
    if !orientation.right.is_known() {
        return Err(ObservationValidationError::UnknownOrientationColor {
            field: "right",
        });
    }
    let top_face = orientation
        .top
        .canonical_face()
        .expect("known color has a canonical face");
    let front_face = orientation
        .front
        .canonical_face()
        .expect("known color has a canonical face");
    let right_face = orientation
        .right
        .canonical_face()
        .expect("known color has a canonical face");
    if cross(right_face.normal(), top_face.normal()) == front_face.normal() {
        Ok(())
    } else {
        Err(ObservationValidationError::InvalidOrientation {
            top: orientation.top,
            front: orientation.front,
            right: orientation.right,
        })
    }
}

fn validate_confidence(
    confidence: f64,
    threshold: f64,
) -> Result<(), PlanValidationError> {
    if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
        return Err(PlanValidationError::InvalidConfidence(confidence));
    }
    if confidence < threshold {
        return Err(PlanValidationError::LowConfidence {
            confidence,
            threshold,
        });
    }
    Ok(())
}

fn cross(left: [i32; 3], right: [i32; 3]) -> [i32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn color_index(color: StickerColor) -> usize {
    match color {
        StickerColor::White => 0,
        StickerColor::Yellow => 1,
        StickerColor::Green => 2,
        StickerColor::Blue => 3,
        StickerColor::Red => 4,
        StickerColor::Orange => 5,
        StickerColor::Unknown => 6,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn scrambled_faces() -> CubeFaceGrids {
        let mut faces = solved_faces();
        // Fixed test fixture (not a solver): swap the top rows of F and R.
        std::mem::swap(&mut faces.f[0], &mut faces.r[0]);
        faces
    }

    fn observation(faces: CubeFaceGrids) -> CubeObservation {
        CubeObservation {
            schema_version: OBSERVATION_SCHEMA_VERSION,
            observation_id: "obs-0001".to_owned(),
            faces,
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
            confidence: 0.95,
            ambiguous_views: Vec::new(),
            needs_more_views: false,
            requested_views: Vec::new(),
        }
    }

    fn policy() -> ValidationPolicy {
        ValidationPolicy {
            min_confidence: 0.75,
            max_moves_per_plan: 20,
        }
    }

    #[test]
    fn valid_solved_and_scrambled_observations_pass() {
        let solved = ValidatedCubeObservation::new(
            observation(solved_faces()),
            &policy(),
        )
        .expect("solved observation");
        assert_eq!(solved.observation_id(), "obs-0001");

        let scrambled = ValidatedCubeObservation::new(
            observation(scrambled_faces()),
            &policy(),
        )
        .expect("scrambled observation");
        assert_eq!(scrambled.observation().faces.stickers().count(), 54);
    }

    #[test]
    fn valid_rotated_orientation_passes() {
        let mut obs = observation(solved_faces());
        obs.orientation = CubeOrientation {
            top: StickerColor::Yellow,
            front: StickerColor::Green,
            right: StickerColor::Orange,
        };
        ValidatedCubeObservation::new(obs, &policy())
            .expect("valid upside-down orientation");
    }

    #[test]
    fn malformed_and_extra_field_observations_are_rejected() {
        for json in [
            "{",
            "```json\n{}\n```",
            r#"{"schema_version":1,"observation_id":"x","faces":{},"orientation":{"top":"white","front":"green","right":"red"},"confidence":0.9,"ambiguous_views":[],"needs_more_views":false,"requested_views":[],"extra":true}"#,
        ] {
            let error = ValidatedCubeObservation::from_json(json, &policy())
                .expect_err("must reject");
            assert!(matches!(error, ObservationValidationError::Json(_)));
        }
    }

    #[test]
    fn wrong_grid_size_is_rejected() {
        let mut value =
            serde_json::to_value(observation(solved_faces())).expect("json");
        value["faces"]["U"] = serde_json::json!([
            ["white", "white"],
            ["white", "white"],
            ["white", "white"]
        ]);
        let error =
            ValidatedCubeObservation::from_json(&value.to_string(), &policy())
                .expect_err("must reject 3x2 grid");
        assert!(matches!(error, ObservationValidationError::Json(_)));
    }

    #[test]
    fn schema_version_id_and_confidence_are_checked() {
        let mut obs = observation(solved_faces());
        obs.schema_version = 2;
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::UnsupportedSchemaVersion { .. })
        ));

        let mut obs = observation(solved_faces());
        obs.observation_id = "  ".to_owned();
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::EmptyObservationId)
        ));

        let mut obs = observation(solved_faces());
        obs.confidence = 1.5;
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::InvalidConfidence(_))
        ));

        let mut obs = observation(solved_faces());
        obs.confidence = 0.5;
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::LowConfidence { .. })
        ));
    }

    #[test]
    fn needs_more_views_and_ambiguous_views_are_rejected() {
        let mut obs = observation(solved_faces());
        obs.needs_more_views = true;
        obs.requested_views = vec!["D".to_owned()];
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::NeedsMoreViews { .. })
        ));

        let mut obs = observation(solved_faces());
        obs.ambiguous_views = vec!["view_03".to_owned()];
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::AmbiguousViews(_))
        ));
    }

    #[test]
    fn unknown_or_noncanonical_centers_are_rejected() {
        let mut obs = observation(solved_faces());
        obs.faces.u[1][1] = StickerColor::Unknown;
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::UnknownCenter { face: Face::U })
        ));

        let mut obs = observation(solved_faces());
        obs.faces.d[1][1] = StickerColor::White;
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::DuplicateCenters { .. })
        ));

        let mut obs = observation(solved_faces());
        obs.faces.d[1][1] = StickerColor::Red;
        obs.faces.r[1][1] = StickerColor::Yellow;
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::CenterMismatch {
                face: Face::D,
                ..
            })
        ));
    }

    #[test]
    fn mirrored_orientation_is_rejected() {
        let mut obs = observation(solved_faces());
        obs.orientation = CubeOrientation {
            top: StickerColor::White,
            front: StickerColor::Yellow,
            right: StickerColor::Red,
        };
        assert!(matches!(
            ValidatedCubeObservation::new(obs, &policy()),
            Err(ObservationValidationError::InvalidOrientation { .. })
        ));
    }

    #[test]
    fn unknown_facelets_and_bad_color_counts_are_rejected() {
        let mut faces = solved_faces();
        faces.f[0][0] = StickerColor::Unknown;
        assert!(matches!(
            ValidatedCubeObservation::new(observation(faces), &policy()),
            Err(ObservationValidationError::IncompleteFacelets { count: 1 })
        ));

        let mut faces = solved_faces();
        faces.u[0][0] = StickerColor::Red;
        assert!(matches!(
            ValidatedCubeObservation::new(observation(faces), &policy()),
            Err(ObservationValidationError::InvalidColorCounts { .. })
        ));
    }

    #[test]
    fn singmaster_parser_matches_required_grammar() {
        for token in ["U", "D", "L", "R", "F", "B", "U2", "R'", "F2"] {
            let parsed = CubeMove::parse(token).expect(token);
            assert_eq!(parsed.token(), token);
        }
        for token in ["", "u", "X", "U3", "U''", "U2'", " U", "U ", "R2 ", "UU"]
        {
            assert!(CubeMove::parse(token).is_err(), "accepted `{token}`");
        }
        assert!(matches!(
            CubeMove::new(Face::U, 0),
            Err(MoveParseError::InvalidTurns(0))
        ));
    }

    #[test]
    fn valid_plan_passes_and_round_trips_cube_moves() {
        let json = r#"{
            "schema_version": 1,
            "observation_id": "obs-0001",
            "moves": ["U", "R'", "F2"],
            "confidence": 0.9,
            "needs_more_views": false,
            "notes": "fixed test plan"
        }"#;
        let plan = ValidatedSolvePlan::from_json(json, "obs-0001", &policy())
            .expect("valid plan");
        assert_eq!(plan.move_tokens(), vec!["U", "R'", "F2"]);
        let decoded: SolvePlan =
            serde_json::from_str(&plan.to_pretty_json().expect("json"))
                .expect("round trip");
        assert_eq!(decoded.moves, plan.moves());
    }

    #[test]
    fn empty_plan_is_structurally_valid() {
        let json = r#"{
            "schema_version": 1,
            "observation_id": "obs-0001",
            "moves": [],
            "confidence": 0.9,
            "needs_more_views": false
        }"#;
        let plan = ValidatedSolvePlan::from_json(json, "obs-0001", &policy())
            .expect("empty plan");
        assert!(plan.moves().is_empty());
    }

    #[test]
    fn invalid_plans_are_rejected() {
        let cases = [
            (
                r#"{"schema_version":2,"observation_id":"obs-0001","moves":["U"],"confidence":0.9,"needs_more_views":false}"#,
                "version",
            ),
            (
                r#"{"schema_version":1,"observation_id":"other","moves":["U"],"confidence":0.9,"needs_more_views":false}"#,
                "id",
            ),
            (
                r#"{"schema_version":1,"observation_id":"obs-0001","moves":["X"],"confidence":0.9,"needs_more_views":false}"#,
                "illegal",
            ),
            (
                r#"{"schema_version":1,"observation_id":"obs-0001","moves":["U"],"confidence":0.5,"needs_more_views":false}"#,
                "low",
            ),
            (
                r#"{"schema_version":1,"observation_id":"obs-0001","moves":["U"],"confidence":0.9,"needs_more_views":true}"#,
                "views",
            ),
            (
                r#"{"schema_version":1,"observation_id":"obs-0001","moves":["U"],"confidence":0.9,"needs_more_views":false,"extra":1}"#,
                "extra",
            ),
        ];
        for (json, label) in cases {
            assert!(
                ValidatedSolvePlan::from_json(json, "obs-0001", &policy())
                    .is_err(),
                "case `{label}` should fail"
            );
        }

        let too_many = (0..21).map(|_| "\"U\"").collect::<Vec<_>>().join(",");
        let json = format!(
            r#"{{"schema_version":1,"observation_id":"obs-0001","moves":[{too_many}],"confidence":0.9,"needs_more_views":false}}"#
        );
        assert!(matches!(
            ValidatedSolvePlan::from_json(&json, "obs-0001", &policy()),
            Err(PlanValidationError::TooManyMoves { count: 21, .. })
        ));
    }
}
