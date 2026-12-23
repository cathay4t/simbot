//! Deterministic compilation of validated cube moves into physical skills.
//!
//! The compiler maps a canonical [`CubeMove`] into a staged physical sequence
//! using the measured semantic cube orientation. It never solves, repairs,
//! reorders, or otherwise changes the supplied move sequence.

use std::fmt;

use thiserror::Error;

use crate::{
    contracts::{ArmSide, SkillGoal, SkillKind, SkillParams},
    deepseek::protocol::{CubeMove, CubeOrientation, Face, StickerColor},
};

/// Physical face location relative to the robot's current cube presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FaceSlot {
    /// Face pointing up.
    Top,
    /// Face pointing down.
    Bottom,
    /// Face toward the robot.
    Front,
    /// Face away from the robot.
    Back,
    /// Face toward robot `+X`.
    Right,
    /// Face toward robot `-X`.
    Left,
}

impl FaceSlot {
    /// All physical slots in deterministic order.
    pub const ALL: [FaceSlot; 6] = [
        Self::Top,
        Self::Front,
        Self::Right,
        Self::Bottom,
        Self::Back,
        Self::Left,
    ];

    /// Stable lowercase name for reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Bottom => "bottom",
            Self::Front => "front",
            Self::Back => "back",
            Self::Right => "right",
            Self::Left => "left",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Top => 0,
            Self::Bottom => 1,
            Self::Front => 2,
            Self::Back => 3,
            Self::Right => 4,
            Self::Left => 5,
        }
    }

    fn opposite(self) -> Self {
        match self {
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
            Self::Front => Self::Back,
            Self::Back => Self::Front,
            Self::Right => Self::Left,
            Self::Left => Self::Right,
        }
    }
}

const MIN_SAFE_REACH_M: f64 = 0.25;
const MIN_SAFE_CLEARANCE_M: f64 = 0.01;

impl fmt::Display for FaceSlot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Reachability and capability profile for one hand.
#[derive(Debug, Clone, PartialEq)]
pub struct HandCapabilities {
    /// The hand may be assigned as the layer turner.
    pub can_turn: bool,
    /// The hand may stabilize the cube or opposite layer.
    pub can_stabilize: bool,
    /// Physical slots this hand can reach in the current setup.
    pub reachable_slots: [bool; 6],
    /// Conservative wrist/palm reach capability in metres.
    pub max_reach_m: f64,
    /// Minimum clearance to nearby links/torso in metres.
    pub min_clearance_m: f64,
}

impl HandCapabilities {
    /// Capability allowing every slot with positive reach/clearance.
    pub fn all_slots() -> Self {
        Self {
            can_turn: true,
            can_stabilize: true,
            reachable_slots: [true; 6],
            max_reach_m: 0.90,
            min_clearance_m: 0.02,
        }
    }

    /// Capability allowing only top/front/right slots.
    pub fn front_workspace() -> Self {
        let mut reachable_slots = [false; 6];
        reachable_slots[FaceSlot::Top.index()] = true;
        reachable_slots[FaceSlot::Front.index()] = true;
        reachable_slots[FaceSlot::Right.index()] = true;
        Self {
            reachable_slots,
            ..Self::all_slots()
        }
    }

    /// True when `slot` is reachable and geometry bounds are valid.
    pub fn reaches(&self, slot: FaceSlot) -> bool {
        self.reachable_slots[slot.index()]
    }
}

impl Default for HandCapabilities {
    fn default() -> Self {
        Self::all_slots()
    }
}

/// Capabilities and safety bounds used by [`CommandCompiler`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompilerCapabilities {
    /// Left-hand reachability/capability.
    pub left: HandCapabilities,
    /// Right-hand reachability/capability.
    pub right: HandCapabilities,
    /// Whether a whole-cube reorientation is permitted.
    pub can_reorient: bool,
}

impl Default for CompilerCapabilities {
    fn default() -> Self {
        Self {
            left: HandCapabilities::default(),
            right: HandCapabilities::default(),
            can_reorient: true,
        }
    }
}

impl CompilerCapabilities {
    fn hand(&self, side: ArmSide) -> &HandCapabilities {
        match side {
            ArmSide::Left => &self.left,
            ArmSide::Right => &self.right,
        }
    }

    fn validate(&self) -> Result<(), CompilerError> {
        for (side, hand) in
            [(ArmSide::Left, &self.left), (ArmSide::Right, &self.right)]
        {
            if !hand.max_reach_m.is_finite()
                || hand.max_reach_m < MIN_SAFE_REACH_M
            {
                return Err(CompilerError::UnsafeCapability(format!(
                    "{} hand max_reach_m must be finite and at least \
                     {MIN_SAFE_REACH_M:.2} m",
                    side.as_str(),
                )));
            }
            if !hand.min_clearance_m.is_finite()
                || hand.min_clearance_m < MIN_SAFE_CLEARANCE_M
            {
                return Err(CompilerError::UnsafeCapability(format!(
                    "{} hand min_clearance_m must be finite and at least \
                     {MIN_SAFE_CLEARANCE_M:.2} m",
                    side.as_str(),
                )));
            }
        }
        Ok(())
    }
}

/// Preconditions and identity allocation for one compilation.
#[derive(Debug, Clone, PartialEq)]
pub struct CompileContext {
    /// Measured top/front/right center orientation.
    pub orientation: CubeOrientation,
    /// Robot is not faulted and may accept motion.
    pub robot_ready: bool,
    /// Hands are available for the compiled sequence.
    pub hands_free: bool,
    /// A physical cube is present.
    pub cube_present: bool,
    /// First skill goal id to assign.
    pub first_goal_id: u64,
    /// TTL applied to every emitted skill goal (ms).
    pub ttl_ms: u64,
}

impl CompileContext {
    /// Ready context for a valid orientation with default id/TTL values.
    pub fn ready(orientation: CubeOrientation, first_goal_id: u64) -> Self {
        Self {
            orientation,
            robot_ready: true,
            hands_free: true,
            cube_present: true,
            first_goal_id,
            ttl_ms: 5_000,
        }
    }
}

/// Hand-role assignment for a compiled face turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandRoles {
    /// Hand that contacts and rotates the target layer.
    pub turner: ArmSide,
    /// Hand that holds the cube or opposite layer.
    pub stabilizer: ArmSide,
}

impl HandRoles {
    fn swapped(self) -> Self {
        Self {
            turner: self.stabilizer,
            stabilizer: self.turner,
        }
    }
}

/// One equivalent 90-degree rotation segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotationSegment {
    /// Canonical face being turned.
    pub face: Face,
    /// Signed clockwise angle in degrees.
    pub angle_deg: i16,
}

/// Explicit whole-cube reorientation inserted before a move.
#[derive(Debug, Clone, PartialEq)]
pub struct ReorientationPlan {
    /// Skill id of the `ReorientCube` goal.
    pub goal_id: u64,
    /// Measured orientation before reorientation.
    pub from: CubeOrientation,
    /// Staged orientation used for layer access.
    pub to: CubeOrientation,
    /// Stabilizing hand during reorientation.
    pub stabilizer: ArmSide,
}

/// Complete deterministic compilation of one validated cube move.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledMove {
    /// Original move, preserved exactly.
    pub cube_move: CubeMove,
    /// Measured orientation before compilation.
    pub initial_orientation: CubeOrientation,
    /// Orientation in which physical layer turning occurs.
    pub staged_orientation: CubeOrientation,
    /// Hand roles for the layer-turn sequence.
    pub roles: HandRoles,
    /// Reorientation plan, when the current slot is unreachable.
    pub reorientation: Option<ReorientationPlan>,
    /// Equivalent 90-degree rotation segments in move order.
    pub segments: Vec<RotationSegment>,
    /// Typed skill goals in execution order.
    pub goals: Vec<SkillGoal>,
    /// First unused skill id after this compilation.
    pub next_goal_id: u64,
}

/// Typed compilation rejection.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CompilerError {
    /// The supplied orientation is not a valid right-handed cube triad.
    #[error(
        "invalid cube orientation: top={top}, front={front}, right={right}"
    )]
    InvalidOrientation {
        /// Reported top color.
        top: StickerColor,
        /// Reported front color.
        front: StickerColor,
        /// Reported right color.
        right: StickerColor,
    },
    /// Move turns were outside the validated range.
    #[error("invalid move turn count {0}; expected 1, 2, or 3")]
    InvalidTurnCount(u8),
    /// Context TTL was zero.
    #[error("skill TTL must be greater than zero")]
    InvalidTtl,
    /// Robot precondition failed.
    #[error("robot is faulted; motion cannot be compiled")]
    RobotFaulted,
    /// Hand availability precondition failed.
    #[error("hands are not free for the requested move")]
    HandsNotFree,
    /// Cube presence precondition failed.
    #[error("cube is not present")]
    CubeMissing,
    /// Capability bounds are invalid or unsafe.
    #[error("unsafe compiler capability: {0}")]
    UnsafeCapability(String),
    /// The current slot is unreachable and reorientation is disabled.
    #[error(
        "face `{face}` is at unreachable slot `{slot}`, and reorientation is disabled"
    )]
    ReorientationRequired {
        /// Target face.
        face: Face,
        /// Current physical slot.
        slot: FaceSlot,
    },
    /// No capability-compatible orientation/role assignment exists.
    #[error(
        "face `{face}` has no reachable turner/stabilizer capability assignment"
    )]
    UnreachableFace {
        /// Target face.
        face: Face,
    },
    /// Deterministic skill id allocation overflowed.
    #[error("skill goal id space exhausted")]
    GoalIdOverflow,
    /// A multi-move request exceeds explicit safety bounds.
    #[error("move batch length {0} exceeds compiler limit {1}")]
    BatchTooLong(usize, usize),
}

/// Deterministic, stateless compiler for validated cube moves.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommandCompiler {
    capabilities: CompilerCapabilities,
}

impl CommandCompiler {
    /// Create a compiler with an explicit capability profile.
    pub fn new(capabilities: CompilerCapabilities) -> Self {
        Self { capabilities }
    }

    /// Borrow the active capability profile.
    pub fn capabilities(&self) -> &CompilerCapabilities {
        &self.capabilities
    }

    /// Compile one validated move.
    pub fn compile(
        &self,
        cube_move: CubeMove,
        context: &CompileContext,
    ) -> Result<CompiledMove, CompilerError> {
        self.validate_context(context)?;
        validate_move(cube_move)?;

        let initial_slot = slot_of_face(context.orientation, cube_move.face)
            .ok_or(CompilerError::InvalidOrientation {
                top: context.orientation.top,
                front: context.orientation.front,
                right: context.orientation.right,
            })?;

        let current_assignment = self.assign_roles(initial_slot);
        let (staged_orientation, roles, reorient_required) =
            if let Some(roles) = current_assignment {
                (context.orientation, roles, false)
            } else if !self.capabilities.can_reorient {
                return Err(CompilerError::ReorientationRequired {
                    face: cube_move.face,
                    slot: initial_slot,
                });
            } else {
                let staged = self
                    .choose_reorientation(cube_move.face, context.orientation)
                    .ok_or(CompilerError::UnreachableFace {
                        face: cube_move.face,
                    })?;
                (staged.0, staged.1, true)
            };

        let mut next_id = context.first_goal_id;
        let mut goals = Vec::new();
        let reorientation = if reorient_required {
            let id = allocate_id(&mut next_id)?;
            goals.push(make_goal(
                id,
                SkillKind::ReorientCube,
                SkillParams::ReorientCube {
                    stabilizer: roles.stabilizer,
                    target_orientation: staged_orientation,
                },
                context.ttl_ms,
            ));
            Some(ReorientationPlan {
                goal_id: id,
                from: context.orientation,
                to: staged_orientation,
                stabilizer: roles.stabilizer,
            })
        } else {
            None
        };

        let segments = rotation_segments(cube_move, staged_orientation)?;
        let id = allocate_id(&mut next_id)?;
        goals.push(make_goal(
            id,
            SkillKind::Stabilize,
            SkillParams::Stabilize {
                side: roles.stabilizer,
                face: cube_move.face,
            },
            context.ttl_ms,
        ));

        if cube_move.turns == 2 {
            for segment in &segments {
                push_grasp_and_rotate(
                    &mut goals,
                    &mut next_id,
                    cube_move.face,
                    roles,
                    *segment,
                    staged_orientation,
                    context.ttl_ms,
                )?;
                let release_id = allocate_id(&mut next_id)?;
                goals.push(make_goal(
                    release_id,
                    SkillKind::ReleaseLayer,
                    SkillParams::ReleaseLayer {
                        stabilizer: roles.stabilizer,
                        turner: roles.turner,
                    },
                    context.ttl_ms,
                ));
            }
        } else {
            let segment = segments[0];
            push_grasp_and_rotate(
                &mut goals,
                &mut next_id,
                cube_move.face,
                roles,
                segment,
                staged_orientation,
                context.ttl_ms,
            )?;
            let release_id = allocate_id(&mut next_id)?;
            goals.push(make_goal(
                release_id,
                SkillKind::ReleaseLayer,
                SkillParams::ReleaseLayer {
                    stabilizer: roles.stabilizer,
                    turner: roles.turner,
                },
                context.ttl_ms,
            ));
        }

        let verify_id = allocate_id(&mut next_id)?;
        let expected_angle_deg = signed_total_angle(cube_move);
        goals.push(make_goal(
            verify_id,
            SkillKind::VerifyLayer,
            SkillParams::VerifyLayer {
                stabilizer: roles.stabilizer,
                turner: roles.turner,
                face: cube_move.face,
                orientation: staged_orientation,
                expected_angle_deg,
            },
            context.ttl_ms,
        ));

        Ok(CompiledMove {
            cube_move,
            initial_orientation: context.orientation,
            staged_orientation,
            roles,
            reorientation,
            segments,
            goals,
            next_goal_id: next_id,
        })
    }

    /// Compile a plan slice one move at a time without adding, removing,
    /// combining, or reordering any move.
    ///
    /// Layer turns do not permute the cube's center orientation. If an
    /// inserted `ReorientCube` changes the staged orientation, subsequent
    /// moves are compiled against that new physical orientation. Each compiled
    /// move receives unique contiguous goal ids.
    pub fn compile_moves(
        &self,
        moves: &[CubeMove],
        context: &CompileContext,
    ) -> Result<Vec<CompiledMove>, CompilerError> {
        const MAX_MOVES_PER_COMPILATION: usize = 256;
        if moves.len() > MAX_MOVES_PER_COMPILATION {
            return Err(CompilerError::BatchTooLong(
                moves.len(),
                MAX_MOVES_PER_COMPILATION,
            ));
        }
        let mut next_goal_id = context.first_goal_id;
        let mut current_orientation = context.orientation;
        let mut compiled = Vec::with_capacity(moves.len());
        for &cube_move in moves {
            let mut move_context = context.clone();
            move_context.first_goal_id = next_goal_id;
            move_context.orientation = current_orientation;
            let result = self.compile(cube_move, &move_context)?;
            next_goal_id = result.next_goal_id;
            current_orientation = result.staged_orientation;
            compiled.push(result);
        }
        Ok(compiled)
    }

    fn validate_context(
        &self,
        context: &CompileContext,
    ) -> Result<(), CompilerError> {
        self.capabilities.validate()?;
        validate_orientation(context.orientation)?;
        if !context.robot_ready {
            return Err(CompilerError::RobotFaulted);
        }
        if !context.hands_free {
            return Err(CompilerError::HandsNotFree);
        }
        if !context.cube_present {
            return Err(CompilerError::CubeMissing);
        }
        if context.ttl_ms == 0 {
            return Err(CompilerError::InvalidTtl);
        }
        Ok(())
    }

    fn assign_roles(&self, slot: FaceSlot) -> Option<HandRoles> {
        let preferred = preferred_roles(slot);
        for roles in [preferred, preferred.swapped()] {
            let turner = self.capabilities.hand(roles.turner);
            let stabilizer = self.capabilities.hand(roles.stabilizer);
            if turner.can_turn
                && turner.reaches(slot)
                && stabilizer.can_stabilize
                && (stabilizer.reaches(slot)
                    || stabilizer.reaches(slot.opposite()))
            {
                return Some(roles);
            }
        }
        None
    }

    fn choose_reorientation(
        &self,
        face: Face,
        current: CubeOrientation,
    ) -> Option<(CubeOrientation, HandRoles)> {
        let preferred = preferred_orientation_for_face(face);
        let mut candidates = Vec::with_capacity(24);
        candidates.push(preferred);
        for top in Face::ALL {
            for right in Face::ALL {
                let Some(front) = orientation_front(top, right) else {
                    continue;
                };
                let orientation = CubeOrientation {
                    top: top.solved_color(),
                    front: front.solved_color(),
                    right: right.solved_color(),
                };
                if orientation != current && !candidates.contains(&orientation)
                {
                    candidates.push(orientation);
                }
            }
        }
        if !candidates.contains(&current) {
            candidates.push(current);
        }
        for orientation in candidates {
            let Some(slot) = slot_of_face(orientation, face) else {
                continue;
            };
            if let Some(roles) = self.assign_roles(slot) {
                return Some((orientation, roles));
            }
        }
        None
    }
}

fn validate_move(cube_move: CubeMove) -> Result<(), CompilerError> {
    if (1..=3).contains(&cube_move.turns) {
        Ok(())
    } else {
        Err(CompilerError::InvalidTurnCount(cube_move.turns))
    }
}

fn validate_orientation(
    orientation: CubeOrientation,
) -> Result<(), CompilerError> {
    let invalid = || CompilerError::InvalidOrientation {
        top: orientation.top,
        front: orientation.front,
        right: orientation.right,
    };
    let top = orientation.top.canonical_face().ok_or_else(invalid)?;
    let front = orientation.front.canonical_face().ok_or_else(invalid)?;
    let right = orientation.right.canonical_face().ok_or_else(invalid)?;
    if top == front || top == right || front == right {
        return Err(invalid());
    }
    if orientation_front(top, right) != Some(front) {
        return Err(invalid());
    }
    Ok(())
}

fn orientation_front(top: Face, right: Face) -> Option<Face> {
    let normal = cross(right.normal(), top.normal());
    Face::ALL.into_iter().find(|face| face.normal() == normal)
}

fn face_opposite(face: Face) -> Face {
    match face {
        Face::U => Face::D,
        Face::D => Face::U,
        Face::F => Face::B,
        Face::B => Face::F,
        Face::R => Face::L,
        Face::L => Face::R,
    }
}

fn slot_of_face(orientation: CubeOrientation, face: Face) -> Option<FaceSlot> {
    validate_orientation(orientation).ok()?;
    let top = face_of_color(orientation.top)?;
    let front = face_of_color(orientation.front)?;
    let right = face_of_color(orientation.right)?;
    if face == top {
        Some(FaceSlot::Top)
    } else if face == face_opposite(top) {
        Some(FaceSlot::Bottom)
    } else if face == front {
        Some(FaceSlot::Front)
    } else if face == face_opposite(front) {
        Some(FaceSlot::Back)
    } else if face == right {
        Some(FaceSlot::Right)
    } else if face == face_opposite(right) {
        Some(FaceSlot::Left)
    } else {
        None
    }
}

fn face_of_color(color: StickerColor) -> Option<Face> {
    color.canonical_face()
}

fn preferred_roles(slot: FaceSlot) -> HandRoles {
    match slot {
        FaceSlot::Top | FaceSlot::Front | FaceSlot::Right => HandRoles {
            turner: ArmSide::Right,
            stabilizer: ArmSide::Left,
        },
        FaceSlot::Bottom | FaceSlot::Back | FaceSlot::Left => HandRoles {
            turner: ArmSide::Left,
            stabilizer: ArmSide::Right,
        },
    }
}

fn preferred_orientation_for_face(face: Face) -> CubeOrientation {
    let solved = CubeOrientation {
        top: StickerColor::White,
        front: StickerColor::Green,
        right: StickerColor::Red,
    };
    match face {
        Face::U | Face::F | Face::R => solved,
        Face::D => CubeOrientation {
            top: StickerColor::Yellow,
            front: StickerColor::Green,
            right: StickerColor::Orange,
        },
        Face::B | Face::L => CubeOrientation {
            top: StickerColor::White,
            front: StickerColor::Blue,
            right: StickerColor::Orange,
        },
    }
}

fn signed_total_angle(cube_move: CubeMove) -> i16 {
    match cube_move.turns {
        1 => -90,
        2 => 180,
        3 => 90,
        _ => 0,
    }
}

fn rotation_segments(
    cube_move: CubeMove,
    _orientation: CubeOrientation,
) -> Result<Vec<RotationSegment>, CompilerError> {
    validate_move(cube_move)?;
    let segment = |angle_deg| RotationSegment {
        face: cube_move.face,
        angle_deg,
    };
    // Canonical Singmaster clockwise is a negative rotation about the
    // outward face normal.  The cube center hinges use those outward normals
    // as their positive axes, so `turns = 1` maps to -90 degrees.
    Ok(match cube_move.turns {
        1 => vec![segment(-90)],
        2 => vec![segment(-90), segment(-90)],
        3 => vec![segment(90)],
        turns => return Err(CompilerError::InvalidTurnCount(turns)),
    })
}

fn allocate_id(next_id: &mut u64) -> Result<u64, CompilerError> {
    let id = *next_id;
    *next_id = next_id
        .checked_add(1)
        .ok_or(CompilerError::GoalIdOverflow)?;
    Ok(id)
}

fn make_goal(
    id: u64,
    skill: SkillKind,
    params: SkillParams,
    ttl_ms: u64,
) -> SkillGoal {
    SkillGoal {
        id,
        skill,
        params,
        ttl_ms,
    }
}

#[allow(clippy::too_many_arguments)]
fn push_grasp_and_rotate(
    goals: &mut Vec<SkillGoal>,
    next_id: &mut u64,
    face: Face,
    roles: HandRoles,
    segment: RotationSegment,
    orientation: CubeOrientation,
    ttl_ms: u64,
) -> Result<(), CompilerError> {
    let approach_id = allocate_id(next_id)?;
    goals.push(make_goal(
        approach_id,
        SkillKind::ApproachLayer,
        SkillParams::ApproachLayer {
            stabilizer: roles.stabilizer,
            turner: roles.turner,
            face,
            orientation,
        },
        ttl_ms,
    ));
    let grasp_id = allocate_id(next_id)?;
    goals.push(make_goal(
        grasp_id,
        SkillKind::GraspLayer,
        SkillParams::GraspLayer {
            stabilizer: roles.stabilizer,
            turner: roles.turner,
            face,
        },
        ttl_ms,
    ));
    let rotate_id = allocate_id(next_id)?;
    goals.push(make_goal(
        rotate_id,
        SkillKind::RotateLayer,
        SkillParams::RotateLayer {
            stabilizer: roles.stabilizer,
            turner: roles.turner,
            face,
            angle_deg: segment.angle_deg,
            orientation,
        },
        ttl_ms,
    ));
    Ok(())
}

fn cross(left: [i32; 3], right: [i32; 3]) -> [i32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solved() -> CubeOrientation {
        CubeOrientation {
            top: StickerColor::White,
            front: StickerColor::Green,
            right: StickerColor::Red,
        }
    }

    fn context(orientation: CubeOrientation) -> CompileContext {
        CompileContext::ready(orientation, 100)
    }

    #[test]
    fn all_six_faces_and_turn_counts_compile_without_changing_moves() {
        let compiler = CommandCompiler::default();
        for face in Face::ALL {
            for turns in 1..=3 {
                let cube_move = CubeMove { face, turns };
                let compiled = compiler
                    .compile(cube_move, &context(solved()))
                    .expect("default compiler must handle all faces");
                assert_eq!(compiled.cube_move, cube_move);
                assert_eq!(
                    compiled
                        .segments
                        .iter()
                        .map(|s| s.face)
                        .collect::<Vec<_>>(),
                    vec![face; usize::from(turns == 2) + 1]
                );
                assert_eq!(
                    compiled.goals.last().expect("verify").skill,
                    SkillKind::VerifyLayer
                );
            }
        }
    }

    #[test]
    fn half_turn_decomposes_into_two_same_direction_turns_with_regrasp() {
        let compiler = CommandCompiler::default();
        let compiled = compiler
            .compile(
                CubeMove {
                    face: Face::F,
                    turns: 2,
                },
                &context(solved()),
            )
            .expect("F2");
        assert_eq!(compiled.segments.len(), 2);
        assert!(
            compiled
                .segments
                .iter()
                .all(|segment| segment.angle_deg == -90)
        );
        let kinds: Vec<_> =
            compiled.goals.iter().map(|goal| goal.skill).collect();
        assert_eq!(
            kinds,
            vec![
                SkillKind::Stabilize,
                SkillKind::ApproachLayer,
                SkillKind::GraspLayer,
                SkillKind::RotateLayer,
                SkillKind::ReleaseLayer,
                SkillKind::ApproachLayer,
                SkillKind::GraspLayer,
                SkillKind::RotateLayer,
                SkillKind::ReleaseLayer,
                SkillKind::VerifyLayer,
            ]
        );
        assert!(matches!(
            compiled.goals.first().map(|goal| &goal.params),
            Some(SkillParams::Stabilize { face: Face::F, .. })
        ));
        assert!(matches!(
            compiled.goals.last().map(|goal| &goal.params),
            Some(SkillParams::VerifyLayer {
                expected_angle_deg: 180,
                ..
            })
        ));
    }

    #[test]
    fn clockwise_and_counterclockwise_signs_are_preserved() {
        let compiler = CommandCompiler::default();
        let clockwise = compiler
            .compile(
                CubeMove {
                    face: Face::R,
                    turns: 1,
                },
                &context(solved()),
            )
            .expect("R");
        let counter = compiler
            .compile(
                CubeMove {
                    face: Face::R,
                    turns: 3,
                },
                &context(solved()),
            )
            .expect("R'");
        assert_eq!(clockwise.segments[0].angle_deg, -90);
        assert_eq!(counter.segments[0].angle_deg, 90);
    }

    #[test]
    fn rotated_and_upside_down_orientations_map_canonical_faces() {
        let compiler = CommandCompiler::default();
        let upside_down = CubeOrientation {
            top: StickerColor::Yellow,
            front: StickerColor::Green,
            right: StickerColor::Orange,
        };
        let compiled = compiler
            .compile(
                CubeMove {
                    face: Face::D,
                    turns: 1,
                },
                &context(upside_down),
            )
            .expect("D is top in upside-down orientation");
        assert!(compiled.reorientation.is_none());
        assert_eq!(compiled.staged_orientation, upside_down);

        let rotated = CubeOrientation {
            top: StickerColor::Green,
            front: StickerColor::Orange,
            right: StickerColor::Yellow,
        };
        assert!(validate_orientation(rotated).is_ok());
        let compiled = compiler
            .compile(
                CubeMove {
                    face: Face::F,
                    turns: 3,
                },
                &context(rotated),
            )
            .expect("F is top");
        assert!(compiled.reorientation.is_none());
    }

    #[test]
    fn orientation_algebra_contains_exactly_twenty_four_valid_triads() {
        let mut orientations = Vec::new();
        for top in Face::ALL {
            for right in Face::ALL {
                let Some(front) = orientation_front(top, right) else {
                    continue;
                };
                let orientation = CubeOrientation {
                    top: top.solved_color(),
                    front: front.solved_color(),
                    right: right.solved_color(),
                };
                validate_orientation(orientation).expect("valid triad");
                for face in Face::ALL {
                    assert!(slot_of_face(orientation, face).is_some());
                }
                if !orientations.contains(&orientation) {
                    orientations.push(orientation);
                }
            }
        }
        assert_eq!(orientations.len(), 24);
    }

    #[test]
    fn unreachable_current_slot_inserts_one_reorientation() {
        let compiler = CommandCompiler::new(CompilerCapabilities {
            left: HandCapabilities::front_workspace(),
            right: HandCapabilities::front_workspace(),
            can_reorient: true,
        });
        let compiled = compiler
            .compile(
                CubeMove {
                    face: Face::B,
                    turns: 1,
                },
                &context(solved()),
            )
            .expect("reorient B to front");
        let plan = compiled.reorientation.expect("reorientation required");
        assert_eq!(plan.from, solved());
        assert_eq!(plan.to.front, StickerColor::Blue);
        assert_eq!(compiled.goals[0].skill, SkillKind::ReorientCube);
        assert_eq!(compiled.goals[0].id, plan.goal_id);
        assert_eq!(compiled.goals[1].skill, SkillKind::Stabilize);
    }

    #[test]
    fn unreachable_slot_without_reorientation_capability_is_rejected() {
        let compiler = CommandCompiler::new(CompilerCapabilities {
            left: HandCapabilities::front_workspace(),
            right: HandCapabilities::front_workspace(),
            can_reorient: false,
        });
        assert_eq!(
            compiler.compile(
                CubeMove {
                    face: Face::B,
                    turns: 1,
                },
                &context(solved())
            ),
            Err(CompilerError::ReorientationRequired {
                face: Face::B,
                slot: FaceSlot::Back,
            })
        );
    }

    #[test]
    fn role_assignment_swaps_when_preferred_turner_cannot_turn() {
        let mut capabilities = CompilerCapabilities::default();
        capabilities.right.can_turn = false;
        let compiler = CommandCompiler::new(capabilities);
        let compiled = compiler
            .compile(
                CubeMove {
                    face: Face::F,
                    turns: 1,
                },
                &context(solved()),
            )
            .expect("swap to left turner");
        assert_eq!(
            compiled.roles,
            HandRoles {
                turner: ArmSide::Left,
                stabilizer: ArmSide::Right,
            }
        );
        assert!(compiled.reorientation.is_none());
    }

    #[test]
    fn invalid_orientation_and_preconditions_have_typed_rejections() {
        let compiler = CommandCompiler::default();
        let move_ = CubeMove {
            face: Face::U,
            turns: 1,
        };
        let invalid = CubeOrientation {
            top: StickerColor::White,
            front: StickerColor::Green,
            right: StickerColor::Blue,
        };
        assert!(matches!(
            compiler.compile(move_, &context(invalid)),
            Err(CompilerError::InvalidOrientation { .. })
        ));

        let mut ctx = context(solved());
        ctx.robot_ready = false;
        assert_eq!(
            compiler.compile(move_, &ctx),
            Err(CompilerError::RobotFaulted)
        );
        ctx.robot_ready = true;
        ctx.hands_free = false;
        assert_eq!(
            compiler.compile(move_, &ctx),
            Err(CompilerError::HandsNotFree)
        );
        ctx.hands_free = true;
        ctx.cube_present = false;
        assert_eq!(
            compiler.compile(move_, &ctx),
            Err(CompilerError::CubeMissing)
        );
        ctx.cube_present = true;
        ctx.ttl_ms = 0;
        assert_eq!(
            compiler.compile(move_, &ctx),
            Err(CompilerError::InvalidTtl)
        );
    }

    #[test]
    fn unreachable_face_and_unsafe_capability_are_rejected() {
        let mut capabilities = CompilerCapabilities::default();
        capabilities.left.can_turn = false;
        capabilities.right.can_turn = false;
        let compiler = CommandCompiler::new(capabilities);
        assert!(matches!(
            compiler.compile(
                CubeMove {
                    face: Face::U,
                    turns: 1
                },
                &context(solved())
            ),
            Err(CompilerError::UnreachableFace { face: Face::U })
        ));

        let mut capabilities = CompilerCapabilities::default();
        capabilities.left.max_reach_m = f64::NAN;
        let compiler = CommandCompiler::new(capabilities);
        assert!(matches!(
            compiler.compile(
                CubeMove {
                    face: Face::U,
                    turns: 1
                },
                &context(solved())
            ),
            Err(CompilerError::UnsafeCapability(_))
        ));
    }

    #[test]
    fn batch_compilation_preserves_order_and_assigns_contiguous_ids() {
        let compiler = CommandCompiler::default();
        let moves = vec![
            CubeMove {
                face: Face::U,
                turns: 1,
            },
            CubeMove {
                face: Face::R,
                turns: 3,
            },
            CubeMove {
                face: Face::F,
                turns: 2,
            },
        ];
        let compiled = compiler
            .compile_moves(&moves, &context(solved()))
            .expect("batch");
        assert_eq!(
            compiled
                .iter()
                .map(|item| item.cube_move)
                .collect::<Vec<_>>(),
            moves
        );
        for pair in compiled.windows(2) {
            assert_eq!(pair[0].next_goal_id, pair[1].goals[0].id);
        }
    }

    #[test]
    fn batch_reorientation_updates_orientation_for_later_moves() {
        let compiler = CommandCompiler::new(CompilerCapabilities {
            left: HandCapabilities::front_workspace(),
            right: HandCapabilities::front_workspace(),
            can_reorient: true,
        });
        let moves = [
            CubeMove {
                face: Face::D,
                turns: 1,
            },
            CubeMove {
                face: Face::U,
                turns: 1,
            },
        ];
        let compiled = compiler
            .compile_moves(&moves, &context(solved()))
            .expect("reorienting batch");
        assert!(compiled[0].reorientation.is_some());
        assert_eq!(
            compiled[1].initial_orientation,
            compiled[0].staged_orientation
        );
        assert!(compiled[1].reorientation.is_some());
        assert_eq!(compiled[1].staged_orientation, solved());
    }

    #[test]
    fn unsafe_geometry_and_unreachable_stabilizer_are_rejected() {
        let mut capabilities = CompilerCapabilities::default();
        capabilities.left.max_reach_m = 0.1;
        assert!(matches!(
            CommandCompiler::new(capabilities).compile(
                CubeMove {
                    face: Face::F,
                    turns: 1,
                },
                &context(solved()),
            ),
            Err(CompilerError::UnsafeCapability(_))
        ));

        let mut capabilities = CompilerCapabilities::default();
        capabilities.right.min_clearance_m = 0.0;
        assert!(matches!(
            CommandCompiler::new(capabilities).compile(
                CubeMove {
                    face: Face::F,
                    turns: 1,
                },
                &context(solved()),
            ),
            Err(CompilerError::UnsafeCapability(_))
        ));

        let mut capabilities = CompilerCapabilities::default();
        capabilities.left.reachable_slots = [false; 6];
        assert!(matches!(
            CommandCompiler::new(capabilities).compile(
                CubeMove {
                    face: Face::F,
                    turns: 1,
                },
                &context(solved()),
            ),
            Err(CompilerError::UnreachableFace { face: Face::F })
        ));
    }
}
