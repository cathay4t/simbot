//! Authoritative safety filtering and latched safe-hold authority.

use thiserror::Error;

use crate::{
    config::ControlConfig,
    contracts::{PolicyAction, StopReason},
    state::StateSnapshot,
};

/// Static actuator and joint bound derived from the compiled plant model.
#[derive(Debug, Clone, PartialEq)]
pub struct PlantActuator {
    /// Actuator id in model order.
    pub actuator_id: usize,
    /// Actuator name.
    pub actuator_name: String,
    /// Controlled joint id.
    pub joint_id: usize,
    /// Controlled joint name.
    pub joint_name: String,
    /// Model joint position range (rad).
    pub joint_range_rad: [f64; 2],
    /// Model actuator control range.
    pub control_range: [f64; 2],
    /// Maximum permitted absolute actuator torque (N m).
    pub max_torque_nm: f64,
}

/// Compiled plant bounds used by [`SafetyLayer`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlantLimits {
    /// Actuators in model order.
    pub actuators: Vec<PlantActuator>,
}

impl PlantLimits {
    /// Validate that every bound in the plant description is finite.
    pub fn validate(&self) -> Result<(), SafetyFault> {
        if self.actuators.is_empty() {
            return Err(SafetyFault::InvalidPlant(
                "plant has no actuators".to_owned(),
            ));
        }
        for (index, actuator) in self.actuators.iter().enumerate() {
            if actuator.actuator_id != index {
                return Err(SafetyFault::InvalidPlant(format!(
                    "actuator {index} has non-sequential id {}",
                    actuator.actuator_id
                )));
            }
            if !range_is_valid(actuator.joint_range_rad) {
                return Err(SafetyFault::InvalidPlant(format!(
                    "actuator `{}` has invalid joint range {:?}",
                    actuator.actuator_name, actuator.joint_range_rad
                )));
            }
            if !range_is_valid(actuator.control_range) {
                return Err(SafetyFault::InvalidPlant(format!(
                    "actuator `{}` has invalid control range {:?}",
                    actuator.actuator_name, actuator.control_range
                )));
            }
            if !actuator.max_torque_nm.is_finite()
                || actuator.max_torque_nm <= 0.0
            {
                return Err(SafetyFault::InvalidPlant(format!(
                    "actuator `{}` has invalid torque bound {}",
                    actuator.actuator_name, actuator.max_torque_nm
                )));
            }
        }
        Ok(())
    }
}

/// Typed safety violation. Severe faults latch until explicit clearing.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum SafetyFault {
    /// The plant description itself is invalid.
    #[error("invalid plant limits: {0}")]
    InvalidPlant(String),
    /// Snapshot contains a non-finite value.
    #[error("state snapshot contains a non-finite value")]
    NonFiniteSnapshot,
    /// Snapshot age exceeded the watchdog limit.
    #[error("state snapshot is stale: {age_ms:.3} ms > {limit_ms:.3} ms")]
    SnapshotStale {
        /// Measured snapshot age.
        age_ms: f64,
        /// Configured timeout.
        limit_ms: f64,
    },
    /// A measured joint required for control is absent.
    #[error("measured state is missing joint `{0}`")]
    MissingMeasuredJoint(String),
    /// No policy action was supplied.
    #[error("policy action is missing")]
    MissingAction,
    /// Action vector length does not match the plant.
    #[error("{field} length {actual} does not match plant size {expected}")]
    LengthMismatch {
        /// Offending vector.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// A target or estimated torque is NaN/infinite.
    #[error("actuator `{actuator}` has non-finite {field}")]
    NonFiniteValue {
        /// Actuator name.
        actuator: String,
        /// Value kind.
        field: &'static str,
    },
    /// A control target lies outside the model's actuator range.
    #[error(
        "actuator `{actuator}` control {value:.6} outside [{min:.6}, {max:.6}]"
    )]
    ControlOutOfRange {
        /// Actuator name.
        actuator: String,
        /// Requested value.
        value: f64,
        /// Minimum allowed.
        min: f64,
        /// Maximum allowed.
        max: f64,
    },
    /// A desired joint target lies outside the model joint limits.
    #[error("joint `{joint}` target {value:.6} outside [{min:.6}, {max:.6}]")]
    JointTargetOutOfRange {
        /// Joint name.
        joint: String,
        /// Requested value.
        value: f64,
        /// Minimum allowed.
        min: f64,
        /// Maximum allowed.
        max: f64,
    },
    /// A measured joint position lies outside the model limits.
    #[error(
        "joint `{joint}` measured position {value:.6} outside [{min:.6}, \
         {max:.6}]"
    )]
    JointPositionOutOfRange {
        /// Joint name.
        joint: String,
        /// Measured position.
        value: f64,
        /// Minimum allowed.
        min: f64,
        /// Maximum allowed.
        max: f64,
    },
    /// Joint velocity exceeded the configured bound.
    #[error(
        "joint `{joint}` velocity {velocity_rad_s:.6} rad/s exceeds \
         {limit_rad_s:.6}"
    )]
    JointVelocityExceeded {
        /// Joint name.
        joint: String,
        /// Measured velocity.
        velocity_rad_s: f64,
        /// Configured limit.
        limit_rad_s: f64,
    },
    /// Estimated or measured actuator torque exceeded the configured bound.
    #[error(
        "actuator `{actuator}` torque {torque_nm:.6} N m exceeds \
         {limit_nm:.6} N m"
    )]
    TorqueExceeded {
        /// Actuator name.
        actuator: String,
        /// Requested or measured torque.
        torque_nm: f64,
        /// Configured limit.
        limit_nm: f64,
    },
    /// Consecutive action delta exceeded the rate limit.
    #[error(
        "actuator `{actuator}` action rate {rate_rad_s:.6} rad/s exceeds \
         {limit_rad_s:.6}"
    )]
    ActionRateExceeded {
        /// Actuator name.
        actuator: String,
        /// Implied action rate.
        rate_rad_s: f64,
        /// Configured limit.
        limit_rad_s: f64,
    },
    /// Contact force exceeded the configured bound.
    #[error("contact force {force_n:.3} N exceeds {limit_n:.3} N")]
    ContactForceExceeded {
        /// Measured maximum force.
        force_n: f64,
        /// Configured limit.
        limit_n: f64,
    },
    /// Contact penetration exceeded the configured bound.
    #[error("contact penetration {penetration_m:.6} m exceeds {limit_m:.6} m")]
    PenetrationExceeded {
        /// Measured maximum penetration.
        penetration_m: f64,
        /// Configured limit.
        limit_m: f64,
    },
    /// Cube fell below the configured support/drop threshold.
    #[error("cube dropped to height {height_m:.6} m < {limit_m:.6} m")]
    CubeDrop {
        /// Measured cube-center height.
        height_m: f64,
        /// Configured minimum.
        limit_m: f64,
    },
    /// Cube speed exceeded the configured bound.
    #[error("cube speed {speed_m_s:.3} m/s exceeds {limit_m_s:.3} m/s")]
    CubeVelocityExceeded {
        /// Measured linear/angular speed.
        speed_m_s: f64,
        /// Configured limit.
        limit_m_s: f64,
    },
    /// The Skill Layer reported no measured progress within its watchdog.
    #[error(
        "skill {skill_id} stalled for {stalled_ms:.1} ms (limit \
         {limit_ms:.1} ms)"
    )]
    SkillStalled {
        /// Active skill id.
        skill_id: u64,
        /// Time without progress.
        stalled_ms: f64,
        /// Configured limit.
        limit_ms: f64,
    },
    /// The active policy failed to produce a bounded action.
    #[error("policy failed: {0}")]
    PolicyError(String),
}

/// Safety decision applied by the sole control writer.
#[derive(Debug, Clone, PartialEq)]
pub struct SafetyDecision {
    /// Controls that may be written this tick.
    pub controls: Vec<f64>,
    /// True when the decision is a safe hold overrides the requested action.
    pub safe_hold: bool,
    /// Current/latched faults, never silently suppressed.
    pub faults: Vec<SafetyFault>,
    /// Latched stop reason with highest priority, when present.
    pub stop_reason: Option<StopReason>,
}

impl SafetyDecision {
    /// True when the requested controls passed without override.
    pub fn accepted(&self) -> bool {
        !self.safe_hold && self.stop_reason.is_none()
    }
}

/// Authoritative safety guard for one control loop.
#[derive(Debug, Clone)]
pub struct SafetyLayer {
    config: ControlConfig,
    latched_faults: Vec<SafetyFault>,
    stop_reason: Option<StopReason>,
    last_controls: Option<Vec<f64>>,
    last_safe_controls: Option<Vec<f64>>,
}

impl SafetyLayer {
    /// Construct a safety layer from validated control configuration.
    pub fn new(config: ControlConfig) -> Self {
        Self {
            config,
            latched_faults: Vec::new(),
            stop_reason: None,
            last_controls: None,
            last_safe_controls: None,
        }
    }

    /// True after any severe fault or stop until explicitly cleared.
    pub fn is_latched(&self) -> bool {
        !self.latched_faults.is_empty() || self.stop_reason.is_some()
    }

    /// Currently latched faults.
    pub fn latched_faults(&self) -> &[SafetyFault] {
        &self.latched_faults
    }

    /// Current stop reason.
    pub fn stop_reason(&self) -> Option<&StopReason> {
        self.stop_reason.as_ref()
    }

    /// Latch stop priority. No policy or task call can clear or override it.
    pub fn request_stop(&mut self, reason: StopReason) -> bool {
        if self.stop_reason.is_some() {
            return false;
        }
        self.stop_reason = Some(reason);
        true
    }

    /// Explicitly clear stop/fault latch after servicing the cause.
    pub fn clear_faults(&mut self) {
        self.latched_faults.clear();
        self.stop_reason = None;
        // Re-anchor rate checks to the measured pose on the first post-clear
        // action; the previous accepted target may predate a safe hold.
        self.last_controls = None;
    }

    /// Latch a stalled-skill watchdog fault.
    pub fn report_skill_stall(
        &mut self,
        skill_id: u64,
        stalled_ms: f64,
    ) -> SafetyFault {
        let fault = SafetyFault::SkillStalled {
            skill_id,
            stalled_ms,
            limit_ms: self.config.safety.max_skill_stall_ms,
        };
        self.latch(fault.clone());
        fault
    }

    /// Latch an externally detected severe fault before the next write.
    pub fn latch_fault(&mut self, fault: SafetyFault) {
        self.latch(fault);
    }

    /// Validate one requested action and produce authoritative controls.
    pub fn evaluate(
        &mut self,
        snapshot: &StateSnapshot,
        action: Option<&PolicyAction>,
        snapshot_age_ms: f64,
        dt_s: f64,
        safe_home_controls: &[f64],
        plant: &PlantLimits,
    ) -> SafetyDecision {
        let mut faults = Vec::new();
        if let Err(fault) = plant.validate() {
            faults.push(fault);
        }

        if let Some(reason) = self.stop_reason.clone() {
            let snapshot_usable = snapshot_is_finite(snapshot, snapshot_age_ms);
            let controls = self.safe_hold_controls(
                snapshot,
                plant,
                safe_home_controls,
                !snapshot_usable,
            );
            return SafetyDecision {
                controls,
                safe_hold: true,
                faults: self.latched_faults.clone(),
                stop_reason: Some(reason),
            };
        }

        self.check_snapshot(snapshot, snapshot_age_ms, &mut faults);
        self.check_measured_plant(snapshot, plant, &mut faults);
        if self.latched_faults.is_empty()
            && !snapshot_is_finite(snapshot, snapshot_age_ms)
        {
            // Snapshot faults are evaluated using the finite flag even if
            // later action checks are meaningful; keep all violations visible.
            if faults.is_empty() {
                faults.push(SafetyFault::NonFiniteSnapshot);
            }
        }

        match action {
            Some(action) => {
                self.check_action(snapshot, action, dt_s, plant, &mut faults);
            }
            None => faults.push(SafetyFault::MissingAction),
        }

        for fault in &faults {
            self.latch(fault.clone());
        }
        if !self.latched_faults.is_empty() || !faults.is_empty() {
            let snapshot_usable = snapshot_is_finite(snapshot, snapshot_age_ms)
                && faults.iter().all(|fault| {
                    !matches!(
                        fault,
                        SafetyFault::NonFiniteSnapshot
                            | SafetyFault::SnapshotStale { .. }
                    )
                });
            let controls = self.safe_hold_controls(
                snapshot,
                plant,
                safe_home_controls,
                !snapshot_usable,
            );
            return SafetyDecision {
                controls,
                safe_hold: true,
                faults: self.latched_faults.clone(),
                stop_reason: None,
            };
        }

        let action = action.expect("missing action was rejected");
        self.last_controls = Some(action.controls.clone());
        self.last_safe_controls = Some(action.controls.clone());
        SafetyDecision {
            controls: action.controls.clone(),
            safe_hold: false,
            faults: Vec::new(),
            stop_reason: None,
        }
    }

    /// Inspect a post-step snapshot without producing controls.
    ///
    /// The control loop uses this to detect a fault created by the ten physics
    /// substeps and then execute an explicit emergency safe-hold tick.
    pub fn inspect_state(
        &self,
        snapshot: &StateSnapshot,
        snapshot_age_ms: f64,
        plant: &PlantLimits,
    ) -> Vec<SafetyFault> {
        let mut faults = Vec::new();
        if let Err(fault) = plant.validate() {
            faults.push(fault);
        }
        self.check_snapshot(snapshot, snapshot_age_ms, &mut faults);
        self.check_measured_plant(snapshot, plant, &mut faults);
        faults
    }

    fn latch(&mut self, fault: SafetyFault) {
        if !self.latched_faults.contains(&fault) {
            self.latched_faults.push(fault);
        }
    }

    fn check_snapshot(
        &self,
        snapshot: &StateSnapshot,
        snapshot_age_ms: f64,
        faults: &mut Vec<SafetyFault>,
    ) {
        if (!snapshot.finite || !snapshot_is_finite(snapshot, snapshot_age_ms))
            && !faults
                .iter()
                .any(|fault| matches!(fault, SafetyFault::NonFiniteSnapshot))
        {
            faults.push(SafetyFault::NonFiniteSnapshot);
        }
        if !snapshot_age_ms.is_finite() || snapshot_age_ms < 0.0 {
            if !faults
                .iter()
                .any(|fault| matches!(fault, SafetyFault::NonFiniteSnapshot))
            {
                faults.push(SafetyFault::NonFiniteSnapshot);
            }
        } else if snapshot_age_ms > self.config.safety.state_timeout_ms {
            faults.push(SafetyFault::SnapshotStale {
                age_ms: snapshot_age_ms,
                limit_ms: self.config.safety.state_timeout_ms,
            });
        }
        if snapshot.max_contact_force_n > self.config.safety.max_contact_force_n
            || !snapshot.max_contact_force_n.is_finite()
        {
            faults.push(SafetyFault::ContactForceExceeded {
                force_n: snapshot.max_contact_force_n,
                limit_n: self.config.safety.max_contact_force_n,
            });
        }
        if snapshot.max_penetration_m > self.config.safety.max_penetration_m
            || !snapshot.max_penetration_m.is_finite()
        {
            faults.push(SafetyFault::PenetrationExceeded {
                penetration_m: snapshot.max_penetration_m,
                limit_m: self.config.safety.max_penetration_m,
            });
        }
        let height = snapshot.cube.position_m[2];
        if height < self.config.safety.min_cube_height_m || !height.is_finite()
        {
            faults.push(SafetyFault::CubeDrop {
                height_m: height,
                limit_m: self.config.safety.min_cube_height_m,
            });
        }
        let speed = snapshot.cube_speed_m_s();
        if speed > self.config.safety.max_cube_speed_m_s || !speed.is_finite() {
            faults.push(SafetyFault::CubeVelocityExceeded {
                speed_m_s: speed,
                limit_m_s: self.config.safety.max_cube_speed_m_s,
            });
        }
        if let Some(robot) = &snapshot.robot {
            for joint in &robot.joints {
                if joint.velocity_rad_s.abs()
                    > self.config.limits.max_joint_velocity_rad_s
                {
                    faults.push(SafetyFault::JointVelocityExceeded {
                        joint: joint.name.clone(),
                        velocity_rad_s: joint.velocity_rad_s,
                        limit_rad_s: self
                            .config
                            .limits
                            .max_joint_velocity_rad_s,
                    });
                }
            }
        }
    }

    fn check_action(
        &self,
        snapshot: &StateSnapshot,
        action: &PolicyAction,
        dt_s: f64,
        plant: &PlantLimits,
        faults: &mut Vec<SafetyFault>,
    ) {
        let expected = plant.actuators.len();
        for (field, actual) in [
            ("controls", action.controls.len()),
            (
                "desired_joint_positions_rad",
                action.desired_joint_positions_rad.len(),
            ),
            ("estimated_torques_nm", action.estimated_torques_nm.len()),
        ] {
            if actual != expected {
                faults.push(SafetyFault::LengthMismatch {
                    field,
                    expected,
                    actual,
                });
            }
        }
        if faults
            .iter()
            .any(|fault| matches!(fault, SafetyFault::LengthMismatch { .. }))
        {
            return;
        }

        let measured_by_joint: std::collections::HashMap<&str, f64> = snapshot
            .robot
            .as_ref()
            .map(|robot| {
                robot
                    .joints
                    .iter()
                    .map(|joint| (joint.name.as_str(), joint.position_rad))
                    .collect()
            })
            .unwrap_or_default();

        for (index, actuator) in plant.actuators.iter().enumerate() {
            let control = action.controls[index];
            if !control.is_finite() {
                faults.push(SafetyFault::NonFiniteValue {
                    actuator: actuator.actuator_name.clone(),
                    field: "control",
                });
            } else if control < actuator.control_range[0]
                || control > actuator.control_range[1]
            {
                faults.push(SafetyFault::ControlOutOfRange {
                    actuator: actuator.actuator_name.clone(),
                    value: control,
                    min: actuator.control_range[0],
                    max: actuator.control_range[1],
                });
            }

            let joint_target = action.desired_joint_positions_rad[index];
            if !joint_target.is_finite() {
                faults.push(SafetyFault::NonFiniteValue {
                    actuator: actuator.actuator_name.clone(),
                    field: "joint target",
                });
            } else if joint_target < actuator.joint_range_rad[0]
                || joint_target > actuator.joint_range_rad[1]
            {
                faults.push(SafetyFault::JointTargetOutOfRange {
                    joint: actuator.joint_name.clone(),
                    value: joint_target,
                    min: actuator.joint_range_rad[0],
                    max: actuator.joint_range_rad[1],
                });
            }
            let torque = action.estimated_torques_nm[index];
            let limit = actuator
                .max_torque_nm
                .min(self.config.limits.max_actuator_torque_nm);
            if !torque.is_finite() {
                faults.push(SafetyFault::NonFiniteValue {
                    actuator: actuator.actuator_name.clone(),
                    field: "estimated torque",
                });
            } else if torque.abs() > limit {
                faults.push(SafetyFault::TorqueExceeded {
                    actuator: actuator.actuator_name.clone(),
                    torque_nm: torque,
                    limit_nm: limit,
                });
            }

            if dt_s.is_finite() && dt_s > 0.0 {
                let previous = self
                    .last_controls
                    .as_ref()
                    .and_then(|controls| controls.get(index))
                    .copied()
                    .or_else(|| {
                        measured_by_joint
                            .get(actuator.joint_name.as_str())
                            .copied()
                    });
                if let Some(previous) = previous {
                    let rate = (control - previous).abs() / dt_s;
                    if rate
                        > self.config.limits.max_action_rate_rad_s
                            + FLOATING_POINT_TOLERANCE
                    {
                        faults.push(SafetyFault::ActionRateExceeded {
                            actuator: actuator.actuator_name.clone(),
                            rate_rad_s: rate,
                            limit_rad_s: self
                                .config
                                .limits
                                .max_action_rate_rad_s,
                        });
                    }
                }
            } else {
                faults.push(SafetyFault::NonFiniteValue {
                    actuator: actuator.actuator_name.clone(),
                    field: "control dt",
                });
            }
        }
    }

    fn check_measured_plant(
        &self,
        snapshot: &StateSnapshot,
        plant: &PlantLimits,
        faults: &mut Vec<SafetyFault>,
    ) {
        let measured_by_joint: std::collections::HashMap<&str, f64> = snapshot
            .robot
            .as_ref()
            .map(|robot| {
                robot
                    .joints
                    .iter()
                    .map(|joint| (joint.name.as_str(), joint.position_rad))
                    .collect()
            })
            .unwrap_or_default();
        for actuator in &plant.actuators {
            let Some(&measured) =
                measured_by_joint.get(actuator.joint_name.as_str())
            else {
                faults.push(SafetyFault::MissingMeasuredJoint(
                    actuator.joint_name.clone(),
                ));
                continue;
            };
            if measured
                < actuator.joint_range_rad[0] - MEASURED_JOINT_TOLERANCE_RAD
                || measured
                    > actuator.joint_range_rad[1] + MEASURED_JOINT_TOLERANCE_RAD
            {
                faults.push(SafetyFault::JointPositionOutOfRange {
                    joint: actuator.joint_name.clone(),
                    value: measured,
                    min: actuator.joint_range_rad[0],
                    max: actuator.joint_range_rad[1],
                });
            }
        }
        for measured in &snapshot.actuator_forces {
            let limit = plant
                .actuators
                .get(measured.actuator_id)
                .map(|actuator| {
                    actuator
                        .max_torque_nm
                        .min(self.config.limits.max_actuator_torque_nm)
                })
                .unwrap_or(self.config.limits.max_actuator_torque_nm);
            if measured.force_nm.abs() > limit {
                faults.push(SafetyFault::TorqueExceeded {
                    actuator: measured.name.clone(),
                    torque_nm: measured.force_nm,
                    limit_nm: limit,
                });
            }
        }
    }

    fn safe_hold_controls(
        &self,
        snapshot: &StateSnapshot,
        plant: &PlantLimits,
        safe_home_controls: &[f64],
        prefer_last_safe: bool,
    ) -> Vec<f64> {
        if prefer_last_safe {
            if let Some(controls) = &self.last_safe_controls
                && controls.len() == plant.actuators.len()
                && controls.iter().all(|value| value.is_finite())
            {
                return controls.clone();
            }
            return plant
                .actuators
                .iter()
                .enumerate()
                .map(|(index, actuator)| {
                    safe_home_controls
                        .get(index)
                        .copied()
                        .filter(|value| value.is_finite())
                        .unwrap_or(0.0)
                        .clamp(
                            actuator.control_range[0],
                            actuator.control_range[1],
                        )
                })
                .collect();
        }
        let measured: std::collections::HashMap<&str, f64> = snapshot
            .robot
            .as_ref()
            .map(|robot| {
                robot
                    .joints
                    .iter()
                    .filter(|joint| joint.position_rad.is_finite())
                    .map(|joint| (joint.name.as_str(), joint.position_rad))
                    .collect()
            })
            .unwrap_or_default();
        plant
            .actuators
            .iter()
            .enumerate()
            .map(|(index, actuator)| {
                if let Some(&position) =
                    measured.get(actuator.joint_name.as_str())
                {
                    position.clamp(
                        actuator.control_range[0],
                        actuator.control_range[1],
                    )
                } else {
                    safe_home_controls
                        .get(index)
                        .copied()
                        .filter(|value| value.is_finite())
                        .unwrap_or(0.0)
                        .clamp(
                            actuator.control_range[0],
                            actuator.control_range[1],
                        )
                }
            })
            .collect()
    }
}

fn range_is_valid(range: [f64; 2]) -> bool {
    range[0].is_finite() && range[1].is_finite() && range[0] < range[1]
}

/// Numerical tolerance for limits computed from a discrete rate step.
const FLOATING_POINT_TOLERANCE: f64 = 1.0e-9;
/// Soft joint limits can settle a few micrometres/radians beyond the model
/// bound; matches the documented M2 measured-state tolerance.
const MEASURED_JOINT_TOLERANCE_RAD: f64 = 1.0e-4;

fn snapshot_is_finite(snapshot: &StateSnapshot, age_ms: f64) -> bool {
    snapshot.finite
        && age_ms.is_finite()
        && snapshot.sim_time.is_finite()
        && snapshot
            .cube
            .position_m
            .iter()
            .all(|value| value.is_finite())
        && snapshot
            .cube
            .orientation_quat
            .iter()
            .all(|value| value.is_finite())
        && snapshot
            .cube
            .linear_velocity_m_s
            .iter()
            .all(|value| value.is_finite())
        && snapshot
            .cube
            .angular_velocity_rad_s
            .iter()
            .all(|value| value.is_finite())
        && snapshot
            .cube
            .hinge_angles
            .iter()
            .all(|hinge| hinge.angle_rad.is_finite())
        && snapshot.max_contact_force_n.is_finite()
        && snapshot.max_penetration_m.is_finite()
        && snapshot.end_effectors.iter().all(|end_effector| {
            end_effector.as_ref().is_none_or(|state| {
                state.position_m.iter().all(|value| value.is_finite())
                    && state.palm_normal.iter().all(|value| value.is_finite())
                    && state
                        .finger_direction
                        .iter()
                        .all(|value| value.is_finite())
                    && state
                        .palm_rotation
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite())
            })
        })
        && snapshot.robot.as_ref().is_none_or(|robot| {
            robot.joints.iter().all(|joint| {
                joint.position_rad.is_finite()
                    && joint.velocity_rad_s.is_finite()
            }) && robot
                .gravity_bias_torques_nm
                .iter()
                .all(|torque| torque.torque_nm.is_finite())
        })
        && snapshot
            .actuator_forces
            .iter()
            .all(|actuator| actuator.force_nm.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{
        ActuatorForceState, ContactSummary, CubeState, JointState, RobotState,
    };

    fn config() -> ControlConfig {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configs");
        crate::config::ConfigBundle::load_from_dir(&path)
            .expect("configs")
            .control
    }

    fn plant() -> PlantLimits {
        PlantLimits {
            actuators: vec![
                PlantActuator {
                    actuator_id: 0,
                    actuator_name: "left_arm".to_owned(),
                    joint_id: 0,
                    joint_name: "left_arm".to_owned(),
                    joint_range_rad: [-2.0, 2.0],
                    control_range: [-2.0, 2.0],
                    max_torque_nm: 60.0,
                },
                PlantActuator {
                    actuator_id: 1,
                    actuator_name: "right_arm".to_owned(),
                    joint_id: 1,
                    joint_name: "right_arm".to_owned(),
                    joint_range_rad: [-2.0, 2.0],
                    control_range: [-2.0, 2.0],
                    max_torque_nm: 60.0,
                },
            ],
        }
    }

    fn snapshot() -> StateSnapshot {
        StateSnapshot {
            sequence: 1,
            sim_time: 0.02,
            cube: CubeState {
                body_id: 1,
                position_m: [0.0, -0.12, 0.0285],
                orientation_quat: [1.0, 0.0, 0.0, 0.0],
                linear_velocity_m_s: [0.0; 3],
                angular_velocity_rad_s: [0.0; 3],
                hinge_angles: Vec::new(),
            },
            robot: Some(RobotState {
                joints: vec![
                    JointState {
                        joint_id: 0,
                        name: "left_arm".to_owned(),
                        position_rad: 0.2,
                        velocity_rad_s: 0.0,
                    },
                    JointState {
                        joint_id: 1,
                        name: "right_arm".to_owned(),
                        position_rad: 0.2,
                        velocity_rad_s: 0.0,
                    },
                ],
                neck_pan_rad: None,
                neck_tilt_rad: None,
                gravity_bias_torques_nm: Vec::new(),
            }),
            end_effectors: [None, None],
            actuator_forces: vec![
                ActuatorForceState {
                    actuator_id: 0,
                    name: "left_arm".to_owned(),
                    force_nm: 0.0,
                },
                ActuatorForceState {
                    actuator_id: 1,
                    name: "right_arm".to_owned(),
                    force_nm: 0.0,
                },
            ],
            contacts: vec![ContactSummary {
                body1: Some("core".to_owned()),
                body2: Some("table".to_owned()),
                geom1: None,
                geom2: None,
                dist_m: 0.0,
                pos_m: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                normal_force_n: 1.0,
                total_force_n: 1.0,
            }],
            total_contacts: 1,
            active_contacts: 1,
            max_penetration_m: 0.0,
            max_contact_force_n: 1.0,
            finite: true,
        }
    }

    fn action(control: f64) -> PolicyAction {
        PolicyAction {
            controls: vec![control, control],
            desired_joint_positions_rad: vec![control, control],
            estimated_torques_nm: vec![0.0, 0.0],
        }
    }

    fn clean_guard() -> SafetyLayer {
        SafetyLayer::new(config())
    }

    #[test]
    fn valid_action_passes_and_updates_last_safe_controls() {
        let state = snapshot();
        let mut guard = clean_guard();
        let decision = guard.evaluate(
            &state,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(decision.accepted());
        assert_eq!(decision.controls, vec![0.2, 0.2]);
    }

    #[test]
    fn injected_nan_out_of_range_and_rate_faults_hold_same_tick() {
        let state = snapshot();
        let mut guard = clean_guard();
        let mut bad = action(0.2);
        bad.controls[0] = f64::NAN;
        let nan_decision = guard.evaluate(
            &state,
            Some(&bad),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(nan_decision.safe_hold);
        assert!(matches!(
            nan_decision.faults[0],
            SafetyFault::NonFiniteValue { .. }
        ));

        let mut range_guard = clean_guard();
        let range_decision = range_guard.evaluate(
            &state,
            Some(&action(4.0)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(range_decision.safe_hold);
        assert!(range_decision.faults.iter().any(|fault| matches!(
            fault,
            SafetyFault::ControlOutOfRange { .. }
        )));

        let mut rate_guard = clean_guard();
        let rate_decision = rate_guard.evaluate(
            &state,
            Some(&action(1.0)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(rate_decision.safe_hold);
        assert!(rate_decision.faults.iter().any(|fault| matches!(
            fault,
            SafetyFault::ActionRateExceeded { .. }
        )));
    }

    #[test]
    fn joint_target_torque_velocity_and_measured_position_limits_are_explicit()
    {
        let state = snapshot();

        let mut guard = clean_guard();
        let mut bad_target = action(0.2);
        bad_target.desired_joint_positions_rad[0] = 3.0;
        let target_decision = guard.evaluate(
            &state,
            Some(&bad_target),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(target_decision.faults.iter().any(|fault| matches!(
            fault,
            SafetyFault::JointTargetOutOfRange { .. }
        )));

        let mut guard = clean_guard();
        let mut high_torque = action(0.2);
        high_torque.estimated_torques_nm[0] = 70.0;
        let torque_decision = guard.evaluate(
            &state,
            Some(&high_torque),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(
            torque_decision.faults.iter().any(|fault| matches!(
                fault,
                SafetyFault::TorqueExceeded { .. }
            ))
        );

        let mut fast = snapshot();
        fast.robot.as_mut().expect("robot").joints[0].velocity_rad_s = 3.0;
        let mut guard = clean_guard();
        let velocity_decision = guard.evaluate(
            &fast,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(velocity_decision.faults.iter().any(|fault| {
            matches!(fault, SafetyFault::JointVelocityExceeded { .. })
        }));

        let mut outside = snapshot();
        outside.robot.as_mut().expect("robot").joints[0].position_rad = 2.1;
        let mut guard = clean_guard();
        let position_decision = guard.evaluate(
            &outside,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(position_decision.faults.iter().any(|fault| {
            matches!(fault, SafetyFault::JointPositionOutOfRange { .. })
        }));
    }

    #[test]
    fn stale_drop_velocity_force_and_penetration_faults_latch() {
        for mutate in [
            |state: &mut StateSnapshot| {
                state.cube.position_m[2] = 0.001;
            },
            |state: &mut StateSnapshot| {
                state.cube.linear_velocity_m_s[0] = 1.0;
            },
            |state: &mut StateSnapshot| {
                state.max_contact_force_n = 100.0;
            },
            |state: &mut StateSnapshot| {
                state.max_penetration_m = 0.02;
            },
        ] {
            let mut state = snapshot();
            mutate(&mut state);
            let mut guard = clean_guard();
            let decision = guard.evaluate(
                &state,
                Some(&action(0.2)),
                0.0,
                0.02,
                &[0.0, 0.0],
                &plant(),
            );
            assert!(decision.safe_hold);
            assert!(!decision.faults.is_empty());
        }

        let state = snapshot();
        let mut guard = clean_guard();
        let stale = guard.evaluate(
            &state,
            Some(&action(0.2)),
            150.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(stale.safe_hold);
        assert!(matches!(stale.faults[0], SafetyFault::SnapshotStale { .. }));
    }

    #[test]
    fn stop_has_priority_and_latched_fault_refuses_motion_until_clear() {
        let state = snapshot();
        let mut guard = clean_guard();
        assert!(guard.request_stop(StopReason::User));
        assert!(!guard.request_stop(StopReason::PlannerTimeout));
        let stopped = guard.evaluate(
            &state,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert_eq!(stopped.stop_reason, Some(StopReason::User));
        assert!(stopped.safe_hold);
        assert_eq!(stopped.controls, vec![0.2, 0.2]);
        guard.clear_faults();
        let cleared = guard.evaluate(
            &state,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(cleared.accepted());

        let mut bad = snapshot();
        bad.max_contact_force_n = 100.0;
        let faulted = guard.evaluate(
            &bad,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(faulted.safe_hold);
        let still_faulted = guard.evaluate(
            &state,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(still_faulted.safe_hold);
        assert!(!still_faulted.faults.is_empty());
    }

    #[test]
    fn length_mismatch_is_reported_and_nonfinite_snapshot_uses_home_hold() {
        let state = snapshot();
        let mut guard = clean_guard();
        let mut bad = action(0.2);
        bad.controls.pop();
        let mismatch = guard.evaluate(
            &state,
            Some(&bad),
            0.0,
            0.02,
            &[0.1, -0.1],
            &plant(),
        );
        assert!(
            mismatch.faults.iter().any(|fault| matches!(
                fault,
                SafetyFault::LengthMismatch { .. }
            ))
        );

        let mut nonfinite = snapshot();
        nonfinite.finite = false;
        let controls = vec![f64::NAN; 2];
        let mut fresh = clean_guard();
        let held = fresh.evaluate(
            &nonfinite,
            Some(&action(0.2)),
            0.0,
            0.02,
            &controls,
            &plant(),
        );
        assert!(held.safe_hold);
        assert_eq!(held.controls, vec![0.0, 0.0]);

        let mut missing_robot = snapshot();
        missing_robot.robot = None;
        let mut guard = clean_guard();
        let missing = guard.evaluate(
            &missing_robot,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(missing.safe_hold);
        assert!(missing.faults.iter().any(|fault| matches!(
            fault,
            SafetyFault::MissingMeasuredJoint(_)
        )));
    }

    #[test]
    fn stale_snapshot_holds_last_safe_controls_instead_of_stale_targets() {
        let state = snapshot();
        let mut guard = clean_guard();
        let initial = guard.evaluate(
            &state,
            Some(&action(0.2)),
            0.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(initial.accepted());

        let stale = guard.evaluate(
            &state,
            Some(&action(0.24)),
            150.0,
            0.02,
            &[0.0, 0.0],
            &plant(),
        );
        assert!(stale.safe_hold);
        assert_eq!(stale.controls, vec![0.2, 0.2]);
        assert!(
            stale.faults.iter().any(|fault| matches!(
                fault,
                SafetyFault::SnapshotStale { .. }
            ))
        );
    }
}
