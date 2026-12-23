//! Typed configuration skeletons for simbot.
//!
//! M0 shipped the four config files and validated their structure. M4
//! calibrates and validates the control gains, safety thresholds, and trusted
//! skill capability manifest used by the runtime control layers.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use thiserror::Error;

use crate::contracts::SkillKind;

/// The four configuration files expected in the config directory.
pub const CONFIG_FILES: [&str; 4] = [
    "simbot.toml",
    "control.toml",
    "skills.toml",
    "deepseek.toml",
];

/// All configuration files loaded and validated together.
#[derive(Debug, Clone)]
pub struct ConfigBundle {
    /// Runtime and viewer settings from `simbot.toml`.
    pub simbot: SimbotConfig,
    /// Control and safety settings from `control.toml`.
    pub control: ControlConfig,
    /// Skill manifest from `skills.toml`.
    pub skills: SkillsConfig,
    /// DeepSeek client and budget settings from `deepseek.toml`.
    pub deepseek: DeepSeekConfig,
}

/// Configuration loading or validation failure.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// A config file could not be read.
    #[error("failed to read config file {path}: {source}")]
    Read {
        /// Path that failed to read.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A config file was not valid TOML or did not match its schema.
    #[error("failed to parse config file {path}: {source}")]
    Parse {
        /// Path that failed to parse.
        path: PathBuf,
        /// Underlying TOML error.
        #[source]
        source: toml::de::Error,
    },
    /// A config file parsed but violated an invariant.
    #[error("invalid config file {path}: {message}")]
    Validation {
        /// Path of the invalid config file.
        path: PathBuf,
        /// Validation failure description.
        message: String,
    },
}

impl ConfigBundle {
    /// Load and validate all four config files from `directory`.
    pub fn load_from_dir(directory: &Path) -> Result<Self, ConfigError> {
        let simbot_path = directory.join(CONFIG_FILES[0]);
        let control_path = directory.join(CONFIG_FILES[1]);
        let skills_path = directory.join(CONFIG_FILES[2]);
        let deepseek_path = directory.join(CONFIG_FILES[3]);

        let bundle = Self {
            simbot: load_toml(&simbot_path)?,
            control: load_toml(&control_path)?,
            skills: load_toml(&skills_path)?,
            deepseek: load_toml(&deepseek_path)?,
        };
        bundle.validate(directory)?;
        Ok(bundle)
    }

    fn validate(&self, directory: &Path) -> Result<(), ConfigError> {
        validate_simbot(&self.simbot, &directory.join(CONFIG_FILES[0]))?;
        validate_control(&self.control, &directory.join(CONFIG_FILES[1]))?;
        validate_skills(&self.skills, &directory.join(CONFIG_FILES[2]))?;
        validate_deepseek(&self.deepseek, &directory.join(CONFIG_FILES[3]))?;
        Ok(())
    }
}

fn load_toml<T>(path: &Path) -> Result<T, ConfigError>
where
    T: for<'de> Deserialize<'de>,
{
    let contents =
        fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
    toml::from_str(&contents).map_err(|source| ConfigError::Parse {
        path: path.to_path_buf(),
        source,
    })
}

fn validation_error(path: &Path, message: impl Into<String>) -> ConfigError {
    ConfigError::Validation {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

fn require_positive_finite(
    value: f64,
    path: &Path,
    field: &str,
) -> Result<(), ConfigError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(validation_error(
            path,
            format!("{field} must be a finite number greater than zero"),
        ))
    }
}

fn require_nonnegative_finite(
    value: f64,
    path: &Path,
    field: &str,
) -> Result<(), ConfigError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(validation_error(
            path,
            format!(
                "{field} must be a finite number greater than or equal to zero"
            ),
        ))
    }
}

/// Runtime and viewer configuration from `simbot.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimbotConfig {
    /// Simulation loop settings.
    pub simulation: SimulationConfig,
    /// Optional desktop viewer settings.
    pub viewer: ViewerConfig,
}

/// Simulation scene and timing settings.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationConfig {
    /// Path to the runtime scene. Assets arrive in later milestones.
    pub scene: String,
    /// Deterministic simulation seed.
    pub seed: u64,
    /// Physics rate in hertz.
    pub physics_hz: u32,
    /// Control rate in hertz.
    pub control_hz: u32,
    /// Physics substeps per control tick.
    pub physics_substeps: u32,
    /// Run without opening a viewer window.
    pub headless: bool,
}

/// Viewer settings.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewerConfig {
    /// Whether the optional viewer should be enabled.
    pub enabled: bool,
    /// Target viewer frame rate.
    pub target_fps: u32,
}

/// Control and safety configuration from `control.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlConfig {
    /// Controller gains.
    pub gains: ControlGains,
    /// Actuator and motion limits.
    pub limits: ControlLimits,
    /// Safety watchdog and contact thresholds.
    pub safety: SafetyConfig,
}

/// Controller gain placeholders.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlGains {
    /// Joint proportional gain.
    pub joint_kp: f64,
    /// Joint derivative gain.
    pub joint_kd: f64,
    /// Task-space impedance stiffness.
    pub impedance_stiffness: f64,
    /// Task-space impedance damping.
    pub impedance_damping: f64,
}

/// Actuator and action limits.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlLimits {
    /// Maximum joint velocity in radians per second.
    pub max_joint_velocity_rad_s: f64,
    /// Maximum actuator torque in newton-metres.
    pub max_actuator_torque_nm: f64,
    /// Maximum action rate in radians per second.
    pub max_action_rate_rad_s: f64,
    /// Conservative wrist/palm target radius from the robot base (m).
    pub max_ee_reach_m: f64,
}

/// Safety thresholds.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetyConfig {
    /// Maximum permitted contact force in newtons.
    pub max_contact_force_n: f64,
    /// Contact force at which an active skill pauses as physically blocked.
    pub blocked_contact_force_n: f64,
    /// Maximum permitted penetration in metres.
    pub max_penetration_m: f64,
    /// Maximum permitted cube speed in metres per second.
    pub max_cube_speed_m_s: f64,
    /// Maximum state age in milliseconds before a watchdog fault.
    pub state_timeout_ms: f64,
    /// Cube-center height below which the cube is considered dropped (m).
    pub min_cube_height_m: f64,
    /// Maximum time without measured skill progress before a stall fault.
    pub max_skill_stall_ms: f64,
}

/// Skill manifest from `skills.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillsConfig {
    /// Defaults inherited by skills.
    pub defaults: SkillDefaults,
    /// Named skill entries.
    pub skills: BTreeMap<String, SkillSpec>,
}

/// Default skill timeout and retry settings.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillDefaults {
    /// Default timeout in seconds.
    pub timeout_s: f64,
    /// Default retry limit.
    pub max_retries: u32,
    /// Default settle time in seconds.
    pub settle_time_s: f64,
}

/// A single skill manifest entry.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillSpec {
    /// Named entry pose, if the skill requires one.
    #[serde(default)]
    pub entry_pose: Option<String>,
    /// Timeout in seconds.
    pub timeout_s: f64,
    /// Retry limit.
    pub max_retries: u32,
}

/// DeepSeek configuration from `deepseek.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekConfig {
    /// API endpoint and transport settings.
    pub api: DeepSeekApiConfig,
    /// Image capture and encoding settings.
    pub images: DeepSeekImageConfig,
    /// Model inference settings.
    pub inference: DeepSeekInferenceConfig,
    /// Observation and plan validation thresholds.
    pub validation: DeepSeekValidationConfig,
    /// Closed-loop solve budgets.
    pub budgets: DeepSeekBudgetConfig,
}

/// DeepSeek API endpoint settings.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekApiConfig {
    /// OpenAI-compatible base URL.
    pub base_url: String,
    /// Configured model name.
    pub model: String,
    /// Connection timeout in seconds.
    pub connect_timeout_s: f64,
    /// Whole-request timeout in seconds.
    pub request_timeout_s: f64,
    /// Maximum retry count for transient failures.
    pub max_retries: u32,
    /// Base retry backoff in seconds.
    pub retry_backoff_s: f64,
}

/// Image count, size, and encoding settings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekImageConfig {
    /// Minimum images per observation request.
    pub min_per_observation: u32,
    /// Maximum images per observation request.
    pub max_per_observation: u32,
    /// Maximum transported image width.
    pub max_width_px: u32,
    /// Maximum transported image height.
    pub max_height_px: u32,
    /// JPEG quality from 1 to 100.
    pub jpeg_quality: u8,
}

/// Model inference controls.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekInferenceConfig {
    /// Sampling temperature.
    pub temperature: f64,
    /// Output token budget.
    pub max_output_tokens: u32,
    /// Response format mode.
    pub response_format: String,
    /// Reasoning effort setting.
    pub reasoning_effort: String,
}

/// Confidence and plan validation bounds.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekValidationConfig {
    /// Minimum accepted confidence in the range 0.0..=1.0.
    pub min_confidence: f64,
    /// Maximum moves accepted in one plan.
    pub max_moves_per_plan: u32,
}

/// Closed-loop solve budgets.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekBudgetConfig {
    /// Replan after this many executed moves.
    pub replan_every_n_moves: u32,
    /// Maximum API calls per solve.
    pub max_api_calls_per_solve: u32,
    /// Maximum total moves per solve.
    pub max_total_moves_per_solve: u32,
    /// Maximum solve wall time in seconds.
    pub max_wall_time_s: f64,
    /// Maximum consecutive invalid model responses before abort.
    pub max_consecutive_invalid_responses: u32,
    /// Maximum consecutive failed physical turns before abort.
    pub max_consecutive_failed_turns: u32,
    /// Maximum consecutive plans without measurable cube progress.
    pub max_no_progress_plans: u32,
    /// Maximum tolerated cube drops before abort.
    pub max_drops: u32,
    /// Maximum drop regrasp attempts before abort.
    pub max_regrasp_attempts: u32,
}

fn validate_simbot(
    config: &SimbotConfig,
    path: &Path,
) -> Result<(), ConfigError> {
    let simulation = &config.simulation;
    if simulation.scene.trim().is_empty() {
        return Err(validation_error(
            path,
            "simulation.scene must not be empty",
        ));
    }
    if simulation.physics_hz == 0 || simulation.control_hz == 0 {
        return Err(validation_error(
            path,
            "simulation.physics_hz and simulation.control_hz must be greater than zero",
        ));
    }
    if simulation.physics_substeps == 0 {
        return Err(validation_error(
            path,
            "simulation.physics_substeps must be greater than zero",
        ));
    }
    let expected_physics_hz = simulation
        .control_hz
        .checked_mul(simulation.physics_substeps);
    if expected_physics_hz != Some(simulation.physics_hz) {
        return Err(validation_error(
            path,
            "simulation.physics_hz must equal control_hz * physics_substeps",
        ));
    }
    if config.viewer.target_fps == 0 {
        return Err(validation_error(
            path,
            "viewer.target_fps must be greater than zero",
        ));
    }
    Ok(())
}

fn validate_control(
    config: &ControlConfig,
    path: &Path,
) -> Result<(), ConfigError> {
    require_positive_finite(config.gains.joint_kp, path, "gains.joint_kp")?;
    require_positive_finite(config.gains.joint_kd, path, "gains.joint_kd")?;
    require_positive_finite(
        config.gains.impedance_stiffness,
        path,
        "gains.impedance_stiffness",
    )?;
    require_positive_finite(
        config.gains.impedance_damping,
        path,
        "gains.impedance_damping",
    )?;
    require_positive_finite(
        config.limits.max_joint_velocity_rad_s,
        path,
        "limits.max_joint_velocity_rad_s",
    )?;
    require_positive_finite(
        config.limits.max_actuator_torque_nm,
        path,
        "limits.max_actuator_torque_nm",
    )?;
    require_positive_finite(
        config.limits.max_action_rate_rad_s,
        path,
        "limits.max_action_rate_rad_s",
    )?;
    require_positive_finite(
        config.limits.max_ee_reach_m,
        path,
        "limits.max_ee_reach_m",
    )?;
    require_positive_finite(
        config.safety.max_contact_force_n,
        path,
        "safety.max_contact_force_n",
    )?;
    require_positive_finite(
        config.safety.blocked_contact_force_n,
        path,
        "safety.blocked_contact_force_n",
    )?;
    if config.safety.blocked_contact_force_n
        >= config.safety.max_contact_force_n
    {
        return Err(validation_error(
            path,
            "safety.blocked_contact_force_n must be less than max_contact_force_n",
        ));
    }
    require_positive_finite(
        config.safety.max_penetration_m,
        path,
        "safety.max_penetration_m",
    )?;
    require_positive_finite(
        config.safety.max_cube_speed_m_s,
        path,
        "safety.max_cube_speed_m_s",
    )?;
    require_positive_finite(
        config.safety.state_timeout_ms,
        path,
        "safety.state_timeout_ms",
    )?;
    require_nonnegative_finite(
        config.safety.min_cube_height_m,
        path,
        "safety.min_cube_height_m",
    )?;
    require_positive_finite(
        config.safety.max_skill_stall_ms,
        path,
        "safety.max_skill_stall_ms",
    )?;
    Ok(())
}

fn validate_skills(
    config: &SkillsConfig,
    path: &Path,
) -> Result<(), ConfigError> {
    require_positive_finite(
        config.defaults.timeout_s,
        path,
        "defaults.timeout_s",
    )?;
    require_nonnegative_finite(
        config.defaults.settle_time_s,
        path,
        "defaults.settle_time_s",
    )?;
    if config.skills.is_empty() {
        return Err(validation_error(path, "skills must not be empty"));
    }
    for (name, skill) in &config.skills {
        if name.trim().is_empty() {
            return Err(validation_error(
                path,
                "skill names must not be empty",
            ));
        }
        if SkillKind::from_manifest_name(name).is_none() {
            return Err(validation_error(
                path,
                format!("unknown skill capability `{name}`"),
            ));
        }
        if let Some(entry_pose) = &skill.entry_pose
            && entry_pose.trim().is_empty()
        {
            return Err(validation_error(
                path,
                format!("skills.{name}.entry_pose must not be empty"),
            ));
        }
        require_positive_finite(
            skill.timeout_s,
            path,
            &format!("skills.{name}.timeout_s"),
        )?;
        if skill.max_retries > 10 {
            return Err(validation_error(
                path,
                format!("skills.{name}.max_retries must not exceed 10"),
            ));
        }
    }
    if config.defaults.max_retries > 10 {
        return Err(validation_error(
            path,
            "defaults.max_retries must not exceed 10",
        ));
    }
    for (name, skill) in &config.skills {
        if let Some(entry_pose) = &skill.entry_pose
            && !config.skills.contains_key(entry_pose)
        {
            return Err(validation_error(
                path,
                format!(
                    "skills.{name}.entry_pose references unknown skill \
                     `{entry_pose}`"
                ),
            ));
        }
    }
    for kind in SkillKind::ALL {
        if !config.skills.contains_key(kind.manifest_name()) {
            return Err(validation_error(
                path,
                format!(
                    "skills.{} is required for M4 capabilities",
                    kind.manifest_name()
                ),
            ));
        }
    }
    Ok(())
}

fn validate_deepseek(
    config: &DeepSeekConfig,
    path: &Path,
) -> Result<(), ConfigError> {
    let api = &config.api;
    if !(api.base_url.starts_with("https://")
        || api.base_url.starts_with("http://"))
    {
        return Err(validation_error(
            path,
            "api.base_url must start with http:// or https://",
        ));
    }
    if api.model.trim().is_empty() {
        return Err(validation_error(path, "api.model must not be empty"));
    }
    require_positive_finite(
        api.connect_timeout_s,
        path,
        "api.connect_timeout_s",
    )?;
    require_positive_finite(
        api.request_timeout_s,
        path,
        "api.request_timeout_s",
    )?;
    require_nonnegative_finite(
        api.retry_backoff_s,
        path,
        "api.retry_backoff_s",
    )?;

    let images = &config.images;
    if images.min_per_observation < 3 {
        return Err(validation_error(
            path,
            "images.min_per_observation must be at least 3",
        ));
    }
    if images.min_per_observation > images.max_per_observation {
        return Err(validation_error(
            path,
            "images.min_per_observation must not exceed max_per_observation",
        ));
    }
    if images.max_width_px == 0 || images.max_height_px == 0 {
        return Err(validation_error(
            path,
            "images.max_width_px and images.max_height_px must be greater than zero",
        ));
    }
    if !(1..=100).contains(&images.jpeg_quality) {
        return Err(validation_error(
            path,
            "images.jpeg_quality must be between 1 and 100",
        ));
    }

    let inference = &config.inference;
    if !inference.temperature.is_finite() || inference.temperature < 0.0 {
        return Err(validation_error(
            path,
            "inference.temperature must be finite and non-negative",
        ));
    }
    if inference.max_output_tokens == 0 {
        return Err(validation_error(
            path,
            "inference.max_output_tokens must be greater than zero",
        ));
    }
    if inference.response_format.trim().is_empty() {
        return Err(validation_error(
            path,
            "inference.response_format must not be empty",
        ));
    }
    if inference.reasoning_effort.trim().is_empty() {
        return Err(validation_error(
            path,
            "inference.reasoning_effort must not be empty",
        ));
    }

    let validation = &config.validation;
    if !validation.min_confidence.is_finite()
        || !(0.0..=1.0).contains(&validation.min_confidence)
    {
        return Err(validation_error(
            path,
            "validation.min_confidence must be between 0.0 and 1.0",
        ));
    }
    if validation.max_moves_per_plan == 0 {
        return Err(validation_error(
            path,
            "validation.max_moves_per_plan must be greater than zero",
        ));
    }

    let budgets = &config.budgets;
    if budgets.replan_every_n_moves == 0 {
        return Err(validation_error(
            path,
            "budgets.replan_every_n_moves must be greater than zero",
        ));
    }
    if budgets.max_api_calls_per_solve == 0 {
        return Err(validation_error(
            path,
            "budgets.max_api_calls_per_solve must be greater than zero",
        ));
    }
    if budgets.max_total_moves_per_solve == 0 {
        return Err(validation_error(
            path,
            "budgets.max_total_moves_per_solve must be greater than zero",
        ));
    }
    if !budgets.max_wall_time_s.is_finite() || budgets.max_wall_time_s <= 0.0 {
        return Err(validation_error(
            path,
            "budgets.max_wall_time_s must be a finite number greater than \
             zero",
        ));
    }
    if budgets.max_consecutive_invalid_responses == 0 {
        return Err(validation_error(
            path,
            "budgets.max_consecutive_invalid_responses must be greater \
             than zero",
        ));
    }
    if budgets.max_consecutive_failed_turns == 0 {
        return Err(validation_error(
            path,
            "budgets.max_consecutive_failed_turns must be greater than \
             zero",
        ));
    }
    if budgets.max_no_progress_plans == 0 {
        return Err(validation_error(
            path,
            "budgets.max_no_progress_plans must be greater than zero",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn workspace_config_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs")
    }

    #[test]
    fn checked_in_config_skeletons_parse_and_validate() {
        let bundle = ConfigBundle::load_from_dir(&workspace_config_dir())
            .expect("valid configs");

        assert_eq!(bundle.simbot.simulation.physics_hz, 500);
        assert_eq!(bundle.simbot.simulation.control_hz, 50);
        assert_eq!(bundle.simbot.simulation.physics_substeps, 10);
        assert!(bundle.skills.skills.contains_key("hold_cube"));
        assert_eq!(bundle.deepseek.images.min_per_observation, 3);
        assert_eq!(bundle.deepseek.budgets.replan_every_n_moves, 1);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let directory = tempdir().expect("tempdir");
        for file in CONFIG_FILES {
            let path = workspace_config_dir().join(file);
            fs::copy(path, directory.path().join(file)).expect("copy config");
        }
        let simbot_path = directory.path().join("simbot.toml");
        let mut contents = fs::read_to_string(&simbot_path).expect("read");
        contents.push_str("\nunexpected = true\n");
        fs::write(&simbot_path, contents).expect("write");

        let error = ConfigBundle::load_from_dir(directory.path())
            .expect_err("must reject unknown field");

        assert!(matches!(error, ConfigError::Parse { .. }));
    }

    #[test]
    fn invalid_loop_rates_are_rejected() {
        let directory = tempdir().expect("tempdir");
        for file in CONFIG_FILES {
            let path = workspace_config_dir().join(file);
            fs::copy(path, directory.path().join(file)).expect("copy config");
        }
        let simbot_path = directory.path().join("simbot.toml");
        let contents = fs::read_to_string(&simbot_path).expect("read");
        fs::write(
            &simbot_path,
            contents.replace("physics_substeps = 10", "physics_substeps = 7"),
        )
        .expect("write");

        let error = ConfigBundle::load_from_dir(directory.path())
            .expect_err("must reject invalid substeps");

        assert!(matches!(error, ConfigError::Validation { .. }));
    }

    #[test]
    fn missing_config_file_error_names_the_path() {
        let directory = tempdir().expect("tempdir");

        let error = ConfigBundle::load_from_dir(directory.path())
            .expect_err("must fail");

        let message = error.to_string();
        assert!(matches!(error, ConfigError::Read { .. }));
        assert!(message.contains("simbot.toml"));
    }

    #[test]
    fn non_finite_and_unsafe_control_values_are_rejected() {
        let directory = tempdir().expect("tempdir");
        for file in CONFIG_FILES {
            let path = workspace_config_dir().join(file);
            fs::copy(path, directory.path().join(file)).expect("copy config");
        }
        let control_path = directory.path().join("control.toml");
        let contents =
            fs::read_to_string(&control_path).expect("read control config");
        fs::write(
            &control_path,
            contents.replace("max_ee_reach_m = 0.90", "max_ee_reach_m = 0.0"),
        )
        .expect("write control config");

        let error = ConfigBundle::load_from_dir(directory.path())
            .expect_err("zero reach must be rejected");
        assert!(matches!(error, ConfigError::Validation { .. }));
    }

    #[test]
    fn blocked_contact_threshold_must_stay_below_fault_limit() {
        let directory = tempdir().expect("tempdir");
        for file in CONFIG_FILES {
            let path = workspace_config_dir().join(file);
            fs::copy(path, directory.path().join(file)).expect("copy config");
        }
        let control_path = directory.path().join("control.toml");
        let contents =
            fs::read_to_string(&control_path).expect("read control config");
        fs::write(
            &control_path,
            contents.replace(
                "blocked_contact_force_n = 20.0",
                "blocked_contact_force_n = 30.0",
            ),
        )
        .expect("write control config");

        let error = ConfigBundle::load_from_dir(directory.path())
            .expect_err("threshold at fault limit must be rejected");
        assert!(matches!(error, ConfigError::Validation { .. }));
    }
}
