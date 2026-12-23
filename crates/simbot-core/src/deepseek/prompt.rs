//! Prompt templates and OpenAI-compatible chat request payloads for
//! `ObserveCube` and `PlanSolve`.

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::{
    config::DeepSeekConfig,
    deepseek::{
        encode::{EncodedImage, ImageError, ImageView, encode_view_jpeg},
        protocol::ValidatedCubeObservation,
    },
};

/// Version label for the observation prompt template.
pub const OBSERVE_PROMPT_VERSION: &str = "m3-observe-v1";
/// Version label for the planning prompt template.
pub const PLAN_PROMPT_VERSION: &str = "m3-plan-v1";
/// Default goal text passed to `PlanSolve` when solving a cube.
pub const SOLVE_CUBE_GOAL: &str =
    "Solve the 3x3 Rubik's cube so every face has nine stickers of one color.";

const OBSERVE_SYSTEM_PROMPT: &str = r#"You are simbot's Rubik's cube vision observer. Inspect all supplied camera images and return exactly one JSON object matching the CubeObservation schema. Do not output markdown, code fences, or any text outside the JSON object.

Canonical cube labeling:
- Report six faces keyed U, D, F, B, R, L by their center colors: U=white, D=yellow, F=green, B=blue, R=red, L=orange.
- Each face is a 3x3 array of color strings in row-major order, top row to bottom row and left column to right column, as seen when looking directly at that face from outside the cube.
- Use the canonical face orientation:
  * U (white): top row meets B (blue), bottom row meets F (green), left column meets L (orange), right column meets R (red).
  * D (yellow): top row meets F (green), bottom row meets B (blue), left column meets L (orange), right column meets R (red).
  * F (green): top row meets U (white), bottom row meets D (yellow), left column meets L (orange), right column meets R (red).
  * B (blue): top row meets U (white), bottom row meets D (yellow), left column meets R (red), right column meets L (orange).
  * R (red): top row meets U (white), bottom row meets D (yellow), left column meets F (green), right column meets B (blue).
  * L (orange): top row meets U (white), bottom row meets D (yellow), left column meets B (blue), right column meets F (green).
- Face grids are canonical cube coordinates. Even when the cube is rotated in an image, keep the U/D/F/B/R/L labels and row/column orientation canonical.

Exact JSON schema and rules:
- "schema_version": integer 1.
- "observation_id": string equal to the requested observation id.
- "faces": object with exactly keys "U", "D", "F", "B", "R", "L"; each value is a 3x3 array of color strings.
- "orientation": object with exactly keys "top", "front", "right". These are the center colors on the cube's top (up), front (facing the robot), and right (robot's right) in the FIRST image. The three colors must be distinct and form a valid right-handed cube orientation.
- "confidence": number from 0.0 to 1.0 for the complete 54-sticker observation.
- "ambiguous_views": array of view-id strings for views where stickers are unclear; use [] if none.
- "needs_more_views": boolean; true if any sticker or face cannot be determined from the supplied images.
- "requested_views": array of strings naming unavailable faces or views (for example "D", "B", "left") when needs_more_views is true; otherwise [].

Color strings must be exactly one of: white, yellow, green, blue, red, orange, unknown. The six face centers must be U=white, D=yellow, F=green, B=blue, R=red, L=orange; never report unknown for a center. Use all supplied images together to recover all six faces. Never guess an unreadable sticker: use "unknown" for that cell and set needs_more_views to true. Do not invent, repair, or infer hidden state from anything other than the images."#;

const PLAN_SYSTEM_PROMPT: &str = r#"You are simbot's Rubik's cube planner. You receive a validated canonical CubeObservation JSON, a goal, and a move budget. Return exactly one JSON object matching the SolvePlan schema. Output no markdown, code fences, or extra text.

Canonical face mapping:
- U = white face, D = yellow face, F = green face, B = blue face, R = red face, L = orange face.
- Each move token must match ^[UDLRFB](2|')?$: one face letter, optionally followed by 2 for 180 degrees or ' for counter-clockwise 90 degrees. No whitespace, lowercase letters, or other characters are allowed.

Output schema (exactly these keys, no extra keys):
{
  "schema_version": 1,
  "observation_id": "<copy the observation_id exactly>",
  "moves": [],
  "confidence": 0.0,
  "needs_more_views": false,
  "notes": "optional short string"
}

Rules:
- The input CubeObservation has already passed deterministic validation: all six 3x3 grids are complete, the centers are canonical, color counts are valid, and the orientation is consistent. Trust the face grids and do not claim the observation is inconsistent. Mixed rows or columns are normal for a scrambled cube.
- "moves" must be an array of at most the given move budget, containing only legal Singmaster tokens. Use an empty array only when every face is uniform (already solved).
- "confidence" is a number from 0.0 to 1.0 expressing your confidence that the returned plan is legal, schema-valid, and a reasonable move sequence toward the goal. It does not need to be optimal or guaranteed to solve the cube in one call.
- "needs_more_views" should be false because the observation is complete and validated. Set true only if the observation is insufficient to produce a safe plan.
- "notes" is an optional short string.
- Never output joint angles, torques, actuator commands, coordinates, Python code, or any explanation outside the JSON object."#;

/// Request to observe a cube from three to six camera images.
#[derive(Debug, Clone, PartialEq)]
pub struct ObserveCubeRequest {
    /// Observation identifier echoed by the planner.
    pub observation_id: String,
    /// Camera views in prompt order.
    pub views: Vec<ImageView>,
    /// Optional validation feedback from a previously rejected response.
    pub correction_note: Option<String>,
}

impl ObserveCubeRequest {
    /// Build an observation request with non-empty id and views.
    pub fn new(
        observation_id: impl Into<String>,
        views: Vec<ImageView>,
    ) -> Result<Self, RequestError> {
        let request = Self {
            observation_id: observation_id.into(),
            views,
            correction_note: None,
        };
        if request.observation_id.trim().is_empty() {
            return Err(RequestError::EmptyObservationId);
        }
        if request.views.is_empty() {
            return Err(RequestError::EmptyViews);
        }
        Ok(request)
    }

    /// Attach validation feedback from a previous rejected response.
    pub fn with_correction_note(mut self, note: impl Into<String>) -> Self {
        self.correction_note = Some(note.into());
        self
    }
}

/// Request to turn a validated observation into a solve plan.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanSolveRequest {
    /// Validated observation that the plan must reference.
    pub observation: ValidatedCubeObservation,
    /// Natural-language goal for the planner.
    pub goal: String,
    /// Maximum moves allowed in the returned plan.
    pub max_moves: usize,
    /// Optional validation feedback from a previously rejected response.
    pub correction_note: Option<String>,
}

impl PlanSolveRequest {
    /// Build a request for the default cube-solving goal.
    pub fn solve_cube(
        observation: ValidatedCubeObservation,
        max_moves: usize,
    ) -> Result<Self, RequestError> {
        Self::new(observation, SOLVE_CUBE_GOAL, max_moves)
    }

    /// Build a request with an explicit goal and move budget.
    pub fn new(
        observation: ValidatedCubeObservation,
        goal: impl Into<String>,
        max_moves: usize,
    ) -> Result<Self, RequestError> {
        let goal = goal.into();
        if goal.trim().is_empty() {
            return Err(RequestError::EmptyGoal);
        }
        if max_moves == 0 {
            return Err(RequestError::ZeroMoveBudget);
        }
        Ok(Self {
            observation,
            goal,
            max_moves,
            correction_note: None,
        })
    }

    /// Attach validation feedback from a previous rejected response.
    pub fn with_correction_note(mut self, note: impl Into<String>) -> Self {
        self.correction_note = Some(note.into());
        self
    }
}

/// Request construction or image-encoding failure.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RequestError {
    /// Observation id was empty.
    #[error("observation_id must not be empty")]
    EmptyObservationId,
    /// No views were supplied.
    #[error("at least one image view is required")]
    EmptyViews,
    /// Fewer images than the configured minimum.
    #[error("observation has {actual} images; at least {minimum} are required")]
    TooFewImages {
        /// Minimum configured image count.
        minimum: u32,
        /// Actual image count.
        actual: usize,
    },
    /// More images than the configured maximum.
    #[error("observation has {actual} images; at most {maximum} are allowed")]
    TooManyImages {
        /// Maximum configured image count.
        maximum: u32,
        /// Actual image count.
        actual: usize,
    },
    /// Duplicate view id in one request.
    #[error("duplicate view_id `{0}`")]
    DuplicateViewId(String),
    /// Plan goal was empty.
    #[error("plan goal must not be empty")]
    EmptyGoal,
    /// Plan move budget was zero.
    #[error("plan move budget must be greater than zero")]
    ZeroMoveBudget,
    /// An image could not be encoded.
    #[error(transparent)]
    Image(#[from] ImageError),
}

/// Metadata for one encoded image included in an observe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedImageView {
    /// View id shown in the manifest.
    pub view_id: String,
    /// Camera name.
    pub camera_name: String,
    /// Head pan angle (rad).
    pub head_pan_rad: f64,
    /// Head tilt angle (rad).
    pub head_tilt_rad: f64,
    /// Simulation time (s).
    pub sim_time_s: f64,
    /// Source width (px).
    pub source_width: u32,
    /// Source height (px).
    pub source_height: u32,
    /// Encoded width (px).
    pub encoded_width: u32,
    /// Encoded height (px).
    pub encoded_height: u32,
    /// Encoded JPEG byte length.
    pub jpeg_bytes: usize,
    /// SHA-256 of the encoded JPEG.
    pub jpeg_sha256: String,
}

/// Fully prepared `ObserveCube` chat-completions request.
#[derive(Debug, Clone)]
pub struct PreparedObserveRequest {
    /// Observation id requested.
    pub observation_id: String,
    /// Model name.
    pub model: String,
    /// Prompt template version.
    pub prompt_version: String,
    /// Serialized HTTP request body.
    pub body_json: String,
    /// Auditable text-only prompt (no images/base64).
    pub prompt_text: String,
    /// Encoded image metadata in request order.
    pub images: Vec<PreparedImageView>,
}

/// Fully prepared `PlanSolve` chat-completions request.
#[derive(Debug, Clone)]
pub struct PreparedPlanRequest {
    /// Observation id bound to the plan.
    pub observation_id: String,
    /// Model name.
    pub model: String,
    /// Prompt template version.
    pub prompt_version: String,
    /// Serialized HTTP request body.
    pub body_json: String,
    /// Auditable text-only prompt.
    pub prompt_text: String,
    /// Effective move budget after applying configuration bounds.
    pub max_moves: usize,
    /// Serialized validated observation included in the prompt.
    pub observation_json: String,
}

/// Encode images and build an `ObserveCube` chat request.
pub fn prepare_observe_request(
    request: &ObserveCubeRequest,
    config: &DeepSeekConfig,
) -> Result<PreparedObserveRequest, RequestError> {
    if request.observation_id.trim().is_empty() {
        return Err(RequestError::EmptyObservationId);
    }
    let count = request.views.len();
    if count < config.images.min_per_observation as usize {
        return Err(RequestError::TooFewImages {
            minimum: config.images.min_per_observation,
            actual: count,
        });
    }
    if count > config.images.max_per_observation as usize {
        return Err(RequestError::TooManyImages {
            maximum: config.images.max_per_observation,
            actual: count,
        });
    }

    let mut seen_ids = Vec::with_capacity(count);
    let mut images = Vec::with_capacity(count);
    let mut content = Vec::with_capacity(count + 1);

    let user_intro = format!(
        "Observation id: {}\nInspect the {} images below in order and return only the CubeObservation JSON object. The first image is image 1, used for the orientation reference.\n\nView manifest:\n",
        request.observation_id, count
    );
    let mut user_text = user_intro;
    for (index, view) in request.views.iter().enumerate() {
        view.validate()?;
        if seen_ids.iter().any(|id| id == &view.view_id) {
            return Err(RequestError::DuplicateViewId(view.view_id.clone()));
        }
        seen_ids.push(view.view_id.clone());
        let encoded: EncodedImage = encode_view_jpeg(view, &config.images)?;
        let line = format!(
            "- image {}: view_id={} camera={} head_pan_rad={:.4} head_tilt_rad={:.4} sim_time_s={:.4} encoded={}x{} jpeg_bytes={}\n",
            index + 1,
            view.view_id,
            view.camera_name,
            view.head_pan_rad,
            view.head_tilt_rad,
            view.sim_time_s,
            encoded.width,
            encoded.height,
            encoded.jpeg.len(),
        );
        user_text.push_str(&line);
        content.push(json!({
            "type": "image_url",
            "image_url": {
                "url": format!(
                    "data:image/jpeg;base64,{}",
                    base64::engine::general_purpose::STANDARD
                        .encode(&encoded.jpeg)
                )
            }
        }));
        images.push(PreparedImageView {
            view_id: view.view_id.clone(),
            camera_name: view.camera_name.clone(),
            head_pan_rad: view.head_pan_rad,
            head_tilt_rad: view.head_tilt_rad,
            sim_time_s: view.sim_time_s,
            source_width: view.width,
            source_height: view.height,
            encoded_width: encoded.width,
            encoded_height: encoded.height,
            jpeg_bytes: encoded.jpeg.len(),
            jpeg_sha256: encoded.sha256,
        });
    }
    user_text.push_str(
        "\nAll face grids are canonical cube coordinates. Report orientation from image 1. If any sticker or face cannot be read from these images, use unknown or set needs_more_views instead of guessing.",
    );
    if let Some(note) = &request.correction_note
        && !note.trim().is_empty()
    {
        user_text
            .push_str("\n\nCorrection required after a rejected response:\n");
        user_text.push_str(note.trim());
    }

    let mut content_parts = Vec::with_capacity(count + 1);
    content_parts.push(json!({"type": "text", "text": user_text}));
    content_parts.extend(content);
    let payload = build_payload(
        config,
        OBSERVE_SYSTEM_PROMPT,
        Value::Array(content_parts),
    );
    let body_json =
        serde_json::to_string(&payload).expect("chat payload is serializable");
    let mut prompt_text = String::new();
    prompt_text.push_str(OBSERVE_SYSTEM_PROMPT);
    prompt_text.push_str("\n\n");
    prompt_text.push_str(&user_text);
    Ok(PreparedObserveRequest {
        observation_id: request.observation_id.clone(),
        model: config.api.model.clone(),
        prompt_version: OBSERVE_PROMPT_VERSION.to_owned(),
        body_json,
        prompt_text,
        images,
    })
}

/// Build a `PlanSolve` chat request from a validated observation.
pub fn prepare_plan_request(
    request: &PlanSolveRequest,
    config: &DeepSeekConfig,
) -> Result<PreparedPlanRequest, RequestError> {
    if request.goal.trim().is_empty() {
        return Err(RequestError::EmptyGoal);
    }
    if request.max_moves == 0 {
        return Err(RequestError::ZeroMoveBudget);
    }
    let effective_max = request
        .max_moves
        .min(config.validation.max_moves_per_plan as usize);
    let observation_json = request
        .observation
        .to_json_string()
        .expect("validated observation is serializable");
    let observation_pretty = request
        .observation
        .to_pretty_json()
        .expect("validated observation is serializable");
    let mut user_text = format!(
        "Goal: {}\nMove budget: at most {} moves.\n\nCanonical face mapping: U=white, D=yellow, F=green, B=blue, R=red, L=orange. Return only the SolvePlan JSON object with observation_id exactly \"{}\".\n\nValidated CubeObservation JSON:\n{}",
        request.goal,
        effective_max,
        request.observation.observation_id(),
        observation_pretty,
    );
    if let Some(note) = &request.correction_note
        && !note.trim().is_empty()
    {
        user_text
            .push_str("\n\nCorrection required after a rejected response:\n");
        user_text.push_str(note.trim());
    }
    let payload = build_payload(
        config,
        PLAN_SYSTEM_PROMPT,
        Value::String(user_text.clone()),
    );
    let body_json =
        serde_json::to_string(&payload).expect("chat payload is serializable");
    let mut prompt_text = String::new();
    prompt_text.push_str(PLAN_SYSTEM_PROMPT);
    prompt_text.push_str("\n\n");
    prompt_text.push_str(&user_text);
    Ok(PreparedPlanRequest {
        observation_id: request.observation.observation_id().to_owned(),
        model: config.api.model.clone(),
        prompt_version: PLAN_PROMPT_VERSION.to_owned(),
        body_json,
        prompt_text,
        max_moves: effective_max,
        observation_json,
    })
}

fn build_payload(
    config: &DeepSeekConfig,
    system_prompt: &str,
    user_content: Value,
) -> Value {
    let mut payload = json!({
        "model": config.api.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        "max_tokens": config.inference.max_output_tokens,
        "temperature": config.inference.temperature,
        "stream": false
    });
    let response_format = config.inference.response_format.trim();
    if !response_format.is_empty()
        && !response_format.eq_ignore_ascii_case("none")
        && !response_format.eq_ignore_ascii_case("text")
    {
        payload["response_format"] = json!({"type": response_format});
    }
    let effort = config.inference.reasoning_effort.trim();
    let effort_lower = effort.to_ascii_lowercase();
    let is_deepseek = config
        .api
        .base_url
        .to_ascii_lowercase()
        .contains("deepseek");
    if matches!(effort_lower.as_str(), "none" | "off" | "disabled") {
        if is_deepseek {
            payload["thinking"] = json!({"type": "disabled"});
        }
    } else if !effort.is_empty() {
        payload["reasoning_effort"] = json!(effort);
        if is_deepseek {
            payload["thinking"] = json!({"type": "enabled"});
        }
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{
            DeepSeekApiConfig, DeepSeekBudgetConfig, DeepSeekImageConfig,
            DeepSeekInferenceConfig, DeepSeekValidationConfig,
        },
        deepseek::protocol::{
            CubeFaceGrids, CubeObservation, CubeOrientation, Face,
            OBSERVATION_SCHEMA_VERSION, StickerColor, ValidatedCubeObservation,
            ValidationPolicy,
        },
    };

    fn test_config() -> DeepSeekConfig {
        DeepSeekConfig {
            api: DeepSeekApiConfig {
                base_url: "https://api.deepseek.com".to_owned(),
                model: "deepseek-flash".to_owned(),
                connect_timeout_s: 2.0,
                request_timeout_s: 30.0,
                max_retries: 1,
                retry_backoff_s: 0.0,
            },
            images: DeepSeekImageConfig {
                min_per_observation: 3,
                max_per_observation: 6,
                max_width_px: 640,
                max_height_px: 480,
                jpeg_quality: 85,
            },
            inference: DeepSeekInferenceConfig {
                temperature: 0.1,
                max_output_tokens: 1024,
                response_format: "json_object".to_owned(),
                reasoning_effort: "high".to_owned(),
            },
            validation: DeepSeekValidationConfig {
                min_confidence: 0.75,
                max_moves_per_plan: 20,
            },
            budgets: DeepSeekBudgetConfig {
                replan_every_n_moves: 1,
                max_api_calls_per_solve: 120,
                max_total_moves_per_solve: 200,
                max_wall_time_s: 1800.0,
                max_consecutive_invalid_responses: 2,
                max_consecutive_failed_turns: 1,
                max_no_progress_plans: 3,
                max_drops: 0,
                max_regrasp_attempts: 1,
            },
        }
    }

    fn view(index: usize) -> ImageView {
        let mut rgb8 = vec![0_u8; 16 * 12 * 3];
        for (offset, value) in rgb8.iter_mut().enumerate() {
            *value = ((offset + index * 17) % 255) as u8;
        }
        ImageView::new(
            format!("m3_view_{index:02}"),
            if index.is_multiple_of(2) {
                "eye_left"
            } else {
                "eye_right"
            },
            -0.1 + index as f64 * 0.02,
            0.8,
            0.1 + index as f64 * 0.01,
            16,
            12,
            rgb8,
        )
        .expect("view")
    }

    fn validated_observation() -> ValidatedCubeObservation {
        let grid = [[StickerColor::White; 3]; 3];
        let faces = CubeFaceGrids {
            u: grid,
            d: [[StickerColor::Yellow; 3]; 3],
            f: [[StickerColor::Green; 3]; 3],
            b: [[StickerColor::Blue; 3]; 3],
            r: [[StickerColor::Red; 3]; 3],
            l: [[StickerColor::Orange; 3]; 3],
        };
        let observation = CubeObservation {
            schema_version: OBSERVATION_SCHEMA_VERSION,
            observation_id: "obs-prompt-1".to_owned(),
            faces,
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
            confidence: 0.92,
            ambiguous_views: Vec::new(),
            needs_more_views: false,
            requested_views: Vec::new(),
        };
        ValidatedCubeObservation::new(
            observation,
            &ValidationPolicy {
                min_confidence: 0.75,
                max_moves_per_plan: 20,
            },
        )
        .expect("valid observation")
    }

    #[test]
    fn observe_request_enforces_image_bounds_and_unique_views() {
        let config = test_config();
        let request = ObserveCubeRequest::new("obs-1", vec![view(1), view(2)])
            .expect("request");
        assert!(matches!(
            prepare_observe_request(&request, &config),
            Err(RequestError::TooFewImages { .. })
        ));

        let mut duplicate = view(1);
        duplicate.view_id = "m3_view_02".to_owned();
        let request = ObserveCubeRequest::new(
            "obs-1",
            vec![view(1), view(2), duplicate, view(4)],
        )
        .expect("request");
        assert!(matches!(
            prepare_observe_request(&request, &config),
            Err(RequestError::DuplicateViewId(_))
        ));

        let request =
            ObserveCubeRequest::new("obs-1", (1..=7).map(view).collect())
                .expect("request");
        assert!(matches!(
            prepare_observe_request(&request, &config),
            Err(RequestError::TooManyImages { .. })
        ));
    }

    #[test]
    fn observe_payload_contains_jpeg_parts_and_view_metadata() {
        let config = test_config();
        let request =
            ObserveCubeRequest::new("obs-image", (1..=3).map(view).collect())
                .expect("request");
        let prepared =
            prepare_observe_request(&request, &config).expect("prepared");

        let body: Value =
            serde_json::from_str(&prepared.body_json).expect("payload JSON");
        assert_eq!(body["model"], "deepseek-flash");
        assert_eq!(body["max_tokens"], 1024);
        assert_eq!(body["temperature"], 0.1);
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["thinking"]["type"], "enabled");
        assert_eq!(body["stream"], false);
        let parts = body["messages"][1]["content"]
            .as_array()
            .expect("content parts");
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0]["type"], "text");
        let text = parts[0]["text"].as_str().expect("user text");
        for expected in [
            "view_id=m3_view_01",
            "camera=eye_right",
            "head_pan_rad=-0.0800",
            "head_tilt_rad=0.8000",
            "encoded=16x12",
        ] {
            assert!(text.contains(expected), "missing {expected}:\n{text}");
        }
        let image_parts = parts
            .iter()
            .filter(|part| part["type"] == "image_url")
            .collect::<Vec<_>>();
        assert_eq!(image_parts.len(), 3);
        for part in image_parts {
            let url = part["image_url"]["url"].as_str().expect("data url");
            assert!(url.starts_with("data:image/jpeg;base64,"));
        }
        assert_eq!(prepared.images.len(), 3);
        assert!(prepared.images[0].jpeg_bytes > 0);
        assert!(!prepared.prompt_text.contains("data:image/jpeg"));
        assert!(prepared.prompt_text.contains("U=white"));
    }

    #[test]
    fn plan_payload_contains_validated_observation_and_budget() {
        let config = test_config();
        let observation = validated_observation();
        let request =
            PlanSolveRequest::solve_cube(observation, 12).expect("request");
        let prepared =
            prepare_plan_request(&request, &config).expect("prepared");
        assert_eq!(prepared.max_moves, 12);
        let body: Value =
            serde_json::from_str(&prepared.body_json).expect("payload JSON");
        let content = body["messages"][1]["content"]
            .as_str()
            .expect("text content");
        assert!(content.contains("at most 12 moves"));
        assert!(content.contains("obs-prompt-1"));
        assert!(content.contains("\"U\""));
        let system = body["messages"][0]["content"]
            .as_str()
            .expect("system prompt");
        assert!(system.contains("^[UDLRFB](2|')?$"));
        assert!(!content.contains("image_url"));
        assert_eq!(body["model"], "deepseek-flash");
    }

    #[test]
    fn plan_budget_is_capped_by_validation_config() {
        let config = test_config();
        let request = PlanSolveRequest::solve_cube(validated_observation(), 99)
            .expect("request");
        let prepared =
            prepare_plan_request(&request, &config).expect("prepared");
        assert_eq!(prepared.max_moves, 20);
        assert!(prepared.prompt_text.contains("at most 20 moves"));
    }

    #[test]
    fn disabled_reasoning_omits_effort_and_disables_deepseek_thinking() {
        let mut config = test_config();
        config.inference.reasoning_effort = "disabled".to_owned();
        let request = ObserveCubeRequest::new(
            "obs-disabled",
            (1..=3).map(view).collect(),
        )
        .expect("request");
        let prepared =
            prepare_observe_request(&request, &config).expect("prepared");
        let body: Value =
            serde_json::from_str(&prepared.body_json).expect("payload JSON");
        assert_eq!(body["thinking"]["type"], "disabled");
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn canonical_face_orientation_is_not_a_solver() {
        // The prompt only describes face conventions and the schema; it
        // contains no solved-state pattern or move sequence.
        assert!(!OBSERVE_SYSTEM_PROMPT.contains("Kociemba"));
        assert!(!OBSERVE_SYSTEM_PROMPT.contains("SolvePlan"));
        assert!(!PLAN_SYSTEM_PROMPT.contains("Kociemba"));
        let all_faces: Vec<&str> =
            Face::ALL.iter().map(|face| face.as_str()).collect();
        assert_eq!(all_faces, vec!["U", "D", "F", "B", "R", "L"]);
    }
}
