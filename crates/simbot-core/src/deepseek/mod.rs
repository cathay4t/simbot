//! DeepSeek integration support.
//!
//! M0 provides the secure API-key loader, M1 adds the live capability probe,
//! and M3 adds the strict observation/plan protocol, JPEG payload builder,
//! retrying chat-completions client, recorded-response replay, and offline
//! oracle scoring helper.

pub mod client;
pub mod encode;
pub mod evaluation;
pub mod http;
pub mod key;
pub mod probe;
pub mod prompt;
pub mod protocol;
pub mod replay;

pub use client::{
    CallMetadata, DeepSeekClient, DeepSeekError, DeepSeekErrorKind,
    DeepSeekHttpResponse, DeepSeekOperation, DeepSeekResponse,
    DeepSeekTransport, TokenUsage, UreqTransport,
};
pub use encode::{EncodedImage, ImageError, ImageView, encode_view_jpeg};
pub use evaluation::{
    FaceAccuracy, GroundTruthCube, ObservationScore, OrientationAccuracy,
    score_observation,
};
pub use http::{build_http_agent, build_http_agent_with_config};
pub use key::{
    DEFAULT_KEY_PATH, DeepSeekKey, KEY_FILE_ENV, KeyError, KeyWarning,
    LoadedDeepSeekKey, load_deepseek_key, load_deepseek_key_from_path,
    resolve_key_path, resolve_key_path_with,
};
pub use probe::{
    PROBE_EXIT_IMAGE_INPUT_REJECTED, PROBE_EXIT_IMAGE_INPUT_SUPPORTED,
    PROBE_EXIT_NETWORK_OR_AUTH_ERROR, ProbeOutcome, ProbeReport,
    build_probe_agent, build_probe_agent_with_config, generate_test_png,
    probe_deepseek_image_support,
};
pub use prompt::{
    OBSERVE_PROMPT_VERSION, ObserveCubeRequest, PLAN_PROMPT_VERSION,
    PlanSolveRequest, PreparedImageView, PreparedObserveRequest,
    PreparedPlanRequest, RequestError, SOLVE_CUBE_GOAL,
    prepare_observe_request, prepare_plan_request,
};
pub use protocol::{
    CubeFaceGrids, CubeMove, CubeObservation, CubeOrientation, Face, FaceGrid,
    MoveParseError, OBSERVATION_SCHEMA_VERSION, ObservationValidationError,
    PLAN_SCHEMA_VERSION, PlanValidationError, SolvePlan, StickerColor,
    ValidatedCubeObservation, ValidatedSolvePlan, ValidationPolicy,
};
pub use replay::{
    REPLAY_SCHEMA_VERSION, RecordedResponse, ReplayBundle, ReplayError,
    ReplayTransport,
};
