use std::path::{Path, PathBuf};

use simbot_core::{
    config::ConfigBundle,
    deepseek::{
        CubeObservation, DeepSeekClient, DeepSeekErrorKind, ImageView,
        ObserveCubeRequest, PlanSolveRequest, ReplayTransport,
        ValidatedCubeObservation, ValidatedSolvePlan, ValidationPolicy,
    },
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn config() -> ConfigBundle {
    ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs")
}

fn views() -> Vec<ImageView> {
    (1..=3)
        .map(|index| {
            let width = 32u32;
            let height = 24u32;
            let mut rgb8 = vec![0u8; width as usize * height as usize * 3];
            for (offset, byte) in rgb8.iter_mut().enumerate() {
                *byte = ((offset * 7 + index * 31) % 251) as u8;
            }
            ImageView::new(
                format!("m3_view_{index:02}"),
                if index % 2 == 0 {
                    "eye_right"
                } else {
                    "eye_left"
                },
                0.0,
                0.8,
                0.1 * index as f64,
                width,
                height,
                rgb8,
            )
            .expect("view")
        })
        .collect()
}

fn observation_request() -> ObserveCubeRequest {
    ObserveCubeRequest::new("m3-observe-0001", views())
        .expect("observe request")
}

fn replay_path(name: &str) -> PathBuf {
    workspace_root().join("tests/recorded_deepseek").join(name)
}

#[test]
fn recorded_valid_bundle_replays_observe_and_plan_without_network_or_key() {
    let config = config();
    assert_eq!(config.deepseek.api.model, "deepseek-flash");
    let transport =
        ReplayTransport::from_file(replay_path("m3_valid_bundle.json"))
            .expect("replay transport");
    let client = DeepSeekClient::new(&config.deepseek, None, &transport);

    let observe = client
        .observe_cube(&observation_request())
        .expect("observe replay");
    assert_eq!(observe.value.observation_id(), "m3-observe-0001");
    assert_eq!(observe.metadata.images.len(), 3);
    assert_eq!(observe.metadata.attempts, 1);
    assert_eq!(
        observe.metadata.observed_model.as_deref(),
        Some("deepseek-flash")
    );
    assert_eq!(observe.metadata.usage.total_tokens, Some(1490));

    let plan_request = PlanSolveRequest::solve_cube(observe.value.clone(), 20)
        .expect("plan request");
    let plan = client.plan_solve(&plan_request).expect("plan replay");
    assert_eq!(plan.value.move_tokens(), vec!["U", "R'", "F2"]);
    assert_eq!(plan.metadata.usage.total_tokens, Some(515));
    assert_eq!(transport.total(), 2);
    assert_eq!(transport.consumed(), 2);
    assert_eq!(transport.remaining(), 0);
}

#[test]
fn recorded_invalid_observation_bundle_is_rejected() {
    let config = config();
    let transport = ReplayTransport::from_file(replay_path(
        "m3_invalid_observation_bundle.json",
    ))
    .expect("replay transport");
    let client = DeepSeekClient::new(&config.deepseek, None, &transport);
    let error = client
        .observe_cube(&observation_request())
        .expect_err("must reject low confidence");
    assert!(matches!(
        error.kind,
        DeepSeekErrorKind::ObservationRejected(
            simbot_core::deepseek::ObservationValidationError::LowConfidence { .. }
        )
    ));
    assert_eq!(transport.consumed(), 1);
}

#[test]
fn recorded_illegal_plan_bundle_is_rejected() {
    let config = config();
    let transport =
        ReplayTransport::from_file(replay_path("m3_invalid_plan_bundle.json"))
            .expect("replay transport");
    let client = DeepSeekClient::new(&config.deepseek, None, &transport);
    let observe = client
        .observe_cube(&observation_request())
        .expect("valid observation");
    let plan_request =
        PlanSolveRequest::solve_cube(observe.value, 20).expect("plan request");
    let error = client
        .plan_solve(&plan_request)
        .expect_err("must reject illegal move");
    assert!(matches!(
        error.kind,
        DeepSeekErrorKind::PlanRejected(
            simbot_core::deepseek::PlanValidationError::IllegalMove { .. }
        )
    ));
    assert_eq!(transport.consumed(), 2);
}

#[test]
fn validated_types_are_send_and_usable_in_reports() {
    let config = config();
    let transport =
        ReplayTransport::from_file(replay_path("m3_valid_bundle.json"))
            .expect("replay transport");
    let client = DeepSeekClient::new(&config.deepseek, None, &transport);
    let observe = client
        .observe_cube(&observation_request())
        .expect("observe");
    let observation: &CubeObservation = observe.value.observation();
    assert_eq!(observation.faces.stickers().count(), 54);
    let plan: ValidatedSolvePlan =
        ValidatedSolvePlan::from_json(
            r#"{"schema_version":1,"observation_id":"m3-observe-0001","moves":[],"confidence":0.9,"needs_more_views":false}"#,
            "m3-observe-0001",
            &ValidationPolicy {
                min_confidence: 0.75,
                max_moves_per_plan: 20,
            },
        )
        .expect("empty plan");
    assert!(plan.moves().is_empty());
    let _: ValidatedCubeObservation = observe.value;
}
