use std::{
    collections::VecDeque,
    io::{Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    thread,
};

use simbot_core::{
    config::ConfigBundle,
    deepseek::{
        DeepSeekClient, ImageView, ObserveCubeRequest, PlanSolveRequest,
        UreqTransport, build_http_agent_with_config,
    },
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn observation_content() -> String {
    serde_json::json!({
        "schema_version": 1,
        "observation_id": "m3-observe-0001",
        "faces": {
            "U": [["white","white","white"],["white","white","white"],["white","white","white"]],
            "D": [["yellow","yellow","yellow"],["yellow","yellow","yellow"],["yellow","yellow","yellow"]],
            "F": [["green","green","green"],["green","green","green"],["green","green","green"]],
            "B": [["blue","blue","blue"],["blue","blue","blue"],["blue","blue","blue"]],
            "R": [["red","red","red"],["red","red","red"],["red","red","red"]],
            "L": [["orange","orange","orange"],["orange","orange","orange"],["orange","orange","orange"]]
        },
        "orientation": {"top": "white", "front": "green", "right": "red"},
        "confidence": 0.95,
        "ambiguous_views": [],
        "needs_more_views": false,
        "requested_views": []
    })
    .to_string()
}

fn chat_response(content: &str) -> String {
    serde_json::json!({
        "id": "mock",
        "model": "deepseek-flash",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    })
    .to_string()
}

fn views() -> Vec<ImageView> {
    (1..=3)
        .map(|index| {
            let width = 16u32;
            let height = 12u32;
            let mut rgb8 = vec![0u8; width as usize * height as usize * 3];
            for (offset, byte) in rgb8.iter_mut().enumerate() {
                *byte = ((offset + index * 13) % 250) as u8;
            }
            ImageView::new(
                format!("m3_view_{index:02}"),
                "eye_left",
                0.0,
                0.8,
                0.1,
                width,
                height,
                rgb8,
            )
            .expect("view")
        })
        .collect()
}

#[test]
#[ignore = "requires loopback socket permission"]
fn local_mock_http_server_observe_retry_and_plan_round_trip() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let address = listener.local_addr().expect("mock address");
    let observation = observation_content();
    let plan = r#"{"schema_version":1,"observation_id":"m3-observe-0001","moves":["U"],"confidence":0.9,"needs_more_views":false}"#.to_owned();
    let responses = vec![
        (
            503u16,
            r#"{"error":{"message":"temporary failure"}}"#.to_owned(),
        ),
        (200u16, chat_response(&observation)),
        (200u16, chat_response(&plan)),
    ];
    let server = thread::spawn(move || {
        let mut queue: VecDeque<(u16, String)> = responses.into();
        let mut requests = Vec::new();
        for index in 0..3 {
            let (mut stream, _) = listener.accept().expect("accept");
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .expect("timeout");
            let mut buffer = Vec::new();
            let mut temp = [0u8; 4096];
            let header_end;
            loop {
                let read = stream.read(&mut temp).expect("read headers");
                assert!(read > 0, "connection closed");
                buffer.extend_from_slice(&temp[..read]);
                if let Some(position) =
                    buffer.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = position + 4;
                    break;
                }
            }
            let headers =
                String::from_utf8_lossy(&buffer[..header_end]).into_owned();
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buffer.len() < header_end + content_length {
                let read = stream.read(&mut temp).expect("read body");
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&temp[..read]);
            }
            let body = String::from_utf8_lossy(
                &buffer[header_end..header_end + content_length],
            )
            .into_owned();
            requests.push((headers, body));
            let (status, body) = queue.pop_front().expect("queued response");
            let response = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .expect("write response");
            assert!(index < 3);
        }
        requests
    });

    let directory = tempfile::tempdir().expect("tempdir");
    for file in [
        "simbot.toml",
        "control.toml",
        "skills.toml",
        "deepseek.toml",
    ] {
        std::fs::copy(
            workspace_root().join("configs").join(file),
            directory.path().join(file),
        )
        .expect("copy config");
    }
    let deepseek_path = directory.path().join("deepseek.toml");
    let contents =
        std::fs::read_to_string(&deepseek_path).expect("read config");
    let contents = contents
        .replace(
            "base_url = \"https://api.deepseek.com\"",
            &format!("base_url = \"http://{address}\""),
        )
        .replace("max_retries = 2", "max_retries = 1")
        .replace("retry_backoff_s = 2.0", "retry_backoff_s = 0.0");
    std::fs::write(&deepseek_path, contents).expect("write config");
    let config =
        ConfigBundle::load_from_dir(directory.path()).expect("configs");

    let agent = build_http_agent_with_config(2.0, 5.0, false).expect("agent");
    let transport = UreqTransport::new(&agent);
    let key = simbot_core::deepseek::DeepSeekKey::new("sk-test-mock-secret")
        .expect("key");
    let client = DeepSeekClient::new(&config.deepseek, Some(&key), &transport);

    let observe_request = ObserveCubeRequest::new("m3-observe-0001", views())
        .expect("observe request");
    let observe = client
        .observe_cube(&observe_request)
        .expect("observe via mock server");
    assert_eq!(observe.metadata.attempts, 2);
    assert_eq!(observe.metadata.response_http_status, Some(200));
    let plan_request = PlanSolveRequest::solve_cube(observe.value.clone(), 20)
        .expect("plan request");
    let plan = client
        .plan_solve(&plan_request)
        .expect("plan via mock server");
    assert_eq!(plan.value.move_tokens(), vec!["U"]);

    let requests = server.join().expect("mock server thread");
    assert_eq!(requests.len(), 3);
    assert!(
        requests[0]
            .0
            .to_ascii_lowercase()
            .contains("authorization: bearer sk-test-mock-secret")
    );
    assert!(requests[1].1.contains("image_url"));
    assert!(requests[1].1.contains("data:image/jpeg;base64,"));
    assert!(!requests[2].1.contains("image_url"));
    assert!(!observe.metadata.render().contains("sk-test-mock-secret"));
}
