# License and Attribution Plan

Status: M4 record, 2026-12-22
Scope: project code, vendored assets, recorded API data, and external system
components

## 1. Project license

simbot's original source code, documentation, and custom assets are licensed
under the Apache License, Version 2.0. The full text is in the repository root
[`LICENSE`](../LICENSE).

## 2. Rules for vendored assets

The project is self-contained at runtime. No runtime scene, camera, planner, or
skill may download an asset. Before any third-party file is copied into
`assets/` or `tests/fixtures/`:

1. Verify the upstream license permits redistribution and modification.
2. Place a verbatim copy of the upstream license next to the asset.
3. Record the source URL, commit or release, upstream license, local path, and
   modifications in the repository-root [`NOTICE`](../NOTICE).
4. Preserve required copyright, attribution, and NOTICE text.
5. Never vendor unlicensed material. Unlicensed local checkouts are
   reference-only and must not be copied.

If license terms are unclear or conflict with Apache-2.0, stop and ask the
user before vendoring.

## 3. Asset inventory

Vendored in M1:

| Asset | Status | Upstream / license | Attribution |
| --- | --- | --- | --- |
| Official MuJoCo 3x3x3 cube model (`assets/cube/cube_physical.xml`, 27 textures) | Vendored in M1 | `https://github.com/google-deepmind/mujoco/tree/main/model/cube`, commit `51684e91f09be39c649a82c4f5d9e3f45145284b` (model update `9a1af89e65c238c5f85faab5c7f7ffeb3270e428`), Apache-2.0 | Verbatim `assets/cube/LICENSE`; `assets/cube/NOTICE` and root `NOTICE` record source, commit, and modifications: removed six face motors/actuator section, added `cube_free` free joint, positioned core at z=0.0285 m; preserved cubelets, joints, geoms, contact pairs, friction, detents, masses, and inertia |
| Upstream motorized cube fixture (`crates/simbot-sim/tests/fixtures/cube_3x3x3_upstream.xml`) | Test-only in M1 | Same upstream source and Apache-2.0 license | `assets/cube/NOTICE` and root `NOTICE`; only `texturedir` adjusted to the vendored textures; never referenced by a runtime scene |
| Project-owned cube scene (`assets/cube/scene.xml`) | Vendored in M1 | Project-owned, Apache-2.0 | No third-party attribution required |

Added in M2 (all project-owned, Apache-2.0):

| Asset | Status | Upstream / license | Attribution |
| --- | --- | --- | --- |
| Robot runtime scene (`assets/robots/simbot/scene.xml`) | Added in M2 | Project-owned, Apache-2.0 | Root `NOTICE`; includes the M1 cube scene and custom robot, defines home keyframe and collision filters |
| Robot body, head, cameras, actuators (`assets/robots/simbot/upper_body.xml`) | Added in M2 | Project-owned, Apache-2.0 | Root `NOTICE`; no third-party assets |
| Custom 7-DoF arms (`assets/robots/simbot/arm_left.xml`, `arm_right.xml`) | Added in M2 | Project-owned, Apache-2.0 | Root `NOTICE`; chosen as the design's custom fallback because no Menagerie checkout was available locally |
| `simbot_hand_v1` five-finger hands (`assets/robots/simbot/hand_left.xml`, `hand_right.xml`) | Added in M2 | Project-owned, Apache-2.0 | Root `NOTICE`; 16 DoF each, including a 4-joint opposable thumb and fingertip pads |

Added in M3 (project-owned code/data, no new vendored assets):

| Item | Status | Upstream / license | Attribution |
| --- | --- | --- | --- |
| `tests/recorded_deepseek/*.json` and `README.md` | Added in M3 | Project-generated synthetic OpenAI-compatible response bundles for offline tests | No third-party content, keys, authorization headers, or live account data; documented in the directory README and root `NOTICE` |
| Rust crates `image` and `sha2` | Added in M3 | Cargo dependencies governed by their upstream licenses (not vendored) | Runtime/binary distributors should collect dependency notices from Cargo metadata per section 4 |

Added in M4 (project-owned code/config, no new vendored assets):

| Item | Status | Upstream / license | Attribution |
| --- | --- | --- | --- |
| Control, compiler, skill, safety, policy, telemetry, and runtime code | Added in M4 | Project-owned, Apache-2.0 | No third-party code or assets copied; no live account data |
| Rust crate `nalgebra` | Added in M4 | External Cargo dependency governed by its upstream license; not vendored | Runtime/binary distributors collect notices from Cargo metadata per section 4 |

Not vendored / optional:

| Asset | Status | Upstream / license | Attribution plan |
| --- | --- | --- | --- |
| `ufactory_xarm7` Menagerie arm | Not vendored in M2 | MuJoCo Menagerie, BSD-3-Clause per design; no local checkout | Would require upstream license/NOTICE if vendored later; custom arm used now |
| Shadow Hand (optional) | Not required for v1 | Verify before considering | Only vendor if simulation cost and license review allow |

Runtime assets ship with the repository and are loaded from local paths. The
runtime cube retains zero actuators and a free joint as required by the design;
this is both a physics and a no-cheat requirement and is enforced by
`simbot sim-check` and the M1 tests.

## 4. External tools and libraries

These components are required on the host but are not redistributed in this
repository:

- **MuJoCo 4.x**: discovered through `pkg-config` and linked via FFI.
  `simbot-sim/build.rs` generates bindings from the installed headers and
  `simbot doctor` reports the linked runtime version.
- **clang / libclang**: build-time dependency for bindgen.
- **OpenGL / EGL**: system graphics libraries for later offscreen eye
  rendering.
- **Rust crates**: downloaded by Cargo and governed by their own licenses.
  When shipping a binary, generate a third-party notice inventory from Cargo
  metadata and include the licenses that require reproduction.

## 5. DeepSeek requests and recorded responses

API keys are never stored in the repository. The key loader reads
`~/.config/simbot_deepseek_key` or `SIMBOT_DEEPSEEK_KEY_FILE`, trims
whitespace, warns on permissions wider than `0600`, and never prints or logs
the value.

If recorded DeepSeek responses are committed under `tests/recorded_deepseek/`
for deterministic replay:

- remove API keys, account identifiers, headers, and private metadata;
- record the model name, request schema, date, and purpose;
- confirm that the provider's terms allow storing and redistributing the
  response content for tests;
- never include live secrets or private account data in logs or fixtures.

## 6. M1-M4 verification

- `LICENSE` is present at the repository root.
- `assets/cube/LICENSE` is the verbatim upstream Apache-2.0 license;
  `assets/cube/NOTICE` and root `NOTICE` record source, commit, modifications,
  and attribution.
- The runtime cube and passive scene contain no cube motors or fixture
  actuators; `simbot sim-check` and `simbot-sim` no-cheat tests enforce this.
- The upstream motorized model exists only under
  `crates/simbot-sim/tests/fixtures/` for calibration comparisons and is not
  referenced by any runtime XML.
- The DeepSeek M1 probe recorded only the capability outcome, model names
  reported by the service, base URL, and date; no key, authorization header,
  or private account data was written to the repository.
- M2 adds no third-party robot, hand, mesh, or camera assets. All files under
  `assets/robots/simbot/` are project-owned Apache-2.0 assets recorded in root
  `NOTICE`; the custom arm is the documented fallback when Menagerie is not
  locally available.
- M2 capture outputs are generated at runtime (default `captures/`, ignored by
  git) and are not vendored assets. No DeepSeek calls or recorded API responses
  were introduced by M2.
- M3 adds only project-owned code and synthetic replay fixtures under
  `tests/recorded_deepseek/`; it also adds the Cargo crates `image` and `sha2`,
  which remain governed by their respective upstream licenses and are not
  redistributed as vendored source. No live DeepSeek response bodies, keys,
  authorization headers, or account identifiers were committed. Live M3
  evidence in `docs/milestones/M3.md` contains sanitized metrics, hashes, and
  timing only.
- M4 adds only project-owned code, configuration, tests, and documentation,
  plus the external Cargo dependency `nalgebra` for damped least-squares IK.
  No assets, meshes, recorded API data, keys, or account identifiers were
  vendored. M4 runtime reports contain only measured local simulation state,
  timing, state hashes, and synthetic skill/safety events.
- The workspace contains no cube solver, local color recognizer, runtime cube
  motor, motorized fixture, or hardware driver code.
