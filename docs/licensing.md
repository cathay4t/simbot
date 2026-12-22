# License and Attribution Plan

Status: M0 baseline, 2026-12-22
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

## 3. Asset inventory and planned additions

No third-party assets are vendored in M0.

| Asset | Status | Upstream / license | Attribution plan |
| --- | --- | --- | --- |
| Official MuJoCo 3x3x3 cube model | Planned for M1 | MuJoCo repository, Apache-2.0 | Copy upstream license into `assets/cube/LICENSE`; record source and modifications (remove face motors, add free joint) in root `NOTICE` and `assets/cube/NOTICE` |
| Arm model (`ufactory_xarm7` candidate) | Decision in M2 | MuJoCo Menagerie, BSD-3-Clause per design; verify before copying | Keep upstream license and attribution if vendored |
| Custom arm fallback | If needed in M2 | Project-owned, Apache-2.0 | No third-party attribution required |
| `simbot_hand_v1` custom hand | Planned for M2 | Project-owned, Apache-2.0 | No third-party attribution required |
| Shadow Hand (optional) | Not required for v1 | Verify before considering | Only vendor if simulation cost and license review allow |

Runtime assets must ship with the repository and be loaded from local paths.
The final runtime cube must retain zero actuators and a free joint as required
by the design; this is both a physics and a no-cheat requirement.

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

## 6. M0 verification

- `LICENSE` is present at the repository root.
- `NOTICE` exists as the root placeholder for vendored assets.
- No files are vendored under `assets/` in M0.
- The workspace contains no cube solver, local color recognizer, cube motor,
  motorized fixture, or hardware driver code.
