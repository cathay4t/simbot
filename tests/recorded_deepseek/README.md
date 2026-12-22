# Recorded DeepSeek replay fixtures (M3)

These files are **synthetic, project-generated OpenAI-compatible response
bundles** for deterministic offline tests of the M3 `ObserveCube` and
`PlanSolve` protocol. They are not live API traces and contain no API keys,
authorization headers, account identifiers, or private metadata.

Fixtures:

- `m3_valid_bundle.json`: valid observation matching the fixed D-layer test
  scramble and a legal synthetic plan;
- `m3_invalid_observation_bundle.json`: low-confidence observation rejection;
- `m3_invalid_plan_bundle.json`: illegal plan move rejection;
- `m3_validation_retry_bundle.json`: flat-array observation rejection followed
  by a corrected observation, then illegal-plan rejection followed by a
  corrected plan (for `--validation-retries 1`).

The fixed D-layer fixtures are intended for
`--scramble d-layer`; the CLI tests pass that flag explicitly.

Format:

- `schema_version`: must be `1`.
- `model`, `recorded_at`, `description`: sanitized fixture metadata.
- `responses`: ordered response objects, each with `operation`
  (`observe_cube` or `plan_solve`), HTTP `status`, optional `headers`, and an
  OpenAI-compatible JSON `body`.

The client parses replay responses through the same code path as live
responses, including strict schema validation and key redaction. Live API
responses are not committed to this directory.
