# Technician-photo evaluation

The VLM route is safety-gated: an empty or unavailable observation is surfaced
as a limitation and is never converted into a visual fact. Before relying on
photo answers, assemble a reviewed local set containing at least:

- control-panel labels and indicator colors;
- low-light images;
- unreadable or obstructed labels;
- visually similar but distinct panels.

Use `scripts/evaluate_photo_set.py` with a JSON manifest containing `path`,
`question`, `expected_terms`, and optionally `expected_status` (for example,
`available` or `unavailable` for an unreadable case). Missing files and missing
expected terms are reported as failures; the harness does not claim coverage for
an absent set. Photos are not indexed or written to either PGVector collection.

Before running the set, verify CLIP is provisioned with
`uv run python scripts/check_clip_runtime.py`. If the models are not cached,
run the explicit provisioning command
`uv run python scripts/check_clip_runtime.py --download` once, then rerun the
offline check.
