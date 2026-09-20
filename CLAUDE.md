# TrustLens

Specs, in precedence order — **v3 wins wherever they conflict**:

- @docs/SPEC_v3.md — current: dataset registry, capability system, UI, cross-dataset audit
- @docs/BUILD_SPEC.md — v1: features, models, aggregation, experiments, testing

v1 §5, §6, §7.1 and §7.8 are superseded by v3. The v2 live-connector spec is withdrawn — do not implement against it.

## Critical rules

### Data integrity

- Never split train/test by review. Split by REVIEWER. See BUILD_SPEC §7.3.4.
- Never fit a scaler, encoder, or calibrator on data outside the training split.
- Never compute a feature family on a dataset lacking its required fields. Skip it, record the skip, surface it in the report. Silent zeros corrupt every downstream number. See SPEC_v3 §2.1.
- Never compare Δ across datasets with different active feature families without an explicit warning in both the UI and the report.
- Never fabricate deception labels. Weak labels stay marked weak in every table and caption.

### Provenance

- Live scraping is out of scope. Public datasets and user uploads only.
- No catalogue entry ships without a verified licence. `licence: unknown` blocks it from the picker.
- Record dataset id, slice, sample size and seed in every run. Δ on 10k and Δ on 2M are different claims.

### Reproducibility

- Every random operation takes `seed` from `config/config.yaml`.
- Do not advance to the next phase until the current phase's gate passes.

## Working agreement

- One phase at a time. Report the gate result before continuing.
- Write the test before the implementation for anything in `src/features/` or `src/aggregation/`.
- Prefer editing existing modules over creating parallel ones.
- Report bugs found in existing code before fixing them — don't patch silently.
- Tests run offline by default; anything hitting the network sits behind `@pytest.mark.live`.
