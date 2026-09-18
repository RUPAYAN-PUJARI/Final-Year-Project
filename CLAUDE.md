# TrustLens

Full build specification: @docs/BUILD_SPEC.md

## Critical rules

- Never split train/test by review. Split by REVIEWER. See BUILD_SPEC §7.3.4.
- Never fit a scaler, encoder, or calibrator on data outside the training split.
- Never scrape live e-commerce sites in the core pipeline. Datasets only.
- Never fabricate deception labels. Weak labels must be marked as weak.
- Every random operation must take `seed` from `config/config.yaml`.
- Do not advance to the next phase until the current phase's gate passes.

## Working agreement

- One phase at a time. Report the gate result before continuing.
- Write the test before the implementation for anything in `src/features/` or `src/aggregation/`.
- Prefer editing existing modules over creating parallel ones.
