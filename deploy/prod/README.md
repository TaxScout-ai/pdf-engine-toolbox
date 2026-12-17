# Deploying the PDF engine to production (TAX-14396)

`deploy/prod/deploy.sh <commit>` is the only way to put an engine commit on prod.

1. Refuses a commit that is not on `main` or whose `engine-tests` check did not pass.
2. On the prod Coolify host (through `~/ops/prod-ssm.sh`) it smoke-tests the live engine first: a failure there changes nothing.
3. Pins the engine app (and `PDF_ENGINE_EXPECTED_SOURCE_COMMIT` of the CPA web app and the Inngest worker) to the commit and deploys it.
4. Smoke-tests the new engine from inside the Inngest worker's container, the way document masking reaches it (`smoke.mjs`): `/health` serves that build, and a fictional W-2 (`smoke-w2.pdf.b64`, the golden `w2_text`) comes back with its SSN and EIN masked. The test uses the worker's own URL and secret and prints neither.
5. On any failure it pins the previous commit back. If the old container still serves (the build failed), nothing is restarted. Otherwise it redeploys the previous commit from its built image and smoke-tests it.

Exit codes: 0 deployed (or already live), 1 rolled back, 2 refused, 3 rollback failed (page someone).

`deploy/prod/test/run.sh` checks `remote.sh` against a fake Coolify and a fake engine.

`--drill` skips step 1. It exists only to prove the rollback with a deliberately broken commit (founder OK 2026-12-17, release window).
