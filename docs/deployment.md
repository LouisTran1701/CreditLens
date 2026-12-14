# CreditLens · Manual release

Use the same revision and trusted model for the two services. Keep automatic deploys off. The browser uses one origin. Vercel forwards only `/api/*` to the Render service.

## Prepare a release locally

Use Python 3.14, the committed lockfile, Node 24 and Docker. When the model, presets, synthetic CSV or research changes, regenerate the public snapshots. Check the diff before publishing. Only the synthetic examples should have individual scores.

```sh
uv sync --locked
uv run python -m scripts.build_demo
uv run python -m unittest discover -s tests
npm ci --prefix frontend
npm run lint --prefix frontend
npm test --prefix frontend
npm run build --prefix frontend
docker build -t creditlens-api:local .
```

The public frontend can build and run from the checked-in snapshots alone. The exporter and live scoring require the trusted private model. To test the container locally on macOS, stream the same Base64 text used by Render. The container reads it at startup and exits if verification fails.

```sh
base64 -i models/mlp_pipeline.joblib | docker run --rm -i \
  -p 127.0.0.1:8000:8000 --memory 512m \
  -e MODEL_SECRET_FILE=/dev/stdin \
  -e MODEL_SHA256="$(shasum -a 256 models/mlp_pipeline.joblib | cut -d' ' -f1)" \
  creditlens-api:local
```

In another terminal run `npm run dev --prefix frontend`. With Chrome installed, run `PLAYWRIGHT_BASE_URL=http://127.0.0.1:5173 npm run e2e --prefix frontend`. Use the actual Vite URL if the port is occupied.

## Render Free

1. Create a [Docker web service](https://render.com/docs/docker) from the release revision, using the repository root and `Dockerfile`. Select Free, leave the start command empty, set the health check to `/api/health` and turn [Auto-Deploy off](https://render.com/docs/deploys). Use Singapore for a Vietnam audience when available.
2. Set `MODEL_SHA256` to the full 64-character digest from `shasum -a 256 models/mlp_pipeline.joblib`. Add a [Secret File](https://render.com/docs/configure-environment-variables) named `mlp_pipeline.joblib.b64`. On macOS, `base64 -i models/mlp_pipeline.joblib | pbcopy` copies its text for pasting privately. Clear the clipboard afterwards. Base64 is reversible. Keep the file, model and original training data out of Git, logs and the frontend.
3. Deploy manually. The container reads `/etc/secrets/mlp_pipeline.joblib.b64`, verifies the digest before Joblib deserialization, validates the training fingerprint and runs a probe. Check `/api/health` and `/api/model/info`. Once ready, run `uv run python -m scripts.check_demo "$RENDER_API_ORIGIN"` with the service HTTPS origin. Verify the version, threshold and 1, 250 and 5,000 predictions. Check memory and latency in the Render dashboard.

## Vercel

1. Set the project root to `frontend`, enable [source files outside the root](https://vercel.com/docs/monorepos/monorepo-faq) for the sample CSV and preview image, and choose Vite with `npm ci`, `npm run build` and `dist`. Use a manual deployment. Do not upload a raw working directory containing private files.
2. The [static routing configuration](../frontend/vercel.json) forwards `/api/*` to `https://creditlens-api-665w.onrender.com/api/*` and supports direct visits to the four non-root routes. No custom Vercel environment variable is required. If the Render service moves, update the first destination and redeploy. Keep system environment variables exposed for the absolute Open Graph preview URL.
3. Open the production URL in a private window and refresh all five routes. Check the page source for the production preview image. Run `uv run python -m scripts.check_demo "$VERCEL_ORIGIN"` to verify the same API through the proxy. Publish the verified production URL in the README.
4. After [Render spins down](https://render.com/docs/free), visit Insights first and verify zero API requests. From Home, start a sample and then edit a value. Record time until the first live result. Check a 250-row export, mobile layout, service restart and absence of submitted records in application logs.

For rollback, restore the last verified Render revision with its matching secret and digest, then restore the matching Vercel deployment. Repeat both smoke checks. Cold-start time and peak memory from a local container are not production measurements.
