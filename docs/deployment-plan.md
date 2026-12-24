# Deployment Plan

## Scope

The first deployment target is a single Docker host. The process runs one completed local calendar day, pulls InfluxDB data when no archive exists, persists raw and normalized Parquet files, creates daily features and Monday-through-Sunday weekly features, and generates a daily interpretation after the daily quality gate. Weekly artifacts are stored under the week's Sunday; incomplete weeks are marked `insufficient_data`.

## Prerequisites

- Docker Engine/Desktop on the deployment host, or Python 3.15 for a local run. Python 3.13 through 3.15 are covered by the test matrix.
- A reachable InfluxDB 2.x endpoint and a token scoped to read the configured bucket.
- A reviewed registry, mathematics configuration and operator description in the directory selected by `HOME_ENERGY_CONFIG_DIR`. The versioned `config/` files are fictional examples.
- Writable, persistent `data/` and `reports/` directories.
- An optional operator-selected day in `YYYY-MM-DD` format. Without one, `start.sh` uses yesterday in `TIMEZONE` (default `Europe/Berlin`).
- To generate the previous completed calendar week, schedule `0 1 * * 1 cd /path/to/home-energy-ai && ./start.sh` in the host's local time zone. With the default `TIMEZONE`, Monday's run processes Sunday and aggregates the preceding Monday through Sunday.
- `./scripts/dashboard.sh` serves the UI on loopback by default. For local-subnet access, bind it to a reachable interface and set `WRITE_ALLOWED_CIDRS` to the trusted subnet. Write routes reject clients outside those CIDRs; the default is loopback-only. Do not expose the service to an untrusted network.

## Deployment steps

1. Review the release diff, registry validation, and test result. Never put `.env`, Parquet files, or generated reports in the image or source control.
2. Create `.env` from `.env.example`; provide `INFLUX_URL`, `INFLUX_TOKEN`, `INFLUX_ORG`, and `INFLUX_BUCKET`. Keep the file readable only by the service operator (`chmod 600 .env` on Unix hosts). Set `TIMEZONE` for the completed-day boundary and configure a host-reachable `LLAMA_SERVER_URL` pointing to llama.cpp's `/v1/chat/completions` endpoint (for Docker Desktop, typically `http://host.docker.internal:8080/v1/chat/completions`). Set `LLAMA_ANALYZE_MODEL` and `LLAMA_REVIEW_MODEL` to the available llama-server aliases. `nvidia-smi` must be available to the app process; `LLAMA_GPU_INDEX` selects the GPU and `LLAMA_GPU_OTHER_PROCESS_MAX_MB` sets the non-llama VRAM ceiling (default 350 MB). For LAN write access, set `WRITE_ALLOWED_CIDRS` to the precise trusted subnet; keep its default loopback-only value if the dashboard is local-only. The server controls its context window at startup. If llama-server is unavailable or the GPU guard blocks a request, the run reports the failure explicitly.
3. Run the complete suite with `.venv/bin/python -m pytest`.
4. Deploy and run a selected day with `./scripts/deploy.sh YYYY-MM-DD`; the local `./start.sh` accepts no date and then processes yesterday. The deploy script builds the image, mounts persistent artifact directories, runs under the invoking host UID/GID, and passes the environment file to the container.
5. Review logs and confirm all expected files exist: `data/YYYY-MM-DD/raw_day.parquet`, `data/YYYY-MM-DD/normalized_day.parquet`, `reports/YYYY-MM-DD/data_quality_report.json`, `reports/YYYY-MM-DD/daily_features.json`, `reports/YYYY-MM-DD/visualization_status.json`, `reports/<Sunday>/weekly_features.json`, `reports/daily_report_YYYY-MM-DD.json`, and, for complete weeks, `reports/weekly_report_<Monday>_bis_<Sunday>.json`.
6. Archive or back up the date directory according to the host's retention policy. Raw source data is never overwritten; rerunning a day fails closed when its data directory already exists.

## Commands

Local pipeline, after creating `.venv` and installing `requirements.txt`:

```sh
./start.sh 2026-10-25
```

Omit the date to process yesterday in `TIMEZONE`:

```sh
./start.sh
```

Container build and run:

```sh
./scripts/deploy.sh 2026-10-25
```

Start the local artifact dashboard:

```sh
./scripts/dashboard.sh
```

It binds to `127.0.0.1:8000` by default. `DASHBOARD_HOST` and `DASHBOARD_PORT` can be set locally; network exposure is an operator security decision.

Local dashboard:

```sh
./scripts/dashboard.sh
```

The underlying image can also be run directly:

```sh
docker build -t home-energy-ai:local .
docker run --rm --env-file .env \
  -v "$PWD/data:/app/data" \
  -v "$PWD/reports:/app/reports" \
  -v "$PWD/config/local:/app/config/local:ro" \
  home-energy-ai:local 2026-10-25
```

Set `HOME_ENERGY_AI_IMAGE` to choose a different image tag, or `HOME_ENERGY_AI_ENV_FILE` to select a protected environment file. The example above assumes `HOME_ENERGY_CONFIG_DIR=config/local`; mount a different selected configuration directory explicitly at its corresponding container path. `deploy.sh` automatically mounts `config/local` when present. Private configuration is excluded from the Docker build context.

## Rollback and recovery

- The process is stateless apart from its date-keyed artifacts; rollback means redeploying the previous image tag.
- Do not delete raw Parquet or successful dated reports to make a rerun succeed. The orchestrator reuses complete input archives and skips completed feature/interpretation outputs. Preserve the original date directory, investigate the failed stage, and write a recovered run to an explicitly reviewed alternate data/report root or date.
- If deployment fails before output creation, correct configuration and retry. If it fails after creating a date directory, retain it for diagnosis; the no-overwrite guard intentionally blocks automatic replacement.
- Rotate the Influx token immediately if it is exposed. Deploy a replacement token through the protected environment file, then revoke the old token.
- Keep Docker stdout/stderr in the host's normal log collection. No credentials are logged by the pipeline.

## Requirements management

`requirements.txt` pins supported major-version ranges for runtime and test dependencies. Review dependency updates in a separate change, run the full test suite on Python 3.13, 3.14, and 3.15, and rebuild the image before deployment.

## Follow-up deployment stages

1. Add a scheduler only after an operator has selected the daily run time, timezone, retry policy, and retention policy.
2. Add a service manager/health monitoring after defining alert thresholds for missing input, quality failures, and failed runs.
3. Add a remote secret manager before deploying to a shared host; do not bake credentials into image layers.
4. Promote to orchestration only when multiple workers or availability requirements justify it.