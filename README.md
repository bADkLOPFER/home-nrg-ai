# home-energy-ai

Building AI course project

## Summary

Home Energy AI analysiert Messdaten einer Wärmepumpe, erkennt mögliche Auffälligkeiten
und formuliert vorsichtige Optimierungsideen. Ein zweites KI-Modell prüft die Aussagen
anhand verfügbarer Daten; Entscheidungen und Änderungen bleiben beim Menschen.

## Background

Nach dem Wechsel von einer über Jahrzehnte optimierten Gasbrennwertheizung zu
einer Wärmepumpe muss die Heizungssteuerung an den neuen Wärmeerzeuger angepasst
werden. Meine Motivation ist, einen angenehmen Wohnkomfort zu erhalten und
gleichzeitig unnötigen Verbrauch zu vermeiden. Dieses Projekt untersucht,
wie Daten und KI bei dieser Suche unterstützen können. Eine konkrete Einsparung
ist bislang nicht nachgewiesen; Aussagen zur Verbreitung des Problems müssen
noch anhand geeigneter Quellen recherchiert werden.

## How is it used?

Betreiberinnen und Betreiber stellen Messdaten und eine geprüfte Beschreibung
ihrer Anlage bereit. Die Anwendung bereitet die Daten auf und zeigt Tages- und
Wochenansichten sowie Analysen und deren Review im Dashboard. So können
Auffälligkeiten im laufenden Betrieb untersucht und mögliche Änderungen vor
einer Umsetzung geprüft werden.

Auch andere Bewohnende sind von Komfort und möglichen Änderungen betroffen;
Heizungsfachleute können bei der Einordnung unterstützen. Über das Projekt
wurde mit Familienmitgliedern, darunter einer Heizungsfachperson, gesprochen.
Ihre Aussagen oder Zustimmung zu konkreten Maßnahmen werden hier nicht
unterstellt.

## Data sources and AI methods

Die Anwendung kann konfigurierte Messwerte aus Home Assistant und InfluxDB
nutzen, etwa selbst erfasste Temperaturen, Betriebszustände und Energiedaten.
Sie prüft deren Qualität, bereitet sie zeitlich auf und berechnet Kennzahlen.
Sprachmodelle erhalten daraus abgeleitete Daten sowie eine vom Betreiber
verifizierte Anlagenbeschreibung. Ein Modell formuliert Befunde und Hypothesen,
ein weiteres liefert ein Review. Die Modellaufrufe erfolgen an einen
konfigurierten llama.cpp-kompatiblen Server; dessen Standort bestimmt, wohin
Daten übertragen werden.

Die mitgelieferten Konfigurationen sind **fiktive Beispiele**, keine Messdaten
eines realen Haushalts. Echte Sensordaten, Zugangsdaten und Anlagenangaben
gehören in lokale, nicht veröffentlichte Dateien. Die Tests verwenden
synthetische Eingaben.

## Challenges

Fehlende oder fehlerhafte Sensorwerte begrenzen die Aussagekraft. Ein
Sprachmodell kann trotz Review plausible, aber falsche Erklärungen liefern;
Korrelationen belegen keine Ursachen. Das Review ist eine weitere Einschätzung,
keine Garantie und kein Ersatz für Fachberatung. Die Anwendung verändert keine
Heizungssteuerung automatisch. Energie-, Anwesenheits- und Raumdaten können
private Lebensgewohnheiten offenlegen und müssen entsprechend geschützt werden.

## What next?

- Analysen und Review-Ergebnisse anhand nachvollziehbarer Beispiele evaluieren.
- Verbesserungsvorschläge mit messbaren Kriterien und geeigneten
  Vergleichszeiträumen prüfen, bevor Einsparungen behauptet werden.
- Eine datenschutzfreundliche Demo mit vollständig synthetischen Daten ergänzen.
- Dokumentation und Konfiguration für andere Anlagen weiter vereinfachen.

Für die Weiterentwicklung sind insbesondere Kenntnisse in Heiztechnik,
Datenanalyse und Datenschutz sowie Rückmeldungen von Anlagenbetreibenden und
Heizungsfachleuten hilfreich.

## Acknowledgments

Die Projektidee entstand aus der eigenen Umstellung auf eine Wärmepumpe und
Gesprächen im persönlichen Umfeld. Die Gliederung orientiert sich an der
Abschlussprojekt-Vorlage des Building-AI-Kurses von Reaktor Innovations und der
Universität Helsinki. Das Projekt verwendet unter anderem
[Home Assistant](https://www.home-assistant.io/),
[InfluxDB](https://www.influxdata.com/) und
[llama.cpp](https://github.com/ggml-org/llama.cpp). Weitere verwendete
Python-Pakete stehen in [requirements.txt](requirements.txt); ihre jeweiligen
Lizenzen und die der eingesetzten Modelle sind zu beachten. Der eigene Code
dieses Projekts steht unter der [MIT-Lizenz](LICENSE).

### Urheberrecht und Wiederverwendung

Fremder Code, Daten, Bilder und andere Materialien dürfen nur mit passender
Erlaubnis verwendet werden. Vor der Übernahme sind die jeweiligen
Lizenzbedingungen zu prüfen und erforderliche Urheber-, Lizenz- und
Änderungshinweise beizubehalten. Open-Source- und Creative-Commons-Lizenzen
können unterschiedliche Bedingungen enthalten; eine bloße Quellenangabe reicht
nicht immer aus. Für Modelle und Datensätze gelten deren eigene Bedingungen.

---

# Technische Dokumentation

## Requirements

- Python 3.13 minimum; tested with Python 3.13, 3.14, and 3.15
- Docker (optional)

## Local setup

```sh
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
pytest
```

Fill in `.env` locally when connecting data sources. Tokens are never stored in source files. `.env` is excluded from Git and Docker build context.

The files in `config/` describe a fictional example, not your installation.
Before using real data, create and review a private configuration:

```sh
mkdir -p config/local
cp -n config/registry.yaml config/mathematics.toml config/system_description.md config/local/
```

The default `HOME_ENERGY_CONFIG_DIR` is `config/local`. Replace all three
files with validated sensor IDs, mathematical settings and operator context.
The directory is ignored by Git and excluded from the Docker build. An explicitly
selected configuration directory must exist and contain all required files;
the application does not fall back to another directory if a file is missing.

## Start the daily pipeline

```sh
./start.sh 2026-10-25
```

The date is optional. Without one, the command processes the previous completed day in `TIMEZONE` (default `Europe/Berlin`). It reuses existing raw/normalized artifacts, recalculates daily features from normalized data, refreshes weekly features for the containing Monday-through-Sunday calendar week, and does not repeat a successful interpretation unless its feature input changed. Fallback reports are retried when the model server becomes available.

To generate the previous week's report every Monday at 01:00, add this to the host's crontab. The script sources `.env` and uses its `TIMEZONE` setting for the completed-day boundary:

```cron
0 1 * * 1 cd /path/to/home-energy-ai && ./start.sh
```

## Docker

```sh
./scripts/deploy.sh 2026-10-25
```

The deployment helper builds the image and runs the day pipeline with persistent `data/` and `reports/` mounts. If `config/local/` exists, it is mounted read-only at `/app/config/local`; set `HOME_ENERGY_CONFIG_DIR=config/local` in `.env` to use it. Other configuration locations must be mounted explicitly when running Docker directly. See [docs/deployment-plan.md](docs/deployment-plan.md) for prerequisites, rollout, and rollback guidance.

## Local Dashboard

```sh
./scripts/dashboard.sh
```

Open `http://127.0.0.1:8000`. In week mode, **Vorige Kalenderwoche aktualisieren** and **Aktuelle Kalenderwoche aktualisieren** re-fetch archived days from InfluxDB, preserve raw revisions, and regenerate daily/weekly analyses. The current-week action only processes dates through today in the configured timezone; future weeks are rejected. The day view can switch between the full-day chart and a 02:00–09:00 comparison of all room curves, with a matching separate room-response interpretation. Writes, including refreshes and queued investigations, are restricted to `WRITE_ALLOWED_CIDRS`. The dashboard exposes per-day investigation stage states and reviewer outcomes. API routes include `/api/history`, `/api/day/YYYY-MM-DD`, `/api/week/YYYY-MM-DD`, `/api/refresh-week`, and `/api/investigation-pipeline`; date reads retain the 365-day limit.

### Background investigation test run

```sh
./scripts/investigation-test-run.sh start
./scripts/investigation-test-run.sh status
./scripts/investigation-test-run.sh stop
```

By default, the start script queues ready daily artifacts from 2026-12-01 through 2026-12-21 without refreshing or replacing existing archives. It starts one background worker using the configured reviewer (default `cascade-heavy`) and the dashboard's `DATA_DIR/investigations.sqlite3` database. It processes days chronologically (analyst, then reviewer), waits at least 90 seconds between these stages and before the next day, persists stage states and reviewed hypotheses, and retries VRAM-limit waits. The transition wait is tracked in the worker process and resets on restart. A failed stage or an `nvidia-smi` verification error pauses later dates for operator attention. The worker independently imports the previous completed day at 01:30 in `TIMEZONE`, but refuses to replace partial or existing archives. PID and log files are kept under `DATA_DIR`. Starting this script triggers model calls.

For this test worker, the reviewer waits when non-llama GPU usage reaches 1750 MB; the analyst retains the general limit. This threshold measures total GPU usage minus the reported llama-server usage, not free GPU memory.

Queue-only staging does not call a model:

```sh
.venv/bin/python -m modules.investigation.worker \
  --from-date 2026-12-01 --through-date 2026-12-21 --enqueue-only
```

The worker's optional `--database` path defaults to `DATA_DIR/investigations.sqlite3` when omitted.

The analyst sees only hypotheses from earlier dates whose reviews completed; the stored review verdict is explicitly the verdict for the whole investigation, not an individual hypothesis.

After stopping a worker, retry failed stages while preserving any completed analyst result with:

```sh
./scripts/investigation-test-run.sh start --retry-failed
```

All date endpoints enforce the 365-day retention boundary before accessing artifacts. Quality thresholds are configured with `VISUALIZATION_MIN_QUALITY_SCORE` and `VISUALIZATION_MAX_MISSING_PERCENTAGE`. Low-quality or unscored days are marked in `reports/YYYY-MM-DD/visualization_status.json`; day interpretations and low-quality weekly interpretations are hidden with an explicit warning. The standard `start.sh` pipeline runs this quality guard before the model server and skips interpretation when the daily quality check fails.

## Structure and design choices

```text
config/    Entity/sensor catalog, analysis thresholds, and runtime settings
data/      Local input/cache area; contents are ignored by Git
modules/   Registry, ingestion, quality, mathematics, weekly aggregation, interpretation
reports/   Generated output area; contents are ignored by Git
tests/     pytest tests for registry, ingestion, quality, mathematics, and interpretation
web/      Local dashboard
```

- Python 3.15 is the local default in `.python-version`; `pyproject.toml` declares Python 3.13 as the minimum. The test matrix covers Python 3.13, 3.14, and 3.15.
- `.venv` is per-checkout and ignored by Git; dependencies are kept in `requirements.txt` for straightforward local and Docker setup.
- `python-dotenv` loads local `.env` values; the InfluxDB connection uses only `INFLUX_URL`, `INFLUX_TOKEN`, `INFLUX_ORG`, and `INFLUX_BUCKET`. Credentials belong only in environment variables.
- Logging uses the standard library, writes to stderr, and takes its level from `LOG_LEVEL`; this keeps the foundation dependency-light and container-friendly.
- `influxdb-client` reads source records, `pyarrow` writes typed Parquet, and pandas/requests remain included.
- The Docker image is based on the official slim Python 3.15 image. Its entry point runs the date-scoped pipeline.
- Sensors, semantic entity metadata, legacy column names, and query aggregation are defined in the selected directory's `registry.yaml`; numeric, boolean, and event records retain separate handling paths.
- `analysis_domains` in the registry keep prompt evidence separated into `warm_water`, `room_climate`, and `energy`; PV production is never treated as a direct solar-irradiance measurement.
- Room entities may declare `heating_circuit`; currently only circuit `1` is supported, and this assignment is carried into normalized and feature metadata.
- Sensor entries declare `analysis_domains` (`warm_water`, `room_climate`, or `energy`). Daily and weekly prompts keep these domains separate; PV output is not treated as solar irradiance, and solar/window effects are discussed only when explicit irradiance or geometry roles are registered.
- Thermal phase thresholds are configured in the selected directory's `mathematics.toml` and embedded into normalized Parquet metadata, so feature calculation reads no separate configuration.

## Configuration

Copy `.env.example` to `.env` and provide the four InfluxDB values. Configure `LLAMA_SERVER_URL`, `LLAMA_MODEL`, `LLAMA_ANALYZE_MODEL`, and `LLAMA_REVIEW_MODEL` for the llama.cpp chat-completions endpoint. Both investigation prompts ask the model to be concise. Before every model request, the client queries `nvidia-smi` for the selected `LLAMA_GPU_INDEX` and subtracts VRAM attributed to the `llama-server` process; the remaining GPU usage must not exceed `LLAMA_GPU_OTHER_PROCESS_MAX_MB` (default `350`). Optional `LLAMA_REVIEW_GPU_OTHER_PROCESS_MAX_MB` overrides this inclusive maximum for investigation reviews only; the test script sets it to `1749`, blocking at 1750 MB. If `nvidia-smi` is missing, its output is invalid, or the limit is exceeded, the request is blocked. `LLAMA_READ_TIMEOUT_SECONDS` sets the general read timeout; optional `LLAMA_REVIEW_READ_TIMEOUT_SECONDS` overrides it only for reviewer-model requests. `LLAMA_MAX_TOKENS` sets the output limit; the server controls its context window at startup. `TIMEZONE` selects the local calendar day; it defaults to `Europe/Berlin` and correctly handles 23- and 25-hour daylight-saving days. `DATA_DIR` and `REPORTS_DIR` may point to alternate artifact roots.

## Daily ingestion

```sh
python -m modules.pull_data --day 2026-01-15
```

The command queries only the requested local day and configured sensor IDs. The Flux query has no aggregation or fill operation. Raw source records and the processed normalized Parquet used by visualization are retained under `data/YYYY-MM-DD/`. Results are written once to:

```text
data/YYYY-MM-DD/raw_day.parquet
data/YYYY-MM-DD/normalized_day.parquet
reports/YYYY-MM-DD/data_quality_report.json
```

An existing day directory causes the command to stop before writing. This intentionally prevents a rerun from replacing previously archived raw data; archive or remove a day only through an explicit operator action.

`raw_day.parquet` preserves each source record as JSON plus a tagged scalar representation (`value_type`, and one type-specific value column). This retains integer, floating-point, boolean, string, and null values without coercing them into a shared type. Source records are never interpolated, smoothed, or aggregated. `normalized_day.parquet` is the processed visualization input and is never regenerated over an existing day archive.

`normalized_day.parquet` is long-form: one row per sensor and 15-minute bin, including bins with no measurement. Numeric and boolean values use distinct typed columns; if several regular readings fall into a bin, the last timestamped source value represents that bin. Event payloads remain lists of their timestamped source values within a bin. The `status` column is `measured`, `missing`, or `interpolated`. Because Home Assistant records state changes rather than repeated unchanged values, numeric and boolean states carry forward until the next recorded change, including from the preceding day's normalized artifact when available. PV retains its special nighttime zero-fill behavior; event sensors are not filled. Interpolated rows record their source timestamp and method. Gaps before any known state remain missing; raw Parquet is never altered. Without an explicit availability/heartbeat signal, a held state cannot distinguish an unchanged sensor from one that stopped reporting.

Regenerate only derived daily files from an existing immutable raw archive with:

```sh
python -m modules.pull_data --day 2026-10-24 --reprocess-from-raw
```

To refresh an already archived day from InfluxDB using the current registry, run:

```sh
python -m modules.pull_data --day 2026-10-24 --refresh-from-influx
python -m modules.mathematics --day 2026-10-24
```

This explicit operation archives the previous `raw_day.parquet` under `raw_revisions/` before replacing the active raw, normalized, and quality artifacts. It is intended for a deliberate historical backfill after registry changes; it requires the day to be archived already and the source data to remain available in InfluxDB. Repeat for each day in the week, then regenerate its weekly features:

```sh
python -m modules.weekly_aggregation.aggregation --end-date 2026-10-25
```

The quality report counts missing grid bins and density for numeric and boolean sensors, flags Tukey-IQR outlier candidates without changing them, and marks possible outages when no measurements exist, at least 50% of bins are missing, or a missing run lasts 60 minutes or longer. These are explicit heuristics, not a diagnosis. Event sensors have no fixed sample cadence, so their missingness, density, quality score, and outage status are reported as not applicable; an empty event bin is not treated as a sensor failure.

Unit tests use synthetic records and do not require InfluxDB credentials or a running service.

## Daily features

```sh
python -m modules.mathematics --day 2026-01-15
```

The mathematics module reads only `normalized_day.parquet` and `data_quality_report.json`. It writes `daily_features.json` alongside the quality file. Entity grouping and analysis selection use metadata embedded in Parquet; adding rooms, sensors, energy sources, or technical entities starts with a registry entry in the selected configuration directory.

To inspect a Parquet file, use PyArrow from the project environment; `normalized_day.parquet` stores numeric values in the typed `value_int` or `value_float` columns:

```sh
.venv/bin/python -c 'import pyarrow.parquet as pq; t = pq.read_table("data/2026-10-24/normalized_day.parquet", filters=[("entity_id", "=", "example_energy_pv_power")]); print(t.select(["_time", "value_int", "value_float", "status", "interpolation_method"]).to_pylist())'
```

Each emitted metric is an object containing `value`, `records_used`, `data_quality_score`, `missing_percentage`, and `interpolated_percentage`. Event sensors have no fixed cadence, so cadence-based quality percentages and score are `null` where not applicable.

Daily features also contain `system_patterns`: room-temperature change rates during and outside heat requests, the room/outdoor temperature difference, and flow/return temperature spread while the heat request is on versus off. These comparisons use timestamp-aligned valid temperature values, including carried-forward states; interval/sample counts accompany the results. Weekly features retain these daily patterns under `system_patterns_by_day` so changes across the week remain visible. They are observational patterns, not proof of causation.

`system_patterns.configured_heating_curve` contains the configured outdoor/flow-temperature setpoints from the selected `mathematics.toml`. `heating_curve_comparison` compares timestamp-aligned flow and outdoor temperatures during active heating, reporting actual-minus-setpoint deviations by outdoor-temperature segment and sample count. It does not extrapolate beyond the configured curve range; small samples are not a basis for a general recommendation.

Example sensor IDs are fictional. Refresh historical data from Influx to make archived analyses use a changed registry; reprocessing old normalized files alone does not replace previously collected sensor values.
The comparison also reports compressor-speed summaries for the same aligned active-heating samples, including mean and minimum positive observed speed by outdoor-temperature segment. Repeated low speed alongside a flow temperature above the curve may be consistent with a minimum-load limit, but does not prove that cause without the configured compressor minimum.

After the daily quality gate passes, `start.sh` generates `reports/daily_report_YYYY-MM-DD.json` and a separate `reports/room_response_report_YYYY-MM-DD.json`. The focused room-response prompt compares the morning room curves and uses the existing response approximation; the daily prompt also receives that approximation as context. Successful reports are reused on subsequent runs; fallback reports can be retried when the model server recovers.

Normalization fills PV with zero before its first daily measurement and after its final measurement when that value is at or below `interpolation.pv_night_max_watts` (default `20 W`). It does not zero-fill interior PV gaps. SoC gaps bounded by numeric measurements are interpolated linearly; neither sensor is extrapolated past its available measurement boundaries except for the defined PV nighttime zero fill.

ROOM temperature summaries use population standard deviation. Thermal phases are contiguous temperature trends that meet configured rate and duration thresholds; gaps above the configured limit split phases. Technical state runtime is the duration of observed `true` bins, with a final active run bounded by the end of the day. Flow and return readings are paired by timestamp. ENERGY `total` is the sum of recorded samples, not a time-integrated physical energy quantity.

## Local Dashboard

```sh
./scripts/dashboard.sh
```

Open `http://127.0.0.1:8000`. In week mode, **Vorige Kalenderwoche aktualisieren** and **Aktuelle Kalenderwoche aktualisieren** re-fetch archived days from InfluxDB, preserve raw revisions, and regenerate daily/weekly analyses. The current-week action only processes dates through today in the configured timezone; future weeks are rejected. The day view can switch between the full-day chart and a 02:00–09:00 comparison of all room curves, with a matching separate room-response interpretation. API routes include `/api/history`, `/api/day/YYYY-MM-DD`, `/api/week/YYYY-MM-DD`, `/api/refresh-week`, and `/api/investigations`; date reads retain the 365-day limit. Low-quality days are persisted as `visualization_status.json`, shown with a warning, and have existing interpretations suppressed.

Write routes, including week refresh and daily investigations, allow only client addresses inside `WRITE_ALLOWED_CIDRS`. The default permits loopback only; configure the trusted local subnet explicitly for LAN use. The application checks the connection source address and does not use arbitrary forwarded-IP headers for authorization.

### Daily investigation MVP

Select a day and enter a question in the dashboard. The API reads only that day's validated `daily_features.json` and `normalized_day.parquet`, checks the existing quality gate, and includes only sensor rows present in the entity registry. Full evidence is retained in SQLite, while model prompts use representative per-sensor samples (including endpoints, numeric extrema, state transitions, and evenly spaced points) plus status counts to reduce request size for context-limited models. All registered evidence references remain available for citations. It does not expose arbitrary Influx queries or raw source-record JSON to the models. The selected `system_description.md` is provided separately as operator context, not as measured evidence; the operator must verify it for their installation. The configured `LLAMA_ANALYZE_MODEL` (default alias `llama_analyze`) produces structured observations, hypotheses, evidence references, proposed tests, and open questions; `LLAMA_REVIEW_MODEL` (default alias `cascade-heavy`) independently reviews the result against the same evidence.

Set `LLAMA_REVIEW_RESPONSE_FORMAT=json_schema` to request llama-server's JSON-schema response format for reviews (default `text`). Responses are still validated locally. If a review response is invalid, the application logs the validation diagnostic and retries the review once with explicit format feedback, without repeating the analyst stage. A second invalid response fails the investigation and pauses the chronological pipeline. This constrains the format, not the factual quality of the review; unsupported schema requests and invalid responses remain errors.

Completed and failed investigations are stored in `data/investigations.sqlite3` with their question, evidence snapshot, model aliases, structured analysis, review, and error state. The dashboard can reopen investigations for the selected date. The new API routes are `POST /api/investigations`, `GET /api/investigations?target_date=YYYY-MM-DD`, and `GET /api/investigations/{id}`. Investigations outside the 365-day retention window or days that fail the quality gate are rejected. The VRAM gate runs separately before both the analyst and reviewer requests.

The day view shows queued investigation results separately from the legacy interpretation report. History labels distinguish investigation progress (`Prüfung`) from the independent report status (`Bericht`); a pending report does not mean the investigation is pending. A review verdict applies to the whole investigation, not automatically to each analyst claim.

## Calendar-week features

```sh
python -m modules.weekly_aggregation.aggregation --end-date 2026-10-14
```

The supplied date can be any day in the ISO calendar week. The aggregator uses Monday through Sunday and writes the weekly feature file under Sunday; this example produces `reports/2026-10-18/weekly_features.json` for 2026-10-12 through 2026-10-18. It prefers each day's `reports/YYYY-MM-DD/daily_features.json`; if absent, it can derive daily features from normalized Parquet plus the quality report. Missing dates are listed, count as 100% missing, and reduce weekly quality.

Energy totals sum the daily feature totals and retain their source units. The module does not infer kWh or integrate power without explicit unit and interval metadata. It has no InfluxDB or AI dependency.

## Weekly interpretation

```sh
python -m modules.interpretation.interpretation \
	--weekly-features reports/2026-10-18/weekly_features.json
```

Interpretation validates a Monday-through-Sunday weekly JSON and writes `reports/weekly_report_<Monday>_bis_<Sunday>.json`. It calls llama-server only when all seven daily features are available; incomplete weeks produce `status: insufficient_data` without an AI request. Complete-week prompts use the configured llama.cpp URL, model, and output-token limit. Existing successful reports are not generated again; fallback reports are retried if the weekly input changes or the model server becomes available.

The interpretation acts as an energy advisor and efficiency manager: it prioritizes numeric temperature and heating findings, relates them to runtime, cycles, flow/return and energy metrics when available, and proposes cautious control improvements with measurable checks. Data-quality percentages are a short caveat at the end, not the main finding. It must not claim a time-based correlation when the feature data does not contain the needed timing.

## Registry

The registry API and validation rules are documented in [docs/migration-guide.md](docs/migration-guide.md).