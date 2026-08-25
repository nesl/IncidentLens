# IncidentLens

IncidentLens infers city-scale incidents from streams of heterogeneous urban
observations. It consumes normalized `REPORT` JSON objects, converts each report
into semantic evidence, maintains competing source hypotheses over space and
time, and emits low-level incident predictions and optional incident
compositions.

The implementation paper is available at
[`docs/incidentlens.pdf`](docs/incidentlens.pdf). Reading it is not required to
install or run the software.

The static project website lives in [`docs/`](docs/) and is ready to publish
with GitHub Pages by selecting **Deploy from a branch**, the default branch,
and the `/docs` folder in the repository's Pages settings.

## Repository roles

IncidentLens is one part of a three-repository workflow:

- `urban-observations` defines the normalized `REPORT` contract and collects raw
  observations.
- `incidentlens` contains the streaming detector and baseline implementations.
- `incidentlens-benchmarks` contains synthetic generation, real-data replay,
  labels, experiment orchestration, and evaluation.

IncidentLens does not read the raw Urban Observations archive directly. The
benchmark emitters convert synthetic or real source files into normalized
reports and send them to IncidentLens over a local TCP socket.

```text
raw or synthetic files
        │
        ▼
benchmark emitter ── normalized REPORT JSONL ──► IncidentLens :8765
                                                    │
                                                    ├── semantic observation model
                                                    ├── source hypotheses
                                                    ├── clustering and prediction
                                                    └── result JSON files
```

## Requirements

- Python 3.10 or newer
- An OpenAI API key for the full IncidentLens model
- Enough local storage for caches and experiment results
- Optional: Neo4j for the legacy tool/MCP workflows
- Optional: CUDA for faster embedding and vision models

The lightweight unit tests and command help do not contact paid APIs.

## Install the paired repositories

Clone all three repositories as siblings and use one virtual environment:

```text
incidentlens-workspace/
├── urban-observations/
├── incidentlens/
└── incidentlens-benchmarks/
```

From `incidentlens-workspace/`:

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

python -m pip install --no-deps -e ./urban-observations

python -m pip install -r ./incidentlens/requirements.txt
python -m pip install --no-deps -e ./incidentlens

python -m pip install -r ./incidentlens-benchmarks/requirements.txt
python -m pip install --no-deps -e ./incidentlens-benchmarks
```

Installing Urban Observations with `--no-deps` is sufficient here because
IncidentLens uses its `observation_contract` package, not its acquisition jobs.

## Configure IncidentLens

From the `incidentlens/` directory:

```bash
cp config.example.json config.json
cp .env.example .env
chmod 600 config.json .env
```

Edit `.env`:

```dotenv
OPENAI_API_KEY=your_openai_api_key
NEO4J_PASSWORD=your_neo4j_password
LANGSMITH_API_KEY=
INCIDENTLENS_RUNTIME_ROOT=/absolute/path/to/incidentlens-runtime
INCIDENTLENS_RESULTS_ROOT=/absolute/path/to/incidentlens-results
INCIDENTLENS_OBSERVATION_CACHE_ROOT=/absolute/path/to/incidentlens-cache/by_incident
INCIDENTLENS_REAL_OBSERVATION_CACHE_ROOT=/absolute/path/to/incidentlens-cache/real_data
```

`LANGSMITH_API_KEY` may remain empty. A Neo4j password is needed only by the
Neo4j-backed tool workflows, but it must have a value because the example
configuration references it.

Load the file in every terminal used for a run:

```bash
set -a
. ./.env
set +a
export URBAN_SYSTEM_CONFIG="$PWD/config.json"
```

Secrets remain in `.env`. `config.json` contains `${VARIABLE}` references and
is ignored by Git. Missing environment variables produce an error naming the
missing variable.

## Writable directory layout

All runtime storage can be outside the repository:

```text
${INCIDENTLENS_RUNTIME_ROOT}/
├── outputs/
├── temp/
├── hypotheses/
├── incidents/
└── model_cache/

${INCIDENTLENS_OBSERVATION_CACHE_ROOT}/<batch>/<incident>/...
${INCIDENTLENS_REAL_OBSERVATION_CACHE_ROOT}/<source>/YYYYMMDD/...
${INCIDENTLENS_RESULTS_ROOT}/<method>/<experiment>/<incident-or-date>/...
```

The command-line options `--runtime-root`, `--results-root`,
`--observation-cache-root`, and `--real-observation-cache-root` override the
configured paths for one run. Propagation, clustering, and source-constraint
models tracked under `detection/` are read-only repository assets.

## Test the installation

From `incidentlens/` with the shared environment activated:

```bash
python -m unittest discover -s tests -v
python -m detection.full_pipeline --help
```

The tests exercise the baseline interface and configurable runtime paths. They
do not require configuration, databases, model downloads, or API calls.

## Run IncidentLens manually

IncidentLens is a streaming server. Start it first from `incidentlens/`:

```bash
python -m detection.full_pipeline \
  --incident-types detection/filtered_incidents.txt \
  --baseline incidentlens
```

It listens on `127.0.0.1:8765` and waits for a benchmark emitter. The incident
type file is required and must contain one allowed type per line.

In a second terminal, activate the same environment and run an emitter from the
benchmark repository. For example, after generating synthetic data:

```bash
cd ../incidentlens-benchmarks
python -m evaluation.synthetic_emitter \
  --batch-root /absolute/path/to/simulator-output/smoke \
  --emit-to-socket \
  --wait-for-socket-ack \
  --no-display-ground-truth \
  --no-display-sensor-locations
```

The emitter sends one newline-delimited report at a time and waits for an ACK
after IncidentLens finishes processing it. The benchmark README documents data
generation, automated paired runs, real-data replay, and evaluation.

For a local protocol smoke test without OpenAI calls, run the direct-observation
baseline with the heuristic observation model:

```bash
python -m detection.full_pipeline \
  --incident-types detection/filtered_incidents.txt \
  --baseline direct_observation \
  --observation-model-backend heuristic
```

The heuristic backend is intended for installation and socket testing, not for
reproducing the reported IncidentLens model results.

## Optional visualization

The detector can send layers to its local map server. Start it from the
IncidentLens repository root:

```bash
python -m detection.visualization.server
```

The pipeline continues with its local grid configuration when this server is
not running; visualization requests may log connection warnings.

## Outputs

Important per-run files include:

- `low_level_results.json`: accepted low-level incident predictions
- `high_level_results.json`: incident-composition predictions when enabled
- `timing.json` and pipeline timing JSONL files: runtime measurements
- runtime hypothesis and candidate-incident JSON/JSONL files under
  `${INCIDENTLENS_RUNTIME_ROOT}`

Evaluation code and authoritative labels intentionally live in
`incidentlens-benchmarks`, so the detector cannot inspect ground truth while it
runs.

## Troubleshooting

- `No module named observation_contract`: install `urban-observations` from the
  sibling checkout with the editable-install command above.
- `Required configuration environment variable is not set`: load `.env` with
  `set -a; . ./.env; set +a`.
- Emitter connection refused: start `detection.full_pipeline` before the
  emitter and confirm port `8765` is free.
- Model or CUDA memory errors: run on CPU or disable optional anomaly models;
  the complete model stack can require substantial memory.
- Paths unexpectedly resolve inside another repository: set
  `URBAN_SYSTEM_CONFIG` to an absolute `config.json` path.
