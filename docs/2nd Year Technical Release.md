### Moose 0.1.0

- Release date: 2026-12-04
- Repository: https://github.com/DATAPACT/moose
- Release/tag: https://github.com/DATAPACT/moose/releases/tag/v0.1.0
- Version: 0.1.0, the same code as the PyPI package [`moose-annotate` 0.1.0](https://pypi.org/project/moose-annotate/0.1.0/) (published 2026-10-24), tagged at commit `18c2e39`
- Release owner/contact: Roberto Avogadro, SINTEF ([issues](https://github.com/DATAPACT/moose/issues))
- Previous version: N/A (new tool, first release)
- Status: beta

### Summary

Moose annotates personal data and privacy roles in text and tables with the W3C [Data Privacy Vocabulary (DPV)](https://w3c.github.io/dpv/), and can also type entities and table columns with NER types, schema.org, STI types or a user's own schema. An LLM finds and describes the mentions or columns; a small local model, [Laya](https://huggingface.co/convaiinnovations/laya), gives every probability, because LLMs are over-confident.

Moose is a new tool developed in DataPACT. It extends the LLM-based approach of Lion-Linker from entity linking to ontology-aware annotation and privacy analysis. It is available as an asynchronous REST API with a Streamlit dashboard, deployable with Docker Compose, and as a Python library (`moose-annotate`) that runs entirely on the user's machine.

The release is for data protection officers, data engineers and DataPACT pilot partners who need to find personal data in documents and datasets, map it to DPV, and produce privacy reports.

### Tool update

All changes in 0.1.0 since the start of the tool, by month. The pull requests are listed in the [repository](https://github.com/DATAPACT/moose/pulls?q=is%3Apr+is%3Amerged).

**December 2025 – January 2026**
- First version: asynchronous API with MongoDB job queue, Streamlit demo, API keys, Docker setup.
- Schema-specific endpoints and a vocabulary registry; type aliases in schemas.
- STI column types for table annotation; DPV two-step pipeline.
- Privacy and legal analysis with human-readable and machine-readable reports; more LLM providers.

**February – April 2026**
- Simplified NER and table request models; stricter validation of LLM responses ([#1](https://github.com/DATAPACT/moose/pull/1), [#2](https://github.com/DATAPACT/moose/pull/2)).
- Fine STI types ([#3](https://github.com/DATAPACT/moose/pull/3)).
- Ingestion of users' own schemas (BYO schema): preview and activation ([#4](https://github.com/DATAPACT/moose/pull/4)).
- Refreshed text-annotation interface; architecture diagram and documentation.

**October 2026**
- Partner vaults: each user's provider keys are encrypted with a key only their API tokens or recovery code can unlock; invitations; Keycloak account login and an administrator role ([#6](https://github.com/DATAPACT/moose/pull/6)).
- Job results encrypted at rest ([#7](https://github.com/DATAPACT/moose/pull/7)).
- Shared models chosen by an administrator, with the operator's provider key stored encrypted; cost and token usage recorded in every job response.
- DPV annotation in two steps, decided by a local "System 1" model (Laya): calibrated probabilities for mentions, columns and relations ([#8](https://github.com/DATAPACT/moose/pull/8) to [#13](https://github.com/DATAPACT/moose/pull/13)).
- Python library `moose-annotate`, imported as `moose`, published on PyPI ([#14](https://github.com/DATAPACT/moose/pull/14)).

**On `main` after 0.1.0, for the next release**

These changes are merged but are not in the PyPI package 0.1.0 ([#15](https://github.com/DATAPACT/moose/pull/15) to [#23](https://github.com/DATAPACT/moose/pull/23)): anonymisation (`Annotator.anonymise`, `POST /anonymise`) with calibrated confidence; annotation of long texts chunk by chunk; evaluation of schema.org table annotation on SOTAB and of anonymisation on TAB, with fixes of the main errors; a clearer definition of `dpv-pd:Name`. The Docker deployment built from `main` includes them.

### Requirements and compatibility

- Supported platforms/runtimes: Python 3.12 or newer; Docker with Docker Compose for the service; Linux and macOS.
- Dependencies/integrations:
  - An LLM provider. The library has clients for OpenRouter, Ollama and any OpenAI-compatible endpoint; the hosted service takes OpenRouter or OpenAI keys in user vaults and OpenRouter for the shared models.
  - MongoDB (job queue and store), started by Docker Compose.
  - Keycloak for account login and administration (optional for local development with `MOOSE_AUTH_ENABLED=false`).
  - Optional `laya` extra: PyTorch (CPU) and the Laya checkpoint (about 800 MB, downloaded from Hugging Face on first use). Without it, results have no probability (`"confidence": null`).
  - Bundled vocabularies: DPV / DPV-PD, coarse and fine NER types, STI types, schema.org subsets, GDPR references.
- Compatibility with previous versions: first release.
- Known limitations:
  - The API must run as a single process (`--workers 1`): user jobs run in the process that holds the user's vault key.
  - Probabilities come only from Laya.
  - Annotation quality depends on the chosen LLM.

### Upgrade and migration

No migration is needed: this is the first release. For an existing deployment, rerun `./scripts/deploy.sh` after pulling; it keeps the MongoDB data in `./data/mongo` and the user schemas in `./data/moose-user`. Back up `data/` and the env file first. Do not change `MOOSE_SECRET_KEY` after the shared provider key is stored, or enter the key again afterwards.

### Installation and deployment

**Docker (recommended)**

```bash
git clone https://github.com/DATAPACT/moose.git
cd moose
git checkout v0.1.0   # or stay on main for the latest changes
cp .env.example .env
# Set MOOSE_API_KEY and MOOSE_SECRET_KEY in .env before starting.
./scripts/deploy.sh
```

The script validates the configuration, creates the proxy network if missing, prepares the data folders, builds and starts all services and waits until they are healthy. Default endpoints, bound to loopback:

- API: `http://localhost:8000` (OpenAPI at `/openapi.json`, Swagger UI at `/docs`)
- Dashboard (Streamlit): `http://localhost:8501`

Then log in as an administrator on the dashboard's **Account** page and set up the shared models, as described in the [README](https://github.com/DATAPACT/moose#shared-models). For production behind Cloudflare Tunnel and with Keycloak, follow the [Cloudflare deployment](https://github.com/DATAPACT/moose#cloudflare-deployment) and [Account login](https://github.com/DATAPACT/moose#account-login-keycloak) sections.

**Local API only**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[api,dev]"
export MOOSE_API_KEY=<dev key>
export MOOSE_SECRET_KEY=<random secret>
uvicorn moose_api.main:app --host 0.0.0.0 --port 8000
```

**Python library**

```bash
pip install "moose-annotate[laya]==0.1.0"
```

See [docs/library.md](./library.md).

### Security, privacy, and data handling

- Moose processes texts and tables that may contain personal data. Text and table content is sent to the selected LLM provider; Laya runs locally. As a library, nothing passes through a Moose server: calls go from the user's process to the provider with the user's key.
- The service stores jobs and results in MongoDB; job results are encrypted at rest. User-ingested schemas are stored under `data/moose-user`. The operator is responsible for the retention, backup and deletion of this data.
- Users' provider keys are kept in personal vaults, encrypted with a data key that only the user's API tokens or recovery code unlock; the operator cannot read them ([design](./design/partner-keys.md)). The shared provider key is encrypted with `MOOSE_SECRET_KEY`.
- Jobs submitted with the shared `MOOSE_API_KEY` share one identity; users who need private jobs should use a vault token.
- In production: keep `MOOSE_BIND_ADDRESS=127.0.0.1`, publish only through Cloudflare Tunnel, protect the dashboard with Cloudflare Access, and rate-limit the API. Administration requires a Keycloak account with the `moose-admin` role. Do not commit `.env`.

### Documentation

- Tool description: https://github.com/DATAPACT/moose/blob/main/docs/README.md
- User guide: https://github.com/DATAPACT/moose/blob/main/README.md (all guides: [User documentation](./User%20documentation.md))
- API/technical reference: served at `http://localhost:8000/openapi.json` and `/docs`; library reference in [docs/library.md](./library.md)

### Demo and media

- Live demo: https://moose-ui.zooverse.dev/ (access for registered users)
- Demo video: N/A

## Acknowledgements

The development and integration of this tool was funded by the DataPACT project, EC Horizon Europe Grant Agreement No. 101189771 (https://cordis.europa.eu/project/id/101189771)
