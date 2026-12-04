<div class="tool-header">
  <h1>Moose</h1>
  <img src="./images/SINTEF_logo-JPG-blue-RGB.jpg" alt="SINTEF logo" width="220">
</div>

## **General Description**
Moose is a Python-based async API and Streamlit demo that uses large language models (LLMs) to perform ontology-aware text annotation, tabular semantic typing, schema ingestion, and privacy analysis. It supports semantic targets such as coarse and fine NER types, DPV / DPV-AI, STI, and curated schema.org vocabularies, and can be used for dataset enrichment, schema onboarding, and compliance-oriented analysis within DATAPACT workflows.

## **Related Compliance aspects**

- Data/AI pipeline step implementation for semantic enrichment and privacy-aware analysis

## **Main Goal/Functionalities**
- LLM-assisted text annotation, tabular typing, and column-property prediction
- Multi-ontology support across NER-derived schemas, DPV / DPV-AI, STI, and schema.org subsets
- Outputs suitable for dataset enrichment, schema onboarding, and privacy-report generation

## **Architecture**

![Moose Architecture](./images/moose-architecture-placeholder.svg)

## **Component Definition**
Moose is a modular service that accepts text and tabular inputs, resolves the requested schema or vocabulary, and runs async jobs through FastAPI-backed workers using configurable LLM providers. It integrates bundled ontologies, policy packs, privacy profiles, and user-ingested schemas to produce annotation outputs, column-typing predictions, schema-ingest artifacts, and machine-readable privacy reports for downstream processing.

## **Screenshots**

![Moose Demo](./images/moose-readme.png)

## **Commercial Information**

| Organisation (s) | License Nature | License |
|------------------|----------------|---------|
| SINTEF | Open Source | Apache License 2.0 |

## **Expected KPIs**

| What (types) | How (Process) | Values |
|--------------|----------------|--------|
| **Multi-Ontology & Entity Type Support** | Demonstrated entity linking experiments using different ontology or semantic schemas. Validation includes configurable ontology selection and output aligned with ontology identifiers (e.g., URI, QID). | Support for at least 3 semantic targets such as: **schema.org** (general semantic vocabulary), **DPV / DPV-AI** (privacy and AI domain ontology), and **NER-derived type schema** with both coarse categories (e.g., Person, Organization, Location) and fine-grained entity types |

## **Related Project Links**
| Project Links |
| ------------- |
| Software GitHub Repository (Moose) <https://github.com/DATAPACT/moose> |

## **How To Install**
Moose runs as a service with Docker Compose (API, Streamlit dashboard, MongoDB), or as a Python library (Python 3.12 or newer).

### Detailed steps

1. Clone the repository and create the configuration:
   ```bash
   git clone https://github.com/DATAPACT/moose.git
   cd moose
   cp .env.example .env
   ```
2. Set `MOOSE_API_KEY` and `MOOSE_SECRET_KEY` in `.env`, for example with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. For local use without Keycloak, set `MOOSE_AUTH_ENABLED=false`.
3. Build and start all services:
   ```bash
   ./scripts/deploy.sh
   ```
4. Open the dashboard at `http://localhost:8501` and the API at `http://localhost:8000/docs`.
5. As an administrator, set up the shared models on the dashboard's **Account** page ([Shared models](../README.md#shared-models)).

For production behind Cloudflare Tunnel with Keycloak login, see [Cloudflare deployment](../README.md#cloudflare-deployment) and [Account login](../README.md#account-login-keycloak).

To use Moose as a library instead:

```bash
pip install "moose-annotate[laya]"
```

## **How To Use**

From the dashboard: annotate text or tables, ingest your own schema, run a privacy analysis and download the reports (`.md` and `.json`).

From the API, with the header `X-API-Key`: list schemas (`GET /schemas`), annotate text or tables, analyse privacy, anonymise (`POST /anonymise`) and poll the job. All calls are shown with `curl` in [Core Usage](../README.md#core-usage-curl).

From Python:

```python
import os
from moose import Annotator, OpenRouterClient

moose = Annotator(OpenRouterClient(api_key=os.environ["OPENROUTER_API_KEY"], model="openai/gpt-oss-120b"))
moose.annotate_text("Thanks, Luca Bianchi. Your customer ID is USR 661 204.")
```

More in [docs/library.md](./library.md).

## **Other Information**

Moose includes bundled semantic, legal, and policy assets under `src/moose/data` together with sample schema-ingest payloads under `examples/schema_ingest_samples`.

Current version: 0.1.0 ([release](https://github.com/DATAPACT/moose/releases/tag/v0.1.0), PyPI [`moose-annotate` 0.1.0](https://pypi.org/project/moose-annotate/0.1.0/), [2nd Year Technical Release](./2nd%20Year%20Technical%20Release.md)). The `main` branch also contains the anonymisation mode, for the next release. Live demo: <https://moose-ui.zooverse.dev/> (registered users). Contact: Roberto Avogadro, SINTEF.

## **OpenAPI Specification**

Available from the running service at `http://localhost:8000/openapi.json`.

## **Additional Links**

| Additional Links |
| ------------- |
| Root project README [../README.md](../README.md) |
| Schema ingest samples [../examples/schema_ingest_samples/README.md](../examples/schema_ingest_samples/README.md) |
| [User documentation](./User%20documentation.md) |
| [2nd Year Technical Release](./2nd%20Year%20Technical%20Release.md) |
| [2nd Year Release Summary](./2nd%20Year%20Release%20Summary.md) |
