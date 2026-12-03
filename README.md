# NLP — NeuralIR Studio

NeuralIR Studio is an ESCI information-retrieval project with a static browser interface, a Python search API, source datasets, and experiment notebooks.

## Repository layout

```text
NLP/
├── backend/       Python API, dependencies, Dockerfile and deployment notes
├── frontend/      Vercel static site and browser dataset
│   └── data/      documents.js, queries.js, qrels.js
├── notebooks/     Experiment and RAG notebooks
├── raw_data/      Original ESCI.ALL, ESCI.QRY and ESCI.REL
└── results/       Local experiment output directory (not committed)
```

## Deploy the interface to Vercel

1. Import `kacem001/NLP` in Vercel.
2. Set **Root Directory** to `frontend`.
3. Choose the **Other** framework preset. The site is static; no build command is needed.
4. Deploy.

The interface and the processed ESCI dataset are static assets. Experiment metrics and rankings appear only after results are imported or made available through the backend.

## Run the Python API locally

From `backend/`, install `requirements-search.txt`, copy `.env.example` to `.env`, set the OpenRouter key if using that provider, then run:

```powershell
python search.py
```

The server listens on `0.0.0.0` and uses `PORT` (default `8000`). Open `http://localhost:8000`. For the Docker setup, see [`backend/BACKEND_DEPLOYMENT.md`](backend/BACKEND_DEPLOYMENT.md).

## Full search deployment

Vercel hosts the frontend, not the long-running Python/ML API. Host the API separately on a service that supports persistent Python processes and sufficient RAM/disk for the models. Set `ALLOWED_ORIGINS` to the exact Vercel origin. Configure a Vercel rewrite for `/api/*` to that backend URL as described in [`backend/VERCEL_DEPLOYMENT.md`](backend/VERCEL_DEPLOYMENT.md).

Live experiment retrieval also requires the notebook-generated `results/` files. They are intentionally excluded from this Git repository: the local results folder is about 2.2 GB. Put the required run under `results/` on the backend host, or use an external storage solution; the `.gitkeep` does not contain experiment data.

## Notebooks and data

- [`notebooks/NeuralIR_Studio_ESCI_Hybrid_Complete.ipynb`](notebooks/NeuralIR_Studio_ESCI_Hybrid_Complete.ipynb): retrieval experiment.
- [`notebooks/NeuralIR_Studio_ESCI_Hybrid_All300_RAG.ipynb`](notebooks/NeuralIR_Studio_ESCI_Hybrid_All300_RAG.ipynb): RAG experiment.
- `frontend/data/`: processed dataset loaded by the browser and Python API.
- `raw_data/`: original ESCI source files.

Do not commit `.env` files or API keys.
