# Python backend deployment

The backend is a long-running Python HTTP server; host it separately from the Vercel static frontend. It binds to `0.0.0.0` and reads the listening port from `PORT` (default `8000`).

## Docker

From the repository root:

```bash
docker compose -f backend/docker-compose.yml up --build
```

Or build and run:

```bash
docker build -f backend/Dockerfile -t neuralir-backend .
docker run --rm -p 8000:8000 \
  -e OPENROUTER_API_KEY=your_key \
  -e OPENROUTER_MODEL=openrouter/free \
  -e ALLOWED_ORIGINS=https://your-project.vercel.app \
  -v ./results:/app/results:ro \
  neuralir-backend
```

Do not commit the API key. Configure it as a secret/environment variable on the hosting provider.

## Non-Docker service

Use the repository root as the service working directory, install `backend/requirements-search.txt`, and run:

```bash
python backend/search.py
```

Configure `PORT`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, and `ALLOWED_ORIGINS` in the provider dashboard. `ALLOWED_ORIGINS` is a comma-separated list of exact frontend origins.

## Experiment files are required for full retrieval

The backend serves the processed data from `frontend/data/`. It discovers notebook outputs from the repository-level `results/` directory. This repository does not include those results: the local collection is approximately 2.2 GB and may contain files exceeding GitHub's regular Git file-size limit. Copy the completed run to `results/` on the backend host or configure external storage. Without it, the API can start and report health, but saved rankings/metrics and live retrieval cannot work.

The API downloads transformer models on demand. Plan for several gigabytes of model cache and adequate memory; CPU-only inference may be slow. The frontend itself remains deployable to Vercel without the Python backend.
