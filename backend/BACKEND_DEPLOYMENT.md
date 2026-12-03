# NeuralIR Studio Pro V3 - Backend Deployment

## Quick Start for Railway/Render/Fly.io

### 1. Create a new service on your platform

### 2. Set Environment Variables
```
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/free
PORT=8000
```

### 3. Install Dependencies
```bash
pip install -r requirements-search.txt
```

### 4. Run the Server
```bash
python search.py
```

The server will start on port 8000 (or the PORT environment variable).

## Docker Deployment

### Build
```bash
docker build -t neuralir-backend .
```

### Run
```bash
docker run -p 8000:8000 \
  -e OPENROUTER_API_KEY=your_key \
  -e OPENROUTER_MODEL=openrouter/free \
  neuralir-backend
```

## Health Check Endpoint

The backend exposes a health check at `/api/health`:
```json
{
  "ready": true,
  "model": "openrouter/free",
  "provider": "openrouter"
}
```

## API Endpoints

- `POST /api/search` - Main search endpoint
- `POST /api/overview` - Get AI overview for search results
- `GET /api/experiment` - Get experiment metadata
- `GET /api/experiment/{filename}` - Get experiment files
- `GET /api/health` - Health check

## Required Files

The backend expects the following files in the working directory:
- `data/documents.js` - ESCI documents
- `data/queries.js` - ESCI queries  
- `data/qrels.js` - Relevance judgments
- `results/{run_id}/experiment/final_experiment_summary.json` - Experiment results
- `results/{run_id}/experiment/final_retrieval_config.json` - Retrieval config
- `results/{run_id}/experiment/best_bi_encoder.json` - Best bi-encoder
- Cross-encoder results (ettin150_reranked, ettin400_reranked)
- RAG results (rag_answers, rag_example_answer)

## Model Requirements

The backend downloads models on first run:
- Sentence transformers (Jina, Harrier) - ~1-2GB each
- Cross-encoders (Ettin 150M/400M) - ~500MB-1GB each
- Qwen 1.7B (optional, for local generation) - ~3-4GB

Ensure your deployment has:
- At least 8GB RAM (16GB recommended)
- GPU support for faster inference (optional but recommended)
- Sufficient disk space for model caching (~10GB)

## Scaling Considerations

- The backend uses threading for concurrent requests
- Model loading is synchronized with locks
- Consider running multiple instances behind a load balancer
- Pre-warm models on startup for production

## Monitoring

Check logs for:
- Model loading times
- Request latency
- Memory usage
- OpenRouter API errors