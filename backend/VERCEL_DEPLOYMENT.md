# NeuralIR Studio Pro V3 - Vercel Deployment Guide

## Overview

NeuralIR Studio Pro V3 is a hybrid search and research platform for the ESCI (E-commerce Search Challenge) dataset. It combines dense retrieval, cross-encoder reranking, and RAG-based answer generation.

## Architecture

- **Frontend**: Static HTML/CSS/JS (deployable to Vercel)
- **Backend**: Python-based search engine with ML models (requires separate deployment)
- **Data**: ESCI dataset (documents, queries, relevance judgments)

## Vercel Deployment (Frontend Only)

### Prerequisites

1. [Vercel CLI](https://vercel.com/docs/cli) installed: `npm i -g vercel`
2. Vercel account
3. Backend deployed separately (see Backend Deployment section)

### Quick Deploy

```bash
cd NeuralIR_Studio_Pro_V3
npm install
vercel --prod
```

### Manual Deploy Steps

1. **Install Vercel CLI**:
   ```bash
   npm i -g vercel
   ```

2. **Login to Vercel**:
   ```bash
   vercel login
   ```

3. **Deploy from project directory**:
   ```bash
   cd NeuralIR_Studio_Pro_V3
   vercel --prod
   ```

4. **Configure environment variables** (in Vercel dashboard):
   - No environment variables needed for frontend-only deployment

### Project Structure for Vercel

```
NeuralIR_Studio_Pro_V3/
├── index.html          # Main entry point
├── styles.css          # Styling
├── app.js              # Frontend application logic
├── data/               # Static data files
│   ├── documents.js    # ESCI documents
│   ├── queries.js      # ESCI queries
│   └── qrels.js        # Relevance judgments
├── vercel.json         # Vercel configuration
└── package.json        # Project metadata
```

## Backend Deployment (Required for Full Functionality)

The Python backend (`search.py`) requires ML models that are too large for Vercel serverless functions. Deploy separately to:

### Option 1: Railway/Render/Fly.io (Recommended)

1. **Create a new service** on Railway, Render, or Fly.io
2. **Set environment variables**:
   ```
   OPENROUTER_API_KEY=your_openrouter_key
   OPENROUTER_MODEL=openrouter/free
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements-search.txt
   ```
4. **Run the server**:
   ```bash
   python search.py
   ```

### Option 2: Docker Deployment

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements-search.txt .
RUN pip install -r requirements-search.txt

COPY . .
EXPOSE 8000
CMD ["python", "search.py"]
```

### Option 3: Google Cloud Run / AWS Lambda (with container)

Use the Docker approach above and deploy as a container.

## Connecting Frontend to Backend

After deploying the backend, update `vercel.json`:

```json
{
  "routes": [
    {
      "src": "/api/(.*)",
      "dest": "https://YOUR_BACKEND_URL/api/$1"
    }
  ]
}
```

Or set the backend URL in the frontend (app.js) by modifying the API base URL.

## Data Files

The ESCI dataset files (`documents.js`, `queries.js`, `qrels.js`) are included in the `data/` folder and deployed as static assets. For larger datasets, consider:

1. **Vercel Blob Storage** for large JSON files
2. **CDN** for data files
3. **Database** (PostgreSQL, MongoDB) for production scale

## Environment Variables

### Frontend (Vercel)
No environment variables required for static deployment.

### Backend (Separate deployment)
```env
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_MODEL=openrouter/free
```

## Performance Considerations

1. **Static Assets**: All frontend files are cached with long TTL
2. **API Routes**: Proxied to backend - ensure backend has adequate resources
3. **ML Models**: Backend loads models on-demand; consider pre-warming for production

## Troubleshooting

### Common Issues

1. **CORS Errors**: Backend must allow requests from Vercel domain
2. **Large Payloads**: Vercel has 4.5MB limit for serverless functions
3. **Timeout**: Backend requests may timeout on cold starts

### Debugging

1. Check Vercel function logs: `vercel logs`
2. Check backend logs in your hosting platform
3. Use browser dev tools to inspect network requests

## Security

- API keys only in backend environment variables
- Frontend makes requests to backend only
- No sensitive data in client-side code

## Monitoring

- Vercel Analytics for frontend performance
- Backend monitoring (logs, metrics) on your hosting platform
- OpenRouter usage dashboard for API costs

## Cost Optimization

- Vercel: Free tier sufficient for static frontend
- Backend: Pay for compute time only
- OpenRouter: Free models available, paid models for higher quality

## Support

For issues with:
- Vercel deployment: [Vercel Docs](https://vercel.com/docs)
- Backend: Check Python dependencies and model availability
- OpenRouter: [OpenRouter Docs](https://openrouter.ai/docs)