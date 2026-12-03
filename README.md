# NLP - NeuralIR Studio Pro V3

**Complete Neural Information Retrieval Platform** for the ESCI (E-commerce Search Challenge) dataset.

## Repository Structure

```
NLP/
├── .github/workflows/          # CI/CD pipelines
├── data/                       # ESCI dataset (static, deployed to Vercel)
│   ├── documents.js            # 13.4 MB - Product documents
│   ├── queries.js              # 17 KB - Search queries
│   └── qrels.js                # 432 KB - Relevance judgments
├── NeuralIR_Studio_Pro_V3/     # Main application
│   ├── frontend/               # Vercel-deployable static site
│   │   ├── index.html
│   │   ├── styles.css
│   │   ├── app.js
│   │   └── vercel.json
│   ├── backend/                # Python search engine
│   │   ├── search.py
│   │   ├── personalization.py
│   │   ├── requirements.txt
│   │   ├── requirements-search.txt
│   │   ├── Dockerfile
│   │   └── docker-compose.yml
│   ├── VERCEL_DEPLOYMENT.md
│   ├── BACKEND_DEPLOYMENT.md
│   └── README.md
├── notebooks/                  # Jupyter notebooks
│   ├── NeuralIR_Studio_ESCI_Hybrid_All300_RAG.ipynb
│   └── NeuralIR_Studio_ESCI_Hybrid_Complete.ipynb
├── raw_data/                   # Original ESCI files
│   ├── ESCI.ALL                # 7 MB - Raw documents
│   ├── ESCI.QRY                # 9 KB - Raw queries
│   └── ESCI.REL                # 99 KB - Raw relevance
├── results/                    # Experiment outputs (NOT in Git - 2.2 GB)
│   └── .gitkeep
├── README_RUN_ALL.txt
├── .gitignore
└── README.md
```

## Quick Start

### 1. Frontend Only (Vercel - 2 minutes)

```bash
cd NeuralIR_Studio_Pro_V3
npm install
vercel --prod
```

### 2. Full Stack (Local Development)

```bash
# Backend
cd NeuralIR_Studio_Pro_V3
pip install -r requirements-search.txt
cp .env.example .env
# Edit .env with your OPENROUTER_API_KEY
python search.py

# Frontend (in another terminal)
cd NeuralIR_Studio_Pro_V3
npx serve .
# or open index.html directly
```

### 3. Docker (Full Stack)

```bash
cd NeuralIR_Studio_Pro_V3
docker-compose up --build
```

## What's Included

### Interface (NeuralIR_Studio_Pro_V3/)
- **Search & Research Studio** - Hybrid dense/sparse retrieval + cross-encoder reranking
- **Architecture Simulator** - Visual dataflow simulation
- **Experiment Dashboard** - 8 evaluation metrics (Recall, Precision, MRR, MAP, nDCG)
- **Personalized Search** - Profile-based reranking with history
- **RAG Answer Generation** - Qwen3-1.7B (local) or OpenRouter (cloud)

### Dataset (data/ + raw_data/)
- **ESCI Collection**: 300 queries, ~100K products, graded relevance (0-3)
- **Formats**: Raw (ESCI.ALL/QRY/REL) + Processed (data/*.js for frontend)

### Notebooks (notebooks/)
- **Hybrid_Complete.ipynb**: Full experiment pipeline
- **Hybrid_All300_RAG.ipynb**: RAG evaluation on all 300 queries

### Results (results/ - NOT tracked)
- Experiment outputs: rankings, metrics, comparisons, RAG answers
- 2.2 GB - Download separately or regenerate from notebooks

## Deployment

### Vercel (Frontend)
1. Push to GitHub
2. Import in Vercel
3. Deploy - automatic static deployment

### Backend (Required for Search)
Deploy separately to:
- **Railway** (recommended): `railway up`
- **Render**: Connect GitHub repo
- **Fly.io**: `fly deploy`
- **Docker**: Any container platform

Set environment variables:
```env
OPENROUTER_API_KEY=your_key
OPENROUTER_MODEL=openrouter/free
```

## Models Used

| Model | Type | Purpose |
|-------|------|---------|
| Jina v5 Nano/Small | Bi-encoder | Dense retrieval |
| Harrier 0.6B | Bi-encoder | Dense retrieval |
| BM25 | Sparse | Lexical retrieval |
| Ettin 150M/400M | Cross-encoder | Reranking |
| Qwen3-1.7B | LLM | Answer generation |

## Evaluation Metrics

- Recall@5, @10, @50
- Precision@5, @10
- MRR@10, MAP, nDCG@10

## License

MIT License

## Acknowledgments

- ESCI Dataset: Amazon E-commerce Search Challenge
- Models: Jina AI, Microsoft, Cross-Encoder, Qwen
- Infrastructure: Vercel, Hugging Face, OpenRouter