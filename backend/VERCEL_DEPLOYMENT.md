# Vercel deployment

Vercel serves the static frontend and processed dataset. It does **not** run this project's long-lived Python server or load its retrieval/generation models.

## Deploy the frontend

1. Import the `kacem001/NLP` GitHub repository in Vercel.
2. Set the project **Root Directory** to `frontend`.
3. Select **Other** as the framework preset.
4. Leave the build command empty and deploy the static files.

The frontend data files are under `frontend/data/` and are included in this project root. Vercel deploys automatically when changes are pushed to the connected GitHub branch.

## Connect a separately hosted backend

Deploy `backend/search.py` as a persistent Python service on a host with enough RAM and disk for its models. Configure that host to fetch Git LFS objects; the results are stored in the repository-level `results/` directory. The frontend's existing automatic import will load the results from the backend API once the rewrite is configured.

After you have a backend URL, add a rewrite to `frontend/vercel.json`, replacing the example hostname:

```json
{
  "rewrites": [
    {
      "source": "/api/:path*",
      "destination": "https://YOUR-BACKEND-HOST.example/api/:path*"
    }
  ]
}
```

Set the backend environment variable `ALLOWED_ORIGINS` to the exact Vercel origin (for example, `https://your-project.vercel.app`). Do not put the OpenRouter API key in Vercel frontend variables or browser code; configure it only on the backend.

Experiment results are stored through Git LFS. Configure Git LFS support for the backend host so it checks out those files. Search still requires the separate Python backend; Vercel does not run the model inference service.
