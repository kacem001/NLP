NeuralIR Studio — Run All edition

1. Extract this ZIP into a new project directory, or over a backup copy of your original project.
2. Open NeuralIR_Studio_ESCI_Hybrid_Complete.ipynb with the existing CUDA Python environment (Sentence Transformers 5.4.1 / Transformers 5.7.0 used previously).
3. Run All. Each run creates a fresh results/<fingerprint> directory. All model scores are recalculated; old outputs are not moved, imported, or reused. The notebook itself contains every storage and visualization helper. No migration command.
4. After the final report is saved, open NeuralIR_Studio_Pro_V2/.env (copy .env.example if needed) and set your own OpenRouter key. No secret included.
5. From NeuralIR_Studio_Pro_V2 run python search.py and open http://127.0.0.1:8000. The interface selects the newest completed experiment. Reload the page after a new experiment.

Results folders: dataset/, bi_encoder/{jina_v5_nano,jina_v5_small,harrier}/, hybrid/{jina_v5_nano,jina_v5_small,harrier}/, cross_encoder/{ettin150,ettin400,common}/, sparse/bm25/, rag/qwen3_1_7b/, comparisons/, experiment/, interactive_searches/.

Profiles: neutral preserves original order; alpha defaults to 0.35. Try floating shelf with Technology and Home & living or duck with Toys & family and Pets. Separate browser histories; no personalized relevance labels. AI Overview is a separate request after documents render.

No old model fine-tuning or changed scientific metrics. Full model execution and real OpenRouter requests must be tested locally. Model downloads/cache and large result exports require disk space.
