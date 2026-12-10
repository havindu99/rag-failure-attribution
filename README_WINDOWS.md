# Running on Windows (PowerShell)

```powershell
cd "C:\Users\SK COMPUTERS\Downloads\rag-eval-project"
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt huggingface_hub
python scripts/00_download_models.py --all     # GGUF models (not included in the zip)
python run_all.py --list
python run_all.py --steps tests                # quick sanity check, no LLM
python run_all.py --steps retrieval,analysis,figures,report   # reuses the stored generation results
streamlit run app/demo_app.py                  # interactive demo
```

Notes
- `llama-cpp-python` compiles C++ on install; if `pip install` fails, install "Visual Studio Build Tools" (C++ workload) or use a pre-built wheel:
  `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`
- Generation on CPU takes ~15-30 s per question for the 1.5B model; the stored results in `results/` let you rebuild everything else without it.
- Corpus fetch needs internet; the raw documents are already in `data/raw/`.
- To use a stronger model: set `ANTHROPIC_API_KEY` and see the README (AnthropicGenerator).
