# Drone Vision Analyser — Web Demo

A web app that runs YOLOv8 / YOLO11 / YOLO26 side-by-side over an uploaded drone video, overlays detections with an FPS/latency HUD, tracks a GPS route on a map, lets the user query a VLM about the current frame, and generates PDF/CSV analytics reports.

## Which stack to run

| Folder | Stack | Notes |
|---|---|---|
| `code/demo/` | Gradio | Simplest — 3-model side-by-side inference, no VLM/map |
| `code/LLM_VLM/` | Gradio | Adds a Folium map + VLM chat via **local Ollama** (`gemma3:latest`) |
| **`code/New_folder/`** | Gradio | **Recommended** — multi-backend VLM (Gemini / OpenAI GPT-4o / local CLIP), FPDF reports, CSV export |
| `code/Streamlit/` | Streamlit | Same idea, rewritten in Streamlit, with OSRM real-road routing |

Pick one — running all four in parallel isn't the point, they're iterations of the same app. `New_folder/webpage.py` is the most complete.

## Setup

From the repo root:
```bash
pip install -r requirements.txt
```

Then, from inside whichever stack folder you're running:
1. Copy your trained `YOLO8.pt` / `YOLO11.pt` / `YOLO26.pt` weights into that same folder (models load relative to the script's own location — no path editing needed).
2. For the Gemini VLM backend (`New_folder`, `Streamlit`): `export GEMINI_API_KEY=your_key` (or on Windows, `set GEMINI_API_KEY=your_key`). Without it, switch `VLM_CONFIG["backend"]` to `"clip"` in `New_folder/webpage.py` to run fully offline.
3. For the Ollama VLM backend (`LLM_VLM`, `Streamlit`): have Ollama running locally with `gemma3:latest` pulled (`ollama pull gemma3`).
4. Run it:
   ```bash
   python webpage.py          # Gradio stacks
   streamlit run app.py       # Streamlit stack
   ```

## What was fixed here (vs. the original scripts)

- All hardcoded `E:/...` absolute model paths replaced with paths resolved relative to the script's own location.
- `New_folder/vlm_handler.py` had `genai.configure(api_key="")` hardcoded — this silently discarded whatever real key was passed in, so Gemini calls always failed. Fixed to use the actual key, sourced from `GEMINI_API_KEY`.
- Updated stale Gemini model IDs (`gemini-3.1-flash-lite-preview`, `gemini-pro`) to `gemini-2.5-flash`.
- `Streamlit/app.py`'s "Generate PDF" button was a no-op stub (just showed a success message) — implemented it properly with FPDF, matching what the Gradio stacks already do.
- Removed hardcoded institutional logo images from PDF/report headers — add your own under a `logos/` folder and wire them back into `b64img()` calls if you want branded reports.

## Known limitations (not fixed, just documented)

- No automated tests — verify by running each stack manually against a short sample video.
- The Ollama-based VLM/LLM path requires a local Ollama server; there's no error message guiding the user to start one if it's missing.
- Running all three YOLO models per frame in the same loop is CPU/GPU-bound — expect low FPS on modest hardware; this is a demo, not an optimized inference pipeline.
