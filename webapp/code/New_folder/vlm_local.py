import base64, requests, cv2
import numpy as np
import torch
from PIL import Image

# Global variable to hold the CLIP model so it doesn't reload every frame
CLIP_CACHE = {"model": None, "proc": None}

def load_clip():
    if CLIP_CACHE["model"] is None:
        try:
            from transformers import CLIPProcessor, CLIPModel
            model_id = "openai/clip-vit-base-patch32"
            CLIP_CACHE["model"] = CLIPModel.from_pretrained(model_id).to("cuda" if torch.cuda.is_available() else "cpu")
            CLIP_CACHE["proc"] = CLIPProcessor.from_pretrained(model_id)
            print("CLIP Model loaded successfully.")
        except Exception as e:
            print(f"CLIP Load Error: {e}")
    return CLIP_CACHE["model"], CLIP_CACHE["proc"]

# ── OpenAI 
def _vision_api(frame_rgb, prompt, api_key, endpoint, model):
    _, buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    b64    = base64.b64encode(buf).decode()
    ep     = (endpoint or "https://api.openai.com/v1").rstrip("/")
    hdrs   = {"Content-Type": "application/json"}
    if api_key.strip():
        hdrs["Authorization"] = f"Bearer {api_key.strip()}"
    r = requests.post(f"{ep}/chat/completions", headers=hdrs,
        json={"model": model, "max_tokens": 600,
              "messages": [{"role": "user", "content": [
                  {"type": "image_url",
                   "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                  {"type": "text", "text": prompt}
              ]}]}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

# ── CLIP zero-shot ────────────────────────────────────────────────
def _clip(frame_rgb, labels_str):
    try:
        # Safety check: if frame is None, return error and 0 score
        if frame_rgb is None:
            return "No frame provided", 0.0

        model, proc = load_clip()
        if model is None: 
            return "CLIP Model failed to load", 0.0 # Return TWO values

        labels = [l.strip() for l in labels_str.split(",") if l.strip()]
        if not labels: 
            return "No labels provided", 0.0 # Return TWO values

        image  = Image.fromarray(frame_rgb)
        inputs = proc(text=labels, images=image, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            logits = model(**inputs).logits_per_image
            probs  = logits.softmax(dim=1)[0].tolist()

        best_idx = np.argmax(probs)
        return labels[best_idx], probs[best_idx]

    except Exception as e:
        print(f"CLIP internal error: {e}")
        return f"Error: {str(e)}", 0.0 # Always return TWO values
    

# ── Public entry point ────────────────────────────────────────────
def run_vlm(frame_rgb, prompt, backend, api_key="", endpoint="", model="gpt-4o"):
    if frame_rgb is None:
        return "Run video first."

    if backend == "clip":
        res, score = _clip(frame_rgb, prompt or "car, bus, truck, motorcycle, person")
        return f"{res} ({score*100:.1f}%)" if isinstance(res, str) else res

    ep_map = {"openai": "https://api.openai.com/v1", "ollama": "http://localhost:11434/v1"}
    ep = endpoint.strip() or ep_map.get(backend, "https://api.openai.com/v1")
    try:
        return _vision_api(frame_rgb, prompt, api_key, ep, model)
    except Exception as e:
        return f"Error: {e}"