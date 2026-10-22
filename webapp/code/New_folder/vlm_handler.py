import base64, requests, cv2
import numpy as np
from PIL import Image
import torch
import google.generativeai as genai

# --- CLIP Cache ---
CLIP_CACHE = {"model": None, "proc": None}

def load_clip():
    if CLIP_CACHE["model"] is not None: return CLIP_CACHE["model"], CLIP_CACHE["proc"]
    try:
        from transformers import CLIPProcessor, CLIPModel
        model_id = "openai/clip-vit-base-patch32"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(model_id).to(device)
        proc = CLIPProcessor.from_pretrained(model_id)
        CLIP_CACHE["model"], CLIP_CACHE["proc"] = model, proc
        return model, proc
    except Exception as e:
        print(f"CLIP Load Error: {e}")
        return None, None

# ── Google Gemini ──────────────────────────────────────────────────
def query_gemini(frame_rgb, prompt, api_key):
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        img = Image.fromarray(frame_rgb)
        response = model.generate_content([prompt, img])
        return response.text
    except Exception as e:
        return f"Gemini Error: {str(e)}"

# ── OpenAI ─────────────────────────────────────────────────────────
def query_openai(frame_rgb, prompt, api_key):
    try:
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        b64 = base64.b64encode(buf).decode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        payload = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            ]}]
        }
        r = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=60)
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"OpenAI Error: {str(e)}"

# ── CLIP (Local) ───────────────────────────────────────────────────
# RENAMED from query_clip to _clip to match webpage.py imports
def _clip(frame_rgb, labels_str):
    try:
        model, proc = load_clip()
        if model is None: return "CLIP Model not loaded", 0.0
        labels = [l.strip() for l in labels_str.split(",") if l.strip()]
        if not labels: return "No labels provided", 0.0
        img = Image.fromarray(frame_rgb)
        inputs = proc(text=labels, images=img, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits_per_image
            probs = logits.softmax(dim=1)[0].tolist()
        best_idx = np.argmax(probs)
        return labels[best_idx], probs[best_idx]
    except Exception as e:
        return f"CLIP Error: {str(e)}", 0.0

# ── Unified Entry Point ────────────────────────────────────────────
def run_vlm(frame_rgb, prompt, config):
    if frame_rgb is None: return "Run video first to capture a frame."
    
    backend = config.get('backend', 'clip').lower()
    api_key = config.get('api_key', '')

    if backend == 'google':
        return query_gemini(frame_rgb, prompt, api_key)
    elif backend == 'openai':
        return query_openai(frame_rgb, prompt, api_key)
    elif backend == 'clip':
        res, score = _clip(frame_rgb, prompt)
        return f"{res} ({score*100:.1f}%)" if isinstance(res, str) else res
    else:
        return "Invalid Backend configured."