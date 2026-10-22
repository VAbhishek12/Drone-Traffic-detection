import base64, requests, io
from PIL import Image

def run_vlm_ollama(frame_rgb, prompt, model_name="gemma3:latest"):
    if frame_rgb is None: return "No image captured."
    
    pil_img = Image.fromarray(frame_rgb)
    buff = io.BytesIO()
    pil_img.save(buff, format="JPEG")
    img_str = base64.b64encode(buff.getvalue()).decode("utf-8")

    try:
        r = requests.post("http://localhost:11434/api/generate", 
                          json={"model": model_name, "prompt": prompt, "images": [img_str], "stream": False}, timeout=150)
        return r.json().get("response", "Error.")
    except Exception as e: return f"VLM Error: {e}"