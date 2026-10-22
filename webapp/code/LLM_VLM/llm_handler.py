import requests

def run_local_llm(user_query, yolo_counts, vlm_history, meta):
    prompt = f"""
    Context: {meta}
    Detections: {yolo_counts}
    User Request: {user_query}
    """
    try:
        r = requests.post("http://localhost:11434/api/generate", 
                          json={"model": "gemma3:latest", "prompt": prompt, "stream": False}, timeout=150)
        return r.json().get("response", "No response.")
    except: return "Connection Error with Ollama."