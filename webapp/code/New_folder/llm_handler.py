
import google.generativeai as genai

def run_llm_summary(yolo_counts, vlm_history, meta, api_key):
    """
    Generates a strategic summary of the drone mission using text-based LLM.
    """
    if not yolo_counts:
        return "No data collected to summarize."

    # Format the data for the LLM
    yolo_str = "\n".join([f"{model}: {counts}" for model, counts in yolo_counts.items()])
    vlm_str = "\n".join([f"Q: {e['prompt']} | A: {e['answer']}" for e in vlm_history])
    
    prompt = f"""
    You are an AI Drone Mission Analyst. Analyze this mission data:
    
    METADATA: {meta}
    YOLO DETECTIONS: {yolo_str}
    VLM OBSERVATIONS: {vlm_str}
    
    Provide a concise 'Mission Executive Summary'. 
    Mention the most detected objects, any anomalies found by the VLM, 
    and a final safety/status assessment of the area.
    """
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash') # text-only model
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"LLM Summary Error: {str(e)}"