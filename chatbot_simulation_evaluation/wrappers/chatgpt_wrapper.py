import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
import json

app = FastAPI(title="🦙 Ollama Chatbot Wrapper")

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama2"

@app.post("/chat")
async def chat_endpoint(request: Request):
    """
    Chat endpoint using Ollama instead of OpenAI
    """
    try:
        body = await request.json()
        user_message = body.get("message", "")
        session_id = body.get("session_id", "default")
        domain = body.get("domain", "general")
        
        if not user_message:
            return {"response": f"Hello! Welcome to {domain} support. How can I help you today?"}
        
        # Create domain-specific prompt
        system_prompt = f"""You are a helpful {domain} customer service agent.
Be professional, empathetic, and concise.
Keep responses under 80 words.

Customer: {user_message}
Agent:"""
        
        # Call Ollama
        response = requests.post(OLLAMA_URL, json={
            "model": MODEL_NAME,
            "prompt": system_prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 80,
                "top_p": 0.9
            }
        }, timeout=15)
        
        if response.status_code == 200:
            result = response.json()
            bot_response = result['response'].strip()
            
            # Clean up response
            bot_response = bot_response.replace('\n', ' ').strip()
            if len(bot_response) > 150:
                bot_response = bot_response[:150] + "..."
            
            return {"response": bot_response}
        else:
            return {"response": f"I apologize for the technical difficulties. How can I help with your {domain} needs?"}
            
    except Exception as e:
        print(f"❌ Ollama Error: {e}")
        return {"response": "I'm experiencing some technical issues. Please try again in a moment."}

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html><head><title>🦙 Ollama Chatbot Wrapper</title></head>
    <body style="font-family: Arial, sans-serif; margin: 40px;">
        <h1>🦙 Ollama Chatbot Wrapper</h1>
        <p>✅ <strong>Running on Ollama (FREE & LOCAL)</strong></p>
        <p>🤖 <strong>Model:</strong> """ + MODEL_NAME + """</p>
        <p>🌐 <strong>Status:</strong> Ready for evaluation!</p>
    </body></html>
    """

if __name__ == "__main__":
    print("🚀 Starting Ollama Chatbot Wrapper...")
    print(f"🦙 Using model: {MODEL_NAME}")
    print("🌐 Access at: http://localhost:8002")
    uvicorn.run("chatgpt_wrapper:app", host="127.0.0.1", port=8002, reload=True)
