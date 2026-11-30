from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import random

app = FastAPI(title="Improved Test Chatbot", version="2.0.0")

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    response: str

@app.get("/")
async def root():
    return {"message": "Improved Test Chatbot is running!"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    message = request.message.lower()
    
    # Greeting responses
    if any(word in message for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
        responses = [
            "Hello! How can I help you today?",
            "Hi there! What can I assist you with?",
            "Hey! I'm here to help. What do you need?"
        ]
        response = random.choice(responses)
    
    # Technical questions
    elif any(word in message for word in ['technical', 'specification', 'specs', 'architecture', 'api', 'integration']):
        responses = [
            "Here are our technical specifications: API endpoints, REST architecture, JSON responses.",
            "Our system uses FastAPI framework with Python 3.8+, supports JSON/REST APIs.",
            "Technical details: RESTful API, async processing, scalable architecture design.",
            "Architecture: Microservices, API Gateway, containerized deployment with Docker."
        ]
        response = random.choice(responses)
    
    # Problem/Issue responses  
    elif any(word in message for word in ['problem', 'issue', 'error', 'bug', 'help', 'broken', 'not working']):
        responses = [
            "I understand you're experiencing an issue. Can you describe what's happening?",
            "Sorry to hear about the problem. Let me help you troubleshoot this.",
            "I'm here to help resolve this issue. What specific problem are you facing?"
        ]
        response = random.choice(responses)
    
    # Confused/unclear questions
    elif any(word in message for word in ['confused', 'understand', 'explain', 'what', 'how', 'why', 'confusing']):
        responses = [
            "I'd be happy to explain! What specifically would you like me to clarify?",
            "Let me break this down for you. What part needs more explanation?",
            "No worries! I'm here to make things clear. What's confusing you?"
        ]
        response = random.choice(responses)
    
    # Thank you responses
    elif any(word in message for word in ['thank', 'thanks', 'appreciate', 'grateful']):
        responses = [
            "You're very welcome! Is there anything else I can help with?",
            "Happy to help! Feel free to ask if you need anything else.",
            "Glad I could assist! Any other questions?"
        ]
        response = random.choice(responses)
    
    # Features/product questions
    elif any(word in message for word in ['feature', 'product', 'service', 'offer', 'can you', 'what do']):
        responses = [
            "Our main features include automated testing, conversation analysis, and performance metrics.",
            "We offer chatbot evaluation, user simulation, and detailed analytics reporting.",
            "Key capabilities: multi-user simulation, conversation logging, real-time monitoring."
        ]
        response = random.choice(responses)
    
    # Default fallback with variety
    else:
        responses = [
            "I see. Can you tell me more about what you need?",
            "Interesting question! Could you provide more details?",
            "I want to help you with that. Can you be more specific?",
            "Tell me more about what you're looking for.",
            "I'm listening! What would you like to know more about?"
        ]
        response = random.choice(responses)
    
    return ChatResponse(response=response)

if __name__ == '__main__':
    print("🚀 Starting Improved Test Chatbot...")
    print("📍 Access your chatbot at: http://localhost:8000")
    print("📚 API Documentation at: http://localhost:8000/docs")
    uvicorn.run("test_bot:app", host="127.0.0.1", port=8000, reload=True)
