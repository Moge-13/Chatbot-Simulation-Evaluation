import requests
import os
import random
import json
from dotenv import load_dotenv

load_dotenv()

class OllamaUserSimulator:
    """
    Ollama-powered user simulator - FREE and LOCAL!
    """
    
    def __init__(self, domain="healthcare", persona_type="random"):
        self.ollama_url = "http://localhost:11434/api/generate"
        self.model = "llama2"
        self.domain = domain
        
        personas = ["frustrated", "polite", "confused", "technical", "urgent"]
        self.persona = persona_type if persona_type != "random" else random.choice(personas)
        
        self.user_name = random.choice(["Alex", "Sarah", "Michael", "Emma", "David", "Lisa"])
        self.turn_count = 0
        self.conversation_history = []
        
        print(f"✅ Ollama User Simulator initialized")
        print(f"   • Model: {self.model}")
        print(f"   • Domain: {self.domain}")
        print(f"   • Persona: {self.persona}")

    def generate_message(self, context="start", previous_response=""):
        """Generate a user message using Ollama"""
        self.turn_count += 1
        
        try:
            if context == "start":
                prompt = self._create_opening_prompt()
            else:
                prompt = self._create_response_prompt(previous_response)
            
            # Call Ollama API
            response = requests.post(self.ollama_url, json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "num_predict": 60,
                    "top_p": 0.9
                }
            }, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                message = result['response'].strip()
                
                # Clean up the message
                message = message.replace('\n', ' ').strip()
                if len(message) > 120:
                    message = message[:120] + "..."
                
                print(f"🦙 Ollama Generated ({self.persona}): {message}")
                
                self.conversation_history.append({
                    "turn": self.turn_count,
                    "message": message,
                    "context": context
                })
                
                return message
            else:
                print(f"❌ Ollama Error: {response.status_code}")
                return self._get_fallback_message(context)
                
        except Exception as e:
            print(f"❌ Ollama Connection Error: {e}")
            return self._get_fallback_message(context)

    def _create_opening_prompt(self):
        """Create the opening prompt for Ollama"""
        persona_descriptions = {
            "frustrated": "You are frustrated and impatient, need urgent help",
            "polite": "You are very polite and respectful", 
            "confused": "You are confused and need guidance",
            "technical": "You are tech-savvy and ask specific questions",
            "urgent": "You have an urgent issue"
        }
        
        domain_examples = {
            "healthcare": "headaches, symptoms, appointments, medications",
            "banking": "account issues, transactions, payments",
            "ecommerce": "orders, returns, shipping",
            "tech_support": "software problems, account issues"
        }
        
        examples = domain_examples.get(self.domain, "customer service issues")
        
        return f"""You are {self.user_name}, a customer contacting {self.domain} support.
Personality: {persona_descriptions[self.persona]}

Write ONE short message (under 40 words) asking for help with: {examples}
Be natural and realistic. Don't mention testing.

Message:"""

    def _create_response_prompt(self, bot_response):
        """Create a response prompt based on the bot's previous message."""
        return f"""You are {self.user_name} continuing a {self.domain} support conversation.
You are {self.persona}.

The support agent said: "{bot_response}"

Respond naturally in under 30 words. If satisfied, end with "Thanks!"

Response:"""

    def _get_fallback_message(self, context):
        """Provide fallback messages when Ollama fails"""
        if context == "start":
            return f"Hi, I'm {self.user_name}. I need help with a {self.domain} issue."
        elif self.turn_count > 5:
            return "Thanks! I think that covers everything."
        else:
            return "I see. Can you help me with this further?"

    def should_continue_conversation(self):
        """Check if the conversation should continue"""
        if not self.conversation_history:
            return True
        
        last_message = self.conversation_history[-1]['message']
        return (self.turn_count < 6 and 
                "thanks" not in last_message.lower() and 
                "finished" not in last_message.lower())

# For backward compatibility
UniversalUserSimulator = OllamaUserSimulator
UserSimulator = OllamaUserSimulator
