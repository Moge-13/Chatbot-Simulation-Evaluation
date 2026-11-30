import requests
import time
import uuid
from agents.user_simulator import OllamaUserSimulator as UserSimulator
from datetime import datetime
import os

class ChatbotEvaluator:
    def __init__(self, domain="healthcare", use_chatgpt=False):
        """
        Initialize ChatGPT-powered chatbot evaluator
        """
        self.domain = domain
        self.use_chatgpt = use_chatgpt
        self.chatbot_url = os.getenv("CHATBOT_API_URL", "http://localhost:8002")
        self.conversations = []
        self.metrics = {}
        
        print(f"✅ ChatbotEvaluator initialized")
        print(f"   • Domain: {self.domain}")
        print(f"   • Use ChatGPT: {self.use_chatgpt}")
        print(f"   • Chatbot URL: {self.chatbot_url}")

    def run_evaluation(self, conversation_count=5):
        """
        Run the evaluation with multiple conversations
        """
        print(f"\n🔄 Starting evaluation with {conversation_count} conversations...")
        
        successful_conversations = 0
        failed_conversations = 0
        total_response_time = 0
        
        for i in range(conversation_count):
            conversation_id = f"conv-{str(i+1).zfill(3)}"
            print(f"\n📋 Running conversation {i+1}/{conversation_count} (ID: {conversation_id})")
            
            try:
                # Run single conversation
                conversation_result = self._run_single_conversation(conversation_id)
                
                if conversation_result['success']:
                    successful_conversations += 1
                    total_response_time += conversation_result.get('avg_response_time', 0)
                    self.conversations.append(conversation_result)
                    print(f"✅ Conversation {conversation_id} completed successfully")
                else:
                    failed_conversations += 1
                    print(f"❌ Conversation {conversation_id} failed")
                    
            except Exception as e:
                print(f"❌ Error in conversation {conversation_id}: {e}")
                failed_conversations += 1
        
        # Calculate metrics
        self.metrics = {
            'total_conversations': conversation_count,
            'successful_conversations': successful_conversations,
            'failed_conversations': failed_conversations,
            'success_rate': (successful_conversations / conversation_count) * 100 if conversation_count > 0 else 0,
            'avg_response_time': total_response_time / successful_conversations if successful_conversations > 0 else 0,
            'quality_score': self._calculate_quality_score()
        }
        
        print(f"\n📊 Evaluation Results:")
        print(f"   • Total: {conversation_count}")
        print(f"   • Successful: {successful_conversations}")
        print(f"   • Failed: {failed_conversations}")
        print(f"   • Success Rate: {self.metrics['success_rate']:.1f}%")
        print(f"   • Avg Response Time: {self.metrics['avg_response_time']:.2f}s")
        
        return self.conversations, self.metrics

    def _run_single_conversation(self, conversation_id):
        """
        Run a single conversation between user simulator and chatbot
        """
        # Initialize user simulator with domain
        persona_type = os.getenv("USER_PERSONA", "random")
        user_simulator = UserSimulator(domain=self.domain, persona_type=persona_type)
        
        conversation_log = []
        response_times = []
        turn_count = 0
        max_turns = 8
        
        try:
            # Get initial bot greeting
            start_time = time.time()
            bot_response = self._call_chatbot_api(conversation_id, "start_conversation")
            response_time = time.time() - start_time
            response_times.append(response_time)
            
            conversation_log.append({
                'turn': turn_count,
                'speaker': 'bot',
                'message': bot_response,
                'timestamp': datetime.now().isoformat()
            })
            
            print(f"🤖 Bot: {bot_response[:60]}...")
            
            # Conversation loop
            while user_simulator.should_continue_conversation() and turn_count < max_turns:
                turn_count += 1
                
                # Generate user message
                context = "start" if turn_count == 1 else "continue"
                previous_response = bot_response if turn_count > 1 else ""
                
                user_message = user_simulator.generate_message(context, previous_response)
                
                conversation_log.append({
                    'turn': turn_count,
                    'speaker': 'user',
                    'message': user_message,
                    'timestamp': datetime.now().isoformat()
                })
                
                print(f"👤 User: {user_message[:60]}...")
                
                # Check if user wants to finish
                if "FINISHED" in user_message.upper():
                    break
                
                # Get bot response
                start_time = time.time()
                bot_response = self._call_chatbot_api(conversation_id, user_message)
                response_time = time.time() - start_time
                response_times.append(response_time)
                
                conversation_log.append({
                    'turn': turn_count,
                    'speaker': 'bot',
                    'message': bot_response,
                    'timestamp': datetime.now().isoformat()
                })
                
                print(f"🤖 Bot: {bot_response[:60]}...")
            
            return {
                'conversation_id': conversation_id,
                'success': True,
                'domain': self.domain,
                'persona': user_simulator.persona,
                'turn_count': turn_count,
                'conversation_log': conversation_log,
                'avg_response_time': sum(response_times) / len(response_times) if response_times else 0,
                'total_time': sum(response_times)
            }
            
        except Exception as e:
            print(f"❌ Error in conversation: {e}")
            return {
                'conversation_id': conversation_id,
                'success': False,
                'error': str(e),
                'conversation_log': conversation_log
            }

    def _call_chatbot_api(self, session_id, message):
        """
        Call the ChatGPT chatbot API
        """
        try:
            if message == "start_conversation":
                # Request initial greeting
                payload = {
                    "session_id": session_id,
                    "message": "",
                    "domain": self.domain
                }
            else:
                payload = {
                    "session_id": session_id,
                    "message": message,
                    "domain": self.domain
                }
            
            response = requests.post(
                f"{self.chatbot_url}/chat",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()['response']
            else:
                print(f"❌ API Error: {response.status_code} - {response.text}")
                return f"I apologize, but I'm experiencing technical difficulties. How can I help you with your {self.domain} needs?"
                
        except requests.exceptions.RequestException as e:
            print(f"❌ Connection Error: {e}")
            return f"I'm sorry, I'm having trouble connecting right now. Is there anything I can help you with regarding {self.domain}?"

    def _calculate_quality_score(self):
        """
        Calculate a quality score based on conversation metrics
        """
        if not self.conversations:
            return 0
        
        # Simple scoring based on successful turns and response times
        total_score = 0
        for conv in self.conversations:
            if conv['success']:
                turn_score = min(conv['turn_count'] / 6 * 10, 10)  # Up to 10 points for turns
                time_score = max(10 - conv['avg_response_time'], 0)  # Penalty for slow responses
                total_score += (turn_score + time_score) / 2
        
        return total_score / len(self.conversations) if self.conversations else 0
