import streamlit as st
import requests
import json
import random
import pandas as pd
from datetime import datetime
from groq import Groq
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import uuid
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# Streamlit Configuration
# ============================================================================

st.set_page_config(
    page_title="🤖 Universal Chatbot Evaluator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #4fd1c7;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .success-message {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .error-message {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .conversation-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #007bff;
    }
    
    .user-message {
        background: #e3f2fd;
        color: #1976d2;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
    }
    
    .bot-message {
        background: #f3e5f5;
        color: #388e3c;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
    }
    
    .chat-input-container {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid #e2e8f0;
        margin-top: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    .auth-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Initialize Session State
# ============================================================================

if 'chatbot_configs' not in st.session_state:
    st.session_state.chatbot_configs = []

if 'evaluation_results' not in st.session_state:
    st.session_state.evaluation_results = []

if 'groq_client' not in st.session_state:
    st.session_state.groq_client = None

if 'api_key_validated' not in st.session_state:
    st.session_state.api_key_validated = False

# Real user chat session states
if 'real_chat_history' not in st.session_state:
    st.session_state.real_chat_history = []

if 'current_session_id' not in st.session_state:
    st.session_state.current_session_id = str(uuid.uuid4())

if 'selected_chatbot_for_chat' not in st.session_state:
    st.session_state.selected_chatbot_for_chat = None

if 'chat_conversations' not in st.session_state:
    st.session_state.chat_conversations = []

# Metrics tracking states
if 'metrics_data' not in st.session_state:
    st.session_state.metrics_data = {
        'daily_chats': {},
        'user_sessions': {},
        'topic_popularity': {},
        'satisfaction_ratings': [],
        'goal_conversions': [],
        'user_information_collected': [],
        'chat_transfers': [],
        'active_users': set(),
        'chatbot_activity_log': []
    }

# ============================================================================
# Groq Integration Classes
# ============================================================================

class GroqLlamaClient:
    """Groq Llama client using Groq API"""
    
    def __init__(self, api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model_name = model_name
        self.client = Groq(api_key=api_key)
    
    def generate_text(self, prompt: str, max_tokens: int = 80, temperature: float = 0.7) -> str:
        """Generate text using Groq Llama-3.3-70B-Versatile"""
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a helpful assistant. Provide concise, natural responses."},
                    {"role": "user", "content": prompt}
                ],
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                stream=False
            )
            
            generated_text = chat_completion.choices[0].message.content
            
            if generated_text and len(generated_text) > 5:
                sentences = generated_text.split('.')
                final_text = sentences[0].strip() + '.' if sentences[0].strip() else generated_text
                return final_text[:200]  # Max 200 chars
            
            return None
                
        except Exception as e:
            st.error(f"Groq API error: {e}")
            return None
    
    def test_connection(self) -> bool:
        """Test if Groq API is working"""
        try:
            test_completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": "Hello"}],
                model=self.model_name,
                max_tokens=5
            )
            return bool(test_completion.choices[0].message.content)
        except Exception as e:
            st.error(f"Groq connection test failed: {e}")
            return False

# Initialize Groq client from environment variable
def init_groq_client():
    """Initialize Groq client from environment variable"""
    groq_api_key = os.getenv('GROQ_API_KEY')
    if groq_api_key:
        try:
            client = GroqLlamaClient(groq_api_key)
            if client.test_connection():
                st.session_state.groq_client = client
                st.session_state.api_key_validated = True
                return True
            else:
                st.error("❌ Groq API key from environment is not valid!")
                return False
        except Exception as e:
            st.error(f"❌ Error initializing Groq client: {str(e)}")
            return False
    else:
        st.error("❌ GROQ_API_KEY not found in environment variables!")
        return False

class GroqUserSimulator:
    def __init__(self, domain="general", persona="polite", groq_client=None):
        self.domain = domain
        self.persona = persona
        self.name = random.choice(["Alex", "Sarah", "Michael", "Emma", "David", "Lisa"])
        self.turn_count = 0
        self.max_turns = 3
        self.groq_client = groq_client

    def generate_message(self, context="start", previous_bot_reply=None):
        if context == "start":
            prompt = f"You are {self.name}, a {self.persona} customer seeking help with {self.domain}. Write a short, natural opening message asking for help (1-2 sentences only). Don't use asterisks or special formatting."
        else:
            prompt = f"You are {self.name}. The support agent just said: '{previous_bot_reply}'. Write a brief, natural follow-up response (1 sentence only). Don't use asterisks or special formatting."

        # Try Groq API first
        if self.groq_client:
            generated = self.groq_client.generate_text(prompt, max_tokens=60)
            if generated:
                return generated
        
        # Fallback messages
        return self._get_fallback_message()
    
    def _get_fallback_message(self):
        """Enhanced fallback messages based on domain and persona"""
        fallback_messages = {
            "general": {
                "polite": f"Hi, I'm {self.name}. Could you please help me with something?",
                "frustrated": f"I'm {self.name} and I really need help with this issue!",
                "confused": f"Hello, I'm {self.name}. I'm not sure how to get help here.",
                "technical": f"Hi, I'm {self.name}. I need technical assistance.",
                "brief": f"Hi, need help."
            },
            "tech_support": {
                "polite": f"Hello, I'm {self.name}. I'm having some technical difficulties.",
                "frustrated": f"My system isn't working! I'm {self.name} and this is urgent!",
                "confused": f"Hi, something's broken but I'm not sure what. I'm {self.name}.",
                "technical": f"I'm experiencing a system malfunction. Name's {self.name}.",
                "brief": f"Tech issue. Help needed."
            },
            "healthcare": {
                "polite": f"Good day, I'm {self.name}. I have some health-related questions.",
                "frustrated": f"I've been waiting for help! I'm {self.name} and I need medical info!",
                "confused": f"Hi, I'm {self.name}. I'm not sure where to start with my health concern.",
                "technical": f"I need information about medical procedures. I'm {self.name}.",
                "brief": f"Health question."
            },
            "ecommerce": {
                "polite": f"Hello, I'm {self.name}. I have a question about my order.",
                "frustrated": f"Where's my order?! I'm {self.name} and I'm really upset!",
                "confused": f"Hi, I'm {self.name}. I'm lost trying to track my purchase.",
                "technical": f"I need help with the checkout process. I'm {self.name}.",
                "brief": f"Order issue."
            },
            "finance": {
                "polite": f"Good morning, I'm {self.name}. I need help with my account.",
                "frustrated": f"My account is locked! I'm {self.name} and I need this fixed now!",
                "confused": f"Hi, I'm {self.name}. I don't understand these charges.",
                "technical": f"I'm having issues with the payment system. I'm {self.name}.",
                "brief": f"Account problem."
            }
        }
        
        domain_key = self.domain if self.domain in fallback_messages else "general"
        persona_key = self.persona if self.persona in fallback_messages[domain_key] else "polite"
        
        return fallback_messages[domain_key][persona_key]

    def should_continue(self):
        self.turn_count += 1
        return self.turn_count < self.max_turns

class UniversalChatbotClient:
    def __init__(self, config):
        self.config = config

    def chat(self, session_id, message, domain="general"):
        try:
            url = self.config["api_url"]
            method = self.config.get("method", "POST").upper()
            headers = self.config.get("headers", {})
            
            if "Accept" not in headers:
                headers["Accept"] = "application/json"
            if "User-Agent" not in headers:
                headers["User-Agent"] = "UniversalChatbotEvaluator/1.0"

            if not message or not message.strip():
                message = "Hello, I need assistance."

            # Better payload handling
            if method == "GET":
                payload = {"question": message}
            else:
                if "payload_template" in self.config and self.config["payload_template"]:
                    payload = self.config["payload_template"].copy()
                    for key, value in payload.items():
                        if isinstance(value, str):
                            val = value.replace("{{message}}", message)
                            val = val.replace("{{session_id}}", session_id)
                            val = val.replace("{{domain}}", domain)
                            payload[key] = val
                else:
                    payload = {"message": message, "session_id": session_id}

            # Make request
            if method == "GET":
                response = requests.get(url, params=payload, headers=headers, timeout=self.config.get("timeout", 30))
            else:
                response = requests.post(url, json=payload, headers=headers, timeout=self.config.get("timeout", 30))

            if response.status_code == 200:
                return self._extract_response(response.json())
            else:
                return f"Error: API returned status {response.status_code}"
                
        except Exception as e:
            return f"Error: {str(e)}"

    def _extract_response(self, data):
        path = self.config.get("response_path")
        
        if path:
            try:
                for key in path.split("."):
                    data = data[key]
                return str(data)
            except Exception:
                return "Error: Cannot parse response"
        
        # Try common response fields
        for k in ("answer", "response", "message", "content", "result", "text", "reply"):
            if isinstance(data, dict) and k in data:
                return str(data[k])
        
        # Fallback to first string value
        if isinstance(data, dict):
            for v in data.values():
                if isinstance(v, str) and len(v) > 0:
                    return v
        
        return "Error: Response format unknown"

# ============================================================================
# Key Chatbot Metrics Implementation
# ============================================================================

class ChatbotMetricsTracker:
    """Track and calculate all key chatbot metrics"""
    
    def __init__(self):
        pass
    
    def track_chat_start(self, session_id, chatbot_name, user_type="real_user"):
        """Track when a chat starts"""
        today = datetime.now().strftime('%Y-%m-%d')
        hour = datetime.now().hour
        
        # 1. Number of chats
        if today not in st.session_state.metrics_data['daily_chats']:
            st.session_state.metrics_data['daily_chats'][today] = 0
        st.session_state.metrics_data['daily_chats'][today] += 1
        
        # 2. Chatbot activity
        activity_entry = {
            'timestamp': datetime.now().isoformat(),
            'chatbot_name': chatbot_name,
            'session_id': session_id,
            'action': 'chat_started',
            'hour': hour,
            'user_type': user_type
        }
        st.session_state.metrics_data['chatbot_activity_log'].append(activity_entry)
        
        # 5. Number of users (unique sessions)
        st.session_state.metrics_data['active_users'].add(session_id[:8])
    
    def track_message(self, session_id, message, speaker, topic_detected=None):
        """Track each message in conversation"""
        # 3. Messages per chat
        if session_id not in st.session_state.metrics_data['user_sessions']:
            st.session_state.metrics_data['user_sessions'][session_id] = {
                'messages': 0,
                'topics': [],
                'start_time': datetime.now().isoformat(),
                'user_info_collected': [],
                'goal_achieved': False,
                'satisfaction_rating': None,
                'transferred': False
            }
        
        st.session_state.metrics_data['user_sessions'][session_id]['messages'] += 1
        
        # 4. Popularity of topics
        if topic_detected and speaker == 'user':
            if topic_detected not in st.session_state.metrics_data['topic_popularity']:
                st.session_state.metrics_data['topic_popularity'][topic_detected] = 0
            st.session_state.metrics_data['topic_popularity'][topic_detected] += 1
            st.session_state.metrics_data['user_sessions'][session_id]['topics'].append(topic_detected)
    
    def detect_topic(self, message):
        """Simple topic detection based on keywords"""
        topic_keywords = {
            'technical_support': ['error', 'bug', 'not working', 'broken', 'issue', 'problem', 'troubleshoot'],
            'account_management': ['account', 'password', 'login', 'register', 'profile', 'settings'],
            'billing': ['payment', 'billing', 'invoice', 'charge', 'refund', 'subscription', 'price'],
            'product_info': ['features', 'how to', 'tutorial', 'guide', 'information', 'about'],
            'general_inquiry': ['hello', 'hi', 'help', 'question', 'what', 'how', 'when', 'where']
        }
        
        message_lower = message.lower()
        for topic, keywords in topic_keywords.items():
            if any(keyword in message_lower for keyword in keywords):
                return topic
        return 'general_inquiry'
    
    def track_goal_conversion(self, session_id, goal_type, achieved=True):
        """Track goal conversions"""
        conversion = {
            'session_id': session_id,
            'goal_type': goal_type,
            'achieved': achieved,
            'timestamp': datetime.now().isoformat()
        }
        st.session_state.metrics_data['goal_conversions'].append(conversion)
        if session_id in st.session_state.metrics_data['user_sessions']:
            st.session_state.metrics_data['user_sessions'][session_id]['goal_achieved'] = achieved
    
    def track_user_information(self, session_id, info_type, collected=True):
        """Track user information collection"""
        user_info = {
            'session_id': session_id,
            'info_type': info_type,
            'collected': collected,
            'timestamp': datetime.now().isoformat()
        }
        st.session_state.metrics_data['user_information_collected'].append(user_info)
        if session_id in st.session_state.metrics_data['user_sessions']:
            st.session_state.metrics_data['user_sessions'][session_id]['user_info_collected'].append(info_type)
    
    def track_chat_transfer(self, session_id, transfer_reason, transferred_to="human_agent"):
        """Track chat transfers to human agents"""
        transfer = {
            'session_id': session_id,
            'transfer_reason': transfer_reason,
            'transferred_to': transferred_to,
            'timestamp': datetime.now().isoformat()
        }
        st.session_state.metrics_data['chat_transfers'].append(transfer)
        if session_id in st.session_state.metrics_data['user_sessions']:
            st.session_state.metrics_data['user_sessions'][session_id]['transferred'] = True
    
    def track_satisfaction(self, session_id, rating, feedback=""):
        """Track customer satisfaction"""
        satisfaction = {
            'session_id': session_id,
            'rating': rating,
            'feedback': feedback,
            'timestamp': datetime.now().isoformat()
        }
        st.session_state.metrics_data['satisfaction_ratings'].append(satisfaction)
        if session_id in st.session_state.metrics_data['user_sessions']:
            st.session_state.metrics_data['user_sessions'][session_id]['satisfaction_rating'] = rating
    
    def calculate_all_metrics(self):
        """Calculate all 9 key metrics"""
        metrics = {}
        
        # 1. Number of chats
        today = datetime.now().strftime('%Y-%m-%d')
        total_chats = sum(st.session_state.metrics_data['daily_chats'].values())
        today_chats = st.session_state.metrics_data['daily_chats'].get(today, 0)
        metrics['number_of_chats'] = {
            'total': total_chats,
            'today': today_chats,
            'daily_average': total_chats / max(1, len(st.session_state.metrics_data['daily_chats']))
        }
        
        # 2. Chatbot activity
        activity_by_hour = {}
        for log in st.session_state.metrics_data['chatbot_activity_log']:
            hour = log['hour']
            if hour not in activity_by_hour:
                activity_by_hour[hour] = 0
            activity_by_hour[hour] += 1
        
        peak_hour = max(activity_by_hour.items(), key=lambda x: x[1]) if activity_by_hour else (0, 0)
        metrics['chatbot_activity'] = {
            'total_activities': len(st.session_state.metrics_data['chatbot_activity_log']),
            'peak_hour': peak_hour[0],
            'peak_hour_count': peak_hour[1],
            'activity_by_hour': activity_by_hour
        }
        
        # 3. Messages per chat
        sessions = st.session_state.metrics_data['user_sessions']
        if sessions:
            message_counts = [session['messages'] for session in sessions.values()]
            metrics['messages_per_chat'] = {
                'average': sum(message_counts) / len(message_counts),
                'max': max(message_counts),
                'min': min(message_counts),
                'total_messages': sum(message_counts)
            }
        else:
            metrics['messages_per_chat'] = {'average': 0, 'max': 0, 'min': 0, 'total_messages': 0}
        
        # 4. Popularity of topics
        topic_counts = st.session_state.metrics_data['topic_popularity']
        sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
        metrics['popularity_of_topics'] = {
            'top_topics': sorted_topics[:5],
            'total_topics': len(topic_counts),
            'most_popular': sorted_topics[0] if sorted_topics else ('none', 0)
        }
        
        # 5. Number of users
        metrics['number_of_users'] = {
            'unique_users': len(st.session_state.metrics_data['active_users']),
            'total_sessions': len(sessions)
        }
        
        # 6. Goal conversion
        conversions = st.session_state.metrics_data['goal_conversions']
        successful_conversions = [c for c in conversions if c['achieved']]
        conversion_rate = (len(successful_conversions) / len(conversions) * 100) if conversions else 0
        metrics['goal_conversion'] = {
            'total_goals': len(conversions),
            'successful_conversions': len(successful_conversions),
            'conversion_rate': conversion_rate
        }
        
        # 7. User information
        info_collected = st.session_state.metrics_data['user_information_collected']
        successful_info = [i for i in info_collected if i['collected']]
        info_collection_rate = (len(successful_info) / len(info_collected) * 100) if info_collected else 0
        metrics['user_information'] = {
            'total_attempts': len(info_collected),
            'successful_collections': len(successful_info),
            'collection_rate': info_collection_rate
        }
        
        # 8. Chat transfer
        transfers = st.session_state.metrics_data['chat_transfers']
        transfer_rate = (len(transfers) / len(sessions) * 100) if sessions else 0
        metrics['chat_transfer'] = {
            'total_transfers': len(transfers),
            'transfer_rate': transfer_rate,
            'total_sessions': len(sessions)
        }
        
        # 9. Customer satisfaction
        ratings = st.session_state.metrics_data['satisfaction_ratings']
        if ratings:
            avg_rating = sum(r['rating'] for r in ratings) / len(ratings)
            high_satisfaction = len([r for r in ratings if r['rating'] >= 4])
            satisfaction_rate = (high_satisfaction / len(ratings) * 100)
        else:
            avg_rating = 0
            satisfaction_rate = 0
            high_satisfaction = 0
        
        metrics['customer_satisfaction'] = {
            'average_rating': avg_rating,
            'total_ratings': len(ratings),
            'satisfaction_rate': satisfaction_rate,
            'high_satisfaction_count': high_satisfaction
        }
        
        return metrics

# Initialize metrics tracker
metrics_tracker = ChatbotMetricsTracker()

# ============================================================================
# Real User Chat Functions
# ============================================================================

def save_real_chat_conversation():
    """Save the current real chat conversation to history with metrics"""
    if st.session_state.real_chat_history and st.session_state.selected_chatbot_for_chat:
        # Calculate metrics for this conversation
        metrics = calculate_real_chat_metrics(st.session_state.real_chat_history)
        
        conversation_data = {
            "id": st.session_state.current_session_id,
            "timestamp": datetime.now().isoformat(),
            "chatbot_name": st.session_state.selected_chatbot_for_chat["name"],
            "messages": st.session_state.real_chat_history.copy(),
            "message_count": len(st.session_state.real_chat_history),
            "duration": None,
            "metrics": metrics
        }
        st.session_state.chat_conversations.append(conversation_data)

def start_new_chat_session():
    """Start a new chat session"""
    save_real_chat_conversation()
    st.session_state.real_chat_history = []
    st.session_state.current_session_id = str(uuid.uuid4())
    st.rerun()

def send_message_to_chatbot(message, chatbot_config):
    """Send message to chatbot and get response"""
    try:
        client = UniversalChatbotClient(chatbot_config)
        response = client.chat(st.session_state.current_session_id, message)
        return response
    except Exception as e:
        return f"Error communicating with chatbot: {str(e)}"

def calculate_real_chat_metrics(conversation_history):
    """Calculate evaluation metrics for real chat conversations"""
    if not conversation_history:
        return None
    
    # Count messages
    total_messages = len(conversation_history)
    user_messages = len([msg for msg in conversation_history if msg['role'] == 'user'])
    bot_messages = len([msg for msg in conversation_history if msg['role'] == 'assistant'])
    
    # Calculate average response length
    bot_responses = [msg['content'] for msg in conversation_history if msg['role'] == 'assistant']
    avg_response_length = sum(len(response) for response in bot_responses) / len(bot_responses) if bot_responses else 0
    
    # Check for fallback responses
    fallback_phrases = [
        "don't have", "please contact", "can't help", "not trained", 
        "sorry", "unknown", "don't know", "no information", "not available",
        "i'm not", "cannot", "unable to", "not sure", "unclear", "error"
    ]
    
    fallback_count = 0
    error_count = 0
    for response in bot_responses:
        response_lower = response.lower()
        if any(phrase in response_lower for phrase in fallback_phrases):
            fallback_count += 1
        if response_lower.startswith("error"):
            error_count += 1
    
    # Calculate metrics
    response_quality = max(0, 100 - (fallback_count * 20))
    error_rate = (error_count / bot_messages * 100) if bot_messages > 0 else 0
    conversation_length_score = min(100, (total_messages / 10) * 100)
    
    # Overall engagement score
    engagement_score = (response_quality + conversation_length_score - error_rate) / 2
    engagement_score = max(0, min(100, engagement_score))
    
    return {
        "total_messages": total_messages,
        "user_messages": user_messages,
        "bot_messages": bot_messages,
        "avg_response_length": round(avg_response_length, 1),
        "response_quality": round(response_quality, 1),
        "error_rate": round(error_rate, 1),
        "engagement_score": round(engagement_score, 1),
        "fallback_count": fallback_count,
        "conversation_turns": user_messages
    }

def display_real_chat_metrics():
    """Display real-time metrics for current chat"""
    if st.session_state.real_chat_history:
        metrics = calculate_real_chat_metrics(st.session_state.real_chat_history)
        
        if metrics:
            st.markdown("### 📊 Live Chat Metrics")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric(
                    "Messages", 
                    metrics['total_messages'],
                    delta=f"{metrics['conversation_turns']} turns"
                )
            
            with col2:
                quality_color = "🟢" if metrics['response_quality'] > 80 else "🟡" if metrics['response_quality'] > 60 else "🔴"
                st.metric(
                    "Response Quality", 
                    f"{metrics['response_quality']}%",
                    delta=f"{quality_color}"
                )
            
            with col3:
                engagement_color = "🟢" if metrics['engagement_score'] > 75 else "🟡" if metrics['engagement_score'] > 50 else "🔴"
                st.metric(
                    "Engagement Score", 
                    f"{metrics['engagement_score']}%",
                    delta=f"{engagement_color}"
                )
            
            with col4:
                st.metric(
                    "Avg Response Length", 
                    f"{metrics['avg_response_length']} chars",
                    delta="characters"
                )
            
            with col5:
                error_color = "🟢" if metrics['error_rate'] < 10 else "🟡" if metrics['error_rate'] < 25 else "🔴"
                st.metric(
                    "Error Rate", 
                    f"{metrics['error_rate']}%",
                    delta=f"{error_color}"
                )

def display_chat_history():
    """Display the chat history in a nice format"""
    
    if not st.session_state.real_chat_history:
        # Better empty state without the big white box
        st.markdown("""
        <div style="
            text-align: center; 
            padding: 3rem 2rem;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 15px;
            border: 2px dashed #cbd5e0;
            margin: 1rem 0;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem;">💬</div>
            <h3 style="color: #4a5568; margin-bottom: 0.5rem;">Ready to Chat!</h3>
            <p style="color: #718096; margin: 0;">Start a conversation with your chatbot by typing a message below.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Chat messages with better styling
        st.markdown('<div style="background: linear-gradient(to bottom, #f7fafc, #edf2f7); border-radius: 15px; padding: 1rem; margin: 1rem 0; max-height: 400px; overflow-y: auto; border: 1px solid #e2e8f0;">', unsafe_allow_html=True)
        
        for i, msg in enumerate(st.session_state.real_chat_history):
            timestamp = msg.get('timestamp', '')
            if msg['role'] == 'user':
                st.markdown(f'''
                <div style="background: linear-gradient(135deg, #4299e1, #3182ce); color: white; padding: 0.8rem 1rem; border-radius: 18px 18px 6px 18px; margin: 0.5rem 0 0.5rem 20%; box-shadow: 0 2px 8px rgba(66, 153, 225, 0.3); word-wrap: break-word;">
                    <div style="font-weight: 600; margin-bottom: 0.3rem;">You</div>
                    <div>{msg["content"]}</div>
                    <div style="font-size: 0.75rem; opacity: 0.8; margin-top: 0.4rem; text-align: right;">{timestamp}</div>
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.markdown(f'''
                <div style="background: white; color: #2d3748; padding: 0.8rem 1rem; border-radius: 18px 18px 18px 6px; margin: 0.5rem 20% 0.5rem 0; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1); border: 1px solid #e2e8f0; word-wrap: break-word;">
                    <div style="font-weight: 600; margin-bottom: 0.3rem; color: #4a5568;">🤖 {st.session_state.selected_chatbot_for_chat["name"]}</div>
                    <div>{msg["content"]}</div>
                    <div style="font-size: 0.75rem; opacity: 0.6; margin-top: 0.4rem; text-align: right; color: #718096;">{timestamp}</div>
                </div>
                ''', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

def track_message_metrics(session_id, user_message, bot_response, chatbot_name):
    """Track comprehensive metrics for each message"""
    
    # Detect topic
    topic = metrics_tracker.detect_topic(user_message)
    
    # Track messages
    metrics_tracker.track_message(session_id, user_message, 'user', topic)
    metrics_tracker.track_message(session_id, bot_response, 'assistant')
    
    # Detect user information collection
    info_keywords = {
        'email': ['email', '@', 'mail'],
        'name': ['name', 'called', 'i am', "i'm"],
        'phone': ['phone', 'number', 'contact'],
        'location': ['location', 'address', 'city', 'country']
    }
    
    user_message_lower = user_message.lower()
    for info_type, keywords in info_keywords.items():
        if any(keyword in user_message_lower for keyword in keywords):
            metrics_tracker.track_user_information(session_id, info_type, True)
    
    # Detect transfer requests
    transfer_keywords = ['human', 'agent', 'representative', 'transfer', 'escalate', 'speak to someone']
    if any(keyword in user_message_lower for keyword in transfer_keywords):
        metrics_tracker.track_chat_transfer(session_id, "user_requested", "human_agent")
    
    # Detect goal completion
    goal_keywords = {
        'problem_solved': ['solved', 'fixed', 'works', 'resolved', 'thank you', 'thanks'],
        'information_found': ['helpful', 'understand', 'clear', 'got it', 'makes sense'],
        'task_completed': ['done', 'completed', 'finished', 'success']
    }
    
    for goal_type, keywords in goal_keywords.items():
        if any(keyword in user_message_lower for keyword in keywords):
            metrics_tracker.track_goal_conversion(session_id, goal_type, True)

def add_satisfaction_survey():
    """Add satisfaction survey at end of chat"""
    st.markdown("---")
    st.subheader("📝 Rate Your Experience")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        rating = st.select_slider(
            "How satisfied are you with this chat?",
            options=[1, 2, 3, 4, 5],
            format_func=lambda x: f"{x} {'⭐' * x}",
            value=3
        )
        
        feedback = st.text_area(
            "Additional feedback (optional):",
            placeholder="Tell us how we can improve..."
        )
    
    with col2:
        if st.button("Submit Rating", type="primary"):
            metrics_tracker.track_satisfaction(
                st.session_state.current_session_id,
                rating,
                feedback
            )
            st.success("Thank you for your feedback!")
            
            # Track goal conversion based on satisfaction
            if rating >= 4:
                metrics_tracker.track_goal_conversion(
                    st.session_state.current_session_id,
                    "customer_satisfaction",
                    True
                )

def real_user_chat_interface():
    """Main interface for real user chat"""
    st.header("💬 Chat with Chatbot")
    
    if not st.session_state.chatbot_configs:
        st.warning("⚠️ No chatbot configurations found. Please configure a chatbot first.")
        return
    
    # Chatbot selection
    col1, col2 = st.columns([3, 1])
    
    with col1:
        config_names = [config['name'] for config in st.session_state.chatbot_configs]
        selected_name = st.selectbox(
            "Select chatbot to chat with:",
            config_names,
            key="chatbot_selector"
        )
        
        if selected_name:
            st.session_state.selected_chatbot_for_chat = next(
                (config for config in st.session_state.chatbot_configs 
                 if config['name'] == selected_name), None
            )
    
    with col2:
        if st.button("🆕 New Chat", help="Start a new chat session"):
            start_new_chat_session()
    
    if st.session_state.selected_chatbot_for_chat:
        # Track chat start
        metrics_tracker.track_chat_start(
            st.session_state.current_session_id,
            st.session_state.selected_chatbot_for_chat['name'],
            "real_user"
        )
        
        # Display current session info with better styling
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 1rem;
            border-radius: 10px;
            margin: 1rem 0;
            text-align: center;
        ">
            <strong>🔗 Session:</strong> {st.session_state.current_session_id[:8]}... | 
            <strong>🤖 Chatbot:</strong> {st.session_state.selected_chatbot_for_chat['name']} | 
            <strong>💬 Messages:</strong> {len(st.session_state.real_chat_history)}
        </div>
        """, unsafe_allow_html=True)
        
        # Chat display
        display_chat_history()
        
        # Live metrics
        if st.session_state.real_chat_history:
            with st.expander("📊 Live Chat Analytics", expanded=False):
                display_real_chat_metrics()
        
        # Message input with improved styling
        st.markdown('<div class="chat-input-container">', unsafe_allow_html=True)
        
        with st.form("chat_form", clear_on_submit=True):
            col1, col2 = st.columns([5, 1])
            
            with col1:
                user_message = st.text_input(
                    "💭 Type your message:",
                    placeholder="Ask me anything...",
                    label_visibility="visible"
                )
            
            with col2:
                send_button = st.form_submit_button("Send 📤", use_container_width=True)
            
            if send_button and user_message.strip():
                # Add user message to history
                user_msg = {
                    "role": "user",
                    "content": user_message.strip(),
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                }
                st.session_state.real_chat_history.append(user_msg)
                
                # Show typing indicator
                with st.spinner("🤖 Chatbot is typing..."):
                    # Get bot response
                    bot_response = send_message_to_chatbot(
                        user_message.strip(), 
                        st.session_state.selected_chatbot_for_chat
                    )
                
                # Track metrics for this exchange
                track_message_metrics(
                    st.session_state.current_session_id,
                    user_message.strip(),
                    bot_response,
                    st.session_state.selected_chatbot_for_chat['name']
                )
                
                # Add bot response to history
                bot_msg = {
                    "role": "assistant",
                    "content": bot_response,
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                }
                st.session_state.real_chat_history.append(bot_msg)
                
                # Refresh to show new messages
                st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Chat actions with better styling
        if st.session_state.real_chat_history:
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("💾 Save Chat", help="Save this conversation", use_container_width=True):
                    save_real_chat_conversation()
                    st.success("Chat saved successfully!")
            
            with col2:
                if st.button("🗑️ Clear Chat", help="Clear current conversation", use_container_width=True):
                    st.session_state.real_chat_history = []
                    st.rerun()
            
            with col3:
                if st.button("📄 Export Chat", help="Export chat as JSON", use_container_width=True):
                    chat_data = {
                        "session_id": st.session_state.current_session_id,
                        "chatbot": st.session_state.selected_chatbot_for_chat['name'],
                        "timestamp": datetime.now().isoformat(),
                        "messages": st.session_state.real_chat_history
                    }
                    
                    json_str = json.dumps(chat_data, indent=2)
                    st.download_button(
                        label="📥 Download JSON",
                        data=json_str,
                        file_name=f"chat_export_{st.session_state.current_session_id[:8]}.json",
                        mime="application/json"
                    )
            
            # Add satisfaction survey
            add_satisfaction_survey()

def show_chat_conversations_history():
    """Display saved chat conversations with metrics"""
    st.subheader("💬 Chat Conversations History")
    
    if not st.session_state.chat_conversations:
        st.info("No chat conversations saved yet. Start chatting with a chatbot to see conversations here!")
        return
    
    # Create dataframe for conversations with metrics
    conversations_data = []
    for conv in st.session_state.chat_conversations:
        metrics = conv.get('metrics', {})
        conversations_data.append({
            'Session ID': conv['id'][:8] + '...',
            'Timestamp': conv['timestamp'][:16],
            'Chatbot': conv['chatbot_name'],
            'Messages': conv['message_count'],
            'Quality Score': f"{metrics.get('response_quality', 0)}%" if metrics else "N/A",
            'Engagement': f"{metrics.get('engagement_score', 0)}%" if metrics else "N/A",
            'Error Rate': f"{metrics.get('error_rate', 0)}%" if metrics else "N/A"
        })
    
    conversations_df = pd.DataFrame(conversations_data)
    st.dataframe(conversations_df, use_container_width=True)
    
    # Show individual conversations with metrics
    for i, conv in enumerate(reversed(st.session_state.chat_conversations[-5:])):
        metrics = conv.get('metrics', {})
        
        if metrics:
            header = f"💬 {conv['chatbot_name']} - {conv['timestamp'][:16]} | Quality: {metrics['response_quality']}% | Engagement: {metrics['engagement_score']}%"
        else:
            header = f"💬 {conv['chatbot_name']} - {conv['timestamp'][:16]} ({conv['message_count']} messages)"
        
        with st.expander(header):
            if metrics:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Quality Score", f"{metrics['response_quality']}%")
                with col2:
                    st.metric("Engagement", f"{metrics['engagement_score']}%")
                with col3:
                    st.metric("Error Rate", f"{metrics['error_rate']}%")
                with col4:
                    st.metric("Avg Response", f"{metrics['avg_response_length']} chars")
                
                st.markdown("---")
            
            for msg in conv['messages']:
                if msg['role'] == 'user':
                    st.markdown(f"**👤 You ({msg['timestamp']}):** {msg['content']}")
                else:
                    st.markdown(f"**🤖 Bot ({msg['timestamp']}):** {msg['content']}")

# ============================================================================
# Key Metrics Dashboard
# ============================================================================

def display_key_metrics_dashboard():
    """Display comprehensive metrics dashboard"""
    st.header("📊 Key Chatbot Metrics Dashboard")
    
    # Calculate all metrics
    metrics = metrics_tracker.calculate_all_metrics()
    
    # Create tabs for different metric categories
    tab1, tab2, tab3 = st.tabs(["📈 Core Metrics", "👥 User Analytics", "🎯 Performance"])
    
    with tab1:
        st.subheader("Core Chatbot Metrics")
        
        # Row 1: Basic metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "1️⃣ Number of Chats",
                metrics['number_of_chats']['total'],
                delta=f"Today: {metrics['number_of_chats']['today']}"
            )
        
        with col2:
            st.metric(
                "2️⃣ Chatbot Activity",
                f"Peak: {metrics['chatbot_activity']['peak_hour']:02d}:00",
                delta=f"{metrics['chatbot_activity']['peak_hour_count']} chats"
            )
        
        with col3:
            st.metric(
                "3️⃣ Messages per Chat",
                f"{metrics['messages_per_chat']['average']:.1f}",
                delta=f"Max: {metrics['messages_per_chat']['max']}"
            )
        
        with col4:
            st.metric(
                "5️⃣ Number of Users",
                metrics['number_of_users']['unique_users'],
                delta=f"{metrics['number_of_users']['total_sessions']} sessions"
            )
        
        # Topic popularity chart
        if metrics['popularity_of_topics']['top_topics']:
            st.subheader("4️⃣ Popularity of Topics")
            topics_df = pd.DataFrame(
                metrics['popularity_of_topics']['top_topics'], 
                columns=['Topic', 'Count']
            )
            fig_topics = px.bar(topics_df, x='Topic', y='Count', 
                               title="Most Popular Topics",
                               color='Count')
            st.plotly_chart(fig_topics, use_container_width=True)
    
    with tab2:
        st.subheader("User Analytics & Engagement")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "6️⃣ Goal Conversion",
                f"{metrics['goal_conversion']['conversion_rate']:.1f}%",
                delta=f"{metrics['goal_conversion']['successful_conversions']}/{metrics['goal_conversion']['total_goals']}"
            )
        
        with col2:
            st.metric(
                "7️⃣ User Information",
                f"{metrics['user_information']['collection_rate']:.1f}%",
                delta=f"{metrics['user_information']['successful_collections']} collected"
            )
        
        with col3:
            st.metric(
                "8️⃣ Chat Transfer",
                f"{metrics['chat_transfer']['transfer_rate']:.1f}%",
                delta=f"{metrics['chat_transfer']['total_transfers']} transfers"
            )
        
        # Activity heatmap
        if metrics['chatbot_activity']['activity_by_hour']:
            st.subheader("Activity Heatmap (24 Hours)")
            hours = list(range(24))
            activity_counts = [metrics['chatbot_activity']['activity_by_hour'].get(h, 0) for h in hours]
            
            fig_heatmap = px.bar(
                x=hours, y=activity_counts,
                title="Chat Activity by Hour",
                labels={'x': 'Hour of Day', 'y': 'Number of Chats'},
                color=activity_counts
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab3:
        st.subheader("Performance & Satisfaction")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            satisfaction_color = "🟢" if metrics['customer_satisfaction']['average_rating'] >= 4 else "🟡" if metrics['customer_satisfaction']['average_rating'] >= 3 else "🔴"
            st.metric(
                "9️⃣ Customer Satisfaction",
                f"{metrics['customer_satisfaction']['average_rating']:.1f}/5",
                delta=f"{satisfaction_color} {metrics['customer_satisfaction']['satisfaction_rate']:.1f}% satisfied"
            )
        
        with col2:
            st.metric(
                "Total Interactions",
                metrics['messages_per_chat']['total_messages'],
                delta="All time"
            )
        
        with col3:
            efficiency = 100 - metrics['chat_transfer']['transfer_rate']
            st.metric(
                "Bot Efficiency",
                f"{efficiency:.1f}%",
                delta="Self-service rate"
            )
        
        # Satisfaction trend
        if st.session_state.metrics_data['satisfaction_ratings']:
            st.subheader("Satisfaction Ratings Distribution")
            ratings_data = [r['rating'] for r in st.session_state.metrics_data['satisfaction_ratings']]
            fig_satisfaction = px.histogram(
                x=ratings_data,
                nbins=5,
                title="Customer Satisfaction Distribution",
                labels={'x': 'Rating (1-5)', 'y': 'Count'}
            )
            st.plotly_chart(fig_satisfaction, use_container_width=True)

# ============================================================================
# Evaluation Engine
# ============================================================================

def run_evaluation(config, domain, persona, count, groq_client):
    """Run chatbot evaluation with progress tracking"""
    
    fallback_phrases = [
        "don't have", "please contact", "can't help", "not trained", 
        "sorry", "unknown", "don't know", "no information", "not available",
        "i'm not", "cannot", "unable to", "not sure", "unclear"
    ]

    fallback_count = 0
    message_count = 0
    successes = 0
    total_time = 0.0
    conversations = []

    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i in range(count):
        status_text.text(f"Running conversation {i+1}/{count}...")
        progress_bar.progress((i + 1) / count)
        
        session_id = f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{i+1}"
        user_sim = GroqUserSimulator(domain, persona, groq_client)
        chatbot = UniversalChatbotClient(config)

        conversation = {"id": session_id, "messages": [], "success": True}
        start_time = datetime.now()

        # Track virtual user evaluation
        metrics_tracker.track_chat_start(session_id, config["name"], "virtual_user")

        # First exchange
        user_msg = user_sim.generate_message()
        bot_msg = chatbot.chat(session_id, user_msg, domain)

        conversation["messages"].append({"speaker": "user", "message": user_msg})
        conversation["messages"].append({"speaker": "bot", "message": bot_msg})

        message_count += 1
        if any(phrase in bot_msg.lower() for phrase in fallback_phrases):
            fallback_count += 1

        # Continue conversation
        while user_sim.should_continue():
            if bot_msg.lower().startswith("error"):
                conversation["success"] = False
                break
                
            user_msg = user_sim.generate_message("continue", bot_msg)
            bot_msg = chatbot.chat(session_id, user_msg, domain)
            
            conversation["messages"].append({"speaker": "user", "message": user_msg})
            conversation["messages"].append({"speaker": "bot", "message": bot_msg})
            
            message_count += 1
            if any(phrase in bot_msg.lower() for phrase in fallback_phrases):
                fallback_count += 1

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        conversation["duration"] = duration
        total_time += duration
        conversations.append(conversation)

        if conversation["success"]:
            successes += 1

    # Calculate metrics
    failure_rate = 100 * fallback_count / message_count if message_count else 0
    success_rate = 100 * successes / count if count else 0
    avg_time = total_time / count if count else 0
    quality_score = round(max(0, (success_rate - failure_rate) / 10), 1)

    metrics = {
        "failure_rate": round(failure_rate, 1),
        "success_rate": round(success_rate, 1),
        "avg_time": round(avg_time, 2),
        "total_messages": message_count,
        "quality_score": quality_score,
        "chatbot_name": config["name"],
    }

    status_text.text("✅ Evaluation completed!")
    progress_bar.empty()
    
    return conversations, metrics

# ============================================================================
# Streamlit UI Components
# ============================================================================

def show_header():
    """Display the main header"""
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Universal Chatbot Evaluator</h1>
        <p>Powered by Groq Llama-3.3-70B-Versatile | Complete Analytics & Evaluation Suite</p>
    </div>
    """, unsafe_allow_html=True)

def show_dashboard():
    """Display dashboard with stats and recent evaluations"""
    st.header("📊 Dashboard")
    
    # Enhanced stats cards
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Configured Chatbots",
            value=len(st.session_state.chatbot_configs),
            delta=None
        )
    
    with col2:
        st.metric(
            label="Automated Evaluations", 
            value=len(st.session_state.evaluation_results),
            delta=None
        )
    
    with col3:
        st.metric(
            label="Chat Conversations", 
            value=len(st.session_state.chat_conversations),
            delta=None
        )
    
    with col4:
        if st.session_state.api_key_validated:
            st.metric(label="API Status", value="Connected", delta="✅")
        else:
            st.metric(label="API Status", value="Disconnected", delta="❌")
    
    with col5:
        st.metric(label="AI Model", value="Groq Llama", delta="🧠")
    
    # Enhanced dashboard with real chat metrics
    if st.session_state.chat_conversations:
        st.subheader("📈 Real Chat Analytics")
        
        # Calculate aggregate metrics from all conversations
        total_conversations = len(st.session_state.chat_conversations)
        conversations_with_metrics = [conv for conv in st.session_state.chat_conversations if conv.get('metrics')]
        
        if conversations_with_metrics:
            avg_quality = sum(conv['metrics']['response_quality'] for conv in conversations_with_metrics) / len(conversations_with_metrics)
            avg_engagement = sum(conv['metrics']['engagement_score'] for conv in conversations_with_metrics) / len(conversations_with_metrics)
            total_messages = sum(conv['message_count'] for conv in st.session_state.chat_conversations)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Conversations", total_conversations)
            with col2:
                st.metric("Avg Quality Score", f"{avg_quality:.1f}%")
            with col3:
                st.metric("Avg Engagement", f"{avg_engagement:.1f}%")
            with col4:
                st.metric("Total Messages", total_messages)
    
    # Recent activities
    col1, col2 = st.columns(2)
    
    with col1:
        if st.session_state.evaluation_results:
            st.subheader("🕒 Recent Evaluations")
            
            recent_evals = st.session_state.evaluation_results[-3:]
            for eval_data in reversed(recent_evals):
                with st.expander(f"{eval_data['config']['name']} - {eval_data['domain']} ({eval_data['timestamp'][:16]})"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Success Rate", f"{eval_data['metrics']['success_rate']}%")
                    with col2:
                        st.metric("Quality Score", f"{eval_data['metrics']['quality_score']}/10")
                    with col3:
                        st.metric("Conversations", len(eval_data['conversations']))
    
    with col2:
        if st.session_state.chat_conversations:
            st.subheader("💬 Recent Chats")
            
            recent_chats = st.session_state.chat_conversations[-3:]
            for chat in reversed(recent_chats):
                with st.expander(f"{chat['chatbot_name']} - {chat['timestamp'][:16]}"):
                    st.write(f"**Messages:** {chat['message_count']}")
                    st.write(f"**Session:** {chat['id'][:8]}...")

def configure_chatbot():
    """Enhanced chatbot configuration interface with specific API key fields - UPDATED VERSION"""
    st.header("⚙️ Configure Chatbot")
    
    with st.form("chatbot_config"):
        col1, col2 = st.columns(2)
        
        with col1:
            name = st.text_input("Chatbot Name *", placeholder="e.g., Customer Support Bot")
            api_url = st.text_input("API URL *", placeholder="https://api.example.com/chat")
            method = st.selectbox("HTTP Method", ["POST", "GET", "PUT"])
            timeout = st.number_input("Timeout (seconds)", min_value=5, max_value=120, value=30)
            
            # Enhanced Authentication Section
            st.markdown('<div class="auth-section">', unsafe_allow_html=True)
            st.subheader("🔐 API Authentication")
            
            auth_type = st.selectbox("Authentication Type", [
                "None (Public API)", 
                "Bearer Token",
                "API Key Header",
                "API Key Parameter",
                "Basic Auth",
                "Custom Header"
            ])
            
            # Dynamic authentication fields with API key input
            api_key_value = ""
            auth_header_name = ""
            username = ""
            password = ""
            
            if auth_type == "Bearer Token":
                api_key_value = st.text_input("🔑 Bearer Token/API Key *", type="password", help="Enter your API key for this chatbot service")
                
            elif auth_type == "API Key Header":
                auth_header_name = st.text_input("Header Name", value="X-API-Key", help="e.g., X-API-Key, Authorization")
                api_key_value = st.text_input("🔑 API Key *", type="password", help="Enter your API key for this chatbot service")
                
            elif auth_type == "API Key Parameter":
                auth_header_name = st.text_input("Parameter Name", value="api_key", help="Query parameter name")
                api_key_value = st.text_input("🔑 API Key *", type="password", help="Enter your API key for this chatbot service")
                
            elif auth_type == "Basic Auth":
                username = st.text_input("Username")
                password = st.text_input("🔑 Password *", type="password", help="Enter your password for this chatbot service")
                
            elif auth_type == "Custom Header":
                auth_header_name = st.text_input("Header Name", help="e.g., X-Custom-Auth")
                api_key_value = st.text_input("🔑 Header Value *", type="password", help="Enter your API key/token for this chatbot service")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            headers = st.text_area(
                "Additional Headers (JSON)", 
                value='{"Content-Type": "application/json"}',
                height=100,
                help="Additional HTTP headers in JSON format"
            )
            payload_template = st.text_area(
                "Payload Template (JSON)",
                value='{"message": "{{message}}", "session_id": "{{session_id}}"}',
                height=100,
                help="Use {{message}} and {{session_id}} as placeholders"
            )
            response_path = st.text_input(
                "Response Path", 
                placeholder="e.g., data.response or message",
                help="Path to extract response from API response (leave empty for auto-detection)"
            )
            
            # Pre-configured templates with API key requirements
            st.subheader("📋 Quick Templates")
            template_options = st.selectbox("Load Template", [
                "Custom Configuration",
                "OpenAI ChatGPT (Requires API Key)",
                "Hugging Face (Requires API Key)",
                "IBM Watson (Requires API Key)",
                "Google Dialogflow (Requires API Key)",
                "Microsoft Bot Framework (Requires API Key)",
                "HTTPBin Mock (No API Key)",
                "JSONPlaceholder Mock (No API Key)"
            ])
        
        # Form submission buttons
        col1, col2 = st.columns([3, 1])
        with col1:
            submitted = st.form_submit_button("💾 Save Configuration", type="primary")
        with col2:
            load_template = st.form_submit_button("📋 Load Template", type="secondary")
        
        # Handle template loading with pre-filled configurations
        if load_template:
            if template_options == "OpenAI ChatGPT (Requires API Key)":
                st.info("🤖 OpenAI template ready! Fill in your OpenAI API key above and set URL to: https://api.openai.com/v1/chat/completions")
            elif template_options == "Hugging Face (Requires API Key)":
                st.info("🤗 Hugging Face template ready! Fill in your HF token above and set URL to your model endpoint")
            elif template_options == "HTTPBin Mock (No API Key)":
                st.info("🧪 HTTPBin template ready! This is a mock API for testing - no API key needed")
            elif template_options == "JSONPlaceholder Mock (No API Key)":
                st.info("🧪 JSONPlaceholder template ready! This is a mock API for testing - no API key needed")
            else:
                st.info(f"📋 {template_options} template ready! Configure your API key above")
        
        # Handle form submission
        if submitted:
            if name and api_url:
                # Validate API key requirement
                if auth_type != "None (Public API)" and not api_key_value and not (auth_type == "Basic Auth" and password):
                    st.error("❌ API Key/Token is required for this authentication type!")
                    return
                
                try:
                    headers_dict = json.loads(headers) if headers else {}
                    payload_dict = json.loads(payload_template) if payload_template else {}
                    
                    # Add authentication to headers/payload based on type
                    if auth_type == "Bearer Token" and api_key_value:
                        headers_dict["Authorization"] = f"Bearer {api_key_value}"
                        
                    elif auth_type == "API Key Header" and api_key_value and auth_header_name:
                        headers_dict[auth_header_name] = api_key_value
                        
                    elif auth_type == "API Key Parameter" and api_key_value and auth_header_name:
                        payload_dict[auth_header_name] = api_key_value
                        
                    elif auth_type == "Basic Auth" and username and password:
                        import base64
                        credentials = base64.b64encode(f"{username}:{password}".encode()).decode()
                        headers_dict["Authorization"] = f"Basic {credentials}"
                        
                    elif auth_type == "Custom Header" and api_key_value and auth_header_name:
                        headers_dict[auth_header_name] = api_key_value
                    
                    config = {
                        "id": f"config-{len(st.session_state.chatbot_configs)+1}",
                        "name": name,
                        "api_url": api_url,
                        "method": method.upper(),
                        "headers": headers_dict,
                        "payload_template": payload_dict,
                        "response_path": response_path or None,
                        "timeout": timeout,
                        "auth_type": auth_type,
                        "has_api_key": bool(api_key_value or password),
                        "created_at": datetime.now().isoformat(),
                    }
                    
                    st.session_state.chatbot_configs.append(config)
                    
                    # Show success message with API key status
                    if auth_type != "None (Public API)":
                        st.success(f"✅ Configuration '{name}' saved successfully with {auth_type} authentication and API key!")
                    else:
                        st.success(f"✅ Configuration '{name}' saved successfully as public API!")
                    st.rerun()
                    
                except json.JSONDecodeError as e:
                    st.error(f"❌ Invalid JSON format: {str(e)}")
                except Exception as e:
                    st.error(f"❌ Error saving configuration: {str(e)}")
            else:
                st.error("❌ Please fill in all required fields!")
    
    # Display saved configurations with API key status (OUTSIDE the form)
    if st.session_state.chatbot_configs:
        st.subheader("💾 Saved Configurations")
        
        for i, config in enumerate(st.session_state.chatbot_configs):
            auth_info = config.get('auth_type', 'None')
            has_api_key = config.get('has_api_key', False)
            
            # Enhanced status indicators
            if auth_info == "None (Public API)":
                auth_indicator = "🔓"
                auth_status = "Public API"
            elif has_api_key:
                auth_indicator = "🔐"
                auth_status = f"{auth_info} ✅"
            else:
                auth_indicator = "⚠️"
                auth_status = f"{auth_info} ❌"
            
            with st.expander(f"{auth_indicator} {config['name']} - {config['method']} - {auth_status}"):
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    st.write(f"**URL:** {config['api_url']}")
                    st.write(f"**Method:** {config['method']}")
                    st.write(f"**Auth:** {auth_info}")
                with col2:
                    st.write(f"**Created:** {config['created_at'][:16]}")
                    st.write(f"**Timeout:** {config.get('timeout', 30)}s")
                    st.write(f"**API Key:** {'✅ Configured' if has_api_key else '❌ Missing' if auth_info != 'None (Public API)' else 'Not Required'}")
                    if config.get('response_path'):
                        st.write(f"**Response Path:** {config['response_path']}")
                with col3:
                    if st.button(f"🗑️ Delete", key=f"delete_{i}"):
                        st.session_state.chatbot_configs.pop(i)
                        st.success(f"🗑️ {config['name']} deleted!")
                        st.rerun()
                    if st.button(f"🧪 Test", key=f"test_{i}"):
                        # Test the API connection
                        with st.spinner(f"Testing {config['name']}..."):
                            try:
                                client = UniversalChatbotClient(config)
                                test_response = client.chat("test-session", "Hello, this is a test message")
                                if "Error:" not in test_response:
                                    st.success(f"✅ {config['name']} is working!")
                                    st.write(f"**Test Response:** {test_response[:100]}...")
                                else:
                                    st.error(f"❌ Test failed: {test_response}")
                            except Exception as e:
                                st.error(f"❌ Test error: {str(e)}")

def run_evaluation_ui():
    """Evaluation interface"""
    st.header("🚀 Run Evaluation")
    
    if not st.session_state.chatbot_configs:
        st.warning("⚠️ No chatbot configurations found. Please configure a chatbot first.")
        return
    
    if not st.session_state.api_key_validated:
        st.warning("⚠️ Groq API key not found in environment. Please add GROQ_API_KEY to your .env file.")
        return
    
    with st.form("evaluation_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            config_names = [config['name'] for config in st.session_state.chatbot_configs]
            selected_config_name = st.selectbox("Select Chatbot", config_names)
            
            domain = st.selectbox("Domain", [
                "general", "tech_support", "healthcare", "ecommerce", "finance"
            ])
            
        with col2:
            persona = st.selectbox("User Persona", [
                "polite", "frustrated", "confused", "technical", "brief"
            ])
            
            conversation_count = st.number_input(
                "Number of Conversations", 
                min_value=1, max_value=20, value=3
            )
        
        submitted = st.form_submit_button("🎯 Start Evaluation")
        
        if submitted:
            selected_config = next(
                (config for config in st.session_state.chatbot_configs 
                 if config['name'] == selected_config_name), None
            )
            
            if selected_config:
                with st.spinner("Running evaluation..."):
                    conversations, metrics = run_evaluation(
                        selected_config, domain, persona, 
                        conversation_count, st.session_state.groq_client
                    )
                    
                    evaluation = {
                        "id": f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                        "timestamp": datetime.now().isoformat(),
                        "config": selected_config,
                        "domain": domain,
                        "persona": persona,
                        "conversations": conversations,
                        "metrics": metrics
                    }
                    st.session_state.evaluation_results.append(evaluation)
                    
                    display_evaluation_results(evaluation)

def display_evaluation_results(evaluation):
    """Display evaluation results"""
    st.success("🎉 Evaluation completed successfully!")
    
    # Metrics display
    st.subheader("📈 Results Summary")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Success Rate", f"{evaluation['metrics']['success_rate']}%")
    with col2:
        st.metric("Failure Rate", f"{evaluation['metrics']['failure_rate']}%")
    with col3:
        st.metric("Quality Score", f"{evaluation['metrics']['quality_score']}/10")
    with col4:
        st.metric("Avg Response Time", f"{evaluation['metrics']['avg_time']}s")
    with col5:
        st.metric("Total Messages", evaluation['metrics']['total_messages'])
    
    # Visualizations
    st.subheader("📊 Performance Charts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Success/Failure pie chart
        fig_pie = px.pie(
            values=[evaluation['metrics']['success_rate'], evaluation['metrics']['failure_rate']],
            names=['Success', 'Failure'],
            title="Success vs Failure Rate",
            color_discrete_map={'Success': '#28a745', 'Failure': '#dc3545'}
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Response time by conversation
        response_times = [conv['duration'] for conv in evaluation['conversations']]
        fig_bar = px.bar(
            x=list(range(1, len(response_times) + 1)),
            y=response_times,
            title="Response Time by Conversation",
            labels={'x': 'Conversation', 'y': 'Response Time (seconds)'}
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Conversation details
    st.subheader("💬 Conversation Details")
    
    for i, conv in enumerate(evaluation['conversations']):
        with st.expander(f"Conversation {i+1} {'✅' if conv['success'] else '❌'} - Duration: {conv['duration']:.2f}s"):
            for msg in conv['messages']:
                if msg['speaker'] == 'user':
                    st.markdown(f"""
                    <div class="user-message">
                        <strong>👤 User:</strong> {msg['message']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="bot-message">
                        <strong>🤖 Bot:</strong> {msg['message']}
                    </div>
                    """, unsafe_allow_html=True)

def show_history():
    """Display evaluation history and chat history"""
    st.header("📚 History")
    
    # Create tabs for different types of history
    tab1, tab2 = st.tabs(["🔬 Evaluation History", "💬 Chat History"])
    
    with tab1:
        if not st.session_state.evaluation_results:
            st.info("No evaluation history yet. Run some evaluations to see results here!")
        else:
            # Create dataframe for history
            history_data = []
            for eval_data in st.session_state.evaluation_results:
                history_data.append({
                    'Timestamp': eval_data['timestamp'][:16],
                    'Chatbot': eval_data['config']['name'],
                    'Domain': eval_data['domain'],
                    'Persona': eval_data['persona'],
                    'Success Rate': f"{eval_data['metrics']['success_rate']}%",
                    'Quality Score': f"{eval_data['metrics']['quality_score']}/10",
                    'Avg Time': f"{eval_data['metrics']['avg_time']}s",
                    'Conversations': len(eval_data['conversations'])
                })
            
            history_df = pd.DataFrame(history_data)
            st.dataframe(history_df, use_container_width=True)
            
            # Historical trends
            if len(st.session_state.evaluation_results) > 1:
                st.subheader("📈 Historical Trends")
                
                # Prepare data for trend analysis
                timestamps = [eval_data['timestamp'][:16] for eval_data in st.session_state.evaluation_results]
                success_rates = [eval_data['metrics']['success_rate'] for eval_data in st.session_state.evaluation_results]
                quality_scores = [eval_data['metrics']['quality_score'] for eval_data in st.session_state.evaluation_results]
                
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                
                fig.add_trace(
                    go.Scatter(x=timestamps, y=success_rates, name="Success Rate (%)", line=dict(color='green')),
                    secondary_y=False,
                )
                
                fig.add_trace(
                    go.Scatter(x=timestamps, y=quality_scores, name="Quality Score", line=dict(color='blue')),
                    secondary_y=True,
                )
                
                fig.update_xaxes(title_text="Evaluation Time")
                fig.update_yaxes(title_text="Success Rate (%)", secondary_y=False)
                fig.update_yaxes(title_text="Quality Score", secondary_y=True)
                fig.update_layout(title_text="Performance Trends Over Time")
                
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        show_chat_conversations_history()

# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application"""
    show_header()
    
    # Initialize Groq client from environment variable
    if not st.session_state.api_key_validated:
        with st.spinner("Initializing Groq API from environment..."):
            init_groq_client()
    
    # Sidebar navigation
    st.sidebar.header("🧭 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Dashboard", "Configure Chatbot", "Real User Chat", "Run Evaluation", 
         "Key Metrics", "History"]
    )
    
    # Page routing
    if page == "Dashboard":
        show_dashboard()
    elif page == "Configure Chatbot":
        configure_chatbot()
    elif page == "Real User Chat":
        real_user_chat_interface()
    elif page == "Run Evaluation":
        run_evaluation_ui()
    elif page == "Key Metrics":
        display_key_metrics_dashboard()
    elif page == "History":
        show_history()
    
    # Enhanced footer with environment status
    st.sidebar.markdown("---")
    st.sidebar.markdown("🤖 **Universal Chatbot Evaluator**")
    st.sidebar.markdown("Powered by Groq & Streamlit")
    st.sidebar.markdown("✨ **Features:** Real Chat, 9 Key Metrics, API Authentication")
    
    # API Status
    if st.session_state.api_key_validated:
        st.sidebar.success("🟢 Groq API Ready (from .env)")
    else:
        st.sidebar.error("🔴 Groq API Not Connected")
        st.sidebar.caption("Add GROQ_API_KEY to your .env file")

if __name__ == "__main__":
    main()
