import logging
import json
from datetime import datetime
import os
from config.settings import LOG_LEVEL

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ConversationLogger:
    def __init__(self):
        self.conversations = []
        self.log_dir = "data/conversations"
        os.makedirs(self.log_dir, exist_ok=True)
    
    def log_message(self, conversation_id, speaker, message, timestamp=None):
        if not timestamp:
            timestamp = datetime.now().isoformat()
        
        log_entry = {
            "conversation_id": conversation_id,
            "speaker": speaker,
            "message": message,
            "timestamp": timestamp
        }
        
        self.conversations.append(log_entry)
        logger.info(f"[{conversation_id}] {speaker}: {message}")
    
    def save_conversation(self, conversation_id):
        conversation_data = [
            conv for conv in self.conversations 
            if conv["conversation_id"] == conversation_id
        ]
        
        filename = f"{self.log_dir}/conversation_{conversation_id}.json"
        with open(filename, 'w') as f:
            json.dump(conversation_data, f, indent=2)
        
        logger.info(f"Conversation {conversation_id} saved to {filename}")
    
    def format_conversation_for_display(conversation_data):
        formatted = ""
        for entry in conversation_data:
            speaker = entry.get("speaker", "unknown")
            message = entry.get("message", "")
        
            if speaker == "user":
               formatted += f"{'user': HumanMessage(content='{message}')}\n----\n"
            else:
               formatted += f"{'chat_bot': AIMessage(content='{message}')}\n----\n"
    
        return formatted
