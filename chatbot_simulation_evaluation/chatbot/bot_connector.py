import requests
import time
from config.settings import CHATBOT_API_URL, API_TIMEOUT

class BotConnector:
    """Handles communication with any chatbot API"""

    def __init__(self, api_url=CHATBOT_API_URL):
        self.api_url = api_url

    def send_message(self, session_id, message):
        """Send user message to chatbot and measure response time"""
        payload = {
            "session_id": session_id,
            "message": message
        }
        try:
            start_time = time.time()
            response = requests.post(
                f"{self.api_url}/chat",
                json=payload,
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            data = response.json()
            response_time = time.time() - start_time
            return data.get("response", "Sorry, I didn't understand that."), response_time
        except requests.exceptions.RequestException as e:
            return f"Error: {e}", None
