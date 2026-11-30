import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Chatbot API URL (using localhost)
CHATBOT_API_URL = os.getenv("CHATBOT_API_URL", "http://localhost:8000")

# Logging level
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Number of conversations to simulate
SIMULATION_COUNT = int(os.getenv("SIMULATION_COUNT", "5"))

# Timeout for API requests (seconds)
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "10"))
