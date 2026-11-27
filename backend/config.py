import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
# Put your keys in a .env file in this folder, never hardcode them here.
# .env file format:
#   GEMINI_API_KEY=your_key_here
#   HF_API_TOKEN=your_token_here

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- HuggingFace Model ---
HF_MODEL_URL = "https://api-inference.huggingface.co/models/cardiffnlp/twitter-roberta-base-hate-latest"

# --- Groq Model ---
# llama-3.1-8b-instant: fast, free, 14,400 requests/day
GROQ_MODEL = "qwen/qwen3.8-27b"

# --- Gemini Model (fallback if Groq unavailable) ---
GEMINI_MODEL = "gemini-3.8-flash"

# --- Processing limits ---
# Max comments to process per page scan to stay within free tier rate limits
MAX_COMMENTS_PER_SCAN = 50

# --- Confidence threshold ---
# RoBERTa hate confidence must exceed this to trigger Layer 3B fine-grained check
HATE_THRESHOLD = 0.65
