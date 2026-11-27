# HateLens — Multilingual Hate Speech Detection Extension

A Chrome browser extension that scans any webpage for hate speech, abusive,
threatening, and sarcastic hate content — in any language.

---

## Setup (5 steps)

### Step 1 — Get Your Free API Keys

**Gemini Flash (Google AI Studio)**
1. Go to https://aistudio.google.com
2. Sign in with any Google account
3. Click "Get API Key" → Create API Key
4. Copy the key

**HuggingFace**
1. Go to https://huggingface.co and create a free account
2. Go to Settings → Access Tokens → New Token
3. Copy the token

---

### Step 2 — Set Up the Backend

```bash
cd hate-speech-extension/backend

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate       # Mac/Linux
# venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt

# Create your .env file
touch .env
```

Add this to your `.env` file:
```
GEMINI_API_KEY=paste_your_gemini_key_here
HF_API_TOKEN=paste_your_huggingface_token_here
```

---

### Step 3 — Run the Backend

```bash
python app.py
```

You should see:
```
Running on http://localhost:5000
```

Leave this terminal open while using the extension.

---

### Step 4 — Load the Extension in Chrome

1. Open Chrome and go to `chrome://extensions`
2. Turn on **Developer Mode** (top right toggle)
3. Click **Load Unpacked**
4. Select the `hate-speech-extension/extension/` folder
5. The HateLens icon will appear in your toolbar

---

### Step 5 — Use It

1. Go to any webpage (YouTube, Twitter/X, Reddit, news site, etc.)
2. Click the HateLens icon in the Chrome toolbar
3. Click **Scan This Page**
4. Wait for results — flagged text will be highlighted on the page
5. The popup shows a summary count per category

---

## Colour Legend

| Colour | Category |
|--------|----------|
| 🔴 Red | Hate Speech |
| 🟠 Orange | Abusive |
| 🟡 Yellow | Threatening |
| 🟣 Purple | Sarcastic Hate |
| 🟢 Green | Neutral |

---

## Architecture Summary

```
Webpage Text
    ↓
Layer 1: Language Detection (langdetect — free, local)
    ↓
Layer 2: Normalization to English (Gemini Flash — if non-English)
    ↓
Layer 3A: Binary hate check (HuggingFace RoBERTa — fast gate)
    ↓ (only if flagged)
Layer 3B: Fine-grained 5-category classification (Gemini Flash + principles)
    ↓
Highlight on page + summary in popup
```

---

## Known Limitations

- Processes max 50 text chunks per scan (free tier rate limit protection)
- Sarcastic hate detection accuracy is low — this is a known limitation of all LLMs
- Requires the Flask backend to be running locally
- New comments loaded dynamically (infinite scroll) need a re-scan
- Code-mixed text (Hinglish, Roman Urdu) detection accuracy is ~70-80%

---

## Project Context

Built as a college capstone project demonstrating:
- Deep comparison of GPT-4, Claude, and Gemini architectures
- Novel pipeline design that cherry-picks the best idea from each model
- Practical browser extension with real multilingual capability
