# HateLens — Multilingual Hate Speech Detection Extension

A Chrome browser extension that scans any webpage for hate speech, abusive, threatening, and sarcastic hate content — in **10+ languages**. Built as a college capstone project.

---

## Demo

![HateLens detecting multilingual hate speech](screenshots/demo.png)

The extension highlights flagged content directly on the page with color-coded overlays and shows a category-wise summary in the popup.

---

## What Makes This Novel

Most hate speech detectors are:
- English only
- Binary (hate / not hate)
- Platform-specific

HateLens is:
- **Multilingual** — English, Hindi, Urdu, Hinglish, Arabic, French, German, Spanish, and more
- **5-category** — hate speech, abusive, threatening, sarcastic hate, neutral
- **Any webpage** — works everywhere, not tied to one platform
- **95.3% accuracy** on a 43-sample multilingual benchmark

---

## Architecture

The pipeline cherry-picks the best idea from each of the three major LLMs:

```
Webpage Text
     ↓
Layer 1: Language Detection (langdetect — free, local)
     ↓
Layer 2: Translation to English (Groq/Qwen — if non-English)
     ↓
Layer 3A: Keyword Rules (Hinglish + English patterns — instant)
     ↓
Layer 3B: toxic-bert (local English toxicity model)
     ↓
Layer 3C: Groq/Qwen fine-grained classification (5 categories)
     ↓
Highlight on page + summary in popup
```

| Idea Source | What We Took | Where It Appears |
|---|---|---|
| **Gemini** | Language-agnostic multilingual handling | Layer 1 + 2 |
| **Claude** | Principle-based classification | Groq prompt with defined rules |
| **GPT-4** | Separate modular classifier layer | toxic-bert as dedicated gate |

---

## Accuracy

| Category | Accuracy |
|---|---|
| Neutral | 100% |
| Abusive | 89% |
| Threatening | 100% |
| Hate Speech | 90% |
| Sarcastic Hate | 100% |
| **Overall** | **95.3%** |

---

## Setup

### Step 1 — Get Free API Keys

| Service | URL | Free Tier |
|---|---|---|
| Groq | console.groq.com | 14,400 req/day |
| HuggingFace | huggingface.co/settings/tokens | Free (Read only) |

### Step 2 — Backend Setup

```bash
cd backend
python3 -m venv venv
source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt

# Create your .env file from the template
cp .env.example .env
# Edit .env and add your API keys
```

### Step 3 — Run the Backend

```bash
python app.py
```

You should see:
```
Running on http://localhost:5001
```

### Step 4 — Load the Extension in Chrome

1. Open Chrome → go to `chrome://extensions`
2. Turn on **Developer Mode** (top right)
3. Click **Load Unpacked**
4. Select the `extension/` folder
5. Click the HateLens icon in your toolbar

### Step 5 — Use It

1. Go to any webpage with comments (YouTube, Reddit, Twitter/X, news sites)
2. Click the HateLens icon
3. Click **Scan This Page**
4. Flagged text gets highlighted on the page
5. Summary shows category counts in the popup

> **Note:** For local `file://` pages, go to `chrome://extensions` → HateLens → Details → enable **"Allow access to file URLs"**

---

## Color Legend

| Color | Category |
|---|---|
| 🔴 Red | Hate Speech |
| 🟠 Orange | Abusive |
| 🟡 Yellow | Threatening |
| 🟣 Purple | Sarcastic Hate |
| 🟢 Green | Neutral |

---

## Languages Supported

English · Hindi (Devanagari) · Urdu · Hinglish · Roman Urdu · Arabic · French · German · Spanish · and any language Groq can translate

---

## Known Limitations

- Processes max 50 text chunks per scan (free tier rate limit protection)
- Requires Flask backend running locally
- Sarcastic hate in non-English languages has lower accuracy
- Code-mixed text detection depends on `langdetect` accuracy
- Dynamic content (infinite scroll) needs a re-scan

---

## Project Context

Built as a college capstone demonstrating:
- Deep theoretical comparison of GPT-4, Claude, and Gemini architectures
- Novel pipeline design cherry-picking the best idea from each model
- Practical browser extension with real multilingual capability
- 95.3% accuracy across 5 hate speech categories and 10+ languages

**GitHub:** https://github.com/Pri04jain/hatelens-extension
