/**
 * content_script.js
 * Extracts visible text from webpage, sends to Flask backend,
 * highlights flagged text directly on the page.
 */

const BACKEND_URL = "http://localhost:5001/analyze";

// Color per category
const LABEL_STYLES = {
  hate_speech:    { bg: "rgba(239,68,68,0.3)",    border: "#ef4444", title: "Hate Speech" },
  abusive:        { bg: "rgba(249,115,22,0.3)",    border: "#f97316", title: "Abusive" },
  threatening:    { bg: "rgba(234,179,8,0.35)",    border: "#eab308", title: "Threatening" },
  sarcastic_hate: { bg: "rgba(168,85,247,0.3)",    border: "#a855f7", title: "Sarcastic Hate" },
  neutral:        { bg: "rgba(34,197,94,0.1)",      border: "#22c55e", title: "Neutral" }
};

// Tags that likely contain user-generated content (comments, posts, text)
const CONTENT_TAGS = ["p", "span", "div", "li", "blockquote", "article", "td", "h3", "h4"];

// Tags to never enter
const SKIP_TAGS = new Set([
  "script", "style", "noscript", "meta", "link", "head",
  "svg", "canvas", "code", "pre", "input", "textarea",
  "select", "button", "nav", "footer", "header"
]);

// Skip text that looks like UI chrome — timestamps, counts, single words, URLs
function isUIText(text) {
  if (text.length < 20) return true;                          // too short to be a comment
  if (/^https?:\/\//.test(text)) return true;                 // URL
  if (/^\d[\d,.\s]*[KMBkmb]?$/.test(text)) return true;      // pure number
  if (/^\d+\s*(min|hour|day|week|month|year)s?\s*ago$/i.test(text)) return true; // timestamp
  if (/^(like|reply|share|report|follow|subscribe|save|edit|delete|more|see more|load more|home|about|menu|close|cancel|ok|sign in|log in|sign up)$/i.test(text)) return true;
  if (/^\d+\s*(likes?|comments?|views?|shares?|replies?|retweets?)$/i.test(text)) return true;
  return false;
}


/**
 * Extract all meaningful text elements from the page.
 * Returns array of { text, element } — element is the DOM node to highlight.
 */
function extractTextElements() {
  const results = [];
  const seen = new Set();

  // Walk every element in the body
  const allElements = document.body.querySelectorAll(CONTENT_TAGS.join(","));

  for (const el of allElements) {
    // Skip hidden
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") continue;

    // Skip if inside a skip tag
    let parent = el.parentElement;
    let skipIt = false;
    while (parent && parent !== document.body) {
      if (SKIP_TAGS.has(parent.tagName.toLowerCase())) { skipIt = true; break; }
      parent = parent.parentElement;
    }
    if (skipIt) continue;

    // Get direct text content (not nested children's text)
    // This prevents double-counting parent and child divs
    const directText = Array.from(el.childNodes)
      .filter(n => n.nodeType === Node.TEXT_NODE)
      .map(n => n.textContent.trim())
      .join(" ")
      .trim();

    if (directText.length < 20) continue;
    if (isUIText(directText)) continue;
    if (seen.has(directText)) continue;

    seen.add(directText);
    results.push({ text: directText, element: el });

    if (results.length >= 50) break;
  }

  // If direct text extraction found nothing useful, fall back to full innerText
  if (results.length === 0) {
    for (const el of allElements) {
      const text = el.innerText?.trim() || "";
      if (text.length < 20 || isUIText(text) || seen.has(text)) continue;
      seen.add(text);
      results.push({ text, element: el });
      if (results.length >= 50) break;
    }
  }

  return results;
}


/**
 * Apply color highlight to a DOM element based on its label.
 */
function highlightElement(el, label, reason, confidence) {
  const style = LABEL_STYLES[label];
  if (!style || label === "neutral") return;

  el.style.backgroundColor = style.bg;
  el.style.outline = `2px solid ${style.border}`;
  el.style.borderRadius = "4px";
  el.style.cursor = "help";
  el.dataset.hatelensLabel = label;
  el.title = `HateLens: ${style.title} (${Math.round(confidence * 100)}%)\n${reason}`;
}


/**
 * Remove all highlights.
 */
function clearHighlights() {
  document.querySelectorAll("[data-hatelens-label]").forEach(el => {
    el.style.backgroundColor = "";
    el.style.outline = "";
    el.style.borderRadius = "";
    el.style.cursor = "";
    el.title = "";
    delete el.dataset.hatelensLabel;
  });
}


/**
 * Main scan: extract → send to backend → highlight results.
 */
async function scanPage() {
  const items = extractTextElements();

  if (items.length === 0) {
    return { error: "No text found on this page. Try scrolling down to load content first." };
  }

  const texts = items.map(i => i.text);

  let response;
  try {
    const res = await fetch(BACKEND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts })
    });

    if (!res.ok) {
      return { error: `Backend error ${res.status}. Is Flask running on port 5001?` };
    }

    response = await res.json();
  } catch (e) {
    return { error: "Cannot reach backend at http://localhost:5001. Make sure Flask is running." };
  }

  // Apply highlights
  const results = response.results || [];
  results.forEach((result, i) => {
    if (items[i]) {
      highlightElement(items[i].element, result.label, result.reason, result.confidence);
    }
  });

  return { summary: response.summary };
}


// Message listener
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.action === "scan") {
    scanPage().then(sendResponse);
    return true;
  }
  if (message.action === "clear") {
    clearHighlights();
    sendResponse({ done: true });
  }
});
