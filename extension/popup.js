/**
 * popup.js
 * Controls the extension popup UI.
 * Sends scan/clear messages to content_script.js.
 */

const scanBtn   = document.getElementById("scan-btn");
const statusEl  = document.getElementById("status");
const errorEl   = document.getElementById("error-msg");
const summaryEl = document.getElementById("summary");
const clearBtn  = document.getElementById("clear-btn");
const totalLine = document.getElementById("total-line");

const COUNTS = ["hate_speech", "abusive", "threatening", "sarcastic_hate", "neutral"];


function setStatus(msg) {
  statusEl.textContent = msg;
}

function setError(msg) {
  errorEl.textContent = msg;
}

function clearError() {
  errorEl.textContent = "";
}

function showSummary(summary) {
  summaryEl.style.display = "block";

  COUNTS.forEach(key => {
    const el = document.getElementById(`count-${key}`);
    if (el) el.textContent = summary[key] ?? 0;
  });

  const flagged = (summary.hate_speech || 0) +
                  (summary.abusive || 0) +
                  (summary.threatening || 0) +
                  (summary.sarcastic_hate || 0);

  totalLine.textContent =
    `${flagged} flagged out of ${summary.total || 0} scanned`;
}


// ── Scan Button ───────────────────────────────────────────────────────────────

scanBtn.addEventListener("click", async () => {
  clearError();
  scanBtn.disabled = true;
  scanBtn.textContent = "Scanning…";
  setStatus("Extracting text from page…");

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  chrome.tabs.sendMessage(tab.id, { action: "scan" }, (response) => {
    scanBtn.disabled = false;
    scanBtn.textContent = "Scan This Page";

    if (chrome.runtime.lastError) {
      setError("Could not connect to page. Try refreshing.");
      setStatus("");
      return;
    }

    if (!response) {
      setError("No response from content script.");
      setStatus("");
      return;
    }

    if (response.error) {
      setError(response.error);
      setStatus("");
      return;
    }

    setStatus("Done.");
    showSummary(response.summary);
  });
});


// ── Clear Button ──────────────────────────────────────────────────────────────

clearBtn.addEventListener("click", async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  chrome.tabs.sendMessage(tab.id, { action: "clear" }, () => {
    summaryEl.style.display = "none";
    setStatus("");
    clearError();
    scanBtn.textContent = "Scan This Page";
  });
});
