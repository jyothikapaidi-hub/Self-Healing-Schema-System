"""
config.py – Central configuration for the AI Schema Healing System.
All tuneable thresholds, paths, and model settings live here.
"""

from pathlib import Path

# ─────────────────────────────────────────
# Directory Structure
# logs/    → rotating structured log file
# uploads/ → raw uploaded CSVs (timestamped)
# reports/ → healed CSV + mapping/validation JSONs
# ─────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
LOG_DIR     = BASE_DIR / "logs"
UPLOAD_DIR  = BASE_DIR / "uploads"
REPORT_DIR  = BASE_DIR / "reports"

for _d in (LOG_DIR, UPLOAD_DIR, REPORT_DIR):
    _d.mkdir(exist_ok=True)

# ─────────────────────────────────────────
# Logging
# ─────────────────────────────────────────
LOG_FILE   = LOG_DIR / "schema_healing.log"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_LEVEL  = "INFO"

# ─────────────────────────────────────────
# Ollama / LLM
# ─────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
OLLAMA_GENERATE  = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS      = f"{OLLAMA_BASE_URL}/api/tags"
OLLAMA_MODEL     = "phi3"
OLLAMA_TIMEOUT   = 120          # seconds per request
OLLAMA_RETRIES   = 3            # retry attempts on failure
OLLAMA_RETRY_DELAY = 2          # seconds between retries

# ─────────────────────────────────────────
# Matching Thresholds
# ─────────────────────────────────────────
FUZZY_THRESHOLD         = 75    # minimum rapidfuzz score  (0-100)
AI_CONFIDENCE_THRESHOLD = 0.60  # minimum AI confidence to accept mapping

# ─────────────────────────────────────────
# UI
# ─────────────────────────────────────────
APP_TITLE   = "AI Schema Healing System"
APP_ICON    = "🧠"
APP_VERSION = "2.0.0"
