# self-healing-schema-system
# 🧠 Enterprise AI-Powered Schema Healing System

An intelligent, multi-stage, resilient data engineering pipeline designed to automatically detect and repair schema drift between incoming raw data and expected target schemas. Built with **Streamlit**, **Python**, **RapidFuzz**, and **Ollama (local LLM)**.

---

## 🚀 The Business Problem & Solution

In modern data platform engineering, downstream systems (pipelines, warehouses, ML models) demand **exact schema conformity**. In production, schemas drift constantly due to:
* **Abbreviations** (`diag` vs `diagnosis`, `avg_rad` vs `radius mean`)
* **Typos** (`diagnsis` vs `diagnosis`)
* **Naming Conventions** (camelCase, snake_case, spaces, hyphens)
* **Semantics/Synonyms** (`id` / `patient_identifier` vs `person_id`)
* **Jumbled Column Order**

Traditional approaches use simple exact string matching, which breaks on any drift and stalls pipelines. Running all columns through an LLM introduces unacceptable latency and cost. 

### Our Hybrid Solution
This system uses a **4-stage progressive matching pipeline**. It resolves simple mismatches deterministically in milliseconds, isolating only the most ambiguous columns for Local LLM semantic matching.

---

## 🏗️ Architecture & Processing Pipeline

```
                                  +-----------------------+
                                  |  Incoming Data CSV    |
                                  +-----------+-----------+
                                              |
                                              v
                              +---------------+---------------+
                              |    Stage 1: Exact Matching    | (Instant)
                              +---------------+---------------+
                                              | (unmatched)
                                              v
                              +---------------+---------------+
                              |  Stage 2: Normalized Matching | (Instant)
                              +---------------+---------------+
                                              | (unmatched)
                                              v
                              +---------------+---------------+
                              |    Stage 3: Fuzzy Matching    | (Deterministic; RapidFuzz)
                              +---------------+---------------+
                                              | (unmatched)
                                              v
                              +---------------+---------------+
                              |   Stage 4: Semantic AI Match  | (Local LLM; Phi-3 via Ollama)
                              +---------------+---------------+
                                              |
                                              v
                              +---------------+---------------+
                              |    Post-Mapping Validation    | (Duplicate & missing checks)
                              +---------------+---------------+
                                              |
                                              v
                              +---------------+---------------+
                              |     Schema Reconstruction     | (Reorder, cast, pad missing)
                              +-------------------------------+
```

### 1. Progressive Matching Stages
1. **Stage 1 - Exact String Matching**: Fast, direct map.
2. **Stage 2 - Case & Delimiter Normalization**: Lowercases, strips punctuation, and normalizes space, hyphens, and underscores to plain spaces. 
3. **Stage 3 - Token-based Fuzzy Matching**: Uses `rapidfuzz` (Levenshtein distance) on normalized tokens to catch typos and abbreviations (e.g., `rad_mean` -> `radius mean`).
4. **Stage 4 - Semantic AI Matching**: Unresolved columns are sent to a local LLM with structural constraints. The LLM processes semantic pairs (e.g., `patient_identifier` -> `person_id`) and returns JSON mapping with confidence levels.

### 2. Validation & Security Layer
* **Missing Column Analysis**: Flags expected columns that could not be healed.
* **Duplicate Mapping Prevention**: Blocks multiple raw source columns from mapping to the same expected column.
* **Extra Column Detection**: Flags unexpected incoming columns.
* **Structured Auditing**: Reports are saved in `reports/` and uploaded datasets are versioned under `uploads/`.

---

## 🛠️ Code Structure

```
self_healing_data/
├── app.py               # Streamlit frontend (Black, Gold, White & Charcoal UI)
├── schema_healer.py     # Orchestrator & Ollama integration (retry logic, fallback)
├── matcher.py           # Multi-stage MatchEngine & MatchReport dataclass
├── validator.py         # SchemaValidator & ValidationReport dataclass
├── utils.py             # Normalization, CSV parsers, JSON extractors
├── logger.py            # Rotating file & console logging handler
├── config.py            # Global thresholds, model, and directory configuration
├── requirements.txt     # Python dependencies
├── .gitignore           # Keeps data/logs/reports local
├── sample_expected_schema.csv
└── sample_incoming_data.csv
```

---

## 🎨 Enterprise UI Theme (Black & Gold)
The Streamlit interface is custom-styled with a high-fidelity **Black & Gold Glassmorphism** design:
* **Background**: Rich dark radial gradient (`#1a1400` to `#0a0a0a`)
* **Primary Accents**: Luxurious gold (`#C9A547`)
* **Sub-accents**: Charcoal, clean whites, and distinct green/blue/orange badges indicating the matching strategy.
* **Features**: Dynamic pulsing brain logo, download buttons for Healed CSV, Mapping JSON, and Validation reports, and side-by-side interactive comparison views.

---

## 🚦 How to Setup & Run

### Prerequisites
* Python 3.9+
* Ollama installed locally

### Setup
1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd self_healing_data
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Start Ollama and download the model:
   ```bash
   # In your command prompt / terminal:
   ollama run phi3
   ```

4. Launch the application:
   ```bash
   streamlit run app.py
   ```

---

## 📸 Output & Demonstrations

### 1. Upload & Preview
Upload the test files (`sample_expected_schema.csv` and `sample_incoming_data.csv`).
* ![Preview](media/uploaded_files_summary.png)

### 2. Strategy Metrics & Mappings
Click **Run Schema Healing**.
* ![Strategy Metrics](media/matching_strategy_summary.png)

### 3. Downloads
* ![Downloads](media/download_button.png)

### 4. Output Demo
* 🎥 [View Demo](media/output.mp4)
