# 🚀 HackerRank Orchestrate: Support Triage Agent

> **Submission for the HackerRank Orchestrate Hackathon (May 1–2, 2026)**  
> A highly robust, completely terminal-based AI support agent that autonomously triages support tickets across HackerRank, Claude, and Visa. Built with a focus on safety, determinism, and seamless local execution.

---

## 🌟 Key Features & Design Philosophy

This agent is designed to maximize reliability and safety without relying solely on unpredictable LLMs. It uses a **local, offline-first Retrieval-Augmented Generation (RAG) pipeline** backed by deterministic keyword heuristics to ensure that high-risk tickets are safely escalated.

1. **Corpus-first answers**: If retrieval confidence is below `MIN_CONFIDENCE` (0.30), the agent escalates rather than guessing from weak matches.
2. **Offline-capable core**: Routing, embeddings, vector search, risk rules, and template replies run locally without API keys.
3. **Heading-aware RAG**: Chunks carry heading breadcrumbs so retrieved snippets stay readable in isolation.
4. **Risk keywords**: High-risk phrases trigger escalation before optional LLM generation.
5. **Response validation**: All generated responses are validated for quality, cleaned of markdown artifacts, and checked for completeness.
6. **Enhanced retrieval**: Top-K increased to 10 chunks with improved query construction for better accuracy.

**Optional LLMs**: With API keys (see `.env.example`), the generator can use Claude or GPT for more natural responses. Without keys, the agent uses an improved template-based extraction system that produces clean, professional responses grounded in the corpus.

---

## 🏗️ Architecture

The codebase is strictly modularized to separate concerns and make the agent easy to evaluate and extend.

```text
code/
├── main.py         # CLI Orchestrator: Ties the pipeline together
├── config.py       # Central configuration: Thresholds, paths, and risk keywords
├── loader.py       # I/O Manager: Robust CSV parsing and strict schema validation
├── router.py       # Domain Classifier: Maps tickets to HackerRank, Claude, or Visa
├── retriever.py    # Local Vector DB: Markdown chunking → ChromaDB → Cosine retrieval
├── triage.py       # Risk Assessor: Determines request_type, product_area, and status
└── generator.py    # Response Engine: Generates grounded answers or standard fallbacks
```

### Pipeline Data Flow

1. **Loader**: Ingests raw tickets from `support_tickets.csv`.
2. **Router**: Analyzes keywords to securely route the ticket to a specific product domain corpus.
3. **Retriever**: Uses a local embedding model (`all-MiniLM-L6-v2`) to fetch the Top-K chunks from a persistent ChromaDB instance.
4. **Triage**: Synthesizes the domain, retrieval confidence, and ticket text to determine the final `status` (Replied vs. Escalated) and `request_type`.
5. **Generator**: Crafts a polite, grounded response and a transparent technical justification.
6. **Loader**: Writes the strict output schema back to `output.csv`.

---

## ⚙️ Setup & Installation

The agent is built with standard Python tools and requires no complex infrastructure.

### 1. Environment Setup

Create and activate a fresh Python virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

*Core libraries: `sentence-transformers` (local embeddings), `chromadb` (vector store), `pandas` (I/O).*

### 3. API Keys (Optional but Recommended for Top Performance)

For best results, add API keys to enable LLM-powered response generation. Copy `.env.example` to `.env` and add your keys:

```bash
cp code/.env.example code/.env
# Edit code/.env and add your GEMINI_API_KEY (recommended)
```

**Recommended: Google Gemini 2.5 Flash**
- Fastest and cheapest option
- Get API key: https://aistudio.google.com/apikey
- Cost: ~$0.01 for 29 tickets
- Add to `code/.env`:
  ```env
  GEMINI_API_KEY=AIzaSy...your-key-here
  ```

**Alternatives:**
- Anthropic Claude: `ANTHROPIC_API_KEY=sk-ant-...`
- OpenAI GPT: `OPENAI_API_KEY=sk-proj-...`

Without keys, the agent uses an improved template-based extraction system that produces clean, professional responses. With keys, responses are more natural and contextual.

`config.py` loads `.env` from the **repository root** first, then from **`code/`** (root values win if the same variable is set in both).

---

## 🚀 Usage

The CLI (`main.py`) provides multiple execution modes for testing and production.

**1. Process the full evaluation dataset (Generates `output.csv`)**
```bash
python code/main.py
```

**2. Run against the development sample data (Prints an accuracy report)**
```bash
python code/main.py --sample
```

**3. Manual Testing (Triage a single custom ticket)**
```bash
python code/main.py --query "I lost my Visa card in Paris, help!" --subject "Lost Card"
```

**4. Rebuild the Vector Index**
*(Run this if you modify the markdown files in the `data/` directory)*
```bash
python code/main.py --rebuild
```

---

## 🛡️ Escalation & Risk Policy

A core requirement of the hackathon is to handle risky tickets safely. The `triage.py` module enforces a strict escalation policy. 

The agent will **always** escalate (status = `escalated`) if ANY of the following occur:
- **High-Risk Keywords**: The ticket mentions fraud, stolen cards, lawsuits, GDPR, security breaches, or account bans.
- **Service Outages**: Phrases like "site down" or "500 error" trigger an immediate escalation as a `bug`.
- **Low Confidence**: The highest cosine-similarity score from the retriever is below the `MIN_CONFIDENCE` threshold (0.30). The agent refuses to guess.
- **Domain Ambiguity**: The ticket is cross-domain or lacks enough context to confidently map to a specific product.

All escalated tickets receive a standardized, safe handoff response.

---

## 📊 Output Schema Compliance

The agent strictly adheres to the requested output format:

| Column | Behavior |
|---|---|
| `Status` | Binary: `replied` or `escalated`. |
| `Product Area` | Dynamically inferred from the file path of the best retrieval chunk (e.g., `settings`, `privacy`, `screen`). |
| `Response` | User-facing message; template mode is extractive from corpus; LLM mode is instructed to use only the provided context. |
| `Justification` | A transparent log detailing exactly *why* the agent made its routing and escalation decisions. |
| `Request Type` | Classified as `product_issue`, `feature_request`, `bug`, or `invalid`. |

---
*Built with ❤️ for HackerRank Orchestrate.*
