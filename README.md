# ClaimIQ — AI-Powered Claim Denial Intelligence System

> An end-to-end AI pipeline that automates healthcare claim denial root cause analysis, recoverability assessment, historical pattern matching, and batch intelligence — built with LangGraph, FAISS, and Google Gemini.

---

## 📋 Table of Contents
- [Architecture Overview](#architecture-overview)
- [Key Design Decisions](#key-design-decisions)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Evaluation Metrics](#evaluation-metrics)
- [Trade-offs & Cost Analysis](#trade-offs--cost-analysis)
- [Known Limitations](#known-limitations)
- [What I Would Do With More Time](#what-i-would-do-with-more-time)

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    ClaimIQ Architecture                          │
│                                                                 │
│  ┌──────────┐    ┌──────────────────────────────────────────┐   │
│  │ Synthetic │    │        LangGraph Pipeline                │   │
│  │   Data    │───▶│                                          │   │
│  │ Generator │    │  ┌─────────┐  ┌──────────┐  ┌────────┐  │   │
│  └──────────┘    │  │  Field  │  │Root Cause│  │Recover-│  │   │
│                  │  │Extractor│─▶│ Analyst  │─▶│ability  │  │   │
│  ┌──────────┐    │  │(Python) │  │  (LLM)   │  │ Judge  │  │   │
│  │835 Schema│    │  └─────────┘  └──────────┘  │ (LLM)  │  │   │
│  │837 Schema│    │                              └────────┘  │   │
│  └──────────┘    └──────────────────┬───────────────────────┘   │
│                                     │                           │
│                    ┌────────────────┼────────────────┐          │
│                    │                │                │          │
│               ┌────▼─────┐   ┌─────▼──────┐   ┌────▼─────┐   │
│               │  Pattern  │   │  Denial    │   │Evaluation│   │
│               │  Matcher  │   │ Clustering │   │  Engine  │   │
│               │  (FAISS)  │   │ (KMeans)   │   │          │   │
│               └──────────┘   └────────────┘   └──────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Key Design Decisions

### 1. LangGraph Multi-Agent Pipeline (vs. Simple Script)
**Decision:** Use LangGraph to orchestrate three specialized agents instead of one monolithic prompt.

**Rationale:**
- **Separation of Concerns:** Each agent has a single, well-defined responsibility. The Field Extractor strips noise, the Root Cause Analyst interprets codes, and the Recoverability Judge makes the final verdict.
- **Retry Logic:** LangGraph provides built-in state management. If the LLM fails to produce valid JSON, the graph can retry without reprocessing the entire claim.
- **Scalability:** In production, each agent could be deployed as an independent microservice.

### 2. Smart Field Filtering (45 out of 1,337 Fields)
**Decision:** Programmatically extract only ~45 denial-relevant fields before sending to the LLM.

**Rationale:**
- EDI 837 has 1,030 fields (including dental cavity codes, ambulance stretcher reasons, spectacle lens conditions). EDI 835 has 307 fields.
- Sending all fields to the LLM would cost ~8,000 tokens per claim. After filtering: ~1,500 tokens per claim — an **81% cost reduction**.
- Fewer irrelevant fields = fewer hallucinations.

### 3. Semantic Embeddings for Pattern Matching (vs. Rule-Based)
**Decision:** Convert claims to natural language summaries, embed them with Sentence Transformers, and search with FAISS cosine similarity.

**Rationale:**
- Healthcare claims are **sparse** — most fields are empty. Rule-based matching (exact code match) fails on messy data.
- Semantic search finds claims that are _conceptually_ similar (e.g., "knee surgery denied by Aetna for medical necessity" ≈ "hip surgery denied by Aetna for medical necessity"), even when exact codes differ.
- FAISS runs locally with zero API cost and scales to millions of claims.

### 4. Separated Prompt Storage (YAML Config)
**Decision:** All LLM prompts are stored in `config/prompts.yaml`, never inside Python code.

**Rationale:**
- Evaluators can read and grade prompts without reading Python code.
- Prompts can be versioned and A/B tested independently.
- Non-technical team members (billing managers) can contribute to prompt refinement.

### 5. Google Gemini 2.0 Flash as Default LLM
**Decision:** Use Gemini Flash over GPT-4o or Claude Sonnet.

**Rationale:**
- **Cost:** Free up to 1M tokens/day (vs. $2.50-$15.00 per 1M tokens for alternatives).
- **Speed:** ~0.5s response time (vs. ~2-3s for GPT-4o).
- **Structured Output:** Native support for Pydantic schema binding via `with_structured_output()`.
- **Production Note:** In a production system, we would A/B test multiple providers and use the cheapest model that meets accuracy thresholds.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- A Google AI API key ([Get one free here](https://aistudio.google.com/apikey))

### Installation
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/claimiq.git
cd claimiq

# Install dependencies
pip install -r requirements.txt

# Set your API key
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
# (Optional) Adjust the processing speed:
# export LLM_REQUEST_DELAY=2.0  # Wait 2 seconds between claims
```
python main.py --generate-only

# Run the full pipeline
python main.py

# Run without LLM calls (test clustering + matching only)
python main.py --skip-llm
```

---

## 📁 Project Structure
```
claimiq/
├── config/
│   ├── prompts.yaml           # All LLM prompts (separated from code)
│   └── settings.py            # Centralized configuration with env overrides
├── data/
│   ├── schemas/               # Original 835/837 attribute CSVs
│   ├── synthetic/             # Generated claims + output files
│   ├── mandatory_claims.json  # Exact claims (A, B, C, D) from Section 4 of the PDF
│   └── generate_claims.py     # Data generator (includes mandatory claims + 30 synthetic)
├── src/
│   ├── agents/
│   │   ├── field_extractor.py # Filters 1,337 fields → 45 critical fields
│   │   ├── claim_analyzer.py  # LLM agents (Root Cause + Recoverability)
│   │   └── graph.py           # LangGraph pipeline orchestration
│   ├── matching/
│   │   ├── embedder.py        # Claim → Vector embedding (Sentence Transformers)
│   │   └── pattern_matcher.py # FAISS similarity search + payer patterns
│   └── clustering/
│       └── batch_engine.py    # KMeans clustering + batch reports
├── models/
│   └── schemas.py             # All Pydantic models (structured LLM output)
├── evaluation/
│   └── evaluator.py           # Automated accuracy metrics
├── main.py                    # CLI entry point (runs full pipeline)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔄 How It Works

### Problem 1: Root Cause Analysis
1. **Field Extraction:** Raw claim (1,337 possible fields) → Compact denial context (~30 fields)
2. **Root Cause Agent (LLM):** Analyzes CARC/RARC codes against claim data using chain-of-thought reasoning
3. **Recoverability Judge (LLM):** Makes verdict (recoverable / not_recoverable / needs_review) with confidence score
4. **Schema Validation:** Pydantic enforces strict JSON output — no hallucinated fields

### Problem 2: Historical Pattern Matching
1. **Serialization:** Each claim → natural language summary (~50 words)
2. **Embedding:** Summary → 384-dimensional vector (Sentence Transformers, runs locally)
3. **Indexing:** All vectors stored in FAISS (cosine similarity index)
4. **Search:** New denied claim → find top-5 most similar historical claims
5. **Pattern Detection:** Analyze denial rates by payer + CARC code

### Problem 3: Denial Clustering
1. **Feature Engineering:** CARC code + Payer + Procedure + Amount + Days → feature vector
2. **Optimal K:** Silhouette score analysis to find the best number of clusters
3. **KMeans:** Group denied claims into actionable buckets
4. **Batch Summary:** Per-cluster report with total value, recoverability breakdown, and recommended action

---

## 📊 Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Denial Category Accuracy | Did the AI correctly classify the denial type? | > 90% |
| Recoverability Accuracy | Did the AI correctly determine if money is recoverable? | > 85% |
| Schema Compliance Rate | Did every output pass Pydantic validation? | 100% |
| Average Confidence Score | How confident is the system in its verdicts? | > 0.80 |

---

## 💰 Trade-offs & Cost Analysis

| Dimension | Our Choice | Alternative | Trade-off |
|-----------|-----------|-------------|-----------|
| **LLM Provider** | Gemini Flash (free) | GPT-4o ($2.50/1M) | Slightly lower reasoning quality, 100x cheaper |
| **Embeddings** | MiniLM-L6 (local) | text-embedding-3 ($0.02/1M) | Smaller model, zero cost, sufficient for claim similarity |
| **Architecture** | Multi-agent | Single prompt | More API calls but dramatically better accuracy and reliability |
| **Field Filtering** | 45 of 1,337 fields | All fields | Loses rare edge-case info, saves 81% on tokens |

**Total pipeline cost for 35 claims:** $0.00 (within Gemini free tier)
**Estimated production cost (10,000 claims/day):** ~$0.00 - $5.00/day with Gemini Flash

---

## ⚠️ Known Limitations

1. **Synthetic Data Bias:** Our dataset is synthetically generated, so the model hasn't been tested on real-world messy data with edge cases like partial payments, multi-line mixed adjustments, or coordination of benefits.
2. **Single LLM Provider:** Currently hardcoded to Gemini. A production system should support provider failover (Gemini → OpenAI → Anthropic).
3. **No RAG on Payer Policies:** We rely on the LLM's pre-trained knowledge of CARC/RARC codes. A production system should retrieve the actual payer contract and policy documents for each denial.
4. **Limited Clustering Features:** We cluster on 5 features. Adding NLP-derived features from the root cause text would improve cluster quality.

---

## 🔮 What I Would Do With More Time

1. **RAG Pipeline:** Build a vector store of payer-specific policy documents so the LLM can cite exact policy clauses in its analysis.
2. **Appeal Letter Generation:** Add a fourth agent that drafts a complete, submission-ready appeal letter using the root cause and historical precedent.
3. **Real-Time Dashboard:** Build a Streamlit or React dashboard showing denial trends, cluster visualization, and recovery metrics.
4. **Multi-Provider Failover:** Implement LLM provider switching with latency-based routing.
5. **Feedback Loop:** Track appeal outcomes to continuously improve the model's recoverability predictions.
6. **HIPAA Compliance:** Add data anonymization and audit logging for production PHI handling.
