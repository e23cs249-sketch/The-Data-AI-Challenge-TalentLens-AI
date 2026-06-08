# TalentLens AI Candidate Ranker

## Overview

TalentLens AI is a hybrid AI-powered candidate ranking system that combines rule-based scoring with **semantic embeddings** to identify the best-fit candidates for specialized AI/ML roles. 

The system uses **sentence-transformers** to compute semantic similarity between candidate profiles and job descriptions, ensuring that candidates are ranked based on both traditional keyword matching and deep semantic understanding.

This submission is aligned to the hackathon prompt: it includes a working backend ranking pipeline, a React frontend dashboard with explainability features, a documented approach PDF, and a ranked candidate output. 

**Submission includes:**
- **GitHub Repository**: Complete working code, frontend, and backend
- **Approach PDF**: [APPROACH.pdf](ai-candidate-ranker/Frontend/src/APPROACH.pdf) — detailed explanation of the ranking algorithm and methodology
- **Ranked Output**: `output/submission.csv` — top 100 ranked candidates with explainability scores
- **Architecture**: Hybrid scoring with semantic embeddings and rule-based matching
- **Dashboard**: React frontend with score explainability and AI-powered chat insights

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    AI Candidate Ranker                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  INPUT LAYER                                                    │
│  ┌──────────────────┐         ┌──────────────────────┐          │
│  │ Job Description  │         │ Candidate Profiles   │          │
│  │ (text)           │         │ (JSONL format)       │          │
│  └────────┬─────────┘         └──────────┬───────────┘          │
│           │                              │                      │
│  PROCESSING LAYER                        │                      │
│  ┌────────▼──────────────────────────────▼──────────────────┐   │
│  │        Backend Ranking Engine (rank_candidates.py)       │   │
│  ├─────────────────────────────────────────────────────────┤    
│  │                                                         │    │
│  │  1. SEMANTIC SCORING (SentenceTransformers)           │      │
│  │     ├─ Load all-MiniLM-L6-v2 embedding model          │      │
│  │     ├─ Encode job description → embedding vector     │       │
│  │     ├─ For each candidate:                            │  │
│  │     │  ├─ Combine profile + skills + history → text  │  │
│  │     │  ├─ Encode candidate text → embedding vector   │  │
│  │     │  ├─ Compute cosine similarity [0-1]             │  │
│  │     │  └─ Scale to [0-50] score                       │  │
│  │     └─ Normalized semantic score (0-50)              │  │
│  │                                                         │  │
│  │  2. RULE-BASED SCORING (Traditional Keywords)         │  │
│  │     ├─ Title Matching (+40 for AI/ML titles)          │  │
│  │     ├─ Experience Level (+15-25 for 4-11 years)      │  │
│  │     ├─ Skills Match (+5 per core skill)              │  │
│  │     ├─ Career History Keywords (+10-35 per role)    │  │
│  │     ├─ JD Phrase Overlap (+6-15 per phrase)         │  │
│  │     ├─ Recruiter Signals (response rate, open work)  │  │
│  │     └─ Rule-based score (unbounded)                 │  │
│  │                                                         │  │
│  │  3. FINAL SCORE COMPUTATION                          │  │
│  │     Final Score = Rule Score + Semantic Score (0-50) │  │
│  │                                                         │  │
│  └─────────────────────────────────────────────────────────┘  │
│           │                                                    │
│  OUTPUT LAYER                                                  │
│  ┌────────▼──────────────────────────────────┐                │
│  │        submission.csv (Ranked Results)    │                │
│  │  Columns:                                 │                │
│  │  - candidate_id                           │                │
│  │  - rank                                   │                │
│  │  - score (final score)                    │                │
│  │  - rule_score (explainability)           │                │
│  │  - semantic_score (explainability)       │                │
│  └────────┬─────────────────────────────────┘                │
│           │                                                    │
│  FRONTEND LAYER                                                │
│  ┌────────▼──────────────────────────────────┐                │
│  │     React Dashboard (Vite Frontend)      │                │
│  │                                          │                │
│  │  - Home: Dataset overview                │                │
│  │  - Explore: Search & filter              │                │
│  │  - Results: Ranked table w/ scores      │                │
│  │  - Assistant: AI-powered insights        │                │
│  └──────────────────────────────────────────┘                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Problem Statement

Recruiters often review hundreds of candidate profiles and may miss highly relevant candidates for specialized AI/ML roles.

This project builds a candidate ranking system that analyzes candidate profiles, reads the job description, and ranks candidates based on their fit for the role using **both semantic understanding and traditional keyword matching**.

The system processes candidate data, assigns both rule-based and semantic scores, and generates a ranked submission file with full explainability.

## Data Sets

The code uses the provided dataset and job description to compute candidate fit.
- Candidate data: `ai-candidate-ranker/data/candidates.jsonl`
- Job description: `ai-candidate-ranker/data/job_description.txt`
- Generated ranked output: `output/submission.csv`

Challenge dataset link:

[Click Here](https://drive.google.com/file/d/1MfD47XvVdRKBGRAyzGOxDCEf2ve96Jjo/view?usp=drive_link)

This repository includes the ranking code, frontend dashboard, and the approach PDF stored at `ai-candidate-ranker/Frontend/src/APPROACH.pdf`.

The backend ranking algorithm reads the job description file and weights candidates based on relevance to the role, including retrieval, embeddings, ranking, LLM, product, startup, and production deployment signals.

---

## Approach

The ranking model uses a **hybrid scoring system** combining semantic embeddings and traditional keyword matching.

### Semantic Similarity Scoring

**Technology**: Sentence-Transformers (all-MiniLM-L6-v2)

The system computes semantic embeddings using the all-MiniLM-L6-v2 model which is optimized for semantic similarity tasks. Here's how it works:

1. **Job Description Embedding**: The job description is encoded into a 384-dimensional embedding vector
2. **Candidate Embedding**: Each candidate's profile (current title + skills + career history + summary) is encoded into the same embedding space
3. **Similarity Calculation**: Cosine similarity between job and candidate embeddings is computed [0-1 range]
4. **Score Normalization**: Similarity is scaled to [0-50] for balanced contribution to final score

**Benefits**:
- Captures semantic meaning beyond keyword matching
- Finds candidates with relevant experience even if they use different terminology
- Robust to domain-specific language variations
- Pre-trained on millions of sentences, generalizes well

**Code Implementation** (`ai-candidate-ranker/Backend/src/rank_candidates.py`):
```python
# Embedding model initialization
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
job_embedding = embedding_model.encode(job_description, convert_to_numpy=True)

# For each candidate:
candidate_embedding = embedding_model.encode(candidate_text_unit, convert_to_numpy=True)
similarity = cosine_similarity([job_embedding], [candidate_embedding])[0][0]
semantic_score_normalized = max(0, (similarity + 1) * 50)  # Scale [0-50]
```

---

### Rule-Based Scoring

The system also maintains traditional keyword-based scoring for explicit signals:

#### 1. Job Title Matching

Candidates receive higher scores if their current title aligns with AI/ML-related roles such as:

- AI Engineer
- ML Engineer
- Applied ML Engineer
- Search Engineer
- NLP Engineer
- Recommendation Systems Engineer
- Data Scientist

Non-relevant titles such as Accountant, Marketing, HR, Sales, etc. receive penalties.

**Score**: +40 for AI/ML titles, -60 for irrelevant titles

---

#### 2. Experience Level

Candidates with experience levels closer to the target range receive additional points.

Preferred experience range:
- 5–9 years: +25 points
- 4–11 years: +15 points

---

#### 3. Core Skills Matching

The model rewards candidates possessing skills relevant to the job description, including:

- RAG
- Embeddings
- Semantic Search
- Vector Search
- Information Retrieval
- Pinecone
- FAISS
- Milvus
- Qdrant
- Weaviate
- Elasticsearch
- OpenSearch
- BM25
- Learning to Rank
- Recommendation Systems
- Sentence Transformers
- LLMs
- LoRA
- Fine-Tuning LLMs

**Score**: +5 per matching core skill

---

#### 4. Career History Analysis

The strongest signal comes from previous work experience.

The model searches job history descriptions for evidence of:

- Recommendation Systems
- Ranking Systems
- Semantic Search
- Retrieval Systems
- Learning-to-Rank
- Embeddings
- Vector Search
- Pinecone
- FAISS
- Milvus
- Qdrant
- BM25
- Production Deployments
- Evaluation Metrics
- Search Relevance Optimization

Candidates with hands-on experience building ranking, search, retrieval, or recommendation systems receive significantly higher scores.

**Score**:
- Search Engineer role: +30
- Recommendation roles: +35
- ML/AI Engineer roles: +25
- Keywords in job description: +10 each

---

#### 5. Job Description Phrase Matching

The system matches specific phrases from the job description to candidate content:

- "embeddings": +15
- "retrieval": +15
- "semantic search": +15
- "ranking": +15
- "production"/"deployed": +12
- "evaluation"/"benchmark": +8-10

---

#### 6. Recruiter Signals

Additional signals used:

- Open To Work: +10
- Response Rate: ×20 (multiplier on 0-1 scale)
- Search Appearance (30d): +0-15 (capped)

---

### Final Score Calculation

```
Final Score = Rule-Based Score + (Semantic Score × 0.5)
```

**Score Distribution**:
- Rule-based scores are unbounded (typically 50-200+)
- Semantic scores contribute 0-50 points
- This balances traditional signals with semantic understanding

**Explainability**: The system outputs both components so evaluators can understand what factors drove each candidate's ranking.

---

## Project Structure

```
AI_Candidate_Ranker/
│
├── ai-candidate-ranker/
│   ├── data/
│   │   ├── candidate_schema.json
│   │   ├── candidates.jsonl
│   │   ├── job_description.txt
│   │   └── sample_submission.csv
│   │
│   ├── Backend/
│   │   └── src/
│   │       ├── rank_candidates.py (Main ranking engine with embeddings)
│   │       └── validate_top20.py
│   │
│   ├── Frontend/
│   │   ├── public/
│   │   │   └── submission.csv
│   │   ├── src/
│   │   │   ├── app.jsx
│   │   │   ├── index.css
│   │   │   ├── main.jsx
│   │   │   ├── components/
│   │   │   │   ├── table.jsx (Enhanced with score breakdown)
│   │   │   │   ├── chatbot.jsx
│   │   │   │   ├── filters.jsx
│   │   │   │   ├── header.jsx
│   │   │   │   └── insightpanel.jsx
│   │   │   └── utils/
│   │   │       ├── analyzedata.js
│   │   │       └── chatengine.js
│   │   ├── package.json
│   │   ├── vite.config.js
│   │   └── index.html
│   │
│   └── APPROACH.pdf
│
├── output/
│   └── submission.csv
│
├── requirements.txt (Python dependencies including sentence-transformers)
├── README.md
└── .venv/ (Python virtual environment)
```

## Installation & Dependencies

### Python Requirements

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or on Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

**Key Python packages** (`requirements.txt`):
```
sentence-transformers>=2.2.2
scikit-learn>=1.3.0
numpy>=1.24.0
```

The `sentence-transformers` package provides pre-trained models for semantic embeddings. The `all-MiniLM-L6-v2` model is automatically downloaded on first use (~80MB).

### Frontend Requirements

```bash
cd ai-candidate-ranker
npm install
```

---

## How to Run

### 1. Run the Backend Ranking Engine

Navigate to the backend source folder:

```bash
cd ai-candidate-ranker/Backend/src
```

Activate the Python environment:

```bash
python -m venv .venv  # If not already created
.venv\Scripts\activate
pip install -r ../../../requirements.txt
```

Run the ranking script:

```bash
python rank_candidates.py
```

**Output**: This generates `output/submission.csv` with rankings, rule scores, and semantic scores.

```
TOP 20 CANDIDATES

Rank   Candidate ID                   Title                          Rule Score   Semantic      Final Score  
-------------------------------------------------------------------------------------------------------
1      CAND_0018499                   AI Engineer                    185.50       24.30         209.80
2      CAND_0030953                   ML Engineer                    172.20       22.15         194.35
...
```

The CSV output includes explainability columns:
- `candidate_id`: Unique identifier
- `rank`: Ranking position (1-100)
- `score`: Final combined score
- `rule_score`: Traditional keyword-based score
- `semantic_score`: Semantic similarity score contribution

---

### 2. Frontend Dashboard

Copy the generated submission file to the frontend:

```bash
cp output/submission.csv ai-candidate-ranker/Frontend/public/submission.csv
```

Start the development server:

```bash
cd ai-candidate-ranker
npm install  # If dependencies not installed
npm run dev
```

Or for production build:

```bash
npm run build
npm run preview
```

Open your browser at the local URL shown (e.g., `http://localhost:5173`).

---

## Dashboard Features

### 1. Home Tab
- Overview of loaded dataset
- Submission file information
- Quick stats

### 2. Explore Tab
- Search candidates by name, ID, or title
- Filter by skill or experience
- Real-time search results

### 3. Full Output Tab
- Complete ranked table with all 100 candidates
- **Score Breakdown**: View rule-based and semantic scores for each candidate
- **Visual Indicators**: Color-coded score badges
  - 🟢 High semantic score (>25)
  - 🟠 Medium semantic score (10-25)
  - 🔴 Low semantic score (<10)

### 4. Assistant Tab
- AI-powered chat interface for candidate insights
- Ask questions about specific candidates
- Get explainability summaries

---

## Output Format

The ranking script generates:

```text
output/submission.csv
```

**CSV Format**:

```csv
candidate_id,rank,score,rule_score,semantic_score
CAND_0018499,1,209.80,185.50,24.30
CAND_0030953,2,194.35,172.20,22.15
CAND_0092278,3,188.75,160.40,28.35
...
```

**Columns**:
- `candidate_id`: LinkedIn or platform ID
- `rank`: Ranking position (1-100)
- `score`: Final combined score (rule + semantic)
- `rule_score`: Traditional keyword-matching score
- `semantic_score`: Semantic embeddings score contribution

---

## Scoring Philosophy

The scoring system prioritizes:

1. **Semantic Fit** (embeddings): Candidates whose overall profile is semantically similar to the job description
2. **Relevant AI/ML job titles**: Current role alignment with target position
3. **Search, Retrieval, and Recommendation experience**: Direct domain experience
4. **Matching technical skills**: Specific technology stack proficiency
5. **Appropriate experience level**: Career maturity (4-11 years for this role)
6. **Recruiter engagement signals**: Response rate and availability

The objective is to surface candidates most likely to succeed in AI-powered search, recommendation, and ranking-related roles, using both modern semantic understanding and proven keyword signals.

---

## Methodology Transparency

**Why Hybrid Scoring?**

1. **Semantic embeddings** are powerful for finding cultural and domain fit, but can miss explicit signals (like specific technology names)
2. **Keyword matching** is explicit and interpretable, but misses context and nuance
3. **Combined approach** leverages strengths of both

**Limitations & Considerations**:

- Semantic embeddings work best with longer, more detailed candidate profiles
- Rule-based scoring relies on accurate keyword tagging in job descriptions
- Recruiter signals (response rate, open to work) are engagement proxies, not quality predictors
- The system assumes candidates with relevant keywords have genuine expertise (may need human review)

---

## Result

The system produces a ranked list of the top 100 candidates with full explainability scores. The dashboard enables recruiters to:

1. Review ranked candidates with confidence scores
2. Understand what drove each ranking decision (rule vs. semantic)
3. Search and filter by criteria
4. Chat with an AI assistant for insights about candidates

The approach balances **modern AI techniques (semantic embeddings)** with **proven traditional signals (keyword matching)**, creating a more robust and interpretable ranking system.