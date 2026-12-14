# Enterprise IT Support Agentic RAG Copilot

An end-to-end **Forward Deployed Engineer (FDE) project** that turns a notebook-style Agentic RAG workflow into a deployable internal product using **LangGraph, FastAPI, Pinecone, Groq, Tavily, Ollama,  Streamlit**.

---

## 1. Business Problem

### Customer
**NovaRetail**, a fictional 3,000-employee retail company.

### Problem
The internal IT team maintains many documents: VPN instructions, password rules, MFA policy, software installation rules, laptop troubleshooting guides, and service-desk runbooks.

Employees still create repetitive support tickets because:

- They do not know where the correct document is.
- Traditional keyword search returns too many results.
- A normal chatbot may hallucinate an answer.
- Internal documents can be incomplete or outdated.
- Some questions require current vendor information from the public web.

### Example
An employee asks:

> **“How do I connect to the company VPN from home?”**

The answer exists in the private company KB, so the system should **not search the public internet**.

Another employee asks:

> **“What is the latest Microsoft Teams outage guidance?”**

The internal KB may not contain current outage information. The system should recognize weak private evidence, use an external search, grade that evidence, and answer with an external-source warning.

### Business Goal
Build a secure IT Support Copilot that:

1. Searches trusted private knowledge first.
2. Checks whether retrieved evidence is good enough.
3. Uses web search only when private knowledge is insufficient.
4. Rewrites weak queries and retries.
5. Generates grounded answers.
6. Shows the decision path for transparency and debugging.
7. Lets authorized staff add new company documents.

---

## 2. Why This Is an FDE Project

A Forward Deployed Engineer does more than create an LLM notebook. The FDE must turn the customer's problem into a usable product.

```text
Customer Problem
      ↓
Discovery & Requirements
      ↓
Solution Architecture
      ↓
Data / Knowledge Integration
      ↓
Agentic RAG Development
      ↓
API Development
      ↓
User Interface
      ↓
Security + Audit + Testing
      ↓
Deployment
      ↓
Observe + Improve
```

This repository demonstrates each layer.

---

## 3. Simple Architecture

```text
                   ┌─────────────────────┐
                   │   Employee / User   │
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │     Streamlit       │
                   │    Frontend UI      │
                   └──────────┬──────────┘
                              │
                         HTTP Request
                         POST /api/chat
                              │
                              ▼
                   ┌─────────────────────┐
                   │       FastAPI       │
                   │     Backend API     │
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │     LangGraph       │
                   │ Agentic RAG Workflow│
                   └──────────┬──────────┘
                              │
               ┌──────────────┴──────────────┐
               │                             │
               ▼                             ▼
       ┌───────────────┐              ┌──────────────┐
       │   Private KB  │              │ Tavily Web   │
       │ Vector Store  │              │   Search     │
       └───────┬───────┘              └──────┬───────┘
               │                             │
               └──────────────┬──────────────┘
                              ▼
                     ┌────────────────┐
                     │    Groq LLM     │
                     │ Answer Generation│
                     └────────┬───────┘
                              │
                              ▼
                     ┌────────────────┐
                     │ Response +     │
                     │ Citations/Trace│
                     └────────┬───────┘
                              │
                              ▼
                       Streamlit UI
```

---

## 4. Agentic RAG Workflow

This follows the same core implementation pattern as the reference notebook.

```text
Question
   ↓
[1] Route Question
   ├── Greeting / simple chat ─────────────→ Direct Answer
   │
   └── IT support question
                ↓
[2] Retrieve from Private Pinecone KB
                ↓
[3] Grade Private Evidence
       ┌────────┴────────┐
       │                 │
     GOOD               WEAK
       │                 │
       ▼                 ▼
Generate from KB    [4] Tavily Web Search
                         ↓
                  [5] Grade Web Evidence
                    ┌────┴─────┐
                    │          │
                  GOOD        WEAK
                    │          │
                    ▼          ▼
              Generate Web  [6] Rewrite Query
                               ↓
                         Retry Private KB
                               ↓
                        Max retry reached?
                               ↓
                    Insufficient Evidence
```

### Why Agentic?

Normal RAG does approximately this:

```text
Question → Retrieve → Generate
```

This project makes decisions:

```text
Question
 → Route
 → Retrieve
 → Evaluate evidence
 → Choose KB or Web
 → Rewrite if needed
 → Retry
 → Generate grounded answer
```

The system therefore controls **what to do next** based on its current state.

---

## 5. Main Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent workflow | LangGraph | Stateful routing and conditional decisions |
| LLM | Groq | Routing, grading, rewriting, and answer generation |
| Embeddings | Ollama `nomic-embed-text` | Local text embeddings for semantic search |
| Vector DB | Pinecone | Storage and retrieval of private knowledge-base vectors |
| External search | Tavily | Fallback when company knowledge base is insufficient |
| API | FastAPI | Backend services and REST API endpoints |
| Frontend | Streamlit | Interactive employee-facing chat interface |
| Audit | SQLite | Basic decision-path and query logging |
| Packaging | Docker | Reproducible deployment |

---

## 6. Project Structure

```text
|-- app
|   |-- api
|   |   |-- __init__.py
|   |   \-- routes.py
|   |-- core
|   |   |-- __init__.py
|   |   |-- config.py
|   |   \-- logging.py
|   |-- rag
|   |   |-- __init__.py
|   |   |-- state.py
|   |   |-- vectorstore.py
|   |   \-- workflow.py
|   |-- services
|   |   |-- __init__.py
|   |   |-- audit.py
|   |   \-- ingestion.py
|   \-- main.py
|-- data
|   |-- sample_kb
|   |   |-- company_it_handbook.md
|   |   \-- service_desk_runbook.md
|   \-- audit.db
|-- uploads
|   \-- copilot_logo.webp
|-- .env
|-- create_project.py
|-- ingest_sample_kb.py
|-- requirements.txt
|-- run.py
|-- streamlit_app.py
\-- README.md
```
---

## 7. Setup and Installation

### Prerequisites

Make sure the following are installed:

- Python 3.10+
- Git
- uv package manager
- Ollama
- Pinecone account and API key
- Groq API key
- Tavily API key

### 7.1 Clone the Repository

```bash
git clone https://github.com/shravani-jadhav/DeskPilot-AI.git
cd DeskPilot-AI
```

### 7.2 Create a Virtual Environment

```bash
uv venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 7.3 Install Dependencies

```bash
uv pip install -r requirements.txt
```

### 7.4 Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Add your API keys and configuration:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
PINECONE_API_KEY=your_pinecone_api_key
ADMIN_API_KEY=your_admin_api_key
```

### 7.5 Set Up Ollama Embeddings

Install and start Ollama, then pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Verify the model:

```bash
ollama list
```

Ensure Ollama is running before starting the application.

### 7.6 Configure Pinecone

- Create a Pinecone account.
- Create a vector index.
- Configure the index dimension to match the output of `nomic-embed-text` (768 dimensions).
- Configure the index metric according to your vector-search implementation.
- Add the Pinecone API key and index configuration to your `.env` file.

### 7.7 Run the FastAPI Backend

Open the first terminal and activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Start the backend:

```bash
uvicorn app.main:app --reload --port 8000
```

Backend URL:

http://localhost:8000

API documentation:

http://localhost:8000/docs

Health check:

http://localhost:8000/api/health

### 7.8 Run the Streamlit Frontend

Open a second terminal in the project root and activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Start the frontend:

```bash
streamlit run streamlit_app.py
```

Open the application:

http://localhost:8501

---

## 8. Classroom Demo Scenarios

### Demo A — Private KB Success

Ask:

> **How do I connect to the company VPN from home?**

Expected path:

```text
Router → KB
Private KB Retrieval
KB Grade → GOOD
Generate from Private KB
```

Teaching point:

> Trusted internal company knowledge is preferred. No public web call is necessary.

---

### Demo B — Company Policy Question

Ask:

> **Can IT support ask me to share my MFA code?**

The internal handbook says employees must never share passwords or MFA codes with support personnel.

Expected path:

```text
Router → KB
Private KB Retrieval
KB Grade → GOOD
Private KB Answer
```

Teaching point:

> RAG allows the model to answer using company-specific information it was never trained on.

---

### Demo C — External / Current Information

Ask:

> **What is the latest Microsoft Teams outage guidance?**

Expected path when internal documents do not answer it:

```text
Router → KB
Private KB Retrieval
KB Grade → WEAK
Tavily Search
Web Grade → GOOD
Web Answer
```

Teaching point:

> Agentic RAG can choose another information source rather than blindly answering from irrelevant vectors.

---

### Demo D — Query Rewrite

Ask a deliberately vague question such as:

> **My work communication app is acting strange after the new update. What should I do?**

If both KB and first external retrieval are weak, the workflow can rewrite the query and retry.

Teaching point:

> Retrieval failure does not immediately mean failure. An agent can improve the search query and try again while using a retry guard to avoid loops.

---

### Demo E — Direct Conversation

Ask:

> **Hello!**

Expected path:

```text
Router → DIRECT
Direct Answer
```

Teaching point:

> Not every message should trigger expensive vector search or web search.

---

## 9. Document Upload Demo

The sidebar contains **Add Company Document**.

Use the `ADMIN_API_KEY` from `.env`.

Upload one of:

- `.pdf`
- `.txt`
- `.md`
- `.docx`

The backend performs:

```text
Upload
  ↓
Validate Type
  ↓
Load Text
  ↓
Recursive Chunking
  ↓
Embeddings
  ↓
Pinecone Indexing
  ↓
Immediately Available for Retrieval
```

This is useful in an FDE demonstration because the customer does not want to edit Python every time a new policy is published.

---

## 10. API Endpoints

### `GET /api/health`

Health check.

### `POST /api/chat`

Request:

```json
{
  "question": "How do I reset my company password?"
}
```

Response contains:

```json
{
  "answer": "...",
  "source_used": "private_kb",
  "trace": [
    "Router → KB",
    "Private KB retrieval → 4 chunks",
    "KB evidence grade → GOOD",
    "Answer generation → PRIVATE KB"
  ],
  "citations": []
}
```

### `POST /api/ingest`

Protected by the `X-Admin-Key` request header.

Uploads a document and adds its chunks to Pinecone.

---
