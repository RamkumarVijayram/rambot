# Smart Dentsu Buddy 🔴

> **Agentic RAG chatbot** for Dentsu marketing & advertising research — powered by Azure OpenAI GPT-4o, LangGraph, and ChromaDB.

---

## Overview

Smart Dentsu Buddy is a self-correcting AI research agent built with **LangGraph Agentic RAG**. It validates every query through a marketing-scope guardrail, routes to the right knowledge source, grades retrieved documents for relevance, and rewrites queries when retrieval fails — all in a polished Streamlit chat interface.

### Four Knowledge Sources

| Source | Tool | What It Contains |
|---|---|---|
| **Campaign Database** | `search_campaigns_db` | JSON campaign profiles — client, channel, KPIs, budget, results |
| **Research PDFs** | `search_marketing_research` | Content effectiveness + digital transformation research papers |
| **Marketing Law Articles** | `search_marketing_law_articles` | Compliance, consumer protection, advertising regulations |
| **Live Web Search** | `search_web` | Real-time internet results via Tavily |

### Key Features

- 💬 **Multi-turn chat** with persistent session history
- 🔄 **New Conversation** button — start fresh any time
- 🖼️ **Image upload** — analyze creatives, screenshots, charts via GPT-4o Vision
- 📄 **PDF upload** — extract and query uploaded PDF documents
- 📝 **DOCX upload** — extract and query Word documents
- 🛡️ **Marketing guardrail** — rejects off-topic queries instantly
- 🔁 **Self-correcting retrieval** — rewrites queries when documents aren't relevant
- 💾 **Session persistence** — conversations saved to `chat_memory_store.json`

---

## Architecture

```
User Query
    │
    ▼
[GUARDRAIL] ─── Not marketing? ──► Reject
    │ Marketing ✅
    ▼
[AGENT] ─── Which tool?
    │
    ├─► search_campaigns_db     (Campaign Database — ChromaDB)
    ├─► search_marketing_research (Research PDFs — ChromaDB)
    ├─► search_marketing_law_articles (Web Articles — ChromaDB)
    └─► search_web              (Tavily live search)
    │
    ▼
[RETRIEVE] ─── Docs relevant?
    │
    ├─ YES ──► [GENERATE] ──► Answer
    └─ NO  ──► [REWRITE] ──► [AGENT] (retry loop)
```

---

## Project Structure

```
DAY-7/
├── main.py                          # Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
└── Notebboks/
    ├── Smart_Dentsu_Buddy.ipynb     # Original notebook
    ├── campaigns_db.json            # Campaign database
    ├── Content_Effects_Advertising_Marketing.pdf
    ├── Digital_Transformation_in_Marketing.pdf
    ├── DENTSU_AZURE.env             # (notebook copy)
    ├── campaigns_db_vectorstore/    # Auto-created ChromaDB store
    ├── marketing_pdf_db/            # Auto-created ChromaDB store
    └── marketing_law_articles_db/   # Auto-created ChromaDB store
```

---

## Prerequisites

- **Python 3.11**
- Azure OpenAI subscription with:
  - GPT-4o deployment
  - text-embedding-ada-002 deployment
- Tavily API key ([tavily.com](https://tavily.com))

---

## Setup

### 1. Clone / Download

```bash
cd /path/to/DAY-7
```

### 2. Create a Virtual Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Enter Credentials in the App

No `.env` file is needed. When you open the app, expand the **🔑 Azure Credentials** section in the sidebar and fill in:

| Field | Description | Example |
|---|---|---|
| **Azure OpenAI API Key** \* | Your Azure OpenAI secret key | `42UB1IZ3an...` |
| **Chat Model Endpoint** \* | Full deployment endpoint URL | `https://<res>.cognitiveservices.azure.com/openai/deployments/gpt-4o/...` |
| **Chat Deployment Name** | Azure deployment name | `gpt-4o` |
| **Chat API Version** | API version | `2024-12-01-preview` |
| **Embedding Model Endpoint** | Embeddings endpoint URL | `https://<res>.cognitiveservices.azure.com/` |
| **Embedding Deployment Name** | Embedding deployment name | `text-embedding-ada-002` |
| **Embedding API Version** | API version | `2023-05-15` |
| **Tavily API Key** | Optional — enables live web search | `tvly-xxxx` |

Click **💾 Save & Connect**. Credentials are stored in Streamlit session state (never written to disk).

### 5. Add Data Files

Place the following files in the **same directory as `main.py`** OR in the `Notebboks/` subdirectory:

| File | Required |
|---|---|
| `campaigns_db.json` | ✅ Yes |
| `Content_Effects_Advertising_Marketing.pdf` | ✅ Yes |
| `Digital_Transformation_in_Marketing.pdf` | ✅ Yes |

The app will search for these files automatically.

---

## Running the App

```bash
streamlit run main.py
```

The app opens at **http://localhost:8501** by default.

---

## Usage Guide

### Chat

Type any marketing, advertising, or media-related question in the chat box and press **Enter** or click **Send**.

**Example queries:**
- *"Find me a successful digital campaign for a CPG brand"*
- *"What does the research say about content effectiveness in advertising?"*
- *"What are the latest Google Ads updates in 2026?"*
- *"Explain claim substantiation rules for Indian advertising"*

### New Conversation

Click **➕ New Conversation** in the sidebar to start a fresh session. Previous sessions remain saved in `chat_memory_store.json`.

### Upload Files

In the sidebar **Upload Files** section:

| File Type | How It's Used |
|---|---|
| **Image** (PNG/JPG/WEBP) | Sent to GPT-4o Vision — describe creatives, analyze charts, extract text from screenshots |
| **PDF** | Text extracted and added as context to your next message |
| **DOCX** | Text extracted and added as context to your next message |

After uploading, type your question in the chat. The uploaded content will be included automatically.

### Session History

Previously saved sessions appear in the sidebar under **Past Sessions**. Click any session to reload it.

---

## ChromaDB Vector Stores

On first run, the app creates three vector stores (takes ~1–2 minutes):

| Store | Directory | Contents |
|---|---|---|
| Campaign Database | `campaigns_db_vectorstore/` | Campaign profiles |
| Research PDFs | `marketing_pdf_db/` | PDF chunks |
| Marketing Law Articles | `marketing_law_articles_db/` | Web article chunks |

Subsequent runs load the cached stores instantly.

---

## Credentials Reference

All credentials are entered directly in the **sidebar → 🔑 Azure Credentials** form. No `.env` file is required.

| Sidebar Field | Description |
|---|---|
| Azure OpenAI API Key | Your Azure OpenAI secret key |
| Chat Model Endpoint | Full Azure chat deployment endpoint URL |
| Chat Deployment Name | Azure deployment name (e.g. `gpt-4o`) |
| Chat API Version | API version (e.g. `2024-12-01-preview`) |
| Embedding Model Endpoint | Base Azure endpoint for embeddings |
| Embedding Deployment Name | Embedding deployment name |
| Embedding API Version | Embedding API version |
| Tavily API Key | Optional — for live web search |

> Credentials are held in Streamlit session state only and are **never written to disk**.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in your venv |
| `AuthenticationError` | Re-enter your API key in the sidebar credentials form |
| `campaigns_db.json not found` | Place the file in the project root or `Notebboks/` folder |
| Vector store errors | Delete the `*_vectorstore/` directories and restart the app |
| `TavilySearchResults` error | Verify Tavily API Key is entered correctly in the sidebar |
| Slow first startup | Normal — vector stores are being created on first run |

---

## Disclaimer

All responses from Smart Dentsu Buddy are for **research and strategic planning purposes only** and should be validated with current market data before making investment decisions.

---

*Built with LangGraph · Azure OpenAI GPT-4o · ChromaDB · Streamlit*
