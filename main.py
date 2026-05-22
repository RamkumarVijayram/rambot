"""
main.py — Smart Dentsu Buddy
Agentic RAG Streamlit chatbot for Dentsu marketing & advertising research.

Features:
  - Multi-turn chat with session history
  - New conversation / session management
  - Upload images  → GPT-4o Vision analysis
  - Upload PDFs    → extracted text added as query context
  - Upload DOCX    → extracted text added as query context
  - Marketing-scope guardrail (rejects off-topic queries)
  - Four knowledge sources: Campaign DB · Research PDFs · Marketing Law Articles · Live Web
  - Self-correcting retrieval via LangGraph rewrite loop
"""

import warnings
warnings.filterwarnings("ignore")

import os
import json
import base64
import io
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Annotated, Sequence, TypedDict, Literal
from urllib.parse import urlparse


# ── Streamlit (page_config MUST be first st call) ─────────────────────────────
import streamlit as st

st.set_page_config(
    page_title="Smart Dentsu Buddy",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── LangChain / LangGraph ──────────────────────────────────────────────────────
from langchain_community.document_loaders import WebBaseLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool, create_retriever_tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from langchain_community.tools.tavily_search import TavilySearchResults

# ── Image / Document utilities ─────────────────────────────────────────────────
import fitz  # PyMuPDF
from PIL import Image

try:
    from docx import Document as DocxDocument
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & HELPERS
# ══════════════════════════════════════════════════════════════════════════════

MEMORY_FILE = Path("chat_memory_store.json")

_DATA_SEARCH_DIRS = [Path("."), Path("Notebboks"), Path(".."), Path("../Notebboks")]


def _find_file(filename: str) -> Path | None:
    """Search common locations for a data file."""
    for d in _DATA_SEARCH_DIRS:
        p = d / filename
        if p.exists():
            return p.resolve()
    return None


def _extract_base_url(full_url: str) -> str:
    """Return only scheme://netloc/ from a full Azure endpoint URL."""
    if not full_url:
        return full_url
    parsed = urlparse(full_url)
    return f"{parsed.scheme}://{parsed.netloc}/"


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM INITIALISATION  (cached — runs once per app session)
# ══════════════════════════════════════════════════════════════════════════════

class _AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@st.cache_resource(show_spinner="🚀 Initialising Smart Dentsu Buddy…")
def _init_system(
    api_key: str,
    chat_endpoint_raw: str,
    model_name: str,
    api_version: str,
    emb_endpoint_raw: str,
    emb_model: str,
    emb_api_version: str,
    tavily_key: str,
) -> dict:
    """
    Build every component exactly once and return them as a plain dict so that
    Streamlit can cache the whole bundle without serialisation issues.
    Credentials are passed explicitly (no .env file needed).
    """

    if not api_key:
        raise EnvironmentError(
            "Azure OpenAI API Key is required. Please enter your credentials in the sidebar."
        )

    chat_endpoint = _extract_base_url(chat_endpoint_raw) or chat_endpoint_raw
    emb_endpoint  = _extract_base_url(emb_endpoint_raw)  or emb_endpoint_raw

    model_name      = model_name.strip('"')
    api_version     = api_version.strip('"')
    emb_model       = emb_model.strip('"')
    emb_api_version = emb_api_version.strip('"')

    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key

    # ── LLM & Embeddings ──────────────────────────────────────────────────────
    llm = AzureChatOpenAI(
        azure_deployment=model_name,
        api_version=api_version,
        azure_endpoint=chat_endpoint,
        api_key=api_key,
        temperature=0,
    )

    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=emb_endpoint,
        azure_deployment=emb_model,
        openai_api_version=emb_api_version,
        api_key=api_key,
    )

    # ── Knowledge Base 1: Campaign Database ───────────────────────────────────
    campaign_tool = None
    campaign_json = _find_file("campaigns_db.json")
    if campaign_json:
        with open(campaign_json, "r") as f:
            campaigns_db_docs = json.load(f)

        campaign_documents = []
        for idx, campaign in enumerate(campaigns_db_docs):
            fields = "\n".join(f"{k}: {v}" for k, v in campaign.items())
            campaign_documents.append(
                Document(
                    page_content=fields,
                    metadata={
                        "source": "campaigns_db.json",
                        "index": idx,
                        "industry": campaign.get("industry", ""),
                        "client": campaign.get("client", ""),
                        "campaign_name": campaign.get("campaign_name", ""),
                    },
                )
            )

        persist_campaigns = "campaigns_db_vectorstore"
        if Path(persist_campaigns).exists():
            vdb_campaigns = Chroma(
                collection_name="campaigns-db",
                persist_directory=persist_campaigns,
                embedding_function=embeddings,
            )
        else:
            vdb_campaigns = Chroma.from_documents(
                documents=campaign_documents,
                collection_name="campaigns-db",
                embedding=embeddings,
                persist_directory=persist_campaigns,
            )

        campaign_tool = create_retriever_tool(
            retriever=vdb_campaigns.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"score_threshold": 0.5, "k": 5},
            ),
            name="search_campaigns_db",
            description=(
                "Search and return information about marketing campaigns, advertising strategies, "
                "and media plans. Use this when the user asks about finding a campaign, channel "
                "recommendations, campaign performance benchmarks, budget allocation examples, "
                "or advertising case studies."
            ),
        )

    # ── Knowledge Base 2: Research PDFs ───────────────────────────────────────
    pdf_tool = None
    pdf_files = [
        "Content_Effects_Advertising_Marketing.pdf",
        "Digital_Transformation_in_Marketing.pdf",
    ]
    all_pdf_docs = []
    for pdf_name in pdf_files:
        pdf_path = _find_file(pdf_name)
        if pdf_path:
            docs = PyMuPDFLoader(str(pdf_path)).load_and_split()
            all_pdf_docs.extend(docs)

    if all_pdf_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        pdf_chunks = splitter.split_documents(all_pdf_docs)

        persist_pdf = "marketing_pdf_db"
        if Path(persist_pdf).exists():
            vdb_pdf = Chroma(
                collection_name="marketing-pdf-docs",
                persist_directory=persist_pdf,
                embedding_function=embeddings,
            )
        else:
            vdb_pdf = Chroma.from_documents(
                documents=pdf_chunks,
                collection_name="marketing-pdf-docs",
                embedding=embeddings,
                persist_directory=persist_pdf,
            )

        pdf_tool = create_retriever_tool(
            retriever=vdb_pdf.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"score_threshold": 0.5, "k": 5},
            ),
            name="search_marketing_research",
            description=(
                "Search and return information from marketing and advertising research papers about "
                "content effectiveness in advertising, creative strategy, audience engagement, "
                "digital transformation in marketing, MarTech, data-driven marketing, omnichannel "
                "strategy, programmatic advertising, and marketing automation."
            ),
        )

    # ── Knowledge Base 3: Marketing Law Articles ──────────────────────────────
    law_tool = None
    marketing_urls = [
        "https://tenthings.blog/2023/06/30/ten-things-marketing-law-basics-for-in-house-counsel/",
        "https://blog.ipleaders.in/marketing-media-consumer-protection-law-india/",
    ]
    persist_law = "marketing_law_articles_db"

    if Path(persist_law).exists():
        vdb_law = Chroma(
            collection_name="marketing-web-docs",
            persist_directory=persist_law,
            embedding_function=embeddings,
        )
        law_tool_ready = True
    else:
        try:
            web_docs = [WebBaseLoader(url).load() for url in marketing_urls]
            web_docs_flat = [item for sublist in web_docs for item in sublist]
            if all_pdf_docs:
                web_chunks = splitter.split_documents(web_docs_flat)
            else:
                _s = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
                web_chunks = _s.split_documents(web_docs_flat)
            vdb_law = Chroma.from_documents(
                documents=web_chunks,
                collection_name="marketing-web-docs",
                embedding=embeddings,
                persist_directory=persist_law,
            )
            law_tool_ready = True
        except Exception:
            law_tool_ready = False

    if law_tool_ready:
        law_tool = create_retriever_tool(
            retriever=vdb_law.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"score_threshold": 0.5, "k": 5},
            ),
            name="search_marketing_law_articles",
            description=(
                "Search and retrieve legal and compliance-focused insights on marketing, advertising, "
                "media, and consumer protection topics. Use for questions about marketing law basics, "
                "advertising compliance, truthful and non-misleading claims, claim substantiation, "
                "endorsements, media-related advertising obligations, and consumer protection in India."
            ),
        )

    # ── Knowledge Base 4: Live Web Search ─────────────────────────────────────
    web_search_tool = None
    if tavily_key:
        tavily_client = TavilySearchResults(
            max_results=5, search_depth="advanced", include_raw_content=True
        )

        @tool
        def search_web(query: str) -> str:
            """Search the web for current information, news, recent events, or general
            knowledge questions not covered in the campaign database, research PDFs, or
            marketing articles. Use for recent platform updates, agency rankings, and
            current advertising trends."""
            results = tavily_client.invoke(query)
            parts = []
            for r in results:
                parts.append(
                    f"Title: {r.get('title', '')}\n"
                    f"Content: {r.get('content', '')}\n"
                    f"Source: {r.get('url', '')}"
                )
            return "\n\n---\n\n".join(parts) if parts else "No results found."

        web_search_tool = search_web

    # ── Assemble tools ────────────────────────────────────────────────────────
    tools: list = [
        t for t in [campaign_tool, pdf_tool, law_tool, web_search_tool] if t is not None
    ]

    # ── Guardrail ─────────────────────────────────────────────────────────────
    class _MarketingDecision(BaseModel):
        decision: Literal["YES", "NO"] = Field(
            description="YES if the query is marketing/advertising related, NO otherwise"
        )

    _GUARDRAIL_PROMPT = (
        "Classify the following user query according to whether it is related to marketing, "
        "advertising, media planning, brand strategy, campaign management, digital marketing, "
        "content strategy, programmatic advertising, media buying, creative strategy, audience "
        "targeting, marketing analytics, ROI measurement, social media marketing, SEO/SEM, "
        "influencer marketing, MarTech, CRM, advertising technology, marketing operations, or "
        "legal and compliance topics related to marketing, advertising, media, consumer protection, "
        "misleading claims, endorsements, disclosures, promotions, and brand communications. "
        "Return either YES or NO as per the mentioned schema."
    )

    llm_classifier = llm.with_structured_output(_MarketingDecision)

    def check_guardrail(user_query: str) -> dict:
        msgs = [SystemMessage(content=_GUARDRAIL_PROMPT), HumanMessage(content=user_query)]
        result = llm_classifier.invoke(msgs)
        if result.decision != "YES":
            return {
                "approved": False,
                "message": (
                    "**Out of Scope** — I can only assist with marketing, advertising, and "
                    "related industry queries. Please try again with a marketing or "
                    "advertising-related question."
                ),
            }
        return {"approved": True, "message": None}

    # ── LangGraph nodes (closures capture llm & tools) ────────────────────────
    def agent_node(state: _AgentState):
        model_with_tools = llm.bind_tools(tools)
        return {"messages": [model_with_tools.invoke(state["messages"])]}

    def generate_node(state: _AgentState):
        question = state["messages"][0].content
        docs = state["messages"][-1].content

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful marketing and advertising research assistant for Dentsu. "
                    "Use the following documents to answer the question.\n\n"
                    "IMPORTANT GUIDELINES:\n"
                    "- Provide accurate, evidence-based information from the retrieved documents.\n"
                    "- Include a disclaimer: 'This information is for research and strategic planning "
                    "purposes only and should be validated with current market data before making "
                    "investment decisions.'\n"
                    "- Do NOT fabricate campaign metrics or performance data.\n"
                    "- If the documents don't contain the answer, say so honestly.\n"
                    "- Keep your answer clear, concise, and well-structured.",
                ),
                (
                    "human",
                    "Documents:\n{context}\n\nQuestion: {question}\n\nAnswer:",
                ),
            ]
        )
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": docs, "question": question})
        return {"messages": [answer]}

    def rewrite_node(state: _AgentState):
        original = state["messages"][0].content
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert at refining search queries. Rewrite the question to be "
                    "clearer, more specific, and more likely to retrieve relevant documents.",
                ),
                (
                    "human",
                    "Original question: {question}\n\n"
                    "Rewrite this as a clearer, more specific, and more searchable question:",
                ),
            ]
        )
        response = (prompt | llm).invoke({"question": original})
        return {"messages": [HumanMessage(content=response.content)]}

    def grade_documents(state: _AgentState) -> Literal["generate", "rewrite"]:
        class _Grade(BaseModel):
            score: str = Field(description="'yes' if relevant, 'no' if not")

        grader = llm.with_structured_output(_Grade)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a document relevance grader. Determine if the retrieved document "
                    "helps answer the user's question. Reply with 'yes' or 'no' only.",
                ),
                (
                    "human",
                    "Retrieved Document:\n{context}\n\nUser Question: {question}\n\n"
                    "Is this document relevant to the question? (yes/no)",
                ),
            ]
        )
        chain = prompt | grader
        question = state["messages"][0].content
        docs = state["messages"][-1].content
        result = chain.invoke({"question": question, "context": docs})
        return "generate" if result.score == "yes" else "rewrite"

    # ── Compile graph ─────────────────────────────────────────────────────────
    workflow = StateGraph(_AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("retrieve", ToolNode(tools))
    workflow.add_node("generate", generate_node)
    workflow.add_node("rewrite", rewrite_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition, {"tools": "retrieve", END: END})
    workflow.add_conditional_edges("retrieve", grade_documents)
    workflow.add_edge("generate", END)
    workflow.add_edge("rewrite", "agent")

    graph = workflow.compile()

    return {
        "llm": llm,
        "graph": graph,
        "check_guardrail": check_guardrail,
        "tools_count": len(tools),
    }


# ══════════════════════════════════════════════════════════════════════════════
# FILE PROCESSING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def extract_pdf_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF."""
    data = uploaded_file.read()
    doc = fitz.open(stream=data, filetype="pdf")
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n\n".join(pages)


def extract_docx_text(uploaded_file) -> str:
    """Extract plain text from an uploaded DOCX."""
    if not _DOCX_AVAILABLE:
        return "[python-docx not installed — cannot extract DOCX content]"
    data = uploaded_file.read()
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    doc = DocxDocument(tmp_path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    Path(tmp_path).unlink(missing_ok=True)
    return text


def encode_image_base64(uploaded_file) -> tuple[str, str]:
    """Return (base64_string, mime_type) for an uploaded image."""
    data = uploaded_file.read()
    img = Image.open(io.BytesIO(data))
    fmt = img.format or "PNG"
    mime = f"image/{fmt.lower()}"
    b64 = base64.b64encode(data).decode("utf-8")
    return b64, mime


# ══════════════════════════════════════════════════════════════════════════════
# SESSION / HISTORY PERSISTENCE
# ══════════════════════════════════════════════════════════════════════════════

def _load_sessions() -> dict:
    if MEMORY_FILE.exists():
        try:
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_sessions(sessions: dict) -> None:
    try:
        MEMORY_FILE.write_text(json.dumps(sessions, indent=2), encoding="utf-8")
    except OSError:
        pass


def _new_session_id() -> str:
    return datetime.now().strftime("session_%Y%m%d_%H%M%S")


# ══════════════════════════════════════════════════════════════════════════════
# AGENT INVOCATION
# ══════════════════════════════════════════════════════════════════════════════

def _run_agent(system: dict, query: str, history: list[dict]) -> str:
    """
    Run the Agentic RAG graph with the marketing guardrail.
    `history` is a list of {"role": "user"|"assistant", "content": str}.
    Returns the final answer string.
    """
    guardrail = system["check_guardrail"]
    result = guardrail(query)
    if not result["approved"]:
        return result["message"]

    graph = system["graph"]

    # Build message list from history (up to last 10 turns for context)
    messages: list = []
    for turn in history[-10:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append((role, content))
    messages.append(("user", query))

    try:
        output = graph.invoke({"messages": messages})
        last = output["messages"][-1]
        return last.content if hasattr(last, "content") else str(last)
    except Exception as exc:
        return f"⚠️ Agent encountered an error: {exc}"


def _run_vision_query(system: dict, text: str, b64_image: str, mime: str) -> str:
    """Call GPT-4o directly with an image + text (bypasses the RAG graph)."""
    llm = system["llm"]
    msgs = [
        SystemMessage(
            content=(
                "You are Smart Dentsu Buddy, a marketing and advertising research assistant "
                "for Dentsu. Analyse the provided image and answer the user's question. "
                "If the image contains advertising creative, campaign assets, or data charts, "
                "provide marketing-relevant insights."
            )
        ),
        HumanMessage(
            content=[
                {"type": "text", "text": text or "Please describe this image."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64_image}"},
                },
            ]
        ),
    ]
    try:
        response = llm.invoke(msgs)
        return response.content
    except Exception as exc:
        return f"⚠️ Vision query error: {exc}"


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

_CSS = """
<style>
/* ── Brand colours ── */
:root {
    --dentsu-red:   #E30613;
    --dentsu-black: #000000;
    --dentsu-dark:  #1A1A2E;
}

/* ── Sidebar header ── */
.sidebar-brand {
    background: linear-gradient(135deg, #000000 0%, #1A1A2E 60%, #E30613 100%);
    padding: 16px 12px;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin-bottom: 12px;
}
.sidebar-brand h2 { margin: 0; font-size: 1.15em; color: #fff; }
.sidebar-brand p  { margin: 4px 0 0; font-size: 0.78em; color: #FFB4B4; }

/* ── Chat message bubbles ── */
[data-testid="stChatMessage"] { border-radius: 10px; margin-bottom: 6px; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.15); }
</style>
"""


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE BOOTSTRAP
# ══════════════════════════════════════════════════════════════════════════════

def _bootstrap_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = _new_session_id()
    if "all_sessions" not in st.session_state:
        st.session_state.all_sessions = _load_sessions()
    if "messages" not in st.session_state:
        saved = st.session_state.all_sessions.get(st.session_state.session_id, [])
        st.session_state.messages = saved
    if "uploaded_doc_context" not in st.session_state:
        st.session_state.uploaded_doc_context = ""    # extracted text from PDF/DOCX
    if "pending_image" not in st.session_state:
        st.session_state.pending_image = None          # (b64, mime, filename) | None
    if "init_error" not in st.session_state:
        st.session_state.init_error = None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.markdown(_CSS, unsafe_allow_html=True)
    _bootstrap_state()

    # ── Try to initialise system ───────────────────────────────────────────────
    system = None
    creds = st.session_state.get("credentials")
    if creds and creds.get("api_key"):
        try:
            system = _init_system(
                api_key=creds["api_key"],
                chat_endpoint_raw=creds["chat_endpoint"],
                model_name=creds["model_name"],
                api_version=creds["api_version"],
                emb_endpoint_raw=creds["emb_endpoint"],
                emb_model=creds["emb_model"],
                emb_api_version=creds["emb_api_version"],
                tavily_key=creds.get("tavily_key", ""),
            )
            st.session_state.init_error = None
        except EnvironmentError as err:
            st.session_state.init_error = str(err)
        except Exception as err:
            st.session_state.init_error = str(err)

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <h2>🔴 Smart Dentsu Buddy</h2>
              <p>Agentic RAG · Marketing Research</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Credentials Form ───────────────────────────────────────────────────
        with st.expander("🔑 Azure Credentials", expanded=not bool(st.session_state.get("credentials"))):
            with st.form("credentials_form", border=False):
                st.caption("Enter your Azure OpenAI & Tavily credentials.")
                f_api_key        = st.text_input("Azure OpenAI API Key *",        type="password", value=st.session_state.get("credentials", {}).get("api_key", ""))
                f_chat_ep        = st.text_input("Chat Model Endpoint *",          value=st.session_state.get("credentials", {}).get("chat_endpoint", ""),  placeholder="https://<resource>.openai.azure.com/openai/deployments/<model>/...")
                f_model_name     = st.text_input("Chat Deployment Name",           value=st.session_state.get("credentials", {}).get("model_name", "gpt-4o"))
                f_api_ver        = st.text_input("Chat API Version",               value=st.session_state.get("credentials", {}).get("api_version", "2024-12-01-preview"))
                f_emb_ep         = st.text_input("Embedding Model Endpoint",       value=st.session_state.get("credentials", {}).get("emb_endpoint", ""),   placeholder="https://<resource>.openai.azure.com/")
                f_emb_model      = st.text_input("Embedding Deployment Name",      value=st.session_state.get("credentials", {}).get("emb_model", "text-embedding-ada-002"))
                f_emb_api_ver    = st.text_input("Embedding API Version",          value=st.session_state.get("credentials", {}).get("emb_api_version", "2023-05-15"))
                f_tavily         = st.text_input("Tavily API Key (optional)",      type="password", value=st.session_state.get("credentials", {}).get("tavily_key", ""))
                submitted = st.form_submit_button("💾 Save & Connect", use_container_width=True, type="primary")
                if submitted:
                    if not f_api_key.strip():
                        st.error("Azure OpenAI API Key is required.")
                    else:
                        st.session_state.credentials = {
                            "api_key":       f_api_key.strip(),
                            "chat_endpoint": f_chat_ep.strip(),
                            "model_name":    f_model_name.strip() or "gpt-4o",
                            "api_version":   f_api_ver.strip() or "2024-12-01-preview",
                            "emb_endpoint":  f_emb_ep.strip(),
                            "emb_model":     f_emb_model.strip() or "text-embedding-ada-002",
                            "emb_api_version": f_emb_api_ver.strip() or "2023-05-15",
                            "tavily_key":    f_tavily.strip(),
                        }
                        st.session_state.init_error = None
                        st.rerun()

        # ── System status ──────────────────────────────────────────────────────
        if system:
            st.success(f"✅ Agent ready · {system['tools_count']} tool(s) loaded")
        elif st.session_state.get("credentials"):
            st.error("❌ Agent not ready — check credentials")
            if st.session_state.init_error:
                st.code(st.session_state.init_error, language="text")
        else:
            st.info("ℹ️ Enter credentials above to start.")

        st.divider()

        # ── New conversation ───────────────────────────────────────────────────
        if st.button("➕  New Conversation", use_container_width=True, type="primary"):
            # Save current session before clearing
            if st.session_state.messages:
                st.session_state.all_sessions[st.session_state.session_id] = (
                    st.session_state.messages
                )
                _save_sessions(st.session_state.all_sessions)

            st.session_state.session_id = _new_session_id()
            st.session_state.messages = []
            st.session_state.uploaded_doc_context = ""
            st.session_state.pending_image = None
            st.rerun()

        st.divider()

        # ── File upload ────────────────────────────────────────────────────────
        st.markdown("**📎 Upload Files**")
        st.caption("Image · PDF · DOCX — content added to your next message.")

        uploaded = st.file_uploader(
            label="Choose a file",
            type=["png", "jpg", "jpeg", "webp", "pdf", "docx", "doc"],
            label_visibility="collapsed",
        )

        if uploaded is not None:
            fname = uploaded.name.lower()
            if fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
                b64, mime = encode_image_base64(uploaded)
                st.session_state.pending_image = (b64, mime, uploaded.name)
                st.session_state.uploaded_doc_context = ""
                st.image(uploaded, caption=uploaded.name, use_container_width=True)
                st.success("✅ Image ready — type your question below.")

            elif fname.endswith(".pdf"):
                text = extract_pdf_text(uploaded)
                st.session_state.uploaded_doc_context = text
                st.session_state.pending_image = None
                st.success(
                    f"✅ PDF extracted ({len(text):,} chars) — type your question below."
                )

            elif fname.endswith((".docx", ".doc")):
                text = extract_docx_text(uploaded)
                st.session_state.uploaded_doc_context = text
                st.session_state.pending_image = None
                st.success(
                    f"✅ DOCX extracted ({len(text):,} chars) — type your question below."
                )

        # Clear attachments
        if st.session_state.pending_image or st.session_state.uploaded_doc_context:
            if st.button("🗑️ Clear attachment", use_container_width=True):
                st.session_state.pending_image = None
                st.session_state.uploaded_doc_context = ""
                st.rerun()

        st.divider()

        # ── Past sessions ──────────────────────────────────────────────────────
        past = [
            sid for sid in st.session_state.all_sessions
            if sid != st.session_state.session_id
        ]
        if past:
            st.markdown("**🕑 Past Sessions**")
            for sid in reversed(past[-10:]):          # show most recent 10
                label = sid.replace("session_", "").replace("_", " ")
                if st.button(label, key=f"load_{sid}", use_container_width=True):
                    # Save current session
                    if st.session_state.messages:
                        st.session_state.all_sessions[st.session_state.session_id] = (
                            st.session_state.messages
                        )
                        _save_sessions(st.session_state.all_sessions)
                    # Switch
                    st.session_state.session_id = sid
                    st.session_state.messages = st.session_state.all_sessions.get(sid, [])
                    st.session_state.uploaded_doc_context = ""
                    st.session_state.pending_image = None
                    st.rerun()

    # ── MAIN AREA ─────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="background:linear-gradient(135deg,#000 0%,#1A1A2E 55%,#E30613 100%);
                    padding:24px 28px; border-radius:12px; margin-bottom:20px;">
          <h1 style="color:#fff;margin:0;font-size:1.9em;">🔴 Smart Dentsu Buddy</h1>
          <p style="color:#FFB4B4;margin:4px 0 0;">
            Agentic RAG · Campaign DB · Research PDFs · Marketing Law · Live Web
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.get("credentials"):
        st.info(
            "👈 **Enter your Azure OpenAI credentials in the sidebar** to get started.",
        )
        st.stop()

    if st.session_state.init_error and not system:
        st.warning(
            "⚠️ The agent could not start. Please verify your credentials in the sidebar.",
            icon="⚠️",
        )
        st.stop()

    # ── Render chat history ────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        role = msg.get("role", "assistant")
        mtype = msg.get("type", "text")
        with st.chat_message(role):
            if mtype == "image":
                b64 = msg.get("content", "")
                mime = msg.get("mime", "image/png")
                st.image(
                    base64.b64decode(b64),
                    caption=msg.get("filename", "Uploaded image"),
                    use_container_width=True,
                )
                if msg.get("caption"):
                    st.markdown(msg["caption"])
            else:
                st.markdown(msg.get("content", ""))

    # ── Chat input ─────────────────────────────────────────────────────────────
    placeholder = "Ask a marketing or advertising question…"
    if st.session_state.pending_image:
        placeholder = "Ask about the uploaded image…"
    elif st.session_state.uploaded_doc_context:
        placeholder = "Ask about the uploaded document, or any marketing question…"

    user_input = st.chat_input(placeholder)

    if user_input:
        if not system:
            st.error("Agent not initialised. Check the sidebar for the error.")
            st.stop()

        ts = datetime.utcnow().isoformat()

        # ── Case A: Image upload ───────────────────────────────────────────────
        if st.session_state.pending_image:
            b64, mime, fname = st.session_state.pending_image

            # Save user message (with image)
            st.session_state.messages.append(
                {"role": "user", "type": "image", "content": b64,
                 "mime": mime, "filename": fname, "caption": user_input, "ts": ts}
            )
            with st.chat_message("user"):
                st.image(base64.b64decode(b64), caption=fname, use_container_width=True)
                st.markdown(user_input)

            # Call GPT-4o Vision
            with st.chat_message("assistant"):
                with st.spinner("Analysing image…"):
                    reply = _run_vision_query(system, user_input, b64, mime)
                st.markdown(reply)

            st.session_state.messages.append(
                {"role": "assistant", "type": "text", "content": reply, "ts": ts}
            )
            st.session_state.pending_image = None  # consume the image

        # ── Case B: Document context ───────────────────────────────────────────
        elif st.session_state.uploaded_doc_context:
            doc_ctx = st.session_state.uploaded_doc_context
            # Augment query with document text (truncate to 4000 chars)
            augmented = (
                f"[Uploaded Document Context — use this to answer the question]\n\n"
                f"{doc_ctx[:4000]}\n\n"
                f"[User Question]\n{user_input}"
            )
            st.session_state.messages.append(
                {"role": "user", "type": "text", "content": user_input, "ts": ts}
            )
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    reply = _run_agent(
                        system, augmented, st.session_state.messages[:-1]
                    )
                st.markdown(reply)

            st.session_state.messages.append(
                {"role": "assistant", "type": "text", "content": reply, "ts": ts}
            )

        # ── Case C: Plain text query ───────────────────────────────────────────
        else:
            st.session_state.messages.append(
                {"role": "user", "type": "text", "content": user_input, "ts": ts}
            )
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    reply = _run_agent(
                        system, user_input, st.session_state.messages[:-1]
                    )
                st.markdown(reply)

            st.session_state.messages.append(
                {"role": "assistant", "type": "text", "content": reply, "ts": ts}
            )

        # ── Persist session ────────────────────────────────────────────────────
        st.session_state.all_sessions[st.session_state.session_id] = (
            st.session_state.messages
        )
        _save_sessions(st.session_state.all_sessions)

    # ── Footer ─────────────────────────────────────────────────────────────────
    st.markdown(
        "<br><hr><p style='text-align:center;color:#888;font-size:0.75em;'>"
        "Smart Dentsu Buddy · Azure OpenAI GPT-4o · LangGraph Agentic RAG · "
        "Responses are for research purposes only.</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
