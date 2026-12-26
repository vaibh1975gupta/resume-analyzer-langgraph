# AI Resume Analyzer (LangGraph + Gemini + Hybrid Search + Streamlit)

An AI-powered resume analysis, batch candidate screening, and iterative optimization web app built with **LangGraph**, **LangChain**, **Gemini**, **FAISS + BM25 Hybrid Search**, and **Streamlit**. Upload a single PDF resume for deep ATS scoring and rewriting, or upload a batch of resumes to shortlist finalists before running full LangGraph analysis.

## Features

- **Parallel Resume & Job Analysis**: Extracts candidate skills, experience, projects, and job requirements concurrently using LangGraph.
- **Structured ATS Compatibility Scoring**: Evaluates resume-to-JD alignment on a validated 0–100 scale using Pydantic structured output, tracking before-and-after score improvements.
- **Iterative Self-Improvement Loop**: Automatically generates an improvement plan, rewrites the resume without fabricating experience, and re-scores it (up to 2 optimization passes) when the initial ATS score is below 75.
- **Batch Candidate Screener (Hybrid Search)**: Shortlists top candidates from multiple PDFs using chunked **FAISS** semantic similarity (`all-MiniLM-L6-v2`) and **BM25Plus** keyword matching fused via tie-aware **Reciprocal Rank Fusion (RRF)**.
- **Exportable Outputs**: Download the tailored resume as a formatted PDF and the complete analysis report as a `.txt` file.

## LangGraph Workflow

```mermaid
flowchart TD
    START([START]) --> AR[analyze_resume]
    START --> AJ[analyze_job]
    AR --> MR[match_resume]
    AJ --> MR
    MR --> ATS[calculate_ats_score]
    ATS -->|score >= 75 or iteration >= 2| FR[generate_final_report]
    ATS -->|score < 75 and iteration < 2| IP[generate_improvement_plan]
    IP --> IR[generate_improved_resume]
    IR --> AR
    FR --> END([END])
```

## Tech Stack

- **Orchestration**: LangGraph, LangChain Core
- **LLM Provider**: Google Gemini (`gemini-2.5-flash` via `langchain-google-genai`)
- **Hybrid Search**: FAISS (`faiss-cpu`), Sentence Transformers (`all-MiniLM-L6-v2`), `rank-bm25` (`BM25Plus`)
- **Frontend**: Streamlit
- **PDF Processing**: `pypdf` (extraction), `reportlab` (PDF generation)
- **Dependency Management**: `uv` / `pyproject.toml`

## Project Structure

```text
resume-analyzer-langgraph/
├── app.py              # Streamlit UI (Single Optimizer + Batch Screener tabs)
├── graph.py            # LangGraph StateGraph definition and routing
├── nodes.py            # LLM node implementations and structured ATS scoring
├── prompts.py          # ChatPromptTemplate definitions
├── screener.py         # Hybrid Search batch screener (chunked FAISS + BM25Plus + RRF)
├── state.py            # ResumeState TypedDict schema
├── utils.py            # PDF text extraction and safe ReportLab PDF export
├── pyproject.toml      # Project metadata and dependencies
├── .env.example        # Environment variable template
└── .gitignore
```

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/vaibh1975gupta/resume-analyzer-langgraph.git
cd resume-analyzer-langgraph
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey)):
```bash
cp .env.example .env
```
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Install dependencies & run

**Using `uv` (recommended):**
```bash
uv sync
uv run streamlit run app.py
```

**Or using `pip`:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install .
streamlit run app.py
```

## License

MIT
