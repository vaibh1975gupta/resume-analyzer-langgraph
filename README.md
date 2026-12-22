# AI Resume Analyzer (LangGraph + Groq + Streamlit)

An AI-powered resume analysis and iterative optimization web app built with **LangGraph**, **LangChain**, **Groq**, and **Streamlit**. Upload a PDF resume and paste a target job description to get an ATS compatibility score, detailed skill-gap breakdown, actionable improvement plan, and a downloadable improved resume PDF.

## Features

- **Parallel Resume & Job Analysis**: Extracts candidate skills, experience, projects, and job requirements concurrently using LangGraph.
- **ATS Compatibility Scoring**: Evaluates resume-to-JD alignment on a 0–100 scale.
- **Iterative Self-Improvement Loop**: Automatically generates an improvement plan, rewrites the resume without fabricating experience, and re-scores it (up to 2 optimization passes) when the initial ATS score is below 75.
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
- **LLM Provider**: Groq (`openai/gpt-oss-20b` via `langchain-groq`)
- **Frontend**: Streamlit
- **PDF Processing**: `pypdf` (extraction), `reportlab` (PDF generation)
- **Dependency Management**: `uv` / `pyproject.toml`

## Project Structure

```text
resume-analyzer-langgraph/
├── app.py              # Streamlit UI and session state management
├── graph.py            # LangGraph StateGraph definition and routing
├── nodes.py            # LLM node implementations and ATS score parsing
├── prompts.py          # ChatPromptTemplate definitions
├── state.py            # ResumeState TypedDict schema
├── utils.py            # PDF text extraction and ReportLab PDF export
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
Copy `.env.example` to `.env` and add your Groq API key:
```bash
cp .env.example .env
```
```env
GROQ_API_KEY=your_groq_api_key_here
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
