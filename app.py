import streamlit as st

from graph import resume_graph
from screener import shortlist_resumes
from utils import create_resume_pdf, extract_resume_text

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
)


def _run_langgraph(resume_text: str, job_description: str) -> dict:
    """Invoke the existing LangGraph pipeline on a single resume."""
    initial_state = {
        "resume_text": resume_text,
        "job_description": job_description,
        "resume_analysis": "",
        "job_analysis": "",
        "match_analysis": "",
        "ats_score": 0,
        "original_score": 0,
        "best_score": 0,
        "best_resume": "",
        "improvement_plan": "",
        "improved_resume": "",
        "final_report": "",
        "iteration": 0,
    }
    return resume_graph.invoke(initial_state)


def _render_analysis_result(result: dict, char_count: int, key_prefix: str = "single"):
    """Display persisted LangGraph results and download buttons."""
    ats_score = result["ats_score"]
    original_score = result.get("original_score", ats_score)
    iterations = result.get("iteration", 0)
    improved_resume = result.get("best_resume") or result.get("improved_resume")

    st.success("Resume analysis completed successfully!")
    st.markdown("---")

    st.subheader("📊 ATS Score")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        delta = f"{ats_score - original_score:+d} vs initial" if iterations > 0 else None
        st.metric("ATS Score", f"{ats_score}/100", delta=delta)

    with col2:
        if ats_score >= 75:
            st.success("Strong Match")
        elif ats_score >= 50:
            st.warning("Moderate Match")
        else:
            st.error("Low Match")

    with col3:
        st.metric("Optimization Passes", iterations)

    with col4:
        st.metric("Resume Characters", char_count)

    st.markdown("---")
    st.subheader("📝 Final Report")
    st.markdown(result["final_report"])

    with st.expander("🎯 Resume ↔ Job Match Analysis"):
        st.markdown(result["match_analysis"])

    if result.get("improvement_plan"):
        with st.expander("💡 Improvement Plan"):
            st.markdown(result["improvement_plan"])

    with st.expander("📄 Resume Analysis"):
        st.markdown(result["resume_analysis"])

    with st.expander("💼 Job Description Analysis"):
        st.markdown(result["job_analysis"])

    if improved_resume:
        st.markdown("---")
        st.subheader("✨ Improved Resume")
        st.markdown(improved_resume)

        pdf_file = create_resume_pdf(improved_resume)
        st.download_button(
            label="⬇️ Download Improved Resume PDF",
            data=pdf_file,
            file_name=f"{key_prefix}_improved_resume.pdf",
            mime="application/pdf",
            use_container_width=True,
            key=f"{key_prefix}_pdf_dl",
        )

    st.markdown("---")
    st.subheader("📥 Download Report")
    st.download_button(
        label="📄 Download Report (TXT)",
        data=result["final_report"],
        file_name=f"{key_prefix}_resume_analysis.txt",
        mime="text/plain",
        use_container_width=True,
        key=f"{key_prefix}_txt_dl",
    )


# --------------------------------------------------
# Header & Sidebar
# --------------------------------------------------

st.title("📄 AI Resume Analyzer")
st.write(
    "Analyze resumes against a job description using LangGraph, LangChain, Gemini, "
    "and Hybrid Search (BM25 + FAISS + RRF)."
)

with st.sidebar:
    st.header("⚙️ About")
    st.info(
        "Use **Single Resume Optimizer** for deep 1-on-1 ATS scoring and rewriting, "
        "or **Batch Screener** to shortlist top candidates from many PDFs using "
        "Hybrid Search (BM25 + FAISS + RRF) before running LangGraph."
    )
    if st.button("🗑️ Clear All Results", use_container_width=True):
        for k in [
            "analysis_result",
            "resume_char_count",
            "batch_shortlist",
            "batch_skipped",
            "batch_jd",
            "batch_deep_result",
            "batch_deep_name",
            "batch_deep_chars",
        ]:
            st.session_state.pop(k, None)
        st.rerun()

# --------------------------------------------------
# Tabs
# --------------------------------------------------

tab_single, tab_batch = st.tabs(
    ["Single Resume Optimizer", "Batch Screener (BM25 + FAISS)"]
)

# ==================================================
# TAB 1: Single Resume Optimizer
# ==================================================
with tab_single:
    st.subheader("1️⃣ Upload Resume")
    uploaded_file = st.file_uploader(
        "Upload your resume PDF",
        type=["pdf"],
        key="single_uploader",
    )

    st.subheader("2️⃣ Job Description")
    job_description = st.text_area(
        "Paste the job description here",
        height=250,
        placeholder="Paste the complete job description...",
        key="single_jd",
    )

    if st.button(
        "🚀 Analyze Resume",
        type="primary",
        use_container_width=True,
        key="single_analyze_btn",
    ):
        if uploaded_file is None:
            st.warning("Please upload your resume PDF.")
        elif not job_description.strip():
            st.warning("Please enter a job description.")
        else:
            try:
                with st.spinner("📄 Reading resume..."):
                    uploaded_file.seek(0)
                    resume_text = extract_resume_text(uploaded_file)

                if not resume_text:
                    st.error(
                        "Could not extract text from the PDF. Please upload a text-based PDF."
                    )
                    st.stop()

                with st.spinner("🤖 AI is analyzing your resume..."):
                    result = _run_langgraph(resume_text, job_description)

                st.session_state["analysis_result"] = result
                st.session_state["resume_char_count"] = len(resume_text)
            except Exception as e:
                st.error(f"Something went wrong:\n\n{e}")

    if st.session_state.get("analysis_result"):
        _render_analysis_result(
            st.session_state["analysis_result"],
            st.session_state.get("resume_char_count", 0),
            key_prefix="single",
        )

# ==================================================
# TAB 2: Batch Screener (Hybrid BM25 + FAISS + RRF)
# ==================================================
with tab_batch:
    st.subheader("1️⃣ Upload Multiple Resumes")
    batch_files = st.file_uploader(
        "Upload candidate PDF resumes",
        type=["pdf"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    st.subheader("2️⃣ Job Description")
    batch_jd = st.text_area(
        "Paste the job description here",
        height=220,
        placeholder="Paste the complete job description...",
        key="batch_jd_input",
    )

    col_k, col_w = st.columns(2)
    with col_k:
        top_k = st.slider("Number of candidates to shortlist (Top K)", 1, 10, 5)
    with col_w:
        semantic_weight = st.slider(
            "Semantic (FAISS) vs. Keyword (BM25) Weight",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="0.0 = pure BM25 keywords, 0.5 = balanced RRF, 1.0 = pure FAISS semantic",
        )

    if st.button(
        "⚡ Shortlist Candidates (Hybrid BM25 + FAISS)",
        type="primary",
        use_container_width=True,
        key="batch_shortlist_btn",
    ):
        if not batch_files:
            st.warning("Please upload at least one PDF resume.")
        elif not batch_jd.strip():
            st.warning("Please enter a job description.")
        else:
            try:
                with st.spinner(
                    f"Running Hybrid Search (BM25 + FAISS + RRF) on {len(batch_files)} resume(s)..."
                ):
                    shortlisted, skipped = shortlist_resumes(
                        batch_files,
                        batch_jd,
                        top_k=top_k,
                        semantic_weight=semantic_weight,
                    )

                st.session_state["batch_shortlist"] = shortlisted
                st.session_state["batch_skipped"] = skipped
                st.session_state["batch_jd"] = batch_jd
                st.session_state.pop("batch_deep_result", None)
                st.session_state.pop("batch_deep_name", None)
                st.session_state.pop("batch_deep_chars", None)
            except Exception as e:
                st.error(f"Batch screening failed:\n\n{e}")

    shortlisted = st.session_state.get("batch_shortlist")
    skipped = st.session_state.get("batch_skipped", [])

    if skipped:
        st.warning(
            f"Skipped {len(skipped)} unreadable/scanned PDF(s): {', '.join(skipped)}"
        )

    if shortlisted:
        st.markdown("---")
        st.subheader(f"🏆 Top {len(shortlisted)} Shortlisted Candidates (RRF Ranked)")

        st.dataframe(
            [
                {
                    "Rank": c["rank"],
                    "Candidate File": c["filename"],
                    "FAISS Semantic (%)": c["semantic_score"],
                }
                for c in shortlisted
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Run Deep LangGraph Analysis on a Finalist")
        options = {
            f"#{c['rank']} — {c['filename']}": c
            for c in shortlisted
        }
        selected_label = st.selectbox("Select candidate", list(options.keys()))

        if st.button("🤖 Analyze Selected Candidate with LangGraph", use_container_width=True):
            chosen = options[selected_label]
            try:
                with st.spinner(f"Running full LangGraph analysis for {chosen['filename']}..."):
                    deep_result = _run_langgraph(
                        chosen["text"], st.session_state["batch_jd"]
                    )
                st.session_state["batch_deep_result"] = deep_result
                st.session_state["batch_deep_name"] = chosen["filename"]
                st.session_state["batch_deep_chars"] = len(chosen["text"])
            except Exception as e:
                st.error(f"Deep analysis failed:\n\n{e}")

        if st.session_state.get("batch_deep_result"):
            st.info(f"Showing LangGraph analysis for: **{st.session_state['batch_deep_name']}**")
            _render_analysis_result(
                st.session_state["batch_deep_result"],
                st.session_state.get("batch_deep_chars", 0),
                key_prefix="batch",
            )