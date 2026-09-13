import streamlit as st

from utils import extract_resume_text, create_resume_pdf
from graph import resume_graph


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("📄 AI Resume Analyzer")
st.write(
    "Analyze your resume against a job description "
    "using LangGraph + LangChain + Groq."
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")

    st.info(
        "Upload your resume and provide a job description "
        "to get an AI-powered ATS analysis."
    )


# --------------------------------------------------
# Resume Upload
# --------------------------------------------------

st.subheader("1️⃣ Upload Resume")

uploaded_file = st.file_uploader(
    "Upload your resume PDF",
    type=["pdf"]
)


# --------------------------------------------------
# Job Description
# --------------------------------------------------

st.subheader("2️⃣ Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=250,
    placeholder="Paste the complete job description..."
)


# --------------------------------------------------
# Analyze Button
# --------------------------------------------------

if st.button(
    "🚀 Analyze Resume",
    type="primary",
    use_container_width=True
):

    # Validate input
    if uploaded_file is None:
        st.warning("Please upload your resume PDF.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:

        try:

            # ------------------------------------------
            # Extract Resume Text
            # ------------------------------------------

            with st.spinner("📄 Reading resume..."):

                resume_text = extract_resume_text(
                    uploaded_file
                )

            if not resume_text:

                st.error(
                    "Could not extract text from the PDF. "
                    "Please upload a text-based PDF."
                )

                st.stop()


            # ------------------------------------------
            # Initial LangGraph State
            # ------------------------------------------

            initial_state = {
                "resume_text": resume_text,
                "job_description": job_description,

                "resume_analysis": {},
                "job_analysis": {},
                "match_analysis": {},

                "ats_score": 0,
                "improvement_plan": "",
                "improved_resume": "",
                "final_report": "",

                "iteration": 0,
            }


            # ------------------------------------------
            # Run LangGraph
            # ------------------------------------------

            with st.spinner(
                "🤖 AI is analyzing your resume..."
            ):

                result = resume_graph.invoke(
                    initial_state
                )


            # ------------------------------------------
            # ATS Score
            # ------------------------------------------

            ats_score = result["ats_score"]

            st.success(
                "Resume analysis completed successfully!"
            )

            st.markdown("---")

            st.subheader("📊 ATS Score")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "ATS Score",
                    f"{ats_score}/100"
                )

            with col2:
                if ats_score >= 75:
                    st.success("Strong Match")
                elif ats_score >= 50:
                    st.warning("Moderate Match")
                else:
                    st.error("Low Match")

            with col3:
                st.metric(
                    "Resume Characters",
                    len(resume_text)
                )


            # ------------------------------------------
            # Final Report
            # ------------------------------------------

            st.markdown("---")

            st.subheader("📝 Final Report")

            st.markdown(
                result["final_report"]
            )


            # ------------------------------------------
            # Match Analysis
            # ------------------------------------------

            with st.expander(
                "🎯 Resume ↔ Job Match Analysis"
            ):

                st.write(
                    result["match_analysis"]
                )


            # ------------------------------------------
            # Improvement Plan
            # ------------------------------------------

            with st.expander(
                "💡 Improvement Plan"
            ):

                st.write(
                    result["improvement_plan"]
                )


            # ------------------------------------------
            # Resume Analysis
            # ------------------------------------------

            with st.expander(
                "📄 Resume Analysis"
            ):

                st.write(
                    result["resume_analysis"]
                )


            # ------------------------------------------
            # Job Analysis
            # ------------------------------------------

            with st.expander(
                "💼 Job Description Analysis"
            ):

                st.write(
                    result["job_analysis"]
                )

            # --------------------------------------------------
            # Improved Resume
            # --------------------------------------------------

            if result.get("improved_resume"):

                st.markdown("---")

                st.subheader("📝 Improved Resume")

                st.markdown(
                    result["improved_resume"]
                )

                # Create PDF
                pdf_file = create_resume_pdf(
                    result["improved_resume"]
                )

                st.download_button(
                    label="⬇️ Download Improved Resume PDF",
                    data=pdf_file,
                    file_name="improved_resume.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

            # ------------------------------------------
            # Download Report
            # ------------------------------------------

            st.markdown("---")

            st.subheader("📥 Download Report")

            report = result["final_report"]

            st.download_button(
                label="📄 Download TXT",
                data=report,
                file_name="resume_analysis.txt",
                mime="text/plain",
                use_container_width=True
            )


        except Exception as e:

            st.error(
                f"Something went wrong:\n\n{str(e)}"
            )