import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from state import ResumeState
from prompts import (
    resume_prompt,
    job_prompt,
    match_prompt,
    ats_score_prompt,
    improvement_prompt,
    final_prompt,
    improved_resume_prompt,
)

load_dotenv()


class ATSScore(BaseModel):
    score: int = Field(ge=0, le=100)


# --------------------------------------------------
# LLM Initialization
# --------------------------------------------------

def _resolve_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to your .env file or Streamlit secrets."
        )
    return api_key


@lru_cache(maxsize=1)
def get_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        google_api_key=_resolve_gemini_api_key(),
    )


# --------------------------------------------------
# Helper: Normalize LLM response content to string
# --------------------------------------------------

def get_response_text(response) -> str:
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(text)
        return "\n".join(parts)

    return str(content)


# --------------------------------------------------
# Node 1: Analyze Resume
# --------------------------------------------------

def analyze_resume(state: ResumeState) -> dict:
    chain = resume_prompt | get_model()
    resume_text = state.get("improved_resume") or state["resume_text"]

    response = chain.invoke({"resume_text": resume_text})
    return {"resume_analysis": get_response_text(response)}


# --------------------------------------------------
# Node 2: Analyze Job Description
# --------------------------------------------------

def analyze_job(state: ResumeState) -> dict:
    chain = job_prompt | get_model()

    response = chain.invoke({"job_description": state["job_description"]})
    return {"job_analysis": get_response_text(response)}


# --------------------------------------------------
# Node 3: Match Resume With Job
# --------------------------------------------------

def match_resume(state: ResumeState) -> dict:
    chain = match_prompt | get_model()

    response = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
    })
    return {"match_analysis": get_response_text(response)}


# --------------------------------------------------
# Node 4: Calculate ATS Score
# --------------------------------------------------

def calculate_ats_score(state: ResumeState) -> dict:
    chain = ats_score_prompt | get_model().with_structured_output(ATSScore)

    score = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
        "match_analysis": state["match_analysis"],
    }).score

    result: dict = {"ats_score": score}
    if state["iteration"] == 0:
        result["original_score"] = score
        result["best_score"] = score
    elif score >= state.get("best_score", 0) and state.get("improved_resume"):
        result["best_score"] = score
        result["best_resume"] = state["improved_resume"]

    return result


# --------------------------------------------------
# Node 5: Generate Improvement Plan
# --------------------------------------------------

def generate_improvement_plan(state: ResumeState) -> dict:
    chain = improvement_prompt | get_model()

    response = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
        "match_analysis": state["match_analysis"],
        "ats_score": state["ats_score"],
    })
    return {"improvement_plan": get_response_text(response)}


# --------------------------------------------------
# Node 6: Generate Improved Resume
# --------------------------------------------------

def generate_improved_resume(state: ResumeState) -> dict:
    chain = improved_resume_prompt | get_model()
    current_resume = state.get("improved_resume") or state["resume_text"]

    response = chain.invoke({
        "resume_text": current_resume,
        "job_description": state["job_description"],
        "improvement_plan": state["improvement_plan"],
    })

    return {
        "improved_resume": get_response_text(response),
        "iteration": state["iteration"] + 1,
    }


# --------------------------------------------------
# Node 7: Generate Final Report
# --------------------------------------------------

def generate_final_report(state: ResumeState) -> dict:
    chain = final_prompt | get_model()
    improvement_plan = (
        state.get("improvement_plan")
        or "No automated rewrite was needed because the resume already met the target ATS score threshold."
    )

    response = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
        "match_analysis": state["match_analysis"],
        "ats_score": state["ats_score"],
        "improvement_plan": improvement_plan,
    })
    return {"final_report": get_response_text(response)}
