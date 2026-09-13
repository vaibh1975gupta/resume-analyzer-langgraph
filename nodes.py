import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from state import ResumeState
from prompts import (
    resume_prompt,
    job_prompt,
    match_prompt,
    improvement_prompt,
    final_prompt,
    improved_resume_prompt,
)


load_dotenv()


# --------------------------------------------------
# LLM
# --------------------------------------------------

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=os.getenv("GROQ_API_KEY"),
)
# --------------------------------------------------
# Helper: Extract text from Google Generative AI response
# --------------------------------------------------

def get_response_text(response):
    content = response.content

    # Normal string response
    if isinstance(content, str):
        return content

    # Google Generative AI structured/list response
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

def analyze_resume(state: ResumeState):

    chain = resume_prompt | model

    resume_text = state["resume_text"]

    # If an improved resume exists,
    # analyze the improved version
    if state.get("improved_resume"):
        resume_text = state["improved_resume"]

    response = chain.invoke({
        "resume_text": resume_text
    })

    return {
        "resume_analysis": get_response_text(response)
    }


# --------------------------------------------------
# Node 2: Analyze Job Description
# --------------------------------------------------

def analyze_job(state: ResumeState):

    chain = job_prompt | model

    response = chain.invoke({
        "job_description": state["job_description"]
    })

    return {
        "job_analysis": get_response_text(response)
    }


# --------------------------------------------------
# Node 3: Match Resume With Job
# --------------------------------------------------

def match_resume(state: ResumeState):

    chain = match_prompt | model

    response = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
    })

    return {
        "match_analysis": get_response_text(response)
    }


# --------------------------------------------------
# Node 4: Calculate ATS Score
# --------------------------------------------------

def calculate_ats_score(state: ResumeState):

    prompt = f"""
You are an ATS scoring expert.

Based on the resume, job description and matching analysis,
calculate an ATS compatibility score from 0 to 100.

Resume Analysis:
{state["resume_analysis"]}

Job Analysis:
{state["job_analysis"]}

Match Analysis:
{state["match_analysis"]}

Return ONLY the numerical score.

Example:
78
"""

    response = model.invoke(prompt)

    score_text = get_response_text(response)

    try:
        score = int(score_text.strip())
        score = max(0, min(100, score))

    except ValueError:
        score = 0

    return {
        "ats_score": score
    }


# --------------------------------------------------
# Node 5: Generate Improvement Plan
# --------------------------------------------------

def generate_improvement_plan(state: ResumeState):

    chain = improvement_prompt | model

    response = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
        "match_analysis": state["match_analysis"],
        "ats_score": state["ats_score"],
    })

    return {
        "improvement_plan": get_response_text(response)
    }


# --------------------------------------------------
# Node 6: Generate Improved Resume
# --------------------------------------------------

def generate_improved_resume(state: ResumeState):

    chain = improved_resume_prompt | model

    # Use the current version of the resume
    current_resume = (
        state["improved_resume"]
        if state.get("improved_resume")
        else state["resume_text"]
    )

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

def generate_final_report(state: ResumeState):

    chain = final_prompt | model

    response = chain.invoke({
        "resume_analysis": state["resume_analysis"],
        "job_analysis": state["job_analysis"],
        "match_analysis": state["match_analysis"],
        "ats_score": state["ats_score"],
        "improvement_plan": state["improvement_plan"],
    })

    return {
        "final_report": get_response_text(response)
    }