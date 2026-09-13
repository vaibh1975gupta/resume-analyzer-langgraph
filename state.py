from typing import TypedDict


class ResumeState(TypedDict):
    resume_text: str
    job_description: str

    resume_analysis: dict
    job_analysis: dict
    match_analysis: dict

    ats_score: int
    improvement_plan: str
    improved_resume: str
    final_report: str
    iteration: int