from langgraph.graph import StateGraph, START, END

from state import ResumeState
from nodes import (
    analyze_resume,
    analyze_job,
    match_resume,
    calculate_ats_score,
    generate_improvement_plan,
    generate_improved_resume,
    generate_final_report,
)


def route_after_score(state: ResumeState) -> str:
    """Decide whether the resume needs another improvement iteration."""
    if state["ats_score"] >= 75:
        return "good_score"
    if state["iteration"] >= 2:
        return "max_iterations"
    return "low_score"


builder = StateGraph(ResumeState)

builder.add_node("analyze_resume", analyze_resume)
builder.add_node("analyze_job", analyze_job)
builder.add_node("match_resume", match_resume)
builder.add_node("calculate_ats_score", calculate_ats_score)
builder.add_node("generate_improvement_plan", generate_improvement_plan)
builder.add_node("generate_improved_resume", generate_improved_resume)
builder.add_node("generate_final_report", generate_final_report)

# Parallel initial analysis
builder.add_edge(START, "analyze_resume")
builder.add_edge(START, "analyze_job")

# Merge into matching and scoring
builder.add_edge("analyze_resume", "match_resume")
builder.add_edge("analyze_job", "match_resume")
builder.add_edge("match_resume", "calculate_ats_score")

# Conditional self-improvement loop
builder.add_conditional_edges(
    "calculate_ats_score",
    route_after_score,
    {
        "good_score": "generate_final_report",
        "low_score": "generate_improvement_plan",
        "max_iterations": "generate_final_report",
    },
)

builder.add_edge("generate_improvement_plan", "generate_improved_resume")
builder.add_edge("generate_improved_resume", "analyze_resume")
builder.add_edge("generate_final_report", END)

resume_graph = builder.compile()
