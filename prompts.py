from langchain_core.prompts import ChatPromptTemplate


resume_prompt = ChatPromptTemplate.from_template(
    """
You are an expert resume analyzer.

Analyze the following resume carefully.

Resume:
{resume_text}

Extract the following information:

1. Candidate name
2. Professional summary
3. Technical skills
4. Soft skills
5. Education
6. Work experience
7. Projects
8. Certifications
9. Achievements

Return the result in a clear structured format.

Do not invent information that is not present in the resume.
"""
)


job_prompt = ChatPromptTemplate.from_template(
    """
You are an expert job description analyzer.

Analyze the following job description.

Job Description:
{job_description}

Extract:

1. Job title
2. Required technical skills
3. Required soft skills
4. Required experience
5. Education requirements
6. Preferred skills
7. Key responsibilities

Do not invent information that is not present in the job description.
"""
)


match_prompt = ChatPromptTemplate.from_template(
    """
You are an expert technical recruiter.

Compare the resume with the job description.

Resume Analysis:
{resume_analysis}

Job Analysis:
{job_analysis}

Identify:

1. Matching skills
2. Missing skills
3. Matching experience
4. Experience gaps
5. Education match
6. Overall suitability

Be objective and do not invent information.
"""
)


ats_score_prompt = ChatPromptTemplate.from_template(
    """
You are an ATS scoring expert.

Based on the resume analysis, job description analysis, and matching analysis,
calculate an ATS compatibility score from 0 to 100.

Resume Analysis:
{resume_analysis}

Job Analysis:
{job_analysis}

Match Analysis:
{match_analysis}

Return ONLY the integer score between 0 and 100.

Example:
78
"""
)


improvement_prompt = ChatPromptTemplate.from_template(
    """
You are an expert career coach.

Based on the following resume/job analysis, create an improvement plan.

Resume Analysis:
{resume_analysis}

Job Analysis:
{job_analysis}

Match Analysis:
{match_analysis}

ATS Score:
{ats_score}

Provide:

1. Missing skills to learn
2. Resume improvements
3. Keywords that could be added if genuinely supported
4. Project suggestions
5. Experience presentation improvements
6. Priority actions

Do not recommend falsely claiming skills or experience.
"""
)


final_prompt = ChatPromptTemplate.from_template(
    """
You are an expert career advisor.

Create a professional final resume analysis report.

Resume Analysis:
{resume_analysis}

Job Analysis:
{job_analysis}

Match Analysis:
{match_analysis}

ATS Score:
{ats_score}

Improvement Plan:
{improvement_plan}

The report must contain:

# ATS Score

# Candidate Summary

# Matching Skills

# Missing Skills

# Experience Match

# Strengths

# Weaknesses

# Improvement Plan

# Final Recommendation

Keep the report clear, professional and actionable.

Do not invent information.
"""
)


improved_resume_prompt = ChatPromptTemplate.from_template(
    """
You are an expert resume writer.

Improve the resume based on the job description and the identified gaps.

Original Resume:
{resume_text}

Job Description:
{job_description}

Improvement Plan:
{improvement_plan}

Rules:
- Improve wording and structure.
- Optimize relevant keywords only when supported by the original resume.
- Do NOT invent skills, experience, education, certifications, or achievements.
- Do NOT add technologies the candidate has never mentioned.
- Keep all factual information from the original resume accurate.

Return the complete improved resume.
"""
)
