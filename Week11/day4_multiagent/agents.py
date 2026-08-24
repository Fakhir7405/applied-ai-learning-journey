import os

from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI
)

from guardrails import (
    validate_output
)


load_dotenv()


# =========================================================
# GEMINI
# =========================================================

llm = ChatGoogleGenerativeAI(

    model="gemini-2.5-flash",

    temperature=0,

    google_api_key=os.getenv(
        "GOOGLE_API_KEY"
    )
)


# =========================================================
# RESEARCHER
# =========================================================

def researcher_agent(
    task
):

    prompt = f"""
You are the Researcher Agent.

Your responsibility is to research
the user's requested topic.

You must:
- focus on factual information
- avoid unsupported claims
- provide concise findings
- clearly separate facts from assumptions

Task:
{task}
"""

    response = llm.invoke(prompt)

    return response.content


# =========================================================
# REVIEWER
# =========================================================

def reviewer_agent(
    research
):

    prompt = f"""
You are the Reviewer Agent.

Review the following research.

Check:
1. Logical consistency
2. Unsupported claims
3. Missing important information
4. Clarity
5. Whether the research actually answers
   the original task

Research:

{research}

Return:
- APPROVED or REJECTED
- Short explanation
- Required corrections if rejected
"""

    response = llm.invoke(prompt)

    return response.content


# =========================================================
# MANAGER
# =========================================================

def manager_agent(
    task,
    research,
    review
):

    prompt = f"""
You are the Manager Agent.

You coordinate the Researcher and Reviewer.

Original task:
{task}

Research:
{research}

Review:
{review}

Create the final answer.

Rules:
- Use the research only when supported.
- Respect the reviewer's warnings.
- Do not invent facts.
- Keep the final answer clear and useful.
"""

    response = llm.invoke(prompt)

    validation = validate_output(
        response.content
    )

    if not validation["valid"]:

        return (
            "Final response failed "
            "output validation: "
            + validation["reason"]
        )

    return response.content