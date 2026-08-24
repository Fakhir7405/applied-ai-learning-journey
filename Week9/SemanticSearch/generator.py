import os
from google import genai


client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


def generate_answer(question, context):

    prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the provided context.

If the answer cannot be found in the context,
say that the information is not available
in the provided documents.

Do not invent information.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text