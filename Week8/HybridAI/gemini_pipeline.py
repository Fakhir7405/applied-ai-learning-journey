from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def explain_review(review, sentiment):

    prompt = f"""
Review:
{review}

Predicted Sentiment:
{sentiment}

Return ONLY JSON.

{{
"summary":"",
"reason":"",
"recommendation":""
}}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text