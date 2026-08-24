import os
import asyncio

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.retriever import SimpleRetriever
from mcp_server.client import call_mcp_tool


load_dotenv(override=True)


class UniversityAgent:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        self.client = genai.Client(api_key=api_key)
        self.retriever = SimpleRetriever()

    def retrieve_knowledge(self, query):

        results = self.retriever.retrieve(query)

        if not results:
            return "No relevant information found."

        return "\n\n".join(
            f"Source: {result['source']}\n"
            f"{result['content']}"
            for result in results
        )

    def get_student_courses(self):

        result = asyncio.run(
            call_mcp_tool("get_student_courses")
        )

        return str(result.content)

    def get_student_profile(self):

        result = asyncio.run(
            call_mcp_tool("get_student_profile")
        )

        return str(result.content)

    def answer(self, query):

        knowledge = self.retrieve_knowledge(query)

        tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="get_student_courses",
                        description=(
                            "Get the student's courses and "
                            "attendance percentages."
                        ),
                        parameters=types.Schema(
                            type="OBJECT",
                            properties={}
                        )
                    ),
                    types.FunctionDeclaration(
                        name="get_student_profile",
                        description=(
                            "Get the student's profile, "
                            "program, and semester."
                        ),
                        parameters=types.Schema(
                            type="OBJECT",
                            properties={}
                        )
                    )
                ]
            )
        ]

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=f"""
You are a university assistant.

You have access to:

1. RAG knowledge from university documents.
2. MCP tools containing student data.

Use the MCP tools when the user asks about
student-specific information.

Use the provided knowledge for university policies.

You may use both when necessary.

Knowledge from RAG:

{knowledge}

User question:

{query}
"""
                        )
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                tools=tools
            )
        )

        # Check whether Gemini wants to call a tool

        if not response.candidates:
            return "No response generated."

        parts = response.candidates[0].content.parts

        for part in parts:

            if part.function_call:

                function_name = part.function_call.name

                print(
                    f"\n[Agent → MCP] Calling: "
                    f"{function_name}"
                )

                if function_name == "get_student_courses":

                    tool_result = self.get_student_courses()

                elif function_name == "get_student_profile":

                    tool_result = self.get_student_profile()

                else:

                    tool_result = "Unknown tool."

                # Send the MCP result back to Gemini

                final_response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        types.Content(
                            role="user",
                            parts=[
                                types.Part(
                                    text=f"""
Original question:

{query}

RAG knowledge:

{knowledge}

MCP tool used:

{function_name}

MCP result:

{tool_result}

Using all available information,
provide the final answer to the user.
"""
                                )
                            ]
                        )
                    ]
                )

                return final_response.text

        return response.text