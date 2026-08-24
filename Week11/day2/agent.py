import os
import json

from dotenv import load_dotenv
from openai import OpenAI

from tools import AVAILABLE_TOOLS
from db import initialize_database


# =========================================================
# ENVIRONMENT
# =========================================================

load_dotenv()

API_KEY = os.getenv(
    "OPENAI_API_KEY"
)

if not API_KEY:

    raise ValueError(
        "OPENAI_API_KEY is missing "
        "from .env"
    )


# =========================================================
# CLIENT
# =========================================================

client = OpenAI(
    api_key=API_KEY
)


# =========================================================
# TOOL DEFINITIONS
# =========================================================

TOOLS = [

    {
        "type": "function",

        "function": {

            "name": "get_weather",

            "description":
                "Get current weather for a city.",

            "parameters": {

                "type": "object",

                "properties": {

                    "city": {

                        "type": "string",

                        "description":
                            "City name."

                    }

                },

                "required": ["city"]

            }

        }

    },


    {
        "type": "function",

        "function": {

            "name": "search_web",

            "description":
                "Search the web for a topic.",

            "parameters": {

                "type": "object",

                "properties": {

                    "query": {

                        "type": "string",

                        "description":
                            "Search query."

                    }

                },

                "required": ["query"]

            }

        }

    },


    {
        "type": "function",

        "function": {

            "name": "database_search",

            "description":
                "Search the local knowledge database.",

            "parameters": {

                "type": "object",

                "properties": {

                    "query": {

                        "type": "string",

                        "description":
                            "Topic to search."

                    }

                },

                "required": ["query"]

            }

        }

    }

]


# =========================================================
# TOOL EXECUTOR
# =========================================================

def execute_tool(
    tool_name,
    arguments
):

    if tool_name not in AVAILABLE_TOOLS:

        return (
            f"Unknown tool: {tool_name}"
        )

    tool = AVAILABLE_TOOLS[
        tool_name
    ]

    try:

        return tool(
            **arguments
        )

    except Exception as error:

        return (
            "Tool execution error: "
            f"{error}"
        )


# =========================================================
# AGENT
# =========================================================

def run_agent(user_input):

    messages = [

        {
            "role": "system",

            "content": (
                "You are a helpful research AI agent. "
                "Use tools when external information "
                "or stored knowledge is required. "
                "Do not use tools unnecessarily."
            )

        },

        {
            "role": "user",

            "content": user_input

        }

    ]


    while True:

        print(
            "\n🧠 Agent is deciding..."
        )

        response = (
            client.chat.completions.create(

                model="gpt-4o-mini",

                messages=messages,

                tools=TOOLS,

                tool_choice="auto"

            )
        )


        message = (
            response.choices[0].message
        )


        # -------------------------------------------------
        # FINAL ANSWER
        # -------------------------------------------------

        if not message.tool_calls:

            return message.content


        # -------------------------------------------------
        # STORE TOOL REQUEST
        # -------------------------------------------------

        messages.append(
            message
        )


        # -------------------------------------------------
        # EXECUTE TOOLS
        # -------------------------------------------------

        for tool_call in (
            message.tool_calls
        ):

            tool_name = (
                tool_call.function.name
            )

            raw_arguments = (
                tool_call.function.arguments
            )


            try:

                arguments = json.loads(
                    raw_arguments
                )

            except json.JSONDecodeError:

                arguments = {}


            print(
                f"🔧 Tool: {tool_name}"
            )

            print(
                f"📌 Arguments: {arguments}"
            )


            result = execute_tool(
                tool_name,
                arguments
            )


            print(
                f"📥 Result: {result}"
            )


            messages.append({

                "role": "tool",

                "tool_call_id":
                    tool_call.id,

                "content":
                    str(result)

            })


# =========================================================
# MAIN
# =========================================================

def main():

    initialize_database()


    print(
        "\n======================================"
    )

    print(
        "🤖 REAL-API RESEARCH AGENT"
    )

    print(
        "======================================"
    )

    print(
        "\nAvailable tools:"
    )

    print(
        "🌤️ Weather API"
    )

    print(
        "🔎 Web Search"
    )

    print(
        "🗄️ SQLite Knowledge Database"
    )

    print(
        "\nType 'exit' to stop."
    )


    while True:

        print()

        user_input = input(
            "You: "
        ).strip()


        if user_input.lower() == "exit":

            print(
                "\nAgent stopped."
            )

            break


        if not user_input:

            continue


        try:

            answer = run_agent(
                user_input
            )

            print(
                f"\n🤖 Agent: {answer}"
            )

        except Exception as error:

            print(
                "\n❌ Agent error:"
            )

            print(error)


if __name__ == "__main__":

    main()