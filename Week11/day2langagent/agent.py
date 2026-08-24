import os

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.graph.message import (
    add_messages
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from typing import Annotated
from typing_extensions import TypedDict

from tools import (
    get_weather,
    calculate
)

from memory import (
    initialize_memory,
    save_memory,
    get_memory
)


# =========================================================
# ENVIRONMENT
# =========================================================

load_dotenv()


# =========================================================
# STATE
# =========================================================

class AgentState(TypedDict):

    messages: Annotated[
        list,
        add_messages
    ]


# =========================================================
# MODEL
# =========================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=os.getenv("GEMINI_KEY")
)


# =========================================================
# TOOLS
# =========================================================

tools = [
    get_weather,
    calculate
]


llm_with_tools = llm.bind_tools(
    tools
)


# =========================================================
# LLM NODE
# =========================================================

def call_model(state):

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }


# =========================================================
# GRAPH
# =========================================================

graph_builder = StateGraph(
    AgentState
)


graph_builder.add_node(
    "llm",
    call_model
)


graph_builder.add_node(
    "tools",
    ToolNode(tools)
)


graph_builder.add_edge(
    START,
    "llm"
)


graph_builder.add_conditional_edges(
    "llm",
    tools_condition
)


graph_builder.add_edge(
    "tools",
    "llm"
)


graph_builder.add_edge(
    "llm",
    END
)


graph = graph_builder.compile()


# =========================================================
# MAIN
# =========================================================

def main():

    initialize_memory()

    print(
        "\n================================="
    )

    print(
        "🤖 LANGGRAPH MEMORY AGENT"
    )

    print(
        "================================="
    )

    print(
        "\nType 'exit' to stop."
    )

    while True:

        user_input = input(
            "\nYou: "
        ).strip()


        if user_input.lower() == "exit":

            break


        if not user_input:

            continue


        # ---------------------------------------------
        # Load previous memory
        # ---------------------------------------------

        previous_name = get_memory(
            "user_name"
        )


        system_context = ""

        if previous_name:

            system_context = (
                f"The user's name is "
                f"{previous_name}."
            )


        # ---------------------------------------------
        # Run graph
        # ---------------------------------------------

        result = graph.invoke({

            "messages": [

                (
                    "system",
                    system_context
                ),

                (
                    "user",
                    user_input
                )

            ]

        })


        response = result[
            "messages"
        ][-1]


        print(
            f"\n🤖 Agent: "
            f"{response.content}"
        )


        # ---------------------------------------------
        # Simple memory detection
        # ---------------------------------------------

        text = user_input.lower()

        if text.startswith(
            "my name is "
        ):

            name = user_input[
                len("my name is "):
            ].strip()

            save_memory(
                "user_name",
                name
            )


if __name__ == "__main__":

    main()