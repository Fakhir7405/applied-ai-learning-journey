from agents import (
    researcher_agent,
    reviewer_agent,
    manager_agent
)


def run_multi_agent_system(
    task
):

    print(
        "\n🧠 Manager → Researcher"
    )

    research = researcher_agent(
        task
    )

    print(
        "\n🔎 Research completed."
    )


    print(
        "\n🛡️ Researcher → Reviewer"
    )

    review = reviewer_agent(
        research
    )

    print(
        "\n📋 Review completed."
    )


    print(
        "\n🧠 Reviewer → Manager"
    )

    final_answer = manager_agent(
        task,
        research,
        review
    )


    return {
        "research": research,
        "review": review,
        "final": final_answer
    }


def main():

    print(
        "\n======================================"
    )

    print(
        "🤖 MULTI-AGENT RESEARCH SYSTEM"
    )

    print(
        "======================================"
    )

    print(
        "\nAgents:"
    )

    print(
        "🧠 Manager"
    )

    print(
        "🔎 Researcher"
    )

    print(
        "🛡️ Reviewer"
    )

    print(
        "\nType 'exit' to stop."
    )


    while True:

        task = input(
            "\nYou: "
        ).strip()


        if task.lower() == "exit":

            break


        if not task:

            continue


        result = run_multi_agent_system(
            task
        )


        print(
            "\n========== RESEARCH =========="
        )

        print(
            result["research"]
        )


        print(
            "\n========== REVIEW =========="
        )

        print(
            result["review"]
        )


        print(
            "\n========== FINAL ANSWER =========="
        )

        print(
            result["final"]
        )


if __name__ == "__main__":

    main()