from agents.main_agent import UniversityAgent


def main():

    print("\n===================================")
    print("      UNIVERSITY AI ASSISTANT")
    print("===================================")

    agent = UniversityAgent()

    while True:

        query = input("\nYou: ")

        if query.lower() in ["exit", "quit", "q"]:
            print("\nGoodbye! 👋")
            break

        if not query.strip():
            continue

        try:
            answer = agent.answer(query)

            print("\nAssistant:")
            print(answer)

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()