from rag.retriever import SimpleRetriever


class KnowledgeAgent:

    def __init__(self):
        self.retriever = SimpleRetriever()

    def answer(self, query):

        results = self.retriever.retrieve(query)

        if not results:
            return "No relevant university information found."

        return "\n\n".join(
            f"Source: {result['source']}\n"
            f"{result['content']}"
            for result in results
        )