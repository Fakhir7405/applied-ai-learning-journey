from pathlib import Path


class SimpleRetriever:

    def __init__(self, knowledge_dir="knowledge"):
        self.knowledge_dir = Path(knowledge_dir)

    def retrieve(self, query):
        results = []

        for file in self.knowledge_dir.glob("*.txt"):
            text = file.read_text(encoding="utf-8")

            query_words = query.lower().split()

            score = sum(
                word in text.lower()
                for word in query_words
            )

            if score > 0:
                results.append({
                    "source": file.name,
                    "content": text,
                    "score": score
                })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return results