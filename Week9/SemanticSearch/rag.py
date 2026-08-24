from retriever import retrieve
from generator import generate_answer


def answer_question(question, top_k=3):

    results = retrieve(
        question,
        top_k=top_k
    )

    context = "\n\n".join(
        result["text"]
        for result in results
    )

    answer = generate_answer(
        question,
        context
    )

    return {
        "answer": answer,
        "sources": results
    }