import streamlit as st


st.title("RAG Document QA")

st.write(
    "Ask questions about the information "
    "stored in the document knowledge base."
)


question = st.text_input(
    "Enter your question"
)


if st.button("Ask"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            from rag import answer_question

            result = answer_question(
                question,
                top_k=3
            )

        st.subheader("Answer")

        st.write(
            result["answer"]
        )

        st.subheader(
            "Retrieved Sources"
        )

        for i, source in enumerate(
            result["sources"],
            1
        ):

            with st.expander(
                f"Source {i} — "
                f"Similarity: {source['score']:.4f}"
            ):

                st.write(
                    source["text"]
                )