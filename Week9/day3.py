#The Ai model may know a lot about about programming, coding , ML or general knowledge but if you ask it about your company's leave policy it may not be able to tell you that!
#Thats where RAG comes in. We basically feed our own knowledge at runtime.
#RAG retrieves relevant knowledge and gives it to an LLM before the LLM generates an answer.

#A response is "grounded" when it is based on the retrieved source information rather than the model simply making something up.
#so basically what the diff bw Fine tuning and RAG?? In Fine tuning, you are TEACHING the AI. But in RAG, you are providing a reference manual when needed
#RAG is best for frequently changing information.

"""
                OFFLINE / INDEXING
                ──────────────────

Documents
    ↓
Chunking
    ↓
Embedding Model
    ↓
Vector Database
    ↓
FAISS Index


                ONLINE / QUERYING
                ─────────────────

User Question
    ↓
Question Embedding
    ↓
Vector Search
    ↓
Top-K Relevant Chunks
    ↓
Prompt Construction
    ↓
LLM
    ↓
Final Answer
"""


# prompt = f"""
# You are a helpful document question-answering assistant.

# Answer the question using ONLY the provided context.
# If the answer cannot be found in the context,
# say that the information is not available.

# Context:
# {context}

# Question:
# {query}

# Answer:

# """   ---> This is called a RAG Prompt

