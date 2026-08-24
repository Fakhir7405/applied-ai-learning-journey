#Introduction to Vector Databases:
#Embeddings convert text to numbers. The list of numbers actually capture the semantic meaning of the words
#--> So we compare Vector similarity.

#A vector database is the one that stores metadata, embeddings & original docs instead of text only.
#E.g: Instead of searching the title "Interstellar", we search for its nearest vectors similar to it which is called Nearest Neighbour Search.

#So the most helpful thing is that it understands meanings instead of keywords only!
#Works for all ; text ,audio , code , images, video
#Vector Dbs use specialized indexing algos to compare like HNSW, IVF and PQ etc 
#E.gs include ChromaDB, FAISS, Milvus etc

#FAISS (Facebook AI Similarity Search); Docs -> embedding -> faiss index -> nearest neighbour
#PineCone ( Fully managed cloud vector db)
#Milvus (open source) ; embedding -> milvus server -> index - metadata->semantic search
