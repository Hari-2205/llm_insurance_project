import os
import pickle
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS


# Load your chunked data (the same data from step2)
with open("chunks.pkl", "rb") as f:
    documents = pickle.load(f)

# Initialize HuggingFace embedding model
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create vector store from documents
vectorstore = FAISS.from_documents(documents, embedding_model)

# Save the vector store to disk
vectorstore.save_local("faiss_index")

print("✅ Embedding complete and FAISS vector store saved to 'faiss_index'")
