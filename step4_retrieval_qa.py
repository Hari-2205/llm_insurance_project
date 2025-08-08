import os
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ✅ Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# ✅ Configure Google GenAI client
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# ✅ Create model with explicit API key config
model = genai.GenerativeModel(model_name="models/gemini-1.5-flash")



models = genai.list_models()
for m in models:
    print(m.name, "→", m.supported_generation_methods)

  # use "models/gemini-pro"

# ✅ Load FAISS vector store
db = FAISS.load_local(
    "faiss_index",
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever()

# ✅ Q&A Loop
while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break

    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer the question based on the context below.

Context:
{context}

Question: {query}
Answer:"""

    # ✅ generate_content accepts api_key if necessary
    response = model.generate_content(prompt)
    print("\nAnswer:", response.text)


