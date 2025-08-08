import os
from flask import Flask, request, jsonify
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Gemini
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-1.5-flash")

# Load vector DB
db = FAISS.load_local(
    "faiss_index",
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    allow_dangerous_deserialization=True
)
retriever = db.as_retriever()

# Flask app
app = Flask(__name__)

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.get_json()
    query = data.get("question")

    if not query:
        return jsonify({"error": "Missing question"}), 400

    docs = retriever.get_relevant_documents(query)
    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""Answer based on the context below:
Context:
{context}

Question: {query}
Answer:"""

    try:
        response = model.generate_content(prompt)
        return jsonify({"answer": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/', methods=['GET'])
def home():
    return "LLM Webhook is running."

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
