from langchain_community.document_loaders import PyPDFLoader
import pickle

# Load PDF file
loader = PyPDFLoader("policy.pdf")
documents = loader.load()

# Split into chunks
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

# Save chunks to a file
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print(f"✅ Total Chunks Created: {len(chunks)}")
print("📄 First chunk content:\n")
print(chunks[0].page_content)
