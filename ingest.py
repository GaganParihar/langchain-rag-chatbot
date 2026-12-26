from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Read document
with open(
    "documents/ai_notes.txt",
    "r",
    encoding="utf-8"
) as file:

    text = file.read()

# Convert to Document
document = Document(
    page_content=text,
    metadata={
        "source": "ai_notes.txt",
        "category": "AI"
    }
)

# Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Split document
chunks = splitter.split_documents([document])

print("Total chunks:", len(chunks))

for chunk in chunks:
    print("\n", chunk.page_content)

# Load Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={
        "normalize_embeddings": True
    }
)

# Store in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="ai_knowledge",
    persist_directory="./chroma_db"
)

print("Documents stored successfully!")