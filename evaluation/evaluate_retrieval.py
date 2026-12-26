import json
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing Chroma database
vectorstore = Chroma(
    collection_name="ai_knowledge",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Load test questions
with open("evaluation/test_questions.json", "r") as file:
    questions = json.load(file)


for item in questions:
    question = item["question"]
    docs = retriever.invoke(question)
    print("\nQuestion:", question)
    for i, doc in enumerate(docs, start=1):
        print("\nDocument:", i)
        print("Content:", doc.page_content[:250])
        print("Metadata:", doc.metadata)