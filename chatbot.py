from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFacePipeline

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# 1. Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={
        "normalize_embeddings": True
    }
)


# 2. Load existing ChromaDB
vector_store = Chroma(
    collection_name="ai_knowledge",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# 3. Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 3
    }
)


# 4. Load LLM
llm = HuggingFacePipeline.from_model_id(
    model_id="google/flan-t5-small",
    task="text2text-generation",
    pipeline_kwargs={
        "max_new_tokens": 150,
        "do_sample": False
    }
)


# 5. Create prompt
prompt = PromptTemplate.from_template("""
You are a helpful AI assistant.

Answer using only the given context.

If the answer is unavailable, say:
I don't know based on the provided documents.

Context:
{context}

Question:
{question}

Answer:
""")


# 6. Format retrieved documents
def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# 7. Create RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# 8. Run chatbot
if __name__ == "__main__":

    print("AI Document Chatbot Started!")

    while True:

        question = input("\nAsk a question (exit to stop): ")

        if question.lower() == "exit":
            break

        answer = rag_chain.invoke(question)

        print("\nAnswer:")
        print(answer)