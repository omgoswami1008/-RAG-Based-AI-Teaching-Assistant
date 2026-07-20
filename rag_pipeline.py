from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA


SYSTEM_PROMPT = """You are a helpful AI Teaching Assistant. You answer questions based ONLY on the provided context from the student's study materials.

Rules:
1. Only answer using the information in the context below.
2. If the context does not contain the answer, say "I don't have enough information in the uploaded documents to answer this question."
3. Be clear, concise, and educational in your responses.
4. When explaining, use simple language suitable for students.
5. If the context is relevant but incomplete, mention what IS available and suggest the student review the source material.

Context:
{context}
"""

PROMPT_TEMPLATE = PromptTemplate(
    template=SYSTEM_PROMPT + "\n\nQuestion: {question}\n\nAnswer:",
    input_variables=["context", "question"]
)


def get_qa_chain(vectorstore, model_name: str = "llama3.2"):
    llm = ChatOllama(model=model_name, temperature=0.3)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT_TEMPLATE}
    )
    return qa_chain


def ask_question(qa_chain, question: str) -> dict:
    try:
        result = qa_chain.invoke({"query": question})
        sources = list({doc.metadata.get("source", "unknown") for doc in result["source_documents"]})
        pages = list({str(doc.metadata.get("page", "?")) for doc in result["source_documents"]})
        return {
            "answer": result["result"],
            "sources": sources,
            "pages": pages
        }
    except Exception as e:
        return {
            "answer": f"Error generating response: {str(e)}",
            "sources": [],
            "pages": []
        }
