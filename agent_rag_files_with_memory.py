from typing import TypedDict
from datetime import datetime
import os

from langgraph.graph import StateGraph, END

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter



# =========================
# State
# =========================
class AgentState(TypedDict):
    question: str
    context: str
    answer: str


# =========================
# LLM & Embeddings
# =========================
llm = OllamaLLM(model="phi3:mini", temperature=0.0)
embeddings = OllamaEmbeddings(model="phi3:mini")


# =========================
# Load files
# =========================
documents = []

for file in os.listdir("data"):
    path = os.path.join("data", file)

    if file.endswith(".txt"):
        loader = TextLoader(path, encoding="utf-8")
        documents.extend(loader.load())

    elif file.endswith(".pdf"):
        loader = PyPDFLoader(path)
        documents.extend(loader.load())


# =========================
# Split text
# =========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)


# =========================
# Knowledge DB
# =========================
knowledge_db = Chroma.from_documents(
    docs,
    embedding=embeddings,
    persist_directory="knowledge_db"
)

retriever = knowledge_db.as_retriever(search_kwargs={"k": 3})


# =========================
# Memory DB
# =========================
memory_db = Chroma(
    persist_directory="memory_db",
    embedding_function=embeddings
)

memory_retriever = memory_db.as_retriever(search_kwargs={"k": 3})


# =========================
# Nodes
# =========================
def retrieve_knowledge(state: AgentState) -> AgentState:
    docs = retriever.invoke(state["question"])
    context = "\n".join(d.page_content for d in docs)

    return {
        "question": state["question"],
        "context": context,
        "answer": ""
    }


def retrieve_memory(state: AgentState) -> AgentState:
    memories = memory_retriever.invoke(state["question"])

    if memories:
        memory_text = "\n".join(m.page_content for m in memories)
        context = state["context"] + "\n\nPrevious conversation:\n" + memory_text
    else:
        context = state["context"]

    return {
        **state,
        "context": context
    }


def answer_and_store(state: AgentState) -> AgentState:
    prompt = (
        "Answer the question using the context below.\n\n"
        f"{state['context']}\n\n"
        f"Question: {state['question']}"
    )

    answer = llm.invoke(prompt)

    memory_db.add_texts([
        f"Q: {state['question']}\nA: {answer}\nTime: {datetime.now()}"
    ])

    return {
        **state,
        "answer": answer
    }


# =========================
# Graph
# =========================
graph = StateGraph(AgentState)

graph.add_node("knowledge", retrieve_knowledge)
graph.add_node("memory", retrieve_memory)
graph.add_node("answer", answer_and_store)

graph.set_entry_point("knowledge")
graph.add_edge("knowledge", "memory")
graph.add_edge("memory", "answer")
graph.add_edge("answer", END)

agent = graph.compile()


# =========================
# Run
# =========================
if __name__ == "__main__":
    result = agent.invoke(
        {"question": "What is this document about?"}
    )

    print("\nANSWER:\n")
    print(result["answer"])
