from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from datetime import datetime



# -------- State --------
class AgentState(TypedDict):
    question: str
    context: str
    answer: str

# -------- LLM --------
llm = OllamaLLM(
    model="phi3:mini",
    temperature=0.0
)

# -------- Documents --------
docs = [
    Document(page_content="An AI agent is a system that can perceive its environment and take actions to achieve goals."),
    Document(page_content="RAG stands for Retrieval Augmented Generation."),
    Document(page_content="LangGraph is a framework for building agent workflows using graphs.")
]

# -------- Vector DB --------
embeddings = OllamaEmbeddings(model="phi3:mini")

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# -------- Retrieval Node --------
def retrieve_node(state: AgentState) -> AgentState:
    results = retriever.invoke(state["question"])
    context = "\n".join(doc.page_content for doc in results)
    return {
        "question": state["question"],
        "context": context,
        "answer": ""
    }

# -------- LLM Node --------
def answer_node(state: AgentState) -> AgentState:
    prompt = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{state['context']}\n\n"
        f"Question: {state['question']}"
    )
    answer = llm.invoke(prompt)
    return {
        **state,
        "answer": answer
    }

# -------- Graph --------
graph = StateGraph(AgentState)

graph.add_node("retrieve", retrieve_node)
graph.add_node("answer", answer_node)

graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "answer")
graph.add_edge("answer", END)

agent = graph.compile()

# -------- Run --------
result = agent.invoke(
    {"question": "What is RAG?"}
)

print("Answer:\n", result["answer"])
