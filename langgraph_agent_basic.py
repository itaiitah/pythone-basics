from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

# 1. Define state
class AgentState(TypedDict):
    input: str
    output: str

# 2. LLM
llm = OllamaLLM(
    model="phi3:mini",
    temperature=0.2
)

# 3. Node (the "brain")
def llm_node(state: AgentState) -> AgentState:
    response = llm.invoke(state["input"])
    return {
        "input": state["input"],
        "output": response
    }

# 4. Build graph
graph = StateGraph(AgentState)

graph.add_node("llm", llm_node)
graph.set_entry_point("llm")
graph.add_edge("llm", END)

agent = graph.compile()

# 5. Run
result = agent.invoke(
    {"input": "Explain in one sentence what an AI agent is."}
)

print(result["output"])
