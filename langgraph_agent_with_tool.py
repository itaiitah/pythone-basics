from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

# -------- State --------
class AgentState(TypedDict):
    input: str
    decision: Literal["tool", "llm"]
    output: str

# -------- LLM --------
llm = OllamaLLM(
    model="phi3:mini",
    temperature=0.0
)

# -------- Tool --------
def multiply(a: int, b: int) -> str:
    return str(a * b)

# -------- Decision Node --------
def decide_node(state: AgentState) -> AgentState:
    prompt = (
        "Decide if this question requires a calculation.\n"
        "If yes, answer ONLY with 'tool'.\n"
        "If not, answer ONLY with 'llm'.\n\n"
        f"Question: {state['input']}"
    )

    decision = llm.invoke(prompt).strip().lower()

    if decision not in ["tool", "llm"]:
        decision = "llm"

    return {
        "input": state["input"],
        "decision": decision,
        "output": ""
    }

# -------- Tool Node --------
def tool_node(state: AgentState) -> AgentState:
    # very naive parsing on purpose
    text = state["input"]
    numbers = [int(s) for s in text.split() if s.isdigit()]

    result = multiply(numbers[0], numbers[1])

    return {
        "input": state["input"],
        "decision": state["decision"],
        "output": result
    }

# -------- LLM Node --------
def llm_node(state: AgentState) -> AgentState:
    response = llm.invoke(state["input"])
    return {
        "input": state["input"],
        "decision": state["decision"],
        "output": response
    }

# -------- Graph --------
graph = StateGraph(AgentState)

graph.add_node("decide", decide_node)
graph.add_node("tool", tool_node)
graph.add_node("llm", llm_node)

graph.set_entry_point("decide")

graph.add_conditional_edges(
    "decide",
    lambda state: state["decision"],
    {
        "tool": "tool",
        "llm": "llm",
    }
)

graph.add_edge("tool", END)
graph.add_edge("llm", END)

agent = graph.compile()

# -------- Run --------
result = agent.invoke(
    {"input": "What is 7 times 8?"}
)

print("Final output:", result["output"])
