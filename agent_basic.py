from langchain_ollama import OllamaLLM
from langchain_core.tools import Tool
from langchain.agents import create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain.agents.agent import AgentExecutor


# LLM
llm = OllamaLLM(
    model="phi3:mini",
    temperature=0.2
)

# Tool
def multiply_numbers(input: str) -> str:
    a, b = input.split(",")
    return str(int(a.strip()) * int(b.strip()))

tools = [
    Tool(
        name="Multiplier",
        func=multiply_numbers,
        description="Multiply two numbers. Input format: a,b"
    )
]

# Prompt (React style)
prompt = PromptTemplate.from_template(
    """You are an AI agent.
You can use the following tools:

{tools}

When you need to use a tool, use this format:

Thought: do I need a tool?
Action: tool name
Action Input: input

When you have the final answer, respond with:

Final Answer: answer

Question: {input}
{agent_scratchpad}
"""
)

# Agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

# Run
result = agent_executor.invoke({"input": "What is 7 times 8?"})
print(result["output"])
