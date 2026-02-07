from langchain_ollama import OllamaLLM

llm = OllamaLLM(
    model="phi3:mini",
    temperature=0.2
)

response = llm.invoke("Explain in one sentence what an AI agent is.")

print(response)
