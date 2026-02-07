from ollama import chat

response = chat(
    model="phi3:mini",
    messages=[
         {"role": "user", "content": "Explain in one sentence what AI is"}
    ]
)

print(response["message"]["content"])
