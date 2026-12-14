from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

while True:
    query = input("\nYou: ")

    if query.lower() == "exit":
        break

    response = llm.invoke(query)

    print("\nAssistant:", response.content)