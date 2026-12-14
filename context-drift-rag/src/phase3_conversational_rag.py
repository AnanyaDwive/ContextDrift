import os

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PERSIST_DIR = "data/chroma_db"

LLM_MODEL = "llama3.2"

EMBEDDING_MODEL = "nomic-embed-text"

TOP_K = 4

# --------------------------------------------------
# Conversational RAG
# --------------------------------------------------

class ConversationalRAG:

    def __init__(self):

        # Embeddings
        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL
        )

        # Load existing Chroma database
        print("Loading existing Chroma vector store...")

        self.vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=self.embeddings
        )

        # Retriever
        self.retriever = (
            self.vectorstore.as_retriever(
                search_kwargs={
                    "k": TOP_K
                }
            )
        )

        # Local LLM
        self.llm = ChatOllama(
            model=LLM_MODEL,
            temperature=0
        )

        # Explicit conversation history
        self.history = []

    # --------------------------------------------------
    # Ask a question
    # --------------------------------------------------

    def ask(self, query):

        # Retrieve documents using the current question
        documents = self.retriever.invoke(query)

        # Combine retrieved context
        context = "\n\n".join(
            doc.page_content
            for doc in documents
        )

        # Convert history into readable text
        history_text = "\n".join(
            f"{role}: {message}"
            for role, message in self.history
        )

        # Prompt
        prompt = f"""
You are answering a question in a conversation.

Use the conversation history and the provided context
to understand the user's question.

Answer using only information supported by the context.

If the answer cannot be found in the context,
say that you don't know.

Conversation history:
{history_text}

Context:
{context}

Current question:
{query}
"""

        # Generate answer
        response = self.llm.invoke(prompt)

        answer = response.content

        # Store this turn in history
        self.history.append(
            ("User", query)
        )

        self.history.append(
            ("Assistant", answer)
        )

        return {
            "answer": answer,
            "sources": documents
        }
    # --------------------------------------------------
    # Show conversation history
    # --------------------------------------------------

    def show_history(self):

        print("\nConversation History:")

        if not self.history:
            print("No conversation history.")
            return

        for role, message in self.history:

            print(f"\n{role}:")
            print(message)

    # --------------------------------------------------
    # Set conversation history
    # --------------------------------------------------

    def set_history(self, history):

        self.history = history
# --------------------------------------------------
# Controlled test history
# --------------------------------------------------

RELEVANT_HISTORY = [
    (
        "User",
        "Tell me about Dunkirk."
    ),
    (
        "Assistant",
        "Dunkirk is a 2017 war film directed by Christopher Nolan."
    )
]


# --------------------------------------------------
# Test Conversational RAG
# --------------------------------------------------

if __name__ == "__main__":

    rag = ConversationalRAG()

    while True:

        query = input("\nYou: ")

        if query.lower() == "exit":
            break

        if query.lower() == "history":
            rag.show_history()
            continue

        if query.lower() == "clear":
            rag.set_history([])
            print("\nConversation history cleared.")
            continue
        if query.lower() == "relevant":
            rag.set_history(RELEVANT_HISTORY)
            print("\nRelevant history loaded.")
            continue

        result = rag.ask(query)

        print(
            "\nAssistant:",
            result["answer"]
        )

        print(
            f"\nSources used ({len(result['sources'])}):"
        )

        for i, source in enumerate(
            result["sources"]
        ):

            print(
                f"\n[{i + 1}] "
                f"{source.metadata.get('source', 'Unknown')}"
            )

            print(
                source.page_content[:300]
                + "..."
            )