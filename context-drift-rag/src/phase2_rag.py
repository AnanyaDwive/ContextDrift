import os

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DOCS_DIR = "data/documents"
PERSIST_DIR = "data/chroma_db"

LLM_MODEL = "llama3.2"
EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4


# --------------------------------------------------
# Build Vector Store
# --------------------------------------------------

def build_vectorstore():

    print(f"Loading documents from {DOCS_DIR}/ ...")

    loader = DirectoryLoader(
        DOCS_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8"
        }
    )

    docs = loader.load()

    print(f"Loaded {len(docs)} documents.")

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    print(f"Split into {len(chunks)} chunks.")

    # Create embeddings
    print(
        f"Creating embeddings using {EMBEDDING_MODEL}..."
    )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    # Create Chroma database
    print("Creating Chroma vector store...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )

    print(
        f"Vector store created with "
        f"{vectorstore._collection.count()} vectors."
    )

    return vectorstore


# --------------------------------------------------
# Standard RAG
# --------------------------------------------------

class StandardRAG:

    def __init__(self):

        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL
        )

        # Build database if it doesn't exist
        if (
            not os.path.exists(PERSIST_DIR)
            or not os.listdir(PERSIST_DIR)
        ):

            print(
                "No existing vector store found."
            )

            self.vectorstore = build_vectorstore()

        else:

            print(
                "Existing Chroma vector store found."
            )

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


    # --------------------------------------------------
    # Ask Question
    # --------------------------------------------------

    def ask(self, query):

        # Retrieve relevant documents
        documents = self.retriever.invoke(query)

        # Combine retrieved context
        context = "\n\n".join(
            doc.page_content
            for doc in documents
        )

        # Prompt
        prompt = f"""
Answer the question using only the provided context.

If the answer cannot be found in the context,
say that you don't know.

Context:
{context}

Question:
{query}
"""

        # Generate answer
        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "sources": documents
        }


# --------------------------------------------------
# Test Standard RAG
# --------------------------------------------------

if __name__ == "__main__":

    rag = StandardRAG()

    while True:

        query = input("\nYou: ")

        if query.lower() == "exit":
            break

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