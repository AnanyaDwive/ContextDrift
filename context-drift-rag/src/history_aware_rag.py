"""
history_aware_rag.py

PHASE 5 — History-Aware RAG

Yeh module existing ConversationalRAG (phase3_conversational_rag.py) ko
EXTEND karta hai — ek naya independent RAG stack nahi banata. Same
Chroma vectorstore, same embeddings, same LLM reuse hote hain.

FARK sirf itna hai `ask()` method mein:

Naive ConversationalRAG:
    retrieval sirf current_question se hoti hai
    history sirf LLM prompt mein jaati hai (retrieval mein use nahi hoti)

History-Aware RAG:
    1. history_analyzer.analyze_history() history ko classify karta hai
    2. build_retrieval_query() ek behtar query banata hai
       (current_question + useful history)
    3. Yeh naya query retriever ko diya jaata hai (raw query nahi)
    4. LLM ko sirf cleaned_context diya jaata hai, poori raw history nahi
       (taaki contradictory/misleading turns LLM ko confuse na karein)

Run (standalone test):
    python src/history_aware_rag.py
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from phase3_conversational_rag import ConversationalRAG
from history_analyzer import analyze_history, build_retrieval_query


class HistoryAwareRAG(ConversationalRAG):

    def ask(self, query):
        # --------------------------------------------------
        # Step 1: History ko analyze karo
        # --------------------------------------------------
        analysis = analyze_history(self.llm, self.history, query)

        # --------------------------------------------------
        # Step 2: Behtar retrieval query banao
        # --------------------------------------------------
        retrieval_query = build_retrieval_query(analysis, query)

        # --------------------------------------------------
        # Step 3: Naye query se retrieval karo (raw query se NAHI)
        # --------------------------------------------------
        documents = self.retriever.invoke(retrieval_query)

        context = "\n\n".join(
            doc.page_content
            for doc in documents
        )

        # --------------------------------------------------
        # Step 4: LLM ko sirf CLEANED context do, poori raw
        # history nahi (contradictory/misleading turns filter ho
        # chuke hain)
        # --------------------------------------------------
        cleaned_context = analysis.get("cleaned_context", "")

        prompt = f"""
Answer the question using only the provided context.

If the answer cannot be found in the context,
say that you don't know.

Relevant background from earlier in the conversation (already filtered
for usefulness; may be empty if nothing was useful):
{cleaned_context if cleaned_context else "(none)"}

Context:
{context}

Current question:
{query}
"""

        response = self.llm.invoke(prompt)
        answer = response.content

        # --------------------------------------------------
        # Step 5: History update karo (same tarah jaise naive RAG)
        # --------------------------------------------------
        self.history.append(("User", query))
        self.history.append(("Assistant", answer))

        return {
            "answer": answer,
            "sources": documents,
            "retrieval_query": retrieval_query,
            "history_analysis": analysis,
        }


# --------------------------------------------------
# Standalone test
# --------------------------------------------------

if __name__ == "__main__":

    rag = HistoryAwareRAG()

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

        result = rag.ask(query)

        print("\nAssistant:", result["answer"])
        print(f"\nRetrieval query used: {result['retrieval_query']}")
        print(f"\nHistory analysis: {result['history_analysis']}")

        print(f"\nSources used ({len(result['sources'])}):")
        for i, source in enumerate(result["sources"]):
            print(f"\n[{i + 1}] {source.metadata.get('source', 'Unknown')}")
            print(source.page_content[:300] + "...")