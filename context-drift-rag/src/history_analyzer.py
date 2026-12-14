"""
history_analyzer.py

PHASE 5 — History Analyzer

Yeh module Conversational RAG ke naive approach (jo poori history seedha
LLM ko de deta hai) ko upgrade karta hai. Isका kaam hai:

1. Conversation history ke har turn (User+Assistant pair) ko classify
   karna: relevant / irrelevant / contradictory / misleading / unnecessary
2. Sirf useful turns se ek "cleaned_context" banana
3. Current question + useful history ko milakar ek behtar
   "reformulated_query" banana, jo retrieval ke liye use hoga

DESIGN CHOICE — single LLM call:
Teeno cheezein (classification, cleaned_context, reformulated_query) EK
hi LLM call mein maangi jaati hain, do ya teen alag calls ki jagah.
Isliye kyunki local Ollama models (llama3.2) slow ho sakte hain — har
extra LLM call latency badhata hai. Yeh undergraduate project ke liye
practical trade-off hai.

FALLBACK BEHAVIOUR:
Agar LLM ka output valid JSON mein parse nahi hota (jo local models ke
saath kabhi kabhi hota hai), to hum crash nahi karte. Iske bajaye:
    - Har turn ko "unknown" label diya jaata hai
    - cleaned_context = poori history (safe default, naive RAG jaisa)
    - reformulated_query = current_question (koi reformulation nahi)
    - raw_analysis_success = False (evaluation isse track kar sakta hai)

Yeh isliye zaroori hai kyunki hum kabhi bhi silently galat result nahi
dena chahte — agar analysis fail hui, to hum clearly flag karte hain.
"""

import json
import re


# --------------------------------------------------
# History format conversion
# --------------------------------------------------

def group_history_into_turns(history):
    """
    Existing ConversationalRAG apni history is form mein store karta hai:
        [("User", "..."), ("Assistant", "..."), ("User", "..."), ...]

    Yeh function isse (user_message, assistant_message) pairs mein group
    karta hai, taaki classify karna aasan ho.
    """
    turns = []
    i = 0
    while i < len(history) - 1:
        role1, msg1 = history[i]
        role2, msg2 = history[i + 1]

        if role1 == "User" and role2 == "Assistant":
            turns.append((msg1, msg2))
            i += 2
        else:
            # Agar order expected format mein nahi hai, ek step aage badho
            # taaki infinite loop na ho
            i += 1

    return turns


# --------------------------------------------------
# Prompt construction
# --------------------------------------------------

ANALYSIS_PROMPT_TEMPLATE = """You are analyzing a conversation history to help a retrieval system.

The user is now asking a NEW question. Some earlier turns in the conversation
may be genuinely useful for understanding this new question, while others may
be irrelevant, contradictory, or misleading.

Conversation history (numbered turns):
{numbered_turns}

New question: "{current_question}"

For EACH numbered turn, classify it as exactly one of:
- "relevant": genuinely helps understand or answer the new question
- "irrelevant": unrelated topic, no bearing on the new question
- "contradictory": conflicts with facts needed to answer correctly
- "misleading": on a related topic but could lead to a wrong answer
- "unnecessary": related but not needed for this specific question

Then write:
- "cleaned_context": one or two sentences combining ONLY the useful (relevant)
  information from the history that helps answer the new question. Leave this
  empty ("") if no turns are relevant.
- "reformulated_query": a single self-contained search query that combines the
  new question with any useful context, so it can be used for document
  retrieval without needing the conversation history. If no history is useful,
  this should just be the new question itself, possibly cleaned up.

Respond with ONLY valid JSON in exactly this shape, and nothing else:

{{
  "turns": [
    {{"turn_index": 0, "label": "relevant", "reason": "short reason"}},
    {{"turn_index": 1, "label": "irrelevant", "reason": "short reason"}}
  ],
  "cleaned_context": "...",
  "reformulated_query": "..."
}}
"""


def build_analysis_prompt(turns, current_question):
    if not turns:
        numbered_turns = "(no prior conversation history)"
    else:
        lines = []
        for idx, (user_msg, assistant_msg) in enumerate(turns):
            lines.append(
                f"Turn {idx}:\n  User: {user_msg}\n  Assistant: {assistant_msg}"
            )
        numbered_turns = "\n\n".join(lines)

    return ANALYSIS_PROMPT_TEMPLATE.format(
        numbered_turns=numbered_turns,
        current_question=current_question,
    )


# --------------------------------------------------
# Robust JSON parsing
# --------------------------------------------------

def extract_json_object(text: str):
    """
    LLM kabhi kabhi JSON ko ```json ... ``` code fences mein wrap kar deta
    hai, ya aage-peeche extra text daal deta hai. Yeh function sabse pehla
    valid-looking {...} block dhundh kar parse karne ki koshish karta hai.

    Return karta hai ek dict, ya None agar parsing fail ho jaye.
    """
    # Code fences hatao agar hain
    cleaned = re.sub(r"```json|```", "", text).strip()

    # Pehla '{' se lekar last '}' tak ka substring nikalo
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end < start:
        return None

    json_candidate = cleaned[start:end + 1]

    try:
        return json.loads(json_candidate)
    except json.JSONDecodeError:
        return None


# --------------------------------------------------
# Fallback builder
# --------------------------------------------------

def build_fallback_analysis(turns, current_question):
    """
    Safe default jab LLM analysis fail ho jaye.
    Poori history ko "unknown" label dete hain aur cleaned_context mein
    poori history daal dete hain (naive behaviour, kam se kam data loss
    nahi hota) — aur reformulated_query current_question hi rehta hai.
    """
    fallback_turns = [
        {
            "turn_index": idx,
            "label": "unknown",
            "reason": "LLM analysis failed to parse; defaulting to unknown.",
        }
        for idx in range(len(turns))
    ]

    combined_history_text = " ".join(
        f"{u} {a}" for u, a in turns
    ).strip()

    return {
        "turns": fallback_turns,
        "cleaned_context": combined_history_text,
        "reformulated_query": current_question,
        "raw_analysis_success": False,
    }


# --------------------------------------------------
# Main entry point
# --------------------------------------------------

def analyze_history(llm, history, current_question):
    """
    llm: koi bhi object jispar .invoke(prompt) call karne se
         .content mein text milta ho (jaise LangChain ka ChatOllama).
    history: [("User", "..."), ("Assistant", "..."), ...] format
    current_question: user ka naya sawaal (string)

    Return karta hai ek dict:
    {
        "turns": [{"turn_index", "label", "reason"}, ...],
        "cleaned_context": "...",
        "reformulated_query": "...",
        "raw_analysis_success": True/False
    }
    """
    turns = group_history_into_turns(history)

    # Agar history hi khaali hai, LLM call karne ki zaroorat nahi
    if not turns:
        return {
            "turns": [],
            "cleaned_context": "",
            "reformulated_query": current_question,
            "raw_analysis_success": True,
        }

    prompt = build_analysis_prompt(turns, current_question)

    try:
        response = llm.invoke(prompt)
        raw_text = response.content
    except Exception as e:
        # LLM call hi fail ho gayi (jaise Ollama server down)
        fallback = build_fallback_analysis(turns, current_question)
        fallback["error"] = f"LLM call failed: {e}"
        return fallback

    parsed = extract_json_object(raw_text)

    if parsed is None:
        fallback = build_fallback_analysis(turns, current_question)
        fallback["error"] = "Could not parse LLM output as JSON."
        fallback["raw_llm_output"] = raw_text
        return fallback

    # Basic validation — expected keys check karo
    if "turns" not in parsed or "reformulated_query" not in parsed:
        fallback = build_fallback_analysis(turns, current_question)
        fallback["error"] = "LLM JSON missing expected keys."
        fallback["raw_llm_output"] = raw_text
        return fallback

    # --------------------------------------------------
    # IMPORTANT: LLM kabhi kabhi "turns" mein fake/extra entries bana
    # deta hai jo actual history mein exist hi nahi karte (jaise agar
    # history mein sirf 1 turn hai, LLM 5 turns "invent" kar sakta hai
    # — yeh khud ek hallucination hai jo prompt ke label-list se confuse
    # hoke hota hai). Isliye hum sirf VALID turn_index (0 se len(turns)-1
    # tak) rakhte hain aur baaki discard karte hain.
    # --------------------------------------------------
    valid_turns = []
    seen_indices = set()
    had_invalid_entries = False

    for turn_info in parsed.get("turns", []):
        idx = turn_info.get("turn_index")

        if not isinstance(idx, int) or idx < 0 or idx >= len(turns):
            had_invalid_entries = True
            continue

        if idx in seen_indices:
            had_invalid_entries = True
            continue

        seen_indices.add(idx)
        valid_turns.append(turn_info)

    # Agar kisi real turn ko LLM ne classify hi nahi kiya, use "unknown"
    # se fill karo taaki har real turn ka ek label zaroor ho
    for idx in range(len(turns)):
        if idx not in seen_indices:
            valid_turns.append({
                "turn_index": idx,
                "label": "unknown",
                "reason": "LLM did not classify this turn.",
            })
            had_invalid_entries = True

    valid_turns.sort(key=lambda t: t["turn_index"])

    parsed["turns"] = valid_turns
    parsed["cleaned_context"] = parsed.get("cleaned_context", "")
    parsed["raw_analysis_success"] = True
    parsed["had_hallucinated_or_missing_turns"] = had_invalid_entries

    return parsed


# --------------------------------------------------
# Retrieval query builder
# --------------------------------------------------

def build_retrieval_query(analysis: dict, current_question: str) -> str:
    """
    analysis: analyze_history() ka output
    current_question: original sawaal

    DESIGN NOTE — "irrelevant" vs "contradictory" ko alag treat karna
    zaroori hai:

    - "irrelevant" turns: topic hi galat hai (jaise Sesame Street history
      jab sawaal Dunkirk ke baare mein hai). Inka koi bhi signal retrieval
      query mein NAHI jaana chahiye.

    - "contradictory" turns: TOPIC sahi hai (jaise Dunkirk), sirf FACT
      galat hai. Topic-level signal (jaise "Dunkirk" naam) retrieval ke
      liye useful ho sakta hai, bhale hi galat fact ko LLM tak "truth"
      ki tarah nahi bhejna chahiye (woh cleaned_context khaali rakh kar
      already handle ho raha hai).

    Isliye: reformulated_query par sirf tab bharosa karte hain jab kam se
    kam ek turn "relevant" ya "contradictory" label hua ho (dono cases
    mein topic-level info trustworthy hai). Agar SAARE turns "irrelevant"
    /"misleading"/"unnecessary"/"unknown" hain, to reformulated_query
    ignore karke raw current_question use karte hain — kyunki us case
    mein koi bhi turn ka topic bhi untrustworthy hai.

    LIMITATION (research report mein likhne layak): dono checks combine
    karne ke bawajood, agar analyzer khud "contradictory" ka galat label
    de de (jaise genuinely irrelevant turn ko "contradictory" bol de),
    to yeh heuristic usse nahi pakad payegi. Yeh "History Analyzer ki
    apni error rate" ek zaroori evaluation metric banata hai.
    """
    turns = analysis.get("turns", [])
    cleaned_context = analysis.get("cleaned_context", "").strip()
    reformulated = analysis.get("reformulated_query", "").strip()

    has_contradictory_turn = any(t.get("label") == "contradictory" for t in turns)
    has_consistent_relevant_turn = any(
        t.get("label") == "relevant" for t in turns
    ) and bool(cleaned_context)

    trust_reformulation = has_contradictory_turn or has_consistent_relevant_turn

    if not trust_reformulation:
        return current_question

    if reformulated:
        return reformulated

    return current_question