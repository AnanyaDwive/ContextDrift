"""
app.py

PHASE 7 — Streamlit Frontend (v2: colorful, tab-based)

Yeh frontend seedha existing backend functions ko call karta hai
(src/experiment_runner.py ke build_systems() aur run_experiment()) —
koi mock/fake data nahi hai.

4 tabs (top par, sidebar radio ke bajaye):
    1. Chat / Experiment
    2. Comparison
    3. Evaluation Dashboard
    4. About / Research

Run:
    streamlit run frontend/app.py
"""

import sys
import os
import json

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import streamlit as st
import pandas as pd
import plotly.express as px

from experiment_runner import build_systems, run_experiment, ALL_SYSTEMS


DATASET_PATH = "data/controlled_history.json"
RESULTS_JSON_PATH = "results/experiment_results.json"
SUMMARY_CSV_PATH = "results/evaluation_summary.csv"

SYSTEM_LABELS = {
    "baseline_llm": "Baseline LLM",
    "standard_rag": "Standard RAG",
    "conversational_rag": "Conversational RAG",
    "history_aware_rag": "History-Aware RAG",
}

SYSTEM_ICONS = {
    "baseline_llm": "🧠",
    "standard_rag": "📚",
    "conversational_rag": "💬",
    "history_aware_rag": "🛡️",
}

SYSTEM_COLORS = {
    "baseline_llm": "#6366F1",       # indigo
    "standard_rag": "#8B5CF6",       # violet
    "conversational_rag": "#F59E0B",  # amber
    "history_aware_rag": "#10B981",   # emerald
}

HISTORY_TYPE_LABELS = {
    "none": "No history",
    "relevant": "Relevant",
    "irrelevant": "Irrelevant",
    "contradictory": "Contradictory",
    "misleading": "Misleading",
    "very_long": "Very long",
}

HISTORY_TYPE_ICONS = {
    "none": "⚪",
    "relevant": "🟢",
    "irrelevant": "🔴",
    "contradictory": "🟡",
    "misleading": "🟠",
    "very_long": "🔵",
}

TURN_LABEL_ICONS = {
    "relevant": "🟢",
    "contradictory": "🟡",
    "irrelevant": "🔴",
    "misleading": "🟠",
    "unnecessary": "⚪",
    "unknown": "⚫",
}


# --------------------------------------------------
# Custom CSS — colorful polish
# --------------------------------------------------

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(120deg, #6366F1 0%, #8B5CF6 50%, #EC4899 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.5rem;
}
.hero-banner h1 {
    color: white !important;
    margin: 0;
    font-size: 2rem;
}
.hero-banner p {
    color: #E9E9FF;
    margin-top: 0.4rem;
    margin-bottom: 0;
}
.system-badge {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.9rem;
    color: white;
    margin-bottom: 0.6rem;
}
.result-card {
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 1.2rem;
    margin-top: 0.5rem;
}
.history-badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 999px;
    background: #EEF2FF;
    color: #4338CA;
    font-size: 0.85rem;
    font-weight: 600;
}
</style>
"""


# --------------------------------------------------
# Cached resources
# --------------------------------------------------

@st.cache_resource
def get_systems():
    return build_systems()


@st.cache_data
def load_dataset():
    if not os.path.exists(DATASET_PATH):
        return []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_summary_csv():
    if not os.path.exists(SUMMARY_CSV_PATH):
        return None
    return pd.read_csv(SUMMARY_CSV_PATH)


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def format_history_for_editing(history_turns):
    return "\n".join(f"{t['role']}: {t['message']}" for t in history_turns)


def parse_history_text(text):
    history = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        role, message = line.split(":", 1)
        role = role.strip().lower()
        if role not in ("user", "assistant"):
            continue
        history.append({"role": "User" if role == "user" else "Assistant", "message": message.strip()})
    return history


def build_custom_example(current_question, history_turns, history_type, expected_answer=""):
    return {
        "experiment_id": "custom",
        "current_question": current_question,
        "history": history_turns,
        "history_type": history_type,
        "expected_answer": expected_answer or "(not provided)",
        "is_synthetic_history": False,
        "gold_passage_file": None,
    }


def system_badge(system_type):
    color = SYSTEM_COLORS[system_type]
    icon = SYSTEM_ICONS[system_type]
    label = SYSTEM_LABELS[system_type]
    st.markdown(
        f'<span class="system-badge" style="background:{color};">{icon} {label}</span>',
        unsafe_allow_html=True,
    )


def render_result(result, system_type):
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    system_badge(system_type)

    if not result["success"]:
        st.error(f"Error: {result['error']}")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    st.markdown(f"**Answer:** {result['answer']}")

    col1, col2 = st.columns(2)
    col1.metric("⏱️ Latency", f"{result['latency_seconds']}s")
    col2.metric("📄 Sources", len(result["retrieved_documents"]))

    if result.get("retrieval_query"):
        st.caption(f"🔍 Retrieval query: `{result['retrieval_query']}`")

    if result.get("history_analysis"):
        analysis = result["history_analysis"]
        with st.expander("🔬 History Analysis (kept vs filtered)"):
            turns = analysis.get("turns", [])
            if turns:
                for t in turns:
                    icon = TURN_LABEL_ICONS.get(t.get("label"), "⚪")
                    st.write(f"{icon} Turn {t['turn_index']}: **{t.get('label')}** — {t.get('reason', '')}")
            else:
                st.write("(no prior history to analyze)")
            st.write("**Cleaned context:**", analysis.get("cleaned_context") or "*(none)*")
            if analysis.get("had_hallucinated_or_missing_turns"):
                st.warning("⚠️ Analyzer's classification needed correction this run.")

    if result["retrieved_documents"]:
        with st.expander(f"📚 Retrieved documents ({len(result['retrieved_documents'])})"):
            for i, doc in enumerate(result["retrieved_documents"]):
                st.markdown(f"**[{i+1}] {os.path.basename(doc['source'])}**")
                st.caption(doc["content_preview"])

    st.markdown("</div>", unsafe_allow_html=True)


def example_picker(dataset, key_prefix, history_type):
    if history_type == "none":
        return None
    matching = [ex for ex in dataset if ex["history_type"] == history_type]
    if not matching:
        st.info("Is category ka koi example dataset mein nahi mila.")
        return None
    labels = [f"{ex['experiment_id']} — {ex['current_question'][:50]}" for ex in matching]
    choice = st.selectbox(
        "📂 Load a real example (optional):",
        ["(none — write your own)"] + labels,
        key=f"{key_prefix}_picker",
    )
    if choice == "(none — write your own)":
        return None
    return matching[labels.index(choice)]


# --------------------------------------------------
# Page setup
# --------------------------------------------------

st.set_page_config(page_title="Context Drift in RAG", layout="wide", page_icon="🧭")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🧭 Conversational Context Drift in RAG</h1>
        <p>A Systematic Study and Mitigation of Conversational Context Drift in RAG Systems</p>
    </div>
    """,
    unsafe_allow_html=True,
)

dataset = load_dataset()

with st.sidebar:
    st.markdown("### 📊 Quick Stats")
    st.metric("Dataset size", len(dataset))
    st.metric("Systems", len(ALL_SYSTEMS))
    st.markdown("---")
    st.markdown("**Systems in this study:**")
    for s in ALL_SYSTEMS:
        st.markdown(
            f'<span class="system-badge" style="background:{SYSTEM_COLORS[s]};">{SYSTEM_ICONS[s]} {SYSTEM_LABELS[s]}</span>',
            unsafe_allow_html=True,
        )

tab1, tab2, tab3, tab4 = st.tabs([
    "🧪  Chat / Experiment",
    "⚖️  Comparison",
    "📊  Evaluation Dashboard",
    "📖  About / Research",
])


# --------------------------------------------------
# TAB 1: Chat / Experiment
# --------------------------------------------------

with tab1:
    st.subheader("Test a single system")
    st.caption("Pick a system, choose a history type, and generate a real answer from the backend.")

    col_a, col_b = st.columns(2)
    with col_a:
        system_type = st.selectbox(
            "System", ALL_SYSTEMS,
            format_func=lambda s: f"{SYSTEM_ICONS[s]} {SYSTEM_LABELS[s]}",
            key="chat_system",
        )
    with col_b:
        history_type = st.selectbox(
            "History type", list(HISTORY_TYPE_LABELS.keys()),
            format_func=lambda h: f"{HISTORY_TYPE_ICONS[h]} {HISTORY_TYPE_LABELS[h]}",
            key="chat_history_type",
        )

    example = example_picker(dataset, "chat", history_type)

    default_history = format_history_for_editing(example["history"]) if example else ""
    default_question = example["current_question"] if example else ""
    default_expected = example.get("expected_answer", "") if example else ""

    history_text = st.text_area(
        "Conversation history (format: 'User: ...' / 'Assistant: ...' per line)",
        value=default_history, height=150, key="chat_history_text",
        disabled=(history_type == "none"),
    )
    question = st.text_input("Current question", value=default_question, key="chat_question")

    if default_expected:
        st.markdown(f'<span class="history-badge">Reference: {default_expected}</span>', unsafe_allow_html=True)

    st.write("")
    if st.button("✨ Generate Answer", type="primary"):
        if not question.strip():
            st.warning("Pehle koi question likho.")
        else:
            history_turns = parse_history_text(history_text) if history_type != "none" else []
            ex = build_custom_example(question, history_turns, history_type, default_expected)
            with st.spinner(f"Running {SYSTEM_LABELS[system_type]}..."):
                systems = get_systems()
                result = run_experiment(ex, system_type, systems)
            render_result(result, system_type)


# --------------------------------------------------
# TAB 2: Comparison
# --------------------------------------------------

with tab2:
    st.subheader("Compare all 4 systems side by side")
    st.caption("Run the SAME question + history through all systems at once.")

    history_type = st.selectbox(
        "History type", list(HISTORY_TYPE_LABELS.keys()),
        format_func=lambda h: f"{HISTORY_TYPE_ICONS[h]} {HISTORY_TYPE_LABELS[h]}",
        key="cmp_history_type",
    )
    example = example_picker(dataset, "cmp", history_type)

    default_history = format_history_for_editing(example["history"]) if example else ""
    default_question = example["current_question"] if example else ""
    default_expected = example.get("expected_answer", "") if example else ""

    history_text = st.text_area(
        "Conversation history", value=default_history, height=150,
        key="cmp_history_text", disabled=(history_type == "none"),
    )
    question = st.text_input("Current question", value=default_question, key="cmp_question")

    if default_expected:
        st.markdown(f'<span class="history-badge">Reference: {default_expected}</span>', unsafe_allow_html=True)

    st.write("")
    if st.button("⚖️ Compare All Systems", type="primary"):
        if not question.strip():
            st.warning("Pehle koi question likho.")
        else:
            history_turns = parse_history_text(history_text) if history_type != "none" else []
            ex = build_custom_example(question, history_turns, history_type, default_expected)
            systems = get_systems()
            cols = st.columns(4)
            for col, system_type in zip(cols, ALL_SYSTEMS):
                with col:
                    with st.spinner("Running..."):
                        result = run_experiment(ex, system_type, systems)
                    render_result(result, system_type)


# --------------------------------------------------
# TAB 3: Evaluation Dashboard
# --------------------------------------------------

with tab3:
    st.subheader("Evaluation Dashboard")
    st.caption("Metrics computed from results/experiment_results.json via src/evaluation.py")

    summary_df = load_summary_csv()

    if summary_df is None:
        st.warning(
            "No evaluation results found yet. Run:\n\n"
            "```\npython src/experiment_runner.py\npython src/evaluation.py\n```"
        )
    else:
        st.info(
            "⚠️ 'accuracy' below uses an automatic approximate heuristic "
            "(substring/token overlap), not a semantic judge. Cross-check with "
            "results/manual_labeling_template.csv for a more reliable read."
        )

        metric_choice = st.selectbox(
            "Metric to visualize",
            ["accuracy", "context_drift_rate", "abstention_rate", "retrieval_hit_rate", "avg_latency_seconds"],
            format_func=lambda m: m.replace("_", " ").title(),
        )

        pivot = summary_df.pivot(index="history_type", columns="system", values=metric_choice)
        pivot = pivot.rename(columns=SYSTEM_LABELS)

        st.markdown(f"#### {metric_choice.replace('_', ' ').title()}")
        gradient_cmap = "RdYlGn_r" if metric_choice in ("context_drift_rate", "avg_latency_seconds") else "RdYlGn"
        st.dataframe(pivot.style.format("{:.3f}").background_gradient(cmap=gradient_cmap), use_container_width=True)

        chart_df = summary_df.copy()
        chart_df["system_label"] = chart_df["system"].map(SYSTEM_LABELS)
        fig = px.bar(
            chart_df, x="history_type", y=metric_choice, color="system_label",
            barmode="group", title=f"{metric_choice.replace('_', ' ').title()} by History Type",
            color_discrete_map={SYSTEM_LABELS[k]: v for k, v in SYSTEM_COLORS.items()},
        )
        fig.update_layout(legend_title_text="System")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("📋 Raw summary table (all metrics)"):
            display_df = summary_df.copy()
            display_df["system"] = display_df["system"].map(SYSTEM_LABELS)
            st.dataframe(display_df, use_container_width=True)


# --------------------------------------------------
# TAB 4: About / Research
# --------------------------------------------------

with tab4:
    st.subheader("About This Research")

    st.markdown("""
**Problem:** Conversational history can introduce irrelevant, misleading, or
contradictory information that may influence retrieval and generation in RAG
systems. As conversations grow longer, this "context drift" can degrade
answer quality in ways not obvious from single-turn evaluation.

**Research goal:** Study how five kinds of conversational history —
relevant, irrelevant, contradictory, misleading, and very long — affect RAG
behaviour, and evaluate whether a History-Aware RAG approach mitigates
context drift compared to naive approaches. We do **not** claim this
"solves" hallucination — only that we empirically evaluate the effect.
""")

    st.markdown("#### Architecture")
    arch_cols = st.columns(4)
    arch_steps = [
        ("🧠 Baseline LLM", "Query → LLM → Answer"),
        ("📚 Standard RAG", "Query → Retriever → Docs → LLM → Answer"),
        ("💬 Conversational RAG", "Query + raw History → LLM (retrieval uses raw query only)"),
        ("🛡️ History-Aware RAG", "Query + History → Analyzer → cleaned query → Retriever → LLM"),
    ]
    for col, (title, desc) in zip(arch_cols, arch_steps):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)

    st.markdown("""
#### Dataset
30 controlled examples derived from real TopiOCQA conversations, 6 per
history category, built deterministically (`src/build_controlled_dataset.py`).

#### Known Limitations
- Small sample size (n=6/category) — differences are directional, not statistically confirmed.
- The History Analyzer is itself LLM-based and occasionally misclassifies turns.
- History-Aware RAG has a real latency cost (~1.5–3x slower) from the extra analysis call.
- Automatic correctness checking uses substring/token overlap, not semantic equivalence.
""")