"""Gradio dashboard for the RAG Evaluation project.

Three tabs:
  1. Chat      — interactive Q&A with source context panel
  2. Retrieval — MRR / nDCG / coverage evaluation with per-category bar chart
  3. Answers   — LLM-as-judge evaluation with per-category bar chart

Run from the rag-evaluation/ directory:
    python app.py
"""

from collections import defaultdict
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=True)

import config  # noqa: E402

# ---------------------------------------------------------------------------
# Color thresholds
# ---------------------------------------------------------------------------
MRR_GREEN, MRR_AMBER = 0.9, 0.75
NDCG_GREEN, NDCG_AMBER = 0.9, 0.75
COVERAGE_GREEN, COVERAGE_AMBER = 90.0, 75.0
ANSWER_GREEN, ANSWER_AMBER = 4.5, 4.0


def _color(value: float, green: float, amber: float) -> str:
    if value >= green:
        return "#28a745"
    if value >= amber:
        return "#fd7e14"
    return "#dc3545"


def _metric_card(label: str, value: str, color: str) -> str:
    return f"""
    <div style="margin:8px 0;padding:14px 18px;background:#f8f9fa;border-radius:8px;
                border-left:5px solid {color};">
        <div style="font-size:13px;color:#666;margin-bottom:4px;">{label}</div>
        <div style="font-size:26px;font-weight:700;color:{color};">{value}</div>
    </div>"""


def _done_banner(n: int) -> str:
    return f"""<div style="margin-top:16px;padding:10px;background:#d4edda;border-radius:6px;
                    text-align:center;border:1px solid #c3e6cb;">
        <span style="font-size:14px;color:#155724;font-weight:bold;">
            ✓ Evaluation complete — {n} questions
        </span></div>"""


# ---------------------------------------------------------------------------
# Chat tab
# ---------------------------------------------------------------------------

def _format_context(docs) -> str:
    if not docs:
        return "*No context retrieved.*"
    lines = ["## Retrieved Context\n"]
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", doc.metadata.get("doc_type", "unknown"))
        name = Path(src).name if "/" in str(src) else str(src)
        lines.append(f"**[{i}] {name}**\n\n{doc.page_content}\n\n---\n")
    return "\n".join(lines)


def chat_submit(message: str, history: list[dict]):
    """Add the user message to history, clear the input box."""
    return "", history + [{"role": "user", "content": message}]


def chat_respond(history: list[dict]):
    """Generate the RAG answer and update history + context panel."""
    from rag.answer import answer_question

    if not history:
        return history, "*Ask a question to see retrieved context.*"

    last = history[-1]
    if last["role"] != "user":
        return history, "*Ask a question to see retrieved context.*"

    question = last["content"]
    prior = history[:-1]
    answer, docs = answer_question(question, prior)
    history = history + [{"role": "assistant", "content": answer}]
    return history, _format_context(docs)


# ---------------------------------------------------------------------------
# Retrieval evaluation tab
# ---------------------------------------------------------------------------

def run_retrieval_eval(progress=gr.Progress()):
    from evaluation.evaluate import evaluate_all_retrieval, save_report
    from evaluation.test import load_tests

    tests = load_tests()
    rows, totals, cat_mrr = [], defaultdict(float), defaultdict(list)
    count = 0

    for test, result, prog in evaluate_all_retrieval(tests):
        count += 1
        totals["mrr"] += result.mrr
        totals["ndcg"] += result.ndcg
        totals["coverage"] += result.coverage
        cat_mrr[test.category].append(result.mrr)
        rows.append({
            "question": test.question,
            "category": test.category,
            "mrr": result.mrr,
            "ndcg": result.ndcg,
            "coverage": result.coverage,
            "keywords_found": result.keywords_found,
            "total_keywords": result.total_keywords,
        })
        progress(prog, desc=f"Evaluating question {count}/{len(tests)}…")

    agg = {k: v / count for k, v in totals.items()}
    report_path = save_report("retrieval", rows, agg)

    html = (
        _metric_card("Mean Reciprocal Rank (MRR)", f"{agg['mrr']:.4f}",
                     _color(agg["mrr"], MRR_GREEN, MRR_AMBER))
        + _metric_card("Normalized DCG (nDCG)", f"{agg['ndcg']:.4f}",
                       _color(agg["ndcg"], NDCG_GREEN, NDCG_AMBER))
        + _metric_card("Keyword Coverage", f"{agg['coverage']:.1f}%",
                       _color(agg["coverage"], COVERAGE_GREEN, COVERAGE_AMBER))
        + _done_banner(count)
        + f"<div style='margin-top:8px;font-size:12px;color:#888;'>Report → {report_path}</div>"
    )

    chart_df = pd.DataFrame([
        {"Category": cat, "Average MRR": sum(scores) / len(scores)}
        for cat, scores in sorted(cat_mrr.items())
    ])
    return html, chart_df


# ---------------------------------------------------------------------------
# Answer evaluation tab
# ---------------------------------------------------------------------------

def run_answer_eval(progress=gr.Progress()):
    from evaluation.evaluate import evaluate_all_answers, save_report
    from evaluation.test import load_tests

    tests = load_tests()
    rows, totals, cat_acc = [], defaultdict(float), defaultdict(list)
    count = 0

    for test, result, generated, prog in evaluate_all_answers(tests):
        count += 1
        totals["accuracy"] += result.accuracy
        totals["completeness"] += result.completeness
        totals["relevance"] += result.relevance
        cat_acc[test.category].append(result.accuracy)
        rows.append({
            "question": test.question,
            "category": test.category,
            "generated": generated,
            "reference": test.reference_answer,
            "accuracy": result.accuracy,
            "completeness": result.completeness,
            "relevance": result.relevance,
            "feedback": result.feedback,
        })
        progress(prog, desc=f"Evaluating question {count}/{len(tests)}…")

    agg = {k: v / count for k, v in totals.items()}
    report_path = save_report("answers", rows, agg)

    html = (
        _metric_card("Accuracy", f"{agg['accuracy']:.2f} / 5",
                     _color(agg["accuracy"], ANSWER_GREEN, ANSWER_AMBER))
        + _metric_card("Completeness", f"{agg['completeness']:.2f} / 5",
                       _color(agg["completeness"], ANSWER_GREEN, ANSWER_AMBER))
        + _metric_card("Relevance", f"{agg['relevance']:.2f} / 5",
                       _color(agg["relevance"], ANSWER_GREEN, ANSWER_AMBER))
        + _done_banner(count)
        + f"<div style='margin-top:8px;font-size:12px;color:#888;'>Report → {report_path}</div>"
    )

    chart_df = pd.DataFrame([
        {"Category": cat, "Average Accuracy": sum(scores) / len(scores)}
        for cat, scores in sorted(cat_acc.items())
    ])
    return html, chart_df


# ---------------------------------------------------------------------------
# Detail tables (shown in extra rows of each eval tab)
# ---------------------------------------------------------------------------

def _retrieval_detail_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Category": r["category"],
            "MRR": round(r["mrr"], 4),
            "nDCG": round(r["ndcg"], 4),
            "Coverage %": round(r["coverage"], 1),
            "KW Found": f"{r['keywords_found']}/{r['total_keywords']}",
            "Question": r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
        }
        for r in rows
    ])


def _answer_detail_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Category": r["category"],
            "Accuracy": round(r["accuracy"], 1),
            "Completeness": round(r["completeness"], 1),
            "Relevance": round(r["relevance"], 1),
            "Question": r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
            "Feedback": r["feedback"][:80] + ("…" if len(r["feedback"]) > 80 else ""),
        }
        for r in rows
    ])


# ---------------------------------------------------------------------------
# Wrappers that also return detail tables
# ---------------------------------------------------------------------------

def run_retrieval_eval_with_table(progress=gr.Progress()):
    from evaluation.evaluate import evaluate_all_retrieval, save_report
    from evaluation.test import load_tests

    tests = load_tests()
    rows, totals, cat_mrr = [], defaultdict(float), defaultdict(list)
    count = 0

    for test, result, prog in evaluate_all_retrieval(tests):
        count += 1
        totals["mrr"] += result.mrr
        totals["ndcg"] += result.ndcg
        totals["coverage"] += result.coverage
        cat_mrr[test.category].append(result.mrr)
        rows.append({
            "question": test.question,
            "category": test.category,
            "mrr": result.mrr,
            "ndcg": result.ndcg,
            "coverage": result.coverage,
            "keywords_found": result.keywords_found,
            "total_keywords": result.total_keywords,
        })
        progress(prog, desc=f"Evaluating question {count}/{len(tests)}…")

    agg = {k: v / count for k, v in totals.items()}
    report_path = save_report("retrieval", rows, agg)

    html = (
        _metric_card("Mean Reciprocal Rank (MRR)", f"{agg['mrr']:.4f}",
                     _color(agg["mrr"], MRR_GREEN, MRR_AMBER))
        + _metric_card("Normalized DCG (nDCG)", f"{agg['ndcg']:.4f}",
                       _color(agg["ndcg"], NDCG_GREEN, NDCG_AMBER))
        + _metric_card("Keyword Coverage", f"{agg['coverage']:.1f}%",
                       _color(agg["coverage"], COVERAGE_GREEN, COVERAGE_AMBER))
        + _done_banner(count)
        + f"<div style='margin-top:8px;font-size:12px;color:#888;'>Report → {report_path}</div>"
    )

    chart_df = pd.DataFrame([
        {"Category": cat, "Average MRR": sum(scores) / len(scores)}
        for cat, scores in sorted(cat_mrr.items())
    ])
    detail_df = _retrieval_detail_table(rows)
    return html, chart_df, detail_df


def run_answer_eval_with_table(progress=gr.Progress()):
    from evaluation.evaluate import evaluate_all_answers, save_report
    from evaluation.test import load_tests

    tests = load_tests()
    rows, totals, cat_acc = [], defaultdict(float), defaultdict(list)
    count = 0

    for test, result, generated, prog in evaluate_all_answers(tests):
        count += 1
        totals["accuracy"] += result.accuracy
        totals["completeness"] += result.completeness
        totals["relevance"] += result.relevance
        cat_acc[test.category].append(result.accuracy)
        rows.append({
            "question": test.question,
            "category": test.category,
            "generated": generated,
            "reference": test.reference_answer,
            "accuracy": result.accuracy,
            "completeness": result.completeness,
            "relevance": result.relevance,
            "feedback": result.feedback,
        })
        progress(prog, desc=f"Evaluating question {count}/{len(tests)}…")

    agg = {k: v / count for k, v in totals.items()}
    report_path = save_report("answers", rows, agg)

    html = (
        _metric_card("Accuracy", f"{agg['accuracy']:.2f} / 5",
                     _color(agg["accuracy"], ANSWER_GREEN, ANSWER_AMBER))
        + _metric_card("Completeness", f"{agg['completeness']:.2f} / 5",
                       _color(agg["completeness"], ANSWER_GREEN, ANSWER_AMBER))
        + _metric_card("Relevance", f"{agg['relevance']:.2f} / 5",
                       _color(agg["relevance"], ANSWER_GREEN, ANSWER_AMBER))
        + _done_banner(count)
        + f"<div style='margin-top:8px;font-size:12px;color:#888;'>Report → {report_path}</div>"
    )

    chart_df = pd.DataFrame([
        {"Category": cat, "Average Accuracy": sum(scores) / len(scores)}
        for cat, scores in sorted(cat_acc.items())
    ])
    detail_df = _answer_detail_table(rows)
    return html, chart_df, detail_df


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="RAG Evaluation — Insurellm", theme=theme) as app:
        gr.Markdown("# RAG Evaluation — Insurellm Knowledge Base")
        gr.Markdown(
            f"**Model:** `{config.LLM_MODEL}` | "
            f"**Judge:** `{config.JUDGE_MODEL}` | "
            f"**Embeddings:** `{config.EMBEDDINGS}` | "
            f"**RAG mode:** `{config.RAG_MODE}`"
        )

        # ----------------------------------------------------------------
        # Tab 1 — Chat
        # ----------------------------------------------------------------
        with gr.Tab("Chat"):
            gr.Markdown(
                "Ask anything about Insurellm. The RAG pipeline retrieves relevant "
                "chunks from the knowledge base before answering."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=560,
                        type="messages",
                        show_copy_button=True,
                    )
                    with gr.Row():
                        msg_box = gr.Textbox(
                            placeholder="Ask anything about Insurellm…",
                            show_label=False,
                            scale=4,
                        )
                        send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear conversation", size="sm")

                with gr.Column(scale=1):
                    context_md = gr.Markdown(
                        value="*Retrieved context will appear here after your first question.*",
                        label="Retrieved Context",
                        container=True,
                        height=620,
                    )

            # Wire up chat
            submit_event = msg_box.submit(
                chat_submit,
                inputs=[msg_box, chatbot],
                outputs=[msg_box, chatbot],
            ).then(chat_respond, inputs=chatbot, outputs=[chatbot, context_md])

            send_btn.click(
                chat_submit,
                inputs=[msg_box, chatbot],
                outputs=[msg_box, chatbot],
            ).then(chat_respond, inputs=chatbot, outputs=[chatbot, context_md])

            clear_btn.click(
                lambda: ([], "*Retrieved context will appear here after your first question.*"),
                outputs=[chatbot, context_md],
            )

        # ----------------------------------------------------------------
        # Tab 2 — Retrieval Evaluation
        # ----------------------------------------------------------------
        with gr.Tab("Retrieval Evaluation"):
            gr.Markdown(
                "Measures how well the vector store retrieves chunks that contain "
                "expected keywords. Metrics: **MRR**, **nDCG**, **keyword coverage**."
            )
            retrieval_btn = gr.Button("Run Retrieval Evaluation", variant="primary", size="lg")

            with gr.Row():
                with gr.Column(scale=1):
                    retrieval_metrics = gr.HTML(
                        "<div style='padding:20px;text-align:center;color:#999;'>"
                        "Click the button above to start.</div>"
                    )
                with gr.Column(scale=1):
                    retrieval_chart = gr.BarPlot(
                        x="Category",
                        y="Average MRR",
                        title="Average MRR by Question Category",
                        y_lim=[0, 1],
                        height=380,
                    )

            gr.Markdown("### Per-question breakdown")
            retrieval_table = gr.Dataframe(
                headers=["Category", "MRR", "nDCG", "Coverage %", "KW Found", "Question"],
                interactive=False,
                wrap=True,
            )

            retrieval_btn.click(
                fn=run_retrieval_eval_with_table,
                outputs=[retrieval_metrics, retrieval_chart, retrieval_table],
            )

        # ----------------------------------------------------------------
        # Tab 3 — Answer Evaluation
        # ----------------------------------------------------------------
        with gr.Tab("Answer Evaluation"):
            gr.Markdown(
                "Asks each test question through the full RAG pipeline, then uses an "
                "LLM judge to score answers on **accuracy**, **completeness**, and **relevance** (1–5)."
            )
            answer_btn = gr.Button("Run Answer Evaluation", variant="primary", size="lg")

            with gr.Row():
                with gr.Column(scale=1):
                    answer_metrics = gr.HTML(
                        "<div style='padding:20px;text-align:center;color:#999;'>"
                        "Click the button above to start.</div>"
                    )
                with gr.Column(scale=1):
                    answer_chart = gr.BarPlot(
                        x="Category",
                        y="Average Accuracy",
                        title="Average Accuracy by Question Category",
                        y_lim=[1, 5],
                        height=380,
                    )

            gr.Markdown("### Per-question breakdown")
            answer_table = gr.Dataframe(
                headers=["Category", "Accuracy", "Completeness", "Relevance", "Question", "Feedback"],
                interactive=False,
                wrap=True,
            )

            answer_btn.click(
                fn=run_answer_eval_with_table,
                outputs=[answer_metrics, answer_chart, answer_table],
            )

    return app


def main():
    app = build_app()
    app.launch(inbrowser=True)


if __name__ == "__main__":
    main()
