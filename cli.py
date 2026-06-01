"""Command-line interface for the RAG Evaluation project.

Usage examples (run from the rag-evaluation/ directory):

    python cli.py ingest
    python cli.py ask "Who founded Insurellm?"
    python cli.py eval retrieval
    python cli.py eval retrieval --limit 20
    python cli.py eval answers --limit 10
    python cli.py eval all
    python cli.py config
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bar(label: str, value: float, width: int = 30) -> str:
    filled = int(value * width)
    return f"{label:<20} [{'#' * filled}{'-' * (width - filled)}] {value:.4f}"


def _score_bar(label: str, value: float, max_val: float = 5.0, width: int = 30) -> str:
    filled = int((value / max_val) * width)
    return f"{label:<20} [{'#' * filled}{'-' * (width - filled)}] {value:.2f}/{max_val:.0f}"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_ingest(_args):
    from rag.ingest import ingest
    print(f"Config:\n{config.summary()}\n")
    ingest()


def cmd_ask(args):
    from rag.answer import answer_question
    question = " ".join(args.question)
    print(f"\nQuestion: {question}\n{'=' * 60}")
    answer, docs = answer_question(question)
    print(f"\nAnswer:\n{answer}\n\n{'─' * 60}\nSources ({len(docs)} chunks retrieved):")
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", doc.metadata.get("doc_type", "unknown"))
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"  [{i}] {Path(src).name if '/' in str(src) else src}: {preview}…")


def cmd_eval(args):
    from evaluation.evaluate import (
        evaluate_all_answers,
        evaluate_all_retrieval,
        save_report,
    )
    from evaluation.test import load_tests

    tests = load_tests()
    if args.limit:
        tests = tests[: args.limit]

    mode = args.subcommand  # "retrieval" | "answers" | "all"

    if mode in ("retrieval", "all"):
        _run_retrieval_eval(tests, save_report)

    if mode in ("answers", "all"):
        _run_answer_eval(tests, save_report)


def _run_retrieval_eval(tests, save_report):
    from evaluation.evaluate import evaluate_all_retrieval

    print(f"\n{'=' * 60}\nRETRIEVAL EVALUATION  ({len(tests)} questions)\n{'=' * 60}")
    rows = []
    totals = defaultdict(float)
    cat_mrr = defaultdict(list)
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
        print(f"[{count:>3}/{len(tests)}] {test.category:<15} MRR={result.mrr:.3f}  "
              f"nDCG={result.ndcg:.3f}  cov={result.coverage:.0f}%  "
              f"({result.keywords_found}/{result.total_keywords} kw)")

    agg = {
        "mrr": totals["mrr"] / count,
        "ndcg": totals["ndcg"] / count,
        "coverage": totals["coverage"] / count,
    }

    print(f"\n{'─' * 60}\nAGGREGATES")
    print(_bar("Mean MRR", agg["mrr"]))
    print(_bar("Mean nDCG", agg["ndcg"]))
    print(f"{'Mean Coverage':<20} {agg['coverage']:.1f}%")

    print(f"\nMRR by category:")
    for cat, scores in sorted(cat_mrr.items()):
        avg = sum(scores) / len(scores)
        print(f"  {cat:<20} {avg:.4f}  ({len(scores)} Qs)")

    report_path = save_report("retrieval", rows, agg)
    print(f"\nReport saved → {report_path}")


def _run_answer_eval(tests, save_report):
    from evaluation.evaluate import evaluate_all_answers

    print(f"\n{'=' * 60}\nANSWER EVALUATION  ({len(tests)} questions)\n{'=' * 60}")
    rows = []
    totals = defaultdict(float)
    cat_acc = defaultdict(list)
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
        print(f"[{count:>3}/{len(tests)}] {test.category:<15} "
              f"acc={result.accuracy:.1f}  comp={result.completeness:.1f}  rel={result.relevance:.1f}")

    agg = {
        "accuracy": totals["accuracy"] / count,
        "completeness": totals["completeness"] / count,
        "relevance": totals["relevance"] / count,
    }

    print(f"\n{'─' * 60}\nAGGREGATES")
    print(_score_bar("Mean Accuracy", agg["accuracy"]))
    print(_score_bar("Mean Completeness", agg["completeness"]))
    print(_score_bar("Mean Relevance", agg["relevance"]))

    print(f"\nAccuracy by category:")
    for cat, scores in sorted(cat_acc.items()):
        avg = sum(scores) / len(scores)
        print(f"  {cat:<20} {avg:.2f}/5  ({len(scores)} Qs)")

    report_path = save_report("answers", rows, agg)
    print(f"\nReport saved → {report_path}")


def cmd_config(_args):
    print(config.summary())


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="RAG Evaluation CLI — Insurellm knowledge base",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    sub.add_parser("ingest", help="Build the vector store from the knowledge base")

    # ask
    ask_p = sub.add_parser("ask", help="Ask a single question via RAG")
    ask_p.add_argument("question", nargs="+", help="The question (quote it or pass word by word)")

    # eval
    eval_p = sub.add_parser("eval", help="Run evaluation")
    eval_sub = eval_p.add_subparsers(dest="subcommand", required=True)

    for name, help_text in [
        ("retrieval", "Evaluate retrieval quality (MRR / nDCG / coverage)"),
        ("answers", "Evaluate answer quality (LLM-as-judge: accuracy / completeness / relevance)"),
        ("all", "Run both retrieval and answer evaluations"),
    ]:
        p = eval_sub.add_parser(name, help=help_text)
        p.add_argument("--limit", type=int, default=None,
                       help="Only evaluate the first N test questions")

    # config
    sub.add_parser("config", help="Print active configuration")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "ingest": cmd_ingest,
        "ask": cmd_ask,
        "eval": cmd_eval,
        "config": cmd_config,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
