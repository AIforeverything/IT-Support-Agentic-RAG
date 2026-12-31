import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.rag.vectorstore import rerank_documents
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from evals.harness import load_golden
from evals.llm_generator import generate
from evals.llm_judge import gemini_judge

settings = get_settings()

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN_DIR = EVALS_DIR / "golden_dataset"
RESULTS_DIR = EVALS_DIR / "results"

DATASETS = {
    "retrieval": GOLDEN_DIR / "deepevals_novacore_retrieval_golden_dataset_10.json",
    "generator": GOLDEN_DIR
    / "novacore_faithfulness_answer_relevancy_golden_dataset_10.json",
    "pipeline": GOLDEN_DIR
    / "novacore_faithfulness_answer_relevancy_golden_dataset_10.json",
    "application": GOLDEN_DIR / "geval_application_correctness_golden_dataset.json",
}

SUITE_METRICS = {
    "retrieval": ("contextual_recall", "contextual_precision"),
    "generator": ("faithfulness", "answer_relevancy"),
    "pipeline": ("contextual_relevancy", "faithfulness", "answer_relevancy"),
    "application": ("correctness", "completeness"),
}


def sleep_delay(delay: float, label: str = "") -> None:
    if delay > 0:
        if label:
            print(f"  [rate-limit] sleeping {delay:.1f}s ({label})")
        time.sleep(delay)


def atomic_save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp_path.replace(path)


def load_existing_by_id(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("results", []) if isinstance(data, dict) else []
        return {
            str(r["id"]): r
            for r in rows
            if isinstance(r, dict) and r.get("id") is not None
        }
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


def get_judge_model_name(judge: Any) -> str:
    if hasattr(judge, "get_model_name") and callable(judge.get_model_name):
        return str(judge.get_model_name())
    for attr in ("model_name", "model"):
        val = getattr(judge, attr, None)
        if isinstance(val, str) and val:
            return val
    return str(judge)


def build_geval_metrics(judge: Any, threshold: float) -> dict[str, GEval]:
    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only factual claims in the actual output against the expected output.",
            "A claim is wrong only if it contradicts the expected output or is factually false.",
            "Do not penalize brevity, omitted elaboration, or extra accurate facts.",
        ],
        rubric=[
            Rubric(
                score_range=(9, 10),
                expected_outcome="Factually accurate and consistent.",
            ),
            Rubric(
                score_range=(5, 8),
                expected_outcome="Mostly accurate with minor issues.",
            ),
            Rubric(
                score_range=(0, 4),
                expected_outcome="Contains factual errors or contradictions.",
            ),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=threshold,
        model=judge,
        strict_mode=False,
        async_mode=False,
    )
    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify key points in the expected output.",
            "Measure how many key points are covered in the actual output.",
            "Do not penalize extra accurate facts or judge correctness here.",
        ],
        rubric=[
            Rubric(
                score_range=(9, 10),
                expected_outcome="Covers essentially all key points.",
            ),
            Rubric(
                score_range=(5, 8),
                expected_outcome="Covers most key points; misses some.",
            ),
            Rubric(score_range=(0, 4), expected_outcome="Misses many key points."),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=threshold,
        model=judge,
        strict_mode=False,
        async_mode=False,
    )
    return {"correctness": correctness, "completeness": completeness}


def build_suite_metrics(suite: str, judge: Any, threshold: float) -> dict:
    if suite == "retrieval":
        return {
            "contextual_recall": ContextualRecallMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
            "contextual_precision": ContextualPrecisionMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
        }
    if suite == "generator":
        return {
            "faithfulness": FaithfulnessMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
            "answer_relevancy": AnswerRelevancyMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
        }
    if suite == "pipeline":
        return {
            "contextual_relevancy": ContextualRelevancyMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
            "faithfulness": FaithfulnessMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
            "answer_relevancy": AnswerRelevancyMetric(
                threshold=threshold, model=judge, include_reason=True, async_mode=False
            ),
        }
    if suite == "application":
        return build_geval_metrics(judge, threshold)
    raise ValueError(f"Unknown suite: {suite}")


def eval_one_metric(
    metric, test_case: LLMTestCase, delay: float, metric_name: str
) -> dict:
    try:
        metric.measure(test_case)
        return {
            "score": float(metric.score) if metric.score is not None else None,
            "reason": metric.reason or "",
            "success": bool(metric.is_successful()),
            "error": None,
        }
    except Exception as exc:
        return {"score": None, "reason": None, "success": False, "error": str(exc)}
    finally:
        # Always pause after a judge call so 429s don't trigger immediate retries.
        sleep_delay(delay, f"after {metric_name}")


def summarize_suite(suite: str, results_by_id: dict[str, dict], total: int) -> dict:
    metric_names = SUITE_METRICS[suite]
    rows = list(results_by_id.values())
    metrics_summary = {}

    for name in metric_names:
        entries = [
            r.get("metrics", {}).get(name)
            for r in rows
            if isinstance(r.get("metrics", {}).get(name), dict)
        ]
        scores = [e["score"] for e in entries if e.get("score") is not None]
        passed = sum(1 for e in entries if e.get("success") is True)
        errors = sum(1 for e in entries if e.get("error"))
        metrics_summary[name] = {
            "completed": len(scores),
            "average_score": round(sum(scores) / len(scores), 4) if scores else None,
            "passed": passed,
            "failed": max(0, len(scores) - passed),
            "errors": errors,
            "total_test_cases": total,
        }
    return metrics_summary


def run_suite(
    suite: str,
    judge: Any,
    threshold: float,
    delay: float = 5.0,
    generator_delay: float = 5.0,
    case_delay: float = 5.0,
) -> dict:
    dataset_path = DATASETS[suite]
    results_path = RESULTS_DIR / f"{suite}_results.json"
    summary_path = RESULTS_DIR / f"{suite}_summary.json"

    goldens = load_golden(dataset_path)
    metrics = build_suite_metrics(suite, judge, threshold)
    results_by_id = load_existing_by_id(results_path)
    metric_names = SUITE_METRICS[suite]
    judge_name = get_judge_model_name(judge)

    def checkpoint() -> dict:
        summary = summarize_suite(suite, results_by_id, len(goldens))
        now = datetime.now(timezone.utc).isoformat()
        ordered = [results_by_id[k] for k in results_by_id]
        atomic_save_json(
            {
                "evaluation_type": suite,
                "dataset": dataset_path.name,
                "judge_provider": "gemini",
                "judge_model": judge_name,
                "threshold": threshold,
                "delay_seconds": delay,
                "generator_delay_seconds": generator_delay,
                "case_delay_seconds": case_delay,
                "top_n_ranked": settings.TOP_N_RANKED,
                "generated_at": now,
                "total_test_cases": len(goldens),
                "summary": summary,
                "results": ordered,
            },
            results_path,
        )
        atomic_save_json(
            {
                "evaluation_type": suite,
                "dataset": dataset_path.name,
                "judge_provider": "gemini",
                "judge_model": judge_name,
                "threshold": threshold,
                "delay_seconds": delay,
                "generated_at": now,
                "total_test_cases": len(goldens),
                "metrics": summary,
            },
            summary_path,
        )
        return summary

    for idx, golden in enumerate(goldens, start=1):
        test_id = str(golden.get("id", idx))
        query = golden.get("query") or golden.get("question", "")
        prev = results_by_id.get(test_id, {})
        prev_metrics = dict(prev.get("metrics") or {})

        if all(
            isinstance(prev_metrics.get(m), dict)
            and prev_metrics[m].get("score") is not None
            and not prev_metrics[m].get("error")
            for m in metric_names
        ):
            continue

        print(f"[{suite}] {idx}/{len(goldens)} -> {test_id}")
        context = []
        metadata = []
        answer = None
        expected = golden.get("ideal_answer")

        try:
            if suite == "retrieval":
                docs = rerank_documents(query=query, top_n=settings.TOP_N_RANKED)
                context = [
                    d.page_content for d in docs if getattr(d, "page_content", None)
                ]
                test_case = LLMTestCase(
                    input=query,
                    expected_output=expected or "",
                    retrieval_context=context,
                    actual_output="Retrieval evaluation only.",
                )
            elif suite == "generator":
                context = (
                    golden.get("ideal_context") or golden.get("retrieval_context") or []
                )
                answer = generate(query=query, context=context)
                sleep_delay(generator_delay, f"generator {test_id}")
                test_case = LLMTestCase(
                    input=query, actual_output=answer, retrieval_context=context
                )
            elif suite == "pipeline":
                docs = rerank_documents(query=query, top_n=settings.TOP_N_RANKED)
                context = [
                    d.page_content for d in docs if getattr(d, "page_content", None)
                ]
                metadata = [getattr(d, "metadata", {}) or {} for d in docs]
                answer = generate(query=query, context=context)
                sleep_delay(generator_delay, f"generator {test_id}")
                test_case = LLMTestCase(
                    input=query, actual_output=answer, retrieval_context=context
                )
            else:  # application
                docs = rerank_documents(query=query, top_n=settings.TOP_N_RANKED)
                context = [
                    d.page_content for d in docs if getattr(d, "page_content", None)
                ]
                answer = generate(query=query, context=context)
                sleep_delay(generator_delay, f"generator {test_id}")
                test_case = LLMTestCase(
                    input=query, actual_output=answer, expected_output=expected or ""
                )
        except Exception as exc:
            print(f"[{suite}] pipeline_error on {test_id}: {exc}")
            results_by_id[test_id] = {
                "id": test_id,
                "input": query,
                "expected_output": expected,
                "actual_output": None,
                "retrieval_context": context,
                "metrics": prev_metrics,
                "pipeline_error": str(exc),
            }
            checkpoint()
            sleep_delay(case_delay, f"after failed case {test_id}")
            continue

        for name, metric in metrics.items():
            existing = prev_metrics.get(name)
            if (
                isinstance(existing, dict)
                and existing.get("score") is not None
                and not existing.get("error")
            ):
                continue
            prev_metrics[name] = eval_one_metric(metric, test_case, delay, name)

        record = {
            "id": test_id,
            "input": query,
            "expected_output": expected,
            "actual_output": answer,
            "retrieval_context": context,
            "metrics": prev_metrics,
        }
        if metadata:
            record["retrieved_document_metadata"] = metadata
        if golden.get("source") or golden.get("source_session"):
            record["source"] = golden.get("source") or golden.get("source_session")

        results_by_id[test_id] = record
        checkpoint()
        sleep_delay(case_delay, f"after case {test_id}")

    return checkpoint()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run combined offline LLM evaluations using gemini_judge."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["retrieval", "generator", "pipeline", "application"],
        choices=["retrieval", "generator", "pipeline", "application"],
    )
    parser.add_argument(
        "--threshold", type=float, default=getattr(settings, "THRESHOLD", 0.7)
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=float(getattr(settings, "DELAY_SECONDS", 5)),
        help="Delay (seconds) after every individual metric evaluation.",
    )
    parser.add_argument(
        "--generator-delay",
        type=float,
        default=float(getattr(settings, "GENERATOR_DELAY_SECONDS", 0)),
        help="Optional delay (seconds) after each generate() call.",
    )
    parser.add_argument(
        "--case-delay",
        type=float,
        default=float(getattr(settings, "CASE_DELAY_SECONDS", 0)),
        help="Optional delay (seconds) after each test case.",
    )
    args = parser.parse_args()

    judge = gemini_judge
    combined = {
        "evaluation_type": "combined_offline",
        "judge_provider": "gemini",
        "judge_model": get_judge_model_name(judge),
        "threshold": args.threshold,
        "delay_seconds": args.delay,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suites": {},
    }

    for suite in args.suites:
        combined["suites"][suite] = run_suite(
            suite,
            judge,
            args.threshold,
            args.delay,
            generator_delay=args.generator_delay,
            case_delay=args.case_delay,
        )

    combined_path = RESULTS_DIR / "combined_offline_summary.json"
    atomic_save_json(combined, combined_path)
    print("\nCombined offline summary saved to:", combined_path)
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
