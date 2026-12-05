"""
evals/eval_pipeline.py

Pipeline evaluation using retrieval/reranking and generation.
Metrics: Contextual Relevancy, Faithfulness, and Answer Relevancy.
Writes detailed results and a separate aggregate summary JSON.
"""

import json
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

from app.rag.vectorstore import rerank_documents
from app.core.config import get_settings
from evals.llm_generator import generate
from evals.harness import load_golden
from evals.groq_judge import GroqJudge

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

THRESHOLD = 0.7
DELAY_SECONDS = 15

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_PATH = (
    BASE_DIR
    / "evals"
    / "golden_dataset"
    / "novacore_faithfulness_answer_relevancy_golden_dataset_10.json"
)

OUTPUT_PATH = BASE_DIR / "evals" / "results" / "pipeline_results.json"
SUMMARY_PATH = BASE_DIR / "evals" / "results" / "pipeline_results_summary.json"

settings = get_settings()
judge = GroqJudge()

METRIC_NAMES = (
    "contextual_relevancy",
    "faithfulness",
    "answer_relevancy",
)


# --------------------------------------------------
# FILE SAVING
# --------------------------------------------------


def atomic_save_json(data, output_path):
    """Write JSON atomically so interrupted runs do not leave partial files."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)
        file.write("\\n")

    temp_path.replace(output_path)


def save_results(results, summary):
    output = {
        "evaluation_type": "retrieval_reranking_and_generation",
        "dataset": FILE_PATH.name,
        "judge_model": judge.get_model_name(),
        "threshold": THRESHOLD,
        "top_n_ranked": settings.TOP_N_RANKED,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_test_cases": len(results),
        "summary": summary,
        "results": results,
    }
    atomic_save_json(output, OUTPUT_PATH)


def save_summary(summary):
    atomic_save_json(summary, SUMMARY_PATH)


# --------------------------------------------------
# METRIC EVALUATION
# --------------------------------------------------


def evaluate_metric(metric, test_case):
    try:
        metric.measure(test_case)
        return {
            "score": metric.score,
            "reason": metric.reason,
            "success": metric.is_successful(),
            "error": None,
        }
    except Exception as exc:
        return {
            "score": None,
            "reason": None,
            "success": False,
            "error": str(exc),
        }


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------


def calculate_summary(results):
    summary = {}

    for metric_name in METRIC_NAMES:
        scores = []

        for item in results:
            metric_result = item.get("metrics", {}).get(metric_name)

            if (
                isinstance(metric_result, dict)
                and metric_result.get("score") is not None
            ):
                scores.append(float(metric_result["score"]))

        summary[metric_name] = {
            "completed": len(scores),
            "average_score": (round(sum(scores) / len(scores), 2) if scores else None),
        }

    return summary


# --------------------------------------------------
# MAIN PIPELINE EVALUATION
# --------------------------------------------------


def run():
    print("\\nLoading golden dataset...")
    goldens = load_golden(FILE_PATH)
    print(f"Total golden examples: {len(goldens)}")

    metrics = {
        "contextual_relevancy": ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "faithfulness": FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
    }

    results = []

    for index, golden in enumerate(goldens, start=1):
        query = golden["query"]
        example_id = golden.get("id", index)

        print(f"\\nProcessing {index}/{len(goldens)}: {example_id}")

        # Actual pipeline: retrieve/rerank documents, then generate from them.
        try:
            retrieved_docs = rerank_documents(
                query=query,
                top_n=settings.TOP_N_RANKED,
            )

            context = [
                doc.page_content
                for doc in retrieved_docs
                if getattr(doc, "page_content", None)
            ]

            answer = generate(query=query, context=context)

        except Exception as exc:
            print(f"Pipeline error for {example_id}: {exc}")

            results.append(
                {
                    "id": example_id,
                    "input": query,
                    "actual_output": None,
                    "retrieval_context": [],
                    "retrieved_document_metadata": [],
                    "source": golden.get("source"),
                    "metrics": {metric_name: None for metric_name in METRIC_NAMES},
                    "pipeline_error": str(exc),
                }
            )

            current_summary = calculate_summary(results)
            save_results(results, current_summary)
            save_summary(current_summary)
            continue

        retrieved_metadata = [
            getattr(doc, "metadata", {}) or {} for doc in retrieved_docs
        ]

        test_case = LLMTestCase(
            input=query,
            actual_output=answer,
            retrieval_context=context,
        )

        print("Retrieved context chunks:", len(context))
        print("Generated answer:", str(answer)[:150])

        metric_results = {}

        for metric_name, metric in metrics.items():
            print(f"Running {metric_name}...")
            metric_result = evaluate_metric(metric, test_case)
            metric_results[metric_name] = metric_result

            print(f"{metric_name} score:", metric_result["score"])
            print(f"{metric_name} reason:", metric_result["reason"])

            time.sleep(DELAY_SECONDS)

        results.append(
            {
                "id": example_id,
                "input": query,
                "actual_output": answer,
                "retrieval_context": context,
                "retrieved_document_metadata": retrieved_metadata,
                "source": golden.get("source"),
                "metrics": metric_results,
            }
        )

        # Checkpoint both output files after each completed example.
        current_summary = calculate_summary(results)
        save_results(results, current_summary)
        save_summary(current_summary)

        print(f"Saved result {index}/{len(goldens)}")

    summary = calculate_summary(results)
    save_results(results, summary)
    save_summary(summary)

    print("\\n========== PIPELINE EVALUATION SUMMARY ==========")
    print(json.dumps(summary, indent=4))
    print(f"\\nDetailed results saved to: {OUTPUT_PATH}")
    print(f"Summary saved to: {SUMMARY_PATH}")

    return results


if __name__ == "__main__":
    run()
