"""
evals/eval_generator.py

Generator-only evaluation using DeepEval.

Metrics:
1. Faithfulness
2. Answer Relevancy

Uses golden context instead of retriever output.
Saves individual results and metric reasons to JSON.
"""

import json
import time
from pathlib import Path
from datetime import datetime, timezone

from app.core.config import get_settings
from evals.harness import load_golden
from evals.llm_generator import generate
from evals.groq_judge import GroqJudge

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

THRESHOLD = 0.7
DELAY_SECONDS = 10

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_PATH = (
    BASE_DIR
    / "evals"
    / "golden_dataset"
    / "novacore_faithfulness_answer_relevancy_golden_dataset_10.json"
)

OUTPUT_PATH = BASE_DIR / "evals" / "results" / "generator_results.json"
SUMMARY_PATH = BASE_DIR / "evals" / "results" / "generator_results_summary.json"

settings = get_settings()

judge = GroqJudge()


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------


def save_results(results, summary):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "evaluation_type": "generator_only",
        "dataset": FILE_PATH.name,
        "judge_model": judge.get_model_name(),
        "threshold": THRESHOLD,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_test_cases": len(results),
        "summary": summary,
        "results": results,
    }

    # Atomic checkpoint save
    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=4,
            ensure_ascii=False,
        )

    temp_path.replace(OUTPUT_PATH)


# --------------------------------------------------
# METRIC RESULT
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

    except Exception as e:

        return {
            "score": None,
            "reason": None,
            "success": False,
            "error": str(e),
        }


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------


def calculate_summary(results):

    summary = {}

    for metric_name in [
        "faithfulness",
        "answer_relevancy",
    ]:

        scores = [
            item["metrics"][metric_name]["score"]
            for item in results
            if isinstance(item.get("metrics", {}).get(metric_name), dict)
            and item["metrics"][metric_name].get("score") is not None
        ]

        summary[metric_name] = {
            "completed": len(scores),
            "average_score": (round(sum(scores) / len(scores), 4) if scores else None),
        }

    return summary


def save_summary(summary):
    """Save the combined metric summary as a separate JSON file."""

    SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Atomic save prevents a partially written summary file.
    temp_path = SUMMARY_PATH.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False,
        )
        f.write("\\n")

    temp_path.replace(SUMMARY_PATH)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------


def run():

    print("\nLoading golden dataset...")

    goldens = load_golden(FILE_PATH)

    print(f"Total golden examples: {len(goldens)}")

    # Initialize metrics once
    faithfulness_metric = FaithfulnessMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=True,
        async_mode=False,
    )

    answer_relevancy_metric = AnswerRelevancyMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=True,
        async_mode=False,
    )

    metrics = {
        "faithfulness": faithfulness_metric,
        "answer_relevancy": answer_relevancy_metric,
    }

    results = []

    # ----------------------------------------------
    # Process each golden example
    # ----------------------------------------------

    for index, golden in enumerate(goldens, start=1):

        query = golden["query"]
        context = golden["ideal_context"]

        print(f"\nProcessing {index}/{len(goldens)}")

        # Generate answer using ideal context
        try:

            answer = generate(
                query=query,
                context=context,
            )

        except Exception as e:

            print(f"Generator error: {e}")

            results.append(
                {
                    "id": golden.get("id", index),
                    "input": query,
                    "actual_output": None,
                    "retrieval_context": context,
                    "source": golden.get("source"),
                    "metrics": {
                        "faithfulness": None,
                        "answer_relevancy": None,
                    },
                    "generation_error": str(e),
                }
            )

            current_summary = calculate_summary(results)
            save_results(results, current_summary)
            save_summary(current_summary)

            continue

        # Build DeepEval test case
        test_case = LLMTestCase(
            input=query,
            actual_output=answer,
            retrieval_context=context,
        )

        print("Generated answer:", answer[:100])

        metric_results = {}

        # ------------------------------------------
        # Evaluate each metric sequentially
        # ------------------------------------------

        for metric_name, metric in metrics.items():

            print(f"Running {metric_name}...")

            metric_result = evaluate_metric(
                metric,
                test_case,
            )

            metric_results[metric_name] = metric_result

            print(
                f"{metric_name} score:",
                metric_result["score"],
            )

            print(
                f"{metric_name} reason:",
                metric_result["reason"],
            )

            # Pace API requests
            time.sleep(DELAY_SECONDS)

        # ------------------------------------------
        # Store complete test case
        # ------------------------------------------

        results.append(
            {
                "id": golden.get("id", index),
                "input": query,
                "actual_output": answer,
                "retrieval_context": context,
                "source": golden.get("source"),
                "metrics": metric_results,
            }
        )

        # Save after every test case
        current_summary = calculate_summary(results)
        save_results(results, current_summary)
        save_summary(current_summary)

        print(f"Saved result {index}/{len(goldens)}")

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    summary = calculate_summary(results)

    save_results(results, summary)

    print("\n========== GENERATOR EVALUATION SUMMARY ==========")

    print(json.dumps(summary, indent=4))

    print(f"\nResults saved to: {OUTPUT_PATH}")

    return results


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    run()
