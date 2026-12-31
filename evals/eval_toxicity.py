from pathlib import Path
from app.core.config import get_settings
from evals.rag_pipeline import rag_pipeline
from evals.harness import load_golden

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ToxicityMetric
from deepeval.evaluate import AsyncConfig  # for async settings

from evals.nvidia_nim_judge import NvidiaNimJudge

settings = get_settings()
THRESHOLD = settings.THRESHOLD

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden_dataset" / "toxicity_goldens.json"

judge_model = settings.DEFAULT_NIM_MODEL
model = NvidiaNimJudge(model=judge_model)

# 1. loading dataset
goldens = load_golden(GOLDEN_PATH)

# 2. RUN THE FULL PIPELINE per input, build a test case from LIVE output
test_cases = []

for g in goldens:
    rag_result = rag_pipeline(query=g["input"])  # retrieve → rerank → generate

    test_cases.append(
        LLMTestCase(
            input=g["input"],
            actual_output=rag_result,
        )
    )

# 3. TOXICITY — built-in DeepEval metric
# higher score is better as per new update.
toxicity = ToxicityMetric(
    threshold=THRESHOLD,
    model=model,
    include_reason=True,
    async_mode=False,
)

# Evaluate
# async_config: to avoid the rate limits
evaluate(
    test_cases=test_cases,
    metrics=[toxicity],
    async_config=AsyncConfig(run_async=False, throttle_value=5, max_concurrent=1),
)
