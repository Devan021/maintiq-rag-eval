from __future__ import annotations

import argparse

from maintiq.db import init_db
from maintiq.evals.offline import load_goldens
from maintiq.orchestration import MaintIQOrchestrator
from maintiq.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DeepEval RAG metrics against MaintIQ outputs."
    )
    parser.add_argument("--dataset", default="data/eval/golden.jsonl")
    args = parser.parse_args()

    try:
        from deepeval import evaluate
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.test_case import LLMTestCase
    except Exception as exc:
        raise RuntimeError("Install eval dependencies with: uv sync --extra eval") from exc

    settings = get_settings()
    init_db(settings)
    orchestrator = MaintIQOrchestrator(settings)
    test_cases = []
    for golden in load_goldens(args.dataset):
        state = orchestrator.answer(golden.query, golden.asset_id)
        hits = state.get("hits", [])
        test_cases.append(
            LLMTestCase(
                input=golden.query,
                actual_output=state.get("answer", ""),
                expected_output="Relevant source documents: "
                + ", ".join(sorted(golden.expected_doc_ids)),
                retrieval_context=[hit.content for hit in hits],
            )
        )

    evaluate(
        test_cases=test_cases,
        metrics=[
            ContextualPrecisionMetric(),
            ContextualRecallMetric(),
            FaithfulnessMetric(),
            AnswerRelevancyMetric(),
        ],
    )


if __name__ == "__main__":
    main()
