from __future__ import annotations

import argparse
import json
from pathlib import Path

from maintiq.db import init_db
from maintiq.evals.offline import load_goldens
from maintiq.orchestration import MaintIQOrchestrator
from maintiq.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas metrics against MaintIQ outputs.")
    parser.add_argument("--dataset", default="data/eval/golden.jsonl")
    parser.add_argument("--output", default="data/eval/results/ragas.json")
    args = parser.parse_args()

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except Exception as exc:
        raise RuntimeError("Install eval dependencies with: uv sync --extra eval") from exc

    settings = get_settings()
    init_db(settings)
    orchestrator = MaintIQOrchestrator(settings)
    records = []
    for golden in load_goldens(args.dataset):
        state = orchestrator.answer(golden.query, golden.asset_id)
        hits = state.get("hits", [])
        records.append(
            {
                "question": golden.query,
                "answer": state.get("answer", ""),
                "contexts": [hit.content for hit in hits],
                "ground_truth": "Relevant source documents: "
                + ", ".join(sorted(golden.expected_doc_ids)),
            }
        )

    dataset = Dataset.from_list(records)
    result = evaluate(
        dataset,
        metrics=[ContextPrecision(), ContextRecall(), Faithfulness(), AnswerRelevancy()],
        raise_exceptions=False,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records_json = json.dumps(result.to_pandas().to_dict(orient="records"), indent=2)
    output_path.write_text(records_json, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
