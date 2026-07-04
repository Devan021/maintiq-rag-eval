from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from maintiq.db import init_db
from maintiq.retrieval import HybridRetriever
from maintiq.settings import get_settings


@dataclass(frozen=True)
class Golden:
    id: str
    query: str
    asset_id: str | None
    expected_doc_ids: set[str]


def load_goldens(path: str | Path) -> list[Golden]:
    goldens: list[Golden] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        goldens.append(
            Golden(
                id=row["id"],
                query=row["query"],
                asset_id=row.get("asset_id"),
                expected_doc_ids=set(row["expected_doc_ids"]),
            )
        )
    return goldens


def score_retrieval(retriever: HybridRetriever, goldens: list[Golden]) -> dict[str, Any]:
    rows = []
    for golden in goldens:
        hits = retriever.retrieve(golden.query, asset_id=golden.asset_id)
        retrieved_doc_ids = [hit.document_id for hit in hits]
        flags = [doc_id in golden.expected_doc_ids for doc_id in retrieved_doc_ids]
        precision_terms = [
            sum(flags[: index + 1]) / (index + 1)
            for index, is_relevant in enumerate(flags)
            if is_relevant
        ]
        context_precision = mean(precision_terms) if precision_terms else 0.0
        context_recall = (
            len(set(retrieved_doc_ids) & golden.expected_doc_ids) / len(golden.expected_doc_ids)
            if golden.expected_doc_ids
            else 0.0
        )
        first_relevant_rank = next((index + 1 for index, flag in enumerate(flags) if flag), None)
        mrr = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
        rows.append(
            {
                "id": golden.id,
                "query": golden.query,
                "expected_doc_ids": sorted(golden.expected_doc_ids),
                "retrieved_doc_ids": retrieved_doc_ids,
                "context_precision": round(context_precision, 4),
                "context_recall": round(context_recall, 4),
                "mrr": round(mrr, 4),
            }
        )

    return {
        "cases": rows,
        "summary": {
            "context_precision": round(mean(row["context_precision"] for row in rows), 4),
            "context_recall": round(mean(row["context_recall"] for row in rows), 4),
            "mrr": round(mean(row["mrr"] for row in rows), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic retrieval evals.")
    parser.add_argument("--dataset", default="data/eval/golden.jsonl")
    parser.add_argument("--output", default="data/eval/results/offline_retrieval.json")
    args = parser.parse_args()

    settings = get_settings()
    init_db(settings)
    goldens = load_goldens(args.dataset)
    result = score_retrieval(HybridRetriever(settings), goldens)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
