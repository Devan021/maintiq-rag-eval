from __future__ import annotations

import argparse
import json

from maintiq.db import init_db
from maintiq.ingestion import IngestionService
from maintiq.settings import get_settings


def ingest_main() -> None:
    parser = argparse.ArgumentParser(description="Ingest markdown maintenance documents.")
    parser.add_argument("path", nargs="?", default="data/sample_corpus")
    args = parser.parse_args()

    settings = get_settings()
    init_db(settings)
    report = IngestionService(settings).ingest_directory(args.path)
    print(
        json.dumps(
            {
                "documents": report.documents,
                "chunks": report.chunks,
                "source_paths": report.source_paths,
            },
            indent=2,
        )
    )
