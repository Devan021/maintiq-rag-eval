from pathlib import Path

from maintiq.chunking import chunk_document, parse_markdown_file
from maintiq.settings import Settings


def test_markdown_frontmatter_and_sections_are_preserved(tmp_path: Path) -> None:
    source = tmp_path / "pump.md"
    source.write_text(
        """---
document_id: pump_test
title: Pump Test SOP
asset_id: PUMP-TEST
doc_type: sop
---

# Pump Test SOP

## Safety

Apply lockout/tagout before work.

## Restart

Verify pressure before handoff.
""",
        encoding="utf-8",
    )
    settings = Settings(chunk_size=120, chunk_overlap=20)
    document = parse_markdown_file(source)
    chunks = chunk_document(document, settings)

    assert document.id == "pump_test"
    assert document.asset_id == "PUMP-TEST"
    assert chunks
    assert any("Safety" in chunk.section_path for chunk in chunks)
