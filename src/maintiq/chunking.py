from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from maintiq.settings import Settings
from maintiq.utils import normalize_asset_id

FRONTMATTER_RE = re.compile(r"\A---\s*\n(?P<meta>.*?)\n---\s*\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class RawDocument:
    id: str
    title: str
    source_path: str
    asset_id: str | None
    doc_type: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    asset_id: str | None
    doc_type: str
    section_path: str
    chunk_index: int
    content: str
    metadata: dict[str, Any]


def parse_markdown_file(path: str | Path) -> RawDocument:
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    metadata, body = _split_frontmatter(raw)
    title = metadata.get("title") or _first_heading(body) or path.stem.replace("_", " ").title()
    doc_id = metadata.get("document_id") or _stable_id(path.stem)
    asset_id = normalize_asset_id(metadata.get("asset_id"))
    doc_type = str(metadata.get("doc_type") or "knowledge_base").strip().lower()
    metadata = {
        **metadata,
        "title": title,
        "source_path": path.as_posix(),
    }
    return RawDocument(
        id=doc_id,
        title=title,
        source_path=path.as_posix(),
        asset_id=asset_id,
        doc_type=doc_type,
        content=body.strip(),
        metadata=metadata,
    )


def chunk_document(document: RawDocument, settings: Settings) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " "],
    )
    langchain_docs = splitter.create_documents([document.content], metadatas=[document.metadata])
    headings = _heading_positions(document.content)
    chunks: list[Chunk] = []

    for index, lc_doc in enumerate(langchain_docs):
        content = lc_doc.page_content.strip()
        if not content:
            continue
        start_index = int(lc_doc.metadata.get("start_index") or 0)
        end_index = start_index + len(lc_doc.page_content)
        section_path = _section_path_for_chunk(headings, start_index, end_index) or document.title
        chunk_id = hashlib.sha1(f"{document.id}:{index}:{content}".encode()).hexdigest()[:24]
        chunks.append(
            Chunk(
                id=chunk_id,
                document_id=document.id,
                asset_id=document.asset_id,
                doc_type=document.doc_type,
                section_path=section_path,
                chunk_index=index,
                content=content,
                metadata={
                    **document.metadata,
                    "chunk_index": index,
                    "section_path": section_path,
                },
            )
        )
    return chunks


def _split_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    match = FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    metadata: dict[str, str] = {}
    for line in match.group("meta").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip().strip('"')
    return metadata, raw[match.end() :]


def _first_heading(text: str) -> str | None:
    match = HEADING_RE.search(text)
    return match.group(2).strip() if match else None


def _stable_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _heading_positions(text: str) -> list[tuple[int, int, str]]:
    headings: list[tuple[int, int, str]] = []
    for match in HEADING_RE.finditer(text):
        headings.append((match.start(), len(match.group(1)), match.group(2).strip()))
    return headings


def _section_path_for(headings: list[tuple[int, int, str]], position: int) -> str | None:
    active: list[tuple[int, str]] = []
    for heading_position, level, title in headings:
        if heading_position > position:
            break
        active = [
            (existing_level, existing_title)
            for existing_level, existing_title in active
            if existing_level < level
        ]
        active.append((level, title))
    if not active:
        return None
    return " > ".join(title for _, title in active)


def _section_path_for_chunk(
    headings: list[tuple[int, int, str]],
    start_position: int,
    end_position: int,
) -> str | None:
    headings_inside = [
        heading for heading in headings if start_position <= heading[0] <= end_position
    ]
    if headings_inside:
        target = next(
            (heading for heading in headings_inside if heading[1] > 1),
            headings_inside[0],
        )
        return _section_path_for(headings, target[0])
    return _section_path_for(headings, start_position)
