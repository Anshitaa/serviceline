"""Load SOP documents and cut them into retrievable chunks (one per section, long sections split on bullets)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 900


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str  # file name
    doc_title: str
    heading: str
    text: str

    @property
    def embed_text(self) -> str:
        return f"{self.doc_title}\n{self.heading}\n{self.text}"


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    parts, cur = [], ""
    for block in re.split(r"\n(?=\s*[-*] )|\n\n", text):
        if cur and len(cur) + len(block) > MAX_CHARS:
            parts.append(cur.strip())
            cur = ""
        cur += block + "\n"
    if cur.strip():
        parts.append(cur.strip())
    return parts


def chunk_markdown(source: str, md: str) -> list[Chunk]:
    title_m = re.search(r"^#\s+(.+)$", md, re.M)
    title = title_m.group(1).strip() if title_m else source
    body = md[title_m.end():] if title_m else md
    sections = re.split(r"^##\s+(.+)$", body, flags=re.M)
    # re.split with a capture group: [intro, heading1, text1, heading2, text2, ...]
    pairs = [("Overview", sections[0])] + list(zip(sections[1::2], sections[2::2]))
    chunks: list[Chunk] = []
    for heading, text in pairs:
        text = text.strip()
        if not text:
            continue
        for i, piece in enumerate(_split_long(text)):
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, doc_title=title,
                                heading=heading.strip() if i == 0 else f"{heading.strip()} (cont.)", text=piece))
    return chunks


def load_docs(folder: str | Path) -> list[Chunk]:
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".md", ".txt"))
    if not files:
        raise FileNotFoundError(f"no .md or .txt documents in {folder}")
    chunks: list[Chunk] = []
    for f in files:
        chunks += chunk_markdown(f.name, f.read_text())
    return chunks
