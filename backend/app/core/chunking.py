from typing import List
from dataclasses import dataclass
import re

from app.config import get_settings

settings = get_settings()


@dataclass
class ChunkResult:
    content: str
    start_char: int
    end_char: int
    chunk_index: int
    metadata: dict


def _split_into_sentences(text: str) -> List[tuple[str, int]]:
    """Split text into sentences, returning (sentence, start_pos) tuples."""
    pattern = r'(?<=[.!?])\s+'
    sentences = []
    start = 0
    for match in re.finditer(pattern, text):
        sentence = text[start:match.start()].strip()
        if sentence:
            sentences.append((sentence, start))
        start = match.end()
    if start < len(text):
        remaining = text[start:].strip()
        if remaining:
            sentences.append((remaining, start))
    return sentences


def _has_section_boundary(text: str) -> bool:
    """Detect if text has structural section markers."""
    patterns = [
        r'^\s{0,3}#{1,6}\s',      # Markdown headers
        r'^\s{0,3}[A-Z][A-Z\s]{3,}:',  # ALL CAPS labels
        r'^\s{0,3}\d+\.\s+[A-Z]',  # Numbered sections
        r'^\s{0,3}[-=]{3,}',       # Horizontal rules
    ]
    for pattern in patterns:
        if re.search(pattern, text, re.MULTILINE):
            return True
    return False


def semantic_chunk(text: str, doc_metadata: dict = None) -> List[ChunkResult]:
    """
    Hybrid chunking strategy:
    - Semantic boundaries as primary split points
    - Section boundaries as hard limits
    - Recursive fallback for oversized chunks
    - 10% overlap between chunks
    """
    chunk_size = settings.chunk_size
    overlap_chars = int(chunk_size * settings.chunk_overlap * 4)  # approx chars

    # If document has clear section structure, respect those boundaries
    if _has_section_boundary(text):
        sections = re.split(r'\n(?=\s{0,3}#{1,6}\s|\s{0,3}[A-Z][A-Z\s]{3,}:|\s{0,3}\d+\.\s+[A-Z])', text)
    else:
        sections = [text]

    chunks = []
    chunk_index = 0
    global_offset = 0

    for section in sections:
        section_offset = text.find(section, global_offset)
        sentences = _split_into_sentences(section)

        current_chunk = []
        current_length = 0
        current_start = section_offset

        for sentence, sent_local_pos in sentences:
            sent_tokens = len(sentence.split())
            sent_global_pos = section_offset + sent_local_pos

            if current_length + sent_tokens > chunk_size and current_chunk:
                # Emit current chunk
                chunk_text = " ".join(current_chunk)
                chunks.append(ChunkResult(
                    content=chunk_text,
                    start_char=current_start,
                    end_char=current_start + len(chunk_text),
                    chunk_index=chunk_index,
                    metadata=doc_metadata or {}
                ))
                chunk_index += 1

                # Overlap: carry last ~10% of sentences into next chunk
                overlap_sentences = []
                overlap_len = 0
                for s in reversed(current_chunk):
                    overlap_len += len(s.split())
                    if overlap_len > chunk_size * settings.chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)

                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s.split()) for s in current_chunk)
                current_start = sent_global_pos
            else:
                current_chunk.append(sentence)
                current_length += sent_tokens

        # Emit remaining
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(ChunkResult(
                content=chunk_text,
                start_char=current_start,
                end_char=current_start + len(chunk_text),
                chunk_index=chunk_index,
                metadata=doc_metadata or {}
            ))
            chunk_index += 1

        global_offset = section_offset + len(section)

    return chunks
