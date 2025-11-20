from typing import List
from chunkers.base_chunker import BaseChunker
from logger import log


class SimpleChunker(BaseChunker):
    def __init__(self, chunk_size=500, overlap=100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> List[str]:
        log(f"Chunking text ({len(text)} characters) "
            f"-> chunk_size={self.chunk_size}, overlap={self.overlap}")

        words = text.split()
        total_words = len(words)
        log(f"-> Split into {total_words} words")

        if total_words == 0:
            log("No text to chunk - returning empty list")
            return []

        chunks = []
        i = 0

        while i < total_words:
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            i += max(1, self.chunk_size - self.overlap)

        log(f"Chunking complete -> produced {len(chunks)} chunks")

        return chunks
