from typing import List

class BaseChunker:
    """Every chunker must implement .chunk(text) -> List[str]."""

    def chunk(self, text: str) -> List[str]:
        raise NotImplementedError("Chunker must implement chunk()")
