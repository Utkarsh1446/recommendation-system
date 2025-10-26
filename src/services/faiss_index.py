"""
FAISS vector index management for semantic search.
"""
import json
import faiss
import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path
from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class FAISSIndex:
    """Manages FAISS index for content embeddings."""

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.id_map: Dict[int, int] = {}  # Maps FAISS index position to content ID
        self.dimension = 384  # Default for all-MiniLM-L6-v2

    def build(self, embeddings: List[List[float]], content_ids: List[int]):
        """
        Build a new FAISS index from embeddings.

        Args:
            embeddings: List of embedding vectors
            content_ids: Corresponding content IDs
        """
        if not embeddings:
            logger.warning("No embeddings provided to build index")
            return

        embeddings_array = np.array(embeddings, dtype=np.float32)
        self.dimension = embeddings_array.shape[1]

        # Use IndexFlatIP for cosine similarity (after L2 normalization)
        self.index = faiss.IndexFlatIP(self.dimension)

        # Normalize vectors for cosine similarity
        faiss.normalize_L2(embeddings_array)
        self.index.add(embeddings_array)

        # Build ID map
        self.id_map = {i: content_ids[i] for i in range(len(content_ids))}

        logger.info(f"Built FAISS index with {len(content_ids)} vectors")

    def add(self, embedding: List[float], content_id: int):
        """
        Add a single embedding to the index.

        Args:
            embedding: Embedding vector
            content_id: Content ID
        """
        if self.index is None:
            # Initialize index on first add
            self.dimension = len(embedding)
            self.index = faiss.IndexFlatIP(self.dimension)

        embedding_array = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(embedding_array)
        self.index.add(embedding_array)

        # Update ID map
        idx_position = self.index.ntotal - 1
        self.id_map[idx_position] = content_id

    def search(self, query_embedding: List[float], k: int = 10) -> List[Tuple[int, float]]:
        """
        Search for nearest neighbors.

        Args:
            query_embedding: Query vector
            k: Number of results to return

        Returns:
            List of (content_id, similarity_score) tuples
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Index is empty")
            return []

        query_array = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_array)

        distances, indices = self.index.search(query_array, k)

        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx == -1:  # FAISS returns -1 for missing results
                continue
            content_id = self.id_map.get(idx)
            if content_id is not None:
                results.append((content_id, float(score)))

        return results

    def save(self):
        """Save index and ID map to disk."""
        if self.index is None:
            logger.warning("No index to save")
            return

        index_path = Path(settings.faiss_index_path)
        id_map_path = Path(settings.faiss_id_map_path)

        index_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path))
        with open(id_map_path, "w") as f:
            json.dump(self.id_map, f)

        logger.info(f"Saved FAISS index to {index_path}")

    def load(self):
        """Load index and ID map from disk."""
        index_path = Path(settings.faiss_index_path)
        id_map_path = Path(settings.faiss_id_map_path)

        if not index_path.exists():
            logger.warning(f"Index file not found at {index_path}")
            return

        self.index = faiss.read_index(str(index_path))
        with open(id_map_path, "r") as f:
            # JSON keys are strings, convert back to int
            self.id_map = {int(k): v for k, v in json.load(f).items()}

        logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")


# Global index instance
_faiss_index: Optional[FAISSIndex] = None


def get_faiss_index() -> FAISSIndex:
    """Get or create the global FAISS index instance."""
    global _faiss_index
    if _faiss_index is None:
        _faiss_index = FAISSIndex()
        # Try to load existing index
        try:
            _faiss_index.load()
        except Exception as e:
            logger.warning(f"Could not load existing index: {e}")
    return _faiss_index
