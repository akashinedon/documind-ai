"""
Embeddings Module - Runs Locally (FREE)
"""

from typing import List
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class LocalEmbeddings(Embeddings):
    """Local embeddings using Sentence Transformers (no API needed)."""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        logger.info(f"Loading embedding model: {self.model_name}")
        
        self.model = SentenceTransformer(self.model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Embedding model loaded: dim={self.dimension}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> LocalEmbeddings:
    """Get cached embeddings instance."""
    return LocalEmbeddings()