"""Sentence Transformer embedding implementation."""

import asyncio
from typing import List, Optional
import logging
import numpy as np

from .base import EmbeddingModel

logger = logging.getLogger(__name__)

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")


class SentenceTransformerEmbedding(EmbeddingModel):
    """
    Embedding model using sentence-transformers library.
    
    Supports a wide variety of pre-trained models from HuggingFace.
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        cache_folder: Optional[str] = None,
        normalize_embeddings: bool = True
    ):
        """
        Initialize sentence transformer model.
        
        Args:
            model_name: Name of the model from HuggingFace
            device: Device to run on (cuda/cpu)
            cache_folder: Folder to cache models
            normalize_embeddings: Whether to L2 normalize embeddings
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is not installed")
        
        self.model_name_str = model_name
        self.normalize_embeddings = normalize_embeddings
        
        # Load model
        logger.info(f"Loading sentence transformer model: {model_name}")
        self.model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=cache_folder
        )
        
        # Get embedding dimension
        self._dimension = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Model loaded. Embedding dimension: {self._dimension}")
    
    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            self._embed_sync,
            text
        )
        return embedding.tolist()
    
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            self._embed_batch_sync,
            texts
        )
        return embeddings.tolist()
    
    def _embed_sync(self, text: str) -> np.ndarray:
        """Synchronous embedding for single text."""
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings
        )
        return embedding
    
    def _embed_batch_sync(self, texts: List[str]) -> np.ndarray:
        """Synchronous embedding for batch of texts."""
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            batch_size=32,
            show_progress_bar=False
        )
        return embeddings
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self._dimension
    
    @property
    def model_name(self) -> str:
        """Get model name."""
        return self.model_name_str
    
    def get_max_seq_length(self) -> int:
        """Get maximum sequence length for the model."""
        return self.model.max_seq_length