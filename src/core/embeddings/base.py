"""Base embedding model interface."""

from abc import ABC, abstractmethod
from typing import List, Union
import numpy as np


class EmbeddingModel(ABC):
    """
    Abstract base class for embedding models.
    
    This interface is simpler than the one in core.interfaces,
    focusing specifically on text embeddings.
    """
    
    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list of floats
        """
        pass
    
    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        pass
    
    @property
    def model_name(self) -> str:
        """Get the name of the embedding model."""
        return self.__class__.__name__
    
    def normalize(self, embeddings: Union[List[float], np.ndarray]) -> np.ndarray:
        """
        L2 normalize embeddings.
        
        Args:
            embeddings: Single embedding or array of embeddings
            
        Returns:
            Normalized embeddings
        """
        embeddings = np.array(embeddings)
        if embeddings.ndim == 1:
            # Single embedding
            norm = np.linalg.norm(embeddings)
            if norm > 0:
                embeddings = embeddings / norm
        else:
            # Batch of embeddings
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-10)  # Add small epsilon to avoid division by zero
        
        return embeddings