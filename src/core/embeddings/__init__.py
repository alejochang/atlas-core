"""Embedding model implementations."""

from .base import EmbeddingModel
from .sentence_transformer import SentenceTransformerEmbedding

__all__ = ["EmbeddingModel", "SentenceTransformerEmbedding"]