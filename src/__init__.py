"""
Atlas Core - A framework for building production RAG applications.
"""

__version__ = "0.1.0"

from .core.atlas_core import AtlasCore
from .pipelines.rag import RAGPipeline
from .pipelines.reasoning import ReasoningPipeline

__all__ = ["AtlasCore", "RAGPipeline", "ReasoningPipeline"]