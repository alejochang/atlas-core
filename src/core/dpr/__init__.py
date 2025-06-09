"""Dense Passage Retrieval components."""

from .encoders import DPRQueryEncoder, DPRPassageEncoder, DualEncoder
from .retriever import DPRRetriever
from .training import DPRTrainer

__all__ = [
    "DPRQueryEncoder",
    "DPRPassageEncoder", 
    "DualEncoder",
    "DPRRetriever",
    "DPRTrainer"
]