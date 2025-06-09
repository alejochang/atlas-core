"""
Core interfaces and base classes for the Atlas framework.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import uuid


@dataclass
class Document:
    """Represents a document in the system."""
    id: str
    content: str
    metadata: Dict[str, Any]
    created_at: datetime
    tenant_id: Optional[str] = None
    
    @classmethod
    def create(cls, content: str, metadata: Optional[Dict[str, Any]] = None, tenant_id: Optional[str] = None) -> "Document":
        """Create a new document with auto-generated ID."""
        return cls(
            id=str(uuid.uuid4()),
            content=content,
            metadata=metadata or {},
            created_at=datetime.utcnow(),
            tenant_id=tenant_id
        )


@dataclass
class ContextItem:
    """Represents a retrieved context item."""
    content: str
    relevance: float
    metadata: Dict[str, Any]
    source: str
    item_id: Optional[str] = None


@dataclass
class ProcessingResult:
    """Result of processing a query through the framework."""
    content: str
    execution_path: str
    confidence: float
    metadata: Dict[str, Any]
    reasoning: Optional[Dict[str, Any]] = None
    retrieval_results: Optional[List[Dict[str, Any]]] = None
    performance_metrics: Optional[Dict[str, Any]] = None


class ProcessingStep(ABC):
    """Base class for individual processing steps in a pipeline."""
    
    def __init__(self, name: str):
        self.name = name
        self.metrics = {}
    
    @abstractmethod
    async def process(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the input data and return results.
        
        Args:
            input_data: The data to process
            context: Shared context across pipeline steps
            
        Returns:
            Processed data dictionary
        """
        pass
    
    async def __call__(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Callable interface for the step."""
        import time
        start_time = time.time()
        
        try:
            result = await self.process(input_data, context)
            self.metrics['last_duration'] = time.time() - start_time
            self.metrics['last_success'] = True
            return result
        except Exception as e:
            self.metrics['last_duration'] = time.time() - start_time
            self.metrics['last_success'] = False
            self.metrics['last_error'] = str(e)
            raise


class Pipeline(ABC):
    """Base class for processing pipelines."""
    
    def __init__(self, name: str, steps: Optional[List[ProcessingStep]] = None):
        self.name = name
        self.steps = steps or []
        self.metrics = {}
    
    def add_step(self, step: ProcessingStep) -> "Pipeline":
        """Add a processing step to the pipeline."""
        self.steps.append(step)
        return self
    
    async def execute(self, input_data: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute the pipeline with the given input.
        
        Args:
            input_data: Initial input data
            context: Optional shared context
            
        Returns:
            Final processed result
        """
        context = context or {}
        current_data = input_data
        
        for step in self.steps:
            current_data = await step(current_data, context)
        
        return current_data
    
    @abstractmethod
    async def process_query(self, query: str, **kwargs) -> ProcessingResult:
        """
        Main entry point for processing a query.
        
        Args:
            query: The user query
            **kwargs: Additional parameters
            
        Returns:
            ProcessingResult with the answer and metadata
        """
        pass


class VectorDB(ABC):
    """Abstract interface for vector databases."""
    
    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        collection_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        pass
    
    @abstractmethod
    async def upsert(
        self,
        vectors: List[Dict[str, Any]],
        collection_name: str
    ) -> List[str]:
        """Insert or update vectors."""
        pass
    
    @abstractmethod
    async def delete(
        self,
        ids: List[str],
        collection_name: str
    ) -> bool:
        """Delete vectors by ID."""
        pass
    
    @abstractmethod
    async def create_collection(
        self,
        collection_name: str,
        dimension: int,
        **kwargs
    ) -> bool:
        """Create a new collection."""
        pass


class EmbeddingModel(ABC):
    """Abstract interface for embedding models."""
    
    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        pass
    
    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimension of embeddings."""
        pass


class LLM(ABC):
    """Abstract interface for language models."""
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """Generate text from a prompt."""
        pass
    
    @abstractmethod
    async def generate_with_context(
        self,
        query: str,
        context: List[str],
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """Generate text using query and context."""
        pass