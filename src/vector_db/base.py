"""Base vector database interface."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class VectorDB(ABC):
    """
    Abstract base class for vector database implementations.
    
    This interface defines the contract that all vector database
    implementations must follow.
    """
    
    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        collection_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in a collection.
        
        Args:
            query_vector: The query vector to search with
            collection_name: Name of the collection to search in
            top_k: Number of results to return
            filters: Optional metadata filters
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            List of results, each containing:
                - id: Vector ID
                - score: Similarity score
                - metadata: Associated metadata
        """
        pass
    
    @abstractmethod
    async def upsert(
        self,
        vectors: List[Dict[str, Any]],
        collection_name: str,
        **kwargs
    ) -> List[str]:
        """
        Insert or update vectors in a collection.
        
        Args:
            vectors: List of vectors to upsert, each containing:
                - id: Unique identifier
                - vector: The embedding vector
                - metadata: Associated metadata
            collection_name: Name of the collection
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            List of IDs of the upserted vectors
        """
        pass
    
    @abstractmethod
    async def delete(
        self,
        ids: List[str],
        collection_name: str,
        **kwargs
    ) -> bool:
        """
        Delete vectors by their IDs.
        
        Args:
            ids: List of vector IDs to delete
            collection_name: Name of the collection
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    async def create_collection(
        self,
        collection_name: str,
        dimension: int,
        distance_metric: str = "cosine",
        **kwargs
    ) -> bool:
        """
        Create a new collection.
        
        Args:
            collection_name: Name of the collection to create
            dimension: Dimension of vectors in this collection
            distance_metric: Distance metric to use (cosine, dot, euclidean)
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    async def delete_collection(
        self,
        collection_name: str,
        **kwargs
    ) -> bool:
        """
        Delete an entire collection.
        
        Args:
            collection_name: Name of the collection to delete
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    async def collection_exists(
        self,
        collection_name: str,
        **kwargs
    ) -> bool:
        """
        Check if a collection exists.
        
        Args:
            collection_name: Name of the collection
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            True if collection exists, False otherwise
        """
        pass
    
    @abstractmethod
    async def get_collection_info(
        self,
        collection_name: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Get information about a collection.
        
        Args:
            collection_name: Name of the collection
            **kwargs: Additional implementation-specific parameters
            
        Returns:
            Dictionary containing collection information
        """
        pass
    
    async def batch_search(
        self,
        query_vectors: List[List[float]],
        collection_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[List[Dict[str, Any]]]:
        """
        Batch search for multiple query vectors.
        
        Default implementation calls search() for each vector.
        Subclasses can override for more efficient batch processing.
        
        Args:
            query_vectors: List of query vectors
            collection_name: Name of the collection
            top_k: Number of results per query
            filters: Optional metadata filters
            **kwargs: Additional parameters
            
        Returns:
            List of result lists (one per query)
        """
        results = []
        for vector in query_vectors:
            result = await self.search(
                query_vector=vector,
                collection_name=collection_name,
                top_k=top_k,
                filters=filters,
                **kwargs
            )
            results.append(result)
        return results
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Check the health of the vector database connection.
        
        Returns:
            Dictionary with health status information
        """
        try:
            # Try to list collections as a basic health check
            # Subclasses can override with more specific checks
            await self.get_collection_info("_health_check_")
            return {"status": "healthy", "service": self.__class__.__name__}
        except Exception as e:
            return {
                "status": "unhealthy",
                "service": self.__class__.__name__,
                "error": str(e)
            }