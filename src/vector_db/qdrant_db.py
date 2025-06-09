"""
Qdrant vector database implementation.
"""

import logging
import uuid
from typing import List, Dict, Any, Optional

from .base import VectorDB

logger = logging.getLogger(__name__)

# Try to import Qdrant client
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct,
        Filter, FieldCondition, MatchValue
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    logger.warning("qdrant-client not installed. Install with: pip install qdrant-client")


class QdrantVectorDB(VectorDB):
    """
    Qdrant vector database implementation.
    
    Supports both local and cloud Qdrant instances.
    """
    
    def __init__(self,
                 url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 path: Optional[str] = None,
                 **kwargs):
        """
        Initialize Qdrant client.
        
        Args:
            url: URL of Qdrant instance (for cloud/remote)
            api_key: API key for authentication
            path: Path for local persistent storage
            **kwargs: Additional Qdrant client parameters
        """
        if not QDRANT_AVAILABLE:
            raise ImportError("qdrant-client is not installed. Install with: pip install qdrant-client")
        
        # Initialize client based on provided parameters
        if url:
            self.client = QdrantClient(url=url, api_key=api_key, **kwargs)
            self.mode = "remote"
        elif path:
            self.client = QdrantClient(path=path, **kwargs)
            self.mode = "local"
        else:
            # In-memory mode
            self.client = QdrantClient(":memory:", **kwargs)
            self.mode = "memory"
        
        logger.info(f"Initialized Qdrant client in {self.mode} mode")
    
    async def search(
        self,
        query_vector: List[float],
        collection_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        try:
            # Build Qdrant filter if provided
            qdrant_filter = None
            if filters:
                qdrant_filter = self._build_filter(filters)
            
            # Perform search
            results = self.client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=qdrant_filter,
                score_threshold=score_threshold,
                **kwargs
            )
            
            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "id": str(result.id),
                    "score": result.score,
                    "metadata": result.payload or {}
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching in collection {collection_name}: {e}")
            raise
    
    async def upsert(
        self,
        vectors: List[Dict[str, Any]],
        collection_name: str,
        **kwargs
    ) -> List[str]:
        """Insert or update vectors."""
        try:
            points = []
            ids = []
            
            for vector_data in vectors:
                vector_id = vector_data.get("id", str(uuid.uuid4()))
                ids.append(vector_id)
                
                point = PointStruct(
                    id=vector_id,
                    vector=vector_data["vector"],
                    payload=vector_data.get("metadata", {})
                )
                points.append(point)
            
            # Upsert points
            self.client.upsert(
                collection_name=collection_name,
                points=points,
                **kwargs
            )
            
            return ids
            
        except Exception as e:
            logger.error(f"Error upserting vectors to collection {collection_name}: {e}")
            raise
    
    async def delete(
        self,
        ids: List[str],
        collection_name: str,
        **kwargs
    ) -> bool:
        """Delete vectors by ID."""
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=ids,
                **kwargs
            )
            return True
            
        except Exception as e:
            logger.error(f"Error deleting vectors from collection {collection_name}: {e}")
            return False
    
    async def create_collection(
        self,
        collection_name: str,
        dimension: int,
        distance_metric: str = "cosine",
        **kwargs
    ) -> bool:
        """Create a new collection."""
        try:
            # Map distance metrics
            distance_map = {
                "cosine": Distance.COSINE,
                "dot": Distance.DOT,
                "euclidean": Distance.EUCLID
            }
            distance = distance_map.get(distance_metric, Distance.COSINE)
            
            # Check if collection already exists
            collections = self.client.get_collections().collections
            if any(col.name == collection_name for col in collections):
                logger.info(f"Collection {collection_name} already exists")
                return True
            
            # Create collection
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=dimension,
                    distance=distance
                ),
                **kwargs
            )
            
            logger.info(f"Created collection {collection_name} with dimension {dimension}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating collection {collection_name}: {e}")
            return False
    
    async def delete_collection(
        self,
        collection_name: str,
        **kwargs
    ) -> bool:
        """Delete a collection."""
        try:
            self.client.delete_collection(
                collection_name=collection_name,
                **kwargs
            )
            return True
            
        except Exception as e:
            logger.error(f"Error deleting collection {collection_name}: {e}")
            return False
    
    async def collection_exists(
        self,
        collection_name: str,
        **kwargs
    ) -> bool:
        """Check if collection exists."""
        try:
            collections = self.client.get_collections().collections
            return any(col.name == collection_name for col in collections)
            
        except Exception as e:
            logger.error(f"Error checking collection existence: {e}")
            return False
    
    async def get_collection_info(
        self,
        collection_name: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Get collection information."""
        try:
            info = self.client.get_collection(collection_name)
            
            return {
                "name": collection_name,
                "vector_count": info.vectors_count,
                "dimension": info.config.params.vectors.size,
                "distance_metric": str(info.config.params.vectors.distance),
                "status": info.status
            }
            
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            raise
    
    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """
        Build Qdrant filter from dictionary.
        
        Supports simple key-value matching. Override for more complex filtering.
        """
        conditions = []
        
        for key, value in filters.items():
            if isinstance(value, dict):
                # Handle range queries if needed
                # For now, skip complex filters
                continue
            else:
                # Simple equality filter
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                )
        
        if conditions:
            return Filter(must=conditions)
        return None
    
    async def batch_search(
        self,
        query_vectors: List[List[float]],
        collection_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[List[Dict[str, Any]]]:
        """Batch search optimization for Qdrant."""
        try:
            # Build filter once
            qdrant_filter = None
            if filters:
                qdrant_filter = self._build_filter(filters)
            
            # Qdrant supports batch search natively
            batch_results = self.client.search_batch(
                collection_name=collection_name,
                requests=[
                    {
                        "vector": vector,
                        "limit": top_k,
                        "filter": qdrant_filter,
                        **kwargs
                    }
                    for vector in query_vectors
                ]
            )
            
            # Format results
            formatted_results = []
            for results in batch_results:
                query_results = []
                for result in results:
                    query_results.append({
                        "id": str(result.id),
                        "score": result.score,
                        "metadata": result.payload or {}
                    })
                formatted_results.append(query_results)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in batch search: {e}")
            # Fall back to sequential search
            return await super().batch_search(
                query_vectors, collection_name, top_k, filters, **kwargs
            )
    
    async def health_check(self) -> Dict[str, Any]:
        """Check Qdrant health."""
        try:
            # Get cluster info
            info = self.client.get_collections()
            
            return {
                "status": "healthy",
                "service": "QdrantVectorDB",
                "mode": self.mode,
                "collections_count": len(info.collections),
                "collections": [col.name for col in info.collections]
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "service": "QdrantVectorDB",
                "mode": self.mode,
                "error": str(e)
            }