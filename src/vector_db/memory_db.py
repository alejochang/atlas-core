"""
In-memory vector database for testing and development.
"""

import numpy as np
from typing import List, Dict, Any, Optional
import uuid
import logging
from .base import VectorDB

logger = logging.getLogger(__name__)


class InMemoryVectorDB(VectorDB):
    """
    Simple in-memory vector database implementation.
    
    Useful for testing, development, and small-scale applications.
    """
    
    def __init__(self):
        """Initialize in-memory storage."""
        self.collections: Dict[str, Dict[str, Any]] = {}
        logger.info("Initialized in-memory vector database")
    
    async def search(
        self,
        query_vector: List[float],
        collection_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors using cosine similarity."""
        if collection_name not in self.collections:
            return []
        
        collection = self.collections[collection_name]
        if not collection["vectors"]:
            return []
        
        # Convert query to numpy array
        query_np = np.array(query_vector)
        
        # Calculate similarities
        results = []
        for vec_id, vec_data in collection["vectors"].items():
            # Apply filters if provided
            if filters:
                metadata = vec_data["metadata"]
                if not all(metadata.get(k) == v for k, v in filters.items()):
                    continue
            
            # Calculate similarity based on distance metric
            vector_np = np.array(vec_data["vector"])
            
            if collection["distance_metric"] == "cosine":
                # Cosine similarity
                similarity = np.dot(query_np, vector_np) / (
                    np.linalg.norm(query_np) * np.linalg.norm(vector_np)
                )
            elif collection["distance_metric"] == "dot":
                # Dot product
                similarity = np.dot(query_np, vector_np)
            else:  # euclidean
                # Convert distance to similarity (negative distance)
                similarity = -np.linalg.norm(query_np - vector_np)
            
            results.append({
                "id": vec_id,
                "score": float(similarity),
                "metadata": vec_data["metadata"]
            })
        
        # Sort by score (descending) and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    async def upsert(
        self,
        vectors: List[Dict[str, Any]],
        collection_name: str,
        **kwargs
    ) -> List[str]:
        """Insert or update vectors."""
        if collection_name not in self.collections:
            raise ValueError(f"Collection {collection_name} does not exist")
        
        collection = self.collections[collection_name]
        ids = []
        
        for vector_data in vectors:
            vec_id = vector_data.get("id", str(uuid.uuid4()))
            ids.append(vec_id)
            
            # Validate dimension
            if len(vector_data["vector"]) != collection["dimension"]:
                raise ValueError(
                    f"Vector dimension {len(vector_data['vector'])} does not match "
                    f"collection dimension {collection['dimension']}"
                )
            
            collection["vectors"][vec_id] = {
                "vector": vector_data["vector"],
                "metadata": vector_data.get("metadata", {})
            }
        
        return ids
    
    async def delete(
        self,
        ids: List[str],
        collection_name: str,
        **kwargs
    ) -> bool:
        """Delete vectors by ID."""
        if collection_name not in self.collections:
            return False
        
        collection = self.collections[collection_name]
        for vec_id in ids:
            collection["vectors"].pop(vec_id, None)
        
        return True
    
    async def create_collection(
        self,
        collection_name: str,
        dimension: int,
        distance_metric: str = "cosine",
        **kwargs
    ) -> bool:
        """Create a new collection."""
        if collection_name in self.collections:
            logger.info(f"Collection {collection_name} already exists")
            return True
        
        self.collections[collection_name] = {
            "dimension": dimension,
            "distance_metric": distance_metric,
            "vectors": {},
            "metadata": kwargs
        }
        
        logger.info(f"Created collection {collection_name}")
        return True
    
    async def delete_collection(
        self,
        collection_name: str,
        **kwargs
    ) -> bool:
        """Delete a collection."""
        if collection_name in self.collections:
            del self.collections[collection_name]
            return True
        return False
    
    async def collection_exists(
        self,
        collection_name: str,
        **kwargs
    ) -> bool:
        """Check if collection exists."""
        return collection_name in self.collections
    
    async def get_collection_info(
        self,
        collection_name: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Get collection information."""
        if collection_name not in self.collections:
            raise ValueError(f"Collection {collection_name} does not exist")
        
        collection = self.collections[collection_name]
        return {
            "name": collection_name,
            "vector_count": len(collection["vectors"]),
            "dimension": collection["dimension"],
            "distance_metric": collection["distance_metric"],
            "metadata": collection["metadata"]
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Check health status."""
        return {
            "status": "healthy",
            "service": "InMemoryVectorDB",
            "collections_count": len(self.collections),
            "collections": list(self.collections.keys())
        }