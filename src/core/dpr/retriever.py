"""
DPR-based retriever for efficient neural search.
"""

from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import uuid
import logging
from ..interfaces import VectorDB
from .encoders import DPRQueryEncoder, DPRPassageEncoder

logger = logging.getLogger(__name__)


class DPRRetriever:
    """
    Dense Passage Retriever combining query and passage encoders with vector search.
    
    This retriever uses separate encoders for queries and passages, following
    the DPR architecture for optimal retrieval performance.
    """
    
    def __init__(self,
                 query_encoder: DPRQueryEncoder,
                 passage_encoder: DPRPassageEncoder,
                 vector_db: VectorDB,
                 collection_name: str = "dpr_passages",
                 create_collection: bool = True):
        """
        Initialize the DPR retriever.
        
        Args:
            query_encoder: Encoder for queries
            passage_encoder: Encoder for passages
            vector_db: Vector database instance
            collection_name: Name of the collection to use
            create_collection: Whether to create collection if it doesn't exist
        """
        self.query_encoder = query_encoder
        self.passage_encoder = passage_encoder
        self.vector_db = vector_db
        self.collection_name = collection_name
        
        if create_collection:
            self._ensure_collection()
        
    async def _ensure_collection(self):
        """Ensure the collection exists with proper configuration."""
        try:
            await self.vector_db.create_collection(
                collection_name=self.collection_name,
                dimension=self.passage_encoder.embedding_dim,
                distance_metric="dot"  # DPR uses dot product
            )
            logger.info(f"Ensured collection {self.collection_name} exists")
        except Exception as e:
            logger.warning(f"Collection {self.collection_name} may already exist: {e}")
    
    async def index_passages(self,
                           passages: List[str],
                           metadata: Optional[List[Dict[str, Any]]] = None,
                           batch_size: int = 100,
                           show_progress: bool = False) -> List[str]:
        """
        Index passages with their metadata.
        
        Args:
            passages: List of passage texts
            metadata: Optional list of metadata dicts (one per passage)
            batch_size: Batch size for encoding and uploading
            show_progress: Whether to show progress
            
        Returns:
            List of generated passage IDs
        """
        if metadata is None:
            metadata = [{}] * len(passages)
        elif len(metadata) != len(passages):
            raise ValueError(f"Number of metadata items ({len(metadata)}) must match passages ({len(passages)})")
        
        # Encode all passages
        logger.info(f"Encoding {len(passages)} passages...")
        passage_embeddings = self.passage_encoder.encode(
            passages, 
            batch_size=batch_size,
            show_progress=show_progress
        )
        
        # Prepare vectors for upload
        vectors = []
        passage_ids = []
        
        for i, (embedding, meta) in enumerate(zip(passage_embeddings, metadata)):
            passage_id = str(uuid.uuid4())
            passage_ids.append(passage_id)
            
            vectors.append({
                "id": passage_id,
                "vector": embedding.tolist(),
                "metadata": {
                    **meta,
                    "passage_text": passages[i],
                    "passage_index": i
                }
            })
        
        # Upload to vector DB in batches
        logger.info(f"Uploading {len(vectors)} vectors to vector database...")
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            await self.vector_db.upsert(
                vectors=batch,
                collection_name=self.collection_name
            )
        
        logger.info(f"Successfully indexed {len(passages)} passages")
        return passage_ids
    
    async def search(self,
                   query: str,
                   top_k: int = 10,
                   filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for relevant passages given a query.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of results with passage text, score, and metadata
        """
        # Encode query
        query_embedding = self.query_encoder.encode(query)[0]
        
        # Use embedding search method
        return await self.search_with_embedding(query_embedding, top_k, filters)
    
    async def search_with_embedding(self,
                                  embedding: np.ndarray,
                                  top_k: int = 10,
                                  filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for relevant passages given a pre-computed embedding.
        
        Args:
            embedding: Query embedding vector
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of results with passage text, score, and metadata
        """
        # Search in vector DB
        results = await self.vector_db.search(
            query_vector=embedding.tolist(),
            collection_name=self.collection_name,
            top_k=top_k,
            filters=filters
        )
        
        # Format results
        formatted_results = []
        for result in results:
            payload = result.get("metadata", {})
            formatted_results.append({
                "passage": payload.get("passage_text", ""),
                "score": result.get("score", 0.0),
                "metadata": {k: v for k, v in payload.items() 
                           if k != "passage_text"}
            })
        
        return formatted_results
    
    async def batch_search(self,
                         queries: List[str],
                         top_k: int = 10,
                         filters: Optional[Dict[str, Any]] = None) -> List[List[Dict[str, Any]]]:
        """
        Search for multiple queries in batch.
        
        Args:
            queries: List of search queries
            top_k: Number of results per query
            filters: Optional metadata filters
            
        Returns:
            List of result lists (one per query)
        """
        # Encode all queries
        query_embeddings = self.query_encoder.encode(queries)
        
        # Search for each query
        all_results = []
        for embedding in query_embeddings:
            results = await self.search_with_embedding(embedding, top_k, filters)
            all_results.append(results)
        
        return all_results
    
    async def delete_by_metadata(self,
                               filters: Dict[str, Any]) -> bool:
        """
        Delete passages matching the given metadata filters.
        
        Args:
            filters: Metadata filters to match
            
        Returns:
            True if successful
        """
        # First search to get IDs
        results = await self.vector_db.search(
            query_vector=[0.0] * self.passage_encoder.embedding_dim,  # Dummy vector
            collection_name=self.collection_name,
            top_k=10000,  # Large number to get all matches
            filters=filters
        )
        
        if not results:
            return True
        
        # Extract IDs
        ids_to_delete = [r.get("id") for r in results if r.get("id")]
        
        if ids_to_delete:
            return await self.vector_db.delete(
                ids=ids_to_delete,
                collection_name=self.collection_name
            )
        
        return True