"""
Retrieval components for RAG pipelines.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import logging

from ...core.dpr import DPRRetriever
from ...core.embeddings import EmbeddingModel
from ...vector_db.base import VectorDB

logger = logging.getLogger(__name__)


class Retriever:
    """
    Unified retriever interface supporting multiple retrieval strategies.
    
    Can use DPR, standard embeddings, or hybrid retrieval approaches.
    """
    
    def __init__(
        self,
        vector_db: Optional[VectorDB] = None,
        dpr_retriever: Optional[DPRRetriever] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        retrieval_strategy: str = "dense"
    ):
        """
        Initialize retriever.
        
        Args:
            vector_db: Vector database for standard retrieval
            dpr_retriever: DPR retriever for neural search
            embedding_model: Embedding model for standard retrieval
            retrieval_strategy: Strategy to use ("dense", "dpr", "hybrid")
        """
        self.vector_db = vector_db
        self.dpr_retriever = dpr_retriever
        self.embedding_model = embedding_model
        self.retrieval_strategy = retrieval_strategy
        
        # Validate configuration
        if retrieval_strategy == "dpr" and not dpr_retriever:
            raise ValueError("DPR retriever required for DPR strategy")
        elif retrieval_strategy == "dense" and not (vector_db and embedding_model):
            raise ValueError("Vector DB and embedding model required for dense strategy")
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Optional metadata filters
            collection_name: Optional collection to search
            **kwargs: Additional parameters
            
        Returns:
            List of search results
        """
        if self.retrieval_strategy == "dpr":
            return await self._dpr_search(query, top_k, filters, **kwargs)
        elif self.retrieval_strategy == "dense":
            return await self._dense_search(query, top_k, filters, collection_name, **kwargs)
        elif self.retrieval_strategy == "hybrid":
            return await self._hybrid_search(query, top_k, filters, collection_name, **kwargs)
        else:
            raise ValueError(f"Unknown retrieval strategy: {self.retrieval_strategy}")
    
    async def _dpr_search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search using DPR retriever."""
        if not self.dpr_retriever:
            raise RuntimeError("DPR retriever not configured")
        
        results = await self.dpr_retriever.search(
            query=query,
            top_k=top_k,
            filters=filters
        )
        
        # Standardize output format
        formatted_results = []
        for result in results:
            formatted_results.append({
                "text": result.get("passage", ""),
                "score": result.get("score", 0.0),
                "metadata": result.get("metadata", {})
            })
        
        return formatted_results
    
    async def _dense_search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search using standard dense embeddings."""
        if not self.vector_db or not self.embedding_model:
            raise RuntimeError("Vector DB and embedding model required for dense search")
        
        # Generate query embedding
        query_embedding = await self.embedding_model.embed_text(query)
        
        # Search in vector DB
        results = await self.vector_db.search(
            query_vector=query_embedding,
            collection_name=collection_name or "documents",
            top_k=top_k,
            filters=filters,
            **kwargs
        )
        
        # Format results
        formatted_results = []
        for result in results:
            metadata = result.get("metadata", {})
            formatted_results.append({
                "text": metadata.get("text", metadata.get("passage_text", "")),
                "score": result.get("score", 0.0),
                "metadata": metadata
            })
        
        return formatted_results
    
    async def _hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining multiple strategies.
        
        This is a simple implementation that could be extended with:
        - BM25 + dense retrieval
        - Multiple embedding models
        - Reranking strategies
        """
        # For now, just use dense search
        # In a full implementation, this would combine multiple signals
        logger.info("Hybrid search not fully implemented, using dense search")
        return await self._dense_search(query, top_k, filters, collection_name, **kwargs)
    
    async def index_passages(
        self,
        passages: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = 32,
        show_progress: bool = False
    ) -> List[str]:
        """
        Index passages for retrieval.
        
        Args:
            passages: List of text passages
            metadata: Optional metadata for each passage
            batch_size: Batch size for processing
            show_progress: Whether to show progress
            
        Returns:
            List of passage IDs
        """
        if self.dpr_retriever:
            return await self.dpr_retriever.index_passages(
                passages=passages,
                metadata=metadata,
                batch_size=batch_size,
                show_progress=show_progress
            )
        elif self.vector_db and self.embedding_model:
            # Generate embeddings
            embeddings = await self.embedding_model.embed_batch(passages)
            
            # Prepare vectors for insertion
            vectors = []
            for i, (passage, embedding) in enumerate(zip(passages, embeddings)):
                vec_metadata = metadata[i] if metadata and i < len(metadata) else {}
                vec_metadata["text"] = passage
                
                vectors.append({
                    "vector": embedding,
                    "metadata": vec_metadata
                })
            
            # Insert into vector DB
            return await self.vector_db.upsert(
                vectors=vectors,
                collection_name="documents"
            )
        else:
            raise RuntimeError("No indexing backend configured")
    
    async def delete_by_metadata(
        self,
        filters: Dict[str, Any]
    ) -> bool:
        """
        Delete passages matching metadata filters.
        
        Args:
            filters: Metadata filters
            
        Returns:
            True if successful
        """
        if self.dpr_retriever and hasattr(self.dpr_retriever, 'delete_by_metadata'):
            return await self.dpr_retriever.delete_by_metadata(filters)
        else:
            logger.warning("Delete by metadata not implemented for current retriever")
            return False
    
    def set_strategy(self, strategy: str):
        """Change retrieval strategy."""
        if strategy not in ["dense", "dpr", "hybrid"]:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.retrieval_strategy = strategy
        logger.info(f"Retrieval strategy changed to: {strategy}")