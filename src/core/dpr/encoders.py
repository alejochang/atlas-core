"""
Dense Passage Retrieval (DPR) encoders for queries and passages.
Based on Facebook's DPR models for state-of-the-art neural retrieval.
"""

import torch
from transformers import (
    DPRQuestionEncoder, 
    DPRQuestionEncoderTokenizer, 
    DPRContextEncoder, 
    DPRContextEncoderTokenizer
)
from typing import List, Union, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class DPRQueryEncoder:
    """
    Encoder for converting queries to dense vectors using DPR question encoder.
    
    This encoder is optimized for encoding search queries and questions
    for retrieval tasks.
    """
    
    def __init__(self, 
                 model_name: str = "facebook/dpr-question_encoder-single-nq-base",
                 device: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        """
        Initialize the DPR query encoder.
        
        Args:
            model_name: HuggingFace model name or path
            device: Device to run the model on (cuda/cpu)
            cache_dir: Directory to cache downloaded models
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        logger.info(f"Loading DPR query encoder: {model_name} on {self.device}")
        
        self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
            model_name, 
            cache_dir=cache_dir
        )
        self.model = DPRQuestionEncoder.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        self.model.to(self.device)
        self.model.eval()
        
    def encode(self, 
              queries: Union[str, List[str]], 
              batch_size: int = 32,
              show_progress: bool = False,
              normalize: bool = True) -> np.ndarray:
        """
        Encode queries into dense vectors.
        
        Args:
            queries: Single query string or list of queries
            batch_size: Number of queries to process at once
            show_progress: Whether to show progress bar (requires tqdm)
            normalize: Whether to L2 normalize the embeddings
            
        Returns:
            numpy array of shape (n_queries, hidden_dim) with query embeddings
        """
        if isinstance(queries, str):
            queries = [queries]
            
        all_embeddings = []
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(range(0, len(queries), batch_size), desc="Encoding queries")
            except ImportError:
                iterator = range(0, len(queries), batch_size)
        else:
            iterator = range(0, len(queries), batch_size)
        
        for i in iterator:
            batch = queries[i:i + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = outputs.pooler_output
                
                if normalize:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                    
                embeddings = embeddings.cpu().numpy()
                all_embeddings.append(embeddings)
                
        result = np.vstack(all_embeddings)
        return result
    
    @property
    def embedding_dim(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.config.hidden_size


class DPRPassageEncoder:
    """
    Encoder for converting passages/documents to dense vectors using DPR context encoder.
    
    This encoder is optimized for encoding documents and passages that will be
    searched against queries.
    """
    
    def __init__(self,
                 model_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
                 device: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        """
        Initialize the DPR passage encoder.
        
        Args:
            model_name: HuggingFace model name or path
            device: Device to run the model on (cuda/cpu)
            cache_dir: Directory to cache downloaded models
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        logger.info(f"Loading DPR passage encoder: {model_name} on {self.device}")
        
        self.tokenizer = DPRContextEncoderTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        self.model = DPRContextEncoder.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        self.model.to(self.device)
        self.model.eval()
        
    def encode(self,
              passages: List[str],
              titles: Optional[List[str]] = None,
              batch_size: int = 32,
              show_progress: bool = False,
              normalize: bool = True) -> np.ndarray:
        """
        Encode passages into dense vectors.
        
        Args:
            passages: List of passage/document texts
            titles: Optional list of titles for the passages
            batch_size: Number of passages to process at once
            show_progress: Whether to show progress bar (requires tqdm)
            normalize: Whether to L2 normalize the embeddings
            
        Returns:
            numpy array of shape (n_passages, hidden_dim) with passage embeddings
        """
        if titles is None:
            titles = [""] * len(passages)
        elif len(titles) != len(passages):
            raise ValueError(f"Number of titles ({len(titles)}) must match number of passages ({len(passages)})")
            
        all_embeddings = []
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(range(0, len(passages), batch_size), desc="Encoding passages")
            except ImportError:
                iterator = range(0, len(passages), batch_size)
        else:
            iterator = range(0, len(passages), batch_size)
        
        for i in iterator:
            batch_passages = passages[i:i + batch_size]
            batch_titles = titles[i:i + batch_size]
            
            # DPR expects title and passage as separate inputs
            inputs = self.tokenizer(
                batch_titles,
                batch_passages,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = outputs.pooler_output
                
                if normalize:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                    
                embeddings = embeddings.cpu().numpy()
                all_embeddings.append(embeddings)
                
        result = np.vstack(all_embeddings)
        return result
    
    @property
    def embedding_dim(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.config.hidden_size


class DualEncoder:
    """
    Convenience class that combines both query and passage encoders.
    
    This is useful when you need both encoders in the same application,
    ensuring they use compatible models.
    """
    
    def __init__(self,
                 query_model_name: str = "facebook/dpr-question_encoder-single-nq-base",
                 passage_model_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
                 device: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        """
        Initialize both query and passage encoders.
        
        Args:
            query_model_name: Model name for query encoder
            passage_model_name: Model name for passage encoder
            device: Device to run models on
            cache_dir: Directory to cache models
        """
        self.query_encoder = DPRQueryEncoder(
            model_name=query_model_name,
            device=device,
            cache_dir=cache_dir
        )
        self.passage_encoder = DPRPassageEncoder(
            model_name=passage_model_name,
            device=device,
            cache_dir=cache_dir
        )
        
    def encode_queries(self, queries: Union[str, List[str]], **kwargs) -> np.ndarray:
        """Encode queries using the query encoder."""
        return self.query_encoder.encode(queries, **kwargs)
    
    def encode_passages(self, passages: List[str], **kwargs) -> np.ndarray:
        """Encode passages using the passage encoder."""
        return self.passage_encoder.encode(passages, **kwargs)
    
    @property
    def embedding_dim(self) -> int:
        """Get the embedding dimension (should be same for both encoders)."""
        return self.query_encoder.embedding_dim