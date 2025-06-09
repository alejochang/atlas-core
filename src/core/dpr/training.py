"""
DPR training utilities for domain adaptation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DPRQuestionEncoder,
    DPRContextEncoder,
    DPRQuestionEncoderTokenizer,
    DPRContextEncoderTokenizer,
    AdamW,
    get_linear_schedule_with_warmup
)
from typing import List, Dict, Tuple, Optional
import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DPRTrainingExample:
    """Single training example for DPR."""
    question: str
    positive_passage: str
    negative_passages: List[str]
    positive_title: Optional[str] = ""
    negative_titles: Optional[List[str]] = None


class DPRDataset(Dataset):
    """Dataset for DPR training."""
    
    def __init__(self,
                 examples: List[DPRTrainingExample],
                 question_tokenizer: DPRQuestionEncoderTokenizer,
                 context_tokenizer: DPRContextEncoderTokenizer,
                 max_length: int = 256):
        self.examples = examples
        self.question_tokenizer = question_tokenizer
        self.context_tokenizer = context_tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Tokenize question
        question_encoding = self.question_tokenizer(
            example.question,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize positive passage
        positive_encoding = self.context_tokenizer(
            example.positive_title,
            example.positive_passage,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize negative passages
        negative_encodings = []
        negative_titles = example.negative_titles or [""] * len(example.negative_passages)
        
        for neg_title, neg_passage in zip(negative_titles, example.negative_passages):
            neg_encoding = self.context_tokenizer(
                neg_title,
                neg_passage,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            negative_encodings.append(neg_encoding)
        
        return {
            "question": question_encoding,
            "positive": positive_encoding,
            "negatives": negative_encodings
        }


class DPRTrainer:
    """
    Trainer for fine-tuning DPR models on domain-specific data.
    """
    
    def __init__(self,
                 question_model_name: str = "facebook/dpr-question_encoder-single-nq-base",
                 context_model_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
                 device: Optional[str] = None,
                 learning_rate: float = 1e-5,
                 warmup_steps: int = 100):
        """
        Initialize DPR trainer.
        
        Args:
            question_model_name: Pre-trained question encoder model
            context_model_name: Pre-trained context encoder model
            device: Device to train on
            learning_rate: Learning rate for optimization
            warmup_steps: Number of warmup steps
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load models and tokenizers
        self.question_encoder = DPRQuestionEncoder.from_pretrained(question_model_name)
        self.context_encoder = DPRContextEncoder.from_pretrained(context_model_name)
        self.question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(question_model_name)
        self.context_tokenizer = DPRContextEncoderTokenizer.from_pretrained(context_model_name)
        
        # Move models to device
        self.question_encoder.to(self.device)
        self.context_encoder.to(self.device)
        
        # Setup optimizer
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self._setup_optimizer()
        
    def _setup_optimizer(self):
        """Setup optimizer and scheduler."""
        # Combine parameters from both encoders
        parameters = list(self.question_encoder.parameters()) + list(self.context_encoder.parameters())
        
        self.optimizer = AdamW(
            parameters,
            lr=self.learning_rate,
            weight_decay=0.01
        )
    
    def compute_loss(self, question_emb: torch.Tensor, positive_emb: torch.Tensor, 
                     negative_embs: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute DPR loss using dot product similarity.
        
        Args:
            question_emb: Question embedding [batch_size, dim]
            positive_emb: Positive passage embedding [batch_size, dim]
            negative_embs: List of negative embeddings
            
        Returns:
            Loss tensor
        """
        # Compute positive scores
        positive_scores = torch.sum(question_emb * positive_emb, dim=1)
        
        # Compute negative scores
        negative_scores = []
        for neg_emb in negative_embs:
            neg_score = torch.sum(question_emb * neg_emb, dim=1)
            negative_scores.append(neg_score)
        
        # Stack all scores
        negative_scores = torch.stack(negative_scores, dim=1)  # [batch_size, num_negatives]
        
        # Compute loss (negative log likelihood)
        all_scores = torch.cat([positive_scores.unsqueeze(1), negative_scores], dim=1)
        labels = torch.zeros(all_scores.size(0), dtype=torch.long).to(self.device)
        
        loss = torch.nn.functional.cross_entropy(all_scores, labels)
        return loss
    
    def train(self,
              train_examples: List[DPRTrainingExample],
              num_epochs: int = 3,
              batch_size: int = 16,
              gradient_accumulation_steps: int = 1,
              save_path: Optional[str] = None) -> Dict[str, List[float]]:
        """
        Train the DPR models.
        
        Args:
            train_examples: List of training examples
            num_epochs: Number of training epochs
            batch_size: Batch size
            gradient_accumulation_steps: Steps to accumulate gradients
            save_path: Path to save trained models
            
        Returns:
            Dictionary with training metrics
        """
        # Create dataset and dataloader
        dataset = DPRDataset(
            train_examples,
            self.question_tokenizer,
            self.context_tokenizer
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self._collate_batch
        )
        
        # Setup scheduler
        total_steps = len(dataloader) * num_epochs // gradient_accumulation_steps
        scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        self.question_encoder.train()
        self.context_encoder.train()
        
        metrics = {"loss": [], "learning_rate": []}
        global_step = 0
        
        for epoch in range(num_epochs):
            epoch_loss = 0
            num_batches = 0
            
            for batch_idx, batch in enumerate(dataloader):
                # Get embeddings
                question_emb = self.question_encoder(**batch["question"]).pooler_output
                positive_emb = self.context_encoder(**batch["positive"]).pooler_output
                
                negative_embs = []
                for neg_encoding in batch["negatives"]:
                    neg_emb = self.context_encoder(**neg_encoding).pooler_output
                    negative_embs.append(neg_emb)
                
                # Compute loss
                loss = self.compute_loss(question_emb, positive_emb, negative_embs)
                loss = loss / gradient_accumulation_steps
                loss.backward()
                
                # Update weights
                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1
                    
                    metrics["loss"].append(loss.item() * gradient_accumulation_steps)
                    metrics["learning_rate"].append(scheduler.get_last_lr()[0])
                
                epoch_loss += loss.item() * gradient_accumulation_steps
                num_batches += 1
                
                if batch_idx % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(dataloader)}, "
                               f"Loss: {loss.item() * gradient_accumulation_steps:.4f}")
            
            avg_epoch_loss = epoch_loss / num_batches
            logger.info(f"Epoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")
        
        # Save models if requested
        if save_path:
            self.save_models(save_path)
        
        return metrics
    
    def _collate_batch(self, batch):
        """Custom collate function for batching."""
        # Stack question encodings
        question_inputs = {
            key: torch.cat([item["question"][key] for item in batch], dim=0)
            for key in batch[0]["question"]
        }
        
        # Stack positive encodings
        positive_inputs = {
            key: torch.cat([item["positive"][key] for item in batch], dim=0)
            for key in batch[0]["positive"]
        }
        
        # Handle negatives (assume same number of negatives per example)
        num_negatives = len(batch[0]["negatives"])
        negative_inputs = []
        
        for neg_idx in range(num_negatives):
            neg_encoding = {
                key: torch.cat([item["negatives"][neg_idx][key] for item in batch], dim=0)
                for key in batch[0]["negatives"][0]
            }
            negative_inputs.append(neg_encoding)
        
        # Move to device
        for key in question_inputs:
            question_inputs[key] = question_inputs[key].to(self.device)
        for key in positive_inputs:
            positive_inputs[key] = positive_inputs[key].to(self.device)
        for neg_encoding in negative_inputs:
            for key in neg_encoding:
                neg_encoding[key] = neg_encoding[key].to(self.device)
        
        return {
            "question": question_inputs,
            "positive": positive_inputs,
            "negatives": negative_inputs
        }
    
    def save_models(self, save_path: str):
        """Save trained models."""
        import os
        
        # Create directories
        question_path = os.path.join(save_path, "question_encoder")
        context_path = os.path.join(save_path, "context_encoder")
        
        os.makedirs(question_path, exist_ok=True)
        os.makedirs(context_path, exist_ok=True)
        
        # Save models and tokenizers
        self.question_encoder.save_pretrained(question_path)
        self.question_tokenizer.save_pretrained(question_path)
        
        self.context_encoder.save_pretrained(context_path)
        self.context_tokenizer.save_pretrained(context_path)
        
        logger.info(f"Models saved to {save_path}")