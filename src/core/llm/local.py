"""Local language model implementation using HuggingFace transformers."""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
    StoppingCriteria,
    StoppingCriteriaList
)
from typing import List, Optional, Dict, Any
import logging
import asyncio

from .base import LLM, LLMConfig

logger = logging.getLogger(__name__)


class StopSequenceCriteria(StoppingCriteria):
    """Custom stopping criteria for specific sequences."""
    
    def __init__(self, stop_sequences: List[str], tokenizer):
        self.stop_sequences = stop_sequences
        self.tokenizer = tokenizer
    
    def __call__(self, input_ids, scores, **kwargs):
        # Decode the generated text
        generated_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        
        # Check if any stop sequence is in the generated text
        for stop_seq in self.stop_sequences:
            if stop_seq in generated_text:
                return True
        return False


class LocalLLM(LLM):
    """
    Local language model using HuggingFace transformers.
    
    Supports both encoder-decoder (T5, BART) and decoder-only (GPT, LLaMA) models.
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize local language model.
        
        Args:
            config: Model configuration
        """
        super().__init__(config)
        
        self.device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.model_type = None
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer."""
        try:
            logger.info(f"Loading local model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.config.cache_dir
            )
            
            # Determine model type and load accordingly
            if any(name in self.model_name.lower() for name in ["t5", "bart", "pegasus"]):
                # Encoder-decoder model
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    cache_dir=self.config.cache_dir,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                self.model_type = "seq2seq"
                task = "text2text-generation"
            else:
                # Decoder-only model
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    cache_dir=self.config.cache_dir,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                self.model_type = "causal"
                task = "text-generation"
                
                # Set padding token if not present
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Move model to device
            self.model.to(self.device)
            self.model.eval()
            
            # Create pipeline
            self.pipeline = pipeline(
                task,
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info(f"Successfully loaded {self.model_type} model: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {e}")
            raise
    
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """Generate text from a prompt."""
        # Use asyncio.to_thread for CPU-bound operation
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._generate_sync,
            prompt,
            max_tokens,
            temperature,
            stop_sequences,
            kwargs
        )
    
    def _generate_sync(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        kwargs: Dict[str, Any] = None
    ) -> str:
        """Synchronous generation method."""
        kwargs = kwargs or {}
        
        # Set generation parameters
        gen_kwargs = {
            "max_new_tokens": max_tokens or self.config.max_tokens,
            "temperature": temperature or self.config.temperature,
            "top_p": kwargs.get("top_p", self.config.top_p),
            "do_sample": (temperature or self.config.temperature) > 0,
            **kwargs
        }
        
        # Add stopping criteria if provided
        if stop_sequences:
            stopping_criteria = StoppingCriteriaList([
                StopSequenceCriteria(stop_sequences, self.tokenizer)
            ])
            gen_kwargs["stopping_criteria"] = stopping_criteria
        
        # Generate
        if self.model_type == "seq2seq":
            # For seq2seq models, return only generated text
            outputs = self.pipeline(prompt, **gen_kwargs)
            return outputs[0]["generated_text"]
        else:
            # For causal models, remove the prompt from output
            outputs = self.pipeline(prompt, **gen_kwargs)
            generated = outputs[0]["generated_text"]
            
            # Remove prompt from the beginning
            if generated.startswith(prompt):
                generated = generated[len(prompt):].strip()
            
            return generated
    
    async def generate_with_context(
        self,
        query: str,
        context: List[str],
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate text using query and context."""
        # Format the prompt
        if self.model_type == "seq2seq":
            # T5-style prompt
            if context:
                context_str = " ".join(context)
                prompt = f"question: {query} context: {context_str}"
            else:
                prompt = f"question: {query}"
        else:
            # Chat-style prompt
            prompt = self.format_prompt_with_context(
                query=query,
                context=context,
                system_prompt=system_prompt
            )
        
        # Generate response
        return await self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            **kwargs
        )
    
    @property
    def supports_streaming(self) -> bool:
        """Check if streaming is supported."""
        return False  # Can be implemented with TextIteratorStreamer
    
    @property
    def context_window(self) -> int:
        """Get context window size."""
        # Common model context windows
        model_lower = self.model_name.lower()
        
        if "t5" in model_lower:
            if "base" in model_lower or "small" in model_lower:
                return 512
            else:
                return 1024
        elif "gpt2" in model_lower:
            return 1024
        elif "bart" in model_lower:
            return 1024
        elif "llama" in model_lower:
            if "7b" in model_lower or "13b" in model_lower:
                return 4096
            else:
                return 2048
        else:
            # Default fallback
            return 2048
    
    def unload(self):
        """Unload the model from memory."""
        if self.model:
            del self.model
            self.model = None
        if self.pipeline:
            del self.pipeline
            self.pipeline = None
        
        # Clear GPU cache if using CUDA
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        logger.info(f"Unloaded model: {self.model_name}")