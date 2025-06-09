"""Base language model interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for language models."""
    model_name: str
    temperature: float = 0.7
    max_tokens: int = 512
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    device: Optional[str] = None
    cache_dir: Optional[str] = None
    extra_params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.extra_params is None:
            self.extra_params = {}


class LLM(ABC):
    """
    Abstract base class for language model implementations.
    
    This interface provides a unified way to interact with different
    language models (local, API-based, etc.).
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize the language model.
        
        Args:
            config: Model configuration
        """
        self.config = config
        self.model_name = config.model_name
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: The input prompt
            max_tokens: Maximum tokens to generate (overrides config)
            temperature: Sampling temperature (overrides config)
            stop_sequences: List of sequences that stop generation
            **kwargs: Additional model-specific parameters
            
        Returns:
            Generated text
        """
        pass
    
    @abstractmethod
    async def generate_with_context(
        self,
        query: str,
        context: List[str],
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate text using query and context.
        
        Args:
            query: The user query
            context: List of context passages
            max_tokens: Maximum tokens to generate
            system_prompt: Optional system prompt to prepend
            **kwargs: Additional parameters
            
        Returns:
            Generated text based on query and context
        """
        pass
    
    async def batch_generate(
        self,
        prompts: List[str],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> List[str]:
        """
        Generate text for multiple prompts.
        
        Default implementation calls generate() for each prompt.
        Subclasses can override for more efficient batch processing.
        
        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens per generation
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            List of generated texts
        """
        results = []
        for prompt in prompts:
            result = await self.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            results.append(result)
        return results
    
    def format_prompt_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        context_prefix: str = "Context:",
        query_prefix: str = "Question:",
        answer_prefix: str = "Answer:"
    ) -> str:
        """
        Format a prompt with query and context.
        
        This is a helper method that can be used by subclasses
        to create consistent prompt formats.
        
        Args:
            query: The user query
            context: List of context passages
            system_prompt: Optional system instruction
            context_prefix: Prefix for context section
            query_prefix: Prefix for query section
            answer_prefix: Prefix for answer section
            
        Returns:
            Formatted prompt string
        """
        parts = []
        
        if system_prompt:
            parts.append(system_prompt)
            parts.append("")
        
        if context:
            parts.append(context_prefix)
            for i, ctx in enumerate(context, 1):
                parts.append(f"{i}. {ctx}")
            parts.append("")
        
        parts.append(f"{query_prefix} {query}")
        parts.append("")
        parts.append(f"{answer_prefix}")
        
        return "\n".join(parts)
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Check if the model is available and working.
        
        Returns:
            Dictionary with health status
        """
        try:
            # Try a simple generation
            test_result = await self.generate(
                "Hello",
                max_tokens=5,
                temperature=0
            )
            return {
                "status": "healthy",
                "model": self.model_name,
                "test_response": test_result[:50]
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "model": self.model_name,
                "error": str(e)
            }
    
    @property
    def supports_streaming(self) -> bool:
        """Check if the model supports streaming generation."""
        return False
    
    @property
    def supports_system_prompt(self) -> bool:
        """Check if the model supports system prompts."""
        return True
    
    @property
    def context_window(self) -> int:
        """Get the model's context window size."""
        # Default context window, subclasses should override
        return 4096