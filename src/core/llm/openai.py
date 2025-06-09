"""OpenAI API language model implementation."""

import asyncio
from typing import List, Optional, Dict, Any
import logging
import os

from .base import LLM, LLMConfig

logger = logging.getLogger(__name__)

# Try to import OpenAI client
try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai package not installed. Install with: pip install openai")


class OpenAILLM(LLM):
    """
    OpenAI API language model implementation.
    
    Supports GPT-3.5, GPT-4, and other OpenAI models.
    """
    
    def __init__(self, config: LLMConfig):
        """
        Initialize OpenAI language model.
        
        Args:
            config: Model configuration with api_key
        """
        super().__init__(config)
        
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package is not installed. Install with: pip install openai")
        
        # Get API key from config or environment
        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key must be provided in config or OPENAI_API_KEY environment variable")
        
        # Initialize client
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=config.api_base if config.api_base else None
        )
        
        # Map common model names
        self.model_map = {
            "gpt-3.5": "gpt-3.5-turbo",
            "gpt-4": "gpt-4",
            "gpt-4-turbo": "gpt-4-turbo-preview"
        }
        
        # Resolve model name
        self.model_name = self.model_map.get(self.model_name, self.model_name)
        
        logger.info(f"Initialized OpenAI LLM with model: {self.model_name}")
    
    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """Generate text from a prompt using OpenAI API."""
        try:
            # Prepare parameters
            params = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens or self.config.max_tokens,
                "temperature": temperature if temperature is not None else self.config.temperature,
                "top_p": kwargs.get("top_p", self.config.top_p),
                "frequency_penalty": kwargs.get("frequency_penalty", self.config.frequency_penalty),
                "presence_penalty": kwargs.get("presence_penalty", self.config.presence_penalty),
            }
            
            # Add stop sequences if provided
            if stop_sequences:
                params["stop"] = stop_sequences
            
            # Add any extra parameters
            params.update(kwargs)
            
            # Make API call
            response = await self.client.chat.completions.create(**params)
            
            # Extract generated text
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating text with OpenAI: {e}")
            raise
    
    async def generate_with_context(
        self,
        query: str,
        context: List[str],
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate text using query and context with OpenAI API."""
        try:
            # Build messages
            messages = []
            
            # Add system prompt if provided
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            else:
                messages.append({
                    "role": "system",
                    "content": "You are a helpful assistant that answers questions based on the provided context."
                })
            
            # Format context and query
            if context:
                context_str = "\n\n".join(f"Context {i+1}: {ctx}" for i, ctx in enumerate(context))
                user_message = f"{context_str}\n\nQuestion: {query}\n\nAnswer:"
            else:
                user_message = query
            
            messages.append({"role": "user", "content": user_message})
            
            # Prepare parameters
            params = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens or self.config.max_tokens,
                "temperature": kwargs.get("temperature", self.config.temperature),
                "top_p": kwargs.get("top_p", self.config.top_p),
            }
            
            # Add any extra parameters
            params.update(kwargs)
            
            # Make API call
            response = await self.client.chat.completions.create(**params)
            
            # Extract generated text
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating text with context using OpenAI: {e}")
            raise
    
    async def batch_generate(
        self,
        prompts: List[str],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> List[str]:
        """Generate text for multiple prompts concurrently."""
        # Create tasks for concurrent generation
        tasks = [
            self.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            for prompt in prompts
        ]
        
        # Execute concurrently
        results = await asyncio.gather(*tasks)
        return results
    
    @property
    def supports_streaming(self) -> bool:
        """OpenAI supports streaming."""
        return True
    
    @property
    def supports_system_prompt(self) -> bool:
        """OpenAI models support system prompts."""
        return True
    
    @property
    def context_window(self) -> int:
        """Get context window size for the model."""
        # Model-specific context windows
        model_lower = self.model_name.lower()
        
        if "gpt-4" in model_lower:
            if "32k" in model_lower:
                return 32768
            elif "turbo" in model_lower or "1106" in model_lower:
                return 128000  # GPT-4 Turbo
            else:
                return 8192  # Standard GPT-4
        elif "gpt-3.5" in model_lower:
            if "16k" in model_lower:
                return 16384
            else:
                return 4096
        else:
            # Default for unknown models
            return 4096
    
    async def stream_generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ):
        """
        Stream generation token by token.
        
        Yields tokens as they are generated.
        """
        try:
            params = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens or self.config.max_tokens,
                "temperature": temperature if temperature is not None else self.config.temperature,
                "stream": True,
                **kwargs
            }
            
            # Create streaming response
            stream = await self.client.chat.completions.create(**params)
            
            # Yield tokens as they arrive
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            raise