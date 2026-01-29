"""
LLM Integration Module - Groq (FREE)
"""

from typing import List, Dict, Any
from dataclasses import dataclass

from groq import Groq

from app.config.settings import settings, SYSTEM_PROMPT, HUMAN_PROMPT
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    """Structured LLM response."""
    content: str
    model: str
    tokens_used: int


class LLMClient:
    """Client for Groq LLM."""
    
    def __init__(self):
        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set in .env file")
        
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model = settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        
        logger.info(f"LLM client initialized: model={self.model}")
    
    def generate_with_context(
        self,
        query: str,
        context_chunks: List[tuple],
        chat_history: List[Dict[str, str]] = None
    ) -> LLMResponse:
        """Generate response using RAG context."""
        
        # Format context
        context_parts = []
        for content, metadata, score in context_chunks:
            source = metadata.get('source', 'Unknown')
            page = metadata.get('page', 'N/A')
            context_parts.append(f"[Source: {source}, Page: {page}]\n{content}")
        
        context_text = "\n\n---\n\n".join(context_parts) if context_parts else "No context available."
        
        # Format history
        history_text = ""
        if chat_history:
            history_parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in chat_history[-6:]]
            history_text = "\n".join(history_parts)
        
        # Build prompts
        system_prompt = SYSTEM_PROMPT.format(
            context=context_text,
            chat_history=history_text or "No previous conversation."
        )
        
        user_prompt = HUMAN_PROMPT.format(question=query)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=2048
            )
            
            return LLMResponse(
                content=response.choices[0].message.content,
                model=response.model,
                tokens_used=response.usage.total_tokens if response.usage else 0
            )
        except Exception as e:
            logger.error(f"LLM error: {e}")
            raise


def get_llm_client() -> LLMClient:
    """Get LLM client instance."""
    return LLMClient()