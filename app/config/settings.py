"""
Configuration Settings for DocuMind
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    GROQ_API_KEY: str = Field(default="", description="Groq API key")
    
    # Model Configuration
    EMBEDDING_MODEL: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence transformer model"
    )
    
    LLM_MODEL: str = Field(
        default="llama-3.1-8b-instant",
        description="LLM model name"
    )
    
    LLM_TEMPERATURE: float = Field(default=0.1)
    
    # Chunking Parameters
    CHUNK_SIZE: int = Field(default=1000)
    CHUNK_OVERLAP: int = Field(default=200)
    
    # Retrieval Parameters
    TOP_K_RESULTS: int = Field(default=5)
    SIMILARITY_THRESHOLD: float = Field(default=0.0)
    
    # Paths
    BASE_DIR: Path = Field(default=Path(__file__).parent.parent.parent)
    
    @property
    def UPLOAD_DIR(self) -> Path:
        path = self.BASE_DIR / "data" / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def CHROMA_DIR(self) -> Path:
        path = self.BASE_DIR / "data" / "chroma_db"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()


# Prompt Templates
SYSTEM_PROMPT = """You are DocuMind, an intelligent document research assistant.

GUIDELINES:
1. Answer questions based ONLY on the provided context
2. If the answer is not in the context, clearly state that
3. Always cite your sources with page numbers when available
4. Be concise but comprehensive
5. Maintain a professional, helpful tone

CONTEXT INFORMATION:
{context}

CHAT HISTORY:
{chat_history}
"""

HUMAN_PROMPT = """Based on the documents provided, please answer:

Question: {question}

Remember to cite your sources."""