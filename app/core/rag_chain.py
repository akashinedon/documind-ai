"""
RAG Chain Module - With Progress Tracking
"""

from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import time

from app.core.document_processor import DocumentProcessor, ProcessedDocument
from app.core.vector_store import VectorStore, get_vector_store
from app.core.llm import LLMClient, get_llm_client
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    """Complete RAG response."""
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    num_chunks_retrieved: int
    processing_time: float
    confidence: float = 0.0
    model_used: str = ""
    tokens_used: int = 0


class ConversationMemory:
    """Manages conversation history."""
    
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.history: List[Dict[str, str]] = []
    
    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_history(self) -> List[Dict[str, str]]:
        return self.history
    
    def clear(self):
        self.history = []


class RAGChain:
    """Main RAG orchestration class with progress tracking."""
    
    def __init__(self):
        self.vector_store = get_vector_store()
        self.llm_client = get_llm_client()
        self.doc_processor = DocumentProcessor()
        self.memory = ConversationMemory()
        logger.info("RAGChain initialized")
    
    def add_document(
        self, 
        file_path=None, 
        file_object=None, 
        filename=None,
        progress_callback: Callable = None
    ) -> ProcessedDocument:
        """Add a document with progress tracking."""
        
        def doc_progress(progress, message):
            if progress_callback:
                # Document processing is 0-50%
                progress_callback(progress * 0.5, message)
        
        # Process document
        processed = self.doc_processor.process_file(
            file_path=file_path,
            file_object=file_object,
            filename=filename,
            progress_callback=doc_progress
        )
        
        def embed_progress(progress, message):
            if progress_callback:
                # Embedding is 50-100%
                progress_callback(0.5 + progress * 0.5, message)
        
        # Add to vector store
        self.vector_store.add_documents([processed], progress_callback=embed_progress)
        
        if progress_callback:
            progress_callback(1.0, "Complete!")
        
        return processed
    
    def query(self, question: str, use_history: bool = True) -> RAGResponse:
        """Query the RAG system."""
        start_time = time.time()
        
        logger.info(f"Query: '{question}'")
        
        # Retrieve chunks
        chunks = self.vector_store.similarity_search(query=question)
        
        if not chunks:
            return RAGResponse(
                answer="I couldn't find relevant information in the documents. Please make sure documents are uploaded and try rephrasing your question.",
                sources=[],
                query=question,
                num_chunks_retrieved=0,
                processing_time=time.time() - start_time
            )
        
        # Get history
        history = self.memory.get_history() if use_history else []
        
        # Generate response
        try:
            llm_response = self.llm_client.generate_with_context(
                query=question,
                context_chunks=chunks,
                chat_history=history
            )
        except Exception as e:
            logger.error(f"LLM Error: {e}")
            # Return the context directly if LLM fails
            context_text = "\n\n".join([c[0][:500] for c in chunks[:3]])
            return RAGResponse(
                answer=f"LLM Error: {e}\n\nRelevant context found:\n{context_text}",
                sources=[],
                query=question,
                num_chunks_retrieved=len(chunks),
                processing_time=time.time() - start_time
            )
        
        # Format sources
        sources = []
        seen = set()
        for content, metadata, score in chunks:
            key = f"{metadata.get('source', '')}_{metadata.get('page', '')}"
            if key not in seen:
                sources.append({
                    "source": metadata.get("source", "Unknown"),
                    "page": metadata.get("page", "N/A"),
                    "relevance_score": round(score, 3),
                    "excerpt": content[:300] + "..." if len(content) > 300 else content
                })
                seen.add(key)
        
        # Update memory
        self.memory.add_message("user", question)
        self.memory.add_message("assistant", llm_response.content)
        
        avg_conf = sum(s["relevance_score"] for s in sources) / len(sources) if sources else 0
        
        return RAGResponse(
            answer=llm_response.content,
            sources=sources,
            query=question,
            num_chunks_retrieved=len(chunks),
            processing_time=time.time() - start_time,
            confidence=avg_conf,
            model_used=llm_response.model,
            tokens_used=llm_response.tokens_used
        )
    
    def get_document_list(self) -> List[str]:
        return self.vector_store.get_document_sources()
    
    def delete_document(self, source_name: str) -> bool:
        return self.vector_store.delete_document(source_name) > 0
    
    def clear_all_documents(self):
        self.vector_store.clear_all()
        self.memory.clear()
    
    def clear_conversation(self):
        self.memory.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        stats = self.vector_store.get_stats()
        stats["llm_model"] = self.llm_client.model
        return stats
    
    def debug_get_all_chunks(self) -> List[Dict]:
        """Get all stored chunks for debugging."""
        return self.vector_store.get_all_documents()


_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    """Get global RAG chain."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain