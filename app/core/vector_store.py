"""
Vector Store Module - ChromaDB (WITH DEBUG)
"""

from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config.settings import settings
from app.core.embeddings import get_embeddings
from app.core.document_processor import ProcessedDocument
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """Manages ChromaDB vector database."""
    
    def __init__(self, collection_name: str = "documind"):
        self.collection_name = collection_name
        self.persist_directory = str(settings.CHROMA_DIR)
        self.embeddings = get_embeddings()
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"VectorStore initialized: {self.collection.count()} documents")
    
    def add_documents(self, processed_docs: List[ProcessedDocument]) -> int:
        """Add processed documents to vector store."""
        all_texts = []
        all_metadatas = []
        all_ids = []
        
        for doc in processed_docs:
            for chunk in doc.chunks:
                all_texts.append(chunk.content)
                all_metadatas.append(chunk.metadata)
                all_ids.append(chunk.chunk_id)
        
        if not all_texts:
            return 0
        
        logger.info(f"Generating embeddings for {len(all_texts)} chunks...")
        embeddings = self.embeddings.embed_documents(all_texts)
        
        # Add in batches
        batch_size = 100
        total_added = 0
        
        for i in range(0, len(all_texts), batch_size):
            batch_ids = all_ids[i:i + batch_size]
            batch_texts = all_texts[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            batch_metadatas = all_metadatas[i:i + batch_size]
            
            # Check for existing
            try:
                existing = self.collection.get(ids=batch_ids)
                existing_ids = set(existing['ids'])
            except:
                existing_ids = set()
            
            new_indices = [j for j, id_ in enumerate(batch_ids) if id_ not in existing_ids]
            
            if new_indices:
                self.collection.add(
                    documents=[batch_texts[j] for j in new_indices],
                    embeddings=[batch_embeddings[j] for j in new_indices],
                    metadatas=[batch_metadatas[j] for j in new_indices],
                    ids=[batch_ids[j] for j in new_indices]
                )
                total_added += len(new_indices)
                
                # DEBUG: Print what was added
                logger.info(f"DEBUG - Added chunk preview: {batch_texts[new_indices[0]][:100]}...")
        
        logger.info(f"Added {total_added} chunks to vector store")
        return total_added
    
    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter_dict: Dict[str, Any] = None
    ) -> List[Tuple[str, Dict[str, Any], float]]:
        """Search for similar documents."""
        k = k or settings.TOP_K_RESULTS
        
        # Check if collection has documents
        total_docs = self.collection.count()
        logger.info(f"DEBUG - Total documents in collection: {total_docs}")
        
        if total_docs == 0:
            logger.warning("DEBUG - No documents in collection!")
            return []
        
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        logger.info(f"DEBUG - Query: '{query[:50]}...'")
        
        # Query ChromaDB
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(k, total_docs),  # Don't request more than exists
                where=filter_dict,
                include=["documents", "metadatas", "distances"]
            )
            
            logger.info(f"DEBUG - Raw results: {results}")
            
        except Exception as e:
            logger.error(f"DEBUG - Query error: {e}")
            return []
        
        # Format results
        formatted = []
        if results and results.get('documents') and results['documents'][0]:
            for idx, (doc, meta, dist) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                # Convert to similarity: 1 - (distance/2) gives 0-1 range
                similarity = 1 - (dist / 2)
                
                logger.info(f"DEBUG - Result {idx+1}: distance={dist:.4f}, similarity={similarity:.4f}")
                logger.info(f"DEBUG - Content preview: {doc[:100]}...")
                
                # Always include for debugging (remove threshold temporarily)
                formatted.append((doc, meta, similarity))
        else:
            logger.warning("DEBUG - No results returned from ChromaDB")
        
        logger.info(f"DEBUG - Returning {len(formatted)} results")
        return formatted
    
    def get_all_documents(self) -> List[Dict]:
        """DEBUG: Get all documents in collection."""
        try:
            all_docs = self.collection.get(include=["documents", "metadatas"])
            return [
                {"id": id_, "content": doc[:200], "metadata": meta}
                for id_, doc, meta in zip(
                    all_docs['ids'],
                    all_docs['documents'],
                    all_docs['metadatas']
                )
            ]
        except Exception as e:
            logger.error(f"Error getting all docs: {e}")
            return []
    
    def get_document_sources(self) -> List[str]:
        """Get list of unique document sources."""
        all_docs = self.collection.get(include=["metadatas"])
        sources = set()
        for meta in all_docs['metadatas']:
            if 'source' in meta:
                sources.add(meta['source'])
        return sorted(list(sources))
    
    def delete_document(self, source_name: str) -> int:
        """Delete chunks from a specific document."""
        results = self.collection.get(where={"source": source_name})
        if results['ids']:
            self.collection.delete(ids=results['ids'])
            return len(results['ids'])
        return 0
    
    def clear_all(self) -> None:
        """Delete all documents."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Cleared all documents")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics."""
        return {
            "total_chunks": self.collection.count(),
            "total_documents": len(self.get_document_sources()),
            "document_sources": self.get_document_sources()
        }


_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get global vector store instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store