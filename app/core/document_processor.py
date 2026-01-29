"""
Document Processing Module - Optimized for Large Files
"""

import hashlib
from pathlib import Path
from typing import List, Dict, Any, BinaryIO, Callable, Optional
from dataclasses import dataclass, field
from datetime import datetime

from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentChunk:
    """Represents a single chunk of a document."""
    content: str
    metadata: Dict[str, Any]
    chunk_id: str = field(default="")
    
    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.md5(
                f"{self.content[:100]}{self.metadata.get('source', '')}{self.metadata.get('page', '')}".encode()
            ).hexdigest()


@dataclass
class ProcessedDocument:
    """Represents a fully processed document."""
    filename: str
    chunks: List[DocumentChunk]
    total_pages: int = 0
    processing_time: float = 0.0
    file_type: str = ""
    file_size: int = 0
    processed_at: datetime = field(default_factory=datetime.now)


class DocumentProcessor:
    """Main class for processing documents - optimized for large files."""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
            is_separator_regex=False
        )
        
        logger.info(f"DocumentProcessor initialized: chunk_size={self.chunk_size}")
    
    def process_file(
        self,
        file_path: str = None,
        file_object: BinaryIO = None,
        filename: str = None,
        progress_callback: Optional[Callable] = None
    ) -> ProcessedDocument:
        """Process a document file with progress tracking."""
        import time
        start_time = time.time()
        
        if file_path:
            path = Path(file_path)
            filename = path.name
            file_type = path.suffix.lower()
            file_size = path.stat().st_size
        elif file_object and filename:
            file_type = Path(filename).suffix.lower()
            file_object.seek(0, 2)
            file_size = file_object.tell()
            file_object.seek(0)
        else:
            raise ValueError("Must provide either file_path or file_object+filename")
        
        logger.info(f"Processing: {filename} (type: {file_type}, size: {file_size/1024:.1f}KB)")
        
        if progress_callback:
            progress_callback(0.1, f"Reading {filename}...")
        
        # Extract text
        if file_type == ".pdf":
            text_pages = self._extract_pdf(file_path, file_object, progress_callback)
        elif file_type == ".docx":
            text_pages = self._extract_docx(file_path, file_object)
        elif file_type in [".txt", ".md"]:
            text_pages = self._extract_text(file_path, file_object)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        if progress_callback:
            progress_callback(0.6, f"Creating chunks from {len(text_pages)} pages...")
        
        # Create chunks
        chunks = self._create_chunks(text_pages, filename, progress_callback)
        
        processing_time = time.time() - start_time
        
        if progress_callback:
            progress_callback(1.0, f"Done! {len(chunks)} chunks created")
        
        result = ProcessedDocument(
            filename=filename,
            chunks=chunks,
            total_pages=len(text_pages),
            processing_time=processing_time,
            file_type=file_type,
            file_size=file_size
        )
        
        logger.info(f"Processed {filename}: {len(chunks)} chunks from {len(text_pages)} pages in {processing_time:.2f}s")
        return result
    
    def _extract_pdf(
        self, 
        file_path: str = None, 
        file_object: BinaryIO = None,
        progress_callback: Optional[Callable] = None
    ) -> Dict[int, str]:
        """Extract text from PDF with progress tracking."""
        pages = {}
        try:
            if file_path:
                reader = PdfReader(file_path)
            else:
                reader = PdfReader(file_object)
            
            total_pages = len(reader.pages)
            logger.info(f"PDF has {total_pages} pages")
            
            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text()
                    if text and text.strip():
                        # Clean the text
                        text = text.strip()
                        text = ' '.join(text.split())  # Normalize whitespace
                        pages[page_num] = text
                except Exception as e:
                    logger.warning(f"Could not extract page {page_num}: {e}")
                    continue
                
                # Update progress
                if progress_callback and page_num % 10 == 0:
                    progress = 0.1 + (0.4 * page_num / total_pages)
                    progress_callback(progress, f"Reading page {page_num}/{total_pages}...")
            
            logger.info(f"Extracted text from {len(pages)}/{total_pages} pages")
            
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            raise
        
        return pages
    
    def _extract_docx(
        self, 
        file_path: str = None, 
        file_object: BinaryIO = None
    ) -> Dict[int, str]:
        """Extract text from Word document."""
        try:
            if file_path:
                doc = DocxDocument(file_path)
            else:
                doc = DocxDocument(file_object)
            
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            full_text = "\n".join(paragraphs)
            
            # Split into pseudo-pages for large documents
            if len(full_text) > 5000:
                pages = {}
                words = full_text.split()
                words_per_page = 500
                
                for i in range(0, len(words), words_per_page):
                    page_num = (i // words_per_page) + 1
                    pages[page_num] = ' '.join(words[i:i + words_per_page])
                
                return pages
            
            return {1: full_text} if full_text else {}
            
        except Exception as e:
            logger.error(f"DOCX extraction error: {e}")
            raise
    
    def _extract_text(
        self, 
        file_path: str = None, 
        file_object: BinaryIO = None
    ) -> Dict[int, str]:
        """Extract text from plain text file."""
        try:
            if file_path:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            else:
                content = file_object.read()
                if isinstance(content, bytes):
                    content = content.decode('utf-8')
            return {1: content.strip()} if content.strip() else {}
        except Exception as e:
            logger.error(f"Text extraction error: {e}")
            raise
    
    def _create_chunks(
        self, 
        text_pages: Dict[int, str], 
        filename: str,
        progress_callback: Optional[Callable] = None
    ) -> List[DocumentChunk]:
        """Split text into chunks with metadata."""
        chunks = []
        total_pages = len(text_pages)
        
        for idx, (page_num, page_text) in enumerate(text_pages.items()):
            if not page_text or len(page_text.strip()) < 10:
                continue
                
            try:
                page_chunks = self.text_splitter.split_text(page_text)
                
                for chunk_idx, chunk_text in enumerate(page_chunks):
                    if chunk_text.strip():
                        metadata = {
                            "source": filename,
                            "page": page_num,
                            "chunk_index": chunk_idx,
                            "char_count": len(chunk_text),
                        }
                        chunks.append(DocumentChunk(content=chunk_text, metadata=metadata))
            except Exception as e:
                logger.warning(f"Error chunking page {page_num}: {e}")
                continue
            
            if progress_callback and idx % 10 == 0:
                progress = 0.6 + (0.3 * idx / total_pages)
                progress_callback(progress, f"Chunking page {page_num}/{total_pages}...")
        
        return chunks