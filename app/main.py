"""
DocuMind - Streamlit Application (With Progress Tracking)
"""

import sys
from pathlib import Path
import os
import warnings

# Suppress warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

# Add project root to path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import io
from typing import List
import time

from app.core.rag_chain import get_rag_chain
from app.utils.logger import get_logger

logger = get_logger(__name__)


# Page Config
st.set_page_config(
    page_title="DocuMind - AI Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: 700;
    color: #1E88E5;
    text-align: center;
}
.sub-header {
    font-size: 1.2rem;
    color: #666;
    text-align: center;
    margin-bottom: 2rem;
}
.user-message {
    background-color: #E3F2FD;
    padding: 1rem;
    border-radius: 1rem;
    margin: 0.5rem 0;
    border-left: 4px solid #1E88E5;
}
.assistant-message {
    background-color: #F5F5F5;
    padding: 1rem;
    border-radius: 1rem;
    margin: 0.5rem 0;
    border-left: 4px solid #4CAF50;
}
.source-card {
    background-color: #FFF8E1;
    padding: 0.75rem;
    border-radius: 0.5rem;
    margin: 0.25rem 0;
    border-left: 3px solid #FF9800;
    font-size: 0.85rem;
}
.stats-box {
    background-color: #E8F5E9;
    padding: 1rem;
    border-radius: 0.5rem;
}
.progress-text {
    font-size: 0.9rem;
    color: #666;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state."""
    if "initialized" not in st.session_state:
        try:
            st.session_state.rag_chain = get_rag_chain()
            st.session_state.initialized = True
            st.session_state.init_error = None
        except Exception as e:
            st.session_state.initialized = False
            st.session_state.init_error = str(e)
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "processing" not in st.session_state:
        st.session_state.processing = False


def render_sidebar():
    """Render sidebar."""
    with st.sidebar:
        st.markdown("## 📁 Document Management")
        st.markdown("---")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF, TXT, DOCX)",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Large files (80+ pages) are supported!"
        )
        
        if uploaded_files and not st.session_state.get('processing', False):
            if st.button("📤 Process Documents", use_container_width=True, type="primary"):
                process_files_with_progress(uploaded_files)
        
        st.markdown("---")
        
        # Document list
        st.markdown("### 📚 Indexed Documents")
        if st.session_state.initialized:
            docs = st.session_state.rag_chain.get_document_list()
            if docs:
                for doc in docs:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"📄 {doc[:25]}..." if len(doc) > 25 else f"📄 {doc}")
                    with col2:
                        if st.button("🗑️", key=f"del_{doc}", help=f"Delete {doc}"):
                            st.session_state.rag_chain.delete_document(doc)
                            st.rerun()
            else:
                st.info("No documents yet.")
        
        st.markdown("---")
        
        # Stats
        st.markdown("### 📊 Statistics")
        if st.session_state.initialized:
            stats = st.session_state.rag_chain.get_stats()
            st.markdown(f"""
            <div class="stats-box">
            <b>📝 Chunks:</b> {stats.get('total_chunks', 0)}<br>
            <b>📄 Documents:</b> {stats.get('total_documents', 0)}<br>
            <b>🤖 Model:</b> {stats.get('llm_model', 'N/A')[:20]}
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Debug
        with st.expander("🔧 Debug Tools"):
            if st.button("Show All Chunks", use_container_width=True):
                show_all_chunks()
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    st.session_state.messages = []
                    if st.session_state.initialized:
                        st.session_state.rag_chain.clear_conversation()
                    st.rerun()
            with col2:
                if st.button("🔄 Reset All", use_container_width=True):
                    if st.session_state.initialized:
                        st.session_state.rag_chain.clear_all_documents()
                    st.session_state.messages = []
                    st.rerun()


def show_all_chunks():
    """Show all stored chunks."""
    if not st.session_state.initialized:
        return
    
    chunks = st.session_state.rag_chain.debug_get_all_chunks()
    
    if chunks:
        st.success(f"Found {len(chunks)} chunks")
        for i, chunk in enumerate(chunks[:10]):  # Show first 10
            with st.expander(f"Chunk {i+1}: Page {chunk['metadata'].get('page', '?')}"):
                st.text(chunk['content'][:500])
    else:
        st.warning("No chunks in database")


def process_files_with_progress(files: List):
    """Process files with detailed progress tracking."""
    st.session_state.processing = True
    
    total_files = len(files)
    
    for file_idx, file in enumerate(files):
        st.markdown(f"### Processing: {file.name}")
        
        # Create progress containers
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Read file
            file_bytes = io.BytesIO(file.read())
            file_bytes.seek(0)
            
            # Get file size
            file_bytes.seek(0, 2)
            file_size = file_bytes.tell()
            file_bytes.seek(0)
            
            status_text.text(f"📂 File size: {file_size/1024:.1f} KB")
            
            # Create progress callback
            def update_progress(progress, message):
                progress_bar.progress(progress)
                status_text.text(f"⏳ {message}")
            
            # Process with progress
            start_time = time.time()
            processed = st.session_state.rag_chain.add_document(
                file_object=file_bytes,
                filename=file.name,
                progress_callback=update_progress
            )
            
            elapsed = time.time() - start_time
            
            # Success message
            progress_bar.progress(1.0)
            status_text.empty()
            st.success(
                f"✅ **{file.name}** - "
                f"{processed.total_pages} pages, "
                f"{len(processed.chunks)} chunks, "
                f"{elapsed:.1f}s"
            )
            
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Error processing {file.name}: {str(e)}")
            logger.error(f"Processing error: {e}", exc_info=True)
    
    st.session_state.processing = False
    
    # Show summary
    st.markdown("---")
    stats = st.session_state.rag_chain.get_stats()
    st.info(f"📊 Total: {stats['total_chunks']} chunks from {stats['total_documents']} documents")
    
    time.sleep(1)
    st.rerun()


def render_chat():
    """Render chat interface."""
    st.markdown('<h1 class="main-header">📚 DocuMind</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Document Research Assistant</p>', unsafe_allow_html=True)
    
    if not st.session_state.initialized:
        st.error(f"⚠️ Initialization Error: {st.session_state.init_error}")
        st.info("Make sure GROQ_API_KEY is set in your .env file")
        return
    
    docs = st.session_state.rag_chain.get_document_list()
    stats = st.session_state.rag_chain.get_stats()
    
    if not docs:
        st.markdown("""
        <div style="text-align: center; padding: 2rem;">
        <h2>👋 Welcome!</h2>
        <p>Upload documents using the sidebar to get started.</p>
        <p><b>Supported formats:</b> PDF, TXT, DOCX</p>
        <p><b>Large files supported!</b> (80+ pages OK)</p>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # Show current document info
    st.info(f"📚 **{stats['total_documents']}** documents indexed with **{stats['total_chunks']}** searchable chunks")
    
    # Display messages
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-message"><b>You:</b><br>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant-message"><b>DocuMind:</b><br>{msg["content"]}</div>', unsafe_allow_html=True)
            
            if "sources" in msg and msg["sources"]:
                with st.expander(f"📚 View Sources ({len(msg['sources'])} found)"):
                    for src in msg["sources"]:
                        st.markdown(f"""
                        <div class="source-card">
                        <b>📄 {src['source']}</b> (Page {src['page']})<br>
                        <i>Relevance: {src['relevance_score']:.0%}</i><br>
                        <small>{src['excerpt']}</small>
                        </div>
                        """, unsafe_allow_html=True)
    
    # Chat input
    query = st.chat_input("Ask a question about your documents...")
    
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        
        with st.spinner("🔍 Searching documents and generating answer..."):
            try:
                response = st.session_state.rag_chain.query(query)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources
                })
            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {str(e)}",
                    "sources": []
                })
        
        st.rerun()


def main():
    """Main entry point."""
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()