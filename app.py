import streamlit as st
from src.pdf_processor import extract_text_from_uploaded
from src.chunker import chunk_text
from src.embedder import embed_texts
from src.vector_store import FAISSStore
from src.retriever import retrieve_relevant_chunks
from src.llm_chain import generate_answer

st.set_page_config(page_title="RAG PDF Chat", page_icon="📄", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
    .main-title { text-align: center; color: #fff; font-size: 2.5rem; margin-bottom: 0; }
    .sub-title { text-align: center; color: #a0a0ff; font-size: 1rem; margin-bottom: 2rem; }
    .chat-msg { padding: 1rem; border-radius: 12px; margin: 0.5rem 0; }
    .user-msg { background: rgba(99,102,241,0.2); border-left: 4px solid #6366f1; }
    .bot-msg { background: rgba(16,185,129,0.15); border-left: 4px solid #10b981; }
    .status-box { background: rgba(255,255,255,0.05); padding: 1rem; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1); }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">📄 RAG PDF Chat</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Upload a PDF and ask questions — powered by AI</p>', unsafe_allow_html=True)

if "store" not in st.session_state:
    st.session_state.store = FAISSStore()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

with st.sidebar:
    st.header("📁 Upload PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], key="pdf_uploader")

    if uploaded and not st.session_state.pdf_processed:
        with st.spinner("Processing PDF..."):
            try:
                text = extract_text_from_uploaded(uploaded)
                chunks = chunk_text(text)
                embeddings = embed_texts(chunks)
                st.session_state.store.build(embeddings, chunks)
                st.session_state.pdf_processed = True
                st.session_state.messages = []
                st.success(f"✅ Processed: {len(chunks)} chunks created")
            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.pdf_processed:
        st.markdown('<div class="status-box">', unsafe_allow_html=True)
        st.write(f"**Chunks:** {len(st.session_state.store.chunks)}")
        st.write("**Status:** Ready")
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🔄 Reset"):
            st.session_state.store = FAISSStore()
            st.session_state.messages = []
            st.session_state.pdf_processed = False
            st.rerun()

    st.divider()
    st.caption("Built with FAISS + Sentence-Transformers + OpenAI")

for msg in st.session_state.messages:
    css_class = "user-msg" if msg["role"] == "user" else "bot-msg"
    icon = "🧑" if msg["role"] == "user" else "🤖"
    st.markdown(f'<div class="chat-msg {css_class}">{icon} {msg["content"]}</div>', unsafe_allow_html=True)

if query := st.chat_input("Ask a question about your PDF...", disabled=not st.session_state.pdf_processed):
    st.session_state.messages.append({"role": "user", "content": query})
    st.markdown(f'<div class="chat-msg user-msg">🧑 {query}</div>', unsafe_allow_html=True)

    with st.spinner("Thinking..."):
        try:
            relevant = retrieve_relevant_chunks(query, st.session_state.store)
            answer = generate_answer(query, relevant)
        except Exception as e:
            answer = f"Error generating answer: {e}"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.markdown(f'<div class="chat-msg bot-msg">🤖 {answer}</div>', unsafe_allow_html=True)
