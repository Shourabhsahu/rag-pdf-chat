# RAG PDF Chat System

Chat with your PDF documents using Retrieval-Augmented Generation.

## Architecture
```
rag-pdf-chat/
├── app.py                 # Streamlit UI
├── src/
│   ├── pdf_processor.py   # PDF text extraction
│   ├── chunker.py         # Text chunking
│   ├── embedder.py        # Sentence-transformer embeddings
│   ├── vector_store.py    # FAISS vector store
│   ├── retriever.py       # Top-k retrieval
│   └── llm_chain.py       # LLM answer generation
├── utils/
│   ├── config.py          # Configuration
│   └── cache.py           # Caching layer
├── data/                  # Uploaded PDFs (auto-created)
├── requirements.txt
└── .env                   # API keys
```

## Setup
```bash
pip install -r requirements.txt
```

Create `.env`:
```
OPENAI_API_KEY=your-key-here
```

## Run
```bash
streamlit run app.py
```

## Features
- PDF upload and text extraction
- Semantic chunking with overlap
- FAISS vector similarity search
- LLM-powered answer generation with source citations
- Response caching for performance
