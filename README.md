# 📄 LlamaIndex Resume Analyzer v2

A practical project demonstrating how to build a resume screening application using **LlamaIndex**, **OpenAI embeddings**, and a vector database (**ChromaDB / FAISS**).  
The application parses multiple resumes, splits them into semantic chunks, generates vector embeddings, stores them efficiently, and provides a web interface for searching and exploring candidate information.

This project is designed as an educational assessment for understanding LlamaIndex fundamentals and applying them in a real-world scenario.

---

## 🚀 Features

- Automatic loading of 20–30 resumes (PDF, DOCX, TXT)
- Sentence-level resume chunking
- Embedding generation using OpenAI `text-embedding-3-small`
- Vector storage using ChromaDB
- Semantic search across all resumes
- Candidate information extraction:
  - Full name
  - Profession / Job title
  - Estimated years of experience
- AI‑generated professional summary for each candidate
- User-friendly web interface built with Streamlit
- One‑time ingestion pipeline — resumes are embedded only once

---

## 📁 Project Structure

llamaindex-resume-analyzer-v2/
│
├── app.py                     # Streamlit UI
├── .env                       # OpenAI API key
├── README.md                  # Documentation
├── pyproject.toml             # uv-based project configuration
│
├── ingestion/
│   ├── pipeline.py            # Main ingestion workflow
│   ├── load_resumes.py        # Reading resume files
│   ├── split_chunks.py        # Chunker configuration
│   ├── generate_embeddings.py # Embedding model selector
│   ├── vector_store.py        # Chroma/FAISS store initialization
│
└── data/
└── resumes/               # Folder with 20–30 PDF resumes

---

## 🛠️ Requirements

- Python **3.11+**
- `uv` package manager (recommended for fast dependency management)
- OpenAI API key
- Resume files inside `data/resumes/`

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-name/llamaindex-resume-analyzer-v2.git
cd llamaindex-resume-analyzer-v2


### 2. Initialize the environment using uv
uv sync

### 3. Create ENV
 - create .env file with OPENAI_API_KEY=...

### 4. Launch the Streamlit interface:
```bash
uv run streamlit run app.py 

### 5. Default address:
http://localhost:8501

---
