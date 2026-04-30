# 📄 Smart PDF Chatbot (RAG)

A production-ready **Retrieval-Augmented Generation (RAG)** based chatbot that allows users to upload multiple PDFs and ask context-aware questions with explainable answers.

---

## 🚀 Demo

> Upload documents → Ask questions → Get accurate answers with sources

---

## 🧠 Problem Statement

Traditional LLMs:

* ❌ Hallucinate answers
* ❌ Lack domain-specific knowledge

### ✅ Solution

This project solves that by:

* Retrieving relevant content from user-uploaded PDFs
* Passing only that context to the LLM
* Generating **accurate and grounded responses**

---

## ⚙️ How It Works (Architecture)

```
PDF → Chunking → Embeddings → FAISS Vector DB  
      ↓  
User Query → Similarity Search → Relevant Chunks  
      ↓  
LLM (Groq) → Context-aware Answer
```

---

## ✨ Features

* 📚 Multi-PDF support
* 🔍 Semantic search using embeddings
* 💬 Chat-based UI (Streamlit)
* 📌 Source citation (Explainable AI)
* ⚡ Fast retrieval using FAISS
* 🧠 LLM-powered responses (Groq - LLaMA 3.1)
* 🔄 Caching for performance optimization

---

## 🛠️ Tech Stack

| Component       | Technology                     |
| --------------- | ------------------------------ |
| LLM             | Groq (LLaMA 3.1)               |
| Framework       | LangChain                      |
| Embeddings      | HuggingFace (all-MiniLM-L6-v2) |
| Vector Database | FAISS                          |
| Frontend        | Streamlit                      |
| Language        | Python                         |

---

## 📸 Screenshots

> <img width="1337" height="540" alt="image" src="https://github.com/user-attachments/assets/46470a6a-8f84-4879-9443-12056b7cc6a5" />
> <img width="1355" height="215" alt="image" src="https://github.com/user-attachments/assets/59670259-4b9c-40b0-b13a-0d01cba14393" />



```
```

---

## 📌 Example Use Cases

* Resume Q&A
* Research paper analysis
* Notes summarization
* Document search & retrieval

---

## 🚀 Future Improvements

* Hybrid search (keyword + semantic)
* Reranking models
* Persistent vector DB (Pinecone / Weaviate)
* Better embeddings (bge, e5 models)

---

## 👨‍💻 Author

**Utkarsh Tyagi**
