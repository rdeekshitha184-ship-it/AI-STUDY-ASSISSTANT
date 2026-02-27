# 📚 AI-Powered Study Assistant using Retrieval-Augmented Generation (RAG)

## 🔍 Project Overview

This project is an AI-powered conversational study assistant built using Retrieval-Augmented Generation (RAG). The system allows users to upload study materials (PDF, TXT, CSV) or provide website URLs and receive accurate, context-based answers.

Unlike traditional chatbots that rely only on pretrained knowledge, this system retrieves relevant information from user-provided documents and generates responses strictly based on that context, improving reliability and reducing hallucination.

---

## ❗ Problem Statement

Students often struggle to understand complex concepts while studying from textbooks or online resources. Searching on the internet frequently results in lengthy or irrelevant information.

There is a need for an intelligent system that can:

- Provide accurate answers from uploaded study material  
- Reduce irrelevant search results  
- Support context-based learning  
- Assist in academic doubt clarification  

---

## 💡 Solution Approach

The system implements Retrieval-Augmented Generation (RAG) to combine document retrieval with language model generation.

### Workflow:

1. User uploads documents or provides a URL  
2. Text is split into manageable chunks  
3. Embeddings are generated using a transformer model  
4. Embeddings are stored in a FAISS vector database  
5. When a user asks a question, relevant chunks are retrieved  
6. The retrieved context is passed to the LLM  
7. The LLM generates a context-aware response  

---

## ⚙️ Technologies Used

- **Python**
- **Streamlit** – User Interface  
- **LangChain** – RAG orchestration  
- **FAISS** – Vector similarity search  
- **Hugging Face Sentence Transformers** – Embedding generation  
- **Large Language Model (LLM)** – Response generation  

---

## 🚀 Features

- 📄 Multi-format document support (PDF, TXT, CSV)  
- 🌐 Website content ingestion  
- 🤖 Context-based Question Answering  
- 📝 Quiz generation via chat instruction  
- 💬 Chat history memory  
- 🎯 Reduced hallucination using controlled context  

---

## 🧠 System Architecture

```
User Input
   ↓
Document Processing
   ↓
Text Chunking
   ↓
Embedding Generation
   ↓
FAISS Vector Storage
   ↓
Similarity Retrieval
   ↓
LLM Response Generation
   ↓
Context-Based Answer
```

---

## 📊 Results

- Successfully built a multi-source knowledge chatbot  
- Provides accurate answers based on uploaded content  
- Minimizes irrelevant information  
- Demonstrates practical implementation of RAG architecture  

---

## 🔮 Future Enhancements

- Flashcard generation  
- Automatic summarization mode  
- YouTube transcript integration  
- Voice-based interaction  
- Cloud deployment with authentication  

---

## 🛠️ How to Run the Project

```bash
git clone <your-repository-link>
cd ai-study-assistant
pip install -r requirements.txt
streamlit run app.py
```

---

## 📚 References

- Hugging Face Documentation  
- LangChain Documentation  
- FAISS Documentation  
- Streamlit Documentation  
- Python Official Documentation
