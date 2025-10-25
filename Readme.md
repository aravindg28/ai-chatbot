# AI Chatbot

## About
A chatbot powered by **local LLMs** with **Retrieval-Augmented Generation (RAG)** architecture.  

It allows the LLM to answer questions based on **custom PDF documents**, making it adaptable to your own knowledge base.

## Features
- Allows users to use a local LLM and interact using the model's trained knowledge.
- Allows users to upload PDFs and ask questions directly from them (using RAG).
- Maintains **chat history** during the session.
- Easily extendable to other document types and LLMs.
- Uses **FAISS** as the vectore database for storing embeddings. 
- Built with **Streamlit** for an interactive web interface.
