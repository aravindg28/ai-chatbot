import streamlit as st
from langchain_community.llms import GPT4All
from PyPDF2 import PdfReader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.vectorstores import FAISS
from langchain_classic.embeddings import SentenceTransformerEmbeddings


# LLM to be used
llm = GPT4All(model="models/orca-mini-3b-gguf2-q4_0.gguf")

st.set_page_config(page_title="Clippy 2.0")

with st.sidebar:
    st.image("images/clippy_v2.png", width=150)
    st.title("Clippy 2.0")
    st.markdown("Your friendly assistant, now powered with AI!")
    st.divider()
    uploaded_file = st.file_uploader(label="I am eager to learn! Drop your PDF and ask me anything from it",
                     type="pdf")
    if uploaded_file is not None:
        # Read PDF and store in vectore store as chunks
        with st.spinner("Processing file..."):
            reader = PdfReader(uploaded_file)
            for page in reader.pages:
                text = page.extract_text()
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                    length_function=len,
                )
                chunks = text_splitter.split_text(text=text)
                embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

                # Vectore store
                vector_store = FAISS.from_texts(texts=chunks, embedding=embedder)
        st.success("PDF processed successfully")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])
    
user_input = st.chat_input("What's on your mind?")

if user_input:
    st.chat_message("User").write(user_input)
    st.session_state.messages.append({"role": "User", "content": user_input})
    with st.spinner("Thinking..."):
        response = llm.invoke(user_input)
    st.chat_message("AI").write(response)
    st.session_state.messages.append({"role": "AI", "content": response})

# Display chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])
