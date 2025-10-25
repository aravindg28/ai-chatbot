import streamlit as st
from langchain_community.llms import GPT4All
from PyPDF2 import PdfReader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
import tiktoken


# LLM to be used
llm = GPT4All(model="models/orca-mini-3b-gguf2-q4_0.gguf")

# Warm up model
_ = llm.invoke("Hello")

# For calculating the number of tokens sent to LLM
enc = tiktoken.get_encoding("cl100k_base")

st.set_page_config(page_title="Clippy 2.0")

with st.sidebar:
    st.image("images/clippy_v2.png", width=150)
    st.title("Clippy 2.0")
    st.markdown("Your friendly assistant, now powered with AI!")
    st.divider()
    uploaded_file = st.file_uploader(label="I am eager to learn! Drop your PDF and ask me anything from it",
                     type="pdf")
    process_pdf = st.button(label="Process PDF")
    # Only process PDF once
    if process_pdf and uploaded_file is not None and "vector_store" not in st.session_state:
        with st.spinner("Processing file..."):
            reader = PdfReader(uploaded_file)
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100,
                length_function=len,
            )
            embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

            all_chunks = []
            for page in reader.pages:
                text = page.extract_text()
                chunks = text_splitter.split_text(text=text)
                all_chunks.extend(chunks)

            # Create and store vector DB persistently
            st.session_state.vector_store = FAISS.from_texts(texts=all_chunks, embedding=embedder)
        st.success("PDF processed successfully!")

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
        if uploaded_file is not None and "pdf" in user_input.lower():
            # Use vector store
            docs = st.session_state.vector_store.similarity_search(user_input, k=1)
            context = "\n\n".join([d.page_content for d in docs])
            prompt = f"Use the following PDF context to answer:\n\n{context}\n\nQuestion: {user_input}"
            tokens = enc.encode(prompt)
            print(f"Token count sent to the LLM: {len(tokens)}")
            response = llm.invoke(prompt)
        else:
            prompt = f"You are a helpful assistant. Answer clearly and concisely.\n\nUser: {user_input}\nAssistant:"
            # Use general knowledge
            response = llm.invoke(prompt)

        # Handle empty or "." response
        if not response or response.strip() in [".", ""]:
            response = "Hmm, I didn’t quite catch that. Could you please rephrase?"

    st.chat_message("AI").write(response)
    st.session_state.messages.append({"role": "AI", "content": response})
