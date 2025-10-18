import streamlit as st
from langchain_community.llms import GPT4All

# LLM to be used
llm = GPT4All(model="models/orca-mini-3b-gguf2-q4_0.gguf")

st.title("My Chatbot")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.text_input("What's on your mind?")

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
