import streamlit as st
from langchain_community.llms import GPT4All

# LLM to be used
llm = GPT4All(model="models/orca-mini-3b-gguf2-q4_0.gguf")

st.title("My Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("What's on your mind?")

if user_input:
    st.write(user_input)
    with st.spinner("Thinking..."):
        response = llm.invoke(user_input)
    st.write(response)
    st.session_state.history.append((user_input, response))

# Display chat history
for question, answer in st.session_state.history:
    st.markdown(f"**You:** {question}")
    st.markdown(f"**Bot:** {answer}")
