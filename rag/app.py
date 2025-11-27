import sys
import pathlib
import streamlit as st

# Ensure the project root is on sys.path so `from rag.rag import RAGPipeline` works
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.rag import RAGPipeline

# Initialize session state
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()
    st.session_state.rag_pipeline.ingest("demo_data.json")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Set up the page
st.set_page_config(page_title="FinPal - Finance Assistant", layout="wide")

# Title and description
st.title("💰 FinPal - Personal Finance Assistant")
st.markdown("Ask questions about your finances and get personalized advice using AI")

# Sidebar for information
with st.sidebar:
    st.header("📊 About FinPal")
    st.info(
        "FinPal is an AI-powered personal finance assistant designed for gig workers in India. "
        "Ask questions about your income, expenses, budgets, goals, and debts."
    )
    
    # Option to clear chat history
    if st.button("🔄 Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Display chat history
st.subheader("Chat History")
chat_container = st.container()

with chat_container:
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.chat_message("user").write(message["content"])
        else:
            st.chat_message("assistant").write(message["content"])

# Chat input
user_input = st.chat_input("Ask me anything about your finances...")

if user_input:
    # Add user message to history
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    # Display user message
    with chat_container:
        st.chat_message("user").write(user_input)
    
    # Generate assistant response
    with st.spinner("🤔 Thinking..."):
        try:
            response = st.session_state.rag_pipeline.ask(user_input)
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            
            # Display assistant message
            with chat_container:
                st.chat_message("assistant").write(response)
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Footer
st.divider()
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "FinPal © 2025 "
    "</div>",
    unsafe_allow_html=True
)
