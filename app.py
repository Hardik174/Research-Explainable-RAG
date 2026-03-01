"""
app.py - Minimal Streamlit UI for Explainable RAG Chatbot
"""
import streamlit as st
import os
import pandas as pd
from chatbot import process_query, load_documents, initialize_spacy

# Initialize session state for components
if "index" not in st.session_state:
    st.session_state.index_loaded = False

def initialize_system():
    if not st.session_state.index_loaded:
        with st.spinner("Initializing system and loading documents..."):
            nlp = initialize_spacy()
            chunks, index, metadata, _ = load_documents()
            st.session_state.nlp = nlp
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.metadata = metadata
            st.session_state.index_loaded = True

st.set_page_config(page_title="Explainable RAG", layout="wide")
st.title("Research-Oriented Explainable RAG")

# Sidebar for PDF Upload & Audit
with st.sidebar:
    st.header("Document Ingestion")
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploaded_files:
        if st.button("Process Uploaded PDFs"):
            os.makedirs("data", exist_ok=True)
            for file in uploaded_files:
                with open(os.path.join("data", file.name), "wb") as f:
                    f.write(file.getbuffer())
            st.success("Files saved. Rebuilding index...")
            st.session_state.index_loaded = False
            initialize_system()
            st.success("Ready!")
            
    st.header("Audit Summary")
    if os.path.exists("DataSiriAnalytic.csv") and os.stat("DataSiriAnalytic.csv").st_size > 0:
        try:
            df = pd.read_csv("DataSiriAnalytic.csv")
            st.dataframe(df.tail(5)) # show last 5
        except Exception as e:
            st.error(f"Could not load audit: {e}")
    else:
        st.info("No audit logs found.")

initialize_system()

st.header("Query the System")
is_research_mode = st.toggle("Enable Research Mode")

query = st.text_input("Enter your question:")

if st.button("Search") and query:
    with st.spinner("Processing query..."):
        result = process_query(
            query,
            st.session_state.index,
            st.session_state.chunks,
            st.session_state.metadata,
            st.session_state.nlp,
            k=3,
            is_research_mode=is_research_mode
        )
        
        st.subheader("Answer")
        st.write(result["answer"])
        
        st.subheader("Citations")
        for cite in result["citations"]:
            st.markdown(f"- {cite}")
            
        st.subheader("Confidence")
        st.write(result["confidence"])
        
        if is_research_mode and result.get("research_gaps"):
            st.subheader("Research Gaps Identified")
            for gap in result["research_gaps"]:
                st.markdown(f"- {gap}")
                
        with st.expander("Show Explanation"):
            st.write(result["explanation_text"])
