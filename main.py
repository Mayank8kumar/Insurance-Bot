import streamlit as st
from generative_response import get_pdf_texts, get_text_chunks, get_vector_store, query_handler

st.title("Insurance Claim Evaluator")

# Upload PDFs
pdf_docs = st.file_uploader("Upload PDF Files", accept_multiple_files=True)

if st.button("Submit & Process"):
    if not pdf_docs:
        st.warning("Please upload at least one PDF.")
    else:
        raw_text = get_pdf_texts(pdf_docs)
        text_chunks = get_text_chunks(raw_text)
        get_vector_store(text_chunks)
        st.success("PDF processed and vector store created ")

# Input query
query = st.text_input("insurance-related query")

if st.button("Search"):
    if query.strip() == "":
        st.warning("Please enter a query.")
    else:
        response = query_handler(query)
        st.subheader("Response")
        st.code(response, language="json")
