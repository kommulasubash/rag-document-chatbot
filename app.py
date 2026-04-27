# app.py

import streamlit as st
from rag_pipeline import load_pdf, chunk_text, create_embeddings, create_faiss_index, retrieve
from llm import generate_answer

st.title("📄 AI Document Q&A Chatbot (RAG)")

uploaded_file = st.file_uploader("Upload PDF Document", type="pdf")

if uploaded_file:
    st.success("Document uploaded!")

    # Step 1: Extract text
    text = load_pdf(uploaded_file)

    # Step 2: Chunk text
    chunks = chunk_text(text)

    # Step 3: Embeddings
    embeddings = create_embeddings(chunks)

    # Step 4: FAISS index
    index = create_faiss_index(embeddings)

    # Ask question
    query = st.text_input("Ask a question about the document:")

    if query:
        # Step 5: Retrieve relevant chunks
        results = retrieve(query, chunks, index)

        context = " ".join(results)

        # Step 6: Generate answer
        answer = generate_answer(query, context)

        st.subheader("Answer:")
        st.write(answer)

        st.subheader("Retrieved Chunks:")
        for r in results:
            st.write("-", r[:200], "...")