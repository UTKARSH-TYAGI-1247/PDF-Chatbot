import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load env
load_dotenv()

# Page config
st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")

# Title
st.markdown("""
    <h1 style='text-align: center;'>📄 Smart PDF Chatbot (RAG)</h1>
    <p style='text-align: center;'>Upload PDFs and ask intelligent questions</p>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.write("Upload one or multiple PDFs and start chatting!")

# Upload PDFs
uploaded_files = st.file_uploader(
    "Upload PDFs", type="pdf", accept_multiple_files=True
)

# Cache vectorstore
@st.cache_resource
def create_vectorstore(_texts):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(_texts, embeddings)

if uploaded_files:
    all_docs = []

    for file in uploaded_files:
        with open(file.name, "wb") as f:
            f.write(file.read())

        loader = PyPDFLoader(file.name)
        docs = loader.load()
        all_docs.extend(docs)

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(all_docs)

    # Create vectorstore (cached)
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = create_vectorstore(texts)

    vectorstore = st.session_state.vectorstore

    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Input
    query = st.chat_input("Ask something about your PDF...")

    if query:
        # 🔥 Increased k for better retrieval
        docs = vectorstore.similarity_search(query, k=5)

        llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama-3.1-8b-instant"
        )

        chain = load_qa_chain(llm, chain_type="stuff")

        # 🔥 Balanced prompt (not too strict)
        response = chain.run(
            input_documents=docs,
            question=f"""
            Answer using the provided context.

            If exact answer is not found, try to infer from related information in the document.
            Do not hallucinate.

            Question: {query}
            """
        )

        st.session_state.chat_history.append(("user", query))
        st.session_state.chat_history.append(("bot", response, docs))

    # Display chat
    for item in st.session_state.chat_history:
        if item[0] == "user":
            st.chat_message("user").write(item[1])
        else:
            st.chat_message("assistant").write(item[1])

            # Sources
            st.markdown("### 📌 Sources Used")
            for i, doc in enumerate(item[2]):
                page = doc.metadata.get("page", "N/A")
                if page != "N/A":
                    page += 1
                st.markdown(f"- 📄 **Source {i+1}** → Page {page}")

    # Summary button
    if st.button("📄 Summarize Document"):
        summary_docs = texts[:5]

        llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama-3.1-8b-instant"
        )

        chain = load_qa_chain(llm, chain_type="stuff")

        summary = chain.run(
            input_documents=summary_docs,
            question="Provide a concise summary of this document"
        )

        st.write(summary)