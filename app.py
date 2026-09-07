import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import tempfile
import os

# Load API key from .env file
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 GenAI RAG Chatbot")
st.caption("Upload a PDF and ask questions from it!")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded_file.read())
        temp_path = f.name

    with st.spinner("Reading your PDF..."):
        loader = PyPDFLoader(temp_path)
        pages = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        )
        chunks = splitter.split_documents(pages)
        embeddings = FakeEmbeddings(size=1536)
        vectordb = FAISS.from_documents(chunks, embeddings)

    st.success("PDF ready! Ask me anything 👇")

    question = st.text_input("Your question:")

    if question:
        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name="llama-3.3-70b-versatile"
        )
        prompt = ChatPromptTemplate.from_template("""
        Answer based only on the context below.
        Context: {context}
        Question: {question}
        """)
        retriever = vectordb.as_retriever()

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": retriever | format_docs,
             "question": RunnablePassthrough()}
            | prompt
            | llm
        )
        with st.spinner("Thinking..."):
            answer = rag_chain.invoke(question)
            st.write("**Answer:**", answer.content)