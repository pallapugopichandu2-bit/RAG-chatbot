# GenAI RAG Chatbot 🤖

A simple RAG (Retrieval-Augmented Generation) chatbot that lets you upload a PDF and ask questions about it. Built with Streamlit, LangChain, FAISS, and Groq's LLaMA 3.3 70B model.

## How it works

1. Upload a PDF through the Streamlit UI.
2. The PDF is split into text chunks using LangChain's recursive character splitter.
3. The chunks are embedded and stored in a FAISS vector store.
4. When you ask a question, the most relevant chunks are retrieved and passed to the LLM as context.
5. Groq's LLaMA 3.3 70B model answers your question based only on that context.

## Tech stack

- **Streamlit** – web UI
- **LangChain** – document loading, text splitting, and RAG chain
- **FAISS** – vector store for similarity search
- **Groq API** – LLM inference (LLaMA 3.3 70B)
- **PyPDFLoader** – PDF parsing

## Setup

1. Clone the repo:
   ```bash
   git clone https://github.com/pallapugopichandu2-bit/RAG-chatbot.git
   cd RAG-chatbot
   ```

2. Install dependencies:
   ```bash
   pip install streamlit langchain langchain-groq langchain-community langchain-text-splitters faiss-cpu pypdf python-dotenv
   ```

3. Add your Groq API key. Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_api_key_here
   ```

4. Run the app:
   ```bash
   streamlit run app.py
   ```

5. Open the local URL Streamlit gives you, upload a PDF, and start asking questions.

## Notes

- This project currently uses `FakeEmbeddings` as a placeholder for the embedding model — swap this out for a real embedding model (e.g. HuggingFace or Groq embeddings) for accurate retrieval.
- You'll need a free [Groq API key](https://console.groq.com/) to run this.

## License

Not specified.
