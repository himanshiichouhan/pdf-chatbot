import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from dotenv import load_dotenv
import asyncio

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Ensure an event loop exists
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# -------------------- PDF Processing --------------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    if not text_chunks:
        raise ValueError("No text chunks found. Ensure your PDF contains extractable text.")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)
    chain = ConversationalRetrievalChain.from_llm(
        llm=model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    return chain

def main():
    st.set_page_config(page_title="Multi PDF Chatbot", page_icon="🤖", layout="wide")

    # --- EMBEDDED CSS FOR DARK, MODERN, PROPORTIONATE UI ---
    st.markdown("""
    <style>
    :root {
      --background-dark: #18191c;   /* almost black */
      --sidebar-gray: #1e1e1e;
      --accent: #393b40;
      --gray-upload-bg: #202124;
      --upload-border: #393b40;
      --button-hover: #78797e;
      --white: #f3f4f8;
      --muted: #b0b3c1;
    }
    * { background-color: transparent !important; box-shadow: none !important; }
    .stApp, .block-container {
      background-color: var(--background-dark) !important;
      color: var(--white) !important;
      font-family: 'Segoe UI', Arial, sans-serif !important;
    }
    [data-testid="stSidebar"] {
      background: var(--sidebar-gray) !important;
      padding-top: 2rem !important;
    }
    h1, h2, h3, h4 {
      color: var(--white) !important;
    }
    /* Proportionate, gray/modern file upload box */
    [data-testid="stFileUploader"] {
      background: var(--gray-upload-bg) !important;
      border-radius: 14px !important;
      border: 1.5px solid var(--upload-border) !important;
      padding: 2rem !important;
      margin: 2rem auto 1.2rem auto !important;
      box-shadow: 0 2px 16px rgba(30,30,34,0.16) !important;
      width: 90% !important;
      max-width: 480px !important;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    [data-testid="stFileUploader"] button {
      background: var(--accent) !important;
      color: #ececec !important;
      border-radius: 8px !important;
      border: none !important;
      font-weight: 600 !important;
      padding: 0.75rem 2.3rem !important;
      font-size: 1.05rem !important;
      box-shadow: none !important;
    }
    [data-testid="stFileUploader"] {
  background: #202124 !important;
  border-radius: 14px !important;
  border: 1.5px solid #393b40 !important;
  padding: 2rem 1.5rem !important;   /* Added horizontal padding */
  margin: 2rem auto 1.2rem auto !important;
  box-shadow: 0 2px 16px rgba(30,30,34,0.16) !important;
  width: 90% !important;
  max-width: 480px !important;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  /* This ensures the content stays inside and wraps */
  overflow: visible !important;
  box-sizing: border-box !important;
  word-break: break-word !important;
}

/* Make sure any text or label INSIDE the box wraps and stays in */
[data-testid="stFileUploader"] * {
  box-sizing: border-box !important;
  white-space: normal !important;
  word-break: break-word !important;
  max-width: 100% !important;
  text-align: center !important;
}

[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span {
  color: #bbbbbb !important;
  font-size: 1rem !important;
  margin-bottom: 0.4rem !important;
  white-space: normal !important;
  word-break: break-word !important;
  max-width: 100% !important;
  text-align: center !important;
}

[data-testid="stFileUploader"] button {
  background: #393b40 !important;
  color: #ececec !important;
  border-radius: 8px !important;
  border: none !important;
  font-weight: 600 !important;
  padding: 0.75rem 2.3rem !important;
  font-size: 1.05rem !important;
  box-shadow: none !important;
  margin-top: 1rem !important;
  word-break: break-word !important;
}

[data-testid="stFileUploader"] button:hover {
  background: #78797e !important;
  color: #18191c !important;
}

[data-testid="stFileUploader"] svg {
  color: #cccccc !important;
}

/* On small screens, keep text inside */
@media (max-width: 700px) {
  [data-testid="stFileUploader"] {
    max-width: 98vw !important;
    min-width: 0 !important;
    padding: 1rem 0.5rem !important;
  }
}

    [data-testid="stFileUploader"] button:hover {
      background: var(--button-hover) !important;
      color: #18191c !important;
    }
    [data-testid="stFileUploader"] svg { color: #cccccc !important; }
    [data-testid="stFileUploader"] p {
      color: #bbbbbb !important;
      font-size: 1rem !important;
      margin-bottom: 0.4rem !important;
    }
    /* Process PDFs button */
    button[kind="primary"], .stButton>button {
      background: var(--accent) !important;
      color: #ececec !important;
      border-radius: 8px !important;
      border: none !important;
      font-weight: 600 !important;
      padding: 0.7rem 2.6rem !important;
      font-size: 1.07rem !important;
      margin: 1.2rem auto 0 auto !important;
      display: block !important;
      box-shadow: none !important;
    }
    button[kind="primary"]:hover, .stButton>button:hover {
      background: var(--button-hover) !important;
      color: #18191c !important;
    }
    /* Chat input */
    .stTextInput input, textarea, select {
      background: var(--sidebar-gray) !important;
      color: var(--white) !important;
      border: 1px solid var(--accent) !important;
      border-radius: 8px !important;
      padding: 0.7rem !important;
    }
    .stTextInput input:focus { border-color: var(--white) !important; }
    .stChatMessage.user {
      background: var(--accent) !important;
      color: var(--white) !important;
      border-radius: 16px 16px 0 16px !important;
      padding: 1rem !important;
      max-width: 70% !important;
      align-self: flex-end !important;
    }
    .stChatMessage.assistant {
      background: var(--sidebar-gray) !important;
      color: var(--white) !important;
      border-radius: 16px 16px 16px 0 !important;
      padding: 1rem !important;
      max-width: 70% !important;
      align-self: flex-start !important;
    }
    div[data-testid="stMarkdownContainer"], pre, code {
      background: var(--sidebar-gray) !important;
      color: var(--white) !important;
    }
    .footer {
      background: var(--sidebar-gray) !important;
      color: var(--muted) !important;
      padding: 1rem !important;
      text-align: center !important;
      font-size: 0.98rem !important;
      border-radius: 0 0 8px 8px !important;
      width: 100%;
    }
    @media (max-width: 700px) {
      .stChatMessage {
        max-width: 90% !important;
        font-size: 0.97rem !important;
        padding: 0.7rem !important;
      }
      [data-testid="stFileUploader"] {
        max-width: 97vw !important;
        min-width: 0 !important;
        padding: 1rem 0.5rem !important;
      }
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("📚 Multi-PDF Chat Agent 🤖")
    st.write(
        "Chat with your PDFs using **Google Gemini** + LangChain. "
        "Enjoy a modern dark-gray interface!"
    )

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
        st.session_state.chat_history = []

    user_question = st.chat_input("Ask a question about your PDFs...")

    if user_question and st.session_state.conversation:
        result = st.session_state.conversation(
            {"question": user_question, "chat_history": st.session_state.chat_history}
        )
        st.session_state.chat_history.append((user_question, result["answer"]))

        for q, a in st.session_state.chat_history:
            st.chat_message("user").markdown(q)
            st.chat_message("assistant").markdown(a)

    with st.sidebar:
        st.image("img/Robot.jpg", use_column_width=True)
        st.markdown("📁 PDF Upload Section")
        pdf_docs = st.file_uploader(
            "Upload PDF Files",
            accept_multiple_files=True,
            type=["pdf"]
        )
        if st.button("📄 Process PDFs"):
            with st.spinner("Processing your documents."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.session_state.conversation = get_conversational_chain()
                st.session_state.chat_history = []
            st.success("PDFs processed! You can now start chatting.")

        st.markdown("---")
      

   
if __name__ == "__main__":
    main()
