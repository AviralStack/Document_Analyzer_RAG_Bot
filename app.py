from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings


os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]


# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Document Chat", page_icon="📄", layout="centered")
st.title("📄 Document Chatbot")
st.caption("Upload any PDF document and ask questions about it.")


# ─── Sidebar: File Upload ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file:
        st.success(f"Loaded: {uploaded_file.name}")


# ─── Init agent when file is uploaded ──────────────────────────────────────────
@st.cache_resource(show_spinner="Processing document...")
def init_agent(file_name, file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents=docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)

    llm = ChatGroq(model="openai/gpt-oss-20b")

    @tool(description="Retrieve relevant context from the vector database")
    def retrive_context(query: str):
        contex = ""
        results = vector_db.similarity_search(query=query, k=3)
        for doc in results:
            contex = doc.page_content + "\n\n"
        return contex

    system_prompt = """You are a helpful assistant that answers questions using retrieved context. 
        My knowledge base consists of the details from the uploaded document. 
        ALWAYS use the `retrieve_context` tool for questions requiring external knowledge.
        Note: If any question asked outside the Uploaded Doucment return Out of Context: 
        Although: You can answer som basic Question that can be asked by user do not aswer Question which is Completely Out of Contex"""

    memory = InMemorySaver()
    agent = create_agent(
        model=llm,
        tools=[retrive_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )

    return agent


# ─── Main area ─────────────────────────────────────────────────────────────────
if not uploaded_file:
    st.info("👈 Upload a PDF from the sidebar to get started.")
    st.stop()

agent = init_agent(uploaded_file.name, uploaded_file.getvalue())

# ─── Session state for chat history ────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Reset chat if a new file is uploaded
if st.session_state.get("last_file") != uploaded_file.name:
    st.session_state.messages = []
    st.session_state["last_file"] = uploaded_file.name

# ─── Display chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ─── Chat input ────────────────────────────────────────────────────────────────
if query := st.chat_input("Ask anything about your document..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                {"configurable": {"thread_id": "SLAK90"}}
            )
            result = response["messages"][-1].content
        st.markdown(result)

    st.session_state.messages.append({"role": "assistant", "content": result})