
import streamlit as st
from rag_pipeline import create_rag_pipeline
import tempfile
import os

os.environ["USER_AGENT"] = "AI-Study-Buddy-App"

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    WebBaseLoader
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Hybrid Conversational AI System",
    page_icon="🤖",
    layout="wide"
)

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "llm" not in st.session_state:
    st.session_state.llm = None

if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

if "llm_model" not in st.session_state:
    st.session_state.llm_model = None

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.header("📂 Knowledge Base Setup")

    # Theme Toggle
    # st.session_state.theme = st.radio(
    #     "🎨 Select Theme",
    #     ["Light", "Dark"],
    #     index=0 if st.session_state.theme == "Light" else 1
    # )

    st.divider()

    # Study Mode
    mode = st.selectbox(
        "📚 Choose Study Mode",
        ["Normal Q&A", "Summarize", "Generate Quiz", "Flashcards"]
    )

    st.divider()

    url_input = st.text_input("🌐 Website or PDF URL")

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or CSV",
        type=["pdf", "txt", "csv"],
        accept_multiple_files=True
    )

    process_button = st.button("🔄 Process Documents")

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.success("Chat cleared!")

# ---------------- THEME STYLING ----------------
# if st.session_state.theme == "Dark":
#     st.markdown("""
#         <style>
#         .stApp {
#             background-color: #0E1117;
#             color: #FFFFFF;
#         }
#         </style>
#     """, unsafe_allow_html=True)
# else:
#     st.markdown("""
#         <style>
#         .stApp {
#             background-color: #FFFFFF;
#             color: #000000;
#         }
#         </style>
#     """, unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🤖 Hybrid Conversational AI System")
st.markdown(
    """
    **Multi-Source Knowledge Retrieval using Retrieval-Augmented Generation (RAG)**  
    Upload documents or provide a website URL to build your intelligent knowledge assistant.
    """
)
st.divider()

# ---------------- PROCESS DOCUMENTS ----------------
if process_button:

    all_documents = []

    if uploaded_files:
        for uploaded_file in uploaded_files:

            with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp_file:
                tmp_file.write(uploaded_file.read())
                file_path = tmp_file.name

            if uploaded_file.name.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif uploaded_file.name.endswith(".txt"):
                loader = TextLoader(file_path)
            elif uploaded_file.name.endswith(".csv"):
                loader = CSVLoader(file_path)
            else:
                continue

            docs = loader.load()
            all_documents.extend(docs)

    if url_input:
        try:
            if url_input.lower().endswith(".pdf"):
                loader = PyPDFLoader(url_input)
            else:
                loader = WebBaseLoader(
                    web_paths=[url_input],
                    header_template={"User-Agent": "AI-Study-Buddy-App"}
                )

            url_docs = loader.load()
            all_documents.extend(url_docs)

        except Exception as e:
            st.error(f"Failed to load URL: {e}")

    if all_documents:
        with st.spinner("🔎 Building knowledge base..."):

            pipeline = create_rag_pipeline(all_documents)

            st.session_state.retriever = pipeline["retriever"]
            st.session_state.llm = pipeline["llm"]
            st.session_state.num_chunks = pipeline["num_chunks"]
            st.session_state.embedding_model = pipeline["embedding_model"]
            st.session_state.llm_model = pipeline["llm_model"]

        st.success("✅ Knowledge base ready! Start chatting below.")
    else:
        st.warning("⚠ Please upload files or provide a URL.")

# ---------------- DASHBOARD METRICS ----------------
if st.session_state.num_chunks:

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🧩 Chunks Created", st.session_state.num_chunks)
    col2.metric("🔎 Embedding Model", st.session_state.embedding_model.split("/")[-1])
    col3.metric("🤖 LLM Model", st.session_state.llm_model.split("/")[-1])
    col4.metric("💬 Chat Messages", len(st.session_state.messages))

    st.divider()

# ---------------- CHAT SECTION ----------------
if st.session_state.retriever:

    st.subheader("💬 Ask Questions")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask something about your knowledge base..."):

        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("🤖 Thinking..."):

            docs = st.session_state.retriever.invoke(prompt)
            context = "\n".join([doc.page_content for doc in docs])

            conversation = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in st.session_state.messages
            ]

            # -------- MODE BASED SYSTEM PROMPT --------
            if mode == "Summarize":
                system_prompt = f"""
You are a study assistant.
Summarize the following content in simple and clear terms for a student.

Context:
{context}
"""

            elif mode == "Generate Quiz":
                system_prompt = f"""
You are a study assistant.
Generate 5 multiple-choice questions based ONLY on the context.
Provide answers at the end.

Context:
{context}
"""

            elif mode == "Flashcards":
                system_prompt = f"""
You are a study assistant.
Create flashcards in this format:
Q: ...
A: ...

Use ONLY the context below.

Context:
{context}
"""

            else:  # Normal Q&A
                system_prompt = f"""
You are a helpful assistant.
Answer ONLY using the provided context.
If answer not found, say: Information not available.

Context:
{context}
"""
## #             conversation.insert(0, {     Use this for Infosys project , delete 1141 to 1186 for Infosys project or from mode based system prompt to here for 
# #                 "role": "system",
# #                 "content": f"""
# # You are a helpful assistan
# # Answer ONLY using the provided context.
# # If answer not found, say: Information not available.

# # Context:
# # {context}
# # """
# #            })
            conversation.insert(0, {
                "role": "system",
                "content": system_prompt
            })

            response = st.session_state.llm.chat_completion(
                messages=conversation,
                max_tokens=512,
                temperature=0.5
            )

            answer = response.choices[0].message.content

        st.session_state.messages.append({"role": "assistant", "content": answer})

        with st.chat_message("assistant"):
            st.markdown(answer)