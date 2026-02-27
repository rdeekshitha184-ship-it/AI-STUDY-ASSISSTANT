# # # import os
# # # from dotenv import load_dotenv

# # # from langchain_community.document_loaders import PyPDFLoader
# # # from langchain_text_splitters import RecursiveCharacterTextSplitter
# # # from langchain_community.vectorstores import FAISS
# # # from langchain_community.embeddings import HuggingFaceEmbeddings

# # # from huggingface_hub import InferenceClient


# # # # Load environment variables
# # # load_dotenv()


# # # def create_rag_pipeline(pdf_path):

# # #     # 1️⃣ Load PDF
# # #     loader = PyPDFLoader(pdf_path)
# # #     documents = loader.load()

# # #     # 2️⃣ Split into chunks
# # #     text_splitter = RecursiveCharacterTextSplitter(
# # #         chunk_size=500,
# # #         chunk_overlap=50
# # #     )
# # #     texts = text_splitter.split_documents(documents)

# # #     # 3️⃣ Create embeddings
# # #     embeddings = HuggingFaceEmbeddings(
# # #         model_name="sentence-transformers/all-MiniLM-L6-v2"
# # #     )

# # #     # 4️⃣ Store in FAISS vector DB
# # #     vectorstore = FAISS.from_documents(texts, embeddings)

# # #     # 5️⃣ Create Hugging Face Inference Client (CLEAN WAY)
# # #     client = InferenceClient(
# # #         model="mistralai/Mistral-7B-Instruct-v0.2",
# # #         token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
# # #     )

# # #     # 6️⃣ Return retriever and client
# # #     return vectorstore.as_retriever(), client
# # import os
# # from dotenv import load_dotenv

# # from langchain_text_splitters import RecursiveCharacterTextSplitter
# # from langchain_community.vectorstores import FAISS
# # from langchain_community.embeddings import HuggingFaceEmbeddings
# # from huggingface_hub import InferenceClient

# # # Load environment variables
# # load_dotenv()


# # def create_rag_pipeline(documents):

# #     # 1️⃣ Split into chunks
# #     text_splitter = RecursiveCharacterTextSplitter(
# #         chunk_size=500,
# #         chunk_overlap=50
# #     )
# #     texts = text_splitter.split_documents(documents)

# #     # 2️⃣ Create embeddings
# #     embeddings = HuggingFaceEmbeddings(
# #         model_name="sentence-transformers/all-MiniLM-L6-v2"
# #     )

# #     # 3️⃣ Store in FAISS vector DB
# #     vectorstore = FAISS.from_documents(texts, embeddings)

# #     # 4️⃣ Create Hugging Face Inference Client
# #     client = InferenceClient(
# #         model="mistralai/Mistral-7B-Instruct-v0.2",
# #         token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
# #     )

# #     # 5️⃣ Return retriever and client
# #     return vectorstore.as_retriever(), client
# import os
# from dotenv import load_dotenv

# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from huggingface_hub import InferenceClient



# # Load environment variables
# load_dotenv()


# def create_rag_pipeline(documents):

#     # 1️⃣ Split into chunks
#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )
#     texts = text_splitter.split_documents(documents)

#     # 2️⃣ Create embeddings
#     embeddings = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )

#     # 3️⃣ Store in FAISS vector DB
#     vectorstore = FAISS.from_documents(texts, embeddings)

#     # 4️⃣ Create Hugging Face Inference Client
#     client = InferenceClient(
#         model="mistralai/Mistral-7B-Instruct-v0.2",
#         token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
#     )

#     # Return retriever + llm
#     return vectorstore.as_retriever(search_kwargs={"k": 3}), client

import os
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()


def create_rag_pipeline(documents):

    # 1️⃣ Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    texts = text_splitter.split_documents(documents)

    # 2️⃣ Create embeddings
    embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name
    )

    # 3️⃣ Store in FAISS vector DB
    vectorstore = FAISS.from_documents(texts, embeddings)

    # 4️⃣ Create Hugging Face Inference Client
    llm_model_name = "mistralai/Mistral-7B-Instruct-v0.2"

    client = InferenceClient(
        model=llm_model_name,
        token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )

    # ✅ Return everything needed for dashboard
    return {
        "retriever": vectorstore.as_retriever(search_kwargs={"k": 3}),
        "llm": client,
        "num_chunks": len(texts),
        "embedding_model": embedding_model_name,
        "llm_model": llm_model_name
    }