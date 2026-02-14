import os
import hashlib
import streamlit as st
from dotenv import load_dotenv

# Modern LangChain 1.x imports
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# -------------------- Setup --------------------
load_dotenv()

st.set_page_config(page_title="RockyBot - Gemini RAG", page_icon="📈")
st.title("RockyBot: News Research Tool 📈 (Gemini Powered)")
st.sidebar.title("Enter News Article URLs")

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    temperature=0,
    max_output_tokens=500
)

# -------------------- URL Input --------------------
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}", key=f"url_input_{i}")
    urls.append(url)

# Filter empty inputs
urls = [url.strip() for url in urls if url.strip() != ""]
process_url_clicked = st.sidebar.button("Process URLs")

# Generate unique index path based on URLs
index_path = None
if urls:
    urls_string = "".join(sorted(urls))
    index_id = hashlib.md5(urls_string.encode()).hexdigest()
    index_path = f"faiss_index_{index_id}"

# -------------------- Build or Reuse Index --------------------
if process_url_clicked and urls:
    if not os.path.exists(index_path):
        with st.spinner("Loading and processing URLs..."):
            try:
                # Load data from URLs
                loader = UnstructuredURLLoader(urls=urls)
                data = loader.load()

                # Split text into chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                docs = text_splitter.split_documents(data)

                # Generate embeddings and save to FAISS
                embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
                vectorstore = FAISS.from_documents(docs, embeddings)
                vectorstore.save_local(index_path)

                st.success("New vector index created successfully ✅")
            except Exception as e:
                st.error(f"Error processing URLs: {e}")
    else:
        st.info("Index already exists. Reusing stored embeddings ✅")

# -------------------- Query Section --------------------
query = st.text_input("Ask a question about the articles:")

if query and urls:
    if index_path and os.path.exists(index_path):
        with st.spinner("Generating answer..."):
            # Load vector store
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vectorstore = FAISS.load_local(
                index_path, 
                embeddings, 
                allow_dangerous_deserialization=True
            )

            # 1. Define the System Prompt
            system_prompt = (
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer "
                "the question. If you don't know the answer, say that you "
                "don't know. Use three sentences maximum and keep the "
                "answer concise.\n\n"
                "{context}"
            )

            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])

            # 2. Build the Modern Retrieval Chain
            # This replaces the legacy RetrievalQAWithSourcesChain
            question_answer_chain = create_stuff_documents_chain(llm, prompt)
            rag_chain = create_retrieval_chain(
                vectorstore.as_retriever(search_kwargs={"k": 3}), 
                question_answer_chain
            )

            # 3. Execute query
            result = rag_chain.invoke({"input": query})

            st.header("Answer")
            st.write(result["answer"])

            # 4. Display Sources
            if result.get("context"):
                st.subheader("Sources")
                sources = set(doc.metadata.get("source", "N/A") for doc in result["context"])
                for s in sources:
                    st.write(s)
    else:
        st.warning("Please process URLs first.")