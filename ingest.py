from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def ingest():
    # load resume PDF
    loader = PyPDFLoader("data/resume.pdf")
    documents = loader.load()

    # chunk it
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,      # was 500, now smaller
        chunk_overlap=100    # was 50, now more overlap
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    # embed + store
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("Vector DB ready")
    print(chunks[0].metadata)

if __name__ == "__main__":
    ingest()
