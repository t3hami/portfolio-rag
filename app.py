import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(
    page_title="Tehami | DevOps Knowledge Base",
    page_icon="⚙️",
    layout="wide"
)

# init session state FIRST before anything else
if "messages" not in st.session_state:
    st.session_state.messages = []
if "trigger_question" not in st.session_state:
    st.session_state.trigger_question = None

# sidebar
with st.sidebar:
    st.image("https://avatars.githubusercontent.com/u/28658870", width=100)
    st.markdown("## Muhammad Tehami")
    st.markdown("Senior DevOps / Platform Engineer")
    st.markdown("📍 Dallas, TX")
    st.markdown("[GitHub](https://github.com/t3hami) · [Blog](https://t3hami.github.io) · [LinkedIn](https://linkedin.com/in/t3hami)")
    st.divider()
    st.markdown("**Ask me about:**")
    st.markdown("- Kubernetes & container orchestration")
    st.markdown("- GCP / AWS / Azure infrastructure")
    st.markdown("- CI/CD pipelines & automation")
    st.markdown("- Terraform & IaC")
    st.markdown("- Past projects & experience")
    st.divider()

    st.markdown("**Try these:**")
    questions = [
        "What cloud platforms has Tehami worked with?",
        "Tell me about the Macy's project",
        "What is Tehami's Kubernetes experience?",
        "What certifications does he have?"
    ]
    for q in questions:
        if st.button(q, use_container_width=True):
            st.session_state.trigger_question = q
            st.rerun()  # force immediate rerun so trigger is picked up

# main area
st.title("Chat with Tehami's Portfolio")
st.caption("Powered by RAG. answers grounded in real experience and projects")

@st.cache_resource
def load_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )
    vectordb = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=1024
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectordb.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True
    )
    return chain

chain = load_chain()

# display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# resolve question from either sidebar button or typed input
question = None

if st.session_state.trigger_question:
    question = st.session_state.trigger_question
    st.session_state.trigger_question = None  # clear immediately

typed = st.chat_input("Ask about Tehami's experience...")
if typed:
    question = typed

# process question
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            result = chain.invoke({"query": question})
            answer = result["result"]
            st.write(answer)

            with st.expander("Sources used"):
                for doc in result["source_documents"]:
                    st.caption(f"📄 {doc.metadata.get('source', 'unknown')}")
                    st.text(doc.page_content[:200] + "...")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
