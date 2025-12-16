import os
import re
import requests
import streamlit as st
from dotenv import load_dotenv

from ui_common.client import ingest_text, ingest_pdf, chat

load_dotenv()

RAG_SERVER_URL = os.getenv("RAG_SERVER_URL", "http://127.0.0.1:8000")
DEFAULT_TENANT = os.getenv("DEFAULT_TENANT", "default")


def backend_health() -> tuple[bool, str]:
    try:
        r = requests.get(f"{RAG_SERVER_URL}/health", timeout=3)
        if r.status_code == 200:
            return True, r.text
        return False, f"Health returned {r.status_code}: {r.text}"
    except Exception as e:
        return False, str(e)


def strip_citations(text: str) -> str:
    # removes [S1], [S2]... from final output
    return re.sub(r"\s*\[S\d+\]", "", text).strip()


st.set_page_config(page_title="RAG Chatbot (UI → Backend)", layout="wide")

if "tenant" not in st.session_state:
    st.session_state.tenant = DEFAULT_TENANT
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("📄 RAG Chatbot (Streamlit UI → FastAPI Backend)")
st.caption("Upload PDFs/TXT/MD → index in backend → ask questions. (No sources shown in output)")

ok, health_msg = backend_health()
if not ok:
    st.error(
        f"Backend is not reachable at {RAG_SERVER_URL}.\n\n"
        f"Start it using:\n"
        f"`uvicorn rag_server.app:app --host 127.0.0.1 --port 8000 --reload`\n\n"
        f"Details: {health_msg}"
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    st.session_state.tenant = st.text_input("Tenant", value=st.session_state.tenant)
    top_k = st.slider("Top-K retrieval", 3, 15, 8)

    st.divider()
    st.subheader("Ingest documents")

    uploaded = st.file_uploader(
        "Upload PDFs/TXT/MD",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Index uploaded files", type="primary", disabled=not uploaded):
        total = 0
        for f in uploaded:
            try:
                name = f.name
                if name.lower().endswith(".pdf"):
                    res = ingest_pdf(st.session_state.tenant, name, f.getvalue())
                else:
                    text = f.getvalue().decode("utf-8", errors="ignore")
                    res = ingest_text(st.session_state.tenant, name, text)

                chunks = int(res.get("chunks_indexed", 0))
                total += chunks
                st.success(f"Indexed {name} → chunks: {chunks}")
            except Exception as e:
                st.error(f"Failed {f.name}: {e}")

        st.info(f"Total chunks indexed: {total}")

    st.divider()
    st.subheader("Cleanup")
    st.caption("Clears indexed vectors + saved raw PDFs for the current tenant.")

    if st.button("🧹 Clear this tenant (docs + index)", type="secondary"):
        try:
            r = requests.post(
                f"{RAG_SERVER_URL}/admin/clear-tenant",
                params={"tenant": st.session_state.tenant},
                timeout=60,
            )
            r.raise_for_status()
            st.success(f"Cleared tenant: {st.session_state.tenant}")
            st.session_state.messages = []
            st.rerun()
        except Exception as e:
            st.error(f"Cleanup failed: {e}")

st.divider()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask something about your documents…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                res = chat(st.session_state.tenant, question, top_k=top_k)
                answer = strip_citations(res.get("answer", ""))
                st.markdown(answer)
            except Exception as e:
                st.error(f"Chat failed: {e}")
                answer = ""

    st.session_state.messages.append({"role": "assistant", "content": answer})
