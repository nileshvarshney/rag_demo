import gradio as gr
from rag_engine.config import settings
from ui_common.client import ingest_text, ingest_pdf, chat

def index_files(tenant: str, files):
    if not files:
        return "No files selected."
    msgs = []
    total = 0
    for f in files:
        name = getattr(f, "name", "uploaded")
        base = name.split("/")[-1]
        try:
            if base.lower().endswith(".pdf"):
                with open(name, "rb") as fp:
                    res = ingest_pdf(tenant, base, fp.read())
            else:
                with open(name, "r", encoding="utf-8", errors="ignore") as fp:
                    res = ingest_text(tenant, base, fp.read())
            total += int(res.get("chunks_indexed", 0))
            msgs.append(f"Indexed {base} → chunks: {res.get('chunks_indexed')} (doc_id={res.get('doc_id')})")
        except Exception as e:
            msgs.append(f"FAILED {base}: {e}")
    msgs.append(f"Total chunks indexed: {total}")
    return "\n".join(msgs)

def chat_fn(tenant: str, top_k: int, message: str, history):
    res = chat(tenant, message, top_k=top_k)
    answer = res.get("answer", "")
    sources = res.get("sources", [])
    if sources:
        src_lines = []
        for s in sources:
            page = f"page {s.get('page')}" if s.get("page") else ""
            src_lines.append(f"[{s.get('source_id')}] {s.get('source_name')} {page}\n{s.get('snippet','')}")
        answer = f"{answer}\n\n---\n### Sources\n" + "\n\n".join(src_lines)
    return answer

with gr.Blocks(title="RAG Chatbot (UI → Backend)") as demo:
    gr.Markdown("# 📄 RAG Chatbot (Gradio UI → FastAPI Backend)")
    gr.Markdown("Run backend first: `uvicorn rag_server.app:app --port 8000 --reload`")

    with gr.Row():
        tenant = gr.Textbox(value=settings.DEFAULT_TENANT, label="Tenant")
        top_k = gr.Slider(3, 15, value=8, step=1, label="Top-K retrieval")

    with gr.Row():
        files = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], label="Upload PDFs/TXT/MD")
        index_btn = gr.Button("Index files", variant="primary")

    index_log = gr.Textbox(lines=6, label="Index log")
    index_btn.click(fn=index_files, inputs=[tenant, files], outputs=index_log)

    gr.ChatInterface(fn=lambda msg, hist: chat_fn(tenant.value, int(top_k.value), msg, hist))

if __name__ == "__main__":
    demo.launch()
