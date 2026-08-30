"""Streamlit UI kept optional so the core remains dependency-light."""
def run(rag=None):
    try: import streamlit as st
    except ImportError as e: raise RuntimeError("Install streamlit to use the UI") from e
    try: from .app import RAGApp
    except ImportError: from advanced_rag.app import RAGApp
    service=rag or RAGApp(); st.title("Advanced Local RAG"); st.caption("Local-first grounded document search")
    if st.button("Ingest / refresh knowledge"): st.json(service.ingest())
    q=st.text_input("Ask a question")
    if q:
        result=service.query(q); st.write(result["answer"]); st.subheader("Sources"); st.json(result["sources"])
if __name__ == "__main__": run()
