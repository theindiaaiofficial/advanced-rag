from advanced_rag.ingestion import Chunk
from advanced_rag.retrieval import bm25_search, hybrid_retrieve
from advanced_rag.embeddings import Embedder
from advanced_rag.vector_store import LocalVectorStore

def test_hybrid_finds_exact_and_soft_domain():
    cs=[Chunk("The refund policy allows returns within thirty days.","1","refund.md"),Chunk("Our office is in Berlin.","2","about.txt")]
    assert hybrid_retrieve("refund policy",cs,k=1)[0].chunk_id=="1"

def test_small_kb_vector_fallback(tmp_path):
    e=Embedder(); s=LocalVectorStore(tmp_path/"v.json",embedder=e); cs=[Chunk("Python is a programming language.","1","x.txt")]; s.upsert(cs)
    assert hybrid_retrieve("programming language",cs,s,e,k=1,expand=False)[0].chunk_id=="1"
