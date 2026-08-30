"""Application service shared by CLI, API and UI."""
from .config import Settings
from .embeddings import Embedder
from .ingestion import ingest
from .profiling import profile
from .vector_store import QdrantStore
from .retrieval import hybrid_retrieve, expand_query, evaluate_evidence, rerank
from .llm import get_llm
from .answering import grounded_answer

class RAGApp:
    def __init__(self,settings=None):
        self.settings=(settings or Settings.from_env()).ensure_dirs()
        self.embedder=Embedder(self.settings.embedding_model,self.settings.embedding_dim)
        self.store=QdrantStore(self.settings.data_dir/"vectors.json",self.settings.collection_name,self.embedder,self.settings.qdrant_url,self.settings.qdrant_path)
        self.chunks=[]; self.profile_data={}; self.last_debug={}
        p=self.settings.llm_provider.lower()
        key=self.settings.gemini_api_key if p in {"gemini","google"} else self.settings.nvidia_api_key if p=="nvidia" else self.settings.api_key
        self.llm=get_llm(p,api_key=key,model=self.settings.llm_model,base_url=self.settings.api_base or None)
    def ingest(self,root=None,force=False):
        self.chunks,stats=ingest(root or self.settings.knowledge_dir,self.settings.data_dir,self.settings.chunk_size,self.settings.chunk_overlap,force)
        self.store.delete_sources(stats.get("changed",[])+stats.get("removed",[]))
        if self.chunks: self.store.upsert(self.chunks)
        merged={c.chunk_id:c for c in self.chunks}; merged.update({r["id"]:self.store._chunk(r) for r in self.store.records})
        self.chunks=list(merged.values()); self.profile_data=profile(self.chunks)
        return stats
    def query(self,question,k=None):
        if not self.chunks:
            self.chunks=[self.store._chunk(r) for r in self.store.records]; self.profile_data=profile(self.chunks)
        top=k or self.settings.top_k
        found=hybrid_retrieve(question,self.chunks,self.store,self.embedder,top,self.profile_data,expand=False)
        evidence=evaluate_evidence(question,found)
        expanded=False
        # Domain relevance is informational only; weakness triggers, never prevents, search.
        if evidence["status"] in {"UNCERTAIN","NOT_SUPPORTED"} and self.chunks:
            expanded=True
            q=expand_query(question,self.chunks)
            found=rerank(question, hybrid_retrieve(q,self.chunks,self.store,self.embedder,max(top*3,20),self.profile_data,expand=False), self.profile_data)[:top]
            evidence=evaluate_evidence(question,found)
        if len(self.chunks)<=30 and evidence["status"] in {"UNCERTAIN","NOT_SUPPORTED"}:
            found=rerank(question,list(self.chunks),self.profile_data)[:top]
            evidence=evaluate_evidence(question,found)
        self.last_debug={"expanded":expanded,"evidence":evidence,"profile":self.profile_data,"chunks":[c.chunk_id for c in found]}
        result=grounded_answer(question,found,self.llm,self.settings.context_chars)
        result["status"]=evidence["status"]; result["debug"]=self.last_debug if self.settings.extra.get("debug",False) else None
        return result
