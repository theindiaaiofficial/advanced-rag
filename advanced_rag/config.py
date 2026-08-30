"""Configuration loaded from environment and YAML without requiring PyYAML."""
from dataclasses import dataclass, field
from pathlib import Path
import os

@dataclass
class Settings:
    knowledge_dir: Path = Path("knowledge")
    data_dir: Path = Path(".rag_data")
    collection_name: str = "knowledge"
    embedding_model: str = "lexical"
    embedding_dim: int = 384
    chunk_size: int = 900
    chunk_overlap: int = 120
    top_k: int = 8
    retrieval_k: int = 20
    rrf_k: int = 60
    min_domain_score: float = 0.12
    context_chars: int = 7000
    llm_provider: str = "none"
    llm_model: str = ""
    api_key: str = ""
    gemini_api_key: str = ""
    nvidia_api_key: str = ""
    api_base: str = ""
    host: str = "127.0.0.1"
    port: int = 8000
    qdrant_url: str = ""
    qdrant_path: Path = Path(".rag_data/qdrant")
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides):
        vals = {
            "knowledge_dir": Path(os.getenv("RAG_KNOWLEDGE_DIR", "knowledge")),
            "data_dir": Path(os.getenv("RAG_DATA_DIR", ".rag_data")),
            "collection_name": os.getenv("RAG_COLLECTION", "knowledge"),
            "embedding_model": os.getenv("RAG_EMBEDDING_MODEL", "lexical"),
            "embedding_dim": int(os.getenv("RAG_EMBEDDING_DIM", "384")),
            "chunk_size": int(os.getenv("RAG_CHUNK_SIZE", "900")),
            "chunk_overlap": int(os.getenv("RAG_CHUNK_OVERLAP", "120")),
            "top_k": int(os.getenv("RAG_TOP_K", "8")),
            "retrieval_k": int(os.getenv("RAG_RETRIEVAL_K", "20")),
            "rrf_k": int(os.getenv("RAG_RRF_K", "60")),
            "min_domain_score": float(os.getenv("RAG_MIN_DOMAIN_SCORE", "0.12")),
            "context_chars": int(os.getenv("RAG_CONTEXT_CHARS", "7000")),
            "llm_provider": os.getenv("RAG_LLM_PROVIDER", "none"),
            "llm_model": os.getenv("RAG_LLM_MODEL", ""),
            "api_key": os.getenv("OPENAI_API_KEY", ""),
            "gemini_api_key": os.getenv("GEMINI_API_KEY", ""),
            "nvidia_api_key": os.getenv("NVIDIA_API_KEY", ""),
            "api_base": os.getenv("RAG_API_BASE", ""),
            "host": os.getenv("RAG_HOST", "127.0.0.1"),
            "port": int(os.getenv("RAG_PORT", "8000")),
            "qdrant_url": os.getenv("QDRANT_URL", ""),
            "qdrant_path": Path(os.getenv("QDRANT_PATH", ".rag_data/qdrant")),
        }
        vals.update(overrides)
        for key in ("knowledge_dir", "data_dir", "qdrant_path"):
            if isinstance(vals.get(key), str): vals[key] = Path(vals[key])
        if "qdrant_path" not in overrides and not os.getenv("QDRANT_PATH"):
            vals["qdrant_path"] = vals["data_dir"] / "qdrant"
        s = cls(**vals)
        s.data_dir.mkdir(parents=True, exist_ok=True)
        return s

    @classmethod
    def from_yaml(cls,path,**overrides):
        p=Path(path)
        try:
            import yaml
            values=yaml.safe_load(p.read_text()) or {}
        except ImportError:
            values={}
            for line in p.read_text().splitlines():
                if line.strip() and not line.lstrip().startswith("#") and ":" in line:
                    key,value=line.split(":",1); values[key.strip()]=value.strip().strip("\\\"'")
        values.update(overrides)
        for key in ("embedding_dim","chunk_size","chunk_overlap","top_k","retrieval_k","rrf_k","context_chars","port"):
            if key in values:
                try: values[key]=int(values[key])
                except (TypeError,ValueError): pass
        return cls.from_env(**values)
    def ensure_dirs(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.parent.mkdir(parents=True, exist_ok=True)
        return self
