"""FastAPI HTTP API."""
from .app import RAGApp

def create_app(rag=None):
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as e: raise RuntimeError("Install fastapi and uvicorn to use the API") from e
    app=FastAPI(title="Advanced Local RAG",version="1.0"); service=rag or RAGApp()
    class ChatRequest(BaseModel):
        message: str = Field(min_length=1)
        k: int|None = Field(default=None, ge=1, le=50)
    @app.get("/health")
    def health(): return {"status":"ok","chunks":len(service.chunks)}
    @app.post("/ingest")
    def ingest_endpoint(force: bool=False): return service.ingest(force=force)
    @app.post("/chat")
    def chat_endpoint(body: ChatRequest):
        try: return service.query(body.message,body.k)
        except Exception as e: raise HTTPException(status_code=500,detail=f"Query failed: {e}")
    @app.post("/query")
    def query_endpoint(body: ChatRequest): return chat_endpoint(body)
    @app.get("/debug/retrieval")
    def debug_endpoint():
        if not service.settings.extra.get("debug",False): raise HTTPException(status_code=404,detail="Debug mode is disabled")
        return service.last_debug
    return app
