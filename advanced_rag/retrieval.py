"""Multi-strategy retrieval with soft domain signals and evidence-first decisions."""
from collections import Counter
import math, re
from .profiling import domain_score

_STOPWORDS={"a","an","the","is","are","was","were","what","which","who","how","much","does","do","did","of","for","to","in","on","and","or","will","can","i","my","it","this","that","with","when","where","why"}
_SYNONYMS={"cancellation":"cancel","canceled":"cancel","cancelled":"cancel","receive":"refund","received":"refund","back":"refund","money":"refund","flat":"property","homes":"property","home":"property"}
def tokens(s):
    return [_SYNONYMS.get(t,t) for t in re.findall(r"[A-Za-z0-9_/-]+", s.lower()) if t not in _STOPWORDS]

def exact_search(query, chunks, k=20):
    q=query.lower().strip()
    # Phrase hits first, then exact entity/term coverage.
    phrase=[c for c in chunks if q and q in c.text.lower()]
    terms=set(tokens(query)); rest=[c for c in chunks if c not in phrase and terms & set(tokens(c.text))]
    return (phrase + sorted(rest,key=lambda c:len(terms & set(tokens(c.text))),reverse=True))[:k]

def keyword_search(query,chunks,k=20):
    q=set(tokens(query))
    return sorted(chunks,key=lambda c:(len(q & set(tokens(c.text))), len(c.text)),reverse=True)[:k]

def bm25_search(query,chunks,k=20):
    q=tokens(query); docs=[tokens(c.text) for c in chunks]; n=len(docs)
    df=Counter(x for d in docs for x in set(d)); avg=sum(map(len,docs))/max(n,1); out=[]
    for c,d in zip(chunks,docs):
        tf=Counter(d); score=0.0
        for t in q:
            if tf[t]:
                idf=math.log(1+(n-df[t]+.5)/(df[t]+.5))
                score += idf*tf[t]*2/(tf[t]+1.5*(.25+.75*len(d)/max(avg,1)))
        out.append((score,c))
    return [c for _,c in sorted(out,key=lambda x:x[0],reverse=True)[:k]]

def rrf(rankings,k=60,limit=20):
    scores={}; objects={}
    for ranking in rankings:
        for rank,c in enumerate(ranking):
            scores[c.chunk_id]=scores.get(c.chunk_id,0)+1/(k+rank+1); objects[c.chunk_id]=c
    result=sorted(objects.values(),key=lambda c:scores[c.chunk_id],reverse=True)[:limit]
    for c in result: c.retrieval["rrf"]=scores[c.chunk_id]; c.score=scores[c.chunk_id]
    return result

def rerank(query,chunks,profile=None):
    q=set(tokens(query)); ds=domain_score(query,profile or {})
    out=[]
    for c in chunks:
        ct=set(tokens(c.text)); overlap=len(q&ct)/max(1,len(q)); phrase=float(query.lower() in c.text.lower())
        c.retrieval.update({"lexical":overlap,"domain":ds})
        c.score=.65*overlap+.25*phrase+.10*ds
        out.append(c)
    return sorted(out,key=lambda c:c.score,reverse=True)

def expand_query(query,chunks,limit=5):
    q=set(tokens(query)); freq=Counter(t for c in chunks for t in tokens(c.text) if t not in q and len(t)>2)
    return query+" "+" ".join(t for t,_ in freq.most_common(limit))

def evaluate_evidence(query,chunks):
    q=set(tokens(query))
    coverage=max((len(q&set(tokens(c.text)))/max(1,len(q)) for c in chunks),default=0.0)
    exact=any(query.lower() in c.text.lower() for c in chunks)
    strong=sum(1 for c in chunks if c.score >= .20)
    if exact or coverage>=.55 or strong>=2: status="SUPPORTED"
    elif coverage>=.20 and chunks: status="PARTIALLY_SUPPORTED"
    elif coverage>0 and chunks: status="UNCERTAIN"
    else: status="NOT_SUPPORTED"
    return {"coverage":coverage,"count":len(chunks),"sources":len({c.source for c in chunks}),"sufficient":status in {"SUPPORTED","PARTIALLY_SUPPORTED"},"status":status}

def hybrid_retrieve(query,chunks,store=None,embedder=None,k=8,profile=None,expand=False):
    rankings=[exact_search(query,chunks),keyword_search(query,chunks),bm25_search(query,chunks)]
    if store and embedder: rankings.append(store.search(embedder.embed([query])[0],max(k*3,20)))
    if expand and chunks:
        q=expand_query(query,chunks)
        rankings.extend([keyword_search(q,chunks),bm25_search(q,chunks)])
    return rerank(query,rrf(rankings,limit=max(k*3,20)),profile)[:k]

class Reranker:
    """Optional cross-encoder with deterministic lexical fallback."""
    def __init__(self,model=None):
        self.model=None
        if model:
            try:
                from sentence_transformers import CrossEncoder
                self.model=CrossEncoder(model)
            except Exception: pass
    def rerank(self,query,chunks,profile=None):
        if self.model is None: return rerank(query,chunks,profile)
        try:
            scores=self.model.predict([(query,c.text) for c in chunks])
            for c,s in zip(chunks,scores):
                c.score=float(s)
                c.retrieval["cross_encoder"]=float(s)
            return sorted(chunks,key=lambda c:c.score,reverse=True)
        except Exception:
            return rerank(query,chunks,profile)

class HybridRetriever:
    def __init__(self,chunks,store=None,embedder=None,profile=None): self.chunks=chunks; self.store=store; self.embedder=embedder; self.profile=profile or {}
    def retrieve(self,query,k=8,expand=False): return hybrid_retrieve(query,self.chunks,self.store,self.embedder,k,self.profile,expand)
