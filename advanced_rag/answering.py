"""Grounded answer orchestration and citation validation."""
import re
from .context import build_context,sources
from .evaluation import evaluate_evidence

def answer_prompt(question,context):
    return f"""Answer the question using ONLY the evidence below. Do not use outside knowledge or invent missing details. If evidence is insufficient, say exactly that the information is unavailable in the provided knowledge base. Cite supported claims inline using [Source N].\n\nQuestion: {question}\n\nEvidence:\n{context}"""

def validate_answer(text,chunks):
    cited=set(re.findall(r"\[Source\s+\d+\]",text)); valid={f"[Source {i}]" for i,_ in enumerate(chunks,1)}
    return {"grounded":bool(cited & valid),"citations":sorted(cited & valid),"unknown_citations":sorted(cited-valid),"warning":None if cited&valid else "Answer contains no evidence citations."}

def grounded_answer(question,chunks,llm,max_chars=7000):
    evidence=evaluate_evidence(question,chunks); context=build_context(chunks,max_chars)
    if evidence["status"] in {"NOT_SUPPORTED","UNCERTAIN"}:
        text="The requested information is not available in the provided knowledge base."
        return {"answer":text,"sources":sources(chunks),"validation":{"grounded":False,"citations":[],"unknown_citations":[],"warning":"No supporting evidence"},"evidence":evidence,"model":"none","context_chars":len(context)}
    response=llm.generate(answer_prompt(question,context))
    return {"answer":response.text,"sources":sources(chunks),"validation":validate_answer(response.text,chunks),"evidence":evidence,"model":response.model,"context_chars":len(context)}
