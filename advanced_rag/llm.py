"""Small LLM interface with OpenAI-compatible, Gemini, and deterministic local adapters."""
import os
from dataclasses import dataclass
@dataclass
class LLMResponse:
    text: str; model: str="local"; raw: dict|None=None
class BaseLLM:
    def generate(self,prompt,**kwargs)->LLMResponse: raise NotImplementedError
class LocalLLM(BaseLLM):
    def generate(self,prompt,**kwargs):
        # Deterministic extractive fallback keeps the offline demo useful and grounded.
        import re
        match=re.search(r"\[Source 1:[^\n]*\]\n(.+?)(?:\n\n\[Source|$)",prompt,re.S)
        if match:
            fact=" ".join(match.group(1).strip().split())
            return LLMResponse(f"Based on the retrieved evidence: {fact} [Source 1]")
        return LLMResponse("I cannot provide a grounded answer because no evidence was retrieved.")
class OpenAICompatibleLLM(BaseLLM):
    def __init__(self,api_key=None,model="gpt-4o-mini",base_url=None): self.api_key=api_key or os.getenv("OPENAI_API_KEY"); self.model=model; self.base_url=base_url
    def generate(self,prompt,**kwargs):
        try:
            from openai import OpenAI
            client=OpenAI(api_key=self.api_key,base_url=self.base_url or None)
            r=client.chat.completions.create(model=self.model,messages=[{"role":"user","content":prompt}],temperature=kwargs.get("temperature",0),max_tokens=kwargs.get("max_tokens",1000))
            return LLMResponse(r.choices[0].message.content or "",self.model,r.model_dump() if hasattr(r,"model_dump") else {})
        except Exception as e: return LLMResponse(f"LLM unavailable: {e}",self.model)
class GeminiLLM(BaseLLM):
    def __init__(self,api_key=None,model="gemini-1.5-flash"): self.api_key=api_key or os.getenv("GEMINI_API_KEY"); self.model=model
    def generate(self,prompt,**kwargs):
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key); r=genai.GenerativeModel(self.model).generate_content(prompt)
            return LLMResponse(r.text,self.model)
        except Exception as e: return LLMResponse(f"LLM unavailable: {e}",self.model)
def get_llm(provider="none",**kwargs):
    p=(provider or "none").lower()
    if p in {"openai","nvidia","openai-compatible","openai_compatible"}:
        base=kwargs.get("base_url") or ("https://integrate.api.nvidia.com/v1" if p=="nvidia" else None)
        return OpenAICompatibleLLM(api_key=kwargs.get("api_key"),model=kwargs.get("model") or ("meta/llama-3.1-8b-instruct" if p=="nvidia" else "gpt-4o-mini"),base_url=base)
    if p in {"gemini","google"}: return GeminiLLM(api_key=kwargs.get("api_key"),model=kwargs.get("model") or "gemini-1.5-flash")
    return LocalLLM()
