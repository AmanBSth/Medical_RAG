
import requests
from typing import List, Dict
from config import API_KEY, MODEL, OPENROUTER_URL


class OpenRouterLLM:
    """Wrapper for OpenRouter API calls"""
    
    def __init__(self, key: str = API_KEY, model: str = MODEL):
        self.key = key
        self.model = model
        self.url = OPENROUTER_URL

    def _call(self, messages: List[Dict]) -> str:
        """Make API call to OpenRouter"""
        try:
            response = requests.post(
                self.url,
                json={"model": self.model, "messages": messages},
                headers={
                    "Authorization": f"Bearer {self.key}",
                    "Content-Type": "application/json"
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return f"LLM Error: {e}"

    def generate_summary(self, text: str, max_length: int = 300) -> str:
        """Generate a summary of the given text"""
        messages = [
            {
                "role": "system", 
                "content": "You are a medical researcher. Provide concise, accurate summaries."
            },
            {
                "role": "user", 
                "content": f"Summarize this medical research paper in {max_length} words or less. "
                          f"Focus on objectives, methods, results, and conclusions:\n\n{text[:8000]}"
            }
        ]
        return self._call(messages)
    
    def answer_question(self, context: str, question: str) -> str:
        """Answer a question based on provided context"""
        messages = [
            {
                "role": "system", 
                "content": "You are a medical research assistant. Answer questions based on the "
                          "provided research papers. Be precise and cite sections. When referencing "
                          "tables, explicitly mention table content."
            },
            {
                "role": "user", 
                "content": f"Context from research papers:\n\n{context}\n\n"
                          f"Question: {question}\n\n"
                          f"Provide a detailed answer based on the context above."
            }
        ]
        return self._call(messages)