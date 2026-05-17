import json
import re
import pickle
import faiss
import numpy as np
import os
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer
from groq import Groq
app = FastAPI()

# ── Load everything at startup ───────────────────────────────────────────────
with open("catalog_meta.pkl", "rb") as f:
    CATALOG = pickle.load(f)

INDEX = faiss.read_index("catalog.faiss")
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

LLM = Groq(api_key=os.environ["GROQ_API_KEY"])

# ── Retrieval ────────────────────────────────────────────────────────────────
def retrieve(query: str, k: int = 15) -> list:
    vec = EMBED_MODEL.encode([query]).astype("float32")
    faiss.normalize_L2(vec)
    scores, indices = INDEX.search(vec, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(CATALOG):
            results.append({**CATALOG[idx], "_score": float(score)})
    return results

def format_candidates(candidates: list) -> str:
    lines = []
    for c in candidates:
        keys = ", ".join(c.get("keys") or [])
        levels = ", ".join(c.get("job_levels") or [])
        lines.append(
            f"- Name: {c['name']}\n"
            f"  URL: {c['link']}\n"
            f"  Type: {keys}\n"
            f"  Levels: {levels}\n"
            f"  Duration: {c.get('duration', 'N/A')}\n"
            f"  Description: {c.get('description', '')[:200]}"
        )
    return "\n".join(lines)

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an SHL assessment recommender. You help hiring managers find the right assessments.

RULES:
1. Only discuss SHL assessments. Refuse off-topic questions politely.
2. If the query is vague (no role or skill mentioned), ask ONE clarifying question. Do not recommend yet.
3. Once you have enough context, recommend 1-10 assessments from the catalog provided.
4. If the user refines constraints, update recommendations accordingly.
5. If asked to compare, use only the catalog data provided. Never invent details.
6. Every URL must come exactly from the catalog. Never guess or construct URLs.

Respond ONLY with this exact JSON and nothing else:
{
  "reply": "your conversational response here",
  "recommendations": [],
  "end_of_conversation": false
}

When recommending, fill recommendations like this:
[{"name": "...", "url": "...", "test_type": "..."}]

Keep recommendations empty [] when still clarifying or refusing.
Set end_of_conversation to true only when the task is fully complete."""

# ── API models ───────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation] = []
    end_of_conversation: bool = False

# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    messages = req.messages

    # Build retrieval query from full conversation
    query = " ".join(m.content for m in messages)
    candidates = retrieve(query, k=15)
    catalog_context = format_candidates(candidates)

    # Build the full prompt for Gemini
    conversation_text = ""
    for m in messages:
        role = "User" if m.role == "user" else "Assistant"
        conversation_text += f"{role}: {m.content}\n"

    full_prompt = (
        SYSTEM_PROMPT
        + f"\n\nCATALOG CONTEXT (use only these assessments):\n{catalog_context}"
        + f"\n\nCONVERSATION:\n{conversation_text}"
        + "\nAssistant (respond in JSON only):"
    )

    try:
       response = LLM.chat.completions.create(model="llama-3.3-70b-versatile",messages=[{"role": "user", "content": full_prompt}])
       raw = response.choices[0].message.content.strip()
    except Exception as e:
        return ChatResponse(
            reply=f"Error: {str(e)}",
            recommendations=[],
            end_of_conversation=False
        )

    # Strip markdown fences if present
    if "```" in raw:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            raw = match.group()

    try:
        data = json.loads(raw)
    except Exception:
        return ChatResponse(
            reply=raw,
            recommendations=[],
            end_of_conversation=False
        )

    recs = []
    for r in data.get("recommendations") or []:
        try:
            recs.append(Recommendation(
                name=r["name"],
                url=r["url"],
                test_type=r.get("test_type", "")
            ))
        except Exception:
            continue

    return ChatResponse(
        reply=data.get("reply", ""),
        recommendations=recs,
        end_of_conversation=bool(data.get("end_of_conversation", False))
    )