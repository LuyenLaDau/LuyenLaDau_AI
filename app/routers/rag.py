from fastapi import APIRouter, HTTPException
from app.schemas import RAGQueryRequest, RAGQueryResponse
from app.core.embeddings import embedding_engine
from app.core.ollama_client import ollama_client
from app.core.vector_store import vector_store
from app.core.personas import get_persona_prompt, PersonaType

router = APIRouter(prefix="/api/v1/rag", tags=["RAG (Retrieval-Augmented Generation)"])

@router.post("/query", response_model=RAGQueryResponse)
def rag_query(req: RAGQueryRequest):
    """
    RAG Endpoint: 
    1. Retrieval qua PostgreSQL pgvector (Supabase/Railway) hoặc văn bản truyền trực tiếp.
    2. Persona System Prompt gắn vào prompt Llama 3.2 3B.
    """
    try:
        retrieved_contexts = []

        # 1. Option A: Retrieval từ PgVector DB
        query_vector = embedding_engine.encode([req.question])[0].cpu().tolist()
        vector_results = vector_store.similarity_search(query_vector, top_k=req.top_k)
        if vector_results:
            retrieved_contexts.extend([r["content"] for r in vector_results])

        # 2. Option B: Retrieval bổ sung từ payload truyền vào
        if req.context_documents:
            retrieved_contexts.extend(req.context_documents)

        # 3. Lấy Persona Prompt (Strict Tech Lead, Friendly HR, Senior Engineer, PM)
        selected_persona = req.persona or PersonaType.STRICT_TECH_LEAD
        persona_prompt = get_persona_prompt(selected_persona)

        # 4. Sinh câu trả lời với Llama 3.2 3B
        full_context_str = "\n---\n".join(retrieved_contexts) if retrieved_contexts else "Không có văn bản tham khảo bổ sung."
        prompt = (
            f"{persona_prompt}\n\n"
            f"Tài liệu tham khảo:\n{full_context_str}\n\n"
            f"Câu hỏi: {req.question}\n\n"
            f"Trả lời:"
        )
        generated_answer = ollama_client.generate(prompt, temperature=0.2)

        return {
            "retrieved_contexts": retrieved_contexts,
            "generated_answer": generated_answer,
            "persona_used": selected_persona
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi quy trình RAG: {str(e)}")
