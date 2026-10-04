# AI Microservice - Automated Candidate Answer Evaluation

Dự án AI đánh giá tự động câu trả lời của ứng viên kết hợp **Llama 3.2 3B**, **BERT Score (Precision/Recall/F1)**, **Answer Relevance (Cosine Similarity)**, **pgvector RAG**, **Personas System Prompts** và **NLI (Natural Language Inference - Hallucination Control)**.

---

## 📁 Cấu trúc Thư mục AI Hoàn Chỉnh

```
LuyenLaDau_AI/
├── .env                        # Biến môi trường local (OLLAMA_HOST, DATABASE_URL, v.v.)
├── .env.example                # File mẫu biến môi trường
├── Dockerfile                  # Dockerfile build image chạy cùng Docker Compose
├── requirements.txt            # Thư viện Python (pydantic-settings, pgvector, pytest...)
├── README.md
├── app/
│   ├── main.py                 # FastAPI Web Server chính
│   ├── schemas.py              # Backward-compatibility schema re-exports
│   ├── common/                 # Tầng dùng chung (Shared Infrastructure)
│   │   ├── config.py           # Settings loader đọc .env
│   │   ├── constants.py        # Centralized constants, penalties, weights
│   │   ├── rating.py           # Rating scale resolution
│   │   ├── doc_parser.py       # Wrapper Microsoft MarkItDown (PDF/DOCX -> MD)
│   │   ├── llm/                # Ollama client & JSON extraction utilities
│   │   └── ml/                 # paraphrase-multilingual-MiniLM-L12-v2 embeddings, DeBERTa NLI & pgvector
│   ├── domains/                # Các Business Domains độc lập
│   │   ├── interview/          # Domain Mock Interview & Answer Evaluation
│   │   │   ├── schemas.py      # DTOs: TurnMessage, Start, Turn, Finalize, Scenarios, Composite
│   │   │   ├── personas.py     # Personas system prompts
│   │   │   ├── context.py      # Request context resolution
│   │   │   ├── service.py      # Dialogue generator & LLM judge
│   │   │   ├── evaluator.py    # CompositeEvaluator (LLM Judge 60% + F1 25% + AR 15% + NLI)
│   │   │   └── router.py       # Endpoints: /mock-interview/*, /evaluate/*, /rag/*, /hallucination/*
│   │   └── cv/                 # Domain CV Analysis & Rating
│   │       ├── schemas.py      # DTOs: CvStructuredData, CvAnnotationItem, CvRateResponse
│   │       ├── matcher.py      # Bipartite skill coverage matcher (JD vs CV skills)
│   │       ├── grader.py       # Two-stage decoupled CV grader & Rough.js red-pen annotations
│   │       └── router.py       # Endpoints: /evaluate/cv, /mock-interview/parse-cv
│   ├── core/                   # Backward-compatibility shims
│   └── routers/                # Backward-compatibility router shims
├── configs/
│   └── config.py               # Redirect settings từ app.common.config
├── data/                       # Chứa file JSON/JSONL dataset
├── models/                     # Thư mục chứa file GGUF, Modelfile & LoRA Adapters
├── scripts/
│   ├── download_hf.py          # Script tải dataset từ HuggingFace
│   ├── clean_dataset.py        # Làm sạch & chuẩn hóa dataset
│   └── build_vector_db.py      # Refresh/Seed kiến thức tài liệu vào PostgreSQL pgvector
├── tests/                      # Unit tests & Integration tests
└── training/
    ├── train_sft.py            # Huấn luyện SFT với QLoRA (NF4 4-bit)
    └── train_dpo.py            # Huấn luyện DPO (Direct Preference Optimization)
```

---

## 🚀 1. Hướng dẫn Khởi chạy Môi trường Python

```bash
# 1. Tạo môi trường ảo Python
python -m venv venv

# 2. Kích hoạt môi trường ảo (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

---

## 🧪 2. Chạy Unit Tests

```bash
pytest tests/
```

---

## 📡 3. Chạy REST API Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Swagger UI**: `http://localhost:8000/docs`
