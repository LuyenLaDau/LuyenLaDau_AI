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
│   ├── schemas.py              # Pydantic Schemas (Request/Response Models, PersonaEnum)
│   ├── routers/
│   │   ├── evaluate.py         # Endpoints Kịch bản A (F1-Score) & Kịch bản B (Answer Relevance)
│   │   ├── rag.py              # Endpoints RAG với pgvector & Persona System Prompt
│   │   └── hallucination.py    # Endpoints NLI DeBERTa (Kiểm soát Ảo tưởng)
│   └── core/
│       ├── config.py           # Settings loader với Pydantic-Settings đọc .env
│       ├── ollama_client.py    # Client giao tiếp với Ollama (llama3.2:3b)
│       ├── embeddings.py       # Mô hình all-MiniLM-L6-v2 & Tính toán Similarity/F1
│       ├── nli.py              # Mô hình DeBERTa Cross-Encoder NLI
│       ├── vector_store.py     # Quản lý kết nối & similarity_search() PostgreSQL pgvector
│       └── personas.py         # System prompts cho 4 Personas (Strict Tech Lead, HR, Senior, PM)
├── configs/
│   └── config.py               # Redirect settings từ app.core.config
├── data/                       # Chứa file JSON/JSONL dataset
├── models/                     # Thư mục chứa file GGUF, Modelfile & LoRA Adapters
├── scripts/
│   ├── download_hf.py          # Script tải dataset từ HuggingFace
│   ├── clean_dataset.py        # Làm sạch & chuẩn hóa dataset (lọc Ankshi dataset)
│   └── build_vector_db.py      # Refresh/Seed kiến thức tài liệu vào PostgreSQL pgvector
├── tests/
│   ├── test_scenario_a.py      # Unit test kiểm tra công thức F1-Score / Recall / Precision
│   ├── test_scenario_b.py      # Unit test kiểm tra Answer Relevance
│   └── test_nli.py             # Unit test kiểm tra NLI Hallucination Score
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
