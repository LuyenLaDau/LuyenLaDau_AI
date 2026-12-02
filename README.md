# AI service — Luyện Là Đậu

FastAPI xử lý phỏng vấn, chấm CV, embeddings/RAG/NLI, tổng hợp giọng nói và giám sát camera. Xem [cấu hình backend và dữ liệu cũ](../LuyenLaDau_Backend/docs/OWNERSHIP_MIGRATION.md) khi cập nhật cả project.

## AI gọi API hay chạy local?

Cả hai cách đều có trong code. `LLM_PROVIDER` trong `.env` quyết định mô hình ngôn ngữ dùng cho hội thoại và chấm điểm:

| Cấu hình | Nơi chạy LLM | Cần chuẩn bị |
|---|---|---|
| `LLM_PROVIDER=local` | Ollama qua `OLLAMA_HOST` | Ollama và model khớp `OLLAMA_MODEL_NAME` |
| `LLM_PROVIDER=cloud` | API tương thích Chat Completions | `AI_API_URL`, `AI_API_KEY`, `AI_MODEL` của nhà cung cấp |

FastAPI vẫn phải chạy trong cả hai trường hợp. MiniLM/DeBERTa, MarkItDown, OpenCV/YuNet và VieNeu là thành phần trên máy/server chạy Python; chọn cloud cho LLM không tự chuyển các thành phần này lên cloud.

Model được nạp khi tính năng cần đến nó, không tải toàn bộ mô hình ngay khi import FastAPI. YuNet đã có asset và license trong `app/domains/proctor/assets/`. Các mô hình NLP/TTS còn lại cần dependencies và model cache phù hợp khi sử dụng.

## Chạy local

Python 3.10+; chạy từ thư mục repo:

Image production dùng Python 3.11 và `requirements.lock` có hash. Khi xác minh image, cần chạy Docker build riêng; kết quả test trên Python local không thay thế bước này.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Điền cấu hình trong `.env`; không copy đè file đang chứa secrets của bạn. `INTERNAL_API_KEY` phải là chuỗi ngẫu nhiên dài ít nhất 32 ký tự, trùng `AI_SERVICE_API_KEY` ở backend. Có thể tự tạo bằng `python -c "import secrets; print(secrets.token_urlsafe(48))"`; không đưa giá trị vào Git hoặc frontend.

Với cấu hình Ollama mặc định:

```powershell
ollama pull llama3.2:3b
ollama serve
```

Nếu Ollama đã chạy như service, không cần mở thêm một instance. Đặt `OLLAMA_HOST=http://localhost:11434`, `OLLAMA_MODEL_NAME=llama3.2:3b`, `LLM_PROVIDER=local`. Nếu chọn cloud, đặt `LLM_PROVIDER=cloud` và điền URL/key/model hợp lệ của nhà cung cấp; không cần Ollama cho LLM.

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`GET /` xác nhận tiến trình API đang chạy, chưa xác nhận LLM hoặc model cache sẵn sàng. Frontend gọi backend cho chat/CV/chấm điểm; chỉ media/camera kết nối thẳng FastAPI bằng ticket ngắn hạn do backend ký. Cấu hình `CORS_ALLOWED_ORIGINS` đúng origin frontend khi chạy khác localhost.

## Contract và lỗi

- Business HTTP API yêu cầu header `X-Internal-API-Key`; không nhúng khoá này vào browser.
- Backend truyền session ID thật, seniority, ngôn ngữ, CV/JD, lịch sử đã lưu và phase. Không có `default_session` dùng chung.
- REST: `POST /mock-interview/start`, `/mock-interview/turn`, `/mock-interview/finalize-feedback`.
- SSE: `POST /mock-interview/turn-stream`. Stream thất bại phát error, không phát done với nội dung rỗng.
- CV: `POST /evaluate/cv` và `/mock-interview/parse-cv`, file PDF/DOCX tối đa 10 MB.
- Media: voice preview/TTS và `/ws/proctor` dùng ticket có hạn, có owner/session/purpose. Browser không được reset chứng cứ camera.
- AI hoặc model trả dữ liệu không hợp lệ sẽ báo lỗi; không tạo điểm 75/78.5 hay rubric mặc định để giả kết quả thành công.

Backend/FE dành tối đa 300/330 giây cho các request AI dài. Nên theo dõi thời gian xử lý thực tế và cấu hình tài nguyên phù hợp; không có cam kết về tốc độ hay dung lượng VRAM.

## Bộ nhớ và context

Hybrid memory chỉ dùng khi LLM local và `ENABLE_HYBRID_MEMORY=true`. Tóm tắt dùng cloud client riêng, vì vậy cần cấu hình cloud nếu muốn nén lịch sử. Cloud tóm tắt lỗi thì giữ nguyên toàn bộ phần lịch sử chưa nén; không đánh dấu đã nén giả.

Summary lưu kèm số message đã bao phủ, có TTL/capacity; backend xoá memory khi phiên hoàn tất hoặc bị đóng. Không cắt bỏ các message nằm giữa summary cũ và cửa sổ gần nhất.

Giới hạn context lấy từ `OLLAMA_NUM_CTX` hoặc `CLOUD_CONTEXT_TOKENS`. Kiểm tra đầu vào dùng số byte UTF-8 cộng phần dành cho output như một giới hạn bảo thủ, không phải phép đo token thực. Request quá dài bị từ chối thay vì âm thầm bỏ câu trả lời. Không suy ra mức dùng VRAM từ việc giữ bốn message.

## Kiểm tra và training

```powershell
python -m pytest -q
```

Test mặc định cô lập cloud/ML/database, có kiểm tra API thật qua TestClient và chạy YuNet CPU với ảnh trống. Các test chất lượng MiniLM/NLI/đánh giá tổng hợp được đánh dấu `model_integration` và chỉ chạy khi chủ động bật môi trường có mô hình:

```powershell
python -m pytest -q --run-model-integration
```

Cần tự kiểm chứng camera/microphone thật, VieNeu, PostgreSQL/pgvector và nhà cung cấp LLM. Test với mock không xác nhận độ chính xác chấm điểm.

STT dùng `POST /stt/transcriptions` với service key do backend giữ. Cần FFmpeg trong PATH hoặc cấu hình `STT_FFMPEG`; model Whisper được nạp khi có yêu cầu. `STT_DEVICE`, `STT_MODEL`, `STT_MODEL_REVISION` và `STT_AUTO_DETECT_LANGUAGE` có trong `.env.example`. Redis là tùy chọn trong môi trường local; cấu hình `REDIS_HOST` và `REDIS_PASSWORD` để giữ chứng cứ camera qua lần khởi động lại tiến trình.

Mã benchmark STT nằm trong `benchmarks/stt/` và được đưa vào Git cùng bộ test; CI chạy cả nhóm `test_stt_*`. Ghi âm kèm bản chép tay `.txt`, dùng `python -m benchmarks.stt.prepare_interview_dataset <recordings> <output>` để đóng băng dữ liệu, rồi `python -m benchmarks.stt.evaluate_application --manifest <output>/manifest.jsonl --output <run> --warmup`. Thêm `--resume --check-only` để kiểm tra tiến độ mà không chạy lại suy luận. Các file âm thanh, kết quả và model cache không được đưa vào Git.

Training SFT/DPO là bước tuỳ chọn, không bắt buộc để dùng API. Dùng virtual environment riêng với `requirements-training.txt`; scripts trong `training/` dùng `BASE_MODEL_NAME`, `HF_TOKEN`, `LORA_*`, `DPO_BETA` từ settings. Cấu hình hiện có được kiểm tra bằng AST, chưa chạy huấn luyện GPU. Cần môi trường CUDA/bitsandbytes tương thích và dataset JSON tương ứng.
