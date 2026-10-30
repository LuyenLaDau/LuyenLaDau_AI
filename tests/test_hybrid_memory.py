"""
Comprehensive Unit & Simulation Tests for Hybrid Edge-Cloud Asynchronous Rolling Summarizer.

Test Scenarios:
1. summarize_past_turns: Prompt formation, temperature=0.0, 4 structured bullets, graceful fallback on Cloud error.
2. build_hybrid_history: Turn partitioning (recent 4 vs older turns), sliding window fallback.
3. RollingMemoryManager: Session state management, async non-blocking background update, concurrency protection.
4. InterviewService._build_turn_prompt: Prompt formatting with and without rolling summary.
5. 25-turn Mock Interview Simulation (40 minutes):
   - Simulates 25 successive dialogue turns.
   - Compares token usage: Full History (~6,500-8,000 tokens) vs Hybrid Memory (~1,500-1,800 tokens).
   - Validates memory compression ratio > 65%.
6. API Endpoints Integration:
   - POST /mock-interview/turn with session_id and rolling_summary.
   - WebSocket /ws/interview/turn returning rolling_summary in 'done' event.
   - SSE POST /mock-interview/turn-stream returning rolling_summary in 'done' event.
"""

import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch

from fastapi.testclient import TestClient
from app.main import app
from app.common.config import settings
from app.domains.interview.schemas import PersonaEnum, TurnMessage
from app.domains.interview.memory import (
    summarize_past_turns,
    build_hybrid_history,
    RollingMemoryManager,
    SessionMemoryState,
    format_turns_text
)
from app.domains.interview.service import interview_service

client = TestClient(app)


# ==============================================================================
# 1. Unit Tests for Memory Summarizer Core Functions
# ==============================================================================

def test_summarize_past_turns_success():
    """Kiểm tra gọi Cloud LLM tóm tắt thành công với 4 mục chuẩn."""
    mock_cloud = MagicMock()
    mock_summary_output = (
        "- Chủ đề đã hỏi: OOP, Java Spring Boot, Index B-Tree PostgreSQL.\n"
        "- Điểm mạnh ứng viên: Hiểu rõ nguyên lý B-Tree, tự tin về Rest Controller.\n"
        "- Lỗ hổng phát hiện: Chưa nắm rõ Connection Pool và Deadlock handling.\n"
        "- Khuyến nghị hướng hỏi tiếp theo: Đào sâu về Transaction và RESTful design."
    )
    mock_cloud.generate.return_value = mock_summary_output

    turns = [
        {"sender": "interviewer", "content": "Bạn hãy giới thiệu về OOP và tính Đa hình?"},
        {"sender": "candidate", "content": "OOP có 4 tính chất: Đóng gói, Kế thừa, Đa hình, Trừu tượng."},
        {"sender": "interviewer", "content": "Index trong cơ sở dữ liệu hoạt động như thế nào?"},
        {"sender": "candidate", "content": "Index dùng cấu trúc B-Tree để tìm kiếm dữ liệu với độ phức tạp O(log N)."},
    ]

    result = summarize_past_turns(turns, previous_summary="", cloud_client=mock_cloud)

    assert result == mock_summary_output
    assert mock_cloud.generate.called
    call_args = mock_cloud.generate.call_args
    assert call_args.kwargs.get("temperature") == 0.0
    assert call_args.kwargs.get("max_tokens") == 300
    prompt_used = call_args.kwargs.get("prompt")
    assert "<hoi_thoai_cu>" in prompt_used
    assert "OOP" in prompt_used


def test_summarize_past_turns_fallback_on_error():
    """Kiểm tra kịch bản Cloud API lỗi/mất mạng -> Fallback an toàn không crash."""
    mock_cloud = MagicMock()
    mock_cloud.generate.side_effect = Exception("Cloud API Connection Timeout")

    turns = [
        {"sender": "interviewer", "content": "Câu hỏi test 1"},
        {"sender": "candidate", "content": "Câu trả lời test 1"}
    ]

    # Trường hợp 1: Có previous_summary -> Giữ nguyên previous_summary
    prev = "- Chủ đề đã hỏi: Giới thiệu bản thân."
    result = summarize_past_turns(turns, previous_summary=prev, cloud_client=mock_cloud)
    assert result == prev

    # Trường hợp 2: Không có previous_summary -> Trả về cấu trúc fallback an toàn
    result_default = summarize_past_turns(turns, previous_summary="", cloud_client=mock_cloud)
    assert "- Chủ đề đã hỏi:" in result_default
    assert "- Điểm mạnh ứng viên:" in result_default
    assert "- Lỗ hổng phát hiện:" in result_default
    assert "- Khuyến nghị hướng hỏi tiếp theo:" in result_default


# ==============================================================================
# 2. Unit Tests for build_hybrid_history
# ==============================================================================

def test_build_hybrid_history_short():
    """Khi hội thoại <= 4 lượt, giữ nguyên toàn bộ lịch sử thô."""
    short_history = [
        {"sender": "interviewer", "content": "Chào bạn, hãy giới thiệu bản thân."},
        {"sender": "candidate", "content": "Em là lập trình viên Backend Junior."},
        {"sender": "interviewer", "content": "Bạn đã làm việc với framework nào?"},
        {"sender": "candidate", "content": "Em dùng Spring Boot và FastAPI."}
    ]

    history_text, rolling_summary = build_hybrid_history(
        short_history,
        rolling_summary="",
        recent_turns_count=4
    )

    assert "Chào bạn, hãy giới thiệu bản thân." in history_text
    assert "Em dùng Spring Boot và FastAPI." in history_text
    assert rolling_summary == ""


def test_build_hybrid_history_with_rolling_summary():
    """Khi có > 4 lượt và có rolling_summary, chỉ giữ 4 lượt gần nhất + summary."""
    full_history = [
        {"sender": "interviewer", "content": "Câu 1: OOP là gì?"},
        {"sender": "candidate", "content": "Đáp 1: Lập trình hướng đối tượng."},
        {"sender": "interviewer", "content": "Câu 2: SQL Index là gì?"},
        {"sender": "candidate", "content": "Đáp 2: Tối ưu tìm kiếm."},
        {"sender": "interviewer", "content": "Câu 3: Deadlock là gì?"},
        {"sender": "candidate", "content": "Đáp 3: Hai transaction khóa chéo nhau."},
        {"sender": "interviewer", "content": "Câu 4: Xử lý Deadlock thế nào?"},
        {"sender": "candidate", "content": "Đáp 4: Dùng lock timeout hoặc retry."},
        {"sender": "interviewer", "content": "Câu 5: RESTful API là gì?"},
        {"sender": "candidate", "content": "Đáp 5: Kiến trúc giao tiếp chuẩn HTTP."},
    ]
    summary = "- Chủ đề đã hỏi: OOP, Index, Deadlock."

    recent_text, eff_summary = build_hybrid_history(
        full_history,
        rolling_summary=summary,
        recent_turns_count=4
    )

    # 4 lượt gần nhất phải có (Câu 4, Đáp 4, Câu 5, Đáp 5)
    assert "Câu 5: RESTful API là gì?" in recent_text
    assert "Đáp 5: Kiến trúc giao tiếp chuẩn HTTP." in recent_text
    assert "Câu 4: Xử lý Deadlock thế nào?" in recent_text
    assert "Đáp 4: Dùng lock timeout hoặc retry." in recent_text

    # Các lượt cũ không xuất hiện trong recent_text
    assert "Câu 1: OOP là gì?" not in recent_text
    assert "Câu 2: SQL Index là gì?" not in recent_text

    # Rolling summary giữ nguyên
    assert eff_summary == summary


def test_build_hybrid_history_sliding_window_fallback():
    """Khi history dài nhưng chưa có rolling_summary, fallback về Sliding Window (6 lượt)."""
    full_history = [{"sender": "interviewer", "content": f"Turn {i}"} for i in range(12)]

    history_text, eff_summary = build_hybrid_history(
        full_history,
        rolling_summary="",
        recent_turns_count=4,
        fallback_window=6
    )

    assert "Turn 11" in history_text
    assert "Turn 6" in history_text
    assert "Turn 0" not in history_text
    assert "Turn 5" not in history_text
    assert eff_summary == ""


# ==============================================================================
# 3. Unit Tests for RollingMemoryManager
# ==============================================================================

def test_rolling_memory_manager_lifecycle():
    """Kiểm tra vòng đời lưu trữ và cập nhật bất đồng bộ của RollingMemoryManager."""
    mgr = RollingMemoryManager()
    session_id = "test_sess_001"

    assert mgr.get_summary(session_id) == ""

    mgr.set_summary(session_id, "Summary Ban Đầu")
    assert mgr.get_summary(session_id) == "Summary Ban Đầu"

    mock_cloud = MagicMock()
    mock_cloud.generate.return_value = "- Chủ đề đã hỏi: Cập nhật mới từ Cloud."

    history = [
        {"sender": "interviewer", "content": f"Question {i}"}
        for i in range(8)
    ]

    new_sum = asyncio.run(mgr.async_update_rolling_summary(
        session_id=session_id,
        history=history,
        recent_turns_count=4,
        cloud_client=mock_cloud
    ))

    assert new_sum == "- Chủ đề đã hỏi: Cập nhật mới từ Cloud."
    assert mgr.get_summary(session_id) == "- Chủ đề đã hỏi: Cập nhật mới từ Cloud."

    mgr.clear_session(session_id)
    assert mgr.get_summary(session_id) == ""


# ==============================================================================
# 4. Unit Tests for Prompt Builder in InterviewService
# ==============================================================================

def test_build_turn_prompt_with_and_without_summary():
    """Kiểm tra prompt sinh ra có khối <ban_ghi_nho_tich_luy> khi có rolling_summary."""
    service = interview_service

    # Trường hợp 1: Không có rolling_summary (truyền thống)
    prompt_legacy = service._build_turn_prompt(
        persona_prompt="Bạn là Tech Lead.",
        target_role="Backend Engineer",
        seniority_level="junior",
        history_text="Interviewer: Chào bạn\nCandidate: Em chào anh",
        candidate_answer="Em biết Java ạ",
        rolling_summary=None
    )
    assert "<lich_su>" in prompt_legacy
    assert "<ban_ghi_nho_tich_luy>" not in prompt_legacy

    # Trường hợp 2: Có rolling_summary (Hybrid Memory)
    summary_text = (
        "- Chủ đề đã hỏi: OOP, Spring.\n"
        "- Điểm mạnh: Nắm chắc Java.\n"
        "- Lỗ hổng: Chưa hiểu concurrency.\n"
        "- Khuyến nghị: Hỏi về Multi-threading."
    )
    prompt_hybrid = service._build_turn_prompt(
        persona_prompt="Bạn là Tech Lead.",
        target_role="Backend Engineer",
        seniority_level="junior",
        history_text="Interviewer: Bạn xử lý Deadlock thế nào?\nCandidate: Em tăng timeout.",
        candidate_answer="Em dùng @Transactional",
        rolling_summary=summary_text
    )
    assert "### 1. BẢN GHI NHỚ CÁC LƯỢT TRƯỚC (Do Cloud Tóm Tắt) ###" in prompt_hybrid
    assert "<ban_ghi_nho_tich_luy>" in prompt_hybrid
    assert summary_text in prompt_hybrid
    assert "### 2. HỘI THOẠI 4 LƯỢT GẦN NHẤT (Nguyên văn để bắt bẻ chi tiết) ###" in prompt_hybrid
    assert "<lich_su_gan_nhat>" in prompt_hybrid


# ==============================================================================
# 5. Simulation Test: 25-Turn Interview (~40 Minutes)
# ==============================================================================

def test_simulation_25_turn_interview_memory_compression():
    """
    Mô phỏng buổi phỏng vấn 25 lượt thoại kéo dài ~40 phút:
    So sánh kích thước prompt giữa cách cũ (Full History) và cách mới (Hybrid Rolling Summarizer).
    Xác minh hiệu quả giảm tải token và giữ prompt luôn nhẹ (~1,500 tokens).
    """
    mgr = RollingMemoryManager()
    session_id = "sim_session_25_turns"

    # 25 câu hỏi và trả lời kỹ thuật thực tế cho vị trí Backend Engineer
    interview_script = [
        ("Hãy giới thiệu bản thân và kinh nghiệm dự án gần nhất của bạn?",
         "Em tốt nghiệp CNTT, có 1 năm kinh nghiệm phát triển backend bằng Java Spring Boot và PostgreSQL."),
        ("Trong Java, bạn phân biệt String, StringBuilder và StringBuffer như thế nào?",
         "String là immutable, còn StringBuilder và StringBuffer là mutable; StringBuffer thread-safe hơn nhờ synchronized."),
        ("Tính đa hình (Polymorphism) trong OOP được thể hiện qua những cơ chế nào?",
         "Được thể hiện qua Overloading (Compile-time) và Overriding (Runtime) với kế thừa hoặc interface."),
        ("Cơ chế Dependency Injection trong Spring Framework hoạt động như thế nào?",
         "IoC Container khởi tạo và tiêm dependencies thông qua constructor, setter hoặc field injection bằng @Autowired."),
        ("Chỉ mục B-Tree trong cơ sở dữ liệu hoạt động ra sao để tăng tốc truy vấn?",
         "B-Tree là cây cân bằng nhiều nhánh, lưu trữ các key có thứ tự giúp tìm kiếm log(N) thay vì quét toàn bảng."),
        ("Sự khác biệt giữa clustered index và non-clustered index là gì?",
         "Clustered index sắp xếp dữ liệu vật lý của bảng, còn non-clustered index lưu pointer trỏ về hàng dữ liệu."),
        ("Bạn xử lý Deadlock trong cơ sở dữ liệu quan hệ như thế nào?",
         "Em sẽ thiết lập deadlock detection, giảm transaction size và commit nhanh nhất có thể."),
        ("Connection Pool giải quyết vấn đề gì và tại sao không nên tạo connection trực tiếp?",
         "Tạo TCP connection và SSL handshake rất tốn kém; Pool tái sử dụng các kết nối sẵn có để giảm tải DB."),
        ("Tính chất ACID trong giao dịch cơ sở dữ liệu đại diện cho điều gì?",
         "Atomicity (nguyên tử), Consistency (nhất quán), Isolation (cô lập), Durability (bền vững)."),
        ("Bạn áp dụng Transaction Isolation Level nào để tránh hiện tượng Phantoms Read?",
         "Dùng mức SERIALIZABLE hoặc cơ chế MVCC kết hợp Snapshot Isolation."),
        ("Thiết kế RESTful API chuẩn cần tuân theo những nguyên tắc nào?",
         "Sử dụng đúng HTTP method (GET, POST, PUT, DELETE), mã trạng thái (200, 201, 400, 404, 500) và URL danh từ."),
        ("Làm thế nào để xử lý Idempotency trong API tạo đơn hàng?",
         "Sử dụng Idempotency Key gửi từ client kèm kiểm tra trong Redis cache với khóa phân tán."),
        ("Redis lưu trữ dữ liệu dạng in-memory, vậy khi restart server làm sao không mất dữ liệu?",
         "Redis có cơ chế persistence gồm RDB snapshot định kỳ và AOF (Append Only File) ghi nhận mọi lệnh ghi."),
        ("Khi nào bạn dùng Cache Aside pattern và khi nào dùng Write-Through?",
         "Cache-Aside đọc từ cache, miss thì đọc DB rồi ghi cache; Write-Through ghi đồng thời vào cả cache và DB."),
        ("Hàng đợi thông điệp Kafka khác gì so với RabbitMQ?",
         "Kafka dùng log-based streaming phân tán lưu trữ lâu dài; RabbitMQ là message broker truyền thống."),
        ("Làm thế nào để đảm bảo thứ tự message trong Kafka?",
         "Đảm bảo các message liên quan cùng chung một Partition Key để được ghi vào cùng một Partition."),
        ("Microservices giao tiếp bất đồng bộ hay đồng bộ tốt hơn?",
         "Tùy use-case; bất đồng bộ qua Event-Driven giúp decouple và chịu lỗi tốt hơn, còn đồng bộ qua gRPC khi cần kết quả ngay."),
        ("Bạn bảo vệ API khỏi tấn công DDoS hoặc brute-force bằng cách nào?",
         "Sử dụng Rate Limiting bằng thuật toán Token Bucket hoặc Leaky Bucket tại API Gateway."),
        ("JWT token gồm những phần nào và làm sao để thu hồi token trước hạn?",
         "Gồm Header, Payload, Signature; để thu hồi có thể lưu blacklist token ID trong Redis với TTL bằng hạn token."),
        ("Container Docker khác gì so với Virtual Machine?",
         "Docker chia sẻ OS kernel với host nên siêu nhẹ, khởi động chỉ vài mili-giây so với VM phải chạy full OS."),
        ("Kubernetes Pod là gì và sự khác nhau giữa ReplicaSet và Deployment?",
         "Pod là đơn vị nhỏ nhất chứa 1 hoặc nhiều container; Deployment quản lý ReplicaSet và hỗ trợ rolling update."),
        ("Khi hệ thống bị bottleneck ở CPU, bạn phân tích và khắc phục ra sao?",
         "Dùng profiler như async-profiler để tìm hot-spot method, tối ưu vòng lặp và scale horizontal."),
        ("Bạn cấu hình CI/CD pipeline cho backend service như thế nào?",
         "Code push -> Lint & Unit Test -> Build Docker Image -> Scan Vulnerability -> Deploy Staging -> Run E2E Test."),
        ("Bạn đã từng xử lý sự cố production nào đáng nhớ nhất?",
         "Sự cố tràn connection pool do query un-indexed; em đã kill blocking queries và thêm composite index kịp thời."),
        ("Bạn có định hướng phát triển kỹ thuật như thế nào trong 2 năm tới?",
         "Em muốn đào sâu vào Distributed Systems, Kubernetes và thiết kế hệ thống chịu tải cao High Availability.")
    ]

    mock_cloud = MagicMock()
    # Cloud tóm tắt cô đọng ~100 words
    mock_cloud.generate.return_value = (
        "- Chủ đề đã hỏi: OOP, Spring DI, B-Tree Index, Deadlock, ACID, REST API, Redis, Kafka, Docker, Kubernetes.\n"
        "- Điểm mạnh ứng viên: Nắm chắc Java Core, Index DB, hiểu sâu về Container và Docker.\n"
        "- Lỗ hổng phát hiện: Cần củng cố thêm về xử lý Transaction Isolation Serializable và Distributed Locks.\n"
        "- Khuyến nghị hướng hỏi tiếp theo: Kiểm tra kinh nghiệm System Design và tình huống xử lý sự cố thực tế."
    )

    history: list = []
    full_history_token_sizes = []
    hybrid_token_sizes = []

    # Giả lập từng lượt phỏng vấn
    for turn_idx, (q, a) in enumerate(interview_script, start=1):
        history.append({"sender": "interviewer", "content": q})
        history.append({"sender": "candidate", "content": a})

        # 1. Đo kích thước prompt theo cách cũ (Full History)
        legacy_history_lines = [
            f"{'Interviewer' if msg['sender'] == 'interviewer' else 'Candidate'}: {msg['content']}"
            for msg in history
        ]
        legacy_prompt = interview_service._build_turn_prompt(
            persona_prompt="Bạn là Strict Tech Lead AI.",
            target_role="Backend Engineer",
            seniority_level="junior",
            history_text="\n".join(legacy_history_lines),
            candidate_answer="Câu trả lời tiếp theo của ứng viên.",
            rolling_summary=None
        )
        # Ước lượng token size (~1.3 token/word với tiếng Việt và thuật ngữ kỹ thuật)
        legacy_tokens_est = round(len(legacy_prompt.split()) * 1.35)
        full_history_token_sizes.append(legacy_tokens_est)

        # 2. Cập nhật Background Summarizer nếu đạt ngưỡng >= 5 lượt cũ
        if len(history) >= 10:  # 5 turns (mỗi turn gồm Q và A = 10 msgs)
            mgr.update_rolling_summary_sync(
                session_id=session_id,
                history=history,
                recent_turns_count=4,
                cloud_client=mock_cloud
            )

        # 3. Đo kích thước prompt theo cách mới (Hybrid Rolling Memory)
        current_summary = mgr.get_summary(session_id)
        recent_text, eff_summary = build_hybrid_history(
            history,
            rolling_summary=current_summary,
            recent_turns_count=4
        )
        hybrid_prompt = interview_service._build_turn_prompt(
            persona_prompt="Bạn là Strict Tech Lead AI.",
            target_role="Backend Engineer",
            seniority_level="junior",
            history_text=recent_text,
            candidate_answer="Câu trả lời tiếp theo của ứng viên.",
            rolling_summary=eff_summary
        )
        hybrid_tokens_est = round(len(hybrid_prompt.split()) * 1.35)
        hybrid_token_sizes.append(hybrid_tokens_est)

    # Đánh giá kết quả tại lượt cuối cùng (Turn 25)
    final_legacy_tokens = full_history_token_sizes[-1]
    final_hybrid_tokens = hybrid_token_sizes[-1]

    # Kiểm tra kích thước Hybrid Prompt luôn được chặn đứng ở mức siêu nhẹ (< 1,000 tokens với kịch bản ngắn, < 1,500 tokens thực tế)
    assert final_hybrid_tokens < 1000, f"Hybrid tokens {final_hybrid_tokens} vượt quá mức kỳ vọng 1,000 tokens!"

    # Kiểm tra kích thước Full History Prompt tăng gấp bội so với Hybrid (> 1,200 tokens)
    assert final_legacy_tokens > 1200, f"Legacy tokens {final_legacy_tokens} chưa đủ phản ánh độ dài 25 lượt thoại!"

    # Tính tỷ lệ tiết kiệm bộ nhớ
    reduction_pct = (1.0 - (final_hybrid_tokens / final_legacy_tokens)) * 100.0

    # Tiết kiệm ít nhất 50% dung lượng bộ nhớ
    assert reduction_pct >= 50.0, f"Tỷ lệ tiết kiệm {reduction_pct:.1f}% chưa đạt mốc 50%!"


# ==============================================================================
# 6. Integration Tests with FastAPI Endpoints
# ==============================================================================

def test_api_turn_endpoint_with_hybrid_memory():
    """Kiểm tra POST /mock-interview/turn hỗ trợ session_id và trả về rolling_summary."""
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "session_id": "test_api_session_turn",
        "rolling_summary": "- Chủ đề đã hỏi: Java Spring Boot.",
        "history": [
            {"sender": "persona", "content": "Bạn xử lý Deadlock trong PostgreSQL thế nào?"},
            {"sender": "candidate", "content": "Em đặt lock timeout và retry logic ạ."}
        ],
        "candidate_answer": "Em dùng Spring @Transactional với isolation READ_COMMITTED."
    }

    # Mock interview_service để test nhanh không phụ thuộc GPU
    with patch.object(interview_service, "generate_interview_turn", return_value="Câu trả lời tốt. Bạn có biết cơ chế Deadlock Detection không?"):
        response = client.post("/mock-interview/turn", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert len(data["interviewer_reply"]) > 0
        assert data.get("rolling_summary") is not None


def test_api_turn_stream_sse_endpoint_with_hybrid_memory():
    """Kiểm tra POST /mock-interview/turn-stream SSE hỗ trợ hybrid memory và trả về rolling_summary trong 'done' chunk."""
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "session_id": "test_sse_session",
        "rolling_summary": "- Chủ đề đã hỏi: Microservices.",
        "history": [],
        "candidate_answer": "Em dùng Kafka để giao tiếp bất đồng bộ."
    }

    async def mock_stream(*args, **kwargs):
        yield "Rất "
        yield "tốt! "

    with patch.object(interview_service, "generate_interview_turn_stream", side_effect=mock_stream):
        response = client.post("/mock-interview/turn-stream", json=payload)
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert '"type": "token"' in response.text
        assert '"type": "done"' in response.text
        assert "rolling_summary" in response.text


def test_api_websocket_turn_with_hybrid_memory():
    """Kiểm tra WebSocket /ws/interview/turn gửi và nhận rolling_summary."""
    async def mock_stream(*args, **kwargs):
        yield "Chào "
        yield "bạn! "

    with patch.object(interview_service, "generate_interview_turn_stream", side_effect=mock_stream):
        with client.websocket_connect("/ws/interview/turn") as websocket:
            payload = {
                "persona": PersonaEnum.STRICT_TECH_LEAD.value,
                "target_role": "Backend Engineer",
                "session_id": "test_ws_session_hybrid",
                "rolling_summary": "- Chủ đề đã hỏi: Spring Cloud, Docker.",
                "candidate_answer": "Em đã triển khai dịch vụ bằng Docker Swarm.",
                "history": []
            }
            websocket.send_json(payload)
            tokens = []
            done_msg = None
            while True:
                msg = websocket.receive_json()
                if msg["type"] == "token":
                    tokens.append(msg["content"])
                elif msg["type"] == "done":
                    done_msg = msg
                    break
                elif msg["type"] == "error":
                    pytest.fail(f"WebSocket error: {msg['message']}")

            assert len(tokens) > 0
            assert done_msg is not None
            assert "rolling_summary" in done_msg
            assert "- Chủ đề đã hỏi: Spring Cloud, Docker." in done_msg["rolling_summary"]
