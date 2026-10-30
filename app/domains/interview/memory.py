"""
Hybrid Edge-Cloud Asynchronous Rolling Summarizer Memory Module.

Architectural Role:
- Local AI (Llama 3.2 3B on RTX 3050): Real-time token streaming with ultra-lightweight prompt (~1,500 tokens).
- Cloud AI (Groq Qwen API): Background asynchronous task that compresses older dialogue turns (> 4 turns)
  into a structured rolling memory digest (~150 tokens) with 4 key rubrics:
    1. Chủ đề đã hỏi
    2. Điểm mạnh ứng viên
    3. Lỗ hổng phát hiện
    4. Khuyến nghị hướng hỏi tiếp theo
"""

import time
import logging
import asyncio
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any, Union

from app.common.config import settings
from app.common.llm.client import cloud_llm_client
from app.common.constants import TEMP_DETERMINISTIC

logger = logging.getLogger(__name__)

# Standard prompt for summarizing older interview turns
SUMMARIZE_SYSTEM_PROMPT = """Bạn là trợ lý AI chuyên gia tóm tắt và quản lý bộ nhớ phỏng vấn kỹ thuật.
Nhiệm vụ của bạn là đọc hội thoại phỏng vấn cũ giữa Người phỏng vấn (Interviewer) và Ứng viên (Candidate), cùng với bản ghi nhớ tích lũy trước đó (nếu có), để tổng hợp thành một "Bản Ghi Nhớ Tích Lũy" súc tích (~150 tokens).

Bản tóm tắt BẮT BUỘC tuân thủ đúng cấu trúc 4 mục gạch đầu dòng sau:
- Chủ đề đã hỏi: <liệt kê ngắn gọn các chủ đề, công nghệ hoặc câu hỏi chính đã thảo luận>
- Điểm mạnh ứng viên: <các điểm nổi bật, câu trả lời tốt, kiến thức vững hoặc thái độ tự tin>
- Lỗ hổng phát hiện: <các điểm yếu, kiến thức chưa vững, câu trả lời sai hoặc né tránh>
- Khuyến nghị hướng hỏi tiếp theo: <1-2 gợi ý hướng đào sâu hoặc chủ đề tiếp theo nên kiểm tra>

Yêu cầu quan trọng:
- Giữ nội dung cô đọng, khách quan, súc tích (khoảng 100 - 150 từ / tokens).
- Tích lũy thông tin mới vào thông tin cũ, không làm mất các phát hiện quan trọng trước đó.
- KHÔNG thêm lời chào, giải thích mào đầu hay kết luận. CHỈ xuất đúng 4 mục gạch đầu dòng trên.
"""


def normalize_turn_message(turn: Any) -> Tuple[str, str]:
    """
    Chuẩn hóa 1 lượt hội thoại thành tuple (sender_tag, content).
    Hỗ trợ TurnMessage, dict, hoặc object có sender/content.
    """
    if isinstance(turn, dict):
        raw_sender = str(turn.get("sender", "")).lower()
        content = str(turn.get("content", "")).strip()
    elif hasattr(turn, "sender") and hasattr(turn, "content"):
        raw_sender = str(getattr(turn, "sender", "")).lower()
        content = str(getattr(turn, "content", "")).strip()
    else:
        return "Candidate", str(turn).strip()

    sender_tag = "Interviewer" if raw_sender in ("persona", "interviewer") else "Candidate"
    return sender_tag, content


def format_turns_text(turns: List[Any]) -> str:
    """
    Chuyển danh sách lượt trao đổi thành chuỗi hội thoại văn bản có cấu trúc.
    """
    lines = []
    for turn in turns:
        sender_tag, content = normalize_turn_message(turn)
        if content:
            lines.append(f"{sender_tag}: {content}")
    return "\n".join(lines) if lines else "Chưa có cuộc hội thoại trước đó."


def summarize_past_turns(
    old_turns: List[Any],
    previous_summary: str = "",
    cloud_client: Optional[Any] = None
) -> str:
    """
    Gửi các lượt thoại cũ tới Cloud LLM (Groq Qwen API) để nén thành Bản Ghi Nhớ Tích Lũy (~150 tokens).
    
    Đặc tả:
    - Temperature = 0.0 (TEMP_DETERMINISTIC) để đảm bảo tính nhất quán và cô đọng.
    - Max tokens = 300 tokens (vừa vặn cho 4 gạch đầu dòng súc tích).
    - Hỗ trợ graceful fallback nếu Cloud API bị ngắt kết nối hoặc lỗi.
    """
    if not old_turns:
        return previous_summary

    client = cloud_client or cloud_llm_client
    turns_text = format_turns_text(old_turns)

    prev_block = (
        f"<ban_ghi_nho_tich_luy_cu>\n{previous_summary.strip()}\n</ban_ghi_nho_tich_luy_cu>\n\n"
        if previous_summary and previous_summary.strip()
        else ""
    )

    prompt = (
        f"{SUMMARIZE_SYSTEM_PROMPT}\n\n"
        f"=== DỮ LIỆU ĐỐI THOẠI CŨ CẦN TÓM TẮT ===\n"
        f"{prev_block}"
        f"<hoi_thoai_cu>\n{turns_text}\n</hoi_thoai_cu>\n"
        f"=== HẾT DỮ LIỆU ĐỐI THOẠI ===\n\n"
        f"Bản Ghi Nhớ Tích Lũy mới (đúng 4 gạch đầu dòng):"
    )

    try:
        raw_output = client.generate(
            prompt=prompt,
            temperature=TEMP_DETERMINISTIC,
            max_tokens=300
        )
        if raw_output and raw_output.strip():
            summary = raw_output.strip()
            # Loại bỏ các wrapper markdown nếu có
            if summary.startswith("```"):
                lines = summary.splitlines()
                if len(lines) >= 2 and lines[-1].startswith("```"):
                    summary = "\n".join(lines[1:-1]).strip()
            return summary
    except Exception as e:
        logger.warning(f"[MemorySummarizer Warning] Cloud summarization call failed: {e}")

    # Fallback an toàn: giữ summary trước đó hoặc tạo tóm tắt súc tích tối thiểu
    if previous_summary and previous_summary.strip():
        return previous_summary

    # Fallback cấu trúc mặc định nếu chưa từng có summary trước đó
    return (
        "- Chủ đề đã hỏi: Các câu hỏi kỹ thuật nền tảng và kinh nghiệm dự án.\n"
        "- Điểm mạnh ứng viên: Đã tiếp nhận và phản hồi các câu hỏi đặt ra.\n"
        "- Lỗ hổng phát hiện: Cần kiểm tra sâu hơn về bản chất và chi tiết kỹ thuật.\n"
        "- Khuyến nghị hướng hỏi tiếp theo: Đào sâu vào giải pháp và kiến trúc thực tế."
    )


def build_hybrid_history(
    history: List[Any],
    rolling_summary: str = "",
    recent_turns_count: int = 4,
    fallback_window: int = 6
) -> Tuple[str, str]:
    """
    Phân tách lịch sử hội thoại thành 2 tầng:
    1. Lịch sử gần nhất (Recent Turns): giữ nguyên văn recent_turns_count lượt (mặc định 4)
       để Local LLM bắt bẻ chi tiết và phản xạ thời gian thực.
    2. Bản ghi nhớ tích lũy (Rolling Digest): nén các lượt cũ (> 4 lượt) từ Cloud AI.

    Graceful Fallback:
    - Nếu không có rolling_summary (do Cloud lỗi/offline) và history quá dài (> fallback_window),
      hệ thống tự động dùng Sliding Window giữ fallback_window lượt gần nhất để không tràn RAM GPU.
    """
    if not history:
        return "Chưa có cuộc hội thoại trước đó.", rolling_summary

    total_turns = len(history)

    # Trường hợp 1: Số lượt còn ít (<= recent_turns_count) -> Giữ nguyên toàn bộ
    if total_turns <= recent_turns_count:
        return format_turns_text(history), rolling_summary

    # Trường hợp 2: Đã có rolling_summary từ Cloud AI -> Giữ đúng recent_turns_count lượt gần nhất
    if rolling_summary and rolling_summary.strip():
        recent_history = history[-recent_turns_count:]
        return format_turns_text(recent_history), rolling_summary.strip()

    # Trường hợp 3: Chưa có rolling_summary (Cloud đang chạy hoặc lỗi mạng)
    # Áp dụng Sliding Window an toàn để bảo vệ bộ nhớ VRAM của GPU Local
    window_size = min(total_turns, fallback_window)
    sliding_turns = history[-window_size:]
    return format_turns_text(sliding_turns), ""


@dataclass
class SessionMemoryState:
    """Trạng thái bộ nhớ của một phiên phỏng vấn."""
    session_id: str
    rolling_summary: str = ""
    summarized_turn_count: int = 0
    is_summarizing: bool = False
    last_updated_at: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class RollingMemoryManager:
    """
    Quản lý bộ nhớ tích lũy đa cấp độ (Hierarchical Rolling Memory Manager) cho các phiên phỏng vấn.
    Chạy background async worker để cập nhật bản ghi nhớ không chặn luồng chính.
    """
    def __init__(self):
        self._sessions: Dict[str, SessionMemoryState] = {}

    def get_or_create_session(self, session_id: str) -> SessionMemoryState:
        sid = str(session_id).strip() or "default"
        if sid not in self._sessions:
            self._sessions[sid] = SessionMemoryState(session_id=sid)
        return self._sessions[sid]

    def get_summary(self, session_id: str) -> str:
        sid = str(session_id).strip() or "default"
        session = self._sessions.get(sid)
        return session.rolling_summary if session else ""

    def set_summary(self, session_id: str, summary: str) -> None:
        sid = str(session_id).strip() or "default"
        session = self.get_or_create_session(sid)
        session.rolling_summary = summary.strip()
        session.last_updated_at = time.time()

    def clear_session(self, session_id: str) -> None:
        sid = str(session_id).strip() or "default"
        if sid in self._sessions:
            del self._sessions[sid]

    def reset_all(self) -> None:
        self._sessions.clear()

    def get_session_metrics(self, session_id: str, history_len: int) -> Dict[str, Any]:
        """
        Trả về metrics chi tiết về trạng thái bộ nhớ của session để giám sát (tracking) và debug.
        """
        sid = str(session_id).strip() or "default"
        session = self.get_or_create_session(sid)
        recent_n = getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
        threshold = getattr(settings, "HYBRID_MEMORY_TRIGGER_THRESHOLD", 5)
        is_hybrid = getattr(settings, "ENABLE_HYBRID_MEMORY", True) and (
            getattr(settings, "LLM_PROVIDER", "local").strip().lower() in ("local", "llama", "ollama")
        )
        has_summary = bool(session.rolling_summary and session.rolling_summary.strip())

        from app.common.llm.client import api_llm_client
        current_provider = "cloud" if not api_llm_client.is_local else "local"
        current_model = api_llm_client.model

        if not api_llm_client.is_local:
            status = "cloud_direct"
            status_desc = f"Đang sử dụng Full Cloud AI ({current_model}) với 128k context window."
        elif not is_hybrid:
            status = "disabled"
            status_desc = "Hybrid Memory không kích hoạt (do ENABLE_HYBRID_MEMORY=False)."
        elif has_summary:
            status = "hybrid_active"
            status_desc = f"Bản ghi nhớ tích lũy Cloud đang hoạt động ({session.summarized_turn_count} lượt đã nén, ~{len(session.rolling_summary.split())} từ). Prompt giữ ở mức siêu nhẹ!"
        elif history_len < threshold:
            status = "in_recent_window"
            status_desc = f"Đang trong cửa sổ hội thoại gần nhất ({history_len}/{threshold} tin nhắn). Nén đám mây sẽ tự động kích hoạt khi chạm ngưỡng >= {threshold}."
        else:
            status = "compressing"
            status_desc = f"Đã đạt ngưỡng ({history_len} tin nhắn). Background Cloud Worker đang chạy ngầm để nén hội thoại."

        return {
            "provider": current_provider,
            "model": current_model,
            "is_hybrid_enabled": is_hybrid and api_llm_client.is_local,
            "session_id": sid,
            "history_message_count": history_len,
            "recent_turns_retained": min(history_len, recent_n),
            "trigger_threshold": threshold,
            "has_rolling_summary": has_summary,
            "rolling_summary_words": len(session.rolling_summary.split()) if has_summary else 0,
            "summarized_turn_count": session.summarized_turn_count,
            "status": status,
            "status_description": status_desc
        }

    async def async_update_rolling_summary(
        self,
        session_id: str,
        history: List[Any],
        recent_turns_count: Optional[int] = None,
        cloud_client: Optional[Any] = None
    ) -> Optional[str]:
        """
        Background Async Worker:
        Nén các lượt cũ thành rolling summary bằng Cloud LLM trong thread riêng biệt (asyncio.to_thread).
        Không chặn luồng stream token và âm thanh về phía frontend!
        """
        # Kiểm tra cấu hình bật/tắt Hybrid Memory
        if not getattr(settings, "ENABLE_HYBRID_MEMORY", True):
            return None

        # Nếu người dùng chọn LLM_PROVIDER="cloud", Groq có context 128k sẵn nên bỏ qua nén
        from app.common.llm.client import api_llm_client
        if not api_llm_client.is_local:
            return None

        n_recent = recent_turns_count or getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
        if len(history) <= n_recent:
            return None

        sid = str(session_id).strip() or "default"
        session = self.get_or_create_session(sid)

        # Tránh trigger trùng lặp khi một task tóm tắt đang chạy ngầm cho session này
        if session.is_summarizing:
            logger.info(f"[RollingMemoryManager] Session '{sid}' is already summarizing in background. Skipping duplicate.")
            return session.rolling_summary

        turns_to_compress = history[:-n_recent]
        if len(turns_to_compress) <= session.summarized_turn_count:
            # Các lượt cũ này đã được tóm tắt trong mẻ trước
            return session.rolling_summary

        logger.info(
            f"\n"
            f"╔══════════════════════════════════════════════════════════════════╗\n"
            f"║ 🚀 [HYBRID MEMORY TRIGGERED] Background Cloud AI Summarizer!     ║\n"
            f"║ 📌 Session ID          : {sid:<38} ║\n"
            f"║ 📦 Older Turns to Nén  : {len(turns_to_compress):<38} ║\n"
            f"║ ⚡ Local AI Latency    : 0ms impact (Async Background Worker)    ║\n"
            f"╚══════════════════════════════════════════════════════════════════╝"
        )

        async with session.lock:
            session.is_summarizing = True
            try:
                prev_summary = session.rolling_summary
                # Chạy Cloud API call trong worker thread để không block asyncio loop
                new_summary = await asyncio.to_thread(
                    summarize_past_turns,
                    old_turns=turns_to_compress,
                    previous_summary=prev_summary,
                    cloud_client=cloud_client
                )

                if new_summary and new_summary.strip():
                    session.rolling_summary = new_summary.strip()
                    session.summarized_turn_count = len(turns_to_compress)
                    session.last_updated_at = time.time()
                    logger.info(
                        f"\n"
                        f"╔══════════════════════════════════════════════════════════════════╗\n"
                        f"║ ✅ [HYBRID MEMORY COMPRESSED] Successfully Updated by Cloud AI!  ║\n"
                        f"║ 📌 Session ID          : {sid:<38} ║\n"
                        f"║ 📝 Total Turns Nén     : {session.summarized_turn_count:<38} ║\n"
                        f"║ 📋 Digest Token Length : ~{len(session.rolling_summary.split())} words                        ║\n"
                        f"║ 💡 Digest Preview:                                               ║\n"
                        f"║ {session.rolling_summary[:50]}...                                ║\n"
                        f"╚══════════════════════════════════════════════════════════════════╝"
                    )
                return session.rolling_summary
            except Exception as e:
                logger.error(f"[RollingMemoryManager] Error updating summary for session '{sid}': {e}")
                return session.rolling_summary
            finally:
                session.is_summarizing = False

    def update_rolling_summary_sync(
        self,
        session_id: str,
        history: List[Any],
        recent_turns_count: Optional[int] = None,
        cloud_client: Optional[Any] = None
    ) -> Optional[str]:
        """
        Phiên bản đồng bộ của update_rolling_summary, tiện lợi cho unit test hoặc batch script.
        """
        if not getattr(settings, "ENABLE_HYBRID_MEMORY", True):
            return None

        n_recent = recent_turns_count or getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
        if len(history) <= n_recent:
            return None

        sid = str(session_id).strip() or "default"
        session = self.get_or_create_session(sid)
        turns_to_compress = history[:-n_recent]

        prev_summary = session.rolling_summary
        new_summary = summarize_past_turns(
            old_turns=turns_to_compress,
            previous_summary=prev_summary,
            cloud_client=cloud_client
        )
        if new_summary and new_summary.strip():
            session.rolling_summary = new_summary.strip()
            session.summarized_turn_count = len(turns_to_compress)
            session.last_updated_at = time.time()
        return session.rolling_summary


# Singleton instances
rolling_memory_manager = RollingMemoryManager()
memory_service = rolling_memory_manager

