# Voice dùng nguyên luồng phỏng vấn chat

Chat và voice dùng chung `InterviewService.startSession`, `retrySession`, `streamTurn` và `finishSession`. Backend gửi cùng DTO/ngữ cảnh vào cùng AI router và `generate_interview_turn_stream`; `interviewMode` chỉ quyết định cách nhập/đọc ở frontend. Không có interviewer/model/luồng đánh giá riêng cho voice.

```text
Chat:  nhập văn bản ────────────────────┐
                                       ├→ API lượt phỏng vấn hiện có → lưu kết quả → đánh giá/lịch sử
Voice: nhận giọng nói → văn bản đã chốt ─┘               │
                                                       └→ token phản hồi → đọc giọng nói
```

Persona, vị trí, cấp độ, CV/JD, focus, lịch sử, retrieval, hybrid memory, pha/deadline và chấm điểm đều đi qua code chat đang có. Luyện lại vẫn tạo phiên mới và giữ kết quả trước để so sánh. Không thay đổi thuật toán, dữ liệu huấn luyện hay trọng số model.

## Model đã train

Cả hai chế độ chọn model qua cùng `UnifiedLlmClient` và cấu hình `.env` hiện có. Voice không tự chọn Gemini hay nhà cung cấp khác.

- `LLM_PROVIDER=local`: cả chat và voice gọi Ollama theo `OLLAMA_MODEL_NAME`.
- `LLM_PROVIDER=cloud`: cả chat và voice gọi cloud theo `AI_API_*`.
- Muốn dùng bản Llama SFT/DPO đã train, adapter/model phải được đóng gói và có thật trong Ollama, rồi chọn đúng tag. Ví dụ dưới đây chỉ dùng khi tag đó đã tồn tại:

```dotenv
LLM_PROVIDER=local
OLLAMA_MODEL_NAME=llama3.2-luyenladau:latest
```

`SFT_ADAPTER_PATH`/`DPO_ADAPTER_PATH` phục vụ script train/đóng gói; chỉ khai báo đường dẫn không tự nạp adapter khi inference. Việc đổi giao diện sang voice không chứng minh trọng số đã train đang chạy. Khi sửa luồng này, `.env` vẫn đang chọn cloud; không tự đổi provider hoặc tạo model giả. Không thấy Ollama hoạt động tại `localhost:11434` trong kiểm tra local.

## Nhập và đọc giọng nói

Frontend dùng Web Speech API để nhận lời nói liên tục. `VoiceConversation` ghép `createSpeechInput` với `PersonaSpeech` (VieNeu có sẵn của project); chỉ truyền văn bản đã chốt vào `useInterviewRoom.runTurn` như chat. Giọng theo persona, không qua LLM khác viết lại nội dung. `StreamingSpeech` của browser là phương án dự phòng nếu giọng VieNeu chưa sẵn sàng, timeout hoặc lỗi phát; UI thông báo rõ khi dự phòng.

- Chọn **Thiết bị nghe** rồi bấm **Bắt đầu / tiếp tục trò chuyện**, cấp quyền mic. Mặc định là **Loa laptop / loa ngoài**. Giọng đọc phát đúng câu hỏi đã được backend sinh và lưu. Giao diện cuộc gọi có hai người tham gia; hội thoại và bàn phím chỉ mở khi cần.
- Phụ đề tạm được hiển thị riêng, không tự lưu/gửi như câu trả lời cuối. Chờ khoảng nghỉ 850–1700 ms tuỳ câu đã đủ dấu câu/độ dài, chốt kết quả mic rồi tự gửi cùng API `/interviews/{id}/turns/stream` và `clientTurnId`.
- Phản hồi được đọc từng câu ngay từ token stream, không đợi sinh xong toàn bộ văn bản. Nội dung đọc do model chat sinh, không qua model khác viết lại.
- **Loa laptop / loa ngoài:** đóng recognizer trước khi phát âm thanh (VieNeu và giọng hệ thống đều thực hiện), bỏ callback nhận dạng cũ, giữ mic đóng xuyên suốt các đoạn và khoảng chờ TTS. Đọc xong toàn bộ lượt, đợi 400 ms cho tiếng loa lắng rồi mở recognizer mới. Nút **Ngắt lời & trả lời** huỷ tiếng đọc và mở mic sau khoảng chờ 180 ms. Mic không nhận lời chen tự động lúc AI đang phát ra loa; dùng nút ngắt hoặc chuyển sang tai nghe.
- **Tai nghe:** mic tiếp tục nghe khi model đang nghĩ và AI đang nói. Lời chen được giữ; nếu lượt model trước chưa lưu xong thì đợi commit trước khi gửi tiếp, không tạo hai lượt cùng lúc. Chỉ bật khi thực sự đeo tai nghe.
- Trong chế độ tai nghe, bộ lọc text hỗ trợ bỏ lời khớp giọng AI, giữ câu đáp ngắn/nội dung mới và bỏ phần echo đầu câu. Tham chiếu được cập nhật theo thời điểm phát từng chunk thay vì theo thời điểm server gửi audio còn nằm trong hàng đợi; callback playback đã huỷ không được cập nhật tham chiếu. Đây là heuristic bổ trợ, không phải acoustic echo cancellation.
- Giọng VieNeu đọc theo câu/mệnh đề thay vì chia vụn từng vài từ. Browser không cộng thêm khoảng nghỉ lên WAV đã có khoảng dừng từ TTS. VieNeu và bộ voice cần sẵn sàng trong dịch vụ AI; chất lượng/độ trễ thực tế phụ thuộc engine/hardware. Đường nghe/nói không tự thay model chat.
- Có tắt/bật mic, sửa văn bản nhận dạng và gửi bằng tay. Lỗi mic/model/mạng dừng chế độ tự động, giữ câu trả lời để kiểm tra/gửi lại. Lỗi riêng của giọng VieNeu có thể chuyển sang giọng hệ thống kèm thông báo. Nếu TTS đứt mạng sau khi đã trả một phần audio, cho phần audio đã nhận phát xong rồi chỉ đọc tiếp phần chưa tổng hợp, không lặp lại toàn bộ câu hỏi từ đầu. Browser cần hỗ trợ nhận dạng; giọng dự phòng phụ thuộc browser/hệ điều hành.
- Kết thúc chờ kết quả nhận dạng cuối, gửi/lưu câu trả lời qua luồng chat rồi mới chấm. Có chống race khi người dùng kết thúc đúng lúc tự động gửi; request retry giữ ID để không tạo trùng.
- Phiên voice legacy không có câu hỏi đã lưu có hướng dẫn dừng/tạo phiên mới; không tự bịa câu mở đầu trên frontend.

Code Gemini Live, callback ghi lời AI từ luồng riêng, ticket/lease riêng, AudioWorklet native audio và các endpoint liên quan đã được gỡ. Không cần `GEMINI_API_KEY` hay dependency mới cho voice. Block Gemini để trống do lần triển khai trước thêm vào `.env` thật đã được gỡ, các cấu hình/secret khác được giữ nguyên. Cột lease cũ nếu đã được tạo trong database không bị xoá dữ liệu/migration phá huỷ và không còn được dùng.

Clean/rebuild và khởi động lại backend sau khi cập nhật để gỡ các class của luồng Gemini đã xoá, rồi tải lại frontend. AI dùng cùng service/cấu hình đang chạy cho chat. Khi deploy dùng HTTPS (hoặc localhost khi phát triển) và cho phép mic trên browser. Tốc độ phụ thuộc bộ nhận dạng, model chat đang chọn và giọng đọc; chưa có đo độ trễ thực tế với mic/model thật trong đợt sửa này.

## Kiểm chứng

- Đợt sửa tự nghe tiếng loa: frontend **143 test** qua, TypeScript/lint/build qua. Backend/AI không thay đổi ở đợt này; mốc kiểm tra trước là **198/56 test**, 8 test mô hình tuỳ chọn bỏ qua.
- Backend có test tham số cho **cả chat và voice**: cùng mở đầu/ngữ cảnh CV/JD/cấp độ/model API, cùng stream/câu trả lời lưu bền và idempotency. Endpoint callback cũ không còn đường ghi công khai.
- Frontend kiểm tra loa ngoài đóng ASR trước playback, echo sai chữ/đến muộn không gây ngắt/tạo lượt, không mở mic giữa các chunk, chờ tail, huỷ callback, mute/stop không mở lại mic; tai nghe giữ chen lời tự động. Có test TTS đứt giữa request/giữa câu không đọc lại phần đã nhận, và callback text theo thời điểm phát.
- Chrome fixture chạy component/hook/service/SSE parser/WebAudio thật, SpeechRecognition và âm thanh/TTS mô phỏng: mặc định loa ngoài → không nhận echo → tự mở mic → cùng API stream → nút ngắt → lời cuối → cùng báo cáo; sau đó kiểm tra tai nghe tự ngắt. Không có request Gemini hoặc model sinh câu hỏi riêng; `/tts-stream` chỉ đọc text model chung. 1440/390/320px không tràn ngang/lỗi JS.
- Bằng chứng workspace: `review/shared-voice-browser-check.json`, `shared-voice-*.png`, `speaker-echo-checks.json`, `speaker-echo-*.log`. Chưa đo âm học tiếng vọng/độ trễ bằng micro/loa laptop và mô hình VieNeu thực tế; không train lại trong kiểm thử.

Lớp nhập/xuất theo [đặc tả Web Speech API](https://webaudio.github.io/web-speech-api/); logic phỏng vấn/model vẫn là code của project.
