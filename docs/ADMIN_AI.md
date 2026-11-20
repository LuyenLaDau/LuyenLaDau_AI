# Quản lý AI và kho tri thức

Trang quản trị nằm tại `/admin/ai` trên frontend. Cập nhật và khởi động lại cả backend Java lẫn dịch vụ AI trước khi sử dụng các API mới.

Trang hỗ trợ kiểm tra trạng thái/model đang cấu hình, chạy thử một câu hỏi ngắn và quản lý tài liệu RAG. Việc đổi model/provider vẫn dùng cấu hình triển khai hiện có.

## Bật/tắt quyền AI

- Quản lý người dùng có quyền AI riêng cho từng tài khoản thường. Tắt AI không khóa đăng nhập, không thu hồi phiên đăng nhập và không xóa lịch sử.
- Quản lý người dùng và Quản lý AI cùng có điều khiển AI toàn hệ thống, dùng khi dịch vụ gặp sự cố. Điều khiển này được lưu ở database backend và không phụ thuộc AI đang hoạt động hay không.
- Quyền thực tế yêu cầu cả AI toàn hệ thống và AI của tài khoản đều được bật. Bật lại toàn hệ thống không tự mở các tài khoản bị tắt riêng.
- Bật/tắt yêu cầu xác nhận quản trị, ghi nhật ký trước/sau; không cho áp dụng quyền AI cá nhân lên tài khoản Admin. Admin vẫn kiểm tra kết nối, chạy thử và quản lý RAG khi AI bị tạm tắt cho người dùng.
- Backend chặn yêu cầu CV/phỏng vấn/giọng nói mới trên cả hai nhóm URL có và không có `/api`. Xem lịch sử, tải CV cũ, dừng/hủy phiên, ôn câu hỏi và luyện code vẫn hoạt động. Yêu cầu đã được nhận trước lúc tắt có thể hoàn tất.
- Vé media đã cấp được kiểm tra lại qua `GET /internal/ai-access/{owner}` bằng khóa nội bộ trước khi xử lý; camera đang mở kiểm tra lại tối đa mỗi 5 giây khi nhận frame. Không xác minh được quyền thì từ chối xử lý.
- Dịch vụ AI cần `BACKEND_INTERNAL_URL` (mặc định `http://localhost:8080`, Docker production dùng `http://backend:8080`). Không đưa khóa nội bộ vào trình duyệt.
- Cập nhật cả backend và AI rồi khởi động lại. Production áp dụng migration `V9__ai_access_controls.sql`; development nâng cấp schema khi backend khởi động. Tài khoản cũ và cấu hình mặc định đều được bật AI.

| API backend | Chức năng |
| --- | --- |
| `GET /admin/ai/access` | Đọc trạng thái bật/tắt toàn hệ thống |
| `PUT /admin/ai/access` | Bật/tắt toàn hệ thống với xác nhận Admin |
| `PUT /admin/users/{id}/ai-access` | Bật/tắt AI của một tài khoản với xác nhận Admin |
| `GET /account/ai-access` | Quyền AI thực tế và thông báo cho tài khoản đang đăng nhập |

## Luồng truy cập

Frontend gọi API Java bằng phiên đăng nhập Admin. Backend kiểm tra quyền `ADMIN`, rồi gọi dịch vụ Python bằng `X-Internal-API-Key`. Trình duyệt không được nhận khóa dịch vụ hoặc thông tin kết nối database. Ticket giọng nói/camera không có quyền truy cập các API quản lý AI.

| API Java | API AI nội bộ | Chức năng |
| --- | --- | --- |
| `GET /admin/ai` | `GET /health/status` | Thông tin model, context, embedding và bộ nhớ |
| `POST /admin/ai/test` | `POST /admin/test` | Chạy thử model với `prompt` |
| `GET /admin/ai/knowledge` | `GET /admin/knowledge` | Tìm tài liệu với `page`, `size`, `keyword` |
| `POST /admin/ai/knowledge` | `POST /admin/knowledge` | Thêm nội dung và embedding |
| `PUT /admin/ai/knowledge/{id}` | `PUT /admin/knowledge/{id}` | Sửa nội dung/phân loại và embedding |
| `DELETE /admin/ai/knowledge/{id}?version=...` | `DELETE /admin/knowledge/{id}?version=...` | Xóa phiên bản tài liệu đã xem |

## Dữ liệu và giới hạn

Kho tri thức sử dụng chính bảng `document_embeddings` trong `settings.DATABASE_URL` của dịch vụ AI. Bảng phải có sẵn qua quy trình khởi tạo/migration hiện có; API quản lý không tự tạo schema. Kho này độc lập với Ngân hàng câu hỏi và không huấn luyện lại model.

Kết nối hỗ trợ Neon Pooler/PgBouncer: giới hạn truy vấn 5 giây được đặt bằng `SET LOCAL statement_timeout` trong transaction, không truyền bằng `options` lúc mở kết nối. Pooler có thể từ chối tham số startup đó dù URL và tài khoản database hợp lệ.

- Nội dung tài liệu: từ 1 đến 4.000 ký tự sau khi bỏ khoảng trắng đầu/cuối; thông tin phân loại là một JSON object tối đa 16 KB.
- Form cung cấp `doc_type`, `role`, `level`, `source_file` và giữ các metadata khác của tài liệu khi sửa.
- Thêm/sửa tạo embedding 384 chiều trước khi ghi DB; nội dung, metadata và embedding được lưu trong cùng transaction. Lỗi tạo embedding không ghi thay đổi.
- `version` là SHA-256 của nội dung và metadata. Sửa/xóa khóa bản ghi và so sánh phiên bản; dữ liệu đã thay đổi trả lỗi xung đột. Đóng form, tải lại danh sách rồi mở lại để thao tác với bản mới.
- Danh sách mặc định 12 tài liệu, tối đa 48/trang; tìm chuỗi con trong nội dung/metadata, coi `%`, `_` là ký tự thường.
- Chạy thử: `prompt` từ 1 đến 1.000 ký tự, tối đa 192 token đầu ra, một lượt chạy thử đồng thời trên mỗi process AI. Không tạo phiên hoặc lịch sử nghiệp vụ.
- Kiểm tra kết nối không chạy model. Nút Chạy thử AI mới gửi yêu cầu sinh câu trả lời.

## Kiểm thử

```powershell
python -m pytest -q tests/test_admin_ai.py tests/test_deployment.py
python scripts/check-knowledge-postgres.py
```

Lệnh thứ hai cần Docker, tạo PostgreSQL 16 + pgvector tạm thời có dấu nhận diện, chạy kiểm thử CRUD/truy xuất/phân trang/xung đột/rollback rồi dừng container. Không chạy trên database của ứng dụng. Model trong kiểm thử được thay bằng fixture để không tải model hoặc gọi nhà cung cấp thật.

Các ca kiểm thử hộp đen trên giao diện: [AI-01 đến AI-12](../../docs/KIEM_THU_HOP_DEN_GUEST_USER_ADMIN.md#181-quản-lý-ai-và-kho-tri-thức-rag).
