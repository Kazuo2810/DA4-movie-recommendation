# Kiến trúc DA4

```mermaid
flowchart TD
    U[Người dùng] --> W[DA4 Web Application]
    W <--> IDP[Shared Auth - OAuth 2.0 + PKCE]
    W -->|X-Model-API-Key + movie IDs| API[DA4 Movie Model API]
    API --> ART[Model Artifact - joblib]
    W <--> DB[(PostgreSQL DA4)]
    DB --> FAV[movie_favorites]
    DB --> HIST[movie_activity]
    DB --> MAP[da4_users: issuer + subject]
    GH[GitHub Actions] -->|Train + Evaluate + Release| ART
    GH -->|Tests| W
    R[Render] --> W
    R --> API
```

## Luồng gợi ý theo tài khoản

1. Người dùng đăng nhập qua Shared Auth bằng Authorization Code + PKCE.
2. Web Application xác minh access token với Shared Auth và lấy subject.
3. Web ánh xạ subject thành da4_users.id bằng cặp issuer + subject.
4. Danh sách phim yêu thích được truy vấn theo da4_user_id.
5. Web gửi các movieId đã chọn đến Model API bằng service-to-service key.
6. Model API trả danh sách phim; Web lưu snapshot kết quả vào movie_activity theo cùng da4_user_id.

Model API không nhận access token, cookie hoặc subject của người dùng. PostgreSQL chỉ thuộc quyền truy cập của Web Application.

## Kiểm tra sẵn sàng

- Model API /health: xác nhận artifact có thể nạp và trả checksum.
- Web /health: gọi Model API qua kết nối xác thực, kiểm tra PostgreSQL và báo trạng thái từng phụ thuộc.
- Trạng thái degraded nghĩa là Web đang chạy nhưng ít nhất một phụ thuộc chưa sẵn sàng.
