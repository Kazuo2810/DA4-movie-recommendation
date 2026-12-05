# Đối chiếu yêu cầu đồ án DA4 MovieMatch

Tài liệu `da4.pdf`, mục 1–3 và 18, mô tả phương án ban đầu gồm adjusted cosine, tính gợi ý ngoại tuyến rồi nhập CSV vào PostgreSQL. Phạm vi đó chưa có đăng nhập. Phiên bản GitHub hiện dùng hệ gợi ý Hybrid với hai dịch vụ Render. Bảng dưới đây lấy mã nguồn làm căn cứ cho phiên bản hiện hành và ghi rõ các phần cần kiểm chứng khi triển khai bản cập nhật.

| Yêu cầu | Hiện trạng và minh chứng |
|---|---|
| API học máy mô đun hóa | `app/model_api.py` chạy riêng. `app/main.py` điều phối HTTP và gửi mã phim qua credential dịch vụ. Mô hình Hybrid kết hợp Collaborative Filtering, Content-Based và Popularity trong một pipeline phục vụ bài toán gợi ý phim. |
| Train, triển khai và bảo trì độc lập | `training/train.py`, `training/evaluate.py` và workflow train tạo release có version và SHA-256. Model API dùng một release được chọn và có thể quay về release trước bằng bộ URL, checksum và version tương ứng. Web có dependency và lệnh build riêng. |
| Mô đun CSDL độc lập | `app/database.py` quản lý kết nối, migration và kiểm tra trạng thái. Mỗi tiến trình Web dùng tối đa bốn kết nối. Favorites và history dùng giao dịch riêng theo tài khoản. `da4_database` đã được ghi nhận là database logic riêng trên máy chủ dùng chung với role chung. Role DA4 riêng và hạ tầng vật lý riêng chưa được xác minh. |
| Xác thực tập trung | Shared Auth dùng chung với DA3 theo minh chứng trong `deployment-verification.json`. DA4 dùng client `da4-web`, scope `da4:access` và Authorization Code + PKCE. `da4_users.id` là định danh nội bộ từ cặp issuer và subject. |
| Nhẹ và đủ chức năng | Web remote cài bộ dependency riêng, model nạp một lần và checksum được tính khi khởi động. Web cung cấp tìm kiếm, lọc danh mục, gợi ý theo phim, hồ sơ MovieLens và danh sách yêu thích. |
| Tối ưu luồng xử lý | Web tái sử dụng HTTP client. Khi có phim yêu thích, Web gom mã phim thành một request batch; danh sách rỗng được trả ngay. Truy vấn PostgreSQL đồng bộ ở các route async chạy qua threadpool. Lịch sử giới hạn 100 sự kiện, có index theo tài khoản và thời điểm. |
| Chất lượng học máy | Đánh giá temporal holdout trên 589 người dùng, có so sánh bốn phương pháp. Collaborative đạt Recall@10 0,049537, Hybrid đạt 0,045188. Hybrid đạt độ phủ 0,224184 so với 0,184048 của Collaborative. Kết quả hỗ trợ phân tích đánh đổi giữa độ phù hợp và độ phủ. |
| Nền tảng triển khai | Web và Model API là hai dịch vụ Render. GitHub Actions xây và đánh giá artifact; PostgreSQL lưu dữ liệu nghiệp vụ. Có thể chuyển PostgreSQL bằng cách di chuyển dữ liệu rồi đổi `DA4_DATABASE_URL`. |

## Luồng xử lý và trách nhiệm

1. Giao diện gửi yêu cầu tìm phim hoặc gợi ý đến Web. Web gọi Model API và trả danh sách cho giao diện.
2. Khi đăng nhập, Shared Auth xác minh tài khoản. Web ánh xạ danh tính vào DA4 và đọc hoặc ghi dữ liệu theo ID nội bộ.
3. Khi tải yêu thích, Web đọc mã phim từ PostgreSQL và gọi Model API theo lô. Khi gợi ý từ yêu thích, giao diện gửi tối đa năm mã phim. Snapshot lịch sử được giao diện gửi về Web sau thao tác thành công.
4. Khi huấn luyện lại, GitHub Actions tạo artifact và báo cáo. Chỉ Model API cần nhận bộ cấu hình version mới và deploy lại. Web giữ hợp đồng request và response hiện hành.

## Kiểm chứng và vận hành

- Kiểm thử tự động kiểm tra gateway, tách tài khoản, batch request, đánh giá và migration PostgreSQL 18 trên database thử nghiệm. Chạy `python -m pytest -q`; kiểm thử migration cần `DA4_TEST_DATABASE_URL` trỏ đến database thử nghiệm trống, dùng một lần.
- Render ghi nhận hai dịch vụ đang chạy commit `0915195` khi rà soát. Bản cập nhật này cần được review và triển khai để kiểm tra lại `/health`, đăng nhập và dữ liệu đã lưu. Áp dụng lệnh build trong `render.yaml` cho từng dịch vụ nếu dịch vụ được cấu hình thủ công.
- Trước khi chuyển quyền PostgreSQL, sao lưu `da4_database`, tạo role DA4 trên máy chủ đích, khôi phục dưới ownership của role đó, kiểm tra số bản ghi và tài khoản rồi đổi URL riêng của Web. Model API giữ nguyên cấu hình. Tách máy chủ chỉ cần khi yêu cầu cô lập hạ tầng hoặc vòng đời lưu trữ độc lập.
- Số đo đã lưu cho `GET /api/favorites` với năm phim và 20 lượt gọi là p50 315,17 ms và p95 519,92 ms. Đây là mốc có sẵn trước thay đổi pool. Đo lại cùng tài khoản và số phim, tách lượt khởi động nguội khỏi lượt đã làm nóng, ghi p50, p95 và tỷ lệ lỗi để đánh giá thay đổi.


## Cập nhật nâng cấp MovieMatch

- Hồ sơ gợi ý cá nhân dùng tối đa 5 phim hạt giống; điểm rating 1–5 được giữ trong bảng nghiệp vụ riêng `movie_preferences`, không ghi vào dữ liệu MovieLens.
- Với phim hạt giống có ít hơn 10 lượt rating, Model API kết hợp mức tương đồng thể loại và Bayesian weighted rating để tạo fallback. Kết quả vẫn loại phim hạt giống, phim đã xem và phim người dùng ẩn.
- Tìm kiếm giữ nguyên khớp chuỗi con và fuzzy matching cục bộ; với danh mục khoảng 9.000 phim, chưa bật extension `pg_trgm` vì chưa có bằng chứng cần thiết.
- `training/evaluate.py` tiếp tục đánh giá temporal holdout và bổ sung bộ 10 phim mẫu đa thể loại, số người đánh giá chung và tỷ lệ gợi ý cùng thể loại để người làm đồ án kiểm tra định tính (bao gồm sequel/remake và phim ít dữ liệu).
- `movie_preferences` đã là nơi lưu rating / watched / hidden riêng theo `da4_user_id`; không tạo bảng rating trùng lặp hoặc trộn rating người dùng thật vào MovieLens.
- `render.yaml` là cấu hình chuẩn: Web cài `requirements-web.txt`; Model API cài `requirements-model.txt`. Cấu hình thủ công hiện được Render trả về vẫn đang dùng `requirements.txt`; cần đồng bộ build command tại Dashboard trước khi coi checklist triển khai là hoàn tất.
