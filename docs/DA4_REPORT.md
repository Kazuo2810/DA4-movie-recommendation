# Báo cáo học thuật DA4 – Hệ thống gợi ý phim

## 1. Mục tiêu

Xây dựng hệ thống gợi ý phim sử dụng dữ liệu MovieLens latest-small. Hệ thống cung cấp gợi ý theo hồ sơ người dùng MovieLens, theo phim đang xem và theo danh sách phim yêu thích của tài khoản đăng nhập.

## 2. Dữ liệu

Nguồn dữ liệu: GroupLens Research – MovieLens latest-small. Các tệp đầu vào gồm ratings.csv, movies.csv và tags.csv. Thang điểm đánh giá từ 0.5 đến 5.0.

Lần đánh giá tự động ngày 03-12-2026 ghi nhận:
- Tập huấn luyện sau temporal split: 79.415 lượt đánh giá.
- Người dùng đủ điều kiện đánh giá: 589.
- Số tương tác kiểm tra phù hợp: 9.503.
- Kích thước catalog: 9.742 phim.
- Ngưỡng relevance: rating >= 4.0.

## 3. Phương pháp

### 3.1 Item-based Collaborative Filtering

Mỗi phim được biểu diễn bằng vector tương tác đánh giá của người dùng. Độ tương đồng cosine giữa các vector phim được sử dụng để tìm các phim có mẫu tương tác tương tự.

### 3.2 Content-Based Filtering

Thông tin thể loại và tags được ghép thành văn bản mô tả. TF-IDF với unigram và bigram tạo vector đặc trưng; cosine similarity được sử dụng để tìm phim tương đồng nội dung.

### 3.3 Hybrid Recommendation

Đối với gợi ý theo người dùng, điểm kết hợp hiện tại là 65% Collaborative Filtering, 25% Content-Based và 10% Popularity. Đối với gợi ý từ danh sách yêu thích, điểm kết hợp là 55% Collaborative Filtering và 45% Content-Based. Các điểm thành phần được chuẩn hóa trước khi kết hợp.

## 4. Thiết kế đánh giá

Đánh giá sử dụng temporal holdout theo từng người dùng: sắp xếp tương tác theo timestamp, giữ lại 20% tương tác mới nhất làm tập kiểm tra và chỉ sử dụng phần trước đó để huấn luyện. Tương tác có rating từ 4.0 trở lên được xem là phù hợp. Người dùng phải có tối thiểu ba tương tác phù hợp trong tập huấn luyện và ít nhất một tương tác phù hợp trong tập kiểm tra.

So sánh bốn phương pháp: Hybrid, Collaborative Filtering, Content-Based và Popularity baseline. Chỉ số gồm Precision@10, Recall@10, NDCG@10, MAP@10, Hit Rate@10 và Catalog Coverage.

### 4.1 Kết quả thực nghiệm

Kết quả được tạo tự động bởi GitHub Actions trong lần chạy 47182296661 và lưu tại reports/evaluation_latest_small.json.

| Phương pháp | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Hit Rate@10 | Catalog Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.033956 | 0.045188 | 0.045369 | 0.019017 | 0.249576 | 0.224184 |
| Collaborative | **0.037182** | **0.049537** | **0.047680** | **0.019773** | **0.273345** | 0.184048 |
| Content-Based | 0.004924 | 0.004936 | 0.007358 | 0.003152 | 0.045840 | 0.183330 |
| Popularity | 0.031579 | 0.033811 | 0.042522 | 0.018886 | 0.227504 | 0.001540 |

### 4.2 Nhận xét

- Collaborative Filtering đạt kết quả cao nhất ở Precision@10, Recall@10, NDCG@10, MAP@10 và Hit Rate@10 trong lần đánh giá này.
- Hybrid có Catalog Coverage cao nhất (0.224184), cho thấy danh sách đề xuất đa dạng hơn Collaborative Filtering trong phép đo này; tuy nhiên các chỉ số xếp hạng liên quan mức độ phù hợp chưa vượt Collaborative Filtering.
- Content-Based độc lập có kết quả thấp trong cấu hình dữ liệu và ngưỡng relevance hiện tại. Cần xem xét độ thưa của tags, cách tạo hồ sơ nội dung và trọng số kết hợp.
- Popularity baseline có độ phủ catalog rất thấp, phản ánh xu hướng tập trung vào nhóm phim phổ biến.

Do đó, chưa thể kết luận Hybrid là mô hình có độ chính xác cao nhất. Hướng cải thiện tiếp theo là chọn trọng số trên tập validation riêng, sau đó đánh giá một lần trên tập test giữ kín.

## 5. Kiến trúc triển khai

- Web Application: giao diện, OAuth Authorization Code + PKCE, phiên đăng nhập, yêu thích và lịch sử.
- Model API: nạp artifact đã huấn luyện và cung cấp API suy luận độc lập.
- Shared Auth: xác thực và quản lý phiên tập trung.
- PostgreSQL DA4: ánh xạ subject của IdP sang định danh nội bộ, lưu movie_favorites và movie_activity.
- GitHub Actions: kiểm thử mã nguồn, huấn luyện, đánh giá và phát hành artifact có checksum.
- Render: triển khai Web Application và Model API thành hai dịch vụ.

## 6. Cá nhân hóa và quyền riêng tư

Tài khoản được xác định bằng cặp issuer và subject từ Shared Auth. Dữ liệu yêu thích và lịch sử được truy vấn theo định danh DA4 nội bộ, không dùng userId MovieLens làm khóa tài khoản. Model API chỉ nhận mã phim, không nhận access token hay thông tin nhận dạng tài khoản.

Khách chưa đăng nhập chỉ lưu dữ liệu cục bộ trên trình duyệt. Người dùng đăng nhập có thể lưu tối đa năm phim yêu thích; lịch sử tài khoản giữ tối đa 100 hoạt động gần nhất.

## 7. Giới hạn

MovieLens latest-small là dữ liệu tĩnh, không phản ánh đầy đủ thay đổi sở thích theo thời gian thực. Người dùng mới hoặc tài khoản chưa có phim yêu thích có thể nhận gợi ý phổ biến thay vì gợi ý cá nhân hóa. Điểm số recommendation_score là điểm xếp hạng nội bộ sau chuẩn hóa, không phải xác suất người dùng sẽ thích phim.

Kết quả hiện tại cho thấy Collaborative Filtering tốt hơn Hybrid ở các chỉ số xếp hạng. Cần hiệu chỉnh trọng số bằng validation độc lập trước khi khẳng định Hybrid tối ưu.

## 8. Kết luận

DA4 đã có pipeline huấn luyện, đánh giá temporal, so sánh baseline và phát hành artifact có checksum. Kết quả định lượng hiện tại cho thấy Collaborative Filtering là baseline mạnh nhất về độ phù hợp top-N; Hybrid mang lại độ phủ catalog tốt hơn nhưng cần hiệu chỉnh để cải thiện chất lượng xếp hạng.
