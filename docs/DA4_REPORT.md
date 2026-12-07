# Báo cáo học thuật DA4 – Hệ thống gợi ý phim

## 1. Mục tiêu

Xây dựng hệ thống gợi ý phim CineMatch sử dụng dữ liệu MovieLens latest-small. Hệ thống hỗ trợ gợi ý theo hồ sơ người dùng MovieLens, theo một phim đầu vào và theo danh sách phim yêu thích. Dự án triển khai và đối chiếu các phương pháp lọc cộng tác, lọc theo nội dung, phương pháp kết hợp và baseline phổ biến.

## 2. Dữ liệu

Nguồn dữ liệu: GroupLens Research – MovieLens latest-small. Các tệp sử dụng gồm ratings.csv, movies.csv và tags.csv. Thang điểm đánh giá từ 0.5 đến 5.0.

- ratings.csv: lịch sử chấm điểm của người dùng MovieLens.
- movies.csv: mã phim, tên phim và thể loại.
- tags.csv: nhãn nội dung do người dùng gắn cho phim, có timestamp.

MovieLens userId chỉ dùng cho hồ sơ mẫu và dữ liệu huấn luyện. Tài khoản đăng nhập CineMatch được quản lý riêng qua Shared Auth.

## 3. Các phương pháp gợi ý

### 3.1 Item-based Collaborative Filtering

Mỗi phim được biểu diễn bằng vector điểm đánh giá của người dùng. Hệ thống tính cosine similarity giữa các vector phim, sau đó tổng hợp tín hiệu từ những phim người dùng đã thích để xếp hạng phim chưa xem. Phương pháp khai thác hành vi cộng đồng, không cần mô tả nội dung phim.

### 3.2 Adjusted Cosine Similarity

Adjusted Cosine điều chỉnh điểm đánh giá theo trung bình rating của từng người dùng trước khi tính độ tương đồng giữa phim. Cách làm này giảm ảnh hưởng của việc một số người thường chấm điểm cao hoặc thấp hơn mặt bằng chung. Trong triển khai, các cặp phim cần có tối thiểu ba người đánh giá chung và điểm tương đồng được giảm trọng số khi số người đánh giá chung còn ít.

### 3.3 Content-Based Filtering

Thông tin thể loại và tags được ghép thành văn bản đặc trưng. TF-IDF với unigram và bigram biểu diễn nội dung; cosine similarity đo mức tương đồng giữa các phim. Khi người dùng chọn nhiều phim yêu thích, hệ thống tổng hợp vector nội dung của các phim đó để tạo hồ sơ sở thích.

### 3.4 Popularity Baseline

Popularity là baseline không cá nhân hóa. Phim được xếp theo số lượt đánh giá, điểm trung bình và mã phim để phá hòa. Phương pháp này giúp kiểm tra liệu mô hình cá nhân hóa có tốt hơn một danh sách phim phổ biến đơn giản hay không.

### 3.5 Hybrid Recommendation

DA4 có hai luồng Hybrid phục vụ hai kiểu đầu vào:

- Gợi ý theo hồ sơ MovieLens: 65% Collaborative Filtering, 25% Content-Based và 10% Popularity.
- Gợi ý từ phim yêu thích: mặc định 55% Collaborative Filtering và 45% Content-Based.

Các điểm thành phần được chuẩn hóa trước khi kết hợp.

### 3.6 Hybrid tinh chỉnh

Hệ thống thử các trọng số Collaborative Filtering 0.35, 0.55, 0.70 và 0.85 trên tập validation. Cấu hình có NDCG@10 cao nhất trên validation được chọn. Trọng số đã chọn được lưu vào model artifact để Model API sử dụng cùng cấu hình với kết quả đánh giá. Tập test không tham gia chọn trọng số.

## 4. Thiết kế thực nghiệm

### 4.1 Chia dữ liệu theo thời gian

Toàn bộ tương tác được sắp xếp theo timestamp và dùng một cutoff thời gian chung. 20% tương tác mới nhất được giữ lại làm cửa sổ holdout; tất cả tương tác tại hoặc sau cutoff đều bị loại khỏi train. Cách chia toàn cục này tránh trường hợp mô hình học từ tương tác của người dùng khác xảy ra sau thời điểm của một tương tác test.

Phim có rating từ 4.0 trở lên trong cửa sổ holdout được xem là mục tiêu phù hợp. Các rating dưới 4.0 vẫn được giữ làm kết quả không phù hợp. Chỉ đánh giá người dùng có ít nhất ba tương tác phù hợp trong train và ít nhất một tương tác phù hợp trong holdout. Tập validation được tạo từ phần development để chọn trọng số Hybrid; test được giữ riêng để báo cáo cuối cùng.

### 4.2 Kiểm soát thời gian của tags

Tags là dữ liệu có timestamp và có thể được tạo sau các lượt đánh giá. Vì vậy, mỗi lần huấn luyện chỉ sử dụng tags có timestamp không muộn hơn timestamp lớn nhất của tập rating huấn luyện tương ứng. Quy tắc này được áp dụng riêng cho train, validation và test pipeline nhằm tránh sử dụng tag tương lai khi đánh giá quá khứ.

### 4.3 Chỉ số đánh giá

- Precision@10: tỷ lệ phim phù hợp trong danh sách 10 phim đề xuất.
- Recall@10: tỷ lệ phim phù hợp trong cửa sổ kiểm tra được tìm thấy ở Top 10.
- NDCG@10: đo chất lượng xếp hạng, ưu tiên phim phù hợp xuất hiện ở vị trí cao.
- MAP@10: trung bình độ chính xác tại các vị trí có phim phù hợp.
- Hit Rate@10: tỷ lệ người dùng có ít nhất một phim phù hợp trong Top 10.
- Catalog Coverage: tỷ lệ phim trong toàn bộ danh mục được xuất hiện trong các danh sách đề xuất.

Các chỉ số được tính theo từng người dùng rồi lấy trung bình. Catalog Coverage được tính trên tập hợp phim được đề xuất bởi toàn bộ người dùng đánh giá.

### 4.4 Kết quả thực nghiệm

Kết quả số liệu được tạo tự động trong reports/evaluation_latest_small.json bởi GitHub Actions. Bảng kết quả cuối cùng sẽ được đồng bộ sau khi workflow chạy hoàn tất trên mã nguồn đã sửa; không sử dụng lại các con số của lần đánh giá trước khi lọc tags theo timestamp.

| Phương pháp | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Hit Rate@10 | Catalog Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid mặc định | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật |
| Hybrid tinh chỉnh | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật |
| Collaborative Filtering | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật |
| Adjusted Cosine | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật |
| Content-Based | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật |
| Popularity | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật | Đang cập nhật |

Không kết luận phương pháp tốt nhất chỉ dựa trên một chỉ số. Cần xem đồng thời chất lượng xếp hạng, khả năng tìm thấy phim phù hợp và độ phủ danh mục. Kết quả của lần chạy mới là căn cứ để đưa ra nhận xét cuối cùng.

## 5. So sánh trực quan trên website

Chức năng So sánh thuật toán sử dụng cùng một phim đầu vào để tạo sáu danh sách Top 10: Collaborative Filtering, Content-Based, Adjusted Cosine, Popularity, Hybrid mặc định và Hybrid tinh chỉnh. Giao diện đánh dấu các phim xuất hiện ở nhiều danh sách để người dùng quan sát mức độ trùng lặp.

Đây là phép so sánh danh sách gợi ý cho một phim cụ thể; nó không thay thế đánh giá ngoại tuyến trên nhiều người dùng và tập test.

## 6. Kiến trúc triển khai

- Web Application: giao diện CineMatch, điều phối yêu cầu, quản lý phiên đăng nhập, yêu thích, phản hồi và lịch sử.
- Model API: nạp model artifact và cung cấp các endpoint tìm kiếm, danh mục, gợi ý và so sánh thuật toán.
- Shared Auth: xác thực tập trung qua OAuth Authorization Code + PKCE.
- PostgreSQL DA4: lưu dữ liệu tài khoản, phim yêu thích, phản hồi, bộ sưu tập và lịch sử.
- GitHub Actions: kiểm thử, huấn luyện, đánh giá, tạo checksum và phát hành artifact có phiên bản.
- Render: triển khai Web Application và Model API độc lập.

## 7. Giới hạn

MovieLens latest-small là bộ dữ liệu tĩnh, không phản ánh đầy đủ thay đổi sở thích theo thời gian thực. Người dùng mới hoặc hồ sơ chưa có phim yêu thích có thể nhận gợi ý phổ biến thay vì gợi ý cá nhân hóa. Tags do người dùng tạo có độ thưa và chất lượng không đồng đều. Điểm recommendation_score là điểm xếp hạng nội bộ sau chuẩn hóa, không phải xác suất người dùng sẽ thích phim.

## 8. Kết luận

DA4 triển khai nhiều phương pháp gợi ý để đối chiếu trên cùng một bài toán Top-N. Quy trình đánh giá sử dụng chia dữ liệu theo thời gian, validation riêng để chọn trọng số Hybrid, test giữ độc lập và lọc tags theo timestamp. Kết luận về phương pháp tốt nhất chỉ được đưa ra sau khi workflow đánh giá mới hoàn tất và bảng kết quả được đồng bộ với JSON được phát hành.
