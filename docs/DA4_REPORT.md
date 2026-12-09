# Báo cáo học thuật DA4 – Hệ thống gợi ý phim

## 1. Mục tiêu

Xây dựng hệ thống gợi ý phim CineMatch sử dụng dữ liệu MovieLens latest-small. Hệ thống hỗ trợ gợi ý theo hồ sơ người dùng MovieLens, theo một phim đầu vào và theo danh sách phim yêu thích. Dự án triển khai và đối chiếu các phương pháp lọc cộng tác, lọc theo nội dung, phương pháp kết hợp và baseline phổ biến.

## 2. Dữ liệu

Nguồn dữ liệu: GroupLens Research – MovieLens latest-small. Các tệp sử dụng gồm ratings.csv, movies.csv và tags.csv. Thang điểm đánh giá từ 0.5 đến 5.0. Bộ dữ liệu có 9.742 phim, 610 hồ sơ mẫu, 100.836 lượt đánh giá và 3.683 lượt gắn thẻ.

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

DA4 có hai luồng Hybrid phục vụ hai kiểu đầu vào, đồng thời bổ sung Matrix Factorization (TruncatedSVD) như một phương pháp latent-factor độc lập:

- Gợi ý theo hồ sơ MovieLens: 65% Collaborative Filtering, 25% Content-Based và 10% Popularity.
- Gợi ý từ phim yêu thích: mặc định 55% Collaborative Filtering và 45% Content-Based.

Các điểm thành phần được chuẩn hóa trước khi kết hợp.

### 3.6 Matrix Factorization (TruncatedSVD)

DA4 bổ sung phân rã ma trận user–item bằng TruncatedSVD. Ma trận đánh giá thưa được ánh xạ sang không gian yếu tố tiềm ẩn; vector phim được tổng hợp theo trọng số của các phim người dùng yêu thích để xếp hạng ứng viên. Số chiều tối đa là 32, random_state cố định để tăng khả năng tái lập. Phương pháp này bổ sung góc nhìn latent factors, khác với cosine similarity trực tiếp trên vector rating.

### 3.7 Hybrid tinh chỉnh

Hệ thống thử các trọng số Collaborative Filtering 0.35, 0.55, 0.70 và 0.85 trên tập validation. Cấu hình có NDCG@10 cao nhất trên validation được chọn. Trọng số đã chọn được lưu vào model artifact để Model API sử dụng cùng cấu hình với kết quả đánh giá. Tập test không tham gia chọn trọng số.

## 4. Thiết kế thực nghiệm

### 4.1 Chia dữ liệu theo thời gian

Với từng người dùng, các tương tác được sắp xếp theo timestamp. 20% tương tác mới nhất được giữ lại làm cửa sổ holdout; toàn bộ tương tác trong cửa sổ này, kể cả rating dưới 4.0, đều bị loại khỏi train. Rating từ 4.0 trở lên được xem là mục tiêu phù hợp; rating dưới 4.0 được giữ làm kết quả không phù hợp.

Người dùng cần có ít nhất ba tương tác phù hợp trong phần huấn luyện và ít nhất một tương tác phù hợp trong cửa sổ holdout. Tập validation được tạo từ phần development để chọn trọng số Hybrid; test được giữ riêng để báo cáo cuối cùng. Đây là đánh giá theo lịch sử riêng từng người dùng, không phải mô phỏng một mốc thời gian triển khai chung cho toàn bộ cộng đồng.

### 4.2 Kiểm soát thời gian của tags

Tags là dữ liệu có timestamp và có thể được tạo sau các lượt đánh giá. Với mô hình dùng để chấm validation/test, chỉ sử dụng tags có timestamp không muộn hơn timestamp sớm nhất trong cửa sổ holdout tương ứng. Đây là cutoff bảo thủ nhằm tránh đưa tag tương lai vào lần đánh giá quá khứ. Model artifact sản xuất sau đánh giá được huấn luyện lại trên toàn bộ ratings và dùng tags có sẵn đến timestamp rating mới nhất.

### 4.3 Chỉ số đánh giá

- Precision@10: tỷ lệ phim phù hợp trong danh sách 10 phim đề xuất.
- Recall@10: tỷ lệ phim phù hợp trong cửa sổ kiểm tra được tìm thấy ở Top 10.
- NDCG@10: đo chất lượng xếp hạng, ưu tiên phim phù hợp xuất hiện ở vị trí cao.
- MAP@10: trung bình độ chính xác tại các vị trí có phim phù hợp.
- Hit Rate@10: tỷ lệ người dùng có ít nhất một phim phù hợp trong Top 10.
- Catalog Coverage: tỷ lệ phim trong toàn bộ danh mục được xuất hiện trong các danh sách đề xuất.
- Intra-list Diversity@10: khoảng cách Jaccard trung bình giữa các tập thể loại của từng cặp phim trong Top 10; giá trị cao hơn thể hiện danh sách đa dạng thể loại hơn.
- Novelty@10: self-information chuẩn hóa theo tần suất rating của phim; phim ít phổ biến đóng góp novelty cao hơn.

Các chỉ số xếp hạng, Diversity và Novelty được tính theo từng người dùng rồi lấy trung bình. Catalog Coverage được tính trên tập hợp phim được đề xuất bởi toàn bộ người dùng đánh giá.

### 4.4 Kết quả thực nghiệm

Workflow GitHub Actions đã chạy thành công trên mã nguồn đã sửa. Kết quả ghi nhận 589 người dùng đủ điều kiện, 20.157 tương tác trong cửa sổ test (trong đó có 9.503 tương tác phù hợp), 79.415 tương tác huấn luyện và 9.742 phim trong catalog. Ngưỡng relevance là rating >= 4.0. Validation gồm 574 người dùng; trọng số Hybrid được chọn là 85% Collaborative Filtering và 15% Content-Based theo NDCG@10 trên validation.

| Phương pháp | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Hit Rate@10 | Catalog Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid mặc định | 0.059932 | 0.069842 | 0.081141 | 0.038487 | 0.370119 | **0.207247** |
| Hybrid tinh chỉnh | **0.067402** | **0.080131** | **0.090478** | **0.043289** | **0.393888** | 0.190002 |
| Collaborative Filtering | 0.064177 | 0.077927 | 0.087438 | 0.041585 | 0.387097 | 0.178916 |
| Adjusted Cosine | 0.048387 | 0.050419 | 0.064331 | 0.028364 | 0.325976 | 0.140320 |
| Content-Based | 0.007810 | 0.007117 | 0.009491 | 0.003361 | 0.067912 | 0.160953 |
| Popularity | 0.058065 | 0.048204 | 0.075781 | 0.036527 | 0.319185 | 0.010060 |

Nhận xét:
- Hybrid tinh chỉnh đạt kết quả cao nhất ở Precision@10, Recall@10, NDCG@10, MAP@10 và Hit Rate@10 trong lần đánh giá này.
- Collaborative Filtering là phương pháp đứng kế tiếp ở các chỉ số xếp hạng chính, cho thấy tín hiệu tương tác cộng đồng có ích cho dữ liệu MovieLens.
- Hybrid mặc định có Catalog Coverage cao nhất (0.207247), tức bao phủ nhiều phim khác nhau hơn các phương pháp còn lại trong lần chạy này.
- Popularity có kết quả xếp hạng khá nhưng độ phủ thấp (0.010060), phản ánh danh sách gợi ý tập trung vào nhóm phim phổ biến.
- Content-Based đơn lẻ có kết quả thấp trong cấu hình hiện tại. Cần cân nhắc độ thưa của tags và việc nội dung phim trong dữ liệu chỉ có thể loại cùng tags.

Bảng số liệu hiện có là kết quả của lần đánh giá trước khi bổ sung SVD. Workflow Train model artifacts sẽ sinh lại reports/evaluation_latest_small.json với hàng SVD và hai chỉ số Diversity@10, Novelty@10; không tự điền số liệu SVD trước khi có kết quả chạy thực tế. Các số liệu là kết quả của một lần chạy temporal holdout cụ thể, không phải bằng chứng rằng một thuật toán luôn tốt nhất trên mọi tập dữ liệu hoặc mọi nhóm người dùng. Các kết quả chi tiết, gồm validation và cold-start, được lưu trong reports/evaluation_latest_small.json.

Không kết luận phương pháp tốt nhất chỉ dựa trên một chỉ số. Cần xem đồng thời chất lượng xếp hạng, khả năng tìm thấy phim phù hợp và độ phủ danh mục.

## 5. So sánh trực quan trên website

Chức năng So sánh thuật toán sử dụng cùng một phim đầu vào để tạo bảy danh sách Top 10: Collaborative Filtering, Content-Based, Adjusted Cosine, Matrix Factorization (SVD), Popularity, Hybrid mặc định và Hybrid tinh chỉnh. Giao diện đánh dấu các phim xuất hiện ở nhiều danh sách để người dùng quan sát mức độ trùng lặp.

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
