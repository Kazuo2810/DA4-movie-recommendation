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

### 3.8 Cá nhân hóa theo tài khoản CineMatch

Khi đăng nhập, Web lấy phản hồi riêng của tài khoản từ bảng `movie_preferences` và phim đã lưu từ `movie_favorites`. Các phim được chấm từ 3 sao trở lên có thể làm tín hiệu sở thích với trọng số theo số sao; phim đã xem, bị ẩn hoặc được chấm 1–2 sao bị loại khỏi danh sách gợi ý. Tối đa năm phim được dùng làm seed cho hồ sơ. Người dùng có thể chọn Hybrid, Hybrid tinh chỉnh, Adjusted Cosine hoặc SVD để tạo danh sách đề xuất từ hồ sơ đó. Định danh tài khoản được ánh xạ qua Shared Auth sang `da4_users`; phản hồi của tài khoản không được trộn vào ratings MovieLens dùng để huấn luyện và đánh giá.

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

| Phương pháp | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Hit Rate@10 | Diversity@10 | Novelty@10 | Catalog Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid mặc định | 0.059932 | 0.069842 | 0.081141 | 0.038487 | 0.370119 | 0.482215 | 0.697221 | **0.207247** |
| Hybrid tinh chỉnh | 0.067402 | 0.080131 | 0.090478 | 0.043289 | 0.393888 | 0.665764 | 0.675571 | 0.190002 |
| Collaborative Filtering | 0.064177 | 0.077927 | 0.087438 | 0.041585 | 0.387097 | 0.743932 | 0.665511 | 0.178916 |
| Adjusted Cosine | 0.048387 | 0.050419 | 0.064331 | 0.028364 | 0.325976 | 0.762963 | 0.661239 | 0.140320 |
| Content-Based | 0.007810 | 0.007117 | 0.009491 | 0.003361 | 0.067912 | 0.088929 | **0.804398** | 0.160953 |
| Popularity | 0.058065 | 0.048204 | 0.075781 | 0.036527 | 0.319185 | **0.792906** | 0.530929 | 0.010060 |
| Matrix Factorization (SVD) | **0.085229** | **0.093985** | **0.116051** | **0.058010** | **0.480475** | 0.748850 | 0.604325 | 0.077294 |

Nhận xét:
- SVD đạt Precision@10, Recall@10, NDCG@10, MAP@10 và Hit Rate@10 cao nhất trong bảy phương pháp ở lần đánh giá này. Kết quả cho thấy yếu tố tiềm ẩn học được từ ma trận đánh giá có ích với bài toán xếp hạng Top-N của tập MovieLens này.
- SVD có Catalog Coverage 0.077294, thấp hơn Hybrid và Collaborative; độ chính xác cao không đồng nghĩa bao phủ được nhiều phim.
- Hybrid mặc định có Catalog Coverage cao nhất (0.207247), còn Hybrid tinh chỉnh đạt chất lượng xếp hạng tốt hơn Hybrid mặc định nhưng thấp hơn SVD trong lần chạy này.
- Popularity có Diversity@10 cao (0.792906) nhưng Catalog Coverage rất thấp (0.010060): danh sách của từng người khá khác nhau về thể loại nhưng tập hợp toàn hệ thống vẫn tập trung vào một nhóm nhỏ phim phổ biến.
- Content-Based có Novelty@10 cao nhất (0.804398) nhưng các chỉ số xếp hạng thấp. Novelty cao tự nó không chứng minh gợi ý hữu ích; cần đọc cùng Precision/Recall/NDCG.
- Các giá trị Diversity và Novelty được chuẩn hóa trong khoảng 0–1 theo định nghĩa của báo cáo. Đây là kết quả trên một lần temporal holdout, không khẳng định SVD luôn tốt nhất với mọi dữ liệu hoặc mọi người dùng. Các số liệu là kết quả của một lần chạy temporal holdout cụ thể, không phải bằng chứng rằng một thuật toán luôn tốt nhất trên mọi tập dữ liệu hoặc mọi nhóm người dùng. Các kết quả chi tiết, gồm validation và cold-start, được lưu trong reports/evaluation_latest_small.json.

Không kết luận phương pháp tốt nhất chỉ dựa trên một chỉ số. Cần xem đồng thời chất lượng xếp hạng, khả năng tìm thấy phim phù hợp và độ phủ danh mục.

## 4.5 Kiểm tra định tính trên 10 phim

Workflow chọn 10 phim đầu vào phổ biến, trải trên nhiều nhóm thể loại, sau đó lấy Top 10 gợi ý cho từng phim. Với từng cặp phim đầu vào – gợi ý, hệ thống ghi nhận thể loại chung và số người dùng MovieLens cùng đánh giá cả hai phim.

| Phim đầu vào | Lượt đánh giá đầu vào | Số gợi ý cùng thể loại | Số người đánh giá chung (min–max) | Seed ít dữ liệu |
|---|---:|---:|---:|---|
| Forrest Gump (1994) | 300 | 8/10 | 92–194 | Không |
| The Shawshank Redemption (1994) | 278 | 10/10 | 85–194 | Không |
| Pulp Fiction (1994) | 269 | 10/10 | 70–188 | Không |
| The Matrix (1999) | 257 | 10/10 | 89–166 | Không |
| The Silence of the Lambs (1991) | 246 | 9/10 | 108–183 | Không |
| Star Wars: Episode IV – A New Hope (1977) | 233 | 10/10 | 86–171 | Không |
| Toy Story (1995) | 196 | 10/10 | 68–108 | Không |
| Apollo 13 (1995) | 185 | 9/10 | 65–144 | Không |
| The Usual Suspects (1995) | 178 | 10/10 | 77–133 | Không |
| Aladdin (1992) | 168 | 10/10 | 49–119 | Không |

Nhận xét:
- 96/100 kết quả gợi ý trong mẫu có ít nhất một thể loại chung với phim đầu vào. Đây là dấu hiệu phù hợp về mặt thể loại, nhưng không thay thế đánh giá của người xem về cốt truyện hoặc chất lượng phim.
- Số người đánh giá chung thay đổi theo cặp phim; trong mẫu dao động từ 49 đến 194. Chỉ số này cho biết mức độ hỗ trợ của dữ liệu cộng đồng, không phải điểm tương đồng chuẩn hóa.
- Có hiện tượng tập trung phần tiếp theo/franchise ở một số trường hợp: với Star Wars: Episode IV, Top 10 có các tập V, VI và I; với Toy Story có Toy Story 2. Điều này hợp lý với tương đồng franchise nhưng có thể làm giảm tính đa dạng nếu mục tiêu là khám phá phim mới.
- Cả 10 phim đầu vào đều có ít nhất 168 lượt đánh giá, nên mẫu này chưa kiểm tra được tình huống phim đầu vào ít dữ liệu. Cần chạy thêm một stress test riêng với nhóm phim có dưới 10 hoặc dưới 20 ratings trước khi kết luận về cold-start.
- Chỉ số cùng thể loại được tính bằng giao của tập genres; hệ thống hiện chưa có metadata franchise/sequel/remake chuyên biệt nên nhận diện phần tiếp theo trong nhận xét này là kiểm tra thủ công.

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
