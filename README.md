# DA4 – Movie Recommendation System

## 1. Mục tiêu

Xây dựng hệ thống gợi ý phim từ bộ dữ liệu **MovieLens latest-small** của GroupLens Research. Hệ thống kết hợp ba hướng:

1. **Collaborative Filtering (Item-based):** tìm phim có mẫu đánh giá tương tự dựa trên hành vi người dùng.
2. **Content-Based Filtering:** biểu diễn thể loại và tag bằng TF-IDF để tìm phim có nội dung tương đồng.
3. **Matrix Factorization (TruncatedSVD):** phân rã ma trận user–item thưa thành các yếu tố tiềm ẩn của người dùng và phim.
4. **Hybrid Recommendation:** kết hợp điểm cộng tác, nội dung và mức độ phổ biến để tạo danh sách đề xuất.

## 2. Dữ liệu

Nguồn: https://grouplens.org/datasets/movielens/latest/

Tải: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Bản latest-small có khoảng 100 nghìn ratings, 3,6 nghìn tag applications, 9 nghìn phim và 600 người dùng. Khi huấn luyện, chương trình đọc số lượng thực tế từ CSV và ghi vào `artifacts/dataset_summary.json`.

Các tệp chính:
- `ratings.csv`: userId, movieId, rating, timestamp.
- `movies.csv`: movieId, title, genres.
- `tags.csv`: userId, movieId, tag, timestamp.
- `links.csv`: mã tham chiếu IMDb/TMDb.

Thang điểm đánh giá: 0.5–5.0.

## 3. Thuật toán

- **Item-based Collaborative Filtering:** cosine similarity giữa vector đánh giá của các phim.
- **Matrix Factorization (TruncatedSVD):** phân rã ma trận user–item thưa thành 32 chiều tiềm ẩn (hoặc số chiều nhỏ hơn khi dữ liệu thử nghiệm nhỏ); dùng vector phim để xếp hạng từ hồ sơ phim yêu thích.
- **Adjusted Cosine Similarity:** trừ trung bình rating theo từng người dùng trước khi tính tương đồng phim; chỉ giữ các cặp có đủ số người đánh giá chung.
- **Content-Based Filtering:** TF-IDF unigram/bigram trên genres và tags, dùng cosine similarity.
- **Popularity baseline:** xếp theo số lượt đánh giá, điểm trung bình và movieId để phá hòa.
- **Hybrid theo user MovieLens:** 65% CF + 25% Content + 10% Popularity.
- **Hybrid theo phim yêu thích:** mặc định 55% CF + 45% Content.
- **Hybrid tinh chỉnh:** dò trọng số CF trong tập validation; trọng số được lưu trong artifact phát hành, không lấy từ kết quả test.

Các điểm thành phần được chuẩn hóa trước khi kết hợp. `recommendation_score` là điểm xếp hạng nội bộ, không phải xác suất.

## 4. Huấn luyện và đánh giá

Trên Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m training.train
python -m training.evaluate
```

Bộ đánh giá dùng temporal holdout theo từng người dùng: sắp xếp lịch sử của mỗi người theo timestamp và giữ lại 20% tương tác mới nhất làm cửa sổ holdout. Toàn bộ tương tác trong cửa sổ này, kể cả rating dưới 4.0, đều bị loại khỏi train; rating >= 4.0 là mục tiêu phù hợp, rating thấp hơn được giữ làm kết quả không phù hợp. Người dùng cần ít nhất ba rating phù hợp trong train và ít nhất một rating phù hợp trong holdout.

Tags cũng được lọc theo thời gian: mô hình validation/test chỉ dùng tag có timestamp không muộn hơn timestamp sớm nhất trong cửa sổ holdout tương ứng. Đây là cutoff bảo thủ để tránh đưa tag tương lai vào đánh giá quá khứ.

Báo cáo so sánh Hybrid mặc định, Hybrid tinh chỉnh, Collaborative, Content-Based, Adjusted Cosine, Matrix Factorization (SVD) và Popularity bằng Precision@10, Recall@10, NDCG@10, MAP@10, Hit Rate@10, Catalog Coverage, Intra-list Diversity và Novelty. Diversity dùng khoảng cách Jaccard giữa tập thể loại của các phim trong Top-K; Novelty là self-information chuẩn hóa theo tần suất rating của phim. Trọng số Hybrid được chọn trên validation; test chỉ dùng một lần để báo cáo kết quả. Kết quả được ghi vào `reports/evaluation_latest_small.json`.

### Đánh giá theo mốc thời gian chung

Cùng lệnh `python -m training.evaluate` tạo thêm mục `global_time_holdout` trong báo cáo và biểu đồ NDCG@10 trên trang **Phân tích mô hình**. Mốc test lấy tại vị trí chia 80/20 của toàn bộ lượt chấm theo thời gian. Các lượt chấm trùng giây với mốc đều vào cửa sổ test. Mốc validation được chọn tương tự trong phần trước mốc test.

Ở mỗi lần đánh giá, mọi lượt chấm và tag từ mốc tương ứng trở đi đều bị loại khỏi huấn luyện. Tiêu đề và thể loại lấy từ danh mục MovieLens tĩnh. Tập chấm điểm gồm người dùng có ít nhất ba phim đã chấm từ 4/5 trước mốc và ít nhất một phim chấm từ 4/5 trong cửa sổ đánh giá. Trọng số Hybrid của phép đo này được chọn trên validation riêng. Báo cáo giữ bảng theo từng người dùng để đối chiếu. Hai bảng có thể đo trên các nhóm người dùng khác nhau.

### Thí nghiệm Hybrid thích ứng cho người dùng mới

Hybrid thích ứng xếp hạng bằng tổng có trọng số của ba điểm đã chuẩn hóa về
`[0, 1]` gồm SVD, TF-IDF Content-Based và Popularity. Điểm Popularity dựa trên thứ
hạng theo số lượt đánh giá, điểm trung bình và mã phim. Phim đã chọn và phim bị
loại khỏi hồ sơ không xuất hiện trong kết quả. Hồ sơ rỗng dùng Popularity.

| Số phim khởi tạo | SVD | Content-Based | Popularity |
| --- | ---: | ---: | ---: |
| 1 | 0,60 | 0,10 | 0,30 |
| 3 | 0,70 | 0,10 | 0,20 |
| 5 | 0,80 | 0,10 | 0,10 |

Khi phục vụ, hồ sơ 2–4 phim dùng trọng số nhóm 3 và hồ sơ từ 5 phim dùng trọng
số nhóm 5. Nếu người dùng có chấm điểm, hồ sơ SVD và TF-IDF cũng dùng các điểm
đó làm trọng số cho từng phim. Thí nghiệm dùng trọng số đồng đều giữa các phim.

Thí nghiệm chia lịch sử của từng người theo thời gian, dùng 564 người dùng
validation để chọn trọng số và 581 người dùng test để đo kết quả. Cả ba mức
trong từng tập đều dùng cùng nhóm người có đủ năm phim đã chấm từ 4/5 trước
mốc chia. Hồ sơ dùng 1, 3 hoặc 5 phim gần nhất trong số đó. Phim đã đánh giá
trong phần train được loại khỏi đề xuất, còn phim được chấm từ 4/5 trong phần
holdout là mục tiêu. Đây là mô phỏng hồ sơ ít tín hiệu trên người dùng MovieLens
đã có lịch sử, nên kết quả chưa đo chất lượng trên người đăng ký mới thực tế.

Chọn trọng số theo NDCG@10 trên validation bằng lưới bước 0,10.
Đối chứng dùng cùng ba thành phần nhưng chung một bộ trọng số cho mọi mức.
Mỗi ablation bỏ một thành phần và chọn lại trọng số cho hai thành phần còn lại
trên validation. Báo cáo test lưu NDCG@10, Recall@10 và độ phủ danh mục.

| Số phim | Hybrid thích ứng | Cùng thành phần, trọng số chung | Hybrid mặc định | SVD |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0,0874 | 0,0861 | 0,0641 | 0,0872 |
| 3 | 0,0998 | 0,0998 | 0,0711 | 0,1023 |
| 5 | 0,1159 | 0,1152 | 0,0810 | 0,1161 |

Các giá trị trong bảng là NDCG@10. Bỏ SVD làm điểm giảm ở cả ba mức. Bỏ
Content-Based tăng NDCG@10 ở mức 1 và 3 phim, đồng thời giảm độ phủ ở cả ba mức.
Chênh lệch so với trọng số chung nhỏ và chưa được kiểm định ý nghĩa thống kê.

Để tái lập kết quả, chuẩn bị dữ liệu MovieLens theo bước **Prepare pinned
MovieLens snapshot** trong [workflow huấn luyện](.github/workflows/train-artifacts.yml),
sau đó chạy `python -m experiments.adaptive_cold_start` để tạo
[`reports/adaptive_cold_start.json`](reports/adaptive_cold_start.json). Kết quả,
biểu đồ, bảng ablation và ví dụ Top 10 nằm trong trang **Phân tích mô hình**.

## 5. Tổ chức giao diện

Giao diện CineMatch được tổ chức thành các trang chức năng chính để hạn chế điều hướng trùng lặp:

- **Trang chủ:** tổng quan, thống kê và phim phổ biến.
- **Khám phá phim:** tìm kiếm, lọc theo thể loại/thập niên, Top 10, phim được đánh giá cao và chọn ngẫu nhiên.
- **Gợi ý cá nhân:** danh sách yêu thích, lựa chọn thể loại/phim quen thuộc, gợi ý cá nhân và khám phá theo mức đa dạng.
- **Gợi ý nhóm:** tổng hợp sở thích của 2–5 thành viên.
- **Thư viện của tôi:** phim muốn xem, bộ sưu tập và lịch sử hoạt động; các loại dữ liệu vẫn được lưu riêng.
- **Phân tích mô hình:** so sánh sáu thuật toán trên cùng đầu vào và xem báo cáo đánh giá ngoại tuyến ở hai khu vực riêng.
- **Giới thiệu:** mục tiêu, dữ liệu, thuật toán, kiến trúc và giới hạn của dự án.

Việc gộp chỉ thay đổi điều hướng và cách trình bày. Các đường dẫn cũ như `#top`, `#rated`, `#random`, `#favorites`, `#taste`, `#history`, `#collections`, `#compare` và `#evaluation` vẫn được ánh xạ về trang chức năng tương ứng. Các API, thuật toán, quyền truy cập và bảng dữ liệu hiện có vẫn được giữ nguyên.

## 6. Cấu trúc triển khai

- `app/main.py`: Web Application, điều phối API, health check, yêu thích.
- `app/model_api.py`: Model API độc lập, chỉ nhận mã phim.
- `app/auth.py`: OAuth Authorization Code + PKCE và xác minh phiên Shared Auth.
- `app/database.py`: pool PostgreSQL, migration và kiểm tra trạng thái.
- `app/favorites.py`: ánh xạ issuer + subject và danh sách yêu thích.
- `app/history.py`: lịch sử hoạt động theo tài khoản.
- `training/train.py`: tải dữ liệu, huấn luyện và xuất artifact.
- `training/evaluate.py`: temporal evaluation.
- `training/fetch_artifact.py`: tải artifact release và xác minh SHA-256.
- `docs/DA4_REPORT.md`: báo cáo học thuật.
- `docs/DA4_REQUIREMENTS.md`: đối chiếu yêu cầu, minh chứng và kiểm chứng triển khai.
- `docs/DA4_ARCHITECTURE.md`: sơ đồ kiến trúc và luồng dữ liệu.

## 7. API

| Endpoint | Chức năng |
|---|---|
| `GET /health` | Web readiness: Model API và PostgreSQL |
| `GET /api/stats` | Thống kê dataset |
| `GET /api/popular` | Phim phổ biến |
| `GET /api/search?q=toy` | Tìm theo tiêu đề |
| `GET /api/catalog` | Khám phá theo thể loại/năm/xếp hạng |
| `GET /api/recommend/user/{user_id}` | Gợi ý theo userId MovieLens |
| `GET /api/recommend/movie/{movie_id}` | Gợi ý phim tương tự |
| `POST /api/recommend/favorites` | Gợi ý từ tối đa 5 phim yêu thích |
| `GET/PUT/DELETE /api/favorites` | Danh sách phim yêu thích theo tài khoản |
| `GET/POST/DELETE /api/history` | Lịch sử theo tài khoản |

## 8. Tài khoản và dữ liệu

Đăng nhập qua Shared Auth bằng Authorization Code + PKCE. Web xác minh token và sử dụng cặp issuer + subject để ánh xạ sang `da4_users.id`. Favorites và activity được truy vấn theo định danh DA4 này; userId MovieLens chỉ phục vụ chức năng nghiên cứu/gợi ý theo dataset.

Khách chưa đăng nhập lưu dữ liệu cục bộ trên trình duyệt. Người dùng đăng nhập có thể lưu tối đa 5 phim yêu thích và tối đa 100 hoạt động gần nhất. Model API không nhận token hoặc thông tin nhận dạng người dùng.

## 9. Render

Repository dùng branch `main`, root directory để trống. Blueprint `render.yaml` mô tả hai Web Services độc lập:

- Web `DA4-movie-recommendation`: build `pip install -r requirements-web.txt`; start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; health `/health`.
- Model API `da4-movie-model-api`: build `pip install -r requirements-model.txt`; start `python -m training.fetch_artifact && uvicorn app.model_api:app --host 0.0.0.0 --port $PORT`; health `/health`.
- Web cần `DA4_MODEL_API_URL`, `DA4_MODEL_API_TOKEN`, `DA4_DATABASE_URL` và OAuth variables theo `.env.example`.
- Model API cần `MODEL_API_TOKEN`, `MODEL_ARTIFACT_URL` và `MODEL_ARTIFACT_SHA256`. Artifact URL phải là GitHub Release của repository DA4; checksum phải khớp đúng file release. Không đặt secret/checksum giả trong Git.
- Build filters chỉ theo dõi các file thuộc từng thành phần và file requirements tương ứng.

`render.yaml` là cấu hình Blueprint trong GitHub. Hai service hiện có được tạo trực tiếp trên Render; cập nhật YAML không tự thay đổi service trực tiếp nếu chưa liên kết/đồng bộ Blueprint. Trước khi áp dụng Blueprint cần kiểm tra plan để tránh tạo service trùng.\n\n## 10. Giới hạn

MovieLens latest-small là dữ liệu tĩnh. Người dùng mới hoặc tài khoản chưa có phim yêu thích có thể nhận gợi ý phổ biến. Chất lượng đề xuất phụ thuộc độ thưa của ma trận đánh giá, số tags và lịch sử tương tác.

## Nâng cấp gợi ý cá nhân

Trong **Gợi ý cho tôi**, chọn Hybrid hoặc Adjusted Cosine. Adjusted Cosine trừ
điểm trung bình của từng người dùng, lấy ứng viên theo cosine, lọc cặp phim có
dưới 3 người cùng chấm, nhân với `min(số người cùng chấm / 10, 1)` và lưu tối
đa 20 láng giềng. Chạy workflow train để tạo artifact chứa ma trận mới và báo
cáo so sánh temporal holdout. Artifact cũ vẫn dùng được với Hybrid.

Mỗi phim có thể được chấm 1–5 sao, đánh dấu đã xem hoặc không quan tâm khi đăng
nhập. PostgreSQL lưu dữ liệu vào `movie_preferences`. Phim được chấm từ 3 sao
trở lên cung cấp tín hiệu theo trọng số điểm. Phim đã xem, bị ẩn hoặc chấm
1–2 sao bị loại khỏi kết quả cá nhân. Dùng nút trên thẻ phim để hoàn tác.
**Khám phá thêm** xếp hạng lại các ứng viên theo độ phù hợp và mức trùng thể
loại. Thẻ kết quả hiển thị các tín hiệu đã đóng góp vào gợi ý. Tìm kiếm thử
tiêu đề gần đúng khi không có kết quả khớp chuỗi.

Triển khai cả Web và Model API để dùng API cá nhân hóa. Chọn release có ma trận
mới trên Model API bằng bộ biến URL, SHA-256 và version tương ứng. Web tự chạy
migration 2 khi khởi động và giữ dữ liệu tài khoản, lịch sử và yêu thích.

CI huấn luyện dùng [bản sao MovieLens Latest Small cố định](https://github.com/smanihwr/ml-latest-small/tree/ba3cd91761e54faa64483456b619d1a1f4d70971) để tái lập dữ liệu khi máy chủ tải GroupLens không phản hồi.

## Quản trị

Mở `/admin` bằng tài khoản có quyền quản trị trong Shared Auth. Trang dùng
danh sách tài khoản trung tâm và cho lọc lịch sử DA4 theo ID Shared Auth, loại
hoạt động và ngày UTC. Chỉ bản ghi lịch sử người dùng được chọn mới bị xóa sau
khi xác nhận. PostgreSQL rollback toàn bộ lô nếu bất kỳ bản ghi nào đã mất.

## Gợi ý theo sở thích, gợi ý nhóm và chọn một phim

- **Sở thích của tôi** dùng tối đa ba thể loại và năm phim yêu thích để gợi ý ngay. Lựa chọn được lưu trong phiên của tab.
- **Gợi ý cho nhóm** hỗ trợ 2–5 thành viên. Web lấy tối đa 30 ứng viên mỗi thành viên. Phim nằm ngoài danh sách của một thành viên nhận điểm 0 cho thành viên đó. Chế độ cân bằng ưu tiên điểm thấp nhất trong nhóm, rồi dùng điểm trung bình để phân xử.
- **Chọn giúp tôi một phim** ưu tiên ứng viên theo sở thích và áp dụng bộ lọc thể loại/thập niên, phản hồi đã xem, đã ẩn hoặc chấm 1–2 sao. Nếu thiếu ứng viên phù hợp, Web lấy phim phổ biến trong phạm vi bộ lọc. Nút **Đổi phim** tránh lặp lại phim vừa chọn khi có ứng viên khác.

Ba tính năng dùng các endpoint cá nhân hóa và danh mục sẵn có của Model API. Báo cáo đánh giá lưu riêng kết quả Hybrid mặc định, Hybrid dò trọng số trên tập validation, Adjusted Cosine và các phương pháp đối chứng. Tập test dùng phần tương tác mới nhất của từng người, loại các phim đã chấm trong giai đoạn huấn luyện khỏi danh sách đề xuất. Báo cáo cũng đo Hybrid với tối đa 1, 3 và 5 phim thích làm đầu vào. Trọng số dò được dùng trong thực nghiệm so sánh.

## So sánh mô hình và bộ sưu tập

- **So sánh thuật toán** dùng cùng một phim để đối chiếu Top 10 của Collaborative,
  Content-Based, Adjusted Cosine, Matrix Factorization (SVD), Popularity, Hybrid mặc định và Hybrid tinh chỉnh.
  Phim trùng giữa các danh sách được đánh dấu. Mục giải thích hiển thị phim tham
  chiếu, thể loại chung và số người trong MovieLens chấm cả hai phim.
- **Gợi ý cho tôi** có Hybrid tinh chỉnh dùng trọng số Collaborative được
  chọn trên validation và lưu cùng artifact. Hybrid mặc định vẫn được chọn ban đầu.
  Mục **Khám phá thêm** có ba mức đa dạng. Mục **Chọn gu** giúp lưu từ 1 đến 5
  phim quen thuộc rồi chạy gợi ý.
- **Phim muốn xem** và bộ sưu tập có tên lưu theo tài khoản DA4, tối đa tổng
  cộng 150 mục. Migration 3 thêm bảng `movie_collections`. Các mục lưu ở đây
  không tự trở thành phim yêu thích hay dữ liệu đầu vào cá nhân hóa.
- **Đánh giá mô hình** hiển thị báo cáo ngoại tuyến đã lưu. **Gợi ý cho nhóm**
  hiển thị điểm xếp hạng của từng thành viên. Điểm 0 là giá trị thay thế khi
  phim nằm ngoài danh sách ứng viên của thành viên.
- Triển khai cả Web và Model API để mở endpoint so sánh. Các nâng cấp dùng được
  với artifact hiện tại, bao gồm phương pháp Hybrid tinh chỉnh.
