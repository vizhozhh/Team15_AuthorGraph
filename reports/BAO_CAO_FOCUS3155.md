# Tập 3.155 bài cho GraphRAG và phân tích mạng

Tập phân tích gồm **1.923 bài khớp nguồn KDD/IEEE BigData** và **1.232 bài core có tín hiệu Data Mining, Big Data, Data Science hoặc Knowledge Discovery ngay trong tiêu đề**. Đây là phạm vi mặc định đề xuất, có điều kiện lọc và Paper ID truy ngược được. Mức độ đúng chủ đề về ngữ nghĩa vẫn cần mẫu chấm độc lập.

Tập có 2.955 bài nền và đủ 200 bài bổ sung. Cả 3.155 bài có abstract. Một bài mang cờ xung đột DOI từ nguồn, vẫn dùng Paper ID gốc và giữ nguyên cờ cho truy xuất.

Snapshot gốc tiếp tục có **5.000 bài nền và 200 bài bổ sung**, **231.307 nút và 2.253.543 cạnh**, cùng 14 loại quan hệ kế thừa và bốn loại đã bổ sung. Đọc lại scope Neo4j `btl-v2-base5000-fc7d8c5f8b11` xác nhận trạng thái published, checksum và số lượng như khi nghiệm thu. Bốn scope trước cũng khớp metadata và số lượng. Tập 3.155 bài được xuất ra thư mục riêng và dùng cho benchmark local.

[Manifest tập phân tích](../data/focus3155/manifest.json) · [Đối chiếu SQLite và bằng chứng](focus3155/validation.json) · [Đối chiếu Neo4j](focus3155/neo4j_readonly.json)

## Đồ thị dùng cho thuật toán

- Mạng đồng tác giả vô hướng có **10.866 tác giả có cạnh, 41.630 cạnh và 1.188 thành phần liên thông**. Hai đầu mút có ID nguồn đủ điều kiện và ít nhất một byline chung trong tập.
- Tất cả 41.630 cạnh đã đối chiếu lại với byline. Trọng số là số bài hỗ trợ duy nhất sau lọc. Thành phần lớn nhất có **4.233 tác giả và 20.419 cạnh**.
- Tập có **2.106 trích dẫn đã phân giải giữa hai bài trong phạm vi**. Bảng authorships giữ cơ quan theo đúng tác giả và bài. Bảng paper_topics giữ từ khóa kiểm được từ văn bản. Các quan hệ cũ còn truy ở snapshot gốc.

## BM25 và BM25 kết hợp đồ thị

Benchmark gồm 38 câu kiểm cấu trúc bằng metadata và 6 câu tìm bài qua mô tả nội dung. Hai cấu hình cùng corpus, giới hạn 8 bài và cùng bộ lọc năm/venue. BM25 được lập chỉ mục cả tiêu đề, abstract, tên tác giả, cơ quan và từ khóa. Nhánh đồ thị được cấp loại truy vấn và ID điểm bắt đầu ở câu có cấu trúc. Các câu mô tả nội dung dùng cùng truy vấn tự do. Nhánh đồ thị lấy các bài lân cận qua trích dẫn từ tối đa bốn kết quả đầu.

| Chỉ số truy xuất | BM25 | BM25 + đồ thị |
| --- | ---: | ---: |
| Có ít nhất một bài đúng trong top 8 ở câu cấu trúc có đáp án | 30/34 | 34/34 |
| Có đủ các nhóm bằng chứng cần thiết trong top 8 | 29/34 | 34/34 |
| Hai cạnh của đường đồng tác giả đều có bài hỗ trợ | 6/8 | 8/8 |
| Trả về rỗng ở ca không có trích dẫn trong tập | 0/4 | 4/4 |
| Tìm được bài tham chiếu ở câu mô tả nội dung | 4/6 | 4/6 |

Kết quả cấu trúc đo khả năng tìm bằng chứng khi thực thể đã được nhận diện, theo đáp án tính từ metadata. Tập nội dung nhỏ có một bài tham chiếu đã biết cho mỗi câu. Nó dùng để đo Hit@8, vì có thể còn công trình đúng khác. Hai cấu hình chưa cho thấy chênh lệch trên nhóm này.

[Kết quả truy xuất theo câu, phạm vi và thời gian](focus3155/retrieval.json)

## Trả lời bằng Qwen local

Giữ nguyên model, prompt, giới hạn và cách chấm giữa hai cấu hình. Chọn trước 18 câu gồm tác giả, cơ quan, topic, trích dẫn, đường hai hop, ca thiếu dữ liệu và câu hỏi mô tả nội dung. Chấm ID các bài được dẫn, đủ hỗ trợ cho từng đoạn đường và hành vi từ chối khi thiếu dữ liệu. Chấm riêng số bài được yêu cầu, vì model có thể nêu hai bài cùng đúng khi câu hỏi chỉ yêu cầu một.

| Model và nguồn đưa vào prompt | Đủ bằng chứng hoặc từ chối đúng | Đúng thêm số bài yêu cầu | Đủ nguồn hai hop | Thời gian model trung vị |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-7B + BM25 | 11/18 | 7/18 | 1/3 | 9,01 s |
| Qwen2.5-Coder-7B + BM25 và đồ thị | 15/18 | 8/18 | 3/3 | 5,16 s |
| Qwen3.5-4B + BM25 | 12/18 | 9/18 | 1/3 | 6,84 s |
| Qwen3.5-4B + BM25 và đồ thị | 14/18 | 7/18 | 1/3 | 5,20 s |

Đây là kết quả trên máy hiện tại sau lượt làm nóng. Ollama ghi Qwen3.5-4B chạy 100% GPU với context 4.096 token. Quy mô và chất lượng nguồn đưa vào prompt khác nhau giữa hai cấu hình. Với Qwen 7B ở nhánh đồ thị, cả ba câu hai hop dẫn đủ bài, nhưng chỉ hai câu nêu đúng tên người trung gian. Với 4B, hai câu từ chối dù đã được đưa đủ bài hỗ trợ. Giao diện nên lấy chính xác tên trung gian và đường đi từ đồ thị. Có thể áp dụng giới hạn số bài theo ý định câu hỏi sau khi kiểm danh sách ID.

Ví dụ ca Q31 đi từ Jian-Yun Nie qua Weizhi Ma đến Chenyang Wang. Cạnh thứ nhất có bằng chứng từ bài *Unifying Graph Convolution and Contrastive Learning in Collaborative Filtering*. Cạnh thứ hai có bằng chứng từ bài *Towards Representation Alignment and Uniformity in Collaborative Filtering*. Hai byline được đối chiếu trong tập. [Bài hỗ trợ cạnh thứ nhất](https://arxiv.org/abs/2406.13996) · [Bài hỗ trợ cạnh thứ hai](https://arxiv.org/abs/2206.12811)

Kiểm lại đúng ba ca hai hop của 4B, giữ nguyên tập bài đưa vào prompt và thêm đường đi đã xác định gồm tác giả trung gian, loại cạnh và Paper ID hỗ trợ từng cạnh. Kết quả nêu đúng người trung gian và trích đủ hai cạnh tăng từ **1/3 lên 3/3**. Đây là thử nghiệm sửa lỗi trên chính ba ca đã quan sát, cần lặp trên mẫu mới trước khi ước lượng độ chính xác khi triển khai. [Kết quả với đường đi có cấu trúc](focus3155/qwen_verified_path.json)

[Kết quả Qwen 7B từng câu](focus3155/qwen_qwen2.5-coder_7b.json) · [Kết quả Qwen 4B từng câu](focus3155/qwen_qwen3.5_4b.json) · [Chấm hai mức](focus3155/qwen_score_comparison.json)

## Tính thế giới nhỏ

Đo trên thành phần đồng tác giả lớn nhất. Dùng đồ thị đơn vô hướng và độ dài cạnh 1. Tính khoảng cách chính xác cho mọi cặp trong thành phần này. So sánh với 12 đồ thị kết nối hoán đổi cạnh giữ nguyên bậc từng nút, mỗi đồ thị có 102.095 lần thử hoán đổi và đo đường đi trên 1.200 điểm xuất phát lấy mẫu.

| Đại lượng | Quan sát | Đối chứng giữ bậc |
| --- | ---: | ---: |
| Hệ số phân cụm trung bình C | 0,8741 | 0,00608 |
| Khoảng cách ngắn nhất trung bình L | 6,5133 | 3,6955 |
| Tỷ số C/C đối chứng | 143,87 | |
| Tỷ số L/L đối chứng | 1,76 | |
| σ = (C/C đối chứng) / (L/L đối chứng) | **81,63** | |

Theo tiêu chí σ, thành phần liên thông lớn nhất có dấu hiệu thế giới nhỏ **so với đối chứng bảo toàn bậc**. Khoảng cách trung bình vẫn dài gấp 1,76 lần đối chứng. Thành phần này chứa khoảng 39,0% tác giả có cạnh. Trên toàn mạng nhiều thành phần, khoảng 15,23% cặp tác giả có đường đi, nên kết luận về khoảng cách 6,51 hop chỉ áp dụng cho thành phần lớn nhất.

Kiểm thêm tám đối chứng tái gán tác giả vào bài, giữ số lần tham gia của mỗi người và kích thước từng nhóm viết bài. Phép chiếu sau ngẫu nhiên hóa đã có C trung bình **0,8248** và L trung bình **3,9042** trên thành phần lớn nhất của mỗi mẫu. Kết quả cho thấy phần lớn phân cụm cao có thể đến từ cấu trúc nhóm viết bài. Kiểm này mang tính độ nhạy, vì phép chiếu sau hoán đổi có bậc và kích thước thành phần lớn nhất khác nhau. Cách viết phù hợp trong báo cáo là **“thành phần lớn nhất có đặc trưng thế giới nhỏ theo đối chứng giữ bậc, với phân cụm chịu ảnh hưởng mạnh của phép chiếu đồng tác giả.”**

[Số đo và 12 mẫu giữ bậc](focus3155/small_world.json) · [Tám mẫu giữ kích thước nhóm](focus3155/team_null.json) · [Watts và Strogatz](https://www.nature.com/articles/30918) · [Chỉ số σ của Humphries và Gurney](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0002051)

## Chạy lại

Từ thư mục gốc của dự án, có thể tái tạo tập và đánh giá bằng các lệnh sau. Lượt Qwen yêu cầu Ollama cục bộ có model `qwen3.5:4b`. Tập phân tích dùng lại snapshot theo đường dẫn trong manifest.

```bash
.venv/bin/python BTL-V2/scripts/focus3155.py build
.venv/bin/python BTL-V2/scripts/focus3155.py small-world
.venv/bin/python BTL-V2/scripts/focus3155.py team-null
.venv/bin/python BTL-V2/scripts/focus3155.py retrieval
.venv/bin/python BTL-V2/scripts/focus3155.py qwen
.venv/bin/python BTL-V2/scripts/focus3155.py score-qwen
.venv/bin/python BTL-V2/scripts/focus3155.py qwen-path
```
