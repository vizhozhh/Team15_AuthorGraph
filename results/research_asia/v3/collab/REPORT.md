# Kết quả thực nghiệm bổ sung

Báo cáo sinh từ CSV trong repository; mọi chỉ số chỉ có ý nghĩa trong mẫu được tuyển chọn.

## Đồ thị và nguồn văn bản

- Nút: 16372; cạnh trong KG phục vụ truy xuất: 111061.
- Phân bố nút: {'Author': 9018, 'Organization': 1195, 'Paper': 2047, 'Topic': 113, 'Method': 1489, 'Task': 1441, 'Dataset': 52, 'Community': 1017}.
- Độ phủ trích xuất: {'scientific_rules': 2047, 'with_abstract': 2046, 'with_fulltext': 0, 'with_entities': 2003, 'internal_paper_citations': 1191}.
- 14 bảng cạnh xã hội gốc được giữ trong edges/. KG truy xuất bổ sung Paper và các thực thể văn bản; không sao chép các quan hệ đồng cơ quan dày đặc vào ngữ cảnh RAG.
- Chỉ văn bản thực sự có trong fields mới được dùng; không suy ra abstract từ has_html=True.

## Thế giới nhỏ

- Số tác giả: 9018; cạnh đồng tác giả: 35745; thành phần: 982.
- LCC: 4366 tác giả; tỷ lệ 0.4841.
- ASPL toàn mạng: không có giá trị hữu hạn do không liên thông. Khi không liên thông, khoảng cách giữa các thành phần là vô hạn nên không thể gọi ASPL của LCC là ASPL toàn mạng.
- Trung bình cặp đạt tới: 6.2877; tỷ lệ cặp đạt tới: 0.2349.
- LCC ASPL: 6.2992; phương pháp: exact.
- C=0.8853; C_random=0.0067; L_random=3.6629; sigma≈76.6092.
- Diễn giải: evidence_on_lcc; chỉ áp dụng trên LCC, baseline hoán đổi cạnh hữu hạn.

- Tiêu chí: sigma > 1 on LCC; finite-rewiring estimate, not a global connectivity claim or statistical proof. Bỏ ngưỡng L/L_random<=1.5 không có căn cứ; giữ kết quả và tiêu chí cũ trong before_improvements/.
- Nguồn định nghĩa sigma: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.smallworld.sigma.html . Đây là bộ ước lượng tùy biến dùng average clustering và hoán đổi cạnh bảo toàn bậc, không phải lời gọi nx.sigma mặc định.

## Xếp hạng, cộng đồng, hạt nhân

- PageRank có trọng số, alpha=0.85: hai projection riêng COAUTHOR_WITH vô hướng và CITES có hướng.
- Louvain: 1017 cộng đồng; modularity=0.9546.
- Hạt nhân: tập nút đạt core number cao nhất trong từng cộng đồng; ưu tiên PageRank trích dẫn khi hiển thị.
- Danh sách đầy đủ: author_metrics.csv, communities.json. Cộng đồng thuật toán không đồng nghĩa một phòng thí nghiệm đã xác nhận.

## Xu hướng nghiên cứu

- Giai đoạn gần: [2024, 2025]; giai đoạn đối chiếu: [2022, 2023].
- Tỷ trọng = số bài có chủ đề / tổng số bài của cùng cửa sổ năm; mỗi bài chỉ được đếm một lần mỗi chủ đề.
- Chủ đề mới có baseline=0 được ghi emerging, không chia cho 0 hoặc gán tốc độ tăng vô hạn.
- Năm cuối có thể chưa trọn vẹn và tập tuyển chọn theo Tier gây thiên lệch; không suy rộng thành xu hướng toàn ngành.

| Chủ đề | Bài gần đây | Bài đối chiếu | Δ tỷ trọng | Trạng thái |
|---|---:|---:|---:|---|
| data science | 38 | 13 | 0.0271 | rising |
| time series | 34 | 16 | 0.0136 | rising |
| graph learning | 10 | 2 | 0.0106 | rising |
| online advertising | 3 | 0 | 0.0046 | emerging |
| automated data science | 3 | 0 | 0.0046 | emerging |
| data mining | 17 | 9 | 0.0044 | rising |
| explainable AI | 2 | 0 | 0.0031 | insufficient_data |
| direct counterfactual marketing | 1 | 0 | 0.0015 | insufficient_data |
| benchmarking data science | 1 | 0 | 0.0015 | insufficient_data |
| graph computing | 1 | 0 | 0.0015 | insufficient_data |

## Chất lượng và GraphRAG

- Kiểm tra cấu trúc: True; lỗi: {}.
- Kiểm tra bằng chứng/offset chỉ xác nhận truy vết; precision/recall/F1 ngữ nghĩa cần gold độc lập.
- evaluation/paper_sample.jsonl: 120 bài phân tầng năm độc lập với dự đoán, gồm cả bài không có thực thể. Gold template cũ theo cạnh chỉ dành kiểm tra precision có điều kiện, không dùng làm mẫu recall toàn corpus.
- Giao diện gán nhãn lưu hai người riêng, hash văn bản và bước phân xử. Nhãn AI hỗ trợ không được tự chuyển thành human gold.
- Retrieval thường dùng mẫu paper/author/org/community; câu hỏi rõ về đường kết nối dùng bounded typed BFS 1–6 hop. Đường liên hệ cấu trúc không chứng minh quan hệ nhân quả hay suy diễn logic tổng quát. Tổ chức trong đường đi cùng bài phải có evidence paper tương ứng, tránh gán nhầm nơi làm việc qua thời gian.
- Câu hỏi tìm bài theo mô tả nội dung dùng weighted RRF (0.8 text BM25 + 0.2 concept-enriched BM25, hằng số 60); các khái niệm là gợi ý mềm. Ràng buộc tác giả/tổ chức và yêu cầu kết hợp rõ vẫn dùng giao tập. Số ứng viên từ khóa không phải tổng số bài đúng với mô tả.
- SLM: OpenRouter API, mặc định liquid/lfm-3-1.7b:free (1.73B tổng tham số theo model card). Chỉ các model miễn phí đã xác minh ≤9B được chấp nhận, không tự đổi sang bản trả phí.
- SLM chọn và sắp xếp fact ID đã truy xuất; câu, số liệu và source/path ID được hiển thị từ đồ thị. ID không hợp lệ bị loại. Vẫn cần đánh giá đúng ngữ nghĩa của dữ liệu và chất lượng chọn fact.
- Nếu chưa có key/API lỗi: ứng dụng báo retrieval_only, không giả lập câu trả lời từ SLM.
