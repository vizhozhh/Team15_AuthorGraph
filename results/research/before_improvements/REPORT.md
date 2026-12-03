# Kết quả thực nghiệm bổ sung

Báo cáo sinh từ CSV trong repository; mọi chỉ số chỉ có ý nghĩa trong mẫu được tuyển chọn.

## Đồ thị và nguồn văn bản

- Nút: 28114; cạnh trong KG phục vụ truy xuất: 183228.
- Phân bố nút: {'Author': 18614, 'Organization': 2165, 'Paper': 5000, 'Topic': 25, 'Task': 10, 'Method': 12, 'Dataset': 6, 'Community': 2282}.
- Độ phủ trích xuất: {'dictionary_baseline': 4995, 'with_abstract': 4999, 'with_fulltext': 0, 'with_entities': 4024, 'openrouter_slm': 5, 'internal_paper_citations': 3449}.
- 14 bảng cạnh xã hội gốc được giữ trong edges/. KG truy xuất bổ sung Paper và các thực thể văn bản; không sao chép các quan hệ đồng cơ quan dày đặc vào ngữ cảnh RAG.
- Chỉ văn bản thực sự có trong fields mới được dùng; không suy ra abstract từ has_html=True.

## Thế giới nhỏ

- Số tác giả: 18614; cạnh đồng tác giả: 67930; thành phần: 2234.
- LCC: 7637 tác giả; tỷ lệ 0.4103.
- ASPL toàn mạng: chưa đo / không xác định. Khi không liên thông, khoảng cách giữa các thành phần là vô hạn nên không thể gọi ASPL của LCC là ASPL toàn mạng.
- Trung bình cặp đạt tới: 6.8387; tỷ lệ cặp đạt tới: 0.1686.
- LCC ASPL: 6.8487; phương pháp: exact.
- C=0.8757; C_random=0.0038; L_random=3.9357; sigma≈133.6868.
- Diễn giải: inconclusive; chỉ áp dụng trên LCC, baseline hoán đổi cạnh hữu hạn.

## Xếp hạng, cộng đồng, hạt nhân

- PageRank có trọng số, alpha=0.85: hai projection riêng COAUTHOR_WITH vô hướng và CITES có hướng.
- Louvain: 2282 cộng đồng; modularity=0.9660.
- Hạt nhân: tập nút đạt core number cao nhất trong từng cộng đồng; ưu tiên PageRank trích dẫn khi hiển thị.
- Danh sách đầy đủ: author_metrics.csv, communities.json. Cộng đồng thuật toán không đồng nghĩa một phòng thí nghiệm đã xác nhận.

## Xu hướng nghiên cứu

- Giai đoạn gần: [2025, 2026]; giai đoạn đối chiếu: [2023, 2024].
- Tỷ trọng = số bài có chủ đề / tổng số bài của cùng cửa sổ năm; mỗi bài chỉ được đếm một lần mỗi chủ đề.
- Chủ đề mới có baseline=0 được ghi emerging, không chia cho 0 hoặc gán tốc độ tăng vô hạn.
- Năm cuối có thể chưa trọn vẹn và tập tuyển chọn theo Tier gây thiên lệch; không suy rộng thành xu hướng toàn ngành.

| Chủ đề | Bài gần đây | Bài đối chiếu | Δ tỷ trọng | Trạng thái |
|---|---:|---:|---:|---|
| large language models | 364 | 158 | 0.1584 | rising |
| retrieval augmented generation | 54 | 11 | 0.0338 | rising |
| explainable AI | 78 | 50 | 0.0206 | rising |
| transformer | 103 | 74 | 0.0206 | rising |
| time series | 100 | 72 | 0.0198 | rising |
| reinforcement learning | 53 | 34 | 0.0140 | rising |
| random forest | 12 | 4 | 0.0062 | rising |
| causal inference | 16 | 8 | 0.0061 | rising |
| data mining | 97 | 87 | 0.0050 | rising |
| question answering | 14 | 11 | 0.0020 | rising |

## Chất lượng và GraphRAG

- Kiểm tra cấu trúc: True; lỗi: {}.
- Kiểm tra bằng chứng/offset chỉ xác nhận truy vết; precision/recall/F1 ngữ nghĩa cần gold độc lập.
- Đã tạo annotation_sample.csv và gold_template.jsonl. Không báo điểm chính xác khi chưa gán nhãn.
- Retrieval: BM25 + liên kết thực thể + đường đi có kiểu 1–6 hop. Tổ chức trong đường đi cùng bài phải có evidence paper tương ứng, tránh gán nhầm nơi làm việc qua thời gian.
- SLM: OpenRouter API, mặc định liquid/lfm-3-1.7b:free (1.73B tổng tham số theo model card). Chỉ các model miễn phí đã xác minh ≤9B được chấp nhận, không tự đổi sang bản trả phí.
- SLM chọn và sắp xếp fact ID đã truy xuất; câu, số liệu và source/path ID được hiển thị từ đồ thị. ID không hợp lệ bị loại. Vẫn cần đánh giá đúng ngữ nghĩa của dữ liệu và chất lượng chọn fact.
- Nếu chưa có key/API lỗi: ứng dụng báo retrieval_only, không giả lập câu trả lời từ SLM.
