# Kết quả thực nghiệm bổ sung

Báo cáo sinh từ CSV trong repository; mọi chỉ số chỉ có ý nghĩa trong mẫu được tuyển chọn.

## Đồ thị và nguồn văn bản

- Nút: 29935; cạnh trong KG phục vụ truy xuất: 194557.
- Phân bố nút: {'Author': 18614, 'Organization': 2165, 'Paper': 5000, 'Topic': 84, 'Method': 1704, 'Task': 37, 'Dataset': 49, 'Community': 2282}.
- Độ phủ trích xuất: {'openrouter_slm': 31, 'with_abstract': 4999, 'with_fulltext': 0, 'with_entities': 4506, 'api_cache_miss': 4969, 'scientific_rules': 4969, 'internal_paper_citations': 3449}.
- 14 bảng cạnh xã hội gốc được giữ trong edges/. KG truy xuất bổ sung Paper và các thực thể văn bản; không sao chép các quan hệ đồng cơ quan dày đặc vào ngữ cảnh RAG.
- Chỉ văn bản thực sự có trong fields mới được dùng; không suy ra abstract từ has_html=True.

## Thế giới nhỏ

- Số tác giả: 18614; cạnh đồng tác giả: 67930; thành phần: 2234.
- LCC: 7637 tác giả; tỷ lệ 0.4103.
- ASPL toàn mạng: không có giá trị hữu hạn do không liên thông. Khi không liên thông, khoảng cách giữa các thành phần là vô hạn nên không thể gọi ASPL của LCC là ASPL toàn mạng.
- Trung bình cặp đạt tới: 6.8387; tỷ lệ cặp đạt tới: 0.1686.
- LCC ASPL: 6.8487; phương pháp: exact.
- C=0.8757; C_random=0.0038; L_random=3.9316; sigma≈132.4291.
- Diễn giải: evidence_on_lcc; chỉ áp dụng trên LCC, baseline hoán đổi cạnh hữu hạn.

- Tiêu chí: sigma > 1 on LCC; finite-rewiring estimate, not a global connectivity claim or statistical proof. Bỏ ngưỡng L/L_random<=1.5 không có căn cứ; giữ kết quả và tiêu chí cũ trong before_improvements/.
- Nguồn định nghĩa sigma: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.smallworld.sigma.html . Đây là bộ ước lượng tùy biến dùng average clustering và hoán đổi cạnh bảo toàn bậc, không phải lời gọi nx.sigma mặc định.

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
| large language models | 328 | 142 | 0.1431 | rising |
| retrieval augmented generation | 48 | 10 | 0.0299 | rising |
| time series | 95 | 69 | 0.0184 | rising |
| explainable AI | 60 | 47 | 0.0088 | rising |
| causal inference | 15 | 7 | 0.0061 | rising |
| data mining | 92 | 82 | 0.0052 | rising |
| reinforcement learning | 36 | 30 | 0.0038 | rising |
| social networks | 21 | 18 | 0.0018 | rising |
| data science | 116 | 110 | 0.0011 | rising |
| cloud device collaboration | 1 | 0 | 0.0008 | insufficient_data |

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

## Độ nhạy thế giới nhỏ

| Hoán đổi/cạnh | Số mạng tham chiếu | Sigma ước lượng | L_random |
|---:|---:|---:|---:|
| 2 | 5 | 133.8476 | 3.9342 |
| 10 | 5 | 132.7131 | 3.9316 |
| 30 | 5 | 134.4205 | 3.9282 |

Khoảng cách mạng tham chiếu dùng lấy mẫu nguồn; CI theo nguồn không phải CI của sigma. Khảo sát hữu hạn không bảo đảm quá trình hoán đổi đã hội tụ.

## Độ ổn định cộng đồng

| Resolution | Seed | Số cộng đồng | ARI trên LCC | Modularity LCC |
|---:|---:|---:|---:|---:|
| 0.75 | 42 | 2275 | 0.7953 | 0.9191 |
| 0.75 | 43 | 2273 | 0.7372 | 0.9179 |
| 0.75 | 44 | 2274 | 0.6735 | 0.9181 |
| 1.0 | 42 | 2282 | 1.0000 | 0.9218 |
| 1.0 | 43 | 2280 | 0.7332 | 0.9226 |
| 1.0 | 44 | 2280 | 0.7277 | 0.9217 |
| 1.25 | 42 | 2286 | 0.8609 | 0.9228 |
| 1.25 | 43 | 2287 | 0.7166 | 0.9234 |
| 1.25 | 44 | 2284 | 0.6795 | 0.9235 |

ARI đo độ ổn định cấu trúc, không phải độ chính xác ngữ nghĩa. community_core_members.csv xuất toàn bộ core/hạt nhân; community_topic_years.csv mô tả hoạt động theo năm của phân hoạch cố định toàn giai đoạn, không tái dựng cộng đồng lịch sử.
Rà soát danh tính: 991 nhóm trùng tên, 2524 cặp ứng viên; giữ nguyên ID đến khi có bằng chứng đủ mạnh, không tự gộp theo tên.

## Thí nghiệm API

- Mục tiêu: 100 bài; trạng thái thực tế: {'success': 31, 'failed': 8}.
- Dừng do: three_consecutive_failures; còn chưa xử lý: 61; chi phí đo: 0.0 USD.
- Phản hồi bị cắt hoặc JSON lỗi không được đưa vào đồ thị. Build cached-api chỉ đọc cache hợp lệ; bài chưa có cache dùng scientific_rules có ghi nguồn.

## Phân tích lỗi phát triển, chưa phải đánh giá gold độc lập

11 bài tune do AI hỗ trợ đọc, 65 khái niệm tham chiếu. Đã dùng để phân tích và điều chỉnh hệ thống; điểm không phản ánh chất lượng trên test hay toàn bộ corpus. Cùng một evaluator/canonicalizer cho mọi phương án.

| Phương án | Entity precision | Entity recall | Entity F1 | Relation F1 | Bài có cạnh SLM |
|---|---:|---:|---:|---:|---:|
| current_hybrid | 0.9250 | 0.5692 | 0.7048 | 0.5143 | 0 |
| before_pipeline | 0.9231 | 0.1846 | 0.3077 | 0.2564 | 0 |
| dictionary_current | 0.9143 | 0.4923 | 0.6400 | 0.3600 | 0 |
| scientific_rules | 0.9250 | 0.5692 | 0.7048 | 0.5143 | 0 |

Bảng chi tiết từng loại và từng bài: development_comparison.json. Điểm human precision/recall/F1 vẫn pending đến khi có nhãn độc lập.

## Benchmark truy xuất

30 câu metadata có tập liên quan đầy đủ từ CSV gốc, 4 câu không có bằng chứng, 6 câu đường liên hệ 4–6 hop. Đây là bộ chẩn đoán phát triển theo mẫu câu, không phải bộ QA ngữ nghĩa do người gán nhãn độc lập.

| Phương án | Hit@8 | MRR@8 | Recall@8 | Precision trên tài liệu trả về |
|---|---:|---:|---:|---:|
| text_bm25 | 0.0333 | 0.0333 | 0.0333 | 0.0042 |
| metadata_bm25 | 1.0000 | 0.9222 | 1.0000 | 0.1792 |
| graph_rag | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Đường đi tìm đúng: 6/6. Đây là kiểm tra khả năng duyệt đồ thị, không phải bằng chứng vượt trội về sinh câu trả lời.

Metadata BM25 được bổ sung cùng tên tác giả/tổ chức; các phương án dùng chung corpus, alias, bộ lọc năm và k.

12 câu diễn đạt nội dung dựa trên tập tune có nhãn liên quan chưa đầy đủ; chỉ báo Hit/MRR, không tính precision/recall từ nhãn thiếu.

| Phương án | Semantic development Hit@8 | MRR@8 |
|---|---:|---:|
| text_bm25 | 1.0000 | 0.8500 |
| metadata_bm25 | 1.0000 | 0.8500 |
| graph_rag | 1.0000 | 0.8500 |

Chưa có điểm độ đúng/đầy đủ của câu trả lời cuối từ người đánh giá. Chi tiết truy xuất: rag_benchmark.json.

## Đồng bộ cơ sở dữ liệu

- 14 loại quan hệ xã hội gốc khớp CSV: True.
- Node đang hoạt động: 29935; cạnh đang hoạt động (gồm toàn bộ 14 loại gốc): 1970700.
- Chế độ: reversible_merge_and_soft_retirement; node/cạnh bị xóa: 0.
- Bản ghi dẫn xuất cũ được giữ với kgActive=false; truy vấn phiên bản hiện hành cần lọc cờ trên node và cạnh.

## Đối chiếu với nhãn tự động

Đã có nhãn cho 25/120 bài. Codex đọc một mẫu test gồm hai bài mỗi năm. Lượt gán nhãn qua OpenRouter đọc tiêu đề và tóm tắt từ cùng mẫu đóng băng. Hai nguồn chỉ nhận văn bản, không nhận dự đoán của đồ thị.

| Nguồn nhãn | Đồ thị | Bài test | F1 thực thể | F1 quan hệ |
|---|---|---:|---:|---:|
| Codex | KG hiện tại | 24 | 0.2488 | 0.1990 |
| Codex | KG trước cải tiến | 24 | 0.1946 | 0.1297 |
| OpenRouter | KG hiện tại | 3 | 0.0000 | 0.0000 |
| OpenRouter | KG trước cải tiến | 3 | 0.0000 | 0.0000 |

Chỉ số đối chiếu với nhãn AI đọc văn bản gốc. Đối sánh tên chuẩn hóa chính xác ở cấp bài, có thể tính khác biệt về cách đặt tên là lỗi.

OpenRouter đã lưu 4 bài và 18 nhãn. Trạng thái gặp giới hạn HTTP 429. Chi phí API ghi nhận trong lượt gần nhất là 0.0 USD.

## Tổng quan trực quan

8 chủ đề tăng được hiển thị, bao phủ 571/900 bài gần đây có chủ đề (63.4%).
Góc nhìn large language models hiển thị 16 nút và 15 cạnh dựa trên bằng chứng.
Các cộng đồng hiển thị có 57/328 bài khác nhau về chủ đề. Các thống kê mạng, truy xuất và suy luận vẫn dùng toàn bộ đồ thị.

![Xu hướng và cộng đồng nghiên cứu](research_overview.png)
