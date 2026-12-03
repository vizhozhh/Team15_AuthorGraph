# Báo cáo thực nghiệm đồ thị nghiên cứu châu Á v2

Bản v2 sửa hai bản ghi cơ quan trên bài DeepInf, xây lại hai phép chiếu mạng, kiểm tra câu hỏi hợp tác quốc tế theo đúng tác giả và bài dẫn chứng, rồi đánh giá khả năng mở rộng độ phủ trích xuất. Phạm vi gồm 2.047 bài arXiv có ít nhất một cơ quan ở châu Á. Tất cả kết quả mô tả mẫu đã thu thập.

## 1. Dữ liệu và kiểm chứng cơ quan

Từ bài DeepInf `1807.05560`, bản v2 gắn **Jie Tang** với Tsinghua University (`CN`) và **Jian Tang** với HEC Montréal và Mila (`CA`). Bản hiệu chỉnh khớp theo `paper_id`, `author_id` và tên in trên bài. Script kiểm tra danh sách ROR trước khi áp dụng và ghi nguồn vào manifest. Phạm vi hiệu chỉnh hiện có hai bản ghi trên bài này. [Poster KDD của nhóm tác giả](https://keg.cs.tsinghua.edu.cn/jietang/publications/kdd18_poster-jiezhong-DeepInf.pdf#page=1) · [Manifest](scope_manifest.json)

- Danh sách vùng dùng 50 mã từ bảng UN M49 và thêm `TW` theo quy ước của dự án. Có 31 bài đủ điều kiện chỉ nhờ `TW`. [Bảng UN M49](https://unstats.un.org/unsd/methodology/m49/overview/)
- **782 bài** có ít nhất một cơ quan ngoài châu Á. Có **779 bài** với hai tác giả khác nhau trên cùng bài, một người có cơ quan ở châu Á và người kia có cơ quan ở ngoài châu Á. Phân loại căn cứ vào cơ quan trên bài. [Dữ liệu địa lý](paper_author_geo.csv)
- Dữ liệu đầu vào có 3.201 dòng tác giả–bài thiếu quốc gia ROR và 372 bài thiếu thông tin này ở mọi tác giả. Trong tập vùng có 2.046 bản tóm tắt.

## 2. Phân tích mạng xã hội

| Chỉ số | Nội vùng `internal` | Ngữ cảnh hợp tác `collab` |
| --- | ---: | ---: |
| Bài / tác giả | 2.047 / 6.643 | 2.047 / 9.018 |
| Cạnh đồng tác giả | 21.655 | 35.745 |
| Cặp trích dẫn giữa tác giả | 32.259 | 48.802 |
| Tác giả cô lập | 209 | 300 |
| Thành phần liên thông | 860 | 982 |
| Thành phần lớn nhất | 2.989 (44,99%) | 4.366 (48,41%) |
| Cặp có đường đi | 20,31% | 23,49% |
| Khoảng cách TB giữa các cặp có đường đi | 7,3738 | 6,2877 |
| Khoảng cách TB trên thành phần lớn nhất | 7,3924 | 6,2992 |
| Sigma trên thành phần lớn nhất | 61,72 | 76,61 |
| Số cộng đồng Louvain | 893 | 1.017 |
| Modularity | 0,9617 | 0,9546 |

Tác giả cô lập được giữ. Hai mạng rời rạc nên báo khoảng cách có điều kiện và khoảng cách của thành phần lớn nhất. Để kiểm tra thế giới nhỏ, so hệ số gom cụm và khoảng cách trên thành phần lớn nhất với năm mạng tham chiếu liên thông bảo toàn bậc. Chênh lệch giữa hai phép chiếu mô tả thay đổi khi giữ thêm ngữ cảnh hợp tác, còn đóng góp riêng của từng nhóm đồng tác giả cần thí nghiệm trên cùng tập nút. [Thống kê nội vùng](internal/network_analysis.json) · [Thống kê ngữ cảnh hợp tác](collab/network_analysis.json) · [Công thức sigma](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.smallworld.sigma.html)

| Hạng PageRank đồng tác giả nội vùng | Tác giả | Điểm |
| ---: | --- | ---: |
| 1 | Jie Tang | 0,001356 |
| 2 | Xiangyu Zhao | 0,001181 |
| 3 | Bo Zheng | 0,001099 |
| 4 | Hao Liu | 0,001089 |
| 5 | Hui Xiong | 0,001016 |

Ba cộng đồng nội vùng lớn nhất có **278**, **262** và **161** tác giả. Lõi k-core lần lượt là **15**, **13** và **12**, tương ứng **16**, **14** và **23** thành viên hạt nhân. Hạt nhân được tính trong đồ thị con của từng cộng đồng. [Xếp hạng](internal/author_metrics.csv) · [Thành viên hạt nhân](internal/community_core_members.csv)

## 3. Đánh giá làm giàu văn bản

Giữ nguyên 120 văn bản mẫu và tham chiếu AI của v1. Hash mẫu v2 khớp từng byte với v1. Chọn `rules + context-tasks-v1` dựa trên F1 quan hệ của 36 bài tune, sau đó chấm snapshot đã khóa trên 84 bài test cố định. Đây là bài kiểm tra hồi quy với bộ tham chiếu v1. [Kết quả chọn cấu hình](labels/selection_tune.json) · [Kết quả test](labels/evaluation_test.json)

| Tập | Chỉ số | v1 | v2 |
| --- | --- | ---: | ---: |
| Tune, 36 bài | F1 thực thể | 0,3599 | 0,3885 |
| Tune, 36 bài | F1 quan hệ | 0,2561 | 0,3057 |
| Test, 84 bài | F1 thực thể | 0,3834 | 0,4100 |
| Test, 84 bài | F1 quan hệ | 0,2254 | 0,2678 |
| Test, 84 bài | Recall thực thể | 28,96% | 33,86% |
| Test, 84 bài | Recall quan hệ | 17,03% | 22,11% |
| Test, 84 bài | `ADDRESSES` đúng | 9 / 92 | 35 / 92 |
| Test, 84 bài | Precision `ADDRESSES` | 69,23% | 40,70% |

Bổ sung quy tắc theo ngữ cảnh tăng độ phủ tác vụ có bằng chứng nhưng làm tăng `ADDRESSES` sai từ **4 lên 51** theo tham chiếu. Đối chiếu chuẩn ngữ nghĩa vẫn cần người đọc phân xử. KG có **16.199 nút**, **108.461 cạnh** và **7.170 cạnh trích từ văn bản**. Kiểm tra ID dẫn chứng và vị trí trích dẫn đạt. [Kiểm tra cấu trúc](collab/quality_report.json)

## 4. API miễn phí và đồ thị tri thức

Mô hình được thử qua OpenRouter là `liquid/lfm-3-1.7b:free`, **1,73 tỷ tham số**. Chọn phiên bản miễn phí và giới hạn giá đầu vào, đầu ra ở 0 USD. Với GraphRAG, mô hình chọn dữ kiện đã truy xuất. Số liệu, tên tác giả, quan hệ và trích dẫn lấy từ đồ thị. Lượt chạy DeepInf hoàn tất ở chế độ **`openrouter_slm`**, có nguồn **`[S1]`**, đường dẫn **`P1`** và chi phí **0 USD**. [Bằng chứng lần chạy](api/graphrag_deepinf.json) · [Trang OpenRouter](https://openrouter.ai/liquid/lfm-3-1.7b%3Afree) · [Thông số từ Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B)

Thí nghiệm trích xuất API gửi tiêu đề và tóm tắt của tập tune đã khóa. Chấm API và quy tắc trên cùng các bài có kết quả hợp lệ, dùng một tham chiếu và cùng chuẩn hóa tên. [Đối chiếu API và quy tắc](api/quality_matched_tune.json) · [Log đợt chạy cuối](api/api_tune_batch_report.json)

| Phương án trên cùng 19 bài tune API hoàn thành | F1 thực thể | F1 quan hệ | Recall quan hệ |
| --- | ---: | ---: | ---: |
| Quy tắc + nhận diện Task theo ngữ cảnh | **0,3860** | **0,3158** | 25,00% |
| API | 0,1959 | 0,1237 | 11,11% |
| Ghép API với quy tắc và nhận diện Task theo ngữ cảnh | 0,3745 | 0,2789 | **32,41%** |

Ba đợt xử lý thành công **19/36 bài** với chi phí ghi nhận **0 USD**. Hai đợt gặp HTTP 429, một đợt chạm giới hạn thời gian và lần thử đầu có một phản hồi bị cắt. Giữ lại kết quả hoàn chỉnh trong cache. Trên nhóm 19 bài đã xử lý, ghép API tăng recall quan hệ thêm **7,41 điểm phần trăm**, nhưng precision giảm từ **42,86%** xuống **24,48%**. KG v2 dùng quy tắc chọn trên 36 bài tune. Tích hợp API được kiểm chứng ở bước tổng hợp GraphRAG và thí nghiệm trích xuất riêng.

## 5. Kiểm tra ứng dụng và trực quan

- Câu hỏi về hợp tác quốc tế yêu cầu hai tác giả khác nhau, có cơ quan đã xác định ở hai phía và cùng ký tên trên một bài. Cả bốn cạnh hiển thị đều dẫn tới cùng bài. Câu hỏi DeepInf cho đường **Tsinghua ← Jie Tang → DeepInf ← Jian Tang → Mila**. Cụm “graph neural network” hiển thị kèm nhãn `MENTIONS` và trích đoạn của bài. Thử giảm giới hạn xuống ba hop, hệ thống trả thiếu bằng chứng. [Ca kiểm chứng](qa_validation.json)
- Truy vấn xu hướng tiếng Việt trả đúng hai cửa sổ **2022–2023 (411 bài)** và **2024–2025 (647 bài)**. Các ca kiểm tra cho đến 2025 giữ đúng giới hạn năm trên bài dẫn chứng của từng cạnh. Ca Tsinghua và Bioinformatics năm 2025 trả thiếu bằng chứng.
- Streamlit mặc định chọn giai đoạn **2015–2025** và **PageRank đồng tác giả** cho snapshot châu Á. App hiển thị hình đường đi và bảng dẫn chứng theo từng cạnh, với thông báo thiếu bằng chứng cho câu hỏi chưa có dữ liệu. Mục cộng đồng lấy *time series* làm ví dụ vì có năm nhóm đạt ngưỡng ít nhất ba bài trong cửa sổ 2024–2025. Chủ đề *data science* dẫn đầu về tăng tỷ trọng và đạt 43 bài trong kỳ sau. Các bài phân tán giữa các nhóm nên chưa có nhánh đạt ngưỡng này.

![Đường dẫn bốn bước của bài DeepInf](multihop_subgraph_asia.png)

![Xu hướng và cộng đồng trong hai cửa sổ đủ năm](collab/research_overview.png)

## 6. Chạy lại

Chạy từ gốc repo với Python của môi trường dự án. Dùng thư mục mới nếu dựng lại toàn bộ để giữ các snapshot đã chấm.

```bash
RUN=results/research_asia/v2
RESEARCH_OUTPUT="$RUN/collab" .venv/bin/python -m streamlit run app.py
```

```bash
RUN=results/research_asia/v2
.venv/bin/python -m research_graph --output "$RUN/collab" ask \
  "Jie Tang và Jian Tang có hợp tác quốc tế tại Tsinghua University về graph neural network không?" \
  --max-hops 4 --end-year 2025 --api
```

Khi dựng snapshot mới, chạy `scripts.prepare_asia_scope` để tạo CSV vùng, `research_graph analyse --exact-distances --random-graphs 5 --seed 42` cho hai nguồn, rồi `research_graph build --mode rules --task-context --skip-analysis --end-year 2025` cho `collab`. Dùng `--root` trỏ tới `source/internal` hoặc `source/collab` và `--output` tới thư mục kết quả tương ứng. Chạy `research_graph overview --figure` để cập nhật biểu đồ tổng quan.

```bash
RUN=results/research_asia/v2
.venv/bin/python -m scripts.evaluate_asia_api \
  --sample "$RUN/labels/evaluation/paper_sample.jsonl" \
  --reference results/research_asia/v1/labels/evaluation/antigravity/reference_antigravity.jsonl \
  --cache "$RUN/api/extraction_cache" --output "$RUN/api/quality_matched_tune.json"
```

## 7. Dữ liệu trên Neo4j

Snapshot được nạp vào database `neo4j` với `kgScope = 'asia-v2'`. Sau khi đồng bộ lần hai, số lượng vẫn khớp snapshot với **16.199 nút và 108.461 cạnh**. Hai đường DeepInf nối Tsinghua University qua Jie Tang và Jian Tang đến HEC Montréal hoặc Mila. Số lượng đồ thị tổng thể trước và sau khi nạp khớp nhau. Dùng nhãn `ScopedResearchEntity`, các nhãn vai trò như `ScopedAuthor` và loại quan hệ có tiền tố `SCOPED_` để truy vấn theo phạm vi. [Kết quả đồng bộ](collab/neo4j_sync_result.json) · [Kiểm chứng trên Neo4j](collab/neo4j_validation.json)

```bash
.venv/bin/python -m research_graph --output results/research_asia/v2/collab sync-neo4j --scope asia-v2
```

Truy vấn đường bằng chứng DeepInf trong Neo4j Browser.

```cypher
MATCH p = (o:ScopedOrganization {kgScope: 'asia-v2', country: 'CN'})
  <-[:SCOPED_AFFILIATED_WITH]-(a:ScopedAuthor {kgScope: 'asia-v2', kgId: 'author:9f6f9a83d8197072'})
  -[:SCOPED_AUTHORED]->(b:ScopedPaper {kgScope: 'asia-v2', kgId: 'paper:1807.05560'})
  <-[:SCOPED_AUTHORED]-(c:ScopedAuthor {kgScope: 'asia-v2', kgId: 'author:e71fe2dbca06c5cb'})
  -[:SCOPED_AFFILIATED_WITH]->(q:ScopedOrganization {kgScope: 'asia-v2', country: 'CA'})
WHERE all(r IN relationships(p) WHERE r.kgScope = 'asia-v2' AND '1807.05560' IN r.paper_ids)
RETURN p;
```
