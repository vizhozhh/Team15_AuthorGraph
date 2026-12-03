# Báo cáo Thực nghiệm & Đánh giá Mạng Nghiên cứu Phạm vi Châu Á (Asia Scope)

Tài liệu này tổng hợp đầy đủ quy trình xây dựng phép chiếu mạng học thuật phạm vi châu Á, gán nhãn độc lập hai lượt (`asia-annotation-v1`), cải tiến bộ trích xuất thực thể/quan hệ, sửa lỗi truy vấn GraphRAG theo thời gian và xu hướng, cùng các kết quả kiểm chứng định lượng dưới thư mục `results/research_asia/v1/`.

---

## 1. Phạm vi Địa lý, Quy tắc UN M49 Châu Á & Kiểm tra Nhạy cảm (`TW`)

Bộ dữ liệu gốc gồm `5.000` bài báo (`24.822` dòng `authorships`), trong đó có `3.201` dòng `authorships` thiếu mã quốc gia và `372` bài báo hoàn toàn không có thông tin quốc gia cho bất kỳ tác giả nào. Để lọc phạm vi châu Á một cách minh bạch và tái lập được (`scripts/prepare_asia_scope.py`), hệ thống áp dụng danh sách mã quốc gia/vùng lãnh thổ châu Á theo chuẩn **UN M49** (49 mã ISO-2 thuộc Đông Á, Đông Nam Á, Nam Á, Trung Á và Tây Á, bao gồm `TW`).

| Chỉ số kiểm kê phạm vi (`scope_manifest.json` & `paper_author_geo.csv`) | Giá trị |
| :--- | ---: |
| Tổng số bài báo nguồn (`source_papers`) | 5.000 |
| Tổng số lượt tác giả nguồn (`source_authorships`) | 24.822 |
| Lượt tác giả thiếu mã quốc gia (`source_authorships_missing_country`) | 3.201 |
| Bài báo không rõ quốc gia ở mọi tác giả (`source_papers_no_known_country`) | 372 |
| Số bài báo có ít nhất 1 tác giả thuộc châu Á (đưa vào mẫu) | **2.047** |
| Số bài báo có tác giả tại Trung Quốc đại lục (`CN`) | 1.312 |
| Số bài báo có tác giả tại Đài Loan (`TW`) | 43 |
| **Bài chỉ đủ điều kiện châu Á nhờ `TW` (`asia_papers_eligible_only_via_tw`)** | **31** |
| Bài châu Á có đồng tác giả ngoài châu Á (`asia_papers_with_known_outside_affiliation`) | 782 |
| Bài có >50 tác giả bị loại khỏi phép chiếu cặp đồng tác giả | 1 |
| Bài có tóm tắt (`papers_with_abstract`) | 2.046 |
| Cạnh trích dẫn nội bộ giữa các bài trong phạm vi châu Á (`scoped_paper_citations`) | 1.191 |
| Số dòng trong `paper_author_geo.csv` (mã hóa `utf-8-sig`) | 12.020 |
| — Lượt tác giả mang cờ `has_asia=1` | 9.003 |
| — Lượt tác giả mang cờ `has_outside_asia=1` | 2.306 |
| — Lượt tác giả mang cờ `country_unknown=1` | 912 |

**Nhận xét về kiểm tra nhạy cảm (`TW`):** Trong 43 bài có sự tham gia của cơ sở nghiên cứu tại `TW`, có **31 bài** chỉ thỏa mãn điều kiện châu Á nhờ `TW` (12 bài còn lại có đồng tác giả tại các quốc gia/vùng lãnh thổ châu Á khác). Nếu loại `TW` khỏi danh sách UN M49, quy mô tập bài châu Á giảm nhẹ từ `2.047` xuống `2.016` bài (-1,51%), không làm thay đổi cấu trúc tổng thể của mạng nhưng cần được ghi nhận rõ để đảm bảo tính nhất quán khi so sánh quốc tế.

---

## 2. So sánh Hai Phép chiếu Mạng Đồng tác giả (`internal` vs `collab`)

Hệ thống xây dựng hai phép chiếu song song từ cùng 2.047 bài báo châu Á:
- **`internal`**: Chỉ giữ lại các tác giả có ít nhất một cơ quan thuộc châu Á trong tập bài đã chọn.
- **`collab`**: Giữ toàn bộ tác giả tham gia vào 2.047 bài báo châu Á, bao gồm cả các đồng tác giả quốc tế ngoài châu Á (`782` bài có hợp tác ngoài châu Á).

| Chỉ số cấu trúc mạng (`network_analysis.json`) | Phép chiếu `internal` | Phép chiếu `collab` | Chênh lệch (`collab` − `internal`) |
| :--- | ---: | ---: | ---: |
| Số nút tác giả (`Author`) | 6.643 | 9.018 | +2.375 (+35,75%) |
| Số cạnh đồng tác giả (`COAUTHOR_WITH`) | 21.657 | 35.745 | +14.088 (+65,05%) |
| Số cặp trích dẫn giữa tác giả | 32.294 | 48.802 | +16.508 (+51,12%) |
| Số nút cô lập (`isolates`) | 209 | 300 | +91 |
| Số thành phần liên thông (`components`) | 859 | 982 | +123 |
| Kích thước thành phần liên thông lớn nhất (`LCC`) | 2.991 (45,02%) | 4.366 (48,41%) | +1.375 (+3,39 pp) |
| Tỷ lệ cặp nút liên thông (`reachable_pair_fraction`) | 20,33% | 23,49% | +3,16 pp |
| Khoảng cách trung bình trên LCC (`L_LCC`, exact) | 7,3937 | 6,2992 | −1,0945 bước |
| Hệ số phân cụm trên LCC (`C_LCC`) | 0,8719 | 0,8853 | +0,0134 |
| Tham chiếu ngẫu nhiên bảo toàn bậc (`C_random` / `L_random`, 5 seeds) | 0,00684 / 3,7153 | 0,00672 / 3,6629 | — |
| Tỷ lệ phân cụm (`C_LCC / C_random`) | 127,50 | 131,75 | +4,25 |
| Tỷ lệ đường đi (`L_LCC / L_random`) | 1,9901 | 1,7197 | −0,2704 |
| Hệ số thế giới nhỏ (`sigma_estimate` trên LCC) | **64,07** | **76,61** | **+12,54** |
| Khoảng `sigma` qua 5 seed ngẫu nhiên | [62,57; 65,68] | [70,48; 80,21] | — |
| Số cộng đồng Louvain (`resolution=1`) | 892 | 1.017 | +125 |
| Độ mô-đun (`Modularity`) | 0,9616 | 0,9546 | −0,0070 |

**Phân tích học thuật:** Khi đưa các đồng tác giả ngoài châu Á vào phép chiếu `collab`, tỷ lệ nút thuộc thành phần liên thông lớn nhất tăng từ `45,02%` lên `48,41%`, đồng thời khoảng cách trung bình chính xác trên LCC giảm mạnh hơn 1 bước (từ `7,3937` xuống `6,2992`). Hệ quả là chỉ số thế giới nhỏ `sigma_estimate` tăng từ `64,07` lên `76,61`, chứng minh các cộng tác viên quốc tế đóng vai trò **cầu nối cấu trúc (structural bridges)** giúp kết nối các cụm nghiên cứu nội địa vốn bị phân mảnh ở châu Á.

---

## 3. Gán nhãn Độc lập Hai Lượt (`asia-annotation-v1`) & Kiểm định Đồng thuận (`audit`)

Từ 2.047 bài châu Á, hệ thống đóng băng một mẫu phân tầng gồm **120 bài** (10 bài/năm trong giai đoạn 2015–2026) chia làm hai tập tách biệt:
- **`tune`**: 36 bài (3 bài/năm) — dùng để phân tích lỗi và cải tiến bộ trích xuất quy tắc.
- **`test`**: 84 bài (7 bài/năm) — khóa hoàn toàn trong suốt quá trình phát triển, chỉ mở chấm điểm một lần sau khi hoàn tất cải tiến.
- **Tập `audit` Lượt B**: 24 bài (2 bài/năm từ tập `test`).

Quy trình gán nhãn được thực hiện bởi các subagent `annotator_asia` cô lập hoàn toàn khỏi mã nguồn, đồ thị tri thức và tập đối chiếu:
- **Lượt A (`gemini-4-hydrogen-medium`)**: Gán nhãn 120/120 bài (`validate` đạt exit code 0, phân bố đều 10 bài/năm).
- **Lượt B (`gemini-flash`)**: Gán nhãn độc lập 24/24 bài `audit`.

Kết quả đối chiếu đồng thuận giữa Lượt A và Lượt B (`audit`):

| Hạng mục đánh giá | TP | FP | FN | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Thực thể (`entities`)** | 127 | 24 | 34 | 0,8411 | 0,7888 | **0,8141** |
| **Quan hệ (`relations`)** | 123 | 28 | 38 | 0,8146 | 0,7640 | **0,7885** |

Mức đồng thuận `F1 = 0,8141` (thực thể) và `F1 = 0,7885` (quan hệ) cho thấy bộ hướng dẫn `asia-annotation-v1` ổn định và nhất quán giữa hai mô hình độc lập.

---

## 4. Cải tiến Bộ trích xuất (`research_graph/extraction.py`) & Đánh giá Before/After

### 4.1. Phân tích lỗi trên tập `tune` (36 bài)
Khi chạy `baseline_extract` (chế độ `rules`) ban đầu trên 36 bài `tune`, bộ trích xuất chỉ đạt `Entities F1 = 0,2156–0,2305` và `Relations F1 = 0,1636–0,1710` do các nguyên nhân chính:
1. **Thiếu phân loại quan hệ theo ngữ cảnh**: `baseline_extract` gán cứng `ABOUT` cho `Topic` và `MENTIONS` cho toàn bộ `Method`, `Task`, `Dataset`, khiến tất cả các cạnh `USES_METHOD`, `ADDRESSES`, `EVALUATED_ON` đều bị sai nhãn quan hệ.
2. **Lệch chuẩn loại và số ít/số nhiều**: Một số khái niệm phổ biến như `large language model`, `graph neural network` trong bản gán nhãn chuẩn đóng vai trò `Method` (số ít) thay vì `Topic` (số nhiều); `recommender system` dùng dạng số ít; `fraud detection` bị gộp nhầm vào `anomaly detection`.
3. **Độ phủ từ điển và thực thể đặt tên**: Thiếu nhiều phương pháp/tác vụ/tập dữ liệu cốt lõi (ví dụ `attention mechanism`, `multi-task learning`, `transfer learning`, `node classification`, `click-through rate prediction`, `MS-COCO`, `Flickr30K`, `Dreaddit`) và chưa trích xuất tên viết tắt phương pháp đề xuất (`propose ... (<ACRONYM>)`) hay tên tập dữ liệu đi kèm từ khóa `dataset`.

### 4.2. Các cải tiến đã triển khai (không chạm vào tập `test`)
- Mở rộng và chuẩn hóa `LEXICON` theo đúng phân loại `Topic`/`Method`/`Task`/`Dataset` và dạng chuẩn số ít/số nhiều.
- Bổ sung hàm `_sentence_at` và `_infer_relation` suy luận quan hệ theo ngữ cảnh câu (`USES_METHOD`, `ADDRESSES`, `EVALUATED_ON`, `ABOUT`, `MENTIONS`), đồng thời giữ nguyên cơ chế không khẳng định `USES_METHOD`/`EVALUATED_ON` với câu nghi vấn (đảm bảo vượt qua toàn bộ **173/173 unit test** trong `tests/`).
- Bổ sung nhận dạng mẫu tên viết tắt phương pháp mới đề xuất trong tiêu đề/tóm tắt và tên tập dữ liệu đứng trước `dataset(s)`.

### 4.3. Kết quả chấm điểm Before vs After trên `tune` (36 bài) và `test` (84 bài khóa)

| Tập đánh giá | Phiên bản | Entities P / R / F1 | Relations P / R / F1 |
| :--- | :--- | :---: | :---: |
| **`tune` (36 bài)** | Trước cải tiến (`before_improvements`) | 0,3973 / 0,1480 / **0,2156** | 0,3014 / 0,1122 / **0,1636** |
| **`tune` (36 bài)** | Sau cải tiến (`extraction.py` mới) | 0,5591 / 0,2653 / **0,3599** (+0,1443) | 0,3978 / 0,1888 / **0,2561** (+0,0925) |
| **`test` (84 bài khóa)** | Trước cải tiến (`before_improvements`) | 0,3955 / 0,1370 / **0,2035** | 0,2655 / 0,0920 / **0,1366** |
| **`test` (84 bài khóa)** | Sau cải tiến (`extraction.py` mới) | 0,5670 / 0,2896 / **0,3834** (**+0,1799**) | 0,3333 / 0,1703 / **0,2254** (**+0,0888**) |

Trên tập `test` độc lập gồm 84 bài báo, Entities F1 tăng gần gấp đôi (+0,1799 điểm F1) và Relations F1 tăng +0,0888 điểm F1, chứng minh các cải tiến tổng quát hóa tốt mà không bị quá khớp vào tập `tune`.

---

## 5. Đồ thị Tri thức `collab`, Sửa lỗi GraphRAG & Kiểm chứng Kịch bản

### 5.1. Tổng quan Đồ thị Tri thức `collab` (`--end-year 2025`)
- **Tổng số nút**: `14.683` (`Author`: 9.018, `Paper`: 2.047, `Organization`: 1.195, `Method`: 1.301, `Community`: 1.017, `Dataset`: 52, `Task`: 30, `Topic`: 23).
- **Tổng số cạnh**: `96.344` (`COAUTHOR_WITH`: 35.745, `RESEARCHES`: 17.385, `AUTHORED`: 12.020, `AFFILIATED_WITH`: 10.064, `MEMBER_OF`: 9.018, `HAS_AFFILIATION`: 5.438, `MENTIONS`: 2.308, `USES_METHOD`: 1.680, `ABOUT`: 1.316, `CITES_PAPER`: 1.191, `ADDRESSES`: 145, `EVALUATED_ON`: 34).
- **Kiểm tra toàn vẹn (`quality_report.json`)**: `structural_checks_passed = true`, `errors = {}`.

### 5.2. Hai lỗi đã sửa trong `research_graph/rag.py`
1. **Nhận diện ý định xu hướng (`trend_query`)**: Trước đây chỉ kiểm tra `"xu huong"`, `"trending"`, `"trend"`, `"tang truong"`, nên câu hỏi tự nhiên `"Chủ đề nào tăng trong mẫu arXiv châu Á?"` không kích hoạt `topic_trends(...)`. Đã mở rộng nhận diện kết hợp cụm chủ đề (`chu de|topic|linh vuc`) với động từ biến thiên (`tang|giam|noi len|pho bien|grow|increase|rise`) và hiển thị tóm tắt xu hướng trong `evidence_answer`.
2. **Lọc năm trên từng cạnh của đường dẫn (`append_path`)**: Trước đây `edge_path` giữ nguyên toàn bộ `paper_ids` trên cạnh, làm lọt mã bài báo năm 2026 vào `paths[*]` dù đã truyền `--end-year 2025`. Đã bổ sung hàm `_year_ok` lọc `paper_ids` trên mọi cạnh của mỗi đường dẫn và loại bỏ đường dẫn nếu bất kỳ cạnh nào không còn bài báo hợp lệ trong khoảng năm.

### 5.3. Kết quả 3 kịch bản kiểm chứng GraphRAG CLI (`--max-hops 4 --end-year 2025`)
1. **Kịch bản xu hướng (`"Chủ đề nào tăng trong mẫu arXiv châu Á?"`)**:
   - Kích hoạt đúng `topic_trends` (`[2022, 2023]` so với `[2024, 2025]`): `data science` (`rising`: `3.65% → 6.65%`, 15 → 43 bài), `time series` (`rising`: `4.38% → 6.03%`, 18 → 39 bài), `recommender system` (`rising`: `9.00% → 10.05%`, 37 → 65 bài), `bioinformatics` (`emerging`: `0.00% → 0.62%`, 0 → 4 bài), `online advertising` (`rising`: `0.49% → 1.08%`, 2 → 7 bài).
   - Kiểm tra `last_answer.json`: `num_paths = 30`, `post_2025_pids_in_paths = []` (không có bất kỳ bài năm 2026 nào lọt vào đường dẫn).
2. **Kịch bản hợp tác quốc tế (`"Có đường kết nối hợp tác quốc tế nào về graph neural network với Tsinghua University?"`)**:
   - Truy xuất chính xác bài `1807.05560` (*DeepInf: Social Influence Prediction with Deep Learning*, 2018) kèm đường liên hệ 2-hop nối tác giả, tổ chức và phương pháp `graph neural network`.
3. **Kịch bản thiếu bằng chứng (`"Tsinghua University và Bioinformatics"` với `--start-year 2025 --end-year 2025`)**:
   - Trả về đúng chế độ `mode: insufficient_evidence` với thông điệp từ chối suy diễn khi giao điểm thực thể trong khoảng năm rỗng.

---

## 6. Trực quan hóa Kết quả

### 6.1. Biểu đồ Xu hướng Chủ đề (`2022–2023` so với `2024–2025`)

![Xu hướng chủ đề trong mẫu arXiv châu Á (2022–2023 so với 2024–2025)](file:///Users/vizh/StudyDoc/NAM4/Phân tích mạng xã hội/BTL/results/research_asia/v1/trend_2022_2023_vs_2024_2025.png)

Biểu đồ cho thấy sự dịch chuyển rõ rệt trong mẫu arXiv châu Á giai đoạn `2024–2025` so với `2022–2023`: nhóm chủ đề `data science` (+3,00 điểm phần trăm, từ 15 lên 43 bài), `time series` (+1,65 pp, 18 → 39 bài) và `recommender system` (+1,04 pp, 37 → 65 bài) tăng trưởng mạnh nhất, trong khi `bioinformatics` xuất hiện mới (`emerging`, 0 → 4 bài). Ngược lại, một số chủ đề như `natural language processing` (−0,45 pp) và `internet of things` (−0,35 pp) có xu hướng giảm tỷ trọng tương đối trong các từ khóa chủ đề cấp cao.

### 6.2. Đồ thị con Đa bước (Multi-hop Subgraph) quanh Hợp tác Quốc tế `1807.05560`

![Đồ thị con đa bước quanh bài 1807.05560](file:///Users/vizh/StudyDoc/NAM4/Phân tích mạng xã hội/BTL/results/research_asia/v1/multihop_subgraph_asia.png)

Đồ thị con gồm 15 nút và 24 cạnh minh họa đường bằng chứng đa bước từ bài `1807.05560` (*DeepInf*, 2018) tới các tác giả, cơ quan đồng tác giả quốc tế (bao gồm `Tsinghua University` và các đối tác ngoài châu Á) cùng các thực thể `Topic`/`Method`/`Task` được trích xuất có bằng chứng neo trực tiếp trên văn bản nguồn.
