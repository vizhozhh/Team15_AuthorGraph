# Báo cáo Chi tiết Quy trình Gán nhãn Thực thể - Quan hệ và Đánh giá Đồ thị Tri thức Nghiên cứu

## 1. Tổng quan thực hiện và Cấu hình

Quy trình gán nhãn tự động có kiểm chứng (`source_only_antigravity`) được triển khai theo đúng hướng dẫn tại [ANTIGRAVITY_ANNOTATION.md](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/data/evaluation/ANTIGRAVITY_ANNOTATION.md) thông qua script [antigravity_annotation.py](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/scripts/antigravity_annotation.py).

- **Dữ liệu đầu vào:** 120 bài báo từ `results/research/evaluation/paper_sample.jsonl` (10 bài/năm từ 2015 đến 2026), chia thành **22 bài `tune`** và **98 bài `test`**. Toàn bộ văn bản đầu vào được kiểm tra tính toàn vẹn qua mã băm `text_sha256` và `sample_sha256`.
- **Phiên bản prompt:** `antigravity-v1` (sử dụng đúng khối prompt chuẩn tại Mục 4, không giới hạn số nhãn tối đa, yêu cầu trích đoạn `evidence` nguyên văn và `mention` nằm trong `evidence`).
- **Tính độc lập của hai lượt gán nhãn:** Mỗi gói 6 bài được giao cho một ngữ cảnh subagent cô lập (`annotator`), chỉ nhận prompt chuẩn + dữ liệu JSONL thô của gói đó, tuyệt đối không tiếp cận mã nguồn phân tích lỗi, nhãn cũ, kết quả KG hay chỉ số đánh giá.
- **Thông tin mô hình và tỷ lệ hoàn thành:**
  - **Lượt A (`labels_a`):** Mô hình `gemini-4-hydrogen-medium` — Hoàn thành **120/120 bài (100%)**, gồm 22 bài `tune` (4 gói) và 98 bài `test` (17 gói), phủ đều 10 bài mỗi năm từ 2015 đến 2026.
  - **Lượt B (`labels_b`):** Mô hình `gemini-flash` — Hoàn thành **24/24 bài (100%)** thuộc mẫu kiểm tra độc lập (tối đa 2 bài `test` mỗi năm chọn theo hash ID, chia thành 4 gói).

---

## 2. Kết quả Kiểm tra Hợp lệ và Độ đồng thuận giữa Lượt A & Lượt B (`audit`)

Tất cả 120 bản ghi của Lượt A và 24 bản ghi của Lượt B đều vượt qua kiểm tra cấu trúc tự động (`validate` và `check_record`): không trùng `(type, canonical_name)` trong cùng một bài, `evidence` khớp nguyên văn trong `source_field`, `mention` khớp nguyên văn trong `evidence`, và tính toán đầy đủ vị trí ký tự (`start`, `end`, `evidence_start`, `evidence_end`).

Kết quả đối soát đồng thuận giữa hai mô hình độc lập trên **24 bài kiểm tra ghép cặp** (trích từ [annotation_agreement.json](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/annotation_agreement.json)):

| Phép đo | Số bài ghép cặp | TP | FP (chỉ A có) | FN (chỉ B có) | Precision | Recall | F1 đồng thuận |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Thực thể (Entity)** | 24 | 130 | 27 | 40 | 82,8% | 76,5% | **0,795** |
| **Quan hệ (Relation)** | 24 | 125 | 32 | 45 | 79,6% | 73,5% | **0,765** |

**Nhận xét:**
- Độ đồng thuận đạt mức cao (**F1 = 0,795** cho thực thể và **0,765** cho quan hệ), cải thiện vượt bậc so với đối soát OpenRouter–Codex trước đó (0,353 cho thực thể và 0,294 cho quan hệ).
- Các điểm bất đồng được ghi nhận trong [audit_disagreements.jsonl](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/audit_disagreements.jsonl) (20/24 bài có ít nhất 1 khác biệt nhỏ) chủ yếu rơi vào:
  - **Khác biệt số ít/số nhiều hoặc cụm mở rộng chưa có quy tắc alias:** ví dụ `coding standard` vs `coding standards` (`2007.08978`), `network fractality` vs `fractality of networks` (`1609.07994`), `shortest path attack` vs `shortest path attacks` (`2305.19083`).
  - **Khác biệt mức độ phân tách cụm khái niệm:** ví dụ Lượt A tách `breadth-first search` + `contrastive learning` trong khi Lượt B giữ nguyên cụm dài `BFS-style subgraph sampling` + `bidirectional contrastive learning` (`2411.06866`).
  - **Khác biệt ranh giới giữa `ABOUT` và `MENTIONS` hoặc `Task` và `Topic`:** ví dụ `parameter selection` được Lượt A gán `Method` (`USES_METHOD`) còn Lượt B gán `Task` (`ADDRESSES`) ở bài `1701.03234`.

---

## 3. Kết quả Chấm điểm Hai Phiên bản Đồ thị trên Tập Test (98 bài)

Sử dụng cùng bản tham chiếu đã khóa [reference_antigravity.jsonl](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/reference_antigravity.jsonl) (`status=auto_labeled`, `split=test`, 98 bài) để chấm chéo hai phiên bản đồ thị tri thức trong [evaluation_test.json](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/evaluation_test.json):

### 3.1. Tổng hợp Micro Precision / Recall / F1

| Phép đo | Phiên bản đồ thị | Số bài chấm | TP (Khớp) | FP (Chỉ KG có) | FN (Chỉ nhãn có) | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Thực thể** | Trước cải tiến (`previous`) | 98 | 52 | 91 | 607 | 36,4% | 7,9% | 0,130 |
| **Thực thể** | Hiện tại (`current`) | 98 | 82 | 124 | 577 | **39,8%** | **12,4%** | **0,190** |
| **Quan hệ** | Trước cải tiến (`previous`) | 98 | 27 | 116 | 632 | 18,9% | 4,1% | 0,067 |
| **Quan hệ** | Hiện tại (`current`) | 98 | 57 | 149 | 602 | **27,7%** | **8,6%** | **0,132** |

### 3.2. Chi tiết theo Loại Thực thể (`by_entity_type`)

| Loại thực thể | Phiên bản | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `Dataset` | Trước cải tiến | 1 | 1 | 24 | 50,0% | 4,0% | 0,074 |
| `Dataset` | **Hiện tại** | **5** | **1** | **20** | **83,3%** | **20,0%** | **0,323** |
| `Method` | Trước cải tiến | 9 | 3 | 287 | 75,0% | 3,0% | 0,058 |
| `Method` | **Hiện tại** | **31** | **24** | **265** | **56,4%** | **10,5%** | **0,177** |
| `Task` | Trước cải tiến | 5 | 20 | 146 | 20,0% | 3,3% | 0,057 |
| `Task` | **Hiện tại** | **5** | **20** | **146** | **20,0%** | **3,3%** | **0,057** |
| `Topic` | Trước cải tiến | 37 | 67 | 150 | 35,6% | 19,8% | 0,254 |
| `Topic` | **Hiện tại** | **41** | **79** | **146** | **34,2%** | **21,9%** | **0,267** |

### 3.3. Chi tiết theo Loại Quan hệ (`by_relation`)

| Loại quan hệ | Phiên bản | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `ABOUT` | Trước cải tiến | 25 | 79 | 110 | 24,0% | 18,5% | 0,209 |
| `ABOUT` | **Hiện tại** | 25 | 86 | 110 | 22,5% | 18,5% | 0,203 |
| `ADDRESSES` | Trước cải tiến | 0 | 0 | 117 | - | 0,0% | 0,000 |
| `ADDRESSES` | **Hiện tại** | **0** | **7** | **117** | **0,0%** | **0,0%** | **0,000** |
| `EVALUATED_ON` | Trước cải tiến | 0 | 0 | 20 | - | 0,0% | 0,000 |
| `EVALUATED_ON` | **Hiện tại** | **4** | **1** | **16** | **80,0%** | **20,0%** | **0,320** |
| `MENTIONS` | Trước cải tiến | 2 | 37 | 141 | 5,1% | 1,4% | 0,022 |
| `MENTIONS` | **Hiện tại** | **3** | **35** | **140** | **7,9%** | **2,1%** | **0,033** |
| `USES_METHOD` | Trước cải tiến | 0 | 0 | 244 | - | 0,0% | 0,000 |
| `USES_METHOD` | **Hiện tại** | **25** | **20** | **219** | **55,6%** | **10,2%** | **0,173** |

**Nhận xét tiến bộ giữa 2 phiên bản:**
- Phiên bản `current` cải thiện rõ rệt so với `previous`: F1 thực thể tăng từ **0,130 -> 0,190 (+46%)**, F1 quan hệ tăng gấp đôi từ **0,067 -> 0,132 (+96%)**.
- Điểm sáng lớn nhất là ở `Dataset` (`EVALUATED_ON` F1 tăng từ **0,000 lên 0,320**, Precision 80,0%) và `Method` (`USES_METHOD` F1 tăng từ **0,000 lên 0,173**, TP tăng từ 0 lên 25).
- Tuy nhiên, **`Task` (`ADDRESSES`) hoàn toàn chưa được cải thiện**: Precision = 20,0%, Recall = 3,3% (F1 = 0,057 giữ nguyên ở cả hai phiên bản), và **`ADDRESSES` có TP = 0 trên cả 98 bài test**.

---

## 4. Phân tích Lỗi Chi tiết trên Các Bài Có Nhiều Mục Thiếu Nhất

Dưới đây là 6 bài tiêu biểu trong tập `test` có số lượng bỏ sót (`FN`) cao nhất ở phiên bản `current` (từ 9 đến 13 mục thiếu/bài), được đối chiếu trực tiếp giữa đồ thị `current` và nhãn tham chiếu `reference_antigravity.jsonl`:

| Paper ID | Thực thể KG (TP/FP/FN) | Quan hệ KG (TP/FP/FN) | Nguyên nhân chính |
|---|---:|---:|---|
| `1807.05560` | 0 / 3 / 13 | 0 / 3 / 13 | Bỏ sót toàn bộ 4 Dataset, thiếu `DeepInf` & `social influence prediction`, gắn sai kiểu `Topic` cho 3 `Method` |
| `1809.05693` | 0 / 2 / 11 | 0 / 2 / 11 | Bỏ sót `apk2vec` và cả 4 `Task` đánh giá; gắn sai kiểu `representation learning` |
| `2302.02101` | 0 / 3 / 11 | 0 / 3 / 11 | Bỏ sót `GRANDE`, `anti-money laundering`, `edge classification`, `directed multigraph` |
| `1502.05058` | 0 / 3 / 11 | 0 / 3 / 11 | Sai alias `tsc` thay vì `Tensor Spectral Clustering`; trích cụm quá chung; sai quan hệ `anomaly detection` |
| `2603.08159` | 2 / 5 / 9 | 1 / 6 / 10 | Sai biên `k-means` vs `hierarchical K-Means`; sai quan hệ `ABOUT` cho `retrieval-augmented generation` |
| `2310.17848` | 1 / 2 / 9 | 0 / 3 / 10 | Sai biên `diffusion models` vs `tabular diffusion model`; bỏ sót 3 `Task` thực nghiệm |

### Phân loại 4 nhóm lỗi điển hình

1. **Thiếu tên (Omission / Recall miss — chiếm >85% tổng lỗi FN):**
   - Bộ trích xuất dựa trên từ điển hạn chế không nhận ra tên phương pháp mới đặt trong bài (`DeepInf` ở `1807.05560`, `apk2vec` ở `1809.05693`, `GRANDE` ở `2302.02101`, `Synthetic Data Generation for Analytics` ở `2310.17848`).
   - Bỏ sót hàng loạt tên bộ dữ liệu nằm ở phần thực nghiệm (`Open Academic Graph`, `Twitter`, `Weibo`, `Digg` trong `1807.05560`) và các nhiệm vụ cụ thể (`social influence prediction`, `anti-money laundering`, `malware detection`, `app clone detection`).
2. **Sai biên hoặc thiếu quy tắc alias (Boundary / Alias mismatch):**
   - `1502.05058`: Đồ thị trích `tsc` (viết tắt) thay vì tên chuẩn `Tensor Spectral Clustering`; trích thực thể quá tổng quát (`clustering`, `anomaly detection`) thay vì đúng biên cụ thể (`network clustering`, `graph anomaly detection`).
   - `2603.08159`: Cắt ngắn `hierarchical K-Means` thành `k-means` và `similarity-guided contrastive learning` thành `contrastive learning`.
   - `2310.17848`: Làm rộng `tabular diffusion model` thành `diffusion models`.
3. **Sai kiểu thực thể (Entity Type mismatch):**
   - `1807.05560`: Các kỹ thuật `deep learning`, `graph neural networks`, `representation learning` bị đồ thị gắn là `Topic` thay vì `Method`.
   - `2302.02101`: `graph neural networks` bị gắn là `Topic` thay vì `Method`.
   - `2603.08159`: `representation learning` bị gắn là `Topic` thay vì `Task` (`ADDRESSES`).
4. **Sai quan hệ (Relation mismatch):**
   - `2603.08159`: `retrieval-augmented generation` chỉ xuất hiện ở câu bối cảnh nhập đề (`MENTIONS`), nhưng đồ thị gán nhầm cạnh mạnh `ABOUT`.
   - `1502.05058`: `anomaly detection` là nhiệm vụ được giải quyết (`ADDRESSES` với `graph anomaly detection`), nhưng đồ thị chỉ gán `MENTIONS`.
   - `2310.17848`: `diffusion models` là phương pháp sử dụng (`USES_METHOD`), nhưng đồ thị gán `MENTIONS`.

---

## 5. Đề xuất Cải tiến Tiếp theo (Thực hiện trên tập `tune` đã tách)

Để nâng cao điểm số một cách công bằng (giữ nguyên tập `test` 98 bài đã khóa và chỉ tinh chỉnh luật trên 22 bài `tune`):
1. **Bổ sung mẫu trích xuất `Task` và quan hệ `ADDRESSES`:** Mở rộng luật dựa trên ngữ cảnh động từ hành động (`we study`, `for <Task>`, `predict`, `detect`, `to address <Task>`, `in <Task> tasks`) vì hiện tại `ADDRESSES` đang có `TP = 0/117`.
2. **Tăng độ phủ nhận diện `Dataset` (`EVALUATED_ON`):** Bổ sung pattern nhận diện danh sách dataset sau các cụm `experiments on`, `evaluated on`, `benchmark on`, `datasets such as`.
3. **Chuẩn hóa alias và bảo toàn biên cụ thể:** Ánh xạ viết tắt nội bài (ví dụ `TSC` -> `Tensor Spectral Clustering` khi có định nghĩa trong abstract) nhưng không gộp các biến thể chuyên môn hẹp (`hierarchical K-Means`, `tabular diffusion model`) về từ gốc quá rộng.
4. **Phân biệt `Topic` và `Method` theo ngữ cảnh sử dụng:** Nếu một khái niệm như `deep learning` hay `graph neural networks` đi kèm động từ sử dụng (`using`, `based on`, `apply`, `propose a ...`) thì ưu tiên kiểu `Method` với quan hệ `USES_METHOD` thay vì mặc định gắn `Topic`.

---

## 6. Danh mục Tệp Đầu ra Đã Tạo

- Script điều phối & chấm điểm: [scripts/antigravity_annotation.py](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/scripts/antigravity_annotation.py)
- Nhãn Lượt A (120 bài): `results/research/evaluation/antigravity/labels_a/` (`tune-01..04.jsonl`, `test-01..17.jsonl`)
- Nhãn Lượt B (24 bài): `results/research/evaluation/antigravity/labels_b/` (`test-01..04.jsonl`)
- Bản tham chiếu đã khóa & kiểm chứng offset: [reference_antigravity.jsonl](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/reference_antigravity.jsonl)
- Báo cáo độ phủ: [label_coverage.json](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/label_coverage.json)
- Báo cáo đồng thuận A/B: [annotation_agreement.json](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/annotation_agreement.json) & [audit_disagreements.jsonl](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/audit_disagreements.jsonl)
- Kết quả chấm điểm 2 phiên bản đồ thị trên 98 bài test: [evaluation_test.json](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/evaluation_test.json)
- Tài liệu báo cáo chi tiết: [BAO_CAO_GAN_NHAN_ANTIGRAVITY.md](file:///Users/vizh/StudyDoc/NAM4/Phân%20tích%20mạng%20xã%20hội/BTL/results/research/evaluation/antigravity/BAO_CAO_GAN_NHAN_ANTIGRAVITY.md)
