# Thực nghiệm trích xuất quan hệ châu Á v3

Bản v3 triển khai `relation-evidence-v1` cho cạnh `Paper → Topic/Method/Task` trên cùng 2.047 bài của v2. Cấu hình được chọn trên 36 bài tune; 84 bài v1/v2 dùng làm bộ kiểm tra hồi quy với tham chiếu AI đã đóng băng. Hash của cấu hình được lưu trước lượt chấm v3 trên 84 bài. [Bảng lỗi v2 trên tune](evaluation/errors_tune_v2.csv) · [Kết quả lựa chọn](evaluation/selection_tune.json)

## Quy tắc đã triển khai

- `ABOUT` lấy ứng viên trong tiêu đề và câu nêu mục tiêu nghiên cứu, khảo sát hoặc phân tích. Bản v3 tìm cả cụm có bổ ngữ để giữ phạm vi chuyên môn. Thuật ngữ ở phần bối cảnh được giữ làm `MENTIONS` khi đã có ứng viên trong v2.
- `USES_METHOD` bổ sung tên phương pháp và cụm phương pháp theo cú pháp. Cạnh mạnh dựa vào hành động của tác giả trong câu, như đề xuất, sử dụng hoặc trực tiếp đánh giá. Ngữ cảnh phủ định, so sánh và công trình trước làm giảm mức bằng chứng. Tên phương pháp kế thừa mà thiếu cụm trích được tìm lại trong văn bản trước khi tạo cạnh.
- `ADDRESSES` siết biên cụm tác vụ và loại trường hợp chỉ có trong đoạn so sánh. Câu như `We evaluate node classification` cung cấp bằng chứng trực tiếp cho tác vụ đã nhận diện.
- Bản v3 chọn trích đoạn có căn cứ tốt nhất cho mỗi khái niệm đã định kiểu. Cạnh mới lưu cả offset của câu và offset của cụm thực thể. Build đã kiểm tra các offset với chính văn bản nguồn. [Kiểm tra cấu trúc](collab/quality_report.json)

## Kết quả

| Phiên bản thử trên 36 bài tune | F1 quan hệ |
| --- | ---: |
| v2 | 0,3057 |
| Chỉ thay `ABOUT` | 0,3519 |
| Thêm `USES_METHOD` | 0,4198 |
| Thêm `ADDRESSES` | **0,4412** |

| Chỉ số exact-match trên 84 bài | v2 | v3 |
| --- | ---: | ---: |
| F1 thực thể | 0,4100 | 0,4112 |
| F1 quan hệ | 0,2678 | **0,3271** |
| Precision quan hệ | 33,93% | **40,58%** |
| Recall quan hệ | 22,11% | **27,40%** |
| F1 nhóm cạnh mạnh | 0,3089 | **0,3485** |
| `ABOUT` precision / recall / F1 | 32,81% / 22,58% / 0,2675 | **50,00%** / 21,51% / **0,3008** |
| `USES_METHOD` precision / recall / F1 | 46,59% / 20,30% / 0,2828 | **49,55% / 27,23% / 0,3514** |
| `ADDRESSES` precision / recall / F1 | 40,70% / 38,04% / 0,3933 | 40,96% / 36,96% / 0,3886 |
| `MENTIONS` F1 | 0,1379 | **0,2648** |
| `EVALUATED_ON` F1 | 0,2500 | 0,2500 |

Nhóm cạnh mạnh gồm `ABOUT`, `USES_METHOD`, `ADDRESSES` và `EVALUATED_ON`. V3 tìm đúng **140/511 quan hệ**, tăng 27 cạnh, trong đó có 12 cạnh mạnh. Trong các quan hệ còn bỏ sót, số lỗi có thực thể khớp nhưng sai quan hệ giảm từ **60 xuống 36**. Số lỗi thiếu thực thể khớp chỉ giảm từ **338 xuống 335**. Vì vậy, bước gán quan hệ tiến bộ rõ hơn bước nhận diện khái niệm. [Điểm từng bài và từng quan hệ](evaluation/evaluation_test.json) · [Bảng lỗi v3](evaluation/errors_test_v3.csv)

Precision `ABOUT` đạt mốc 50%. Recall `ABOUT` là **21,51%**, thấp hơn mốc thử nghiệm 30%. `ADDRESSES` giảm hai dự đoán sai và mất một cạnh đúng, nên F1 giảm nhẹ. Cần mở rộng khả năng tìm đúng cụm `Topic` và cải thiện biên cụm tác vụ trong vòng tiếp theo. Các điểm trên đo độ khớp với nhãn AI. [Mẫu mới để người đọc đối chiếu](human_review/source_sample.jsonl)

## Kiểm tra đầu ra GraphRAG

Đã kiểm tra sáu ca gồm xu hướng, nhóm theo hai chủ đề, ca DeepInf, trường hợp thiếu số hop và trường hợp thiếu bằng chứng theo năm. Truy vấn xu hướng v3 lấy bài dẫn chứng qua cạnh `ABOUT` trong cửa sổ gần nhất. Truy vấn nhóm theo khái niệm dùng các cạnh nghiên cứu có căn cứ mạnh. Các nguồn trong sáu ca kiểm tra nằm trong giới hạn năm của truy vấn. [Câu hỏi và dẫn chứng](evaluation/graphrag_checks.json)

## Gói kiểm tra độc lập

Gói chứa **36 bài mới**, ba bài mỗi năm trong giai đoạn 2015–2026. Bộ chọn loại 240 ID từ các mẫu đánh giá đã biết và các tiêu đề chuẩn hóa trùng. Mỗi bài có tiêu đề, tóm tắt, năm và hash văn bản. Gói đang chờ hai người đọc độc lập và một lượt phân xử để có điểm dựa trên nhãn người. Chỉ cung cấp văn bản và hướng dẫn cho người gán nhãn, hướng dẫn họ ghi tên chuẩn, loại, quan hệ và dẫn chứng nguyên văn, rồi dùng bản phân xử để chấm. [Manifest bộ mẫu](human_review/sampling_manifest.json) · [Hướng dẫn gán nhãn](../../../data/evaluation/ASIA_SCOPE_ANTIGRAVITY.md)

## Chạy lại

```bash
RUN=results/research_asia
REF="$RUN/v1/labels/evaluation/antigravity/reference_antigravity.jsonl"
.venv/bin/python -m scripts.evaluate_relation_extraction \
  --baseline "$RUN/v2/collab/knowledge_graph.json.gz" \
  --reference "$REF" --output "$RUN/v3/evaluation"
.venv/bin/python -m research_graph --root "$RUN/v2/source/collab" \
  --output "$RUN/v3/collab" build --mode rules --task-context --relation-evidence \
  --skip-analysis --end-year 2025
.venv/bin/python -m scripts.evaluate_relation_extraction --split test \
  --baseline "$RUN/v2/collab/knowledge_graph.json.gz" \
  --candidate "$RUN/v3/collab/knowledge_graph.json.gz" \
  --reference "$REF" --output "$RUN/v3/evaluation"
```

`--skip-analysis` dùng kết quả mạng đã có trong `v3/collab`, được đối chiếu với checksum của nguồn v2. Khi chạy trong thư mục kết quả mới, chép `author_metrics.csv`, `communities.json`, `community_core_members.csv` và `network_analysis.json` từ `v2/collab`, hoặc chạy `analyse` trên cùng nguồn. Khởi động ứng dụng với `RESEARCH_OUTPUT=results/research_asia/v3/collab .venv/bin/python -m streamlit run app.py`.
