# Thực nghiệm phục hồi chủ đề từ văn bản nguồn

Bản v4 tìm thêm cạnh `ABOUT` trên cùng **2.047 bài** thông qua đối chiếu các cụm danh từ trong tiêu đề và tóm tắt. Việc lựa chọn và chấm điểm dùng các tham chiếu AI đã có. Tập tune gồm 36 bài. Bộ 84 bài được tái sử dụng để kiểm tra hồi quy sau mỗi cấu hình đã khóa. [Kết quả tune bản đã lọc](filtered/evaluation/evaluation_tune.json) · [Cấu hình đã khóa](filtered/evaluation/selection_tune.json)

## Cách triển khai

- Tách cụm ứng viên trực tiếp từ văn bản và tìm một lần xuất hiện hỗ trợ trong tiêu đề hoặc một câu khác trong tóm tắt. Ưu tiên câu có dấu hiệu mục tiêu hoặc đóng góp của chính tác giả.
- Cấu hình `typed_goal_repeat` loại cụm chỉ mô tả dữ liệu đầu vào trong tóm tắt hoặc cụm chồng với tác vụ đã phát hiện. Ví dụ, các bài thử mô hình *unsupervised domain adaptation* giữ cách biểu diễn tác vụ từ v3.
- Mỗi ứng viên lưu hai trích đoạn và vị trí nguyên văn. Các lỗi về offset, dẫn chứng hoặc trùng đoạn được kiểm tra khi dựng đồ thị. Tệp kết quả có **385 cạnh đề xuất có hai trích đoạn** trên toàn bộ dữ liệu, gồm các trường hợp chuẩn hóa lại tên chủ đề cũ. [Danh sách ứng viên và dẫn chứng](filtered/evaluation/topic_candidates.csv) · [Kiểm tra cấu trúc](filtered/collab/quality_report.json)

## Kết quả trên hai bộ tham chiếu AI

| Chỉ số trên 84 bài với tham chiếu A | v3 | v4 đối chiếu hai đoạn | v4 có lọc vai trò |
| --- | ---: | ---: | ---: |
| `ABOUT` đúng / dự đoán | 20/40 | 23/57 | **23/56** |
| Precision `ABOUT` | **50,00%** | 40,35% | 41,07% |
| Recall `ABOUT` | 21,51% | 24,73% | **24,73%** |
| F1 `ABOUT` | 0,3008 | 0,3067 | **0,3087** |
| F1 toàn bộ quan hệ | 0,3271 | 0,3276 | **0,3280** |

Trên 36 bài tune, cấu hình có lọc vai trò tăng F1 `ABOUT` từ **0,5965 lên 0,6667** và giữ sáu dự đoán sai. Trên 84 bài, số dự đoán `ABOUT` đúng tăng ba, số dự đoán sai tăng 13. Recall vẫn thấp hơn mục tiêu 30% đã đặt ở v3. [Kết quả chấm 84 bài](filtered/evaluation/evaluation_test.json)

Khi dùng tham chiếu B trên 24 bài có hai lượt nhãn AI, F1 `ABOUT` tăng từ **0,4375 lên 0,4444**. Precision giảm từ **63,64% xuống 53,33%** và recall tăng từ **33,33% lên 38,10%**. Cả hai bộ tham chiếu đều cho thấy độ phủ tăng và độ chính xác giảm. [Đối chiếu với tham chiếu B](evaluation/reference_b_sensitivity.json)

## Thử xác minh bằng OpenRouter

Thử LFM3-1.7B miễn phí trên sáu ứng viên tune của cấu hình đối chiếu hai đoạn. Model nhận tiêu đề, tóm tắt và hai đoạn dẫn chứng. Nó trả quyết định giữ hoặc loại cho từng ID. Sau khi giảm kích thước mẻ để tránh phản hồi bị cắt, xác minh đủ **6/6** ứng viên với chi phí ghi nhận của các lượt thành công **0 USD**. Model giữ cả sáu, trong khi ba cạnh khớp tham chiếu A. Cấu hình dùng cho thực nghiệm toàn bộ tiếp tục dựa vào bộ lọc vai trò cục bộ. [Nhật ký API](evaluation/api_verify_tune.json) · [So sánh trên tune](evaluation/api_comparison/evaluation_tune.json) · [Model trên OpenRouter](https://openrouter.ai/liquid/lfm-3-1.7b%3Afree)

## Sử dụng kết quả

Dùng **v3** cho kết luận xu hướng cần ưu tiên precision. Dùng **v4 có lọc vai trò** để khám phá thêm bài và chủ đề có dẫn chứng. Snapshot thử nghiệm đã chạy qua các ca xu hướng, nhóm nghiên cứu, DeepInf và thiếu số hop. Các bài trích trong ca xu hướng có cạnh `ABOUT` làm căn cứ. Các điểm trong báo cáo là độ khớp với tham chiếu AI. [Ca kiểm tra GraphRAG](filtered/evaluation/graphrag_checks.json)

Để mở bản thử nghiệm trong Streamlit, chạy từ gốc dự án.

```bash
RESEARCH_OUTPUT=results/research_asia/v4/filtered/collab .venv/bin/python -m streamlit run app.py
```

Để dựng lại bản thử nghiệm, dùng cùng nguồn CSV và các tệp phân tích mạng đã đối chiếu trong thư mục đích.

```bash
RUN=results/research_asia
OUT="$RUN/v4/filtered/collab"
.venv/bin/python -m research_graph --root "$RUN/v2/source/collab" --output "$OUT" \
  build --mode rules --task-context --relation-evidence --topic-support typed_goal_repeat \
  --skip-analysis --end-year 2025
```
