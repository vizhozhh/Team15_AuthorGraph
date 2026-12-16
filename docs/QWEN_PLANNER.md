# Qwen lập kế hoạch truy xuất trên Focus3155

Ngày 16/12/2026 · [Bộ lập kế hoạch](../src/research_atlas/planner.py) · [Kiểm thử](../tests/test_qwen_planner.py) · [Kết quả theo câu](../evaluation/vi_planner_results.json)

## Chọn chế độ

Trong **Hỏi đáp GraphRAG → Cài đặt chatbot**, chọn **Local → qwen3.5:4b** để lập kế hoạch bằng Ollama. Chọn **Không dùng API** để chạy ngoại tuyến. Dòng dưới câu trả lời ghi đường đã chạy và cho biết Qwen lập kế hoạch, bộ kiểm tra sửa kế hoạch hay ứng dụng dùng dự phòng. Trong **Kiểm chứng**, chọn từng kết luận để xem cạnh, trích đoạn, bài và tác giả tương ứng.

## Ví dụ kiểm chứng

**Năm 2022, những ai viết bài trích dẫn nghiên cứu về hiểu ảnh tài liệu?**

1. Nối “hiểu ảnh tài liệu” với Document Image Understanding. Đi ngược `MENTIONS_TASK` tới [LayoutLM, 1912.13318](https://arxiv.org/abs/1912.13318) của năm 2019.
2. Đi ngược `CITES` tới [VRDU, 2211.15421](https://arxiv.org/abs/2211.15421). Áp năm 2022 cho bài trích dẫn. Lọc nhầm ở bài gốc sẽ loại toàn bộ đường này.
3. Đi ngược `AUTHORED` trên VRDU. Năm người ký tên là Chen-Yu Lee, Sandeep Tata, Wei Wei, Yichao Zhou và Zilong Wang.

**Có những cơ quan nào đứng tên trên các tài liệu mà bài QSketch trích dẫn?**

Đi từ phương pháp QSketch tới [2406.19143](https://arxiv.org/abs/2406.19143), theo chiều `CITES` tới [1606.00996](https://arxiv.org/abs/1606.00996) và [2205.11327](https://arxiv.org/abs/2205.11327), rồi qua tác giả đến cơ quan ghi trên chính tài liệu đó. Có 5 đường bốn bước. Cơ quan trên bài có thể khác nơi làm việc hiện nay.

## Phần mô hình quyết định

- Bộ nối thực thể chọn một bài toán hoặc phương pháp có tên khớp nhãn hay bí danh. Qwen nhận câu hỏi đã thay cụm này bằng X. Mô hình chọn đích cần trả lời, có cần đi qua một bài liên quan hay không, chiều trích dẫn và vị trí lọc năm hoặc hội nghị. Mô hình không nhận đáp án, bản ghi cạnh hay mã bài kỳ vọng.
- Mã Python kiểm tra cấu trúc JSON, điều kiện trong câu và kiểu nút, rồi chuyển lựa chọn thành 2–4 cạnh thuộc danh sách cho phép. Mỗi kế hoạch có tối đa một bước trích dẫn. Mô hình không gửi Cypher hay ghi dữ liệu. Các tuyến khác của chatbot vẫn sử dụng cơ chế cũ.
- Khi mô hình chọn sai và chỉ có một phương án phù hợp với các ràng buộc đã nhận diện, ứng dụng dùng phương án đó và ghi rõ đã sửa. Nếu còn nhiều phương án có thể yêu cầu mô hình thử lại một lần. Khi mất mô hình, hệ thống chuyển sang tra cứu ngoại tuyến. Đường hợp lệ nhưng thiếu bằng chứng sẽ trả thông báo thiếu căn cứ.
- [Bộ thực thi](../src/research_atlas/task_paths.py) đọc đồ thị cục bộ trên Focus3155. Các cặp ngữ nghĩa cần hai lần chấm AI cùng ủng hộ. Các cạnh tác giả, cơ quan và trích dẫn dùng bản ghi ứng với đúng bài. Câu trả lời dựng từ dữ liệu đã kiểm tra. Qwen không tự phát sinh tên người hay nguồn. Chưa xác nhận các cặp ngữ nghĩa bằng nhãn người.

## So sánh cùng câu, cùng dữ liệu

| Nhóm | Luật ban đầu | Ngoại tuyến sau sửa | Qwen đúng ngay | Qwen có kiểm tra |
| --- | ---: | ---: | ---: | ---: |
| 16 câu phát triển | 7 | 16 | 14 | 16 |
| 8 câu kiểm vòng đầu | 2 | 8 | 6 | 8 |
| 6 câu bổ sung | 1 | 6 | 6 | 6 |
| **Tổng 30 câu** | **10** | **30** | **26** | **30** |

Lần chạy đầu với [24 câu](../evaluation/vi_planner.json) có [9 ca đạt với luật cũ và 21 ca đạt với Qwen kèm kiểm tra](../evaluation/vi_planner_first.json). Tám câu kiểm ban đầu đạt 7/8 với hệ thống kết hợp. Sau đó đã dùng các lỗi để chỉnh bộ kiểm tra và thêm [6 câu](../evaluation/vi_planner_extra.json). Trước lần điều chỉnh chỉ dẫn cuối, 5/6 câu bổ sung có kế hoạch đúng ngay, cả 6 qua sau kiểm tra. Các con số cuối là kết quả hồi quy nội bộ trên câu do bên triển khai soạn từ dữ liệu đã biết.

Trong lần cuối, Qwen3.5-4B qua Ollama lập 30 kế hoạch với 30 lần gọi. Câu 3, 14, 19 và 24 cần sửa vì Qwen chọn tác giả trong khi người hỏi cần cơ quan. 26 câu có bằng chứng với 134 đường và 440 lượt cạnh. Bốn câu cần từ chối hoặc không kết luận. Hai nhóm 26 câu này không trùng nhau.

[Chương trình đánh giá](../scripts/audit_qwen_plans.py) đối chiếu tập mã bài, từ khóa đáp án, chuỗi quan hệ và chiều, nguồn mỗi bước, tính liên tục của đường, cạnh gốc và vị trí đoạn văn. Ca âm yêu cầu không đưa nguồn hay đồ thị và trả trạng thái thiếu chứng cứ. Câu 12 ở chế độ ngoại tuyến chưa xác định đủ vị trí lọc năm nên dừng an toàn. Chỉ số này không đo mọi sắc thái câu trả lời hay mức độ đầy đủ của kho.

Độ trễ trung vị sau khi nạp chỉ mục, không tính thời gian vẽ giao diện, là 4 ms với luật cũ, 3 ms với ngoại tuyến mới và 1,96 giây với Qwen. Chênh lệch ở mức mili giây có thể do bộ nhớ đệm. Trên bộ này ngoại tuyến mới đạt cùng kết quả với bản kết hợp. Chưa có bằng chứng rằng thêm Qwen làm tăng độ chính xác so với luật đã cải tiến. Cần một đợt chấm mù do người khác soạn, đặc biệt cho câu có nhiều thực thể, nhiều giới hạn thời gian hoặc hơn một lần trích dẫn.

## Chạy lại

Từ thư mục Research-Atlas-Public, sau khi kích hoạt môi trường Python, dùng lệnh đầu để chạy mô hình thật và ghi một báo cáo mới. Lệnh thứ hai phát lại JSON đã lưu mà không gọi mô hình.

```sh
python scripts/audit_qwen_plans.py --model qwen3.5:4b --output /tmp/atlas-plans.json
python scripts/audit_qwen_plans.py --replay evaluation/vi_planner_results.json
RA_OFFLINE=1 python -m pytest tests/test_qwen_planner.py -q -p no:cacheprovider
```

Trong chương trình so sánh, luật ban đầu dùng cùng bộ dữ liệu, tắt bộ lập kế hoạch mới và không gọi mô hình. Ngoại tuyến mới bật các tuyến truy xuất bổ sung. Chế độ kết hợp gọi mô hình thật trên cùng câu hỏi. Bản phát lại chỉ xác nhận thực thi và chấm điểm trên phản hồi đã lưu.
