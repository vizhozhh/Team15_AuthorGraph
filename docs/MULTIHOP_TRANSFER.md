# Multi-hop trên Focus3155 · 16/12/2026

[Qwen lập kế hoạch truy xuất và so sánh 30 câu tiếng Việt](QWEN_PLANNER.md)

**Kết luận.** Chatbot dùng luật để hiểu hướng hỏi và nối tên bài toán với thực thể. Sau đó nó duyệt cạnh thực của bản đồ thị cục bộ để tìm bài trung gian và đối tượng cần trả lời. Kết quả phụ thuộc vào các cạnh. Khả năng tự chọn một chuỗi quan hệ hoàn toàn mới bằng mô hình ngôn ngữ vẫn chưa được kiểm chứng.

## Một câu có thể tự kiểm

Hỏi “Ai là tác giả của bài trích dẫn nghiên cứu về phát hiện bot mạng xã hội?” trong [chế độ ngoại tuyến](OFFLINE_QA.md). Trong phần Kiểm chứng, chọn đường có Buyun He.

1. Từ bài toán Social Bot Detection, đi ngược cạnh `MENTIONS_TASK` đến [SeBot, 2405.11225](https://arxiv.org/abs/2405.11225). Đối chiếu cụm từ và vị trí trong bài.
2. Đi ngược `CITES` đến [2506.00989](https://arxiv.org/abs/2506.00989). Bản ghi trích dẫn có bài thứ hai là bên trích dẫn. Chứng cứ là metadata trích dẫn, chưa cho biết lý do tác giả trích dẫn.
3. Đi ngược `AUTHORED` từ bài thứ hai đến Buyun He. Kiểm tên trong danh sách tác giả của chính bài thứ hai.

Trong kho có hai bài trích dẫn tương ứng 12 đường đến tác giả. Xóa thử một cạnh trích dẫn còn 6 đường. Xóa riêng một cạnh tác giả còn 11. Xóa liên kết với bài toán còn 0. Các phép thử chạy trên bản sao trong bộ nhớ.

Với câu “Nhóm nghiên cứu về điền khuyết chuỗi thời gian đa biến thuộc trường nào?”, có 4 đường qua [2409.09930](https://arxiv.org/abs/2409.09930) đến The University of Osaka. Thay chứng cứ của một cạnh cơ quan bằng mã bài khác chỉ còn 3 đường. Đây là cơ quan ghi nhận khi công bố.

## Mức bằng chứng

- **Đồ thị**. [Bộ truy vấn](../src/research_atlas/task_paths.py) nhận tên từ nhãn, bí danh và từ điển tiếng Việt. Từ Task, đi ngược đến Paper rồi tìm phương pháp, tác giả, tổ chức theo bài, chủ đề, bài trích dẫn theo hai chiều hoặc tác giả của bài trích dẫn. Mỗi cạnh phải có bằng chứng cùng mã bài. Cặp ngữ nghĩa cần hai lần chấm AI cùng ủng hộ và vẫn chờ người xác nhận.
- **Gợi ý văn bản**. Nếu chưa có nút bài toán trong tập cặp, hai thực thể CRF có thể cùng nằm trong một câu có dấu hiệu liên hệ. Ví dụ PatchSTG trong 2412.09972 và LLMs trong W4406495731. Giao diện ghi rõ nguồn văn bản. Không ghi thêm cạnh vào Neo4j. Câu hỏi ra quyết định tuần tự vẫn có nhánh dùng mẫu tóm tắt riêng.
- **Thiếu bằng chứng**. Khi cạnh bị thiếu, cặp chưa đồng thuận hoặc nguồn sai bài, đường bị loại. Một danh sách các khâu xử lý, phương pháp đối chứng hay phép so sánh trong tóm tắt cũng chưa đủ. Việc từ chối có nghĩa là truy vấn này chưa tìm được bằng chứng đạt tiêu chí trong kho.

## Kết quả kiểm ngoại tuyến

| Bộ câu hỏi | Lần đầu | Sau sửa | Đồ thị | Gợi ý văn bản | Từ chối |
| --- | --- | --- | --- | --- | --- |
| [Phát triển](../evaluation/vi_task_paths.json) | 5/21 | 21/21 | 14 | 2 | 5 |
| [Chuyển sang bài toán khác](../evaluation/vi_task_transfer.json) | 13/15 | 15/15 | 12 | 0 | 3 |
| [Biến thể và phản ví dụ](../evaluation/vi_task_variants.json) | Kiểm theo đợt | 13/13 | 8 | 0 | 5 |
| [Tên bài toán mới sau khi sửa](../evaluation/vi_task_unseen.json) | 6/6 | 6/6 | 6 | 0 | 0 |

[Bản ghi trước sửa](../evaluation/vi_task_baseline.json) kiểm từ khóa và sự có mặt của nguồn yêu cầu hoặc từ chối. Trong 5 ca đạt ban đầu có 4 lần từ chối và 1 lần tìm đúng nguồn bằng văn bản. Hai ca chuyển miền sai do thiếu từ bổ nghĩa “tài chính” và “bền vững”. Sáu câu cuối dùng lời hỏi tiếng Việt và tên kỹ thuật tiếng Anh có sẵn trong kho, không thêm quy tắc riêng cho sáu tên này.

[Bản ghi sau sửa](../evaluation/vi_task_results.json) kiểm đúng tập mã nguồn, từ khóa, loại đường, số bước, hướng cạnh và nguồn theo bước. Câu KDD 2024 về bất thường chuỗi thời gian ban đầu yêu cầu PeFAD, sau đối chiếu bổ sung cả TSINR (2411.11641) vào tập đáp án. Có **124 đường trên đồ thị với 299 lượt cạnh**, thêm **2 đường minh họa văn bản với 4 lượt liên kết**. Đây là lượt kiểm lặp theo từng câu, không phải số cạnh phân biệt của toàn kho.

[Bộ kiểm](../scripts/audit_task_paths.py) còn thử 14 lần xóa hoặc thay bằng chứng và đối chiếu ba cách hỏi trên 120 nhãn chuẩn hóa. Cả 360 truy vấn trả đúng tập mã bài theo bảng đối chiếu, gồm 107 nhãn có kết quả và 13 nhãn bị giữ lại. Phép đo này kiểm tính nhất quán với dữ liệu đầu vào.

Các câu do người phát triển bộ kiểm soạn từ dữ liệu hiện có. 55/55 là kết quả hồi quy nội bộ. Cần người chấm độc lập để ước tính độ chính xác ngoài mẫu, nhất là cách diễn đạt thuần Việt, nghĩa phủ định, điều kiện thời gian đặt trên bài trích dẫn và câu có nhiều ràng buộc. Bộ kiểm chưa đo Qwen trực tuyến, độ đầy đủ ngoài kho hay mọi tuyến GraphRAG.

## Chạy lại từ thư mục Research-Atlas-Public

```sh
RA_OFFLINE=1 python scripts/audit_task_paths.py
RA_OFFLINE=1 python -m pytest tests/test_task_paths.py -q -p no:cacheprovider
RA_OFFLINE=1 python scripts/audit_passage_multihop_v2.py --output /tmp/ra-multihop.json
```

Lệnh đầu ghi lại kết quả JSON. [Kiểm thử ứng dụng](../tests/test_task_paths.py) chặn kết nối socket, hỏi liên tiếp 5 câu trong Streamlit và thử làm sai vị trí trích đoạn hoặc nút đích.
