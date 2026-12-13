# Nghiệm thu câu trả lời Qwen3.5-4B trên GraphRAG V2

Tập ứng dụng gồm 3.155 bài. Chatbot giữ kết quả truy xuất đã lọc, hiển thị câu trả lời ngắn rồi đưa phần chứng minh thành từng bước có thể kiểm.

## Cách tổng hợp bằng chứng

- **Câu tìm bài.** Tầng tìm kiếm giữ thứ tự Paper ID từ embedding hoặc BM25. Bước trả lời nêu bài đứng đầu, venue và năm. Đoạn abstract có tọa độ ký tự, được sao đúng từ văn bản nguồn. Với tìm kiếm theo nghĩa, embedding xếp các đoạn trong tối đa bốn bài đầu. Luật thưởng đoạn mô tả cách làm và từ khóa khớp giúp giảm câu bối cảnh. Qwen chọn một trong các đoạn đã lọc có điểm gần nhau. Nếu chỉ có một đoạn đủ tốt, backend dùng trực tiếp. Các bài còn lại nằm trong mục bài liên quan.
- **Đường đồng tác giả.** Bộ tìm đường xác định thứ tự 1–4 hop trước, lọc năm và venue theo bài. Mỗi hop có ít nhất một bài hiện diện cả hai tác giả trên byline. Với hop có nhiều bài, Qwen có thể chọn một bài đại diện trong chính nhóm đó. Câu trả lời luôn giữ đủ hop. Mỗi bước gắn nhãn `[S1]`, `[S2]` và Paper ID. Giao diện đặt liên kết mở bài ngay dưới bước và thu sơ đồ vào phần xem thêm.
- **Trích dẫn.** Dùng hai đầu mút của `CITES_PAPER` và mã citation event. Tách bài gốc `[Gốc]` khỏi bài kết quả. Câu “ai trích dẫn bài này” và câu “bài này trích dẫn ai” hiển thị chiều khác nhau. Phần bằng chứng có DOI/arXiv khi nguồn có và giữ mã sự kiện để tra lại.
- **Khi model thiếu căn cứ.** Câu cần làm rõ hoặc thiếu bằng chứng dừng ở bước truy xuất. Với câu có dữ kiện, Qwen chỉ chọn ID đã cấp. ID lạ hoặc ID của hop khác bị từ chối. Nếu model bỏ sót một nhóm hoặc Ollama mất phản hồi, backend dùng bằng chứng đã kiểm của nhóm đó.

Cách này kế thừa kho dữ kiện và cơ chế bổ sung fact bắt buộc của GraphRAG dự án gốc. Điểm khác ở V2 là gắn bài trực tiếp trên từng cạnh và giữ trích đoạn theo tọa độ nguồn. Phần hiển thị là dấu vết truy xuất có thể kiểm lại trên đồ thị. [Mã GraphRAG bản Public](../src/research_atlas/chat.py) · [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Thiết kế đánh giá

- Kiểm đầu cuối từ câu hỏi tiếng Việt, qua nhận diện thực thể và bộ lọc, tới câu trả lời, danh sách nguồn và từng bước bằng chứng. Dùng bộ 24 câu tìm bài và 29 câu đồ thị đã khóa của đợt trước. Bổ sung ba câu hai hop có nhiều lựa chọn bài cho ít nhất một cạnh để kiểm hành vi chọn nguồn thật của Qwen.
- Với câu tìm bài, đo bài tham chiếu ở vị trí đầu và trong các nguồn hiển thị. Kiểm lại URL, trích đoạn và tọa độ thực tế. Thêm bài kiểm nhỏ trên mười câu, với các cụm thông tin dự kiến phải cùng xuất hiện trong một đoạn nguyên văn. Bộ cụm này dùng đo chất lượng chọn đoạn trên mẫu, chưa thay thế việc chấm đầy đủ ý nghĩa của câu trả lời.
- Với đường cộng tác, kiểm đúng hai đầu, đúng số hop theo đồ thị dựng độc lập từ byline, đúng nối tiếp và mọi bài hỗ trợ phải chứa hai tác giả của cạnh. Với trích dẫn, đối chiếu đúng chiều, nguồn hiển thị và citation event đã lưu. Kiểm các ca thiếu nguồn, model trả sai nhóm và model bỏ sót dữ kiện.
- So sánh thử đoạn lexical cũ, pilot Qwen chọn đoạn và bản lọc đoạn cuối trên cùng câu hỏi. Vì pilot được đọc trước khi tinh chỉnh, kết quả cuối trên mười mẫu đoạn được xem là kiểm hồi quy sau tối ưu.

[Bộ câu hỏi nội dung](../evaluation/focus3155_vietnamese_content.json) · [Bộ câu hỏi quan hệ](../evaluation/focus3155_new_graph_questions.json) · [Ba câu chọn bằng chứng và mười tham chiếu đoạn](../evaluation/focus3155_answer_checks.json)

## Kết quả đầu cuối

| Điều kiện | Kết quả |
| --- | ---: |
| Bài tham chiếu đứng đầu / xuất hiện trong nguồn hiển thị | 21/24 · 24/24 |
| Câu tìm bài có nguồn và tọa độ trích đoạn hợp lệ | 24/24 |
| Đường cộng tác đúng và có bài hỗ trợ cho mọi hop | 15/15 |
| Câu trích dẫn đúng chiều và có citation event khớp | 12/12 |
| Ca thiếu căn cứ dừng trước bước gọi Qwen | 5/5 |
| Trích đoạn đủ chi tiết trong bộ hồi quy | 10/10 |
| Câu kiểm bổ sung theo mã bài, cơ quan, đường đi và trích dẫn | 16/16 |

Bộ bổ sung đối chiếu 76 lượt cạnh với các bản ghi nguồn, gồm dòng tác giả, cơ quan, đoạn khớp nhãn chủ đề và tài liệu tham khảo. Mốc 7/10 là kết quả trước khi nâng bộ chọn trích đoạn. Kiểm chỉ dùng BM25 đạt 6/24 câu tìm bài theo mô tả và 15/15 câu tìm đường. Các tỷ lệ này đo trên bộ hồi quy đã khóa.

Ví dụ đường hai hop từ **Jian-Yun Nie** đến **Chenyang Wang** có trung gian **Weizhi Ma**. Bước 1 dẫn bài đồng tác giả của Jian-Yun Nie và Weizhi Ma. Bước 2 dẫn bài đồng tác giả của Weizhi Ma và Chenyang Wang. Kiểm giao diện xác nhận hai nút mở bài đi đúng URL của hai bước. [Bài hỗ trợ bước 1](https://arxiv.org/abs/2406.13996) · [Bài hỗ trợ bước 2](https://arxiv.org/abs/2206.12811)

Kiểm riêng câu hỏi về xử lý dữ liệu thưa từ arXiv:1603.02754 trả đúng bài XGBoost và câu trong abstract mô tả thuật toán `sparsity-aware`. Khi truy vấn bằng ID, nguồn vẫn gắn với chính bài đó. Bài đầy đủ có thể được mở từ nút nguồn để đọc chi tiết.

[Kết quả đầu cuối từng câu](graphrag_answer_end_to_end.json) · [Kiểm trích đoạn và bằng chứng từng cạnh](graphrag_passage_multihop.json)

Lệnh tái chạy sau khi bật Ollama và có chỉ mục embedding:

```bash
.venv/bin/python scripts/audit_answer_v2.py --live
.venv/bin/python scripts/audit_passage_multihop_v2.py --live
```
