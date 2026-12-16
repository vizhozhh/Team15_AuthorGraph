# Hỏi đáp ngoại tuyến trên Focus3155

[Qwen lập kế hoạch truy xuất và so sánh 30 câu tiếng Việt](QWEN_PLANNER.md)

Ngày 16/12/2026 · [Bộ kiểm thử](../tests/test_offline_focus.py) · [Bộ định tuyến](../src/research_atlas/offline.py) · [Đối chiếu định danh](IDENTITY_HISTORY.md) · [Kiểm chứng multi-hop trên câu hỏi mới](MULTIHOP_TRANSFER.md)

Trong **Hỏi đáp GraphRAG → Cài đặt chatbot**, chọn **Không dùng API**. Cũng có thể khởi chạy bằng lệnh sau.

```sh
RA_OFFLINE=1 python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517
```

| Câu hỏi hoặc biến thể | Kết quả đối chiếu |
| --- | --- |
| ổng Filip s yu có bao nhiêu bài | Philip S. Yu, 38 bài riêng biệt. Có tên chuẩn và danh sách đầy đủ trong Kiểm chứng. |
| Ji-Rong Wen đã công bố những bài báo nào? | 11 bài, 10 + 1 qua hai ID. ORCID 0000-0002-9777-9676, OpenAlex A5025631695. Năm 2024 có 2 bài. |
| Wei Wang có bao nhiêu bài? | Yêu cầu phân biệt hồ sơ. |
| Năm 2023, kho bài báo tập trung vào những chủ đề nào? | Trong 378 bài, Deep Learning 79, Representation Learning 52 và Recommender Systems 48. Một bài có thể có nhiều nhãn. |
| Có bao nhiêu tác giả và cơ quan? | 12.817 hồ sơ gốc, 1.665 cơ quan trên bài. Có 1.719 nút tổ chức khi tính thêm 54 cấp trên. |
| Năm nào nhiều bài nhất? | Năm 2024 có 521 bài trong kho, riêng KDD có 292 bài. Đây là số bản ghi của tập chọn. |
| Với bài toán sequential decision making, các bài báo áp dụng kỹ thuật gì? | 8 tóm tắt nhắc cụm từ, 7 có mô tả phương pháp theo mẫu trích xuất. Riêng 2024 có 4. TimeSHAP chỉ được dùng làm đối chứng bối cảnh. |
| Với bài toán anomaly detection hoặc node classification, các bài báo áp dụng kỹ thuật gì? | Hỏi riêng từng bài toán, có 5 và 3 cặp ứng viên cùng câu được cả hai lượt AI ủng hộ. |

Câu hỏi về tên ưu tiên khớp chính xác. Nếu thiếu kết quả và có dấu hiệu hỏi tác giả hoặc công bố, hệ thống giữ nguyên họ, kiểm chữ cái đệm và dùng SequenceMatcher trên tên và họ tên đầy đủ. Hai ứng viên gần điểm nhau cần chọn lại. Gộp hồ sơ khi thỏa điều kiện định danh nêu trong báo cáo, đếm theo mã bài duy nhất. Người dùng vẫn ghim được ID cụ thể.

Với ra quyết định tuần tự, đường được dựng tại thời điểm truy vấn từ hai đoạn có vị trí ký tự trong cùng bài. Ví dụ [RELIEF](https://arxiv.org/abs/2408.03195) mô tả trong một câu việc đưa prompt vào đồ thị dưới dạng bài toán ra quyết định tuần tự và dùng học tăng cường để tối ưu. Nhãn **Cùng tóm tắt** cho biết hai trích đoạn ở các câu khác nhau, cần đọc thêm để kết luận kỹ thuật áp dụng trực tiếp. Đây là truy xuất theo mẫu văn bản. Chưa có cạnh ngữ nghĩa được người chấm xác nhận cho các liên kết mới này.

Đã thử 4 câu trên trình duyệt, thêm 15 lượt qua Streamlit AppTest khi chặn socket và kiểm lại đường dẫn, tiêu đề cùng vị trí đoạn trích. Không cần gọi API để trả lời các câu mẫu. Kiểm lại bằng các lệnh sau.

```sh
RA_OFFLINE=1 python -m pytest tests/test_offline_focus.py tests/test_multihop.py -q
python scripts/audit_passage_multihop_v2.py --output reports/offline_multihop.json
```
