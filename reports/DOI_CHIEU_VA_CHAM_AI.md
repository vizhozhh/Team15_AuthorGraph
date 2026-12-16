# Đối chiếu hiện trạng Research Atlas Public và hướng dẫn chấm bằng AI

Cập nhật ngày 16/12/2026. Phạm vi là bản Public cục bộ và dữ liệu tiền thân dùng để đối chiếu. Chưa kiểm trực tiếp slide Canva hoặc số liệu của nhóm 12.

## Các nhận xét trong ảnh thứ nhất

| Mục | Tình trạng | Kết quả kiểm |
| --- | --- | --- |
| 1. Nạp cạnh NLP | Đã tích hợp ở mức ứng viên | [Neo4j](neo4j_focus3155.json) có 325 nút ngữ nghĩa đã chuẩn hóa và 647 cạnh ứng viên. 101 cạnh chỉ biểu thị lượt nhắc, 364 cạnh nối bài với hai thực thể, 182 cạnh nối phương pháp với đối tượng. Chưa thể gọi cả 647 cạnh là quan hệ thực nghiệm. |
| 2. Chạy trên 3.155 bài | Đã phủ hết ID, giới hạn độ sâu | [Kết quả trích xuất](../data/semantic/manifest.json) có 1.433 bài xét một cặp, 1.619 bài chỉ xét một thực thể và 103 bài chỉ sàng lọc tiêu đề bằng Qwen. CRF đã chạy trên tiêu đề và tóm tắt. 182 cặp giữ lại có 94 câu từ abstract và 88 từ tiêu đề. |
| 3. Người chấm và precision/recall | Đã ghép hai lượt AI, chờ chấm người | [Kết quả](AI_VA_BANG_CHUNG.md) có 160/182 cặp được hai bên ủng hộ. Chưa đo precision/recall độc lập. |
| 4. Từ điển và bí danh | Đã triển khai theo loại | [10 nhóm đã gộp](social_focus3155.json), gồm sáu cách viết GNN. Đã bổ sung bí danh theo ROR cho 12 tổ chức. 28 ID ngoài trùng giữa các tác giả đang chờ rà soát. |
| 5. NER học máy | Đã có | [CRF trên SciER](scier_ner.json) đạt micro F1 test 0,6895 và khác miền 0,5870. Không áp điểm này cho Focus. [Bước từ khóa spaCy](../crawl/09_extract_keywords.py) tắt NER phổ thông. Chưa thấy đầu ra chạy lại KeyBERT cho tập Public. |
| 6. FastRP, UMAP và gợi ý | Đã có | [Bản đồ](../data/social/topic_map.json) và ba gợi ý theo cosine 512 chiều trong trang Xu hướng. |
| 7. Fisher và Benjamini–Hochberg | Đã có | [Dashboard](../src/research_atlas/trends_ui.py) tính p và q trên 21 chủ đề từng hội nghị, từng cặp kỳ. |
| 8. HTML và từ khóa tác giả | Một phần | [Chỉ mục](../data/social/html_index.json) có 189 HTML, 162 bài có 655 lượt từ khóa. Bổ sung 5 PDF. |
| 9. Phân công | Chưa xác nhận | Chưa thấy bảng phân công từng thành viên trong hồ sơ Public được kiểm. Cần nhóm xác nhận trước khi đưa vào slide. |

## Các con số nên dùng khi trình bày

- CSV tiền thân gồm 1.863.829 dòng của 14 bảng cạnh. [Base5000](neo4j_base5000_restore.json) sau tái dựng có 231.307 nút và 2.253.543 cạnh thuộc 18 loại, bao gồm tài liệu tham khảo mở rộng.
- **Focus3155 Public** có 18.037 nút, 504.446 cạnh thuộc 22 loại trong scope focus3155. Đã đếm trực tiếp ở Neo4j, kết quả khớp [báo cáo](neo4j_focus3155.json).
- Lớp nền có 81.833 cạnh thuộc 5 loại gồm COAUTHOR_WITH (41.630), AFFILIATED_WITH (16.659), AUTHORED (16.988), HAS_TOPIC (4.450), CITES (2.106). CITES ở đây đi từ Paper đến Paper. Trong Base5000, CITES nối hai Author và CITES_PAPER mới là quan hệ trích dẫn giữa hai Paper.
- Sáu loại bổ sung gồm MENTIONS_METHOD (182), MENTIONS_TASK (162), MENTIONS_DATASET (20), CANDIDATE_MENTION (101), CANDIDATE_USED_FOR (162), CANDIDATE_USES_DATASET (20). [Quy trình kiểm](SEMANTIC_FOCUS3155.md) tách tiền huấn luyện khỏi đánh giá. Cùng bài có thể tạo nhiều cạnh. 182 cặp đến từ 182 bài riêng, khoảng 5,77% tập chính.
- [11 loại trong ảnh](SOCIAL_FOCUS3155.md) đã có trên Focus, gồm 421.966 cạnh. Trọng số cộng tác cơ quan tính theo bài Focus riêng biệt.

## Hướng dẫn tái lập vòng chấm AI ban đầu

Dùng hai phiên mới, không chung lịch sử hay câu trả lời. Có thể đặt A cho Astra 6.3 và B cho Neon nếu cả hai hỗ trợ đọc văn bản. Ghi phiên bản thực tế của từng mô hình và ngày chạy. Không dùng phiên đã xây pipeline làm bên chấm mù. Hai mô hình có thể chia sẻ thiên lệch. Chỉ báo đây là đối chiếu AI.

1. Gửi riêng [pilot A](../evaluation/ai_review/pilot_A.md) và [pilot B](../evaluation/ai_review/pilot_B.md) cho từng bên. Mỗi tệp chứa hướng dẫn và cùng 20 cặp với mã, thứ tự khác nhau, gồm 10 Dataset và 10 Task. Có thể yêu cầu “Đọc hướng dẫn trong tệp và trả đúng 20 dòng JSONL. Thiếu căn cứ thì đánh dấu uncertain.” Tập thử cân bằng để kiểm cách hiểu tiêu chí, không đại diện tỷ lệ thật.
2. Nếu tiếp tục, dùng [gói A](../evaluation/ai_review/review_A.zip) và [gói B](../evaluation/ai_review/review_B.zip). Mỗi gói có đủ 1.282 phiếu. Giải nén nếu mô hình không mở được ZIP. Nạp hướng dẫn và từng lô tối đa 20 dòng. Bản thử là lô 00_pilot, không đếm lại. Chấm thêm các tệp semantic để đủ 182 cặp. Đừng dùng kết quả thử để sửa hệ thống rồi gọi cùng mẫu đó là test độc lập.
3. Các tệp topic, relations, identity và bridges là 1.100 phiếu Base5000 cũ. Chấm riêng theo mục đích. Nhiều phiếu chỉ có mã bài, không có đủ byline hoặc thông tin gốc để kiểm. Gắn uncertain khi thiếu dữ liệu, cần người đối chiếu nguồn.
4. Mỗi bên ghép JSONL đã trả theo lô vào tệp riêng. Đặt tệp dưới `.local_review/ai/` để loại khỏi bản phát hành. Chạy từ thư mục Public.

```bash
python scripts/ai_review.py --compare .local_review/ai/A.jsonl .local_review/ai/B.jsonl
```

Công cụ từ chối sai phiên bản phiếu, trùng ID hoặc hai bên trả khác tập. Kiểm số paired vì hai bên có thể cùng bỏ sót. Báo cáo `.local_review/ai/summary.json` gồm tỷ lệ đồng thuận và Cohen’s κ trên ca cả hai đưa ra quyết định, số ca uncertain riêng, các ca bất đồng hoặc bị bác để phân xử. κ để trống nếu không xác định được. Không ghi vào kho nhãn người. Tạo lại gói bằng `python scripts/ai_review.py`.

**Để đo chất lượng thật**, hai thành viên am hiểu chủ đề đọc độc lập trước khi xem ý kiến AI. Người thứ ba phân xử. Đánh giá precision của 182 cặp theo từng loại và kiểm ngẫu nhiên cả các ca hai AI cùng đồng ý. Muốn đo recall, khóa mẫu bài mới gồm cả bài không có dự đoán, cho người đọc liệt kê hết cặp đúng trong tiêu đề và tóm tắt trước khi mở kết quả máy. So sánh cùng đơn vị (bài, phương pháp, loại quan hệ, đối tượng) và quy tắc bí danh đã thống nhất. Vì hệ thống hiện chỉ giữ tối đa một cặp mỗi bài, việc đếm cả các cặp bỏ sót rất quan trọng.
