# Chấm AI và mở rộng chứng cứ Focus3155

Cập nhật 16/12/2026. [Ma trận đồng thuận](ai_comparison.json) · [Kết quả kiểm từng đoạn](review_text_audit.json) · [Đối chiếu Neo4j](review_cypher.json) · [Danh sách bài cần rà soát chủ đề](topic_review_queue.json)

## Phạm vi chấm

Đã ghép hai tệp kết quả theo mã phiếu gắn với nội dung, kiểm 65 lô mỗi bên với hai ZIP ban đầu và các tệp trả lời từng lô. Mỗi bên đủ 1.282 phiếu có lý do, không trùng mã. Tệp chỉ xác định bên A và B. Chưa có chứng cứ về tên phiên bản model hay tính độc lập của hai phiên. Nhãn người được quản lý riêng.

| Nhóm | Phiếu | Cùng ủng hộ | Cùng bác | Bất đồng | Đều chưa đủ căn cứ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Method → Dataset | 20 | 17 | 2 | 1 | 0 |
| Method → Task | 162 | 143 | 7 | 12 | 0 |
| Chủ đề | 200 | 149 | 40 | 11 | 0 |
| 14 quan hệ lịch sử | 700 | 0 | 50 | 0 | 650 |
| Định danh | 100 | 0 | 0 | 0 | 100 |
| Cầu nối | 100 | 0 | 0 | 0 | 100 |
| **Tổng** | **1.282** | **309** | **99** | **24** | **850** |

Cả 182 phiếu ngữ nghĩa nằm trong Focus. Hai bên cùng kết luận ở 169/182 phiếu (92,86%), trong đó 160 cặp được cả hai ủng hộ (87,91%). Cohen’s κ = 0,545 trên hai nhãn. Riêng Dataset có κ = 0,773 và Task có κ = 0,505. A ủng hộ 162 cặp, B ủng hộ 171 cặp. Tỷ lệ cùng ủng hộ không đo được precision hay recall. Cần người phân xử và mẫu có nhãn cả những cặp hệ thống bỏ sót.

1.100 phiếu còn lại là mẫu Base5000. Chỉ 93/200 phiếu chủ đề trùng mã bài Focus. Trong 93 phiếu đó có 79 cùng ủng hộ, 9 cùng bác và 5 bất đồng. Đã tách riêng 14 bài cần kiểm, giữ nguyên toàn bộ 3.155 bài. Không ngoại suy tỷ lệ từ mẫu này cho cả tập.

## Kiểm 50 quan hệ bị bác

Cả 50 phiếu bị bác thuộc lớp lưu lịch sử `legacy_only`, gồm 25 COLLEAGUE_OF và 25 FORMER_SAME_ORG. Đã truy ngược mã cạnh và mã tổ chức trong SQLite, dựng lại tập năm ký bài tại đúng tổ chức của mỗi người. Theo năm thực sự quan sát, cả 50 trường hợp có loại quan hệ khác nhãn lịch sử. [Đối chiếu từng cặp](review_context.json) cho thấy 32 trường hợp có đủ dữ liệu ở Focus và đã đúng loại, số năm, bài nguồn. 18 trường hợp thiếu quan sát của ít nhất một bên, đều không có cạnh tương ứng ở Focus. Bản lịch sử được giữ nguyên để truy nguyên.

650 phiếu quan hệ còn lại, 100 định danh và 100 cầu nối đều thiếu căn cứ theo cả A lẫn B. Tỷ lệ đồng thuận tuyệt đối trên các nhóm này có thể chỉ phản ánh việc cùng thiếu chứng cứ. Chưa thể dùng nó làm điểm đánh giá đồ thị.

## Toàn văn và GraphRAG

[Danh mục](fulltext_review.json) gồm 180/182 bài có cặp ngữ nghĩa, trong đó 175 HTML và 5 PDF. Đã đối chiếu 178 tiêu đề sau chuẩn hóa. Hai trường hợp 2004.04512 và 2512.16046 dùng mã arXiv, tác giả và từ trong tiêu đề, cần lưu ý khác biệt phiên bản. Chưa tìm được bản toàn văn mở phù hợp của SEAL (W3081199232) và TransJury (W4206174631). Hai bài này vẫn có dẫn chứng ban đầu. Cả 22 ca ngữ nghĩa bất đồng hoặc bị bác đều có toàn văn.

Đã tải theo ID từ arXiv, kiểm các đường dẫn mở trong OpenAlex, đối chiếu thêm bản công khai của tác giả tại [Amazon Science](https://cdn.amazon.science/73/1b/ed83221c4ba7914b93a8af32fb0d/exploiting-intent-evolution-in-e-commercial-query-recommendation.pdf), [Emory](https://www.cs.emory.edu/~kshu5/files/BigDataMDAWS.pdf) và [NSF](https://par.nsf.gov/servlets/purl/10344605). Theo [hướng dẫn arXiv](https://info.arxiv.org/help/bulk_data.html), bản toàn văn để ở bộ nhớ đệm cục bộ và dẫn người đọc về nguồn. 175 HTML mới trùng một bài với 15 HTML cũ. Sau gộp có 189 HTML và 5 PDF riêng, tổng 194/3.155 bài. [Chỉ mục HTML](../data/social/html_index.json) lưu 655 lượt từ khóa tự khai của 162 bài.

Quy trình tìm câu có cả hai tên hoặc bí danh theo đúng loại, loại vùng tóm tắt và thư mục tài liệu tham khảo trong HTML, ưu tiên phần phương pháp và thực nghiệm. PDF bỏ trang đầu để giảm trùng tóm tắt. Mỗi đoạn tối đa 25 từ, có URL, định vị đoạn hoặc trang, vị trí trong khối văn bản đã chuẩn hóa và SHA-256. Đọc lại 180 tài liệu xác nhận 93 đoạn bổ sung khớp chính xác. Trong đó có 87 đoạn thuộc cặp được cả hai ủng hộ, 4 bất đồng và 2 bị bác. Hai tên cùng xuất hiện là căn cứ để đọc lại. Chưa thể tự kết luận vai trò phương pháp hay mục đích sử dụng dataset.

Ví dụ, A và B bất đồng về IVAE và BestBuy vì tên nền tảng cũng là tên tập dữ liệu. [Bảng dữ liệu trong bài ở trang 6](https://cdn.amazon.science/73/1b/ed83221c4ba7914b93a8af32fb0d/exploiting-intent-evolution-in-e-commercial-query-recommendation.pdf#page=6) và [thí nghiệm trang 11](https://cdn.amazon.science/73/1b/ed83221c4ba7914b93a8af32fb0d/exploiting-intent-evolution-in-e-commercial-query-recommendation.pdf#page=11) ủng hộ cách hiểu BestBuy là tập dữ liệu được dùng trong so sánh. Giữ nguyên hai nhãn ban đầu để người chấm có thể đối chiếu.

**Quy tắc hiển thị.** Giữ 182 cặp ứng viên trong dữ liệu `data/reviewed/` (Neo4j chỉ còn các cạnh `MENTIONS_*`, các cạnh `CANDIDATE_*` mang nhãn AI đã bỏ khỏi Neo4j vì đồ thị suy luận không dùng). Mặc định chỉ 160 cặp cùng được ủng hộ được đưa vào câu trả lời khẳng định ở nhánh ngữ nghĩa. Nếu chỉ có ca cần rà soát, giao diện báo thiếu căn cứ và đưa bài để đối chiếu. Hộp Kiểm chứng hiển thị nhãn AI, trích đoạn gốc và đường dẫn bổ sung nếu có. [Kiểm truy xuất](semantic_audit.json) xác nhận 160 cặp qua 320 bước, 22 ca được tách khỏi kết luận.Các số 160 cặp, 320 bước và 22 ca tính từ `data/reviewed/`. Các phép chiếu mạng và dự báo giữ số liệu cũ.

## Vòng chấm bổ sung

[Gói A](../evaluation/second_review/evidence_A.zip) và [gói B](../evaluation/second_review/evidence_B.zip) có 922 phiếu mỗi gói, chia thành 173 lô, mã hóa ID lại theo chứng cứ. Chưa gửi ra ngoài và chưa có kết quả vòng hai. Phiếu cũ, nội dung nhận xét và tên người chấm không được đưa vào gói. Đợt này tập trung vào 900 phiếu mạng và 22 cặp ngữ nghĩa. 11 bất đồng về chủ đề giữ trong danh sách phân xử riêng.

- 650 phiếu quan hệ có dòng tác giả theo bài. 50 phiếu PART_OF có dòng từ cây tổ chức kế thừa, còn thiếu đối chứng ROR độc lập. Trong 200 phiếu liên quan trích dẫn có 144 phiếu tìm được sự kiện hoặc bản ghi tác giả tài liệu tham khảo, 56 phiếu còn thiếu. Trường hợp có bản ghi vẫn phải kiểm đủ chiều, trọng số và mã công trình.
- 200 phiếu định danh và cầu nối có thêm bằng chứng ký bài, tổ chức, cộng tác viên và mã ngoài khi có. Tên trùng và bậc cao chưa đủ để xác nhận một người.
- Cả 22 cặp ngữ nghĩa có đoạn mới. Sáu đoạn nhắc cả hai tên, 14 chỉ khớp phương pháp và hai chỉ khớp đối tượng. Khi thiếu bằng chứng, chọn uncertain.

## Tái lập

Bản Public đã có dữ liệu dẫn xuất để chạy offline. Để làm lại ở máy có bộ trả lời riêng, bộ nhớ đệm và thư mục BTL gốc, cài requirements.txt và requirements-projections.txt. Đường dẫn sau tính từ Research-Atlas-Public. Các lệnh fetch chỉ cần cho nguồn thiếu trong bộ nhớ đệm. Nội dung trực tuyến có thể thay đổi phiên bản.

```bash
python scripts/merge_ai_review.py
python scripts/fetch_review_text.py
python scripts/fetch_review_oa.py ../BTL-V2
python scripts/fetch_review_alternates.py
python scripts/build_review_text.py
python scripts/review_round2.py --base ..
python scripts/verify_review_text.py
python scripts/audit_semantic.py
python scripts/load_focus3155_neo4j.py
python scripts/load_focus3155_neo4j.py --verify-only
python scripts/check_focus_queries.py
python -m pytest tests -q -p no:cacheprovider -rs
```

Hai bộ kết quả vòng đầu nằm tại `review_A_results_merged.jsonl`, `review_B_results_merged.jsonl` cùng thư mục từng lô. Phiếu đã ghép và 24 bất đồng nằm trong `.local_review/ai/paired.jsonl` và `.local_review/ai/adjudication.jsonl`. Khi nhận đủ hai kết quả mới, dùng `python scripts/review_round2.py --compare A2.jsonl B2.jsonl` với bản ánh xạ cục bộ của đúng vòng. Kết quả lưu riêng trong `.local_review/ai/round2_summary.json`.
