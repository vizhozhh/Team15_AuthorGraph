# Báo cáo dữ liệu và đồ thị tri thức Research Atlas V2

**Mạng lưới tác giả và tổ chức nghiên cứu Data Science, Data Mining và Big Data**  
Mốc dữ liệu và triển khai ngày 10/12/2026

## 1. Phạm vi nghiên cứu và dữ liệu chốt

Đồ thị phục vụ khảo sát ai nghiên cứu cùng ai, các cơ quan xuất hiện trên từng công trình, chủ đề được đề cập và hướng trích dẫn. KDD và IEEE BigData là hai nguồn xuất bản trọng tâm. Bài ngoài hai venue có thể góp vào phạm vi khi có dấu hiệu nội dung trực tiếp về Data Mining, Big Data, Data Science hoặc Knowledge Discovery.

| Lớp | Vai trò | Số liệu |
| --- | --- | --- |
| Nguồn kế thừa | Lưu bằng chứng, định danh, 14 bảng quan hệ gốc và lịch sử đối chiếu | 5.000 bài, 1.863.829 dòng cạnh cũ |
| Snapshot Neo4j đã công bố | Đồ thị truy vết gồm bài chính, tài liệu tham khảo, tác giả, cơ quan và chủ đề | 5.000 bài nền + 200 bài bổ sung, 231.307 nút, 2.253.543 cạnh, 18 loại quan hệ |
| **Tập ứng dụng GraphRAG V2** | Tìm kiếm và phân tích mặc định trên máy local | **3.155 bài** có abstract. Gồm 1.923 bài khớp venue, 1.232 bài core có từ khóa miền trong tiêu đề |
| Phép chiếu đồng tác giả của ứng dụng | Dùng cho thuật toán và đường cộng tác. Hai đầu mút có ID nguồn đủ điều kiện | 10.866 tác giả có cạnh, 41.630 cạnh, thành phần lớn nhất 4.233 nút và 20.419 cạnh |
| Trích dẫn giữa bài trong tập | Bằng chứng trích dẫn đã phân giải và đúng chiều | 2.106 sự kiện paper-to-paper |

Tập ứng dụng lấy 2.955 bài trong nền 5.000 và toàn bộ 200 bài bổ sung, dùng các Paper ID từ snapshot gốc. Tên venue hoặc bằng chứng title được giữ trong lý do chọn. Trọng số cạnh đồng tác giả chỉ dùng các bài hỗ trợ còn trong tập và được tính lại theo lát cắt khi hỏi. Tập đã qua kiểm máy toàn bộ bằng chứng của 41.630 cạnh, còn độ chính xác chủ đề theo đánh giá độc lập chưa có nhãn. Hai bài có DOI mâu thuẫn ở snapshot gốc được tách theo Paper ID. Một bài trong số đó nằm trong tập ứng dụng và giữ cờ xung đột. [Manifest tập ứng dụng](../data/focus3155/manifest.json) · [Kiểm nguồn của tập 3.155 bài](focus3155/validation.json)

## 2. Thu thập dữ liệu như thế nào?

| Bước | Cách thực hiện | Kết quả và bằng chứng |
| --- | --- | --- |
| Kiểm kê và khóa nguồn | Giữ 25 tệp đầu vào theo SHA256. Kiểm pilot 200 bài nền + 12 bài bổ sung trước lượt đầy đủ | Dữ liệu nguồn 2015–2026 có bản CSV, byline, reference và 14 bảng quan hệ. Năm 2026 được coi là chưa đầy đủ trong suy luận lịch sử |
| Kiểm arXiv | Tra Atom API theo danh sách ID, lô 30, giữ phản hồi gốc, thời điểm, truy vấn và hash. So tiêu đề và thông tin phiên bản/ngày nộp | Có phản hồi hoặc cache cho 5.000/5.000 ID nền, gồm 3.612 bản ghi arXiv mới trong đợt này |
| Đối chiếu OpenAlex | Tận dụng kho 8.994 Work ID theo hai venue, 12 tầng venue × năm 2020–2025 và dữ liệu snowball. Tra DOI trực tiếp cho phần chưa có | Thêm 949 kết quả tra DOI. Ghép được 2.284/5.000 bài nền qua ID, tương đồng title ≥0,97 và byline overlap ≥0,5 |
| Kiểm độc lập Crossref | Tra trực tiếp 40 DOI, so DOI và title ghép subtitle | 39/40 khớp. Một DOI trỏ cả cuốn kỷ yếu được giữ cờ disputed. Tỷ lệ này chỉ phản ánh phép đối chiếu mẫu DOI/title |
| Bổ sung qua cộng tác | Từ tác giả có ID đã kiểm, đi tới các bài và đồng tác giả liên quan. Ưu tiên phân tầng hai venue/năm, publisher DOI, byline và chứng cứ track | Chọn 200 bài bổ sung. Bài được thêm phải có căn cứ nguồn và điểm nối định danh với nền |
| Chốt phạm vi ứng dụng | Giữ nhóm paper đủ điều kiện venue và bổ sung các bài core có cụm từ miền trong tiêu đề | 3.155 bài có lý do chọn và ID liên kết về cùng snapshot. Dữ liệu supporting và needs_review vẫn có thể tra ở lớp nguồn |

Khử trùng dựa trên arXiv ID, DOI, OpenAlex Work ID và kiểm tiêu đề/byline. Work ID, DOI hoặc bản preprint được ghi bằng crosswalk và cờ xung đột. Thông tin submission year và publication year được lưu riêng. Các chỉ số trong app hiện dùng trường năm của snapshot. Bảng số liệu venue theo thời gian cần ghi rõ quy ước năm và mẫu số trước khi so sánh. [Nhật ký thu thập](base5000/collection.json) · [Phục dựng dữ liệu và đối chiếu Neo4j](../neo4j/README.md)

## 3. Nhận dạng thực thể và làm giàu bằng chứng

| Thực thể | Khóa nhận dạng và cấu trúc |
| --- | --- |
| **Author** | Giữ ID tác giả cũ và crosswalk với ORCID/OpenAlex khi có bằng chứng. Lưu biến thể tên theo byline để tra cứu. Tên trùng yêu cầu chọn ID, và trường hợp thiếu căn cứ giữ mention hoặc cờ review. Phép chiếu cộng tác chỉ dùng ID nguồn đủ điều kiện |
| **Organization** | Chuẩn hóa về ROR khi có, dùng OpenAlex Institution ID có namespace nếu thiếu ROR. Giữ affiliation như quan sát theo tác giả, bài và năm. Tổ chức mẹ/con là quan hệ registry riêng |
| **Paper** | Lưu Paper ID chuẩn hóa, arXiv/DOI/Work ID, tiêu đề, abstract, năm, venue, scope role, provenance và trạng thái. Tài liệu tham khảo chưa phân giải giữ ID stub và trạng thái riêng |
| **Topic** | Tách không gian ID cho từ khóa kiểm soát, category arXiv và topic OpenAlex. Từ khóa title/abstract có trường văn bản, quote và offset. Các chủ đề tác giả/cơ quan được tổng hợp từ bài thuộc lát cắt |

- **Làm giàu metadata.** Dùng abstract và thông tin công bố từ nguồn đã lưu. 9.161 quan sát affiliation được đối chiếu, trong đó 8.511 khớp và 650 giữ riêng giá trị nguồn để review. Chức danh hoặc cơ quan hiện tại cần nguồn học thuật công khai và ngày kiểm riêng.
- **Làm giàu cấu trúc.** Thêm Paper và Topic vào mô hình Author–Organization. Tách bản ghi authorship, affiliation observation và citation event để phát lại mỗi cạnh. Một bài có nhiều cơ quan được nối ở mức bài, còn câu hỏi về một tác giả dùng bản ghi có đúng tác giả trên byline.
- **Làm giàu sâu.** Gói 300 bài được lấy theo tầng từ bộ nền và phần mở rộng, có 193 bài trùng tập ứng dụng. 133 ứng viên Method/Dataset có quote, offset và hash văn bản. Chúng là ứng viên chờ chấm. Một cạnh nói bài dùng phương pháp hay chạy trên dataset chỉ nên tạo sau khi có đoạn văn/bảng tương ứng và vai trò của thực thể được xác minh.

## 4. Quan hệ và mô hình truy vết

| Nhóm | Các loại quan hệ | Căn cứ và đơn vị |
| --- | --- | --- |
| Sự kiện bài | `AUTHORED`, `HAS_TOPIC`, `CITES_PAPER`, `HAS_AFFILIATION` | Vai trò byline, từ khóa có quote, tham khảo đúng chiều và cơ quan xuất hiện trên bài. Bảng affiliation giữ thêm ID tác giả |
| Cùng viết | `COAUTHOR_WITH`, `FREQUENT_COAUTHOR`, `FIRST_WITH_LAST`, `CROSS_ORG_COAUTHOR`, `INTERNATIONAL_COAUTHOR` | Cùng byline, distinct Paper ID và điều kiện theo loại. Frequent yêu cầu ít nhất 3 bài qua 2 năm. First-to-last theo vị trí trên bài. Quốc gia lấy từ affiliation |
| Tổ chức | `AFFILIATED_WITH`, `COLLABORATES_WITH`, `PART_OF` | Quan sát trên bài, cặp tổ chức có tác giả thực sự cùng viết hoặc registry phân cấp. PART_OF ghi provenance registry cũ và trạng thái legacy_only |
| Bối cảnh thời gian | `COLLEAGUE_OF`, `FORMER_SAME_ORG` | So tập năm ghi nhận cùng cơ quan. Thể hiện bối cảnh theo quan sát với mức bất định. Đường đồng tác giả giữ riêng |
| Phép chiếu trích dẫn | `CITES`, `SELF_CITES`, `MUTUAL_CITES`, `CO_CITED` | Tái dựng từ sự kiện tài liệu tham khảo và ID tác giả. Co-cited đòi ít nhất hai bài trích dẫn các công trình khác nhau |

Mỗi quan hệ giữ loại, nguồn, đích, hỗ trợ, trạng thái và quy tắc suy ra. `source_checked` có nghĩa sự kiện đủ để phát lại trong pipeline. `independently_checked` chỉ áp dụng phần metadata đã đối chiếu độc lập. `legacy_only` dùng để truy hồi thông tin kế thừa. `observed_metadata`, `projected_from_papers` và `inferred_context` giúp chọn đúng quan hệ cho từng thuật toán. [Hợp đồng dữ liệu và trọng số](../docs/11_HOP_DONG_BASE5000.md)

## 5. Phương pháp đánh giá chất lượng đồ thị

| Khía cạnh | Phép đo và mẫu số | Trạng thái |
| --- | --- | --- |
| Toàn vẹn và tái lập | So hash nguồn/manifest, ID duy nhất, endpoint hợp lệ, bằng chứng theo cạnh, scope và trọng số. Đếm bài chính tách reference | Snapshot nền đạt 22 điều kiện tự động. Đối chiếu Neo4j toàn bộ thuộc tính và đầu mút. Tập ứng dụng đối chiếu 3.155 bài, 41.630 byline-edge và 2.106 citation event |
| Đúng chủ đề | Lấy mẫu phân tầng venue × năm và lý do chọn. Hai người chấm độc lập theo rubric: đóng góp trực tiếp, liên quan hỗ trợ, ngoài phạm vi hoặc bất định. Báo precision và khoảng tin cậy theo tầng. Thêm mẫu ngoài tập để ước lượng bỏ sót | Đã có mẫu nền 200 bài. Cần bổ sung thiết kế đại diện riêng cho hai tầng chọn của tập 3.155 và chấm độc lập. Có thể đặt mục tiêu precision ≥0,90 sau khi chấm |
| Định danh | Kiểm ORCID/OpenAlex, byline và cơ quan ở thời điểm bài. Chấm false merge và false split riêng. Kiểm thêm tác giả điểm khớp vì một ghép sai có thể nối hai cụm | Có 100 ca identity và 100 ca bridge để thẩm tra. Mẫu rủi ro này phục vụ tìm lỗi, còn ước lượng toàn quần thể cần mẫu ngẫu nhiên |
| Đúng quan hệ | Hai người chấm 50 cạnh mỗi loại, nói rõ bằng chứng và nghĩa của cạnh. Precision trên cạnh xuất. Để tính recall, gán nhãn đầy đủ trên một mẫu bài hoặc sự kiện và đếm cặp bị thiếu | Có 700 ca chia 14 loại kế thừa. Cần chấm thêm 4 loại nền và quan hệ paper-to-paper. Không lấy số ca replay thay thành precision ngữ nghĩa |
| Tính mạng và độ nhạy | Báo số thành phần, tỷ lệ cặp tới được, phân cụm và khoảng cách trên LCC. So đối chứng giữ bậc và đối chứng giữ kích thước nhóm viết bài. Chạy lại khi đổi phạm vi hoặc bỏ các bridge nghi ngờ | LCC 4.233/20.419, C=0,8741, L=6,5133 và σ=81,63 so 12 mạng giữ bậc. Toàn mạng có đường giữa khoảng 15,23% cặp. Đối chứng giữ kích thước nhóm có C=0,8248 |
| GraphRAG | Đo khớp định danh theo câu thật, Hit@k và Recall@k khi có gold đầy đủ, hỗ trợ đủ từng hop, độ đúng chiều và ràng buộc năm, từ chối đúng, tỷ lệ câu có nguồn. Tách thời gian truy xuất và thời gian model. Chấm blind câu trả lời tự do theo phát biểu | Bộ hồi quy hiện tại dùng câu hỏi tiếng Việt và nguồn đóng. Cần benchmark độc lập mới, có tên trùng, diễn đạt khác, câu đa hop khó và bài bị loại để đo độ mạnh ngoài bộ phát triển |

Quy trình chấm là khóa mẫu và tài liệu gốc, ẩn nhãn tự động, chấm độc lập, báo Cohen’s kappa trước phân xử, rồi lưu nhãn cuối và lý do. Nên báo kết quả riêng cho từng loại cạnh, từng nguồn và từng tình trạng truy vết. Chỉ kết luận thế giới nhỏ cho LCC theo đối chứng đã nêu, với ghi chú rằng phép chiếu theo nhóm viết bài làm tăng phân cụm. [Giao thức đánh giá chi tiết](../docs/12_DANH_GIA_BASE5000.md) · [Kiểm thế giới nhỏ và độ nhạy](BAO_CAO_FOCUS3155.md)

## 6. Chatbot GraphRAG V2 và bài học từ dự án gốc

| Vòng dự án gốc | Bài học chuyển sang V2 |
| --- | --- |
| v19–v20 | Lỗi thực thể chung chung và sai định tuyến làm hỏng truy xuất trước khi model chạy. Dùng tên dài khớp theo biên từ, ID chuẩn, định tuyến theo loại và giữ trạng thái cần làm rõ |
| v21 | Kết quả phải tuân thủ lát cắt. Tính lại trọng số/năm theo đúng Paper ID, giữ chiều trích dẫn và danh sách nguồn để kiểm lại |
| v22 | Chọn fact ID và bổ sung bằng chứng bắt buộc ở backend. Bỏ lượt gọi model nếu thiếu căn cứ. V2 tạo đường đồng tác giả, thống kê và trích dẫn từ đồ thị trước khi render |
| v24 và v26 | Một fact thực nghiệm cần paper/version, vị trí và số liệu đúng. Điểm từ nhánh HTML/Kaggle cũ dành cho phạm vi đã chấm. V2 giữ gói ứng viên để mở rộng tầng thực nghiệm riêng |
| v25 | Tái dùng Ollama localhost và JSON có schema. UI giữ nhiều lượt, có tuyến dự phòng BM25, hiển thị đồ thị, nguồn và bước truy xuất |

Luồng V2 nhận câu hỏi, xác định thực thể, lọc thời gian và venue, rồi chạy kiểu truy vấn tương ứng. Đường đồng tác giả giới hạn bốn hop, giữ một paper witness cho từng cạnh. Truy vấn tác giả và tổ chức dùng byline đúng người. Qwen3.5-4B có thể xếp hạng trích đoạn theo ID được cấp trong nhánh tìm bài tự do. Backend xác thực danh sách ID, nguồn, hướng quan hệ và số lượng. UI hiển thị dấu vết thực thi từ mã truy xuất, gồm bộ lọc, đường đi và bằng chứng. [Kiểm đầu cuối GraphRAG](BAO_CAO_GRAPHRAG_QWEN.md)

Kiểm định V2 đã chạy lại 44 câu từ văn bản mà không cấp ID oracle cho chatbot. Đạt **38/38 ca cấu trúc**, gồm **8/8 câu hai hop và 4/4 ca thiếu trích dẫn**, cùng **4/6 câu mô tả nội dung** với bài tham chiếu đã biết. Kiểm thêm **12/12 đường ba đến bốn hop**, so độ dài với thuật toán đường ngắn và kiểm byline cho từng cạnh. Kiểm model sai ID, Ollama gián đoạn, từ chối khi thiếu nguồn, định danh mơ hồ, hỏi lại theo năm, hướng trích dẫn và mẫu số dashboard đều đạt. Lượt gọi Qwen3.5-4B thật trả đúng một nguồn cho câu hỏi XGBoost. Đây là hồi quy kỹ thuật trên bộ phát triển, chưa phải điểm chất lượng ngữ nghĩa độc lập. [Audit chatbot](graphrag_v2/audit_live.json)

### Chạy ứng dụng

```bash
.venv/bin/streamlit run BTL-V2/chat_app.py --server.address 127.0.0.1 --server.port 8515
.venv/bin/python BTL-V2/scripts/chat_v2.py 'Ai là đồng tác giả trung gian giữa Jian-Yun Nie và Chenyang Wang?'
.venv/bin/python BTL-V2/scripts/audit_chat_v2.py --live
```

Nguồn dùng cho ứng dụng nằm ở `data/exports/base5000_focus3155/`. Để chạy trên máy khác, mang theo thư mục này, manifest nguồn Base5000, mã V2, các module kế thừa trong repository cha và môi trường Streamlit. Nếu muốn nạp lại gói xuất từ SQLite, dùng `focus3155.py build`. Bật Qwen sau khi chạy Ollama với `qwen3.5:4b`. Chế độ chỉ dùng bằng chứng hoạt động cục bộ khi model vắng mặt.
