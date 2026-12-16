# Nhận dạng thực thể và liên kết có chứng cứ trên Focus3155

Cập nhật ngày 16/12/2026 · Research Atlas Public

## Kiểm chứng hiện trạng trước thay đổi

| Nhận xét | Kết quả đối chiếu |
| --- | --- |
| Không có NER học từ dữ liệu trong luồng Focus3155 | Đúng với luồng cũ. [Script từ khóa](../crawl/09_extract_keywords.py) chỉ cần cụm danh từ nên tắt NER phổ thông. Bật lại mô hình đó cũng chưa giải quyết ba loại thực thể khoa học. |
| Chưa có cạnh ngữ nghĩa | [Manifest lịch sử](../data/enrichment_300/manifest.json) ghi 133 ứng viên theo luật và 0 dự đoán nạp. Giữ nguyên bản đó để đối chiếu. [Manifest lớp mới](../data/semantic/manifest.json) và [báo cáo nạp](neo4j_focus3155.json) ghi riêng kết quả hiện tại. |
| Qwen chưa chạy trên Focus3155 | Đúng với trích quan hệ diện rộng. Trước đây ứng dụng đã dùng Qwen cho hỏi đáp và embedding. Kaggle Qwen3.5-9B chạy trên SciER và 84 bài châu Á, trong đó 53 bài trùng Focus theo ID arXiv. |
| Chưa có người chấm | Đúng. Bốn mẫu gốc gồm 700 quan hệ, 100 định danh, 100 cầu nối và 200 chủ đề đều thiếu nhãn. [Bản kiểm đầu vào](../evaluation/review/manifest.json) lưu số dòng và SHA-256. |

## Kết quả trên 3.155 bài

| Bước | Kết quả |
| --- | ---: |
| Lượt thực thể CRF có vị trí khớp nguồn | 26.183 |
| Bài có cặp đề xuất / chỉ xét một thực thể / chỉ xét tiêu đề | 1.433 / 1.619 / 103 |
| Cặp được Qwen chọn ở lượt đầu | 637 |
| Cặp giữ lại sau kiểm bổ sung và lọc | 182 trên 182 bài |
| Phương pháp – bài toán / phương pháp – bộ dữ liệu | 162 / 20 |
| Lượt nhắc độc lập kế thừa | 101 |
| ID gốc | 186 Method + 127 Task + 28 Dataset = 341 |
| Nút sau gộp bí danh | 177 Method + 120 Task + 28 Dataset = 325 |
| Cạnh mới | 182 × 3 + 101 = 647 |
| Neo4j Focus3155 sau bổ sung cả lớp xã hội | **18.037 nút, 504.446 cạnh** |

[Kiểm trực tiếp](neo4j_focus3155.json) và [nạp lại, truy vấn Cypher](semantic_cypher.json) cho cùng số đếm. Scope này gồm năm loại cạnh nền của Focus3155, sáu loại cạnh ứng viên và [11 loại cạnh xã hội](SOCIAL_FOCUS3155.md). Kho Base5000 lưu 14 quan hệ lịch sử cùng bốn loại bổ sung ở một scope khác. Không cộng hai kho vào nhau.

[Kiểm truy xuất](semantic_audit.json) dùng tên hai thực thể từ từng cạnh để tạo 182 câu hỏi tiếng Việt, xác nhận 160 đường với 320 bước có nguồn và tách 22 ca chưa đủ đồng thuận theo [kết quả AI](AI_VA_BANG_CHUNG.md). Đây là kiểm kỹ thuật có đáp án lấy từ chính bản xuất. Các ca hồi quy bổ sung kiểm sai cặp, sai năm và đánh đồng tiền huấn luyện với đánh giá. Ví dụ [bài TransJury](https://openalex.org/W4206174631) ghi MobileNet-v2 được tiền huấn luyện trên ImageNet. Hỏi về đánh giá mô hình đó trên ImageNet phải trả thiếu bằng chứng. Có thể tìm thử bằng câu “Bài nào dùng UltraSTF trên LargeST?” hoặc “Phương pháp nào cho bài toán phát hiện cộng đồng?”.

Tập 300 có 15 ứng viên cặp qua lọc. Trong đó 11 nằm trong 182 cặp Focus, 4 thuộc các bài ngoài Focus và được lưu riêng. Đợt này chạy Qwen3.5-4B cục bộ với mã model `d8b0f5e9760c`. 54 đề xuất Method–Dataset trên hợp hai tập qua bước đọc lại toàn câu. Không dùng dịch vụ tính phí.

## Phương pháp

1. Dùng 3.155 bài Focus làm tập chính. Ghép theo Paper ID với gói 300, kiểm 193 bài trùng có cùng abstract. Chạy một lần cho mỗi ID trong hợp 3.262 bài. Giữ riêng 107 bài ngoài Focus. Mọi chỉ số đồng tác giả, trích dẫn và dự báo tiếp tục đọc dữ liệu nền.
2. [Huấn luyện CRF](../scripts/train_scier_ner.py) với 5.575 câu train SciER từ ZIP đã đóng gói. Nguồn SciER của Zhang và cộng sự, thông tin phiên bản và giấy phép nằm ở `scier/SOURCE.md` và `scier/LICENSE` trong ZIP. Tách token, khớp tên dài trước, gắn BIO theo ba loại, dùng hình dạng từ, chữ hoa, tiền tố, hậu tố và ngữ cảnh hai bên. Chạy CRF trên tiêu đề và tóm tắt, lưu vị trí Unicode theo khoảng [đầu, cuối). [Kết quả NER](scier_ner.json) đo đúng cả span và loại sau căn chỉnh. Micro F1 đạt 0,6895 trên test và 0,5870 trên test khác miền. Riêng Task khác miền chỉ đạt 0,2188. Các số này chưa cho biết độ đúng của cặp trên Focus.
3. [Qwen3.5-4B qua Ollama](../scripts/qwen_semantic.py) đọc một đề xuất mỗi bài. Ưu tiên cặp trong cùng câu và bổ trợ tên dataset bằng danh sách chuẩn. Nếu thiếu cặp thì kiểm một span, nếu thiếu cả span thì sàng lọc tiêu đề. Chỉ đề xuất cặp mới được xét tạo đường hai bước. Lưu đầu vào thực tế của từng dòng, mã băm lô, vị trí và quyết định. Mô hình đọc đoạn được chọn, không đọc toàn văn PDF.
4. [Bộ lọc](../scripts/semantic_filters.py) loại tên quá chung, tín hiệu phủ định, liệt kê và so sánh thiếu liên kết. [Lượt kiểm bổ sung](../scripts/verify_semantic.py) xét từng câu Method–Dataset. Đối chiếu lại chuỗi, vị trí, trường và hash trước khi nạp. Tách bằng chứng tiền huấn luyện khỏi đánh giá. Phân loại vẫn có thể sai, nhất là từ viết tắt, ranh giới cụm từ và ngữ cảnh nhiều mô hình trong một câu.
5. [Đối chiếu dữ liệu cũ](../scripts/legacy_mentions.py) giữ 93 lượt nhắc thuộc Focus từ 133 ứng viên theo luật và 8 lượt từ 23 dự đoán Kaggle. Có 10 dự đoán Kaggle trùng ID và văn bản, trong đó hai chuỗi bị loại vì là tên tác vụ hoặc mô tả dữ liệu chung. Cạnh `CANDIDATE_MENTION` chỉ thể hiện lượt nhắc.
6. Một cặp mới tạo ba cạnh, từ Paper tới từng thực thể và từ Method tới Dataset hoặc Task. Cùng một mã bài xuất hiện trên cả ba cạnh. ID gốc băm từ loại và tên nguyên văn. Nút Neo4j dùng tên chuẩn theo [từ điển theo loại](../src/research_atlas/aliases.py), giữ danh sách ID và biến thể gốc. Dùng [Cypher mẫu](../neo4j/queries_semantic.cypher) để tránh nối phương pháp của bài này với bộ dữ liệu của bài khác. Chatbot tra bản xuất cục bộ đồng nhất với Neo4j, dựng đường hai bước kèm nguồn từng cạnh. Toàn bộ lớp mang nhãn `machine_candidate`. Đường này diễn giải một nhận định trong một nguồn, không phải hai xác nhận độc lập.

## Cách kiểm lại

Từ thư mục Public, cài `requirements.txt`. Để kiểm bản xuất có sẵn, dùng ba lệnh sau. Bước dựng lại kiểm dữ liệu trung gian rồi ghi lại lớp ứng viên. Có thể bỏ bước đầu nếu chỉ muốn kiểm tra đọc.

```bash
python scripts/build_semantic.py
python scripts/audit_semantic.py
python -m pytest tests -q -p no:cacheprovider
```

Nếu muốn tái huấn luyện và chạy model, dùng bản sao làm việc riêng. Di chuyển `data/semantic` cũ ra ngoài bản sao trước khi chạy mới. Script tiếp tục từ các lô có sẵn để tránh gọi lại model. Ollama cần có `qwen3.5:4b`. Kết quả có thể thay đổi theo phiên bản model và phần cứng.

```bash
python -m pip install -r requirements-ner.txt
python scripts/train_scier_ner.py
python scripts/qwen_semantic.py --limit 30
python scripts/qwen_semantic.py
python scripts/verify_semantic.py
python scripts/build_semantic.py
python scripts/audit_semantic.py
```

Để nạp Neo4j dùng instance riêng với `.env` cục bộ theo [hướng dẫn](../neo4j/README.md). Script từ chối ghi vào kho có Paper, Author, Organization hay Topic khác scope. Nếu tập ứng viên thay đổi, tạo instance mới. Không xóa dữ liệu cũ để ép khớp số đếm.

## Chấm chất lượng

Chạy `streamlit run review_app.py --server.address 127.0.0.1`. Mỗi người dùng một mã riêng trên cùng máy. Đây là mã tự khai, ứng dụng không xác thực danh tính. Trình chấm ẩn quyết định và điểm máy, yêu cầu lý do cùng nguồn. Người thứ ba xử lý bất đồng. Phiếu thiếu căn cứ có thể bỏ qua. Lưu cục bộ trong `.local_review/`, tách khỏi dữ liệu phát hành. [Mốc chưa chấm](review_baseline.json) là ảnh chụp ban đầu. Tải tiến độ thật trong giao diện. Chấm xong không tự thay đổi dữ liệu gốc.

Đánh giá riêng theo loại và báo số mẫu đã chốt, tỷ lệ đồng thuận, Cohen’s κ nếu xác định được và tỷ lệ chấp nhận. Với mẫu thuần dương đã chấm đầy đủ có thể ước lượng precision trên mẫu. Muốn đo recall hoặc F1 quan hệ cần người chấm đọc cả những bài thiếu dự đoán và liệt kê toàn bộ cặp đúng trong mẫu độc lập. Mẫu định danh và cầu nối ưu tiên rủi ro, không đại diện toàn bộ đồ thị. [Quy trình đánh giá](../docs/12_DANH_GIA_BASE5000.md)
