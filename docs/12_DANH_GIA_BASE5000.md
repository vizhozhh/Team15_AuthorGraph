# Đánh giá chất lượng nền 5.000 bài

Đọc kèm [hợp đồng dữ liệu](11_HOP_DONG_BASE5000.md) và báo cáo máy ở `reports/base5000/`. Kiểm máy chứng minh tính toàn vẹn, tái lập và tuân thủ quy tắc; không thay cho độ đúng ngữ nghĩa được người chấm độc lập xác nhận.

## 1. Các kết quả đã đo

- Giữ nguyên hash 25 đầu vào, phát lại trực tiếp 1.863.829 dòng cạnh/14 CSV, 24.822 byline, 18.614 tác giả và 5.000 Paper nền. Không có sai khác trường được kiểm.
- Fingerprint nodes/edges SQLite khớp manifest và bản xuất; kiểm hash 420 phản hồi nguồn và 17 tệp xuất. Kiểm các phép chiếu cộng tác, thời gian, trích dẫn, offset và endpoint.
- Phép chiếu đồng tác giả core không có cờ: 15.402 nút/59.838 cạnh; LCC 6.245 nút/30.093 cạnh.
- Phép chiếu chặt hơn, yêu cầu ORCID hợp lệ hoặc OpenAlex Author ID: 13.732 nút/51.073 cạnh; LCC 5.728 nút/26.655 cạnh. Đã loại các ID chỉ có căn cứ tên khỏi phép đo này. Tập CSV ở `data/exports/base5000_core_source_ids/`.
- Cả hai phép chiếu đếm tác giả có ít nhất một cạnh được nhận. Khi tính tỷ lệ isolate hoặc mật độ toàn quần thể, cần bổ sung các tác giả đủ điều kiện có AUTHORED nhưng không có cạnh đồng tác giả, bao gồm bài một tác giả/bài vượt giới hạn chiếu clique. Không coi số isolate bằng 0 do bản xuất chỉ có đầu mút cạnh.
- 40 DOI được kiểm trực tiếp Crossref, 39 khớp title kèm subtitle, một DOI trỏ tới kỷ yếu và giữ disputed. Không diễn giải 39/40 thành precision chủ đề hay chất lượng tất cả quan hệ.
- Email nhúng trong free text affiliation được loại khỏi bảng phát hành; CSV nguồn giữ nguyên. Báo cáo `privacy.json`/`contact_scan.json` ghi số đếm, không công bố giá trị liên hệ.

## 2. Mẫu người chấm đã chuẩn bị

Bản Public có [giao diện chấm](../review_app.py) với 1.100 phiếu gốc và 182 cặp ngữ nghĩa tách riêng. [Hướng dẫn và giới hạn](../reports/SEMANTIC_FOCUS3155.md) · [Mẫu đã ẩn trạng thái máy](../evaluation/review/manifest.json).

| Mẫu | Mục đích | Giới hạn suy luận |
| --- | --- | --- |
| `topic_200.csv` | Phân tầng venue/tier/năm, không trùng 300 bài làm giàu | Cần báo theo tầng và trọng số lấy mẫu; không lấy tỷ lệ đúng gộp làm ước lượng toàn ngành |
| `relations_700.csv` | 50 cạnh/14 loại, có cả trạng thái đã tái lập và legacy_only khi tồn tại | Mẫu cạnh đã có dùng ước lượng precision, không đủ để đo recall |
| `identity_100.csv` | Ưu tiên cờ định danh và tác giả có nhiều bài | Là kiểm rủi ro có chủ đích, không phải mẫu ngẫu nhiên đại diện toàn bộ tác giả |
| `bridges_100.csv` | Tác giả điểm khớp và bậc cao | Kiểm false merge có thể làm phồng LCC/centrality |
| Gói 300 bài/133 ứng viên | Kiểm Method/Dataset, offset, quote, full text ở pha tiếp | Ứng viên quy tắc, chưa phải nhãn đúng hay quan hệ thực nghiệm đã xác nhận |

Các nhãn người chấm đang trống. Khi trình bày cho người chấm, ẩn quyết định tự động để giảm thiên lệch nhưng giữ nguồn/bằng chứng cần tra cứu. Hai người chấm độc lập, ghi lý do, rồi phân xử. Khóa tập test theo Paper hoặc cộng đồng tác giả; không dùng cùng bài để chỉnh luật và báo kết quả test.

## 3. Cách chấm và chỉ số

1. **Chủ đề:** kiểm mục tiêu nghiên cứu có trực tiếp khai phá/phân tích dữ liệu không, nguồn xuất bản, nội dung đóng góp; không chỉ thấy từ deep learning/LLM là nhận core. Chấm core/supporting/out_of_scope/uncertain. Báo confusion matrix, precision từng nhóm, khoảng tin cậy Wilson và agreement trước phân xử. Với phân tầng, dùng trọng số `N_h/n_h` khi ước lượng trên quần thể snapshot.
2. **Định danh:** kiểm external ID, byline, đồng tác giả, affiliation theo bài và lịch sử; không nối bằng tên giống nhau. Tách false merge và false split. Muốn ước lượng tỷ lệ toàn bộ, cần thêm mẫu ngẫu nhiên tác giả ngoài mẫu 100 trường hợp rủi ro.
3. **Quan hệ:** kiểm source/target/context, bài hoặc registry thật, điều kiện luật và đơn vị trọng số trong hợp đồng. Báo precision theo loại và trạng thái. Để đo recall/F1, phải gán nhãn đầy đủ sự kiện/cặp trong một mẫu Paper hoặc phạm vi cặp được định nghĩa trước, rồi tìm cả quan hệ bị bỏ sót; 700 cạnh dương không tạo được mẫu số recall.
4. **Ngữ cảnh cơ quan:** COLLEAGUE/FORMER chấm giao năm quan sát, tính bất định và mô tả đúng nghĩa; không chấm như bằng chứng cộng tác thực. PART_OF cần khôi phục raw ROR hoặc nguồn registry đáng tin để nâng từ legacy_only.
5. **Làm giàu sâu:** đối chiếu span với text hash/version; chấm đúng loại Method/Task/Dataset và quan hệ có quote/full text. Không lấy nhãn mô hình làm gold. Parser HTML/Qwen cũ chỉ được dùng với đánh giá tách biệt trên tập mới.

Ngưỡng nghiệm thu đề xuất sau khi có gold: precision chủ đề ≥0,90, identity ≥0,98, quan hệ quan sát/phép chiếu ≥0,95, truy vết nguồn 100%; báo riêng từng loại cùng khoảng tin cậy. Đây là mục tiêu, chưa phải kết quả đã đạt từ người chấm. Với loại chỉ có ít mẫu/legacy_only, báo thiếu căn cứ thay vì gộp vào điểm chung.

## 4. Đánh giá độ loãng và độ nhạy

- Dùng AUTHORED để xác định quần thể tác giả thực sự thuộc core/supporting theo đúng mẫu số; báo tỷ lệ một bài, isolate, thành phần, LCC và phân phối bậc. Nhiều tác giả một bài hoặc cụm nhỏ không tự chứng minh dữ liệu sai.
- So sánh ít nhất ba view: mọi legacy, cạnh có sự kiện, core với external ID. Không dùng context/cocitation làm coauthor. Hai view core đã xuất cho thấy chỉ tiêu 2.000 nút/5.000 cạnh vẫn đạt khi loại căn cứ định danh yếu.
- Chạy lại sau khi sửa các bridge bị chấm sai: đo thay đổi LCC, số thành phần và độ ổn định top centrality. Không tạo cạnh giả hay bỏ vệ tinh khỏi snapshot để tăng tỷ lệ liên thông.
- Kiểm theo giai đoạn năm và venue; năm 2026 chưa đủ. Tập mở rộng chọn theo tác giả có sẵn và venue có thiên lệch chọn mẫu, không dùng để kết luận toàn bộ ngành.
- Mạng đồng tác giả vô hướng dùng connected components/LCC. Mạng trích dẫn có hướng đánh giá reachability/SCC riêng; không yêu cầu có chu trình trái thời gian để đạt “liên thông mạnh”. Thiếu citation/affiliation là missingness, không phải quan hệ phủ định.

## 5. Kiểm Neo4j

Chỉ nghiệm thu scope mới khi metadata published, count theo loại khớp, toàn bộ thuộc tính và đầu mút khớp SQLite, gọi sync lại không tạo bản ghi, bốn scope cũ giữ nguyên. Dữ liệu staged loading không dùng cho báo cáo cuối. Báo cáo `neo4j.json` là bằng chứng thực thi; không suy từ việc cổng Bolt hoạt động rằng dữ liệu đã được nạp đúng.
