# Đối chiếu định danh, lịch sử quan hệ và toàn văn

Ngày 16/12/2026 · Tập phân tích gồm 3.155 bài. Giữ nguyên mã gốc, phiếu chấm và nguồn truy xuất các bài đã công bố.

## Từ lượt ký đến hồ sơ

Mỗi lượt ký được nối theo mã bài, vị trí và tác giả. Đối chiếu 15.425 lượt từ CSV với 1.563 lượt của các bài OpenAlex bổ sung. Trong 16.988 lượt, 15.303 có ít nhất một mã ngoài. Chuẩn hóa URL, chữ số kiểm tra theo [quy tắc ORCID](https://support.orcid.org/hc/en-us/articles/360006897674-Structure-of-the-ORCID-Identifier) và dạng A… của OpenAlex. Trong hồ sơ nền, 65 ORCID và 56 mã OpenAlex xuất hiện ở nhiều ID sau chuẩn hóa. Đếm mã dùng chung khác với đếm số người.

| Phân loại 12.817 hồ sơ gốc | Số hồ sơ |
| --- | ---: |
| Cặp mã nhất quán và chưa ghép | 8.922 |
| Chỉ có một phần thông tin | 2.128 |
| Thiếu mã ngoài trên lượt ký | 1.525 |
| Mâu thuẫn cần giữ riêng | 158 |
| Có thể phân tách theo nhiều cặp mã | 61 |
| Đủ điều kiện liên kết trong 11 nhóm tên | 23 |

Chỉ ghép khi các lượt ký có cùng cặp mã, tên tương thích, chung cơ quan hoặc đồng tác giả, không ký chung một bài, không có cờ xung đột hay mã dư từ kho gốc. Phân tách thử nghiệm chỉ dùng nhiều cặp đầy đủ với ánh xạ một-một. 529 hồ sơ cần rà soát theo tiêu chí mở rộng, gồm các hồ sơ có mã riêng ở kho gốc. Con số này không đo tỷ lệ sai. [Nhóm tên và bằng chứng](../reports/author_resolution.json) · [Lượt ký theo nguồn](../data/verification/authors.json).

Bản thử nghiệm có 12.868 mã hồ sơ. Phép chiếu đồng tác giả có 10.855 nút, 41.572 cạnh và thành phần lớn nhất 4.227 nút. Mạng công bố vẫn có 10.866 nút tham gia, 41.630 cạnh và thành phần lớn nhất 4.233 nút. [Tính lại 11 loại quan hệ](../reports/projected_history.json) cho 426.931 dòng so với 421.966 dòng gốc. Có 411.358 dòng khớp loại, ID hai đầu, cơ quan, trọng số, tập bài và năm trùng. Kho [quan hệ thử nghiệm](../data/verification/projected.jsonl.gz) giữ riêng và bổ sung năm xuất hiện hai phía. Trùng năm theo bài chỉ là dấu hiệu cùng cơ quan. Thiếu năm trùng không chứng minh một người đã nghỉ việc.

## Kiểm chứng lịch sử

Mẫu lịch sử gồm 700 phiếu của kho nền, 50 mỗi loại. Có 570 phiếu tái lập được trọng số, 8 lệch trọng số có căn cứ một phần, 72 thiếu căn cứ theo quy tắc và 50 đổi loại khi tính lại năm. Trong 50 ca đổi loại, [32 có căn cứ trong Focus, 18 thiếu dữ liệu](../reports/review_context.json). Hai chiều trích dẫn phải cùng có sự kiện. Đồng trích dẫn cần ít nhất hai bài dẫn, mỗi bài dẫn hai công trình khác nhau.

Tra được 6.004/6.109 mã công trình OpenAlex. Trong 56 phiếu trước đây thiếu sự kiện lẫn dòng tham khảo, 15 có bản ghi hỗ trợ, 2 có mã khớp một phần, 34 chỉ có tên trong thư mục, 5 còn trống. Chỉ 7/56 tái lập đủ trọng số. Một tên viết tắt hay một chiều của quan hệ hai chiều chưa đủ căn cứ xác nhận cạnh. Các số này đo khả năng tái lập trên mẫu, chưa phải precision hay recall. [Chi tiết từng phiếu](../data/verification/history.json) · [Tổng hợp](../reports/history_audit.json).

Tra từng tổ chức qua [API ROR v2](https://ror.readme.io/docs/api-single). Xác nhận 191/194 cặp trong Focus, hai cặp ghi cấp trên khác và một nơi thiếu thông tin cấp trên. Mẫu lịch sử khớp 50/50. Cần xem lại thời điểm hiệu lực của ba ngoại lệ trước khi thay đổi cạnh cũ. [Hồ sơ ROR](../data/verification/ror.json).

## Bằng chứng toàn văn và cách kiểm lại

Ưu tiên bài dẫn của các ca thiếu bằng chứng, bài có định danh trùng và bài trong mẫu chấm. Kiểm URL arXiv, SHA-256 và thân bài. Trong 420 bài tải thêm, 398 khớp tiêu đề, 4 dùng mã arXiv, tên tác giả và ít nhất bốn từ trong tiêu đề. 18 bài ngoài Focus chỉ dùng đối chiếu lịch sử. Độ phủ tăng từ 194 lên **596/3.155 bài (18,89%)** gồm 588 HTML và 8 PDF. Có 1.883 lượt từ khóa tác giả trên 480 bài. Các bản đầy đủ và nội dung đã phân đoạn nằm trong bộ nhớ đệm cục bộ. [Thống kê](../reports/identity_fulltext.json) · [Mã băm](../data/verification/manifest.json).

Trong thư mục Public, chạy các lệnh sau khi có kho nền, dữ liệu OpenAlex gốc, bộ chứng cứ nội bộ cùng phụ thuộc trong requirements-projections.txt. Các bước tải dùng mạng, bước sử dụng dữ liệu trên app chạy độc lập.

```sh
python scripts/build_identity.py ..
python scripts/check_ror.py
python scripts/fetch_identity_text.py --limit 420
python scripts/index_identity_text.py
python scripts/fetch_legacy_works.py ..
python scripts/audit_history.py ..
python scripts/project_verified.py
python scripts/seal_verification.py
```

[Truy vấn kiểm chứng Neo4j](../neo4j/queries_identity.cypher) đọc dữ liệu theo lượt ký và hồ sơ. Máy đang kiểm dùng bản đầy đủ 18.037 nút, 504.446 cạnh, 22 loại. Bản cấu hình gọn trong [báo cáo Public](../reports/neo4j_focus3155.json) có 18.119 nút, 92.883 cạnh, 12 loại, thêm Country và Venue, chỉ lưu trực tiếp hai loại quan hệ xã hội trong 11 loại bổ sung. Không cộng hai bản với nhau. Không chạy lệnh cắt cạnh trên cơ sở dữ liệu đang dùng.
