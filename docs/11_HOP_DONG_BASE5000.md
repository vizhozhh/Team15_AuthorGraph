# Hợp đồng dữ liệu nền 5.000 bài

Snapshot đầy đủ ở `data/curated/base5000_v1/`; pilot ở `base5000_pilot/`. Không dùng số node Paper để suy ra số bài đã nhận đúng chủ đề: Paper còn bao gồm các tài liệu tham khảo và stub.

## Bảng và định danh

| Thành phần | Khóa và ý nghĩa |
| --- | --- |
| SQLite `nodes` | `id`, `kind`, `props` JSON; bốn loại Author, Organization, Paper, Topic |
| SQLite `edges` | ID cạnh, loại, source, target, context và properties; cho phép các dòng legacy riêng biệt cùng đầu mút |
| SQLite `records` | Bảng sự kiện/lineage, khóa `(kind,id)` |
| `nodes.jsonl.gz`, `edges.jsonl.gz` | Bản xuất đầy đủ; properties tách khỏi ID và loại |
| `<record-kind>.jsonl.gz` | Authorship, affiliation, citation, quyết định ghép, so sánh trường và lineage |
| `legacy_compatibility_manifest.json` | Đường dẫn, số dòng và hash 14 CSV gốc bất biến |

Author nền giữ namespace `author:legacy:`; bổ sung có ID dùng `author:oa:`, chưa phân giải dùng mention cục bộ. Tên giống nhau không đủ gộp người. Organization dùng `org:ror:` hoặc `org:openalex:`. Paper nền dùng `paper:arxiv:`, phần bổ sung dùng Work ID; tài liệu ngoài quần thể có namespace DOI/Work/reference-local riêng. Topic dùng namespace rule/arxiv-category/openalex, không gộp bằng tên.

`scope_role=legacy_base` có đúng 5.000 bản ghi; `new_extension` là bài bổ sung; `external_reference` không thuộc mẫu số đánh giá chủ đề. `year` của nền là năm arXiv gốc; ngày/năm xuất bản nguồn mới nằm ở `publication_date/publication_year`. Năm 2026 chưa đầy đủ.

## Bằng chứng và trạng thái

- `legacy_properties`: toàn bộ trường gốc của dòng CSV; `legacy_row_index` bắt đầu từ 0, không tính header. `legacy_edge_lineage` nối ngược dòng này.
- `paper_ids`: hỗ trợ đã khôi phục khi `source_checked`; với `legacy_only`, đây chỉ là các ID trong evidence cũ đang có trong snapshot. Luôn đọc cùng trạng thái.
- `source_checked` ở quan hệ: tái lập được từ các bảng sự kiện được kế thừa hoặc metadata mới. Không phải chứng nhận của người chấm độc lập.
- `independently_checked` ở Paper: đối chiếu DOI/title qua Crossref; xem `independent_check_fields`. Không tự lan sang affiliation, identity hoặc quan hệ.
- `legacy_only`: giữ nguyên thông tin cũ nhưng chưa tái dựng đủ hỗ trợ theo quy tắc hiện hành. `disputed` ở Paper báo đối chiếu độc lập chưa đạt.
- `observed_metadata`, `projected_from_papers`, `inferred_context`: lần lượt metadata quan sát, phép chiếu từ bài, suy luận ngữ cảnh; cùng cơ quan và đồng trích dẫn không đồng nghĩa đã cộng tác.
- `arxiv_title_checked` và mức khớp byline là hai phép kiểm khác nhau. `source_files` ở Paper/authorship chứa raw metadata dùng đối chiếu bài; authorship nền được phát lại từ `../data/dataset/authorships.csv`, không được hiểu rằng mọi affiliation đều đến từ Atom API. Lệnh `validate_base5000.py` đối chiếu trực tiếp toàn bộ byline/affiliation và các trường gốc.
- PART_OF dùng nguồn registry/hierarchy cũ; hiện chưa khôi phục raw ROR tương ứng nên không gắn bằng chứng bài báo cho quan hệ này.

## Đơn vị trọng số

`legacy_weight` luôn giữ giá trị gốc. Không so sánh trực tiếp trọng số của các loại khác nhau. Với `source_checked`, `verified_weight`/`weight` dùng đơn vị sau:

| Quan hệ | Đơn vị hỗ trợ khôi phục |
| --- | --- |
| COAUTHOR_WITH, FREQUENT_COAUTHOR, FIRST_WITH_LAST | Số bài chung; frequent phải có ít nhất 3 bài qua 2 năm |
| CROSS_ORG_COAUTHOR, INTERNATIONAL_COAUTHOR | Số sự kiện cặp đồng tác giả thỏa điều kiện disjoint trên bài |
| AFFILIATED_WITH | Số quan sát author–organization trên byline bài |
| COLLABORATES_WITH | Số sự kiện cặp tác giả/đôi tổ chức thỏa điều kiện; một bài có thể đóng góp nhiều sự kiện. Dùng `size(paper_ids)` nếu cần số bài duy nhất |
| COLLEAGUE_OF | Số năm quan sát giao nhau; `observed_overlap_years` giữ tập năm thực tế |
| FORMER_SAME_ORG | 1 cho cặp không giao năm quan sát; luôn có bất định thời gian |
| CITES, SELF_CITES | Số sự kiện citing Paper → cited Paper hỗ trợ cặp tác giả |
| MUTUAL_CITES | Min của số sự kiện hai hướng; `event_ids` giữ hỗ trợ cả hai hướng |
| CO_CITED | Số citing Paper duy nhất cùng trích hai cited works khác nhau; ít nhất 2 bài |
| PART_OF | Giá trị legacy; chưa có verified weight |

`fractional_weight` của đồng tác giả là tổng `1/(n_authors-1)` trên các bài hỗ trợ. Bài hơn 50 tác giả vẫn giữ AUTHORED, không dùng để chiếu clique đồng tác giả. Một cạnh context không được cộng như một quan sát cộng tác độc lập.

## Phép chiếu và Neo4j

Phép chiếu core đồng tác giả chỉ lấy COAUTHOR_WITH đã có hỗ trợ, `analysis_eligible=true`, `core_support_count>0`. Mạng vô hướng; đọc cạnh ở cả hai chiều. Snapshot giữ cả các cụm nhỏ, không bổ sung cạnh nối nhân tạo. Gói CSV phân tích riêng đánh dấu LCC để làm thuật toán mà không xóa phần còn lại.

Neo4j dùng `ScopedResearchEntity`, `ScopedAuthor/Organization/Paper/Topic`, `kgScope`, `kgId`; quan hệ có prefix `SCOPED_` và ID `kgEdgeId`. Chỉ đọc scope có metadata `ResearchGraphSnapshot.status='published'`. Dict/nested list được lưu thành chuỗi JSON với hậu tố `Json`; bảng SQLite/JSONL giữ cấu trúc gốc.

Nạp theo batch và checkpoint trong cùng giao dịch. Sau tải phải kiểm count theo loại, từng thuộc tính và đầu mút, kiểm scope cũ rồi mới published. Lần gọi lại cùng snapshot published không tạo thêm node/cạnh. Không dùng script cũ có bước xóa database.
