# Pipeline thu thập và tiền xử lý dữ liệu gốc

Thư mục này lưu trọn bộ mã nguồn thu thập metadata, làm giàu định danh, bóc tách toàn văn HTML/TEI và chuẩn hóa quan hệ học thuật từ arXiv, OpenAlex và ROR. Dữ liệu đầu ra của tập phát hành đã được đóng gói sẵn và khóa mã băm SHA-256 trong `data/focus3155/` để ứng dụng chạy ngay mà không cần crawl lại.

Các script dùng import nội bộ trong thư mục `crawl/` (`from common import ...`), nên khi chạy trực tiếp hãy đứng tại thư mục này:

```bash
cd crawl
python 01_fetch_arxiv.py
```

## Thứ tự các bước xử lý

| Bước | Script | Chức năng |
| --- | --- | --- |
| 1 | `01_fetch_arxiv.py` | Thu thập metadata từ arXiv API theo từng năm (`2015–2026`), có phân trang và lưu đệm |
| 2 | `02_select_5000.py` | Tuyển chọn tập bài theo hội nghị mục tiêu và từ khóa miền; xác minh nơi công bố qua `verify_venue.py` |
| 3 | `03_enrich_openalex.py` | Ghép từng bài với OpenAlex để bổ sung ORCID, ROR và danh mục tài liệu tham khảo |
| 4 | `04b_fetch_html.py` | Tải toàn văn HTML từ ar5iv/arXiv |
| 5 | `05b_parse_html.py` | Bóc tách tác giả, email, cơ quan và tài liệu tham khảo (kết hợp GROBID/TEI) |
| 6 | `06_build_mentions.py` | Tạo bảng lượt ký (mention) cho từng vị trí tác giả trên từng bài báo |
| 7 | `07_resolve_authors.py` | Phân giải định danh tác giả theo thứ tự ưu tiên: ORCID, tên + email, tên + mã OpenAlex |
| 8 | `08_resolve_orgs.py` | Chuẩn hóa tên tổ chức và ánh xạ mã ROR |
| 9 | `09_extract_keywords.py`, `09b_author_keywords.py` | Trích xuất cụm từ khóa kỹ thuật và từ khóa do tác giả tự khai |
| 10 | `10_link_citations.py` | Liên kết tài liệu tham khảo nội bộ giữa các bài báo và tác giả |
| 11 | `11_build_edges.py` | Tổng hợp và xuất các bảng cạnh quan hệ ra định dạng chuẩn |

Các module bổ trợ dùng chung gồm: `common.py`, `emails.py`, `fulltext.py`, `html_doc.py`, `names.py`, `tei.py`, `eval_identity.py` (đánh giá độ chính xác phân giải định danh), `export_dataset.py` và `validate_dataset.py`.

## Nạp đồ thị Neo4j

Bước nạp đồ thị ứng dụng `Focus3155` vào Neo4j sử dụng trực tiếp [`scripts/load_focus3155_neo4j.py`](../scripts/load_focus3155_neo4j.py) theo hướng dẫn tại [`neo4j/README.md`](../neo4j/README.md).

## Thư viện mở rộng khi chạy lại pipeline thu thập

Tệp `requirements.txt` ở gốc dự án được tối ưu gọn nhẹ cho ứng dụng phân tích và GraphRAG. Nếu chạy lại toàn bộ các bước crawl và phân tích cú pháp HTML/TEI ở trên, cần cài thêm: `lxml`, `rapidfuzz`, `Unidecode`, `pyarrow`, `spacy`, `sentence-transformers` và `duckdb`.
