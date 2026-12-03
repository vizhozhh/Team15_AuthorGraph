"""A small experiment report generated exclusively from measured output files."""
from .storage import read_json


def write_report(output):
    analysis = read_json(output / "network_analysis.json", {})
    kg = read_json(output / "kg_summary.json", {})
    quality = read_json(output / "quality_report.json", {})
    trend = read_json(output / "trends.json", {})
    world = analysis.get("small_world", {})
    stability = read_json(output / "community_stability.json", {})
    sensitivity = read_json(output / "small_world_sensitivity.json", {})
    benchmark = read_json(output / "rag_benchmark.json", {})
    development = read_json(output / "development_comparison.json", {})
    batch = read_json(output / "api_batch_report.json", {})
    identity = read_json(output / "identity_audit.json", {})
    snapshot = kg.get("snapshot_sha256")
    if snapshot and benchmark.get("graph_snapshot") != snapshot:
        benchmark = {}
    if snapshot and development.get("graph_snapshot") != snapshot:
        development = {}
    def number(value, digits=4):
        return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "chưa đo / không xác định"
    lines = ["# Kết quả thực nghiệm bổ sung", "",
             "Báo cáo sinh từ CSV trong repository; mọi chỉ số chỉ có ý nghĩa trong mẫu được tuyển chọn.", "",
             "## Đồ thị và nguồn văn bản", "",
             f"- Nút: {kg.get('nodes')}; cạnh trong KG phục vụ truy xuất: {kg.get('edges')}.",
             f"- Phân bố nút: {kg.get('node_counts', {})}.",
             f"- Độ phủ trích xuất: {kg.get('coverage', {})}.",
             "- 14 bảng cạnh xã hội gốc được giữ trong edges/. KG truy xuất bổ sung Paper và các thực thể văn bản; "
             "không sao chép các quan hệ đồng cơ quan dày đặc vào ngữ cảnh RAG.",
             "- Chỉ văn bản thực sự có trong fields mới được dùng; không suy ra abstract từ has_html=True.", "",
             "## Thế giới nhỏ", "",
             f"- Số tác giả: {world.get('nodes')}; cạnh đồng tác giả: {world.get('edges')}; thành phần: {world.get('components')}.",
             f"- LCC: {world.get('lcc_nodes')} tác giả; tỷ lệ {number(world.get('lcc_fraction'))}.",
             f"- ASPL toàn mạng: {number(world.get('whole_graph_aspl')) if world.get('connected') else 'không có giá trị hữu hạn do không liên thông'}. Khi không liên thông, khoảng cách "
             "giữa các thành phần là vô hạn nên không thể gọi ASPL của LCC là ASPL toàn mạng.",
             f"- Trung bình cặp đạt tới: {number(world.get('reachable_pair_distances', {}).get('mean'))}; "
             f"tỷ lệ cặp đạt tới: {number(world.get('reachable_pair_fraction'))}.",
             f"- LCC ASPL: {number(world.get('lcc_distances', {}).get('mean'))}; "
             f"phương pháp: {world.get('lcc_distances', {}).get('method')}.",
             f"- C={number(world.get('lcc_clustering'))}; C_random={number(world.get('C_random'))}; "
             f"L_random={number(world.get('L_random'))}; sigma≈{number(world.get('sigma_estimate'))}.",
             f"- Diễn giải: {world.get('interpretation')}; chỉ áp dụng trên LCC, baseline hoán đổi cạnh hữu hạn.", "",
             f"- Tiêu chí: {world.get('decision_rule')}. Bỏ ngưỡng L/L_random<=1.5 không có căn cứ; giữ kết quả và tiêu chí cũ trong before_improvements/.",
             "- Nguồn định nghĩa sigma: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.smallworld.sigma.html . "
             "Đây là bộ ước lượng tùy biến dùng average clustering và hoán đổi cạnh bảo toàn bậc, không phải lời gọi nx.sigma mặc định.", "",
             "## Xếp hạng, cộng đồng, hạt nhân", "",
             "- PageRank có trọng số, alpha=0.85: hai projection riêng COAUTHOR_WITH vô hướng và CITES có hướng.",
             f"- Louvain: {analysis.get('community_count')} cộng đồng; modularity={number(analysis.get('modularity'))}.",
             "- Hạt nhân: tập nút đạt core number cao nhất trong từng cộng đồng; ưu tiên PageRank trích dẫn khi hiển thị.",
             "- Danh sách đầy đủ: author_metrics.csv, communities.json. Cộng đồng thuật toán không đồng nghĩa một phòng thí nghiệm đã xác nhận.", "",
             "## Xu hướng nghiên cứu", "",
             f"- Giai đoạn gần: {trend.get('recent_years')}; giai đoạn đối chiếu: {trend.get('baseline_years')}.",
             "- Tỷ trọng = số bài có chủ đề / tổng số bài của cùng cửa sổ năm; mỗi bài chỉ được đếm một lần mỗi chủ đề.",
             "- Chủ đề mới có baseline=0 được ghi emerging, không chia cho 0 hoặc gán tốc độ tăng vô hạn.",
             "- Năm cuối có thể chưa trọn vẹn và tập tuyển chọn theo Tier gây thiên lệch; không suy rộng thành xu hướng toàn ngành.", "",
             "| Chủ đề | Bài gần đây | Bài đối chiếu | Δ tỷ trọng | Trạng thái |", "|---|---:|---:|---:|---|"]
    for row in trend.get("topics", [])[:10]:
        lines.append(f"| {row['topic']} | {row['recent_papers']} | {row['baseline_papers']} | {number(row['share_change'])} | {row['status']} |")
    lines += ["", "## Chất lượng và GraphRAG", "",
              f"- Kiểm tra cấu trúc: {quality.get('structural_checks_passed')}; lỗi: {quality.get('errors')}.",
              "- Kiểm tra bằng chứng/offset chỉ xác nhận truy vết; precision/recall/F1 ngữ nghĩa cần gold độc lập.",
              "- evaluation/paper_sample.jsonl: 120 bài phân tầng năm độc lập với dự đoán, gồm cả bài không có thực thể. "
              "Gold template cũ theo cạnh chỉ dành kiểm tra precision có điều kiện, không dùng làm mẫu recall toàn corpus.",
              "- Giao diện gán nhãn lưu hai người riêng, hash văn bản và bước phân xử. Nhãn AI hỗ trợ không được tự chuyển thành human gold.",
              "- Retrieval thường dùng mẫu paper/author/org/community; câu hỏi rõ về đường kết nối dùng bounded typed BFS 1–6 hop. "
              "Đường liên hệ cấu trúc không chứng minh quan hệ nhân quả hay suy diễn logic tổng quát. Tổ chức trong đường đi cùng bài "
              "phải có evidence paper tương ứng, tránh gán nhầm nơi làm việc qua thời gian.",
              "- Câu hỏi tìm bài theo mô tả nội dung dùng weighted RRF (0.8 text BM25 + 0.2 concept-enriched BM25, hằng số 60); "
              "các khái niệm là gợi ý mềm. Ràng buộc tác giả/tổ chức và yêu cầu kết hợp rõ vẫn dùng giao tập. "
              "Số ứng viên từ khóa không phải tổng số bài đúng với mô tả.",
              "- SLM: OpenRouter API, mặc định liquid/lfm-3-1.7b:free (1.73B tổng tham số theo model card). "
              "Chỉ các model miễn phí đã xác minh ≤9B được chấp nhận, không tự đổi sang bản trả phí.",
              "- SLM chọn và sắp xếp fact ID đã truy xuất; câu, số liệu và source/path ID được hiển thị từ đồ thị. "
              "ID không hợp lệ bị loại. Vẫn cần đánh giá đúng ngữ nghĩa của dữ liệu và chất lượng chọn fact.",
              "- Nếu chưa có key/API lỗi: ứng dụng báo retrieval_only, không giả lập câu trả lời từ SLM.", ""]
    if sensitivity:
        lines += ["## Độ nhạy thế giới nhỏ", "", "| Hoán đổi/cạnh | Số mạng tham chiếu | Sigma ước lượng | L_random |", "|---:|---:|---:|---:|"]
        for row in sensitivity["runs"]:
            lines.append(f"| {row['swaps_per_edge']} | {len(row['random_baselines'])} | {number(row['sigma_estimate'])} | {number(row['L_random'])} |")
        lines += ["", "Khoảng cách mạng tham chiếu dùng lấy mẫu nguồn; CI theo nguồn không phải CI của sigma. "
                  "Khảo sát hữu hạn không bảo đảm quá trình hoán đổi đã hội tụ.", ""]
    if stability:
        lines += ["## Độ ổn định cộng đồng", "", "| Resolution | Seed | Số cộng đồng | ARI trên LCC | Modularity LCC |", "|---:|---:|---:|---:|---:|"]
        for row in stability["runs"]:
            lines.append(f"| {row['resolution']} | {row['seed']} | {row['community_count']} | {number(row['ari_lcc_vs_primary'])} | {number(row['lcc_modularity'])} |")
        lines += ["", "ARI đo độ ổn định cấu trúc, không phải độ chính xác ngữ nghĩa. community_core_members.csv xuất toàn bộ core/hạt nhân; "
                  "community_topic_years.csv mô tả hoạt động theo năm của phân hoạch cố định toàn giai đoạn, không tái dựng cộng đồng lịch sử.",
                  f"Rà soát danh tính: {identity.get('same_name_groups')} nhóm trùng tên, {identity.get('candidate_pairs')} cặp ứng viên; "
                  "giữ nguyên ID đến khi có bằng chứng đủ mạnh, không tự gộp theo tên.", ""]
    if batch:
        lines += ["## Thí nghiệm API", "", f"- Mục tiêu: {batch.get('requested_papers')} bài; trạng thái thực tế: {batch.get('status_counts')}.",
                  f"- Dừng do: {batch.get('stop_reason')}; còn chưa xử lý: {batch.get('unprocessed_papers')}; chi phí đo: {batch.get('measured_cost_usd')} USD.",
                  "- Phản hồi bị cắt hoặc JSON lỗi không được đưa vào đồ thị. Build cached-api chỉ đọc cache hợp lệ; bài chưa có cache dùng scientific_rules có ghi nguồn.", ""]
    if development:
        lines += ["## Phân tích lỗi phát triển, chưa phải đánh giá gold độc lập", "",
                  "11 bài tune do AI hỗ trợ đọc, 65 khái niệm tham chiếu. Đã dùng để phân tích và điều chỉnh hệ thống; "
                  "điểm không phản ánh chất lượng trên test hay toàn bộ corpus. Cùng một evaluator/canonicalizer cho mọi phương án.", "",
                  "| Phương án | Entity precision | Entity recall | Entity F1 | Relation F1 | Bài có cạnh SLM |", "|---|---:|---:|---:|---:|---:|"]
        for name, row in development["variants"].items():
            entity = row["entities_micro"]
            lines.append(f"| {name} | {number(entity['precision'])} | {number(entity['recall'])} | {number(entity['f1'])} | {number(row['relations_micro']['f1'])} | {row.get('papers_with_slm_edges')} |")
        lines += ["", "Bảng chi tiết từng loại và từng bài: development_comparison.json. Điểm human precision/recall/F1 vẫn pending đến khi có nhãn độc lập.", ""]
    if benchmark:
        lines += ["## Benchmark truy xuất", "",
                  "30 câu metadata có tập liên quan đầy đủ từ CSV gốc, 4 câu không có bằng chứng, 6 câu đường liên hệ 4–6 hop. "
                  "Đây là bộ chẩn đoán phát triển theo mẫu câu, không phải bộ QA ngữ nghĩa do người gán nhãn độc lập.", "",
                  "| Phương án | Hit@8 | MRR@8 | Recall@8 | Precision trên tài liệu trả về |", "|---|---:|---:|---:|---:|"]
        for name, row in benchmark["summary"].items():
            lines.append(f"| {name} | {number(row['hit_at_k'])} | {number(row['mrr_at_k'])} | {number(row['recall_at_k'])} | {number(row['precision_returned'])} |")
        lines += ["", f"Đường đi tìm đúng: {benchmark['path_successes']}/{benchmark['path_questions']}. "
                  "Đây là kiểm tra khả năng duyệt đồ thị, không phải bằng chứng vượt trội về sinh câu trả lời.", "",
                  "Metadata BM25 được bổ sung cùng tên tác giả/tổ chức; các phương án dùng chung corpus, alias, bộ lọc năm và k.", "",
                  "12 câu diễn đạt nội dung dựa trên tập tune có nhãn liên quan chưa đầy đủ; chỉ báo Hit/MRR, không tính precision/recall từ nhãn thiếu.", "",
                  "| Phương án | Semantic development Hit@8 | MRR@8 |", "|---|---:|---:|"]
        for name, row in benchmark.get("semantic_development", {}).get("summary", {}).items():
            lines.append(f"| {name} | {number(row['hit_at_k'])} | {number(row['mrr_at_k'])} |")
        lines += ["", "Chưa có điểm độ đúng/đầy đủ của câu trả lời cuối từ người đánh giá. Chi tiết truy xuất: rag_benchmark.json.", ""]
    neo = read_json(output / "neo4j_validation.json", {})
    sync = read_json(output / "neo4j_sync_result.json", {})
    if neo:
        lines += ["## Đồng bộ cơ sở dữ liệu", "",
                  f"- 14 loại quan hệ xã hội gốc khớp CSV: {neo.get('original_counts_match_csv')}.",
                  f"- Node đang hoạt động: {sum(r['count'] for r in neo.get('active_node_counts', []))}; "
                  f"cạnh đang hoạt động (gồm toàn bộ 14 loại gốc): {sum(r['count'] for r in neo.get('active_relation_counts', []))}.",
                  f"- Chế độ: {sync.get('mode')}; node/cạnh bị xóa: {sync.get('deleted_nodes_or_edges')}.",
                  "- Bản ghi dẫn xuất cũ được giữ với kgActive=false; truy vấn phiên bản hiện hành cần lọc cờ trên node và cạnh.", ""]
    auto = read_json(output / "evaluation/automatic_evaluation.json", {})
    if auto and auto.get("graph_snapshot") == snapshot:
        lines += ["## Đối chiếu với nhãn tự động", "",
                  f"Đã có nhãn cho {auto['distinct_labeled_papers']}/{auto['sample_size']} bài. Codex đọc một mẫu test gồm hai bài mỗi năm. "
                  "Lượt gán nhãn qua OpenRouter đọc tiêu đề và tóm tắt từ cùng mẫu đóng băng. Hai nguồn chỉ nhận văn bản, không nhận dự đoán của đồ thị.",
                  "", "| Nguồn nhãn | Đồ thị | Bài test | F1 thực thể | F1 quan hệ |", "|---|---|---:|---:|---:|"]
        for source, reference in auto["references"].items():
            for name, row in reference["splits"].get("test", {}).items():
                lines.append(f"| {source} | {name} | {row['papers_scored']} | {number(row['entities_micro']['f1'])} | {number(row['relations_micro']['f1'])} |")
        lines += ["", auto["note"], ""]
        run = auto.get("api_run", {})
        if run:
            status = "gặp giới hạn HTTP 429" if run.get("status") == "rate_limited" else run["status"]
            lines += [f"OpenRouter đã lưu {run['papers_labeled']} bài và {run['labels']} nhãn. Trạng thái {status}. "
                      f"Chi phí API ghi nhận trong lượt gần nhất là {run['cost_usd_this_run']} USD.", ""]
    overview = read_json(output / "overview.json", {})
    if overview.get("graph_snapshot") == snapshot and overview.get("focus"):
        focus = overview["focus"]
        lines += ["## Tổng quan trực quan", "",
                  f"{len(overview['topics'])} chủ đề tăng được hiển thị, bao phủ {overview['visible_distinct_papers']}/"
                  f"{overview['recent_labeled_papers']} bài gần đây có chủ đề ({overview['paper_coverage']:.1%}).",
                  f"Góc nhìn {focus['topic_name']} hiển thị {len(focus['nodes'])} nút và {len(focus['edges'])} cạnh dựa trên bằng chứng.",
                  f"Các cộng đồng hiển thị có {focus['covered_distinct_papers']}/{focus['topic_papers']} bài khác nhau về chủ đề. "
                  "Các thống kê mạng, truy xuất và suy luận vẫn dùng toàn bộ đồ thị.", ""]
        if (output / "research_overview.png").exists():
            lines += ["![Xu hướng và cộng đồng nghiên cứu](research_overview.png)", ""]
    human = read_json(output / "gold_evaluation.json", {})
    if (human.get("split") == "test" and human.get("papers_scored", 0) > 0
            and human.get("independent_human_papers") == human.get("papers_scored")
            and human.get("graph_snapshot") == snapshot):
        lines += ["## Điểm trên gold test có nguồn nhãn người", "", f"Số bài test: {human['papers_scored']}; mẫu cân bằng năm, không phải độ chính xác toàn corpus.",
                  "", "| Đối tượng | Precision | Recall | F1 |", "|---|---:|---:|---:|"]
        for label, key in (("Thực thể", "entities_micro"), ("Quan hệ", "relations_micro")):
            row = human[key]
            lines.append(f"| {label} | {number(row['precision'])} | {number(row['recall'])} | {number(row['f1'])} |")
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
