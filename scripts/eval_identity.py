"""Grade author identity using the ORCID printed on the paper as the answer key.

raw_orcid comes from the paper's own metadata, so it does not depend on how OpenAlex groups authors.
Each configuration hides that key and is scored on pairs of mentions: two mentions with the same
raw_orcid are the same person, two with different ones are not.

Output: results/identity_eval.md
"""
import importlib
from collections import defaultdict
from itertools import combinations

from common import RESULTS, write_text_atomic
from names import tokens

resolver = importlib.import_module("07_resolve_authors")


def pair_scores(test_mentions, label_of, answer=lambda m: m.raw_orcid):
    """Precision, recall and pair counts of a labelling, against the ORCID given by answer."""
    groups = defaultdict(list)
    for m in test_mentions:
        t = tokens(m.name)
        if t:
            groups[t[-1]].append(m)  # only same-surname pairs can be confused
    tp = fp = fn = 0
    examples = []
    for group in groups.values():
        for x, y in combinations(group, 2):
            if x.arxiv_id == y.arxiv_id:
                continue
            truth = answer(x) == answer(y)
            predicted = label_of(x) is not None and label_of(x) == label_of(y)
            if predicted and truth:
                tp += 1
            elif predicted:
                fp += 1
                if len(examples) < 5:
                    examples.append((x.name, y.name, x.arxiv_id, y.arxiv_id))
            elif truth:
                fn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn, "examples": examples}


def by_resolver(mentions, **switches):
    clusters, _ = resolver.resolve(mentions, **switches)
    return lambda m: clusters.find(m.mention_id)


def hide(mentions, field_values):
    """Copy of the mentions with some fields replaced."""
    return [m._replace(**field_values(m)) for m in mentions]


def fmt(x):
    return "không có cặp" if x is None else f"{x:.1%}"


def evaluate(mentions):
    test = [m for m in mentions if m.raw_orcid]
    # Full rules, with the answer hidden: only the ORCID OpenAlex assigned remains
    answer_hidden = hide(mentions, lambda m: {"orcid": m.tex_orcid or m.assigned_orcid})
    # Nothing from OpenAlex at all: the identity the paper itself supports
    email_only = hide(mentions, lambda m: {"orcid": None, "oa_id": None, "observed_orcids": None})

    configs = {
        "Tên giống hệt": lambda m: " ".join(tokens(m.name)) or None,
        "Chỉ ID OpenAlex": lambda m: m.oa_id,
        "Chỉ ORCID OpenAlex gán": lambda m: m.assigned_orcid,
        "Tên + email (không dùng gì từ OpenAlex)": by_resolver(email_only, use_orcid=False, use_openalex=False),
        "Toàn bộ luật, ẩn ORCID ghi trên bài": by_resolver(answer_hidden),
    }
    results = {name: pair_scores(test, label) for name, label in configs.items()}
    return len(test), len({m.raw_orcid for m in test}), results


def evaluate_with_tex(mentions):
    """The same rules against the ORCID in the LaTeX source, which OpenAlex cannot have inferred it from."""
    test = [m for m in mentions if m.tex_orcid]
    tex = lambda m: m.tex_orcid
    hidden = hide(mentions, lambda m: {"orcid": m.raw_orcid or m.assigned_orcid})
    configs = {
        "Tên giống hệt": lambda m: " ".join(tokens(m.name)) or None,
        "Chỉ ID OpenAlex": lambda m: m.oa_id,
        "Chỉ ORCID OpenAlex gán": lambda m: m.assigned_orcid,
        "Toàn bộ luật, ẩn ORCID trong LaTeX": by_resolver(hidden),
    }
    results = {name: pair_scores(test, label, answer=tex) for name, label in configs.items()}
    return len(test), len({m.tex_orcid for m in test}), results


def main():
    _, mentions = resolver.load_mentions()
    n_test, n_people, results = evaluate(mentions)
    n_tex, n_tex_people, tex_results = evaluate_with_tex(mentions)
    lines = [
        "# Kiểm chứng định danh tác giả", "",
        f"Đáp án: ORCID ghi trên bài ({n_test} lượt tác giả, {n_people} ORCID). Chấm theo cặp lượt tác giả cùng họ, khác bài.", "",
        "| Cách phân biệt | Precision | Recall | Đúng | Gộp nhầm | Bỏ sót |", "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {fmt(r['precision'])} | {fmt(r['recall'])} | {r['tp']} | {r['fp']} | {r['fn']} |")
    lines += ["", "Precision: trong các cặp được gộp, bao nhiêu là cùng một người. Recall: trong các cặp thật sự "
              "cùng một người, bao nhiêu được gộp. Hai ORCID khác nhau của cùng một người bị tính là khác người, "
              "nên precision thực có thể cao hơn số này một chút.", "",
              "**Lưu ý về độc lập:** ORCID OpenAlex gán có thể được suy ra chính từ ORCID ghi trên bài, nên các dòng dùng "
              "OpenAlex có thể cao hơn thực tế. Bảng dưới dùng đáp án OpenAlex không suy ra được.", "",
              "## Đáp án độc lập: ORCID tác giả ghi trong LaTeX", "",
              f"{n_tex} lượt tác giả, {n_tex_people} ORCID, lấy từ HTML của ar5iv.", "",
              "| Cách phân biệt | Precision | Recall | Đúng | Gộp nhầm | Bỏ sót |", "|---|---|---|---|---|---|"]
    for name, r in tex_results.items():
        lines.append(f"| {name} | {fmt(r['precision'])} | {fmt(r['recall'])} | {r['tp']} | {r['fp']} | {r['fn']} |")
    lines += ["", "## Ví dụ gộp nhầm khi chỉ dùng tên", ""]
    lines += [f"- {a} / {b} ({x}, {y})" for a, b, x, y in results["Tên giống hệt"]["examples"]]
    lines += ["", "## Ví dụ gộp nhầm của toàn bộ luật", ""]
    lines += [f"- {a} / {b} ({x}, {y})" for a, b, x, y in results["Toàn bộ luật, ẩn ORCID ghi trên bài"]["examples"]] or ["- Không có"]
    lines.append("")
    write_text_atomic(RESULTS / "identity_eval.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
