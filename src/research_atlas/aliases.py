"""Curated, type-specific aliases. Preserve observed strings in all evidence."""

from collections import defaultdict
from .common import normalise

GROUPS = {
    "Method": {
        "Graph Neural Networks": ("GNN", "GNNs", "Graph Neural Network", "mạng nơ ron đồ thị"),
        "Graph Convolutional Network": (
            "GCN",
            "GCNs",
            "Graph Convolutional Networks",
            "Graph convolutional neural networks",
        ),
        "Convolutional Neural Network": ("CNN", "CNNs", "convolutional neural networks"),
        "Generative Adversarial Networks": ("GAN", "GANs", "generative adversarial network"),
        "Retrieval-Augmented Generation": ("RAG",),
        "Transformer": ("Transformers",),
        "Long-Short Term Memory": ("LSTM",),
        "K-Means": ("KMeans",),
        "Deep Learning": ("học sâu",),
    },
    "Dataset": {
        "MS-COCO": ("Microsoft COCO", "MSCOCO"),
        "ImageNet": ("Image Net",),
        "CIFAR-10": ("CIFAR10",),
        "MIMIC-III": ("MIMIC III",),
        "MIMIC-IV": ("MIMIC IV",),
    },
    "Task": {
        "Question Answering": ("QA", "question-answering"),
        "Time Series Forecasting": ("Time-series Forecasting", "dự báo chuỗi thời gian"),
        "Anomaly Detection": ("phát hiện bất thường",),
        "Link Prediction": ("dự đoán liên kết",),
        "Recommendation": ("khuyến nghị", "gợi ý"),
        "Classification": ("phân loại",),
        "Community Detection": ("phát hiện cộng đồng",),
        "Node Classification": ("phân loại nút",),
    },
}
LOOKUP = {
    (kind, term.casefold()): canonical
    for kind, groups in GROUPS.items()
    for canonical, aliases in groups.items()
    for term in (canonical, *aliases)
}


def canonical_name(kind, name):
    return LOOKUP.get((kind, name.casefold()), name)


def variants(kind, name):
    canonical = canonical_name(kind, name)
    return sorted({name, canonical, *GROUPS.get(kind, {}).get(canonical, ())})


def query_forms(kind, name):
    return sorted({normalise(term) for term in variants(kind, name)}, key=lambda x: (-len(x), x))


def identity_report(authors):
    """Same names and shared external IDs are review signals, not merges."""
    index = defaultdict(set)
    for a in authors:
        for field in ("orcids", "openalex_ids"):
            for value in a.get(field) or []:
                if value:
                    index[field, value].add(a["id"])
    return [
        {"field": field, "identifier": value, "author_ids": sorted(ids)}
        for (field, value), ids in sorted(index.items())
        if len(ids) > 1
    ]


def canonical_id(span):
    from .semantic import entity_id

    return entity_id(span["kind"], canonical_name(span["kind"], span["name"]))


def canonical_entities(rows, mentions):
    values = {}
    for span in [s for r in rows for s in r["spans"]] + mentions:
        key = canonical_id(span)
        kind, name = span["kind"], span["name"]
        node = values.setdefault(
            key,
            dict(
                id=key,
                kind=kind,
                name=canonical_name(kind, name),
                aliases=variants(kind, name),
                observed=[],
                source_ids=[],
            ),
        )
        node["observed"] = sorted(set(node["observed"]) | {name})
        node["source_ids"] = sorted(set(node["source_ids"]) | {span["id"]})
        node["aliases"] = sorted(set(node["aliases"]) | {name})
    return list(values.values())


# Search labels bound to a specific ROR ID. Never merge organizations by name.
ORG_ALIASES = {
    "org:ror:03cve4549": ("Đại học Thanh Hoa", "Tsinghua"),
    "org:ror:02v51f717": ("Đại học Bắc Kinh",),
    "org:ror:00a2xv884": ("Đại học Chiết Giang",),
    "org:ror:0220qvk04": ("Đại học Giao thông Thượng Hải", "SJTU"),
    "org:ror:047426m28": ("UIUC", "University of Illinois at Urbana-Champaign"),
    "org:ror:04c4dkn09": ("USTC", "Đại học Khoa học và Công nghệ Trung Quốc"),
    "org:ror:01tgyzw49": ("NUS", "Đại học Quốc gia Singapore"),
    "org:ror:01zkghx44": ("Georgia Tech",),
    "org:ror:05apxxy63": ("KAIST",),
    "org:ror:042nb2s44": ("MIT", "Viện Công nghệ Massachusetts"),
    "org:ror:05x2bcf33": ("CMU", "Đại học Carnegie Mellon"),
    "org:ror:0300m5276": ("MSRA", "Microsoft Research Asia"),
}
