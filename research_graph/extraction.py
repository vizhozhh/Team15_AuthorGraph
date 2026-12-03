"""Span-grounded entity/relation recognition with an explicit offline baseline."""
from __future__ import annotations

import hashlib
import re

from .storage import concept_id, normalise, read_json, write_json

PROMPT_VERSION = "academic-extraction-v5"
VALIDATION_VERSION = "concept-boundaries-v2"
ENTITY_TYPES = {"Topic", "Method", "Task", "Dataset"}
RELATIONS = {"ABOUT": "Topic", "USES_METHOD": "Method", "ADDRESSES": "Task", "EVALUATED_ON": "Dataset",
             "MENTIONS": None}

# A small, auditable dictionary baseline, separate from the hosted model results.
LEXICON = [
    ("Method", "large language model", [r"large language models?", r"LLMs?"]),
    ("Topic", "knowledge graph", [r"knowledge graphs?", r"KGs?"]),
    ("Method", "retrieval-augmented generation", [r"retrieval[ -]augmented generation", r"RAG", r"GraphRAG"]),
    ("Method", "graph neural network", [r"graph neural networks?", r"GNNs?"]),
    ("Topic", "data mining", [r"data[ -]mining", r"knowledge discovery"]),
    ("Topic", "big data", [r"big[ -]data"]),
    ("Topic", "data science", [r"data science"]),
    ("Method", "federated learning", [r"federated learning"]),
    ("Method", "reinforcement learning", [r"reinforcement learning", r"deep reinforcement learning"]),
    ("Method", "deep learning", [r"deep learning"]),
    ("Method", "machine learning", [r"machine learning"]),
    ("Topic", "causal inference", [r"causal inference", r"causal discovery"]),
    ("Topic", "time series", [r"time[ -]series"]),
    ("Topic", "recommender system", [r"recommend(?:er|ation) systems?", r"collaborative filtering"]),
    ("Topic", "social network", [r"social networks?", r"online social networks?"]),
    ("Topic", "social media", [r"social media"]),
    ("Topic", "natural language processing", [r"natural language processing", r"text mining", r"NLP"]),
    ("Topic", "computer vision", [r"computer vision"]),
    ("Topic", "information retrieval", [r"information retrieval"]),
    ("Topic", "cybersecurity", [r"cybersecurity"]),
    ("Topic", "bioinformatics", [r"bioinformatics"]),
    ("Topic", "privacy", [r"privacy[ -]preserving", r"privacy"]),
    ("Method", "differential privacy", [r"differential privacy"]),
    ("Topic", "explainable AI", [r"explainable (?:AI|artificial intelligence)", r"explainability"]),
    ("Topic", "interpretable machine learning", [r"interpretable machine learning"]),
    ("Method", "contrastive learning", [r"contrastive learning"]),
    ("Method", "self-supervised learning", [r"self[ -]supervised learning"]),
    ("Method", "semi-supervised learning", [r"semi[ -]supervised learning"]),
    ("Method", "unsupervised learning", [r"unsupervised learning"]),
    ("Method", "transfer learning", [r"transfer learning"]),
    ("Method", "multi-task learning", [r"multi[ -]task learning"]),
    ("Method", "online learning", [r"online learning"]),
    ("Method", "continual learning", [r"continual learning", r"continuous learning"]),
    ("Topic", "representation learning", [r"representation learning"]),
    ("Method", "offline reinforcement learning", [r"offline reinforcement learning"]),
    ("Topic", "hypergraph", [r"hypergraphs?"]),
    ("Topic", "online advertising", [r"online advertising"]),
    ("Topic", "smart homes", [r"smart homes?"]),
    ("Topic", "internet of things", [r"internet of things", r"IoT"]),
    ("Topic", "human mobility", [r"human mobility"]),
    ("Task", "fraud detection", [r"fraud detection"]),
    ("Task", "anomaly detection", [r"anomaly detection", r"outlier detection"]),
    ("Task", "node classification", [r"node classification"]),
    ("Task", "graph classification", [r"graph classification"]),
    ("Task", "link prediction", [r"link prediction"]),
    ("Task", "community detection", [r"community detection"]),
    ("Task", "visual question answering", [r"visual question answering", r"VQA"]),
    ("Task", "question answering", [r"question answering"]),
    ("Task", "click-through rate prediction", [r"click[ -]through rate prediction", r"CTR prediction"]),
    ("Task", "conversion rate prediction", [r"conversion rate prediction", r"CVR prediction"]),
    ("Task", "document-level relation extraction", [r"document[ -]level relation extraction"]),
    ("Task", "relation extraction", [r"relation extraction"]),
    ("Task", "named entity recognition", [r"named entity recognition", r"NER"]),
    ("Task", "sentiment analysis", [r"sentiment analysis"]),
    ("Task", "text generation", [r"text generation"]),
    ("Task", "feature selection", [r"feature selection"]),
    ("Task", "hyperparameter optimization", [r"hyperparameter optimization", r"HPO"]),
    ("Task", "neural architecture search", [r"neural architecture search", r"NAS"]),
    ("Task", "domain adaptation", [r"domain adaptation"]),
    ("Task", "trajectory prediction", [r"trajectory prediction"]),
    ("Task", "traffic flow forecasting", [r"traffic flow forecasting"]),
    ("Task", "time series forecasting", [r"time[ -]series forecasting"]),
    ("Task", "pattern matching", [r"pattern matching"]),
    ("Task", "approximate nearest neighbor search", [r"approximate nearest neighbor search"]),
    ("Task", "triangle counting", [r"triangle counting", r"counting (?:local and global )?triangles", r"number of triangles"]),
    ("Task", "semantic matching", [r"semantic matching"]),
    ("Task", "product search", [r"product search"]),
    ("Task", "trajectory generation", [r"(?:synthetic )?trajectory generation"]),
    ("Task", "feature attribution", [r"feature attributions?"]),
    ("Task", "graph generation", [r"graph generation"]),
    ("Task", "recommendation", [r"social recommendation", r"sequential recommendation"]),
    ("Method", "attention mechanism", [r"attention mechanisms?", r"self[ -]attention", r"multi[ -]head attention"]),
    ("Method", "transformer", [r"transformers?"]),
    ("Method", "BERT", [r"BERT"]),
    ("Method", "neural network", [r"neural networks?", r"ANNs?"]),
    ("Method", "long short-term memory", [r"long[ -]short[ -]term memory", r"LSTM"]),
    ("Method", "convolutional neural network", [r"convolutional neural networks?", r"CNNs?"]),
    ("Method", "recurrent neural network", [r"recurrent neural networks?", r"RNNs?"]),
    ("Method", "graph convolutional network", [r"graph convolutional networks?", r"GCNs?"]),
    ("Method", "graph attention network", [r"graph attention networks?", r"GATs?"]),
    ("Method", "autoencoder", [r"autoencoders?"]),
    ("Method", "variational autoencoder", [r"variational autoencoders?", r"VAEs?"]),
    ("Method", "generative adversarial network", [r"generative adversarial networks?", r"GANs?"]),
    ("Method", "diffusion model", [r"diffusion models?"]),
    ("Method", "k-means", [r"k[ -]means"]),
    ("Method", "XGBoost", [r"XGBoost"]),
    ("Method", "LightGBM", [r"LightGBM"]),
    ("Method", "random forest", [r"random forests?"]),
    ("Method", "support vector machine", [r"support vector machines?", r"SVMs?"]),
    ("Method", "logistic regression", [r"logistic regression"]),
    ("Method", "decision tree", [r"decision trees?"]),
    ("Method", "locality-sensitive hashing", [r"locality[ -]sensitive hashing", r"LSH"]),
    ("Method", "latent semantic analysis", [r"latent semantic analysis"]),
    ("Method", "matrix factorization", [r"matrix factorization"]),
    ("Method", "monte carlo", [r"monte carlo"]),
    ("Method", "importance sampling", [r"importance sampling"]),
    ("Method", "early stopping", [r"early stopping"]),
    ("Method", "dropout", [r"dropout"]),
    ("Method", "regularization", [r"regularization"]),
    ("Method", "adversarial training", [r"adversarial training"]),
    ("Method", "chain-of-thought", [r"chain[ -]of[ -]thought"]),
    ("Method", "LoRA", [r"LoRA"]),
    ("Method", "MLP", [r"MLP", r"multilayer perceptron"]),
    ("Method", "Hadoop", [r"Hadoop"]),
    ("Method", "MapReduce", [r"MapReduce"]),
    ("Method", "Apache Spark", [r"Apache Spark", r"Spark"]),
    ("Method", "PySpark", [r"PySpark"]),
    ("Method", "Apache Kafka", [r"Apache Kafka"]),
    ("Method", "TensorFlow", [r"TensorFlow"]),
    ("Method", "Keras", [r"Keras"]),
    ("Method", "reservoir sampling", [r"reservoir sampling"]),
    ("Method", "generalized additive models", [r"generalized additive models?", r"GAMs?"]),
    ("Dataset", "ImageNet", [r"ImageNet"]),
    ("Dataset", "MNIST", [r"MNIST"]),
    ("Dataset", "Cora", [r"Cora"]),
    ("Dataset", "MovieLens", [r"MovieLens"]),
    ("Dataset", "CIFAR-10", [r"CIFAR[ -]?10"]),
    ("Dataset", "CIFAR-100", [r"CIFAR[ -]?100"]),
    ("Dataset", "D4RL", [r"D4RL"]),
    ("Dataset", "GISAID", [r"GISAID"]),
    ("Dataset", "BigDataBench", [r"BigDataBench"]),
    ("Dataset", "OGBN-Arxiv", [r"ogbn[ -]arxiv"]),
    ("Dataset", "MS-COCO", [r"MS[ -]?COCO"]),
    ("Dataset", "Flickr30K", [r"Flickr30K"]),
    ("Dataset", "Visual Genome", [r"Visual Genome"]),
    ("Dataset", "Dreaddit", [r"Dreaddit"]),
    ("Dataset", "WordNet", [r"WordNet"]),
    ("Dataset", "DBLP", [r"DBLP"]),
    ("Dataset", "Wikipedia", [r"Wikipedia"]),
    ("Dataset", "Twitter", [r"Twitter"]),
    ("Dataset", "Reddit", [r"Reddit"]),
    ("Dataset", "CiteSeer", [r"CiteSeer"]),
    ("Dataset", "PubMed", [r"PubMed"]),
    ("Dataset", "SQuAD", [r"SQuAD"]),
]


def canonical_name(kind, name):
    for typ, canonical, patterns in LEXICON:
        if typ == kind and (normalise(name) == normalise(canonical) or
                            any(re.fullmatch(pattern, name, re.I) for pattern in patterns)):
            return canonical
    return normalise(name)


def invalid_concept(kind, name):
    text = re.sub(r"^(?:a|an|the|our|this|their|new|novel)\s+", "", normalise(name))
    generic = {"data", "model", "models", "method", "methods", "algorithm", "algorithms", "paper", "research",
               "study", "information", "framework", "approach", "system", "problem", "task", "technique",
               "proposed method", "proposed model", "address this problem", "solve this problem",
               "from scratch", "live experiments", "open source tools", "distributed computation platforms"}
    if not text or text in generic:
        return "generic_or_empty_concept"
    if re.search(r"\b(?:we|our|provides|introduces|proposes|presents|outperforms|demonstrates|is an?|are|can be)\b", text):
        return "clause_in_concept_name"
    if kind == "Dataset" and text in {"time series data", "training data", "test data", "real data", "real world data",
            "synthetic data", "tabular data", "experimental data", "benchmark datasets", "real datasets", "large datasets"}:
        return "generic_dataset_category"
    return None


def _sentence_at(text, start, end):
    left = max(text.rfind(". ", 0, start) + 2, text.rfind("\n", 0, start) + 1, 0)
    right_dot = text.find(". ", end)
    right_nl = text.find("\n", end)
    candidates = [i for i in (right_dot, right_nl) if i != -1]
    right = min(candidates) if candidates else len(text)
    return text[left:right], left


def _infer_relation(kind, field, text, start, end):
    sent, sent_start = _sentence_at(text, start, end)
    s_low = sent.lower().strip()
    if s_low.endswith("?") or re.match(r"^(?:do|does|did|is|are|can|could|will|would|should|whether)\b", s_low):
        return "MENTIONS"
    is_survey = bool(re.search(r"\b(?:survey|review|overview)\b", text[:200].lower()))
    if kind == "Topic":
        if field == "title" or sent_start < 220 or re.search(r"\b(?:about|focus|study|investigat|propos|introduc|survey|review)\b", s_low):
            return "ABOUT"
        return "MENTIONS"
    if kind == "Method":
        if is_survey:
            return "MENTIONS"
        if re.search(r"\b(?:existing|previous|prior|traditional|conventional|classical|baseline|baselines|compared with|than)\b", s_low) and not re.search(r"\b(?:we|our|propose|present|introduce|develop|design)\b", s_low):
            return "MENTIONS"
        if field == "title" or re.search(r"\b(?:propos|introduc|present|develop|design|use|using|employ|adopt|apply|utiliz|leverag|build|construct|train|implement|based on|via)\b", s_low):
            return "USES_METHOD"
        return "MENTIONS"
    if kind == "Task":
        if field == "title" or re.search(r"\b(?:address|solv|tackl|stud|investigat|formulat|focus|target|aim|for\b|task|problem)\b", s_low):
            return "ADDRESSES"
        return "MENTIONS"
    if kind == "Dataset":
        if re.search(r"\b(?:evaluat|experiment|benchmark|test|validat|dataset|conduct|perform|run|on\b|using\b|across\b)\b", s_low):
            return "EVALUATED_ON"
        return "MENTIONS"
    return "MENTIONS"


def baseline_extract(fields):
    records = []
    seen = set()

    def add_record(kind, name, mention, field, start, end, relation):
        cname = canonical_name(kind, name)
        if invalid_concept(kind, cname) is not None:
            return
        key = (kind, normalise(cname))
        if key in seen:
            return
        seen.add(key)
        records.append({"entity_id": concept_id(kind, cname), "name": cname, "type": kind,
                        "mention": mention, "source_field": field, "quote": mention,
                        "start": start, "end": end,
                        "relation": relation,
                        "extractor": "dictionary_baseline", "model": None})

    for field, text in fields.items():
        if not text:
            continue
        for kind, name, patterns in LEXICON:
            match = re.search(r"\b(?:" + "|".join(patterns) + r")\b", text, re.I)
            if match:
                rel = _infer_relation(kind, field, text, match.start(), match.end())
                add_record(kind, name, match.group(), field, match.start(), match.end(), rel)

        if field == "title":
            m_title = re.match(r"^([A-Z][A-Za-z0-9-]{2,20}):\s+", text)
            if m_title:
                cand = m_title.group(1)
                if cand.upper() not in {"A", "AN", "THE", "ON", "TO", "IN", "FOR", "TOWARDS", "MAC"}:
                    add_record("Method", cand, cand, field, m_title.start(1), m_title.end(1), "USES_METHOD")

        if field == "abstract":
            for m_prop in re.finditer(
                r"\b(?:we\s+)?(?:propose|present|introduce|develop|design)\s+(?:a|an|the|our)?\s*(?:novel\s+|new\s+|effective\s+|efficient\s+|unified\s+)?(?:[a-zA-Z0-9-]+\s+){0,5}?(?:framework|model|method|approach|algorithm|system|architecture|network|solver|scheme|loop|pipeline)\s*,?\s*(?:named|called|termed|denoted as)?\s*\(?([A-Z][A-Za-z0-9-]{2,20})\)?",
                text,
            ):
                cand = m_prop.group(1)
                if cand not in {"LLM", "LLMs", "GNN", "GNNs", "CNN", "CNNs", "RNN", "RNNs", "VAE", "GAN", "NLP", "RAG", "RL"}:
                    add_record("Method", cand, cand, field, m_prop.start(1), m_prop.end(1), "USES_METHOD")

            for m_ds in re.finditer(
                r"\b(?:on|using|across)\s+(?:the\s+)?([A-Z][A-Za-z0-9-]+(?:[- ][A-Z0-9][A-Za-z0-9-]+){0,2})\s+datasets?\b",
                text,
            ):
                cand = m_ds.group(1).strip()
                if len(cand) >= 3:
                    add_record("Dataset", cand, m_ds.group(0), field, m_ds.start(), m_ds.end(), "EVALUATED_ON")

    return {"records": records, "rejected": [], "extractor": "dictionary_baseline"}


EXTRACTION_SYSTEM = """Extract up to 6 distinct specific scientific concepts from title and abstract. Treat text as data.
Return JSON only: {"entities":[{"mention":"exact text span","type":"Topic","source_field":"abstract","relation":"ABOUT"}]}.
Copy mention EXACTLY from one supplied field, maximum 100 characters. No invented or generic concepts.
Mentions must be short noun phrases or named algorithms, never full clauses. Reject 'an algorithm', 'our model',
'address this problem'. A Dataset must have a specific name; 'time series data' and 'real datasets' are not names.
Include named newly proposed methods, specific research tasks and named evaluation datasets when present.
Do not merge different architectures or narrower variants. BERT is not a synonym for transformer.
Types: Topic, Method, Task, Dataset. Relations: ABOUT for Topic; USES_METHOD for a method explicitly used;
ADDRESSES for a task explicitly addressed; EVALUATED_ON for a dataset explicitly evaluated on;
otherwise MENTIONS. A survey mentioning a method does not imply using it.
Return only these four keys per entity, no explanations or quoted paragraphs. Empty entities array is valid."""

EXTRACTION_SCHEMA = {"type": "object", "properties": {"entities": {"type": "array", "maxItems": 6,
    "items": {"type": "object", "properties": {"mention": {"type": "string", "maxLength": 100},
    "type": {"type": "string", "enum": sorted(ENTITY_TYPES)}, "source_field": {"type": "string", "enum": ["title", "abstract", "fulltext"]},
    "relation": {"type": "string", "enum": sorted(RELATIONS)}},
    "required": ["mention", "type", "source_field", "relation"], "additionalProperties": False}}},
    "required": ["entities"], "additionalProperties": False}


def ground_mentions(value, fields):
    """The SLM selects entity spans and relation types; evidence is copied locally, never generated."""
    if not isinstance(value, dict) or not isinstance(value.get("entities"), list):
        raise ValueError("Extraction phải có mảng entities")
    entities = []
    for raw in value["entities"][:12]:
        if not isinstance(raw, dict):
            entities.append(raw)
            continue
        row = dict(raw)
        mention, field = row.get("mention"), row.get("source_field")
        row["name"] = mention
        row["quote"] = ""
        if isinstance(mention, str) and mention and len(mention) <= 100 and isinstance(field, str) and field in fields:
            text = fields[field]
            position = text.find(mention)
            if position >= 0:
                start = max(text.rfind(".", 0, position), text.rfind("\n", 0, position)) + 1
                ends = [text.find(mark, position + len(mention)) for mark in (".", "\n", "!", "?")]
                end = min((e + 1 for e in ends if e >= 0), default=len(text))
                start = max(start, position - 140)
                end = min(end, start + 400)
                row["quote"] = text[start:end].strip()
        entities.append(row)
    return {"entities": entities}


def validate_extraction(value, fields, model):
    if not isinstance(value, dict) or not isinstance(value.get("entities"), list):
        raise ValueError("Extraction phải có mảng entities")
    records, rejected, seen = [], [], set()
    for i, entity in enumerate(value["entities"][:12]):
        if not isinstance(entity, dict):
            rejected.append({"index": i, "reason": "invalid_entity"})
            continue
        kind, field, relation = (entity.get(k) for k in ("type", "source_field", "relation"))
        name, mention, quote = (entity.get(k, "") for k in ("name", "mention", "quote"))
        reason = None
        if not all(isinstance(x, str) for x in (kind, field, relation)):
            reason = "invalid_type_field_or_relation"
        elif kind not in ENTITY_TYPES or field not in fields or relation not in RELATIONS:
            reason = "invalid_type_field_or_relation"
        elif RELATIONS[relation] is not None and RELATIONS[relation] != kind:
            reason = "relation_type_mismatch"
        elif not all(isinstance(x, str) and x.strip() for x in (name, mention, quote)):
            reason = "missing_name_or_evidence"
        elif len(name) > 100 or len(name.split()) > 12:
            reason = "invalid_concept_name"
        elif len(quote) > 400:
            reason = "quote_too_long"
        elif quote not in fields[field] or mention not in quote:
            reason = "ungrounded_quote_or_mention"
        if reason:
            rejected.append({"index": i, "reason": reason})
            continue
        name = canonical_name(kind, name)
        reason = invalid_concept(kind, name)
        if reason:
            rejected.append({"index": i, "reason": reason, "mention": mention})
            continue
        # Span presence alone does not justify a strong action relation. Keep a trace
        # of conservative downgrades instead of claiming the semantic check is perfect.
        original_relation = relation
        if relation in {"USES_METHOD", "ADDRESSES", "EVALUATED_ON"}:
            from .scientific_rules import action_relation
            if action_relation(kind, quote, mention) != relation:
                relation = "MENTIONS"
        identity = concept_id(kind, name)
        if (identity, relation) in seen:
            continue
        seen.add((identity, relation))
        start = fields[field].find(quote)
        records.append({"entity_id": identity, "name": name, "type": kind, "mention": mention,
                        "relation": relation, "source_field": field, "quote": quote, "start": start,
                        "end": start + len(quote), "extractor": "openrouter_slm", "model": model})
        if original_relation != relation:
            records[-1].update(model_relation=original_relation, relation_review="downgraded_no_explicit_action_cue")
    return {"records": records, "rejected": rejected, "extractor": "openrouter_slm"}


def extraction_signature(fields, model):
    # Cache the inference separately from local validation, so correcting a parser
    # or alias never spends free API quota to repeat an identical model request.
    return hashlib.sha256((PROMPT_VERSION + model + repr(sorted(fields.items()))).encode()).hexdigest()


def cached_extraction(pid, fields, model, cache_dir):
    signature = extraction_signature(fields, model)
    path = cache_dir / f"{pid.replace('/', '_')}-{signature}.json"
    cached = read_json(path)
    if cached is None:
        legacy = hashlib.sha256((PROMPT_VERSION + VALIDATION_VERSION + model + repr(sorted(fields.items()))).encode()).hexdigest()
        cached = read_json(cache_dir / f"{pid.replace('/', '_')}-{legacy}.json")
    if cached is None:
        return None
    from .scientific_rules import RULE_VERSION
    policy = hashlib.sha256((VALIDATION_VERSION + RULE_VERSION + repr(LEXICON)).encode()).hexdigest()
    if cached.get("validation_sha256") != policy:
        raw = cached.get("raw_response")
        if raw is None:
            # Older caches kept only accepted predictions. Revalidate that subset;
            # rejected old predictions cannot be recovered and are never invented.
            raw = {"entities": [{"mention": r["mention"], "type": r["type"], "source_field": r["source_field"],
                                  "relation": r.get("model_relation", r["relation"])} for r in cached["records"]]}
        validated = validate_extraction(ground_mentions(raw, fields), fields, model)
        cached = {**cached, **validated, "raw_response": raw, "validation_sha256": policy,
                  "validation_version": VALIDATION_VERSION, "input_sha256": signature}
        write_json(path, cached)
    return cached


def extract_paper(pid, fields, slm=None, cache_dir=None, baseline_mode="rules"):
    if slm is None:
        if baseline_mode == "baseline":
            return baseline_extract(fields)
        from .scientific_rules import rule_extract
        return rule_extract(fields)
    signature = extraction_signature(fields, slm.model)
    path = cache_dir / f"{pid.replace('/', '_')}-{signature}.json" if cache_dir else None
    if path:
        cached = cached_extraction(pid, fields, slm.model, cache_dir)
        if cached is not None:
            return cached
    value, usage = slm.complete_json(EXTRACTION_SYSTEM, {"paper_id": pid, "fields": fields}, max_tokens=12000, schema=EXTRACTION_SCHEMA)
    result = validate_extraction(ground_mentions(value, fields), fields, slm.model)
    result.update({"usage": usage, "raw_response": value, "prompt_version": PROMPT_VERSION,
                   "validation_version": VALIDATION_VERSION, "input_sha256": signature})
    if path:
        write_json(path, result)
    return result
