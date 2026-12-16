"""Conservative syntax checks on marked scientific sentences."""
import re

DATA_CUE = r"\b(?:datasets?|data sets?|benchmarks?|corpus|corpora|database|collections?)\b"
ACTION = r"\b(?:appl\w*|evaluat\w*|experiment\w*|test\w*|train\w*|pretrain\w*|validat\w*|analy[sz]\w*|achiev\w*|outperform\w*|improv\w*|results?|perform\w*|using|use[ds]?)\b"
TASK_CUE = r"\b(?:for|using|via|with|through|based|to solve|to address|to tackle|to improve|outperform\w*|achiev\w*|propos\w*|appl\w*|perform\w* on)\b"
EXCLUDE = r"\b(?:future work|survey|perspective|unexplored|previously|prior work|does not|do not|cannot|without using|not used|fail(?:s|ed)? to|recently|e\.g\.|such as)\b"


def linkage(row):
    if len(row["spans"]) != 2 or not row["accepted"]:
        return False
    m,t = row["spans"]
    sentence = row["marked"]
    if (re.search(EXCLUDE, sentence, re.I) or len(sentence)>550 or min(m["confidence"],t["confidence"])<.42
            or any(not re.fullmatch(r"[\w][\w ,()+./&'-]*", e["name"]) for e in (m,t))
            or m["name"].casefold() in {"data mining","ai","data science","big data","ctr","cider-d",
                                         "pdfs","map","ip","nlp","covid-19","auc","accuracy","gps","iot"}
            or t["name"].lower() in {"detection","ml","cv","nlp","machine learning","ai","learning","ir"}):
        return False
    if t["kind"]=="Dataset":
        return bool((t.get("detector") or re.search(DATA_CUE,sentence,re.I)) and re.search(ACTION,sentence,re.I)
                    and not re.search(r"\b(?:amazon ec2|aws|covid-19 pandemic|mapreduce|gpus?|cuda)\b", t["name"],re.I))
    return bool(re.search(TASK_CUE, sentence, re.I))


def supported(row, second):
    """Use precision-oriented syntax gates after the broad first pass."""
    m,t = row["spans"]
    text = row["marked"]
    if re.search(r"\b(?:e\.g\.|such as|has to address|popular|compared with|against|previous|future work|"
                 r"widely used|have been|among various|comparison|as well as existing|including several|"
                 r"in recent years|we compare|compared to|advantages over|improvement over|provenance tracking)\b",text,re.I):
        return False
    if m["name"].casefold() in {"didi","roc","us","apis","kg","jvm","tpus","poi","ml","graph theory",
                                 "automated data science","lm","graph-based ai","machine-learning","graphworld"}:
        return False
    if (re.search(r"\b(?:vision paper|in contrast|overview|unable to|fail to|not able|"
                  r"do not|does not|not suitable|rather than|instead of|not for|cannot|"
                  r"benchmark for|dataset for|dataset of|corpus for|prior to|faster than|diagnostic suites|outperforms all existing|we evaluate two tasks|feature complexity signature)\b",text,re.I) or
            re.search(r"\[M:[^\]]+\]-[A-Za-z0-9]",text) or
            m["name"].casefold() in {"bidirectional","unidirectional","multi-modal","proposed","generator","crps","multi-foundation"}):
        return False
    if (re.search(r"\[M:[^\]]+\] (?:Discovery|Search|Network|Learning|Model Guidance)\b",text)
            or re.search(r"\[D:[^\]]+\] (?:Math|publications)\b",text)
            or "along with" in text or "via multimodal information and" in text):
        return False
    if any(s["name"].count("(")!=s["name"].count(")") for s in (m,t)):
        return False
    if t["kind"]=="Dataset":
        if second["judgment"] not in ("A","P","E"):
            return False
        if re.search(r"\[M:[^\]]+\] and \[D:|\[D:[^\]]+\]'s|\b(?:comparabl\w*|over the state|"
                     r"outperforms the state|generator parameters|benchmark arbitrary|dataset tool|"
                     r"over previous|vs\.?|hosted|other than|as opposed)\b",text,re.I):
            return False
        if not t.get("detector") and not re.search(
                r"\[D:[^\]]+\] (?:dataset|data set|corpus|benchmark)|\[D:[^\]]*(?:dataset|database|benchmark)\]"
                r"|\bon (?:the )?\[D:|datasets? (?:of |from )?\[D:",text,re.I):
            return False
        return True
    if re.search(r"\[M:[^\]]+\], (?:an? )?[^,]{0,72}\bdataset\b|along with \[M:|with baselines|"
                 r"\b(?:robust|enhanced|automatic) detection\b|\b(?:dataset|benchmark) (?:called|named) \[M:", text,re.I):
        return False
    if re.search(r"(?:model|session|stack|graphs|programs|attacks|applications|algorithm|framework|architecture)$|---",
                 t["name"],re.I):
        return False
    if m["start"] < t["start"]:
        middle = text.split("[M:",1)[1].split("]",1)[1].split("[T:",1)[0]
        cue = r"\b(?:for|improve\w*|to solve|to perform|to address|to tackle|to support|appl\w*|outperform\w*|achiev\w*)\b"
        if row["field"]=="title" and middle.strip().startswith(":"):
            return True
    else:
        middle = text.split("[T:",1)[1].split("]",1)[1].split("[M:",1)[0]
        cue = r"\b(?:using|via|based on|with|through|adopting|by applying|by proposing)\b"
    return len(middle)<135 and bool(re.search(cue,middle,re.I)) and not re.search(
        r"\b(?:including|namely|different|unrelated|other than|whereas|rather than)\b",middle,re.I)


