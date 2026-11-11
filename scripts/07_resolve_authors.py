"""Phase 5: decide which mentions are the same person.

Identity, in order. Every step requires compatible names across the whole cluster, and two authors
of one paper are never merged:
  1. ORCID: the ORCID printed on the paper first (raw_orcid), else the one OpenAlex assigned
  2. Name + email, when there is no ORCID; also attaches ORCID-less mentions to a person who has one
  3. Name + OpenAlex ID, when there is neither
  4. Nothing: the mention stays alone (unresolved). Better split than wrongly merged

OpenAlex alone is not proof. Its author clusters sometimes mix people who share a name: one "Ying
Ding" record holds 5 ORCIDs. So:
  - Two ORCIDs merge only with evidence: the same email, or OpenAlex lists both AND the two share a
    coauthor or organisation. Otherwise both are flagged `review` and stay apart.
  - Two clusters with different emails merge on an OpenAlex ID only if they share a coauthor or
    organisation (a person who moved institutions and changed address).

Output: data/author_clusters.parquet, data/author_identity.parquet,
        data/eval_items/author_merge.jsonl, results/phase_5.md
"""
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd

from common import DATA, RESULTS, write_jsonl, write_text_atomic
from names import compatible_with_evidence, tokens


class Clusters:
    """Union-find over mentions that refuses any merge breaking the identity constraints."""

    def __init__(self, mentions):
        self.parent = {m.mention_id: m.mention_id for m in mentions}
        self.names = {m.mention_id: {m.name} for m in mentions}
        self.papers = {m.mention_id: {m.arxiv_id} for m in mentions}
        self.orcids = {m.mention_id: {m.orcid} if m.orcid else set() for m in mentions}
        self.emails = {m.mention_id: {m.email} if m.email else set() for m in mentions}
        self.rejected = Counter()
        self.log = []
        self.multi_orcid = set()
        self.review = set()

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def problem(self, a, b, allow_two_orcids=False):
        if self.papers[a] & self.papers[b]:
            return "same_paper"
        if not allow_two_orcids and len(self.orcids[a] | self.orcids[b]) > 1:
            return "orcid_conflict"
        if not all(compatible_with_evidence(x, y) for x in self.names[a] for y in self.names[b]):
            return "name_conflict"
        return None

    def union(self, x, y, step, allow_two_orcids=False):
        a, b = self.find(x), self.find(y)
        if a == b:
            return False
        problem = self.problem(a, b, allow_two_orcids)
        if problem:
            self.rejected[f"{step}:{problem}"] += 1
            return False
        if self.orcids[a] and self.orcids[b] and self.orcids[a] != self.orcids[b]:
            self.multi_orcid.add(a)
            self.multi_orcid.add(b)
        if len(self.papers[a]) < len(self.papers[b]):
            a, b = b, a
        self.parent[b] = a
        self.names[a] |= self.names.pop(b)
        self.papers[a] |= self.papers.pop(b)
        self.orcids[a] |= self.orcids.pop(b)
        self.emails[a] |= self.emails.pop(b)
        if b in self.multi_orcid:
            self.multi_orcid.discard(b)
            self.multi_orcid.add(a)
        if b in self.review:
            self.review.discard(b)
            self.review.add(a)
        self.log.append((x, y, step))
        return True


def group_by(mentions, key):
    groups = defaultdict(list)
    for m in mentions:
        value = getattr(m, key)
        if value:
            groups[value].append(m.mention_id)
    return groups


def links(clusters, mentions):
    """For each current cluster: the other clusters it wrote with, and its organisations."""
    roots = {m.mention_id: clusters.find(m.mention_id) for m in mentions}
    by_paper, coauthors, orgs = defaultdict(set), defaultdict(set), defaultdict(set)
    for m in mentions:
        by_paper[m.arxiv_id].add(roots[m.mention_id])
    for m in mentions:
        root = roots[m.mention_id]
        coauthors[root] |= by_paper[m.arxiv_id] - {root}
        orgs[root] |= {i["ror"] for i in json.loads(m.institutions or "[]") if i.get("ror")}
    return coauthors, orgs


def merge_orcid_aliases(clusters, mentions):
    """A person with two ORCIDs, when OpenAlex lists both and the two clusters share a link."""
    coauthors, orgs = links(clusters, mentions)
    roots_by_orcid = defaultdict(set)
    for m in mentions:
        if m.orcid:
            roots_by_orcid[m.orcid].add(clusters.find(m.mention_id))
    seen = set()
    for m in mentions:
        observed = sorted(o for o in (m.observed_orcids or "").split(";") if o in roots_by_orcid)
        if len(observed) < 2 or tuple(observed) in seen:
            continue
        seen.add(tuple(observed))
        for o1, o2 in combinations(observed, 2):
            for r1 in roots_by_orcid[o1]:
                for r2 in roots_by_orcid[o2]:
                    a, b = clusters.find(r1), clusters.find(r2)
                    if a == b or clusters.problem(a, b, allow_two_orcids=True):
                        continue
                    if (coauthors[r1] & coauthors[r2]) or (orgs[r1] & orgs[r2]):
                        clusters.union(a, b, "orcid_alias", allow_two_orcids=True)
                    else:
                        clusters.review.update((a, b))


def merge_on_openalex(clusters, mentions):
    """Same OpenAlex ID. Different emails also need a shared coauthor or organisation."""
    coauthors, orgs = links(clusters, mentions)
    for oa_id, ids in group_by(mentions, "oa_id").items():
        for other in ids[1:]:
            a, b = clusters.find(ids[0]), clusters.find(other)
            if a == b:
                continue
            different_emails = clusters.emails[a] and clusters.emails[b] and not clusters.emails[a] & clusters.emails[b]
            if different_emails and not (coauthors[a] & coauthors[b] or orgs[a] & orgs[b]):
                clusters.review.update((a, b))
                clusters.rejected["openalex:emails_differ_no_link"] += 1
                continue
            clusters.union(a, b, "name_openalex")


def resolve(mentions, use_orcid=True, use_email=True, use_openalex=True):
    clusters = Clusters(mentions)
    counts = Counter()
    if use_orcid:
        for ids in group_by(mentions, "orcid").values():
            for other in ids[1:]:
                counts["orcid"] += clusters.union(ids[0], other, "orcid")
    if use_email:
        # Same email is the independent evidence that lets two ORCIDs be one person
        for ids in group_by(mentions, "email").values():
            for other in ids[1:]:
                counts["name_email"] += clusters.union(ids[0], other, "name_email", allow_two_orcids=True)
    if use_orcid and use_openalex:
        before = len(clusters.log)
        merge_orcid_aliases(clusters, mentions)
        counts["orcid_alias"] = len(clusters.log) - before
    if use_openalex:
        before = len(clusters.log)
        merge_on_openalex(clusters, mentions)
        counts["name_openalex"] = len(clusters.log) - before
    return clusters, counts


def identity_of(cluster_mentions):
    """Readable key and evidence label for one finished cluster."""
    orcids = sorted({m.orcid for m in cluster_mentions if m.orcid})
    emails = sorted({m.email for m in cluster_mentions if m.email})
    oa_ids = sorted({m.oa_id for m in cluster_mentions if m.oa_id})
    if orcids:
        return f"orcid:{orcids[0]}", "orcid"
    if emails:
        return f"email:{' '.join(tokens(cluster_mentions[0].name))}|{emails[0]}", "name_email"
    if oa_ids:
        return f"openalex:{oa_ids[0]}", "name_openalex"
    return f"unresolved:{min(m.mention_id for m in cluster_mentions)}", "unresolved"


def author_id(members):
    return hashlib.sha1(min(members).encode()).hexdigest()[:16]


def load_mentions():
    table = pd.read_parquet(DATA / "mentions.parquet")
    table = table.astype(object).where(table.notna(), None)  # NaN is truthy
    return table, list(table.itertuples(index=False))


def main():
    mdf, mentions = load_mentions()
    clusters, counts = resolve(mentions)

    members = defaultdict(list)
    for m in mentions:
        members[clusters.find(m.mention_id)].append(m)
    rows, id_of_root = [], {}
    for root, ms in members.items():
        aid = author_id([m.mention_id for m in ms])
        id_of_root[root] = aid
        key, source = identity_of(ms)
        flags = [f for f, s in (("multi_orcid", clusters.multi_orcid), ("review", clusters.review)) if root in s]
        rows.append({"author_id": aid, "identity_key": key, "id_source": source,
                     "orcids": ";".join(sorted({m.orcid for m in ms if m.orcid})),
                     "openalex_ids": ";".join(sorted({m.oa_id for m in ms if m.oa_id})),
                     "emails": ";".join(sorted({m.email for m in ms if m.email})),
                     "name_variants": ";".join(sorted({m.name for m in ms})), "flags": ";".join(flags)})
    identity = pd.DataFrame(rows)
    identity.to_parquet(DATA / "author_identity.parquet", index=False)
    mdf["author_id"] = [id_of_root[clusters.find(m.mention_id)] for m in mentions]
    mdf[["mention_id", "author_id"]].to_parquet(DATA / "author_clusters.parquet", index=False)

    by_id = {m.mention_id: m for m in mentions}
    write_jsonl(DATA / "eval_items" / "author_merge.jsonl", [
        {"id": f"{a}|{b}", "tier": step, "name_a": by_id[a].name, "name_b": by_id[b].name,
         "url_a": f"https://arxiv.org/abs/{by_id[a].arxiv_id}", "url_b": f"https://arxiv.org/abs/{by_id[b].arxiv_id}",
         "question": "Hai tác giả này là cùng một người? (1 = đúng, 0 = sai)"} for a, b, step in clusters.log])

    sizes = Counter(mdf["author_id"])
    source_counts = identity["id_source"].value_counts()
    lines = [
        "# Phase 5: phân giải tác giả", "",
        f"- Lượt tác giả: {len(mentions)}",
        f"- Tác giả sau phân giải: {len(identity)}; có ≥ 2 bài: {sum(1 for v in sizes.values() if v >= 2)}",
        f"- Có email: {(mdf['email'].notna()).mean():.1%} lượt; ORCID ghi trên bài: {(mdf['orcid_source'] == 'raw').sum()} lượt", "",
        "| Căn cứ định danh | Số tác giả | Tỉ lệ |", "|---|---|---|",
        *[f"| {k} | {v} | {v / len(identity):.1%} |" for k, v in source_counts.items()], "",
        f"- Số lần gộp theo bước: {dict(counts)}",
        f"- Từ chối gộp: {dict(clusters.rejected)}",
        f"- Có 2 ORCID trở lên, đã gộp vì đủ bằng chứng (`multi_orcid`): {identity['flags'].str.contains('multi_orcid').sum()}",
        f"- Cần xác minh, đang để tách (`review`): {identity['flags'].str.contains('review').sum()}", "",
    ]
    write_text_atomic(RESULTS / "phase_5.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
