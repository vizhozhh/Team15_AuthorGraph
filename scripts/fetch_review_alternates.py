"""Open author copies for reviewed papers not linked to arXiv by the original snapshot."""

import sys
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import sha256, write_json
from fetch_review_text import CACHE, fetch

ARXIV = {"W4401857429": "2406.00011", "W4400332602": "2407.00912"}
PDF = {
    "W4205620145": "https://par.nsf.gov/servlets/purl/10344605",
    "W4385567794": "https://cdn.amazon.science/73/1b/ed83221c4ba7914b93a8af32fb0d/exploiting-intent-evolution-in-e-commercial-query-recommendation.pdf",
    "W4206698317": "https://www.cs.emory.edu/~kshu5/files/BigDataMDAWS.pdf",
}

if __name__ == "__main__":
    fetch(ARXIV.values())
    for work, url in PDF.items():
        if (CACHE / (work + ".meta.json")).exists():
            continue
        r = requests.get(url, timeout=20, allow_redirects=False)
        print(work, r.status_code, len(r.content))
        if r.status_code == 200 and r.content.startswith(b"%PDF-"):
            path = CACHE / (work + ".pdf")
            path.write_bytes(r.content)
            write_json(
                path.with_suffix(".meta.json"),
                dict(paper_id=work, final_url=url, format="pdf", sha256=sha256(path), status="fetched"),
            )
