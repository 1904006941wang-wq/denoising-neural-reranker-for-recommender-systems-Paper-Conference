#!/usr/bin/env python3
"""Download and verify public inputs for the ReChorus DNR adaptation.

Sources:
- MovieLens 1M: public RecoHut-Datasets mirror of MovieLens-1M.
- Grocery and Gourmet Food splits: ReChorus repository's processed dataset.
"""
import csv, hashlib, json, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
SOURCES = {
    "ml1m_ratings.dat": "https://raw.githubusercontent.com/RecoHut-Datasets/movielens_1m/main/ml1m_ratings.dat",
    "ml1m_items.dat": "https://raw.githubusercontent.com/RecoHut-Datasets/movielens_1m/main/ml1m_items.dat",
    "ml1m_users.dat": "https://raw.githubusercontent.com/RecoHut-Datasets/movielens_1m/main/ml1m_users.dat",
    "grocery_train.tsv": "https://raw.githubusercontent.com/THUwangcy/ReChorus/master/data/Grocery_and_Gourmet_Food/train.csv",
    "grocery_dev.tsv": "https://raw.githubusercontent.com/THUwangcy/ReChorus/master/data/Grocery_and_Gourmet_Food/dev.csv",
    "grocery_test.tsv": "https://raw.githubusercontent.com/THUwangcy/ReChorus/master/data/Grocery_and_Gourmet_Food/test.csv",
    "grocery_item_meta.tsv": "https://raw.githubusercontent.com/THUwangcy/ReChorus/master/data/Grocery_and_Gourmet_Food/item_meta.csv",
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def fetch(name, url):
    target = RAW / name
    if not target.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "DNR-ReChorus-course-reproduction"})
        with urllib.request.urlopen(request, timeout=90) as response, target.open("wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
    return {"path": str(target.relative_to(ROOT)), "url": url, "bytes": target.stat().st_size, "sha256": sha256(target)}

def inspect_ml1m(ratings_path):
    users, items, positives = set(), set(), 0
    rows = 0
    with ratings_path.open(encoding="latin-1") as f:
        for line in f:
            u, i, rating, _ = line.rstrip("\n").split("::")
            rows += 1; users.add(u); items.add(i)
            positives += float(rating) >= 4.0
    return {"interactions": rows, "users": len(users), "items": len(items), "positive_rating_ge_4": positives}

def inspect_tsv(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        headers = reader.fieldnames or []
        count = users = items = 0
        us, it = set(), set()
        for row in reader:
            count += 1
            if row.get("user_id"): us.add(row["user_id"])
            if row.get("item_id"): it.add(row["item_id"])
    return {"rows": count, "users": len(us), "items": len(it), "columns": headers}

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {"files": []}
    for name, url in SOURCES.items():
        manifest["files"].append(fetch(name, url))
    ml_dir = RAW / "ml-1m"
    ml_dir.mkdir(exist_ok=True)
    ratings_out = ml_dir / "ratings.dat"
    movies_out = ml_dir / "movies.dat"
    if not ratings_out.exists():
        with (RAW / "ml1m_ratings.dat").open(encoding="utf-8") as src, ratings_out.open("w", encoding="utf-8", newline="") as dst:
            for line in src:
                dst.write("::".join(line.rstrip("\n").split("\t")) + "\n")
    if not movies_out.exists():
        with (RAW / "ml1m_items.dat").open(encoding="utf-8") as src, movies_out.open("w", encoding="latin-1", newline="") as dst:
            for line in src:
                dst.write("::".join(line.rstrip("\n").split("\t")) + "\n")
    manifest["datasets"] = {
        "MovieLens-1M": inspect_ml1m(ml_dir / "ratings.dat"),
        "Grocery_and_Gourmet_Food": {
            split: inspect_tsv(RAW / filename)
            for split, filename in [("train", "grocery_train.tsv"), ("dev", "grocery_dev.tsv"), ("test", "grocery_test.tsv"), ("item_meta", "grocery_item_meta.tsv")]
        },
    }
    manifest["sources_note"] = "MovieLens files come from a public RecoHut-Datasets mirror of MovieLens-1M; the ReChorus tutorial uses the same MovieLens-1M dataset. Grocery splits and metadata are copied from ReChorus. Candidate lists and retriever scores have not yet been generated."
    output = ROOT / "datasets" / "source_manifest.json"
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["datasets"], ensure_ascii=False, indent=2))
    print("Manifest:", output)

if __name__ == "__main__":
    main()
