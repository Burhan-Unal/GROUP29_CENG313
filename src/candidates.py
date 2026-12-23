import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.model_selection import KFold

from src.data import (
    ACCESSION_REGEX, DATA_REPO_KEYWORDS, DOI_REGEX, categorize_dataset_id,
    extract_context_features, parse_pdf_file, preprocess,
)
from src.models import train_baseline
from src.utils import compute_competition_f1


def _read_xml(path: Path) -> tuple[str, str]:
    if not path.exists():
        return "", ""
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "xml")
    plain = soup.get_text(separator=" ", strip=True)
    for tag in soup.find_all(["ext-link", "uri", "self-uri", "ref", "ptr"]):
        href = tag.get("xlink:href") or tag.get("href") or tag.get("target") or ""
        if "10." in href and href.split("10.", 1)[1].lower() not in tag.get_text().lower():
            tag.append(f" {href} ")
    return plain, soup.get_text(separator=" ", strip=True)


def load_texts(data_dir: str = "data", split: str = "train", use_cache: bool = True) -> dict:
    base = Path(data_dir)
    cache = base / "cache" / f"{split}_texts.json.gz"
    if use_cache and cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)

    xml_dir, pdf_dir = base / split / "XML", base / split / "PDF"
    ids = sorted({p.stem for p in xml_dir.glob("*.xml")} | {p.stem for p in pdf_dir.glob("*.pdf")})
    if not ids:
        raise FileNotFoundError(f"No articles found in {base / split}")
    texts = {}
    for i, aid in enumerate(ids, 1):
        xml_path, pdf_path = xml_dir / f"{aid}.xml", pdf_dir / f"{aid}.pdf"
        plain, linked = _read_xml(xml_path)
        pdf, pages = parse_pdf_file(pdf_path)
        texts[aid] = {
            "xml_plain": plain, "xml": linked, "pdf": pdf, "pages": pages,
            "source_format": "XML_and_PDF" if xml_path.exists() and pdf_path.exists()
            else ("PDF_only" if pdf_path.exists() else "XML_only"),
        }
        if i % 100 == 0 or i == len(ids):
            print(f"  read {i}/{len(ids)} articles", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(texts, f)
    return texts


REPO_PREFIXES = {
    "10.5061", "10.5281", "10.1594", "10.7910", "10.17632", "10.25386", "10.25387", "10.11583",
    "10.15468", "10.5066", "10.3886", "10.5256", "10.7937", "10.6073", "10.17882", "10.5067",
    "10.18150", "10.6075", "10.6096", "10.13020", "10.25377", "10.17862", "10.24381", "10.22033",
    "10.3334", "10.4121", "10.23642", "10.17863", "10.17638", "10.13012", "10.11588", "10.15125",
    "10.15131", "10.15482", "10.15485", "10.18434", "10.34973", "10.25422", "10.25921", "10.21942",
    "10.25326", "10.25349", "10.4231", "10.5441", "10.5285", "10.6078", "10.5518", "10.7291",
    "10.7289", "10.5291", "10.7265", "10.5065", "10.5063", "10.5255", "10.5878", "10.17605",
    "10.25909", "10.26180", "10.5075", "10.7303", "10.17026", "10.34894",
}


NEW_DOI_REGEX = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>|\\^`{}\[\]]+)", re.IGNORECASE)

SAFE_ACCESSION = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"GSE\d{3,8}|GSM\d{4,8}|E-(?:GEOD|MTAB|PROT|MEXP|TABM|MTAX)-\d{1,6}|"
    r"PRJ(?:NA|EB|DB)\d{2,9}|SAM(?:N|EA|D)\d{6,12}|[SED]R[RPXS]\d{5,9}|"
    r"PXD\d{6}|EPI_ISL_\d{4,10}|EPI\d{6,8}|EMPIAR-\d{5}|"
    r"CHEMBL\d{2,8}|CVCL_[A-Z0-9]{4}|IPR\d{6}|PF\d{5}|"
    r"ENS[A-Z]{0,4}[GTP]\d{11}|MODEL\d{10}|N[CMR]_\d{6,9}(?:\.\d{1,2})?|STH\d{5}"
    r")(?![A-Za-z0-9])"
)

GATED_ACCESSION = [
    (re.compile(r"uniprot|swiss-?prot", re.I),
     re.compile(r"(?<![A-Za-z0-9_.-])([OPQ]\d[A-Z0-9]{3}\d|[A-NR-Z]\d[A-Z][A-Z0-9]{2}\d)(?![A-Za-z0-9])")),
    (re.compile(r"\bKEGG\b"), re.compile(r"(?<![A-Za-z0-9_])(K\d{5})(?![A-Za-z0-9])")),
    (re.compile(r"\bCATH\b"), re.compile(r"(?<![\d.])([1-6]\.\d{1,3}\.\d{1,4}\.\d{1,4})(?![\d.]*\d)")),
    (re.compile(r"protein atlas", re.I), re.compile(r"(?<![A-Za-z0-9_])((?:HPA|CAB)\d{6})(?![A-Za-z0-9])")),
]

PDB_TRIGGER = re.compile(
    r"(?:\bPDB\b|protein data bank)(?:[\s:,(\-]*(?:ID|IDs|code|codes|entry|entries|accession|accessions|"
    r"number|numbers|no\.?)\b)*[\s:,(#]*", re.I)
PDB_CODE = re.compile(r"\s*(?:,|;|and|/|&)?\s*(?:PDB(?:\s*ID)?:?\s*)?([1-9](?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{3})(?![A-Za-z0-9])")


def _clean_doi(doi: str) -> str:
    doi = re.split(r"(?i)(?:https?:|doi:|&|;|,)", doi)[0]
    doi = re.sub(r"(?<=[^/.])10\.\d{4,5}/.*$", "", doi)
    doi = doi.rstrip(".:/'\"’”*")
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1].rstrip(".,;:")
    return doi.lower()


def find_ids(text: str, article_id: str) -> set:
    if not text:
        return set()
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", text)
    text = re.sub(r"[\u2010\u2011]", "-", text)
    text = re.sub(r"(10\.\d{4,9}/)\s+", r"\1", text)
    text = re.sub(r"(?i)(10\.\d{4,9}/(?:dryad|zenodo|pangaea|icpsr|dvn|dl)[./]?)\s+(?=[a-z0-9])", r"\1", text)
    own = article_id.replace("_", "/", 1).lower()
    found = set()
    for m in NEW_DOI_REGEX.finditer(text):
        doi = _clean_doi(m.group(1))
        prefix, _, suffix = doi.partition("/")
        is_review = prefix == "10.5256" and re.search(r"\.r\d+$", doi)
        if prefix in REPO_PREFIXES and len(suffix) >= 2 and not doi.startswith(own) and not is_review:
            found.add(f"https://doi.org/{doi}")
    no_doi = NEW_DOI_REGEX.sub(" ", text)
    found.update(m.group(1) for m in SAFE_ACCESSION.finditer(no_doi))
    for gate, pattern in GATED_ACCESSION:
        if gate.search(text):
            found.update(m.group(1) for m in pattern.finditer(no_doi))
    for trig in PDB_TRIGGER.finditer(no_doi):
        pos = trig.end()
        while (m := PDB_CODE.match(no_doi, pos)):
            found.add(m.group(1))
            pos = m.end()
    return found


def find_ids_old(text: str, article_id: str) -> set:
    own, found = article_id.replace("_", "/").lower(), set()
    for m in DOI_REGEX.finditer(text):
        raw = m.group(1).strip().rstrip(".,;)]}'\"")
        if own in raw.lower():
            continue
        snippet = text[max(0, m.start() - 200): m.end() + 200]
        if re.search(DATA_REPO_KEYWORDS, raw, re.I) or re.search(
                r"\b(data|dataset|repository|deposited|available|supplementary)\b", snippet, re.I):
            found.add(f"https://doi.org/{raw}")
    found.update(m.group(1).strip().rstrip(".,;)]}'\"") for m in ACCESSION_REGEX.finditer(text))
    return found


def article_ids_found(info: dict, aid: str, method: str) -> set:
    if method == "old":
        return find_ids_old(info["xml_plain"] or info["pdf"], aid)
    return find_ids(info["xml"], aid) | find_ids(info["pdf"], aid)


def build_rows(texts: dict, pairs, method: str = "new") -> pd.DataFrame:
    stats, rows = {}, []
    for aid, ds in pairs:
        info = texts.get(aid)
        if info is None:
            continue
        main = (info["xml_plain"] if method == "old" else info["xml"]) or info["pdf"]
        if aid not in stats:
            stats[aid] = (float(len(main)), float(len(main.split())))
        ctx = extract_context_features(main, ds)
        if method == "new" and ctx["mention_count"] == 0 and info["pdf"]:
            ctx = extract_context_features(info["pdf"], ds)
        rows.append({
            "article_id": aid, "dataset_id": ds, "source_format": info["source_format"],
            "id_type": categorize_dataset_id(ds), "num_pages": info["pages"] or np.nan,
            "doc_char_length": stats[aid][0], "doc_word_count": stats[aid][1], **ctx,
        })
    return pd.DataFrame(rows, columns=[
        "article_id", "dataset_id", "source_format", "id_type", "num_pages", "doc_char_length",
        "doc_word_count", "mention_count", "relative_position", "context_char_len", "context_text"])


def candidate_table(texts: dict, labels: pd.DataFrame, method: str) -> pd.DataFrame:
    pairs = [(aid, ds) for aid in sorted(labels["article_id"].unique()) if aid in texts
             for ds in sorted(article_ids_found(texts[aid], aid, method))]
    return build_rows(texts, pairs, method)


def finding_score(cands: pd.DataFrame, labels: pd.DataFrame) -> dict:
    true = labels[labels["type"].isin(["Primary", "Secondary"])]
    t = set(zip(true["article_id"], true["dataset_id"]))
    c = set(zip(cands["article_id"], cands["dataset_id"]))
    hit = len(t & c)
    return {"Found": len(c), "Correct": hit, "Missed": len(t) - hit,
            "Precision": round(hit / max(len(c), 1), 4), "Recall": round(hit / len(t), 4)}


def article_folds(labels: pd.DataFrame, seed: int = 42, n_splits: int = 5) -> list:
    articles = np.array(sorted(labels["article_id"].unique()))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [set(articles[test]) for _, test in folds.split(articles)]


def end_to_end_cv(texts: dict, labels: pd.DataFrame, cands: pd.DataFrame, method: str,
                  model_type: str = "logistic", seed: int = 42) -> dict:
    lab = labels.drop_duplicates(["article_id", "dataset_id", "type"])
    lab = lab[lab["article_id"].isin(texts)].reset_index(drop=True)
    rows = build_rows(texts, zip(lab["article_id"], lab["dataset_id"]), method)
    rows["type"] = lab["type"].values
    preds = []
    for held_out in article_folds(labels, seed):
        train = rows[~rows["article_id"].isin(held_out)]
        test = cands[cands["article_id"].isin(held_out)]
        prep, _ = preprocess(train)
        model = train_baseline(prep, train.drop(columns="type"), train["type"], model_type)
        preds.append(test[["article_id", "dataset_id"]].assign(type=model.predict(test)))
    return compute_competition_f1(pd.concat(preds), labels)


def main(data_dir: str = "data"):
    labels = pd.read_csv(Path(data_dir) / "train_labels.csv")
    print("Reading articles (slow only the first time)...")
    texts = load_texts(data_dir)
    find, e2e = {}, {}
    for name, method in [("Assignment 1 rules", "old"), ("New rules", "new")]:
        cands = candidate_table(texts, labels, method)
        find[name] = finding_score(cands, labels)
        e2e[name] = end_to_end_cv(texts, labels, cands, method)
    print("\n--- Step 1: finding the IDs ---")
    print(pd.DataFrame(find).T.to_string())
    print("\n--- Realistic score: finding + Primary/Secondary (5-fold, by article) ---")
    print(pd.DataFrame(e2e).T.to_string())


if __name__ == "__main__":
    main()
