from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from bs4 import BeautifulSoup
import gzip
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import subprocess
try:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids deprecation warning)
    except ImportError:
        import fitz  # Fallback for older PyMuPDF installations
    # Suppress C-level MuPDF error/warning messages from malformed PDF annotations
    fitz.TOOLS.mupdf_display_errors(False)
    if hasattr(fitz.TOOLS, "mupdf_display_warnings"):
        fitz.TOOLS.mupdf_display_warnings(False)
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

# Data repository DOI patterns and bioinformatics/chemistry accession ID patterns
DATA_REPO_KEYWORDS = (
    r"zenodo|dryad|figshare|pangaea|dataverse|mendeley|osf\.io|"
    r"10\.5061|10\.5281|10\.6084|10\.1594|10\.7910|10\.17632|10\.25386|10\.11583"
)

DOI_REGEX = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)

ACCESSION_REGEX = re.compile(
    r"\b(GSE\d{3,8}|GSM\d{3,8}|CHEMBL\d{2,8}|EPI_ISL_\d{4,10}|"
    r"E-[A-Z]{4}-\d{2,6}|PRJ[EDN][A-Z]\d{3,9}|[SE]RR\d{5,9}|"
    r"PXD\d{5,8}|IPR\d{6}|PF\d{5}|(?:PDB\s*[:id]*\s*)[0-9][A-Za-z0-9]{3})\b"
)


def parse_xml_file(xml_path: Path) -> str:
    """Extracts plain text from an XML article file."""
    if not xml_path.exists():
        return ""
    try:
        with open(xml_path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "xml")
        return soup.get_text(separator=" ", strip=True)
    except Exception:
        return ""


def parse_pdf_file(pdf_path: Path) -> tuple[str, int]:
    """Extracts plain text and page count from a PDF article file (with offline fallback)."""
    if not pdf_path.exists():
        return "", 0

    # 1. Local environment: PyMuPDF (fitz) for fast PDF parsing
    if HAS_FITZ:
        try:
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages = [page.get_text("text") for page in doc]
            doc.close()
            text = re.sub(r"-\s*\n\s*", "", "\n".join(pages))
            return text, num_pages
        except Exception:
            return "", 0

    # 2. Backup: pypdf (Kaggle offline environment)
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = re.sub(r"-\s*\n\s*", "", "\n".join(pages))
        return text, len(reader.pages)
    except Exception:
        pass

    # 3. Backup: Linux pdftotext command(Kaggle offline environment)
    try:
        res = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True, text=True, timeout=15
        )
        if res.returncode == 0:
            text = re.sub(r"-\s*\n\s*", "", res.stdout)
            return text, max(1, text.count("\x0c"))
    except Exception:
        pass

    return "", 0


def categorize_dataset_id(ds_id: str) -> str:
    """Categorizes a dataset identifier into DOI, Accession_ID, or Missing."""
    if pd.isna(ds_id) or str(ds_id).strip() == "Missing":
        return "Missing"
    s = str(ds_id).lower()
    if "doi.org" in s or s.startswith("10."):
        return "DOI"
    return "Accession_ID"


def extract_context_features(text: str, dataset_id: str, window: int = 250) -> dict:
    """
    Finds dataset_id occurrences inside article text and computes numerical
    and text context features. Returns NaN for position if not found in text.
    """
    if not text or pd.isna(dataset_id) or str(dataset_id) == "Missing":
        return {
            "mention_count": 0,
            "relative_position": np.nan,
            "context_char_len": np.nan,
            "context_text": "",
        }

    clean_id = str(dataset_id).replace("https://doi.org/",
                                       "").replace("http://doi.org/", "").strip()
    lower_text = text.lower()
    lower_id = clean_id.lower()

    matches = [m.start() for m in re.finditer(re.escape(lower_id), lower_text)]
    if not matches:
        return {
            "mention_count": 0,
            "relative_position": np.nan,
            "context_char_len": np.nan,
            "context_text": "",
        }

    first_pos = matches[0]
    rel_pos = first_pos / max(len(text), 1)

    snippets = []
    for pos in matches[:3]:
        start = max(0, pos - window)
        end = min(len(text), pos + len(clean_id) + window)
        snippets.append(text[start:end])

    combined_context = " ".join(snippets)
    return {
        "mention_count": len(matches),
        "relative_position": round(rel_pos, 4),
        "context_char_len": float(len(combined_context)),
        "context_text": combined_context,
    }


def load_data(data_dir: str = "data", max_articles: int = None) -> pd.DataFrame:
    """
    Loads train_labels.csv and enriches each row with article metadata,
    document statistics, and extracted context features from XML/PDF files.
    """
    base_path = Path(data_dir)
    labels_path = base_path / "train_labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Could not find {labels_path}. Please download the dataset into 'data/'.")

    df = pd.read_csv(labels_path)
    if max_articles is not None:
        sampled_ids = df["article_id"].dropna().unique()[:max_articles]
        df = df[df["article_id"].isin(sampled_ids)].copy()

    pdf_dir = base_path / "train" / "PDF"
    xml_dir = base_path / "train" / "XML"

    article_cache = {}
    for aid in df["article_id"].dropna().unique():
        xml_path = xml_dir / f"{aid}.xml"
        pdf_path = pdf_dir / f"{aid}.pdf"

        has_xml = xml_path.exists()
        has_pdf = pdf_path.exists()

        xml_text = parse_xml_file(xml_path) if has_xml else ""
        pdf_text, num_pages = parse_pdf_file(pdf_path) if has_pdf else ("", 0)

        full_text = xml_text if xml_text else pdf_text
        source_format = "XML_and_PDF" if (has_xml and has_pdf) else (
            "PDF_only" if has_pdf else "Missing_File")

        article_cache[aid] = {
            "full_text": full_text,
            "source_format": source_format,
            "num_pages": num_pages if num_pages > 0 else np.nan,
            "doc_char_length": float(len(full_text)) if full_text else np.nan,
            "doc_word_count": float(len(full_text.split())) if full_text else np.nan,
        }

    records = []
    for _, row in df.iterrows():
        aid = row["article_id"]
        ds_id = row["dataset_id"]
        info = article_cache.get(aid, {})
        ctx = extract_context_features(info.get("full_text", ""), ds_id)

        records.append({
            "article_id": aid,
            "dataset_id": ds_id,
            "type": row["type"],
            "source_format": info.get("source_format", "Unknown"),
            "id_type": categorize_dataset_id(ds_id),
            "num_pages": info.get("num_pages", np.nan),
            "doc_char_length": info.get("doc_char_length", np.nan),
            "doc_word_count": info.get("doc_word_count", np.nan),
            "mention_count": ctx["mention_count"],
            "relative_position": ctx["relative_position"],
            "context_char_len": ctx["context_char_len"],
            "context_text": ctx["context_text"],
        })

    return pd.DataFrame(records)


def preprocess(df: pd.DataFrame, val_size: float = 0.20, random_state: int = 42):
    """
    Cleans duplicates, creates a stratified train/validation split (80% / 20%),
    and returns an unfitted Scikit-Learn ColumnTransformer preprocessor along with the splits.
    """
    clean_df = df.drop_duplicates(
        subset=["article_id", "dataset_id", "type"]
    ).copy()
    clean_df["type"] = clean_df["type"].fillna("Missing")
    clean_df["context_text"] = clean_df["context_text"].fillna("")

    numeric_features = [
        "num_pages",
        "doc_char_length",
        "doc_word_count",
        "mention_count",
        "relative_position",
        "context_char_len",
    ]
    categorical_features = ["source_format", "id_type"]
    text_feature = "context_text"

    X = clean_df[
        ["article_id", "dataset_id"] + numeric_features +
        categorical_features + [text_feature]
    ]
    y = clean_df["type"]

    # Stratified 80% Train / 20% Validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state, stratify=y
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    text_transformer = TfidfVectorizer(
        max_features=1500,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
            ("txt", text_transformer, text_feature),
        ]
    )

    return preprocessor, (X_train, X_val, y_train, y_val)


def load_test_candidates(data_dir: str = "data") -> pd.DataFrame:
    """
    Extracts candidate (article_id, dataset_id) pairs and matching feature columns
    from test/XML and test/PDF for Kaggle Late Submission inference.
    """
    base_path = Path(data_dir)
    pdf_dir = base_path / "test" / "PDF"
    xml_dir = base_path / "test" / "XML"

    pdf_ids = {p.stem for p in pdf_dir.glob(
        "*.pdf")} if pdf_dir.exists() else set()
    xml_ids = {p.stem for p in xml_dir.glob(
        "*.xml")} if xml_dir.exists() else set()
    article_ids = sorted(pdf_ids.union(xml_ids))

    records = []
    for aid in article_ids:
        xml_path = xml_dir / f"{aid}.xml"
        pdf_path = pdf_dir / f"{aid}.pdf"

        has_xml = xml_path.exists()
        has_pdf = pdf_path.exists()

        xml_text = parse_xml_file(xml_path) if has_xml else ""
        pdf_text, num_pages = parse_pdf_file(pdf_path) if has_pdf else ("", 0)

        full_text = xml_text if xml_text else pdf_text
        if not full_text:
            continue

        source_format = (
            "XML_and_PDF" if (has_xml and has_pdf)
            else ("PDF_only" if has_pdf else "XML_only")
        )
        own_doi = aid.replace("_", "/").lower()
        found_ids = set()

        # 1. DOI candidates matching known data repositories or data-related context
        for m in DOI_REGEX.finditer(full_text):
            raw_doi = m.group(1).strip().rstrip(".,;)]}'\"")
            if own_doi in raw_doi.lower():
                continue
            start, end = m.span()
            snippet = full_text[max(0, start - 200): min(len(full_text), end + 200)]
            is_repo = bool(
                re.search(DATA_REPO_KEYWORDS, raw_doi, re.IGNORECASE))
            has_ctx = bool(re.search(
                r"\b(data|dataset|repository|deposited|available|supplementary)\b", snippet, re.IGNORECASE))
            if is_repo or has_ctx:
                found_ids.add(f"https://doi.org/{raw_doi}")

        # 2. Accession ID candidates
        for m in ACCESSION_REGEX.finditer(full_text):
            found_ids.add(m.group(1).strip().rstrip(".,;)]}'\""))

        # Generate the exact same feature columns expected by the baseline model
        for ds_id in found_ids:
            ctx = extract_context_features(full_text, ds_id)
            records.append({
                "article_id": aid,
                "dataset_id": ds_id,
                "source_format": source_format,
                "id_type": categorize_dataset_id(ds_id),
                "num_pages": num_pages if num_pages > 0 else np.nan,
                "doc_char_length": float(len(full_text)),
                "doc_word_count": float(len(full_text.split())),
                "mention_count": ctx["mention_count"],
                "relative_position": ctx["relative_position"],
                "context_char_len": ctx["context_char_len"],
                "context_text": ctx["context_text"],
            })

    cols = [
        "article_id", "dataset_id", "source_format", "id_type",
        "num_pages", "doc_char_length", "doc_word_count",
        "mention_count", "relative_position", "context_char_len", "context_text"
    ]
    return pd.DataFrame(records, columns=cols)


# Read XML text, keep DOIs hidden in links
def _read_xml(path: Path) -> tuple[str, str]:
    if not path.exists():
        return "", ""
    soup = BeautifulSoup(path.read_text(
        encoding="utf-8", errors="ignore"), "xml")
    # plain text
    plain = soup.get_text(separator=" ", strip=True)
    # add hidden links
    for tag in soup.find_all(["ext-link", "uri", "self-uri", "ref", "ptr"]):
        href = tag.get("xlink:href") or tag.get(
            "href") or tag.get("target") or ""
        if "10." in href and href.split("10.", 1)[1].lower() not in tag.get_text().lower():
            tag.append(f" {href} ")
    return plain, soup.get_text(separator=" ", strip=True)


def load_texts(data_dir: str = "data", split: str = "train", use_cache: bool = True, cache_dir: str = None) -> dict:
    """Loads XML and PDF article texts with optional gzip JSON caching."""
    base = Path(data_dir)
    cache = (Path(cache_dir) if cache_dir else base /
             "cache") / f"{split}_texts.json.gz"
    # use saved texts if they exist
    if use_cache and cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)

    # list all articles
    xml_dir, pdf_dir = base / split / "XML", base / split / "PDF"
    ids = sorted({p.stem for p in xml_dir.glob("*.xml")} |
                 {p.stem for p in pdf_dir.glob("*.pdf")})
    if not ids:
        raise FileNotFoundError(f"No articles found in {base / split}")

    texts = {}
    # read each article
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

    # Only write cache when enabled (prevents Read-only file system errors on Kaggle)
    if use_cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(cache, "wt", encoding="utf-8") as f:
                json.dump(texts, f)
        except OSError:
            pass
    return texts


# DOI prefixes of data repositories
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


# DOI pattern
NEW_DOI_REGEX = re.compile(
    r"\b(10\.\d{4,9}/[^\s\"<>|\\^`{}\[\]]+)", re.IGNORECASE)

# ID formats that are clear on their own
SAFE_ACCESSION = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"GSE\d{3,8}|GSM\d{4,8}|E-(?:GEOD|MTAB|PROT|MEXP|TABM|MTAX)-\d{1,6}|"
    r"PRJ(?:NA|EB|DB)\d{2,9}|SAM(?:N|EA|D)\d{6,12}|[SED]R[RPXS]\d{5,9}|"
    r"PXD\d{6}|EPI_ISL_\d{4,10}|EPI\d{6,8}|EMPIAR-\d{5}|"
    r"CHEMBL\d{2,8}|CVCL_[A-Z0-9]{4}|IPR\d{6}|PF\d{5}|"
    r"ENS[A-Z]{0,4}[GTP]\d{11}|MODEL\d{10}|N[CMR]_\d{6,9}(?:\.\d{1,2})?|STH\d{5}"
    r")(?![A-Za-z0-9])"
)

# Short IDs, accepted only if the database name is in the article
GATED_ACCESSION = [
    (re.compile(r"uniprot|swiss-?prot", re.I),
     re.compile(r"(?<![A-Za-z0-9_.-])([OPQ]\d[A-Z0-9]{3}\d|[A-NR-Z]\d[A-Z][A-Z0-9]{2}\d)(?![A-Za-z0-9])")),
    (re.compile(r"\bKEGG\b"), re.compile(
        r"(?<![A-Za-z0-9_])(K\d{5})(?![A-Za-z0-9])")),
    (re.compile(r"\bCATH\b"), re.compile(
        r"(?<![\d.])([1-6]\.\d{1,3}\.\d{1,4}\.\d{1,4})(?![\d.]*\d)")),
    (re.compile(r"protein atlas", re.I), re.compile(
        r"(?<![A-Za-z0-9_])((?:HPA|CAB)\d{6})(?![A-Za-z0-9])")),
]

# Protein Data Bank codes
PDB_TRIGGER = re.compile(
    r"(?:\bPDB\b|protein data bank)(?:[\s:,(\-]*(?:ID|IDs|code|codes|entry|entries|accession|accessions|"
    r"number|numbers|no\.?)\b)*[\s:,(#]*", re.I)
PDB_CODE = re.compile(
    r"\s*(?:,|;|and|/|&)?\s*(?:PDB(?:\s*ID)?:?\s*)?([1-9](?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{3})(?![A-Za-z0-9])")


# Fix broken DOI endings
def _clean_doi(doi: str) -> str:
    doi = re.split(r"(?i)(?:https?:|doi:|&|;|,)", doi)[0]
    doi = re.sub(r"(?<=[^/.])10\.\d{4,5}/.*$", "", doi)
    doi = doi.rstrip(".:/'\"’”*")
    # remove extra brackets
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1].rstrip(".,;:")
    return doi.lower()


# New rules: find dataset IDs in the text
def find_ids(text: str, article_id: str) -> set:
    if not text:
        return set()
    # clean hidden characters
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", text)
    text = re.sub(r"[\u2010\u2011]", "-", text)
    # join broken DOIs
    text = re.sub(r"(10\.\d{4,9}/)\s+", r"\1", text)
    text = re.sub(
        r"(?i)(10\.\d{4,9}/(?:dryad|zenodo|pangaea|icpsr|dvn|dl)[./]?)\s+(?=[a-z0-9])", r"\1", text)
    own = article_id.replace("_", "/", 1).lower()
    found = set()
    # DOIs of data repositories
    for m in NEW_DOI_REGEX.finditer(text):
        doi = _clean_doi(m.group(1))
        prefix, _, suffix = doi.partition("/")
        is_review = prefix == "10.5256" and re.search(r"\.r\d+$", doi)
        if prefix in REPO_PREFIXES and len(suffix) >= 2 and not doi.startswith(own) and not is_review:
            found.add(f"https://doi.org/{doi}")
    # other IDs
    no_doi = NEW_DOI_REGEX.sub(" ", text)
    found.update(m.group(1) for m in SAFE_ACCESSION.finditer(no_doi))
    # short IDs
    for gate, pattern in GATED_ACCESSION:
        if gate.search(text):
            found.update(m.group(1) for m in pattern.finditer(no_doi))
    # PDB codes
    for trig in PDB_TRIGGER.finditer(no_doi):
        pos = trig.end()
        while (m := PDB_CODE.match(no_doi, pos)):
            found.add(m.group(1))
            pos = m.end()
    return found


# Assignment 1 rules, kept for comparison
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
    found.update(m.group(1).strip().rstrip(".,;)]}'\"")
                 for m in ACCESSION_REGEX.finditer(text))
    return found


# Use old or new rules for one article
def article_ids_found(info: dict, aid: str, method: str) -> set:
    if method == "old":
        return find_ids_old(info["xml_plain"] or info["pdf"], aid)
    return find_ids(info["xml"], aid) | find_ids(info["pdf"], aid)


# Section heading patterns (computed once per article for speed)
REF_HEADING_RE = re.compile(
    r"\b(references|bibliography|literature cited)\b", re.I)
DATA_AVAIL_RE = re.compile(
    r"\b(data availability|availability of data|data accessibility|"
    r"data deposition|data sharing|open research|code and data availability)\b", re.I
)
METHODS_RE = re.compile(
    r"\b(materials and methods|methods|experimental procedures|methodology)\b", re.I)

# Linguistic cue patterns for Primary vs. Secondary and general dataset context
PRIMARY_CUE_RE = re.compile(
    r"\b(we deposited|was deposited|were deposited|have been deposited|has been deposited|"
    r"deposited in|deposited at|submitted to|generated in this study|newly generated|"
    r"our data|this study|data generated|available from the dryad|available in zenodo|"
    r"we generated|we collected|we sequenced|original data)\b", re.I
)
SECONDARY_CUE_RE = re.compile(
    r"\b(downloaded from|obtained from|retrieved from|acquired from|previously published|"
    r"publicly available|reanalyzed|taken from|collected from|derived from|"
    r"from the|et al\.|existing data|prior study|reference genome)\b", re.I
)
DATA_CONTEXT_RE = re.compile(
    r"\b(data|dataset|datasets|repository|accession|archive|deposi\w*|record|"
    r"sequence|sequencing|microarray|rna-seq|proteom\w*|crystal structure|uniprot|kegg|cath|pdb)\b", re.I
)


def _article_section_info(text: str) -> dict:
    """Finds approximate character boundaries for References, Data Availability, and Methods."""
    if not text:
        return {"ref_start": None, "da_spans": [], "method_spans": []}
    half = len(text) // 2
    ref_matches = list(REF_HEADING_RE.finditer(text, pos=half))
    ref_start = ref_matches[-1].start() if ref_matches else None
    da_spans = [(m.start(), m.end() + 1500)
                for m in DATA_AVAIL_RE.finditer(text)]
    method_spans = [(m.start(), m.end() + 4000)
                    for m in METHODS_RE.finditer(text)]
    return {"ref_start": ref_start, "da_spans": da_spans, "method_spans": method_spans}


def _extract_section_and_span(text: str, dataset_id: str, sec_info: dict) -> dict:
    """Computes mention span and section membership flags for a candidate dataset ID."""
    if not text or pd.isna(dataset_id) or str(dataset_id) == "Missing":
        return {
            "last_relative_position": np.nan, "mention_span": 0.0,
            "only_in_references": 0, "in_data_availability": 0, "in_methods": 0,
        }
    clean_id = str(dataset_id).replace("https://doi.org/",
                                       "").replace("http://doi.org/", "").strip()
    matches = [m.start() for m in re.finditer(
        re.escape(clean_id.lower()), text.lower())]
    if not matches:
        return {
            "last_relative_position": np.nan, "mention_span": 0.0,
            "only_in_references": 0, "in_data_availability": 0, "in_methods": 0,
        }
    doc_len = max(len(text), 1)
    first_rel = matches[0] / doc_len
    last_rel = matches[-1] / doc_len
    ref_start = sec_info["ref_start"]
    return {
        "last_relative_position": round(last_rel, 4),
        "mention_span": round(last_rel - first_rel, 4),
        "only_in_references": int(ref_start is not None and all(p > ref_start for p in matches)),
        "in_data_availability": int(any(s <= p <= e for p in matches for s, e in sec_info["da_spans"])),
        "in_methods": int(any(s <= p <= e for p in matches for s, e in sec_info["method_spans"])),
    }


# Build features for each ID
def build_rows(texts: dict, pairs, method: str = "new") -> pd.DataFrame:
    stats, rows = {}, []
    for aid, ds in pairs:
        info = texts.get(aid)
        if info is None:
            continue
        main = (info["xml_plain"] if method ==
                "old" else info["xml"]) or info["pdf"]
        if aid not in stats:
            stats[aid] = {
                "char_len": float(len(main)),
                "word_cnt": float(len(main.split())),
                "main_sec": _article_section_info(main),
                "pdf_sec": _article_section_info(info["pdf"]) if info["pdf"] else None,
            }
        active_text = main
        active_sec = stats[aid]["main_sec"]
        # text around the ID
        ctx = extract_context_features(main, ds)
        # if not in XML, look in PDF
        if method == "new" and ctx["mention_count"] == 0 and info["pdf"]:
            ctx = extract_context_features(info["pdf"], ds)
            active_text = info["pdf"]
            active_sec = stats[aid]["pdf_sec"]

        sec_feats = _extract_section_and_span(active_text, ds, active_sec)
        rows.append({
            "article_id": aid, "dataset_id": ds, "source_format": info["source_format"],
            "id_type": categorize_dataset_id(ds), "num_pages": info["pages"] or np.nan,
            "doc_char_length": stats[aid]["char_len"], "doc_word_count": stats[aid]["word_cnt"],
            **ctx, **sec_feats,
        })

    cols = [
        "article_id", "dataset_id", "source_format", "id_type", "num_pages",
        "doc_char_length", "doc_word_count", "mention_count", "relative_position",
        "context_char_len", "context_text", "last_relative_position", "mention_span",
        "only_in_references", "in_data_availability", "in_methods",
    ]
    return pd.DataFrame(rows, columns=cols)


# All IDs found in the labelled articles
def candidate_table(texts: dict, labels: pd.DataFrame, method: str) -> pd.DataFrame:
    pairs = [(aid, ds) for aid in sorted(labels["article_id"].unique()) if aid in texts
             for ds in sorted(article_ids_found(texts[aid], aid, method))]
    return build_rows(texts, pairs, method)


# Type of ID, e.g. GSE or 10.5061
def id_family(dataset_id: str) -> str:
    doi = re.match(r"https://doi\.org/(10\.\d+)", dataset_id)
    if doi:
        return doi.group(1)
    # letters at the start of the ID
    letters = re.match(r"[A-Za-z_-]*", dataset_id).group(0).strip("_-")
    return letters or "digits"


def add_features(cands: pd.DataFrame) -> pd.DataFrame:
    """Adds family-level structural features and linguistic Primary/Secondary cue features."""
    df = cands.copy()
    if df.empty:
        for col in ["id_family", "n_same_family", "n_total_cands", "family_share",
                    "primary_cue_count", "secondary_cue_count", "cue_diff", "has_data_word"]:
            df[col] = pd.Series(dtype=float)
        return df

    df["id_family"] = df["dataset_id"].map(id_family)
    fam_counts = df.groupby(["article_id", "id_family"])[
        "dataset_id"].transform("size")
    total_counts = df.groupby("article_id")["dataset_id"].transform("size")

    # counts in the article
    df["n_same_family"] = np.log1p(fam_counts)
    df["n_total_cands"] = np.log1p(total_counts)
    df["family_share"] = fam_counts / total_counts.clip(lower=1)

    # cue words
    ctx_series = df["context_text"].fillna("")
    df["primary_cue_count"] = ctx_series.map(
        lambda s: len(PRIMARY_CUE_RE.findall(s)))
    df["secondary_cue_count"] = ctx_series.map(
        lambda s: len(SECONDARY_CUE_RE.findall(s)))
    df["cue_diff"] = df["primary_cue_count"] - df["secondary_cue_count"]
    df["has_data_word"] = ctx_series.map(
        lambda s: int(bool(DATA_CONTEXT_RE.search(s))))
    return df


# Add the correct answer to each ID
def add_targets(cands: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    valid = labels[labels["type"].isin(["Primary", "Secondary"])]
    answers = {(a, d): t for a, d, t in zip(
        valid["article_id"], valid["dataset_id"], valid["type"])}
    df = cands.copy()
    # not in labels = Not_Dataset
    df["type"] = [answers.get(pair, "Not_Dataset")
                  for pair in zip(df["article_id"], df["dataset_id"])]
    return df
