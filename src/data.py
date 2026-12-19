from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from bs4 import BeautifulSoup
import re
from pathlib import Path
import numpy as np
import pandas as pd
import subprocess
try:
    import fitz  # PyMuPDF (local use)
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
