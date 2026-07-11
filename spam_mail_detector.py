import io
import re
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset/master/spam.csv",
]
FALLBACK_DATA = [
    ("Win a free holiday trip now by clicking here", 1),
    ("Urgent cash prize claim before midnight", 1),
    ("Meet me at the usual cafe after work", 0),
    ("Please review the project summary before the meeting", 0),
    ("Congratulations you have won a gift voucher", 1),
    ("The weather looks clear for tomorrow", 0),
    ("Limited time offer for premium membership", 1),
    ("I will bring the documents to the office", 0),
    ("Click now to unlock exclusive rewards", 1),
    ("Can you send me the updated report", 0),
    ("Act now and get a free bonus today", 1),
    ("We should discuss the launch schedule", 0),
    ("Claim your reward before it expires", 1),
    ("Please confirm your attendance for the event", 0),
    ("Special offer only for today", 1),
    ("Let us know if you need any help", 0),
    ("You are selected for a cash reward", 1),
    ("I will call you after lunch", 0),
    ("Double your income with this opportunity", 1),
    ("The training session starts at noon", 0),
]
def preprocess_text(text: str) -> str:
    """Clean and normalize a single text string for NLP classification."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [word for word in text.split() if word not in {"the", "is", "a", "an", "and", "to", "of", "in", "for", "on", "this", "that", "with", "it"}]
    return " ".join(words)
def load_dataset() -> tuple[pd.Series, pd.Series]:
    """Load and prepare a spam/ham dataset, using a downloaded source when available."""
    csv_path = Path("spam.csv")
    if csv_path.exists():
        data = pd.read_csv(csv_path, encoding="latin-1", usecols=[0, 1], names=["label", "message"], skiprows=1)
    else:
        import urllib.request
        data = None
        for url in DATA_URLS:
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    content = response.read()
                if url.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(content)) as archive:
                        text_file = next((name for name in archive.namelist() if name.endswith(".txt") or name.endswith(".csv")), None)
                        if text_file is None:
                            continue
                        content = archive.read(text_file).decode("latin-1", errors="ignore")
                else:
                    content = content.decode("latin-1", errors="ignore")
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                rows = []
                for line in lines:
                    if "\t" in line:
                        label, message = line.split("\t", 1)
                        rows.append((label, message))
                    elif "," in line:
                        label, message = line.split(",", 1)
                        rows.append((label, message))
                if rows:
                    data = pd.DataFrame(rows, columns=["label", "message"])
                    break
            except (HTTPError, URLError, TimeoutError, zipfile.BadZipFile, UnicodeDecodeError):
                continue
        if data is None:
            data = pd.DataFrame(FALLBACK_DATA, columns=["message", "label"])
            data = data.rename(columns={"message": "message", "label": "label"})
    data = data.dropna()
    data["label"] = data["label"].astype(str).str.strip().str.lower().map({"ham": 0, "spam": 1, "0": 0, "1": 1})
    data = data.dropna(subset=["label"])
    data["message"] = data["message"].astype(str).apply(preprocess_text)
    return data["message"], data["label"]
def train_and_evaluate() -> dict[str, float]:
    """Train a spam classifier and report evaluation metrics."""
    messages, labels = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }
if __name__ == "__main__":
    metrics = train_and_evaluate()
    print("Spam mail detector metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")