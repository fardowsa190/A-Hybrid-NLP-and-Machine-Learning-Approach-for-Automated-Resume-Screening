# === Standard Library ===
import os, re, io, csv, uuid, time, gc, shutil, tempfile
from datetime import datetime

# === Third-party ===
from flask import Flask, render_template, request, send_file, send_from_directory, redirect, url_for, flash
from werkzeug.utils import secure_filename

import joblib
import fitz  # PyMuPDF

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------
# NLTK: one-time downloads
# --------------------------
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# --------------------------
# Flask app & configuration
# --------------------------
app = Flask(__name__)
app.secret_key = "resume-ranker-secret"

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
TMP_ROOT = os.path.join(tempfile.gettempdir(), "resume_ranker_sessions")
os.makedirs(TMP_ROOT, exist_ok=True)

ALLOWED_EXTS = {".pdf", ".txt"}

# --------------------------
# Load models once (startup)
# --------------------------
model = joblib.load(os.path.join(BASE_DIR, "best_resume_classifier.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "best_vectorizer.pkl"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))
CATEGORIES = list(label_encoder.classes_)

bert_model = SentenceTransformer("all-MiniLM-L6-v2")

# --------------------------
# Preprocessing
# --------------------------
stop_words = set(stopwords.words("english")) | {
    "resume", "cv", "curriculum", "vitae", "objective", "references",
    "skills", "contact", "email", "phone", "name"
}
lemmatizer, stemmer = WordNetLemmatizer(), PorterStemmer()

def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    tokens = [stemmer.stem(lemmatizer.lemmatize(t)) for t in tokens]
    return " ".join(tokens)

def extract_text_from_pdf(path: str) -> str:
    # auto‑closes file handle (prevents WinError 32)
    with fitz.open(path) as doc:
        return " ".join(page.get_text() for page in doc)

def allowed_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTS

def safe_remove(path: str, retries: int = 3, delay: float = 0.25) -> bool:
    for _ in range(retries):
        try:
            os.remove(path)
            return True
        except PermissionError:
            gc.collect(); time.sleep(delay)
        except FileNotFoundError:
            return True
    return False

def cleanup_old_sessions(max_age_seconds: int = 6 * 3600):
    now = time.time()
    for d in os.listdir(TMP_ROOT):
        p = os.path.join(TMP_ROOT, d)
        try:
            if os.path.isdir(p) and (now - os.path.getmtime(p)) > max_age_seconds:
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass

# --------------------------
# Routes
# --------------------------
@app.route("/", methods=["GET"])
def index():
    cleanup_old_sessions()
    return render_template("Index.html", categories=CATEGORIES, session_id=None)

@app.route("/rank", methods=["POST"])
def rank():
    # --- Job description ---
    job_desc = request.form.get("job_description", "").strip()
    if not job_desc:
        flash("Please paste a job description.", "warning")
        return redirect(url_for("index"))
    job_cleaned = preprocess_text(job_desc)

    # --- Create per‑request session folder ---
    session_id = uuid.uuid4().hex
    session_dir = os.path.join(TMP_ROOT, session_id)
    os.makedirs(session_dir, exist_ok=True)

    # --- Save uploads into this session only ---
    uploaded_files = request.files.getlist("resumes")
    saved = []  # list of (saved_path, original_name)
    for f in uploaded_files:
        if f and allowed_file(f.filename):
            ext = os.path.splitext(f.filename)[1].lower()
            unique = secure_filename(f"{uuid.uuid4().hex}{ext}")
            dst = os.path.join(session_dir, unique)
            f.save(dst)
            saved.append((dst, f.filename))

    if not saved:
        flash("No valid resumes uploaded (PDF/TXT only).", "danger")
        shutil.rmtree(session_dir, ignore_errors=True)
        return redirect(url_for("index"))

    # --- Extract & preprocess only current uploads ---
    resume_display_names, cleaned_texts, file_keys = [], [], []  # file_keys used for links
    for saved_path, display_name in saved:
        try:
            if saved_path.lower().endswith(".pdf"):
                raw = extract_text_from_pdf(saved_path)
            else:
                with open(saved_path, "r", encoding="utf-8", errors="ignore") as fh:
                    raw = fh.read()
            cleaned = preprocess_text(raw)
            cleaned_texts.append(cleaned)
            resume_display_names.append(display_name)
            file_keys.append(os.path.basename(saved_path))  # unique name for serving
        except Exception as e:
            print(f"Error processing {display_name}: {e}")

    if not cleaned_texts:
        flash("Uploaded files could not be processed.", "danger")
        shutil.rmtree(session_dir, ignore_errors=True)
        return redirect(url_for("index"))

    # --- BERT cosine similarity (JD vs resumes) ---
    all_docs = [job_cleaned] + cleaned_texts
    embeddings = bert_model.encode(all_docs)
    sims = cosine_similarity(embeddings[0:1], embeddings[1:])[0]

    # --- Category prediction (TF‑IDF + best classifier) ---
    X_tfidf = vectorizer.transform(cleaned_texts)
    preds = model.predict(X_tfidf)
    pred_labels = label_encoder.inverse_transform(preds)

    # --- Combine, sort, and optional filter ---
    combined = list(zip(resume_display_names, sims, pred_labels, file_keys))
    ranked = sorted(combined, key=lambda x: x[1], reverse=True)

    selected_category = request.form.get("filter_category", "").strip()
    if selected_category:
        ranked = [r for r in ranked if r[2] == selected_category]

    # --- Log results ---
    try:
        with open(os.path.join(BASE_DIR, "log.csv"), "a", newline="", encoding="utf-8") as lf:
            w = csv.writer(lf)
            for disp, sim, cat, _fk in ranked:
                w.writerow([datetime.now().isoformat(), disp, round(sim, 4), cat])
    except Exception as e:
        print(f"Log write failed: {e}")

    return render_template(
        "Index.html",
        ranked_resumes=ranked,          # [(display_name, similarity, label, file_key), ...]
        job_desc=job_desc,
        success=True,
        selected_category=selected_category,
        categories=CATEGORIES,
        session_id=session_id           # used for download links
    )

# Serve an uploaded resume from a session
@app.route("/resumes/<session_id>/<path:file_key>")
def serve_resume(session_id, file_key):
    session_dir = os.path.join(TMP_ROOT, session_id)
    return send_from_directory(session_dir, file_key, as_attachment=False)

# Download all resumes from a session as ZIP
@app.route("/download_zip/<session_id>")
def download_zip(session_id):
    import zipfile
    session_dir = os.path.join(TMP_ROOT, session_id)
    if not os.path.isdir(session_dir):
        return "Session not found.", 404
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w") as zf:
        for f in os.listdir(session_dir):
            if allowed_file(f):
                zf.write(os.path.join(session_dir, f), arcname=f)
    mem.seek(0)
    return send_file(mem, as_attachment=True, download_name=f"resumes_{session_id}.zip")

# Clear and remove a session folder
@app.route("/clear/<session_id>")
def clear_session(session_id):
    session_dir = os.path.join(TMP_ROOT, session_id)
    if os.path.isdir(session_dir):
        shutil.rmtree(session_dir, ignore_errors=True)
    flash("Session cleared.", "info")
    return redirect(url_for("index"))

# --------------------------
# Run
# --------------------------
if __name__ == "__main__":
    app.run(debug=True)
