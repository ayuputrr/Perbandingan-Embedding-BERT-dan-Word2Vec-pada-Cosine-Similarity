"""Perbandingan kemiripan semantik teks (Word2Vec vs BERT) dengan Cosine Similarity.

Dokumentasi lengkap, makna project, dan panduan penggunaan tersedia di README_CODEIR.md.
Author: Maulina Ayu S
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gensim.downloader as api
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import BertModel, BertTokenizer


# =============================================================================
# 1. KONFIGURASI PROJECT
# =============================================================================
@dataclass
class ExperimentConfig:
    """Konfigurasi utama untuk eksperimen perbandingan Word2Vec vs BERT."""

    w2v_model_name: str = "word2vec-google-news-300"
    bert_model_name: str = "bert-base-uncased"
    threshold: float = 0.85
    batch_size: int = 32
    max_length: int = 128
    remove_stopwords_w2v: bool = True
    remove_stopwords_bert: bool = False  # BERT lebih akurat menjaga kata konteks
    output_dir: str = "output_ir"
    show_plots: bool = True


def is_running_in_colab() -> bool:
    """Mendeteksi apakah skrip dijalankan di lingkungan Google Colab."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


# =============================================================================
# 2. PREPROCESSING TEKS
# =============================================================================
def load_english_stopwords() -> set[str]:
    """Memuat daftar stopword bahasa Inggris dari NLTK (unduh jika belum ada)."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def clean_text(text: object) -> str:
    """Membersihkan teks: konversi ke string, huruf kecil, dan hapus tanda baca."""
    if pd.isna(text):
        return ""
    cleaned = re.sub(r"[^\w\s]", "", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize_text(
    text: object,
    stop_words: Optional[set[str]] = None,
    remove_stopwords: bool = True,
) -> List[str]:
    """Mengubah kalimat menjadi daftar token bersih."""
    tokens = clean_text(text).split()
    if remove_stopwords and stop_words:
        return [token for token in tokens if token not in stop_words]
    return tokens


def prepare_text_for_bert(
    text: object,
    stop_words: Optional[set[str]] = None,
    remove_stopwords: bool = False,
) -> str:
    """Menyiapkan teks bersih untuk input tokenizer BERT."""
    tokens = tokenize_text(text, stop_words=stop_words, remove_stopwords=remove_stopwords)
    return " ".join(tokens)


# =============================================================================
# 3. PEMUATAN & VALIDASI DATASET
# =============================================================================
def load_dataset(csv_path: Optional[str] = None) -> pd.DataFrame:
    """Memuat dataset CSV dari path lokal atau upload dialog Google Colab."""
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"File CSV tidak ditemukan: {path}")
        print(f"[INFO] Memuat dataset lokal: {path}")
        df = pd.read_csv(path)
    elif is_running_in_colab():
        from google.colab import files

        print("[INFO] Silakan unggah file CSV dataset...")
        uploaded = files.upload()
        if not uploaded:
            raise ValueError("Tidak ada file CSV yang diunggah.")
        filename = next(iter(uploaded.keys()))
        df = pd.read_csv(filename)
    else:
        raise ValueError(
            "Path dataset belum ditentukan. Jalankan dengan argumen:\n"
            "  python codeir.py --input nama_file.csv"
        )

    return validate_and_normalize_columns(df)


def validate_and_normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Menyesuaikan nama kolom pasangan kalimat dan membersihkan nilai kosong."""
    df = df.copy()

    if "premise" in df.columns and "hypothesis" in df.columns:
        df.rename(columns={"premise": "question1", "hypothesis": "question2"}, inplace=True)
    elif "question1" not in df.columns or "question2" not in df.columns:
        raise ValueError(
            "File CSV harus memiliki kolom 'question1' & 'question2', "
            "atau 'premise' & 'hypothesis'."
        )

    df["question1"] = df["question1"].fillna("").astype(str)
    df["question2"] = df["question2"].fillna("").astype(str)

    if "label" not in df.columns:
        print("[WARNING] Kolom 'label' tidak ditemukan. Evaluasi klasifikasi akan dilewati.")
        df["label"] = np.nan

    print(f"[OK] Dataset siap digunakan: {len(df):,} pasangan kalimat.")
    return df


# =============================================================================
# 4. EKSTRAKSI EMBEDDING & PERHITUNGAN COSINE SIMILARITY
# =============================================================================
def compute_cosine_similarity_batch(vec1: np.ndarray, vec2: np.ndarray) -> np.ndarray:
    """Menghitung Cosine Similarity secara vektor untuk sepasang matriks (N, D)."""
    norm1 = np.linalg.norm(vec1, axis=1)
    norm2 = np.linalg.norm(vec2, axis=1)
    denom = np.maximum(norm1 * norm2, 1e-12)
    sim = np.sum(vec1 * vec2, axis=1) / denom
    zero_mask = (norm1 == 0) | (norm2 == 0)
    sim[zero_mask] = 0.0
    return np.clip(sim, -1.0, 1.0)


def sentence_to_w2v_vector(
    sentence: str,
    model,
    stop_words: set[str],
    remove_stopwords: bool,
) -> np.ndarray:
    """Mengonversi satu kalimat menjadi rata-rata vektor kata Word2Vec."""
    tokens = tokenize_text(sentence, stop_words=stop_words, remove_stopwords=remove_stopwords)
    vectors = [model[word] for word in tokens if word in model]
    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def compute_word2vec_similarities(
    df: pd.DataFrame,
    config: ExperimentConfig,
    stop_words: set[str],
) -> np.ndarray:
    """Memuat Word2Vec dan menghitung Cosine Similarity seluruh pasangan kalimat."""
    print(f"\n[INFO] Memuat model Word2Vec ({config.w2v_model_name})...")
    w2v_model = api.load(config.w2v_model_name)

    print("[INFO] Menghitung Cosine Similarity (Word2Vec)...")
    vecs1 = np.vstack([
        sentence_to_w2v_vector(q, w2v_model, stop_words, config.remove_stopwords_w2v)
        for q in tqdm(df["question1"], desc="Word2Vec Q1")
    ])
    vecs2 = np.vstack([
        sentence_to_w2v_vector(q, w2v_model, stop_words, config.remove_stopwords_w2v)
        for q in tqdm(df["question2"], desc="Word2Vec Q2")
    ])
    return compute_cosine_similarity_batch(vecs1, vecs2)


def encode_texts_with_bert(
    texts: List[str],
    tokenizer: BertTokenizer,
    model: BertModel,
    device: torch.device,
    batch_size: int,
    max_length: int,
    desc: str,
) -> np.ndarray:
    """Mengekstrak embedding kalimat BERT menggunakan Mean Pooling secara batch."""
    all_embeddings: List[np.ndarray] = []

    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)

        last_hidden = outputs.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
        summed = torch.sum(last_hidden * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        mean_pooled = (summed / counts).cpu().numpy()
        all_embeddings.append(mean_pooled)

    return np.vstack(all_embeddings)


def compute_bert_similarities(
    df: pd.DataFrame,
    config: ExperimentConfig,
    stop_words: set[str],
) -> np.ndarray:
    """Memuat BERT dan menghitung Cosine Similarity seluruh pasangan kalimat."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Memuat model BERT ({config.bert_model_name}) pada perangkat: {device}...")

    tokenizer = BertTokenizer.from_pretrained(config.bert_model_name)
    bert_model = BertModel.from_pretrained(config.bert_model_name).to(device)
    bert_model.eval()

    q1_clean = [
        prepare_text_for_bert(q, stop_words, config.remove_stopwords_bert)
        for q in df["question1"]
    ]
    q2_clean = [
        prepare_text_for_bert(q, stop_words, config.remove_stopwords_bert)
        for q in df["question2"]
    ]

    print("[INFO] Menghitung Cosine Similarity (BERT)...")
    vecs1 = encode_texts_with_bert(
        q1_clean, tokenizer, bert_model, device, config.batch_size, config.max_length, "BERT Q1"
    )
    vecs2 = encode_texts_with_bert(
        q2_clean, tokenizer, bert_model, device, config.batch_size, config.max_length, "BERT Q2"
    )
    return compute_cosine_similarity_batch(vecs1, vecs2)


# =============================================================================
# 5. EVALUASI & RINGKASAN ANALISIS
# =============================================================================
def calculate_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """Menghitung metrik klasifikasi biner (Accuracy, Precision, Recall, F1)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="binary", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="binary", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average="binary", zero_division=0),
    }


def evaluate_predictions(df: pd.DataFrame) -> Optional[Dict[str, Dict[str, float]]]:
    """Mengevaluasi performa Word2Vec, BERT, dan Kombinasi jika label tersedia."""
    if not df["label"].notnull().all():
        print("\n[WARNING] Kolom 'label' tidak lengkap, tahap evaluasi klasifikasi dilewati.")
        return None

    y_true = df["label"].astype(bool)
    results = {
        "Word2Vec": calculate_metrics(y_true, df["pred_w2v"]),
        "BERT": calculate_metrics(y_true, df["pred_bert"]),
        "Word2Vec + BERT": calculate_metrics(y_true, df["pred_both"]),
    }

    print("\n" + "=" * 60)
    print("HASIL EVALUASI MODEL KLASIFIKASI KEMIRIPAN TEKS")
    print("=" * 60)
    summary_table = pd.DataFrame(results).T.round(4)
    print(summary_table.to_string())
    return results


def safe_mean(series: pd.Series) -> float:
    """Mengembalikan rata-rata yang aman (0.0 jika seri kosong)."""
    return float(series.mean()) if len(series) > 0 else 0.0


def print_detailed_summary(df: pd.DataFrame, threshold: float) -> None:
    """Menampilkan statistik prediksi, rata-rata similarity, dan contoh ekstrem."""
    total = len(df)
    w2v_mirip = int(df["pred_w2v"].sum())
    bert_mirip = int(df["pred_bert"].sum())
    both_mirip = int(df["pred_both"].sum())

    print("\n" + "=" * 60)
    print(f"RINGKASAN PREDIKSI (Threshold = {threshold:.2f})")
    print("=" * 60)
    print(f"Word2Vec        -> Mirip: {w2v_mirip:,} | Tidak Mirip: {total - w2v_mirip:,}")
    print(f"BERT            -> Mirip: {bert_mirip:,} | Tidak Mirip: {total - bert_mirip:,}")
    print(f"Keduanya Setuju -> Mirip: {both_mirip:,} | Tidak Mirip: {total - both_mirip:,}")

    exact_w2v = int((np.isclose(df["cosine_similarity_word2vec"], 1.0)).sum())
    exact_bert = int((np.isclose(df["cosine_similarity_bert"], 1.0)).sum())
    print(
        f"\nJumlah Pasangan dengan Cosine Similarity = 1.0 -> "
        f"Word2Vec: {exact_w2v:,} | BERT: {exact_bert:,}"
    )

    print("\nRATA-RATA COSINE SIMILARITY:")
    print(
        f"  - Word2Vec -> Mirip: {safe_mean(df.loc[df['pred_w2v'], 'cosine_similarity_word2vec']):.4f} "
        f"| Tidak Mirip: {safe_mean(df.loc[~df['pred_w2v'], 'cosine_similarity_word2vec']):.4f}"
    )
    print(
        f"  - BERT     -> Mirip: {safe_mean(df.loc[df['pred_bert'], 'cosine_similarity_bert']):.4f} "
        f"| Tidak Mirip: {safe_mean(df.loc[~df['pred_bert'], 'cosine_similarity_bert']):.4f}"
    )
    print(
        f"  - Keduanya -> Mirip (W2V/BERT): "
        f"{safe_mean(df.loc[df['pred_both'], 'cosine_similarity_word2vec']):.4f} / "
        f"{safe_mean(df.loc[df['pred_both'], 'cosine_similarity_bert']):.4f}"
    )

    if total == 0:
        return

    extremes: List[Tuple[str, pd.Series, str]] = [
        ("Word2Vec - Paling Mirip", df.loc[df["cosine_similarity_word2vec"].idxmax()], "cosine_similarity_word2vec"),
        ("BERT - Paling Mirip", df.loc[df["cosine_similarity_bert"].idxmax()], "cosine_similarity_bert"),
        ("Word2Vec - Paling Tidak Mirip", df.loc[df["cosine_similarity_word2vec"].idxmin()], "cosine_similarity_word2vec"),
        ("BERT - Paling Tidak Mirip", df.loc[df["cosine_similarity_bert"].idxmin()], "cosine_similarity_bert"),
    ]
    print("\nCONTOH PASANGAN EKSTREM:")
    for title, row, col in extremes:
        print(f"\n[{title}] (Similarity: {row[col]:.4f})")
        print(f"  Q1: {row['question1']}")
        print(f"  Q2: {row['question2']}")


# =============================================================================
# 6. VISUALISASI GRAFIK
# =============================================================================
def generate_visualizations(
    df: pd.DataFrame,
    eval_results: Optional[Dict[str, Dict[str, float]]],
    config: ExperimentConfig,
    out_dir: Path,
) -> None:
    """Membuat dan menyimpan 3 grafik perbandingan Word2Vec vs BERT."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Histogram Distribusi Cosine Similarity
    bins = np.linspace(0, 1, 11)
    hist_w2v, _ = np.histogram(df["cosine_similarity_word2vec"], bins=bins)
    hist_bert, _ = np.histogram(df["cosine_similarity_bert"], bins=bins)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(hist_w2v))
    ax.bar(x - 0.2, hist_w2v, width=0.4, color="#2D6BFF", label="Word2Vec")
    ax.bar(x + 0.2, hist_bert, width=0.4, color="#FF5E3A", label="BERT")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{bins[i]:.1f}-{bins[i + 1]:.1f}" for i in range(len(bins) - 1)])
    ax.set_xlabel("Rentang Cosine Similarity")
    ax.set_ylabel("Jumlah Pasangan Kalimat")
    ax.set_title("Distribusi Cosine Similarity: Word2Vec vs BERT", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "grafik_distribusi_similarity.png", dpi=150)
    if config.show_plots:
        plt.show()
    plt.close(fig)

    # 2. Bar Chart Evaluasi Metrik (hanya jika label tersedia)
    if eval_results:
        metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
        w2v_scores = [eval_results["Word2Vec"][m] for m in metrics]
        bert_scores = [eval_results["BERT"][m] for m in metrics]
        both_scores = [eval_results["Word2Vec + BERT"][m] for m in metrics]

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(metrics))
        width = 0.26
        bars1 = ax.bar(x - width, w2v_scores, width, color="#2D6BFF", label="Word2Vec")
        bars2 = ax.bar(x, bert_scores, width, color="#FF5E3A", label="BERT")
        bars3 = ax.bar(x + width, both_scores, width, color="#2CEAA3", label="Kombinasi (AND)")

        for bars in (bars1, bars2, bars3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Skor")
        ax.set_title("Evaluasi Performa Model: Word2Vec vs BERT", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "grafik_evaluasi_model.png", dpi=150)
        if config.show_plots:
            plt.show()
        plt.close(fig)

    # 3. Scatter Plot Perbandingan Similarity
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        df["cosine_similarity_word2vec"],
        df["cosine_similarity_bert"],
        alpha=0.55,
        c="#6366F1",
        edgecolors="white",
        linewidths=0.4,
    )
    ax.axhline(
        y=config.threshold,
        color="#FF5E3A",
        linestyle="--",
        label=f"Threshold BERT ({config.threshold})",
    )
    ax.axvline(
        x=config.threshold,
        color="#2D6BFF",
        linestyle="--",
        label=f"Threshold Word2Vec ({config.threshold})",
    )
    ax.set_xlabel("Word2Vec Cosine Similarity")
    ax.set_ylabel("BERT Cosine Similarity")
    ax.set_title("Scatter Plot Kemiripan: Word2Vec vs BERT", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "grafik_scatter_similarity.png", dpi=150)
    if config.show_plots:
        plt.show()
    plt.close(fig)


# =============================================================================
# 7. EKSPOR HASIL CSV
# =============================================================================
def export_results(df: pd.DataFrame, out_dir: Path, auto_download_colab: bool = True) -> List[Path]:
    """Menyimpan seluruh file hasil evaluasi ke folder output."""
    out_dir.mkdir(parents=True, exist_ok=True)

    exports = {
        "hasil_evaluasi_bert_word2vec.csv": df,
        "mirip_word2vec.csv": df[df["pred_w2v"]],
        "tidak_mirip_word2vec.csv": df[~df["pred_w2v"]],
        "mirip_bert.csv": df[df["pred_bert"]],
        "tidak_mirip_bert.csv": df[~df["pred_bert"]],
        "mirip_keduanya.csv": df[df["pred_both"]],
        "tidak_mirip_keduanya.csv": df[~df["pred_both"]],
    }

    saved_paths: List[Path] = []
    for filename, subset in exports.items():
        target_path = out_dir / filename
        subset.to_csv(target_path, index=False)
        saved_paths.append(target_path)

    print(f"\n[INFO] Semua {len(saved_paths)} file CSV berhasil disimpan di: {out_dir.resolve()}")

    if auto_download_colab and is_running_in_colab():
        from google.colab import files

        for path in saved_paths:
            files.download(str(path))

    return saved_paths


# =============================================================================
# 8. FUNGSI UTAMA (MAIN PIPELINE)
# =============================================================================
def run_pipeline(csv_path: Optional[str], config: ExperimentConfig) -> pd.DataFrame:
    """Menjalankan seluruh pipeline Information Retrieval Word2Vec vs BERT."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_words = load_english_stopwords()
    df = load_dataset(csv_path)

    df["cosine_similarity_word2vec"] = compute_word2vec_similarities(df, config, stop_words)
    df["cosine_similarity_bert"] = compute_bert_similarities(df, config, stop_words)

    df["pred_w2v"] = df["cosine_similarity_word2vec"] >= config.threshold
    df["pred_bert"] = df["cosine_similarity_bert"] >= config.threshold
    df["pred_both"] = df["pred_w2v"] & df["pred_bert"]

    eval_results = evaluate_predictions(df)
    print_detailed_summary(df, config.threshold)
    generate_visualizations(df, eval_results, config, out_dir)
    export_results(df, out_dir)

    print("\n[DONE] Seluruh proses eksperimen Word2Vec vs BERT selesai.")
    return df


def parse_args() -> argparse.Namespace:
    """Membaca argumen command-line saat dijalankan di terminal lokal."""
    parser = argparse.ArgumentParser(
        description="Perbandingan Semantic Text Similarity (IR): Word2Vec vs BERT"
    )
    parser.add_argument("--input", type=str, default=None, help="Path file CSV dataset")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Threshold kemiripan (default: 0.85)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Ukuran batch BERT (default: 32)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output_ir",
        help="Folder output hasil CSV dan grafik",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Simpan grafik PNG tanpa menampilkan jendela plot",
    )
    return parser.parse_args()


if __name__ == "__main__":
    if is_running_in_colab():
        cfg = ExperimentConfig()
        run_pipeline(csv_path=None, config=cfg)
    else:
        args = parse_args()
        cfg = ExperimentConfig(
            threshold=args.threshold,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            show_plots=not args.no_show,
        )
        run_pipeline(csv_path=args.input, config=cfg)
