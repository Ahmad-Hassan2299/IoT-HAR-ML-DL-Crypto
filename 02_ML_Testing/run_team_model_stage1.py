import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# TEAMMATES: EDIT THESE TWO LINES FOR YOUR ASSIGNED ROLE
MEMBER_NAME = "Ahmad"          # Options: "Marwa", "Zainab", "Harneet", "Ahmad"
MODEL_CHOICE = "decision_tree" # Options: "random_forest", "logistic_regression", "knn", "decision_tree"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_CSV = os.path.join(BASE_DIR, "public_data", "extrasensory_14labels_clean.csv")
PRIVATE_CSV = os.path.join(BASE_DIR, "private_data", "our_team_sensor_logger_final.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_stage1")

MAX_PUBLIC_ROWS = 40000
RANDOM_STATE = 42

def get_model(choice: str):
    if choice == "random_forest":
        return "Random Forest", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if choice == "logistic_regression":
        return "Logistic Regression", make_pipeline(
            StandardScaler(),
            MultiOutputClassifier(LogisticRegression(max_iter=500, random_state=RANDOM_STATE)),
        )
    if choice == "knn":
        return "K-Nearest Neighbors", make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        )
    if choice == "decision_tree":
        return "Decision Tree", DecisionTreeClassifier(
            max_depth=20,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown MODEL_CHOICE: {choice}")

def build_label_matrix(df: pd.DataFrame) -> pd.DataFrame:
    existing_labels = [c for c in df.columns if c.startswith("label:")]
    if existing_labels:
        out = pd.DataFrame(index=df.index)
        for col in existing_labels:
            out[col] = (pd.to_numeric(df[col], errors="coerce").fillna(0) > 0).astype(int)
        return out

    if "activity" in df.columns:
        clean_act = df["activity"].astype(str).str.strip().str.upper().str.replace(" ", "_", regex=False)
        dummies = pd.get_dummies(clean_act, prefix="label", prefix_sep=":")
        return dummies.astype(int)

    raise ValueError("Expected either 'label:*' columns or an 'activity' column in dataset.")

def extract_sensor_features(df: pd.DataFrame) -> list:
    excluded = {
        "participant",
        "user",
        "uuid",
        "activity",
        "datetime",
        "timestamp",
        "time",
        "seconds_elapsed",
        "date",
        "recording_time",
    }
    return [
        c for c in df.columns
        if c not in excluded
        and not c.startswith("label:")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

def evaluate_split(y_true: np.ndarray, y_pred: np.ndarray, label_names: list, split_name: str, member: str, model_key: str):
    subset_acc = accuracy_score(y_true, y_pred)
    label_acc = float((y_true == y_pred).mean())
    micro_prec = precision_score(y_true, y_pred, average="micro", zero_division=0)
    micro_rec = recall_score(y_true, y_pred, average="micro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)

    per_label_f1 = {}
    for idx, lbl in enumerate(label_names):
        per_label_f1[lbl] = round(
            float(f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            4,
        )

    print(f"\n--- {split_name} ---")
    print(f"  Label-wise Accuracy : {label_acc:.4f}")
    print(f"  Exact Subset Acc    : {subset_acc:.4f}")
    print(f"  Micro Precision     : {micro_prec:.4f}")
    print(f"  Micro Recall        : {micro_rec:.4f}")
    print(f"  Micro F1-Score      : {micro_f1:.4f}")

    row = {
        "Member": member,
        "Model": model_key,
        "Dataset_Split": split_name,
        "Label_Accuracy": round(label_acc, 4),
        "Exact_Subset_Acc": round(subset_acc, 4),
        "Precision": round(micro_prec, 4),
        "Recall": round(micro_rec, 4),
        "Micro_F1": round(micro_f1, 4),
    }
    return row, per_label_f1

def plot_overall_metrics(results_df: pd.DataFrame, out_path: str, title_prefix: str):
    metrics = ["Label_Accuracy", "Exact_Subset_Acc", "Precision", "Recall", "Micro_F1"]
    splits = results_df["Dataset_Split"].tolist()

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    vals_0 = results_df.iloc[0][metrics].astype(float).values
    vals_1 = results_df.iloc[1][metrics].astype(float).values

    rects1 = ax.bar(x - width / 2, vals_0, width, label=splits[0])
    rects2 = ax.bar(x + width / 2, vals_1, width, label=splits[1])

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{title_prefix} — Public Holdout vs. Combined Private CSV")
    ax.set_xticks(x)
    ax.set_xticklabels(["Label Acc", "Subset Acc", "Precision", "Recall", "Micro F1"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_per_label_f1(f1_pub: dict, f1_priv: dict, out_path: str, title_prefix: str):
    labels = list(f1_pub.keys())
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.5))
    pub_scores = [f1_pub[l] for l in labels]
    priv_scores = [f1_priv[l] for l in labels]

    ax.bar(x - width / 2, pub_scores, width, label="Public 20% Holdout")
    ax.bar(x + width / 2, priv_scores, width, label="Combined Private CSV")

    ax.set_ylabel("F1-Score")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{title_prefix} — Per-Label F1 Score ({len(labels)} Activities)")
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("label:", "") for l in labels], rotation=35, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

def main():
    assert os.path.exists(PUBLIC_CSV), f"Public CSV not found: {PUBLIC_CSV}"
    assert os.path.exists(PRIVATE_CSV), f"Private CSV not found: {PRIVATE_CSV}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pub_raw = pd.read_csv(PUBLIC_CSV)
    priv_raw = pd.read_csv(PRIVATE_CSV)

    pub_raw.columns = pub_raw.columns.str.strip()
    priv_raw.columns = priv_raw.columns.str.strip()

    pub_labels_df = build_label_matrix(pub_raw)
    priv_labels_df = build_label_matrix(priv_raw)

    shared_labels = [c for c in priv_labels_df.columns if c in pub_labels_df.columns]
    assert len(shared_labels) > 0, (
        f"No overlapping label columns found. Private labels: {list(priv_labels_df.columns)} | "
        f"Public labels: {list(pub_labels_df.columns)}"
    )

    pub_feat_cols = extract_sensor_features(pub_raw)
    priv_feat_cols = extract_sensor_features(priv_raw)
    shared_features = [c for c in priv_feat_cols if c in pub_feat_cols]
    assert len(shared_features) > 0, "No shared numeric sensor features found between public and private datasets."

    priv_work = priv_raw[shared_features].apply(pd.to_numeric, errors="coerce")
    priv_y_df = priv_labels_df[shared_labels].copy()
    valid_priv_mask = priv_work.notna().all(axis=1) & (priv_y_df.sum(axis=1) > 0)
    priv_work = priv_work.loc[valid_priv_mask].reset_index(drop=True)
    priv_y_df = priv_y_df.loc[valid_priv_mask].reset_index(drop=True)

    pub_work = pub_raw[shared_features].apply(pd.to_numeric, errors="coerce")
    pub_y_df = pub_labels_df[shared_labels].copy()
    valid_pub_mask = pub_work.notna().all(axis=1) & (pub_y_df.sum(axis=1) > 0)
    pub_work = pub_work.loc[valid_pub_mask].reset_index(drop=True)
    pub_y_df = pub_y_df.loc[valid_pub_mask].reset_index(drop=True)

    if len(pub_work) > MAX_PUBLIC_ROWS:
        sampled_idx = pub_work.sample(n=MAX_PUBLIC_ROWS, random_state=RANDOM_STATE).index
        pub_work = pub_work.loc[sampled_idx].reset_index(drop=True)
        pub_y_df = pub_y_df.loc[sampled_idx].reset_index(drop=True)

    print(f"Shared sensor features ({len(shared_features)}): {shared_features[:6]} ...")
    print(f"Shared labels ({len(shared_labels)}): {shared_labels}")
    print(f"Public rows used: {len(pub_work):,} | Combined Private clean rows: {len(priv_work):,}")

    X_pub = pub_work.values
    y_pub = pub_y_df.values
    X_priv = priv_work.values
    y_priv = priv_y_df.values

    X_train_pub, X_test_pub, y_train_pub, y_test_pub = train_test_split(
        X_pub, y_pub, test_size=0.20, random_state=RANDOM_STATE
    )

    model_label, clf = get_model(MODEL_CHOICE)
    print(f"\n[{MEMBER_NAME}] Training {model_label} on 80% Public Train ({len(X_train_pub):,} rows)...")
    t0 = time.time()
    clf.fit(X_train_pub, y_train_pub)
    elapsed = time.time() - t0
    print(f"Training finished in {elapsed:.2f}s.")

    y_pred_pub = clf.predict(X_test_pub)
    y_pred_priv = clf.predict(X_priv)

    row_pub, f1_pub = evaluate_split(
        y_test_pub, y_pred_pub, shared_labels, "Public 20% Test", MEMBER_NAME, MODEL_CHOICE
    )
    row_priv, f1_priv = evaluate_split(
        y_priv, y_pred_priv, shared_labels, "Combined Private CSV", MEMBER_NAME, MODEL_CHOICE
    )

    results_df = pd.DataFrame([row_pub, row_priv])
    csv_out = os.path.join(OUTPUT_DIR, f"Stage1_Results_{MEMBER_NAME}_{MODEL_CHOICE}.csv")
    results_df.to_csv(csv_out, index=False)

    title_prefix = f"{MEMBER_NAME} — {model_label}"
    bar_out = os.path.join(OUTPUT_DIR, f"Stage1_Metrics_{MEMBER_NAME}_{MODEL_CHOICE}.png")
    lbl_out = os.path.join(OUTPUT_DIR, f"Stage1_PerLabel_{MEMBER_NAME}_{MODEL_CHOICE}.png")

    plot_overall_metrics(results_df, bar_out, title_prefix)
    plot_per_label_f1(f1_pub, f1_priv, lbl_out, title_prefix)

    print(f"\nSaved CSV  : {csv_out}")
    print(f"Saved chart: {bar_out}")
    print(f"Saved chart: {lbl_out}")

if __name__ == "__main__":
    main()
