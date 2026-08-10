"""Training and inference for the cognitive-decline staging classifier.

Reproduces the best-performing configuration from the README/experiment
notebook: RandomForestClassifier on CDRSUM + HVLT_DR + LASSI_A_CR2 + PTAU217,
predicting the five-stage cognitive continuum (NC -> SCD -> EMCI -> LMCI ->
Dementia).
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = Path(__file__).resolve().parents[2] / "generated_data" / "synthetic_data.csv"

DIAGNOSIS_ORDER = ["NC", "SCD", "EMCI", "LMCI", "Dementia"]

FL_UDSD_LABELS = {
    1: "NC",
    3: "SCD",
    4: "EMCI",
    5: "LMCI",
    6: "Dementia",
}

FEATURES = ["CDRSUM", "HVLT_DR", "LASSI_A_CR2", "PTAU217"]

ID_COLUMN_CANDIDATES = ["PTID", "ID"]

FEATURE_INFO = {
    "CDRSUM": {
        "label": "CDR Sum of Boxes (CDRSUM)",
        "help": "Clinical Dementia Rating Sum of Boxes. Typical range 0-18.",
        "min": 0,
        "max": 18,
        "step": 0.5,
    },
    "HVLT_DR": {
        "label": "HVLT Delayed Recall (HVLT_DR)",
        "help": "Hopkins Verbal Learning Test, delayed recall score. Typical range 0-12.",
        "min": 0,
        "max": 12,
        "step": 1,
    },
    "LASSI_A_CR2": {
        "label": "LASSI-L A CR2",
        "help": "LASSI-L semantic-interference measure, list A cued recall 2. Typical range 0-15.",
        "min": 0,
        "max": 15,
        "step": 1,
    },
    "PTAU217": {
        "label": "Plasma pTau217",
        "help": "Plasma phosphorylated tau 217 level. Typical range 0-4.",
        "min": 0,
        "max": 4,
        "step": 0.001,
    },
}


@dataclass
class TrainedModel:
    model: RandomForestClassifier
    features: list[str]
    label_names: list[str]
    explainer: shap.TreeExplainer


def load_training_frame() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[df["FL_UDSD"] != 2].copy()
    df["FL_UDSD_MAP"] = df["FL_UDSD"].map(FL_UDSD_LABELS)
    df = df[df["FL_UDSD_MAP"].isin(DIAGNOSIS_ORDER)].copy()
    df["FL_UDSD_MAP"] = pd.Categorical(df["FL_UDSD_MAP"], categories=DIAGNOSIS_ORDER, ordered=True)
    df["target"] = df["FL_UDSD_MAP"].cat.codes
    return df[FEATURES + ["target"]].dropna()


def train_model() -> TrainedModel:
    df = load_training_frame()
    X = df[FEATURES]
    y = df["target"]

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X, y)
    explainer = shap.TreeExplainer(clf)

    return TrainedModel(model=clf, features=FEATURES, label_names=DIAGNOSIS_ORDER, explainer=explainer)


def predict(trained: TrainedModel, inputs: dict[str, float]) -> dict:
    X = pd.DataFrame([[inputs[f] for f in trained.features]], columns=trained.features)
    proba = trained.model.predict_proba(X)[0]
    pred_idx = int(proba.argmax())

    return {
        "prediction": trained.label_names[pred_idx],
        "pred_idx": pred_idx,
        "probabilities": [
            {"label": label, "probability": float(p)}
            for label, p in zip(trained.label_names, proba)
        ],
    }


def explain_waterfall_png(trained: TrainedModel, inputs: dict[str, float], pred_idx: int) -> str:
    """Render a SHAP waterfall plot for the predicted class as a base64 PNG data URI."""
    X = pd.DataFrame([[inputs[f] for f in trained.features]], columns=trained.features)
    shap_values = trained.explainer(X)

    shap.plots.waterfall(shap_values[0, :, pred_idx], show=False)
    fig = plt.gcf()
    fig.set_size_inches(11, 6.5)
    fig.suptitle(f"What drove the {trained.label_names[pred_idx]} prediction", fontsize=13, y=1.03)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    buf.seek(0)

    encoded = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def find_id_column(columns) -> str | None:
    for candidate in ID_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    return None


def map_fl_udsd(value) -> str:
    if pd.isna(value):
        return "NA"
    try:
        code = int(value)
    except (TypeError, ValueError):
        return "NA"
    return FL_UDSD_LABELS.get(code, f"Other (code {code})")


def format_id(value) -> str:
    """Render an ID as a whole number when it's numeric, e.g. 0.0 -> "0"."""
    if pd.isna(value):
        return "NA"
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    if as_float.is_integer():
        return str(int(as_float))
    return str(value)


def predict_batch(trained: TrainedModel, df: pd.DataFrame) -> list[dict]:
    """Run predictions for every row of an uploaded CSV.

    Grabs the feature columns the model needs, an ID column (PTID/ID, falling
    back to the row number), and FL_UDSD as the ground truth to compare
    against. Missing feature or FL_UDSD values are treated as NA rather than
    raising.
    """
    missing_features = [f for f in trained.features if f not in df.columns]
    if missing_features:
        raise ValueError(f"CSV is missing required feature column(s): {', '.join(missing_features)}")

    id_col = find_id_column(df.columns)
    # Pull IDs from their own column/index rather than df.iterrows(), which upcasts
    # a whole row (including an int ID) to float64 whenever any other column is a float.
    id_series = df[id_col] if id_col else pd.Series(df.index, index=df.index)
    has_fl_udsd = "FL_UDSD" in df.columns

    rows = []
    for i, row in df.iterrows():
        row_id = format_id(id_series.loc[i])

        feature_values = {f: row[f] for f in trained.features}
        missing = [f for f, v in feature_values.items() if pd.isna(v)]

        pred_idx = None
        if missing:
            predicted = "NA"
        else:
            pred = predict(trained, feature_values)
            predicted = pred["prediction"]
            pred_idx = pred["pred_idx"]

        actual = map_fl_udsd(row["FL_UDSD"]) if has_fl_udsd else "NA"

        if predicted == "NA" or actual == "NA" or actual not in trained.label_names:
            match = "NA"
        else:
            match = "Yes" if predicted == actual else "No"

        rows.append(
            {
                "id": row_id,
                "features": {f: ("NA" if pd.isna(v) else v) for f, v in feature_values.items()},
                "raw_features": {f: (None if pd.isna(v) else float(v)) for f, v in feature_values.items()},
                "predicted": predicted,
                "pred_idx": pred_idx,
                "actual": actual,
                "match": match,
            }
        )

    return rows
