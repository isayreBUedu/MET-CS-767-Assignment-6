import pandas as pd
import numpy as np
import sys

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination
from pgmpy.estimators import MaximumLikelihoodEstimator

# ============================================================
# 1. Load & preprocess the Kaggle Stroke Prediction Dataset
#
# ============================================================

def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # --- basic cleaning ---
    # Drop the 'id' column, it's just an identifier
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Drop weird 'Other' gender if present
    if "gender" in df.columns:
        df = df[df["gender"] != "Other"]

    # Handle missing BMI: simple strategy – drop rows with NA BMI
    # (for a real system, you might impute instead)
    if df["bmi"].isna().any():
        df = df.dropna(subset=["bmi"])

    # --- discretize numeric variables into clinically-inspired categories ---

    # Age groups: Young, Middle, Elderly
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 40, 60, 120],
        labels=["Young", "Middle", "Elderly"],
        include_lowest=True
    )

    # BMI categories: Underweight, Normal, Overweight, Obese
    df["bmi_cat"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
        include_lowest=True
    )

    # Glucose categories (avg_glucose_level): Normal, High, VeryHigh
    # Very rough thresholds; you can tweak these:
    #   < 140 ~ normal, 140-199 ~ high (pre-diabetic), >= 200 ~ very high
    df["glucose_cat"] = pd.cut(
        df["avg_glucose_level"],
        bins=[0, 140, 200, np.inf],
        labels=["Normal", "High", "VeryHigh"],
        include_lowest=True
    )

    # Boolean columns: map 0/1 into Yes/No strings
    bool_cols = ["hypertension", "heart_disease", "stroke"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map({0: "No", 1: "Yes"})

    # Smoking status: keep categories, but treat Unknown as its own category
    if "smoking_status" in df.columns:
        df["smoking_status"] = df["smoking_status"].fillna("Unknown")

    # Work type & residence are already categorical; keep them as strings
    # Ensure all categorical variables are stored as strings (not numbers)
    cat_cols = [
        "gender",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
        "age_group",
        "bmi_cat",
        "glucose_cat",
        "hypertension",
        "heart_disease",
        "stroke",
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # --- engineered interpretable intermediate risk factors ---
    # These are "latent-style" – conceptually latent, but we derive them
    # from observed risk factors to learn their CPDs from data.

    def compute_cardiovascular_risk(row):
        score = 0

        # Age
        if row["age_group"] == "Middle":
            score += 1
        elif row["age_group"] == "Elderly":
            score += 2

        # Hypertension
        if row["hypertension"] == "Yes":
            score += 2

        # Heart disease
        if row["heart_disease"] == "Yes":
            score += 2

        # Glucose
        if row["glucose_cat"] == "High":
            score += 1
        elif row["glucose_cat"] == "VeryHigh":
            score += 2

        # Map score to Low / Medium / High
        if score <= 2:
            return "Low"
        elif score <= 5:
            return "Medium"
        else:
            return "High"

    def compute_lifestyle_risk(row):
        score = 0

        # Smoking
        if row["smoking_status"] == "smokes":
            score += 2
        elif row["smoking_status"] == "formerly smoked":
            score += 1
        elif row["smoking_status"] == "Unknown":
            score += 1  # moderate assumption

        # BMI
        if row["bmi_cat"] == "Overweight":
            score += 1
        elif row["bmi_cat"] == "Obese":
            score += 2

        # Work type: treat Private/Govt_job/Self-employed as more sedentary on average
        sedentary_types = {"Private", "Govt_job", "Self-employed"}
        if row["work_type"] in sedentary_types:
            score += 1

        # Map score to Low / Medium / High
        if score <= 2:
            return "Low"
        elif score <= 4:
            return "Medium"
        else:
            return "High"

    df["Cardiovascular_Risk"] = df.apply(compute_cardiovascular_risk, axis=1)
    df["Lifestyle_Risk"] = df.apply(compute_lifestyle_risk, axis=1)

    # Keep only the columns we’ll use in our BN
    bn_cols = [
        "age_group",
        "bmi_cat",
        "glucose_cat",
        "hypertension",
        "heart_disease",
        "smoking_status",
        "work_type",
        "Cardiovascular_Risk",
        "Lifestyle_Risk",
        "stroke",
    ]
    df_bn = df[bn_cols].copy()

    # Make sure everything is treated as categorical strings
    for col in df_bn.columns:
        df_bn[col] = df_bn[col].astype(str)

    return df_bn


# ============================================================
# 2. Define the Bayesian Network structure
# ============================================================

def build_stroke_bn() -> DiscreteBayesianNetwork:
    edges = [
        ("age_group", "Cardiovascular_Risk"),
        ("hypertension", "Cardiovascular_Risk"),
        ("heart_disease", "Cardiovascular_Risk"),
        ("glucose_cat", "Cardiovascular_Risk"),

        ("smoking_status", "Lifestyle_Risk"),
        ("work_type", "Lifestyle_Risk"),
        ("bmi_cat", "Lifestyle_Risk"),

        ("Cardiovascular_Risk", "stroke"),
        ("Lifestyle_Risk", "stroke"),
    ]

    model = DiscreteBayesianNetwork(edges)
    return model



# ============================================================
# 3. Train CPDs from data (parameter learning)
# ============================================================

def fit_bn_model(model: DiscreteBayesianNetwork, data: pd.DataFrame) -> DiscreteBayesianNetwork:

    """
    Learns the CPDs from the discrete dataset using Maximum Likelihood.
    All columns in `data` must be discrete and correspond to model nodes.
    """
    model.fit(data, estimator=MaximumLikelihoodEstimator)
    return model


# ============================================================
# 4. Inference helpers (including what-if analysis)
# ============================================================

def make_inference_engine(model: DiscreteBayesianNetwork) -> VariableElimination:
    return VariableElimination(model)


def query_stroke_and_risks(
    infer: VariableElimination,
    evidence: dict
):
    """
    Given some evidence (e.g., a patient profile), return:
        - P(Stroke = Yes / No)
        - P(Cardiovascular_Risk)
        - P(Lifestyle_Risk)
    """
    # Stroke distribution
    q_stroke = infer.query(variables=["stroke"], evidence=evidence, show_progress=False)
    # Intermediate risks
    q_cardio = infer.query(variables=["Cardiovascular_Risk"], evidence=evidence, show_progress=False)
    q_life = infer.query(variables=["Lifestyle_Risk"], evidence=evidence, show_progress=False)

    return q_stroke, q_cardio, q_life


def pretty_print_dist(title, dist):
    print(f"\n=== {title} ===")
    # dist is a DiscreteFactor / TabularCPD-like object; convert to dict for readability
    probs = {}
    for state, prob in zip(dist.state_names[dist.variables[0]], dist.values):
        probs[str(state)] = float(prob)
    for k, v in probs.items():
        print(f"{k:>15}: {v:.4f}")


def what_if_change(
    infer: VariableElimination,
    base_evidence: dict,
    variable: str,
    new_value: str
):
    """
    Perform a "what-if" analysis:
        - Compute P(Stroke) under original evidence
        - Compute P(Stroke) when `variable` is forced to `new_value`
    """
    # Baseline
    q_stroke_base, q_cardio_base, q_life_base = query_stroke_and_risks(infer, base_evidence)

    # Modified evidence
    new_evidence = base_evidence.copy()
    new_evidence[variable] = new_value
    q_stroke_new, q_cardio_new, q_life_new = query_stroke_and_risks(infer, new_evidence)

    print("\n==============================")
    print(f"What-if: set {variable} = {new_value}")
    print("==============================")

    print("\n--- Baseline ---")
    pretty_print_dist("Stroke", q_stroke_base)
    pretty_print_dist("Cardiovascular_Risk", q_cardio_base)
    pretty_print_dist("Lifestyle_Risk", q_life_base)

    print("\n--- After change ---")
    pretty_print_dist("Stroke", q_stroke_new)
    pretty_print_dist("Cardiovascular_Risk", q_cardio_new)
    pretty_print_dist("Lifestyle_Risk", q_life_new)

    return {
        "baseline": {
            "stroke": q_stroke_base,
            "cardio": q_cardio_base,
            "lifestyle": q_life_base,
        },
        "new": {
            "stroke": q_stroke_new,
            "cardio": q_cardio_new,
            "lifestyle": q_life_new,
        },
    }


# ============================================================
# 5. Example usage
# ============================================================

if __name__ == "__main__":

    # ============================================================
    # 1) Load & preprocess data
    # ============================================================
    csv_path = sys.argv[1]
    df_bn = load_and_preprocess(csv_path)

    print("Data shape after preprocessing:", df_bn.shape)
    print("Columns:", list(df_bn.columns))

    # ============================================================
    # 2) Build and train the BN
    # ============================================================
    model = build_stroke_bn()
    model = fit_bn_model(model, df_bn)

    # ============================================================
    # 3) Create inference engine
    # ============================================================
    infer = make_inference_engine(model)

    # ============================================================
    # ✅ PATIENT 1 — CARDIOVASCULAR-DRIVEN RISK
    # What-if: Improve glucose control
    # ============================================================
    patient_1 = {
        "age_group": "Elderly",
        "bmi_cat": "Overweight",
        "glucose_cat": "VeryHigh",
        "hypertension": "Yes",
        "heart_disease": "Yes",
        "smoking_status": "never smoked",
        "work_type": "Govt_job",
    }

    print("\n==============================")
    print("PATIENT 1: CARDIOVASCULAR-DRIVEN RISK")
    print("==============================")
    print(patient_1)

    q_stroke, q_cardio, q_life = query_stroke_and_risks(infer, patient_1)
    pretty_print_dist("Stroke (Baseline)", q_stroke)
    pretty_print_dist("Cardiovascular_Risk (Baseline)", q_cardio)
    pretty_print_dist("Lifestyle_Risk (Baseline)", q_life)

    print("\n--- WHAT-IF: Improve glucose (VeryHigh → Normal) ---")
    what_if_change(
        infer,
        base_evidence=patient_1,
        variable="glucose_cat",
        new_value="Normal"
    )

    # ============================================================
    # ✅ PATIENT 2 — LIFESTYLE-DRIVEN RISK
    # What-if: Quit smoking
    # ============================================================
    patient_2 = {
        "age_group": "Middle",
        "bmi_cat": "Obese",
        "glucose_cat": "Normal",
        "hypertension": "No",
        "heart_disease": "No",
        "smoking_status": "smokes",
        "work_type": "Private",
    }

    print("\n==============================")
    print("PATIENT 2: LIFESTYLE-DRIVEN RISK")
    print("==============================")
    print(patient_2)

    q_stroke, q_cardio, q_life = query_stroke_and_risks(infer, patient_2)
    pretty_print_dist("Stroke (Baseline)", q_stroke)
    pretty_print_dist("Cardiovascular_Risk (Baseline)", q_cardio)
    pretty_print_dist("Lifestyle_Risk (Baseline)", q_life)

    print("\n--- WHAT-IF: Quit smoking ---")
    what_if_change(
        infer,
        base_evidence=patient_2,
        variable="smoking_status",
        new_value="never smoked"
    )

    # ============================================================
    # ✅ PATIENT 3 — MIXED RISK (FULL DECISION SUPPORT CASE)
    # What-if: Quit smoking AND normalize glucose
    # ============================================================
    patient_3 = {
        "age_group": "Middle",
        "bmi_cat": "Obese",
        "glucose_cat": "VeryHigh",
        "hypertension": "Yes",
        "heart_disease": "No",
        "smoking_status": "smokes",
        "work_type": "Private",
    }

    print("\n==============================")
    print("PATIENT 3: MIXED CARDIO + LIFESTYLE RISK")
    print("==============================")
    print(patient_3)

    q_stroke, q_cardio, q_life = query_stroke_and_risks(infer, patient_3)
    pretty_print_dist("Stroke (Baseline)", q_stroke)
    pretty_print_dist("Cardiovascular_Risk (Baseline)", q_cardio)
    pretty_print_dist("Lifestyle_Risk (Baseline)", q_life)

    # --- What-if #1: Quit smoking ---
    print("\n--- WHAT-IF #1: Quit smoking ---")
    what_if_change(
        infer,
        base_evidence=patient_3,
        variable="smoking_status",
        new_value="never smoked"
    )

    # --- What-if #2: Improve glucose ---
    print("\n--- WHAT-IF #2: Improve BMI (OBESE → OVERWEIGHT) ---")
    what_if_change(
        infer,
        base_evidence=patient_3,
        variable="bmi_cat",
        new_value="Overweight"
    )
