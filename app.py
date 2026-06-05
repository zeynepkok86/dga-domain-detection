import math
import pickle
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="DNS DGA Tespit Sistemi",
    page_icon="🔍",
    layout="centered"
)

MODEL_PATH = "models.pkl"
DEFAULT_THRESHOLD = 0.25

WHITELIST = [
    "google", "facebook", "youtube", "instagram", "twitter", "amazon",
    "netflix", "microsoft", "apple", "linkedin", "github", "reddit",
    "whatsapp", "wikipedia", "yahoo", "bing", "office", "cloudflare",
    "discord", "spotify", "paypal", "ebay", "tiktok", "snapchat",
    "telegram", "openai", "stackoverflow"
]

SHORT_SAFE = {
    "x", "fb", "ig", "yt", "wa", "me", "go", "msn", "cnn", "bbc",
    "ibm", "hp", "amd", "intel", "asus", "sony", "uber", "zoom",
    "slack", "figma", "adobe", "apple", "github", "reddit", "google",
    "amazon", "meta", "tesla", "nvidia", "notion"
}


@st.cache_resource
def load_models():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def clean_domain(domain: str) -> str:
    d = str(domain).strip().lower()

    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0]
    d = d.split(":")[0]
    d = re.sub(r"^www\.", "", d)

    normalized = unicodedata.normalize("NFKD", d)
    ascii_domain = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_domain = re.sub(r"[^a-zA-Z0-9\-.]", "", ascii_domain).lower()

    if "." in ascii_domain:
        parts = [p for p in ascii_domain.split(".") if p]
        if len(parts) >= 2:
            return parts[-2]
        if parts:
            return parts[0]

    return ascii_domain


def normalize_leetspeak(domain: str) -> str:
    leet_map = {
        "0": "o",
        "1": "l",
        "2": "z",
        "3": "e",
        "4": "a",
        "5": "s",
        "6": "g",
        "7": "t",
        "8": "b",
        "9": "g",
    }
    return "".join(leet_map.get(c, c) for c in domain.lower())


def whitelist_similarity(domain: str) -> float:
    if not domain:
        return 0.0

    return max(
        SequenceMatcher(None, domain, safe).ratio()
        for safe in WHITELIST
    )


def calculate_entropy(domain: str) -> float:
    if not domain:
        return 0.0

    counts = Counter(domain)
    length = len(domain)
    probs = [count / length for count in counts.values()]

    return -sum(p * math.log2(p) for p in probs)


def extract_features(domain: str) -> dict:
    d = str(domain).lower()
    length = len(d)

    letters = [c for c in d if c.isalpha()]
    vowels = set("aeiou")

    vowel_ratio = (
        sum(c in vowels for c in letters) / len(letters)
        if letters else 0
    )

    digit_count = sum(c.isdigit() for c in d)
    alpha_count = sum(c.isalpha() for c in d)

    return {
        "length": length,
        "digit_ratio": digit_count / length if length else 0,
        "alpha_ratio": alpha_count / length if length else 0,
        "vowel_ratio": vowel_ratio,
        "consonant_ratio": 1 - vowel_ratio if letters else 0,
        "entropy": calculate_entropy(d),
        "special_ratio": len(re.findall(r"[^a-z0-9]", d)) / length if length else 0,
        "unique_ratio": len(set(d)) / length if length else 0,
        "digit_count": digit_count,
        "vowel_count": sum(c in vowels for c in letters),
    }


def build_input(domain: str, models: dict) -> pd.DataFrame:
    base_df = pd.DataFrame([extract_features(domain)])

    vectorizer = models["vectorizer"]
    ngram_df = pd.DataFrame(
        vectorizer.transform([domain]).toarray(),
        columns=vectorizer.get_feature_names_out()
    )

    X = pd.concat([base_df, ngram_df], axis=1)

    feature_columns = models.get("feature_columns")

    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)
    else:
        model = models["xgb"]
        if hasattr(model, "feature_names_in_"):
            X = X.reindex(columns=list(model.feature_names_in_), fill_value=0)

    return X


def heuristic_decision(cleaned: str, features: dict, similarity: float) -> str | None:
    exact_safe = cleaned in WHITELIST or cleaned in SHORT_SAFE

    if exact_safe:
        return None

    length = features["length"]
    entropy = features["entropy"]
    digit_ratio = features["digit_ratio"]
    vowel_ratio = features["vowel_ratio"]
    unique_ratio = features["unique_ratio"]
    digit_count = features["digit_count"]
    vowel_count = features["vowel_count"]

    strong_digit_random = (
        length >= 6
        and digit_count >= 2
        and digit_ratio >= 0.20
        and unique_ratio >= 0.60
    )

    short_random_no_vowel = (
        4 <= length <= 10
        and vowel_count <= 1
        and unique_ratio >= 0.60
        and entropy >= 2.20
    )

    high_entropy_random = (
        length >= 9
        and entropy >= 3.00
        and unique_ratio >= 0.60
        and vowel_ratio < 0.35
    )

    if strong_digit_random or short_random_no_vowel or high_entropy_random:
        return "dga"

    if length <= 8 and vowel_ratio < 0.30 and unique_ratio >= 0.60:
        return "suspicious"

    return None


def predict_domain(domain: str, models: dict, threshold: float):
    cleaned = clean_domain(domain)
    normalized = normalize_leetspeak(cleaned)

    if not cleaned:
        return {
            "type": "invalid",
            "prob": 0.0,
            "similarity": 0.0,
            "cleaned": "",
            "normalized": "",
            "features": {},
        }

    X = build_input(cleaned, models)
    model = models["xgb"]

    prob = float(model.predict_proba(X)[0][1])
    model_pred = 1 if prob >= threshold else 0

    sim_original = whitelist_similarity(cleaned)
    sim_normalized = whitelist_similarity(normalized)
    similarity = max(sim_original, sim_normalized)

    features = extract_features(cleaned)

    heuristic = heuristic_decision(cleaned, features, similarity)

    exact_safe = cleaned in WHITELIST or cleaned in SHORT_SAFE

    typosquat = (
        not exact_safe
        and similarity >= 0.70
        and similarity < 0.98
    )

    if model_pred == 1:
        result_type = "dga"
    elif heuristic == "dga":
        result_type = "dga"
    elif typosquat:
        result_type = "typosquat"
    elif heuristic == "suspicious":
        result_type = "suspicious"
    else:
        result_type = "legit"

    return {
        "type": result_type,
        "prob": prob,
        "similarity": similarity,
        "cleaned": cleaned,
        "normalized": normalized,
        "features": features,
        "threshold": threshold,
        "model_pred": model_pred,
        "heuristic": heuristic,
        "typosquat": typosquat,
    }


st.title("🔍 DNS DGA Tespit Sistemi")
st.markdown(
    "Domain adının **DGA**, **şüpheli**, **typosquat** veya **güvenli** olup olmadığını analiz eder."
)
st.divider()

try:
    models = load_models()

    default_threshold = float(models.get("threshold", DEFAULT_THRESHOLD))

    domain_input = st.text_input(
        "🌐 Domain adı girin:",
        placeholder="örn: google.com, r4832hf2o, fm3opg1p31gf3"
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        clicked = st.button("🔎 Analiz Et", use_container_width=True)

    with col2:
        threshold = st.number_input(
            "Eşik",
            min_value=0.01,
            max_value=0.95,
            value=default_threshold,
            step=0.01,
        )

    if clicked:
        if not domain_input.strip():
            st.warning("Lütfen bir domain girin.")
        else:
            result = predict_domain(domain_input, models, threshold)

            st.divider()

            if result["type"] == "dga":
                st.error("🚨 DGA Domaini Tespit Edildi!")
            elif result["type"] == "suspicious":
                st.warning("⚠️ Şüpheli Domain!")
            elif result["type"] == "typosquat":
                st.warning("⚠️ Typosquatting Şüphesi!")
            elif result["type"] == "invalid":
                st.warning("Geçerli bir domain girilmedi.")
            else:
                st.success("✅ Güvenli Domain")

            m1, m2, m3 = st.columns(3)

            m1.metric("DGA Olasılığı", f"%{result['prob'] * 100:.1f}")
            m2.metric("Whitelist Benzerliği", f"%{result['similarity'] * 100:.1f}")
            m3.metric("Analiz Edilen Kök", result["cleaned"])

            if result["cleaned"] != domain_input.strip().lower():
                st.info(
                    f"🧹 Domain temizlendi: **{domain_input}** → **{result['cleaned']}**"
                )

            if result["cleaned"] != result["normalized"]:
                st.info(
                    f"🔄 Leetspeak normalize edildi: "
                    f"**{result['cleaned']}** → **{result['normalized']}**"
                )

            with st.expander("📊 Detaylı Özellikler"):
                detail_df = pd.DataFrame([result["features"]]).T
                detail_df.columns = ["Değer"]
                detail_df["Değer"] = pd.to_numeric(
                    detail_df["Değer"],
                    errors="coerce"
                ).round(4)

                st.dataframe(detail_df, use_container_width=True)

                st.write("Model kararı:", result["model_pred"])
                st.write("Heuristic kararı:", result["heuristic"])
                st.write("Typosquat:", result["typosquat"])

except FileNotFoundError:
    st.error("models.pkl bulunamadı. Önce notebook dosyasını çalıştırıp modeli kaydet.")

except Exception as e:
    st.error("Uygulama çalışırken hata oluştu.")
    st.exception(e)