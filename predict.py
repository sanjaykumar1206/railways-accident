import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

INVALID_WORDS = {
    "hello", "hi", "hey", "thanks", "thank", "please",
    "good", "morning", "evening", "night"
}

ACCIDENT_KEYWORDS = {
    "passenger", "train", "platform", "slip", "fall",
    "stairs", "steps", "escalator", "electric", "shock",
    "hit", "struck", "crowd", "injured",
    "railway", "station", "woman", "women", "man", "child", "worker",
    "electrocution", "electrocuted", "wire", "overhead"
}

ELECTRICAL_KEYWORDS = {
    "electric", "electrical", "shock",
    "electrocution", "electrocuted",
    "current", "wire", "overhead"
}

TRAIN_KEYWORDS = {
    "train", "hit", "struck", "collision", "run", "tracks"
}

ESCALATOR_KEYWORDS = {
    "escalator", "crowd", "overcrowded", "rush", "stampede"
}

STAIRS_KEYWORDS = {
    "stairs", "steps", "staircase", "footbridge", "overbridge"
}

FALL_KEYWORDS = {
    "slip", "slipped", "fall", "fell", "fallen", "floor", "wet"
}

SYNONYM_MAP = {
    "fallen": "fall",
    "fell": "fall",
    "falling": "fall",
    "steps": "stairs",
    "affected": "injured",
    "women": "woman",
    "men": "man"
}

def preprocess(text):
    words = text.lower().split()
    tokens = []

    for w in words:
        w = "".join(ch for ch in w if ch.isalpha())
        if not w:
            continue
        if w in stop_words:
            continue
        if w in SYNONYM_MAP:
            w = SYNONYM_MAP[w]
        tokens.append(w)

    return tokens


def predict_cluster(text):
    tokens = preprocess(text)

    if not tokens:
        return {"error": "Invalid input"}

    if all(w in INVALID_WORDS for w in tokens):
        return {"error": "Input is not a valid accident description"}

    if not any(w in ACCIDENT_KEYWORDS for w in tokens):
        return {"error": "Input is not a railway accident report"}

    if any(w in ELECTRICAL_KEYWORDS for w in tokens):
        return {"cluster": "Electrical Accident", "confidence": 95.0}

    if any(w in TRAIN_KEYWORDS for w in tokens):
        return {"cluster": "Train Struck Accident", "confidence": 95.0}

    if any(w in ESCALATOR_KEYWORDS for w in tokens):
        return {"cluster": "Escalator / Crowd Accident", "confidence": 92.0}

    if any(w in FALL_KEYWORDS or w in STAIRS_KEYWORDS for w in tokens):
        return {"cluster": "Fall / Stairs Accident", "confidence": 90.0}

    return {"cluster": "Other Accident", "confidence": 75.0}