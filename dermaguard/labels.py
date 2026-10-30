"""Single source of truth for the HAM10000 label space and class order."""

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

CLASS_NAMES = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

# Malignant / pre-malignant group used for Level 2 referral analysis.
HIGH_RISK = {"mel", "bcc", "akiec"}

# Accept common spellings organizers might use.
_ALIASES = {
    "akiec": "akiec", "ak": "akiec", "actinic keratoses": "akiec",
    "bcc": "bcc", "basal cell carcinoma": "bcc",
    "bkl": "bkl", "benign keratosis-like lesions": "bkl",
    "df": "df", "dermatofibroma": "df",
    "mel": "mel", "melanoma": "mel",
    "nv": "nv", "melanocytic nevi": "nv", "nevus": "nv",
    "vasc": "vasc", "vascular lesions": "vasc",
}


def normalize_label(raw) -> str:
    key = str(raw).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unknown lesion label: {raw!r}")
    return _ALIASES[key]
