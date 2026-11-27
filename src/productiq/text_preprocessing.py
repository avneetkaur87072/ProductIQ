import html
import json
import re
from typing import Any

import pandas as pd


def clean_text_value(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, (list, tuple)):
        return " ".join(clean_text_value(item) for item in value)

    if isinstance(value, dict):
        return " ".join(
            f"{key} {clean_text_value(item)}"
            for key, item in value.items()
        )

    if pd.isna(value):
        return ""

    text = str(value).strip()

    if text.lower() in {"", "nan", "none", "null"}:
        return ""

    try:
        parsed = json.loads(text)

        if isinstance(parsed, (list, dict)):
            return clean_text_value(parsed)
    except (json.JSONDecodeError, TypeError):
        pass

    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_product_classification_text(
    title: Any,
    description: Any,
    features: Any,
) -> str:
    fields = (title, description, features)
    cleaned_fields = (clean_text_value(field) for field in fields)
    return " ".join(field for field in cleaned_fields if field)
