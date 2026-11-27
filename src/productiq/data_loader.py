
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import datasets
from datasets import load_dataset
import gzip
import random
import requests


# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = (
    "https://mcauleylab.ucsd.edu/"
    "public_datasets/data/amazon_2023/raw/"
)

CATEGORIES = [
    "All_Beauty",
    "Arts_Crafts_and_Sewing",
    "Cell_Phones_and_Accessories",
    "Electronics",
    "Musical_Instruments",
    "Toys_and_Games"
]

SAMPLE_SIZE = 5000
SHUFFLE_BUFFER = 10000
RANDOM_SEED = 42

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

PRODUCT_OUTPUT = RAW_DATA_DIR / "products_sample.csv"
REVIEW_OUTPUT = RAW_DATA_DIR / "reviews_sample.csv"
MANIFEST_OUTPUT = RAW_DATA_DIR / "dataset_manifest.json"


# ==========================================
# SELECT USEFUL COLUMNS
# ==========================================

PRODUCT_COLUMNS = [
    "main_category",
    "title",
    "average_rating",
    "rating_number",
    "features",
    "description",
    "price",
    "store",
    "categories",
    "details",
    "parent_asin"
]

REVIEW_COLUMNS = [
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "user_id",
    "timestamp",
    "helpful_vote",
    "verified_purchase"
]


# ==========================================
# LOAD REMOTE JSONL DATA
# ==========================================

def load_jsonl_stream(url):

    return load_dataset(
        "json",
        data_files={"train": url},
        split="train",
        streaming=True
    )


# ==========================================
# SAMPLE RECORDS
# ==========================================


def sample_records(url):

    rng = random.Random(RANDOM_SEED)

    buffer = []
    sampled_records = []

    print("Opening dataset file...")

    try:

        with requests.get(
            url,
            stream=True,
            timeout=(30, 180)
        ) as response:

            response.raise_for_status()

            # Prevent automatic decompression.
            response.raw.decode_content = False

            # Read the compressed JSONL file.
            with gzip.GzipFile(
                fileobj=response.raw,
                mode="rb"
            ) as gz_file:

                for line in gz_file:

                    if not line.strip():
                        continue

                    record = json.loads(line)

                    # Initially fill the shuffle buffer.
                    if len(buffer) < SHUFFLE_BUFFER:

                        buffer.append(record)
                        continue

                    # Randomly select one buffered record.
                    random_index = rng.randrange(
                        len(buffer)
                    )

                    sampled_records.append(
                        buffer[random_index]
                    )

                    # Replace the selected record.
                    buffer[random_index] = record

                    # Stop after collecting the target.
                    if len(sampled_records) >= SAMPLE_SIZE:
                        break

        # Handle files with fewer records than
        # the buffer plus requested sample size.
        if len(sampled_records) < SAMPLE_SIZE:

            rng.shuffle(buffer)

            remaining = (
                SAMPLE_SIZE - len(sampled_records)
            )

            sampled_records.extend(
                buffer[:remaining]
            )

    except requests.RequestException as error:

        raise RuntimeError(
            f"Unable to download dataset: {url}\n{error}"
        ) from error

    print(
        "Records sampled:",
        len(sampled_records)
    )

    return sampled_records



# ==========================================
# PREPARE DATAFRAME
# ==========================================

def make_csv_safe(value):

    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False
        )

    if value is None:
        return ""

    return value


def prepare_dataframe(records, columns, category):

    df = pd.DataFrame(records)

    # Ensure all required columns exist.
    for column in columns:

        if column not in df.columns:
            df[column] = None

    # Keep only selected columns.
    df = df[columns].copy()

    # Store original dataset category.
    df["dataset_category"] = category

    # Convert nested values into JSON strings.
    for column in df.columns:

        df[column] = df[column].map(
            make_csv_safe
        )

    return df


# ==========================================
# SAVE DATAFRAME
# ==========================================

def save_dataframe(df, output_path):

    if df.empty:
        return

    df.to_csv(
        output_path,
        mode="a",
        header=not output_path.exists(),
        index=False,
        encoding="utf-8"
    )


# ==========================================
# MAIN DATA COLLECTION FUNCTION
# ==========================================

def collect_dataset():

    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove previous output files so that
    # running the script again starts fresh.
    for file_path in [
        PRODUCT_OUTPUT,
        REVIEW_OUTPUT,
        MANIFEST_OUTPUT
    ]:

        if file_path.exists():
            file_path.unlink()

    print("Datasets version:", datasets.__version__)

    print("\nStarting ProductIQ data collection...")
    print("Categories:", len(CATEGORIES))
    print("Target per category:", SAMPLE_SIZE)

    category_counts = {}

    total_products = 0
    total_reviews = 0

    # Process each category.
    for index, category in enumerate(
        CATEGORIES, start=1
    ):

        print("\n" + "=" * 55)
        print(
            f"Processing category {index}/{len(CATEGORIES)}:"
        )
        print(category)
        print("=" * 55)

        # ----------------------------------
        # PRODUCT METADATA
        # ----------------------------------

        product_url = (
            BASE_URL
            + "meta_categories/meta_"
            + category
            + ".jsonl.gz"
        )

        print("\nCollecting product metadata...")

        product_records = sample_records(
            product_url
        )

        if not product_records:
            raise RuntimeError(
                f"No product records found for {category}"
            )

        product_df = prepare_dataframe(
            product_records,
            PRODUCT_COLUMNS,
            category
        )

        save_dataframe(
            product_df,
            PRODUCT_OUTPUT
        )

        product_count = len(product_df)

        total_products += product_count

        print(
            "Products collected:",
            product_count
        )

        # ----------------------------------
        # CUSTOMER REVIEWS
        # ----------------------------------

        review_url = (
            BASE_URL
            + "review_categories/"
            + category
            + ".jsonl.gz"
        )

        print("\nCollecting customer reviews...")

        review_records = sample_records(
            review_url
        )

        if not review_records:
            raise RuntimeError(
                f"No review records found for {category}"
            )

        review_df = prepare_dataframe(
            review_records,
            REVIEW_COLUMNS,
            category
        )

        save_dataframe(
            review_df,
            REVIEW_OUTPUT
        )

        review_count = len(review_df)

        total_reviews += review_count

        print(
            "Reviews collected:",
            review_count
        )

        # Store actual counts.
        category_counts[category] = {
            "products": product_count,
            "reviews": review_count
        }

    # ======================================
    # SAVE DATASET MANIFEST
    # ======================================

    manifest = {

        "project": "ProductIQ",

        "dataset": "Amazon Reviews 2023",

        "source": (
            "https://amazon-reviews-2023.github.io/"
        ),

        "categories": CATEGORIES,

        "sample_size_per_category": SAMPLE_SIZE,

        "shuffle_buffer": SHUFFLE_BUFFER,

        "random_seed": RANDOM_SEED,

        "category_counts": category_counts,

        "total_products": total_products,

        "total_reviews": total_reviews,

        "collected_at_utc": (
            datetime.now(timezone.utc).isoformat()
        )
    }

    with open(
        MANIFEST_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 55)
    print("PRODUCTIQ DATA COLLECTION COMPLETED")
    print("=" * 55)

    print("Total products:", total_products)
    print("Total reviews:", total_reviews)

    print("\nSaved files:")

    print(PRODUCT_OUTPUT)
    print(REVIEW_OUTPUT)
    print(MANIFEST_OUTPUT)


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    collect_dataset()
