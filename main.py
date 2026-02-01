import asyncio
import json
import math
import random
import sys
from pathlib import Path

import chz
import pandas as pd
import tinker
from PIL import Image

from tinker_cookbook.renderers import (
    Message,
    ImagePart,
    TextPart,
    get_renderer,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.image_processing_utils import get_image_processor
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder
from tinker_cookbook.supervised import train
from tinker_cookbook import cli_utils

MODEL_NAME = "Qwen/Qwen3-VL-30B-A3B-Instruct"
RENDERER_NAME = "qwen3_vl_instruct"
LABELS_PATH = "labels.xlsx"
IMAGES_DIR = "images"
MAX_LENGTH = 8192
BATCH_SIZE = 4


# ============================================================================
# Helper Functions
# ============================================================================
def safe_str(value) -> str | None:
    """Safely convert a value to string, returning None for NaN/None/empty."""
    if value is None:
        return None
    if pd.isna(value):
        return None
    s = str(value).strip()
    return s if s else None


def safe_int(value) -> int | None:
    """Safely convert a value to int, returning None for NaN/None/invalid."""
    if value is None:
        return None
    if pd.isna(value):
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def format_prescription(record: dict) -> str:
    """Format prescription into a structured JSON output with null for missing fields."""
    gender_raw = safe_str(record.get("gender"))
    if gender_raw and gender_raw.lower() == "m":
        gender_full = "Male"
    elif gender_raw and gender_raw.lower() == "f":
        gender_full = "Female"
    else:
        gender_full = None

    age = safe_int(record.get("age"))

    medications = []
    for med in record.get("medications", []):
        medications.append({
            "drug_name": safe_str(med.get("drug_name")),
            "dosage": safe_str(med.get("dosage")),
            "sig": safe_str(med.get("sig"))
        })

    output = {
        "patient": {
            "gender": gender_full,
            "age": age
        },
        "medications": medications
    }

    return json.dumps(output, indent=2)


def load_and_group_data(labels_path: str) -> list[dict]:
    """Load Excel labels and group by filename."""
    df = pd.read_excel(labels_path)
    
    grouped = []
    for filename, group in df.groupby("filename"):
        grouped.append({
            "filename": filename,
            "gender": group["gender"].iloc[0],
            "age": group["age"].iloc[0],
            "medications": group[["drug_name", "dosage", "sig"]].to_dict("records")
        })
    
    return grouped


# ============================================================================
# Custom Dataset for Prescriptions
# ============================================================================
class PrescriptionDataset(SupervisedDataset):
    """Dataset for prescription image transcription."""

    def __init__(
        self,
        records: list[dict],
        model_name: str,
        renderer_name: str,
        images_dir: str,
        batch_size: int,
        max_length: int,
    ):
        self.records = records
        self.images_dir = Path(images_dir)
        self.batch_size = batch_size
        self.max_length = max_length

        # Setup renderer
        self.tokenizer = get_tokenizer(model_name)
        self.image_processor = get_image_processor(model_name)
        self.renderer = get_renderer(
            name=renderer_name,
            tokenizer=self.tokenizer,
            image_processor=self.image_processor,
        )

        # Shuffled indices for training
        self.shuffled_indices = list(range(len(self.records)))

    def set_epoch(self, seed: int = 0):
        """Shuffle the dataset for a new epoch."""
        rng = random.Random(seed)
        self.shuffled_indices = list(range(len(self.records)))
        rng.shuffle(self.shuffled_indices)

    def __len__(self) -> int:
        """Number of batches in the dataset."""
        return math.ceil(len(self.records) / self.batch_size)

    def _build_datum(self, record: dict) -> tinker.Datum:
        """Build a training datum from a prescription record."""
        image_path = self.images_dir / record["filename"]
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        pil_image = Image.open(image_path)
        
        # Convert to RGB for consistency (handles RGBA, L, P modes)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        transcription = format_prescription(record)

        messages = [
            Message(
                role="user",
                content=[
                    ImagePart(type="image", image=pil_image),
                    TextPart(
                        type="text",
                        text="Extract the patient demographics and all medications from this prescription. Return the result as JSON."
                    ),
                ]
            ),
            Message(
                role="assistant",
                content=[
                    TextPart(type="text", text=transcription),
                ]
            ),
        ]

        model_input, weights = self.renderer.build_supervised_example(messages)
        return datum_from_model_input_weights(model_input, weights, max_length=self.max_length)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        """Get a batch of training examples."""
        start_idx = index * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self.records))

        batch = []
        for i in range(start_idx, end_idx):
            record_idx = self.shuffled_indices[i]
            datum = self._build_datum(self.records[record_idx])
            batch.append(datum)

        return batch


# ============================================================================
# Dataset Builder
# ============================================================================
@chz.chz
class PrescriptionDatasetBuilder(SupervisedDatasetBuilder):
    """Builder for prescription dataset."""

    labels_path: str = LABELS_PATH
    images_dir: str = IMAGES_DIR
    model_name: str = MODEL_NAME
    renderer_name: str = RENDERER_NAME
    batch_size: int = BATCH_SIZE
    max_length: int = MAX_LENGTH

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        """Build and return the training dataset."""
        records = load_and_group_data(self.labels_path)
        print(f"Loaded {len(records)} prescription images")
        
        # Validate all images exist before training
        images_dir = Path(self.images_dir)
        missing = []
        for record in records:
            img_path = images_dir / record["filename"]
            if not img_path.exists():
                missing.append(record["filename"])
        
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} image files:\n" + "\n".join(missing[:10])
                + (f"\n... and {len(missing) - 10} more" if len(missing) > 10 else "")
            )

        dataset = PrescriptionDataset(
            records=records,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            images_dir=self.images_dir,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )

        # No separate test dataset for now
        return dataset, None


# ============================================================================
# Training Configuration
# ============================================================================
def build_config_blueprint() -> chz.Blueprint[train.Config]:
    """Build the training configuration blueprint."""
    dataset_builder = PrescriptionDatasetBuilder()

    return chz.Blueprint(train.Config).apply({
        # Paths
        "log_path": "./prescription_model",
        "model_name": MODEL_NAME,

        # Dataset
        "dataset_builder": dataset_builder,

        # Training hyperparameters
        "learning_rate": 2e-4,
        "lr_schedule": "cosine",
        "num_epochs": 3,

        # Model
        "lora_rank": 32,

        # Checkpointing
        "save_every": 20,
        "eval_every": 10,
    })


def main(config: train.Config):
    """Run the training."""
    # Check if log directory exists
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="ask")

    print("Training configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  LR schedule: {config.lr_schedule}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  LoRA rank: {config.lora_rank}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Save every: {config.save_every} steps")
    print()

    # Run training
    asyncio.run(train.main(config))
    print("Training complete!")


if __name__ == "__main__":
    blueprint = build_config_blueprint()
    # Allow command-line overrides (e.g., python main.py learning_rate=1e-4)
    blueprint.make_from_argv(sys.argv[1:])
    config = blueprint.make()
    main(config)
