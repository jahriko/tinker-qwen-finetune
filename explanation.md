```
┌─────────────────────┐          ┌─────────────────────────────────────┐
│  [Prescription      │          │  {                                  │
│   Image]            │  ──AI──► │    "patient": {"gender": "Male",    │
│                     │   learns │                "age": 43},          │
│  Age: 43, Sex: M    │   from   │    "medications": [...]             │
│  1. Aspirin 100mg   │   your   │  }                                  │
│  2. ...             │   data   │                                     │
└─────────────────────┘          └─────────────────────────────────────┘
```

---

### 1. Configuration
```python
MODEL_NAME = "Qwen/Qwen3-VL-30B-A3B-Instruct"  # The AI model (can see images)
LABELS_PATH = "labels.xlsx"                     # Your Excel file with answers
IMAGES_DIR = "images"                           # Folder with prescription images
BATCH_SIZE = 4                                  # Process 4 images at a time
```

**What it does:** Sets up the basic settings.

---

### 2. Helper Functions

#### `safe_str()` and `safe_int()` (Lines 37-56)
Handle missing/empty data in your Excel file. If a cell is empty, return `null` instead of crashing.

#### `format_prescription()`
Converts your Excel data into the JSON format the model should output:

```
Excel row:                          Becomes:
┌──────────┬───────┬────┐           {
│ gender:m │ age:43│... │  ────►      "patient": {"gender": "Male", "age": 43},
└──────────┴───────┴────┘             "medications": [...]
                                    }
```

#### `load_and_group_data()` (Lines 90-103)
Reads your Excel and groups medications by image:

```
Excel:                               Grouped:
┌──────────┬──────────┬─────┐       img1.png → {age: 43, gender: m, meds: [
│ img1.png │ aspirin  │ ... │         {drug: aspirin, ...},
│ img1.png │ ibuprofen│ ... │         {drug: ibuprofen, ...}
│ img2.jpg │ vitamin  │ ... │       ]}
└──────────┴──────────┴─────┘       img2.jpg → {age: 44, gender: f, meds: [...]}
```

---

### 3. PrescriptionDataset Class

This is **the heart of the data preparation**. It creates training examples.

#### `__init__()` (Lines 112-136)
Sets up the tools needed to process images and text.

#### `_build_datum()` (Lines 148-183)
**The most important function.** For each image, it creates a training example:

```
INPUT (what model sees):
┌──────────────────────────────────────────────────────────────────┐
│ User: [IMAGE] Extract the patient demographics... Return as JSON │
└──────────────────────────────────────────────────────────────────┘

OUTPUT (what model should learn to generate):
┌──────────────────────────────────────────────────────────────────┐
│ Assistant: {"patient": {"gender": "Male", "age": 43}, ...}       │
└──────────────────────────────────────────────────────────────────┘
```

The model learns: "When I see THIS image + THIS question → produce THIS answer"

#### `get_batch()` (Lines 185-196)
Groups examples into batches of 4 for efficient training.

---

### 4. PrescriptionDatasetBuilder

A wrapper that:
1. Loads your Excel data
2. Checks all images exist (fails early if missing)
3. Creates the dataset

---

### 5. Training Configuration

```python
"learning_rate": 2e-4,    # How fast to learn (0.0002)
"lr_schedule": "cosine",  # Slow down learning over time
"num_epochs": 3,          # Go through all images 3 times
"lora_rank": 32,          # How much to modify the model
"save_every": 20,         # Save progress every 20 steps
```

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           YOUR DATA                                      │
│  ┌─────────────┐    ┌──────────────────────────────────────────────┐    │
│  │ images/     │    │ labels.xlsx                                  │    │
│  │  img1.png   │    │ filename | drug_name | dosage | sig | age    │    │
│  │  img2.jpg   │    │ img1.png | aspirin   | 100mg  | ... | 43     │    │
│  │  ...        │    │ img1.png | ibuprofen | 200mg  | ... | 43     │    │
│  └─────────────┘    └──────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    load_and_group_data()                                 │
│         Groups Excel rows by image filename                              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    PrescriptionDataset                                   │
│                                                                          │
│  For each image, creates:                                               │
│    INPUT:  [Image] + "Extract patient demographics..."                  │
│    OUTPUT: {"patient": {...}, "medications": [...]}                     │
│                                                                          │
│  Groups into batches of 4                                               │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         TRAINING LOOP                                    │
│                                                                          │
│  Epoch 1: Show all ~100 images, model learns                            │
│  Epoch 2: Show all ~100 images again, model improves                    │
│  Epoch 3: Show all ~100 images again, model refines                     │
│                                                                          │
│  Learning rate decreases over time (cosine schedule)                    │
│  Saves checkpoints every 20 steps                                       │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      ./prescription_model/                               │
│              (Saved model that can read prescriptions)                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

| Term | Meaning |
|------|---------|
| **Epoch** | One complete pass through all your training images |
| **Batch** | A group of 4 images processed together |
| **Learning rate** | How big of adjustments the model makes |
| **LoRA** | A technique to fine-tune large models efficiently |
| **Datum** | One training example (image + expected output) |
| **Renderer** | Converts messages into tokens the model understands |

---