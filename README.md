# OpenAI Privacy Filter Service

A Python service for detecting and redacting Personally Identifiable Information (PII) from text using the [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter) model — a bidirectional token classification model released by OpenAI under the Apache 2.0 license.

---

## Features

- Detects 8 PII categories: `private_person`, `private_address`, `private_email`, `private_phone`, `private_url`, `private_date`, `account_number`, `secret`
- Two inference modes: high-level `pipeline` API and low-level direct model inference
- Fast single-pass inference (no autoregressive decoding)
- Supports up to 128,000-token context — no chunking required for most documents
- Runs locally on CPU or GPU (`device_map="auto"`)

---

## Requirements

- Python 3.12
- [Poetry](https://python-poetry.org/) (dependency management)

Install dependencies:

```bash
poetry install --no-root
```

Key packages:

```toml
torch = ">=2.0"
transformers = ">=4.40"
```

---

## Project Structure

```
.
├── app/
│   └── services/
│       └── openai_privacy_filter_service.py   # Core service class
├── main.py                                     # Entry point / usage example
└── README.md
```

---

## Usage

### Run the example

```bash
poetry run python -m main
```

### Service class

```python
from app.services.openai_privacy_filter_service import OpenAIPrivacyFilterService

service = OpenAIPrivacyFilterService()
```

#### `run_api(pii_text: str)`

Uses the HuggingFace `pipeline` API. Returns only the detected PII spans with entity labels and confidence scores.

```python
result = service.run_api("My name is Sarah and I live in London")
# [{'entity': 'S-private_person', 'score': 0.9999908, 'word': 'ĠSarah', ...}]
```

#### `run_model(pii_text: str)`

Uses the model and tokenizer directly. Returns raw BIOES labels for **every** token in the input.

```python
result = service.run_model("My name is Sarah and I live in London")
# ['O', 'O', 'O', 'S-private_person', 'O', 'O', 'O', 'O', 'O']
```

---

## Understanding the Output

### BIOES Label Scheme

The model uses BIOES tagging to mark PII spans:

| Tag | Meaning | Example |
|-----|---------|---------|
| `O` | Outside — not PII | `"My"`, `"name"`, `"is"` |
| `S-<label>` | Single-token span | `"Sarah"` → `S-private_person` |
| `B-<label>` | Begin of a multi-token span | `"john"` in `"john smith"` |
| `I-<label>` | Inside a multi-token span | middle tokens |
| `E-<label>` | End of a multi-token span | `"smith"` in `"john smith"` |

### Detected PII Categories

| Category | Description |
|----------|-------------|
| `private_person` | Personal names |
| `private_address` | Physical addresses |
| `private_email` | Email addresses |
| `private_phone` | Phone numbers |
| `private_url` | Personal URLs |
| `private_date` | Dates tied to a person |
| `account_number` | Account/ID numbers |
| `secret` | Passwords, tokens, credentials |

### Why `London` is not flagged

The model intentionally preserves **public** geographic names and context that is not strongly person-linked. Only personal identifiers are redacted by design. This behaviour is documented in the model card:

> *"preserving context that is not strongly person-linked by design"*

---

## Redacting Text

The raw output of `run_model` contains labels but does not modify the original text. To produce redacted output, add a post-processing step:

```python
def redact_text(self, pii_text: str) -> str:
    inputs = self.tokenizer(pii_text, return_tensors="pt").to(self.model.device)

    with torch.no_grad():
        outputs = self.model(**inputs)

    predicted_ids = outputs.logits.argmax(dim=-1)[0]
    tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    redacted_tokens = []
    for token, label_id in zip(tokens, predicted_ids):
        label = self.model.config.id2label[label_id.item()]
        if label == "O":
            redacted_tokens.append(token)
        else:
            category = label.split("-", 1)[-1].upper()
            redacted_tokens.append(f"[{category}]")

    # Ġ prefix = leading space in the RoBERTa tokenizer
    result = "".join(
        (" " + t.lstrip("Ġ") if t.startswith("Ġ") else t)
        for t in redacted_tokens
    ).strip()

    return result
```

**Example output:**

```
Input:  "My name is Sarah and I live in London"
Output: "My name is [PRIVATE_PERSON] and I live in London"
```

---

## Performance Notes

| Mode | Cold start | Inference |
|------|-----------|-----------|
| `run_api` | ~2.8s (loads model each call) | included |
| `run_model` | loaded once in `__init__` | ~0.18s |

**Recommendation:** use `run_model` (or pass `model=self.model, tokenizer=self.tokenizer` to `pipeline`) to avoid reloading weights on every call.

---

## Long Document Handling

The model supports a **128,000-token context window** and processes all tokens in a single forward pass — no chunking needed for typical documents.

> **Note:** The model uses banded attention with a window of 257 tokens, so cross-document contextual links across very distant spans may be limited. For documents exceeding 128K tokens, chunk with ~256-token overlap at boundaries:

```python
def chunk_text_with_overlap(text, tokenizer, max_tokens=120_000, overlap=256):
    tokens = tokenizer.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(tokens[start:end])
        start = end - overlap
    return [tokenizer.decode(c) for c in chunks]
```

---

## Limitations

- Primarily trained on English text; performance may drop on other languages
- Does not dynamically support custom label policies without fine-tuning
- May miss uncommon names, regional naming conventions, or novel credential formats
- Not a compliance or anonymization guarantee — use as one layer in a broader privacy-by-design approach

---

## License

This service is built on top of [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter), released under the [Apache 2.0 License](https://huggingface.co/openai/privacy-filter/blob/main/LICENSE).
