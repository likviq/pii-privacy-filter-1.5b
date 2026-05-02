import torch
from transformers import (
    AutoModelForTokenClassification, 
    AutoTokenizer, 
    pipeline,
)


class OpenAIPrivacyFilterService:

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("openai/privacy-filter")
        self.model = AutoModelForTokenClassification.from_pretrained("openai/privacy-filter", device_map="auto")

    def run_api(self, pii_text):
        classifier = pipeline(
            task="token-classification",
            model="openai/privacy-filter",
        )
        pii_reducted_text = classifier(pii_text)

        return pii_reducted_text
    
    def run_model(self, pii_text):
        inputs = self.tokenizer(pii_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        predicted_token_class_ids = outputs.logits.argmax(dim=-1)
        predicted_token_classes = [self.model.config.id2label[token_id.item()] for token_id in predicted_token_class_ids[0]]

        return predicted_token_classes
    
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
                category = label.split("-", 1)[-1]
                redacted_tokens.append(f"[{category.upper()}]")

        result = "".join(
            (" " + t.lstrip("Ġ") if t.startswith("Ġ") else t)
            for t in redacted_tokens
        ).strip()
        
        return result