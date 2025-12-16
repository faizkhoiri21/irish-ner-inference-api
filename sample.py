from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import pandas as pd

MODEL_ID = "tlabdev/ner-irish-roberta-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)

ner_pipe = pipeline(
    "token-classification",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

results = ner_pipe("Gubernur Jawa Barat meresmikan proyek senilai Rp 10 miliar.")
print(pd.DataFrame(results))