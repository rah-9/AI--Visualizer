import spacy
from typing import List

# Setup spaCy for sentence tokenizer
# We gracefully auto-download the model programmatically if missing
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def segment_text(text: str) -> List[str]:
    """
    Splits a dense narrative text block into logical semantic sentences representing scenes
    """
    doc = nlp(text)
    # Filter out empty or extremely short sentence fragments 
    # to avoid rendering blank or uninformative scenes
    sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 5]
    return sentences
