import re

def preprocess(text, stop_words):
    text = str(text).lower().replace("’", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    words = re.findall(r"[a-z]+", text)
    return " ".join(w for w in words if w not in stop_words)
