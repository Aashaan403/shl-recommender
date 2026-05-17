import json
import re
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load the catalog from the JSON file
with open("shl_product_catalog.json", "rb") as f:
    raw_bytes = f.read()

# Decode and strip all problematic characters
content = raw_bytes.decode("utf-8", errors="ignore")
content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', content)
catalog = json.loads(content, strict=False)
# Remove any items that don't have a name or link
catalog = [item for item in catalog if item.get("name") and item.get("link")]

print(f"Loaded {len(catalog)} assessments")

# Load the embedding model
# This is a small, fast model that converts text into vectors
model = SentenceTransformer("all-MiniLM-L6-v2")

# Build a text string for each assessment
# We combine the most useful fields so the search captures everything
texts = []
for item in catalog:
    keys = ", ".join(item.get("keys") or [])
    levels = ", ".join(item.get("job_levels") or [])
    text = (
        f"{item['name']}. "
        f"{item.get('description', '')}. "
        f"Test type: {keys}. "
        f"Job levels: {levels}. "
        f"Duration: {item.get('duration', '')}. "
        f"Remote: {item.get('remote', '')}."
    )
    texts.append(text)

print("Embedding assessments... this may take a minute")
embeddings = model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# Normalize so we can use cosine similarity
faiss.normalize_L2(embeddings)

# Build the FAISS index and add the embeddings
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# Save the index to disk
faiss.write_index(index, "catalog.faiss")

# Save the catalog list to disk so we can look up details later
with open("catalog_meta.pkl", "wb") as f:
    pickle.dump(catalog, f)

print("Done! catalog.faiss and catalog_meta.pkl have been saved.")