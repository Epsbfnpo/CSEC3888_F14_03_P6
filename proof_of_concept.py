import json
import re
from sentence_transformers import SentenceTransformer
import numpy as np


# loads the test corpus
def load_corpus(path):
    documents = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            documents.append(document)

    return documents

# append to a list
def extract_paragraphs(document):
    pattern = r"(?m)^(\d+)\.\s*(.+)$"

    matches = re.findall(pattern, document["text"])

    paragraphs = []

    for number, text in matches:
        paragraphs.append({
            "version_id": document["version_id"],
            "citation": document["citation"],
            "date": document["date"],
            "url": document["url"],
            "paragraph_number": int(number),
            "text": text
        })

    return paragraphs


documents = load_corpus("test_corpus.jsonl")

paragraphs = []

for document in documents:
    paragraphs.extend(extract_paragraphs(document))

print(f"Loaded {len(documents)} cases")
print(f"Extracted {len(paragraphs)} paragraphs")

# print(paragraphs)


# load the embeddings model and embed the corpus
model = SentenceTransformer("BAAI/bge-base-en-v1.5")
paragraph_texts = [
    paragraph["text"]
    for paragraph in paragraphs
]

embeddings = model.encode(
    paragraph_texts,
    normalize_embeddings=True
)

# print(embeddings.shape)



# test the sample queries
while True:
    query = input("\nSearch (or type 'exit'): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:3]

    print("\nTop matches:")

    for index in top_indices:
        paragraph = paragraphs[index]

        print(f"\nScore: {scores[index]:.3f}")
        print(f"{paragraph['citation']} [{paragraph['paragraph_number']}]")
        print(paragraph["text"])