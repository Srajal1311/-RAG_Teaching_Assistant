
# def create_embeddings(text_list):
#     r = requests.post("http://localhost:11434/api/embed", json={
#         "model": "bge-m3",
#         "input": text_list
#     })
    
#     embedding = r.json()["embeddings"]

#     return embedding

import requests
import os
import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import numpy as np

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"


def create_embeddings(text_list, batch_size=32):
    if isinstance(text_list, str):
        text_list = [text_list]

    all_embeddings = []

    for start in range(0, len(text_list), batch_size):
        batch = text_list[start:start + batch_size]

        try:
            r = requests.post(
                OLLAMA_EMBED_URL,
                json={"model": "bge-m3", "input": batch},
                timeout=120,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not connect to Ollama: {exc}") from exc

        if not r.ok:
            try:
                response = r.json()
                error = response.get("error", r.text)
            except ValueError:
                error = r.text

            raise RuntimeError(
                f"Ollama embedding request failed "
                f"(HTTP {r.status_code}): {error}"
            )

        try:
            response = r.json()
        except ValueError as exc:
            raise RuntimeError("Ollama returned invalid JSON") from exc

        batch_embeddings = response.get("embeddings")
        if batch_embeddings is None:
            raise RuntimeError(
                f"Ollama response did not contain embeddings: {response}"
            )

        if len(batch_embeddings) != len(batch):
            raise RuntimeError(
                f"Ollama returned {len(batch_embeddings)} embeddings "
                f"for {len(batch)} texts"
            )

        all_embeddings.extend(batch_embeddings)

    return all_embeddings


# a = create_embeddings("cat sat on a mat")
jsons = os.listdir("jsons")
my_dicts=[]
chunk_id=0
for json_file in jsons:
    with open(f"jsons/{json_file}", "r") as f:
        content = json.load(f)
    print(f"Creating embeddings for {json_file}")
    embeddings = create_embeddings([c['text'] for c in content['chunks']])

    for i, chunk in enumerate(content["chunks"]):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id+=1
        my_dicts.append(chunk)
    break 


df = pd.DataFrame.from_records(my_dicts)

#Save this dataframe using joblib
joblib.dump(df, 'embeddings.joblib')

incoming_query = input("Ask a Question:")
question_embedding = create_embeddings([incoming_query])[0]

#find similarities of question embedding with other embeddings

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)
new_df = df.loc[max_indx]
print(new_df[["title", "number", "text"]])