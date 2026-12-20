import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import requests
import os
import json
import numpy as np
import joblib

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


def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model" : "llama3.2:1b",
        "prompt" : prompt,
        "stream" : False
    })
    r.raise_for_status()
    return r.json()

df = joblib.load('embeddings.joblib')




incoming_query = input("Ask a Question:")
question_embedding = create_embeddings([incoming_query])[0]

#find similarities of question embedding with other embeddings

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
#print(max_indx)
new_df = df.loc[max_indx]
#print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching web development using Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[['title', 'number', 'start', 'end', 'text']].to_json()}
------------------------------------------------------------------
"{incoming_query}"
User asked this question related to the video chunks, you have to answer where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. In your response provide a human language answer, you can use technical words but provide a human answer, if possible include the video number instead of video chunk. If user asks unrelated question, tell him that you can only answer questions related to the course. 
After providing the response, do not ask follow up questions.
'''

# for index, item in new_df.iterrows():
#     print(index, item['title'], item['number'], item['text'], item['start'], item['end'])
with open("prompt.txt","w") as f:
    f.write(prompt)

ans = inference(prompt)
print(ans['response'])
with open("response.txt", "w") as f:
    f.write(f"{ans['response']}")    