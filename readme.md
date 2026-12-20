# RAG based AI Teaching Assistant

## Stack Used-

- Python
- Liabs : [pandas, numpy, sklearn, joblib, whisper, json, requests, os, subprocess, ffmpeg]
- AI Models : [OpenAI-Whisper, Ollama-llama3.2, Ollama-bge-m3]

## Videos Used-

### This entire Project is made for the first 18 videos of [Sigma Web Development Course](https://youtube.com/playlist?list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&si=Op51LtvUIdK3CZP2) launched by the YouTube Creator - [Code With Harry](https://www.youtube.com/@codewithharry)

- All the videos are not processed due to limited resources
- The same code can be used for any set of videos

## What does this Repo Contains?

- This Repo has the audio files of the 18 videos which have been used to build this RAG based AI Teaching Assistant
- The Video files are not included in this Repo, you can access them through [YouTube](https://youtube.com/playlist?list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&si=Op51LtvUIdK3CZP2)
- This Repo also contains the JSON files with the Transcription of all the 18 videos

## What does this Repo DO NOT Contains?

- You Do Not Get the Video Files
- You Do Not Get the OpenAI's Whisper
- You Do Not Get the Ollama's llama3.2
- You Do Not Get the Ollama's bge-m3

### You may install all these Liabraries, AI Models and other dependencies through internet in order to use this code

## What does this AI based Teaching Assistant actually do?

- The repository does not include a root video-to-audio script; the source audio files are stored in the _/audios_ folder.
- The _mp3_to_json.py_ script uses OpenAI's Whisper to transcribe and translate the Hindi audio files into English JSON chunks and saves them in the _/jsons_ folder.
- The _preprocess_json.py_ script reads the JSON chunks and creates embeddings with _Ollama bge-m3_, then saves the resulting DataFrame to _embeddings.joblib_. The _demo.py_ script contains similar embedding and similarity-processing code.
- Lastly, the _process_incoming.py_ script loads _embeddings.joblib_, embeds the user's query with _Ollama bge-m3_, calculates _Cosine Similarities_ using _SciKit Learn_, builds the RAG prompt in _prompt.txt_, sends it to _Ollama llama3.2_, and saves the answer in _response.txt_.

## How to use this RAG AI Teaching Assistant

1. Install Python and the required packages:

   ```bash
   pip install pandas numpy scikit-learn joblib requests openai-whisper
   ```

   FFmpeg must also be installed and available on `PATH`.

2. Install Ollama, start its service, and download the required models:

   ```bash
   ollama pull bge-m3
   ollama pull llama3.2:1b
   ```

3. Place the course audio files in the `audios/` folder. The filenames should contain an underscore, for example `12_Exercise 1 - Pure HTML Media Player.mp3`, because `mp3_to_json.py` derives the video number and title from the filename.

4. From the project directory, generate transcription JSON files:

   ```bash
   python mp3_to_json.py
   ```

   The generated files are saved in `jsons/`.

5. Create the embeddings and save the processed chunks:

   ```bash
   python preprocess_json.py
   ```

   This reads the JSON chunks, creates embeddings using Ollama's `bge-m3` model, and creates `embeddings.joblib`.

6. Run the assistant and enter a course-related question when prompted:

   ```bash
   python process_incoming.py
   ```

   The script finds the most relevant subtitle chunks, writes the generated RAG prompt to `prompt.txt`, sends it to `llama3.2:1b`, prints the answer, and saves it to `response.txt`.

## Notes

- Run the scripts from the `RAG_project` project directory so relative paths such as `audios/`, `jsons/`, and `embeddings.joblib` resolve correctly.
- Re-run `mp3_to_json.py` when source audio or transcription data changes.
- Re-run `preprocess_json.py` after changing the JSON chunks or embedding logic.
- Keep Ollama running while running `preprocess_json.py`, `demo.py`, or `process_incoming.py`.

## Thank-You

- This is working of this RAG based AI Teaching Assistant, it was fun making it. The only issue is that you must have High End GPUs for processing large chunk of files, or you can use OpenAI API or use platforms like Google Colab in order to run such programs with efficiency.
