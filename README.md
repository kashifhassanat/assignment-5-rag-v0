## Assignment 5: RAG v0

For this assignment I used short notes about the Wrist.Hive gift shop. The command-line entry point is `ask.py`.

## Documents

I kept the notes in [`documents/`](documents). There are 11 Markdown files covering gift boxes, baby baskets, wedding gifts, packaging, budgets, delivery, ordering, and personalization.

## Chunking

`rag.py` loads Markdown files from `documents/`. It uses 800-character chunks with 150 characters of overlap. This keeps enough context for an answer and keeps part of each fact in the next chunk.

## Search

The embedding model is `all-MiniLM-L6-v2`. Vectors are normalized and saved in `.rag/index.json`. Search uses cosine similarity and returns the top five chunks. If the model is unavailable, the code uses its TF-IDF fallback.

## Answer

The output is JSON with `answer` and `citations`. Each citation has a source file and chunk ID. An unsupported question returns `I don't know based on the documents.`

## Run

Open PowerShell and run these commands from the project folder:

```powershell
cd "path\to\assignment-5-rag-v0"
uv run ask.py "How do I build a gift box?"
```

`uv run` installs the packages and creates the virtual environment on the first run. If PowerShell says that `uv` is not recognized, install uv first, reopen PowerShell, and run the command again.

The first run creates `.rag/index.json`. Later runs reuse the saved vectors. If `GEMINI_API_KEY` is available, the top five retrieved chunks can be sent to Gemini for structured answering. Without a key, the local evidence-based answerer is used.

## Examples

I used five test questions in [`examples.md`](examples.md), including one question the documents cannot answer.
