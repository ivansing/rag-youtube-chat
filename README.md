# RAG YouTube Chat

A retrieval-augmented generation (RAG) system that ingests public YouTube videos, transcribes them, indexes the content in a vector database, and answers natural-language questions with grounded citations pointing back to the source video and timestamp.

This repository is a focused learning project designed to build a production-grade RAG pipeline from scratch using raw Python, PostgreSQL with the `pgvector` extension, and a Next.js chat interface. No orchestration frameworks (LangChain, LlamaIndex) are used; the goal is to understand each layer of the system independently.

---

## Architecture

The pipeline is composed of eight discrete layers, each with a single responsibility:

| Layer | Responsibility | Technology |
|-------|---------------|------------|
| 1. Ingestion | Download video audio from YouTube | `yt-dlp`, `ffmpeg` |
| 2. Transcription | Convert audio to timestamped text segments | OpenAI Whisper API |
| 3. Chunking | Split transcripts into retrieval-sized units with overlap | `tiktoken`, custom logic |
| 4. Embedding | Convert chunks to dense vectors | OpenAI `text-embedding-3-small` |
| 5. Vector Storage | Store and index vectors with metadata | Supabase + `pgvector` |
| 6. Retrieval | Return top-K chunks most similar to a query | `pgvector` cosine similarity |
| 7. Generation | Produce grounded answers from retrieved context | Anthropic Claude Haiku 4.5 |
| 8. Interface | Chat UI with streaming responses and citations | Next.js, TypeScript |

### Data Flow

```
YouTube URL
    |
    v
[yt-dlp]  -->  audio.mp3
    |
    v
[Whisper API]  -->  segments: [(start, end, text), ...]
    |
    v
[Chunker]  -->  chunks: [(text, video_id, start, end), ...]
    |
    v
[OpenAI Embeddings]  -->  vectors: [float[1536], ...]
    |
    v
[Supabase / pgvector]  <---  stores (chunk_id, vector, metadata)

User question
    |
    v
[Embed question]  -->  query_vector
    |
    v
[pgvector similarity search]  -->  top K chunks
    |
    v
[Claude Haiku 4.5 + prompt template]  -->  grounded answer + citations
    |
    v
[Next.js chat UI]  -->  user
```

---

## Project Structure

```
rag-youtube-chat/
├── README.md
├── docs/
│   ├── architecture.md        # Detailed layer-by-layer design notes
│   ├── cost-analysis.md       # API pricing breakdown and projections
│   └── learnings.md           # Session-by-session notes and retrospectives
├── src/
│   ├── ingest.py              # yt-dlp download wrapper
│   ├── transcribe.py          # Whisper API client
│   ├── chunker.py             # Token-based chunking with overlap
│   ├── embed.py               # Embedding generation and database insert
│   ├── retrieve.py            # pgvector similarity search
│   ├── generate.py            # Claude API call with grounded prompt
│   └── db.py                  # Database connection helpers
├── sql/
│   └── schema.sql             # pgvector schema with HNSW index
├── ui/                        # Next.js chat interface
├── data/                      # Gitignored: downloaded audio and transcripts
├── .env.example               # Template for required environment variables
├── .gitignore
└── requirements.txt
```

---

## Requirements

- Python 3.11 or higher
- Node.js 20 or higher (for the UI layer)
- A Supabase project with the `pgvector` extension enabled
- OpenAI API key (Whisper and embeddings)
- Anthropic API key (Claude Haiku 4.5 for generation)
- `ffmpeg` installed system-wide

---

## Setup

### 1. Clone and configure environment

```bash
git clone https://github.com/<your-username>/rag-youtube-chat.git
cd rag-youtube-chat
cp .env.example .env
```

Edit `.env` with the following keys:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_KEY=<service-role-key>
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Initialize the database schema

Open the Supabase SQL editor and execute the contents of `sql/schema.sql`. This enables the `pgvector` extension, creates the `videos` and `chunks` tables, and builds the HNSW index for vector similarity search.

### 4. Install UI dependencies

```bash
cd ui
npm install
```

---

## Usage

### Ingest a video

```bash
python src/ingest.py "https://www.youtube.com/watch?v=<video-id>"
python src/transcribe.py data/audio/<video-id>.mp3
python src/chunker.py data/transcripts/<video-id>.json
python src/embed.py
```

Each script is designed to be run independently so each layer can be inspected and validated in isolation. This is intentional: debugging RAG systems requires the ability to test each layer without the others.

### Run the chat interface

```bash
cd ui
npm run dev
```

Open `http://localhost:3000` and ask questions about the ingested content.

---

## Design Decisions

### Why raw Python over LangChain or LlamaIndex

Abstraction frameworks hide the retrieval, chunking, and prompting logic behind opaque APIs. For a learning project, understanding what each layer does is more valuable than shipping quickly. Once the fundamentals are clear, framework evaluation becomes a comparison of what each framework abstracts, rather than a dependency on magic.

### Why `pgvector` over dedicated vector databases

Three reasons: existing PostgreSQL expertise applies directly; Supabase is already part of the surrounding infrastructure; and self-contained systems where external services act as data adapters rather than hard dependencies are preferred over tools that introduce new operational surface area.

### Why Claude Haiku 4.5 for generation

Current-generation Anthropic model pricing (as of April 2026) places Haiku 4.5 at USD 1.00 per million input tokens and USD 5.00 per million output tokens, which is sufficient for grounded answer synthesis over short contexts. Upgrade to Sonnet 4.6 is warranted only if measured answer quality falls below acceptance criteria.

### Why strict grounding with explicit refusal

The prompt template forces the model to return the exact string `"I do not have enough information to answer that."` when retrieval fails. This behavior is critical for any downstream use case where hallucination is unacceptable (compliance, fraud detection, medical, legal). Building this pattern into the learning project reinforces the discipline of grounded generation by default.

---

## Cost Profile

Estimated total cost for ingesting ten 30-minute videos and running approximately 100 test queries:

| Component | Unit Rate | Estimated Cost (USD) |
|-----------|-----------|----------------------|
| Whisper transcription | 0.006 / minute | 1.80 |
| OpenAI embeddings (`text-embedding-3-small`) | 0.02 / 1M tokens | 0.01 |
| Claude Haiku 4.5 input | 1.00 / 1M tokens | 0.50 |
| Claude Haiku 4.5 output | 5.00 / 1M tokens | 0.25 |
| Supabase (free tier) | 0.00 | 0.00 |
| **Total** | | **~2.56** |

See `docs/cost-analysis.md` for the full breakdown and scaling projections.

---

## Known Limitations

- **Whisper hallucinations on silence or non-speech audio.** Segments with high `no_speech_prob` scores should be filtered before chunking. Not yet implemented.
- **No hybrid search.** Retrieval relies solely on vector similarity; keyword matches (exact product names, proper nouns) may be missed. Postgres full-text search integration is listed as a stretch goal.
- **No re-ranking layer.** The top-K results returned by `pgvector` are passed directly to the generation step. A cross-encoder re-ranker would improve relevance at the cost of additional latency.
- **No evaluation harness.** Retrieval and generation quality are assessed manually. A scripted evaluation set with expected answers is required before any production use.
- **Single-tenant schema.** No `tenant_id` column or row-level security policies. Multi-tenant extension is documented but not implemented.

---

## Roadmap

- [ ] Session 1: Ingestion and transcription pipeline
- [ ] Session 2: Chunking and schema design
- [ ] Session 3: Embedding generation and retrieval
- [ ] Session 4: Generation and chat interface
- [ ] Stretch: Hybrid search (vector + full-text)
- [ ] Stretch: Cross-encoder re-ranking
- [ ] Stretch: Prompt caching for cost reduction
- [ ] Stretch: Streaming response generation
- [ ] Stretch: Multi-tenant schema with row-level security

---

## References

- [pgvector documentation](https://github.com/pgvector/pgvector)
- [Supabase AI and vector guide](https://supabase.com/docs/guides/ai)
- [OpenAI Cookbook: Embeddings](https://cookbook.openai.com/)
- [Anthropic API documentation](https://docs.claude.com)
- [Anthropic: Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)

---

## License

MIT. See `LICENSE` for details.

---

## Author

Ivan Duarte — Full-Stack Engineer, Founder of ByteUp LLC. Building production systems with an emphasis on self-contained architecture, architectural clarity before implementation, and grounded AI integration.