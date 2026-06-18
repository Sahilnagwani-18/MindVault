# MindVault — Run Guide and Interview Deep Dive

## 1. One-line explanation

MindVault is a multi-user Retrieval-Augmented Generation (RAG) application
that lets users upload private documents and ask grounded questions about
them, with source citations, chat memory, document filtering, streaming
answers, and an automatically generated knowledge graph.

## 2. A strong 30-second interview answer

> MindVault is a full-stack document intelligence platform. A user signs in,
> uploads PDFs, Word files, text files, Markdown, or images, and then asks
> questions against their personal document collection. The backend extracts
> and semantically chunks the content, creates local MiniLM embeddings, and
> stores the chunks in Supabase with pgvector. At query time, it combines
> semantic vector search with PostgreSQL full-text search, merges both result
> lists using Reciprocal Rank Fusion, reranks the best candidates with a
> cross-encoder, and sends only that grounded context to a Groq-hosted Llama
> model. The UI streams the answer and shows citations, confidence, related
> concepts, and source chunks.

## 3. What problem does it solve?

Normal general-purpose chatbots may answer from broad training knowledge and
can hallucinate. They also do not automatically understand a user's private
notes, reports, contracts, or technical documentation.

MindVault creates a searchable, conversational knowledge base from a user's
own files. Its prompts tell the model to answer only from retrieved content
and to say that the answer is not present when evidence cannot be found.

Typical uses include:

- Students asking questions and generating revision summaries or quizzes.
- Developers searching technical documentation.
- Legal users reviewing uploaded material in a more formal response mode.
- Comparing information across multiple documents.
- Exploring relationships between concepts through a knowledge graph.

## 4. Current technology stack

### Frontend

- Next.js 14 with the App Router
- React 18 and TypeScript
- Tailwind CSS
- Axios for standard API requests
- Fetch and Server-Sent Events (SSE) for streamed answers
- Supabase JavaScript client for sign-up, sign-in, and access tokens
- React Markdown for rendering answers

### Backend

- FastAPI and Uvicorn
- LangChain for prompts, chains, message objects, and model integration
- Groq-hosted Llama models for answer generation and entity extraction
- FastEmbed with `sentence-transformers/all-MiniLM-L6-v2`
- FlashRank with `ms-marco-MiniLM-L-12-v2` for cross-encoder reranking
- PyPDF, Docx2txt, and text loaders
- FPDF2 for PDF chat exports

### Data layer

- Supabase Authentication
- Supabase PostgreSQL
- pgvector-style vector similarity through the `match_chunks` RPC
- PostgreSQL full-text search through the `keyword_search_chunks` RPC

Important: `backend/rag/retrieve.py` is an older Ollama/FAISS implementation.
The active FastAPI application imports `backend/rag/retrieve1.py`, which uses
Groq, FastEmbed, FlashRank, and Supabase.

## 5. High-level architecture

```text
Browser / Next.js
    |
    | Supabase login -> JWT access token
    | Authenticated HTTP or SSE request
    v
FastAPI backend
    |
    +-- Document ingestion
    |     loaders -> smart chunking -> MiniLM embeddings
    |     -> Supabase documents/chunks
    |
    +-- Query pipeline
    |     intent resolution
    |     -> vector search + keyword search
    |     -> Reciprocal Rank Fusion
    |     -> FlashRank reranking
    |     -> grounded Groq/Llama generation
    |
    +-- Knowledge graph
    |     LLM entity/relation extraction
    |     -> graph_nodes + graph_edges
    |
    +-- User data
          sessions, messages, sharing, and exports
          stored/read through Supabase
```

## 6. How document ingestion works

The upload request reaches `POST /upload` in `backend/app.py`.

### Step 1: Authentication

The frontend gets a Supabase access token and sends:

```text
Authorization: Bearer <access-token>
```

FastAPI asks Supabase to validate the token. The returned user ID is attached
to documents, chunks, sessions, and graph records. This isolates each user's
data at the application-query level.

### Step 2: File validation and loading

Supported input includes:

- PDF
- TXT and Markdown
- DOC/DOCX
- JPG, PNG, GIF, BMP, WebP, and TIFF

PDF, text, and Word documents use LangChain document loaders. Images are sent
to Groq's vision-capable Llama model, which transcribes text and describes
tables, charts, and diagrams.

### Step 3: Smart chunking

The chunker does more than split every fixed number of characters:

1. It combines the loaded pages.
2. It protects Markdown tables and fenced code blocks so they remain intact.
3. It detects headings and divides content into sections.
4. It embeds adjacent sentences.
5. It creates a boundary when semantic similarity drops or the chunk reaches
   its size limit.
6. It prepends the section heading to each chunk so retrieved text retains
   context.
7. It falls back to a recursive fixed-size splitter if needed.

This design improves retrieval because a chunk is more likely to represent
one coherent idea instead of an arbitrary character range.

### Step 4: Embedding and storage

`all-MiniLM-L6-v2` generates a 384-dimensional embedding for every chunk.
The backend stores batches of 50 rows in the `chunks` table. Each row includes
the content, embedding, document ID, filename, page/chunk metadata, and user
ID.

The model is held as a process-level singleton. That avoids loading the same
embedding model multiple times and is important on memory-limited hosting.

### Step 5: Background knowledge-graph generation

After ingestion, FastAPI returns the upload result without waiting for graph
generation. A background task examines up to the first ten chunks, asks an LLM
to extract entities and explicit relationships, and stores them as graph
nodes and edges.

Moving this work into a background task reduces upload latency and avoids
proxy timeouts.

## 7. How a question is answered

### Step 1: Understand the request

The query includes:

- The question
- Chat session ID
- Response mode
- Optional selected document IDs

If conversation history exists, the system can rewrite an ambiguous follow-up
such as "explain the second point" into a standalone question. It classifies
the request as:

- `answer`
- `summarize`
- `compare`
- `test`

Keyword rules handle obvious requests, while the LLM handles less obvious
ones.

### Step 2: Choose history or document retrieval

For follow-up questions containing references such as "that", "above", or
"go deeper", a router decides whether the answer can come from recent chat
history or requires a new document search.

### Step 3: Hybrid retrieval

For document retrieval, MindVault performs two searches:

1. **Semantic search:** The question is embedded and compared with stored
   chunk vectors through the `match_chunks` Supabase RPC.
2. **Keyword search:** PostgreSQL full-text search finds exact terms through
   the `keyword_search_chunks` RPC.

Semantic search handles paraphrases and similar meanings. Keyword search is
valuable for exact names, acronyms, identifiers, and rare technical terms.

### Step 4: Reciprocal Rank Fusion

The semantic and keyword result lists may use incompatible score scales.
Instead of directly averaging their scores, the project uses Reciprocal Rank
Fusion (RRF):

```text
RRF score = sum(1 / (k + rank + 1))
```

A chunk ranked highly by both retrieval methods receives a stronger combined
score. RRF is simple, robust, and does not require score calibration.

### Step 5: Cross-encoder reranking

RRF creates a candidate pool. FlashRank then evaluates each
question–passage pair jointly and reranks the pool by direct relevance. This
is more accurate than embedding similarity alone, but it is only run on the
small candidate set to keep latency manageable.

If FlashRank cannot load or fails, the pipeline gracefully falls back to the
RRF ordering.

### Step 6: Grounded answer generation

The top chunks are labelled with their filenames and inserted into a strict
prompt. The prompt instructs the model to:

- Use only retrieved context.
- Avoid outside knowledge.
- Cite the source filename.
- Explicitly say when the answer is absent.

The primary model is `llama-3.3-70b-versatile`. A
`llama-3.1-8b-instant` fallback is configured for model failures or quota
pressure.

### Step 7: Streaming and metadata

Normal answers are returned through Server-Sent Events:

- `meta`: sources, retrieved chunks, intent, and confidence
- `token`: incremental answer text
- `done`: full answer and related knowledge-graph concepts

SSE is a good fit because communication is one-directional: the server only
needs to stream generated text to the browser. It is simpler than WebSockets
for this use case.

After streaming completes, both messages are stored in the session history.

## 8. Other important features

### Response modes

- Student: concise, exam-oriented bullet points
- Legal: formal wording and ambiguity warnings
- Developer: technical and implementation-focused answers
- Default: balanced concise answers

These modes alter presentation, not the retrieved source of truth.

### Document-scoped querying

Users may select particular documents. Their IDs are passed into both
semantic and keyword retrieval so the answer is restricted to that subset.

### One-off attachments

A user can attach a file to one message without adding it permanently to the
vault. The backend extracts the attachment into temporary context, combines
it with relevant vault context, answers the question, and deletes the
temporary file.

### Session memory

Messages and named chat sessions are persisted in Supabase. Users can create,
rename, select, clear, and delete sessions. Only recent messages are sent to
the model to limit prompt growth.

### Sharing and exports

A session can receive a random public share token. The public route exposes
only that session's transcript and access can be revoked.

Sessions can also be exported as Markdown or PDF.

### Knowledge graph

The graph is not the primary retrieval store. It is a complementary discovery
feature. Nodes represent concepts, edges represent explicit relationships,
and every record is scoped by user ID. The frontend renders an interactive
force-directed graph.

### Confidence score

The displayed confidence is a retrieval heuristic, not the probability that
the final answer is correct. It blends:

- Semantic similarity
- Agreement between semantic and keyword rankings
- The number and strength of top retrieved chunks

That distinction is worth saying clearly in an interview.

## 9. How to run the project locally

### Prerequisites

Install:

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- A Groq API key
- A configured Supabase project

The Supabase project must already contain these tables:

- `documents`
- `chunks`
- `sessions`
- `chat_sessions`
- `graph_nodes`
- `graph_edges`

It must also provide these database functions:

- `match_chunks`
- `keyword_search_chunks`

The repository currently does not contain Supabase SQL migrations, so a
completely new Supabase project cannot be initialized from this repository
alone. Obtain/export the schema from the original Supabase project or add a
version-controlled migration before treating setup as reproducible.

### Backend environment variables

Create `backend/.env`:

```env
GROQ_API_KEY=your_groq_api_key
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your_supabase_service_role_key
FRONTEND_URL=http://localhost:3000
```

Never expose `SUPABASE_SERVICE_KEY` in the frontend. It bypasses normal
client-side restrictions and belongs only on the server.

### Frontend environment variables

Create `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_SUPABASE_URL=https://your-project.supabase.co
NEXT_PUBLIC_SUPABASE_ANON_KEY=your_supabase_anon_key
```

`NEXT_PUBLIC_*` values are visible in browser code. The anon key is intended
for browser use; the service-role key is not.

### Start the backend on Windows PowerShell

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
cd backend
python -m uvicorn app:app --reload --port 8000
```

Test it at:

```text
http://localhost:8000/
http://localhost:8000/docs
```

The root endpoint should return:

```json
{"status":"MindVault is running"}
```

The first backend startup or first query may be slower because FastEmbed and
FlashRank can initialize/download their model files.

### Start the frontend

Open a second PowerShell terminal at the repository root:

```powershell
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:3000
```

Create an account or sign in, upload a supported document, and ask a question.

### Basic smoke-test sequence

1. Open `http://localhost:8000/` and verify the health response.
2. Open `http://localhost:3000`.
3. Create or sign in to a Supabase account.
4. Upload a small text-based PDF or TXT file.
5. Confirm it appears in the document sidebar.
6. Ask a fact that is clearly present in the file.
7. Verify that an answer streams into the UI and cites the filename.
8. Ask something absent and verify the system refuses to invent an answer.
9. Open the knowledge graph after its background processing finishes.

## 10. Database entities to know in an interview

| Entity | Purpose |
|---|---|
| `documents` | One metadata row per uploaded user document |
| `chunks` | Searchable content, embeddings, source metadata, and user ID |
| `sessions` | Individual user/assistant messages |
| `chat_sessions` | Named conversation metadata and public share state |
| `graph_nodes` | Concepts extracted from documents |
| `graph_edges` | Directed relationships between concepts |

Every important query includes `user_id`, and retrieval can additionally
filter by `document_id`.

## 11. API endpoints to remember

| Method and path | Purpose |
|---|---|
| `GET /` | Health check |
| `POST /upload` | Validate, load, chunk, embed, and store a document |
| `POST /query` | Non-streaming RAG answer |
| `POST /query/stream` | SSE-streamed RAG answer |
| `POST /query-with-attachment` | One-message temporary attachment |
| `GET /documents` | List the authenticated user's documents |
| `GET/POST /sessions` | List or create chat sessions |
| `GET /sessions/{id}/history` | Load session messages |
| `PATCH /sessions/{id}/rename` | Rename a session |
| `DELETE /sessions/{id}` | Delete a session and its messages |
| `POST /sessions/{id}/share` | Generate a public share token |
| `DELETE /sessions/{id}/share` | Revoke public access |
| `GET /share/{token}` | Read a shared session without authentication |
| `POST /export` | Export a session as Markdown or PDF |
| `GET /graph` | Get the full user knowledge graph |
| `GET /graph/{topic}` | Get a topic-centered graph neighborhood |

## 12. Design decisions and trade-offs

### Why RAG instead of fine-tuning?

Uploaded documents change frequently. RAG can index new content immediately,
preserve source traceability, and avoid retraining a model whenever documents
change. Fine-tuning is better for teaching behavior or style, not for
reliably injecting frequently changing factual documents.

### Why local embeddings but hosted generation?

Local MiniLM embeddings are inexpensive, fast, and deterministic. The larger
hosted Llama model provides stronger generation without requiring GPU hosting.
The trade-off is dependence on Groq availability and rate limits.

### Why hybrid search?

Vector search is strong for meaning, while keyword search is strong for exact
language. Combining them handles more query types than either one alone.

### Why rerank after retrieval?

Running a cross-encoder over every database chunk would be expensive.
Retrieval cheaply narrows the collection; reranking applies the more accurate
model only to a small candidate pool.

### Why Supabase?

It combines authentication, PostgreSQL, vector support, and a convenient API.
The trade-off is tighter coupling to Supabase RPC functions and the need to
manage service-role credentials carefully.

### Why cache model and API clients?

The backend is designed for memory-constrained hosting. Recreating embedding
models, LLM clients, or Supabase clients per request creates unnecessary
memory usage and connection pools. Module-level singletons reuse those
resources.

## 13. Challenges you should be able to discuss

### Hallucination control

The system restricts the prompt to retrieved context, includes source labels,
uses deterministic generation for factual answers, and defines an explicit
"not in the documents" response. This reduces hallucination but cannot
mathematically eliminate it.

### Follow-up questions

A follow-up may not contain enough standalone meaning for retrieval. The
system resolves references using recent history, then routes to either history
or fresh document retrieval.

### Retrieval quality

The project improves retrieval in stages: semantic chunking, hybrid search,
RRF, and cross-encoder reranking. Each stage addresses a different failure
mode.

### Latency

Embedding, database retrieval, reranking, generation, and graph extraction
all add latency. The code uses batched inserts, singleton models/clients, SSE
streaming, and background graph extraction to improve perceived and actual
response time.

### Multi-user isolation

The backend validates Supabase JWTs and applies user-ID filters to records and
RPC calls. In production, this should also be reinforced with database Row
Level Security and carefully written `SECURITY DEFINER` functions.

## 14. Honest limitations and improvements

An interviewer will usually value clear engineering judgment more than a
claim that the project is perfect.

1. **Missing database migrations:** Add SQL migrations for tables, indexes,
   RLS policies, vector search, and full-text search functions.
2. **Committed evaluation credential:** `backend/eval/evaluate.py` currently
   contains a hard-coded bearer token. Revoke/rotate it immediately, remove
   it from source and Git history, and load test credentials from environment
   variables.
3. **Evaluation result is not currently reliable:** The saved run contains
   many rate-limit and backend errors and appears to query the wrong document
   collection. Do not present its aggregate score as product quality.
4. **CORS is open:** Replace `allow_origins=["*"]` with explicit development
   and production frontend origins.
5. **Local file storage:** Uploaded files are saved under `backend/data/docs`.
   On ephemeral cloud hosting, use Supabase Storage or object storage instead.
6. **No delete-document endpoint:** Add deletion of the document, chunks,
   stored file, and graph provenance.
7. **Graph extraction samples only ten chunks:** This controls cost but can
   miss concepts in long documents. Use sampling, batching, or asynchronous
   workers for broader coverage.
8. **Graph extraction model has no fallback:** Use the same fallback strategy
   as answer generation and retry transient failures.
9. **Confidence is heuristic:** Calibrate it on a labelled validation set or
   display it as "retrieval strength."
10. **Public share data is protected by token secrecy:** Add expiry,
    optional passwords, access logs, and token rotation for sensitive use.
11. **BackgroundTasks are process-local:** A production queue such as Celery,
    RQ, or a managed job service would make graph jobs durable.
12. **Rate limits:** Add exponential backoff, request throttling, caching, and
    clearer user-facing quota errors.

## 15. Security talking points

- Browser users receive only the Supabase anon key.
- The service-role key stays on the backend.
- API endpoints validate bearer tokens before reading private data.
- Records are scoped to `user_id`.
- Public sharing uses a high-entropy random token and can be revoked.
- Temporary attachments are deleted after extraction.
- Production should additionally enforce RLS, restrict CORS, sanitize
  filenames, limit upload size, scan untrusted files, and rotate leaked keys.

## 16. Testing and evaluation approach

The repository includes a RAGAS evaluation script intended to measure:

- Faithfulness
- Answer relevancy
- Context precision
- Context recall

A defensible evaluation process would:

1. Create a fixed test user and known document set.
2. Define answerable and deliberately unanswerable questions.
3. Use a fresh session per independent question to prevent history leakage.
4. Record retrieved chunks separately from generated answers.
5. Run in rate-limit-safe batches.
6. Track latency, retrieval hit rate, refusal accuracy, and generation
   metrics.
7. Compare semantic-only retrieval against hybrid + reranking as an ablation
   test.

The existing saved result should be treated as a failed/diagnostic run because
many requests hit rate limits and the expected evaluation document was not
consistently retrieved.

## 17. Common interviewer questions and concise answers

### "What exactly did the LLM do?"

The LLM classifies intent, resolves ambiguous follow-ups, generates grounded
answers, extracts text from images, and extracts graph entities and
relationships. Embedding and reranking use separate smaller models.

### "How did you reduce hallucinations?"

I retrieve a small set of relevant chunks, label them by source, enforce an
answer-only-from-context prompt, use temperature zero for factual queries,
require citations, and define an explicit refusal when evidence is absent.

### "How do you know retrieval is good?"

The system combines semantic and lexical retrieval, fuses rankings with RRF,
and reranks with a cross-encoder. I would validate it with context precision,
context recall, hit-rate-at-k, and an ablation comparison against
semantic-only retrieval.

### "Why not send the whole document to the model?"

Long documents exceed context limits, increase cost and latency, and add
irrelevant text that can distract generation. Retrieval selects only the most
relevant evidence.

### "How do follow-up questions work?"

Recent session messages are loaded. The system rewrites ambiguous references
into explicit questions and decides whether to answer from conversation
history or retrieve fresh document context.

### "What happens if vector search misses an exact term?"

PostgreSQL full-text search can still find it. RRF combines both rankings, so
exact lexical matches and semantic matches can support one another.

### "What is the difference between a bi-encoder and cross-encoder here?"

MiniLM embedding is used as a bi-encoder: questions and chunks are embedded
separately, making database search fast. FlashRank is a cross-encoder: it
examines the question and candidate passage together, which is more accurate
but too expensive for searching the entire collection.

### "How does multi-tenancy work?"

Supabase authenticates each user. The backend verifies the JWT and applies the
user ID to document, chunk, chat, and graph operations. Database RLS should
also enforce the boundary as defense in depth.

### "What would you change before production?"

I would add versioned database migrations and RLS tests, move files to object
storage, restrict CORS, use a durable job queue, add upload limits and file
sanitization, improve rate-limit handling, and add retrieval observability.

## 18. A two-minute deep-dive answer

> The system has two main pipelines: ingestion and querying. During ingestion,
> FastAPI authenticates the user, loads the uploaded PDF, Word, text, or image
> file, and runs a structure-aware chunker. The chunker protects tables and
> code, recognizes section headings, and uses adjacent sentence embeddings to
> split at semantic boundaries. Every chunk is embedded using
> all-MiniLM-L6-v2 and stored in Supabase with source metadata and the user ID.
> A background task also extracts entities and explicit relationships into a
> user-specific knowledge graph.
>
> During querying, the system first resolves ambiguous follow-ups and
> classifies the request as an answer, summary, comparison, or quiz. For a
> normal document question, it embeds the query and runs vector similarity
> search plus PostgreSQL full-text search. It combines their rankings with
> Reciprocal Rank Fusion and reranks the candidate passages using FlashRank.
> The top chunks are labelled with filenames and passed to a Groq-hosted Llama
> model with strict grounding instructions. The response streams to the
> Next.js frontend using SSE, while metadata such as sources, retrieval
> confidence, and related graph concepts is returned separately. Conversation
> messages are then persisted in Supabase.
>
> The main engineering decisions were using hybrid retrieval because semantic
> and exact-term searches solve different problems, using a cross-encoder only
> after cheap retrieval, streaming to improve perceived latency, and caching
> heavy clients and models because the backend targets memory-limited hosting.
> The main areas I would improve are reproducible database migrations,
> production-grade background jobs, tighter security configuration, and a
> clean evaluation run without rate-limit contamination.

## 19. Final interview advice

Do not memorize every sentence. Learn the two pipelines and explain the reason
for each stage:

```text
Upload:
load -> structure-aware chunk -> embed -> store -> graph in background

Question:
authenticate -> resolve intent -> hybrid retrieve -> RRF -> rerank
-> grounded generation -> stream -> persist
```

Also be precise about what is currently implemented and what you would improve.
If you adapted or extended an existing project, describe your contribution
honestly. Interviewers often probe design trade-offs, debugging decisions, and
limitations more deeply than feature lists.
