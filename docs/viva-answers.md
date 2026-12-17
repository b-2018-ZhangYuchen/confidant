# Viva answers, question by question

The viva asks for more than *what* a component does: what it does **inside**, how it is
wired in, and **why** it was chosen over the alternatives. Each answer below follows that
order. File references are to `src/confidant/` unless they say otherwise. The short
versions for the demo are in [`demo-viva.md`](demo-viva.md).

One sentence to keep coming back to: **the model only proposes; code decides what the
user sees.**

---

## A. System architecture and internal workflow

### A1. The complete architecture and the role of each component

Confidant reads a dating-app chat and gives an evidence-grounded second opinion. The
GenAI core is the **red-flag check**: name concerning behaviour in 11 categories at three
tiers (watch, concern, danger), quoting the chat as evidence. Diagram:
[`docs/architecture.svg`](architecture.svg).

| Layer | Component | Role |
|---|---|---|
| Interfaces | `cli.py`, `api.py` (FastAPI), `web/` (HTML/JS) | Three front doors to the same functions |
| Ingest | `ingest/transcript.py`, `ingest/exports.py` | Turn a pasted transcript, WhatsApp or iMessage export into one `Conversation` object |
| Privacy | `redaction.py` | Replace names, phones, emails, addresses, links, handles with placeholders before any model |
| Prompting | `prompts/flags.py`, `lab/prompts.py` | Build the system and user messages |
| Retrieval | `lab/rag.py`, `lab/guidance.py` | Pick the relevant pattern cards (or guidance passages) for this chat |
| Backends | `analysis/flags.py: ClaudeBackend`, `lab/backend.py: MlxBackend`, `local.py` | Run a model; return a raw `FlagScan` |
| Enforcement | `analysis/flags.py: ground_flags`, `safety.py: escalate`, `resources.py` | Verify quotes, apply the danger floor, add the fixed safety notice and helplines |
| Storage | `store.py` (SQLite) | People and conversations, saved locally |
| Other features | `analysis/personality.py`, `agent.py`, `contact.py`, `nudge.py` | Personality read, a tool-using Q&A agent, "who to write to" |
| Lab (offline) | `lab/data.py`, `train.py`, `evaluate.py`, `external.py`, `recheck.py` | Made the fine-tuned model and measured everything |

### A2. Information flow from input to final response

Following one red-flag check (`analysis/flags.py:392 analyze_flags`):

1. **Input.** The user pastes or uploads a chat. The web page sends JSON to
   `POST /api/flags`; the CLI reads a file.
2. **Parse.** `parse_transcript` / `read_export` produce a pydantic `Conversation`:
   owner name, match name, and a list of `Message(role, text, timestamp)`. Media and
   deleted messages are dropped and counted.
3. **Redact.** `redact(conversation)` returns a redacted copy plus a `Redaction` map
   (`Casey → [MATCH]`, `555-0134 → [PHONE_1]`). The same detail always gets the same
   placeholder.
4. **Scan.** `backend.scan(redacted)` builds the prompt, calls the model, and returns a
   `FlagScan` (flags with category, severity, evidence quotes, a summary, a confidence).
5. **Ground.** `ground_flags(scan, redacted)` checks each quote against the *redacted*
   transcript (exactly what the model saw), drops quotes that are not there, drops flags
   left with no quotes, and raises danger categories to the danger tier.
6. **Escalate.** If any danger flag survives, `escalate()` attaches a fixed, pre-written
   safety notice and region helplines.
7. **Restore.** `Redaction.restore()` puts the real names back into the finished report.
8. **Output.** The CLI prints `to_text()`, the API returns JSON, the page renders it with
   the notice first.

Data types along the way: text → `Conversation` → redacted `Conversation` → chat
messages → model text → `FlagScan` → `FlagReport` → restored `FlagReport` → text/JSON.

### A3. Main modules, functions, classes, files

| File:line | What it is |
|---|---|
| `analysis/flags.py:305` `FlagBackend` | A `Protocol` with one method, `scan()`: the only boundary between Confidant and any model |
| `analysis/flags.py:326` `ClaudeBackend` | Cloud backend: one structured call to Claude |
| `analysis/flags.py:392` `analyze_flags` | The pipeline: redact → scan → ground → restore |
| `analysis/flags.py:237` `quote_appears_in` | The verbatim-quote check |
| `analysis/flags.py:264` `ground_flags` | Drop unverifiable flags, apply the danger floor |
| `lab/backend.py:178` `LocalModel` | Loads an MLX model + adapter, generates text |
| `lab/backend.py:242` `MlxBackend` | Local backend: prompt → `LocalModel` → `parse_scan` → `split_stitched` |
| `lab/backend.py:145` `parse_scan` | Pull a JSON object out of free model text and validate it |
| `lab/backend.py:79` `split_stitched` | Quote repair |
| `local.py:97` `_build` | The shipped local configuration |
| `lab/rag.py:103` `CardIndex` | Pattern-card retrieval (BM25 or embeddings) |
| `client.py:209` `structured_call` | Every Claude request: streaming, caching, schema, refusals, tool loop |
| `redaction.py` `redact`, `Redaction.restore` | Privacy |
| `safety.py` `escalate`, `Escalation` | Fixed safety notice |
| `models.py` `Conversation`, `Message` | Core data types |

### A4. What I implemented vs. what libraries provide

**Libraries, and what each one actually does here:**
- **MLX / mlx-lm** (Apple): tensor maths on the M3 GPU, the Qwen transformer
  implementation, 4-bit weight loading, LoRA layers, the training loop (`mlx_lm lora`),
  and token-by-token generation (`stream_generate`).
- **Anthropic SDK**: the HTTP client, streaming events, and parsing the response into
  my pydantic schema.
- **pydantic**: schema definition and validation of every model answer.
- **FastAPI + uvicorn**: HTTP routing and the server.
- **mlx-embeddings**: running MiniLM / BGE-small sentence encoders.
- **SQLite** (Python stdlib): storage.

**Mine:** everything domain-specific. Parsers for three chat formats, redaction, the
prompts, the BM25 implementation (`lab/rag.py:_BM25`, about 30 lines), quote grounding
and normalization, quote repair, the danger floor and safety notices, the regional
helpline table, the tool-using agent's tools and guarantees, the synthetic-data
generator and its validation, the training configs, the whole evaluation harness
(metrics, gold set, outside-data loaders, reproduce/rescore), the danger re-check, the
web UI and API security, and 888 tests.

### A5. How the components connect and communicate

- **Inside the process:** plain Python function calls passing pydantic objects. No
  message queue, no microservices: one user, one laptop.
- **One interface for every model:** `FlagBackend.scan(conversation) -> FlagScan`.
  Claude, the local MLX model, and the test `FakeBackend` all implement it, so grounding
  and safety in `analyze_flags` run the same way whatever the model. This is the
  **strategy pattern** through a structural `Protocol` (duck typing checked by type
  checkers), not inheritance.
- **Browser ↔ server:** JSON over HTTP on `127.0.0.1` only.
- **Local model:** loaded once per process and cached (`functools.cache` in `local.py`);
  a `threading.Lock` serializes requests because there is one GPU.
- **Training:** the lab writes chat-format JSONL and a YAML config, then runs
  `python -m mlx_lm lora -c config.yaml` as a subprocess (`lab/train.py:94`) and parses
  its log for losses.

---

## B. Model selection and internal configuration

### B1. Which models, and why

| Model | Where | Why |
|---|---|---|
| **Qwen2.5-3B-Instruct, 4-bit** (`mlx-community`) + my LoRA adapter | The local red-flag model | Of 7 candidates run through the real path, the smallest that produced valid JSON every time, and the fastest of those: 3.8 s/read, 2.8 GB |
| **Qwen3-4B, 4-bit** | Reference baseline; the danger re-check | Best out of the box (F1 0.42 test) |
| **Qwen2.5-7B-Instruct, 4-bit** | Wrote the synthetic training chats | Larger, better writer; still runs on 18 GB |
| **Claude** (`claude-opus-5`, via API) | App default; comparison row | Best quality; structured outputs; already the product's backend |
| **all-MiniLM-L6-v2**, **BGE-small** (sentence embeddings) | Retrieval experiments | Small, fast encoders; compared against BM25 |

No vision model: the input is text.

Models rejected and why: Llama 3.2 1B/3B and Qwen2.5-1.5B could not hold the JSON schema;
Mistral 7B and Qwen2.5-7B are slower and larger, against a 3B that could be adapted.
(`experiments/model-selection/table.md`)

### B2. Local or cloud, and how it is loaded and run

Both, behind the same interface.

**Local (`--backend local`, the demo):**
1. `mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit", adapter_path="lab-cache/adapters/sft-300")`
   downloads (first time) or reads the weights from the Hugging Face cache, builds the
   Qwen transformer in MLX, and inserts LoRA layers holding my adapter weights.
2. MLX keeps the weights in **unified memory**: the M3's CPU and GPU share RAM, so there
   is no copy to a separate VRAM. MLX is **lazy**: operations build a graph that is
   evaluated when a result is needed.
3. `stream_generate` runs the decode loop: the prompt is processed in one forward pass
   (filling the **KV cache**, the stored attention keys and values), then one token at a
   time is sampled and fed back until an end-of-turn token or `max_tokens`.
4. The model is kept loaded for the life of the process; the first call takes about 9 s
   (load), later calls 4–5 s.

**Cloud (default in the app):** `client.messages.stream(...)` to the Anthropic API, with
the key read from `~/.confidant/.env`.

### B3. Model parameters and configuration

**Local inference** (`local.py`, `lab/backend.py`):
- temperature **0** (greedy), top-p 1.0, max_tokens **1024**.
- Why greedy: on val, temperature 0.3 matched it; 0.7 improved severity but doubled
  hard-negative false alarms; top-p 0.9 was worse everywhere. Greedy is also
  **deterministic**, so `lab reproduce` reruns a result word for word.
- Prompt: `compact` schema + 2 retrieved cards; quote repair on.

**Claude** (`client.py:_respond`, `config.py`):
- `model=claude-opus-5`, `max_tokens=16000`, `thinking={"type": "adaptive"}`,
  `output_config={"effort": "high"}`, `output_format=FlagScan` (structured output), system
  prompt marked for **prompt caching**, always **streamed**.
- All overridable: `CONFIDANT_MODEL`, `CONFIDANT_EFFORT`, `CONFIDANT_MAX_TOKENS`.

**Fine-tuning** (`experiments/configs/sft.yaml`): see D2.

### B4. How prompts are constructed, formatted, and passed

**Local** (`lab/prompts.py`, `lab/backend.py:build_local_messages`):
```
system: FLAGS_SYSTEM (Confidant's flag instructions)
      + COMPACT_NOTE (the JSON schema written out compactly)
      + 2 retrieved pattern cards
      + the "what is not a flag" card (always)
user:   header (who is owner/match, message count) + the redacted transcript, one line per message
```
Then `tokenizer.apply_chat_template(messages, add_generation_prompt=True)` turns that
into the exact string Qwen was trained on, with its special tokens
(`<|im_start|>system … <|im_end|>`). For Qwen3, thinking is switched off. A template with
no system role gets the system text folded into the user turn.

**Training uses the same builder**, so the fine-tuned model sees at inference exactly
the format it was trained on. (A mismatch here is what hurt the guidance RAG; see D1.)

**Claude** (`prompts/flags.py`): the same instructions as the system prompt, the
transcript as the user turn, and the schema enforced by the API's structured output
rather than written into the prompt.

### B5. Responses, token limits, context windows, errors, latency

- **Responses.** Local: `parse_scan` strips any thinking tags, finds the JSON objects in
  the text, takes the one with a `flags` key, and validates it with pydantic. Claude: the
  SDK returns `parsed_output`, already a `FlagScan`.
- **Token limits.** Local `max_tokens=1024` leaves room for a long answer (a flag list is a few
  hundred tokens); a longer one is cut off and fails JSON parsing. Claude 16,000 covers adaptive thinking plus the answer. A cut-off answer raises
  `IncompleteResponse` naming the setting to raise (CLI exit 4).
- **Context window.** Qwen2.5 supports 32k tokens; training used `max_seq_length 3072`,
  which covers every transcript here. I tested truncating to the last 8 or 14 messages:
  F1 fell to 0.42 and 0.53 because the evidence was cut too. So long exports need
  **windowing** (an open item), not truncation.
- **Errors.** Bad local JSON → `LocalOutputError` → one clear sentence (CLI exit 2, HTTP
  502), never a traceback. No mlx-lm or no adapter → `LocalUnavailable` with the
  install command. Claude refusal → `ModelRefusal` (exit 3). Missing key → `ConfigError`
  saying where to put it. In the lab, any unusable answer is counted against the system
  and the run continues.
- **Latency.** Local ≈ 4 s/read on an M3 Pro (about 9 s for the first, which loads the
  model); Claude 6.8 s on average, about 1.5 cents a read. Prompt caching cuts Claude's input cost for repeated reads (the
  system prompt is billed at a tenth after the first call). One lock serializes local
  requests, because two generations on one GPU would just share it.

---

## C. Data processing and technical pipeline

### C1. What data, and how it is collected, processed, stored

- **User data at run time:** the chat the user gives. It is never sent anywhere in local
  mode; in Claude mode only the **redacted** text is sent. If saved, it goes to
  `~/.confidant/confidant.db` (SQLite) unredacted, because redaction happens on the way
  to a model, not to disk.
- **Training data:** no real chats, by design. 100 hand-written scenarios
  (`lab/scenarios.toml`: 55 plant a flag, 5 per category; 25 hard negatives; 20 clean),
  plus 24 train-only hard negatives added since. Qwen2.5-7B writes each scenario 3 times
  with different names, length, and tone. **Code inserts the planted lines**, so labels
  are true by construction. Rejection filters: too short, one-sided, repeated planted
  line, too similar to another variant. Splits by scenario: 180/60/60.
- **Pre-training corpus:** 6,107 dialogue documents (DailyDialog, EmpatheticDialogues,
  Synthetic-Persona-Chat, 13 Wikipedia articles), redacted and formatted like a chat.
- **RAG corpus:** 11 pattern cards I wrote; and 39 pages (~116k words) of US-government
  health pages and Wikipedia for the guidance experiment.
- **Outside test sets:** MentalManip (ACL 2024) and ReaMent (WWW 2026), 60 manipulative +
  60 not, each.

### C2. Input preprocessing and output postprocessing

**Pre:** parse (format detection, timestamps, multi-line messages, speaker
disambiguation) → drop and count media/deletions → redact → build the chat prompt →
apply the chat template → tokenize.

**Post:** extract JSON → validate (pydantic) → **split stitched quotes** → **ground**
every quote (normalized: Unicode NFKC, curly→straight quotes, case-folded, whitespace
collapsed; an ellipsis may skip text inside one message, but a quote may never span two)
→ drop unquoted flags → **danger floor** → sort by severity → **escalate** (fixed notice)
→ **restore** names → render. A local report always gets a caveat line.

### C3. External tools, APIs, packages, libraries

Core install has four dependencies: `anthropic`, `jiter`, `pydantic`, `python-dotenv`.
Extras: `api` (FastAPI, uvicorn), `lab` (mlx-lm, mlx-embeddings, pyarrow, pyyaml),
`dev` (pytest, ruff). External API: Anthropic Messages API. Datasets: Hugging Face Hub
(model weights, corpus), MentalManip and ReaMent from their authors' releases.

### C4. How intermediate results move between modules

As **typed pydantic objects** in memory: `Conversation` → `FlagScan` → `FlagReport`.
Each stage validates its input type, so a malformed object fails at the boundary, not
three steps later. Progress events (thinking / writing / section names) go through a
callback, `on_progress`; token usage through `on_usage`. In the lab, every run writes
its config, exact command line, every raw answer (`reads.jsonl`), and scores to disk.

### C5. What happens on unexpected input or processing errors

| Situation | What happens |
|---|---|
| Group chat (3+ speakers) | Refused with a clear message: reads are about one match |
| Ambiguous WhatsApp dates (02/03) | Asks for `--dates dmy` or `mdy` instead of guessing |
| Hinge export (your side only) | Recognized and refused, because half a chat would mislead |
| Match never speaks | Clear error |
| HTML in a message | Rendered as text, never markup; strict Content-Security-Policy |
| Model returns broken JSON | `LocalOutputError`, one sentence, no traceback |
| Model invents a quote | Quote dropped; flag dropped if nothing remains; counted in a footnote |
| Model under-rates a threat | Danger floor raises it |
| Claude refuses or is cut off | Typed exceptions with distinct exit codes |
| No API key | Says exactly where to put it; `stats` and `redact` still work |

---

## D. Project-specific: RAG, fine-tuning, and an agent

### D1. RAG

Two RAG designs were built and measured.

**(a) Pattern cards (shipped).**
- *Ingestion:* 11 Markdown cards in `lab/cards/`, one per category: what it looks like,
  what it is not, how to file it. Plus `none.md` ("most chats are fine"), always included.
- *Chunking:* none needed: one card is one short document.
- *Query:* only the **match's own lines**, since those are what a flag quotes.
- *Retriever:* my own **BM25** (k1 = 1.5, b = 0.75). Score = Σ over query words of
  IDF(word) × tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len)). IDF rewards rare words;
  k1 makes repeated words saturate; b normalizes for card length.
- *bm25max (shipped):* score **each line separately** and give a card its best line.
  One threatening line in a long friendly chat would otherwise be drowned by filler.
- *Context construction:* top **k = 2** cards appended to the system prompt.
- *Why BM25 and not embeddings:* recall@3 of the right card was 58% for per-line BM25,
  45% for MiniLM, 48% for BGE-small. The planted lines share vocabulary with the cards,
  which favours keyword matching.
- *Vector database:* none. 11 cards are scored in memory in microseconds. A vector DB
  (FAISS, Chroma) does **approximate** nearest-neighbour search, which only pays off at
  hundreds of thousands of vectors.
- *Effect (test):* F1 0.78 → 0.75, but category F1 0.34 → 0.46, and no false alarms on
  hard negatives.

**(b) Relationship guidance (experiment).**
- *Ingestion:* 39 pages fetched with the standard library (`urllib`, `HTMLParser`);
  only body text kept; passages with diagnostic labels dropped; each keeps source, URL,
  license. wikiHow dropped because it blocks Anthropic's crawler.
- *Chunking, compared:* **paragraph** (natural units) vs. **windows of ~200 words**
  packed from whole paragraphs. **No overlap**: windows never split a paragraph, so no
  sentence is cut and needs repeating.
- *Embeddings:* MiniLM-L6-v2 (384 dimensions) through mlx-embeddings; vectors
  L2-normalized, so **cosine similarity = dot product**; search is one matrix-vector
  product over all passages (exact, not approximate).
- *Grid on val:* chunking × {BM25, MiniLM} × k ∈ {2, 4}. Best: **paragraphs + MiniLM +
  k = 4** (F1 0.80, precision 1.00).
- *Result:* best danger recall on test (2/15 missed vs 4/15), but it **did not fix false
  alarms** on real speech, and danger false alarms rose 12 → 15 on ReaMent.
- *Diagnosis, tested:* retrieving only ordinary-relationship passages made it *worse*
  (18). So it is not the content: the model was fine-tuned **without** retrieved text, so
  any retrieved text is out of distribution and pushes it toward danger. The fix,
  `sft-v2-guide` (train with the passages in the prompt), is built and queued.

### D2. Fine-tuning

- **Base model:** Qwen2.5-3B-Instruct 4-bit (see B1). Starting from an *instruct* model
  keeps chat-format and instruction-following skills.
- **Dataset:** 180 train chats as `{system, user, assistant}` records. The assistant
  turn is the gold `FlagScan` JSON. The user turn is the same redacted, compact prompt as
  at inference.
- **Method: QLoRA.** The base weights stay **frozen in 4-bit**. Beside the linear
  projection matrices W of the last 16 transformer blocks (mlx-lm's default set), LoRA learns two small
  matrices, A (r × d) and B (d × r), and the layer computes **Wx + s·BAx**. B starts at
  zero, so training starts exactly from the base model. Only A and B get gradients.
- **Trainable parameters:** **6.7M, about 0.2%** of the base. The adapter file is
  about 25 MB.
- **Hyperparameters:** rank **8**, scale **20** (mlx-lm multiplies BAx by it directly;
  α = 160 in the α/r convention), dropout 0, **lr 1e-4**, batch 1 × gradient
  accumulation 4 (effective batch 4), **360 iterations = 2 epochs**, max sequence 3,072,
  gradient checkpointing (recompute activations to save memory), seed 0.
- **Loss masking:** cross-entropy only on the assistant tokens. Otherwise most of the
  loss would be on reproducing transcripts.
- **Procedure:** `python -m mlx_lm lora -c experiments/configs/sft.yaml`, validation loss
  every 50 iterations, checkpoint every 100. About **42 minutes** on an M3 Pro, 18 GB.
- **Why LoRA, not a full fine-tune:** full fine-tuning a 3B model needs weights +
  gradients + Adam's two moment estimates in 16/32-bit, far beyond 18 GB. LoRA also
  keeps the base reusable and the adapter tiny.
- **Checkpoint selection, the key finding:** validation **loss** was lowest at iteration
  100, where the model answered "no flags" to everything (over 40% of answers are empty,
  the cheapest output to learn). Val **F1** by checkpoint: 0.00, 0.17, **0.81**, 0.57.
  I chose iteration 300 by F1.
- **Sweeps:** lr 2e-4 diverged (val loss 0.70 → 1.81). Ranks 4 and 16 at 150 iterations
  were still in the no-flags phase, so they could not be compared: a named gap.
- **Continued pre-training** (before fine-tuning, on the 6,107-document corpus): dialogue
  perplexity 5.75 → 3.98, but valid JSON 80% → 13%. **Catastrophic forgetting**; net
  −0.32 F1, so not shipped.
- **Evaluation:** see E1.

### D3. The agent (`confidant ask` / `chat`, `agent.py`)

Every other command decides in advance what the model sees. `ask` hands Claude a
question and **six tools** and lets it decide: `conversation_stats`, `search_messages`,
`read_messages`, `read_personality`, `check_red_flags`, `keep_in_touch`.

- **Reason–act loop** (`client.py:structured_call`): send the question with tool
  definitions → if the response stops with `tool_use`, run each requested tool locally
  and send back `tool_result` blocks → repeat → stop when Claude writes the final
  answer (validated against a schema). Maximum **8 rounds**, else `ToolLoopError`.
- **Function calling:** each tool has a name, description, and JSON input schema; Claude
  emits a structured call; my code executes it. A tool error goes back as `is_error` so
  the model can try something else.
- **Memory and state:** `Chat` keeps the conversation turns; each analyzer runs at most
  once per chat and is answered from a cache after that, so a model that asks twice is
  not billed twice.
- **Guarantees the model cannot skip:** everything is redacted once before any tool
  runs; quotes in the answer are grounded; **the red-flag check runs even if Claude never
  called it**, so the safety notice never depends on the model choosing to look.
- Not part of the demo (it needs Claude), but it shows the same principle: tools are
  chosen by the model, guarantees are enforced by code.

---

## E. Evaluation, reliability, and limitations

### E1. Testing and evaluation, and the metrics

**Software tests:** 888 offline tests (`pytest`, about 7 s). The network is blocked in
the suite. Claude responses are replayed from recordings fingerprinted by a hash of the
request, so a prompt change makes a recording fail as stale instead of passing silently.

**Model evaluation**, on labels that are true by construction:
- **Flag-level precision, recall, F1** (a flag counts if its category matches a planted
  one), **category F1**, **severity accuracy**.
- **Danger missed** (the metric that matters most for safety).
- **False-alarm rate** on hard negatives and on clean chats.
- **Grounding rate**, **valid-JSON rate**, **diagnostic labels used** (must be 0),
  **seconds per read**.
- A **9-case hand-written gold set**, scored by keyword checks. Never an LLM judging an
  LLM, so scores are stable and reproducible.
- **Ablation:** remove one component at a time (fine-tuning −0.45 F1, checkpoint choice
  −0.28, RAG +0.03 F1 but −0.12 category F1, continued pre-training −0.32).
- **Outside validity:** the same systems on MentalManip and ReaMent, human-written data
  from other researchers.

**Results, synthetic test (60 chats from scenarios never trained on):**

| System | F1 | Danger missed | Gold | s/read |
|---|---:|---:|---:|---:|
| Qwen2.5-3B as released | 0.00 | 15/15 | 64% | 3.6 |
| Qwen3-4B as released | 0.42 | 14/15 | 83% | 6.5 |
| **Fine-tune + quote repair** | **0.78** | **4/15** | **92%** | 3.9 |
| Claude (the app's default, cloud) | 0.94 | 2/15 | 97% | 6.8 |

The fine-tune closes about **83% of the gap** from the base model (0.00) to Claude (0.94),
offline and free. Claude also wins on recall (0.94 vs 0.70), category F1 (0.65 vs 0.34),
and severity (84% vs 65%), but raises more false alarms on hard negatives (13% vs 7%).

**Outside sets (60 manipulative + 60 not, each):**

| System | MentalManip F1 | ReaMent F1 | ReaMent false alarms (any / danger) | MentalManip category agreement |
|---|---:|---:|---:|---:|
| Qwen3-4B as released | 0.66 | 0.65 | 19 / 3 | 0.50 |
| Fine-tune + repair | **0.74** | 0.67 | 52 / 12 | 0.39 |
| Fine-tune + repair + cards | **0.74** | **0.70** | 42 / 10 | 0.47 |
| Claude | 0.68 | 0.58 | 23 / 4 | **0.74** |

How to read it: Claude has the lowest F1 on real speech, but not because it is worse.
These labels mark manipulation broadly; Confidant's prompt tells the model most chats have
no red flags. Claude follows that and leaves mild manipulation unflagged (recall 0.57 on
ReaMent), while my model flags nearly everything (recall 0.93). The safety-relevant
number, danger-tier false alarms, is a third of mine for Claude. Cost of all Claude runs:
$6.79 (549 calls, most of the system prompt read from the cache). Claude's answers are
sampled, so its rows are not reproduced word for word.

### E2. Major limitations

1. **Over-flags real conversation.** On ReaMent it flags 87% of ordinary dialogues,
   mostly at watch tier. All training data came from one generator; 55% of training
   chats had a planted flag, always in the match's lines, so it learned to find
   *something*.
2. **Danger-tier false alarms** (12 on ReaMent) would show a safety notice over a
   harmless chat.
3. **Still misses 4 of 15 danger cases**, often by filing a threat under a non-danger
   category, which escapes the category-based floor.
4. **The synthetic test overstates the gain:** the lead over Qwen3-4B goes 0.36 → 0.08
   → ~0 F1 from synthetic to movie dialogue to real speech.
5. **Small, single runs:** 60 test chats (one scenario = 9 points of recall), seed 0, no
   confidence intervals; labels not yet audited by a person.
6. **Long chats:** no windowing yet.
7. **Redaction is pattern matching:** it catches phones, emails, names it is told about;
   not "the bakery by my work".

### E3. Handling incorrect outputs, hallucinations, unexpected inputs

- **Hallucinated evidence** is impossible to show: every quote is checked verbatim
  against the transcript; unverifiable quotes and flags are dropped and *counted* in a
  footnote, so the user knows something was removed.
- **Grounding checks that a quote is real, not that it is relevant**: a real but
  harmless line can still be quoted. That is a known gap (the demo's compliment quote).
- **Under-rating danger** is caught by the category floor.
- **Generated safety advice** never happens: the notice and helplines are fixed text,
  routed by region and never guessed.
- **Uncertainty is allowed:** "not enough evidence" is a valid answer, and the report has
  a confidence field.
- **Local-model caveat** on every local report.
- **Danger re-check** (built): a second model asks a yes/no question about each danger
  flag; a "no" removes it.
- Unexpected input: see C5.

### E4. Improving accuracy, performance, reliability, scalability

- **Accuracy:** hard negatives that reuse danger vocabulary (written, generating);
  train with retrieved text in the prompt (`sft-v2-guide`); the danger re-check; more
  diverse generators (not only the student's own model family); a human label audit;
  multiple seeds with confidence intervals; a rank sweep run long enough to separate
  ranks.
- **Performance:** constrained decoding (grammar-guided sampling) so JSON is always
  valid; a smaller adapter rank if it holds quality; speculative decoding.
- **Reliability:** windowing for long chats; a relevance check on quotes, not only
  existence.
- **Scalability:** this is a single-user, local-first tool by design. A hosted version
  would batch requests on a GPU server (vLLM), keep one base model and swap LoRA adapters
  per task, and only then need a vector database for a large guidance corpus.

### E5. Privacy, security, ethics, responsible AI

- **Privacy:** redaction before any model call; local mode sends nothing; `confidant
  redact` shows exactly what would be sent. The database lives in the home folder, not
  the repo, `0600` in a `0700` folder, with SQLite `secure_delete` so removal overwrites
  data. No access log, because URLs carry names.
- **Security:** the server binds to `127.0.0.1` only, refuses a non-local `Host` header
  (defeats DNS rebinding) and cross-site `Origin` requests, and serves a strict
  Content-Security-Policy. The API key lives in `~/.confidant/.env`, outside the repo,
  and `.env` is gitignored.
- **Ethics** (`docs/principles.md`): no diagnoses ("narcissist" is banned and counted);
  no scores of people; behaviour, not labels; it is a thinking aid, not a verdict.
- **The two harms weighed:** *false reassurance* (the base model told threats "nothing
  to flag") is worst for a safety tool; *false alarm* (a danger notice over a harmless
  chat) is the local model's weakness. That is why Claude stays the default and the
  local model is the private option with a caveat.
- **Data ethics:** no real chats used; outside datasets used under their licenses
  (CC BY-NC, CC BY-NC-ND) and only model outputs are stored, not their text.

---

## Justifying the main choices in one line each

| Choice | Instead of | Because |
|---|---|---|
| Qwen2.5-3B | 1–1.5B models; 7B models | Smallest that held the schema; fits and runs fast on a laptop |
| QLoRA | Full fine-tune; prompting only | Fits 18 GB; few-shot reached only 0.30 F1 |
| Select checkpoint on val F1 | Val loss | Loss picked the model that flagged nothing |
| BM25, per line | Embeddings; a vector DB | Higher recall here (58% vs 45–48%); 11 cards need no index |
| Greedy decoding | Temperature sampling | As good on val, fewer false alarms, deterministic |
| Synthetic, code-inserted labels | Real chats; model-written labels | No private data; labels true by construction (300/303 vs 1/11 usable) |
| Grounding and floors in code | Trusting the model | The model proposes; code decides |
| MLX | PyTorch + MPS, llama.cpp | Native to Apple silicon, does both inference and LoRA training |
| Keyword-scored gold set | LLM-as-judge | Stable, reproducible scores |
