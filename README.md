# MeetMind

> **Evidence-grounded, multimodal meeting intelligence — built from the AI pipeline up.**

MeetMind transforms unstructured meeting recordings and visual meeting materials into structured, evidence-grounded knowledge—summaries, key points, decisions, action items with owners/deadlines, speaker-attributed transcripts, and cross-meeting Q&A.

Rather than wrapping an LLM API in a thin prompt, MeetMind is engineered around **provider abstractions, typed data contracts, prompt-aware token budgeting, deterministic evidence validation/repair, offline evaluation, and hardware-aware execution**.

---

## The Dream & Long-Term Vision

Most meeting tools stop at a one-off summary. MeetMind's goal is to evolve into a **persistent, trustworthy meeting intelligence system**:

```text
Meeting Audio + Visual Material (Slides, Screenshots, PDFs)
            │
            ▼
  ASR + Speaker Diarization + Vision Extraction
            │
            ▼
  Timestamped, Speaker-Aware Transcript & Context
            │
            ▼
  Prompt-Aware Token Chunking → Structured Extraction & Synthesis
            │
            ▼
  Deterministic Evidence Validation & Repair
            │
            ▼
  Cross-Meeting RAG & Persistent Meeting Memory
```

- **V1 (AI Core):** Reliable audio → timestamped transcript → chunking → structured minutes → deterministic evidence validation.
- **V1.5 (Reliable AI System — Current):** Offline evaluation (`exact`, `semantic`, `LLM-as-a-Judge`, `hybrid`), labeled benchmarks, prompt-aware token budgeting, deterministic evidence repair, speaker diarization, cross-meeting RAG, multimodal groundwork, and a stable processing contract.
- **V2 (Production Product):** FastAPI service, async background jobs/queues, PostgreSQL + object storage, authentication, web client, and cloud deployment.
- **V2.5 / V3 (Hardening & Platform):** Observability, cost/latency tracking, provider fallbacks, load testing, and long-term personal/work memory across meetings, tasks, calendars, and notes.

---

## Why We Build It This Way

1. **Evidence over confidence:** Every decision and action item should cite the exact transcript range (`start`, `end`, `text`) that supports it—and be deterministically verified against the source transcript.
2. **Typed contracts early:** Raw LLM JSON is validated into Pydantic models (`TranscriptSegment`, `TranscriptChunk`, `ChunkAnalysis`, `MeetingMinutes`, `MeetingProcessingResult`) at every boundary.
3. **Provider abstraction:** Core orchestration depends on `ASRProvider`, `LLMProvider`, `TokenizerProvider`, `DiarizationProvider`, `EmbeddingProvider`, and `VisionProvider`, so models and vendors can be swapped without rewriting application logic.
4. **Runtime ≠ Evaluation:** Offline evaluation (`exact`, `semantic`, `LLMJudge`, `hybrid`) is strictly separated from the live runtime pipeline.
5. **Cheap models before expensive ones:** Semantic retrieval narrows candidates to `top_k` before invoking an LLM judge (`hybrid_evaluate_items`), avoiding $N \times M$ judge calls.
6. **Hardware-aware engineering:** Designed around a constrained local machine (8 GB RAM, RTX 3050 Laptop GPU with 4 GB VRAM) — local Whisper on GPU/CPU, local `all-MiniLM-L6-v2` embeddings pinned to CPU, and heavy LLM inference (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`) routed via Groq API.

---

## Architecture

### Current Implemented Pipeline (`process_meeting_full`)

```text
Audio File ──► WhisperProvider (ASR) ──► normalize_transcript()
                                                │
Optional DiarizationProvider ──► align_speakers()
                                                │
                                                ▼
                      Prompt-Aware, Token-Aware Chunking
                                                │
                                                ▼
                      Per-Chunk LLM Analysis (ChunkAnalysis)
                                                │
Optional VisionProvider ──► Visual Context ─────┤
                                                ▼
                      Multimodal Synthesis (MeetingMinutes)
                                                │
                                                ▼
                      Deterministic Evidence Validation
                                                │
                                                ▼
                      MeetingProcessingResult (Stable Contract)
                                                │
                                                ▼
                      MeetingIndex (Cross-Meeting RAG & QA)
```

### Offline Evaluation Architecture

```text
Labeled Benchmark (GroundTruthMeeting) + Predictions
                        │
        ┌───────────────┼───────────────┬───────────────┐
        ▼               ▼               ▼               ▼
   Exact Match   Semantic Match     LLM Judge    Hybrid (Top-K → Judge)
        │               │               │               │
        └───────────────┴───────────────┴───────────────┘
                        │
                        ▼
       Precision / Recall / F1 + Evidence Validity
```

---

## What Has Been Built

- **Core Pipeline:** `WhisperProvider` (`openai/whisper-small.en`), `normalize_transcript`, `HFTokenizerProvider`, `GroqProvider` (`openai/gpt-oss-120b` with retries), two-stage chunk analysis + synthesis, and `process_meeting_full` returning `MeetingProcessingResult`.
- **Prompt-Aware Token Budgeting:** `estimate_chunk_prompt_overhead` and `format_timestamped_segment` account for both per-segment timestamp metadata and prompt wrapper tokens inside `chunk_transcript`.
- **Evidence Validation & Repair:** Strict deterministic `validate_evidence` (timestamp tolerance `0.05s` + normalized substring check) paired with `repair_evidence` (1–3 adjacent segment window search snapping only to real segment timestamps).
- **Offline Evaluation & Benchmark:** `exact`, `semantic` (`all-MiniLM-L6-v2`), `llm` (`LLMJudge`), and `hybrid` (`top_k` retrieval → `LLMJudge`) evaluators, plus `run_benchmark.py` and `data/benchmark/meetings.json`.
- **Speaker Diarization Foundation:** `SpeakerTurn` schema, `DiarizationProvider`, timestamp-overlap `align_speakers`, and `[Speaker | start → end]` prompt formatting.
- **Cross-Meeting RAG:** CPU-pinned `HFEmbeddingProvider`, `MeetingIndex` with `meeting_id` and `speaker` filtering, and `answer_question` returning `GroundedAnswer` with citations.
- **Multimodal Groundwork:** `VisualMaterial`, `VisionProvider`, `extract_visual_materials`, and visual context injection in `create_synthesis_prompt`.

---

## Real Measured Metrics

All numbers below were directly measured in this repository:

### 1. Automated Unit Test Suite
```text
.venv\Scripts\python.exe -m unittest discover -s tests -v
Ran 25 tests in 0.025s — OK (25/25 passing)
```
Covers metrics math, exact/semantic/LLM/hybrid evaluation, benchmark calibration, prompt-aware chunking, strict validation & evidence repair, speaker alignment, cross-meeting RAG, and end-to-end `process_meeting_full` contract with fake providers.

### 2. Labeled Benchmark (`data/benchmark/meetings.json`, 2 cases)

| Mode | Threshold | Avg Action F1 | Avg Decision F1 | Avg Evidence Validity |
| :--- | :---: | :---: | :---: | :---: |
| `exact` | — | `0.000` | `0.500` | `0.833` |
| `semantic` (`all-MiniLM-L6-v2`) | `0.55` | `0.833` | `1.000` | `0.833` |
| `semantic` (`all-MiniLM-L6-v2`) | `0.65` | `0.833` | `1.000` | `0.833` |
| `semantic` (`all-MiniLM-L6-v2`) | `0.70` | `0.250` | `0.500` | `0.833` |
| `semantic` (`all-MiniLM-L6-v2`) | `0.75` | `0.250` | `0.500` | `0.833` |
| `semantic` (`all-MiniLM-L6-v2`) | `0.80` | `0.250` | `0.500` | `0.833` |
| `semantic` (`all-MiniLM-L6-v2`) | `0.85` | `0.000` | `0.500` | `0.833` |

> **Key takeaway:** Exact matching scores `0.000` on paraphrased action items, and an uncalibrated `0.75` cosine threshold drops `avg_action_f1` from `0.833` to `0.250`—demonstrating why threshold calibration and `hybrid` (semantic top-$K$ → `LLMJudge`) evaluation are essential.

### 3. AMI Meeting Audio Run (`ES2002a.Mix-Headset.wav`)
- **Valid transcript segments:** `238`
- **Transcript chunks:** `1` (`~3,461` GPT-OSS tokenizer tokens)
- **Validation:** Verified both valid and invalid evidence rejections against source timestamps and transcript text.

---

## Repository Structure

```text
MeetMind/
├── app/
│   ├── chunking.py          # Token-aware & prompt-aware transcript chunking
│   ├── config.py            # Context and prompt token budget constants
│   ├── diarization.py       # SpeakerTurn-to-TranscriptSegment overlap alignment
│   ├── meeting.py           # process_meeting_full & process_meeting orchestration
│   ├── multimodal.py        # Visual material extraction & prompt formatting
│   ├── prompting.py         # Chunk/synthesis prompts & overhead estimation
│   ├── rag.py               # MeetingIndex & grounded cross-meeting QA
│   ├── schemas.py           # Pydantic data contracts across all stages
│   ├── transcript.py        # ASR transcript normalization
│   ├── validation.py        # Strict evidence validation & deterministic repair
│   ├── evaluation/
│   │   ├── benchmark.py     # Benchmark loader, runner & threshold calibration
│   │   ├── evaluator.py     # Unified category & evaluate_meeting reports
│   │   ├── hybrid_evaluator.py
│   │   ├── llm_evaluator.py
│   │   ├── llm_judge.py
│   │   ├── matcher.py
│   │   ├── metrics.py
│   │   └── semantic_matcher.py
│   └── providers/
│       ├── asr.py / whisper.py
│       ├── diarization.py
│       ├── embeddings.py / hf_embeddings.py
│       ├── llm.py / groq.py
│       ├── tokenizer.py / hf_tokenizer.py
│       └── vision.py
├── data/
│   └── benchmark/meetings.json
├── tests/
├── run.py                   # Run end-to-end meeting processing on sample audio
├── run_benchmark.py         # Run offline evaluation & threshold calibration
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Activate virtual environment
.venv\Scripts\activate

# 2. Run all offline unit tests
python -m unittest discover -s tests -v

# 3. Run offline benchmark (exact or semantic threshold calibration)
python run_benchmark.py --mode exact
python run_benchmark.py --mode calibrate

# 4. Run full meeting pipeline (requires GROQ_API_KEY in .env)
python run.py
```
