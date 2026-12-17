# Scientific Paper RAG - Evidence Retrieval, Grounded Generation & Evaluation

Search scientific papers with BM25, BGE-small or both. Streamlit shows each answer alongside cited passages and links to the source PDF. Dense retrieval runs in memory or in PostgreSQL with pgvector. Optional MiniLM reranking refines the evidence before GPT-5.4 mini answers or abstains. Try the offline preview or [bring your own key](#optional-live-answers-with-your-own-key).

**The main finding** is a quality–latency tradeoff. MiniLM reranking achieved **0.695 Recall@10** on held-out scientific questions. BGE-small achieved **0.614** with a median search time of **11 ms** versus **901 ms** for reranking.

![Offline BERT example with its P1 citation expanded and linked to the source PDF](docs/images/streamlit-citations.png)

**Stack** · Python 3.12 · Streamlit · NumPy · ONNX Runtime · BM25 · BGE-small · MiniLM · PostgreSQL/pgvector · Docker Compose · OpenAI · Ragas · unittest · Hypothesis · GitHub Actions CI

## Try it locally

Use Python 3.12 and PowerShell from the repository root. Preserve exact file bytes when cloning on Windows with `git clone --config core.autocrlf=false https://github.com/zidaneb29/rag-rigorous-evaluation.git`. Initial package installation requires internet access.

```powershell
py -3.12 -m venv .venv
$py = './.venv/Scripts/python.exe'
& $py -m pip install -r requirements-ui.txt
& $py -B run_app.py
```

Open [Ask a Paper](http://127.0.0.1:8501/?view=ask), choose BERT, leave BM25 selected and click **Preview answer**. Expand P1. Try “Who funded the study?” in the fictional sensor study to see an abstention. Example answers are scripted. Custom questions run local search. The dashboard uses a bundled snapshot.

<details>
<summary>See the question form, paper explorer and retrieval dashboard</summary>

![BERT question, method selection, mock answer and evidence](docs/images/streamlit-ask.png)
![Local development paper explorer](docs/images/streamlit-explorer.png)
![Held-out retrieval metrics and sample counts](docs/images/streamlit-dashboard.png)
</details>

## Optional live answers with your own key

Use a local terminal with the UI environment above. Install the provider packages and download the public tokenizer vocabulary once. The launcher checks its pinned SHA-256 before enabling requests.

```powershell
& $py -m pip install -r requirements-live.txt
Invoke-WebRequest https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken -OutFile .venv/o200k_base.tiktoken
& $py -I -B run_app.py --public-live 3
```

Open [Ask a Paper](http://127.0.0.1:8501/?view=ask), select **Retrieve passages**, review all three and click **Generate once**. Enter your restricted OpenAI key only at the hidden terminal prompt for that request. Blank cancels. Only use questions safe to send to OpenAI. The app sends the question and validated demo passages, requests `store=false` and keeps no key file or persistent public request log.

Choose **1–10 requests** per launch. At the recorded standard rates each reserves up to $0.006144 for planning (2,048 input and 1,024 completion tokens), so three plan for $0.018432. Check current pricing before use. This is a local estimate, not a billing guarantee. The limit and duplicate checks span all tabs until process exit. Restarting starts a fresh personal session. There are no retries. After an unverified response, check provider usage before restarting.

Public mode is independent of the private research ledger. The historical owner launcher retains its original limits and requires private artifacts. Neither historical experiments nor evaluation services are needed for ordinary use.

## Architecture

```mermaid
flowchart TD
  Q[Streamlit question + paper] --> B[BM25]
  Q --> D[BGE-small encoder]
  D --> V[Exact cosine in memory or PostgreSQL + pgvector]
  B --> F[Reciprocal rank fusion]
  V --> F
  F --> M[Optional MiniLM reranking]
  B & V & F & M --> P[Ranked passages]
  P --> E[Local evidence explorer]
  P --> A{Eligible demo source and exact passage match?}
  A -->|Yes| G[Scripted preview or authorized GPT-5.4 mini]
  G --> C[Validate structure and citation IDs]
  C --> U[Answer with source links or abstention]
  subgraph Separate evaluation workflows
    H[Held-out QASPER queries] --> R[Retrieval metrics]
    S[Saved responses] --> T[Deterministic checks and Ragas]
  end
```

The generation collection contains a fictional study and six adapted passages each from [BERT, Sentence-BERT and DPR](docs/third-party-notices.md#ask-a-paper). The separate QASPER explorer searches 20 development papers locally. QASPER passages cannot enter the provider route. The dashboard displays recorded results without rerunning experiments.

Held-out retrieval and Ragas run separately. Asking a question never triggers either evaluation.

## Held-out retrieval

QASPER v0.3 supplied **40 sampled test papers and 156 questions**. All contributed to latency and 126 had eligible evidence annotations. Primary searches received the target paper. The secondary search supplied its title and searched the 40-paper pool.

| Method | Recall@10 | MRR@20 | nDCG@5 | Median / p95 CPU (ms) | Title-cued pool Recall@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | .557 | .388 | .317 | 0.48 / 0.69 | .400 |
| BGE-small | .614 | .511 | .442 | 11.25 / 15.13 | .439 |
| RRF | .593 | .467 | .401 | 11.87 / 15.87 | .400 |
| RRF + MiniLM | **.695** | **.543** | **.470** | 900.81 / 1,190.27 | **.593** |

Reranking the top 20 fused results increased paper-scoped Recall@10 by **.103** over RRF (paired 95% interval **[.052, .155]**, resampling papers). RRF versus BGE was −.022 [−.063, .022]. Annotations may omit useful evidence. See the [technical report](docs/technical-report.md) and [retrieval protocol](docs/phase5.md).

## Grounded generation

**Live application smoke test.** BGE retrieved three passages per question. Each GPT-5.4 mini answer agreed with P1 and cited it. The three calls used 1,145 tokens and cost an estimated $0.00155625. These curated examples check functionality only.

| Paper | Answer | Retrieval with setup | Generation |
|---|---|---:|---:|
| BERT | 15% of WordPiece positions | 1,192 ms | 4.625 s |
| Sentence-BERT | Mean pooling | 905 ms | 3.859 s |
| DPR | 100 words per passage | 1,013 ms | 4.094 s |

**Fixed-context diagnostic.** Six synthetic cases bypassed retrieval. All six responses passed structure checks, all five citation IDs were valid, all four sufficient cases received answers and both insufficient cases received abstentions. Three examples passed a human spot-check. **Normalized exact match was 0/4 and mean token F1 was 15.32%.** Full statements overlap poorly with short keys such as “blue”. The run used 1,258 input and 303 completion tokens, averaged 3.58 s and cost an estimated $0.002307.

### Ragas 0.4.4

Five of nine responses had retained answer text. Two abstentions and two synthetic answers with metrics only were excluded from model scoring. No replacement answers were generated. Each row used three successful judge calls.

| Case | Faithfulness | Answer relevancy | ID precision | Judge time | Input / output tokens | Estimated USD |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic extraction | 1.000 | 1.000 | — | 15.172 s | 1832 / 134 | .00197700 |
| Synthetic negative | 1.000 | .815 | — | 14.062 s | 1913 / 190 | .00228975 |
| BERT | 1.000 | .896 | 1/3 | 14.500 s | 1964 / 168 | .00222900 |
| Sentence-BERT | 1.000 | .991 | 1/3 | 11.172 s | 1953 / 142 | .00210375 |
| DPR | 1.000 | .984 | 1/3 | 13.562 s | 1938 / 185 | .00228600 |
| **Means / resource totals** | **1.000** | **.937** | **.333** | **68.468 s** | **9600 / 819** | **.01088550** |

- **Faithfulness** measures judge-extracted statements supported by the full visible context. **Answer relevancy** uses one reverse-generated question and local BGE cosine similarity to the original question. The same model generated and judged the answers. Self-preference, one reconstruction and five selected examples limit interpretation. Neither score verifies every citation or establishes scientific accuracy.
- **ID precision** divides the number of distinct retrieved IDs also in the reference set by the number of distinct retrieved IDs. Ragas converts IDs to strings and deduplicates them. Each paper's single intended section ranked first among three results. Moving it to third would still score 1/3, while average precision rewards earlier hits. Other sections may also be useful. Fixed contexts have no retrieval score.
- All 15 requests used `gpt-5.4-mini-2026-03-17` at the standard tier with zero failures. Time sums recorded request durations including worker startup. Completion usage includes 161 reasoning tokens. No cached tokens or external embeddings. [Usage estimates](https://developers.openai.com/api/docs/models/gpt-5.4-mini) use $0.75/M input and $4.50/M output. The campaign retains the full $0.092160 judge reservation.

## Testing and reproducibility

The isolated Windows checkout passed **195 of 201 tests**. Two require prepared research assets and four require a running database. The earlier prepared run passed all 197 then-existing tests, including native pgvector, plus five isolated Ragas tests. The four new public-mode tests use mocked replies.

[GitHub Actions](.github/workflows/tests.yml) targets Python 3.12 on Linux with a disposable pgvector service. It runs demo, public-provider, contract and database tests without keys or model weights. Windows-only encrypted records, private campaign tests and prepared research assets stay outside CI.

<details>
<summary>Optional setup, database comparison and reproduction</summary>

## Optional setup

**Dense search and explorer.** Follow the [QASPER and BGE setup](docs/phase2.md#reproduce-the-pilot) and [MiniLM setup](docs/phase3.md#reproduction). Prepare the development index once with `& $py -m rag_eval --output artifacts/pilot-cold`. See the [app guide](docs/phase6.md).

**PostgreSQL.** With BGE assets, Docker Compose and PowerShell 7.1+, use a dedicated local password and reuse it for the same volume.

```powershell
& $py -m pip install -r requirements-pg.txt
$env:RAG_DB_PASSWORD = Read-Host 'Local database password' -MaskInput
docker compose up -d --wait
& $py run_app.py --database init
& $py run_app.py --database ingest
& $py run_app.py --database compare
& $py run_app.py
```

Select a dense method and **pgvector** in Ask a Paper. The database listens on loopback port 55432. Ingestion upserts four documents and 23 passages with metadata and 384-dimensional embeddings. Checksums survived restart and reingestion. Stop with `docker compose down` to retain the volume and clear the session variable with `Remove-Item Env:RAG_DB_PASSWORD`.

| Backend | Ordered top-three agreement | Warm median / p95 (ms) |
|---|---:|---:|
| In memory | Baseline | .060 / .090 |
| Native PostgreSQL 17.10 + pgvector 0.8.2 | 9/9 | 3.366 / 10.625 |

Each backend ran 90 searches using shared query vectors. Times include database round trips and exclude encoding, connection setup and generation. An earlier WebAssembly PGlite run also matched 9/9 (.046 / .063 ms in memory and 2.814 / 3.164 ms in PGlite). Six candidates per paper cannot demonstrate scaling.


## Reproduction and source

- `rag_eval/` contains retrieval, scoring, the provider adapter and database code. `streamlit_app.py` renders the UI. `configs/` holds settings and `results/` contains the text-free dashboard snapshot.
- Run `& $py -m unittest discover -s tests -p test_portfolio.py` for the offline demo. For the full suite install `requirements-phase4d.txt` and `requirements-pg.txt` alongside the UI dependencies, place the verified [o200k_base vocabulary](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken) under the environment root as `o200k_base.tiktoken` (SHA-256 in `rag_eval/phase4d_v1/tokens.py`), set `$env:RAG_PG_TEST='1'` with the local test database running and run `& $py -m unittest discover -s tests`.
- Use a separate Python 3.12 environment with `requirements-ragas.txt` and the same verified vocabulary for `python -m unittest discover -s tests/optional`. Original responses and encrypted records remain private. The one-shot judge batch cannot be replayed.
- [Historical studies](docs/experiments.md) preserve earlier findings. Phase 4D qualification was blocked before execution and X29 retired without execution.

</details>

[MIT license](LICENSE) · [Attribution and third-party terms](docs/third-party-notices.md)
