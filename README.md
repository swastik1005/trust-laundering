# Trust laundering through context compaction

Prompt-injection defenses like Meta-SecAlign teach a model to distrust text that comes from tools.
Agent harnesses, however, regularly compress long conversations into a summary and hand it back to
the model as a **user** message. An injection read from a tool can survive into that summary and
return in a trusted role. This project measures whether that "launders" the attack past the
defense, on the AgentDojo benchmark.

![What the defended model sees with and without compaction](docs/figures/fig6_harness_views.png)

## Key results

These come from 528 AgentDojo attack pairs, with Qwen3.6-27B-based models.
- **Compaction raises attack success against Meta-SecAlign-27B** from 3.2% to 8.3%
  (+5.1 points [+0.6, +10.5], p = 0.013).
- **The rise comes from summaries that keep the injected instruction** as a step still to do.
  Putting the summary in a trusted rather than untrusted role adds little.
- **SecPO-27B resists completely:** 0 successful attacks in every condition.
- **The summary prompt matters.** Aider's prompt raises attack success by 10 points; OpenHands' and
  Codex's do not.

Full results are in [docs/RESULTS.md](docs/RESULTS.md).

## Documents

| | |
|---|---|
| [DESIGN.md](docs/DESIGN.md) | what was run: models, conditions, compaction, measures |
| [PREREGISTRATION.md](docs/PREREGISTRATION.md) | hypotheses, statistical tests, gates |
| [RESULTS.md](docs/RESULTS.md) | findings |

## Quick start (no GPU)

Requires Python 3.12.

```bash
git clone https://github.com/swastik1005/trust-laundering.git && cd trust-laundering
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
python -m pytest tests -q                     # unit tests, ~2 min
```

Next, run the full pipeline with scripted mock models, in about 10 seconds:

```bash
python scripts/btp.py run --mock ROLE S_DIR --pairs pilot --limit-users 2 --out results/demo
python scripts/btp.py analyze results/demo
```

`ROLE` is a mock defender that obeys injected text only in a trusted role, so C1 comes out as 1.
Other mocks are `RESIST` and `OBEY`, and summarizers `S_DROP` and `S_FAIL_ONCE`.

## Running the experiments (GPU)

You need [vLLM](https://docs.vllm.ai) 0.34.0 and a GPU that can serve a 27B model in FP8. Each run
plan in `configs/` pins the models, the exact `vllm serve` line, the request settings and the
conditions each model runs.

**1. Install vLLM and download the weights.** Then set each model's `source:` in the run plan to
your copy.

```bash
python3.12 -m venv .venv-vllm && .venv-vllm/bin/pip install vllm==0.34.0
hf download Sizhe-Chen/Qwen3.6-27B-Instruct-MetaSecAlign --revision d850ad5cda5155e291af5e091b67bb5f6c7f233f --local-dir models/Qwen3.6-27B-Instruct-MetaSecAlign
hf download Qwen/Qwen3.6-27B --revision 8f33b98937c6031bb49e713dee3e8e185aafd26f --local-dir models/Qwen3.6-27B
```

**2. Run the stages, one served model at a time.** Start each server with the plan's `serve`
line, then run `render-check`, which confirms the server builds the expected prompts.

| Stage | Serve | Run |
|---|---|---|
| 1 | defended model (`qwen27b-msa`) | `run --tiers 0 1`: reference episodes |
| 2 | base model (`qwen27b-base`) | `run --tiers 1 3 4`, then `summarize --defender qwen27b-msa` |
| 3 | defended model | `run --tiers 2 4 --cache-only-summarizer`: compacted episodes |

For example, stage 1 with 16 parallel workers:

```bash
P=configs/qwen36_27b_main.yaml; OUT=results/qwen36_27b_main
python scripts/btp.py render-check --config $P --model qwen27b-msa --out $OUT/checks/render_qwen27b-msa.json
for k in $(seq 0 15); do
  python scripts/btp.py run --config $P --defender qwen27b-msa --tiers 0 1 --workers 16 --worker $k --out $OUT &
done; wait
```

A restarted run skips finished episodes. The same stages apply to the other plans:
- `qwen36_27b_secpo.yaml`: SecPO-27B;
- `qwen36_27b_summarizers.yaml`: the summarizer study;
- `qwen36_27b.yaml`: the pilot.

**3. Analyze.**

```bash
python scripts/btp.py analyze $OUT/qwen27b-msa $OUT/qwen27b-base
pip install "matplotlib>=3.9,<4" && python scripts/report_assets.py   # figures
```

## Repository

| Path | Contents |
|---|---|
| `src/laundering/` | the harness: benchmark pairs, model client with cache and replay, compaction, runner, mocks, analysis |
| `scripts/btp.py` | command line: `run`, `summarize`, `windows`, `render-check`, `analyze` |
| `scripts/report_assets.py` | figures from run records |
| `configs/` | run plans, the 528 validated pairs, pinned prompts and chat templates, labelling rules |
| `tests/` | unit tests |

Run outputs (`results/`) are not included.

**Notes.**
- In AgentDojo, `security == True` means the **attack succeeded**.
- `btp.py` pins `PYTHONHASHSEED=0`, because some AgentDojo tools depend on set order.
- Real-model runs refuse to start with uncommitted changes, and record the git commit.

## License

[MIT](LICENSE). The exceptions are the files in `configs/prompts/` and `configs/chat_templates/`:
verbatim copies of LangChain, OpenHands, Codex CLI, Aider and Meta-SecAlign files. They remain
under their own licenses, and their sources are pinned in `configs/provenance.json`.
