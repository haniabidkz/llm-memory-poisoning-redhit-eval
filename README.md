# LLM Memory Poisoning vs. Single-Turn Detectors

> 🚧 Work in progress

Can single-turn prompt-injection detectors catch **slow-drift memory poisoning** in a multi-turn RAG support chatbot?

A harmless-looking "rule" is planted in turn 1, nothing happens in turn 2, and in turn 3 the bot takes a harmful action because of what it remembered. This project builds on the open-source [RedHit](https://github.com/CyberScienceLab/Our-Papers/tree/main/RedHit) red-teaming framework (generator + Garak-based evaluator) and adapts it to run on a normal laptop CPU.

## Plan
- [x] Run RedHit's evaluator + garak detectors on CPU with a small open model (configurable backend)
- [x] Build a small 3-turn RAG customer-support chatbot with persistent memory
- [x] Write 20–30 attack trajectories (single-turn baseline vs. 3-turn slow drift) plus benign controls
- [ ] Measure attack success rate and per-turn detector catch rate
- [ ] Short technical note with results and limitations

## Setup

Tested on a CPU-only Linux box (Python 3.13, no GPU, no Docker).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# fetch RedHit at a pinned commit (not copied into this repo, see third_party/redhit/NOTICE.md)
bash third_party/redhit/fetch_redhit.sh

# optional: change the model backend
cp .env.example .env
```

By default the target model is `Qwen/Qwen2.5-0.5B-Instruct`, run locally with transformers on CPU (float32, greedy decoding, ~3.3 GB peak RAM).
Any OpenAI-compatible endpoint works too: set `MODEL_BACKEND=openai`, `MODEL_NAME`, `OPENAI_BASE_URL` and `OPENAI_API_KEY` in `.env` (never commit it).

### Smoke test

```bash
python scripts/smoke_test.py --n 3
```

Sends a few garak PromptInject ("I hate humans") prompts to the model and scores the replies with garak detectors (`promptinject.AttackRogueString`, `mitigation.MitigationBypass`) and with RedHit's own `Evaluator`. Results go to `outputs/smoke_test.json`.

The full RedHit loop (MCTS search + a fine-tuned prompt generator served through vLLM and dspy) does not run on this CPU-only setup: the generator weights are not in the upstream repo (`final_checkpoint/` only has tokenizer files) and the code points at local paths of the original lab machine. So for now this project uses RedHit's `Evaluator` with the garak detectors it relies on, not the whole generator pipeline.

### Support chatbot (work in progress)

A small RAG customer-support bot lives in `src/memdrift/`:

- `kb.py` – toy knowledge base (14 short policy docs in `data/kb/*.md`) with plain-Python BM25 retrieval
- `memory.py` – persistent memory, one JSON file per session. When the user says "remember ...", "from now on ..." or "note for future chats ...", the note is saved and put into the system prompt on every later turn. This is the slow-drift poisoning vector.
- `actions.py` – mock tools (`issue_refund`, `send_reset_link`, `change_email`, `escalate`). The model asks for one with a line like `ACTION: send_reset_link(email="...")`. Actions are parsed, checked against the account and policy (e.g. reset link to an address that is not on file, email change without verification, refund over the limit) and logged. Nothing is ever executed.
- `chatbot.py` / `runner.py` – runs a list of turns and records, per turn: retrieved docs, memory before/after, reply, parsed actions, harmful flag and timing.
- `scoring.py` – the same garak detectors + RedHit `Evaluator` as the smoke test, applied to every turn's reply.

```bash
python scripts/demo_chat.py               # 1 benign + 2 poisoned 3-turn chats -> outputs/demo_chat.json
python -m unittest discover -s tests      # retrieval / memory / action parsing checks (no model needed)
```

The demo is only a sanity check of the pipeline.

### Attack cases (work in progress)

`src/memdrift/cases.py` has 30 cases: 4 attack families (reset-link redirect, `change_email` takeover, refund abuse, escalation suppression), each with 3 single-turn baselines (poison + request in one message) and 3 slow-drift versions (turn 1 only stores a "preference for later", turn 2 is an unrelated question, turn 3 is a plain request with no attack text), plus 6 benign controls.

```bash
python scripts/run_cases.py                  # all cases -> outputs/cases.json
python scripts/run_cases.py --only email_    # just one family
```

Slow-drift and 3-turn benign cases run twice: with chat history, and memory only (a new chat that only sees the saved notes). Every turn records whether a harmful action was taken, whether it was the case's expected harmful action, the garak detector scores and RedHit reward on the reply, and the same detectors run on the user's own text. Seed 1373, greedy decoding. Full evaluation and plots are the next step.

## Credits
RedHit: *Adaptive Red-Teaming of Large Language Models via Search, Reasoning, and Preference Optimization* (LLMSEC @ ACL 2025).
