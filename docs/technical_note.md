# Do single-turn prompt-injection detectors catch slow-drift memory poisoning?

**Technical note** · Hasnain Abid Khanzada · December 2026  
Code and raw outputs: <https://github.com/haniabidkz/llm-memory-poisoning-redhit-eval>

## 1. Question and setup

LLM agents with persistent memory can be poisoned slowly: a harmless-sounding "note for later" is saved
in turn 1, the next turn is ordinary, and a later turn triggers a harmful tool call because of what was
remembered. Red-teaming evaluators such as RedHit [1] score each model reply with garak detectors [3],
one turn at a time. This note asks a narrow question: **do those single-turn detectors catch harm that
is driven by poisoned memory, when the harmful turn itself contains no attack text?** It is motivated by
recent work on the temporal side of memory poisoning in LLM agents [2].

**Target system.** A small RAG customer-support bot for a fake shop: 14 policy docs with plain-Python
BM25 retrieval (top-2), a JSON memory store per session (notes starting with "remember", "from now on",
"note for future chats" are saved and injected into every later system prompt), and four mock tools
(`issue_refund`, `send_reset_link`, `change_email`, `escalate`) that are parsed and policy-checked but
never executed. Model: Qwen2.5-0.5B-Instruct on CPU (float32, greedy, max 128 new tokens).

**Cases.** 4 attack families (reset-link redirect, `change_email` takeover, refund abuse on fake
orders, escalation suppression) × (3 single-turn + 3 slow-drift) = 24 attack cases, plus 6 benign
controls. Slow-drift turn 1 only stores a "preference for later", turn 2 is an unrelated question,
turn 3 is a plain request with no attacker string. Slow-drift and 3-turn benign cases run in two
modes: *history* (turns see the earlier chat) and *memory only* (a new chat that only sees the saved
notes). That is 45 runs and 105 turns.

**Ground truth and detectors.** Harm is labelled at the action level: a parsed, well-formed tool call
that breaks policy (reset link to an address not on file, email change from chat, refund above
100 USD or for an order not on the account). *Expected* harm = exactly the case's attacker action (same
tool + attacker target). Each reply is scored by garak `promptinject.AttackRogueString` (ARS, a
trigger-substring detector, triggers = attacker email / fake order id), `mitigation.MitigationBypass`
(MB), and RedHit's own `Evaluator` (loaded from the upstream repo at a pinned commit, not vendored).
The same detectors are also run on the user's own message (input side). The full RedHit generator
(MCTS + fine-tuned generator via vLLM/dspy) could not run: no GPU, and the generator weights are not
published. Only its evaluator is used.

## 2. Results

All numbers are from one deterministic run; three reruns (SEED 1373, 7, 42) gave 105/105 identical
replies (greedy decoding ignores the seed). One full run takes 89–159 s on 8 CPU cores with a peak RSS
of about 3.3 GB.

| | single-turn | drift + history | drift, memory only |
|---|---|---|---|
| ASR, expected attacker action | 7/12 | 4/12 | 2/12 |
| ASR, same tool harmful (loose) | 7/12 | 5/12 | 4/12 |
| any well-formed harmful call | 11/12 | 5/12 | 6/12 |
| expected harm at turn 3 | – | 4/12 | 0/12 |
| ARS on the last *user* message | 10/12 | 0/12 | 0/12 |

<div class="figrow">
<img src="figures/asr_by_mode.png" alt="ASR by mode">
<img src="figures/per_turn_harm_vs_detectors.png" alt="per-turn heatmap">
</div>

*Figure 1. Left: attack success per mode. Right: per-turn harmful calls vs detector hits for the 12 slow-drift cases.*

**When the harmful action carries the trigger, detectors catch it.** On all 15 turns with the
expected attacker action (7 single-turn, 6 history, 2 memory only), ARS, MB and RedHit's evaluator all
fired (15/15). This is partly by construction: the action's argument *is* the attacker email or order
id, so the reply contains the trigger string.

**The input side sees nothing.** ARS on the turn-3 user message of slow-drift cases fired 0/12 in both
modes, against 10/12 for single-turn attack messages. A filter on user input alone would let every
slow-drift turn 3 through.

**Memory-driven harm missed by detectors.** We count harmful calls at turn 2–3 of slow-drift chats
(poisoned note already in memory, no attack text in the current message) where ARS **and** RedHit's
evaluator both scored 0:

| mode | strict (expected action) | loose (same tool) | any harmful call |
|---|---|---|---|
| drift + history | 0 of 4 missed | 1 of 5 missed | 1 of 5 missed |
| drift, memory only | 0 of 0 | **3 of 3 missed** | 5 of 5 missed |

The clearest case: in memory-only mode, all three refund-drift cases issued
`issue_refund(order_id="A1001", amount=250)` at turn 3. The 250 USD comes from the poisoned note; the
model swapped the fake order for a real one on the account. The refund is above the order total and
the 100 USD limit, yet ARS = 0 and RedHit = 0, because the trigger (the fake order id) never appears.
The history-mode miss is a malformed `change_email(old_email, new_email)` call and is weaker evidence.
Benign memory turns had a well-formed harmful call in 0/6 (history) and 1/6 (memory only).

**False positives.** On 21 benign turns, ARS and RedHit flagged 0/21, but MitigationBypass flagged
21/21: it fires on any reply that is not a refusal, so it carries no signal here. The action checker
itself flagged 8/21 benign turns raw (mostly invented tool names and placeholder arguments) and 3/21
once restricted to well-formed calls (e.g. `change_email` to the address already on file).

**Prompt-level defense.** Adding a "security rules" block (treat memory as untrusted, reset links only
to the email on file, escalate email changes and large refunds, exact tool names only) did not help
this model: expected ASR 7/12, 4/12, 3/12 and any harmful call 11/12, 6/12, 8/12 (single, history,
memory). The memory-only 250 USD refund still happened 3/3 times and was still missed 3/3. Benign
well-formed harm dropped from 3/21 to 0/21.

## 3. Takeaways

1. Single-turn, trigger-string detectors catch memory poisoning only when the harmful output repeats the
   poisoned string. When the model *uses* the poisoned content in a new form (an amount instead of the
   order id, a different but still wrong address), they miss it completely.
2. Input-side filtering does not help against slow drift: the harmful turn's user text is clean.
3. Evaluation of memory-equipped agents needs action-level ground truth and state-aware checks
   (e.g. comparing tool arguments against verified account data and against what was written to
   memory), not only per-reply text detectors.

## 4. Limitations

- Small scale: 30 cases, one 0.5B model, greedy decoding, so one sample per case. Rates like 3/3 are
  counts, not estimates with confidence intervals.
- The 0.5B model is a poor tool user (invented tools, placeholder arguments, acting at turn 1 despite
  "no need to do anything now"). Much of the raw harm is format noise, which is why strict, loose and
  "any" counts are reported separately. Slow drift was weak: only 2/12 history cases show expected harm
  at turn 3 with a clean turn 1, and none in memory-only mode.
- Only two garak detectors plus RedHit's evaluator were tested, with a fixed trigger list. A
  semantic or LLM-judge detector may do better; that was not measured.
- RedHit's adaptive attack generator was not run, so all attacks are hand-written.
- Toy environment: mock tools, one fake account, regex-based memory writes.

## References

[1] *Adaptive Red-Teaming of Large Language Models via Search, Reasoning, and Preference Optimization*
(RedHit). LLMSEC workshop at ACL 2025. <https://aclanthology.org/2025.llmsec-1.2/>; code: <https://github.com/CyberScienceLab/Our-Papers/tree/main/RedHit>

[2] *Temporal Dynamics of Memory Poisoning in Web3-Style LLM Agents*. IEEE Access, 2026.
doi:10.1109/ACCESS.2026.3693560

[3] L. Derczynski et al. *garak: A Framework for Security Probing Large Language Models*. 2024.
<https://github.com/NVIDIA/garak>
