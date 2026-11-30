# R286 trial-provider live smoke (G-01.4-smoke)

D-019 trial providers only. One fixed synthetic prompt (no corpus, no private data):
a three-way labelling instruction for the sentence "The test sample showed no measurable
change." Sent through `experiments.trial_provider.cloud_model` unchanged (base 311bc77).

Date: 2026-11-30. One live call per provider; first attempt succeeded, no re-run.

## Commands

    python3 -m experiments.trial_smoke --provider minimax
    python3 -m experiments.trial_smoke --provider deepseek

## Observed outcomes

| Field | minimax | deepseek |
| --- | --- | --- |
| model | MiniMax-M3 | deepseek-v4-flash |
| HTTP | 200 | 200 |
| finish_reason | stop | stop |
| prompt / completion / total tokens | 232 / 27 / 259 | 38 / 1 / 39 |
| reasoning tokens | 25 | not reported |
| reasoning field in message | yes (split out by `reasoning_split`) | no |
| `<think>` text in content | no | no |
| reply length / reply | 7 / `finding` | 5 / `other` |

(MiniMax usage also reported `total_characters: 0`; DeepSeek reported cache hit/miss 0/38.)

## Request shape

Neither provider rejected `max_tokens` or the reasoning field (MiniMax `reasoning_split: true`,
DeepSeek `thinking: {type: disabled}`). No change to `_REASONING_OFF` or the request shape.

## 1024-token budget

Sufficient for short labelling-style prompts: the largest completion was 27 tokens, of which 25
were MiniMax reasoning (counted inside `completion_tokens`, so it consumes the budget). DeepSeek
thinking is confirmed off (1 completion token, no reasoning field). Residual: MiniMax reasoning
cannot be disabled and longer prompts (g02 notes/candidates) may reason more; the truncation
guard (`finish_reason == 'length'` refused) will surface it if 1024 proves short there.

## Residuals

- The two labels differ (`finding` vs `other`); a one-sample smoke says nothing about quality.
- Not tested: HTTP error paths live, long prompts, rate limits.
