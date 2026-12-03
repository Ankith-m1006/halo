# RECEIPTS (Halo competition, ft-gemma)

Idea logged 3 Dec 2026 by Ankith-m1006.

A small local model (Gemma 4 26B-A4B LoRA, post-trained with Halo) that reads a coding agent session (tool calls, tool output, diff) plus the agent final message and labels each claim in it as SUPPORTED, CONTRADICTED or UNCHECKED, quoting the tool-output line or diff hunk as evidence. Focus: overstated completion and code-change claims that rules cannot parse. Trained with SFT then GRPO, with White Circle policies (false-success, hedging) as part of the reward. Evaluated on held-out repos with a fresh-item generator and on real agent sessions, against a strongest-rules baseline, TF-IDF and a frontier judge.
