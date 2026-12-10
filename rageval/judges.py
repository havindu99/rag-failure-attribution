"""Automatic judges used for generation metrics.

NLIJudge   - DeBERTa-v3 NLI cross-encoder. Premise = retrieved chunk, hypothesis = a claim from the answer.
             Gives P(entailment) / P(contradiction). Fully local and deterministic.
LLMJudge   - optional: a strong LLM (Claude / GPT) grades faithfulness & correctness. Not used offline.
"""
from __future__ import annotations
import re, json, os
import numpy as np


class NLIJudge:
    def __init__(self, model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", max_len: int = 384):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(2)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).eval()
        self.max_len = max_len
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = lab["entailment"], lab["contradiction"]
        self._cache: dict = {}

    def probs(self, premises: list[str], hypothesis: str, batch: int = 8) -> np.ndarray:
        """Return array [n,3] of softmax probs (cols = model label order) for each premise."""
        out = []
        for i in range(0, len(premises), batch):
            key = (tuple(premises[i:i + batch]), hypothesis)
            if key not in self._cache:
                enc = self.tok(premises[i:i + batch], [hypothesis] * len(premises[i:i + batch]),
                               truncation="only_first", max_length=self.max_len, padding=True, return_tensors="pt")
                with self.torch.no_grad():
                    self._cache[key] = self.torch.softmax(self.model(**enc).logits, -1).numpy()
            out.append(self._cache[key])
        return np.concatenate(out) if out else np.zeros((0, 3))

    def entail_contra(self, premises: list[str], hypothesis: str) -> tuple[float, float]:
        """Max entailment prob and max contradiction prob over the premises (claim supported by ANY chunk)."""
        if not premises:
            return 0.0, 0.0
        p = self.probs(premises, hypothesis)
        return float(p[:, self.i_ent].max()), float(p[:, self.i_con].max())


class LLMJudge:
    """Optional LLM-as-judge (needs ANTHROPIC_API_KEY). Returns JSON verdicts. See docs in README."""
    PROMPT = """You are grading a RAG system. Context passages:\n{ctx}\n\nQuestion: {q}\nGold answer: {gold}\nSystem answer: {ans}\n
Return JSON only: {{"faithful": true|false (every claim supported by the passages),
"correct": true|false (matches the gold answer, or correctly abstains when the gold says unanswerable),
"unsupported_claims": [..]}}"""

    def __init__(self, model="claude-sonnet-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    def grade(self, q, gold, ans, ctx):
        r = self.client.messages.create(model=self.model, max_tokens=300, temperature=0,
                                        messages=[{"role": "user", "content": self.PROMPT.format(
                                            ctx="\n".join(f"[{i+1}] {c}" for i, c in enumerate(ctx)), q=q, gold=gold, ans=ans)}])
        m = re.search(r"\{.*\}", r.content[0].text, re.S)
        return json.loads(m.group(0)) if m else {}
