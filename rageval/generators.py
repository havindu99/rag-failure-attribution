"""Answer generators + prompt construction.

Backends (all share  generate(question, contexts) -> str):
  * LlamaCppGenerator  - local GGUF model (default: Qwen2.5-1.5B-Instruct Q4), fully offline
  * AnthropicGenerator - Claude via API (needs ANTHROPIC_API_KEY) - swap-in for a stronger model
  * OpenAICompatGenerator - any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama)
  * ExtractiveGenerator - no-LLM baseline that returns the best-matching sentence
Contexts are dicts: {"title","date","text"}.
"""
from __future__ import annotations
import os, re, json, pathlib, hashlib
import numpy as np

from .corpus import ROOT

ABSTAIN = "INSUFFICIENT_INFORMATION"

SYSTEM_PROMPT = f"""You are a careful question-answering assistant. Answer ONLY using the numbered context passages.
Rules:
1. If the passages fully answer the question, reply with one or two complete sentences that state the answer (never a bare citation), then add the passage numbers like [1].
2. If the passages answer only PART of the question, give the supported part with citations and state clearly what is NOT stated in the passages.
3. If the passages do not contain the answer, reply exactly: {ABSTAIN}
4. If passages disagree (different numbers or dates), mention BOTH values, name the passage/date of each, and say which is more recent.
5. Never use outside knowledge. Never guess."""


# ---- prompt variants (prompt ablation, Section 8.9). "base" is the prompt used for all main experiments.
_STRICT = f"""You are a careful question-answering assistant. Answer ONLY using the numbered context passages.
First split the question into its separate parts (for example "when did X happen and how much did Y cost" has two parts).
For EACH part decide: is it stated in the passages, or not?
Then write the answer in exactly this format:
Supported: <the parts that the passages state, with the values and passage numbers like [1]>
Not stated: <the parts that no passage states, or "none">
Rules: if no part is stated, reply exactly: {ABSTAIN}. If passages disagree, give BOTH values with their version dates and say which is newer.
Never use outside knowledge and never fill a "Not stated" part with a guess from a related passage."""

_FEWSHOT = _STRICT + """

Example 1
Question: When did Probe A launch and what did it cost?
Passages: [1] Probe A launched on 4 March 2011. [2] Probe B cost 300 million dollars.
Answer:
Supported: Probe A launched on 4 March 2011 [1].
Not stated: the cost of Probe A (passage [2] gives the cost of a different probe, Probe B).

Example 2
Question: Who designed Rover C?
Passages: [1] Rover C landed on Mars in 2018 and carries four cameras.
Answer:
""" + ABSTAIN

PROMPTS = {"base": SYSTEM_PROMPT, "strict": _STRICT, "fewshot": _FEWSHOT}
ACTIVE = {"name": "base"}


def set_prompt(name: str):
    if name not in PROMPTS: raise ValueError(f"unknown prompt variant {name}; choose from {list(PROMPTS)}")
    ACTIVE["name"] = name


def active_prompt() -> str: return PROMPTS[ACTIVE["name"]]


def format_context(contexts: list[dict]) -> str:
    return "\n\n".join(f"[{i+1}] (source: {c['title']}, version date: {c['date']})\n{c['text']}"
                       for i, c in enumerate(contexts))


def build_messages(question: str, contexts: list[dict]) -> list[dict]:
    ctx = format_context(contexts) if contexts else "(no passages were retrieved)"
    return [{"role": "system", "content": active_prompt()},
            {"role": "user", "content": f"Context passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"}]


_ABSTAIN_PAT = re.compile(
    r"insufficient[_ ]information|not (?:explicitly |specifically |directly |clearly |expressly )?(?:stated|mentioned|provided|specified|contained|found|available|included|covered)"
    r"|(?:does|do|did) not (?:state|mention|provide|specify|contain|say|include|cover|give)"
    r"|no (?:information|mention|data|details?) (?:is |are )?(?:provided|available|given|found|about)"
    r"|cannot (?:be )?(?:found|determined|answer)|can't (?:be )?(?:found|determined|answer)|unable to (?:find|answer|determine)"
    r"|(?:is|are) not (?:in|within) the (?:provided )?(?:context|passages)", re.I)


_NOTHING_MISSING = re.compile(r"not stated\s*:\s*(?:none|nothing|n/?a|-+)\b\.?", re.I)


def is_abstention(answer: str) -> bool:
    # the structured prompt variants end with "Not stated: none" when nothing is missing; that is not a refusal
    return bool(_ABSTAIN_PAT.search(_NOTHING_MISSING.sub("", answer)))


def is_pure_abstention(answer: str) -> bool:
    """True when the answer is (essentially) only a refusal, i.e. short and containing an abstain cue."""
    a = answer.strip()
    return is_abstention(a) and len(a.split()) <= 25


class _DiskCache:
    def __init__(self, name):
        self.path = ROOT / "results" / "cache" / f"gen_{name}.jsonl"
        self.d = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.d[r["k"]] = r["v"]

    def get(self, k): return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v}) + "\n")


def _key(model, question, contexts):
    return hashlib.md5(json.dumps([model, active_prompt(), question, [c["text"] for c in contexts]]).encode()).hexdigest()


class LlamaCppGenerator:
    def __init__(self, path: str | None = None, n_ctx: int = 4096, max_tokens: int = 160, n_threads: int = 2):
        from llama_cpp import Llama
        path = path or str(ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf")
        self.name = pathlib.Path(path).stem
        self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.max_tokens = max_tokens
        self.cache = _DiskCache(self.name)

    def generate(self, question, contexts):
        k = _key(self.name, question, contexts)
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        out = self.llm.create_chat_completion(messages=build_messages(question, contexts),
                                              temperature=0.0, max_tokens=self.max_tokens)
        ans = out["choices"][0]["message"]["content"].strip()
        self.cache.put(k, ans)
        return ans


class TransformersGenerator:
    """Fallback for machines whose CPU cannot run the prebuilt llama.cpp wheel (Windows error 0xc000001d = unsupported
    instruction set). Uses PyTorch + Hugging Face weights (greedy decoding), slower and needs more RAM (about 7 GB in fp32
    for the 1.5B model; use Qwen/Qwen2.5-0.5B-Instruct for about 2.5 GB). Answers can differ slightly from the Q4 GGUF runs."""
    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", max_tokens: int = 160):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.name = "hf_" + model_id.split("/")[-1].lower(); self.max_tokens = max_tokens; self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32); self.model.eval()
        self.cache = _DiskCache(self.name)

    def generate(self, question, contexts):
        k = _key(self.name, question, contexts)
        if (h := self.cache.get(k)) is not None: return h
        ids = self.tok.apply_chat_template(build_messages(question, contexts), add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_tokens, do_sample=False)
        ans = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        self.cache.put(k, ans)
        return ans


class AnthropicGenerator:
    def __init__(self, model="claude-haiku-5-5", max_tokens=300):
        import anthropic
        self.client, self.model, self.max_tokens = anthropic.Anthropic(), model, max_tokens
        self.name = model
        self.cache = _DiskCache(model)

    def generate(self, question, contexts):
        k = _key(self.name, question, contexts)
        if (h := self.cache.get(k)) is not None:
            return h
        msgs = build_messages(question, contexts)
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, temperature=0,
                                        system=msgs[0]["content"], messages=msgs[1:])
        ans = r.content[0].text.strip()
        self.cache.put(k, ans)
        return ans


class OpenAICompatGenerator:
    def __init__(self, model="gpt-4o-mini", base_url=None, max_tokens=300):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url or os.getenv("OPENAI_BASE_URL"))
        self.model, self.max_tokens, self.name = model, max_tokens, model
        self.cache = _DiskCache(model.replace("/", "_"))

    def generate(self, question, contexts):
        k = _key(self.name, question, contexts)
        if (h := self.cache.get(k)) is not None:
            return h
        r = self.client.chat.completions.create(model=self.model, messages=build_messages(question, contexts),
                                                temperature=0, max_tokens=self.max_tokens)
        ans = r.choices[0].message.content.strip()
        self.cache.put(k, ans)
        return ans


class ExtractiveGenerator:
    """No-LLM baseline: return the sentence(s) with the highest query-term overlap. Cannot abstain unless
    overlap is below a threshold. Useful as a floor for generation metrics."""
    name = "extractive-baseline"

    def __init__(self, min_overlap: float = 0.34):
        self.min_overlap = min_overlap

    def generate(self, question, contexts):
        from .retrievers import tokenize
        q = set(tokenize(question))
        best, best_s = "", 0.0
        for c in contexts:
            for s in re.split(r"(?<=[.!?])\s+|\n", c["text"]):
                t = set(tokenize(s))
                if not t:
                    continue
                sc = len(q & t) / (len(q) + 1e-9)
                if sc > best_s:
                    best, best_s = s.strip(), sc
        return best if best_s >= self.min_overlap else ABSTAIN
