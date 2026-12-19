"""PCAR-RAG retrieval timing for causal language models (Section 3)."""

from __future__ import annotations

import math
import string
import unicodedata
from dataclasses import dataclass

import spacy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.cache_utils import DynamicCache


CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}
EPSILON = 1e-10
BETA = 0.9
ANSWER_MARKER = "\nAnswer:"


@dataclass
class Counter:
    retrieve: int = 0
    generate: int = 0
    hallucinated: int = 0
    token: int = 0
    sentence: int = 0

    def calc(self, previous):
        return {
            f"{key}_count": value - getattr(previous, key)
            for key, value in vars(self).items()
        }


@dataclass(frozen=True)
class EntropyTrend:
    """Only accepted tokens advance the history. The first two have m_t = 0."""

    entropy: float | None = None
    difference: float | None = None
    value: float = 0.0

    def next(self, entropy):
        difference = None if self.entropy is None else entropy - self.entropy
        value = 0.0
        if self.difference is not None:
            second_difference = difference - self.difference
            value = BETA * second_difference + (1 - BETA) * self.value
        return EntropyTrend(entropy, difference, value)


def word_ranges(tokens, special_tokens):
    """Half-open context spans for SentencePiece and byte-level BPE."""
    spans = []
    boundary = True
    for i, token in enumerate(tokens):
        surface = token.lstrip("▁Ġ")
        if (token in special_tokens or not surface.strip()
                or all(c in "Ċĉč" for c in surface)
                or surface in {"<0x0A>", "<0x0D>", "<0x09>"}):
            boundary = True
            continue
        punct = all(c in string.punctuation or unicodedata.category(c).startswith("P")
                    for c in surface)
        if boundary or punct or token.startswith(("▁", "Ġ")):
            spans.append((i, i + 1))
        else:
            spans[-1] = (spans[-1][0], i + 1)
        boundary = punct
    return spans


def word_attention(token_weights, spans):
    """Sum context subwords, then normalize and compute D_t with divisor n."""
    if not spans:
        return token_weights.new_empty(0), 0.0
    # Wider accumulation keeps small words near the end of a long prefix.
    weights = token_weights.double()
    bounds = torch.as_tensor(spans, device=weights.device)
    cumulative = torch.cat((weights.new_zeros(1), weights.cumsum(dim=0)))
    pooled = (cumulative[bounds[:, 1]] - cumulative[bounds[:, 0]]).float()
    normalized = pooled / (pooled.sum() + EPSILON)
    return normalized, normalized.std(correction=0).item()


def retrieval_score(dispersion, trend, content_word):
    return dispersion * trend * int(content_word)


class Generator:
    def __init__(self, model_name_or_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, device_map="balanced", attn_implementation="eager"
        ).eval()

    def decode(self, ids):
        return self.tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def propose(self, ids, limit):
        """Greedy proposals. Only the prefix before the first trigger is committed."""
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, (tuple, list)) else eos
        config = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True,
            max_new_tokens=limit, eos_token_id=eos, pad_token_id=pad,
        )
        inputs = torch.tensor([ids], device=self.model.device)
        sequence = self.model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            generation_config=config,
        )
        proposed = sequence[0, len(ids):].tolist()
        stops = eos if isinstance(eos, (tuple, list)) else (eos,)
        if proposed and proposed[-1] in stops:
            proposed.pop()
        return proposed

    def prediction_rows(self, context, proposed):
        """Replay causally. Row |context| + i - 1 predicts proposed[i]."""
        if not proposed:
            return
        # Prefill without retaining attention matrices for the whole prompt.
        # Replay short blocks to bound the number of live query rows per layer.
        cache = DynamicCache()
        device = self.model.device
        for start in range(0, len(context) - 1, 512):
            chunk = context[start:min(start + 512, len(context) - 1)]
            cache = self.model(
                input_ids=torch.tensor([chunk], device=device),
                past_key_values=cache, use_cache=True, output_attentions=False,
                return_dict=True,
            ).past_key_values

        shifted = context[-1:] + proposed[:-1]
        for start in range(0, len(shifted), 16):
            chunk = shifted[start:start + 16]
            result = self.model(
                input_ids=torch.tensor([chunk], device=device),
                past_key_values=cache, use_cache=True, output_attentions=True,
                return_dict=True,
            )
            if not result.attentions or result.attentions[-1] is None:
                raise RuntimeError("PCAR-RAG needs the final decoder layer's attention weights.")
            cache = result.past_key_values
            attention = result.attentions[-1][0].mean(dim=0, dtype=torch.float32)
            probs = result.logits[0].float().softmax(dim=-1)
            entropies = torch.special.entr(probs).sum(dim=-1).tolist()
            del result, probs
            for j, entropy in enumerate(entropies):
                length = len(context) + start + j
                if attention.shape[-1] < length:
                    raise RuntimeError("Attention does not cover the full preceding context.")
                yield proposed[start + j], entropy, attention[j, :length]


class PCARRAG:
    def __init__(self, args):
        from retriever import BM25

        self.threshold = float(args.hallucination_threshold)
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("hallucination_threshold must be finite and nonnegative")
        if getattr(args, "thres_abs", False):
            raise ValueError("PCAR-RAG uses signed scores. Set thres_abs to false.")
        self.check_real_words = getattr(args, "check_real_words", True)
        self.retrieve_topk = getattr(args, "retrieve_topk", 3)
        self.keep = getattr(args, "retrieve_keep_top_k", None)
        self.ratio = getattr(args, "retrieve_keep_ratio", None)
        self.max_tokens = args.generate_max_length
        self.generator = Generator(args.model_name_or_path)
        self.tokenizer = self.generator.tokenizer
        self.special_tokens = set(self.tokenizer.all_special_tokens)
        self.retriever = BM25(getattr(args, "es_index_name", "wiki"))
        self.nlp = spacy.load("en_core_web_sm")
        self.counter = Counter()

    def _prompt(self, original, evidence):
        prompt = original
        if evidence:
            passages = "\n".join(f"[{i}] {doc}" for i, doc in enumerate(evidence, 1))
            prompt += "\nContext:\n" + passages
        return self.tokenizer.encode(prompt + ANSWER_MARKER, add_special_tokens=True)

    def _content_word(self, prefix, candidate):
        # Tag the candidate in its own left context, never in the proposed suffix.
        if candidate.startswith(prefix) and not candidate[len(prefix):].strip():
            return False
        doc = self.nlp(candidate)
        return bool(len(doc) and doc[-1].pos_ in CONTENT_POS)

    def _retrieve_query(self, question, ids, spans, weights):
        """QFS: select highly attended content words and restore context order."""
        words = [self.generator.decode(ids[a:b]).strip() for a, b in spans]
        starts = {t.idx for t in self.nlp(" ".join(words)) if t.pos_ in CONTENT_POS}
        offset = 0
        candidates = []
        for i, word in enumerate(words):
            if word and offset in starts:
                candidates.append(i)
            offset += len(word) + 1
        keep = self.keep
        if keep is None and self.ratio is not None:
            keep = int(len(candidates) * self.ratio)
        values = weights.tolist()
        ranked = sorted(candidates, key=values.__getitem__, reverse=True)[:keep]
        return " ".join(words[i] for i in sorted(ranked)) or question

    @torch.inference_mode()
    def inference(self, question, demo, case):
        task = (case or "").rstrip().removesuffix(ANSWER_MARKER) or f"Question: {question}"
        original = "\n".join([example["case"] for example in demo] + [task])
        evidence = {}  # Ordered set of passages, local to this question.
        accepted = []
        text = ""
        trend = EntropyTrend()
        retrieved_at = None

        while len(accepted) < self.max_tokens:
            prompt = self._prompt(original, evidence)
            context = prompt + accepted
            limit = self.max_tokens - len(accepted)
            window = getattr(self.generator.model.config, "max_position_embeddings", None)
            if window:
                limit = min(limit, window - len(context))
                if limit <= 0:
                    raise ValueError("Full context exceeds the model window. Reduce fewshot or input length.")
            proposed = self.generator.propose(context, limit)
            self.counter.generate += 1
            tokens = self.tokenizer.convert_ids_to_tokens(context)
            retry = False
            for token_id, entropy, attention in self.generator.prediction_rows(context, proposed):
                candidate = self.generator.decode(accepted + [token_id])
                if "\n" in candidate:
                    final_text = candidate.split("\n", 1)[0]
                    if final_text != text:
                        accepted.append(token_id)
                    text = final_text
                    break

                spans = word_ranges(tokens, self.special_tokens)
                weights, dispersion = word_attention(attention, spans)
                next_trend = trend.next(entropy)
                content = not self.check_real_words or self._content_word(text, candidate)
                score = retrieval_score(dispersion, next_trend.value, content)

                # Re-predict the interrupted position once with accumulated evidence.
                # Neither the rejected token nor its entropy enters the prefix.
                if len(accepted) != retrieved_at and score > self.threshold:
                    query = self._retrieve_query(question, prompt + accepted, spans, weights)
                    docs = self.retriever(query, topk=self.retrieve_topk)
                    evidence.update(dict.fromkeys(docs))
                    retrieved_at = len(accepted)
                    self.counter.retrieve += 1
                    self.counter.hallucinated += 1
                    retry = True
                    break

                accepted.append(token_id)
                tokens.append(self.tokenizer.convert_ids_to_tokens(token_id))
                text, trend = candidate, next_trend
            if not retry:
                break

        self.counter.token += len(accepted)
        if text.strip():
            self.counter.sentence += sum(1 for _ in self.nlp(text).sents)
        return text.strip()
