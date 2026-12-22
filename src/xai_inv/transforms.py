import hashlib
import json
import random
import re
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

WORD_TOKEN = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
MAX_NEW_TOKENS = 256
SAVE_EVERY = 20
WORDNET_POS = {"N": "n", "V": "v", "J": "a", "R": "r"}
SKIP_TAGS = {"NNP", "NNPS"}
SKIP_WORDS = {"be", "have", "do"}


def ensure_nltk(resource: str, package: str) -> None:
    import nltk

    try:
        nltk.data.find(resource)
    except LookupError:
        if not nltk.download(package, quiet=True):
            raise RuntimeError(f"Could not download the NLTK {package} resource") from None


class Augmenter(Protocol):
    def augment(self, text: str) -> list[str]: ...


class WordNetSynonymAugmenter:
    def __init__(
        self, fraction: float, pos_aware: bool = False, allowed_pos: tuple[str, ...] | None = None
    ):
        self.fraction = fraction
        self.pos_aware = pos_aware
        self.allowed_pos = frozenset(allowed_pos or WORDNET_POS)

    @staticmethod
    def _is_protected_word(word: str) -> bool:
        return word.isupper() or word.istitle() or any(char.isdigit() for char in word)

    @staticmethod
    def _synsets(word: str, pos: str | None = None) -> list:
        from nltk.corpus import wordnet

        try:
            return wordnet.synsets(word, pos)
        except LookupError:
            import nltk

            if not nltk.download("wordnet", quiet=True):
                raise RuntimeError("Could not download the NLTK WordNet corpus") from None
            return wordnet.synsets(word, pos)

    @staticmethod
    def _pos_tag(words: list[str]) -> list[str]:
        import nltk

        ensure_nltk("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng")
        return [tag for _, tag in nltk.pos_tag(words)]

    @classmethod
    def _candidates(cls, word: str) -> list[str]:
        candidates = {
            lemma.name()
            for synset in cls._synsets(word)
            for lemma in synset.lemmas()
            if lemma.name().isalpha() and lemma.name().lower() != word.lower()
        }
        return sorted(candidates)

    @classmethod
    def _pos_candidates(cls, word: str, tag: str) -> list[str]:
        pos = WORDNET_POS.get(tag[:1])
        lower = word.lower()
        if pos is None or tag in SKIP_TAGS or lower in SKIP_WORDS:
            return []
        synsets = cls._synsets(lower, pos)
        if not synsets:
            return []
        lemmas = synsets[0].lemmas()
        if lower not in {lemma.name().lower() for lemma in lemmas}:
            return []
        candidates = [
            lemma.name()
            for lemma in sorted(lemmas, key=lambda lemma: -lemma.count())
            if lemma.name().isalpha() and lemma.name().lower() not in SKIP_WORDS | {lower}
        ]
        return candidates[:1]

    def augment(self, text: str) -> list[str]:
        tokens = text.split()
        matches = [WORD_TOKEN.match(token) for token in tokens]
        if self.pos_aware:
            words = [
                match.group(2) if match else token
                for match, token in zip(matches, tokens, strict=True)
            ]
            tags = self._pos_tag(words)
        eligible = []
        for index, match in enumerate(matches):
            if match is None or len(match.group(2)) < 3:
                continue
            if self._is_protected_word(match.group(2)):
                continue
            if self.pos_aware:
                if tags[index][:1] not in self.allowed_pos:
                    continue
                candidates = self._pos_candidates(match.group(2), tags[index])
            else:
                candidates = self._candidates(match.group(2))
            if candidates:
                eligible.append((index, match, candidates))

        if not eligible:
            return []

        n_replacements = min(len(eligible), max(1, round(len(eligible) * self.fraction)))
        for index, match, candidates in random.sample(eligible, n_replacements):
            replacement = random.choice(candidates)
            original_word = match.group(2)
            if original_word.isupper():
                replacement = replacement.upper()
            elif original_word.istitle():
                replacement = replacement.title()
            tokens[index] = f"{match.group(1)}{replacement}{match.group(3)}"
        return [" ".join(tokens)]


def split_sentences(text: str) -> list[list[str]]:
    import nltk

    ensure_nltk("tokenizers/punkt_tab", "punkt_tab")
    paragraphs = [" ".join(p.split()) for p in PARAGRAPH_BREAK.split(text)]
    return [nltk.sent_tokenize(p) for p in paragraphs if p]


def rewrite_sentences(text: str, rewrite: Callable[[list[str]], list[str]]) -> str:
    paragraphs = split_sentences(text)
    sentences = [sentence for paragraph in paragraphs for sentence in paragraph]
    rewritten = rewrite(sentences)
    if len(rewritten) != len(sentences):
        raise ValueError(f"Got {len(rewritten)} rewritten sentences for {len(sentences)}")
    it = iter(rewritten)
    return "\n\n".join(" ".join(next(it) for _ in paragraph) for paragraph in paragraphs)


class Seq2SeqGenerator:
    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        batch_size: int = 16,
        prefix: str = "",
        **generate,
    ):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.prefix = prefix
        self.generate = generate
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[str]:
        return [candidates[0] for candidates in self.candidates(texts, n_candidates=1)]

    @torch.inference_mode()
    def candidates(self, texts: list[str], n_candidates: int) -> list[list[str]]:
        if n_candidates < 1:
            raise ValueError("n_candidates must be positive")
        if n_candidates > int(self.generate.get("num_beams", 1)):
            raise ValueError("n_candidates cannot exceed generate.num_beams")
        outputs = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                [self.prefix + text for text in texts[start : start + self.batch_size]],
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            generated = self.model.generate(
                **batch, **self.generate, num_return_sequences=n_candidates
            )
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            outputs.extend(
                [text.strip() for text in decoded[index : index + n_candidates]]
                for index in range(0, len(decoded), n_candidates)
            )
        return outputs


class BackTranslationAugmenter:
    def __init__(
        self,
        forward: Callable[[list[str]], list[str]],
        backward: Callable[[list[str]], list[str]],
    ):
        self.forward = forward
        self.backward = backward

    def augment(self, text: str) -> list[str]:
        return [rewrite_sentences(text, lambda sentences: self.backward(self.forward(sentences)))]


class ParaphraseAugmenter:
    def __init__(self, paraphrase: Seq2SeqGenerator, n_candidates: int = 1):
        self.paraphrase = paraphrase
        self.n_candidates = n_candidates

    def augment(self, text: str) -> list[str]:
        paragraphs = split_sentences(text)
        sentences = [sentence for paragraph in paragraphs for sentence in paragraph]
        if hasattr(self.paraphrase, "candidates"):
            candidates_by_sentence = self.paraphrase.candidates(sentences, self.n_candidates)
        elif self.n_candidates == 1:
            candidates_by_sentence = [[candidate] for candidate in self.paraphrase(sentences)]
        else:
            raise TypeError("Paraphrase generator does not support multiple candidates")
        outputs = []
        for candidate_index in range(self.n_candidates):
            rewritten = [candidates[candidate_index] for candidates in candidates_by_sentence]
            it = iter(rewritten)
            outputs.append(
                "\n\n".join(" ".join(next(it) for _ in paragraph) for paragraph in paragraphs)
            )
        return outputs


PAIR_COLUMNS = [
    "pair_id",
    "text_id",
    "label",
    "transformation",
    "original_text",
    "transformed_text",
    "transformed_candidates",
    "original_n_words",
    "transformed_n_words",
    "word_alignment",
    "transformation_status",
    "transformation_reason",
    "transform_hash",
]


def build_synonym_augmenter(
    fraction: float, pos_aware: bool = False, allowed_pos: tuple[str, ...] | None = None
) -> Augmenter:
    if not 0 < fraction <= 1:
        raise ValueError(f"synonyms.fraction must be in (0, 1], got {fraction}")
    return WordNetSynonymAugmenter(fraction, pos_aware, allowed_pos)


def synonym_pair(text: str, augmenter: Augmenter) -> dict[str, object]:
    original_words = text.split()
    candidates = augmenter.augment(text)
    if not candidates:
        return {
            "transformed_text": None,
            "transformed_candidates": None,
            "transformed_n_words": None,
            "word_alignment": None,
            "transformation_status": "rejected",
            "transformation_reason": "no_candidate",
        }

    transformed = candidates[0].strip()
    transformed_words = transformed.split()
    if transformed == text:
        reason = "unchanged"
    elif len(transformed_words) != len(original_words):
        reason = "word_count_changed"
    else:
        return {
            "transformed_text": transformed,
            "transformed_candidates": [transformed],
            "transformed_n_words": len(transformed_words),
            "word_alignment": list(range(len(original_words))),
            "transformation_status": "ok",
            "transformation_reason": None,
        }

    return {
        "transformed_text": transformed,
        "transformed_candidates": [transformed],
        "transformed_n_words": len(transformed_words),
        "word_alignment": None,
        "transformation_status": "rejected",
        "transformation_reason": reason,
    }


def rewrite_pair(text: str, augmenter: Augmenter) -> dict[str, object]:
    candidates = augmenter.augment(text)
    transformed = candidates[0].strip() if candidates else ""
    if not transformed:
        status, reason = "rejected", "no_candidate"
    elif transformed.split() == text.split():
        status, reason = "rejected", "unchanged"
    else:
        status, reason = "ok", None
    return {
        "transformed_text": transformed or None,
        "transformed_candidates": candidates or None,
        "transformed_n_words": len(transformed.split()) if transformed else None,
        "word_alignment": None,
        "transformation_status": status,
        "transformation_reason": reason,
    }


PAIR_BUILDERS = {
    "synonyms": synonym_pair,
    "backtranslation": rewrite_pair,
    "paraphrase": rewrite_pair,
}


def build_generator(model_name: str, params: DictConfig, prefix: str = "") -> Seq2SeqGenerator:
    generate = {"max_new_tokens": MAX_NEW_TOKENS, **OmegaConf.to_container(params.generate)}
    return Seq2SeqGenerator(
        model_name,
        device=params.device,
        batch_size=int(params.batch_size),
        prefix=prefix,
        **generate,
    )


def build_augmenter(name: str, params: DictConfig) -> Augmenter:
    if name == "synonyms":
        allowed_pos = tuple(params.get("allowed_pos", [])) or None
        return build_synonym_augmenter(
            float(params.fraction), bool(params.get("pos_aware", False)), allowed_pos
        )
    if name == "backtranslation":
        return BackTranslationAugmenter(
            build_generator(params.forward_model, params),
            build_generator(params.backward_model, params),
        )
    if name == "paraphrase":
        return ParaphraseAugmenter(
            build_generator(params.model, params, prefix=params.prefix),
            n_candidates=int(params.get("n_candidates", 1)),
        )
    raise ValueError(f"Unknown transformation: {name}")


def transform_hash(seed: int, name: str, params: DictConfig) -> str:
    payload = {"seed": seed, "name": name, "params": OmegaConf.to_container(params)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_cached_pairs(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    cached = pd.read_parquet(path)
    if "transform_hash" not in cached.columns:
        return {}
    return {pair["pair_id"]: pair for pair in cached.to_dict("records")}


def write_pairs(rows: list[dict], path: Path) -> None:
    tmp_path = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=PAIR_COLUMNS).to_parquet(tmp_path, index=False)
    tmp_path.replace(path)


def transform_texts(cfg: DictConfig) -> Path:
    interim_dir = Path(cfg.paths.interim)
    texts_path = interim_dir / "texts.parquet"
    if not texts_path.is_file():
        raise FileNotFoundError(f"Prepared texts not found: {texts_path}. Run 'prepare' first.")

    texts = pd.read_parquet(texts_path)
    required_columns = {"text_id", "label", "text"}
    missing_columns = required_columns - set(texts.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Prepared texts missing required columns: {missing}")

    out_path = interim_dir / "pairs.parquet"
    done = load_cached_pairs(out_path)
    rows = []
    n_new = 0
    for name, params in cfg.transforms.items():
        if name not in PAIR_BUILDERS:
            raise ValueError(f"Unknown transformation: {name}")
        params_hash = transform_hash(int(cfg.seed), name, params)
        augmenter = None
        for row in texts.itertuples(index=False):
            pair_id = f"{row.text_id}-{name}"
            pair = done.get(pair_id)
            if (
                pair is None
                or pair["transform_hash"] != params_hash
                or pair["original_text"] != row.text
            ):
                if augmenter is None:
                    augmenter = build_augmenter(name, params)
                random.seed(f"{cfg.seed}:{pair_id}")
                pair = {
                    "pair_id": pair_id,
                    "text_id": row.text_id,
                    "label": int(row.label),
                    "transformation": name,
                    "original_text": row.text,
                    "original_n_words": len(row.text.split()),
                    **PAIR_BUILDERS[name](row.text, augmenter),
                    "transform_hash": params_hash,
                }
                done[pair_id] = pair
                n_new += 1
                if n_new % SAVE_EVERY == 0:
                    write_pairs(list(done.values()), out_path)
            rows.append(pair)

    write_pairs(rows, out_path)
    return out_path
