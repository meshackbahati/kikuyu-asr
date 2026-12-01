"""Construction of the Wav2Vec2 processor and the Kikuyu CTC vocabulary.

``facebook/mms-300m`` ships no tokenizer files. The tokenizer is therefore
built from the Kikuyu adapter vocabulary ``facebook/mms-1b-all/vocabs/kik.txt``
rather than from the English ``eng.txt`` file that earlier versions of this
project used. The Kikuyu file holds 35 tokens, and its blank token ``|`` is
placed at index zero, which is what ``F.ctc_loss`` requires. The same file
already contains the orthographic characters ``ĩ`` and ``ũ``.

The base checkpoint ships a 32-way CTC head. Callers replace ``lm_head`` with a
``nn.Linear(hidden_size, len(vocab))`` head and set ``config.vocab_size`` before
wrapping the model with PEFT; see ``modeling.build_model``.
"""

import json
import os
import tempfile

BASE_MODEL = "facebook/mms-300m"
VOCAB_REPO = "facebook/mms-1b-all"
DEFAULT_LANG = "kik"

BLANK = "|"
PAD_TOKEN = BLANK
UNK_TOKEN = BLANK
WORD_DELIMITER = BLANK
SAMPLING_RATE = 16000


def read_vocab(path):
    """Read an MMS vocabulary file into a token-to-index mapping.

    The blank token ``|`` is placed at index zero, which CTC requires, and the
    remaining tokens are ordered by descending corpus frequency. Unknown
    characters are therefore not a separate class: any character outside the
    mapping is filtered out of training transcripts before tokenization, which
    ``text.has_out_of_vocabulary`` reports.
    """
    entries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 2:
                entries.append((parts[0], int(parts[1])))
            elif len(parts) == 1:
                entries.append((parts[0], 0))

    counts = dict(entries)
    tokens = [token for token, _ in entries if token != BLANK]
    tokens.sort(key=lambda token: counts[token], reverse=True)

    vocab = {BLANK: 0}
    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def vocab_size(vocab):
    """Return the number of classes of a vocabulary mapping."""
    return len(vocab)


def build_processor(model_id=BASE_MODEL, lang=DEFAULT_LANG, feature_extractor=None):
    """Return ``(processor, vocab)`` for ``model_id`` with Kikuyu vocabulary."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoFeatureExtractor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor

    if feature_extractor is None:
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)

    vocab_path = hf_hub_download(VOCAB_REPO, "vocabs/%s.txt" % lang)
    vocab = read_vocab(vocab_path)

    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    try:
        json.dump(vocab, handle)
        handle.close()
        tokenizer = Wav2Vec2CTCTokenizer(
            handle.name,
            unk_token=UNK_TOKEN,
            pad_token=PAD_TOKEN,
            word_delimiter_token=WORD_DELIMITER,
            do_lower_case=False,
            bos_token=None,
            eos_token=None,
        )
    finally:
        os.unlink(handle.name)

    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    return processor, vocab


def save_vocab(vocab, path):
    """Write ``vocab`` as JSON, which is the format ``Wav2Vec2CTCTokenizer`` reads."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(vocab, handle, ensure_ascii=False, indent=1)
