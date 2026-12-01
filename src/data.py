"""Streaming Kikuyu training and evaluation data.

Training uses ``evie-8/kikuyu-data``, a parquet re-packaging of the gated
African Next Voices Kenya ANV-KE Kikuyu corpus. The default configuration
``new_duration_30s`` keeps utterances no longer than 30 seconds, which bounds
padding waste and is what a short molab session can stream. The ``all``
configuration holds unscripted long-form speech.

The original ``Anv-ke/kikuyu`` repository is 215 GB of sharded audio parquet
with transcripts in separate CSV files and is gated; it is not the supported
streaming source here, although access to it implies access to the same audio.

Filtering
---------
Examples whose transcript, after normalization, is empty or contains characters
outside the 35-token Kikuyu vocabulary are dropped. Such characters would
otherwise be silently mapped onto the CTC blank token by the tokenizer and
would corrupt the training signal. ``character_coverage`` can be used to audit
the removed characters.
"""

from datasets import Audio, load_dataset

from text import has_out_of_vocabulary, normalize_text
from vocab import SAMPLING_RATE

DATASET = "evie-8/kikuyu-data"

# ``evie-8/kikuyu-data`` exposes two parquet configurations.
CONFIGS = ("new_duration_30s", "all")

# The 30 s configuration already bounds length; long-form needs its own bound.
DEFAULT_MAX_DURATION = {"new_duration_30s": 30.0, "all": 60.0}

AUDIO_COLUMN = "audio"
TEXT_COLUMN = "text"

# Splits shipped by ``evie-8/kikuyu-data``.
TRAIN_SPLIT = "train"
EVAL_SPLIT = "dev"
TEST_SPLIT = "dev_test"


def load_stream(config=CONFIGS[0], split=TRAIN_SPLIT, token=None):
    """Return a streaming dataset resampled to 16 kHz mono audio."""
    if config not in CONFIGS:
        raise ValueError("unknown config %r; choose one of %s" % (config, ", ".join(CONFIGS)))

    dataset = load_dataset(DATASET, config, split=split, streaming=True, token=token)
    dataset = dataset.cast_column(AUDIO_COLUMN, Audio(sampling_rate=SAMPLING_RATE))
    return dataset


def example_is_usable(example, vocab, max_duration=None, text_column=TEXT_COLUMN):
    """Return True for a transcribed, in-vocabulary, within-length example."""
    text = normalize_text(example.get(text_column, ""))
    if not text:
        return False
    if has_out_of_vocabulary(text, vocab):
        return False
    if max_duration:
        duration = example.get("duration")
        if duration is None:
            audio = example.get(AUDIO_COLUMN) or {}
            array = audio.get("array")
            sr = audio.get("sampling_rate") or SAMPLING_RATE
            duration = (len(array) / sr) if array is not None else None
        if duration is not None and duration > max_duration:
            return False
    return True


def prepare_example(example, processor, text_column=TEXT_COLUMN, audio_column=AUDIO_COLUMN):
    """Convert one streaming example into model inputs and CTC targets."""
    audio = example[audio_column]
    text = normalize_text(example[text_column])

    audio_inputs = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
    )
    label_inputs = processor.tokenizer(text, return_tensors="pt")

    return {
        "input_values": audio_inputs.input_values.squeeze(0),
        "labels": label_inputs.input_ids.squeeze(0),
        "text": text,
    }


def usable_stream(config=CONFIGS[0], split=TRAIN_SPLIT, token=None, vocab=None,
                  max_duration=None, shuffle=False, shuffle_buffer=2000, seed=42):
    """Return a streaming dataset filtered and shuffled for training or evaluation."""
    dataset = load_stream(config=config, split=split, token=token)

    if max_duration is None:
        max_duration = DEFAULT_MAX_DURATION.get(config, None)

    dataset = dataset.filter(lambda example: example_is_usable(example, vocab or {}, max_duration))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=shuffle_buffer, seed=seed)

    return dataset
