"""End-to-end test of the training loop with a tiny model and synthetic stream."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

import train
from vocab import read_vocab

KIK = Path("/tmp/opencode/kik.txt")


def tiny_processor():
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

    vocab = read_vocab(str(KIK)) if KIK.exists() else {"|": 0, "a": 1, "m": 2, "w": 3, "k": 4, "ũ": 5}
    import json
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(vocab, f)
        tmp = f.name
    tokenizer = Wav2Vec2CTCTokenizer(tmp, unk_token="|", pad_token="|", word_delimiter_token="|",
                                     bos_token=None, eos_token=None)
    feature_extractor = Wav2Vec2FeatureExtractor(sampling_rate=16000, feature_size=1, do_normalize=True, return_attention_mask=True)
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    return processor, vocab


def tiny_peft(vocab_size):
    from peft import LoraConfig, get_peft_model
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    config = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=[16] * 7, conv_stride=[5, 2, 2, 2, 2, 2, 2], conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=1, vocab_size=vocab_size, pad_token_id=0,
        layerdrop=0.0, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
        mask_time_prob=0.0, mask_feature_prob=0.0, apply_spec_augment=False, do_stable_layer_norm=True,
    )
    model = Wav2Vec2ForCTC(config)
    model.lm_head = torch.nn.Linear(config.hidden_size, vocab_size)
    model.config.vocab_size = vocab_size
    model.config.ctc_vocab_size = vocab_size
    peft = get_peft_model(
        model,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="FEATURE_EXTRACTION",
                   target_modules=["q_proj", "v_proj"]),
    )
    model.lm_head.requires_grad_(True)
    return peft


def synthetic_stream():
    from datasets import IterableDataset

    def generate():
        rng = np.random.default_rng(0)
        for i in range(32):
            yield {
                "audio": {"array": rng.standard_normal(8000).astype(np.float32), "sampling_rate": 16000, "path": None},
                "text": "mwaka mũmwe kũũrĩ",
                "duration": 0.5,
                "id": i,
            }

    return IterableDataset.from_generator(generate)


class TestTrainingLoop(unittest.TestCase):
    def test_full_loop_saves_and_evaluates(self):
        if not KIK.exists():
            self.skipTest("kikuyu vocabulary fixture not present")

        processor, vocab = tiny_processor()

        original = {}
        for name in ("build_processor", "build_model", "usable_stream", "build_eval_set",
                     "save_checkpoint", "merge_and_save", "push_to_hub", "run_evaluation"):
            original[name] = getattr(train, name)

        saved = []
        train.build_processor = lambda model_id=train.BASE_MODEL: (processor, vocab)
        train.build_model = lambda n, **kw: tiny_peft(n)
        train.usable_stream = lambda **kw: synthetic_stream()
        train.build_eval_set = lambda **kw: []
        train.save_checkpoint = lambda model, proc, path, step, base_model="": saved.append(str(path)) or Path(path)
        train.merge_and_save = lambda model, proc, path, base_model="": saved.append(str(path)) or Path(path)
        train.push_to_hub = lambda *a, **kw: None
        train.run_evaluation = lambda *a, **kw: {"wer": 0.5, "cer": 0.2, "n": 4}

        try:
            with tempfile.TemporaryDirectory() as tmp:
                summary = train.train([
                    "--max-steps", "4", "--grad-accum", "2", "--batch-size", "2",
                    "--output-dir", tmp, "--eval-every", "2", "--save-every", "2",
                    "--eval-samples", "4", "--num-workers", "0", "--precision", "fp32",
                ])
            self.assertEqual(summary["global_step"], 4)
            self.assertEqual(summary["optimizer_steps"], 2)
            self.assertTrue(saved, "no checkpoints were saved")
            self.assertAlmostEqual(summary["final_wer"], 0.5)
        finally:
            for name, value in original.items():
                setattr(train, name, value)


if __name__ == "__main__":
    unittest.main()
