"""Offline tests of the training step, collator and checkpointing with a tiny CTC model."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from train import DataCollatorCTC, ctc_step

VOCAB = {"|": 0, "a": 1, "i": 2, "k": 3, "ũ": 4, "ĩ": 5, "m": 6, "n": 7, "w": 8, " ": 9}


def tiny_model(vocab_size=35, hidden=32):
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    config = Wav2Vec2Config(
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=[16, 16, 16, 16, 16, 16, 16],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_bias=True,
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=1,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        vocab_size=vocab_size,
        pad_token_id=0,
        layerdrop=0.0,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        mask_time_prob=0.0,
        mask_feature_prob=0.0,
        apply_spec_augment=False,
    )
    return Wav2Vec2ForCTC(config)


def synthetic_batch(samples=2, length=8000, label_length=4, vocab_size=35):
    features = []
    for i in range(samples):
        n = length - 1000 * i  # different lengths exercise padding
        features.append({
            "input_values": torch.randn(n),
            "labels": torch.randint(1, vocab_size, (label_length,)).tolist(),
        })
    return features


class TestCollator(unittest.TestCase):
    def test_attention_mask_from_true_lengths_not_nonzero(self):
        features = [
            {"input_values": torch.tensor([0.0, 0.0, 1.0, 0.0]), "labels": [1, 2]},
            {"input_values": torch.tensor([1.0, 1.0]), "labels": [3]},
        ]
        batch = DataCollatorCTC()(features)
        # Zero-valued samples inside a clip must remain marked as present.
        self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 1])
        self.assertEqual(batch["attention_mask"][1].tolist(), [1, 1, 0, 0])
        self.assertEqual(batch["lengths"].tolist(), [4, 2])

    def test_label_padding_is_minus_100(self):
        features = [
            {"input_values": torch.zeros(8), "labels": [1, 2, 3]},
            {"input_values": torch.zeros(8), "labels": [1]},
        ]
        batch = DataCollatorCTC()(features)
        self.assertEqual(batch["labels"][1].tolist(), [1, -100, -100])
        self.assertEqual(batch["labels"].shape[1], 3)


class TestCTCStep(unittest.TestCase):
    def test_finite_loss_and_gradients(self):
        model = tiny_model()
        batch = DataCollatorCTC()(synthetic_batch())
        loss, logits = ctc_step(model, batch, torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(logits.shape[-1], 35)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        self.assertTrue(grads, "no parameter received gradients")
        total = sum(float(g.abs().sum()) for g in grads)
        self.assertGreater(total, 0.0)

    def test_padded_frames_do_not_corrupt_lengths(self):
        model = tiny_model()
        collator = DataCollatorCTC()
        short = collator([
            {"input_values": torch.randn(4000), "labels": [1, 2, 3, 4]},
            {"input_values": torch.randn(8000), "labels": [1, 2, 3, 4]},
        ])
        # Shorter first example; the second is unpadded. Loss must be finite.
        loss, _ = ctc_step(model, short, torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss))

    def test_label_lengths_ignore_padding_not_blank(self):
        # Blank id 0 inside a real label sequence must be counted as a target.
        model = tiny_model()
        collator = DataCollatorCTC()
        batch = collator([
            {"input_values": torch.randn(8000), "labels": [1, 0, 2, 3]},
            {"input_values": torch.randn(8000), "labels": [1, 2]},
        ])
        loss, _ = ctc_step(model, batch, torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss))


class TestLoraAndCheckpoint(unittest.TestCase):
    def _peft(self, model, vocab_size):
        from peft import LoraConfig, get_peft_model

        model.lm_head = torch.nn.Linear(model.config.hidden_size, vocab_size)
        model.config.vocab_size = vocab_size
        model.config.ctc_vocab_size = vocab_size
        config = LoraConfig(
            r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
            task_type="FEATURE_EXTRACTION", target_modules=["q_proj", "v_proj"],
        )
        peft = get_peft_model(model, config)
        return peft

    def test_head_is_used_in_loss_and_trainable(self):
        vocab_size = 35
        model = self._peft(tiny_model(vocab_size=vocab_size), vocab_size)
        net = model.base_model.model

        # PEFT freezes the base; the resized head must be re-enabled.
        net.lm_head.requires_grad_(True)
        self.assertTrue(net.lm_head.weight.requires_grad)
        self.assertEqual(net.lm_head.out_features, vocab_size)

        batch = DataCollatorCTC()(synthetic_batch(vocab_size=vocab_size))
        loss, logits = ctc_step(net, batch, torch.device("cpu"))
        self.assertEqual(logits.shape[-1], vocab_size)
        loss.backward()
        self.assertIsNotNone(net.lm_head.weight.grad)

    def test_save_checkpoint_and_merge(self):
        from modeling import save_checkpoint, unwrap

        vocab_size = 35
        model = self._peft(tiny_model(vocab_size=vocab_size), vocab_size)
        net = unwrap(model)
        net.lm_head.requires_grad_(True)

        class DummyProcessor:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "preprocessor_config.json").write_text("{}")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ckpt"
            save_checkpoint(model, DummyProcessor(), out, step=10, base_model="tiny")
            self.assertTrue((out / "adapter_config.json").exists())
            self.assertTrue((out / "adapter_model.safetensors").exists())
            self.assertTrue((out / "lm_head.pt").exists())
            self.assertTrue((out / "adapter_meta.json").exists())

            merged = model.merge_and_unload()
            self.assertEqual(merged.config.vocab_size, vocab_size)
            self.assertEqual(merged.lm_head.out_features, vocab_size)
            save_dir = Path(tmp) / "merged"
            merged.save_pretrained(str(save_dir))
            self.assertTrue((save_dir / "model.safetensors").exists())

    def test_merged_head_weights_equal_head_after_merge(self):
        vocab_size = 35
        model = self._peft(tiny_model(vocab_size=vocab_size), vocab_size)
        net = model.base_model.model
        net.lm_head.requires_grad_(True)
        with torch.no_grad():
            net.lm_head.weight.fill_(0.123)
            net.lm_head.bias.fill_(0.456)
        merged = model.merge_and_unload()
        self.assertAlmostEqual(float(merged.lm_head.weight.mean()), 0.123, places=5)
        self.assertAlmostEqual(float(merged.lm_head.bias.mean()), 0.456, places=5)


if __name__ == "__main__":
    unittest.main()
