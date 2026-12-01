"""Kikuyu ASR on molab.marimo.io, matching the proposal.

Base model is ``microsoft/Phi-4-multimodal-instruct`` (Microsoft Phi-4
multimodal), fine-tuned with parameter-efficient LoRA on Kikuyu speech. No
MMS / wav2vec2 checkpoint is used.

Run cells in order. Attach a GPU using the notebook specs button. A session
lasts at most 12 hours; checkpoints are uploaded to a private Hub repository
when ``HUB_REPO`` is set, which is the only persistence molab guarantees.

STATUS: this notebook wires the ``src/phi4_asr.py`` pipeline, which is
structurally correct against transformers 4.57 but has not been executed
end to end in an offline sandbox. Run the smoke test on a GPU first.

No token is written to disk. Secrets are read from the environment at run time.
"""

# /// script
# dependencies = [
#     "marimo",
#     "transformers<5.0.0",
#     "datasets<5.0.0",
#     "peft<1.0.0",
#     "accelerate",
#     "backoff",
#     "soundfile",
#     "soxr",
#     "jiwer",
#     "audiomentations",
#     "librosa",
#     "pandas",
# ]
# ///

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    import marimo as mo

    return json, mo, os, shutil, subprocess, sys, Path


@app.cell
def _(mo):
    mo.md(
        """
        # Kikuyu ASR on molab

        Fine-tunes `microsoft/Phi-4-multimodal-instruct` for Kikuyu with LoRA
        on `Anv-ke/kikuyu` (gated African Next Voices Kenya ANV-KE Kikuyu;
        sharded audio + transcripts, streamed by `src/kikuyu_corpus.py`; not MMS). Order: **install -> authenticate
        -> data check -> smoke test -> train -> evaluate -> transcribe**.
        """
    )
    return


@app.cell
def _(mo, subprocess, sys, shutil):
    hardware = subprocess.run(
        [sys.executable, "-c",
         "import torch;print('torch',torch.__version__);print('cuda',torch.cuda.is_available());"
         "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"],
        capture_output=True, text=True,
    ).stdout.strip()
    mo.vstack([
        mo.md("## Environment"),
        mo.md(f"```\n{hardware}\n```"),
        mo.md(f"`uv` available: `{bool(shutil.which('uv'))}`"),
    ])
    return


@app.cell
def _(mo):
    mo.md("## Install missing packages\n\nmolab preloads `torch`, `numpy`, `marimo`. `torch` is never reinstalled.")
    return


@app.cell
def _(mo, subprocess, sys, shutil, REPO, Path):
    # Bulk install. molab preloads torch/numpy/marimo; this installs everything
    # else in one shot. PEP 723 metadata above also lets molab sync packages.
    requirements = Path(REPO) / "requirements.txt"

    if requirements.exists():
        cmd = ["uv", "pip", "install", "-r", str(requirements)]
    else:
        packages = ["transformers<5.0.0", "datasets<5.0.0", "peft<1.0.0", "accelerate", "backoff",
                    "soundfile", "soxr", "jiwer", "audiomentations", "librosa", "pandas"]
        cmd = ["uv", "pip", "install", *packages]

    # `--system` installs into molab's environment; drop it if the container
    # rejects it, letting uv target the active virtual environment instead.
    use_system = shutil.which("uv") is not None
    attempts = [cmd + (["--system"] if use_system else []), cmd]

    last = None
    for attempt in attempts:
        last = subprocess.run(attempt, capture_output=True, text=True, cwd=str(REPO))
        print(last.stdout[-1500:])
        print(last.stderr[-1500:])
        if last.returncode == 0:
            break

    if last is None or last.returncode != 0:
        raise RuntimeError("package installation failed; see output above")

    mo.md("Packages installed in one shot; restart the kernel if imports below fail.")
    return


@app.cell
def _(mo):
    mo.md("## Authentication\n\nAdd a Hugging Face token as a molab secret named `HF_TOKEN`, or paste one below. Nothing is written to disk. You must also have access to `microsoft/Phi-4-multimodal-instruct` and `Anv-ke/kikuyu`.")
    token_input = mo.ui.text(kind="password", label="Hugging Face token", placeholder="hf_...")
    token_input
    return (token_input,)


@app.cell
def _(os, mo, token_input, subprocess, sys):
    hf_token = os.environ.get("HF_TOKEN", "").strip() or token_input.value.strip()

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        check = subprocess.run(
            [sys.executable, "-c",
             "from huggingface_hub import login, whoami;login(token=__import__('os').environ['HF_TOKEN']);"
             "print('authenticated as', whoami()['name'])"],
            capture_output=True, text=True, env={**os.environ},
        )
        print(check.stdout)
        if check.returncode != 0:
            print(check.stderr)
            raise RuntimeError("Hugging Face authentication failed")
    else:
        mo.stop(True, mo.md("Enter a token above, or set the `HF_TOKEN` secret, then re-run this cell."))

    mo.md("Hugging Face authentication succeeded.")
    return (hf_token,)


@app.cell
def _(Path, os, shutil, subprocess, sys, mo):
    def find_repo():
        here = Path.cwd()
        for base in [here, *here.parents]:
            if (base / "src" / "phi4_asr.py").exists():
                return base
        target = Path(os.environ.get("TMPDIR", "/tmp")) / "kikuyu-asr"
        if not (target / "src" / "phi4_asr.py").exists():
            subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/meshackbahati/kikuyu-asr.git", str(target)], check=True)
        return target

    REPO = find_repo()
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    os.chdir(REPO)

    mo.md(f"repository: `{REPO}`")
    return (REPO,)


@app.cell
def _(mo):
    mo.md("## Dataset check\n\nStreams a few utterances and confirms gated access.")
    return


@app.cell
def _(REPO, hf_token, mo, os, subprocess, sys, dataset):
    # `Anv-ke/kikuyu` is GATED and is NOT a datasets parquet dataset.
    # load_dataset('Anv-ke/kikuyu',...,streaming=True) cannot work; src/kikuyu_corpus.py
    # streams sharded audio parquet + transcripts.csv. Accept terms + valid HF_TOKEN.
    probe_src = (
        "import os,sys;sys.path.insert(0,'src')\n"
        "from huggingface_hub import login, whoami, HfApi\n"
        "tok=os.environ.get('HF_TOKEN') or ''\n"
        "print('HF_TOKEN set:', bool(tok))\n"
        "if tok: login(token=tok); print('authenticated as', whoami()['name']); "
        "print('dataset gated:', HfApi(token=tok).dataset_info('Anv-ke/kikuyu').gated)\n"
        "from kikuyu_corpus import anv_stream, subsets_for\n"
        f"subs = subsets_for({dataset.value!r})\n"
        "ds = anv_stream(split='train', subsets=subs, token=tok or None)\n"
        "for ex in ds.take(4):\n"
        "    print(ex['id'], round(ex.get('duration',0),2), repr(ex['text'][:60]), ex['audio']['array'].shape, ex['audio']['sampling_rate'])\n"
        "print('probe ok')\n"
    )
    probe = subprocess.run(
        [sys.executable, "-c", probe_src],
        capture_output=True, text=True, env={**os.environ, "HF_TOKEN": hf_token}, cwd=str(REPO),
    )
    print(probe.stdout)
    print(probe.stderr[-2000:])
    if probe.returncode != 0:
        raise RuntimeError(
            "dataset probe failed. `Anv-ke/kikuyu` is GATED; accept terms at "
            "https://huggingface.co/datasets/Anv-ke/kikuyu with the SAME account, ensure a valid HF_TOKEN "
            "secret and `authenticated as ...`, confirm `src/kikuyu_corpus.py` discovered mediaPathId/actualSentence|"
            "transcript + audio columns (observed columns are printed). Splits are train/dev/dev_test, NOT validation."
        )
    mo.md("Dataset probe succeeded.")
    return


@app.cell
def _(mo):
    mo.md("## Configuration\n\nThe proposal targets a single 16 GB GPU; batch size 1 with gradient accumulation 8 is safe, while molab's 96 GB device can raise batch size.")
    dataset = mo.ui.dropdown(
        options={"scripted + unscripted": "all", "scripted only": "scripted", "unscripted only": "unscripted"},
        value="scripted + unscripted", label="Anv-ke/kikuyu subsets",
    )
    max_steps = mo.ui.number(value=2000, start=50, stop=200000, step=50, label="Micro-steps")
    batch_size = mo.ui.number(value=2, start=1, stop=16, step=1, label="Batch size")
    grad_accum = mo.ui.number(value=4, start=1, stop=32, step=1, label="Gradient accumulation")
    learning_rate = mo.ui.number(value=1e-4, start=1e-5, stop=1e-3, step=1e-5, label="Learning rate")
    augment = mo.ui.checkbox(value=True, label="Acoustic augmentation (noise + gain)")
    hub_repo = mo.ui.text(value="meshackbahati/kikuyu-phi4", label="Private Hub repo for checkpoints (default: meshackbahati/kikuyu-phi4)")
    resume = mo.ui.text(label="Resume adapter (optional: adapter dir or Hub repo)", placeholder="meshackbahati/kikuyu-phi4")
    mo.vstack([dataset, max_steps, batch_size, grad_accum, learning_rate, augment, hub_repo, resume])
    return dataset, max_steps, batch_size, grad_accum, learning_rate, augment, hub_repo, resume


@app.cell
def _(mo, REPO, subprocess, sys, os, shutil, hf_token):
    mo.md("## Smoke test\n\nConstructs the Phi-4-mm model and processor and reports trainable parameters.")
    smoke = mo.ui.run_button(label="Run smoke test")
    smoke
    return (smoke,)


@app.cell
def _(smoke, mo, REPO, subprocess, sys, os, hf_token):
    if not smoke.value:
        mo.stop(True, mo.md("Press the smoke-test button."))

    _res = subprocess.run(
        [sys.executable, "-c",
         "import os,sys;sys.path.insert(0,'src');from phi4_asr import build_model,build_processor;"
         "p=build_processor(token=os.environ.get('HF_TOKEN'));m=build_model(token=os.environ.get('HF_TOKEN'));"
         "print('model ok');print('audio token',getattr(p,'audio_token','<|audio_1|>'))"],
        cwd=str(REPO), env={**os.environ}, capture_output=True, text=True,
    )
    print(_res.stdout[-3000:])
    print(_res.stderr[-1500:])
    if _res.returncode != 0:
        raise RuntimeError("smoke test failed")
    mo.md("Smoke test passed.")
    return


@app.cell
def _(mo, dataset, max_steps, batch_size, grad_accum, learning_rate, augment, hub_repo):
    mo.md("## Train\n\nLoRA fine-tuning of Phi-4-multimodal-instruct in a subprocess.")
    train_button = mo.ui.run_button(label="Start training")
    train_button
    return (train_button,)


@app.cell
def _(train_button, mo, REPO, subprocess, sys, os, dataset, max_steps, batch_size, grad_accum,
      learning_rate, augment, hub_repo, resume, hf_token):
    if not train_button.value:
        mo.stop(True, mo.md("Press the training button. Sessions last at most 12 hours."))

    output_dir = str(REPO / "phi4-kikuyu")
    train_cmd = [
        sys.executable, "src/phi4_asr.py", "train",
        "--dataset", "Anv-ke/kikuyu", "--config", dataset.value,
        "--max-steps", str(int(max_steps.value)),
        "--batch-size", str(int(batch_size.value)),
        "--grad-accum", str(int(grad_accum.value)),
        "--lr", str(float(learning_rate.value)),
        "--output-dir", output_dir,
        "--save-every", "2000",
    ]
    if resume.value.strip():
        train_cmd += ["--resume", resume.value.strip()]
    if augment.value:
        train_cmd.append("--augment")
    hub = hub_repo.value.strip()
    if hub:
        train_cmd += ["--hub-repo", hub]

    print(" ".join(train_cmd))
    process = subprocess.Popen(train_cmd, cwd=str(REPO), env={**os.environ},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end="")
    code = process.wait()
    if code != 0:
        raise RuntimeError("training exited with code %d" % code)

    mo.md(f"Training finished. Outputs in `{output_dir}`.")
    return (output_dir,)


@app.cell
def _(mo, output_dir, REPO, subprocess, sys, os, hf_token):
    mo.md("## Transcribe a file\n\nGreedy generation for one 16 kHz mono utterance.")
    audio_path = mo.ui.text(label="Path to audio file", placeholder="utterance.wav")
    audio_path
    transcribe_button = mo.ui.run_button(label="Transcribe")
    transcribe_button
    return (audio_path, transcribe_button)


@app.cell
def _(transcribe_button, audio_path, output_dir, REPO, subprocess, sys, os, hf_token, mo):
    if not transcribe_button.value:
        mo.stop(True, mo.md("Enter an audio path and press transcribe."))

    result = subprocess.run(
        [sys.executable, "src/phi4_asr.py", "transcribe",
         "--model-dir", os.path.join(output_dir, "final"), "--audio", audio_path.value],
        cwd=str(REPO), env={**os.environ}, capture_output=True, text=True,
    )
    print(result.stdout)
    print(result.stderr[-1500:])
    if result.returncode != 0:
        raise RuntimeError("transcription failed")
    return


@app.cell
def _(mo, output_dir, REPO, Path):
    mo.md("## Artifacts")
    root = Path(output_dir)
    rows = []
    if root.exists():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rows.append(f"- `{path}` ({path.stat().st_size / 1e6:.2f} MB)")
    mo.md("\n".join(rows) if rows else "no artifacts yet")
    return


if __name__ == "__main__":
    app.run()
