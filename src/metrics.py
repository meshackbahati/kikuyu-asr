"""Word error rate and character error rate, computed with no external dependency.

Both metrics use a corpus convention: edit counts are summed across sentences
and divided by the total number of reference units, which is the standard used
by jiwer and Kaldi. ``refs`` and ``hyps`` must have equal length. References are
already normalized; call ``text.normalize_text`` on raw references before use.
"""


def edit_distance(reference, hypothesis):
    """Return the Levenshtein distance between two sequences."""
    if reference == hypothesis:
        return 0
    if len(reference) == 0:
        return len(hypothesis)
    if len(hypothesis) == 0:
        return len(reference)

    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            substitution_cost = 0 if ref_item == hyp_item else 1
            current.append(
                min(
                    current[-1] + 1,  # insertion
                    previous[j] + 1,  # deletion
                    previous[j - 1] + substitution_cost,  # match or substitution
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(references, hypotheses):
    """Corpus word error rate; references are split on whitespace."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    edits = 0
    total = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        edits += edit_distance(ref_words, hyp_words)
        total += len(ref_words)
    return edits / total if total else 0.0


def character_error_rate(references, hypotheses):
    """Corpus character error rate over normalized text."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    edits = 0
    total = 0
    for reference, hypothesis in zip(references, hypotheses):
        edits += edit_distance(reference, hypothesis)
        total += len(reference)
    return edits / total if total else 0.0

def inverse_real_time_factor(audio_seconds, inference_seconds):
    """Audio duration divided by processing time; > 1 means faster than real time."""
    if inference_seconds <= 0:
        raise ValueError("inference_seconds must be positive")
    return audio_seconds / inference_seconds
