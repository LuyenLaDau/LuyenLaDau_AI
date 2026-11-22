"""NFC/case normalization and corpus-aggregatable Levenshtein counts."""
import re
import unicodedata
from dataclasses import dataclass

VERSION = "nfc-casefold-technical-symbols-v1"


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    # Keep C++, C# and .NET as words; remove ordinary punctuation.
    text = re.sub(r"[^\w\s+#.]", " ", text)
    text = re.sub(r"(?<!\w)\.(?!\w)|(?<=\w)\.(?!\w)", " ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class EditCounts:
    substitution: int = 0
    deletion: int = 0
    insertion: int = 0
    N: int = 0

    @property
    def errors(self):
        return self.substitution + self.deletion + self.insertion

    @property
    def rate(self):
        return self.errors / self.N if self.N else (0.0 if self.errors == 0 else None)


def edit_counts(reference, hypothesis):
    previous = [EditCounts(insertion=j, N=len(reference)) for j in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [EditCounts(deletion=i, N=len(reference))]
        for j, actual in enumerate(hypothesis, 1):
            diagonal, above, left = previous[j - 1], previous[j], current[j - 1]
            candidates = [
                EditCounts(diagonal.substitution + (expected != actual), diagonal.deletion, diagonal.insertion, len(reference)),
                EditCounts(above.substitution, above.deletion + 1, above.insertion, len(reference)),
                EditCounts(left.substitution, left.deletion, left.insertion + 1, len(reference)),
            ]
            current.append(min(candidates, key=lambda count: count.errors))
        previous = current
    return previous[-1]


def measure(reference, hypothesis):
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    return edit_counts(reference.split(), hypothesis.split()), edit_counts(list(reference), list(hypothesis))
