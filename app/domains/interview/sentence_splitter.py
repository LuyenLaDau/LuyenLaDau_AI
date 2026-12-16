import re
from typing import Optional, List


class StreamSentenceSplitter:
    """
    Smart Sentence Splitter for real-time LLM token streams.
    
    Features:
    - First-sentence accelerator: Splits early (5-10 words on comma/period) to guarantee low TTFA (<=350ms).
    - False boundary protection: Ignores dots in abbreviations (v.v., e.g., Mr.), decimals (3.14), file names (api.py).
    - Buffer retention: Preserves trailing incomplete clauses until the next punctuation.
    - Long clause fallback: Splits on comma/semicolon when a clause exceeds threshold words to prevent audio latency spikes.
    """

    # Common abbreviations to prevent false sentence split
    _ABBREVIATIONS = {
        "v.v", "e.g", "i.e", "mr", "ms", "mrs", "dr", "prof",
        "th.s", "ts", "tp", "p.s", "etc", "vs"
    }

    def __init__(self, first_sentence_min_words: int = 5, first_sentence_max_words: int = 10):
        if first_sentence_min_words < 1 or first_sentence_max_words < first_sentence_min_words:
            raise ValueError("Invalid first sentence word bounds")
        self.buffer: str = ""
        self.sentence_count: int = 0
        self.first_sentence_min_words = first_sentence_min_words
        self.first_sentence_max_words = first_sentence_max_words

    def _is_safe_dot_split(self, text_before_dot: str, text_after_dot: str) -> bool:
        """
        Check if the dot is a true sentence boundary or a false boundary
        (decimal, abbreviation, code/domain).
        """
        # 1. Decimal or version: digit before and digit after (e.g. 3.14, v3.0)
        if text_before_dot and text_before_dot[-1].isdigit():
            if text_after_dot and text_after_dot[0].isdigit():
                return False

        # 2. Domain / file extension: immediately followed by letter without space (e.g. .com, .py)
        if text_after_dot and text_after_dot[0].isalnum():
            return False

        # 3. Abbreviations check
        last_word = text_before_dot.split()[-1].lower() if text_before_dot.split() else ""
        clean_last_word = re.sub(r"[^\w.]", "", last_word)
        if clean_last_word in self._ABBREVIATIONS or clean_last_word.rstrip(".") in self._ABBREVIATIONS:
            return False

        return True

    def add_token(self, token: str) -> Optional[str]:
        """
        Appends token to internal buffer. If a complete sentence boundary is detected,
        returns the completed sentence string and retains the rest in the buffer.
        """
        self.buffer += token

        # Clean check: do not split if buffer is too short
        clean_buf = self.buffer.strip()
        if not clean_buf:
            return None

        words = clean_buf.split()

        # 1. First-sentence accelerator:
        # If this is the very first sentence, allow splitting at a comma, colon, or punctuation
        # once we hit min..max words so TTS can fire audio ASAP!
        if self.sentence_count == 0 and len(words) >= self.first_sentence_min_words:
            for match in re.finditer(r"([,;:!?.])", self.buffer):
                if match.group(1) == "." and not self._is_safe_dot_split(
                    self.buffer[: match.start()], self.buffer[match.end() :]
                ):
                    continue
                idx = match.end()
                candidate = self.buffer[:idx].strip()
                candidate_words = candidate.split()
                if self.first_sentence_min_words <= len(candidate_words) <= self.first_sentence_max_words:
                    self.buffer = self.buffer[idx:].lstrip()
                    self.sentence_count += 1
                    return self._ensure_proper_punctuation(candidate)

            complete_words = list(re.finditer(r"\S+\s+", self.buffer))
            if len(complete_words) >= self.first_sentence_max_words:
                idx = complete_words[self.first_sentence_max_words - 1].end()
                candidate = self.buffer[:idx].strip()
                self.buffer = self.buffer[idx:].lstrip()
                self.sentence_count += 1
                return self._ensure_proper_punctuation(candidate)

        # 2. Standard sentence boundary detection (. ? ! \n)
        for i, char in enumerate(self.buffer):
            if char in ("\n", "?", "!"):
                sentence = self.buffer[: i + 1].strip()
                if len(sentence.split()) >= 3:
                    self.buffer = self.buffer[i + 1 :].lstrip()
                    self.sentence_count += 1
                    return self._ensure_proper_punctuation(sentence)

            elif char == ".":
                text_before = self.buffer[:i]
                text_after = self.buffer[i + 1 :]
                if self._is_safe_dot_split(text_before, text_after):
                    sentence = self.buffer[: i + 1].strip()
                    if len(sentence.split()) >= 3:
                        self.buffer = self.buffer[i + 1 :].lstrip()
                        self.sentence_count += 1
                        return self._ensure_proper_punctuation(sentence)

        # 3. Long sentence fallback:
        # If clause has grown beyond 25 words without terminal punctuation, split at a comma or semicolon
        if len(words) >= 25:
            last_comma_idx = max(self.buffer.rfind(","), self.buffer.rfind(";"))
            if last_comma_idx > 0:
                sentence = self.buffer[: last_comma_idx + 1].strip()
                self.buffer = self.buffer[last_comma_idx + 1 :].lstrip()
                self.sentence_count += 1
                return self._ensure_proper_punctuation(sentence)

        return None

    def _ensure_proper_punctuation(self, s: str) -> str:
        s = s.strip()
        if not s:
            return s
        if s[-1] not in (".", "?", "!", ",", ";", ":", "…"):
            s_lower = s.lower()
            question_cues = ["không", "sao", "gì", "thế nào", "như thế nào", "tại sao", "bạn có thể", "bạn nghĩ gì", "đâu", "nào"]
            if any(cue in s_lower for cue in question_cues):
                return s + "?"
            return s + "."
        return s

    def flush(self) -> Optional[str]:
        """
        Flushes and returns any remaining text in the buffer when the LLM stream ends.
        """
        remaining = self.buffer.strip()
        self.buffer = ""
        if remaining:
            self.sentence_count += 1
            return self._ensure_proper_punctuation(remaining)
        return None
