import io
import tempfile
import os
from typing import Optional

class DocParser:
    """
    Wrapper around Microsoft MarkItDown for converting CV files
    (PDF, DOCX) into structured Markdown text suitable for LLM consumption.
    """

    def __init__(self):
        self._md = None

    @property
    def md(self):
        if self._md is None:
            from markitdown import MarkItDown
            self._md = MarkItDown()
        return self._md

    def parse_bytes_to_markdown(self, file_bytes: bytes, filename: str) -> str:
        """
        Convert raw file bytes (PDF or DOCX) into a Markdown string.

        Args:
            file_bytes: Raw binary content of the CV file.
            filename:   Original filename (used to determine extension/MIME type).

        Returns:
            Extracted and formatted Markdown text.

        Raises:
            ValueError: If file_bytes is empty or file extension is unsupported.
            RuntimeError: If MarkItDown fails to parse the document.
        """
        if not file_bytes:
            raise ValueError("File content is empty. Please upload a valid PDF or DOCX file.")

        filename_lower = filename.lower()
        if not (filename_lower.endswith(".pdf") or filename_lower.endswith(".docx")):
            raise ValueError(
                f"Unsupported file format: '{filename}'. Only .pdf and .docx are accepted."
            )

        # MarkItDown works best with a real temp file on disk (preserves extension for type detection)
        suffix = ".pdf" if filename_lower.endswith(".pdf") else ".docx"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            result = self.md.convert(tmp_path)
            markdown_text = result.text_content

            if not markdown_text or not markdown_text.strip():
                raise RuntimeError(
                    "MarkItDown returned empty text. The file may be image-scanned or corrupted."
                )

            return markdown_text.strip()

        except (ValueError, RuntimeError):
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to parse CV document '{filename}': {str(e)}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# Singleton instance for reuse across requests
doc_parser = DocParser()
