import os
import tempfile
import io
import zipfile
import multiprocessing


class CvTextExtractionError(RuntimeError):
    """A converted CV contains no readable text."""


def _convert_document(path: str, connection) -> None:
    """Run third-party document parsing outside the API worker process."""
    try:
        if os.name == "posix":
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
        from markitdown import MarkItDown
        result = MarkItDown().convert(path)
        text = result.text_content or ""
        if len(text) > 100000:
            connection.send((False, "Extracted CV text exceeds the supported limit"))
        else:
            connection.send((True, text))
    except Exception:
        connection.send((False, "CV cannot be parsed"))
    finally:
        connection.close()

class DocParser:
    MAX_FILE_BYTES = 10 * 1024 * 1024
    MAX_PDF_HEADER_BYTES = 1024
    MAX_DOCX_UNCOMPRESSED_BYTES = 20 * 1024 * 1024
    MAX_DOCX_ENTRIES = 1000
    """
    Wrapper around Microsoft MarkItDown for converting documents (PDF, DOCX)
    into structured Markdown text suitable for LLM consumption.
    """

    def parse_bytes_to_markdown(self, file_bytes: bytes, filename: str) -> str:
        """
        Convert raw file bytes (PDF or DOCX) into a Markdown string.
        """
        if not file_bytes:
            raise ValueError("File content is empty. Please upload a valid PDF or DOCX file.")
        if len(file_bytes) > self.MAX_FILE_BYTES:
            raise ValueError("CV exceeds the 10 MiB limit")

        filename_lower = filename.lower()
        if not (filename_lower.endswith(".pdf") or filename_lower.endswith(".docx")):
            raise ValueError(
                f"Unsupported file format: '{filename}'. Only .pdf and .docx are accepted."
            )

        if filename_lower.endswith(".pdf"):
            # Some exporters place whitespace or a UTF-8 BOM before the PDF header.
            # Keep the original bytes for conversion so PDF cross-reference offsets stay intact.
            header_offset = file_bytes.find(b"%PDF-", 0, self.MAX_PDF_HEADER_BYTES)
            prefix = file_bytes[:header_offset] if header_offset >= 0 else b""
            if header_offset < 0 or prefix.strip(b"\x00\t\n\f\r ") not in (b"", b"\xef\xbb\xbf"):
                raise ValueError("File is not a PDF")
        else:
            if not zipfile.is_zipfile(io.BytesIO(file_bytes)):
                raise ValueError("File is not a DOCX archive")
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
                entries = archive.infolist()
                if (len(entries) > self.MAX_DOCX_ENTRIES or
                        sum(item.file_size for item in entries) > self.MAX_DOCX_UNCOMPRESSED_BYTES or
                        "word/document.xml" not in archive.namelist()):
                    raise ValueError("DOCX exceeds supported limits or is invalid")

        suffix = ".pdf" if filename_lower.endswith(".pdf") else ".docx"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            parent, child = multiprocessing.get_context("spawn").Pipe(duplex=False)
            process = multiprocessing.get_context("spawn").Process(
                target=_convert_document, args=(tmp_path, child), daemon=True,
            )
            started = False
            try:
                process.start()
                started = True
                child.close()
                if not parent.poll(30):
                    raise RuntimeError("CV parsing timed out")
                try:
                    success, markdown_text = parent.recv()
                except EOFError as error:
                    raise RuntimeError("CV parser exited unexpectedly") from error
                if not success:
                    raise RuntimeError(markdown_text)
            finally:
                if started:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=2)
                parent.close()
                child.close()

            if not markdown_text or not markdown_text.strip():
                raise CvTextExtractionError(
                    "MarkItDown returned empty text. The file may be image-scanned or corrupted."
                )

            return markdown_text.strip()

        except (ValueError, RuntimeError):
            raise
        except Exception as e:
            raise RuntimeError("CV parsing failed") from e
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# Stateless parser shared across requests.
doc_parser = DocParser()
