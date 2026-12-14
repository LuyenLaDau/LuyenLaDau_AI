import pytest

from app.common.doc_parser import DocParser


def pdf_document(prefix=b""):
    text = b"BT /F1 12 Tf 50 750 Td (Candidate test CV. Java SQL and Spring Boot experience.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(text)).encode() + b" >>\nstream\n" + text + b"\nendstream",
    ]
    content = bytearray(prefix + b"%PDF-1.7\n")
    offsets = []
    for number, item in enumerate(objects, 1):
        offsets.append(len(content))
        content.extend(str(number).encode() + b" 0 obj\n" + item + b"\nendobj\n")
    xref = len(content)
    content.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        content.extend(("%010d 00000 n \n" % offset).encode())
    content.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n")
    return bytes(content)


@pytest.mark.parametrize("prefix", [b"", b"\n", b"\r\n", b" \t\n", b"\xef\xbb\xbf", b"\xef\xbb\xbf\r\n"])
def test_pdf_with_leading_whitespace_or_bom_is_read_without_changing_offsets(prefix):
    text = DocParser().parse_bytes_to_markdown(pdf_document(prefix), "candidate.PDF")
    assert "Candidate test CV" in text
    assert "Spring Boot experience" in text


@pytest.mark.parametrize("content", [
    b"not a PDF",
    b"<html>%PDF-1.7</html>",
    b"unrelated content\n%PDF-1.7\n",
    b" " * 1024 + b"%PDF-1.7\n",
])
def test_pdf_signature_inside_unrelated_content_or_beyond_header_limit_is_rejected(content):
    with pytest.raises(ValueError, match="not a PDF"):
        DocParser().parse_bytes_to_markdown(content, "candidate.pdf")
