"""
Backward-compatibility proxy for app.common.doc_parser.
"""
from app.common.doc_parser import DocParser, doc_parser

__all__ = ["DocParser", "doc_parser"]
