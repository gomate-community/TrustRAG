"""Dispatch a file to the right parser based on its extension.

Parsers are imported on first use, so a missing optional dependency (e.g.
PyMuPDF for PDFs) only matters for the file types that need it.
"""
import importlib
import os
import re
from typing import Dict, List, Tuple

from loguru import logger

# (extension regex, module, class)
PARSERS: List[Tuple[str, str, str]] = [
    (r"\.docx?$", "trustrag.modules.document.docx_parser", "DocxParser"),
    (r"\.pdf$", "trustrag.modules.document.pdf_parser_fast", "PdfSimParser"),
    (r"\.xlsx?$", "trustrag.modules.document.excel_parser", "ExcelParser"),
    (r"\.pptx$", "trustrag.modules.document.ppt_parser", "PptParser"),
    (r"\.(txt|py|js|java|c|cpp|h|php|go|ts|sh|cs|kt)$", "trustrag.modules.document.txt_parser", "TextParser"),
    (r"\.(htm|html)$", "trustrag.modules.document.html_parser", "HtmlParser"),
    (r"\.(md|markdown)$", "trustrag.modules.document.markdown_parser", "MarkdownParser"),
]


class CommonParser:
    def __init__(self):
        self._cache: Dict[str, object] = {}

    @staticmethod
    def supported(file_path: str) -> bool:
        return any(re.search(p, file_path, re.IGNORECASE) for p, _, _ in PARSERS)

    def get_parser(self, file_path: str):
        for pattern, module, cls in PARSERS:
            if re.search(pattern, file_path, re.IGNORECASE):
                key = f"{module}.{cls}"
                if key not in self._cache:
                    self._cache[key] = getattr(importlib.import_module(module), cls)()
                return self._cache[key]
        raise NotImplementedError(
            f"File type of {os.path.basename(file_path)!r} is not supported yet "
            f"(supported: pdf, docx, xlsx, pptx, txt, html, md)")

    def parse(self, file_path: str):
        parser = self.get_parser(file_path)
        logger.info(f"Parsing {file_path} with {type(parser).__name__}")
        with open(file_path, 'rb') as f:
            content = f.read()
        return parser.parse(content)
