import logging
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from azure.ai.contentunderstanding.models import DocumentContent


SCRIPT = Path(__file__).resolve().parents[1] / "tools/model_infer/Azure-CU-OCR_img2md.py"


def span(md, text):
    return {"offset": md.index(text), "length": len(text)}


class AzureCuMarkdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("logging.FileHandler", return_value=logging.NullHandler()):
            cls.render = staticmethod(runpy.run_path(str(SCRIPT))["render_content_markdown"])

    def test_unwrap_only_structured_page_comments_and_keep_inner_markdown(self):
        header = "<!-- PageHeader: **Section 1** -->"
        footer = "<!-- PageFooter: ![Logo](figures/1.2) -->"
        number = "<!-- PageNumber: 14 -->"
        md = f"{header}\nBody\n{footer}\n{number}\n<!-- PageHeader: Example -->"
        content = DocumentContent({
            "markdown": md,
            "paragraphs": [
                {"role": "pageHeader", "span": span(md, header)},
                {"role": "pageNumber", "span": span(md, "14")},
            ],
            "figures": [{"role": "pageFooter", "span": span(md, "![Logo](figures/1.2)")}],
        })
        self.assertEqual(
            self.render(content),
            "**Section 1**\nBody\n![Logo](figures/1.2)\n14\n<!-- PageHeader: Example -->",
        )

    def test_unwrap_equations_but_not_diagram_labels_or_captioned_figures(self):
        for expr, caption, unwrap in [
            ("$25 + 2 = 27$", "Example", True),
            (r"$$A \rightarrow B$$", None, True),
            ("$$C$$", None, False),
            ("$$x_1$$", None, False),
            ("$x = y$", "Figure 1", False),
            ("$x = y$", "图 2", False),
            ("$x = y", None, False),
        ]:
            with self.subTest(expr=expr, caption=caption):
                md = f"![Step {expr}](figures/1.1)\n{caption or ''}"
                figure = {"span": span(md, md)}
                if caption:
                    figure["caption"] = {"content": caption}
                content = DocumentContent({
                    "markdown": md,
                    "figures": [figure],
                    "paragraphs": [
                        {"role": "formulaBlock", "span": span(md, expr)},
                        {"span": span(md, "Step")},
                    ],
                })
                self.assertEqual(self.render(content), f"Step\n\n{expr}\n{caption or ''}" if unwrap else md)
                content.paragraphs = content.paragraphs[:1]
                self.assertEqual(self.render(content), md)

    def test_unwrap_exercises_without_losing_currency_or_flattening_data(self):
        for parts, kind, merged, caption, unwrap in [
            (["$1+2=$", "$3+4=$", "$5+6=$", "$7+8=$"], "content", True, None, True),
            (["1. $a$", "2. $b$", "3. $c$", "4. $58"], "content", False, None, True),
            (["$$A_{11}$$", "$$A_{12}$$", "$$A_{21}$$", "$$A_{22}$$"], "content", False, None, False),
            (["$x=y$", "$a=b$", "$c=d$", "$e=f$"], "content", False, None, False),
            (["1. $a$", "2. $b$", "3. $c$", "$x$"], "content", True, None, False),
            (["1. $a$", "2. $b$", "3. $5", "4. $8"], "content", False, None, False),
            (["1. $a$", "2. $b$", "3. $c$", "4. $x+"], "content", False, None, False),
            (["1. $a$", "2. $b$", "3. $c$", "4. $d$"], "rowHeader", False, None, False),
            (["1. $a$", "2. $b$", "3. $c$", "4. $d$"], "columnHeader", False, None, False),
            (["1. $a$", "2. $b$", "3. $c$", "4. $d$"], "content", False, "Table 2", False),
        ]:
            with self.subTest(parts=parts, kind=kind, caption=caption):
                md = "<table>" + "".join(f"<tr><td>{p}</td></tr>" for p in parts) + "</table>"
                table = {
                    "span": span(md, md), "rowCount": len(parts), "columnCount": 1,
                    "cells": [{"kind": kind, "rowSpan": 2 if merged else 1}],
                }
                if caption:
                    table["caption"] = {"content": caption}
                content = DocumentContent({
                    "markdown": md, "tables": [table],
                    "paragraphs": [{"span": span(md, part)} for part in parts],
                })
                expected = "\n\n".join(parts).replace("$58", "&#36;58") if unwrap else md
                self.assertEqual(self.render(content), expected)
                content.paragraphs = content.paragraphs[:-1]
                self.assertEqual(self.render(content), md)


class AzureCuApiVersionTests(unittest.TestCase):
    def test_api_version_is_forwarded_only_when_configured(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "AZURE_CONTENT_UNDERSTANDING_ENDPOINT": "https://example.test",
                "AZURE_CONTENT_UNDERSTANDING_KEY": "test-key",
                "OMNIDOC_INPUT_DIR": directory,
                "OMNIDOC_OUTPUT_DIR": directory,
            }
            for version in (None, "2026-01-01-preview"):
                with (
                    self.subTest(version=version),
                    patch.dict(os.environ, environment, clear=True),
                    patch("logging.FileHandler", return_value=logging.NullHandler()),
                    patch("azure.ai.contentunderstanding.ContentUnderstandingClient") as factory,
                ):
                    if version is not None:
                        os.environ["AZURE_CONTENT_UNDERSTANDING_API_VERSION"] = version
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                    self.assertEqual(
                        factory.call_args.kwargs,
                        {"api_version": version} if version is not None else {},
                    )
