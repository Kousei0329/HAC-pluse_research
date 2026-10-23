#!/bin/bash
# Compile ieee_access_draft_ja.tex to PDF.
# Requires XeLaTeX (not pdflatex/lualatex) because of the xeCJK-based Japanese
# font setup in the preamble -- see the comment there for why CJKutf8 isn't used.
set -e
cd "$(dirname "$0")"
xelatex -interaction=nonstopmode -halt-on-error ieee_access_draft_ja.tex
xelatex -interaction=nonstopmode -halt-on-error ieee_access_draft_ja.tex
echo "Done: ieee_access_draft_ja.pdf"
