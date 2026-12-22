# Paper: *Judge vs. React*

Predicting Delayed Actions from Offline Visual Judgments.

| File | What it is |
|---|---|
| `judge-vs-react.pdf` | The arXiv-ready preprint (built artifact, committed for sharing). |
| `judge-vs-react.tex` | LaTeX source. |
| `judge-vs-react.md` | Readable Markdown version of the paper (prose tracks the `.tex`; the `.tex`/`.pdf` are the canonical arXiv artifact). |
| `blog.md` | The accessible blog writeup with the hero demo clip. |

## Build the PDF

Run `./reproduce.sh` from the repository root to regenerate figures,
tables and both artifacts. With the committed figures and tables, run
`bash paper/make-arxiv.sh` to compile just the paper in isolation. It uses
pdfLaTeX when available and falls back to Tectonic.

## Submit to arXiv

`judge-vs-react-arxiv.tar.gz` is the ready-to-upload, source-only bundle:
`judge-vs-react.tex`, the generated `tables/` directory and a `figures/` dir (arXiv extracts to one directory,
so the in-repo `../eval/pit/figures/` paths won't resolve there — the `.tex`
uses `\graphicspath` to find figures in either location, and a
`\pdftexversion`-guarded `\pdfoutput=1` so arXiv builds it with pdflatex).

1. Upload `judge-vs-react-arxiv.tar.gz` at arxiv.org (New Submission → upload the
   tarball). arXiv compiles the source itself; don't include the PDF.
2. Suggested category: `cs.AI` (cross-list `cs.LG`, `cs.CV`).

Rebuild the bundle any time with `./make-arxiv.sh` (regenerates the tarball from
the current `.tex` and figures; verifies a self-contained compile).
