#!/usr/bin/env bash
# Stage a source-only submission, compile in isolation and publish that PDF.
set -euo pipefail
cd "$(dirname "$0")"
stage=$(mktemp -d ./arxiv.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/figures"
cp judge-vs-react.tex "$stage/"
cp -R tables "$stage/"
while read -r fig; do
  cp "../eval/pit/figures/$fig" "$stage/figures/"
done < <(sed -n 's/.*\\includegraphics[^{}]*{\([^}]*\.png\)}.*/\1/p' judge-vs-react.tex)
(
  cd "$stage"
  if command -v pdflatex >/dev/null; then
    for pass in 1 2 3; do
      pdflatex -halt-on-error -interaction=nonstopmode judge-vs-react.tex >build.log ||
        { tail -40 build.log; exit 1; }
    done
    if grep -E 'undefined references|undefined citations|Rerun to get' build.log; then exit 1; fi
  else
    tectonic judge-vs-react.tex
  fi
  COPYFILE_DISABLE=1 tar czf judge-vs-react-arxiv.tar.gz judge-vs-react.tex tables figures
  mv judge-vs-react.pdf judge-vs-react-arxiv.tar.gz ..
)
echo "Built the paper and verified the source bundle."
