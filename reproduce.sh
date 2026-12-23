#!/usr/bin/env bash
# No hosted calls. Run in the pinned environment even when invoked from elsewhere.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$#" == 0 ]]; then
  exec uv run --no-project --python 3.12 --with-requirements requirements-analysis.txt bash ./reproduce.sh --in-env
fi
[[ "$1" == --in-env ]] || exit 2
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export JVR_BIN=raycaster/build/jvr-raycaster
cmake -B raycaster/build -S raycaster
cmake --build raycaster/build
python -m eval.pit.analyze --perception ""
for f in fig_realmodel fig_clock fig_firstpassage fig_aim_real fig_aim_width; do
  python "eval/pit/realmodel/$f.py"
done
python eval/pit/realmodel/generations.py --fig
python -m eval.pit.realmodel.transfer
python -m eval.pit.realmodel.informed.control --verify > raycaster/build/informed.json
python -m eval.pit.realmodel.paper_tables
python -m eval.pit.realmodel.audit > raycaster/build/audit.json
python -m pytest eval/pit/tests -q
( cd raycaster && for t in tests/*.sh; do bash "$t"; done )
bash paper/make-arxiv.sh
