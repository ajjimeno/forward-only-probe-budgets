# make audit    recompute every headline number of the paper from experiments/ (no GPU, no
#               model needed); `python src/audit.py path/to/main.tex` also checks that the
#               paper's LaTeX source states each one
# make figures  redraw paper/fig/*.pdf from experiments/
# make assets   check the downloaded checkpoint and grid-task files against assets.sha256
PY ?= python

.PHONY: audit figures assets

audit:
	@$(PY) src/audit.py

figures:
	@$(PY) src/make_figures.py

assets:
	@sha256sum -c assets.sha256
