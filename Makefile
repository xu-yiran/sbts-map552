# Regenerate everything from scratch:  make all   (about 15 minutes on an Apple M1 Max, then LaTeX)
PY ?= python3
# Engine: XeLaTeX by default; "-pdf" (pdfLaTeX) and "-lualatex" also work with a full TeX Live.
ENGINE ?= -xelatex
LATEXMK = latexmk $(ENGINE) -interaction=nonstopmode -halt-on-error

.PHONY: all results quick report slides test clean

all: results report slides

results:            ## every figure, table and number of the report -> results/
	$(PY) run_all.py

quick:              ## same pipeline with small samples -> results_quick/ (about 4 minutes)
	$(PY) run_all.py --quick

report:             ## report/rapport.pdf (reads results/)
	cd report && $(LATEXMK) rapport.tex

slides:             ## slides/soutenance.pdf (reads results/)
	cd slides && $(LATEXMK) soutenance.tex

test:               ## sanity tests (about 30 s)
	$(PY) tests/test_sbts.py

clean:              ## removes the LaTeX build files (the PDFs are kept)
	cd report && latexmk -c rapport.tex; cd ../slides && latexmk -c soutenance.tex
	rm -f report/*.xdv slides/*.xdv slides/*.nav slides/*.snm slides/*.vrb
