# project2-visualization

Classifier visualization on the Iris dataset with Matplotlib. The project
compares logistic regression and random forest in the petal plane, draws the
3D decision plane and probability field of a binary versicolor/virginica
classifier, and replays saved classifier states.

## Contents

- `main.py` - supplied data/model pipeline. It loads Iris, makes the 105/45
  split, fits the models and calls the plotting functions.
- `tasks.py` - the four plotting functions (TODO A-D) and the optional
  `draw_frame` hook used by Task 4.
- `task4_replay.py` - Task 4 extension: replays `data/learning_states.npz`,
  plots the accuracy history and a reliability diagram, and writes a GIF.
- `data/` - saved classifier states and accuracy history.
- `outputs/` - generated figures.
- `report/` - `main.tex`, `main.pdf` and the figures used by the report.

## Reproduce

```bash
python -m pip install -r requirements.txt
python main.py --completed      # Tasks 1-3: six core figures
python task4_replay.py          # Task 4: replay/calibration figure + GIF
```

The figures are written to `outputs/`.

## Report

The report is `report/main.pdf`. To rebuild it:

```bash
cd report
xelatex main.tex
xelatex main.tex
```

The compiler must be XeLaTeX, because the report uses `xeCJK` for Chinese.

## Repository

https://github.com/ach3rry/project2-visualization
