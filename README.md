# Assignment 1 · Detecting unseen attacks in CIC-IDS2017

**Deep Learning in Cybersecurity** · Academic year 2026–2027

Astana IT University · School of Cybersecurity

| Student | Group | GitHub |
| --- | --- | --- |
| Adil Kudaibergenov | CS-2403 | [@adilkudaibergenov](https://github.com/adilkudaibergenov) |
| Sanzhar Almasov | CS-2403 | [@san612m](https://github.com/san612m) |

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-1/blob/main/Assignment1.ipynb)

[View the executed notebook on GitHub](Assignment1.ipynb) · [Source code](src) · [Tests](tests)

The saved Colab experiment covers eight CIC-IDS2017 captures and 1,998,880 flows after cleaning and sampling. Training ends on Thursday morning. The final test uses the two Friday afternoon captures. The first code cell independently recalculates three metrics from the recorded seed-42 MLP confusion matrix.

## Google Colab results

The entries below are means ± sample standard deviations across seeds 42, 1024 and 2026. PR-AUC uses average precision (AP). Each model uses a validation threshold selected to maximize recall with at most 1% false positives on benign validation flows.

| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGB | 0.9600 ± 0.0126 | 0.9969 ± 0.0008 | 0.5886 ± 0.0393 | 0.8026 ± 0.0207 | 0.8116 ± 0.0193 | 0.0014 ± 0.0005 |
| Logistic | 0.9377 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3635 ± 0.0000 | 0.4151 ± 0.0000 | 0.0000 ± 0.0000 |
| Residual MLP | 0.9034 ± 0.0692 | 0.9912 ± 0.0031 | 0.5876 ± 0.0491 | 0.8006 ± 0.0264 | 0.8096 ± 0.0246 | 0.0039 ± 0.0015 |

HistGB had the highest AP. Its mean recall was close to the MLP's, with fewer false alarms. Logistic regression raised no alerts at the selected threshold. Its precision is undefined and displayed as zero.

**Shift check.** Mean recall fell from 59.23% on DDoS to 25.48% on PortScan for the MLP and from 59.12% to 40.91% for HistGB. DDoS accounted for 126,818 of 128,609 test attacks, so the pooled results hide many missed scans.

![Precision–recall and capture-level recall on Colab](results/performance.png)

| Model | Fit time (s) | Inference (ms / 1,000 flows) | MLP parameters |
| --- | ---: | ---: | ---: |
| HistGB | 40.071 ± 0.221 | 7.795 ± 0.078 | — |
| Logistic | 53.696 ± 1.925 | 0.190 ± 0.025 | — |
| Residual MLP | 84.010 ± 13.700 | 1.233 ± 0.041 | 8,673 |

The run used a Linux x86_64 Colab CPU with four compute threads, Python 3.13.18, PyTorch 2.14.1+cpu, scikit-learn 1.6.1, pandas 2.2.3 and NumPy 2.4.6. Fit times cover the selected configurations. Inference reports the median of 21 timed calls per seed, after warm-up on preprocessed data.

## Reproduce

**Google Colab** — Select **Open in Colab** to review the saved outputs. To retrain, use a separate copy in a fresh CPU runtime and provide the [official UNB archive](data/README.md) when prompted. The recorded examples and first-cell demo refer to this particular run. Timings, weights selected on validation and test scores can vary by environment.

**Local** — The local requirements target Python 3.11. Reproduce in a separate folder to keep the Colab files intact. Save the archive as `data/MachineLearningCSV.zip`. Run these commands from the project root in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.prepare
.venv\Scripts\python.exe -m src.benchmark
.venv\Scripts\python.exe -m src.figures
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m jupyter lab Assignment1.ipynb
```

The commands regenerate the stored tables and plots. Run the root notebook with the new results to refresh its embedded outputs. The full dataset is audited. The 70/15/15 benchmark retains 1,998,880 distinct pre-scaling patterns after cleaning, post-scaling overlap checks and systematic thinning. Exact individual session identifiers are unavailable in this release. Capture files and final feature vectors are checked separately.

## Colab evidence

- [Input audit](results/audit.json), [raw classes](results/raw_classes.csv) and [feature decisions](results/features.csv)
- [Capture assignment](results/captures.csv), [split counts](results/classes.csv) and [overlap checks](results/overlap.csv)
- [Tuning trials](results/validation.csv), [training history](results/history.csv) and [learning curves](results/learning.png)
- [Test runs](results/runs.csv), [shift slices](results/slices.csv), [confusion matrices](results/confusion.png) and [case records](results/cases.csv)

## Attribution

Data from [UNB CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). See [data provenance and paper](data/README.md) for the archive digest, preliminary mirror and publication. The official download reproduced the model arrays exactly. Raw flows and local checkpoints are excluded from Git.

OpenAI Codex assisted with experiment design, code, execution, tests, plots and interpretation. The automated checks validate the split, restoration, thresholds and metric arithmetic. Course permission and individual understanding require student review.
