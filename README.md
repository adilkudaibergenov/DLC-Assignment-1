# Assignment 1 · Detecting unseen attacks in CIC-IDS2017

**Deep Learning in Cybersecurity** · Academic year 2026–2027

Astana IT University · School of Cybersecurity

| Student | Group | GitHub |
| --- | --- | --- |
| Adil Kudaibergenov | CS-2403 | [@adilkudaibergenov](https://github.com/adilkudaibergenov) |
| Sanzhar Almasov | CS-2403 | [@san612m](https://github.com/san612m) |

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-1/blob/main/Assignment1.ipynb)

Open [Assignment1.ipynb](Assignment1.ipynb) for the complete executable experiment, saved tables, learning curves and four traced errors. The first Python cell recalculates three metrics from the recorded MLP confusion matrix with no dependencies. All training code is embedded in the notebook and organized separately in [src](src).

## Recorded test performance

Three training seeds (42, 1024 and 2026), a single chronological split and one validation-selected threshold per run. Entries are means ± sample standard deviations. PR-AUC is computed as average precision.

| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGB | .9600 ± .0126 | .9969 ± .0008 | .5886 ± .0393 | .8026 ± .0207 | .8116 ± .0193 | .0014 ± .0005 |
| Logistic | .9378 ± .0000 | .0000 ± .0000 | .0000 ± .0000 | .3635 ± .0000 | .4151 ± .0000 | .0000 ± .0000 |
| Residual MLP | .9026 ± .0624 | .9913 ± .0023 | .5232 ± .1230 | .7631 ± .0703 | .7750 ± .0648 | .0036 ± .0015 |

The tree ensemble has the highest mean AP. Logistic regression produces zero alerts after validation thresholding. Its precision is undefined and recorded as zero. MLP recall falls from 52.8% in the DDoS capture to 17.3% in PortScan. The pooled test score is dominated by DDoS.

![Test ranking and recall on the two Friday afternoon captures](results/performance.png)

| Model | Fit time (s) | Inference (ms / 1,000 flows) | MLP parameters |
| --- | ---: | ---: | ---: |
| HistGB | 10.55 ± 0.27 | 4.326 ± 1.246 | — |
| Logistic | 15.91 ± 0.88 | 0.471 ± 0.172 | — |
| Residual MLP | 18.20 ± 3.82 | 0.562 ± 0.108 | 8,673 |

Local Windows CPU run on Intel Core i3-13100F, four compute threads, approximately 32 GiB RAM. Measurements include the selected fits and exclude grid-search overhead. Inference includes scoring after preprocessing. Timing varies with background activity.

## Reproduce

**Google Colab** — Select **Open in Colab** above to view the saved outputs. For fresh training use Run all in a separate copy and provide the [official UNB ZIP](data/README.md) when prompted. The upload sends that archive to your Colab runtime. No Git clone or Drive mount is needed. Colab package versions and memory limits vary. Static examples refer to the recorded Windows run.

**Local** — Use Python 3.11. Save the archive as `data/MachineLearningCSV.zip`. Run these commands from the project root in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.prepare
.venv\Scripts\python.exe -m src.benchmark
.venv\Scripts\python.exe -m src.figures
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m jupyter lab Assignment1.ipynb
```

The commands regenerate the stored tables and plots. Run the notebook with the new results to refresh its embedded outputs. The full dataset is audited. The 70/15/15 benchmark retains 1,998,880 distinct pre-scaling patterns after cleaning, post-scaling overlap checks and systematic thinning. Exact individual session identifiers are unavailable in this release. Capture files and final feature vectors are checked separately.

## Evidence

- [Input audit](results/audit.json), [raw classes](results/raw_classes.csv) and [feature decisions](results/features.csv)
- [Capture assignment](results/captures.csv), [split counts](results/classes.csv) and [overlap checks](results/overlap.csv)
- [Tuning trials](results/validation.csv), [training history](results/history.csv) and [learning curves](results/learning.png)
- [Test runs](results/runs.csv), [shift slices](results/slices.csv), [confusion matrices](results/confusion.png) and [case records](results/cases.csv)

## Attribution

Data from [UNB CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). See [data provenance and paper](data/README.md) for the archive digest, preliminary mirror and publication. The official download reproduced the model arrays exactly. Raw flows and local checkpoints are excluded from Git.

OpenAI Codex assisted with experiment design, code, execution, tests, plots and interpretation. The automated checks validate the split, restoration, thresholds and metric arithmetic. Course permission and individual understanding require student review.
