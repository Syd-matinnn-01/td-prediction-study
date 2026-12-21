# Technical Debt Score and Future Bug-Fix Commits

Scripts and per-file results for the study **"Can a Static-Analysis-Based Technical Debt Score Predict Future Bug-Fix Activity? An Empirical Study of Open-Source JavaScript Repositories"** (Saiyed Mohammadmatin, Dr. Sheshang Degadwala, Sigma University, Vadodara).

The study measures a simple Technical Debt Score (function complexity + duplicated code) on an old snapshot of a project and checks whether it predicts the bug-fix commits each file receives afterwards, with file size controlled.

## What is in this repository

| File | Purpose |
|---|---|
| `td-analyze.js` | Preliminary cross-sectional check: measures today's code and counts bug-fix commits over the whole history |
| `td-split.js` | Main time-split analysis: measures an old snapshot (default 24 months before the latest commit) and counts bug-fix commits after it |
| `analyze_results.py` | Statistics used in the paper (partial Spearman correlation, bootstrap intervals, pooling, supplementary model) |
| `results/` | The per-file CSV files produced by the two scripts (8 files: 4 projects x 2 analyses) |

## Requirements

* Node.js and git
* Python 3 with `pandas`, `numpy`, `scipy` (only for `analyze_results.py`)
* Internet on the first run: the scripts download ESLint 10.16.0 and jscpd 5.4.3 through `npx`

## Projects and exact commits

Repositories were cloned with their full history in November 2026. Commit ids are the first 10 characters.

| Project | Repository | Source folder | Latest commit analysed | Snapshot commit |
|---|---|---|---|---|
| axios | https://github.com/axios/axios | `lib` | a138304817 (2026-11-28) | 415ca94401 (2024-11-25) |
| express | https://github.com/expressjs/express | `lib` | 43fca52d28 (2026-11-02) | b31910c542 (2024-10-29) |
| jquery | https://github.com/jquery/jquery | `src` | effd615f00 (2026-11-17) | d5ebb464de (2024-11-05) |
| mocha | https://github.com/mochajs/mocha | `lib` | 04eb516fe7 (2026-11-23) | 34e0e52e04 (2024-11-16) |

The snapshot is the last commit made at least 24 months before the latest commit.

## How to run

```
git clone https://github.com/expressjs/express.git
git clone https://github.com/axios/axios.git
git clone https://github.com/mochajs/mocha.git
git clone https://github.com/jquery/jquery.git

node td-analyze.js express lib
node td-analyze.js axios lib
node td-analyze.js mocha lib
node td-analyze.js jquery src

node td-split.js express lib 24
node td-split.js axios lib 24
node td-split.js mocha lib 24
node td-split.js jquery src 24

python analyze_results.py results
```

Run the scripts from the folder that contains the cloned repositories. Results are written to `results/`. To reproduce the exact numbers of the paper, check out the "latest commit analysed" listed above in each repository before running (the projects keep changing).

## Measurements per file

| Column | Meaning |
|---|---|
| `loc` | Non-empty lines in the file |
| `complexFunctions`, `complexityExcess`, `maxComplexity` | Functions above the ESLint complexity limit of 5, the sum of (complexity - 5) over them, and the largest complexity |
| `dupLines` | Duplicated lines found by jscpd (a block repeated in the same file counts once) |
| `densityComplexity`, `densityDuplication` | The two measures per 100 lines |
| `score` | 100 x (0.6 x normalised complexity density + 0.4 x normalised duplication density), normalised inside each project |
| `priorFixes`, `priorCommits` | Commits up to the snapshot touching the file (with "fix" in the message / all commits) |
| `futureFixes`, `futureCommits` | Commits after the snapshot touching the file (with "fix" in the message / all commits) |
| `existsAtHead` | The file still exists today under the same path (only these files are analysed) |

## Planned analysis (fixed before looking at the results)

Main test: partial Spearman correlation of `score` and `futureFixes`, controlling for `loc`, inside each project, then pooled over the projects with at least 8 files. A second version also controls for `priorFixes`.

## Limitations

A commit counts as a bug fix when its message contains the word "fix"; this is a rough proxy and was not checked manually. Files that were renamed or moved after the snapshot are excluded. Only four JavaScript projects were studied.
