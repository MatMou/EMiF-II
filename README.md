# Empirical Methods in Finance II

An eleven-week master's course by Mathis Mourey, published as a static website with GitHub Pages. Each week has lecture notes, a problem set, an Excel workbook and an executed Jupyter notebook with a study case.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | The published website (HTML, PDFs, workbooks, notebooks). |
| `course_source/plan/` | LaTeX source of the syllabus, bibliography and style file. |
| `course_source/weeks/weekNN/` | LaTeX notes, workbook, and in `_build/` the problem set, the notebook source and the script of the theory figures. |
| `course_source/solutions/` | Solution sets released to students. Empty at the start of the course. |
| `course_source/tools/config.py` | Course code, academic year, policies, repository name, week titles, summaries and readings. |
| `course_source/tools/` | `build_course.py` compiles PDFs and executes notebooks; `build_site.py` generates `docs/`; `make_hero_gif.py` draws the animation of the home page (it needs `cairocffi` and `ffmpeg`). |
| `course_source/tools/site_assets/` | Style sheet (colour palette at the top), script, icon and animation of the site. |

## Publishing on GitHub Pages

1. Create a new public repository on GitHub named `Empirical-Methods-in-Finance-II`, without a README. For another name or account, first change `REPOSITORY` in `course_source/tools/config.py`.
2. On GitHub, open **Settings > Pages** and set **Source** to *GitHub Actions*.
3. From this folder, commit and push the files:
   ```
   git init
   git add -A
   git commit -m "Publish course site"
   git branch -M main
   git remote add origin https://github.com/MatMou/Empirical-Methods-in-Finance-II.git
   git push -u origin main
   ```
4. The workflow in `.github/workflows/deploy.yml` rebuilds the course and publishes it at `https://matmou.github.io/Empirical-Methods-in-Finance-II/`. Follow its progress in the **Actions** tab.

If a rebuild fails, run the workflow by hand (**Actions > Build and deploy course site > Run workflow**) with *Recompile PDFs and re-run notebooks* unchecked. It then publishes the committed `docs/` folder.

## Releasing a solution set

The syllabus counts problem sets towards the grade and releases each solution set after the lab, so the repository contains no solution. After the lab of a week, add the PDF of its solution set to `course_source/solutions/`, for example `week03_solutions.pdf`, and push. The week page then links to it. Keep the other solution files outside this repository, because every file of a public repository can be read.

## Rebuilding after edits

Every push to `main` rebuilds the site, except a push that changes only this file. To build it on your own computer, you need a TeX distribution with `latexmk`, `pandoc`, `poppler-utils` and Python 3.12 or later.

```
pip install -r requirements.txt
cd course_source/tools
python build_course.py              # or: python build_course.py --weeks 3
python build_site.py --repo ../..   # regenerates docs/
```

## Data

The sheet `README` of each workbook states whether data are real or simulated, with their source and date of retrieval. Real data come from the Kenneth R. French Data Library, the dataset published by Amit Goyal and the US Department of the Treasury. Rights remain with these sources. Check their terms of use before publishing the workbooks, in particular those of the Kenneth R. French Data Library, whose files carry a copyright notice.

The scripts `_build/make_data.py` document how the workbooks were made. The build does not run them, and the raw downloads they read are not in the repository.
