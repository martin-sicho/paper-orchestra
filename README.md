# <div align="center">🎻 PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing</div>
<div align="center">Yiwen Song<sup>1</sup>, Yale Song<sup>1</sup>, Tomas Pfister<sup>1</sup>, and Jinsung Yoon<sup>1</sup></div>
<div align="center"><sup>1</sup>Google Cloud AI Research</div>
<br><br>

PaperOrchestra is a multi-agent framework for automated AI research paper writing. It flexibly transforms unconstrained pre-writing materials (ideas and experimental logs) into submission-ready LaTeX manuscripts, including comprehensive literature synthesis and generated visuals, such as plots and conceptual diagrams.

Acting like an orchestrated team of specialized agents, it handles outline generation, literature review, section writing, content refinement, and plotting to close the gap between raw research materials and submission ready papers.

<div align="center">
  <img src="assets/overview.png" alt="PaperOrchestra Overview" width="90%"/>
</div>

## Key Features

- **Multi-Agent Pipeline**: Orchestrates specialized agents (Outline, Literature Review, Section Writing, Content Refinement, Plotting) for end-to-end paper generation.
- **Comprehensive Literature Synthesis**: Automatically searches, prioritizes, and integrates relevant literature into the manuscript.
- **Visuals Generation**: Generates plots and supports the inclusion of conceptual diagrams.
- **LaTeX Automation**: Produces submission-ready LaTeX manuscripts adhering to target conference templates.

## Installation

1.  **Environment Setup**: The project relies on a Conda environment named `paper_orchestra`. You can set up a similar environment with Python 3.11 and install the required dependencies.
    ```bash
    conda create -n paper_orchestra python=3.11
    conda activate paper_orchestra
    pip install -r requirements.txt
    ```

2.  **System Tools**:
    *   A LaTeX distribution providing `pdflatex` and `bibtex` (e.g. TeX Live). The final PDF is built with `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`.
    *   Only with `--use_plotting true`: the [draw.io desktop](https://github.com/jgraph/drawio-desktop) CLI, which renders the conceptual diagrams. It is looked up as `drawio` on the `PATH`, or set `DRAWIO_PATH`. On a machine without a display, install `xvfb-run` as well; it is used automatically when neither `DISPLAY` nor `WAYLAND_DISPLAY` is set.

3.  **Environment Variables**: Create a `.env` file in the root of the project. The easiest way is to copy the provided example and fill in your keys:
    ```bash
    cp .env.example .env
    ```
    [`.env.example`](.env.example) is a complete, commented configuration for the e-infra (CERIT) OpenAI-compatible gateway, with placeholders instead of keys. `.env` is git-ignored; never commit real keys.

    Every model call, whatever the model name, goes through an OpenAI-compatible client, so `OPENAI_API_KEY` is required. Point `OPENAI_BASE_URL` at any OpenAI-compatible endpoint (leave it unset for the official OpenAI API). Several defaults and internal calls name Gemini models (e.g. `gemini-3.1-pro-preview`); set `OPENAI_DEFAULT_MODEL` to replace every model name starting with `gemini` with a model your endpoint serves.
    ```env
    # Required
    OPENAI_API_KEY=your_api_key
    # Optional: OpenAI-compatible endpoint; unset = official OpenAI API
    OPENAI_BASE_URL=https://your-endpoint/v1
    # Optional: model used wherever a gemini-* model name is requested
    OPENAI_DEFAULT_MODEL=your_model

    # Optional: literature search. Semantic Scholar works without a key but is
    # heavily rate-limited. (Europe PMC, if enabled in literature_search.json,
    # needs no key.)
    SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key

    # Optional: only for the interactive demo, to email the result to yourself
    SMTP_EMAIL=your_email
    SMTP_PASSWORD=your_password
    ```

    Further optional settings (defaults in brackets):

    | Variable | Purpose |
    | --- | --- |
    | `OPENAI_FALLBACK_MODELS` | Comma-separated models tried, in order, when the requested model fails. |
    | `OPENAI_VISION_FALLBACK_MODELS` | Comma-separated models allowed to receive images. Requests with images go only to models listed here; if empty, they go to the requested model. |
    | `OPENAI_MAX_PARALLEL` | Maximum concurrent LLM requests [3]. |
    | `OPENAI_MIN_REQUEST_INTERVAL_SEC` | Minimum gap between LLM requests [0.25]. |
    | `OPENAI_REQUEST_TIMEOUT_SEC` | Timeout per LLM request [300]. |
    | `OPENAI_FAILURE_LIMIT` | Consecutive failures after which LLM calls stop [12]. |
    | `OPENAI_REASONING_EFFORT` | `reasoning_effort` sent to the models below [low]. |
    | `OPENAI_REASONING_EFFORT_MODELS` | Comma-separated model-name prefixes that accept `reasoning_effort` [glm-]. |
    | `SEMANTIC_SCHOLAR_MIN_INTERVAL_SEC` | Minimum gap between Semantic Scholar requests [1.1, also the minimum]. |
    | `EUROPEPMC_MAX_PARALLEL` | Maximum concurrent Europe PMC requests [2]. |
    | `EUROPEPMC_TIMEOUT_SEC` | Timeout per Europe PMC request [60]. |
    | `DRAWIO_PATH` | Path to the draw.io CLI [drawio]. |

## Dataset

The dataset used in the paper is **not included** in this code repository. It will be released separately at a later date.
Once available, you should download the dataset and place it under the `datasets/` directory.

One complete set of example materials *is* included, in [`datasets/example/raw_materials/`](datasets/example/raw_materials), so the pipeline can be run straight after installation. **These materials are entirely invented.** The project, the model, the datasets, the compounds and every number in them were written to demonstrate the pipeline; none of it describes real research, and nothing generated from it is a scientific result. See [Quick start](#quick-start-run-the-included-example).

## Usage

### Raw Materials
The raw materials directory holds what you know about the research before any paper text exists. The pipeline treats it as the only source of truth: every claim and number in the generated paper must come from these files.

```
raw_materials/
├── idea_sparse.md          # or idea_dense.md, see --idea_filename
├── experimental_log.md
├── literature_search.json  # optional
└── figures/                # optional
    ├── info.json
    ├── overview.png
    └── ...
```

*   **Idea** (`idea_sparse.md` by default; name set with `--idea_filename`): Markdown describing the problem, the core hypothesis, the proposed method and the expected contributions. It should not contain experiments or results. The paper uses two variants:
    *   *Sparse*: a short, "whiteboard-level" description in plain prose, with no LaTeX, formulas or hyperparameters. In the paper this is about 600 words and is the standard setting, mimicking a researcher's preliminary notes.
    *   *Dense*: the same content in full technical detail. Equations, loss functions and algorithms are written in LaTeX, and every variable is defined. In the paper this is about 1,100 words. It gives a more rigorous methods section.
*   **Experimental log** (`experimental_log.md`; name set with `--experimental_log_filename`): Markdown compiling every result the paper may report:
    *   the experimental setup, datasets, metrics and baselines
    *   raw numbers from the main experiments and ablations, as Markdown tables where they line up in a grid and as prose or bullet lists where they do not
    *   observations about any figures, written as plain factual statements
    *   the caveats and negative results that must survive into the manuscript

    The writing agents copy numbers only from this file and drop reviewer suggestions that would need results not in it. Plots are made from the numbers here. Comparisons with other methods are claimed only if the log contains them.
*   **Figures** (`figures/`, optional): existing figures (`.pdf`, `.png`, `.jpg`) to include in the paper, used only when running *without* `--use_plotting`. List them in `figures/info.json` so the writing agents know what each one shows; a figure not listed there is never referenced:
    ```json
    [
      {"name": "overview.png", "caption": "Overview of the proposed method. ..."}
    ]
    ```
    With `--use_plotting true` this folder is ignored. Every figure is then generated from the idea and experimental log: plots as matplotlib code, diagrams as draw.io files.
*   **Literature search settings** (`literature_search.json`, optional): which databases the literature review agent searches, and field vocabulary for filtering out off-topic hits. Without this file only Semantic Scholar is searched and no field-specific vocabulary is used. Every key is optional; word lists can be JSON lists or space-separated strings, and keys starting with `_` are ignored. A commented example is in [`datasets/example/raw_materials/literature_search.json`](datasets/example/raw_materials/literature_search.json), part of the invented example materials, though the search settings themselves are real and usable:
    ```json
    {
      "sources": ["europe_pmc", "semantic_scholar"],
      "abbreviations": {"mic": ["minimum", "inhibitory", "concentration"]},
      "subject_aliases": {"membrane": "bilayer lipid liposome vesicle"},
      "method_terms": "machine learning neural network classifier"
    }
    ```
    *   `sources`: databases to query: `semantic_scholar` (all fields) and/or `europe_pmc` (PubMed/MEDLINE and life-science preprints; recommended for biomedical work). When Europe PMC is enabled, it is also used to look up titles Semantic Scholar cannot resolve.
    *   `abbreviations`: abbreviations mapped to the words they stand for, so that "MIC" in a query matches "minimum inhibitory concentration" in a title.
    *   `subject_aliases`: a query word mapped to other names a relevant title may use instead, e.g. specific protein names for "viral".
    *   `method_terms`: words that describe a technique rather than the topic *in your field*. A search hit must share a topic word with the query, not just a method word. For a biology paper that uses machine learning, list the machine learning vocabulary here; for a machine learning paper, leave it out.

The materials should be self-contained. Don't include citations, URLs or references to figures and tables by number, and don't include text from a draft paper. The literature review agent finds and cites related work itself, and the LaTeX template and venue guidelines come from `--latex_template_dir`.

For a worked example of all of the above, see the (invented) materials in [`datasets/example/raw_materials/`](datasets/example/raw_materials), used by the commands below. See also [`frontend/examples/cvpr_example.json`](frontend/examples/cvpr_example.json) for a shorter example with a figure caption.

### Quick start: run the included example

[`datasets/example/raw_materials/`](datasets/example/raw_materials) holds an invented project on predicting MIC values for *Staphylococcus aureus* with a graph neural network: both idea variants, an experimental log and a literature search config.

> **The example data are made up.** No assay was run, no compound was measured and no model was trained. The datasets, performance numbers, ablations and the per-compound measurements in the experimental log were all written by hand so that the pipeline has something consistent to write about. A paper generated from them reads like a real one and reports nothing real; do not cite, publish or reuse its numbers.

It ships no figures, so run it with `--use_plotting true` and the figures are drawn from the numbers in the experimental log:

```bash
python paper_writing_cli.py \
  --raw_materials_dir datasets/example/raw_materials \
  --latex_template_dir templates/acs \
  --output_dir ./paper_output_example \
  --use_plotting true
```

The finished manuscript is written to `./paper_output_example/final_paper.pdf`, with its LaTeX sources in `./paper_output_example/latex_writeup/`. A full run makes thousands of model calls; expect it to take hours.

### Using the Python CLI directly

The same example with every option set explicitly. The model names are those of one OpenAI-compatible gateway; use whatever names your endpoint serves (`.env.example` lists the ones used during development):

```bash
python paper_writing_cli.py \
  --raw_materials_dir datasets/example/raw_materials \
  --latex_template_dir templates/acs \
  --output_dir ./paper_output_example \
  --idea_filename idea_dense.md \
  --research_model_name agentic \
  --drafting_model_name kimi-k3.1-pro \
  --reflection_model_name thinker \
  --plotting_model_name glm-5.3-flash \
  --use_plotting true \
  > ./paper_writing_example.log 2>&1
```

Swapping `--idea_filename idea_dense.md` for the default `idea_sparse.md` is the difference between the dense and sparse settings described above.

### Using the Bash Script

[`paper_writing_cli.sh`](paper_writing_cli.sh) wraps the same command, runs it in the background with `nohup` and writes its log to `./paper_writing_<RUN_ID>.log`. As shipped it runs the example above; edit `RUN_ID`, `RAW_MATERIALS_DIR` and `TEMPLATE_DIR` at the top of the script to point at your own materials.

```bash
./paper_writing_cli.sh
```

### Key Arguments
*   `--raw_materials_dir`: (Required) Directory containing the raw materials (see above). It is copied to `<output_dir>/raw_materials`.
*   `--latex_template_dir`: (Required) Directory containing the LaTeX template: `templates/cvpr2025`, `templates/iclr2025` or `templates/acs`.
*   `--output_dir`: Directory to output the generated paper. If not specified, `./paper_output_<timestamp>` is created. The paper is written to `final_paper.pdf`, its LaTeX sources to `latex_writeup/`.
*   `--idea_filename`: Idea file within the raw materials (Default: `idea_sparse.md`).
*   `--experimental_log_filename`: Experimental log file within the raw materials (Default: `experimental_log.md`).
*   `--research_cutoff`: Year-month cutoff (e.g. `2024-11`) for the literature review; later papers are excluded (Default: the current month).
*   `--use_plotting`: Enable the plotting agent workflow to generate figures: plots as matplotlib code, diagrams as draw.io files (Default: `false`). Accepts `true`, `1` or `yes`.
*   `--research_model_name`: LLM for the outline agent and the literature agent. These make hundreds of small search and relevance calls, so model *speed* dominates the runtime here (Default: `gemini-3.1-pro-preview`). The old name `--writer_model_name` still works.
*   `--drafting_model_name`: LLM for the section-writing agent, which drafts the manuscript prose in a few large calls, so model *quality* dominates here. Defaults to `--research_model_name`.
*   `--reflection_model_name`: LLM for reflection agents (Default: `gemini-3.1-pro-preview`).
*   `--plotting_model_name`: LLM for the plotting agent (Default: `gemini-3.1-pro-preview`).
*   `--plotting_max_critic_rounds`: Maximum self-correction rounds in the plotting agent (Default: `3`).
*   `--image_model_name`: Accepted for compatibility but no longer used: figures are rendered from code, not generated as images.

Model names starting with `gemini` are replaced by `OPENAI_DEFAULT_MODEL` when it is set (see above).

### Interactive Demo

We provide an interactive Streamlit demo for the paper generation pipeline. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

## Project Structure

*   `autoraters/`: Contains scripts for automated evaluation.
*   `frontend/`: Streamlit interactive demo.
*   `methods/`: Core logic for agents and pipeline execution.
*   `templates/`: LaTeX templates for target venues (`cvpr2025`, `iclr2025`, `acs`). Each holds `template.tex`, `references.bib` and a `guidelines.md` the agents follow. You can add your own template by creating a new subfolder under this directory.
*   `utils/`: Utility functions for API calls, PDF handling, etc.

## Citation

If you find this repo or our paper helpful, please cite it as follows:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

# Disclaimer

This is not an officially supported Google product.
