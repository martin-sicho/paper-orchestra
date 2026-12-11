# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This agent takes in a latex file with partially filled sections and fills in the missing sections.

It fills them ONE SECTION PER MODEL CALL. Asking a single call for the whole
compilable file does not work in practice: the model writes the early sections
well and then runs out of steam, so a real run left Methods, Results and
Conclusion holding the template's own placeholder sentences ("Results and
discussion here.") and emitted no figures at all, because every figure belongs
to a section it never wrote. A section at a time keeps each request small, and
each one carries only the figures assigned to it, which are then mandatory.

Input:
- outline.json: A JSON file containing the outline of the paper, including section headings and key points to cover in each section.
- template.tex: A LaTeX file with some sections (intro & related work) filled and others missing.
- idea.md: A detailed summary of the methodology, core contributions, and theoretical framework.
- experimental_log.md: A summary of experimental results, including raw data points, ablation studies, and performance metrics.
- conference_guidelines.md: The submission guidelines for the target conference.
- figures: A list of figures to be included in the paper, each with:
  - figure_path: str
  - figure_caption: str

Output:
- completed_paper.tex: The completed LaTeX file with all sections filled in.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from methods.prompts.section_writing_agent import section_writing_agent_prompt
from utils.gemini_utils import parse_gemini_latex_results
from utils.llm_backend_utils import call_llm_with_images, call_llm_with_text_prompt


# The template wraps every fillable region in a pair of identical banners:
#     %%%%%%%%% EXPERIMENTS %%%%%%%%%
#     Results and discussion here.
#     %%%%%%%%% EXPERIMENTS %%%%%%%%%
_MARKER_RE = re.compile(r"^[ \t]*%{3,}[ \t]*(.+?)[ \t]*%{3,}[ \t]*$", re.MULTILINE)

# "Results and discussion here.", "Abstract here.", ... -- the template's own
# stand-ins, which a filled section must replace.
_PLACEHOLDER_RE = re.compile(r"^[A-Za-z][A-Za-z,\- ]{0,70}here\.$", re.MULTILINE)

# Regions that are structural rather than prose; never sent to the model.
_SKIP_BLOCKS = {"REFERENCES", "APPENDIX", "BIBLIOGRAPHY"}

# Written last, once the body exists to summarise. Order within matters.
_SUMMARY_BLOCKS = ("ABSTRACT", "KEYWORDS")

# Where a figure goes when the model fails to place it.
_DEFAULT_FIGURE_BLOCK = "EXPERIMENTS"


class SectionWritingAgent:
    def __init__(
        self,
        outline_path: str,
        template_path: str,
        idea_path: str,
        experimental_log_path: str,
        citation_map_path: str,
        figures_info_path: str,
        guidelines_path: str,
        model_name: str = "gemini-3.1-pro-preview",
    ):

        self.model_name = model_name
        self.system_prompt = section_writing_agent_prompt

        self.outline_path = outline_path
        self.template_path = template_path
        self.idea_path = idea_path
        self.experimental_log_path = experimental_log_path
        self.citation_map_path = citation_map_path
        self.figures_info_path = figures_info_path
        self.guidelines_path = guidelines_path

    # ------------------------------------------------------------------ io

    def _read_file(self, file_path: str) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return f"[Error: File {file_path} not found]"

    def _read_json(self, file_path: str):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    # -------------------------------------------------------------- figures

    @staticmethod
    def _figure_name(fig: Dict, idx: int = 1) -> str:
        name = fig.get("name") or f"figure_{idx}.jpg"
        if not name.endswith((".png", ".jpg", ".jpeg", ".pdf")):
            name += ".png"
        return name

    def _format_figures_context(self, figures_info: List[Dict]) -> str:
        """
        Parses the specific figures_info.json format.
        Extracts 'name' -> used as filename (now includes extension).
        Extracts 'caption' -> used as caption.
        """
        if not figures_info:
            return "No figures provided."

        context = "### AVAILABLE FIGURES LIST\n"
        for idx, fig in enumerate(figures_info, 1):
            context += f"Item {idx}:\n"
            context += f"  - Filename: {self._figure_name(fig, idx)}\n"
            context += f"  - Caption: {fig.get('caption', 'No caption provided.')}\n"
            context += "--------------------------------------------------\n"
        return context

    def _image_path(self, name: str) -> Optional[str]:
        """The raster file for a figure, if it exists. PDFs cannot be sent."""
        path = os.path.join(os.path.dirname(self.figures_info_path), name)
        if os.path.exists(path) and not name.endswith(".pdf"):
            return path
        return None

    # --------------------------------------------------------------- blocks

    @staticmethod
    def _parse_blocks(template: str) -> List[Tuple[str, int, int]]:
        """Every %%% NAME %%% ... %%% NAME %%% region, as (name, body_start, body_end)."""
        opened: Dict[str, int] = {}
        blocks: List[Tuple[str, int, int]] = []
        for match in _MARKER_RE.finditer(template):
            name = match.group(1).strip()
            if name in opened:
                blocks.append((name, opened.pop(name), match.start()))
            else:
                opened[name] = match.end()
        blocks.sort(key=lambda b: b[1])
        return blocks

    @staticmethod
    def _needs_filling(name: str, body: str) -> bool:
        if name.strip().upper() in _SKIP_BLOCKS:
            return False
        stripped = body.strip()
        if not stripped:
            return True
        # A placeholder is short AND matches "... here." -- a written section
        # that happens to contain the word "here" is not mistaken for one.
        return len(stripped.split()) <= 30 and bool(_PLACEHOLDER_RE.search(stripped))

    @staticmethod
    def _ordered(names: List[str]) -> List[str]:
        """Body sections first; abstract and keywords once there is a body."""
        body = [n for n in names if n.strip().upper() not in _SUMMARY_BLOCKS]
        tail = [
            n
            for key in _SUMMARY_BLOCKS
            for n in names
            if n.strip().upper() == key
        ]
        return body + tail

    # ------------------------------------------------------------ citations

    def _format_citation_library(self, citation_map: Dict) -> str:
        if not citation_map:
            return "No citation data provided."

        context = "### REFERENCE LIBRARY (Use these keys for \\cite{})\n"
        for key, data in citation_map.items():
            authors_list = data.get("authors", [])
            authors = ", ".join(authors_list[:3])
            if len(authors_list) > 3:
                authors += " et al."
            context += f"--- Key: {key} ---\n"
            context += f"Title: {data.get('title', 'Unknown Title')}\n"
            context += f"Authors: {authors} ({data.get('year', 'N/A')})\n"
            context += f"Abstract: {data.get('abstract', 'No abstract available.')}\n\n"
        return context

    # ------------------------------------------------------- figure routing

    def _assign_figures(
        self, block_names: List[str], figures_info: List[Dict]
    ) -> Dict[str, List[Dict]]:
        """Decide which section each figure belongs to, then guarantee coverage.

        Whatever the model answers, every figure ends up in exactly one section
        that is actually being written, so no figure can be dropped by routing.
        """
        assignment: Dict[str, List[Dict]] = {name: [] for name in block_names}
        if not figures_info or not block_names:
            return assignment

        fallback = next(
            (n for n in block_names if n.strip().upper() == _DEFAULT_FIGURE_BLOCK),
            None,
        ) or next(
            (n for n in block_names if n.strip().upper() not in _SUMMARY_BLOCKS),
            block_names[0],
        )

        listing = "\n".join(
            f"- {self._figure_name(f, i)}: {f.get('caption', '')[:300]}"
            for i, f in enumerate(figures_info, 1)
        )
        prompt = (
            "Assign each figure to the section of a scientific paper where it "
            "belongs.\n\nSECTIONS (use these names exactly):\n"
            + "\n".join(f"- {n}" for n in block_names)
            + f"\n\nFIGURES:\n{listing}\n\n"
            "Reply with ONLY a JSON object mapping each figure filename to one "
            'section name, e.g. {"fig_x.jpg": "EXPERIMENTS"}. A schematic of the '
            "method belongs with the method; result plots belong with the results."
        )

        mapping = {}
        try:
            result = call_llm_with_text_prompt(
                prompt=prompt,
                model_name=self.model_name,
                generation_configs={"temperature": 0.0},
                check_parsed_response_not_none=True,
                return_json=True,
            )
            parsed = result.get("parsed_response")
            if isinstance(parsed, dict):
                mapping = parsed
        except Exception as exc:  # routing is advisory; never fatal
            print(f" > Figure assignment call failed ({exc}); using {fallback}.")

        by_name = {n.strip().upper(): n for n in block_names}
        for idx, fig in enumerate(figures_info, 1):
            name = self._figure_name(fig, idx)
            target = by_name.get(str(mapping.get(name, "")).strip().upper(), fallback)
            assignment[target].append({**fig, "name": name})
        return assignment

    # ------------------------------------------------------------- cleaning

    @staticmethod
    def _clean_section_body(text: str, section_name: str) -> str:
        """Strip anything the model added around the body itself."""
        body = parse_gemini_latex_results(text or "").strip()
        body = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", body).strip()
        # Drop banner lines and a repeated \section heading for this block.
        body = _MARKER_RE.sub("", body)
        body = re.sub(
            r"^\s*\\(?:sub)?section\*?\{[^}]*\}\s*(?:\\label\{[^}]*\}\s*)?",
            "",
            body,
            count=1,
        )
        for stray in (r"\documentclass", r"\begin{document}", r"\end{document}"):
            body = body.replace(stray, "")
        return SectionWritingAgent._escape_stray_percent(body.strip())

    @staticmethod
    def _escape_stray_percent(body: str) -> str:
        """Escape a bare % written as prose, e.g. "100 % viability".

        In LaTeX an unescaped % comments out the rest of the line. When one
        lands inside a \\caption{...} it swallows the closing brace, and the
        compile dies with a brace imbalance far from the real cause. Models
        write percentages in prose constantly, so this is not a rare event:
        three captions in one generated paper carried it.

        A % that starts a line is left alone -- that is a real comment.
        """
        out = []
        for line in body.split("\n"):
            stripped = line.lstrip()
            if stripped.startswith("%"):
                out.append(line)
                continue
            fixed, i = [], 0
            while i < len(line):
                ch = line[i]
                if ch == "\\" and i + 1 < len(line):
                    fixed.append(line[i : i + 2])
                    i += 2
                    continue
                fixed.append("\\%" if ch == "%" else ch)
                i += 1
            out.append("".join(fixed))
        return "\n".join(out)

    # ------------------------------------------------------------------ run

    def run(self, output_path: str) -> str:
        print(f" > Agent {self.__class__.__name__} starting...")

        try:
            outline_content = self._read_file(self.outline_path)
            template_content = self._read_file(self.template_path)
            idea_content = self._read_file(self.idea_path)
            log_content = self._read_file(self.experimental_log_path)
            guidelines_content = self._read_file(self.guidelines_path)
            citation_library = self._format_citation_library(
                self._read_json(self.citation_map_path)
            )
            figures_info = self._read_json(self.figures_info_path) or []
        except Exception as e:
            return f"Error reading input files: {str(e)}"

        blocks = self._parse_blocks(template_content)
        to_fill = [
            (name, start, end)
            for name, start, end in blocks
            if self._needs_filling(name, template_content[start:end])
        ]

        if not to_fill:
            print(" > No placeholder sections found; template left unchanged.")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(template_content)
            return template_content

        spans = {name: (start, end) for name, start, end in to_fill}
        names = self._ordered([name for name, _, _ in to_fill])
        print(f" > Sections to write ({len(names)}): {', '.join(names)}")

        assignment = self._assign_figures(
            [n for n in names if n.strip().upper() not in _SUMMARY_BLOCKS],
            figures_info,
        )
        for name, figs in assignment.items():
            if figs:
                print(f"    {name}: {', '.join(f['name'] for f in figs)}")

        written: Dict[str, str] = {}
        for name in names:
            figs = assignment.get(name, [])
            images = [p for p in (self._image_path(f["name"]) for f in figs) if p]

            if figs:
                figure_brief = (
                    "### FIGURES YOU MUST PLACE IN THIS SECTION (ALL OF THEM)\n"
                    + self._format_figures_context(figs)
                    + "\nFor EACH figure above emit one float, filename EXACTLY as "
                    "given and prefixed with figures/:\n"
                    "\\begin{figure}[htbp]\n\\centering\n"
                    "\\includegraphics[width=\\linewidth]{figures/FILENAME}\n"
                    "\\caption{THE CAPTION GIVEN ABOVE}\n\\label{fgr:SHORT-NAME}\n"
                    "\\end{figure}\n"
                    "Reference each one in the prose as Figure~\\ref{fgr:SHORT-NAME}. "
                    "Use no filename that is not listed above."
                )
            else:
                figure_brief = (
                    "### FIGURES\nThis section has no figures. Emit no "
                    "\\includegraphics and invent no filename."
                )

            placeholder_text = template_content[
                spans[name][0] : spans[name][1]
            ].strip()
            prior = (
                "\n\n".join(
                    f"--- ALREADY WRITTEN: {k} ---\n{v}" for k, v in written.items()
                )
                or "Nothing written yet."
            )

            user_prompt = f"""
You are writing ONE section of a paper: **{name}**.

--- INPUT: outline.json (Structure & Citation Candidates) ---
{outline_content}

--- INPUT: citation_map.json (Reference Library) ---
{citation_library}

--- INPUT: idea.md (Technical Method Details) ---
{idea_content}

--- INPUT: experimental_log.md (Raw Data for Tables) ---
{log_content}

--- INPUT: conference_guidelines.md ---
{guidelines_content}

{figure_brief}

--- SECTIONS OF THIS PAPER ALREADY WRITTEN (do not repeat them) ---
{prior}

--- THE PLACEHOLDER YOU ARE REPLACING ---
{placeholder_text}

**INSTRUCTION**
1. Write the body of the **{name}** section, in full, as compilable LaTeX.
2. Output the BODY ONLY: no \\section command, no \\documentclass, no preamble,
   no %%% banner lines, no markdown fences.
3. Ground every number in experimental_log.md. Invent no data.
4. Cite with \\cite{{key}} using keys from the Reference Library only.
5. Place every figure listed above, and no other.
6. This section must be complete prose. Do not emit a placeholder.
"""

            print(f" > Writing {name} ({len(images)} image(s))...")
            response = call_llm_with_images(
                prompt=user_prompt,
                images=images,
                generation_configs={
                    "system_instruction": self.system_prompt,
                    "temperature": 0.7,
                },
                model_name=self.model_name,
                result_parsing_func=parse_gemini_latex_results,
                check_parsed_response_not_none=True,
            )
            body = self._clean_section_body(response["parsed_response"], name)
            if not body:
                print(f" > WARNING: {name} came back empty; placeholder kept.")
                continue
            written[name] = body
            print(f"    {name}: {len(body.split())} words")

        # Splice the written bodies back in, leaving everything else untouched.
        pieces, cursor = [], 0
        for name, start, end in to_fill:
            if name not in written:
                continue
            pieces.append(template_content[cursor:start])
            pieces.append(f"\n{written[name]}\n")
            cursor = end
        pieces.append(template_content[cursor:])
        final_latex = "".join(pieces)

        self._report_figures(final_latex, figures_info)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(final_latex)

        print(f" > Paper saved to {output_path}")
        return final_latex

    # ----------------------------------------------------------- validation

    def _report_figures(self, latex: str, figures_info: List[Dict]) -> None:
        """Say plainly which figures made it in and which names were invented."""
        if not figures_info:
            return
        expected = [self._figure_name(f, i) for i, f in enumerate(figures_info, 1)]
        refs = re.findall(
            r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}", latex
        )
        missing = [n for n in expected if not any(n in r for r in refs)]
        invented = [r for r in refs if not any(n in r for n in expected)]
        print(f" > Figures placed: {len(expected) - len(missing)}/{len(expected)}")
        if missing:
            print(f" > WARNING: figures never placed: {', '.join(missing)}")
        if invented:
            print(f" > WARNING: invented filenames: {', '.join(invented)}")
