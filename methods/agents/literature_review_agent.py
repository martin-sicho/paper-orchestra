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

import json
import os
import re
import datetime
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict
from pydantic import BaseModel
from google.genai import types  # type: ignore

from methods.prompts.literature_review_agent import (
    literature_review_agent_writter_prompt,
)
from utils.gemini_utils import call_gemini_with_contents, parse_gemini_latex_results
from utils.scholar_utils import (
    s2_title_search,
    literature_search,
    is_topically_relevant,
    content_terms,
    doi_from_record,
    load_search_config,
    SEARCH_CONFIG_FILENAME,
)


def _bib_escape(value: str) -> str:
    """Make API metadata safe to drop into a BibTeX field.

    Journal names and titles arrive as plain text from Europe PMC and Semantic
    Scholar, so an ampersand in "Cell host & microbe" reaches LaTeX as an
    alignment tab and a percent sign comments out the rest of the line. Both
    are fatal in the bibliography and point nowhere near the real cause.
    """
    if not value:
        return value
    out = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            out.append(value[i : i + 2])
            i += 2
            continue
        out.append("\\" + ch if ch in "&%#_" else ch)
        i += 1
    return "".join(out)


class CandidatePaper(BaseModel):
    title: str
    year: int
    reason: str


class DiscoveryResult(BaseModel):
    section_name: str
    candidates: List[CandidatePaper]


class PaperData(BaseModel):
    citation_key: str
    title: str
    authors: List[str]
    venue: str
    year: int
    abstract: str
    citation_count: int
    found_in_section: str
    reason: str
    journal: Optional[str] = None
    volume: Optional[str] = None
    pages: Optional[str] = None
    publication_date: Optional[str] = None
    doi: Optional[str] = None


class WriterOutput(BaseModel):
    sections_written: List[str]
    latex_code: str


class HybridLiteratureAgent:
    def __init__(
        self,
        idea_path: str,
        experimental_log_path: str,
        latex_template_path: str,
        conference_guidelines_path: str,
        output_dir: str,
        model_name: str = "gemini-3.1-pro-preview",
        max_workers: int = 5,
    ):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model_name = model_name
        self.max_workers = max_workers
        self.context_paths = {
            "idea.md": idea_path,
            "experimental_log.md": experimental_log_path,
            "template.tex": latex_template_path,
            "conference_guidelines.md": conference_guidelines_path,
        }
        self.context_files = self._load_context_files()
        # Paper discovery queries bibliographic APIs directly (see
        # _discover_candidates), so no model-side search tool is needed. Which
        # APIs, and the field vocabulary used to screen their hits, come from
        # an optional literature_search.json next to the idea file.
        search_config_path = os.path.join(
            os.path.dirname(os.path.abspath(idea_path)), SEARCH_CONFIG_FILENAME
        )
        self.search_config = load_search_config(search_config_path)
        if os.path.exists(search_config_path):
            print(f" >> Literature search config: {search_config_path}")
        print(
            f" >> Literature search sources: {', '.join(self.search_config.sources)}"
        )

        self.registry_lock = threading.Lock()
        self.print_lock = threading.Lock()

    def _safe_print(self, message: str):
        """Thread-safe printing to prevent garbled output."""
        with self.print_lock:
            print(message)

    def run(
        self,
        outline_path: str,
        cutoff_date: Optional[str] = None,
    ):
        if not cutoff_date:
            cutoff_date = datetime.datetime.now().strftime("%Y-%m")

        self._safe_print(
            f"🚀 Starting Fast Hybrid Literature Agent (Cutoff: {cutoff_date}, Threads: {self.max_workers})..."
        )

        with open(outline_path, "r") as f:
            outline = json.load(f)

        outline_output_path = f"{self.output_dir}/outline_v1.json"
        unique_papers_registry: Dict[str, PaperData] = {}
        processed_tasks = set()

        # --- PHASE 1: DISCOVERY & RETRIEVAL ---
        self._safe_print(f"📚 Phase 1: Analyzing Plan & Executing Search Tasks...")

        search_tasks = self._collect_search_tasks(outline)
        self._safe_print(
            f"    -> Identified {len(search_tasks)} distinct search tasks."
        )

        self._execute_tasks_in_parallel(
            search_tasks, outline, unique_papers_registry, processed_tasks, cutoff_date
        )

        self._safe_print(
            f"\n✨ Final Count: {len(unique_papers_registry)} unique enriched papers retrieved."
        )

        # --- PHASE 2: ASSET GENERATION ---
        final_papers_list = list(unique_papers_registry.values())
        bibtex_str = self._generate_bibtex(final_papers_list)
        citation_map = self._generate_citation_map(final_papers_list)

        self._safe_print("🔄 Injecting citations back into Outline...")
        updated_outline = self._inject_citations_into_outline(
            outline, unique_papers_registry
        )

        # --- PHASE 3: WRITING ---
        self._safe_print("✍️  Phase 3: Writing Introduction & Related Work...")
        latex_content = self._synthesize_content(
            updated_outline, final_papers_list, cutoff_date
        )

        # --- PHASE 4: SAVING ---
        self._save_outputs(
            latex_content,
            bibtex_str,
            citation_map,
            updated_outline,
            outline_output_path,
        )
        self._safe_print(
            f"✅ Done! Literature Review Outputs saved to {self.output_dir}/"
        )

    def _execute_tasks_in_parallel(
        self, tasks, outline, registry, processed_tasks_set, cutoff_date
    ):
        """Run a batch of search tasks concurrently."""
        active_tasks = []
        for task in tasks:
            task_id = f"{task['section']}:{task['focus']}"
            if task_id in processed_tasks_set:
                continue
            active_tasks.append(task)
            processed_tasks_set.add(task_id)

        if not active_tasks:
            return

        self._safe_print(f"   🔎 Phase 1a: Google Candidates Discovery (MaxPool=10)...")
        all_candidates_with_tasks = []

        with ThreadPoolExecutor(max_workers=10) as executor:  # Fast for Google Search!
            future_to_task = {
                executor.submit(
                    self._process_search_task_google, task, outline, cutoff_date
                ): task
                for task in active_tasks
            }
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    cands = future.result()
                    if cands:
                        for cand_item in cands:
                            all_candidates_with_tasks.append(
                                {"cand": cand_item, "task": task}
                            )
                except Exception as exc:
                    self._safe_print(
                        f"      ❌ Google Search failed for '{task['focus'][:20]}...': {exc}"
                    )

        self._safe_print(
            f"   📊 Phase 1b: Semantic Scholar Enrichment (Rate-limited, sequential)..."
        )
        import time

        for item in all_candidates_with_tasks:
            cand = item["cand"]
            # The pause exists to respect external API rate limits, so it is
            # only needed when this candidate will actually trigger a lookup.
            needs_lookup = not (isinstance(cand, dict) and cand.get("metadata"))
            if needs_lookup:
                time.sleep(1.0)
            self._enrich_and_register_paper(
                cand, item["task"], registry, cutoff_date
            )

    def _collect_search_tasks(self, outline: Dict) -> List[Dict]:
        tasks = []
        plan = outline.get("intro_related_work_plan", {})

        # 1. Introduction Macro-Tasks
        intro_strat = plan.get("introduction_strategy", {})
        for direction in intro_strat.get("search_directions", []):
            tasks.append(
                {
                    "section": "Introduction",
                    "focus": direction,
                    "context": f"Hook: {intro_strat.get('hook_hypothesis', '')}. Gap: {intro_strat.get('problem_gap_hypothesis', '')}",
                    "search_type": "exploration",
                }
            )

        # 2. Related Work Micro-Tasks
        rw_strat = plan.get("related_work_strategy", {})
        for sub in rw_strat.get("subsections", []):
            queries = sub.get("limitation_search_queries", [])
            if not queries:
                queries = [
                    f"{sub.get('subsection_title', '')} {sub.get('methodology_cluster', '')}"
                ]

            for q in queries:
                tasks.append(
                    {
                        "section": f"Related Work: {sub.get('subsection_title', 'General')}",
                        "focus": q,
                        "context": f"Mission: {sub.get('sota_investigation_mission', '')}. Hypothesis: {sub.get('limitation_hypothesis', '')}",
                        "search_type": "exploration",
                    }
                )

        # 3. Targeted Tasks (Must-Haves from Section Plan)
        blueprint = outline.get("section_plan", [])
        for section in blueprint:
            section_title = section.get("section_title", "Unknown Section")
            for subsection in section.get("subsections", []):
                sub_title = subsection.get("subsection_title", "General")
                bullets = subsection.get("content_bullets", [])
                context_str = " ".join(bullets)

                hints = subsection.get("citation_hints", [])
                for hint in hints:
                    tasks.append(
                        {
                            "section": f"{section_title} - {sub_title}",
                            "focus": hint,
                            "context": f"Must-have citation for section covering: {context_str}",
                            "search_type": "targeted",
                        }
                    )

        return tasks

    def _inject_citations_into_outline(
        self, outline: Dict, registry: Dict[str, PaperData]
    ) -> Dict:
        # Group keys by section name
        section_to_keys = {}
        for p in registry.values():
            sec = p.found_in_section
            if sec not in section_to_keys:
                section_to_keys[sec] = []
            section_to_keys[sec].append(p.citation_key)

        plan = outline.get("intro_related_work_plan", {})

        # Introduction
        intro_strat = plan.get("introduction_strategy", {})
        intro_keys = section_to_keys.get("Introduction", [])
        intro_strat["citation_candidates"] = list(set(intro_keys))

        # Related Work
        rw_strat = plan.get("related_work_strategy", {})
        for sub in rw_strat.get("subsections", []):
            key = f"Related Work: {sub.get('subsection_title', 'General')}"
            sub["citation_candidates"] = section_to_keys.get(key, [])

        # Other Sections
        blueprint = outline.get("section_plan", [])
        for section in blueprint:
            section_title = section.get("section_title", "Unknown Section")
            for sub in section.get("subsections", []):
                sub_title = sub.get("subsection_title", "General")
                key = f"{section_title} - {sub_title}"
                sub["citation_candidates"] = section_to_keys.get(key, [])
                if "citation_hints" in sub:
                    del sub["citation_hints"]

        return outline

    def _process_search_task_google(self, task, outline, cutoff_date) -> list:
        if task.get("search_type") == "targeted":
            self._safe_print(
                f"   🎯 Targeted Search [{task['section']}]: '{task['focus']}'"
            )
        else:
            self._safe_print(
                f"   🔎 Exploration [{task['section']}]: '{task['focus']}'"
            )

        retry_count = 0
        while retry_count < 3:
            try:
                candidates = self._discover_candidates(task, outline, cutoff_date)
                if candidates:
                    return candidates
                retry_count += 1
            except Exception as e:
                retry_count += 1
        return []

    def _enrich_and_register_paper(self, cand, task, registry, cutoff_date):
        cand_title = getattr(cand, "title", None) or cand.get("title")
        cand_year = getattr(cand, "year", None) or cand.get("year")
        cand_reason = getattr(cand, "reason", None) or cand.get("reason", "")

        norm_title = self._normalize_title(cand_title)

        with self.registry_lock:
            if norm_title in registry:
                return

        try:
            # Search results already carry full metadata; only titles recalled
            # by the model still need to be looked up and verified.
            s2_data = cand.get("metadata") if isinstance(cand, dict) else None
            if not s2_data:
                s2_data = s2_title_search(
                    cand_title, cand_year, cutoff_date, config=self.search_config
                )

            if s2_data:
                if not self._is_paper_allowed(s2_data, cutoff_date):
                    return

                if not s2_data.get("abstract", ""):
                    return

                authors_list = [a["name"] for a in s2_data.get("authors", [])]
                j_info = s2_data.get("journal") or {}

                abstract_text = s2_data.get("abstract") or ""
                if len(abstract_text) > 1500:
                    abstract_text = abstract_text[:1500] + "... [Truncated]"

                full_obj = PaperData(
                    citation_key=self._generate_key(
                        s2_data.get("authors", []),
                        s2_data.get("year"),
                        s2_data["title"],
                    ),
                    title=s2_data["title"],
                    authors=authors_list,
                    venue=s2_data.get("venue") or "arXiv",
                    year=s2_data.get("year") or cand_year,
                    abstract=abstract_text,
                    citation_count=s2_data.get("citationCount") or 0,
                    found_in_section=task["section"],
                    reason=cand_reason,
                    journal=j_info.get("name"),
                    volume=j_info.get("volume"),
                    pages=j_info.get("pages"),
                    publication_date=s2_data.get("publicationDate"),
                    doi=doi_from_record(s2_data),
                )

                final_norm_title = self._normalize_title(full_obj.title)

                with self.registry_lock:
                    if final_norm_title not in registry:
                        registry[final_norm_title] = full_obj
                        self._safe_print(
                            f"      -> 📚 Added enriched paper: {full_obj.title}"
                        )
        except Exception as e:
            pass

    def _is_paper_allowed(self, s2_data: Dict, cutoff_date_str: str) -> bool:
        if not cutoff_date_str:
            return True

        c_parts = [int(x) for x in cutoff_date_str.split("-")]
        c_y = c_parts[0]
        c_m = c_parts[1] if len(c_parts) > 1 else 12
        c_d = c_parts[2] if len(c_parts) > 2 else 1

        p_y, p_m, p_d = None, None, None
        if s2_data.get("publicationDate"):
            try:
                p_parts = [int(x) for x in str(s2_data["publicationDate"]).split("-")]
                p_y = p_parts[0]
                p_m = p_parts[1] if len(p_parts) > 1 else None
                p_d = p_parts[2] if len(p_parts) > 2 else None
            except:
                pass

        if p_y is None and s2_data.get("year"):
            p_y = int(s2_data["year"])

        if p_y is None:
            return True
        if p_y > c_y:
            return False
        if p_y < c_y:
            return True
        if p_m is None:
            return True
        if p_m > c_m:
            return False
        if p_m < c_m:
            return True
        if p_d is None:
            return True
        if p_d > c_d:
            return False

        return True

    def _generate_search_queries(self, task, core_problem, cutoff_date) -> List[str]:
        """Turns a search task into literal queries for a bibliographic API.

        The task's own focus is always used. For open-ended exploration the
        model is additionally asked for a couple of phrasings, since one wording
        rarely covers a topic; it writes queries rather than recalling papers.
        """
        focus = task.get("focus") or ""
        # A focus written as an instruction ("Find highly cited papers that
        # establish...") is useless as a database query: the terms are ANDed,
        # so the full sentence matches nothing and trimming it leaves the
        # generic opening words. Only an already keyword-like focus is used
        # directly; anything longer is left to the model to condense.
        queries = [focus] if 0 < len(content_terms(focus, limit=12)) <= 8 else []

        if task.get("search_type") == "targeted":
            return queries or ([focus] if focus else [])

        prompt = f"""
        Write 3 short keyword queries for searching a scientific literature
        database on the topic below.

        SEARCH TASK: {task['focus']}
        CONTEXT FOR TASK: {task['context']}
        BROADER PROJECT PROBLEM: {core_problem}

        RULES:
        - Each query is 3-8 keywords. No boolean operators, no quotes, no field prefixes.
        - Use the terminology that would appear in a paper's title or abstract.
        - Cover different phrasings or sub-aspects of the topic; do not repeat one wording.
        - Do NOT name specific papers, authors or years.

        Return JSON only: {{"queries": ["...", "...", "..."]}}
        """
        try:
            response_dict = call_gemini_with_contents(
                model_name=self.model_name,
                contents=[prompt],
                generation_configs={"temperature": 0.3},
                check_parsed_response_not_none=False,
            )
            parsed = response_dict.get("parsed_response") or {}
            for q in parsed.get("queries", [])[:3]:
                if isinstance(q, str) and 3 < len(q) < 200:
                    queries.append(q.strip())
        except Exception as e:
            self._safe_print(f"      ⚠️ Query generation failed: {e}")

        seen, unique = set(), []
        for q in queries:
            key = q.lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(q)
        return unique

    def _discover_candidates(self, task, outline, cutoff_date) -> List[CandidatePaper]:
        """Finds real candidate papers for a search task.

        Queries the configured bibliographic APIs directly. The model's built-in
        Google Search is unavailable through an OpenAI-compatible endpoint, and
        asking the model to recall titles instead yields mostly papers that do
        not exist, which the downstream verification step then discards.
        """
        intro_plan = outline.get("intro_related_work_plan", {}).get(
            "introduction_strategy", {}
        )
        core_problem = intro_plan.get("problem_gap_hypothesis", "N/A")

        is_targeted = task.get("search_type") == "targeted"
        per_query = 3 if is_targeted else 12

        candidates, seen_titles = [], set()
        for query in self._generate_search_queries(task, core_problem, cutoff_date):
            try:
                hits = literature_search(
                    query,
                    limit=per_query,
                    cutoff_date=cutoff_date,
                    config=self.search_config,
                )
            except Exception as e:
                self._safe_print(f"      ⚠️ Search failed for '{query}': {e}")
                continue

            for hit in hits:
                norm = self._normalize_title(hit["title"])
                if norm in seen_titles:
                    continue
                seen_titles.add(norm)

                # Database hits are screened too, not just model recall. The
                # backend ANDs the query's words, so every hit repeats them;
                # what it cannot judge is whether the paper is about the
                # subject or merely shares a technique. Requiring a subject
                # word keeps "deep learning antibiotic discovery" and drops
                # "random forest classification of neuroimaging data".
                if not is_topically_relevant(
                    hit["title"],
                    query,
                    require_subject=True,
                    config=self.search_config,
                ):
                    self._safe_print(
                        f"      ✗ Off-topic, discarded: {hit['title'][:70]}"
                    )
                    continue
                candidates.append(
                    {
                        "title": hit["title"],
                        "year": hit.get("year"),
                        "reason": f"Retrieved from {hit.get('source', 'literature search')} "
                        f"for: {query}",
                        # Carried through so registration can skip a second
                        # per-candidate lookup when the search already
                        # returned complete metadata.
                        "metadata": hit.get("metadata"),
                    }
                )

            if is_targeted and candidates:
                break

        if candidates:
            return candidates[:1] if is_targeted else candidates[:15]

        self._safe_print(
            f"      ↪ No database hits for '{task['focus']}'; falling back to model recall."
        )
        recalled = self._discover_candidates_from_model(
            task, core_problem, cutoff_date
        )

        # Papers recalled from memory are screened on topic before use. The
        # later verification step only confirms that a paper exists, not that it
        # belongs in this review, and an unscreened recall fills the
        # bibliography with real but unrelated biomedical literature.
        kept = []
        for cand in recalled:
            title = getattr(cand, "title", None) or (
                cand.get("title") if isinstance(cand, dict) else None
            )
            if title and is_topically_relevant(
                title, task["focus"], config=self.search_config
            ):
                kept.append(cand)
            elif title:
                self._safe_print(f"      ✗ Off-topic, discarded: {title[:70]}")
        return kept

    def _discover_candidates_from_model(
        self, task, core_problem, cutoff_date
    ) -> List[CandidatePaper]:
        """Last-resort discovery from the model's own memory.

        Only reached when the literature APIs return nothing. Anything invented
        here is still removed later by the title-verification step.
        """
        if task.get("search_type") == "targeted":
            prompt = f"""
            Identify the SPECIFIC academic paper described by this hint: "{task['focus']}".
            
            CONTEXT: {task['context']}
            CUTOFF DATE: Published BEFORE {cutoff_date}
            
            INSTRUCTIONS:
            1. Recall the EXACT title and year of this paper.
            2. If the hint refers to a dataset, model architecture, or baseline (e.g., "research paper introducing..."), you MUST find the primary, original paper that introduced it.
            3. Return EXACTLY 1 candidate paper that matches best.
            4. Only return a paper you are confident actually exists. Return an empty list rather than guessing.

            YOU MUST return the results in json format (```json content```) following this schema:
            {DiscoveryResult.model_json_schema()}
            """
        else:
            prompt = f"""
            Find 10-15 highly relevant, influential academic papers matching the search task. Do not force results; only return strictly relevant papers.
            
            SEARCH TASK: {task['focus']}
            CONTEXT FOR TASK: {task['context']}
            BROADER PROJECT PROBLEM: {core_problem}
            CUTOFF DATE: Published BEFORE {cutoff_date}
            
            INSTRUCTIONS:
            1. Recall REAL, published papers only.
            2. Only return papers published in top-tier journals or conferences, or highly-cited works, or the exact state-of-the-art relevant to the task.
            3. Only return papers you are confident actually exist. Return fewer papers rather than guessing.

            YOU MUST return the results in json format (```json content```) following this schema:
            {DiscoveryResult.model_json_schema()}
            """

        response_dict = call_gemini_with_contents(
            model_name=self.model_name,
            contents=[prompt],
            generation_configs={
                "temperature": 0.1 if task.get("search_type") == "targeted" else 0.4,
            },
        )

        if response_dict["parsed_response"]:
            return response_dict["parsed_response"].get("candidates", [])
        return []

    def _synthesize_content(self, outline, papers: List[PaperData], cutoff_date: str):
        paper_keys = [p.citation_key for p in papers]
        papers_payload = [p.model_dump() for p in papers]

        context_payload = {
            "template.tex": self.context_files.get("template.tex", ""),
            "intro_related_work_plan": outline.get("intro_related_work_plan", {}),
            "project_idea": self.context_files.get("idea.md", ""),
            "project_experimental_log": self.context_files.get(
                "experimental_log.md", ""
            ),
            "citation_checklist": paper_keys,
            "collected_papers": papers_payload,
        }

        writer_system_prompt = literature_review_agent_writter_prompt.format(
            paper_count=len(papers),
            min_cite_paper_count=int(len(papers) * 0.9),
            cutoff_date=cutoff_date,
        )

        user_prompt = "Generate the LaTeX for Introduction and Related Work sections."
        response_dict = call_gemini_with_contents(
            model_name=self.model_name,
            contents=[user_prompt, json.dumps(context_payload)],
            generation_configs={"system_instruction": writer_system_prompt},
            result_parsing_func=parse_gemini_latex_results,
        )
        return response_dict["parsed_response"]

    def _generate_key(self, authors_raw, year, title):
        if not authors_raw:
            first_author = "Unknown"
        elif isinstance(authors_raw[0], dict):
            first_author = authors_raw[0]["name"].split()[-1]
        else:
            first_author = str(authors_raw[0]).split()[-1]

        clean_author = re.sub(r"[^a-zA-Z]", "", first_author).capitalize()
        year_str = str(year) if year else "2024"
        clean_title_str = re.sub(r"[^a-zA-Z0-9\s]", "", title.lower())
        words = clean_title_str.split()
        stopwords = {
            "the",
            "a",
            "an",
            "in",
            "on",
            "at",
            "for",
            "to",
            "of",
            "and",
            "is",
            "are",
            "with",
            "by",
            "study",
        }
        meaningful = [w.capitalize() for w in words if w not in stopwords]
        title_part = "".join(meaningful[:2]) if meaningful else "Paper"
        return f"{clean_author}{year_str}{title_part}"

    def _generate_bibtex(self, papers: List[PaperData]) -> str:
        entries = []
        seen_keys = set()
        for p in papers:
            base_key = p.citation_key
            unique_key = base_key
            suffix = "a"
            while unique_key in seen_keys:
                unique_key = f"{base_key}{suffix}"
                suffix = chr(ord(suffix) + 1)
            p.citation_key = unique_key
            seen_keys.add(unique_key)

            author_str = " and ".join(p.authors) if p.authors else "Unknown"
            entry_type = "article" if p.journal else "inproceedings"

            safe_title = _bib_escape(p.title)
            safe_author = _bib_escape(author_str)

            entry = f"@{entry_type}{{{p.citation_key},\n  title={{{safe_title}}},\n  author={{{safe_author}}},\n"
            if p.journal:
                entry += f"  journal={{{_bib_escape(p.journal)}}},\n"
            else:
                entry += f"  booktitle={{{_bib_escape(p.venue)}}},\n"
            entry += f"  year={{{p.year}}}"
            if p.volume:
                entry += f",\n  volume={{{p.volume}}}"
            if p.pages:
                entry += f",\n  pages={{{p.pages}}}"
            if p.doi:
                # achemso prints this only under the package's doi option; a
                # DOI in the .bib is harmless when that option is off.
                entry += f",\n  doi={{{_bib_escape(p.doi)}}}"
            entry += "\n}"
            entries.append(entry)
        return "\n\n".join(entries)

    def _generate_citation_map(self, papers: List[PaperData]) -> Dict[str, Dict]:
        return {
            p.citation_key: {
                "citation_key": p.citation_key,
                "title": p.title,
                "authors": p.authors,
                "venue": p.venue,
                "year": p.year,
                "abstract": p.abstract.strip(),
            }
            for p in papers
            if p.abstract
        }

    def _restore_preamble(self, latex: str) -> str:
        """Put the template's own preamble back, verbatim.

        The writer model is handed the whole template and returns the whole
        file, so the preamble survives only by being retyped correctly each
        run. It has no reason to change, and everything in it is load-bearing:
        drop one \\DeclareUnicodeCharacter line and the next micro sign in a
        caption kills the compile. Body from the model, preamble from disk.
        """
        source = self.context_files.get("template.tex", "")
        marker = "\\begin{document}"
        if not latex or marker not in source or marker not in latex:
            return latex
        pristine = source[: source.index(marker)]
        returned = latex[: latex.index(marker)]
        if returned.strip() != pristine.strip():
            print(
                " >> Note: writer model altered the preamble; restoring the "
                "template's own."
            )
        return pristine + latex[latex.index(marker) :]

    def _save_outputs(self, latex, bibtex, citation_map, outline, outline_path):
        latex = self._restore_preamble(latex)
        with open(
            f"{self.output_dir}/updated_template.tex", "w", encoding="utf-8"
        ) as f:
            f.write(latex)
        with open(f"{self.output_dir}/references.bib", "w", encoding="utf-8") as f:
            f.write(bibtex)
        with open(f"{self.output_dir}/citation_map.json", "w", encoding="utf-8") as f:
            json.dump(citation_map, f, indent=4)
        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, indent=4)

    def _load_context_files(self) -> Dict[str, str]:
        loaded = {}
        for name, path in self.context_paths.items():
            if os.path.exists(path):
                with open(path, "r") as f:
                    loaded[name] = f.read()
            else:
                loaded[name] = ""
        return loaded

    def _normalize_title(self, title):
        return re.sub(r"[^a-z0-9]", "", title.lower())
