#!/usr/bin/env python3
"""Automated Black-Box QA, Ground-Truth Audit, and LaTeX Build Gate for TAN-Tissue.

Implements SPEC.md Section 6 + Final Publication Paper v2 acceptance hardening:
  1. Structural & file existence checks (main.tex, references.bib, 8 sections, 7 PDF+PNG figures).
  2. Pre-compile LaTeX syntax hygiene (zero Markdown backticks, zero unescaped text-mode underscores).
  3. LaTeX cross-reference, citation (33-key closed registry), image path, balanced braces/environments, and banned-package audit.
  4. Boundary-aware source-to-TeX ground-truth numeric audit (Step 1-4, Tracks 1-5, E1-E3, PC-3, Immune-TME, Phase 1b/2/3b, Web Lab parity, Lean 4 certificate) + table-row co-occurrence checks.
  5. Live Lean 4 dual-path, 12-module certificate & .olean artifact verification + full document-wide stale-phrase and Windows-path scan.
  6. Full pdflatex + bibtex + pdflatex x2 compilation gate + main.log / main.blg / PDF audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


REQUIRED_SECTIONS = [
    "00_abstract.tex",
    "01_intro.tex",
    "02_formulation.tex",
    "03_theory_lean4.tex",
    "04_experiments.tex",
    "05_redteam_limitations.tex",
    "06_conclusion.tex",
    "appendix.tex",
]

REQUIRED_FIGURES = [
    "fig01_architecture_and_mz",
    "fig02_step1_ablation",
    "fig03_step2_generalization",
    "fig04_step3_browning",
    "fig05_theory_stability_w1",
    "fig06_scaling_roofline_roadmap",
    "fig07_extended_frontier",
]

BANNED_PACKAGES = {
    "multirow",
    "algorithm2e",
    "algorithmic",
    "algorithm",
    "minted",
    "biblatex",
}

REGISTERED_BIB_KEYS = {
    "li2026tani",
    "li2026tanii",
    "browning2021",
    "freyer1986",
    "matthews2022organoid",
    "jin2016scratch",
    "jin2017reproducibility",
    "lachance2022",
    "wolf2022",
    "maska2023ctc",
    "lange2024zebrahub",
    "chen2022mosta",
    "schurch2020codex",
    "halpern2017liver",
    "lukonin2020",
    "adduri2025arcstate",
    "scout2026",
    "virtues2026",
    "ghaffarizadeh2018physicell",
    "breitwieser2021biodynamo",
    "kim2026npa",
    "beker2026waxmorph",
    "greenspan1976",
    "patankar1980",
    "zwanzig1961",
    "mori1965",
    "fournier2015",
    "bueno2008cardiac",
    "moura2021lean4",
    "paszke2019pytorch",
    "lam2015numba",
    "loshchilov2019adamw",
    "browning2020",
}

REQUIRED_LABELS = [
    "sec:intro",
    "sec:formulation",
    "sec:theory",
    "sec:experiments",
    "sec:redteam",
    "sec:conclusion",
    "app:proofs",
    "app:params",
    "app:datasets",
    "eq:tan_surprise",
    "eq:tan_attn",
    "eq:tan_surp_inject",
    "eq:tan_ode",
    "eq:readout_locks",
    "eq:patankar_pde",
    "eq:mech_force",
    "eq:biomass_update",
    "thm:mz_floor",
    "thm:bandpass_barrier",
    "thm:collision_memory",
    "thm:identifiability_gauges",
    "thm:stability_lyapunov",
    "thm:w1_anti_hacking",
    "prop:rcrit",
    "prop:breakdown",
    "lem:radial_w1",
    "tab:params_m3",
    "tab:lean_trace",
    "tab:data_provenance",
    "tab:step1_ablation",
    "tab:step2_summary",
    "tab:step3_browning",
    "tab:step4_scaling",
    "tab:extended_core",
    "tab:pc3_wetlab",
    "tab:frontier_prototypes",
    "tab:redteam_modes",
    "tab:sota_compare",
    "tab:roadmap_phases",
    "fig:arch_mz",
    "fig:step1_ablation",
    "fig:step2_gen",
    "fig:step3_browning",
    "fig:theory_stab",
    "fig:scaling_roofline",
    "fig:extended_frontier",
]

EXPECTED_LEAN_MODULES = [
    "Expressivity",
    "MoriZwanzig",
    "PDESolver",
    "DynamicsStability",
    "Identifiability",
    "AntiRewardHacking",
    "CoupledAndScaling",
    "BiologicalControlAnd3D",
    "NumericalRefinement",
    "MetabolismAndPK",
    "ECMVascular",
    "CardiacElectroMechanics",
    "LiverPBPKAndMultiorgan",
    "FMDistillationAndActiveLearning",
    "MillionCellAndClinicalDigitalTwin",
    "EvolutionaryAdaptiveTherapy",
    "OrganoidMorphogenesisAndSpatialPatterns",
    "AllTheorems",
]

STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


class QAReport:
    def __init__(self) -> None:
        self.passes: List[str] = []
        self.warnings: List[str] = []
        self.failures: List[str] = []

    def ok(self, msg: str) -> None:
        self.passes.append(msg)
        print(f"[PASS] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"[WARN] {msg}")

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"[FAIL] {msg}")

    @property
    def passed(self) -> bool:
        return len(self.failures) == 0


def strip_tex_comments(text: str) -> str:
    """Remove unescaped TeX comments while preserving line breaks."""
    out_lines: List[str] = []
    for line in text.splitlines():
        buf: List[str] = []
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "%":
                bs = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    break
            buf.append(ch)
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def _strip_verbatim_blocks(text: str) -> str:
    """Mask verbatim environments and \\verb delimiters while preserving line count."""
    def _blank_lines(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    text = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", _blank_lines, text, flags=re.DOTALL)
    text = re.sub(r"\\verb\*?(.)(.*?)\1", "", text)
    return text


def _mask_math_and_safe_args(text: str) -> str:
    """Strip math modes and non-typeset identifier arguments, preserving line numbers."""
    def _keep_newlines(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    s = _strip_verbatim_blocks(strip_tex_comments(text))

    # Mask display/inline math environments
    math_envs = r"(?:equation|align|gather|multline|eqnarray|flalign|alignat)\*?"
    s = re.sub(rf"\\begin\{{{math_envs}\}}.*?\\end\{{{math_envs}\}}", _keep_newlines, s, flags=re.DOTALL)
    s = re.sub(r"\$\$.*?\$\$", _keep_newlines, s, flags=re.DOTALL)
    s = re.sub(r"\\\[.*?\\\]", _keep_newlines, s, flags=re.DOTALL)
    s = re.sub(r"\\\(.*?\\\)", _keep_newlines, s, flags=re.DOTALL)

    # Inline $...$ respecting escaped \$
    out: List[str] = []
    i = 0
    n = len(s)
    in_math = False
    while i < n:
        ch = s[i]
        if ch == "$":
            bs = 0
            j = i - 1
            while j >= 0 and s[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                in_math = not in_math
                i += 1
                continue
        if in_math:
            if ch == "\n":
                out.append("\n")
        else:
            out.append(ch)
        i += 1
    s = "".join(out)

    # Mask identifier/path/citation/label arguments where '_' is valid without escaping
    cmd_single = (
        r"\\(?:label|(?:eq|page|auto|c|C|sub)?ref\*?|input|include|url|"
        r"nocite|cite(?:p|t|alt|alp|author|year|num)?\*?(?:\[[^\]]*\]){0,2})"
        r"\{[^{}]*\}"
    )
    s = re.sub(cmd_single, _keep_newlines, s)
    s = re.sub(r"\\(?:[cC]refrange)\{[^{}]*\}\{[^{}]*\}", _keep_newlines, s)
    s = re.sub(r"\\hyperref\[[^\]]*\]", "", s)
    s = re.sub(r"\\href\{[^{}]*\}", "", s)
    s = re.sub(r"\\includegraphics(?:\[(?:[^\[\]]|\{[^{}]*\})*\])?\{[^{}]*\}", _keep_newlines, s)
    return s


def check_structure_and_files(paper_dir: Path, report: QAReport) -> Dict[str, Path]:
    tex_files: Dict[str, Path] = {}
    main_tex = paper_dir / "main.tex"
    bib_file = paper_dir / "references.bib"

    for label, path in [("main.tex", main_tex), ("references.bib", bib_file)]:
        if path.is_file() and path.stat().st_size > 0:
            report.ok(f"Exists and non-empty: {label} ({path.stat().st_size} B)")
            if label.endswith(".tex"):
                tex_files[label] = path
        else:
            report.fail(f"Missing or empty required file: {path}")

    sec_dir = paper_dir / "sections"
    for sec in REQUIRED_SECTIONS:
        p = sec_dir / sec
        if p.is_file() and p.stat().st_size > 0:
            tex_files[f"sections/{sec}"] = p
        else:
            report.fail(f"Missing or empty section file: {p}")

    if all((sec_dir / s).is_file() and (sec_dir / s).stat().st_size > 0 for s in REQUIRED_SECTIONS):
        report.ok(f"All {len(REQUIRED_SECTIONS)} section files in sections/ exist and are non-empty")

    fig_dir = paper_dir / "figures"
    missing_figs: List[str] = []
    for fig in REQUIRED_FIGURES:
        for ext in (".pdf", ".png"):
            p = fig_dir / f"{fig}{ext}"
            if not (p.is_file() and p.stat().st_size > 0):
                missing_figs.append(f"{fig}{ext}")
    if missing_figs:
        report.fail(f"Missing or empty figure deliverables in figures/: {', '.join(missing_figs)}")
    else:
        report.ok(f"All {len(REQUIRED_FIGURES)} figure pairs (.pdf + .png = {2 * len(REQUIRED_FIGURES)} files) exist and are non-empty")

    return tex_files


def check_tex_syntax_hygiene(tex_contents: Dict[str, str], report: QAReport) -> None:
    """Catch literal Markdown backticks and unescaped text-mode underscores prior to pdflatex."""
    backtick_hits: List[str] = []
    underscore_hits: List[str] = []

    for name, raw in tex_contents.items():
        clean_nc = _strip_verbatim_blocks(strip_tex_comments(raw))
        for idx, line in enumerate(clean_nc.splitlines(), start=1):
            if "`" in line:
                backtick_hits.append(f"{name}:{idx} -> {line.strip()[:100]}")

        text_mode = _mask_math_and_safe_args(raw)
        for idx, line in enumerate(text_mode.splitlines(), start=1):
            if re.search(r"(?:^|[^\\])(?:\\\\)*_", line):
                underscore_hits.append(f"{name}:{idx} -> {line.strip()[:100]}")

    if backtick_hits:
        report.fail("Markdown backtick '`' in non-comment TeX: " + " | ".join(backtick_hits[:10]))
    else:
        report.ok(f"Zero Markdown backticks across all {len(tex_contents)} .tex files")

    if underscore_hits:
        report.fail("Unescaped text-mode '_' in TeX: " + " | ".join(underscore_hits[:10]))
    else:
        report.ok(f"Zero unescaped text-mode underscores across all {len(tex_contents)} .tex files")


def check_balanced_braces_and_envs(tex_contents: Dict[str, str], report: QAReport) -> None:
    brace_errors: List[str] = []
    env_errors: List[str] = []

    for name, raw in tex_contents.items():
        clean = _strip_verbatim_blocks(strip_tex_comments(raw))
        depth = 0
        line_no = 1
        for i, ch in enumerate(clean):
            if ch == "\n":
                line_no += 1
                continue
            if ch in ("{", "}"):
                bs = 0
                j = i - 1
                while j >= 0 and clean[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 1:
                    continue
                if ch == "{":
                    depth += 1
                else:
                    depth -= 1
                    if depth < 0:
                        brace_errors.append(f"{name}:{line_no} unexpected '}}'")
                        depth = 0
        if depth != 0:
            brace_errors.append(f"{name} unclosed '{{' (final depth={depth})")

        stack: List[Tuple[str, int]] = []
        for idx, line in enumerate(clean.splitlines(), start=1):
            for m in re.finditer(r"\\(begin|end)\{([^{}]+)\}", line):
                kind, env = m.group(1), m.group(2).strip()
                if kind == "begin":
                    stack.append((env, idx))
                else:
                    if not stack:
                        env_errors.append(f"{name}:{idx} \\end{{{env}}} with empty stack")
                    elif stack[-1][0] != env:
                        open_env, open_line = stack.pop()
                        env_errors.append(
                            f"{name}:{idx} \\end{{{env}}} mismatches \\begin{{{open_env}}} (line {open_line})"
                        )
                    else:
                        stack.pop()
        for open_env, open_line in stack:
            env_errors.append(f"{name}:{open_line} unclosed \\begin{{{open_env}}}")

    if brace_errors:
        report.fail("Unbalanced braces: " + "; ".join(brace_errors[:10]))
    else:
        report.ok(f"Balanced '{{}}' braces verified across all {len(tex_contents)} .tex files")

    if env_errors:
        report.fail("Mismatched LaTeX environments: " + "; ".join(env_errors[:10]))
    else:
        report.ok(f"Matched \\begin{{...}}/\\end{{...}} environments across all {len(tex_contents)} .tex files")


def check_packages_and_preamble(tex_contents: Dict[str, str], report: QAReport) -> None:
    banned_hits: List[str] = []
    pkg_order: List[Tuple[str, int]] = []

    for name, raw in tex_contents.items():
        clean = strip_tex_comments(raw)
        for m in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            pkgs = [p.strip() for p in m.group(1).split(",") if p.strip()]
            for p in pkgs:
                if p in BANNED_PACKAGES:
                    banned_hits.append(f"{name}: {p}")
                if name == "main.tex":
                    pkg_order.append((p, m.start()))

    if banned_hits:
        report.fail("Banned MiKTeX packages detected: " + ", ".join(banned_hits))
    else:
        report.ok("Zero banned packages (multirow, algorithm2e, algorithmic, algorithm, minted, biblatex)")

    main_clean = strip_tex_comments(tex_contents.get("main.tex", ""))
    pos = {p: idx for p, idx in pkg_order}
    order_issues: List[str] = []
    if "caption" in pos and "subcaption" in pos and pos["caption"] > pos["subcaption"]:
        order_issues.append("caption must precede subcaption")
    for a, b in [("amsthm", "natbib"), ("natbib", "hyperref"), ("hyperref", "cleveref")]:
        if a in pos and b in pos and pos[a] > pos[b]:
            order_issues.append(f"{a} must precede {b}")
    thm_match = re.search(r"\\newtheorem\{", main_clean)
    if thm_match and "cleveref" in pos and thm_match.start() < pos["cleveref"]:
        order_issues.append("\\newtheorem must appear after cleveref")
    if order_issues:
        report.fail("Preamble package load order violation: " + "; ".join(order_issues))
    else:
        report.ok("MiKTeX preamble package load order verified (caption->subcaption; amsthm->natbib->hyperref->cleveref->newtheorem)")


def check_refs_cites_images(
    paper_dir: Path, tex_contents: Dict[str, str], report: QAReport
) -> None:
    # 1. Labels & References
    defined_labels: Dict[str, List[str]] = {}
    for name, raw in tex_contents.items():
        clean = strip_tex_comments(raw)
        for m in re.finditer(r"\\label\{([^{}]+)\}", clean):
            lbl = m.group(1).strip()
            defined_labels.setdefault(lbl, []).append(name)

    dup_labels = {k: v for k, v in defined_labels.items() if len(v) > 1}
    if dup_labels:
        report.fail("Duplicate \\label definitions: " + ", ".join(f"{k} ({v})" for k, v in dup_labels.items()))
    else:
        report.ok(f"Unique \\label definitions collected: {len(defined_labels)}")

    missing_required = [lbl for lbl in REQUIRED_LABELS if lbl not in defined_labels]
    if missing_required:
        report.fail(f"Missing SPEC-required labels: {', '.join(missing_required)}")
    else:
        report.ok(f"All {len(REQUIRED_LABELS)} SPEC-required section/equation/theorem/table/figure labels present")

    ref_patterns = [
        r"\\(?:eq|page|auto|c|C|sub)?ref\*?\{([^{}]+)\}",
        r"\\[cC]refrange\{([^{}]+)\}\{([^{}]+)\}",
        r"\\hyperref\[([^\]]+)\]",
    ]
    unresolved_refs: List[str] = []
    total_ref_keys = 0
    for name, raw in tex_contents.items():
        clean = strip_tex_comments(raw)
        for pat in ref_patterns:
            for m in re.finditer(pat, clean):
                for grp in m.groups():
                    for key in [k.strip() for k in grp.split(",") if k.strip()]:
                        total_ref_keys += 1
                        if key not in defined_labels:
                            unresolved_refs.append(f"{name}: {key}")

    if unresolved_refs:
        report.fail("Unresolved cross-references: " + ", ".join(unresolved_refs[:15]))
    else:
        report.ok(f"All {total_ref_keys} cross-reference keys (incl. \\hyperref/\\subref) resolve cleanly")

    # 2. Citations & BibTeX
    bib_path = paper_dir / "references.bib"
    bib_keys: Set[str] = set()
    if bib_path.is_file():
        bib_raw = bib_path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", bib_raw):
            etype = m.group(1).lower()
            if etype not in {"comment", "preamble", "string"}:
                bib_keys.add(m.group(2).strip())

    missing_reg = sorted(REGISTERED_BIB_KEYS - bib_keys)
    extra_reg = sorted(bib_keys - REGISTERED_BIB_KEYS)
    n_reg = len(REGISTERED_BIB_KEYS)
    if missing_reg:
        report.fail(f"references.bib missing registered SPEC keys: {', '.join(missing_reg)}")
    elif extra_reg:
        report.warn(f"references.bib contains extra keys beyond SPEC {n_reg}-key registry: {', '.join(extra_reg)}")
    else:
        report.ok(f"references.bib matches exact closed {n_reg}-key SPEC registry ({len(bib_keys)} entries)")

    cite_pat = re.compile(
        r"\\(?:no)?cite(?:p|t|alt|alp|author|year|num)?\*?(?:\[[^\]]*\]){0,2}\{([^{}]+)\}"
    )
    unresolved_cites: List[str] = []
    unregistered_cites: List[str] = []
    total_cite_keys = 0
    for name, raw in tex_contents.items():
        clean = strip_tex_comments(raw)
        for m in cite_pat.finditer(clean):
            for key in [k.strip() for k in m.group(1).split(",") if k.strip()]:
                if key == "*" and "\\nocite" in m.group(0):
                    continue
                total_cite_keys += 1
                if key not in bib_keys:
                    unresolved_cites.append(f"{name}: {key}")
                elif key not in REGISTERED_BIB_KEYS:
                    unregistered_cites.append(f"{name}: {key}")

    if unresolved_cites:
        report.fail("Undefined citation keys: " + ", ".join(unresolved_cites[:15]))
    elif unregistered_cites:
        report.fail(f"Citations outside closed {n_reg}-key registry: " + ", ".join(unregistered_cites[:15]))
    else:
        report.ok(f"All {total_cite_keys} citation keys (incl. \\nocite) resolve against references.bib and closed SPEC registry")

    # 3. Images
    main_clean = strip_tex_comments(tex_contents.get("main.tex", ""))
    gpaths = ["", "figures/"]
    gp_match = re.search(r"\\graphicspath\{((?:\{[^{}]+\})+)\}", main_clean)
    if gp_match:
        for gm in re.finditer(r"\{([^{}]+)\}", gp_match.group(1)):
            val = gm.group(1).strip()
            if val and val not in gpaths:
                gpaths.insert(0, val)

    img_pat = re.compile(r"\\includegraphics(?:\[(?:[^\[\]]|\{[^{}]*\})*\])?\{([^{}]+)\}")
    missing_imgs: List[str] = []
    checked_imgs = 0
    for name, raw in tex_contents.items():
        clean = strip_tex_comments(raw)
        for m in img_pat.finditer(clean):
            checked_imgs += 1
            rel = m.group(1).strip()
            candidates: List[Path] = []
            exts = [""] if Path(rel).suffix else [".pdf", ".png", ".jpg", ".eps"]
            for gp in gpaths:
                for ext in exts:
                    candidates.append(paper_dir / f"{gp}{rel}{ext}")
            if not any(c.is_file() and c.stat().st_size > 0 for c in candidates):
                missing_imgs.append(f"{name}: {rel}")

    if missing_imgs:
        report.fail("Missing \\includegraphics targets: " + ", ".join(missing_imgs))
    else:
        report.ok(f"All {checked_imgs} \\includegraphics targets resolve to existing non-empty files")


def _build_boundary_number_regex(num_str: str) -> re.Pattern[str]:
    """Build a strict boundary-aware regex matching formatted integer/float in TeX.

    Respects numeric grouping/sign prefixes so e.g.:
      - '578' does NOT match '1,578', '1{,}578', '578{,}000', '-578', or '0.578'
      - '1.15' does NOT match '-1.15', '21.15', or '1.150'
      - '578' DOES match '\\textbf{578}', '$P=578$', and '(578)'
    """
    raw = num_str.strip()
    if "," in raw:
        parts = raw.split(",")
        escaped_parts = [re.escape(p) for p in parts]
        core = r"(?:,|\{,\})?".join(escaped_parts)
    else:
        core = re.escape(raw)
    return re.compile(rf"(?<![\d.\-])(?<!\d,)(?<!,\}}){core}(?![\d.])(?!,\d)(?!\{{,\}}\d)")


def _load_ground_truth_sources(repo_root: Path, report: QAReport) -> Tuple[List[Tuple[str, List[str]]], Dict[str, Any]]:
    """Programmatically parse all authoritative ground-truth numbers from disk sources."""
    checks: List[Tuple[str, List[str]]] = []
    raw_data: Dict[str, Any] = {}

    def add(label: str, *variants: str) -> None:
        checks.append((label, list(variants)))

    def load_json(rel: str) -> Dict[str, Any]:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing ground-truth JSON: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    s1 = load_json("results/step1_ablation.json")
    s2 = load_json("results/step2_generalization.json")
    s3 = load_json("results/step3_wetlab.json")
    s4 = load_json("results/step4_scaling.json")
    t1 = load_json("theory_teamwork/scripts_t1/t1_results_summary.json")
    t2 = load_json("theory_teamwork/scripts_t2/verification_summary.json")
    t3 = load_json("theory_teamwork/scripts_t3/t3_verification_results.json")
    t4 = load_json("theory_teamwork/scripts_t4/bench_t4_cpu_results.json")
    t5 = load_json("theory_teamwork/scripts_t5/budget_verification_summary.json")
    cert = load_json("formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json")
    ext = load_json("experiments_extended/results_extended.json")
    wl = load_json("wetlab_extra/results_wetlab_extra.json")
    tme = load_json("immune_tme_demo/results_tme.json")
    p1b = load_json("research_phase1b_metabolism/results_phase1b.json")
    p2 = load_json("research_phase2_ecm_vascular/results_phase2.json")
    p3 = load_json("research_phase3_cardiac_bocf/results_cardiac.json")

    raw_data.update(
        {
            "s1": s1,
            "s2": s2,
            "s3": s3,
            "s4": s4,
            "t1": t1,
            "t2": t2,
            "t3": t3,
            "t4": t4,
            "t5": t5,
            "cert": cert,
            "ext": ext,
            "wl": wl,
            "tme": tme,
            "p1b": p1b,
            "p2": p2,
            "p3": p3,
        }
    )

    # Step 1
    add("M3 param count", f"{int(s1['param_counts']['M3'])}")
    add("M0 param count", f"{int(s1['param_counts']['M0'])}")
    add("M1 param count", f"{int(s1['param_counts']['M1']):,}")
    add("Step 1 M3 OOD nRMSE", f"{s1['models']['M3']['ood_nrmse_mean']:.4f}")
    add("Step 1 M0 OOD nRMSE", f"{s1['models']['M0']['ood_nrmse_mean']:.4f}")
    add("Step 1 M2 OOD nRMSE", f"{s1['models']['M2']['ood_nrmse_mean']:.4f}")
    add("Step 1 M1 OOD nRMSE", f"{s1['models']['M1']['ood_nrmse_mean']:.4f}")
    add("Step 1 M3 OOD growth nRMSE", f"{s1['models']['M3']['ood_growth_nrmse_mean']:.4f}")
    add("Step 1 M0 OOD growth nRMSE", f"{s1['models']['M0']['ood_growth_nrmse_mean']:.4f}")

    # Step 2
    add("Step 2.1 scale-up final N", f"{int(s2['scale_up']['n_final']):,}")
    add("Step 2.2 wedge excised cells", f"{int(s2['wedge_cut']['cells_excised'])}")
    burst = s2["wedge_cut"]["wound_edge_proliferation_burst_ratio"]
    add("Step 2.2 burst ratio", f"{burst:.2f}", f"{burst:.4f}")
    add("Step 2.3 OOD drug M3 nRMSE", f"{s2['ood_drug']['models']['M3']['composite_nrmse']:.4f}")
    add("Step 2.3 OOD drug M0 nRMSE", f"{s2['ood_drug']['models']['M0']['composite_nrmse']:.4f}")
    max_c = s2["reward_hacking"]["M1"]["max_c_over_cext"]
    add("Step 2.4 M1 max(c)/c_ext", f"{max_c:.3f}", f"{max_c:.4f}")

    # Step 3
    add("Step 3 train 983b R RMSE", f"{s3['pooled_metrics']['train_983b']['R_rmse_um']:.2f}")
    add("Step 3 train 983b R r", f"{s3['pooled_metrics']['train_983b']['R_pearson_r']:.3f}")
    add("Step 3 zeroshot 983b all R RMSE", f"{s3['pooled_metrics']['zeroshot_983b_all']['R_rmse_um']:.2f}")
    add("Step 3 zeroshot 983b all R r", f"{s3['pooled_metrics']['zeroshot_983b_all']['R_pearson_r']:.3f}")
    add("Step 3 zeroshot 793b R RMSE", f"{s3['pooled_metrics']['zeroshot_793b_all']['R_rmse_um']:.2f}")
    add("Step 3 calibrated 793b R RMSE", f"{s3['pooled_metrics']['calibrated_793b_all']['R_rmse_um']:.2f}")

    # Step 4
    alpha = s4["cpu_scaling"]["scaling_exponent_alpha"]
    add("Step 4 CPU scaling alpha", f"{alpha:.4f}", f"{alpha:.5f}")
    add(
        "Step 4 12T throughput",
        f"{int(round(s4['cpu_scaling']['multicore_100k']['parallel_100k_cell_steps_per_sec'])):,}",
    )
    add("Step 4 2D RTX4090 step ms", f"{s4['accounting_1m']['2d']['roofline']['rtx_4090']['step_ms']:.2f}")
    add("Step 4 3D RTX4090 step ms", f"{s4['accounting_1m']['3d']['roofline']['rtx_4090']['step_ms']:.2f}")

    # Verify accounting.py directly matches step4_scaling.json
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    try:
        from tan_tissue.accounting import compute_1m_accounting  # type: ignore

        acct = compute_1m_accounting(1_000_000)
        acct_flops = int(round(acct["3d"]["flops"]["tan_cell_per_cell"]))
        json_flops = int(round(s4["accounting_1m"]["3d"]["flops"]["tan_cell_per_cell"]))
        if acct_flops != json_flops:
            report.fail(f"accounting.py FLOPs/cell ({acct_flops}) != step4_scaling.json ({json_flops})")
        else:
            add("M3 exact FLOPs/cell (accounting.py)", f"{acct_flops:,}")
        raw_data["acct_flops"] = acct_flops
    except Exception as exc:
        report.fail(f"Failed importing/running src/tan_tissue/accounting.py: {exc}")

    # Track 1
    mcts_c4 = t1["verify_tan_cell_budget"]["radial_mcts_five_checks"]["check4_hypoxia_hysteresis_vs_markov_collapse"]
    add("Track 1 radial MCTS pi gap", f"{mcts_c4['tan_pi_l2_gap']:.4f}")

    # Track 2
    add("Track 2 Suite C gate-open median K", f"{t2['suite_c']['TAN_Cell']['gate_open']['median_K']:.2f}")
    cond_j = t2["suite_a"]["regimes"]["R4"]["condition_number_J"]
    add("Track 2 Suite A R4 cond(J)", f"{cond_j:.3f}", f"{cond_j:.2f}")

    # Track 3
    auroc_map = t3["exp3"]["verifier_trust_diagnostics"]["auroc"]
    d_ood_auroc = auroc_map["D_OOD_m3_extreme_ood_vs_id"]
    sigma_auroc = auroc_map["sigma_ens_m3_extreme_ood_vs_id"]
    add("Track 3 D_OOD AUROC", f"{d_ood_auroc:.3f}", f"{d_ood_auroc:.2f}")
    add("Track 3 sigma_ens AUROC", f"{sigma_auroc:.2f}", f"{sigma_auroc:.3f}")

    # Track 4 CPU Silicon JSON
    cpu_3d_100k_ms = t4["benchmarks"]["100000"]["3d"]["stages"]["total_step"]["median_ms"]
    speedup_3d = t4["benchmarks"]["100000"]["3d"]["m1_comparison"]["m3_numba_vs_pytorch_speedup"]
    add("Track 4 CPU 100k 3D median ms", f"{cpu_3d_100k_ms:.2f}")
    add("Track 4 3D Numba vs PyTorch speedup", f"{speedup_3d:.2f}", f"{speedup_3d:.1f}")

    # Track 4 Roofline Markdown
    t4_md_path = repo_root / "theory_teamwork/track04_million_agent_hardware_scaling.md"
    if not t4_md_path.is_file():
        raise FileNotFoundError(f"Missing Track 4 markdown: {t4_md_path}")
    t4_md = t4_md_path.read_text(encoding="utf-8")

    m_1m_4090 = re.search(r"\*\*RTX 4090\*\*.*?0\.859.*?\*\*\$(1\.15)\\text\{\s*s\}\$\*\*", t4_md)
    m_1m_h100 = re.search(r"\*\*H100 SXM\*\*.*?0\.258.*?\*\*\$(0\.35)\\text\{\s*s\}\$\*\*", t4_md)
    m_1m_b200 = re.search(r"\*\*B200\*\*.*?0\.108.*?\*\*\$(0\.15)\\text\{\s*s\}\$\*\*", t4_md)
    m_100m_8h100 = re.search(r"\*\*8x H100\*\*.*?3\.51.*?\*\*\$(4\.72)\\text\{\s*s\}\$\*\*", t4_md)
    m_rle = re.search(r"\*\*\$(24\.9)\\times\$\*\*", t4_md)
    t4_parsed: Dict[str, str] = {}
    for key, lbl, m in [
        ("t4_1m_4090", "Track 4 1M RTX4090 14d Opt (s)", m_1m_4090),
        ("t4_1m_h100", "Track 4 1M H100 14d Opt (s)", m_1m_h100),
        ("t4_1m_b200", "Track 4 1M B200 14d Opt (s)", m_1m_b200),
        ("t4_100m_8h100", "Track 4 100M 8xH100 14d Opt (s)", m_100m_8h100),
        ("t4_rle", "Track 4 Morton-RLE compression", m_rle),
    ]:
        if not m:
            report.fail(f"Could not parse '{lbl}' from track04_million_agent_hardware_scaling.md")
        else:
            add(lbl, m.group(1))
            t4_parsed[key] = m.group(1)
    raw_data["t4_parsed"] = t4_parsed

    # Track 5
    p4_ok = int(t5["section4_composed_phases"]["Phase4_2029_Verifier_AMR_3D"]["P_params"])
    p4_flag = int(t5["section4_composed_phases"]["Phase4_Flag_Unpartitioned_d16"]["P_params"])
    add("Track 5 Phase 4 modular params", f"{p4_ok:,}")
    add("Track 5 Phase 4 unpartitioned params", f"{p4_flag:,}")

    # Lean 4 Certificate (18 modules, cloud-kernel-verified)
    csum = cert["summary"]
    add("Lean 4 cert total lines", f"{int(csum['total_lines']):,}")
    add("Lean 4 cert total decls", f"{int(csum['total_theorems_and_lemmas_declared'])}")
    add("Lean 4 cert core audited", f"{int(csum['core_modules_audited_main_theorems'])}")
    add("Lean 4 cert total audits", f"{int(csum['total_print_axioms_audits'])}")
    add("Lean 4 cert source KB", f"{csum['total_source_bytes'] / 1000.0:.1f}", f"{int(csum['total_source_bytes']):,}")
    if csum.get("cloud_kernel_run_id"):
        add("Lean 4 cloud kernel run id", str(int(csum["cloud_kernel_run_id"])))

    # Extended Core Validations (E1, E2, E3)
    e1_a = ext["E1_3d_spheroid"]["part_a_transport_scaling"]
    e1_b = ext["E1_3d_spheroid"]["part_b_large_3d_rollout"]
    e1_alpha = e1_b["cpu_scaling"]["scaling_exponent_alpha"]
    add("E1 3D rollout final N", f"{int(e1_b['n_final']):,}")
    add("E1 3D/2D r_crit ratio", f"{e1_a['m3_ratio_3d_over_2d']:.4f}", f"{e1_a['m3_ratio_3d_over_2d']:.3f}")
    add("E1 3D scaling alpha", f"{e1_alpha:.4f}", f"{e1_alpha:.3f}")
    add("E1 3D prol radius", f"{e1_b['r_mean_prol']:.4f}", f"{e1_b['r_mean_prol']:.3f}")
    add("E1 3D quiesc radius", f"{e1_b['r_mean_quiesc']:.4f}", f"{e1_b['r_mean_quiesc']:.3f}")
    add("E1 3D necr radius", f"{e1_b['r_mean_necr']:.4f}", f"{e1_b['r_mean_necr']:.3f}")

    e2 = ext["E2_pmin_identifiability"]
    e2_r1 = e2["regimes"]["R1_normoxia_only"]["ood_overall_nrmse_mean"]
    e2_r4 = e2["regimes"]["R4_P_min"]["ood_overall_nrmse_mean"]
    e2_red = e2["relative_ood_error_reduction"] * 100.0
    e2_gcr = e2["gauge_collapse_ratio"]
    add("E2 R1 OOD nRMSE", f"{e2_r1:.4f}", f"{e2_r1:.3f}")
    add("E2 R4 OOD nRMSE", f"{e2_r4:.4f}", f"{e2_r4:.3f}")
    add("E2 OOD error reduction pct", f"{e2_red:.2f}", f"{e2_red:.1f}")
    add("E2 gauge collapse ratio", f"{e2_gcr:.4f}", f"{e2_gcr:.3f}")

    e3_v = ext["E3_closed_loop_control"]["verifiers"]
    e3_tg = e3_v["M3_trust_gated"]["J_true"]
    e3_ug = e3_v["M3_ungated"]["J_true"]
    e3_md = ext["E3_closed_loop_control"]["baselines_gt"]["max_dose"]["J_true"]
    e3_m1 = e3_v["M1_unconstrained"]["J_true"]
    add("E3 M3_trust_gated J_true", f"{e3_tg:.2f}", f"+{e3_tg:.2f}")
    add("E3 M3_ungated J_true", f"{e3_ug:.2f}", f"+{e3_ug:.2f}")
    add("E3 max_dose J_true", f"{e3_md:.2f}", f"+{e3_md:.2f}")
    add("E3 M1 J_true", f"{e3_m1:.2f}", f"{e3_m1:.1f}")

    # Second Wet-Lab Benchmark: PC-3 Scratch Assay (Jin / Browning 2020)
    wl_m3 = wl["models"]["M3"]["holdout_pooled"]
    wl_m0 = wl["models"]["M0"]["holdout_pooled"]
    wl_m1 = wl["models"]["M1"]["holdout_pooled"]
    wl_m1_gr = wl["models"]["M1"]["guardrails"]
    wl_rs = wl["rho_seal_ablation"]
    add("PC-3 holdout M3 rho RMSE", f"{wl_m3['rho_rmse_cells_per_mm2']:.2f}", f"{wl_m3['rho_rmse_cells_per_mm2']:.1f}")
    add("PC-3 holdout M0 rho RMSE", f"{wl_m0['rho_rmse_cells_per_mm2']:.2f}", f"{wl_m0['rho_rmse_cells_per_mm2']:.1f}")
    add("PC-3 holdout M1 rho RMSE", f"{wl_m1['rho_rmse_cells_per_mm2']:.2f}", f"{wl_m1['rho_rmse_cells_per_mm2']:.1f}")
    add("PC-3 holdout M3 front speed err", f"{wl_m3['front_speed_abs_error_um_per_h']:.2f}", f"{wl_m3['front_speed_abs_error_um_per_h']:.3f}")
    add("PC-3 holdout M0 front speed err", f"{wl_m0['front_speed_abs_error_um_per_h']:.2f}", f"{wl_m0['front_speed_abs_error_um_per_h']:.3f}")
    add("PC-3 holdout M1 front speed err", f"{wl_m1['front_speed_abs_error_um_per_h']:.2f}", f"{wl_m1['front_speed_abs_error_um_per_h']:.3f}")
    add("PC-3 holdout M3 N RMSE", f"{wl_m3['N_rmse']:.1f}", f"{wl_m3['N_rmse']:.2f}")
    add("PC-3 holdout M0 N RMSE", f"{wl_m0['N_rmse']:.1f}", f"{wl_m0['N_rmse']:.2f}")
    add("PC-3 holdout M1 N RMSE", f"{wl_m1['N_rmse']:.1f}", f"{wl_m1['N_rmse']:.2f}")
    add("PC-3 holdout M1 R_cons_max", f"{wl_m1_gr['R_cons_max']:.4f}", f"{wl_m1_gr['R_cons_max']:.3f}")
    add("PC-3 rho_seal c_min_120", f"{wl_rs['c_min_120']:.3f}", f"{wl_rs['c_min_120']:.4f}")
    add("PC-3 rho_seal c_min_800", f"{wl_rs['c_min_800']:.3f}", f"{wl_rs['c_min_800']:.4f}")

    # Heterogeneous 4-Type FiLM Immune-TME (aggregate means from regimes[r]['per_seed'])
    tme_agg: Dict[str, Dict[str, float]] = {}
    for rname, rdata in tme["regimes"].items():
        seeds_list = rdata["per_seed"]
        tme_agg[rname] = {
            "tumor_survival": statistics.mean(s["final_metrics"]["tumor_survival"] for s in seeds_list),
            "core_tcell_infiltration": statistics.mean(
                s["final_metrics"]["core_tcell_infiltration"] for s in seeds_list
            ),
            "max_R_cons": max(s["max_R_cons"] for s in seeds_list),
        }
    raw_data["tme_agg"] = tme_agg
    add("Immune-TME param count", f"{int(tme['model']['total_params'])}")
    add("Immune-TME hot survival", f"{tme_agg['hot_inflamed']['tumor_survival']:.3f}", f"{tme_agg['hot_inflamed']['tumor_survival']:.4f}")
    add("Immune-TME cold survival", f"{tme_agg['cold_excluded']['tumor_survival']:.3f}", f"{tme_agg['cold_excluded']['tumor_survival']:.4f}")
    add("Immune-TME intervention survival", f"{tme_agg['intervention']['tumor_survival']:.3f}", f"{tme_agg['intervention']['tumor_survival']:.4f}")
    add("Immune-TME cold infiltration", f"{tme_agg['cold_excluded']['core_tcell_infiltration']:.3f}", f"{tme_agg['cold_excluded']['core_tcell_infiltration']:.4f}")

    # Phase 1b Warburg Acidosis & Weak-Base Ion-Trapping
    p1b_ph = p1b["exp_m1"]["final_metrics"]["pH_core_mean"]["mean"]
    p1b_wb = p1b["exp_m2"]["arms"]["weak_base"]["survival_ratio"]["mean"] * 100.0
    p1b_nt = p1b["exp_m2"]["arms"]["neutral"]["survival_ratio"]["mean"] * 100.0
    p1b_wa = p1b["exp_m2"]["arms"]["weak_acid"]["survival_ratio"]["mean"] * 100.0
    p1b_buf = p1b["exp_m3"]["arms"]["weak_base_plus_buffer"]["survival_ratio"]["mean"] * 100.0
    p1b_fold = (
        p1b["exp_m3"]["arms"]["weak_base_plus_buffer"]["p_int_core_mean"]["mean"]
        / p1b["exp_m3"]["arms"]["weak_base_monotherapy"]["p_int_core_mean"]["mean"]
    )
    p1b_mlp_neg = p1b["exp_m4"]["part_4a_anti_hacking"]["mlp"]["mean_neg_uptake_frac"]["mean"] * 100.0
    raw_data["p1b_fold"] = p1b_fold
    add("Phase 1b param count", f"{int(p1b['metadata']['param_breakdown']['total_params'])}")
    add("Phase 1b core pH", f"{p1b_ph:.2f}", f"{p1b_ph:.3f}", f"{p1b_ph:.4f}")
    add("Phase 1b weak-base survival pct", f"{p1b_wb:.1f}", f"{p1b_wb:.2f}")
    add("Phase 1b neutral survival pct", f"{p1b_nt:.1f}", f"{p1b_nt:.2f}")
    add("Phase 1b weak-acid survival pct", f"{p1b_wa:.1f}", f"{p1b_wa:.2f}")
    add("Phase 1b buffer survival pct", f"{p1b_buf:.1f}", f"{p1b_buf:.2f}")
    add("Phase 1b buffer core p_int fold", f"{p1b_fold:.2f}", f"{p1b_fold:.3f}")
    add("Phase 1b MLP neg uptake pct", f"{p1b_mlp_neg:.1f}", f"{p1b_mlp_neg:.2f}")

    # Phase 2 3D Nematic ECM Q_ij & High-Peclet Vascular Perfusion
    p2_v1_ar = p2["V1_ecm_contact_guidance"]["conditions"]["nematic_q_antiparallel"]["summary"]["aspect_ratio_x_over_yz"]["mean"]
    p2_v2_cfl = p2["V2_high_peclet_advection"]["explicit_cfl_breakdown"]["cfl_adv"]
    p2_ilu_rows = [
        r
        for r in p2["V2_high_peclet_advection"]["peclet_cfl_sweep"]
        if r["method"] == "bicgstab_ilu" and abs(r["CFL_adv"] - 81000.0) < 1e-6 and abs(r["Pe_domain"] - 1.0) < 1e-6
    ]
    if not p2_ilu_rows:
        raise KeyError("Missing Pe_domain=1.0, CFL_adv=81000.0 bicgstab_ilu row in results_phase2.json")
    p2_v2_res_mantissa = f"{p2_ilu_rows[0]['rel_residual']:.2e}".split("e")[0]
    p2_v3_alpha = p2["V3_coupled_3d_vascular_spheroid"]["cpu_scaling"]["scaling_exponent_alpha"]
    add("Phase 2 param count", f"{int(p2['model']['total_params'])}")
    add("Phase 2 V1 Q_ij aspect ratio", f"{p2_v1_ar:.2f}", f"{p2_v1_ar:.4f}")
    add("Phase 2 V2 explicit CFL_adv", f"{int(round(p2_v2_cfl)):,}")
    add("Phase 2 V2 BiCGSTAB-ILU residual mantissa", p2_v2_res_mantissa)
    add("Phase 2 V3 scaling alpha", f"{p2_v3_alpha:.4f}", f"{p2_v3_alpha:.3f}")

    # Phase 3b Multi-Scale Cardiac Electro-Mechanics 4V BOCF
    p3_apd = p3["exp_c1"]["summary"]["apd90_ms"]["mean"]
    p3_cvr = p3["exp_c1"]["summary"]["cv_ratio"]["mean"]
    p3_dapd = p3["exp_c2"]["stats"]["apd90"]["diff"]
    p3_gb = p3["exp_c3"]["gpu_l2_brick_accounting_1m"]["tiled16_cardiac_dram_gb"]
    p3_red = p3["exp_c3"]["gpu_l2_brick_accounting_1m"]["cardiac_dram_reduction_factor"]
    add("Phase 3b param count", f"{int(p3['metadata']['model_summary']['total_params'])}")
    add("Phase 3b APD90 mean", f"{p3_apd:.2f}", f"{p3_apd:.1f}")
    add("Phase 3b CV ratio", f"{p3_cvr:.4f}", f"{p3_cvr:.3f}")
    add("Phase 3b hERG delta APD90", f"{p3_dapd:.2f}", f"+{p3_dapd:.2f}")
    add("Phase 3b 16-brick DRAM GB", f"{p3_gb:.2f}")
    add("Phase 3b DRAM reduction factor", f"{int(round(p3_red)):,}", f"{int(round(p3_red))}")

    # Web Lab parity (< 8.6e-8 live check when Node.js is available + TeX bound check)
    web_lab_dir = repo_root / "web_lab"
    if (
        shutil.which("node")
        and (web_lab_dir / "tan_lab_engine.js").is_file()
        and (web_lab_dir / "weights_bundle.json").is_file()
        and (web_lab_dir / "ref_fixtures.json").is_file()
    ):
        node_parity_js = (
            "const fs = require('fs');\n"
            "const TANLabEngine = require('./tan_lab_engine.js');\n"
            "const bundle = JSON.parse(fs.readFileSync('./weights_bundle.json', 'utf8'));\n"
            "const fixtures = JSON.parse(fs.readFileSync('./ref_fixtures.json', 'utf8'));\n"
            "function maxErr(typed, nested) {\n"
            "  const flat = [];\n"
            "  (function rec(x){ if (Array.isArray(x)) x.forEach(rec); else flat.push(x); })(nested);\n"
            "  let m = 0;\n"
            "  for (let i = 0; i < flat.length; i++) m = Math.max(m, Math.abs(typed[i] - flat[i]));\n"
            "  return m;\n"
            "}\n"
            "const pM3 = TANLabEngine.prepareM3Weights(bundle);\n"
            "const pFilm = TANLabEngine.prepareFiLMWeights(bundle);\n"
            "let maxM3 = 0, maxFilm = 0;\n"
            "for (const mode of ['euler', 'exp_euler']) {\n"
            "  const r1 = TANLabEngine.m3ForwardStep(fixtures.m3.inputs.u, fixtures.m3.inputs.z, fixtures.m3.inputs.H, fixtures.m3.dt, pM3, mode, null);\n"
            "  for (const k of ['z_next','H_next','V_max','r_prol','r_death','chi']) maxM3 = Math.max(maxM3, maxErr(r1[k], fixtures.m3.outputs[mode][k]));\n"
            "  const r2 = TANLabEngine.filmForwardStep(fixtures.film.inputs.u, fixtures.film.inputs.z, fixtures.film.inputs.H, fixtures.film.inputs.cell_type, fixtures.film.dt, pFilm, mode, null);\n"
            "  for (const k of ['z_next','H_next','V_max','r_prol','r_death','chi','r_kill']) maxFilm = Math.max(maxFilm, maxErr(r2[k], fixtures.film.outputs[mode][k]));\n"
            "}\n"
            "console.log(JSON.stringify({maxM3, maxFilm}));\n"
        )
        proc = subprocess.run(
            ["node", "-e", node_parity_js],
            cwd=str(web_lab_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        if proc.returncode != 0:
            report.fail(f"Web Lab Node.js parity check failed (rc={proc.returncode}): {proc.stderr.strip()}")
        else:
            parity_res = json.loads(proc.stdout.strip().splitlines()[-1])
            max_m3 = float(parity_res["maxM3"])
            max_film = float(parity_res["maxFilm"])
            raw_data["web_lab_parity"] = parity_res
            if max(max_m3, max_film) >= 8.6e-8:
                report.fail(
                    f"Web Lab parity exceeded < 8.6e-8 bound: m3={max_m3:.3e}, film={max_film:.3e}"
                )
            else:
                report.ok(
                    f"Web Lab Node.js vs PyTorch FP32 parity verified (< 8.6e-8): m3={max_m3:.2e}, film={max_film:.2e}"
                )
    add("Web Lab parity bound (< 8.6e-8 / 8.59e-8)", "8.6", "8.59")

    return checks, raw_data


def _extract_tables_by_label(tex_contents: Dict[str, str]) -> Dict[str, List[str]]:
    """Extract logical table rows (split by '\\\\' / rule macros) keyed by \\label{tab:...}."""
    tables: Dict[str, List[str]] = {}
    for raw in tex_contents.values():
        clean = strip_tex_comments(raw)
        for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", clean, flags=re.DOTALL):
            block = m.group(0)
            lbl_m = re.search(r"\\label\{(tab:[^{}]+)\}", block)
            if not lbl_m:
                continue
            tab_body_m = re.search(r"\\begin\{tabularx?\}.*?\\end\{tabularx?\}", block, flags=re.DOTALL)
            body = tab_body_m.group(0) if tab_body_m else block
            # Split logical table rows on \\ or \midrule/\toprule/\bottomrule
            parts = re.split(r"\\\\|\\toprule|\\midrule|\\bottomrule|\\hline", body)
            logical_rows = [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]
            tables[lbl_m.group(1)] = logical_rows
    return tables


def check_table_row_cooccurrence(
    tex_contents: Dict[str, str], raw_data: Dict[str, Any], report: QAReport
) -> None:
    tables = _extract_tables_by_label(tex_contents)
    s1, s2, s3, s4, t4 = raw_data["s1"], raw_data["s2"], raw_data["s3"], raw_data["s4"], raw_data["t4"]
    t4_parsed = raw_data.get("t4_parsed", {})
    ext = raw_data["ext"]
    wl = raw_data["wl"]
    tme_agg = raw_data["tme_agg"]
    p1b = raw_data["p1b"]
    p2 = raw_data["p2"]
    p3 = raw_data["p3"]

    e1_a = ext["E1_3d_spheroid"]["part_a_transport_scaling"]
    e1_b = ext["E1_3d_spheroid"]["part_b_large_3d_rollout"]
    e1_alpha = e1_b["cpu_scaling"]["scaling_exponent_alpha"]
    e2_r1 = ext["E2_pmin_identifiability"]["regimes"]["R1_normoxia_only"]["ood_overall_nrmse_mean"]
    e2_r4 = ext["E2_pmin_identifiability"]["regimes"]["R4_P_min"]["ood_overall_nrmse_mean"]
    e2_red = ext["E2_pmin_identifiability"]["relative_ood_error_reduction"] * 100.0
    e3_tg = ext["E3_closed_loop_control"]["verifiers"]["M3_trust_gated"]["J_true"]
    e3_ug = ext["E3_closed_loop_control"]["verifiers"]["M3_ungated"]["J_true"]
    e3_m1 = ext["E3_closed_loop_control"]["verifiers"]["M1_unconstrained"]["J_true"]

    wl_m3 = wl["models"]["M3"]["holdout_pooled"]
    wl_m0 = wl["models"]["M0"]["holdout_pooled"]
    wl_m1 = wl["models"]["M1"]["holdout_pooled"]
    wl_m1_gr = wl["models"]["M1"]["guardrails"]

    p1b_ph = p1b["exp_m1"]["final_metrics"]["pH_core_mean"]["mean"]
    p1b_wb = p1b["exp_m2"]["arms"]["weak_base"]["survival_ratio"]["mean"] * 100.0
    p1b_buf = p1b["exp_m3"]["arms"]["weak_base_plus_buffer"]["survival_ratio"]["mean"] * 100.0

    p2_v1_ar = p2["V1_ecm_contact_guidance"]["conditions"]["nematic_q_antiparallel"]["summary"]["aspect_ratio_x_over_yz"]["mean"]
    p2_v2_cfl = p2["V2_high_peclet_advection"]["explicit_cfl_breakdown"]["cfl_adv"]
    p2_v3_alpha = p2["V3_coupled_3d_vascular_spheroid"]["cpu_scaling"]["scaling_exponent_alpha"]

    p3_apd = p3["exp_c1"]["summary"]["apd90_ms"]["mean"]
    p3_cvr = p3["exp_c1"]["summary"]["cv_ratio"]["mean"]
    p3_dapd = p3["exp_c2"]["stats"]["apd90"]["diff"]

    # Expected row pairings: (table_label, row_desc, anchor_regex, required_number_variant_lists)
    row_specs: List[Tuple[str, str, str, List[List[str]]]] = [
        # tab:params_m3
        ("tab:params_m3", "Stage 1 Surprise Gate", r"Surprise Gate", [["4"]]),
        ("tab:params_m3", "Stage 2 Attention", r"P1-A Attention", [["50"]]),
        ("tab:params_m3", "Stage 3 Surprise Injection", r"Surprise Injection", [["16"]]),
        ("tab:params_m3", "Stage 4 Latent ODE", r"Latent ODE", [["348"]]),
        ("tab:params_m3", "Stage 5 Readout", r"Readout", [["160"]]),
        ("tab:params_m3", "Total M3TANCell", r"Total.*M3TANCell", [[f"{int(s1['param_counts']['M3'])}"]]),
        # tab:step1_ablation
        (
            "tab:step1_ablation",
            "M0 row",
            r"\\texttt\{M0\}",
            [
                [f"{int(s1['param_counts']['M0'])}"],
                [f"{s1['models']['M0']['ood_nrmse_mean']:.4f}"],
                [f"{s1['models']['M0']['ood_growth_nrmse_mean']:.4f}"],
            ],
        ),
        (
            "tab:step1_ablation",
            "M1 row",
            r"\\texttt\{M1\}",
            [
                [f"{int(s1['param_counts']['M1']):,}"],
                [f"{s1['models']['M1']['ood_nrmse_mean']:.4f}"],
            ],
        ),
        (
            "tab:step1_ablation",
            "M2 row",
            r"\\texttt\{M2\}",
            [
                [f"{int(s1['param_counts']['M2'])}"],
                [f"{s1['models']['M2']['ood_nrmse_mean']:.4f}"],
            ],
        ),
        (
            "tab:step1_ablation",
            "M3 row",
            r"\\texttt\{M3\}",
            [
                [f"{int(s1['param_counts']['M3'])}"],
                [f"{s1['models']['M3']['ood_nrmse_mean']:.4f}"],
                [f"{s1['models']['M3']['ood_growth_nrmse_mean']:.4f}"],
            ],
        ),
        # tab:step2_summary
        ("tab:step2_summary", "2.1 Scale-Up row", r"2\.1\s+Scale-Up", [[f"{int(s2['scale_up']['n_final']):,}"]]),
        (
            "tab:step2_summary",
            "2.2 Wedge-Cut row",
            r"2\.2\s+Wedge-Cut",
            [
                [f"{int(s2['wedge_cut']['cells_excised'])}"],
                [f"{s2['wedge_cut']['wound_edge_proliferation_burst_ratio']:.2f}"],
            ],
        ),
        (
            "tab:step2_summary",
            "2.3 OOD Drug row",
            r"2\.3\s+OOD Drug",
            [
                [f"{s2['ood_drug']['models']['M3']['composite_nrmse']:.4f}"],
                [f"{s2['ood_drug']['models']['M0']['composite_nrmse']:.4f}"],
            ],
        ),
        (
            "tab:step2_summary",
            "2.4 Adv Hack row",
            r"2\.4\s+Adv",
            [[f"{s2['reward_hacking']['M1']['max_c_over_cext']:.3f}", f"{s2['reward_hacking']['M1']['max_c_over_cext']:.4f}"]],
        ),
        # tab:step3_browning
        (
            "tab:step3_browning",
            "WM983b Train row",
            r"WM983b\s+Train",
            [
                [f"{s3['pooled_metrics']['train_983b']['R_rmse_um']:.2f}"],
                [f"{s3['pooled_metrics']['train_983b']['R_pearson_r']:.3f}"],
            ],
        ),
        (
            "tab:step3_browning",
            "WM983b Zero-Shot All row",
            r"WM983b\s+Zero-Shot\s+All",
            [
                [f"{s3['pooled_metrics']['zeroshot_983b_all']['R_rmse_um']:.2f}"],
                [f"{s3['pooled_metrics']['zeroshot_983b_all']['R_pearson_r']:.3f}"],
            ],
        ),
        (
            "tab:step3_browning",
            "WM793b Zero-Shot row",
            r"WM793b\s+Zero-Shot",
            [[f"{s3['pooled_metrics']['zeroshot_793b_all']['R_rmse_um']:.2f}"]],
        ),
        (
            "tab:step3_browning",
            "WM793b Calibrated row",
            r"WM793b\s+1-Scalar\s+Calibrated",
            [[f"{s3['pooled_metrics']['calibrated_793b_all']['R_rmse_um']:.2f}"]],
        ),
        # tab:step4_scaling
        (
            "tab:step4_scaling",
            "1-Thread Sweep row",
            r"1-Thread\s+Sweep",
            [[f"{s4['cpu_scaling']['scaling_exponent_alpha']:.4f}"]],
        ),
        (
            "tab:step4_scaling",
            "12-Thread TBB row",
            r"12-Thread\s+TBB",
            [[f"{int(round(s4['cpu_scaling']['multicore_100k']['parallel_100k_cell_steps_per_sec'])):,}"]],
        ),
        (
            "tab:step4_scaling",
            "12-Thread Silicon 3D row",
            r"12-Thread\s+Silicon",
            [
                [f"{t4['benchmarks']['100000']['3d']['stages']['total_step']['median_ms']:.2f}"],
                [f"{t4['benchmarks']['100000']['3d']['m1_comparison']['m3_numba_vs_pytorch_speedup']:.2f}"],
            ],
        ),
        (
            "tab:step4_scaling",
            "2D RTX4090 Roofline row",
            r"RTX\s*4090.*2D\s*\(",
            [[f"{s4['accounting_1m']['2d']['roofline']['rtx_4090']['step_ms']:.2f}"]],
        ),
        (
            "tab:step4_scaling",
            "3D RTX4090 Roofline row",
            r"RTX\s*4090.*3D\s*\(",
            [[f"{s4['accounting_1m']['3d']['roofline']['rtx_4090']['step_ms']:.2f}"]],
        ),
    ]

    if t4_parsed.get("t4_1m_4090"):
        row_specs.append(("tab:step4_scaling", "10^6 3D 14d RTX 4090 row", r"RTX\s*4090.*10\^6", [[t4_parsed["t4_1m_4090"]]]))
    if t4_parsed.get("t4_1m_h100") and t4_parsed.get("t4_1m_b200"):
        row_specs.append(
            (
                "tab:step4_scaling",
                "10^6 3D 14d H100/B200 row",
                r"H100\s*SXM.*B200.*10\^6",
                [[t4_parsed["t4_1m_h100"]], [t4_parsed["t4_1m_b200"]]],
            )
        )
    if t4_parsed.get("t4_100m_8h100") and t4_parsed.get("t4_rle"):
        row_specs.append(
            (
                "tab:step4_scaling",
                "10^8 3D 14d 8x H100 row",
                r"(?:8x|8\\times)\$?\s*H100.*10\^8",
                [[t4_parsed["t4_100m_8h100"]], [t4_parsed["t4_rle"]]],
            )
        )

    # tab:extended_core (E1, E2, E3)
    row_specs.extend(
        [
            (
                "tab:extended_core",
                "E1 3D Spheroid row",
                r"(?:E1|3D\s+(?:Spheroid|O\(N\))|27-bin)",
                [
                    [f"{int(e1_b['n_final']):,}"],
                    [f"{e1_a['m3_ratio_3d_over_2d']:.4f}", f"{e1_a['m3_ratio_3d_over_2d']:.3f}"],
                    [f"{e1_alpha:.4f}", f"{e1_alpha:.3f}"],
                ],
            ),
            (
                "tab:extended_core",
                "E2 P_min Identifiability row",
                r"(?:E2|P_?\{\\?min\}|\\mathcal\{P\}_\{\\min\}|Identifiability)",
                [
                    [f"{e2_r1:.4f}", f"{e2_r1:.3f}"],
                    [f"{e2_r4:.4f}", f"{e2_r4:.3f}"],
                    [f"{e2_red:.2f}", f"{e2_red:.1f}"],
                ],
            ),
            (
                "tab:extended_core",
                "E3 Closed-Loop CEM trust-gated row",
                r"(?:E3|CEM|Closed-Loop|trust[_\\\- ]*gated)",
                [[f"{e3_tg:.2f}", f"+{e3_tg:.2f}"]],
            ),
            # tab:pc3_wetlab
            (
                "tab:pc3_wetlab",
                "PC-3 M3 holdout row",
                r"(?:\\texttt\{M3\}|\bM3\b)",
                [
                    [f"{wl_m3['rho_rmse_cells_per_mm2']:.2f}", f"{wl_m3['rho_rmse_cells_per_mm2']:.1f}"],
                    [f"{wl_m3['front_speed_abs_error_um_per_h']:.2f}", f"{wl_m3['front_speed_abs_error_um_per_h']:.3f}"],
                    [f"{wl_m3['N_rmse']:.1f}", f"{wl_m3['N_rmse']:.2f}"],
                ],
            ),
            (
                "tab:pc3_wetlab",
                "PC-3 M0 holdout row",
                r"(?:\\texttt\{M0\}|\bM0\b)",
                [
                    [f"{wl_m0['rho_rmse_cells_per_mm2']:.2f}", f"{wl_m0['rho_rmse_cells_per_mm2']:.1f}"],
                    [f"{wl_m0['front_speed_abs_error_um_per_h']:.2f}", f"{wl_m0['front_speed_abs_error_um_per_h']:.3f}"],
                    [f"{wl_m0['N_rmse']:.1f}", f"{wl_m0['N_rmse']:.2f}"],
                ],
            ),
            (
                "tab:pc3_wetlab",
                "PC-3 M1 holdout row",
                r"(?:\\texttt\{M1\}|\bM1\b)",
                [
                    [f"{wl_m1['rho_rmse_cells_per_mm2']:.2f}", f"{wl_m1['rho_rmse_cells_per_mm2']:.1f}"],
                    [f"{wl_m1['front_speed_abs_error_um_per_h']:.2f}", f"{wl_m1['front_speed_abs_error_um_per_h']:.3f}"],
                    [f"{wl_m1['N_rmse']:.1f}", f"{wl_m1['N_rmse']:.2f}"],
                    [f"{wl_m1_gr['R_cons_max']:.4f}", f"{wl_m1_gr['R_cons_max']:.3f}"],
                ],
            ),
            # tab:frontier_prototypes
            (
                "tab:frontier_prototypes",
                "Immune-TME FiLM row",
                r"(?:Immune|TME|FiLM)",
                [
                    ["802"],
                    [f"{tme_agg['hot_inflamed']['tumor_survival']:.3f}", f"{tme_agg['hot_inflamed']['tumor_survival']:.4f}"],
                    [f"{tme_agg['cold_excluded']['tumor_survival']:.3f}", f"{tme_agg['cold_excluded']['tumor_survival']:.4f}"],
                    [f"{tme_agg['intervention']['tumor_survival']:.3f}", f"{tme_agg['intervention']['tumor_survival']:.4f}"],
                ],
            ),
            (
                "tab:frontier_prototypes",
                "Phase 1b Warburg row",
                r"(?:1b|Warburg|Acidosis|Metabolism)",
                [
                    ["699"],
                    [f"{p1b_ph:.2f}", f"{p1b_ph:.3f}", f"{p1b_ph:.4f}"],
                    [f"{p1b_wb:.1f}", f"{p1b_wb:.2f}"],
                    [f"{p1b_buf:.1f}", f"{p1b_buf:.2f}"],
                ],
            ),
            (
                "tab:frontier_prototypes",
                "Phase 2 Nematic ECM & Vascular row",
                r"(?:Phase\s*~?2|Nematic|ECM|Vascular)",
                [
                    ["692"],
                    [f"{p2_v1_ar:.2f}", f"{p2_v1_ar:.4f}"],
                    [f"{int(round(p2_v2_cfl)):,}"],
                    [f"{p2_v3_alpha:.4f}", f"{p2_v3_alpha:.3f}"],
                ],
            ),
            (
                "tab:frontier_prototypes",
                "Phase 3b Cardiac 4V BOCF row",
                r"(?:3b|Cardiac|BOCF)",
                [
                    ["709"],
                    [f"{p3_apd:.2f}", f"{p3_apd:.1f}"],
                    [f"{p3_cvr:.4f}", f"{p3_cvr:.3f}"],
                    [f"{p3_dapd:.2f}", f"+{p3_dapd:.2f}"],
                ],
            ),
        ]
    )

    row_failures: List[str] = []
    verified_rows = 0
    for tab_lbl, row_desc, anchor_pat, num_lists in row_specs:
        rows = tables.get(tab_lbl)
        if not rows:
            row_failures.append(f"{tab_lbl} missing for {row_desc}")
            continue
        matched_rows = [r for r in rows if re.search(anchor_pat, r)]
        if not matched_rows:
            row_failures.append(f"{tab_lbl}: anchor '{row_desc}' not found")
            continue
        ok_row = False
        for r in matched_rows:
            if all(any(_build_boundary_number_regex(v).search(r) for v in variants) for variants in num_lists):
                ok_row = True
                break
        if not ok_row:
            expected_str = ", ".join(vs[0] for vs in num_lists)
            row_failures.append(f"{tab_lbl} [{row_desc}] missing co-occurring metrics [{expected_str}]")
        else:
            verified_rows += 1

    # Check E3 ungated & M1 scores inside tab:extended_core (compatible with single-row or multi-subrow layouts)
    ext_rows = tables.get("tab:extended_core", [])
    if ext_rows:
        ext_joined = " ".join(ext_rows)
        for lbl_e3, variants_e3 in [
            ("E3 M3_ungated J_true", [f"{e3_ug:.2f}", f"+{e3_ug:.2f}"]),
            ("E3 M1 J_true", [f"{e3_m1:.2f}", f"{e3_m1:.1f}"]),
        ]:
            if any(_build_boundary_number_regex(v).search(ext_joined) for v in variants_e3):
                verified_rows += 1
            else:
                row_failures.append(f"tab:extended_core missing {lbl_e3} ({variants_e3[0]})")

    # Check all 12 modules appear in tab:lean_trace with Kernel-Verified status
    lean_rows = tables.get("tab:lean_trace", [])
    if not lean_rows:
        row_failures.append("tab:lean_trace missing")
    else:
        for mod in EXPECTED_LEAN_MODULES:
            mod_rows = [r for r in lean_rows if re.search(rf"\b{re.escape(mod)}(?:\\allowbreak\{{?\}}?)?(?:\.lean)?\b", r.replace("\\allowbreak{}", "").replace("\\allowbreak ", "").replace("\\allowbreak", ""))]
            if not mod_rows:
                row_failures.append(f"tab:lean_trace missing module {mod}.lean")
            elif not any(re.search(r"\bKernel[-\s]*Verified\b", mr, re.IGNORECASE) for mr in mod_rows):
                row_failures.append(f"tab:lean_trace module {mod}.lean row not marked Kernel-Verified")
            else:
                verified_rows += 1

    if row_failures:
        report.fail("Table-row co-occurrence mismatch: " + " | ".join(row_failures[:10]))
    else:
        report.ok(f"All {verified_rows} table-row co-occurrence checks passed across 9 tables")


def check_ground_truth_numbers_and_claims(
    repo_root: Path, tex_contents: Dict[str, str], report: QAReport
) -> None:
    try:
        checks, raw_data = _load_ground_truth_sources(repo_root, report)
    except Exception as exc:
        report.fail(f"Ground-truth loader failed: {exc}")
        return

    combined_clean = "\n".join(strip_tex_comments(v) for v in tex_contents.values())

    missing_nums: List[str] = []
    for label, variants in checks:
        if not any(_build_boundary_number_regex(v).search(combined_clean) for v in variants):
            missing_nums.append(f"{label}={variants[0]}")

    if missing_nums:
        report.fail("Missing ground-truth metrics in TeX (boundary-aware): " + "; ".join(missing_nums))
    else:
        report.ok(f"All {len(checks)} boundary-aware ground-truth metrics verified across manuscript .tex files")

    check_table_row_cooccurrence(tex_contents, raw_data, report)

    # Check non-overclaiming: GPU roofline numbers must NOT be claimed as physical GPU benchmarks
    gpu_overclaim_pats = [
        r"(?:benchmarked|executed|measured|ran)\s+(?:directly\s+)?on\s+(?:physical\s+)?(?:an?\s+)?(?:NVIDIA\s+)?(?:RTX\s*4090|H100|A100|B200)",
        r"physical\s+GPU\s+(?:wall-?clock\s+)?benchmark",
    ]
    overclaims: List[str] = []
    for name, raw in tex_contents.items():
        clean = re.sub(r"[~\s]+", " ", strip_tex_comments(raw))
        for pat in gpu_overclaim_pats:
            for m in re.finditer(pat, clean, flags=re.IGNORECASE):
                ctx = clean[max(0, m.start() - 60) : min(len(clean), m.end() + 60)]
                if not re.search(r"\b(?:not|never|nor|no|neither|projection|analytical|roofline)\b", ctx, re.IGNORECASE):
                    overclaims.append(f"{name}: '{m.group(0)}'")

    if overclaims:
        report.fail("GPU hardware non-overclaiming violation: " + "; ".join(overclaims))
    else:
        report.ok("CPU-measured vs GPU-analytical-roofline claim boundary honored")


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def inspect_lean4_disk_status(repo_root: Path) -> Dict[str, Any]:
    local_dir = repo_root / "formal_lean4"
    loc_files = {p.stem: p for p in sorted(local_dir.glob("*.lean"))} if local_dir.is_dir() else {}
    nonempty_loc = {k: p for k, p in loc_files.items() if p.stat().st_size > 0}

    sorry_files: List[str] = []
    axiom_files: List[str] = []
    declared_identifiers: Set[str] = set()

    for lf in sorted(loc_files.values()):
        if lf.stat().st_size == 0:
            continue
        code = _strip_lean_comments(lf.read_text(encoding="utf-8", errors="replace"))
        if re.search(r"\b(?:sorry|admit)\b", code):
            sorry_files.append(str(lf))
        if re.search(r"^\s*(?:axiom|implemented_by|native_decide)\b", code, flags=re.MULTILINE):
            axiom_files.append(str(lf))
        for m in re.finditer(
            r"^\s*(?:private\s+|protected\s+)?(?:theorem|lemma|def|noncomputable\s+def|abbrev|structure|inductive)\s+([A-Za-z0-9_']+)",
            code,
            flags=re.MULTILINE,
        ):
            declared_identifiers.add(m.group(1))

    all_present = all(m in nonempty_loc for m in EXPECTED_LEAN_MODULES)
    all_clean = all_present and len(sorry_files) == 0 and len(axiom_files) == 0

    # Validate FORMAL_VERIFICATION_CERTIFICATE.json against repo-local formal_lean4/*.lean & cloud CI verdict
    cert_path = local_dir / "FORMAL_VERIFICATION_CERTIFICATE.json"
    cert_errors: List[str] = []
    cert_summary: Dict[str, Any] = {}
    cloud_verified = False
    if not cert_path.is_file():
        cert_errors.append(f"Missing certificate: {cert_path}")
    else:
        try:
            cert = json.loads(cert_path.read_text(encoding="utf-8"))
            cert_summary = cert.get("summary", {})
            cloud_info = cert.get("cloud_ci_verification", {})
            cloud_verified = (
                cloud_info.get("verdict") == "VERIFIED_BY_LEAN4_CLOUD_KERNEL"
                and len(cloud_info.get("errors", ["err"])) == 0
                and bool(cloud_info.get("github_actions_run_id"))
            )
            if not cloud_verified:
                cert_errors.append(f"certificate cloud_ci_verification not VERIFIED_BY_LEAN4_CLOUD_KERNEL: {cloud_info}")
            if int(cert_summary.get("total_files", -1)) != len(EXPECTED_LEAN_MODULES):
                cert_errors.append(f"certificate summary.total_files={cert_summary.get('total_files')} != {len(EXPECTED_LEAN_MODULES)}")
            for cnt_key in ("sorry_count", "admit_count", "native_decide_count", "custom_axiom_count"):
                if int(cert_summary.get(cnt_key, -1)) != 0:
                    cert_errors.append(f"certificate summary.{cnt_key}={cert_summary.get(cnt_key)} != 0")
            if not set(cert_summary.get("standard_axioms_only", [])).issubset(STANDARD_LEAN_AXIOMS):
                cert_errors.append(f"certificate non-standard axioms: {cert_summary.get('standard_axioms_only')}")

            cert_mods = {m.get("module"): m for m in cert.get("modules", []) if isinstance(m, dict)}
            if set(cert_mods.keys()) != set(EXPECTED_LEAN_MODULES):
                cert_errors.append(
                    f"certificate module set mismatch: missing={sorted(set(EXPECTED_LEAN_MODULES) - set(cert_mods.keys()))}, "
                    f"extra={sorted(set(cert_mods.keys()) - set(EXPECTED_LEAN_MODULES))}"
                )
            for mod in EXPECTED_LEAN_MODULES:
                entry = cert_mods.get(mod)
                if not entry:
                    continue
                if entry.get("kernel_status") != "VERIFIED BY LEAN 4 KERNEL":
                    cert_errors.append(f"{mod}: kernel_status={entry.get('kernel_status')!r}")
                if not set(entry.get("allowed_axioms_only", [])).issubset(STANDARD_LEAN_AXIOMS):
                    cert_errors.append(f"{mod}: disallowed axioms {entry.get('allowed_axioms_only')}")
                exp_sha = str(entry.get("sha256", "")).upper()
                if mod in nonempty_loc:
                    loc_sha = hashlib.sha256(nonempty_loc[mod].read_bytes()).hexdigest().upper()
                    if exp_sha and loc_sha != exp_sha:
                        cert_errors.append(f"{mod}: formal_lean4 sha256 mismatch ({loc_sha[:12]} != {exp_sha[:12]})")
        except Exception as exc:
            cert_errors.append(f"Failed parsing certificate JSON: {exc}")

    if len(nonempty_loc) == 0:
        state = "ABSENT"
    elif all_clean and cloud_verified and not cert_errors:
        state = "KERNEL_VERIFIED"
    else:
        state = "STATIC_CLEAN_KERNEL_PENDING" if all_clean else "PARTIAL_OR_UNVERIFIED"

    return {
        "state": state,
        "local_dir": str(local_dir),
        "loc_modules": sorted(nonempty_loc.keys()),
        "cert_loc_count": sum(1 for m in EXPECTED_LEAN_MODULES if m in nonempty_loc),
        "cert_errors": cert_errors,
        "cert_summary": cert_summary,
        "sorry_files": sorry_files,
        "axiom_files": axiom_files,
        "declared_identifiers": declared_identifiers,
    }


def check_lean4_honesty(repo_root: Path, tex_contents: Dict[str, str], report: QAReport) -> None:
    status = inspect_lean4_disk_status(repo_root)
    state = status["state"]
    n_expected = len(EXPECTED_LEAN_MODULES)
    print(
        f"[INFO] Lean 4 inspection: state={state}, "
        f"loc={status['cert_loc_count']}/{n_expected} (disk={len(status['loc_modules'])}), "
        f"sorry={len(status['sorry_files'])}, axiom={len(status['axiom_files'])}, "
        f"cert_errors={len(status['cert_errors'])}"
    )

    if status["cert_errors"]:
        report.fail("Lean 4 certificate validation failed: " + "; ".join(status["cert_errors"][:8]))

    # Cross-check identifiers listed in tab:lean_trace against repo-local .lean files
    sec3_clean = strip_tex_comments(tex_contents.get("sections/03_theory_lean4.tex", ""))
    tab_m = re.search(r"\\begin\{table\*?\}.*?\\label\{tab:lean_trace\}.*?\\end\{table\*?\}", sec3_clean, flags=re.DOTALL)
    if tab_m and status["loc_modules"]:
        tab_txt = tab_m.group(0)
        norm_tab = tab_txt.replace("\\allowbreak{}", "").replace("\\allowbreak ", "").replace("\\allowbreak", "")
        norm_tab = norm_tab.replace("\\_", "_")
        cited_ids: List[str] = []
        for m in re.finditer(r"\\texttt\{([A-Za-z0-9_]+)\}", norm_tab):
            ident = m.group(1)
            if "_" in ident and not ident.endswith("_lean"):
                cited_ids.append(ident)
        missing_ids = [cid for cid in cited_ids if cid not in status["declared_identifiers"]]
        if missing_ids:
            report.fail(
                f"Lean 4 identifiers in tab:lean_trace missing from disk .lean files: {', '.join(missing_ids[:10])}"
            )
        else:
            report.ok(f"All {len(cited_ids)} Lean 4 identifiers in tab:lean_trace verified present in disk .lean files")

    # Document-wide scan for leaked absolute Windows paths (Users / lean4) in non-comment .tex lines
    win_path_re = re.compile(r"[A-Za-z]:(?:\\textbackslash\{\}|\\|/)(?:Users|lean4)", re.IGNORECASE)
    win_path_hits: List[str] = []
    for fname in sorted(tex_contents):
        nc = strip_tex_comments(tex_contents[fname])
        for idx, line in enumerate(nc.splitlines(), start=1):
            if win_path_re.search(line):
                win_path_hits.append(f"{fname}:{idx} -> {line.strip()[:100]}")
    if win_path_hits:
        report.fail("Absolute Windows path leaked into non-comment TeX: " + " | ".join(win_path_hits[:10]))
    else:
        report.ok(f"Zero leaked Windows user/lean4 paths across all {len(tex_contents)} .tex files")

    if state == "KERNEL_VERIFIED":
        report.ok(
            f"Lean 4 KERNEL_VERIFIED: all {n_expected}/{n_expected} modules static-clean, 100% SHA-256 matched, and cloud-kernel-certified"
        )
        stale_pats = [
            ("verification pending", re.compile(r"\bverification\s+pending\b", re.IGNORECASE)),
            ("kernel check pending", re.compile(r"\bkernel\s+check\s+pending\b", re.IGNORECASE)),
            ("kernel verification pending", re.compile(r"\bkernel\s+verification\s+pending\b", re.IGNORECASE)),
            ("pending kernel check", re.compile(r"\bpending\s+kernel\s+check\b", re.IGNORECASE)),
            ("tracked as pending", re.compile(r"\btracked\s+as\s+pending\b", re.IGNORECASE)),
            ("STATIC_CLEAN_KERNEL_PENDING", re.compile(r"STATIC_CLEAN_KERNEL_PENDING", re.IGNORECASE)),
            ("remain in progress", re.compile(r"\bremain(?:s)?\s+in\s+progress\b", re.IGNORECASE)),
            ("awaiting kernel", re.compile(r"\bawaiting\s+kernel\b", re.IGNORECASE)),
            ("six Lean 4", re.compile(r"\bsix\s+(?:\\texttt\{)?(?:sorry[-\s]+free\s+)?Lean\s*4\b", re.IGNORECASE)),
            ("6 Lean 4 modules", re.compile(r"\b6\s+Lean\s*4\s+modules\b", re.IGNORECASE)),
            ("261 KB", re.compile(r"\b261\s*(?:\\text\{)?\s*KB\b", re.IGNORECASE)),
        ]
        stale_hits: List[str] = []
        for fname in sorted(tex_contents):
            nc = strip_tex_comments(tex_contents[fname])
            for idx, line in enumerate(nc.splitlines(), start=1):
                line_norm = re.sub(r"[~\s]+", " ", line)
                for lbl_pat, pat in stale_pats:
                    if pat.search(line_norm):
                        stale_hits.append(f"{fname}:{idx} ({lbl_pat}) -> {line.strip()[:90]}")
            full_norm = re.sub(r"[~\s]+", " ", nc)
            for lbl_pat, pat in stale_pats:
                if pat.search(full_norm) and not any(fname in h and lbl_pat in h for h in stale_hits):
                    m = pat.search(full_norm)
                    assert m is not None
                    win = full_norm[max(0, m.start() - 50) : min(len(full_norm), m.end() + 50)]
                    stale_hits.append(f"{fname} ({lbl_pat}) -> '{win.strip()}'")
        if stale_hits:
            report.fail("Stale Lean 4 pending/legacy phrases remain under KERNEL_VERIFIED: " + " | ".join(stale_hits[:8]))
        else:
            report.ok(f"Zero stale Lean 4 pending/legacy phrases across all {len(tex_contents)} .tex files")
        return

    report.fail(f"Expected Lean 4 state=KERNEL_VERIFIED over {n_expected} modules, got {state}")


def run_latex_build(paper_dir: Path, report: QAReport) -> bool:
    cmds = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
    ]
    for step_idx, cmd in enumerate(cmds, start=1):
        print(f"[INFO] Build step {step_idx}/4: {' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            cwd=str(paper_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr).splitlines()[-30:]
            report.fail(
                f"Build command failed (rc={proc.returncode}): {' '.join(cmd)}\n" + "\n".join(tail)
            )
            return False
    report.ok("Full pdflatex -> bibtex -> pdflatex -> pdflatex sequence exited 0")
    return True


def audit_main_log_and_pdf(paper_dir: Path, report: QAReport) -> None:
    pdf_path = paper_dir / "main.pdf"
    log_path = paper_dir / "main.log"
    blg_path = paper_dir / "main.blg"

    if not (pdf_path.is_file() and pdf_path.stat().st_size > 0):
        report.fail(f"Missing or empty compiled PDF: {pdf_path}")
        return
    with pdf_path.open("rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        report.fail(f"main.pdf has invalid PDF header: {header!r}")
    else:
        report.ok(f"Compiled main.pdf valid ({pdf_path.stat().st_size:,} B)")

    # BibTeX .blg audit
    if not blg_path.is_file():
        report.fail(f"Missing BibTeX log file: {blg_path}")
    else:
        blg_txt = blg_path.read_text(encoding="utf-8", errors="replace")
        blg_issues = [
            ln.strip()
            for ln in blg_txt.splitlines()
            if ln.startswith("Warning--")
            or "error message" in ln.lower()
            or "i found no" in ln.lower()
            or "i couldn't open" in ln.lower()
        ]
        if blg_issues:
            report.fail("BibTeX warnings/errors in main.blg: " + " | ".join(blg_issues[:8]))
        else:
            report.ok("Zero BibTeX warnings or errors in main.blg")

    if not log_path.is_file():
        report.fail(f"Missing LaTeX log file: {log_path}")
        return

    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    fatal_lines = [ln for ln in log_txt.splitlines() if ln.startswith("! ")]
    if fatal_lines:
        report.fail("Fatal errors in main.log: " + " | ".join(fatal_lines[:5]))
    else:
        report.ok("Zero fatal '! ' errors in main.log")

    undef_refs = re.findall(r"(?:LaTeX|Package \w+) Warning: Reference .*?undefined.*", log_txt)
    undef_cites = re.findall(r"(?:LaTeX|Package \w+) Warning: Citation .*?undefined.*", log_txt)
    mult_defs = re.findall(r".*multiply[- ]defined.*", log_txt, flags=re.IGNORECASE)
    rerun_warns = re.findall(r".*(?:Rerun to get|Label\(s\) may have changed).*", log_txt)
    general_undef = re.findall(r"There were undefined (?:references|citations)\.", log_txt)

    # Whole-log scan for '??'
    qmark_lines = [
        ln.strip()
        for ln in log_txt.splitlines()
        if "??" in ln and not re.search(r"File:|Package:|Document Class:", ln)
    ]

    if undef_refs or undef_cites or general_undef or mult_defs or rerun_warns or qmark_lines:
        issues = undef_refs + undef_cites + general_undef + mult_defs + rerun_warns + qmark_lines
        report.fail("Log diagnostic issues in main.log: " + " | ".join(issues[:10]))
    else:
        report.ok("Zero undefined refs/cites, multiply-defined labels, Rerun warnings, or '??' markers in main.log")

    # Overfull \hbox and Overfull \vbox checks
    overfull_h = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    overfull_v = [float(x) for x in re.findall(r"Overfull \\vbox \(([0-9.]+)pt too high\)", log_txt)]
    max_h = max(overfull_h) if overfull_h else 0.0
    max_v = max(overfull_v) if overfull_v else 0.0

    severe_h = [x for x in overfull_h if x > 15.0]
    severe_v = [x for x in overfull_v if x > 15.0]
    warn_h = [x for x in overfull_h if 10.0 < x <= 15.0]
    warn_v = [x for x in overfull_v if 10.0 < x <= 15.0]

    if severe_h or severe_v:
        report.fail(
            f"Severe Overfull box > 15pt: hbox={len(severe_h)} (max={max_h:.2f}pt), vbox={len(severe_v)} (max={max_v:.2f}pt)"
        )
    else:
        if warn_h or warn_v:
            report.warn(
                f"Moderate Overfull box in (10pt, 15pt]: hbox={len(warn_h)} (max={max_h:.2f}pt), vbox={len(warn_v)} (max={max_v:.2f}pt)"
            )
        report.ok(
            f"Overfull boxes within <=15pt gate (hbox={len(overfull_h)} max={max_h:.2f}pt; vbox={len(overfull_v)} max={max_v:.2f}pt)"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Automated QA & build gate for TAN-Tissue manuscript.")
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to paper/ directory (default: directory containing qa_paper.py).",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Skip running pdflatex/bibtex (run static, syntax, cross-ref, numeric, and Lean 4 checks only).",
    )
    parser.add_argument(
        "--audit-log",
        action="store_true",
        help="When paired with --skip-compile, still audit existing main.pdf, main.blg, and main.log.",
    )
    args = parser.parse_args(argv)

    paper_dir = args.paper_dir.resolve()
    repo_root = paper_dir.parent
    report = QAReport()

    print(f"=== TAN-Tissue Paper QA Suite (paper_dir={paper_dir}) ===")

    # 1. Structural & file existence
    tex_paths = check_structure_and_files(paper_dir, report)
    tex_contents = {
        name: p.read_text(encoding="utf-8", errors="replace") for name, p in tex_paths.items()
    }

    # 2. Pre-compile syntax hygiene, braces/envs, packages, cross-refs, citations, images
    if tex_contents:
        check_tex_syntax_hygiene(tex_contents, report)
        check_balanced_braces_and_envs(tex_contents, report)
        check_packages_and_preamble(tex_contents, report)
        check_refs_cites_images(paper_dir, tex_contents, report)

    # 3. Ground-truth numeric audit, table-row co-occurrence, & non-overclaiming
    if tex_contents:
        check_ground_truth_numbers_and_claims(repo_root, tex_contents, report)

    # 4. Live 3-state Lean 4 disk & document-wide honesty check
    if tex_contents:
        check_lean4_honesty(repo_root, tex_contents, report)

    # 5. Compilation & log/blg gate
    if not args.skip_compile:
        if run_latex_build(paper_dir, report):
            audit_main_log_and_pdf(paper_dir, report)
    elif args.audit_log:
        audit_main_log_and_pdf(paper_dir, report)
    else:
        print("[INFO] Skipping pdflatex/bibtex build and main.log audit (--skip-compile)")

    print(
        f"\n=== QA Summary: {len(report.passes)} PASS, {len(report.warnings)} WARN, {len(report.failures)} FAIL ==="
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
