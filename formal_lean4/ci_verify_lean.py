#!/usr/bin/env python3
"""Cross-platform Lean 4 static & CI kernel verifier for formal_lean4/.

Modes:
  --static-only : Local & CI pre-flight static audit (no lean/lake invocation).
  --ci-build    : GitHub Actions Linux runner full Lake build + kernel axiom audit.
"""

import argparse
import dataclasses
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

FORMAL_DIR = pathlib.Path(__file__).resolve().parent

EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"

CORE_MODULES: List[str] = [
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
]

ALL_MODULES: List[str] = CORE_MODULES + ["AllTheorems"]

MODULE16_REQUIRED_THEOREMS: List[str] = [
    "mtd_competitive_release_rate_acceleration",
    "adaptive_therapy_strict_ttp_extension",
    "fitness_cost_drug_holiday_suppression",
    "adaptive_duty_cycle_dose_savings",
    "two_clone_positivity_and_simplex_invariance",
    "clonal_evolution_tan_budget_and_lock",
]

MODULE17_REQUIRED_THEOREMS: List[str] = [
    "patankar_wnt_oxygen_positivity_and_box",
    "budding_asymmetry_vs_uniform_cyst",
    "wnt_niche_tip_enrichment_monotone",
    "hypoxic_core_cavitation_decoupled_from_wnt",
    "organoid_tan_exp_euler_invariant_ball",
    "organoid_film_budget_and_o1_in_w",
]

ALLTHEOREMS_REQUIRED_CERTS: List[str] = [
    "tan_tissue_master_certification",
    "numerical_refinement_certification",
    "metabolism_and_pk_certification",
    "ecm_and_vascular_certification",
    "phase3_cardiac_and_liver_pbpk_certified",
    "fm_distillation_and_active_learning_certified",
    "million_cell_clinical_and_evolution_certified",
    "organoid_morphogenesis_certified",
    "master_tan_tissue_certification",
]

ALLOWED_AXIOMS: Set[str] = {"propext", "Classical.choice", "Quot.sound"}

# Personal Windows / WSL path patterns constructed without embedding literal path prefixes.
_BS = chr(92)
_USERS_SEG = "U" + "sers"
PERSONAL_PATH_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "Windows drive path",
        re.compile(r"(?<![A-Za-z])[A-Za-z]:" + _BS * 2),
    ),
    (
        "WSL mount path",
        re.compile(r"/" + r"mnt/[a-z]/", re.IGNORECASE),
    ),
    (
        "User home directory path",
        re.compile(
            r"(?<![A-Za-z])(?:[A-Za-z]:)?[/" + _BS * 2 + r"]"
            + _USERS_SEG
            + r"[/" + _BS * 2 + r"]"
        ),
    ),
    (
        "Windows user directory segment",
        re.compile(_USERS_SEG + _BS * 2),
    ),
    (
        "POSIX user directory segment",
        re.compile(r"/" + _USERS_SEG + r"/"),
    ),
]

# Anti-cheat patterns applied to comment/string-stripped Lean code.
FORBIDDEN_CHEAT_RE = re.compile(r"\b(sorry|admit|native_decide|implemented_by)\b")
FORBIDDEN_AXIOM_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|unsafe|noncomputable)\s+)*axiom\b",
    re.MULTILINE,
)

IMPORT_TANTISSUE_RE = re.compile(
    r"^\s*import\s+MathLab\.Projects\.TANTissue\.([A-Za-z0-9_]+)\s*$",
    re.MULTILINE,
)

DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|partial|scoped|local)\s+)*"
    r"(theorem|lemma|def|structure|abbrev|inductive|class)\s+"
    r"([A-Za-z_][A-Za-z0-9_']*)"
)

NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
SECTION_RE = re.compile(r"^\s*section(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?\b")
END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?\b")

TANTISSUE_REF_RE = re.compile(
    r"TANTissue\.([A-Za-z0-9_]+)\.([A-Za-z_][A-Za-z0-9_']*)"
)

PRINT_AXIOMS_RE = re.compile(
    r"^\s*#print\s+axioms\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$",
    re.MULTILINE,
)

CHAR_LITERAL_RE = re.compile(
    r"'(?:\\(?:['\"\\ntr0]|x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4})|[^'\\\n])'"
)


@dataclasses.dataclass
class ModuleInfo:
    name: str
    path: pathlib.Path
    lines: int
    size_bytes: int
    sha256_prefix: str
    stripped_code: str
    imports: List[str]
    all_decls: Set[str]
    theorems_and_lemmas: Set[str]
    qualified_decls: Set[str]
    qualified_theorems: Set[str]
    print_axioms_targets: List[str]


def _is_ident_part(ch: str) -> bool:
    return ch.isalnum() or ch in "_'" or ord(ch) >= 0x80


def read_utf8_no_bom(path: pathlib.Path, errors: List[str], require_lf: bool = False) -> Optional[str]:
    if not path.is_file():
        errors.append(f"Missing required file: {path.name}")
        return None
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append(f"{path.name}: contains UTF-8 BOM (forbidden)")
        return None
    if require_lf and b"\r" in raw:
        errors.append(f"{path.name}: contains CR/CRLF line endings (expected LF)")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"{path.name}: invalid UTF-8 encoding ({exc})")
        return None


def strip_lean_comments_and_strings(text: str, filename: str, errors: List[str]) -> str:
    """Stateful Lean 4 lexer stripping nested /- -/, --, strings, and char literals.

    Preserves newline positions so line numbers remain exact, and preserves
    identifier primes (e.g., a', h', M_L') without treating them as char quotes.
    """
    out: List[str] = []
    n = len(text)
    i = 0
    block_depth = 0
    in_string = False
    line_num = 1
    string_start_line = 1
    block_start_lines: List[int] = []

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                block_start_lines.append(line_num)
                out.extend((" ", " "))
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                if block_start_lines:
                    block_start_lines.pop()
                out.extend((" ", " "))
                i += 2
            elif ch == "\n":
                out.append("\n")
                line_num += 1
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\":
                if i + 1 < n:
                    if nxt == "\n":
                        out.extend((" ", "\n"))
                        line_num += 1
                    else:
                        out.extend((" ", " "))
                    i += 2
                else:
                    out.append(" ")
                    i += 1
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                out.append("\n")
                line_num += 1
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        # Normal code state
        if ch == "/" and nxt == "-":
            block_depth = 1
            block_start_lines.append(line_num)
            out.extend((" ", " "))
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == '"':
            in_string = True
            string_start_line = line_num
            out.append(" ")
            i += 1
        elif ch == "'":
            prev_ch = text[i - 1] if i > 0 else ""
            if prev_ch and _is_ident_part(prev_ch):
                out.append(ch)
                i += 1
            else:
                m = CHAR_LITERAL_RE.match(text, i)
                if m:
                    span = m.end() - m.start()
                    out.extend(" " * span)
                    i = m.end()
                else:
                    out.append(ch)
                    i += 1
        else:
            if ch == "\n":
                line_num += 1
            out.append(ch)
            i += 1

    if block_depth != 0:
        errors.append(
            f"{filename}: unclosed block comment '/-' (depth={block_depth}, opened at line {block_start_lines[-1]})"
        )
    if in_string:
        errors.append(f"{filename}: unclosed string literal starting at line {string_start_line}")

    return "".join(out)


def check_balanced_delimiters(stripped: str, filename: str, errors: List[str]) -> None:
    pairs = {"(": ")", "[": "]", "{": "}", "\u27e8": "\u27e9", "\u2039": "\u203a"}
    closers = {v: k for k, v in pairs.items()}
    stack: List[Tuple[str, int, int]] = []
    line_num = 1
    col_num = 0

    for ch in stripped:
        if ch == "\n":
            line_num += 1
            col_num = 0
            continue
        col_num += 1
        if ch in pairs:
            stack.append((ch, line_num, col_num))
        elif ch in closers:
            expected_open = closers[ch]
            if not stack:
                errors.append(
                    f"{filename}:{line_num}:{col_num}: unmatched closing delimiter '{ch}'"
                )
                return
            top_open, top_line, top_col = stack.pop()
            if top_open != expected_open:
                errors.append(
                    f"{filename}:{line_num}:{col_num}: delimiter mismatch: "
                    f"expected '{pairs[top_open]}' (for '{top_open}' at {top_line}:{top_col}), got '{ch}'"
                )
                return

    if stack:
        top_open, top_line, top_col = stack[-1]
        errors.append(
            f"{filename}:{top_line}:{top_col}: unclosed delimiter '{top_open}' (stack size={len(stack)})"
        )


def parse_declarations(stripped: str) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    all_decls: Set[str] = set()
    theorems_and_lemmas: Set[str] = set()
    qualified_decls: Set[str] = set()
    qualified_theorems: Set[str] = set()

    scope_stack: List[Tuple[str, List[str]]] = []

    def current_ns() -> str:
        parts: List[str] = []
        for kind, segs in scope_stack:
            if kind == "namespace":
                parts.extend(segs)
        return ".".join(parts)

    for line in stripped.splitlines():
        m_ns = NAMESPACE_RE.match(line)
        if m_ns:
            scope_stack.append(("namespace", m_ns.group(1).split(".")))
            continue
        if SECTION_RE.match(line):
            scope_stack.append(("section", []))
            continue
        if END_RE.match(line):
            if scope_stack:
                scope_stack.pop()
            continue

        m_decl = DECL_RE.match(line)
        if m_decl:
            kind = m_decl.group(1)
            ident = m_decl.group(2)
            ns = current_ns()
            all_decls.add(ident)
            qname = f"{ns}.{ident}" if ns else ident
            qualified_decls.add(qname)
            if kind in ("theorem", "lemma"):
                theorems_and_lemmas.add(ident)
                qualified_theorems.add(qname)

    return all_decls, theorems_and_lemmas, qualified_decls, qualified_theorems


def scan_personal_paths(text: str, filename: str, errors: List[str]) -> None:
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pat in PERSONAL_PATH_PATTERNS:
            m = pat.search(line)
            if m:
                errors.append(
                    f"{filename}:{lineno}: leaked personal path ({label}) near {m.group(0)!r}"
                )


def check_config_files(errors: List[str]) -> None:
    tc_path = FORMAL_DIR / "lean-toolchain"
    tc_text = read_utf8_no_bom(tc_path, errors, require_lf=True)
    if tc_text is not None:
        if tc_text.strip() != EXPECTED_TOOLCHAIN:
            errors.append(
                f"lean-toolchain: expected '{EXPECTED_TOOLCHAIN}', got {tc_text.strip()!r}"
            )
        scan_personal_paths(tc_text, "lean-toolchain", errors)

    lf_path = FORMAL_DIR / "lakefile.toml"
    lf_text = read_utf8_no_bom(lf_path, errors, require_lf=True)
    if lf_text is not None:
        required_checks = [
            (r'(?m)^\s*name\s*=\s*"tan_tissue_formal"\s*$', 'name = "tan_tissue_formal"'),
            (r'(?m)^\s*rev\s*=\s*"v4\.36\.0"\s*$', 'rev = "v4.36.0"'),
            (r'(?m)^\s*name\s*=\s*"MathLab"\s*$', '[[lean_lib]] name = "MathLab"'),
            (r'(?m)^\s*pp\.unicode\.fun\s*=\s*true\b', "pp.unicode.fun = true"),
            (r'(?m)^\s*relaxedAutoImplicit\s*=\s*false\b', "relaxedAutoImplicit = false"),
            (r'(?m)^\s*weak\.linter\.mathlibStandardSet\s*=\s*true\b', "weak.linter.mathlibStandardSet = true"),
            (r'(?m)^\s*maxSynthPendingDepth\s*=\s*3\b', "maxSynthPendingDepth = 3"),
        ]
        for pat, desc in required_checks:
            if not re.search(pat, lf_text):
                errors.append(f"lakefile.toml: missing required setting {desc}")
        if not re.search(r"(?ms)\[\[lean_lib\]\]\s+name\s*=\s*\"MathLab\"", lf_text):
            errors.append('lakefile.toml: missing [[lean_lib]] section with name = "MathLab"')
        scan_personal_paths(lf_text, "lakefile.toml", errors)

    readme_path = FORMAL_DIR / "README.md"
    readme_text = read_utf8_no_bom(readme_path, errors, require_lf=False)
    if readme_text is not None:
        scan_personal_paths(readme_text, "README.md", errors)

    self_path = pathlib.Path(__file__).resolve()
    self_text = read_utf8_no_bom(self_path, errors, require_lf=False)
    if self_text is not None:
        scan_personal_paths(self_text, self_path.name, errors)


def run_static_only() -> int:
    errors: List[str] = []
    check_config_files(errors)

    modules: Dict[str, ModuleInfo] = {}

    for mod_name in ALL_MODULES:
        lean_path = FORMAL_DIR / f"{mod_name}.lean"
        text = read_utf8_no_bom(lean_path, errors, require_lf=True)
        if text is None:
            continue

        raw_bytes = lean_path.read_bytes()
        sha_prefix = hashlib.sha256(raw_bytes).hexdigest().upper()[:12]
        lines_count = len(text.splitlines())
        size_bytes = len(raw_bytes)

        scan_personal_paths(text, lean_path.name, errors)
        stripped = strip_lean_comments_and_strings(text, lean_path.name, errors)
        check_balanced_delimiters(stripped, lean_path.name, errors)

        # Anti-cheat checks on stripped code.
        for lineno, line in enumerate(stripped.splitlines(), start=1):
            for m in FORBIDDEN_CHEAT_RE.finditer(line):
                errors.append(
                    f"{lean_path.name}:{lineno}: forbidden token '{m.group(1)}' in code"
                )
        for m in FORBIDDEN_AXIOM_RE.finditer(stripped):
            lineno = stripped[: m.start()].count("\n") + 1
            errors.append(f"{lean_path.name}:{lineno}: forbidden custom 'axiom' declaration")

        imports = IMPORT_TANTISSUE_RE.findall(stripped)
        all_decls, thms, q_decls, q_thms = parse_declarations(stripped)
        pa_targets = PRINT_AXIOMS_RE.findall(stripped)

        modules[mod_name] = ModuleInfo(
            name=mod_name,
            path=lean_path,
            lines=lines_count,
            size_bytes=size_bytes,
            sha256_prefix=sha_prefix,
            stripped_code=stripped,
            imports=imports,
            all_decls=all_decls,
            theorems_and_lemmas=thms,
            qualified_decls=q_decls,
            qualified_theorems=q_thms,
            print_axioms_targets=pa_targets,
        )

    # Verify all TANTissue imports resolve to the explicit ALL_MODULES set.
    module_set = set(ALL_MODULES)
    for mod_name, info in modules.items():
        for imp in info.imports:
            if imp not in module_set:
                errors.append(
                    f"{info.path.name}: import MathLab.Projects.TANTissue.{imp} does not resolve to any of the {len(ALL_MODULES)} modules"
                )

    # Verify AllTheorems.lean imports all CORE_MODULES and all TANTissue.<Mod>.<Ident> refs resolve.
    if "AllTheorems" in modules:
        all_thm = modules["AllTheorems"]
        imported_set = set(all_thm.imports)
        for core_mod in CORE_MODULES:
            if core_mod not in imported_set:
                errors.append(
                    f"AllTheorems.lean: missing import MathLab.Projects.TANTissue.{core_mod}"
                )

        for m in TANTISSUE_REF_RE.finditer(all_thm.stripped_code):
            ref_mod = m.group(1)
            ref_ident = m.group(2)
            lineno = all_thm.stripped_code[: m.start()].count("\n") + 1
            if ref_mod not in module_set:
                errors.append(
                    f"AllTheorems.lean:{lineno}: unknown TANTissue module '{ref_mod}' in TANTissue.{ref_mod}.{ref_ident}"
                )
            elif ref_mod in modules:
                target_mod = modules[ref_mod]
                if ref_ident not in target_mod.all_decls:
                    errors.append(
                        f"AllTheorems.lean:{lineno}: unresolved symbol 'TANTissue.{ref_mod}.{ref_ident}'"
                    )

    # Verify #print axioms targets across all modules.
    for mod_name, info in modules.items():
        resolved_short_targets: Set[str] = set()
        for target in info.print_axioms_targets:
            if target.startswith("TANTissue."):
                parts = target.split(".")
                if len(parts) < 3:
                    errors.append(
                        f"{info.path.name}: malformed #print axioms target '{target}'"
                    )
                    continue
                t_mod = parts[1]
                t_ident = parts[2]
                if t_mod not in modules:
                    errors.append(
                        f"{info.path.name}: #print axioms target '{target}' references unknown module '{t_mod}'"
                    )
                elif t_ident not in modules[t_mod].theorems_and_lemmas:
                    errors.append(
                        f"{info.path.name}: #print axioms target '{target}' does not match any theorem/lemma in {t_mod}.lean"
                    )
                elif t_mod == mod_name:
                    resolved_short_targets.add(t_ident)
            else:
                if target not in info.theorems_and_lemmas:
                    errors.append(
                        f"{info.path.name}: #print axioms target '{target}' does not match any theorem/lemma in {info.path.name}"
                    )
                else:
                    resolved_short_targets.add(target)

        if mod_name == "EvolutionaryAdaptiveTherapy":
            for req in MODULE16_REQUIRED_THEOREMS:
                if req not in info.theorems_and_lemmas:
                    errors.append(
                        f"EvolutionaryAdaptiveTherapy.lean: missing required theorem '{req}'"
                    )
                elif req not in resolved_short_targets:
                    errors.append(
                        f"EvolutionaryAdaptiveTherapy.lean: missing '#print axioms' for required theorem '{req}'"
                    )

        if mod_name == "OrganoidMorphogenesisAndSpatialPatterns":
            for req in MODULE17_REQUIRED_THEOREMS:
                if req not in info.theorems_and_lemmas:
                    errors.append(
                        f"OrganoidMorphogenesisAndSpatialPatterns.lean: missing required theorem '{req}'"
                    )
                elif req not in resolved_short_targets:
                    errors.append(
                        f"OrganoidMorphogenesisAndSpatialPatterns.lean: missing '#print axioms' for required theorem '{req}'"
                    )

        if mod_name == "AllTheorems":
            for req in ALLTHEOREMS_REQUIRED_CERTS:
                if req not in info.theorems_and_lemmas:
                    errors.append(
                        f"AllTheorems.lean: missing required certification theorem '{req}'"
                    )
                elif req not in resolved_short_targets:
                    errors.append(
                        f"AllTheorems.lean: missing '#print axioms' for certification theorem '{req}'"
                    )

    # Print summary table.
    print("=== TAN-Tissue Lean 4 Static Verification Summary ===")
    header = (
        f"{'#':>2}  {'File':<42} {'Lines':>6} {'Bytes':>8} {'SHA-256':<12} "
        f"{'Thms':>5} {'#print':>6}"
    )
    print(header)
    print("-" * len(header))

    total_lines = 0
    total_bytes = 0
    total_thms = 0
    total_pa = 0
    for idx, mod_name in enumerate(ALL_MODULES, start=1):
        if mod_name in modules:
            info = modules[mod_name]
            total_lines += info.lines
            total_bytes += info.size_bytes
            total_thms += len(info.theorems_and_lemmas)
            total_pa += len(info.print_axioms_targets)
            print(
                f"{idx:>2}  {info.path.name:<42} {info.lines:>6} {info.size_bytes:>8} "
                f"{info.sha256_prefix:<12} {len(info.theorems_and_lemmas):>5} "
                f"{len(info.print_axioms_targets):>6}"
            )
        else:
            print(f"{idx:>2}  {mod_name + '.lean':<42} {'MISSING':>6}")

    print("-" * len(header))
    total_label = f"TOTAL ({len(modules)}/{len(ALL_MODULES)} files)"
    print(
        f"    {total_label:<42} {total_lines:>6} "
        f"{total_bytes:>8} {'':<12} {total_thms:>5} {total_pa:>6}"
    )

    if errors:
        print(f"\nSTATIC CHECK FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  [FAIL] {err}")
        return 1

    print(
        f"\n{len(ALL_MODULES)}/{len(ALL_MODULES)} modules STATIC CLEAN "
        "(0 sorry/admit/native_decide/custom axiom, 0 unresolved refs, 0 leaked paths)"
    )
    return 0


def _run_cmd_capture(cmd: List[str], cwd: pathlib.Path) -> Tuple[int, str]:
    print(f"\n>>> Running: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    return proc.returncode, proc.stdout or ""


def _parse_axiom_reports(output: str) -> List[Tuple[str, List[str]]]:
    reports: List[Tuple[str, List[str]]] = []
    no_ax_re = re.compile(r"'([^']+)'\s+does not depend on any axioms")
    dep_ax_re = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", re.DOTALL)

    for m in no_ax_re.finditer(output):
        reports.append((m.group(1), []))
    for m in dep_ax_re.finditer(output):
        decl = m.group(1)
        raw_list = m.group(2)
        axioms = [ax.strip() for ax in raw_list.split(",") if ax.strip()]
        reports.append((decl, axioms))
    return reports


def _audit_lean_env_output(
    output: str, label: str, min_expected_reports: int, errors: List[str]
) -> None:
    # Detect Lean kernel/elaboration error lines while allowing non-fatal linter warnings.
    error_line_re = re.compile(r"^(?:[^\n]*?:\d+:\d+:\s*error:|error:)", re.MULTILINE)
    if error_line_re.search(output):
        errors.append(f"{label}: Lean emitted 'error:' diagnostics")

    reports = _parse_axiom_reports(output)
    if len(reports) < min_expected_reports:
        errors.append(
            f"{label}: expected at least {min_expected_reports} '#print axioms' reports, parsed {len(reports)}"
        )

    for decl, axioms in reports:
        if "sorryAx" in axioms:
            errors.append(f"{label}: '{decl}' depends on forbidden axiom 'sorryAx'")
        disallowed = [ax for ax in axioms if ax not in ALLOWED_AXIOMS]
        if disallowed:
            errors.append(
                f"{label}: '{decl}' depends on non-standard axiom(s): {disallowed}"
            )
    print(f"[AXIOM AUDIT] {label}: parsed {len(reports)} '#print axioms' report(s)")


def run_ci_build(report_out: Optional[pathlib.Path] = None) -> int:
    t0 = time.time()
    static_rc = run_static_only()
    if static_rc != 0:
        print("Aborting --ci-build because --static-only failed.")
        if report_out is not None:
            report_out.parent.mkdir(parents=True, exist_ok=True)
            report_out.write_text(
                json.dumps(
                    {
                        "verdict": "STATIC_AUDIT_FAILED",
                        "toolchain": EXPECTED_TOOLCHAIN,
                        "total_modules": len(ALL_MODULES),
                        "elapsed_sec": round(time.time() - t0, 3),
                        "errors": ["static audit failed"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return 1

    # Stage Lake source tree cleanly inside formal_lean4/.
    stage_root = FORMAL_DIR / "MathLab"
    stage_pkg_dir = stage_root / "Projects" / "TANTissue"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_pkg_dir.mkdir(parents=True, exist_ok=True)

    for mod_name in ALL_MODULES:
        src = FORMAL_DIR / f"{mod_name}.lean"
        dst = stage_pkg_dir / f"{mod_name}.lean"
        shutil.copy2(src, dst)

    root_lean = FORMAL_DIR / "MathLab.lean"
    root_lean.write_bytes(b"import MathLab.Projects.TANTissue.AllTheorems\n")

    ci_errors: List[str] = []
    step_records: List[Dict[str, Any]] = []
    axiom_audit_records: Dict[str, List[Dict[str, Any]]] = {}

    steps = [
        (["lake", "exe", "cache", "get"], "lake exe cache get", False, 0),
        (
            ["lake", "build", "MathLab.Projects.TANTissue.AllTheorems"],
            "lake build MathLab.Projects.TANTissue.AllTheorems",
            False,
            0,
        ),
        (
            ["lake", "env", "lean", "MathLab/Projects/TANTissue/EvolutionaryAdaptiveTherapy.lean"],
            "EvolutionaryAdaptiveTherapy.lean",
            True,
            6,
        ),
        (
            ["lake", "env", "lean", "MathLab/Projects/TANTissue/OrganoidMorphogenesisAndSpatialPatterns.lean"],
            "OrganoidMorphogenesisAndSpatialPatterns.lean",
            True,
            6,
        ),
        (
            ["lake", "env", "lean", "MathLab/Projects/TANTissue/AllTheorems.lean"],
            "AllTheorems.lean",
            True,
            20,
        ),
    ]

    for cmd, label, audit_axioms, min_reports in steps:
        st0 = time.time()
        rc, out = _run_cmd_capture(cmd, FORMAL_DIR)
        dt = round(time.time() - st0, 3)
        step_records.append({"step": label, "returncode": rc, "elapsed_sec": dt})
        if rc != 0:
            ci_errors.append(f"{label}: exited with non-zero code {rc}")
        if audit_axioms:
            _audit_lean_env_output(out, label, min_reports, ci_errors)
            axiom_audit_records[label] = [
                {"declaration": decl, "axioms": axioms}
                for decl, axioms in _parse_axiom_reports(out)
            ]

    verdict = "VERIFIED_BY_LEAN4_CLOUD_KERNEL" if not ci_errors else "FAILED"
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "verdict": verdict,
            "toolchain": EXPECTED_TOOLCHAIN,
            "total_modules": len(ALL_MODULES),
            "modules": ALL_MODULES,
            "allowed_axioms": sorted(ALLOWED_AXIOMS),
            "elapsed_sec": round(time.time() - t0, 3),
            "steps": step_records,
            "axiom_audits": axiom_audit_records,
            "errors": ci_errors,
        }
        report_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if ci_errors:
        print(f"\nCI BUILD AUDIT FAILED ({len(ci_errors)} issue(s)):")
        for err in ci_errors:
            print(f"  [FAIL] {err}")
        return 1

    print(
        f"\nCI BUILD & KERNEL AXIOM AUDIT PASSED ({len(ALL_MODULES)}/{len(ALL_MODULES)} modules kernel-verified)"
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="TAN-Tissue Lean 4 static & CI verifier."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--static-only",
        action="store_true",
        help="Run fast local/pre-flight static verification without invoking lean/lake.",
    )
    group.add_argument(
        "--ci-build",
        action="store_true",
        help="Stage MathLab/ tree and run Lake build + Lean kernel axiom audit (CI runner only).",
    )
    parser.add_argument(
        "--report-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to write structured JSON verification report.",
    )
    args = parser.parse_args(argv)

    if args.static_only:
        rc = run_static_only()
        if args.report_out is not None:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(
                json.dumps(
                    {
                        "verdict": "STATIC_CLEAN" if rc == 0 else "STATIC_FAILED",
                        "toolchain": EXPECTED_TOOLCHAIN,
                        "total_modules": len(ALL_MODULES),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return rc
    if args.ci_build:
        return run_ci_build(report_out=args.report_out)
    return 2


if __name__ == "__main__":
    sys.exit(main())
