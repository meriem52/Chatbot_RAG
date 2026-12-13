# app/infrastructure/extraction/runner.py
"""
MinerU subprocess runner and output finder.

Detected MinerU CLIs:
  - "flags" : mineru -p PDF -o OUT -b BACKEND   (MinerU 1.x / 2.x)
  - "pdf"   : mineru pdf PDF -o OUT -b BACKEND   (MinerU 3.x)
  - "parse" : mineru parse PDF -o OUT            (MinerU 4.x, incompatible)
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import psutil

from app.domain.exceptions import MinerUError


def monitor_process(
    process: subprocess.Popen,
    stats: dict,
    stop_event: threading.Event,
) -> None:
    cpu_values: list[float] = []
    ram_values: list[int] = []

    time.sleep(0.2)

    try:
        parent = psutil.Process(process.pid)
        parent.cpu_percent(interval=None)
    except psutil.NoSuchProcess:
        return

    while not stop_event.is_set():
        try:
            processes = [parent]
            try:
                processes.extend(parent.children(recursive=True))
            except psutil.NoSuchProcess:
                pass

            cpu = 0.0
            ram = 0
            for proc in processes:
                try:
                    cpu += proc.cpu_percent(interval=None)
                    ram += proc.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            cpu_values.append(cpu)
            ram_values.append(ram)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        stop_event.wait(0.5)

    if cpu_values:
        stats["cpu_average"] = sum(cpu_values) / len(cpu_values)
        stats["cpu_max"] = max(cpu_values)

    if ram_values:
        stats["ram_average"] = sum(ram_values) / len(ram_values)
        stats["ram_max"] = max(ram_values)


def _run_help(executable: str, *extra: str) -> tuple[int, str]:
    try:
        result = subprocess.run(
            [executable, *extra, "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    combined = (result.stdout or "") + (result.stderr or "")
    return result.returncode, combined


def _detect_mineru_cli(executable: str) -> str:
    _, top = _run_help(executable)

    if "-p, --path" in top or "--path PATH" in top:
        return "flags"

    if re.search(r"\bparse\b", top):
        code_parse, out_parse = _run_help(executable, "parse")
        if code_parse == 0 and "Parse a document file" in out_parse:
            return "parse"

    if re.search(r"\bpdf\b", top):
        code_pdf, out_pdf = _run_help(executable, "pdf")
        if code_pdf == 0 and "No such command" not in out_pdf:
            return "pdf"

    return "flags"


def _supports_flag(help_text: str, flag: str) -> bool:
    return flag in help_text


def run_mineru(
    pdf: Path,
    raw_dir: Path,
    backend: str,
    stats: dict,
    skip_tables: bool,
) -> None:
    executable = shutil.which("mineru")
    if executable is None:
        raise MinerUError(
            "Command 'mineru' was not found. "
            "Activate the MinerU virtual environment."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)

    cli = _detect_mineru_cli(executable)
    print(f"Detected MinerU CLI: '{cli}'")

    if cli == "parse":
        raise MinerUError(
            "MinerU 4.x is not compatible with this pipeline (no "
            "*_content_list.json output). Please install MinerU 2.x: "
            "`pip install \"mineru[core]==2.*\"`."
        )

    _, top_help = _run_help(executable)

    if cli == "pdf":
        command = [
            executable, "pdf", str(pdf),
            "-o", str(raw_dir),
            "-b", backend,
        ]
        if _supports_flag(top_help, "--lang"):
            command.extend(["-l", "en"])
        if skip_tables and _supports_flag(top_help, "--table"):
            command.extend(["-t", "false"])
    else:
        command = [
            executable,
            "-p", str(pdf),
            "-o", str(raw_dir),
            "-b", backend,
        ]
        if _supports_flag(top_help, "--lang"):
            command.extend(["-l", "en"])
        if skip_tables and _supports_flag(top_help, "--table"):
            command.extend(["-t", "false"])

    print("\n" + "=" * 70)
    print("MINERU")
    print("=" * 70)
    print("Command:", " ".join(command))
    print()

    start = time.perf_counter()

    process = subprocess.Popen(command)

    monitor_stats: dict = {}
    stop_event = threading.Event()

    monitor_thread = threading.Thread(
        target=monitor_process,
        args=(process, monitor_stats, stop_event),
        daemon=True,
    )
    monitor_thread.start()

    return_code = process.wait()

    stop_event.set()
    monitor_thread.join()

    stats["mineru_time"] = time.perf_counter() - start

    defaults = {
        "cpu_average": 0.0,
        "cpu_max": 0.0,
        "ram_average": 0,
        "ram_max": 0,
    }
    for key, default in defaults.items():
        stats[key] = monitor_stats.get(key, default)

    if return_code != 0:
        raise MinerUError(
            f"MinerU failed with return code {return_code}."
        )

    print("\nMinerU completed successfully.")


def find_content_list(raw_dir: Path) -> Path:
    """
    Find the most relevant `*content_list*.json` file in `raw_dir`.

    Ignores every file produced by our own post-processing stages
    (``.filtered``, ``.hierarchized``, ``.merged``, ``.annotated``,
    ``.no_titles``, ``.final``) so we always read the raw MinerU
    output as the source of truth.
    """
    ignored_suffixes = (
        ".filtered.json",
        ".hierarchized.json",
        ".merged.json",
        ".annotated.json",
        ".no_titles.json",
        ".final.json",
    )

    candidates = [
        path
        for path in raw_dir.rglob("*content_list*.json")
        if not path.name.endswith(ignored_suffixes)
    ]

    if not candidates:
        raise MinerUError(
            f"No *content_list*.json file found in {raw_dir}."
        )

    candidates.sort(
        key=lambda path: (
            "v2" in path.name,
            -path.stat().st_mtime,
        )
    )

    return candidates[0]