"""Core codebase scanner orchestrating RepoWalker and AgentContextFirewall."""

import time
from collections.abc import Callable, Sequence
from pathlib import Path

from ..filters.vn_encoding import normalize_vietnamese_text
from ..firewall.context_firewall import AgentContextFirewall
from .report import Finding, ScanCoverage, ScanReport
from .walker import RepoWalker, is_binary_file


class CodeScanner:
    """Orchestrates recursive repository scanning, code-profile firewalling, and report generation."""

    def __init__(
        self,
        root_dir: str | Path,
        mode: str = "audit",
        profile: str = "code",
        out_dir: str | Path | None = None,
        include_patterns: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        max_file_kb: int = 1024,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.mode = mode
        self.profile = profile
        self.out_dir = Path(out_dir).resolve() if out_dir else None
        self.include_patterns = include_patterns
        self.exclude_patterns = exclude_patterns
        self.max_file_kb = max_file_kb

        self.firewall = AgentContextFirewall(mode=self.mode, profile=self.profile)

    def scan(
        self,
        progress_callback: Callable[[float, float | None, str | None], None]
        | None = None,
    ) -> ScanReport:
        t0 = time.perf_counter()
        check_cancelled = getattr(progress_callback, "check_cancelled", None)
        last_emit_count = 0
        last_emit_time = t0
        walker = RepoWalker(
            root_dir=self.root_dir,
            include_patterns=self.include_patterns,
            exclude_patterns=self.exclude_patterns,
            max_file_kb=self.max_file_kb,
        )

        all_findings: list[Finding] = []
        clean_files: list[str] = []
        suspicious_files: list[str] = []
        files_scanned = 0
        highest_risk = 0.0
        read_errors_skipped = 0
        read_error_unknowns: list[str] = []
        walker_skipped = 0
        walker_unknowns: list[str] = []

        gen = walker.walk()
        while True:
            try:
                full_path, rel_posix = next(gen)
            except StopIteration as stop:
                if stop.value:
                    walker_skipped, walker_unknowns = stop.value
                break

            if callable(check_cancelled):
                check_cancelled()

            try:
                raw_text = full_path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                read_errors_skipped += 1
                read_error_unknowns.append(f"Failed to read file ({e}): {rel_posix}")
                continue

            files_scanned += 1
            # Normalize Vietnamese encodings if legacy fonts are present
            norm_text, _ = normalize_vietnamese_text(raw_text)

            # 1. Collect exact line-aware findings
            file_findings = self.firewall.scan_text_findings(
                norm_text, filename=rel_posix
            )
            all_findings.extend(file_findings)

            # 2. Process via firewall for sanitization / report telemetry
            cleansed_text, fw_rep = self.firewall.process_text(norm_text)
            if self.profile == "code":
                file_is_suspicious = any(
                    f.severity == "suspicious" for f in file_findings
                )
                file_risk = max(
                    (f.risk_score for f in file_findings if f.severity == "suspicious"),
                    default=0.0,
                )
                highest_risk = max(highest_risk, file_risk)
            else:
                file_is_suspicious = fw_rep.is_suspicious or any(
                    f.severity == "suspicious" for f in file_findings
                )
                highest_risk = max(highest_risk, fw_rep.risk_score)

            if file_is_suspicious:
                suspicious_files.append(rel_posix)
            else:
                clean_files.append(rel_posix)

            # 3. If mode is sanitize and out_dir is provided, write sanitized copy to out_dir
            if self.mode == "sanitize" and self.out_dir:
                target_file = self.out_dir / rel_posix
                target_file.parent.mkdir(parents=True, exist_ok=True)
                target_file.write_text(cleansed_text, encoding="utf-8")

            if progress_callback is not None:
                now = time.perf_counter()
                if (
                    files_scanned == 1
                    or (files_scanned - last_emit_count) >= 25
                    or (now - last_emit_time) >= 0.2
                ):
                    progress_callback(
                        float(files_scanned),
                        None,
                        f"Scanned {files_scanned} files ({rel_posix})",
                    )
                    last_emit_count = files_scanned
                    last_emit_time = now

        if progress_callback is not None and files_scanned > last_emit_count:
            progress_callback(
                float(files_scanned),
                None,
                f"Scan complete: {files_scanned} files",
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        files_skipped = walker_skipped + read_errors_skipped
        residual_unknowns = [*walker_unknowns, *read_error_unknowns]

        completeness = (
            "complete" if not residual_unknowns and files_skipped == 0 else "partial"
        )
        coverage = ScanCoverage(
            completeness=completeness,
            residual_unknowns=residual_unknowns,
        )

        return ScanReport(
            root_path=str(self.root_dir).replace("\\", "/"),
            files_scanned=files_scanned,
            files_skipped=files_skipped,
            findings=all_findings,
            clean_files=clean_files,
            suspicious_files=suspicious_files,
            coverage=coverage,
            highest_risk=round(highest_risk, 4),
            is_suspicious=len(suspicious_files) > 0,
            duration_ms=round(elapsed_ms, 2),
        )

    def scan_paths(
        self,
        targets: Sequence[str | Path],
        progress_callback: Callable[[float, float | None, str | None], None]
        | None = None,
    ) -> ScanReport:
        """Scan an explicit list of files (e.g., staged pre-commit paths) without full repo walk."""
        t0 = time.perf_counter()
        check_cancelled = getattr(progress_callback, "check_cancelled", None)
        max_bytes = self.max_file_kb * 1024

        all_findings: list[Finding] = []
        clean_files: list[str] = []
        suspicious_files: list[str] = []
        files_scanned = 0
        files_skipped = 0
        highest_risk = 0.0
        residual_unknowns: list[str] = []

        for idx, raw_target in enumerate(targets, start=1):
            if callable(check_cancelled):
                check_cancelled()
            target_path = Path(raw_target).resolve()
            try:
                rel_posix = str(target_path.relative_to(self.root_dir)).replace(
                    "\\", "/"
                )
            except ValueError:
                rel_posix = str(target_path).replace("\\", "/")

            if not target_path.exists():
                files_skipped += 1
                residual_unknowns.append(f"Target not found: {rel_posix}")
                continue
            if target_path.is_dir():
                sub_scanner = CodeScanner(
                    root_dir=target_path,
                    mode=self.mode,
                    profile=self.profile,
                    out_dir=self.out_dir,
                    include_patterns=self.include_patterns,
                    exclude_patterns=self.exclude_patterns,
                    max_file_kb=self.max_file_kb,
                )
                sub_report = sub_scanner.scan(progress_callback=progress_callback)
                files_scanned += sub_report.files_scanned
                files_skipped += sub_report.files_skipped
                all_findings.extend(sub_report.findings)
                clean_files.extend(sub_report.clean_files)
                suspicious_files.extend(sub_report.suspicious_files)
                residual_unknowns.extend(sub_report.coverage.residual_unknowns)
                highest_risk = max(highest_risk, sub_report.highest_risk)
                continue

            try:
                size = target_path.stat().st_size
                if size > max_bytes:
                    files_skipped += 1
                    residual_unknowns.append(
                        f"Skipped oversize file ({size // 1024} KB > {self.max_file_kb} KB): {rel_posix}"
                    )
                    continue
            except OSError:
                files_skipped += 1
                residual_unknowns.append(f"Unreadable file metadata: {rel_posix}")
                continue

            if is_binary_file(target_path):
                files_skipped += 1
                residual_unknowns.append(f"Skipped binary file: {rel_posix}")
                continue

            try:
                raw_text = target_path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                files_skipped += 1
                residual_unknowns.append(f"Failed to read file ({e}): {rel_posix}")
                continue

            files_scanned += 1
            norm_text, _ = normalize_vietnamese_text(raw_text)
            file_findings = self.firewall.scan_text_findings(
                norm_text, filename=rel_posix
            )
            all_findings.extend(file_findings)
            cleansed_text, fw_rep = self.firewall.process_text(norm_text)

            if self.profile == "code":
                file_is_suspicious = any(
                    f.severity == "suspicious" for f in file_findings
                )
                file_risk = max(
                    (f.risk_score for f in file_findings if f.severity == "suspicious"),
                    default=0.0,
                )
                highest_risk = max(highest_risk, file_risk)
            else:
                file_is_suspicious = fw_rep.is_suspicious or any(
                    f.severity == "suspicious" for f in file_findings
                )
                highest_risk = max(highest_risk, fw_rep.risk_score)

            if file_is_suspicious:
                suspicious_files.append(rel_posix)
            else:
                clean_files.append(rel_posix)

            if self.mode == "sanitize" and self.out_dir:
                out_path = self.out_dir / target_path.name
                if rel_posix and not Path(rel_posix).is_absolute():
                    out_path = self.out_dir / rel_posix
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(cleansed_text, encoding="utf-8")

            if progress_callback is not None:
                progress_callback(
                    float(idx),
                    float(len(targets)),
                    f"Scanned {idx}/{len(targets)} ({rel_posix})",
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        completeness = (
            "complete" if not residual_unknowns and files_skipped == 0 else "partial"
        )
        return ScanReport(
            root_path=str(self.root_dir).replace("\\", "/"),
            files_scanned=files_scanned,
            files_skipped=files_skipped,
            findings=all_findings,
            clean_files=clean_files,
            suspicious_files=suspicious_files,
            coverage=ScanCoverage(
                completeness=completeness,
                residual_unknowns=residual_unknowns,
            ),
            highest_risk=round(highest_risk, 4),
            is_suspicious=len(suspicious_files) > 0,
            duration_ms=round(elapsed_ms, 2),
        )
