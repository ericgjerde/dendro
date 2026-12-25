"""
Persisted reference manifest and master chronology index.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..crossdating.detrend import (
    DetrendMethod,
    build_chronology,
    crossdate_transform,
    high_pass_filter,
    standardize,
)
from ..materials.catalog import infer_material_group_from_species
from .curated import CuratedChronology, parse_curated_chronology_file
from .metadata import (
    AUDITED_DATING_ERRORS,
    AUDITED_SITE_NAMES,
    AUDITED_STATE_CORRECTIONS,
    ReferenceMetadata,
    excluded_rwl_channel,
    local_sidecar_path,
    resolve_reference_metadata,
)
from .tucson_parser import Chronology, RWLFile, TucsonFormatError, parse_crn_file, parse_rwl_file

MANIFEST_FILENAME = ".dendro-reference-manifest.json"
# Bump when the parser or the master-chronology conditioning changes what a
# manifest entry contains. A manifest with a different version is rebuilt from
# the raw files when they are present.
MANIFEST_FORMAT_VERSION = 5


@dataclass
class MasterChronology:
    """Persisted master chronology used for ranking."""

    start_year: int
    end_year: int
    values: list[float]
    sample_depth: list[int]
    build_method: str
    detrend_method: str
    standardized: bool = True

    @property
    def length(self) -> int:
        return len(self.values)

    def values_array(self) -> np.ndarray:
        cached = getattr(self, "_cached_values", None)
        if cached is None:
            cached = np.asarray(
                [np.nan if v is None else v for v in self.values],
                dtype=np.float64,
            )
            # Cached and shared between callers: an in-place write would corrupt
            # every later dating run, so hand out a read-only array.
            cached.flags.writeable = False
            self._cached_values = cached
        return cached

    def crossdate_values_array(self) -> np.ndarray:
        """Return high-frequency prewhitened array cached for cross-dating."""
        cached = getattr(self, "_cached_crossdate_values", None)
        if cached is None:
            raw = self.values_array()
            if self.build_method == "rwl-log-hp20-ar1-biweight":
                cached = raw
            elif len(raw) >= 12 and int(np.sum(~np.isnan(raw))) >= 12:
                try:
                    cached = high_pass_filter(raw, spline_period=20.0, prewhiten_order=1)
                except Exception:
                    cached = raw
            else:
                cached = raw
            cached.flags.writeable = False
            self._cached_crossdate_values = cached
        return cached

    def sample_depth_array(self) -> np.ndarray:
        cached = getattr(self, "_cached_depth", None)
        if cached is None:
            cached = np.asarray(self.sample_depth, dtype=np.int32)
            cached.flags.writeable = False
            self._cached_depth = cached
        return cached


@dataclass
class ReferenceManifestEntry:
    """Structured metadata for a locally indexed reference chronology."""

    filepath: str
    site_id: str
    site_name: str
    species: str
    state: str
    start_year: int
    end_year: int
    num_years: int
    num_series: int
    file_type: str
    material_group: str = ""
    latitude: float | None = None
    longitude: float | None = None
    elevation: float | None = None
    provenance_url: str = ""
    study_metadata_url: str = ""
    metadata_source: str = ""
    parser_warnings: list[str] = field(default_factory=list)
    master: MasterChronology | None = None

    def covers_period(self, start: int, end: int) -> bool:
        return self.start_year <= start and self.end_year >= end

    def overlap_years(self, start: int, end: int) -> int:
        overlap_start = max(self.start_year, start)
        overlap_end = min(self.end_year, end)
        return max(0, overlap_end - overlap_start + 1)

    @property
    def master_values(self) -> np.ndarray:
        if self.master is None:
            return np.array([], dtype=np.float64)
        return self.master.values_array()

    @property
    def master_crossdate_values(self) -> np.ndarray:
        if self.master is None:
            return np.array([], dtype=np.float64)
        return self.master.crossdate_values_array()

    @property
    def master_start_year(self) -> int:
        if self.master is None:
            return self.start_year
        return self.master.start_year

    @property
    def master_end_year(self) -> int:
        if self.master is None:
            return self.end_year
        return self.master.end_year


# Backwards-compatible alias used by older tests/imports.
ChronologyMetadata = ReferenceManifestEntry

# Metadata fields a rebuild keeps from the previous manifest when the raw files
# (and any local sidecars) cannot supply them.
_CARRIED_METADATA_FIELDS = (
    "species",
    "state",
    "latitude",
    "longitude",
    "elevation",
    "provenance_url",
    "study_metadata_url",
)


def _measured_runs(rwl: RWLFile) -> Iterator[int]:
    """
    Yield a number for each measured run of 30 years that starts a decade.

    Copies of a series have equal numbers, also if a copy is longer or has another unit.
    """
    for series in rwl.series.values():
        widths = np.nan_to_num(series.values).astype(np.int64)
        for first in range(-series.start_year % 10, len(widths) - 29, 10):
            run = widths[first:first + 30]
            if np.count_nonzero(run) >= 25 and np.ptp(run):
                yield hash((series.start_year + first, (run // np.gcd.reduce(run)).tobytes()))


class ChronologyIndex:
    """
    Reference chronology index backed by a persisted manifest.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        allow_remote_metadata: bool = False,
        manifest_name: str = MANIFEST_FILENAME,
    ):
        self.entries: list[ReferenceManifestEntry] = []
        self._by_species: dict[str, list[ReferenceManifestEntry]] = {}
        self._by_state: dict[str, list[ReferenceManifestEntry]] = {}
        self._by_material_group: dict[str, list[ReferenceManifestEntry]] = {}
        # Reference files that yielded no entry (for example a truncated download).
        self._skipped_files: list[str] = []
        # Valid data that is no reference for dating: other measurement channels and
        # floating chronologies. A parse failure is in _skipped_files.
        self.excluded_channels: dict[str, str] = {}
        self._source_fingerprints: dict[str, str] = {}
        self._fingerprint_parent: str | None = None
        self.data_dir: Path | None = Path(data_dir).resolve() if data_dir is not None else None
        self.manifest_name = manifest_name
        self.fingerprint: str = self._compute_fingerprint()

        if self.data_dir is not None:
            self.load_or_build(self.data_dir, allow_remote_metadata=allow_remote_metadata)

    @property
    def manifest_path(self) -> Path | None:
        if self.data_dir is None:
            return None
        return self.data_dir / self.manifest_name

    @property
    def skipped_files(self) -> tuple[str, ...]:
        """Relative paths of reference files that could not be indexed."""
        return tuple(self._skipped_files)

    def load_or_build(self, data_dir: str | Path, *, allow_remote_metadata: bool = False) -> int:
        data_dir = Path(data_dir).resolve()
        self.data_dir = data_dir

        manifest_path = self.manifest_path
        if manifest_path and manifest_path.exists() and self._load_cached_manifest(manifest_path, data_dir):
            if allow_remote_metadata and self.enrich_missing_metadata():
                self.save_manifest(manifest_path)
            return len(self.entries)

        # A rebuild must not discard metadata the raw files cannot supply (species and
        # site names fetched from NOAA earlier), or an offline rebuild silently strips it.
        prior_metadata = self._read_prior_metadata(manifest_path, data_dir)
        count = self.scan_directory(
            data_dir,
            allow_remote_metadata=allow_remote_metadata,
            prior_metadata=prior_metadata,
        )
        if manifest_path:
            self.save_manifest(manifest_path)
        return count

    def _read_prior_metadata(self, manifest_path: Path | None, data_dir: Path) -> dict[str, dict]:
        """Return the entries and exclusions of the existing manifest, keyed by path relative to ``data_dir``."""
        if manifest_path is None or not manifest_path.exists():
            return {}
        try:
            manifest = json.loads(manifest_path.read_text())
            raw_entries = manifest.get("entries", [])
            digests = dict(manifest.get("source_fingerprints", {}))
            prior: dict[str, dict] = {
                path: {"excluded": reason, "sha256": digests.get(path)}
                for path, reason in manifest.get("excluded_channels", {}).items()
            }
        except Exception:
            return {}

        for raw_entry in raw_entries:
            raw_path = raw_entry.get("filepath") if isinstance(raw_entry, dict) else None
            if not raw_path:
                continue
            path = Path(raw_path)
            if path.is_absolute():
                try:
                    path = path.relative_to(data_dir)
                except ValueError:
                    continue
            digest = digests.get(str(path))
            site_name = AUDITED_SITE_NAMES.get(digest, raw_entry.get("site_name"))
            prior[str(path)] = raw_entry | {"sha256": digest, "site_name": site_name}
        return prior

    def _carry_forward_metadata(self, entry: ReferenceManifestEntry, prior: dict, *, unchanged: bool) -> None:
        """Fill metadata this scan could not resolve from the previous manifest entry."""
        if entry.file_type not in {"rwl", "crn"}:
            return
        # A changed local sidecar is authoritative. Carrying old remote fields
        # forward here would make removal or correction of a field ineffective.
        current_sidecar = local_sidecar_path(entry.filepath, entry.file_type)
        prior_sources = set(str(prior.get("metadata_source", "")).split(","))
        if "sidecar" in entry.metadata_source.split(",") or (
            "sidecar" in prior_sources and not current_sidecar.is_file()
        ):
            return

        # A NOAA template fetched earlier is better than the header of the data file.
        overrule = "remote" in prior_sources and "remote" not in entry.metadata_source.split(",")
        carried = False
        stem = Path(entry.filepath).stem
        prior_site_name = prior.get("site_name")
        if (overrule or entry.site_name in ("", stem)) and prior_site_name not in (None, "", stem):
            entry.site_name = prior_site_name
            carried = True
        for name in _CARRIED_METADATA_FIELDS:
            if (overrule or getattr(entry, name) in (None, "")) and prior.get(name) not in (None, ""):
                setattr(entry, name, prior[name])
                carried = True

        entry.material_group = infer_material_group_from_species(entry.species)
        if carried and prior.get("metadata_source"):
            entry.metadata_source = prior["metadata_source"]
        if carried and unchanged:
            # Some of these come from the comparison with the template.
            entry.parser_warnings = list(dict.fromkeys([*prior.get("parser_warnings", []), *entry.parser_warnings]))

    def _load_cached_manifest(self, manifest_path: Path, data_dir: Path) -> bool:
        """Verify and hydrate one snapshot without decoding its master arrays twice."""
        disk_files = self._reference_files(data_dir)
        try:
            raw = json.loads(manifest_path.read_bytes())
            if disk_files:
                if raw.get("format_version") != MANIFEST_FORMAT_VERSION:
                    return False
                indexed_paths = {entry["filepath"] for entry in raw["entries"]}
                indexed_paths.update(raw.get("skipped", []))
                indexed_paths.update(raw.get("excluded_channels", {}))
                if indexed_paths != {str(path.relative_to(data_dir)) for path in disk_files}:
                    return False
                if raw.get("source_fingerprints") != self._fingerprint_sources(data_dir):
                    return False
            self._restore_manifest(raw)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            if not disk_files:
                raise ValueError(f"Invalid offline reference manifest {manifest_path}: {exc}") from exc
            return False
        return True

    def _source_files(self, data_dir: Path) -> list[Path]:
        """Reference files and local sidecars used to resolve their metadata."""
        files = self._reference_files(data_dir)
        for filepath in tuple(files):
            if filepath.name.lower().endswith((".curated.json", ".chronology.json")):
                continue
            file_type = "crn" if filepath.suffix.lower() == ".crn" else "rwl"
            sidecar = local_sidecar_path(filepath, file_type)
            if sidecar.is_file():
                files.append(sidecar)
        return sorted(set(files))

    def _fingerprint_sources(self, data_dir: Path) -> dict[str, str]:
        """Hash input bytes so same-mtime edits and sidecar changes invalidate the index."""
        fingerprints: dict[str, str] = {}
        for filepath in self._source_files(data_dir):
            digest = hashlib.sha256()
            with filepath.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            fingerprints[str(filepath.relative_to(data_dir))] = digest.hexdigest()
        return fingerprints

    def _compute_fingerprint(
        self,
        *,
        entries: list[dict] | None = None,
        skipped: list[str] | None = None,
        excluded_channels: dict[str, str] | None = None,
        format_version: int = MANIFEST_FORMAT_VERSION,
        source_fingerprints: dict[str, str] | None = None,
        data_dir: Path | None = None,
    ) -> str:
        """Return a stable identifier for indexed entries and their source files."""
        root = data_dir or self.data_dir
        if entries is None:
            normalized_entries = []
            for entry in self.entries:
                payload = asdict(entry)
                if root is not None:
                    payload["filepath"] = self._relative_or_original_path(entry.filepath, root)
                normalized_entries.append(payload)
        else:
            normalized_entries = []
            for raw_entry in entries:
                payload = dict(raw_entry)
                raw_path = payload.get("filepath")
                if raw_path and root is not None:
                    payload["filepath"] = self._relative_or_original_path(raw_path, root)
                normalized_entries.append(payload)

        source_data = source_fingerprints
        if source_data is None:
            source_data = self._source_fingerprints
        payload = {
            "format_version": format_version,
            "entries": normalized_entries,
            "skipped": sorted(self._skipped_files if skipped is None else skipped),
            "source_fingerprints": dict(sorted(source_data.items())),
        }
        channels = self.excluded_channels if excluded_channels is None else excluded_channels
        if channels:
            payload["excluded_channels"] = channels
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _relative_or_original_path(filepath: str | Path, root: Path | None) -> str:
        path = Path(filepath)
        if root is None or not path.is_absolute():
            return str(path)
        try:
            return str(path.relative_to(root))
        except ValueError:
            return str(path)

    def _reference_files(self, data_dir: Path) -> list[Path]:
        files: list[Path] = []
        for filepath in data_dir.rglob("*"):
            if not filepath.is_file():
                continue
            name = filepath.name.lower()
            if name.endswith(".rwl") or name.endswith(".crn") or name.endswith(".curated.json") or name.endswith(".chronology.json"):
                if "-noaa." in name:
                    continue
                if name == MANIFEST_FILENAME:
                    continue
                files.append(filepath)
        return sorted(files)

    def scan_directory(
        self,
        data_dir: str | Path,
        *,
        allow_remote_metadata: bool = False,
        prior_metadata: dict[str, dict] | None = None,
    ) -> int:
        data_dir = Path(data_dir).resolve()
        self.data_dir = data_dir
        self.entries = []
        self._by_species = {}
        self._by_state = {}
        self._by_material_group = {}
        self._skipped_files = []
        self.excluded_channels = {}
        self._source_fingerprints = self._fingerprint_sources(data_dir)

        if not data_dir.exists():
            return 0

        count = 0
        for filepath in self._reference_files(data_dir):
            relative = str(filepath.relative_to(data_dir))
            digest = self._source_fingerprints[relative]
            prior = (prior_metadata or {}).get(relative, {})
            unchanged = prior.get("sha256") == digest
            resolved = None
            if filepath.suffix.lower() in {".rwl", ".crn"}:
                file_type = filepath.suffix[1:].lower()
                resolved = resolve_reference_metadata(filepath, file_type, allow_remote=allow_remote_metadata)
                channel = excluded_rwl_channel(digest, resolved.parameter_keywords) or AUDITED_DATING_ERRORS.get(digest, "")
                # Without a template, the file header may not show what an earlier template did.
                has_template = {"sidecar", "remote"} & set(resolved.source.split(","))
                if unchanged and not has_template:
                    channel = channel or prior.get("excluded", "")
                if channel:
                    self.excluded_channels[relative] = channel
                    continue
            entry = self._index_file(filepath, resolved)
            if entry is None:
                self._skipped_files.append(relative)
                continue
            if resolved and (floating := self._floating_years(entry, resolved)):
                self.excluded_channels[relative] = floating
                continue
            if prior:
                self._carry_forward_metadata(entry, prior, unchanged=unchanged)
            self._add_entry(entry)
            count += 1

        self._unite_copied_sites()
        self.fingerprint = self._compute_fingerprint()
        return count

    def _unite_copied_sites(self) -> None:
        """
        Give one site name to files that have the same rings.

        The matcher takes each site name as an independent witness of a year. But NOAA has
        the same 31 oaks as "Tekoa Mountain" (MA016) and as "Tekoa Mountain Wildlife
        Management Area" (MA020), and regional files repeat the series of single sites.
        """
        names: dict[str | int, str] = {}  # The site name of the first file with these rings
        united: dict[str, frozenset[str]] = {}
        for entry in self.entries:
            path = Path(entry.filepath)
            rings: set[str | int] = {str(path.with_suffix(""))}  # A chronology has the rings of its measurements.
            if entry.file_type == "rwl" and path.is_file():
                rings.update(_measured_runs(parse_rwl_file(path, strict=False)))
            for name in {names.setdefault(run, entry.site_name) for run in rings} - {entry.site_name}:
                group = united.get(name, frozenset([name])) | united.get(entry.site_name, frozenset([entry.site_name]))
                united.update(dict.fromkeys(group, group))

        for group in set(united.values()):
            members = [entry for entry in self.entries if entry.site_name in group]
            # A file without a site name has its own code as the name, which says less.
            name = max(members, key=lambda entry: (entry.site_name != Path(entry.filepath).stem, entry.num_series)).site_name
            for entry in members:
                if entry.site_name != name:
                    entry.parser_warnings.append(
                        f"The site name was {entry.site_name!r}. It is {name!r} now, "
                        "because files with these names have the same rings."
                    )
                    entry.site_name = name

    @staticmethod
    def _floating_years(entry: ReferenceManifestEntry, resolved: ReferenceMetadata) -> str:
        """
        Say why the years in a file are not calendar years, or return "".

        WI013 (Two Creeks) grew about 12,000 years ago. Its file counts the rings
        from 1 to 252, and a match against it would give a date in the first centuries.
        """
        if not resolved.has_calendar_years:
            return f"floating chronology, years in {resolved.time_unit}"
        first, last = resolved.first_year, resolved.last_year
        if first is None or last is None or (first <= entry.end_year and last >= entry.start_year):
            return ""
        return f"floating chronology, header years {first} to {last}, ring years {entry.start_year} to {entry.end_year}"

    def _index_file(
        self,
        filepath: Path,
        resolved: ReferenceMetadata | None,
    ) -> ReferenceManifestEntry | None:
        name = filepath.name.lower()
        if name.endswith(".curated.json") or name.endswith(".chronology.json"):
            curated = parse_curated_chronology_file(filepath)
            if curated is None:
                return None
            warnings = list(curated.warnings)
            master = MasterChronology(
                start_year=curated.start_year,
                end_year=curated.end_year,
                values=np.asarray(curated.values, dtype=np.float64).tolist(),
                sample_depth=np.asarray(curated.sample_depth, dtype=np.int32).tolist(),
                build_method=curated.build_method,
                detrend_method=curated.detrend_method,
                standardized=curated.standardized,
            )
            site_name = curated.site_name or filepath.stem
            return ReferenceManifestEntry(
                filepath=str(filepath),
                site_id=curated.site_id or filepath.stem[:8].upper(),
                site_name=site_name,
                species=curated.species,
                state=curated.state,
                start_year=curated.start_year,
                end_year=curated.end_year,
                num_years=curated.length,
                num_series=max(1, int(np.nanmax(curated.sample_depth)) if len(curated.sample_depth) else 1),
                file_type="curated_json",
                material_group=curated.material_group or infer_material_group_from_species(curated.species),
                latitude=curated.latitude,
                longitude=curated.longitude,
                elevation=curated.elevation,
                provenance_url=curated.provenance_url,
                study_metadata_url=curated.study_metadata_url,
                metadata_source=curated.source,
                parser_warnings=warnings,
                master=master,
            )

        file_type = "crn" if filepath.suffix.lower() == ".crn" else "rwl"
        assert resolved is not None

        warnings = list(resolved.warnings)
        master: MasterChronology | None = None
        start_year = 0
        end_year = 0
        num_years = 0
        num_series = 0

        if file_type == "crn":
            try:
                chronology = parse_crn_file(filepath)
            except TucsonFormatError:
                return None
            if chronology is None:
                return None
            start_year = chronology.start_year
            end_year = chronology.end_year
            num_years = chronology.length
            ring_years = (start_year, end_year)
            num_series = int(np.nanmax(chronology.sample_depth)) if len(chronology.sample_depth) else 1
            master = self._build_crn_master(chronology)
        else:
            # One damaged series must not remove the site. The entry records what was left out.
            try:
                rwl = parse_rwl_file(filepath, strict=False)
            except TucsonFormatError:
                return None
            warnings.extend(rwl.warnings)
            ring_years = (
                min(series.start_year for series in rwl.series.values()),
                max(series.end_year for series in rwl.series.values()),
            )
            start_year, end_year, num_years, num_series, master, build_warnings = self._build_rwl_entry(rwl)
            warnings.extend(build_warnings)

        if master is None or not master.values:
            warnings.append("No usable master chronology could be constructed.")
        if resolved.first_year is not None and ring_years != (resolved.first_year, resolved.last_year):
            warnings.append(
                f"The header gives the years {resolved.first_year} to {resolved.last_year}, "
                f"the rings have {ring_years[0]} to {ring_years[1]}."
            )

        site_name = resolved.site_name or filepath.stem
        species = resolved.species
        state = resolved.state

        return ReferenceManifestEntry(
            filepath=str(filepath),
            site_id=resolved.site_id or filepath.stem[:8].upper(),
            site_name=site_name,
            species=species,
            state=state,
            start_year=start_year,
            end_year=end_year,
            num_years=num_years,
            num_series=num_series,
            file_type=file_type,
            material_group=infer_material_group_from_species(resolved.species),
            latitude=resolved.latitude,
            longitude=resolved.longitude,
            elevation=resolved.elevation,
            provenance_url=resolved.provenance_url,
            study_metadata_url=resolved.study_metadata_url,
            metadata_source=resolved.source,
            parser_warnings=warnings,
            master=master,
        )

    def _build_crn_master(self, chronology: Chronology) -> MasterChronology | None:
        values = np.asarray(chronology.values, dtype=np.float64)
        depth = np.asarray(chronology.sample_depth, dtype=np.int32)
        if len(values) == 0:
            return None

        if np.nanmean(values) > 50:
            values = values / 1000.0

        standardized = standardize(values, method="zscore")
        serialized = [None if np.isnan(val) else float(val) for val in standardized]
        return MasterChronology(
            start_year=chronology.start_year,
            end_year=chronology.end_year,
            values=serialized,
            sample_depth=depth.tolist(),
            build_method="crn-index",
            detrend_method="none",
            standardized=True,
        )

    def _build_rwl_entry(
        self,
        rwl: RWLFile,
    ) -> tuple[int, int, int, int, MasterChronology | None, list[str]]:
        warnings: list[str] = []
        series_list: list[np.ndarray] = []
        years_list: list[np.ndarray] = []

        start_year = min(series.start_year for series in rwl.series.values())
        end_year = max(series.end_year for series in rwl.series.values())
        num_years = end_year - start_year + 1
        num_series = len(rwl.series)

        for series_id, series in rwl.series.items():
            try:
                if series.length < 10:
                    warnings.append(f"Skipped short series {series_id} ({series.length} rings).")
                    continue
                standardized = crossdate_transform(series.values, spline_period=20.0, prewhiten_order=1)
                if int(np.sum(~np.isnan(standardized))) < 10:
                    warnings.append(f"Skipped sparse series {series_id}.")
                    continue
                years = np.arange(series.start_year, series.end_year + 1)
                series_list.append(standardized)
                years_list.append(years)
            except Exception as exc:
                warnings.append(f"Skipped series {series_id}: {exc}")

        if not series_list:
            return start_year, end_year, num_years, num_series, None, warnings

        master_years, master_values, sample_depth = build_chronology(
            series_list,
            years_list,
            method="biweight",
        )

        valid = ~np.isnan(master_values)
        if not np.any(valid):
            return start_year, end_year, num_years, num_series, None, warnings

        # Trim leading/trailing NaNs only; preserve internal gaps so calendar years never shift.
        first_valid = int(np.argmax(valid))
        last_valid = len(valid) - 1 - int(np.argmax(valid[::-1]))
        master_years = master_years[first_valid:last_valid + 1]
        master_values = standardize(master_values[first_valid:last_valid + 1], method="zscore")
        sample_depth = sample_depth[first_valid:last_valid + 1]

        serialized_values = [
            None if np.isnan(val) else float(val)
            for val in master_values
        ]
        master = MasterChronology(
            start_year=int(master_years[0]),
            end_year=int(master_years[-1]),
            values=serialized_values,
            sample_depth=np.asarray(sample_depth, dtype=np.int32).tolist(),
            build_method="rwl-log-hp20-ar1-biweight",
            detrend_method=DetrendMethod.SPLINE.value,
            standardized=True,
        )
        return int(master_years[0]), int(master_years[-1]), len(master_years), num_series, master, warnings

    def _add_entry(self, entry: ReferenceManifestEntry):
        self.entries.append(entry)

        if entry.species:
            self._by_species.setdefault(entry.species, []).append(entry)
        if entry.state:
            self._by_state.setdefault(entry.state, []).append(entry)
        if entry.material_group:
            self._by_material_group.setdefault(entry.material_group, []).append(entry)

    def subset(self, entries: Iterable[ReferenceManifestEntry]) -> ChronologyIndex:
        """Create an indexed view over entries from this reference snapshot."""
        selected_entries = list(entries)
        subset = ChronologyIndex()
        subset.data_dir = self.data_dir
        subset.manifest_name = self.manifest_name
        subset.entries = selected_entries
        subset._skipped_files = list(self._skipped_files)
        subset.excluded_channels = self.excluded_channels.copy()
        subset._source_fingerprints = self._fingerprints_for_entries(selected_entries)
        subset._fingerprint_parent = self._fingerprint_parent or self.fingerprint
        subset._rebuild_lookup_indices()
        subset.fingerprint = subset._compute_subset_fingerprint()
        return subset

    def _compute_subset_fingerprint(self) -> str:
        """Identify a filtered view without serializing each cached master array."""
        root = self.data_dir
        paths = [
            self._relative_or_original_path(entry.filepath, root) if root else entry.filepath
            for entry in self.entries
        ]
        payload = {
            "format_version": MANIFEST_FORMAT_VERSION,
            "parent_fingerprint": self._fingerprint_parent,
            "entries": sorted(paths),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _fingerprints_for_entries(self, entries: Iterable[ReferenceManifestEntry]) -> dict[str, str]:
        """Select source hashes that contribute to this indexed view."""
        selected_paths = set(self._skipped_files) | self.excluded_channels.keys()
        selected_paths.update(str(local_sidecar_path(path, "rwl")) for path in self.excluded_channels)
        for entry in entries:
            path = self._relative_or_original_path(entry.filepath, self.data_dir)
            selected_paths.add(path)
            if entry.file_type in {"rwl", "crn"}:
                sidecar = local_sidecar_path(path, entry.file_type)
                selected_paths.add(str(sidecar))
        return {
            path: digest
            for path, digest in self._source_fingerprints.items()
            if path in selected_paths
        }

    def subset_excluding(
        self,
        *,
        filepaths: Iterable[str | Path] = (),
        site_ids: Iterable[str] = (),
        site_names: Iterable[str] = (),
    ) -> ChronologyIndex:
        """Create an index without selected files or reference site families.

        A bare filename in filepaths matches by basename for compatibility
        with NOAA site-file identifiers. Absolute and directory-relative paths
        match the precise path. Site names are case-insensitive exact matches.
        """
        exact_paths: set[str] = set()
        basename_paths: set[str] = set()
        for raw_path in filepaths:
            path = Path(raw_path)
            if path.is_absolute():
                exact_paths.add(str(path.resolve()))
            elif len(path.parts) > 1:
                resolved = (self.data_dir / path).resolve() if self.data_dir else path.resolve()
                exact_paths.add(str(resolved))
            else:
                basename_paths.add(path.name.casefold())

        excluded_ids = {str(site_id).strip().casefold() for site_id in site_ids}
        excluded_names = {str(site_name).strip().casefold() for site_name in site_names}

        def should_keep(entry: ReferenceManifestEntry) -> bool:
            path = Path(entry.filepath)
            if str(path.resolve()) in exact_paths or path.name.casefold() in basename_paths:
                return False
            if entry.site_id.strip().casefold() in excluded_ids:
                return False
            if entry.site_name.strip().casefold() in excluded_names:
                return False
            return True

        return self.subset(entry for entry in self.entries if should_keep(entry))

    def _rebuild_lookup_indices(self) -> None:
        self._by_species = {}
        self._by_state = {}
        self._by_material_group = {}
        for entry in self.entries:
            if entry.species:
                self._by_species.setdefault(entry.species, []).append(entry)
            if entry.state:
                self._by_state.setdefault(entry.state, []).append(entry)
            if entry.material_group:
                self._by_material_group.setdefault(entry.material_group, []).append(entry)

    def search(
        self,
        species: list[str] | None = None,
        states: list[str] | None = None,
        material_groups: list[str] | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        min_overlap: int = 30,
        file_type: str | None = None,
    ) -> list[ReferenceManifestEntry]:
        results: list[ReferenceManifestEntry] = []
        candidates = self.entries

        if species:
            species = [s.upper() for s in species]
            candidates = [entry for entry in candidates if entry.species in species]

        if states:
            states = [s.upper() for s in states]
            candidates = [entry for entry in candidates if entry.state in states]

        if material_groups:
            material_groups = [group.lower() for group in material_groups]
            candidates = [entry for entry in candidates if entry.material_group in material_groups]

        if file_type:
            candidates = [entry for entry in candidates if entry.file_type == file_type]

        for entry in candidates:
            if entry.master is None or not entry.master.values:
                continue

            if min_year is not None and max_year is not None:
                overlap = entry.overlap_years(min_year, max_year)
                if overlap < min_overlap:
                    continue
            elif min_year is not None and entry.end_year < min_year:
                continue
            elif max_year is not None and entry.start_year > max_year:
                continue

            results.append(entry)

        if min_year is not None and max_year is not None:
            results.sort(key=lambda entry: entry.overlap_years(min_year, max_year), reverse=True)
        else:
            results.sort(key=lambda entry: entry.num_years, reverse=True)

        return results

    def get_species(self) -> list[str]:
        return sorted(self._by_species.keys())

    def get_states(self) -> list[str]:
        return sorted(self._by_state.keys())

    def get_material_groups(self) -> list[str]:
        return sorted(self._by_material_group.keys())

    def load_chronology(self, metadata: ReferenceManifestEntry) -> Chronology | CuratedChronology | RWLFile | None:
        filepath = Path(metadata.filepath)
        if metadata.file_type == "curated_json":
            return parse_curated_chronology_file(filepath)
        if metadata.file_type == "crn":
            return parse_crn_file(filepath)
        return parse_rwl_file(filepath, strict=False)

    def save_manifest(self, filepath: str | Path):
        filepath = Path(filepath)
        self.fingerprint = self._compute_fingerprint()
        payload: dict = {
            "format_version": MANIFEST_FORMAT_VERSION,
            "entries": [self._entry_to_dict(entry) for entry in self.entries],
            "source_fingerprints": dict(sorted(self._source_fingerprints.items())),
            "fingerprint": self.fingerprint,
        }
        if self.excluded_channels:
            payload["excluded_channels"] = self.excluded_channels
        if self._skipped_files:
            payload["skipped"] = sorted(self._skipped_files)

        # Write to a sibling file and swap it in, so an interrupted or failed save
        # never leaves a truncated manifest behind.
        temp_path = filepath.with_name(filepath.name + ".tmp")
        temp_path.write_text(json.dumps(payload, indent=2))
        try:
            os.replace(temp_path, filepath)
        except OSError:
            temp_path.unlink(missing_ok=True)
            raise

    def load_manifest(self, filepath: str | Path, *, frozen: bool = False):
        """Load a snapshot. Only historical study replay should opt out of migration."""
        self._restore_manifest(json.loads(Path(filepath).read_bytes()), frozen=frozen)

    def _restore_manifest(self, data: dict, *, frozen: bool = False) -> None:
        version = data.get("format_version", 0)
        fingerprint = self._compute_fingerprint(
            format_version=version,
            excluded_channels=data.get("excluded_channels", {}),
            entries=data["entries"],
            skipped=data.get("skipped", []),
            source_fingerprints=data.get("source_fingerprints", {}),
        )
        if version >= 3 and data.get("fingerprint") != fingerprint:
            raise ValueError("Reference fingerprint mismatch. Restore the snapshot or rebuild from its sources.")
        entries = [self._entry_from_dict(raw) for raw in data["entries"]]
        self.entries = []
        self._by_species = {}
        self._by_state = {}
        self._by_material_group = {}
        self._skipped_files = [str(relpath) for relpath in data.get("skipped", [])]
        self._source_fingerprints = dict(data.get("source_fingerprints", {}))

        self.excluded_channels = dict(data.get("excluded_channels", {}))
        migrate = version < MANIFEST_FORMAT_VERSION and not frozen
        for entry in entries:
            if migrate and entry.file_type == "rwl":
                # Offline v3 snapshots can lack both raw headers and sidecars.
                path = self._relative_or_original_path(entry.filepath, self.data_dir)
                digest = self._source_fingerprints.get(path, "")
                if channel := excluded_rwl_channel(digest) or AUDITED_DATING_ERRORS.get(digest, ""):
                    self.excluded_channels[path] = channel
                    continue
                entry.state = AUDITED_STATE_CORRECTIONS.get(digest, entry.state)
                entry.site_name = AUDITED_SITE_NAMES.get(digest, entry.site_name)
            self._add_entry(entry)
        self.fingerprint = self._compute_fingerprint() if migrate else fingerprint

    def enrich_missing_metadata(self) -> int:
        """
        Fill missing metadata fields from NOAA sidecars and persist the improvements.
        """
        enriched = 0
        refreshed_entries: list[ReferenceManifestEntry] = []

        for entry in self.entries:
            if entry.file_type not in {"rwl", "crn"}:
                refreshed_entries.append(entry)
                continue

            stem = Path(entry.filepath).stem
            if entry.species and entry.site_name not in ("", stem) and entry.latitude is not None:
                refreshed_entries.append(entry)
                continue

            resolved = resolve_reference_metadata(entry.filepath, entry.file_type, allow_remote=True)
            reason = excluded_rwl_channel("", resolved.parameter_keywords) or self._floating_years(entry, resolved)
            if reason:
                path = self._relative_or_original_path(entry.filepath, self.data_dir)
                self.excluded_channels[path] = reason
                enriched += 1
                continue
            has_template = bool({"sidecar", "remote"} & set(resolved.source.split(",")))
            for name in ("site_name", *_CARRIED_METADATA_FIELDS):
                old, new = getattr(entry, name), getattr(resolved, name)
                missing = old in (None, "") or (name == "site_name" and old == stem)
                if new not in (None, "", old) and (missing or has_template):
                    setattr(entry, name, new)
                    enriched += 1
            entry.material_group = infer_material_group_from_species(entry.species)
            if resolved.source:
                entry.metadata_source = resolved.source
            entry.parser_warnings.extend(text for text in resolved.warnings if text not in entry.parser_warnings)
            refreshed_entries.append(entry)

        if enriched:
            self.entries = []
            self._by_species = {}
            self._by_state = {}
            self._by_material_group = {}
            for entry in refreshed_entries:
                self._add_entry(entry)
            self._unite_copied_sites()
        return enriched

    def _entry_to_dict(self, entry: ReferenceManifestEntry) -> dict:
        payload = asdict(entry)
        if self.data_dir is not None:
            # Do not follow symlinks: a linked reference file belongs to the path it
            # was found at, and resolving it would write a machine-specific path.
            filepath = Path(os.path.abspath(entry.filepath))
            try:
                payload["filepath"] = str(filepath.relative_to(self.data_dir.resolve()))
            except ValueError:
                payload["filepath"] = str(entry.filepath)
        return payload

    def _entry_from_dict(self, raw_entry: dict) -> ReferenceManifestEntry:
        raw_entry = dict(raw_entry)
        master = raw_entry.get("master")
        if master is not None:
            raw_entry["master"] = MasterChronology(**master)
        filepath = Path(raw_entry["filepath"])
        if not filepath.is_absolute() and self.data_dir is not None:
            raw_entry["filepath"] = str(self.data_dir / filepath)
        if not raw_entry.get("material_group") and raw_entry.get("species"):
            raw_entry["material_group"] = infer_material_group_from_species(raw_entry["species"])
        return ReferenceManifestEntry(**raw_entry)

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"ChronologyIndex({len(self.entries)} entries)"
