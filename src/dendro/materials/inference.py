"""Context- and dating-aware material inference for Walpole house timbers."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..crossdating.matcher import CrossdateMatcher, DatingReport
from ..reference.chronology_index import ChronologyIndex
from .catalog import infer_material_group_from_species, material_group_display_name, material_group_species
from .walpole import WALPOLE_PROFILE_ID, WalpoleMaterialProfile, load_walpole_profile

DEFAULT_SUPPORT_STATES = ("NH", "VT", "MA", "CT", "RI", "ME", "NY")
MINIMUM_SUPPORT_REFERENCE_FAMILIES = 4
MINIMUM_SUPPORT_STATES = 2
_FAMILY_NAME_STOPWORDS = {"core", "cores", "historical", "long", "new", "recollection", "update"}


@dataclass(frozen=True)
class MaterialInferenceContext:
    """Runtime context for Walpole material inference."""

    town: str | None = None
    state: str | None = None
    built_year_range: tuple[int, int] | None = None
    member_type: str = "unknown"
    profile_id: str | None = None

    def normalized_member_type(self) -> str:
        member_type = (self.member_type or "unknown").strip().lower()
        profile = load_walpole_profile()
        if member_type not in profile.member_type_priors:
            return "unknown"
        return member_type

    def to_dict(self) -> dict:
        return {
            "town": self.town,
            "state": self.state,
            "built_year_range": list(self.built_year_range) if self.built_year_range is not None else None,
            "member_type": self.normalized_member_type(),
            "profile_id": self.profile_id or WALPOLE_PROFILE_ID,
        }


@dataclass
class MaterialCandidate:
    """Ranked material-group candidate."""

    material_group: str
    display_name: str
    context_weight: float
    support_reference_count: int
    support_state_count: int
    support_status: str
    support_strength: float
    score: float
    adjusted_p_value: float | None
    reference_family_count: int
    tested_alignment_count: int
    dating_status: str
    best_outer_ring_year: int | None
    best_reference_name: str
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "material_group": self.material_group,
            "display_name": self.display_name,
            "context_weight": round(float(self.context_weight), 4),
            "support_reference_count": int(self.support_reference_count),
            "support_state_count": int(self.support_state_count),
            "support_status": self.support_status,
            "support_strength": round(float(self.support_strength), 4),
            "score": round(float(self.score), 4),
            "adjusted_p_value": (
                round(float(self.adjusted_p_value), 12)
                if self.adjusted_p_value is not None
                else None
            ),
            "reference_family_count": int(self.reference_family_count),
            "tested_alignment_count": int(self.tested_alignment_count),
            "dating_status": self.dating_status,
            "best_outer_ring_year": int(self.best_outer_ring_year) if self.best_outer_ring_year is not None else None,
            "best_reference_name": self.best_reference_name,
            "evidence": list(self.evidence),
        }


@dataclass
class MaterialInferenceReport:
    """Stable machine-readable material inference report."""

    status: str
    context: MaterialInferenceContext
    context_profile: WalpoleMaterialProfile | None
    support_status: str
    recommended_material: str | None
    candidates: list[MaterialCandidate]
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "context": self.context.to_dict(),
            "context_profile": self.context_profile.to_dict() if self.context_profile is not None else None,
            "support_status": self.support_status,
            "recommended_material": self.recommended_material,
            "material_candidates": [candidate.to_dict() for candidate in self.candidates],
            "warnings": list(self.warnings),
            "diagnostics": self._normalize_scalars(self.diagnostics),
        }

    def _normalize_scalars(self, value):
        if isinstance(value, dict):
            return {str(key): self._normalize_scalars(subvalue) for key, subvalue in value.items()}
        if isinstance(value, list):
            return [self._normalize_scalars(item) for item in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        return value


def parse_built_year_range(raw_value: str | None) -> tuple[int, int] | None:
    if raw_value in {None, ""}:
        return None
    text = str(raw_value).strip()
    delimiter = ":" if ":" in text else "-"
    parts = [part.strip() for part in text.split(delimiter, 1)]
    if len(parts) != 2 or not all(part.isdecimal() for part in parts):
        raise ValueError(f"Built year range must be START:END, such as 1760:1800, and not {text!r}")
    start, end = int(parts[0]), int(parts[1])
    if end < start:
        raise ValueError("Built year range end must be greater than or equal to start")
    return (start, end)


def _resolve_walpole_profile(
    *,
    town: str | None,
    state: str | None,
    built_year_range: tuple[int, int] | None,
    explicit_profile_id: str | None = None,
) -> WalpoleMaterialProfile | None:
    profile = load_walpole_profile()
    requested_profile = explicit_profile_id or profile.profile_id
    if requested_profile != profile.profile_id:
        return None
    if town is not None and town.strip().lower() != profile.town.lower():
        return None
    if state is not None and state.strip().upper() != profile.state.upper():
        return None
    if built_year_range is not None:
        start, end = built_year_range
        profile_start, profile_end = profile.built_year_range
        if end < profile_start or start > profile_end:
            return None
    return profile


def _reference_family_key(site_name: str, site_id: str) -> str:
    """Normalize update/legacy labels into conservative reference families."""
    tokens = re.sub(r"[^a-z0-9]+", " ", (site_name or "").lower()).split()
    family = " ".join(token for token in tokens if token not in _FAMILY_NAME_STOPWORDS)
    return family or (site_id or "unknown").strip().lower()


def _adjusted_alignment_p_value(p_value: float | None, trial_count: int) -> float | None:
    """Bonferroni-adjust a single-alignment p-value for all searched alignments.

    calibrated probability that the material identification is correct.
    """
    if p_value is None:
        return None
    p = float(p_value)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        return None
    return min(1.0, p * max(1, int(trial_count)))


def _screening_score(adjusted_p_value: float | None) -> float:
    """Map multiplicity-adjusted alignment evidence to a bounded display score."""
    if adjusted_p_value is None or adjusted_p_value >= 0.05:
        return 0.0
    # A value of one corresponds to adjusted p <= 1e-12. This scale is for
    # ordering exploratory candidates and must not be read as a probability.
    evidence_decades = -math.log10(max(adjusted_p_value, 1e-12)) - 1.0
    return float(np.clip(evidence_decades / 11.0, 0.0, 1.0))


class MaterialInferenceEngine:
    """Run Walpole material inference using context and dating evidence."""

    def __init__(
        self,
        matcher: CrossdateMatcher | None = None,
        *,
        reference_dir: str | Path | None = None,
        index: ChronologyIndex | None = None,
    ):
        if matcher is not None:
            self.matcher = matcher
        else:
            self.matcher = CrossdateMatcher(index=index, reference_dir=reference_dir)

    @property
    def index(self) -> ChronologyIndex:
        return self.matcher.index

    def infer(
        self,
        values: np.ndarray,
        *,
        sample_name: str,
        context: MaterialInferenceContext,
        has_bark_edge: bool = False,
        orientation: str = "auto",
        era_start: int | None = None,
        era_end: int | None = None,
        min_overlap: int = 30,
        top_n: int = 5,
        state_filter: list[str] | None = None,
    ) -> MaterialInferenceReport:
        values = np.asarray(values, dtype=np.float64)
        warnings: list[str] = []
        profile = _resolve_walpole_profile(
            town=context.town,
            state=context.state,
            built_year_range=context.built_year_range,
            explicit_profile_id=context.profile_id,
        )
        if profile is None:
            warnings.append(
                "No context profile matched the supplied town/state/year range. Walpole-only inference is disabled."
            )
            return MaterialInferenceReport(
                status="inconclusive",
                context=context,
                context_profile=None,
                support_status="unsupported_context",
                recommended_material=None,
                candidates=[],
                warnings=warnings,
                diagnostics={"sample_name": sample_name},
            )

        member_type = context.normalized_member_type()
        if member_type != (context.member_type or "unknown").strip().lower():
            warnings.append(
                f"Unsupported member type '{context.member_type}'. Using 'unknown' priors."
            )

        diagnostics = {
            "sample_name": sample_name,
            "profile_id": profile.profile_id,
            "profile_version": profile.version,
            "member_type": member_type,
            "material_recommendation_available": False,
            "material_recommendation_policy": "exploratory_until_independent_known_material_validation",
        }

        candidates: list[MaterialCandidate] = []
        dating_reports: dict[str, DatingReport] = {}
        member_priors = profile.member_type_prior(member_type) or profile.member_type_prior("unknown")
        built_year_range = context.built_year_range or profile.built_year_range
        context_era_start = built_year_range[0] - 25
        context_era_end = built_year_range[1] + 25
        analysis_era_start = max(
            context_era_start,
            era_start if era_start is not None else context_era_start,
        )
        analysis_era_end = min(
            context_era_end,
            era_end if era_end is not None else context_era_end,
        )
        diagnostics["context_era"] = [int(context_era_start), int(context_era_end)]

        allowed_states = tuple(dict.fromkeys((profile.state, *DEFAULT_SUPPORT_STATES)))
        if state_filter is None:
            support_states = list(allowed_states)
        else:
            requested_states = list(dict.fromkeys(str(state).strip().upper() for state in state_filter if str(state).strip()))
            support_states = [state for state in allowed_states if state in requested_states]
            unsupported_states = sorted(set(requested_states) - set(allowed_states))
            diagnostics["requested_state_filter"] = requested_states
            if unsupported_states:
                warnings.append(
                    "Unsupported states were excluded from material inference: "
                    + ", ".join(unsupported_states)
                    + "."
                )
        diagnostics["effective_state_filter"] = list(support_states)
        diagnostics["effective_era"] = [int(analysis_era_start), int(analysis_era_end)]

        if analysis_era_start > analysis_era_end:
            warnings.append(
                "The requested dating era does not overlap the construction context. "
                "Material inference is inconclusive."
            )
            return MaterialInferenceReport(
                status="inconclusive",
                context=context,
                context_profile=profile,
                support_status="outside_context_era",
                recommended_material=None,
                candidates=[],
                warnings=warnings,
                diagnostics=diagnostics,
            )

        if not support_states:
            warnings.append(
                "No supported Northeast states remain after applying the state filter. "
                "Material inference is inconclusive."
            )
            return MaterialInferenceReport(
                status="inconclusive",
                context=context,
                context_profile=profile,
                support_status="unsupported_state_filter",
                recommended_material=None,
                candidates=[],
                warnings=warnings,
                diagnostics=diagnostics,
            )

        material_searches: list[tuple[str, list[str], list, set[str]]] = []
        for material_group in profile.material_group_ids():
            species_filter = list(material_group_species(material_group))
            if not species_filter:
                continue
            entries = self.index.search(
                species=species_filter,
                states=support_states,
                min_year=analysis_era_start - len(values),
                max_year=analysis_era_end,
                min_overlap=min_overlap,
            )
            reference_families = {
                _reference_family_key(entry.site_name, entry.site_id)
                for entry in entries
            }
            material_searches.append((material_group, species_filter, entries, reference_families))

        position_count = max(1, analysis_era_end - analysis_era_start + 1)
        orientation_count = 2 if orientation == "auto" else 1
        total_reference_count = sum(len(search[2]) for search in material_searches)
        tested_alignment_count = max(
            1,
            total_reference_count * position_count * orientation_count,
        )
        diagnostics["total_reference_files_searched"] = total_reference_count
        diagnostics["multiple_testing_method"] = "bonferroni_familywise_screen"

        for material_group, species_filter, entries, reference_families in material_searches:
            support_reference_count = len(entries)
            support_state_count = len({entry.state for entry in entries if entry.state})
            reference_family_count = len(reference_families)
            minimum_references = MINIMUM_SUPPORT_REFERENCE_FAMILIES
            minimum_states = MINIMUM_SUPPORT_STATES

            group = profile.group(material_group)
            support_status = group.support_status if group is not None else "unsupported"
            if reference_family_count < minimum_references or support_state_count < minimum_states:
                support_status = {
                    "required_coverage": "required_coverage_missing",
                    "supported_with_caution": "insufficient",
                    "supported": "insufficient",
                }.get(support_status, "insufficient")

            report = self.matcher.date_sample(
                values=values,
                sample_name=f"{sample_name}:{material_group}",
                has_bark_edge=has_bark_edge,
                orientation=orientation,
                species_filter=species_filter,
                state_filter=support_states,
                era_start=analysis_era_start,
                era_end=analysis_era_end,
                min_overlap=min_overlap,
                top_n=top_n,
                allow_sparse_fallback=False,
            )
            dating_reports[material_group] = report

            best = report.best_candidate
            if (
                best is not None
                and not (analysis_era_start <= best.outer_ring_year <= analysis_era_end)
            ):
                warnings.append(
                    f"The {material_group} date evidence fell outside the effective context era and was excluded."
                )
                best = None
            context_prior_weight = float(profile.context_prior_weights.get(material_group, 0.0))
            member_prior_weight = float(member_priors.get(material_group, 0.0))
            context_weight = round((context_prior_weight * 0.45) + (member_prior_weight * 0.55), 4)
            # Count every reference file tested across all candidate material
            # groups, then account for each calendar position and orientation.
            # Site families remain the unit for coverage, not the unit for this
            # search correction: the matcher still tests each file separately.
            adjusted_p_value = (
                _adjusted_alignment_p_value(best.p_value, tested_alignment_count)
                if best is not None
                else None
            )
            # Adjust the best single-alignment p-value for independent site
            # families, calendar positions, and orientations searched. The
            # context prior remains a separate, disclosed tie-breaker.
            score = _screening_score(adjusted_p_value)
            support_strength = min(
                1.0,
                (reference_family_count / max(minimum_references, 1)) * 0.6
                + (support_state_count / max(minimum_states, 1)) * 0.4,
            )

            evidence: list[str] = [
                f"context-weight={context_weight:.3f}",
                f"context-prior={context_prior_weight:.3f}",
                f"member-prior={member_prior_weight:.3f}",
                f"coverage={reference_family_count} site families/{support_state_count} states",
                f"dating-status={report.status}",
            ]
            if best is not None:
                evidence.append(f"single-alignment-p={best.p_value:.3g}")
                evidence.append(f"familywise-screen-p={adjusted_p_value:.3g}")
                evidence.append(f"tested-alignments={tested_alignment_count}")
                evidence.append(f"top-reference={best.reference_name}")
                material_from_reference = infer_material_group_from_species(best.reference_species)
                if material_from_reference and material_from_reference != material_group:
                    evidence.append(f"top-reference-material={material_from_reference}")

            candidates.append(
                MaterialCandidate(
                    material_group=material_group,
                    display_name=material_group_display_name(material_group),
                    context_weight=context_weight,
                    support_reference_count=support_reference_count,
                    support_state_count=support_state_count,
                    support_status=support_status,
                    support_strength=support_strength,
                    score=score,
                    adjusted_p_value=adjusted_p_value,
                    reference_family_count=reference_family_count,
                    tested_alignment_count=tested_alignment_count,
                    dating_status=report.status,
                    best_outer_ring_year=best.outer_ring_year if best is not None else None,
                    best_reference_name=best.reference_name if best is not None else "",
                    evidence=evidence,
                )
            )

        candidates.sort(
            key=lambda candidate: (
                candidate.score,
                candidate.context_weight,
            ),
            reverse=True,
        )
        if not candidates:
            warnings.append("No material groups were evaluable for the requested Walpole context.")
            return MaterialInferenceReport(
                status="inconclusive",
                context=context,
                context_profile=profile,
                support_status="no_candidates",
                recommended_material=None,
                candidates=[],
                warnings=warnings,
                diagnostics=diagnostics,
            )

        best_candidate = candidates[0]
        next_score = candidates[1].score if len(candidates) > 1 else 0.0
        score_separation = best_candidate.score - next_score

        diagnostics["score_separation"] = score_separation
        diagnostics["dating_evidence_by_material"] = {
            candidate.material_group: {
                "adjusted_p_value": candidate.adjusted_p_value,
                "reference_family_count": candidate.reference_family_count,
                "tested_alignment_count": candidate.tested_alignment_count,
                "multiple_testing_method": "bonferroni_familywise_screen",
                "score": candidate.score,
            }
            for candidate in candidates
        }
        diagnostics["dating_status_by_material"] = {
            key: report.status for key, report in dating_reports.items()
        }

        sufficiently_covered = any(
            candidate.support_status in {"supported", "supported_with_caution", "required_coverage"}
            for candidate in candidates
        )
        has_in_era_dating_candidate = any(
            candidate.best_outer_ring_year is not None
            for candidate in candidates
            if candidate.support_status in {"supported", "supported_with_caution", "required_coverage"}
        )
        support_status = "sufficient_reference_coverage" if sufficiently_covered else "insufficient_reference_coverage"
        status = "ranked" if has_in_era_dating_candidate else "inconclusive"
        warnings.append(
            "Material rankings are exploratory. Independent known-material validation is not yet sufficient "
            "to recommend a group automatically."
        )
        if not sufficiently_covered:
            warnings.append(
                "No material group has enough independent reference families across multiple supported states."
            )

        return MaterialInferenceReport(
            status=status,
            context=context,
            context_profile=profile,
            support_status=support_status,
            recommended_material=None,
            candidates=candidates,
            warnings=warnings,
            diagnostics=diagnostics,
        )
