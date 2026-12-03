from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")]
Source = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*$")]
SHA256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Split = Literal["pilot", "train", "dev", "test"]
Role = Literal["required", "supporting", "optional"]
Attribute = StrictStr | StrictInt | StrictBool | list[StrictStr]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Interval(Spec):
    start: Annotated[int, Field(strict=True, ge=0)]
    end: Annotated[int, Field(strict=True, gt=0)]

    @model_validator(mode="after")
    def nonempty(self):
        if self.start >= self.end:
            raise ValueError("Span end must follow start.")
        return self

    def contains(self, other: "Interval") -> bool:
        return self.start <= other.start and other.end <= self.end


class Span(Interval):
    sha256: SHA256


class DocumentRef(Spec):
    source: Source
    revision: Revision
    path: NonBlank

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            path.is_absolute()
            or not path.parts
            or path.as_posix() != value
            or ".." in path.parts
            or any(char in value for char in ("\\", "\0", ":", "\r", "\n"))
        ):
            raise ValueError("Document path must be a canonical relative POSIX path.")
        return value


class Requirement(Spec):
    identifier: Annotated[
        str, StringConstraints(pattern=r"^[1-9]\d*\.[1-9]\d*\.[1-9]\d*$")
    ]
    level: Annotated[int, Field(strict=True, ge=1, le=3)]


class Clause(Span):
    kind: Literal["content", "condition"]


class EvidenceUnit(Spec):
    document: DocumentRef
    span: Span
    asvs: Requirement | None = None
    clauses: Annotated[dict[Identifier, Clause], Field(min_length=1)]

    @model_validator(mode="after")
    def check_unit(self):
        if self.asvs is not None and self.document.source != "asvs":
            raise ValueError("ASVS requirements must belong to the ASVS source.")
        if any(not self.span.contains(clause) for clause in self.clauses.values()):
            raise ValueError("Clause falls outside its evidence unit.")
        return self


class Alternative(Spec):
    content: Annotated[set[Identifier], Field(min_length=1)]
    conditions: set[Identifier] = Field(default_factory=set)


class EvidenceGroup(Spec):
    role: Role
    alternatives: Annotated[list[Alternative], Field(min_length=1)]
    authority_sources: Annotated[set[Source], Field(min_length=1)] | None = None


class Query(Spec):
    question: NonBlank
    split: Split
    family: Identifier
    attributes: dict[Identifier, Attribute] = Field(default_factory=dict)
    groups: Annotated[dict[Identifier, EvidenceGroup], Field(min_length=1)]
    aspects: dict[Identifier, Annotated[set[Identifier], Field(min_length=1)]] = Field(
        default_factory=dict
    )
    irrelevant_clauses: set[Identifier] = Field(default_factory=set)
    irrelevant_chunks: set[Identifier] = Field(default_factory=set)
    # Each key is one applicable requirement; witnesses are interchangeable anchors.
    # None identifies historical annotations without reviewed condition semantics.
    required_conditions: (
        dict[Identifier, Annotated[set[Identifier], Field(min_length=1)]] | None
    ) = None


class Dataset(Spec):
    version: Literal[1] = 1
    sources: Annotated[dict[Source, Revision], Field(min_length=1)]
    evidence: Annotated[dict[Identifier, EvidenceUnit], Field(min_length=1)]
    queries: Annotated[dict[Identifier, Query], Field(min_length=1)]

    def clause_units(self) -> dict[str, EvidenceUnit]:
        return {name: unit for unit in self.evidence.values() for name in unit.clauses}

    @model_validator(mode="after")
    def check_labels(self):
        units = self.clause_units()
        if len(units) != sum(len(unit.clauses) for unit in self.evidence.values()):
            raise ValueError("Clause identifiers must be globally unique.")
        conditions = {
            name
            for name, unit in units.items()
            if unit.clauses[name].kind == "condition"
        }
        for unit in self.evidence.values():
            if self.sources.get(unit.document.source) != unit.document.revision:
                raise ValueError(
                    "Evidence source revision differs from its dataset pin."
                )

        assignments = {}
        for query in self.queries.values():
            for key in (
                ("family", query.family),
                ("text", " ".join(query.question.casefold().split())),
            ):
                if assignments.setdefault(key, query.split) != query.split:
                    raise ValueError(
                        "Query family or normalized wording crosses dataset splits."
                    )
            if not any(group.role == "required" for group in query.groups.values()):
                raise ValueError("Each query needs a required evidence group.")
            if any(
                not group_ids <= query.groups.keys()
                for group_ids in query.aspects.values()
            ):
                raise ValueError("Aspect references an unknown evidence group.")

            owners = {}
            positive = set()
            for group_id, group in query.groups.items():
                if (
                    group.authority_sources is not None
                    and not group.authority_sources <= self.sources.keys()
                ):
                    raise ValueError(
                        "Evidence-group authority must use pinned dataset sources."
                    )
                seen = set()
                for alt in group.alternatives:
                    key = frozenset(alt.content), frozenset(alt.conditions)
                    if key in seen:
                        raise ValueError("Evidence group has duplicate alternatives.")
                    seen.add(key)
                    if (
                        not alt.content <= units.keys() - conditions
                        or not alt.conditions <= conditions
                    ):
                        raise ValueError(
                            "Alternative has an unknown or incorrectly typed clause."
                        )
                    if group.authority_sources is not None and any(
                        units[name].document.source not in group.authority_sources
                        for name in alt.content | alt.conditions
                    ):
                        raise ValueError(
                            "Alternative contains a clause outside its declared authority."
                        )
                    mandatory = {
                        name
                        for content_id in alt.content
                        for name, clause in units[content_id].clauses.items()
                        if clause.kind == "condition"
                    }
                    if not mandatory <= alt.conditions:
                        raise ValueError(
                            "Alternative omits a mandatory applicability condition."
                        )
                    for name in alt.content:
                        if owners.setdefault(name, group_id) != group_id:
                            raise ValueError(
                                "Evidence groups cannot share a content clause."
                            )
                    positive.update(alt.content | alt.conditions)
            if not query.irrelevant_clauses <= units.keys() - positive:
                raise ValueError(
                    "Irrelevant clauses must exist and cannot be positive labels."
                )
            if query.required_conditions is not None:
                by_clause = {}
                for condition_id, witnesses in query.required_conditions.items():
                    for name in witnesses:
                        if name in by_clause:
                            raise ValueError(
                                "A condition witness cannot count for multiple obligations."
                            )
                        by_clause[name] = condition_id
                mandatory = set()
                for group in query.groups.values():
                    if group.role != "required":
                        continue
                    alternative_slots = [
                        {by_clause.get(name) for name in alt.conditions}
                        for alt in group.alternatives
                    ]
                    for alt in group.alternatives:
                        mandatory.update(alt.conditions)
                    if None in set.union(*alternative_slots) or any(
                        slots != alternative_slots[0] for slots in alternative_slots
                    ):
                        raise ValueError(
                            "Required alternatives must cover the same declared condition obligations."
                        )
                if mandatory != by_clause.keys():
                    raise ValueError(
                        "Condition witnesses must match the mandatory clauses of required groups."
                    )
        return self


class Fragment(Interval):
    clause: Identifier


class ChunkMapping(Spec):
    document: DocumentRef
    span: Span
    fragments: list[Fragment] = Field(default_factory=list)


class ChunkManifest(Spec):
    version: Literal[1] = 1
    chunks: dict[Identifier, ChunkMapping]
