"""Shared data for parsing, retrieval and evaluation."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, FiniteFloat, PositiveInt, StringConstraints, model_validator

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Section(BaseModel):
    """A heading and its own text, excluding the text of its children."""

    section_id: NonEmptyString
    title: NonEmptyString
    text: str = ""
    parent_id: NonEmptyString | None = None
    reference_ids: list[NonEmptyString] = Field(default_factory=list)


class Document(BaseModel):
    """Sections in reading order. References may point ahead in the document."""

    source: NonEmptyString
    sections: list[Section] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sections(self) -> Self:
        seen = set()
        for section in self.sections:
            if section.section_id in seen:
                raise ValueError(f"Duplicate section ID: {section.section_id}")
            if section.parent_id is not None and section.parent_id not in seen:
                raise ValueError(f"Parent must precede {section.section_id}: {section.parent_id}")
            seen.add(section.section_id)

        for section in self.sections:
            for target in section.reference_ids:
                if target not in seen:
                    raise ValueError(f"Unknown reference from {section.section_id}: {target}")
        return self


class Chunk(BaseModel):
    """Source token counts follow the order of sections in the chunk."""

    chunk_id: NonEmptyString
    text: str = Field(pattern=r"\S")
    section_tokens: dict[NonEmptyString, PositiveInt] = Field(min_length=1)

    @property
    def section_id(self) -> str:
        """Assign the chunk to the largest contributor, breaking ties by reading order."""
        return max(self.section_tokens, key=self.section_tokens.__getitem__)


class SearchResult(BaseModel):
    section_id: NonEmptyString
    score: FiniteFloat


class Question(BaseModel):
    id: NonEmptyString
    type: Literal["local", "hierarchical", "cross-reference"]
    question: NonEmptyString
    relevant_section_ids: list[NonEmptyString] = Field(min_length=1)
    source_section_id: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if len(set(self.relevant_section_ids)) != len(self.relevant_section_ids):
            raise ValueError("Relevant section IDs must be unique")
        if self.type == "local" and len(self.relevant_section_ids) != 1:
            raise ValueError("Local questions require one relevant section")
        if (self.type == "cross-reference") != (self.source_section_id is not None):
            raise ValueError("Only cross-reference questions require a source section")
        if self.source_section_id in self.relevant_section_ids:
            raise ValueError("The source section cannot count as a link destination")
        return self
