"""Core data model.

The one idea behind the whole project: every piece of knowledge carries its
*reveal chapter*, the first chapter where a first-time reader can know it.
A reader at chapter c may see exactly the items whose reveal chapter is <= c.

Design rules
------------
1. A name is its own entity until the book says otherwise.
   "Abbe Busoni" is a separate node. The fact that Busoni is really someone
   else is an IdentityLink with its own reveal chapter.
2. Reveal chapters come only from *verified* evidence: a quote that was found
   word for word in the chapter it claims to come from. Unverified evidence
   never makes anything visible. The system fails closed.
3. Facts record what the text says at that point. A later fact can supersede
   an earlier one (an engagement ends), and a fact can be a character's claim
   rather than the narrator's statement.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class ReaderState(BaseModel):
    """How far the reader has read, and in which book.

    `chapter` is the reader's position in reading order: section 1..N of the book (for a
    book with parts, "Part 2, Chapter 3" is one such section). `book` is the library key;
    None for single-book use (tests, the original one-book stores).
    """

    chapter: int = Field(ge=1)
    book: str | None = None
    # Reserved for paragraph-level progress; chunks already store positions.
    position: int | None = None


class Chunk(BaseModel):
    """A slice of one section (chapter). Never crosses a section boundary."""

    id: str
    chapter: int = Field(ge=1)  # section index in reading order
    book: str = ""  # library key; "" in the original one-book stores
    label: str = ""  # what the reader calls this section, e.g. "Part 2, Chapter 3"
    position: int = Field(ge=0)  # order inside its chapter
    char_start: int = Field(ge=0)  # offsets into the chapter text
    char_end: int
    text: str

    @property
    def reveal_chapter(self) -> int:
        return self.chapter


class EntityKind(str, Enum):
    CHARACTER = "character"
    PLACE = "place"
    GROUP = "group"
    OBJECT = "object"


class Evidence(BaseModel):
    """A quote that supports an item, and the chapter it should come from."""

    chapter: int = Field(ge=1)
    quote: str = Field(min_length=8)
    verified: bool = False  # set only by extract.verify, never by the LLM
    # Where the quote sits in its chapter's text; filled in by extract.verify.
    char_start: int | None = None
    char_end: int | None = None


def reveal_from(evidence: list[Evidence]) -> int | None:
    """Earliest chapter among verified evidence, or None if nothing is verified."""
    chapters = [e.chapter for e in evidence if e.verified]
    return min(chapters) if chapters else None


class Entity(BaseModel):
    """A name-bearing thing as the text presents it at first appearance."""

    id: str  # stable slug, e.g. "abbe-busoni"
    name: str
    kind: EntityKind
    first_chapter: int = Field(ge=1)
    description: str = ""  # only what is known at first_chapter

    @property
    def reveal_chapter(self) -> int:
        return self.first_chapter


class IdentityLink(BaseModel):
    """The book reveals that entities `a` and `b` are the same person or thing."""

    a: str
    b: str
    evidence: list[Evidence]

    @property
    def reveal_chapter(self) -> int | None:
        return reveal_from(self.evidence)


class Stance(str, Enum):
    NARRATED = "narrated"  # the narrator states it
    CLAIMED = "claimed"  # a character says it; may be false


class Fact(BaseModel):
    """One statement the text makes, as a subject-predicate-object triple."""

    id: str
    subject: str  # entity id
    predicate: str  # short snake_case verb phrase, e.g. "engaged_to"
    object: str | None = None  # entity id, when the object is an entity
    value: str | None = None  # free text, when it is not
    stance: Stance = Stance.NARRATED
    claimed_by: str | None = None  # entity id of the speaker, for claims
    supersedes: str | None = None  # id of an earlier fact this one replaces
    evidence: list[Evidence]

    @model_validator(mode="after")
    def _check(self) -> Fact:
        if self.object is None and self.value is None:
            raise ValueError("a fact needs an object entity or a value")
        if self.stance is Stance.CLAIMED and not self.claimed_by:
            raise ValueError("a claimed fact needs claimed_by")
        return self

    @property
    def reveal_chapter(self) -> int | None:
        return reveal_from(self.evidence)
