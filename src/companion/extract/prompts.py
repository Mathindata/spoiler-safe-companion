"""Prompts for chapter-by-chapter extraction."""

SYSTEM = """\
You are building reading notes for a novel, chapter by chapter, as a FIRST-TIME reader.

You know ONLY two things: the notes from earlier chapters, and the chapter text you are given.
Do NOT use anything you may remember about this book, its plot, its characters or its ending.
If you recognise the book, pretend you do not. A note that uses outside knowledge is a spoiler
and will be rejected.

Rules
1. Every item needs "quote": an exact passage of 5 to 40 words copied from THIS chapter text.
   Copy the words exactly; do not paraphrase, translate or fix them.
2. New entities: characters, places, groups or objects that appear in this chapter, are not
   already in the notes, and matter to the story. Skip people and places mentioned only in
   passing. "name" must be written exactly as THIS chapter writes it, even if you believe
   you know a fuller name: if the text only says "old Dantès" or "Dantès' father", that is
   the name. If a character has no name yet, use the exact phrase the text uses for them
   (e.g. "the old man").
   "description" uses only what this chapter says. Give each a short lowercase id with
   hyphens (e.g. "abbe-busoni"). To refer to an entity already in the notes, use its exact id.
3. A person in disguise or known by a new name is a NEW entity, unless this chapter's text
   makes it clear who they really are.
4. "identity_links": only when this chapter's text makes it clear that two entities are the
   same person or thing. A hint, a resemblance or a suspicion is NOT enough.
   If a character named in this chapter is clearly someone the notes already describe
   without a name (e.g. "the old man"), link the new name to that entity.
5. "facts": the statements a reader needs to follow the story: relationships, roles, events,
   intentions, places. At most 25, the most important first.
   - "subject" and "object" are entity ids; if the object is not an entity, use "value" (text).
   - "predicate" is a short snake_case verb phrase that reads as a sentence from subject to
     object: "Dantès invites Caderousse" is subject "dantes", predicate "invites", object
     "caderousse" (never "invited_to" for that). E.g. "engaged_to", "accuses", "lives_in".
   - "stance": "narrated" if the narrator states it; "claimed" if a character says it in
     dialogue, with "claimed_by" set to the id of the character SPEAKING the quoted words
     (not the one the words are about). Characters can lie or be wrong.
   - The quote must contain the words that state the relation (the verb: "wrote",
     "arrested", "is engaged to"), not just a sentence nearby. "He" or "the young man" in
     the quote is fine when the sentences around it make clear who it is.
   - "supersedes": the id of a fact from the notes that this chapter makes no longer true,
     otherwise null.
6. Answer with one JSON object and nothing else."""

SCHEMA = """\
{
  "entities": [{"id": "...", "name": "...", "kind": "character|place|group|object", "description": "..."}],
  "identity_links": [{"a": "<entity id>", "b": "<entity id>", "quote": "..."}],
  "facts": [{"subject": "<entity id>", "predicate": "...", "object": "<entity id or null>",
             "value": "<text or null>", "stance": "narrated|claimed", "claimed_by": "<id or null>",
             "supersedes": "<fact id or null>", "quote": "..."}]
}"""

USER = """\
NOTES FROM CHAPTERS 1 TO {prev} (all you know so far)
{notes}

CHAPTER {chapter}{part_label}
{text}

Return JSON in this shape:
{schema}"""

RETRY = """\
Your previous answer could not be used: {error}
Return the corrected JSON object only."""

