# Notes

Plain-language explanations of concepts from the lab, kept separate from `README.md` (how
to run things) and `WALKTHROUGH.md` (why the code is the way it is).

## Byte-level BPE tokenisation — `tokeniser.py`, Stage 1 (`prepare.py`)

Think of it like building a shorthand alphabet for writing faster.

**Bytes = single letters.** You start with a basic alphabet of 256 symbols (every possible byte — covers any letter, digit, punctuation, emoji, any language). Like starting with just A, B, C, ... and being able to spell anything, one letter at a time, but slowly.

**A merge = inventing an abbreviation.** You notice "t-h-e" appears constantly, so you invent one symbol that means "the" and just use that instead of three letters. Next you notice " -t-h-e" (space + the) is also everywhere, so you make an abbreviation for that too. Each merge is one such abbreviation, invented because it was the most common pattern still left unabbreviated.

**Doing this repeatedly builds up bigger and bigger chunks:** letters → "th" → "the" → " the" → maybe eventually " there" or " named". You keep going, abbreviation after abbreviation, until you run out of budget.

**Vocabulary size = how many symbols you're allowed in total** — your 256 starting letters, plus every abbreviation you've invented, plus one symbol reserved to mean "end of story." `--vocab 4096` means: "you get 4096 symbols total, so go invent 3839 abbreviations, on top of the 256 letters and 1 end marker."

**A token = one symbol from that final alphabet**, used when writing the actual text. Instead of writing a story letter by letter, you write it using your abbreviations wherever they apply — "Once upon a time" might become just 3–4 symbols instead of 17 letters. That's why more merges = fewer symbols needed per word = "better compression."

So the whole pipeline is: start with plain letters → invent thousands of useful abbreviations by seeing what repeats most in real text → rewrite everything using those abbreviations → feed that shortened version to the model instead of raw letters (much less for it to process).
