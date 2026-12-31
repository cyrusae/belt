# {project}

## Sending requests to models: belt

This study sends its model requests through belt, using the `belt` tools. Call the `guide`
tool before the first lot. It is the whole manual.

- belt project: `{project}`
- Approvals happen on a page only the researcher can use. Never ask for the passphrase,
  never open that page, and do not run Docker commands: belt's own settings and database
  are not yours to change. If something there needs doing, say exactly what to type.
- Build items with a script in `scripts/`, write them to `lots/<name>.jsonl`, and submit
  with `submit_lot_file`. Never type prompts into a tool call from memory.
- Get answers with `export_lot` into `results/`. Analyse them with scripts too.
- After each plan, add an entry to `belt-log.md`. Read that file first in a new session.

## Keeping a pilot from changing shape unnoticed

A result can only be reported if what produced it held still. So:

1. **Say what the question is before sending anything.** Write it into the protocol's
   `spec`: the question, the conditions word for word, the models, how many samples of
   each item, how answers are scored, what would count against the idea, and which
   comparison is the main one.
2. **Any change to those is a new protocol**, with a new name (`-v2`) and one line in the
   log saying what changed and why. The approval card shows the difference from the last
   one. Change one thing at a time where possible.
3. **Labels mean something.** `scratch` is for seeing whether it runs at all. `pilot` is
   for finding out whether the design works. `main` is for the data that will be reported.
   Pilot answers are never added to the main ones.
4. **More than one sample.** At ordinary temperatures one answer per item is mostly luck.
   Use `sample_index` for repeats, and `lot_repeats` to see how much answers vary.
5. **Give every model the same settings**: `max_tokens`, temperature, thinking. Where a
   provider forbids it, write the difference in the log.
6. **Compare like with like.** If the conditions add an instruction, include one that adds
   an instruction of the same length about something harmless.

## If models score the answers

- Write the rubric before reading results. Try it on `pilot` answers, settle it, then use
  that one rubric and the same judge or judges for every model and condition. If the rubric
  must change later, score everything again.
- Scoring is a lot like any other: `kind` "coding", its own protocol and plan, and items
  built by a script from `results/`. Put the scored answer's `response_id` in the
  `item_key` (such as `r1482`) so a score can always be traced to its answer.
- Show the judge one answer at a time, without its condition or model.
- Use a judge from a different maker than the model it scores. Two judges are better.
- Have a person score a random sample without seeing the judges' scores, and report how
  often they agree.
