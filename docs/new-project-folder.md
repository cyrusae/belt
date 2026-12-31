# Using belt from a project folder

How to set up a folder for one study so that an agent started there can use belt at once.
The agent's own instructions come with the tools (the `guide` tool); this page is for the
person setting the folder up. It is for a belt that runs somewhere shared, such as a cluster;
belt on one computer does all of this in its `setup` command (docs/one-machine.md).

## Once per machine: a copy of belt that the tools run from

The tools run whatever code is in the folder they are started from. If that is the folder
you develop belt in, every study gets whichever branch happens to be checked out. Keep a
second copy that only ever holds `main`, and start the tools from there:

    git -C /path/to/belt worktree add --detach /path/to/belt-tools origin/main

Bring it up to date after production has been updated, not before, so the tools never
know a setting that the belt they talk to does not:

    git -C /path/to/belt-tools fetch -q && git -C /path/to/belt-tools checkout -q --detach origin/main

Below, `/path/to/belt-tools` is that copy.

## Once per project

1. **Create the project** where belt runs (the name is lower-case letters, digits, `-`):

       python -m belt.submit my-study --title "My study"

2. **Make a token for this project** and keep it in a file of its own. The token is shown
   once; send it straight to the file so it is never on screen:

       mkdir -p ~/.config/belt
       python -m belt.clients add my-study-agent --write --project my-study \
         | tail -1 > ~/.config/belt/my-study.token
       chmod 600 ~/.config/belt/my-study.token

   When belt runs in a cluster, put `kubectl -n <namespace> exec deploy/belt -c belt --`
   in front of each `python`.

3. **Add belt's tools to the folder.** In the project folder:

       claude mcp add belt -e BELT_TOKEN_FILE=$HOME/.config/belt/my-study.token \
         -- /path/to/belt-tools/scripts/mcp-through-kubectl.sh

   Claude Code keeps this for that folder only, so each project uses its own token and can
   see only its own project. Start a new session for the tools to appear. If belt has an
   address of its own, use `uv run --project /path/to/belt-tools python -m belt.mcp_server` with
   `BELT_URL` and `BELT_TOKEN` in place of the script.

4. **Put the note below in the folder's `CLAUDE.md`**, filled in.

## What to put in the folder's CLAUDE.md

    ## Sending requests to models: belt

    This study sends its model requests through belt, using the `belt` tools. Call the
    `guide` tool before your first lot; it is the whole manual.

    - belt project: `my-study`
    - Protocols registered so far: (none yet; add each as it is registered, with its label)
    - Money comes from: (which account or credit, for the plan's `funding_source`)
    - Prompts live in: `prompts/`. A lot's items are built from those files, never typed
      into a tool call from memory.
    - Record of what was sent: `belt-log.md`. After each plan, add its id, what it was
      for, the lot ids with their orders and models, the `seed_base`, and what I decided.
    - Naming: orders are `<what>-<model>`, item keys are (your scheme).
    - Never approve, and never ask me to approve in chat: approval is my tap on the card.

## What stays with the person

Approving, registering a protocol, registering a model server, recording a price, taking a
snapshot and publishing are all done by a person. The guide tells the agent to ask for
each by its exact command.
