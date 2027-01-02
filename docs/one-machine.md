# belt on your own computer

For a researcher who wants to send a lot of requests to language models, keep every
question and answer, and never spend more than they agreed to. You do not need a server,
a chat bot or any programming. An AI agent (these steps use Claude Code) writes the
requests and reads the results. You decide what gets sent.

It takes about half an hour the first time, most of it installing Docker.

## What you will have

- **belt**, running quietly on your computer. It holds your provider key, sends the
  requests, stops at the limits you approved, and stores everything.
- **A page at <http://localhost:8642>** where each piece of work waits for your yes. You
  type a passphrase to approve. Your agent does not know it.
- **A study folder** where your agent works.

## Before you start

1. **Docker Desktop**, from <https://www.docker.com/products/docker-desktop/>. On Windows
   it may ask to turn on WSL and restart. Open it once and leave it running.
2. **Claude Code**. On Windows, in PowerShell: `irm https://claude.ai/install.ps1 | iex`.
   On a Mac or Linux: `curl -fsSL https://claude.ai/install.sh | bash`.
3. **An OpenRouter key made only for belt.** On <https://openrouter.ai/settings/keys>,
   create one and **give it a credit limit**, such as $10. That limit is kept by
   OpenRouter, so it holds whatever happens on your computer. One OpenRouter key reaches
   models from nearly every maker, Claude and Gemini included.
4. **Git**, from <https://git-scm.com/downloads>. Or skip it: on belt's GitHub page, use
   Code, then Download ZIP, and unzip it.

## Set it up

The commands are the same in PowerShell, on a Mac and on Linux, except where two are shown.

1. **Get belt**, somewhere other than your study:

       git clone https://github.com/cyrusae/belt.git
       cd belt

2. **Make your study's folder**, if it does not exist. Keep it outside belt's folder.

3. **Fill in the settings.** Copy the example, then open `.env` in a text editor:

       copy local.env.example .env      # Windows
       cp local.env.example .env        # Mac, Linux

   Set `BELT_STUDY` to your study's folder (on Windows with forward slashes:
   `C:/Users/you/my-study`) and paste your key after `OPENROUTER_API_KEY=`. Save. This
   file now holds a key that spends money: do not share it, and do not show it to an agent.

4. **Start belt.** The first time takes a few minutes:

       docker compose up -d --build

5. **Set yourself up as the owner:**

       docker compose exec belt python -m belt.local setup

   It asks for your name, a passphrase and a short name for the study. Nothing shows while
   you type the passphrase; that is normal. At the end it lists what is in order. Every
   line should say `ok`.

6. **Open <http://localhost:8642>** and keep the tab. "Nothing is waiting" is right. The
   page looks for new requests by itself, and the tab's name then shows how many there are.

7. **Start your agent in the study folder:** open a terminal there and type `claude`. It
   asks whether you trust the folder and whether to use the `belt` tools. Say yes to both.

## Your first ten requests

Tell the agent something like:

> Use belt to ask one free OpenRouter model the same question ten times, as a scratch
> test. Tell me when something needs my approval.

Two things will appear on the page, one after the other:

1. **A protocol to register**: what is being asked and how. `scratch` means "just trying".
2. **A plan**: which model, how many requests, and the most it can cost. Open "the first
   request, word for word" and read it. This is the moment to notice that something is
   wrong, because nothing has been sent yet.

Type your passphrase and press the button for each. Then ask the agent what came back.

## Reading a plan

| On the page | What it means |
| --- | --- |
| Ceiling | The most this plan can cost. belt stops before it. |
| Worst case | What it would cost if every answer ran to its limit. |
| Expected | A more likely figure. |
| A dashed box | Written by the agent. belt has not checked a word of it. |
| A name on a grey tint | Exactly what was typed there, however it reads. |
| Items by condition | How many requests each arm of the experiment gets. They should match. |
| Changes since … | On a protocol: what differs from the last one you registered. |

If it is not what you meant, press Deny and tell the agent why. Leaving it alone also means
no: nothing is sent without a yes, and a request lapses after a day.

## Stopping

Open the page and press "What is running, and how to stop it". Stopping never needs the
passphrase. Closing Docker Desktop also stops everything; requests already sent may still
be charged, and belt counts them.

## Every day

- belt starts with Docker Desktop. If the page does not open, start Docker Desktop.
- To see that all is well, in belt's folder: `docker compose exec belt python -m belt.local check`
- If your computer sleeps in the middle of a run, nothing is lost. Ask the agent to run the
  lot again: only what has no answer is sent.

## Where your data is

- **The record** is in a Docker volume. `docker compose down` keeps it. **`docker compose
  down -v` deletes it**, and so does resetting Docker Desktop.
- **A backup** you can make at any time, into `backups` in belt's own folder:

      docker compose exec db pg_dump -U belt -Fc -f /backups/belt.dump belt

  Copy that file somewhere else now and then, but not into the study folder: it holds
  everything, your scrambled passphrase included. To put it back into a new, empty belt:

      docker compose stop belt
      docker compose exec db pg_restore -U belt -d belt --clean --if-exists /backups/belt.dump
      docker compose start belt

- **A readable copy** of the study is written once a day to `snapshots` in your study
  folder: one SQLite file with every question and answer. It is for reading and sharing,
  not for restoring.
- **Check before you publish.** Some datasets forbid passing on their text, and models
  asked to play a part will say untrue things about real people. The study folder's
  `.gitignore` keeps `lots`, `results` and `snapshots` out of git for that reason.

## Getting a newer belt

    git pull
    docker compose up -d --build

Your data stays, and is brought up to date if its layout changed. Make a backup first.

## What protects you, and what does not

- An agent using belt's tools **cannot approve anything**. The page wants the passphrase
  every time, and locks for longer and longer after five wrong tries.
- An agent that can run any command on your computer **could go around belt**: read the key
  from `.env`, or change belt's database. The study folder's settings tell Claude Code not
  to run Docker or read `.env`, which stops accidents and ordinary curiosity. Claude Code's
  makers say such rules are not a security boundary. So: start the agent in the study
  folder and not in belt's, say no if it asks to run `docker`, and rely on **the limit you
  set on the key** as the real last line.
- Do not save the passphrase in your browser if an agent can use that browser.
- The page can be reached only from your own computer.

## When something is wrong

| What you see | What to do |
| --- | --- |
| `Set BELT_STUDY in .env` | The settings file is missing or that line is empty (step 3). |
| `port is already allocated` | Put `BELT_PORT=8643` in `.env`, run `docker compose up -d`, then `setup` again. |
| `cannot write to the study folder` | Docker Desktop, Settings, Resources, File sharing: allow that folder. On Linux: `sudo chown -R 1000 <folder>`. |
| `no provider key` | Put the key in `.env`, then `docker compose up -d`. |
| The agent has no `belt` tools | Start `claude` inside the study folder. Type `/mcp` to see whether belt is connected. |
| The agent must ask before every belt tool | The folder was not trusted. Close Claude Code, start `claude` there again and accept the folder. Allowing belt's tools is safe: none of them can approve. |
| Forgotten passphrase, or a locked page | `docker compose exec belt python -m belt.local passphrase` |
| Anything else | `docker compose logs belt --tail 50` shows what belt says. |
