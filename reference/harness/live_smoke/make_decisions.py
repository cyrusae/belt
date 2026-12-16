"""Write live_smoke/decisions.jsonl (run 0) and decisions_rerun.jsonl (run 1, same inputs)."""

from harness import Batch, DecisionRequest

SENTENCE = "The cats is sleeping on the couch."
SCALE = {str(i): f"{i} on a -10 (completely ungrammatical) to 10 (perfectly grammatical) scale" for i in range(-10, 11)}


def make(run: int) -> Batch:
    state = {"sentence": SENTENCE}
    return Batch(
        name="live-decisions", model="typesafe/jev-1.14", provider="openrouter",
        provider_pin=["typesafe"],
        requests=[
            DecisionRequest(
                item_id="gram-noul", condition="noul", run=run, state=state,
                questions={"grammatical": {
                    "type": "noul",
                    "instructions": "Is the sentence grammatical English?",
                    "criteria": {"true": "Fully grammatical.", "false": "Contains a grammatical error."},
                }},
            ),
            DecisionRequest(
                item_id="gram-21", condition="choice21", run=run, state=state,
                questions={"grammaticality": {
                    "type": "choice",
                    "instructions": "Rate the grammaticality of the sentence.",
                    "criteria": SCALE,
                }},
            ),
        ],
    )


if __name__ == "__main__":
    make(0).to_file("decisions.jsonl")
    make(1).to_file("decisions_rerun.jsonl")
