"""Measure what the constraint buys: validity, correctness, retries and speed, with and without it.

    python3 evaluate.py

Three models (after 100, 300 and all training steps) answer the same sentences at four temperatures, on people whose
names were in training and on people whose names were not. Writes results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch

from constrained import guide as guiding
from constrained import records, regex, schema
from constrained.model import load
from constrained.tokenizer import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = ("early-100", "early-300", "trained")
TEMPERATURES = (0.0, 0.7, 1.0, 1.3)
LIMIT = 80
FIELDS = tuple(records.SCHEMA["properties"])


def prompt(tokenizer, said):
    """What the model reads: the end marker that closes the previous record, the sentence, a new line."""
    return [tokenizer.end] + tokenizer.encode(said + "\n")


def judge(text, facts, finished=True):
    """(valid, correct, which fields are right): does the text have the schema's shape, and is it the right record?
    An answer that is not valid has no field right."""
    valid = finished and schema.conforms(text, records.SCHEMA)
    written = json.loads(text) if valid else {}
    right = [valid and written[field] == facts[field] for field in FIELDS]
    return valid, all(right), right


def answer(model, tokenizer, said, guide, temperature, generator):
    """One answer: (text, finished, tokens written, seconds, seconds spent masking)."""
    begin = time.perf_counter()
    out, finished, masking = guiding.generate(model, prompt(tokenizer, said), tokenizer.end, guide, LIMIT, temperature, generator)
    return tokenizer.decode(out), finished, len(out), time.perf_counter() - begin, masking


def run(model, tokenizer, people, guide, temperature, seed=0):
    """Every person once. Returns shares valid and correct, the share of answers with each field right, tokens a
    second, and the share of time spent masking."""
    generator = torch.Generator().manual_seed(seed)
    valid = correct = tokens = 0
    fields = [0] * len(FIELDS)
    seconds = masking = 0.0
    for said, facts in people:
        text, finished, count, took, masked = answer(model, tokenizer, said, guide, temperature, generator)
        ok, right, each = judge(text, facts, finished)
        valid, correct, tokens, seconds, masking = valid + ok, correct + right, tokens + count, seconds + took, masking + masked
        fields = [total + one for total, one in zip(fields, each)]
    return {"valid": valid / len(people), "correct": correct / len(people), "fields": {name: total / len(people) for name, total in zip(FIELDS, fields)},
            "tokens_per_second": tokens / seconds, "share_of_time_masking": masking / seconds, "tokens_per_answer": tokens / len(people)}


def retrying(model, tokenizer, people, temperature, tries=10, seed=0):
    """Without the constraint, ask again until the answer is valid, up to `tries` times."""
    generator = torch.Generator().manual_seed(seed)
    asked = tokens = correct = failed = 0
    for said, facts in people:
        for attempt in range(tries):
            text, finished, count, _, _ = answer(model, tokenizer, said, None, temperature, generator)
            asked, tokens = asked + 1, tokens + count
            ok, right, _ = judge(text, facts, finished)
            if ok:
                correct += right
                break
        else:
            failed += 1
    return {"tries_per_answer": asked / len(people), "tokens_per_answer": tokens / len(people), "still_invalid": failed / len(people), "correct": correct / len(people)}


def unseen_answers(model, tokenizer, people, guide, shown=3):
    """What a model writes, greedily and constrained, for people whose names, cities and pastimes it never saw: a few
    answers, and how often what it writes instead comes from the lists it was trained on."""
    generator = torch.Generator().manual_seed(0)
    answers = [json.loads(answer(model, tokenizer, said, guide, 0.0, generator)[0]) for said, _ in people]

    def share(test):
        return sum(test(a) for a in answers) / len(answers)
    return {"examples": [{"sentence": said, "answer": records.written(a)} for (said, _), a in zip(people[:shown], answers)],
            "name_from_training": share(lambda a: a["name"] in records.SEEN["names"]),
            "city_from_training": share(lambda a: a["city"] in records.SEEN["cities"]),
            "every_pastime_from_training": share(lambda a: all(liked in records.SEEN["pastimes"] for liked in a["likes"]))}


def toy(prefix):
    """A two-letter model for showing what masking does to a distribution: after "a" it nearly always writes "b"."""
    if prefix == "":
        return {"a": 0.5, "b": 0.5}
    if prefix == "a":
        return {"a": 0.1, "b": 0.9}
    if prefix == "b":
        return {"a": 0.5, "b": 0.5}
    return {None: 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=500, help="sentences in each test set")
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = Tokenizer.load(ROOT / "weights/tokenizer.json")
    begin = time.perf_counter()
    dfa = regex.compile(schema.to_pattern(records.SCHEMA))
    compiled = time.perf_counter() - begin
    guide = guiding.Guide(dfa, tokenizer.pieces + [b""], tokenizer.end)
    sets = {"names seen in training": records.test_set(arguments.people, seed=7), "names never seen": records.test_set(arguments.people, seed=8, lists=records.UNSEEN)}
    results = {"people_per_set": arguments.people, "limit": LIMIT, "pattern_characters": len(schema.to_pattern(records.SCHEMA)),
               "automaton": {"states": len(dfa.moves), "seconds_to_compile": compiled, "seconds_to_index_tokens": guide.seconds, "vocabulary": tokenizer.size,
                             "allowed_token_entries": sum(len(row) for row in guide.table), "fewest_tokens_for_a_record": guide.to_finish[0]},
               "runs": [], "retrying": []}
    for name in MODELS:
        model, stored = load(ROOT / f"weights/{name}.pt")
        for which, people in sets.items():
            for temperature in TEMPERATURES:
                for label, g in (("free", None), ("constrained", guide)):
                    row = {"model": name, "steps": stored["steps"], "people": which, "temperature": temperature, "decoding": label,
                           **run(model, tokenizer, people, g, temperature)}
                    results["runs"].append(row)
                    print(f"{name:10s} {which:22s} T={temperature:<3} {label:11s} valid {100 * row['valid']:5.1f}%  correct {100 * row['correct']:5.1f}%  "
                          f"fields {' '.join(f'{100 * share:3.0f}' for share in row['fields'].values())}  "
                          f"{row['tokens_per_second']:.0f} tokens/s  masking {100 * row['share_of_time_masking']:.1f}% of the time", flush=True)
        row = {"model": name, "temperature": 1.0, **retrying(model, tokenizer, sets["names seen in training"], 1.0)}
        results["retrying"].append(row)
        print(f"{name:10s} asking again at T=1: {row['tries_per_answer']:.2f} tries, {row['tokens_per_answer']:.0f} tokens an answer, "
              f"{100 * row['still_invalid']:.1f}% still invalid after 10, correct {100 * row['correct']:.1f}%", flush=True)
    results["unseen_answers"] = unseen_answers(load(ROOT / "weights/trained.pt")[0], tokenizer, sets["names never seen"], guide)
    print("names never seen:", json.dumps(results["unseen_answers"]))
    conditioned, forced, difference = guiding.masking_against_conditioning(toy, regex.compile("aa|ba|bb"), "ab", 2)
    results["masking_is_not_conditioning"] = {"pattern": "aa|ba|bb", "asking_again": conditioned, "masking": forced, "share_of_probability_moved": difference}
    print("toy:", json.dumps(results["masking_is_not_conditioning"]))
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
