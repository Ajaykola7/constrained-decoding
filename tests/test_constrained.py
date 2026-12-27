import json
import random
import re
import unittest

import numpy as np
import torch

import evaluate
import train
from constrained import guide, records, regex, schema
from constrained.model import GPT, Config
from constrained.tokenizer import END, Tokenizer

PATTERNS = [r"abc", r"a|b|cd", r"(ab)*c", r"a+b?c*", r"[a-c]{2,4}", r"[^a-y]{1,3}", r"\d{3}-\d{2}", r"(yes|no|maybe)( (yes|no)){0,2}", r"x{0}y{2,}",
            r".a.", r"[A-Z][a-z]{1,9}", r'"[^"\\]{0,5}"', r"-?(0|[1-9][0-9]{0,2})", r"(a|ab)(c|bcd)", r"\w+\s\w+", r"[a\-z]+", r"a{2}|b{3}",
            r"()a", r"(a*)*b", r"\[(\d(, \d){0,2})?\]", r"\{\"k\": (true|false)\}"]


def tokenizer(people=1500):
    return Tokenizer.train(records.text(people, seed=1), 400)


def random_model(tok, seed=0):
    torch.manual_seed(seed)
    return GPT(Config(vocab=tok.size, width=32, layers=1, heads=4, context=128, hidden=48)).eval()


class Regex(unittest.TestCase):
    def test_agrees_with_pythons_regex_on_random_texts(self):
        rng = random.Random(0)
        for pattern in PATTERNS:
            ours, unmerged, theirs = regex.compile(pattern), regex.compile(pattern, minimise=False), re.compile(pattern)
            letters = sorted({c for c in pattern if c.isalnum() or c in ' -"[]{},:'} | set('abz019 -"x'))
            for _ in range(1500):
                text = "".join(rng.choice(letters) for _ in range(rng.randint(0, 8)))
                wanted = theirs.fullmatch(text) is not None
                self.assertEqual(ours.matches(text), wanted, (pattern, text))
                self.assertEqual(unmerged.matches(text), wanted, (pattern, text))
            self.assertLessEqual(len(ours.moves), len(unmerged.moves))

    def test_merging_removes_duplicate_states(self):
        self.assertEqual(len(regex.compile("a|b|cd", minimise=False).moves), 5)
        self.assertEqual(len(regex.compile("a|b|cd").moves), 3)
        self.assertEqual(len(regex.compile("(a|b)*").moves), 1)

    def test_every_state_can_still_finish(self):
        for pattern in PATTERNS:
            dfa = regex.compile(pattern)
            self.assertTrue(all(d is not None for d in dfa.to_accept), pattern)
            self.assertEqual(sorted(s for s, d in enumerate(dfa.to_accept) if d == 0), sorted(dfa.accepting))
        dfa = regex.compile(r"\d{3}-\d{2}")
        self.assertEqual(dfa.to_accept[0], 6)                                # the shortest match has six characters
        self.assertEqual(dfa.to_accept[dfa.walk(0, b"12")], 4)
        self.assertIsNone(dfa.walk(0, b"1a"))                                # nothing can follow that would still match

    def test_bad_patterns_are_refused(self):
        for bad in ("a{3,2}", "(ab", "a)", "*a", "[z-a]", "a{x}", "caf\u00e9", "a[^ -~]", "a\\"):
            with self.assertRaises(ValueError, msg=bad):
                regex.compile(bad)

    def test_classes_and_escapes(self):
        self.assertTrue(regex.compile(r"[\d\-x]+").matches("4-x2"))
        self.assertTrue(regex.compile(r"\.\*\(").matches(".*("))
        self.assertFalse(regex.compile(r".").matches("\n"))
        self.assertTrue(regex.compile(r"[^\d]").matches("a") and not regex.compile(r"[^\d]").matches("5"))
        self.assertTrue(regex.compile(r"a\sb").matches("a\tb"))


class Schema(unittest.TestCase):
    def test_the_pattern_accepts_exactly_what_the_schema_allows(self):
        dfa = regex.compile(schema.to_pattern(records.SCHEMA))
        rng = random.Random(0)
        for lists in (records.SEEN, records.UNSEEN):
            for _ in range(300):
                text = records.written(records.record(rng, lists))
                self.assertTrue(dfa.matches(text), text)
                self.assertTrue(schema.conforms(text, records.SCHEMA), text)
        good = records.written({"name": "Mia", "age": 7, "kind": "girl", "city": "Lisbon", "likes": ["cats"]})
        broken = [good[:-1], good.replace('"age": 7', '"age": "7"'), good.replace("girl", "child"), good.replace('["cats"]', "[]"),
                  good.replace('["cats"]', '["a", "b", "c", "d"]'.replace("a", "aa").replace("b", "bb").replace("c", "cc").replace("d", "dd")),
                  good.replace(", ", ","), good.replace("Mia", "mia"), good.replace('"age": 7', '"age": 07'), good.replace('"name"', '"Name"'), good + " "]
        for text in broken:
            self.assertFalse(dfa.matches(text), text)
            self.assertFalse(schema.conforms(text, records.SCHEMA), text)

    def test_each_kind_of_schema(self):
        cases = [({"type": "boolean"}, ["true", "false"], ["True", "1"]), ({"type": "null"}, ["null"], ["None"]),
                 ({"type": "integer", "minimum": 0, "maximum": 999}, ["0", "7", "999"], ["-1", "1000", "07", "1.5"]),
                 ({"type": "integer"}, ["-12", "0"], ["--1", "+1"]), ({"type": "number"}, ["3.25", "-0.5", "10"], [".5", "1.", "1e3"]),
                 ({"type": "string", "maxLength": 3}, ['""', '"abc"'], ['"abcd"', '"a"b"', "abc"]), ({"enum": ["a b", 3, True]}, ['"a b"', "3", "true"], ['"ab"', "4"]),
                 ({"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": 2}, ["[]", "[1]", "[1, 22]"], ["[1,2]", "[1, 2, 3]", "[1, ]"]),
                 ({"type": "object", "properties": {"a": {"type": "boolean"}, "b": {"type": "array", "items": {"type": "null"}, "minItems": 1, "maxItems": 2}}},
                  ['{"a": true, "b": [null]}', '{"a": false, "b": [null, null]}'], ['{"b": [null], "a": true}', '{"a": true}', '{"a": true, "b": []}'])]
        for kind, good, bad in cases:
            dfa = regex.compile(schema.to_pattern(kind))
            for text in good:
                self.assertTrue(dfa.matches(text), (kind, text))
                self.assertEqual(json.dumps(json.loads(text)), text)
            for text in bad:
                self.assertFalse(dfa.matches(text), (kind, text))

    def test_what_is_not_supported_is_refused(self):
        for bad in ({"type": "object", "properties": {"a": {"type": "null"}}, "required": []}, {"type": "array", "items": {"type": "null"}, "maxItems": 0}, {"type": "date"}):
            with self.assertRaises(ValueError):
                schema.to_pattern(bad)

    def test_literal_text_is_escaped(self):
        self.assertTrue(regex.compile(schema.literal("a.b*(c)|[d]{2}?+^$\\")).matches("a.b*(c)|[d]{2}?+^$\\"))


class Guiding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        cls.pieces = cls.tok.pieces + [b""]
        cls.dfa = regex.compile(schema.to_pattern(records.SCHEMA))
        cls.guide = guide.Guide(cls.dfa, cls.pieces, cls.tok.end)
        cls.model = random_model(cls.tok)

    def test_the_table_holds_exactly_the_tokens_that_can_be_read(self):
        for state in (0, 5, len(self.dfa.moves) // 2, len(self.dfa.moves) - 1):
            for token, piece in enumerate(self.pieces):
                after = self.dfa.walk(state, piece) if piece and token != self.tok.end else None
                self.assertEqual(self.guide.table[state].get(token), after)
        self.assertTrue(any(len(self.pieces[t]) > 1 for row in self.guide.table for t in row))       # tokens of several bytes are used
        self.assertFalse(self.guide.may_end(0))
        self.assertTrue(all(self.guide.mask(s)[self.tok.end].item() == (s in self.dfa.accepting) for s in range(len(self.dfa.moves))))

    def test_tokens_needed_to_finish(self):
        self.assertTrue(self.guide.reachable())
        for state, left in enumerate(self.guide.to_finish):
            if state in self.dfa.accepting:
                self.assertEqual(left, 0)
            else:
                self.assertEqual(left, 1 + min(self.guide.to_finish[s] for s in self.guide.table[state].values()))
        letters_only = guide.Guide(regex.compile("[0-9]+"), [b"a", b"b", b""], 2)
        self.assertFalse(letters_only.reachable())                           # no token can write a digit
        with self.assertRaises(ValueError):
            guide.generate(self.model, [0], 2, letters_only, limit=5)

    def test_a_model_that_knows_nothing_still_writes_valid_records(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(25):
            out, finished, _ = guide.generate(self.model, [self.tok.end], self.tok.end, self.guide, limit=75, temperature=1.5, generator=g)
            text = self.tok.decode(out)
            self.assertTrue(finished and schema.conforms(text, records.SCHEMA), text)
        free, finished, _ = guide.generate(self.model, [self.tok.end], self.tok.end, None, limit=40, temperature=1.5, generator=g)
        self.assertFalse(schema.conforms(self.tok.decode(free), records.SCHEMA))

    def test_a_tight_limit_is_always_met(self):
        shortest = self.guide.to_finish[0]
        g = torch.Generator().manual_seed(1)
        for limit in (shortest + 1, shortest + 2, shortest + 6):
            for _ in range(8):
                out, finished, _ = guide.generate(self.model, [self.tok.end], self.tok.end, self.guide, limit=limit, temperature=1.5, generator=g)
                self.assertTrue(finished and len(out) < limit)
                self.assertTrue(schema.conforms(self.tok.decode(out), records.SCHEMA))
        with self.assertRaises(ValueError):
            guide.generate(self.model, [self.tok.end], self.tok.end, self.guide, limit=shortest)

    def test_guiding_changes_nothing_when_the_model_is_already_right(self):
        """A stub model that always wants to write one fixed valid record: with and without the guide, the same."""
        wanted = self.tok.encode(records.written({"name": "Mia", "age": 7, "kind": "girl", "city": "Lisbon", "likes": ["cats", "chess"]})) + [self.tok.end]

        class Stub:
            config = Config(vocab=self.tok.size, context=128)

            def __call__(self, x):
                logits = torch.zeros(1, x.shape[1], self.config.vocab)
                logits[0, -1, wanted[x.shape[1] - 1]] = 10.0
                return logits, None
        free = guide.generate(Stub(), [self.tok.end], self.tok.end, None, limit=80)
        guided = guide.generate(Stub(), [self.tok.end], self.tok.end, self.guide, limit=80)
        self.assertEqual(free[:2], (wanted[:-1], True))
        self.assertEqual(guided[:2], free[:2])

    def test_choosing(self):
        logits = torch.tensor([0.0, 3.0, -float("inf")])
        self.assertEqual(guide.choose(logits, 0), 1)
        g = torch.Generator().manual_seed(0)
        drawn = [guide.choose(logits, 1.0, g) for _ in range(300)]
        self.assertNotIn(2, drawn)                                           # a forbidden token is never drawn
        self.assertTrue(0 in drawn and 1 in drawn)


class Distortion(unittest.TestCase):
    """Masking is not the same as asking the model again until it is valid."""

    def step(self, prefix):                                                  # a toy model over a and b
        if prefix == "":
            return {"a": 0.5, "b": 0.5}
        if prefix == "a":
            return {"a": 0.1, "b": 0.9}                                      # after a, it nearly always wants b
        if prefix == "b":
            return {"a": 0.5, "b": 0.5}
        return {None: 1.0}

    def test_the_toy_model_adds_up(self):
        free = guide.texts(self.step, "ab", 2)
        self.assertEqual(set(free), {"aa", "ab", "ba", "bb"})
        self.assertAlmostEqual(sum(free.values()), 1.0)
        self.assertAlmostEqual(free["ab"], 0.45)

    def test_masking_shifts_probability(self):
        dfa = regex.compile("aa|ba|bb")                                      # the pattern forbids "ab"
        conditioned, forced, difference = guide.masking_against_conditioning(self.step, dfa, "ab", 2)
        self.assertAlmostEqual(conditioned["aa"], 0.05 / 0.55)               # throwing invalid texts away: "aa" stays rare
        self.assertAlmostEqual(forced["aa"], 0.5)                            # masking: after "a" the only way on is "a"
        self.assertAlmostEqual(sum(forced.values()), 1.0)
        self.assertAlmostEqual(difference, 0.5 - 0.05 / 0.55)
        same = guide.masking_against_conditioning(self.step, regex.compile("(a|b)(a|b)"), "ab", 2)[2]
        self.assertAlmostEqual(same, 0.0)                                    # a pattern that forbids nothing changes nothing


class Records(unittest.TestCase):
    def test_sentences_carry_every_fact(self):
        rng = random.Random(0)
        for _ in range(300):
            said, facts = records.example(rng)
            self.assertIn(facts["name"], said)
            self.assertIn(str(facts["age"]), said)
            self.assertIn(facts["city"], said)
            self.assertTrue(all(like in said.lower() for like in facts["likes"]))
            self.assertEqual(facts["kind"] in ("girl", "boy"), facts["age"] < 18)
            self.assertEqual(json.loads(records.written(facts)), facts)

    def test_held_out_names_never_appear_in_training_text(self):
        text = records.text(3000, seed=0)
        self.assertEqual(text.count(END), 3000)
        for key in ("names", "cities", "pastimes"):
            self.assertFalse(set(records.SEEN[key]) & set(records.UNSEEN[key]))
            self.assertTrue(all(item not in text for item in records.UNSEEN[key]), key)
        self.assertEqual(records.text(50, seed=3), records.text(50, seed=3))
        self.assertEqual(records.listed(["a"]), "a")
        self.assertEqual(records.listed(["a", "b", "c"]), "a, b and c")

    def test_training_rows_are_whole_examples_and_only_records_count(self):
        tok = tokenizer(300)
        tokens, counted = train.rows(tok, 6, seed=0)
        self.assertEqual(tokens.shape, counted.shape)
        for row, mask in zip(tokens, counted):
            said, _, rest = tok.decode(row[1:].tolist()).partition("\n")
            written = rest.split(END)[0]
            self.assertEqual(row[0], tok.end)                                # a row starts as a prompt will
            self.assertTrue(schema.conforms(written, records.SCHEMA))
            self.assertTrue(all(str(v) in said for v in (json.loads(written)["name"], json.loads(written)["age"])))   # sentence and record match
            self.assertEqual(tok.decode(row[mask].tolist()), written + END)  # the loss counts the record and its end marker, nothing else
        x, y, weight = train.batch(tokens, counted, np.array([0, 3]), "cpu")
        torch.testing.assert_close(x[:, 1:], y[:, :-1])
        self.assertEqual(weight[0].tolist(), counted[0, 1:].astype(float).tolist())
        model = random_model(tok)
        with torch.no_grad():
            each = torch.nn.functional.cross_entropy(model(x)[0].reshape(-1, tok.size), y.reshape(-1), reduction="none")
            self.assertAlmostEqual(train.record_loss(model, x, y, weight).item(), (each * weight.reshape(-1)).sum().item() / weight.sum().item(), places=5)

    def test_judging_an_answer(self):
        rng = random.Random(3)
        facts = records.record(rng)
        right = records.written(facts)
        self.assertEqual(evaluate.judge(right, facts), (True, True, [True] * 5))
        other = dict(facts, name="Zed" if facts["name"] != "Zed" else "Yan", age=facts["age"] % 99 + 1)
        self.assertEqual(evaluate.judge(records.written(other), facts), (True, False, [False, False, True, True, True]))   # valid, two fields wrong
        self.assertEqual(evaluate.judge(right[:-1], facts), (False, False, [False] * 5))                                     # not valid: nothing counts
        self.assertEqual(evaluate.judge(right, facts, finished=False), (False, False, [False] * 5))                          # cut off by the length limit
        self.assertEqual(evaluate.FIELDS, ("name", "age", "kind", "city", "likes"))

    def test_tokenizer_round_trip(self):
        tok = tokenizer(300)
        text = records.text(5, seed=9)
        self.assertEqual(tok.decode(tok.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
