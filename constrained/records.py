"""The task the model is trained on: read a sentence about a person and write the facts as a JSON record.

    Mia is a 7 year old girl from Lisbon who likes cats and painting.
    {"name": "Mia", "age": 7, "kind": "girl", "city": "Lisbon", "likes": ["cats", "painting"]}

Everything is made here, from lists of names, cities and pastimes and a handful of sentence patterns, so nothing has
to be downloaded and the right answer to every sentence is known. Part of each list is kept out of training, to test
the model on names it has never seen.
"""

from __future__ import annotations

import json
import random

from .tokenizer import END

NAMES = """Mia Leo Ava Noah Zoe Liam Emma Owen Lily Ethan Chloe Lucas Grace Henry Ella Jack Ruby Oscar Nora Felix Ivy Hugo Maya Finn Alice
Theo Clara Jonas Sara Peter Laura David Marta Simon Julia Karl Irene Tomas Elena Victor Diana Pablo Rosa Martin Nina Erik Olga Samir Leila
Omar Amira Ravi Priya Arjun Anika Kenji Yuki Hiro Mei Chen Lin Tariq Salma Kofi Ama Kwame Zola Diego Lucia Mateo Camila Bruno Carla Andre
Bianca Marco Paola Stefan Ingrid Lars Astrid Niels Freya Pavel Darya Milan Petra Anton Vera Gustav Hanna Ruben Tessa Jasper Mila Casper
Lotte Emil Selma Viktor Agnes Edgar Mabel Cyrus Dalia Idris Farah Nico Elsa""".split()
CITIES = """Lisbon Paris Oslo Rome Cairo Lima Tokyo Delhi Vienna Prague Dublin Athens Berlin Madrid Warsaw Helsinki Nairobi Accra Quito Bogota
Havana Seoul Hanoi Manila Jakarta Dhaka Tunis Rabat Dakar Lagos Zagreb Riga Tallinn Vilnius Bern Geneva Lyon Porto Seville Naples Turin
Krakow Split Bergen Malmo Tampere Cork Leeds Perth Darwin""".split() + ["New Delhi", "Cape Town", "San Juan", "Santa Fe", "Las Palmas", "Abu Dhabi"]
PASTIMES = """cats dogs painting chess reading swimming football singing dancing cooking baking hiking fishing cycling sailing skating drawing
knitting sewing climbing running rowing gardening birds trains maps stars puzzles poetry stories music drums pottery camping surfing skiing
tennis judo yoga coding robots kites boats horses rabbits""".split() + ["old films", "board games", "wild flowers", "card tricks", "paper planes", "long walks"]
KINDS = ("girl", "boy", "woman", "man")
PATTERNS = (
    "{name} is a {age} year old {kind} from {city} who likes {likes}.",
    "Meet {name}, {age}, a {kind} living in {city}. {name} enjoys {likes}.",
    "From {city}: {name} ({kind}, {age}) loves {likes}.",
    "{name}, a {kind} of {age} from {city}, is fond of {likes}.",
    "In {city} lives {name}, a {age} year old {kind} who is keen on {likes}.",
    "{likes}: that is what {name}, a {kind} aged {age} from {city}, likes.",
)
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": "[A-Z][a-z]{1,9}"},
        "age": {"type": "integer", "minimum": 1, "maximum": 99},
        "kind": {"enum": list(KINDS)},
        "city": {"type": "string", "pattern": "[A-Z][a-z]{1,9}( [A-Z][a-z]{1,9})?"},
        "likes": {"type": "array", "items": {"type": "string", "pattern": "[a-z]{2,10}( [a-z]{2,10})?"}, "minItems": 1, "maxItems": 3},
    },
}


def split(items, seed=0, held_out=0.2):
    """(seen in training, kept out): the same split every time."""
    items = sorted(items)
    random.Random(seed).shuffle(items)
    cut = int(len(items) * held_out)
    return items[cut:], items[:cut]


SEEN = {"names": split(NAMES)[0], "cities": split(CITIES)[0], "pastimes": split(PASTIMES)[0]}
UNSEEN = {"names": split(NAMES)[1], "cities": split(CITIES)[1], "pastimes": split(PASTIMES)[1]}


def listed(items):
    """ "cats", "cats and dogs", "cats, dogs and chess" """
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def record(rng, lists=SEEN):
    age = rng.randint(3, 90)
    kind = rng.choice(KINDS[:2] if age < 18 else KINDS[2:])
    return {"name": rng.choice(lists["names"]), "age": age, "kind": kind, "city": rng.choice(lists["cities"]),
            "likes": rng.sample(lists["pastimes"], rng.randint(1, 3))}


def sentence(facts, rng):
    text = rng.choice(PATTERNS).format(**{**facts, "likes": listed(facts["likes"])})
    return text[0].upper() + text[1:]


def written(facts):
    """The record as the model should write it: json.dumps with its usual separators."""
    return json.dumps(facts)


def example(rng, lists=SEEN):
    """(sentence, record) for one made-up person."""
    facts = record(rng, lists)
    return sentence(facts, rng), facts


def text(count, seed, lists=SEEN):
    """`count` examples as one training text: sentence, new line, record, end marker."""
    rng = random.Random(seed)
    parts = []
    for _ in range(count):
        said, facts = example(rng, lists)
        parts.append(said + "\n" + written(facts) + END)
    return "".join(parts)


def test_set(count, seed, lists=SEEN):
    rng = random.Random(seed)
    return [example(rng, lists) for _ in range(count)]
