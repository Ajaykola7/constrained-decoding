# constrained-decoding

Making a language model's output always fit a JSON schema, by allowing only the tokens that can still lead to a valid
text. Written from scratch in PyTorch: a regular-expression engine that compiles to an automaton, a JSON-schema
compiler on top of it, the token-level table that makes the check cheap, and a small model trained here to measure
what the constraint does and does not buy.

With the constraint, all 12,000 answers generated across three models, four temperatures and two test sets are valid
records. Without it a barely trained model is valid 100% of the time with greedy decoding, 21% at temperature 1 and
0.2% at 1.3. The check takes 0.5% of generation time. Asking that model again until its answer is valid, the usual
alternative, takes 4.4 tries and 169 tokens an answer in place of 40, and 7.8% of answers are still invalid after ten
tries. What the constraint does not do is make a model right: for people whose names, cities and pastimes were never
in training, the fully trained model writes a valid record every time and the right record never.

## Results

![Share of valid records against temperature with and without the constraint, for names seen and never seen in
training; share of exactly right records; and which fields the trained model gets right](docs/overview.png)

Three models answer the same 500 sentences at four temperatures: one saved after 100 training steps, one after 300
and the fully trained one. *Free* is ordinary sampling; *constrained* allows only tokens that keep the record valid.

Valid records (%), for people whose names were in training except in the last two rows:

| Model | Decoding | Greedy | T = 0.7 | T = 1.0 | T = 1.3 |
|---|---|---|---|---|---|
| After 100 steps | free | 100 | 79.2 | 21.0 | 0.2 |
| | constrained | 100 | 100 | 100 | 100 |
| After 300 steps | free | 98.8 | 98.6 | 93.6 | 61.4 |
| | constrained | 100 | 100 | 100 | 100 |
| Fully trained | free | 100 | 100 | 100 | 100 |
| | constrained | 100 | 100 | 100 | 100 |
| Fully trained, names never seen | free | 99.2 | 98.8 | 98.4 | 95.4 |
| | constrained | 100 | 100 | 100 | 100 |

Exactly the right record, for people whose names were in training (%):

| Model | Decoding | Greedy | T = 0.7 | T = 1.0 | T = 1.3 |
|---|---|---|---|---|---|
| After 100 steps | either | 0 | 0 | 0 | 0 |
| After 300 steps | free | 38.4 | 37.0 | 29.8 | 13.8 |
| | constrained | 38.8 | 32.8 | 32.4 | 20.6 |
| Fully trained | either | 100 | 100 | 100 | 100 |

- **Validity is guaranteed, not likely.** Every constrained answer in all 24 settings is valid, including those of a
  model that has learned almost nothing and those sampled at temperature 1.3. A test goes further: a model with
  random weights writes 25 valid records with the guide and none without.
- **It costs almost nothing.** Masking takes 0.51 to 0.56% of generation time, and constrained decoding runs at 99.7%
  of the speed of free decoding (957 tokens a second each, at the median). The schema becomes a pattern of 229
  characters and an automaton of 175 states in 13 milliseconds; working out which of the 512 tokens each state
  allows takes 26 milliseconds more, once.
- **Asking again is the expensive way.** At temperature 1 the 100-step model needs 4.39 tries for a valid answer and
  writes 169 tokens for it, against 40 with the constraint, and 7.8% of its answers are still invalid after ten
  tries. The 300-step model needs 1.08 tries.
- **A valid record is not a right record.** Greedy decoding from the 100-step model is valid every time and right
  never. For the 300-step model the constraint helps where free decoding often breaks the format: at temperature
  1.3, 20.6% of answers are right against 13.8%. At lower temperatures the two differ by up to four points in
  either direction, which cannot be told from sampling noise with 500 sentences.
- **The constraint cannot supply facts the model does not have.** For people whose names, cities and pastimes were
  held out of training, the trained model gets the age right in 100% of answers and girl, boy, woman or man in 98.8%,
  but the name in 3.6% and the city and pastimes in none. It has learned to choose from the lists it was trained on,
  not to copy: "Ruben is a 32 year old man from Zagreb who likes old films" comes back as
  `{"name": "Ruby", "age": 32, "kind": "man", "city": "Lisbon", "likes": ["fishing"]}`, with a name and a city from
  training. The city it writes is one from training 61% of the time and the name 38%; the rest are mostly words
  that are in neither list.
- **Masking is not the same as asking again.** Masking keeps the model's choice at each step among the tokens still
  allowed, which is not the model's own distribution over valid texts. On a two-letter toy model and the pattern
  `aa|ba|bb`, asking again until valid gives `aa` 9% of the time and masking gives it 50%: 41% of the probability
  moves. The test works this case out by hand.

Training took 2.1 minutes on the laptop's GPU, and the evaluation 19 minutes on its CPU.

## How it works

1. **The task** ([`constrained/records.py`](constrained/records.py)). The model reads a sentence about a person and
   writes the facts as a JSON record:

   ```
   Mia is a 7 year old girl from Lisbon who likes cats and painting.
   {"name": "Mia", "age": 7, "kind": "girl", "city": "Lisbon", "likes": ["cats", "painting"]}
   ```

   The sentences are made here from lists of names, cities and pastimes and six sentence patterns, so nothing is
   downloaded and every right answer is known. A fifth of each list is kept out of training.
2. **The model** is a GPT of 0.86 million parameters with a byte-pair tokenizer of 512 tokens, both trained here.
   Each training row is one whole example, and the loss counts the record only, not the sentence. The model is
   saved after 100 and 300 steps too, to have weak models that make mistakes.
3. **Regular expressions** ([`constrained/regex.py`](constrained/regex.py)). A pattern is parsed, turned into a
   non-deterministic automaton (Thompson's construction), then a deterministic one, then stripped of states from
   which no match can be completed, then minimised. The result answers, after any text so far, which bytes may come
   next and whether the text may stop here. A test compares it with Python's own regex library on random strings.
4. **Schemas** ([`constrained/schema.py`](constrained/schema.py)). A subset of JSON Schema (objects, arrays, strings
   with patterns, enums, integers, booleans) is written out as one regular expression for the text `json.dumps`
   would produce.
5. **From bytes to tokens** ([`constrained/guide.py`](constrained/guide.py); Willard and Louf, 2023). The model
   writes tokens, and one token can be several bytes that cross a boundary of the pattern, such as `", "`. So for
   every state of the automaton the guide works out once which tokens can be read from it and where each leads.
   While generating, the scores of all other tokens are set to minus infinity; the end token is allowed exactly
   where the pattern is complete.
6. **Always finishing.** The guide also knows the fewest tokens still needed from each state. Under a length limit
   it stops allowing tokens from which the record could no longer be completed in time, so the output is never cut
   off half-way.

## Limits

- **Regular languages only.** A schema must have a fixed depth: arbitrary nesting and recursion need a grammar with
  a stack, which is not built here. Object keys come in the schema's order and all are required.
- **Integer ranges are enforced by digit count,** not exactly: a maximum of 99 allows 0 to 99 but a maximum of 50
  would also allow 51 to 99.
- **ASCII patterns.**
- **A small model on a made-up task.** The shares above say how this model behaves, not how a large one would; the
  mechanism is the same.
- **One training run.** Training again from scratch gives the same picture with different shares. In a second run
  ([`results/evaluation_second_run.json`](results/evaluation_second_run.json)) the shares of valid and right answers
  moved by less than four points, except the fully trained model's free answers for names never seen, which were
  valid 86 to 88% of the time in place of 95 to 99%.
- **No key-value cache:** each step reads the whole text again, so the speeds are for comparing with and without
  the constraint, not absolute.

## Run it

Python 3.9 or later. Nothing to download.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 train.py                       # a few minutes; the three models and the tokenizer
python3 evaluate.py                    # every number above; about 20 minutes
python3 scripts/plot.py
```

## Tests

22 tests. Regular expressions: agreement with Python's regex library on 31,500 random strings over 21 patterns;
merging removing duplicate states; every state still able to finish, with the right distance to a match; bad patterns
refused; classes and escapes. Schemas: the pattern accepting exactly what the schema allows, and refusing ten broken
records; each kind of schema; unsupported schemas refused; literal text escaped. Guiding: the token table holding
exactly the tokens that can be read; the tokens needed to finish; a model with random weights still writing 25
valid records, and not one without the guide; a tight length limit always met; guiding changing nothing when the
model is already right; choosing. Masking against asking again, on a toy model worked out by hand. Records:
sentences carrying every fact; held-out names never appearing in training text; training rows being whole
examples in which only the record counts; judging an answer field by field; the tokenizer.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The token-level indexing follows Willard and Louf, "Efficient Guided Generation for
Large Language Models" (2023).
