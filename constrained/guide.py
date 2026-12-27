"""Constrained decoding: at every step, only the tokens that can still lead to a text the pattern accepts.

A language model writes tokens, and a token is several bytes, often across a boundary of the pattern (one token may
be `", "`). So the automaton over bytes is turned into a table over tokens once: for each state, which tokens can be
read from it and where each leads (Willard and Louf, 2023). During generation the model's scores for every other
token are set to minus infinity. The end-of-text token is allowed exactly where the pattern is complete.

The guide also knows, for each state, the fewest tokens still needed to finish. With a limit on length it stops
allowing tokens from which the text could no longer be finished in time, so the output is always complete.
"""

from __future__ import annotations

import time
from collections import deque

import torch


class Guide:
    def __init__(self, dfa, pieces, end):
        """pieces[i] is the bytes of token i (the end-of-text token's entry is ignored); `end` is its id."""
        begin = time.perf_counter()
        self.dfa, self.end, self.size = dfa, end, len(pieces)
        self.table = []                                                   # per state: {token: next state}
        for state in range(len(dfa.moves)):
            row = {}
            for token, piece in enumerate(pieces):
                if token != end and piece:
                    after = dfa.walk(state, piece)
                    if after is not None:
                        row[token] = after
            self.table.append(row)
        self.to_finish = self._tokens_to_finish()
        self.longest = max((x for x in self.to_finish if x is not None), default=0)
        self.seconds = time.perf_counter() - begin
        self._masks = {}

    def _tokens_to_finish(self):
        """For every state, the fewest tokens that complete the pattern from it (not counting the end token)."""
        back = [set() for _ in self.table]
        for state, row in enumerate(self.table):
            for after in row.values():
                back[after].add(state)
        left = [None] * len(self.table)
        queue = deque(self.dfa.accepting)
        for state in self.dfa.accepting:
            left[state] = 0
        while queue:
            state = queue.popleft()
            for before in back[state]:
                if left[before] is None:
                    left[before] = left[state] + 1
                    queue.append(before)
        return left

    def allowed(self, state, room=None):
        """{token: next state} from `state`. room: how many more tokens may be written, the end token included; tokens
        that would leave too little room to finish are left out."""
        row = self.table[state]
        if room is None:
            return row
        return {t: s for t, s in row.items() if self.to_finish[s] is not None and self.to_finish[s] + 2 <= room}

    def may_end(self, state):
        return state in self.dfa.accepting

    def mask(self, state, room=None):
        """A boolean vector over the vocabulary: True for the tokens allowed now."""
        tight = room is not None and room <= self.longest + 2
        key = (state, room if tight else None)
        if key not in self._masks:
            mask = torch.zeros(self.size, dtype=torch.bool)
            mask[list(self.allowed(state, room if tight else None))] = True
            mask[self.end] = self.may_end(state)
            self._masks[key] = mask
        return self._masks[key]

    def reachable(self):
        """Whether the pattern can be written with these tokens at all."""
        return self.to_finish[0] is not None


def choose(logits, temperature, generator=None):
    """Greedy when temperature is 0, otherwise a draw from the softened distribution."""
    if temperature == 0:
        return int(logits.argmax())
    return int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator))


@torch.no_grad()
def generate(model, prompt, end, guide=None, limit=80, temperature=0.0, generator=None, device="cpu"):
    """Continue the prompt tokens until the end token or `limit` new tokens. With a guide, only allowed tokens can be
    chosen and the text is always complete. Returns (new tokens without the end token, finished, seconds spent on
    masking)."""
    tokens, out, state, masking = list(prompt), [], 0, 0.0
    context = model.config.context
    if guide is not None and (not guide.reachable() or limit < guide.to_finish[0] + 1):
        raise ValueError("the pattern cannot be finished within the limit with these tokens")
    for step in range(limit):
        logits = model(torch.tensor([tokens[-context:]], device=device))[0][0, -1].float().cpu()
        if guide is not None:
            begin = time.perf_counter()
            logits = logits.masked_fill(~guide.mask(state, limit - step), -float("inf"))
            masking += time.perf_counter() - begin
        token = choose(logits, temperature, generator)
        if token == end:
            return out, True, masking
        out.append(token)
        tokens.append(token)
        if guide is not None:
            state = guide.table[state][token]
    return out, False, masking


def texts(step, alphabet, length):
    """Every complete text a toy model can write, with its probability: {text: probability}. The model is a function
    step(prefix) -> {symbol: probability}, with None as the symbol for stopping; texts stop at `length` symbols."""
    out = {}

    def walk(prefix, p):
        chances = step(prefix)
        if chances.get(None, 0) > 0:
            out[prefix] = out.get(prefix, 0.0) + p * chances[None]
        if len(prefix) < length:
            for symbol in alphabet:
                if chances.get(symbol, 0) > 0:
                    walk(prefix + symbol, p * chances[symbol])
    walk("", 1.0)
    return out


def masked(step, dfa):
    """The toy model with the pattern's mask on: at each step the symbols the pattern forbids are removed and the
    rest are scaled to sum to one, which is what constrained decoding does."""
    def guided(prefix):
        state = dfa.walk(0, prefix.encode())
        chances = {symbol: p for symbol, p in step(prefix).items()
                   if (symbol is None and state in dfa.accepting) or (symbol is not None and dfa.step(state, ord(symbol)) is not None)}
        total = sum(chances.values())
        return {symbol: p / total for symbol, p in chances.items()} if total > 0 else {}
    return guided


def masking_against_conditioning(step, dfa, alphabet, length):
    """Two distributions over the texts the pattern accepts: what the model would write if its invalid texts were
    thrown away and it tried again (conditioning), and what masking makes it write. Returns (conditioned, masked,
    the share of probability that differs between them)."""
    free = texts(step, alphabet, length)
    valid = {text: p for text, p in free.items() if dfa.matches(text)}
    total = sum(valid.values())
    conditioned = {text: p / total for text, p in valid.items()}
    forced = texts(masked(step, dfa), alphabet, length)
    difference = 0.5 * sum(abs(conditioned.get(t, 0.0) - forced.get(t, 0.0)) for t in set(conditioned) | set(forced))
    return conditioned, forced, difference
