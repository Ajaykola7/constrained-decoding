"""Regular expressions compiled to a deterministic automaton over bytes, written from scratch.

Supported: literals, escapes (\\d \\w \\s and escaped punctuation), `.`, classes like [a-z0-9_] and [^"\\\\], groups,
`|`, and the repetitions * + ? {m} {m,} {m,n}. Patterns and texts are ASCII: `.` and a negated class mean any
printable ASCII character, not arbitrary bytes.

The pipeline is the textbook one: parse to a tree, build a non-deterministic automaton (Thompson), turn it into a
deterministic one (subset construction), drop the states from which no match can be completed, and merge states that
behave alike. What comes out answers the question constrained decoding asks at every step: after these bytes, which
bytes may come next, and may the text stop here?
"""

from __future__ import annotations

from collections import deque

PRINTABLE = frozenset(range(32, 127))
DIGITS = frozenset(range(48, 58))
WORD = DIGITS | frozenset(range(65, 91)) | frozenset(range(97, 123)) | {95}
SPACE = frozenset(b" \t\n\r")
ESCAPES = {"d": DIGITS, "w": WORD, "s": SPACE, "n": frozenset(b"\n"), "t": frozenset(b"\t"), "r": frozenset(b"\r")}


class Parser:
    """Pattern text -> a tree of ("set", bytes) | ("cat", [..]) | ("alt", [..]) | ("repeat", node, low, high)."""

    def __init__(self, pattern):
        if not pattern.isascii():
            raise ValueError("patterns must be ASCII")
        self.text, self.at = pattern, 0

    def parse(self):
        tree = self.alternatives()
        if self.at != len(self.text):
            raise ValueError(f"unexpected {self.text[self.at]!r} at position {self.at}")
        return tree

    def peek(self):
        return self.text[self.at] if self.at < len(self.text) else None

    def take(self):
        if self.at >= len(self.text):
            raise ValueError("the pattern ends too early")
        self.at += 1
        return self.text[self.at - 1]

    def alternatives(self):
        options = [self.sequence()]
        while self.peek() == "|":
            self.take()
            options.append(self.sequence())
        return options[0] if len(options) == 1 else ("alt", options)

    def sequence(self):
        items = []
        while self.peek() not in (None, "|", ")"):
            items.append(self.repeated())
        return ("cat", items)

    def repeated(self):
        node = self.atom()
        while self.peek() in ("*", "+", "?", "{"):
            mark = self.take()
            if mark == "*":
                node = ("repeat", node, 0, None)
            elif mark == "+":
                node = ("repeat", node, 1, None)
            elif mark == "?":
                node = ("repeat", node, 0, 1)
            else:
                low = self.number()
                high = low
                if self.peek() == ",":
                    self.take()
                    high = None if self.peek() == "}" else self.number()
                if self.take() != "}":
                    raise ValueError("expected } after a repetition count")
                if high is not None and high < low:
                    raise ValueError("a repetition's upper count is below its lower count")
                node = ("repeat", node, low, high)
        return node

    def number(self):
        digits = ""
        while self.peek() is not None and self.peek().isdigit():
            digits += self.take()
        if not digits:
            raise ValueError("expected a number in a repetition")
        return int(digits)

    def escape(self):
        char = self.take()
        return ESCAPES.get(char, frozenset([ord(char)]))

    def atom(self):
        char = self.take()
        if char == "(":
            inner = self.alternatives()
            if self.peek() != ")":
                raise ValueError("a group is not closed")
            self.take()
            return inner
        if char == "[":
            return ("set", self.char_class())
        if char == ".":
            return ("set", PRINTABLE)
        if char == "\\":
            return ("set", self.escape())
        if char in "*+?{})":
            raise ValueError(f"unexpected {char!r} at position {self.at - 1}")
        return ("set", frozenset([ord(char)]))

    def char_class(self):
        negate = self.peek() == "^"
        if negate:
            self.take()
        chosen, first = set(), True
        while self.peek() != "]" or first:
            first = False
            char = self.take()
            low = self.escape() if char == "\\" else frozenset([ord(char)])
            if self.peek() == "-" and self.at + 1 < len(self.text) and self.text[self.at + 1] != "]" and len(low) == 1:
                self.take()
                end = self.take()
                high = self.escape() if end == "\\" else frozenset([ord(end)])
                if len(high) != 1 or min(high) < min(low):
                    raise ValueError("a range in a class is not in order")
                chosen.update(range(min(low), min(high) + 1))
            else:
                chosen.update(low)
        self.take()
        return frozenset(PRINTABLE - chosen) if negate else frozenset(chosen)


class Nfa:
    """Thompson's construction: every piece of the tree becomes a start and an end state joined by arrows."""

    def __init__(self):
        self.arrows = []                 # per state: [(set of bytes or None for a free move, target)]

    def state(self):
        self.arrows.append([])
        return len(self.arrows) - 1

    def build(self, node):
        kind = node[0]
        if kind == "set":
            start, end = self.state(), self.state()
            self.arrows[start].append((node[1], end))
            return start, end
        if kind == "cat":
            start = end = self.state()
            for item in node[1]:
                s, e = self.build(item)
                self.arrows[end].append((None, s))
                end = e
            return start, end
        if kind == "alt":
            start, end = self.state(), self.state()
            for option in node[1]:
                s, e = self.build(option)
                self.arrows[start].append((None, s))
                self.arrows[e].append((None, end))
            return start, end
        _, inner, low, high = node
        start = end = self.state()
        for _ in range(low):                                              # the copies that must be there
            s, e = self.build(inner)
            self.arrows[end].append((None, s))
            end = e
        if high is None:                                                  # then any number more
            s, e = self.build(inner)
            after = self.state()
            self.arrows[end].append((None, s))
            self.arrows[end].append((None, after))
            self.arrows[e].append((None, s))
            self.arrows[e].append((None, after))
            return start, after
        after = self.state()
        self.arrows[end].append((None, after))
        for _ in range(high - low):                                       # then up to high - low optional ones
            s, e = self.build(inner)
            self.arrows[end].append((None, s))
            self.arrows[e].append((None, after))
            end = e
        return start, after

    def closure(self, states):
        """Every state reachable from `states` by free moves."""
        seen, stack = set(states), list(states)
        while stack:
            for label, target in self.arrows[stack.pop()]:
                if label is None and target not in seen:
                    seen.add(target)
                    stack.append(target)
        return frozenset(seen)


class Dfa:
    """A deterministic automaton: `moves[state]` maps a byte to the next state. State 0 is the start. Every state
    can still reach an accepting state, so a text can be continued to a match exactly while its state exists."""

    def __init__(self, moves, accepting):
        self.moves, self.accepting = moves, frozenset(accepting)
        self.to_accept = self._distances()

    def step(self, state, byte):
        return self.moves[state].get(byte)

    def walk(self, state, data):
        """The state after reading bytes from `state`, or None if they cannot be read."""
        for byte in data:
            state = self.moves[state].get(byte)
            if state is None:
                return None
        return state

    def matches(self, text):
        state = self.walk(0, text.encode("ascii", errors="replace") if isinstance(text, str) else text)
        return state is not None and state in self.accepting

    def _distances(self):
        """For every state, the fewest bytes still needed to reach an accepting state."""
        back = [[] for _ in self.moves]
        for state, row in enumerate(self.moves):
            for target in set(row.values()):
                back[target].append(state)
        distance = [None] * len(self.moves)
        queue = deque(self.accepting)
        for state in self.accepting:
            distance[state] = 0
        while queue:
            state = queue.popleft()
            for before in back[state]:
                if distance[before] is None:
                    distance[before] = distance[state] + 1
                    queue.append(before)
        return distance


def compile(pattern, minimise=True):
    """A Dfa that accepts exactly the texts the whole pattern matches."""
    nfa = Nfa()
    start, end = nfa.build(Parser(pattern).parse())
    first = nfa.closure([start])
    ids, order, moves = {first: 0}, [first], []
    for subset in order:                                                  # `order` grows while it is walked
        by_byte = {}
        for state in subset:
            for label, target in nfa.arrows[state]:
                if label is not None:
                    for byte in label:
                        by_byte.setdefault(byte, set()).add(target)
        row = {}
        for byte, targets in by_byte.items():
            reached = nfa.closure(targets)
            if reached not in ids:
                ids[reached] = len(order)
                order.append(reached)
            row[byte] = ids[reached]
        moves.append(row)
    accepting = {i for i, subset in enumerate(order) if end in subset}
    moves, accepting = _prune(moves, accepting)
    if minimise:
        moves, accepting = _merge(moves, accepting)
    return Dfa(moves, accepting)


def _prune(moves, accepting):
    """Drop the states from which no accepting state can be reached, and the arrows into them."""
    back = [[] for _ in moves]
    for state, row in enumerate(moves):
        for target in set(row.values()):
            back[target].append(state)
    alive, stack = set(accepting), list(accepting)
    while stack:
        for before in back[stack.pop()]:
            if before not in alive:
                alive.add(before)
                stack.append(before)
    if 0 not in alive:
        raise ValueError("the pattern matches nothing")
    return _renumber([{b: t for b, t in row.items() if t in alive} if s in alive else None for s, row in enumerate(moves)], accepting)


def _renumber(moves, accepting):
    """Keep the states reachable from the start, numbered in the order a breadth-first walk finds them."""
    new, queue = {0: 0}, deque([0])
    while queue:
        state = queue.popleft()
        for byte in sorted(moves[state]):
            target = moves[state][byte]
            if target not in new:
                new[target] = len(new)
                queue.append(target)
    out = [None] * len(new)
    for old, number in new.items():
        out[number] = {b: new[t] for b, t in moves[old].items()}
    return out, {new[s] for s in accepting if s in new}


def _merge(moves, accepting):
    """Merge states that cannot be told apart (Moore's algorithm): split groups until every state in a group moves
    to the same groups on the same bytes."""
    group = [1 if s in accepting else 0 for s in range(len(moves))]
    while True:
        signature = {}
        new = []
        for state, row in enumerate(moves):
            key = (group[state], tuple(sorted((b, group[t]) for b, t in row.items())))
            new.append(signature.setdefault(key, len(signature)))
        settled = len(signature) == len(set(group))
        group = new                                                       # numbered 0, 1, 2, ... with no gaps
        if settled:
            break
    merged = [None] * len(set(group))
    for state, row in enumerate(moves):
        if merged[group[state]] is None:
            merged[group[state]] = {b: group[t] for b, t in row.items()}
    start = group[0]                                                      # put the start state first again
    swap = {start: 0, 0: start}
    merged[0], merged[start] = merged[start], merged[0]
    merged = [{b: swap.get(t, t) for b, t in row.items()} for row in merged]
    return _renumber(merged, {swap.get(group[s], group[s]) for s in accepting})
