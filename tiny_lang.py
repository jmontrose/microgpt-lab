"""E08 v1 language, parser and integer reference interpreter."""
from dataclasses import dataclass

GRAMMAR_VERSION = 'e08-v1'
NAMES = 'abcdef'
DIGITS = '0123456789'
VOCAB = '^$' + NAMES + DIGITS + '{}=;?+-'
BOS, EOS = range(2)
MAX_PROMPT_TOKENS = 96
MAX_BLOCK_DEPTH = 4  # root has depth zero


@dataclass(frozen=True)
class Literal:
    value: int


@dataclass(frozen=True)
class Name:
    name: str


Atom = Literal | Name


@dataclass(frozen=True)
class Binary:
    left: Atom
    operator: str
    right: Atom


Expression = Atom | Binary


@dataclass(frozen=True)
class Bind:
    name: str
    expression: Expression


@dataclass(frozen=True)
class Query:
    expression: Expression


@dataclass(frozen=True)
class Block:
    items: tuple['Block | Bind | Query', ...]


def encode(text):
    """One character per token. BOS and EOS are reserved for the scorer."""
    return [VOCAB.index(char) for char in text]


def render(node):
    if isinstance(node, Block):
        return '{' + ''.join(map(render, node.items)) + '}'
    if isinstance(node, Bind):
        return node.name + '=' + render(node.expression) + ';'
    if isinstance(node, Query):
        return '?' + render(node.expression) + ';'
    if isinstance(node, Binary):
        return render(node.left) + node.operator + render(node.right)
    if isinstance(node, Name):
        return node.name
    return str(node.value)


def serialize(program):
    return render(program) + '='


def parse(prompt):
    """Parse a canonical prompt. Semantic checks happen during interpretation."""
    if len(prompt) > MAX_PROMPT_TOKENS:
        raise ValueError('prompt exceeds token limit')
    position = 0

    def peek():
        return prompt[position:position + 1]

    def take(char):
        nonlocal position
        if peek() != char:
            raise ValueError(f'expected {char!r} at token {position}')
        position += 1

    def atom():
        start = position
        char = peek()
        if char and char in NAMES:
            take(char)
            return Name(char)
        while peek() and peek() in DIGITS:
            take(peek())
        digits = prompt[start:position]
        if not digits or len(digits) > 2 or (len(digits) == 2 and digits[0] == '0'):
            raise ValueError(f'invalid atom at token {start}')
        return Literal(int(digits))

    def expression():
        left = atom()
        operator = peek()
        if operator in ('+', '-'):
            take(operator)
            return Binary(left, operator, atom())
        return left

    def block(depth):
        if depth > MAX_BLOCK_DEPTH:
            raise ValueError('block depth exceeds limit')
        take('{')
        items = []
        while peek() != '}':
            char = peek()
            if char == '{':
                items.append(block(depth + 1))
            elif char == '?':
                take('?')
                items.append(Query(expression()))
                take(';')
            elif char and char in NAMES:
                take(char)
                take('=')
                items.append(Bind(char, expression()))
                take(';')
            else:
                raise ValueError(f'invalid item at token {position}')
        take('}')
        return Block(tuple(items))

    program = block(0)
    take('=')
    if position != len(prompt):
        raise ValueError('trailing tokens')
    return program


@dataclass(frozen=True)
class Evaluation:
    value: int
    query_index: int
    query_depth: int
    dependency_hops: int
    binding_distances: tuple[int, ...]


def interpret(program, *, textual=False):
    """Interpret a parsed AST. Textual lookup ignores block exit as a baseline."""
    latest = {}
    queries = []

    def evaluate(expr, index, scopes):
        if isinstance(expr, Literal):
            return expr.value, 0, ()
        if isinstance(expr, Name):
            for scope in (latest,) if textual else reversed(scopes):
                if expr.name in scope:
                    value, hops, binding = scope[expr.name]
                    return value, hops + 1, (index - binding,)
            raise ValueError(f'unbound name {expr.name}')
        left, left_hops, left_distances = evaluate(expr.left, index, scopes)
        right_index = index + len(render(expr.left)) + 1
        right, right_hops, right_distances = evaluate(expr.right, right_index, scopes)
        value = left + right if expr.operator == '+' else left - right
        return value, max(left_hops, right_hops), left_distances + right_distances

    def visit(block, index, parents):
        local = {}
        scopes = (*parents, local)
        cursor = index + 1
        for item in block.items:
            if isinstance(item, Block):
                visit(item, cursor, scopes)
            elif isinstance(item, Bind):
                if item.name in local:
                    raise ValueError(f'duplicate local binding {item.name}')
                value, hops, _ = evaluate(item.expression, cursor + 2, scopes)
                latest[item.name] = local[item.name] = (value, hops, cursor)
            else:
                value, hops, distances = evaluate(item.expression, cursor + 1, scopes)
                queries.append(Evaluation(value, cursor, len(parents), hops, distances))
            cursor += len(render(item))

    visit(program, 0, ())
    if len(queries) != 1:
        raise ValueError('expected exactly one query')
    return queries[0]


def skeleton(prompt):
    """Erase literals and normalize names by first appearance within the prompt."""
    names = {}
    shape = []
    for char in prompt:
        if char in DIGITS:
            if not shape or shape[-1] != '#':
                shape.append('#')
        elif char in NAMES:
            shape.append(names.setdefault(char, str(len(names))))
        else:
            shape.append(char)
    return ''.join(shape)
