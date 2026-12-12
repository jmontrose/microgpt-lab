"""Small numerical witness for RoPE and grouped-query attention (stdlib only)."""
import math


def dot(a, b):
    if len(a) != len(b):
        raise ValueError('vector dimensions differ')
    return sum(x * y for x, y in zip(a, b))


def rope(vector, position, base=10_000.0):
    """Rotate adjacent dimension pairs at different frequencies."""
    d = len(vector)
    if not d or d % 2:
        raise ValueError('RoPE needs a positive even dimension')
    result = []
    for i in range(0, d, 2):
        theta = position * base ** (-i / d)
        c, s = math.cos(theta), math.sin(theta)
        x, y = vector[i:i + 2]
        result.extend((c*x - s*y, s*x + c*y))
    return result


def attention(query, keys, values):
    """Attend over supplied accessible keys; returns output and weights."""
    if not query or not keys or len(keys) != len(values):
        raise ValueError('nonempty query and matched key/value lists required')
    if not values[0] or any(len(v) != len(values[0]) for v in values):
        raise ValueError('inconsistent value dimensions')
    scores = [dot(query, k) / math.sqrt(len(query)) for k in keys]
    exps = [math.exp(s - max(scores)) for s in scores]
    weights = [e / sum(exps) for e in exps]
    return [dot(weights, column) for column in zip(*values)], weights


def kv_head(query_head, query_heads, kv_heads):
    if kv_heads < 1 or query_heads < 1 or query_heads % kv_heads:
        raise ValueError('KV head count must divide query head count')
    if not 0 <= query_head < query_heads:
        raise ValueError('query head out of range')
    return query_head // (query_heads // kv_heads)


def cache_elements(tokens, layers, kv_heads, head_dim):
    if min(tokens, layers, kv_heads, head_dim) < 0:
        raise ValueError('dimensions cannot be negative')
    return 2 * tokens * layers * kv_heads * head_dim


def main():
    q = [0.8, 0.2, -0.3, 0.6]
    k = [0.9, 0.4, -0.2, 0.5]
    print('RoPE query-key scores (before scaling):')
    for query_pos, key_pos in [(3, 1), (103, 101), (4, 1)]:
        print(f'  positions {query_pos:3}, {key_pos:3}: {dot(rope(q, query_pos), rope(k, key_pos)):.9f}')
    print('\n4 query heads, head dimension 4:')
    for n in (4, 2, 1):
        mapping = [kv_head(h, 4, n) for h in range(4)]
        print(f'  {n} KV heads: mapping {mapping}, {cache_elements(1, 1, n, 4)} cached elements/token/layer')
    out, weights = attention(q, [k, [-0.5, 0.2, 0.1, 0.2]], [[1, 0], [0, 1]])
    print(f'\nAttention weights: {weights}\nOutput: {out}')


if __name__ == '__main__':
    main()
