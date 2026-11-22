"""Fixed evaluation texts. Deterministic so every run sees the same tokens."""

PROSE = (
    "The history of the Roman Empire spans more than a thousand years. "
    "Latin became the basis for many modern European languages, and Roman law "
    "shaped legal systems across the continent. "
) * 12

CODE = '''def merge_sorted(a, b):
    """Merge two sorted lists into one sorted list."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out
''' * 6

NUMBERS = " ".join(f"{i} squared is {i * i}." for i in range(1, 90))

# Long enough to span many KV blocks and exceed small sliding windows.
LONG = (PROSE + CODE + NUMBERS) * 2

TEXTS = {"prose": PROSE, "code": CODE, "numbers": NUMBERS, "long": LONG}

DECODE_PROMPTS = {
    "story": "Once upon a time in a small village by the sea, there lived",
    "fact": "The three largest planets in the solar system are",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
}
