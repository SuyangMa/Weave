import math

from .base import Example, Query, records


def boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 1
    for i in range(start + 7, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 7 : i].strip()
    return None


def validate(output, observation=""):
    if not boxed(output):
        return r"Missing or incomplete \boxed{answer}"


def math_equal(left, right):
    def numeric(value):
        value = value.replace(",", "").replace("\\%", "%")
        return float(value[:-1]) / 100 if value.endswith("%") else float(value)

    if not left or not right:
        return False
    if left == right:
        return True
    try:
        return math.isclose(numeric(left), numeric(right), abs_tol=1e-3)
    except ValueError:
        pass
    from sympy import simplify
    from sympy.parsing.latex import parse_latex
    from sympy.parsing.latex.errors import LaTeXParsingError

    try:
        diff = simplify(parse_latex(left, strict=True) - parse_latex(right, strict=True))
        return diff == 0 or abs(float(diff)) <= 1e-3
    except (LaTeXParsingError, TypeError, ValueError, ArithmeticError, SyntaxError, NotImplementedError):
        return False


def score(output, reference):
    if not output.strip():
        return 0.0
    a = boxed(output) or output.strip().splitlines()[-1]
    return float(math_equal(a, boxed(reference) or reference))


def examples(root, test):
    for row in records(root, "math", test):
        if row.get("level", "Level 5") == "Level 5":
            yield Example(Query(row["problem"]), row["solution"])
