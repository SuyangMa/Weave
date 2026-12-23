import ast
import math
import operator


def arithmetic(expression):
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def compute(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](compute(node.left), compute(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](compute(node.operand))
        raise ValueError("Expected a numeric expression")

    if len(expression) > 512:
        raise ValueError("Expression too long")
    value = compute(ast.parse(expression, mode="eval").body)
    if not math.isfinite(value):
        raise ValueError("Non-finite value")
    return format(value, ".15g")
