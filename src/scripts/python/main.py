import math
from pyscript import document, when
from sympy import Symbol, diff, lambdify
from sympy.parsing.latex import parse_latex


def get_target_symbol(expr, name="x"):
    """Function to return the target in an input sympy function."""
    for sym in expr.free_symbols:
        if sym.name == name:
            return sym
    return Symbol(name)

def safe_eval(fn, x: float):
    """Return finite float, or None if undefined/infinite/complex."""
    try:
        fx = fn(x)
    except Exception:
        return None
    if isinstance(fx, (int, float)) and not isinstance(fx, bool) and math.isfinite(fx):
        return float(fx)
    return None


def find_bracket(fn, start: float = 0.0, initial_step: float = 0.5, growth: float = 2.0, max_radius: float = 1e12):
    """
    Search outward from `start`, alternating positive and negative intervals, step size scales exponentially.
    ([0.0;0.5], [0.0;-0.5], [0.5;1], [-0.5;-1],...)
    """
    # Calculate the y at the starting point
    y_start = safe_eval(fn, start)
    # If it's a root return the bracket in the point
    if y_start == 0.0:
        return (start, start)

    # If the y_start exists keep them else set them to None
    if y_start is not None:
        pos_prev_x, pos_prev_y = (start, y_start)
        neg_prev_x, neg_prev_y = (start, y_start)
    else:
        pos_prev_x, pos_prev_y = (None, None)
        neg_prev_x, neg_prev_y = (None, None)

    # Sets the starting offset to the initial step (then grows exponentially)
    offset = initial_step
    # Repeat until the maximum number we want to reach
    while offset <= max_radius:
        # 1. Check positive side
        pos_x = start + offset
        pos_y = safe_eval(fn, pos_x)
        if pos_y is not None: # If y exists in pos_x of the current iteration
            if pos_y == 0.0: # If it's a root return the bracket in the point
                return (pos_x, pos_x)
            if pos_prev_y is not None and pos_prev_y * pos_y < 0: # If the signs are opposite return the bracket between the two
                return (pos_prev_x, pos_x)
            pos_prev_x, pos_prev_y = pos_x, pos_y # Else set them to previous and go on

        # 2. Check negative side right after
        neg_x = start - offset
        neg_y = safe_eval(fn, neg_x)
        if neg_y is not None: # If y exists in pos_x of the current iteration
            if neg_y == 0.0: # If it's a root return the bracket in the point
                return (neg_x, neg_x)
            if neg_prev_y is not None and neg_prev_y * neg_y < 0: # If the signs are opposite return the bracket between the two
                return (neg_x, neg_prev_x) # (Negative numbers need to be inverted to be ordered)
            neg_prev_x, neg_prev_y = neg_x, neg_y # Else set them to previous and go on

        # Grow the offset exponentially
        offset *= growth

    return None

# -------------------------
#  Root finding algorithms 
# -------------------------

def bisection(fn, a: float, b: float, tol: float = 1e-10, max_iter: int = 100):
    """Uses the bisection method to approximate a root of fn on bracket [a, b]. Returns (root, iterations)."""
    # Calculate values at extremes
    fa = fn(a)
    fb = fn(b)

    # If already solved return it
    if fa == 0.0:
        return a, 0
    if fb == 0.0:
        return b, 0
    if fa * fb > 0: # If they don't have opposite signs raise an error
        raise ValueError("f(a) and f(b) must have opposite signs")

    # Iterate for a max of max_iter iterations
    for i in range(1, max_iter + 1):
        c = (a + b) / 2 # Calculate the center between the brackets
        fc = fn(c) # Calculate the value at the center

        if fc == 0.0 or (abs(b - a) / 2) < tol: # If 0.0 or sufficiently close to 0 return it
            return c, i

        if fa * fc < 0: # If negative change the right bracket
            b, fb = c, fc
        else: # Else the left bracket
            a, fa = c, fc

    # If all iterations finish return the approximate result
    return ((a + b) / 2), max_iter


def newton(fn, dfn, x0: float = 1.0, tol: float = 1e-10, max_iter: int = 50):
    """Uses the bisection method to approximate a root of fn starting at x0 using derivative dfn. Returns (root, iterations)."""
    x = float(x0)

    for i in range(1, max_iter + 1):
        fx = fn(x)
        if fx == 0.0:
            return x, i

        dfx = dfn(x)
        if not math.isfinite(dfx) or abs(dfx) < 1e-14:
            raise ZeroDivisionError("Derivative near zero; try another starting guess.")

        x_next = x - fx / dfx
        if not math.isfinite(x_next):
            raise OverflowError("Newton step diverged.")

        if abs(x_next - x) < tol:
            return x_next, i

        x = x_next

    return x, max_iter

#
# Pyscript connector methods
#
@when("click", "#solve-btn")
def on_solve_click(event):
    mf = document.getElementById("fn-input")
    method_el = document.getElementById("method")
    output = document.getElementById("output")

    latex_expr = (mf.value or "").strip()
    if not latex_expr:
        output.textContent = "Please enter a function."
        return

    method = method_el.value if method_el else "bisection"

    try:
        rhs_latex = latex_expr.split("=", 1)[1] if "=" in latex_expr else latex_expr
        expr = parse_latex(rhs_latex, backend="lark")
        target_x = get_target_symbol(expr, "x")

        fn = lambdify(target_x, expr, "math")
        deriv_expr = diff(expr, target_x)
        dfn = lambdify(target_x, deriv_expr, "math")

        if method == "bisection":
            bracket = find_bracket(fn)
            if bracket is None:
                output.textContent = (
                    f"Parsed SymPy: {expr}\n"
                    "No sign change found in [-100, 100] for bisection."
                )
                return

            a, b = bracket
            root, iters = bisection(fn, a, b)
            output.textContent = (
                f"Parsed SymPy: {expr}\n"
                f"Method: Bisection (bracket [{a}, {b}])\n"
                f"Root: {root:.10f} (iterations: {iters})"
            )

        elif method == "newton":
            root, iters = newton(fn, dfn, x0=1.0)
            output.textContent = (
                f"Parsed SymPy: {expr}\n"
                f"Derivative: {deriv_expr}\n"
                f"Method: Newton (x0 = 1.0)\n"
                f"Root: {root:.10f} (iterations: {iters})"
            )

        else:
            output.textContent = f"Unknown method: {method}"

    except Exception as exc:
        output.textContent = f"Error solving ({latex_expr}): {exc}"