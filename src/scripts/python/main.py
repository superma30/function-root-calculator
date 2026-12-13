from pyscript import document, when
from sympy import Symbol, solve, solveset, S
from sympy.parsing.latex import parse_latex


def get_target_symbol(expr, name="x"):
    for sym in expr.free_symbols:
        if sym.name == name:
            return sym
    return Symbol(name)


@when("click", "#solve-btn")
def on_solve_click(event):
    mf = document.getElementById("fn-input")
    output = document.getElementById("output")

    latex_expr = (mf.value or "").strip()
    if not latex_expr:
        output.textContent = "Please enter a function."
        return

    try:
        # If the user types "y = x^2 - 4" or "f(x) = x^2 - 4", take the right-hand side
        rhs_latex = latex_expr.split("=", 1)[1] if "=" in latex_expr else latex_expr
        expr = parse_latex(rhs_latex, backend="lark")
        target_x = get_target_symbol(expr, "x")
        roots = solve(expr, target_x)
        real_sols = solveset(expr, target_x, domain=S.Reals)
        output.textContent = f"LaTeX received: {latex_expr}\nParsed SymPy: {expr}\nRoots: {real_sols}"
    except Exception as exc:
        output.textContent = f"Could not parse expression ({latex_expr}): {exc}"