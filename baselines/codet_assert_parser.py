"""Parse complete CodeT assertions when the last generated assertion is cut off."""

import ast


def parse_complete_assert_prefix(code_text: str) -> ast.Module:
    lines = code_text.splitlines()
    while True:
        try:
            return ast.parse("\n".join(lines))
        except SyntaxError:
            lines.pop()
