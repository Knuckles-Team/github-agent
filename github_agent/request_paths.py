"""How an argument becomes part of a request address.

Every address with an argument is built with these two functions. They encode the
argument, so it cannot end the address with ``#`` or ``?``, and they refuse a value
that would lead the request to another object than the one the call names.
"""

from urllib.parse import quote, unquote

from scion_sdk.exceptions import RefusalError

__all__ = ["segment", "segments"]


def _decoded(value: object) -> str:
    plain = str(value)
    decoded = unquote(plain)
    while decoded != plain:
        plain, decoded = decoded, unquote(decoded)
    return plain


def _refuse(reason: str) -> RefusalError:
    return RefusalError("INVALID_ARGUMENT", f"an argument of the address {reason}")


def segment(value: object) -> str:
    """``value`` as one part of the address: an owner, a repository, an id."""
    plain = _decoded(value)
    if plain.strip() in {"", ".", ".."}:
        raise _refuse("is empty or a dot segment")
    if "/" in plain or "\\" in plain:
        raise _refuse("holds a slash where one name belongs")
    return quote(str(value), safe="")


def segments(value: object) -> str:
    """``value`` as parts of the address: a file path, a branch or another ref."""
    parts = _decoded(value).replace("\\", "/").split("/")
    if any(part.strip() in {"", ".", ".."} for part in parts):
        raise _refuse("has an empty part or a dot segment")
    return quote(str(value), safe="/")
