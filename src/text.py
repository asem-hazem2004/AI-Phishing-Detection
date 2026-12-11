"""Deterministic text normalization shared by data preparation and inference."""

import re
import unicodedata
from html import unescape
from html.parser import HTMLParser


class _VisibleText(HTMLParser):
    """Collect text nodes while discarding markup, attributes, and hidden content."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._hidden_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if self._hidden_tag is None and tag in {"head", "script", "style", "template"}:
            self._hidden_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self._hidden_tag:
            self._hidden_tag = None

    def handle_data(self, data: str) -> None:
        if self._hidden_tag is None:
            self.parts.append(data)


_MARKUP = re.compile(r"<(?:/?[a-z]|[!?])")
_MALFORMED_TAG = re.compile(r"<(?:/?[a-z]|[!?])[^<>]*(?:>|$)")
_OVERSIZED_ENTITY = re.compile(r"&#[0-9]{64,};?")
_DEFANGED_DOT = re.compile(r"\[\s*(?:\.|dot)\s*\]|\(\s*(?:\.|dot)\s*\)")
_DEFANGED_AT = re.compile(r"\s*(?:\[\s*at\s*\]|\(\s*at\s*\))\s*")
_SCHEME_LINK = re.compile(
    r"""(?<!\w)(?:(?:[a-z][a-z0-9+.-]{1,30}:)?//|(?:mailto|tel|sms|data|cid|javascript):)[^\s<>'"]+"""
)
_EMAIL_ADDRESS = re.compile(r"(?<![\w@.%+-])[\w.%+-]+@[\w.-]+")
_DOMAIN = re.compile(
    r"""(?<![\w.@-])(?:[\w-]+\.)+(?:xn--[\w-]+|[^\W\d_]{2,24})(?![\w-])"""
    r"""(?::\d+)?(?:[/#?][^\s<>'"]*)?"""
)
_IP_ADDRESS = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/\S*)?")
_HANDLE = re.compile(r"(?<!\w)@[\w.-]+")


def normalize_text(text: str) -> str:
    """Reduce one message to lowercase words without using corpus statistics."""
    for _ in range(2):
        text = unescape(_OVERSIZED_ENTITY.sub(" ", text))
    text = unicodedata.normalize("NFKC", text).casefold()
    if _MARKUP.search(text):
        parser = _VisibleText()
        try:
            parser.feed(text)
            parser.close()
        except (AssertionError, ValueError):
            # Python's parser can reject malformed declarations in pasted text.
            text = _MALFORMED_TAG.sub(" ", text)
        else:
            text = " ".join(parser.parts)

    text = _DEFANGED_DOT.sub(".", text)
    text = _DEFANGED_AT.sub("@", text)
    for pattern in (_SCHEME_LINK, _EMAIL_ADDRESS, _DOMAIN, _IP_ADDRESS, _HANDLE):
        text = pattern.sub(" ", text)

    # A letters-only export also makes unrecognized URL spellings and numbers inert.
    letters = "".join(character if character.isalpha() else " " for character in text)
    return " ".join(letters.split())
