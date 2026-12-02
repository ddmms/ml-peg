"""Sphinx directive rendering collapsible blocks as native HTML ``<details>``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

if TYPE_CHECKING:
    from docutils.nodes import Element, Node
    from sphinx.application import Sphinx
    from sphinx.writers.html5 import HTML5Translator
    from sphinx.writers.text import TextTranslator

#: Label used when the directive is given no argument.
DEFAULT_SUMMARY = "Details"


class details(nodes.Element, nodes.General):  # noqa: N801
    """Collapsible block, rendered as a native ``<details>`` element."""


class summary(nodes.TextElement, nodes.General):  # noqa: N801
    """Always-visible label of a `details` block."""


def visit_details_html(translator: HTML5Translator, node: Element) -> None:
    """
    Open a ``<details>`` element.

    Parameters
    ----------
    translator
        Writer building the HTML output.
    node
        Node being rendered.
    """
    attributes = {"open": "open"} if node["opened"] else {}
    translator.body.append(translator.starttag(node, "details", **attributes))


def depart_details_html(translator: HTML5Translator, node: Element) -> None:
    """
    Close a ``<details>`` element.

    Parameters
    ----------
    translator
        Writer building the HTML output.
    node
        Node being rendered.
    """
    translator.body.append("</details>\n")


def visit_summary_html(translator: HTML5Translator, node: Element) -> None:
    """
    Open a ``<summary>`` element.

    Parameters
    ----------
    translator
        Writer building the HTML output.
    node
        Node being rendered.
    """
    translator.body.append(translator.starttag(node, "summary", suffix=""))


def depart_summary_html(translator: HTML5Translator, node: Element) -> None:
    """
    Close a ``<summary>`` element.

    Parameters
    ----------
    translator
        Writer building the HTML output.
    node
        Node being rendered.
    """
    translator.body.append("</summary>\n")


def visit_passthrough(translator: TextTranslator, node: Element) -> None:
    """
    Render the block's contents, for builders without a collapsed form.

    Parameters
    ----------
    translator
        Writer building the output.
    node
        Node being rendered.
    """


def depart_passthrough(translator: TextTranslator, node: Element) -> None:
    """
    Finish rendering the block's contents.

    Parameters
    ----------
    translator
        Writer building the output.
    node
        Node being rendered.
    """


class Details(SphinxDirective):
    """Collapsible block holding any content, such as a citation's BibTeX."""

    optional_arguments = 1
    final_argument_whitespace = True
    option_spec = {"open": directives.flag}  # noqa: RUF012
    has_content = True

    def run(self) -> list[Node]:
        """
        Render the directive's content inside a collapsible block.

        Returns
        -------
        list[Node]
            Collapsible block labelled by the directive's argument.
        """
        node = details(opened="open" in self.options)
        node += summary(text=self.arguments[0] if self.arguments else DEFAULT_SUMMARY)
        self.state.nested_parse(self.content, self.content_offset, node)

        return [node]


def setup(app: Sphinx) -> dict[str, Any]:
    """
    Register the directive with Sphinx.

    Parameters
    ----------
    app
        Sphinx application.

    Returns
    -------
    dict[str, Any]
        Extension metadata.
    """
    # Builders without a collapsed form still render the content, and its label
    passthrough = (visit_passthrough, depart_passthrough)
    app.add_node(
        details,
        html=(visit_details_html, depart_details_html),
        latex=passthrough,
        text=passthrough,
        man=passthrough,
        texinfo=passthrough,
    )
    app.add_node(
        summary,
        html=(visit_summary_html, depart_summary_html),
        latex=passthrough,
        text=passthrough,
        man=passthrough,
        texinfo=passthrough,
    )
    app.add_directive("details", Details)

    return {"parallel_read_safe": True, "parallel_write_safe": True}
