import html


def escape_ui_text(value: object) -> str:
    """Escape user/document metadata before HTML-enabled Streamlit markup."""
    return html.escape(str(value), quote=True)
