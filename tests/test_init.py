"""Tests for typeshock -- init and imports."""

from typeshock import TypeShock, parse_typescript_interface, __version__


def test_version():
    assert __version__ == "0.1.0"


def test_exports():
    """Verify public API surface."""
    assert TypeShock is not None
    assert parse_typescript_interface is not None
