"""Test the S3 data helpers with mocked S3 responses."""

from __future__ import annotations

from unittest.mock import Mock

from botocore.exceptions import ClientError
import pytest

from ml_peg.data import data
from ml_peg.data.data import exists


def mock_client(monkeypatch, status: int | None) -> Mock:
    """
    Replace the S3 client with one whose ``head_object`` gives a fixed response.

    Parameters
    ----------
    monkeypatch
        Pytest fixture to patch the client factory.
    status
        HTTP status of the error to raise, or ``None`` for success.

    Returns
    -------
    Mock
        The mocked client.
    """
    client = Mock()
    if status is not None:
        client.head_object.side_effect = ClientError(
            {
                "Error": {"Code": str(status), "Message": "error"},
                "ResponseMetadata": {"HTTPStatusCode": status},
            },
            "HeadObject",
        )
    monkeypatch.setattr(data, "_client", lambda endpoint, credentials: client)
    return client


@pytest.mark.parametrize(
    ("status", "expected"),
    # A public bucket gives 403, not 404, for a missing key
    [(None, True), (403, False), (404, False)],
    ids=["found", "forbidden", "not-found"],
)
def test_exists(monkeypatch, status: int | None, expected: bool) -> None:
    """S3 success means the key exists; 403 or 404 means it does not."""
    client = mock_client(monkeypatch, status)
    assert exists("some/key.zip") is expected
    client.head_object.assert_called_once_with(Bucket="ml-peg-data", Key="some/key.zip")


def test_exists_other_error(monkeypatch) -> None:
    """Other errors, such as S3 being unavailable, are raised."""
    mock_client(monkeypatch, 503)
    with pytest.raises(ClientError):
        exists("some/key.zip")
