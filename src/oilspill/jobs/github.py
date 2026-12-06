"""Minimal GitHub REST/GraphQL client for the job queue.

Only the calls the queue needs, implemented with the standard library so the
worker has no extra dependencies. Everything the API returns is untrusted
data. :class:`GitHubAPI` is the interface the worker uses; tests substitute
an in-memory fake.

The token is held privately, sent only in the Authorization header, never
logged and never included in exception messages.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

API = "https://api.github.com"
_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
MAX_PAGES = 20


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    body: str
    labels: tuple[str, ...]
    author: str
    created_at: datetime
    state: str = "open"


@dataclass(frozen=True)
class LabelEvent:
    action: str  # "labeled" or "unlabeled"
    label: str
    actor: str
    created_at: datetime


@dataclass(frozen=True)
class Comment:
    id: int
    author: str
    body: str
    created_at: datetime
    updated_at: datetime


class GitHubAPI(Protocol):
    """Operations used by the worker. Implemented by :class:`GitHubClient`."""

    def authenticated_login(self) -> str: ...
    def list_issues(self, labels: list[str], state: str = "open") -> list[Issue]: ...
    def get_issue(self, number: int) -> Issue: ...
    def list_label_events(self, number: int) -> list[LabelEvent]: ...
    def body_last_edited_at(self, number: int) -> datetime | None: ...
    def list_comments(self, number: int) -> list[Comment]: ...
    def create_comment(self, number: int, body: str) -> Comment: ...
    def update_comment(self, comment_id: int, body: str) -> None: ...
    def add_labels(self, number: int, labels: list[str]) -> None: ...
    def remove_label(self, number: int, label: str) -> None: ...
    def commit_on_branch(self, commit: str, branch: str) -> bool: ...


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"GitHub API error {status}: {message}")
        self.status = status


@dataclass
class GitHubClient:
    """REST v3 + one GraphQL query, authenticated with a fine-grained token."""

    repo: str  # "owner/name"
    _token: str = field(repr=False)
    timeout: float = 30.0

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", self.repo):
            raise ValueError(f"invalid repository name: {self.repo!r}")
        if not self._token:
            raise ValueError("a GitHub token is required")

    # -- transport ---------------------------------------------------------
    def _request(self, method: str, url: str, payload: Any = None) -> tuple[Any, dict[str, str]]:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self._token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", "oilspill-job-worker")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                headers = {k.lower(): v for k, v in resp.headers.items()}
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = json.loads(e.read() or b"{}").get("message", "")
            except Exception:
                pass
            raise GitHubError(e.code, str(detail)[:200]) from None
        except urllib.error.URLError as e:
            raise GitHubError(0, f"network error: {e.reason}") from None
        return (json.loads(raw) if raw else None), headers

    def _get_all(self, path: str, params: dict[str, str] | None = None) -> list[Any]:
        query = urllib.parse.urlencode({"per_page": "100", **(params or {})})
        url: str | None = f"{API}/repos/{self.repo}{path}?{query}"
        items: list[Any] = []
        for _ in range(MAX_PAGES):
            if url is None:
                break
            page, headers = self._request("GET", url)
            items.extend(page)
            m = _NEXT_RE.search(headers.get("link", ""))
            url = m.group(1) if m else None
        return items

    # -- operations --------------------------------------------------------
    def authenticated_login(self) -> str:
        data, _ = self._request("GET", f"{API}/user")
        return data["login"]

    @staticmethod
    def _issue(d: dict[str, Any]) -> Issue:
        return Issue(
            number=d["number"],
            title=d.get("title") or "",
            body=d.get("body") or "",
            labels=tuple(lab["name"] for lab in d.get("labels", [])),
            author=(d.get("user") or {}).get("login", ""),
            created_at=parse_time(d["created_at"]),  # type: ignore[arg-type]
            state=d.get("state", "open"),
        )

    def list_issues(self, labels: list[str], state: str = "open") -> list[Issue]:
        raw = self._get_all(
            "/issues",
            {"labels": ",".join(labels), "state": state, "sort": "created", "direction": "asc"},
        )
        # The issues endpoint also returns pull requests; skip them.
        return [self._issue(d) for d in raw if "pull_request" not in d]

    def get_issue(self, number: int) -> Issue:
        data, _ = self._request("GET", f"{API}/repos/{self.repo}/issues/{int(number)}")
        return self._issue(data)

    def list_label_events(self, number: int) -> list[LabelEvent]:
        raw = self._get_all(f"/issues/{int(number)}/events")
        return [
            LabelEvent(
                action=e["event"],
                label=e["label"]["name"],
                actor=(e.get("actor") or {}).get("login", ""),
                created_at=parse_time(e["created_at"]),  # type: ignore[arg-type]
            )
            for e in raw
            if e.get("event") in ("labeled", "unlabeled") and e.get("label")
        ]

    def body_last_edited_at(self, number: int) -> datetime | None:
        owner, name = self.repo.split("/")
        query = (
            "query($o:String!,$n:String!,$i:Int!){repository(owner:$o,name:$n)"
            "{issue(number:$i){lastEditedAt}}}"
        )
        data, _ = self._request(
            "POST", f"{API}/graphql",
            {"query": query, "variables": {"o": owner, "n": name, "i": int(number)}},
        )
        if data.get("errors"):
            raise GitHubError(200, "GraphQL query failed")
        return parse_time(data["data"]["repository"]["issue"]["lastEditedAt"])

    def list_comments(self, number: int) -> list[Comment]:
        raw = self._get_all(f"/issues/{int(number)}/comments")
        return [
            Comment(
                id=c["id"],
                author=(c.get("user") or {}).get("login", ""),
                body=c.get("body") or "",
                created_at=parse_time(c["created_at"]),  # type: ignore[arg-type]
                updated_at=parse_time(c["updated_at"]),  # type: ignore[arg-type]
            )
            for c in raw
        ]

    def create_comment(self, number: int, body: str) -> Comment:
        d, _ = self._request(
            "POST", f"{API}/repos/{self.repo}/issues/{int(number)}/comments", {"body": body}
        )
        return Comment(
            id=d["id"], author=d["user"]["login"], body=d["body"],
            created_at=parse_time(d["created_at"]),  # type: ignore[arg-type]
            updated_at=parse_time(d["updated_at"]),  # type: ignore[arg-type]
        )

    def update_comment(self, comment_id: int, body: str) -> None:
        self._request(
            "PATCH", f"{API}/repos/{self.repo}/issues/comments/{int(comment_id)}", {"body": body}
        )

    def add_labels(self, number: int, labels: list[str]) -> None:
        self._request(
            "POST", f"{API}/repos/{self.repo}/issues/{int(number)}/labels", {"labels": labels}
        )

    def remove_label(self, number: int, label: str) -> None:
        quoted = urllib.parse.quote(label, safe="")
        try:
            self._request("DELETE", f"{API}/repos/{self.repo}/issues/{int(number)}/labels/{quoted}")
        except GitHubError as e:
            if e.status != 404:  # already absent
                raise

    def commit_on_branch(self, commit: str, branch: str) -> bool:
        """True if ``commit`` exists in this repository and is an ancestor of ``branch``."""
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            return False
        b = urllib.parse.quote(branch, safe="")
        try:
            data, _ = self._request("GET", f"{API}/repos/{self.repo}/compare/{b}...{commit}")
        except GitHubError as e:
            if e.status in (404, 422):  # unknown commit, or not in this repository
                return False
            raise
        # base...head: "behind"/"identical" means head (the commit) is contained in base.
        return data.get("status") in ("behind", "identical")
