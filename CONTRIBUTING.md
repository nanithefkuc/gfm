# Contributing

Contributions start with an Issue and resolve through a linked Pull Request.
`CHANGELOG.md` is a concise user-facing release index following
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), not a decision
or implementation log.

## Branch model

`main` is the stable release line and the default branch. It is a release
pointer only: it takes no direct commits and only fast-forwards onto a released
commit.

`v2` is the 2.x development line, where fixes, enhancements, and releases for
the current major integrate. Target all 2.x pull requests at `v2`.

A 2.x release lands on `v2`, tags the release commit, and fast-forwards `main`
onto it. If a future 3.x line (`v3`) opens, it stays current with `v2` via
forward-merges until 3.0.0 fast-forwards `main` onto `v3`.

## Pull requests and validation

Run the full validation gate before opening a pull request:

```sh
just validate
```

- Pull requests that change the public API must also run `just api-update` and
  commit the regenerated `api/` diff alongside the source change.
- New public items require rustdoc covering summary, errors, panics, layout,
  and ownership contracts.
- The MSRV is Rust 1.93 (edition 2024) and rises only in minor releases, never
  in patch releases.
- Public Issues, PRs, commits, and docs must stand alone without private host
  aliases or local planning references.
