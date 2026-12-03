# Dormant modules recorded one card at a time

A dormant module is a module under `hermes_cli`, `gateway`, `tools`, `agent` or
`cron` that nothing imports yet. `tests/test_fork_freeze.py` wants each one on
the recorded list, with the SHA-256 of its bytes.

A card that adds such a module records it here, in a file of its own, and does
not touch `tests/fork_freeze/dormant_modules.json`:

- The file holds one JSON object with exactly one entry:
  `{"<repository path>": "<SHA-256 of the module>"}`.
- Its name is the repository path with each `/` replaced by `__`, followed by
  `.json`. For `hermes_cli/release_owner_app_build.py` the file is
  `hermes_cli__release_owner_app_build.py.json`.
- A path is recorded once: either here or in the main file, never both.

The recorded list is the main file together with every `*.json` file in this
folder. When the module is imported by live code, or changes, the entry has to
change with it.

An upstream sync runs `scripts/fork_dormant_modules.py`. It writes the whole
computed list into `tests/fork_freeze/dormant_modules.json` and then removes
each `*.json` file in this folder, so the folder is folded into the main file.
This README stays.
