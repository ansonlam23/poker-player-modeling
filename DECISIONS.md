# Decisions

Calls made along the way without stopping to ask, with one line of why. Newest at the bottom.

- **Python 3.12 managed by uv.** PokerKit needs 3.11+ and current numpy needs 3.12+; 3.12 has wheels for everything used here, and `uv.lock` pins the exact versions.
- **Gradient boosting is scikit-learn's `HistGradientBoostingClassifier`, not LightGBM.** LightGBM's macOS wheel needs Homebrew's `libomp`, which on macOS 14 has to compile from source (cmake included). HistGradientBoosting is the same histogram GBM idea and ships with scikit-learn, so the repo runs anywhere with no system libraries.
- **Dataset version: Zenodo record 17136841 (2025-09-16) of "A Dataset of Poker Hand Histories" (concept DOI 10.5281/zenodo.10796885), not the newest record 24632964 (2026-11-28).** The newest version is a single 13.9 GB `.7z` that can't be read in pieces, and this laptop had 19 GB free. The 2025 version is a `.zip`, so the download script pulls only the HandHQ members (about 1.9 GB of the 20 GB archive, the rest is ACPC bot logs) with HTTP range requests.
- **Private data guard.** `scripts/hooks` (enabled with `git config core.hooksPath scripts/hooks`) refuses commits and pushes that include `data/`, any csv/phh/phhs/parquet/zip/7z file, or any text containing a player name or PokerNow id from the local logs. The pre-push hook also runs the tests.
