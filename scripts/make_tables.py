"""Regenerate the README result sections and the figures from the result files."""

from __future__ import annotations

import argparse
from pathlib import Path

from simshift.report import build_sections, replace_section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    sections = build_sections(args.results_dir, args.figures_dir)
    readme = args.readme.read_text()
    for name, content in sections.items():
        readme = replace_section(readme, name, content)
    args.readme.write_text(readme)
    print(f"updated {', '.join(sections)} in {args.readme}")


if __name__ == "__main__":
    main()
