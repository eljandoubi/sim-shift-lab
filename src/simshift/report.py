"""Turn the campaign's result files into README tables and figures."""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simshift.failure_modes import LABELS
from simshift.files import read_json
from simshift.shifts import FAMILIES, Randomization, cell_name
from simshift.stats import Interval, bootstrap_diff, bootstrap_rate

POLICY_FAMILIES = (
    "ppo-nominal",
    "ppo-dr",
    "bc-mse-n50",
    "bc-mse-n200",
    "bc-flow-n50",
    "bc-flow-n200",
)
TITLES = {
    "ppo-nominal": "PPO",
    "ppo-dr": "PPO + domain randomization",
    "bc-mse-n50": "BC-MSE, 50 demos",
    "bc-mse-n200": "BC-MSE, 200 demos",
    "bc-flow-n50": "BC-FM, 50 demos",
    "bc-flow-n200": "BC-FM, 200 demos",
    "expert": "Scripted expert (reference)",
}
# Axis names of the failure chart. The text before the comma of TITLES drops the number of
# demonstrations, and two bars then carry the same name.
SHORT_TITLES = {
    "ppo-nominal": "PPO",
    "ppo-dr": "PPO + DR",
    "bc-mse-n50": "BC-MSE 50",
    "bc-mse-n200": "BC-MSE 200",
    "bc-flow-n50": "BC-FM 50",
    "bc-flow-n200": "BC-FM 200",
    "expert": "expert",
}
FAMILY_TITLES = {
    "friction": "Friction scale",
    "mass": "Cube mass scale",
    "delay": "Action delay (control steps)",
    "action_noise": "Action noise (std)",
    "obs_noise": "Observation noise (std, m)",
}
COMPARISONS = (
    ("ppo-dr", "ppo-nominal", "DR minus nominal PPO"),
    ("bc-flow-n200", "bc-mse-n200", "BC-FM minus BC-MSE, 200 demos"),
    ("bc-flow-n50", "bc-mse-n50", "BC-FM minus BC-MSE, 50 demos"),
    ("ppo-nominal", "bc-mse-n200", "PPO minus BC-MSE, 200 demos"),
    ("ppo-nominal", "bc-flow-n200", "PPO minus BC-FM, 200 demos"),
)
OUTCOMES = ("success", *LABELS)
N_BOOT = 2000
NOMINAL_BAR = 0.90  # a family below this at nominal is reported and not tuned on shifted cells


@dataclass
class CampaignData:
    """Outcomes as (training seeds, evaluation episodes) arrays, by policy family and cell."""

    success: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    failures: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    ablation: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)

    def families(self) -> list[str]:
        return [f for f in (*POLICY_FAMILIES, "expert") if f in self.success]


def family_of(policy_id: str) -> str:
    return re.sub(r"-s\d+$", "", policy_id)


def _outcomes(episodes: list[dict[str, Any]]) -> np.ndarray:
    return np.array([float(e["success"]) for e in episodes])


def load_campaign(results_dir: Path) -> CampaignData:
    data = CampaignData()
    rows: dict[str, dict[str, list[np.ndarray]]] = {}
    for path in sorted(results_dir.glob("eval-*.json")):
        record = read_json(path)
        family = family_of(record["policy"])
        for cell, content in record["cells"].items():
            episodes = content["episodes"]
            rows.setdefault(family, {}).setdefault(cell, []).append(_outcomes(episodes))
            counts = data.failures.setdefault(family, {}).setdefault(cell, dict.fromkeys(LABELS, 0))
            for episode in episodes:
                if episode["failure_mode"] is not None:
                    counts[episode["failure_mode"]] += 1
    data.success = {
        family: {cell: np.array(stack) for cell, stack in cells.items()}
        for family, cells in rows.items()
    }
    ablation: dict[str, dict[int, list[np.ndarray]]] = {}
    for path in sorted(results_dir.glob("ablate-*.json")):
        record = read_json(path)
        family = family_of(record["policy"])
        for k, episodes in record["episodes_by_k"].items():
            ablation.setdefault(family, {}).setdefault(int(k), []).append(_outcomes(episodes))
    data.ablation = {
        family: {k: np.array(stack) for k, stack in by_k.items()}
        for family, by_k in ablation.items()
    }
    return data


def _rng(*parts: str) -> np.random.Generator:
    """A generator that depends only on the names, so a table is the same every time."""
    return np.random.default_rng(zlib.crc32("/".join(parts).encode()))


def rate(data: CampaignData, family: str, cell: str) -> Interval:
    return bootstrap_rate(data.success[family][cell], N_BOOT, rng=_rng(family, cell))


def difference(data: CampaignData, left: str, right: str, cell: str) -> Interval:
    return bootstrap_diff(
        data.success[left][cell], data.success[right][cell], N_BOOT, rng=_rng(left, right, cell)
    )


def _fmt(interval: Interval) -> str:
    return f"{interval.mean:.2f} ({interval.low:.2f}, {interval.high:.2f})"


def _fmt_diff(interval: Interval) -> str:
    text = f"{interval.mean:+.2f} ({interval.low:+.2f}, {interval.high:+.2f})"
    return f"**{text}**" if interval.excludes_zero() else text


def success_tables(data: CampaignData) -> str:
    """One table per shift family: success of every policy family at every level."""
    randomization = Randomization()
    blocks = []
    for family, (_, levels) in FAMILIES.items():
        heads = [
            f"{level:g}" + ("" if randomization.covers(family, level) else "*") for level in levels
        ]
        lines = [
            f"**{FAMILY_TITLES[family]}**",
            "",
            "| Policy | " + " | ".join(heads) + " |",
            "|---|" + "---|" * len(levels),
        ]
        for policy in data.families():
            cells = [rate(data, policy, cell_name(family, level)) for level in levels]
            lines.append(f"| {TITLES[policy]} | " + " | ".join(_fmt(c) for c in cells) + " |")
        blocks.append("\n".join(lines))
    note = (
        "Success rate: mean over training seeds, with a 95% bootstrap interval that resamples "
        "seeds and episodes. The level equal to nominal is the nominal cell. A star marks a "
        "level outside the range domain randomization trained on."
    )
    return "\n\n".join(blocks) + "\n\n" + note


def _cell_names() -> list[str]:
    names = ["nominal"]
    for family, (_, levels) in FAMILIES.items():
        names += [
            cell_name(family, level) for level in levels if cell_name(family, level) != "nominal"
        ]
    return names


def difference_table(data: CampaignData) -> str:
    cells = [name for name in _cell_names() if name in data.success.get("ppo-nominal", {})]
    present = [c for c in COMPARISONS if c[0] in data.success and c[1] in data.success]
    lines = [
        "| Cell | " + " | ".join(title for _, _, title in present) + " |",
        "|---|" + "---|" * len(present),
    ]
    for cell in cells:
        values = [_fmt_diff(difference(data, left, right, cell)) for left, right, _ in present]
        lines.append(f"| {cell} | " + " | ".join(values) + " |")
    note = (
        "Paired differences in success rate on the same episodes. Bold: the interval excludes "
        "zero. The intervals are uncorrected for the number of comparisons."
    )
    return "\n".join(lines) + "\n\n" + note


def verdicts(data: CampaignData) -> dict[str, Any]:
    """The three falsifiers, evaluated on the data."""
    result: dict[str, Any] = {}
    if "ppo-dr" in data.success and "ppo-nominal" in data.success:
        wins = []
        for family, (_, levels) in FAMILIES.items():
            for level in levels:
                name = cell_name(family, level)
                if name != "nominal" and difference(data, "ppo-dr", "ppo-nominal", name).low > 0:
                    wins.append(family)
                    break
        result["dr_families_with_gain"] = wins
        result["dr_claim_holds"] = len(wins) >= 2
    for size in (50, 200):
        mse, flow = f"bc-mse-n{size}", f"bc-flow-n{size}"
        if mse in data.success and flow in data.success:
            cells = [c for c in _cell_names() if c in data.success[mse]]
            result[f"fm_vs_mse_n{size}_cells_with_gap"] = [
                c for c in cells if difference(data, flow, mse, c).excludes_zero()
            ]
    result["nominal_success"] = {
        f: float(data.success[f]["nominal"].mean())
        for f in data.families()
        if "nominal" in data.success[f]
    }
    return result


def verdict_text(data: CampaignData) -> str:
    v = verdicts(data)
    lines = []
    if "dr_claim_holds" in v:
        families = ", ".join(v["dr_families_with_gain"]) or "none"
        lines.append(
            f"- Domain randomization: the paired difference to nominal PPO excludes zero in "
            f"{len(v['dr_families_with_gain'])} of {len(FAMILIES)} shift families ({families}); "
            f"the claim needs two, so it {'holds' if v['dr_claim_holds'] else 'fails'}."
        )
    for size in (50, 200):
        gap = v.get(f"fm_vs_mse_n{size}_cells_with_gap")
        if gap is not None:
            verdict = "matters" if gap else "does not matter"
            lines.append(
                f"- Flow matching against MSE with {size} demonstrations: the paired interval "
                f"excludes zero in {len(gap)} of {len(_cell_names())} cells, so the objective "
                f"{verdict} here."
            )
    low = [f for f, s in v["nominal_success"].items() if s < NOMINAL_BAR and f != "expert"]
    if low:
        lines.append(
            f"- Families below {NOMINAL_BAR:.2f} at nominal: " + ", ".join(TITLES[f] for f in low)
        )
    else:
        lines.append(f"- Every policy family reaches at least {NOMINAL_BAR:.2f} at nominal.")
    return "\n".join(lines)


def failure_table(data: CampaignData) -> str:
    """Failed episodes by cause, summed over the shifted cells of all shift families."""
    lines = [
        "| Policy | Failed episodes | " + " | ".join(LABELS) + " |",
        "|---|---|" + "---|" * len(LABELS),
    ]
    for policy in data.families():
        totals = dict.fromkeys(LABELS, 0)
        for cell, counts in data.failures[policy].items():
            if cell != "nominal":
                for label, count in counts.items():
                    totals[label] += count
        lines.append(
            f"| {TITLES[policy]} | {sum(totals.values())} | "
            + " | ".join(str(totals[label]) for label in LABELS)
            + " |"
        )
    return "\n".join(lines)


def _ks(data: CampaignData) -> list[int]:
    return sorted({k for by_k in data.ablation.values() for k in by_k})


def flow_steps_table(data: CampaignData) -> str:
    ks = _ks(data)
    lines = ["| Demonstrations | " + " | ".join(f"K={k}" for k in ks) + " |"]
    lines.append("|---|" + "---|" * len(ks))
    for family, by_k in sorted(data.ablation.items()):
        cells = [_fmt(bootstrap_rate(by_k[k], N_BOOT, rng=_rng(family, str(k)))) for k in ks]
        lines.append(f"| {family.rsplit('-n', 1)[-1]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _legend_below(fig: Any, ax: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))


def plot_success(data: CampaignData, path: Path) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(20, 3.6), sharey=True)
    for ax, (family, (_, levels)) in zip(axes, FAMILIES.items(), strict=True):
        positions = np.arange(len(levels))
        for policy in data.families():
            rates = [rate(data, policy, cell_name(family, level)) for level in levels]
            ax.plot(positions, [r.mean for r in rates], marker="o", label=TITLES[policy])
            ax.fill_between(positions, [r.low for r in rates], [r.high for r in rates], alpha=0.12)
        ax.set_xticks(positions, [f"{level:g}" for level in levels])
        ax.set_title(FAMILY_TITLES[family], fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success rate")
    _legend_below(fig, axes[-1])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_failures(data: CampaignData, path: Path) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(20, 3.8), sharey=True)
    policies = data.families()
    for ax, (family, (_, levels)) in zip(axes, FAMILIES.items(), strict=True):
        names = [
            cell_name(family, level) for level in levels if cell_name(family, level) != "nominal"
        ]
        shares = np.zeros((len(policies), len(OUTCOMES)))
        for i, policy in enumerate(policies):
            total = 0
            for name in names:
                outcomes = data.success[policy][name]
                shares[i, 0] += outcomes.sum()
                total += outcomes.size
                for j, label in enumerate(LABELS, start=1):
                    shares[i, j] += data.failures[policy][name][label]
            shares[i] /= total
        bottom = np.zeros(len(policies))
        for j, outcome in enumerate(OUTCOMES):
            ax.bar(range(len(policies)), shares[:, j], bottom=bottom, label=outcome)
            bottom += shares[:, j]
        ax.set_xticks(
            range(len(policies)),
            [SHORT_TITLES[p] for p in policies],
            rotation=60,
            ha="right",
            fontsize=7,
        )
        ax.set_title(FAMILY_TITLES[family], fontsize=9)
    axes[0].set_ylabel("share of episodes (shifted cells)")
    _legend_below(fig, axes[-1])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_flow_steps(data: CampaignData, path: Path) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ks = _ks(data)
    for family, by_k in sorted(data.ablation.items()):
        rates = [bootstrap_rate(by_k[k], N_BOOT, rng=_rng(family, str(k))) for k in ks]
        label = family.rsplit("-n", 1)[-1] + " demos"
        ax.plot(ks, [r.mean for r in rates], marker="o", label=label)
        ax.fill_between(ks, [r.low for r in rates], [r.high for r in rates], alpha=0.15)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("Euler steps K")
    ax.set_ylabel("nominal success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


PILOT_ORDER = {"ppo_pilot": 0, "expert_pilot": 1, "bc_pilot": 2}


def _pilot_policy(record: dict[str, Any]) -> str:
    if record["kind"] == "ppo_pilot":
        return "PPO"
    if record["kind"] == "expert_pilot":
        return "Scripted expert"
    return "BC-FM" if record["bc"]["kind"] == "flow" else "BC-MSE"


def _randomization_text(ranges: dict[str, Any]) -> str:
    return (
        f"friction {ranges['friction_range'][0]:g} to {ranges['friction_range'][1]:g}, "
        f"mass {ranges['mass_range'][0]:g} to {ranges['mass_range'][1]:g}, "
        f"delay up to {max(ranges['delays'])}, action noise up to {ranges['action_noise_max']:g}, "
        f"observation noise up to {ranges['obs_noise_max']:g} m"
    )


def _pilot_setting(record: dict[str, Any]) -> str:
    if record["kind"] == "expert_pilot":
        noise = record.get("shift", {}).get("obs_noise_std", 0.0)
        return "no training" + (f", observation noise {noise:g} m" if noise else "")
    if record["kind"] == "ppo_pilot":
        cfg = record["ppo"]
        std = math.exp(cfg["init_log_std"])
        text = (
            f"{cfg['total_steps'] // 1000}k steps, {cfg['num_envs']} workers, initial std {std:.2f}"
        )
        if record.get("randomization"):
            text += f", domain randomization ({_randomization_text(record['randomization'])})"
        return text
    cfg = record["bc"]
    parts = [f"{record['demonstrations']['count']} demos", f"{cfg['train_steps']} steps"]
    if cfg["horizon"] != 8 or cfg["execute"] != 4:
        parts.append(f"chunk {cfg['horizon']}/{cfg['execute']}")
    if not cfg.get("normalize", True):
        parts.append("raw inputs")
    return ", ".join(parts)


def pilot_table(pilot_dir: Path) -> str:
    """One row per recorded pilot, failures included, PPO first."""
    records = [read_json(path) for path in sorted(pilot_dir.glob("*.json"))]
    records.sort(key=lambda r: (PILOT_ORDER[r["kind"]], r["name"]))
    lines = [
        "| Pilot | Policy | Variant | Setting | Nominal success | Expert on the same episodes |",
        "|---|---|---|---|---|---|",
    ]
    for record in records:
        outcomes = np.array([float(e["success"]) for e in record["eval"]["episodes_detail"]])
        interval = bootstrap_rate(outcomes, N_BOOT, rng=_rng(record["name"]))
        expert = record.get("expert_success_rate")
        lines.append(
            f"| {record['name']} | {_pilot_policy(record)} | {record['variant']} | "
            f"{_pilot_setting(record)} | {_fmt(interval)} | "
            f"{'' if expert is None else f'{expert:.2f}'} |"
        )
    if not records:
        return "\n".join(lines)
    trained = {r["seed"] for r in records if r["kind"] != "expert_pilot"}
    seeds = ", ".join(str(s) for s in sorted(trained))
    counts = ", ".join(str(n) for n in sorted({len(r["eval"]["episodes_detail"]) for r in records}))
    note = (
        f"Training seed {seeds}; {counts} nominal evaluation episodes each; the interval "
        "resamples episodes only."
    )
    return "\n".join(lines) + "\n\n" + note


def build_sections(results_dir: Path, figures_dir: Path) -> dict[str, str]:
    """README sections keyed by name; figures are written to `figures_dir` as a side effect."""
    sections = {"pilots": pilot_table(results_dir / "pilot")}
    data = load_campaign(results_dir / "full")
    if not data.success:
        sections["campaign"] = "The full campaign has not been run yet."
        return sections
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_success(data, figures_dir / "success_vs_shift.png")
    plot_failures(data, figures_dir / "failure_modes.png")
    sections["campaign"] = "\n\n".join(
        [
            success_tables(data),
            "![success against shift level](results/figures/success_vs_shift.png)",
            "Paired differences:\n\n" + difference_table(data),
            "Failure causes in the shifted cells:\n\n" + failure_table(data),
            "![failure modes](results/figures/failure_modes.png)",
            "Falsifiers, as stated above:\n\n" + verdict_text(data),
        ]
    )
    if data.ablation:
        plot_flow_steps(data, figures_dir / "flow_steps.png")
        sections["campaign"] += (
            "\n\nFlow-matching Euler steps (nominal, mean over seeds):\n\n"
            + flow_steps_table(data)
            + "\n\n![success against Euler steps](results/figures/flow_steps.png)"
        )
    return sections


def replace_section(readme: str, name: str, content: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(\n<!-- {name}:end -->)", re.S)
    if not pattern.search(readme):
        raise ValueError(f"README has no markers for {name!r}")
    return pattern.sub(lambda m: m.group(1) + content + m.group(2), readme)
