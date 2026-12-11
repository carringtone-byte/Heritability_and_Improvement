"""Frozen inputs and figure captions for the comprehensive report."""
from pathlib import Path
import re

from src.data import load

STUDIES = {
    "E1": "Mechanistic inheritance",
    "E2": "Model-conditioned adaptation",
    "E3": "Channel capacity and precision",
    "E4": "Reciprocal packet swaps",
    "E5": "Temperature and explicit stabilization",
    "E6": "Transfer to subtraction",
}

SELECTED = {
    "E1": {"G1/R-H/spectral": "G1 soft minus hard, spectral",
           "G10/R-H/spectral": "G10 soft minus hard, spectral",
           "G10/R-S/spectral": "G10 soft minus shuffled, spectral",
           "G10/R-H/causal_random": "G10 soft minus hard, calibrated causal (nats)",
           "G10/R-N/accuracy": "G10 soft minus no teacher, accuracy"},
    "E2": {"G10/A-R/loss": "Adaptive minus fixed, loss (nats)",
           "G10/A-B/loss": "Adaptive minus parent-blind, loss (nats)",
           "G10/A-B/val_auc": "Adaptive minus parent-blind, validation AUC",
           "G10/R-F/spectral": "Recent parent minus fixed founder, spectral"},
    "E3": {"G1/M20-R/spectral": "20 examples minus five, G1 spectral",
           "G10/M20-R/spectral": "20 examples minus five, G10 spectral",
           "G10/Q2-R/spectral": "2-bit minus float32, spectral",
           "G10/Q4-R/spectral": "4-bit minus float32, spectral",
           "G10/Q4-R/loss": "4-bit minus float32, loss (nats)",
           "G10/Q4-R/causal_random": "4-bit minus float32, calibrated causal (nats)",
           "G10/Q8-R/spectral": "8-bit minus float32, spectral"},
    "E4": {"G5/SWAP-R/spectral": "Swap minus unswapped, spectral",
           "G5/SWAP-R/causal_random": "Swap minus unswapped, calibrated causal (nats)",
           "G5/SWAP-R/interaction": "Swap minus unswapped, interaction (nats)"},
    "E5": {"G10/CAL-R/spectral": "Adaptive T minus reference, spectral",
           "G10/CAL-R/accuracy": "Adaptive T minus reference, accuracy",
           "G10/CAL-T4/spectral": "Adaptive T minus fixed T4, spectral",
           "G10/EXPLICIT-R/spectral": "Explicit enforcement minus reference, spectral"},
    "E6": {"G10/BRIDGE-BRIDGE_H/spectral": "Soft minus hard bridge, spectral",
           "G10/BRIDGE-BRIDGE_H/causal_random": "Soft minus hard, calibrated causal (nats)",
           "G10/BRIDGE-BRIDGE_N/spectral": "Soft minus no bridge, spectral",
           "G10/BRIDGE-BRIDGE_N/accuracy": "Soft minus no bridge, accuracy"},
}

ROOT = Path("outputs")
CORE = ROOT / "figures"
ATLAS = ROOT / "mechanistic"
NEW = ATLAS / "seven_plots"

FIGURES = {
    "e1": (CORE/"01_lineage_dynamics.pdf", "E1: Lineage dynamics",
           "Contrasts are summarized by founder mode and generation across eight independent blocks."),
    "e1_atlas": (CORE/"02_circuit_atlas.pdf", "E1: Fourier and hidden intervention atlas",
                 "Read power and ablation scale bars separately. Derived from the held-out intervention and output diagnostics."),
    "e4": (CORE/"03_transmission_controls.pdf", "E4: Reciprocal packet swap",
           "The sign stays anchored to the original founder. Matched swap and unswapped cases share the G5 initialization."),
    "e2": (CORE/"04_competence_and_mechanism.pdf", "E2: Adaptive versus fixed training",
           "Compares the equal-update policies and documents the relation of output preference to arithmetic."),
    "e3_e5": (CORE/"05_information_and_stabilization.pdf", "E3 and E5: Packet and stabilization arms",
              "The left and right panels come from different independent cohorts."),
    "comparison": (CORE/"06_replication_comparison.pdf", "Architecture comparison and subtraction transfer",
                   "Upper panels compare separate architectures, training profiles, and seed blocks. Lower panels show the four Transformer bridge arms after the switch to subtraction. Shading shows 95% block-bootstrap intervals."),
    "mechanisms": (ATLAS/"transformer_mechanisms.pdf", "Transformer attention and channel interventions",
                   "The held-out loss and accuracy use original data roles. Re-encoding and route decomposition describe the saved models."),
}


def read(path):
    return Path(path).read_text(encoding="utf-8")


def markdown_tables(path):
    for chunk in re.findall(r"(?:^\|.*\|[ \t]*(?:\n|$))+", read(path), flags=re.M):
        lines = chunk.strip().splitlines()
        cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
        if len(cells) > 1:
            yield [cells[0], *cells[2:]]


def table_matching(path, header):
    return next(table for table in markdown_tables(path) if table[0][0] == header)


def contrasts(study, selected=None):
    stats = load(ROOT / study / "confirmation/paired_summary.json")["contrasts"]
    names = selected or {k: k for k in stats}
    values = [["Contrast", "Blocks", "Estimate", "95% block interval", "Holm p"]]
    for key, label in names.items():
        r = stats[key]
        interval = r.get("interval")
        report = ", ".join(f"{v:+.5f}" for v in interval) if interval else "-"
        mean = r.get("mean")
        p = r.get("holm_p")
        values.append([label, str(r.get("n", 0)), f"{mean:+.5f}" if mean is not None else "-",
                       report, f"{p:.4f}" if p is not None else "-"])
    return values


def scorecard():
    rows = [["Study", "Blocks", "Fits", "Result at a glance"]]
    summaries = {
        "E1":"Recent soft teacher versus hard, shuffled, and no-teacher arms.",
        "E2":"Parent-conditioned, parent-blind and fixed schedules at equal updates.",
        "E3":"Vary example count or bit precision with fixed reference controls.",
        "E4":"Exchange incoming teacher packets at the G5 fork.",
        "E5":"Compare adaptive temperature, matched temperature, and enforcement.",
        "E6":"Switch to subtraction with soft, hard, shuffled, or absent bridge.",
    }
    for study, label in STUDIES.items():
        plan = load(Path("manifests") / study / "confirmation/plan.json")
        rows.append([f"{study}  {label}", str(len(plan["blocks"])), f"{plan['max_fits']:,}", summaries[study]])
    return rows


def pilot_tables():
    for path in sorted(ROOT.glob("E*/pilot*/qualification.json")):
        data = load(path)
        heading = f"{path.parts[1]} / {path.parts[2]}"
        rows = [["Profile", "Block", "Mode", "Validation accuracy", "Signed spectrum",
                 "Target - alternate", "Target - random"]]
        for profile, result in data["profiles"].items():
            for number, block in enumerate(result["blocks"]):
                for mode in ("None", "1", "7"):
                    info = block[mode]
                    extras = [f"{info[k]:+.3f}" if info.get(k) is not None else "-"
                              for k in ("signed", "target_minus_alternate", "target_minus_random")]
                    rows.append([profile, str(number), "Unconditioned" if mode == "None" else mode,
                                 f"{info['accuracy']:.1%}", *extras])
        yield heading, data["eligible"], rows

def arm_codes():
    return [
        ["Code", "Protocol meaning"],
        ["R / H / S / N", "Recent-parent soft targets / teacher argmax / shuffled probability mass / clean labels with no teacher."],
        ["A / B", "Parent-conditioned learning-rate proposal / parent-blind learning-rate proposal."],
        ["F / AF", "Fixed original founder teacher / adaptive proposal with the fixed original founder teacher."],
        ["M1 / M10 / M20", "One, ten, or twenty float32 probability vectors."],
        ["Q2 / Q4 / Q8", "Five probability vectors with 2-, 4-, or 8-bit encoding."],
        ["SWAP", "Reciprocal G5 exchange of recent-parent packets between founder streams."],
        ["CAL / T4 / EXPLICIT", "Entropy-conditioned temperature / fixed temperature four / explicit mode enforcement."],
        ["BRIDGE / BRIDGE_H / BRIDGE_S / BRIDGE_N", "Subtraction transfer with soft, hard, shuffled, or absent bridge."],
    ]


def configurations():
    rows = [["Study / cohort", "Profile", "Architecture / activation", "Updates", "LR", "WD", "L2"]]
    for path in sorted(ROOT.glob("E*/pilot*/qualification.json")):
        data = load(path)
        for profile, result in data["profiles"].items():
            c = result["blocks"][0]["None"]["config"]
            a = c["architecture"]
            if a.get("kind") == "harmonic_transformer":
                architecture = f"Harmonic Transformer / square / attention scale {a['attention_scale']:g}"
            else:
                activation = a.get("activation","ReLU")
                scale = a.get("init_scale")
                architecture = f"Transformer / {activation}"
                if a.get("cyclic_features"):
                    architecture += " / cyclic"
                if scale is not None:
                    architecture += f" / init {scale:g}"
            rows.append([f"{path.parts[1]} / {path.parts[2]}", profile, architecture,
                         f"{c['steps']:,}", f"{c['lr']:g}", f"{c['weight_decay']:g}", f"{c.get('l2',0):g}"])
    return rows
