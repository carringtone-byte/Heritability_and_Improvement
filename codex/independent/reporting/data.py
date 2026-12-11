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
    "e1_dynamics": (CORE / "01_lineage_dynamics.pdf", "E1 lineage dynamics",
        "Founder modes are shown separately across ten generations. Panels distinguish classification accuracy, "
        "founder-signed output power, and the difference from the no-teacher baseline. Lines and uncertainty describe seed blocks."),
    "e2_tradeoff": (CORE / "04_competence_and_mechanism.pdf", "E2 adaptation and within-generation diagnostics",
        "The upper panels compare adaptive and fixed training at equal optimizer updates. The lower panels show "
        "checkpoint gradient cosine and signed output power for one preregistered saved-block example. "
        "The single-block trajectories are diagnostic."),
    "e3_capacity": (CORE / "05_information_and_stabilization.pdf", "E3 packet capacity and E5 stabilization",
        "E3 compares serialized bytes, spectral separation, and accuracy at G1 and G10. "
        "E5 reports G10 separation and accuracy change relative to the recent parent. The dashed line marks the noninferiority margin. "
        "E3 and E5 use independent blocks."),
    "e4_controls": (CORE / "03_transmission_controls.pdf", "E4 original reciprocal swap analysis",
        "Founder signs stay tied to the original stream. Lines connect the unswapped and swapped observations in the same block. "
        "The right panel compares targeted ablation to calibrated random hidden-state removal."),
    "subtraction": (NEW / "07_subtraction_transfer.pdf", "E6 environmental transfer",
        "The vertical line marks the switch to subtraction in the bridge arms. Addition continues in the reference. "
        "Lower panels show cross-entropy and exact native selectivity at the switch, where accuracy is saturated."),
    "route_atlas": (NEW / "02_frequency_routing_atlas.pdf", "Native-to-output frequency routing",
        "The complete-grid energy matrix for each checkpoint is normalized before averaging. Highlighted cells mark the "
        "founder channel at its matching output frequency. Read the common square-root color scale across panels. "
        "E1 and E3 panels use separate confirmatory cohorts."),
    "legacy_atlas": (CORE / "02_circuit_atlas.pdf", "E1 circuit atlas across generations",
        "Power distributions and fitted hidden-frequency ablations are shown for founders and G10 recent-parent children. "
        "Read each generation against its own scale and compare founder modes within rows."),
    "arithmetic": (NEW / "01_inheritance_and_arithmetic.pdf", "Task persistence and declining native-channel dependence",
        "E1 retains accurate arithmetic while dependence on the designated native frequency falls. The answer-shift "
        "intervention tests all task-correct branches or the founder channel alone. Channel removal and channel-only scores "
        "are distinct measures."),
    "swaps": (NEW / "06_reciprocal_teacher_swaps.pdf", "E4 swaps and exact native-channel readouts",
        "The left panel measures output spectrum. The right panel compares exact removal of the original and "
        "alternate native channels. Gray summaries aggregate both mode streams within each matched seed block."),
    "recurrence": (NEW / "03_precision_and_packet_recurrence.pdf", "Quantization, packet recurrence, and robustness",
        "Two-bit and four-bit packets can re-encode exactly while preserving different spectral signals. "
        "Predictive KL measures the KL from the received target distribution to the student's continuous prediction, and noise tests probe local byte stability."),
    "replays": (NEW / "04_counterfactual_packet_replays.pdf", "Counterfactual changes to the incoming packet",
        "Effects are relative to replaying the original four-bit packet at the same fork. Each point is a seed-block "
        "difference after averaging mode streams. A modular frequency remap changes both spectral sign and exact-channel selectivity."),
    "grafts": (NEW / "05_canonical_frame_grafts.pdf", "Canonical-frame gain and readout grafts",
        "Donors exchange components of the task-correct branch after phase-frame alignment. Opposite-operation "
        "components and bias stay with the recipient. The two directions expose dependence on the recipient."),
    "legacy_channel": (ATLAS / "channel_dependence.pdf", "Supplementary view of channel reliance and transfer",
        "E1 exact native-channel ablation and single-channel sufficiency are shown alongside E6 branch energy "
        "and founder-signed power through the algebra switch."),
    "legacy_codec": (ATLAS / "codec_recurrence.pdf", "Supplementary view of recurrence and G10 replays",
        "The upper panels compare spectral retention and exact byte recurrence. The lower panels show absolute "
        "G10 exploratory replay scores and alternate-mode ablation differences."),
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
        "E1":"Small G10 output trace, continued perfect arithmetic, weak selective ablation contrast.",
        "E2":"No clear G10 gain against the parent-blind policy.",
        "E3":"Four-bit recurrence and larger spectral separation at a cross-entropy cost.",
        "E4":"Output signature moves toward the swapped packet donor.",
        "E5":"Adaptive calibration clears accuracy, misses the retention threshold.",
        "E6":"Subtraction learns readily. Soft bridges retain more geometry.",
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
            if a.get("kind") == "bilinear":
                architecture = "Bilinear"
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
