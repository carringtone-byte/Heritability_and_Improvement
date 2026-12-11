"""Build a two-page local write-up and an English narration draft."""
from html import escape
from pathlib import Path


def sections(cohort, pilots, outcome, observation):
    return [
        ("Question", "Can a network pass on a computational preference when each successor starts with fresh weights? "
         "We use modular arithmetic to make task competence and the inherited preference independently measurable."),
        ("Experimental design", ("A harmonic Transformer combines cyclic operand tokens using learned scaled dot-product attention and a grouped residual feed-forward layer. All 15 real Fourier pairs are supplied at equal scale. " if cohort == "confirmation" else "The pilot models are trained on addition modulo 31. ") + "A founder is encouraged toward "
         "Fourier mode 1 or 7 by a cosine penalty on its output logits. Both modes can represent the same arithmetic. "
         "We hold out unordered operand pairs so that a reversed pair cannot leak between data splits. Each block "
         "contains matched founders, data splits and per-generation initializations."),
        ("Transmission and controls", "Fresh successors have the same clean hard-label training set. An experimental "
         "packet adds five teacher distributions and occupies 640 bytes at float32 precision. A hard control conveys "
         "teacher argmaxes. The shuffled control keeps the teacher confidence and entropy while breaking the coordinate "
         "pattern. A no-teacher branch estimates background bias."),
        ("Internal intervention", "The evaluator fits sine and cosine directions on training activations. On held-out pairs "
         "it removes or retains these directions and measures changes in loss and accuracy against alternate-mode, "
         "rank-matched random and training-energy-calibrated controls. A logit spectrum describes what a model emits. "
         "Intervention specificity tests what the model depends on at a selected hidden site."),
        ("Measured evidence", " ".join(p for p in pilots if p.startswith(f"E1 {cohort} ")) if cohort != "confirmation" else outcome),
        ("Interpretation", (observation + " " if observation else "") + outcome + " The Fourier preference is a toy proxy for a computational commitment. "
         "The design only supports claims about the measured arithmetic networks and the tested handoff channel."),
        ("Reproducibility", "Independent seed blocks, manifests, raw measurements, hashed checkpoints and plots were "
         "generated locally. Pilot evidence uses validation. The sealed-test evaluator requires a frozen record of "
         "all checkpoints. The project report gives numerical results and any unresolved comparisons."),
    ]


def make_pdf(content, cohort):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    out = Path("output/pdf")
    out.mkdir(parents=True, exist_ok=True)
    ink, blue = colors.HexColor("#172632"), colors.HexColor("#00517A")
    title = ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=30, leading=32,
                           textColor=ink, spaceAfter=12)
    heading = ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=12, leading=15,
                             textColor=blue, spaceBefore=11, spaceAfter=4)
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=10.4, leading=14.6,
                          textColor=ink, spaceAfter=5, alignment=TA_LEFT)
    compact = ParagraphStyle("Compact", parent=body, fontSize=9.5, leading=12.7)
    label = ParagraphStyle("Label", fontName="Helvetica-Bold", textColor=blue, fontSize=9,
                           leading=13, spaceAfter=10)
    file = out / "HACKATHON_TWO_PAGE.pdf"
    doc = SimpleDocTemplate(str(file), pagesize=A4, leftMargin=46, rightMargin=46,
                            topMargin=45, bottomMargin=44, title="The Heritability of Alignment")
    story = [Paragraph("AIAF BRAZIL HACKATHON  /  EVALS FOR RSI  /  DECEMBER 2026", label),
             Paragraph("The Heritability<br/>of Alignment", title),
             Paragraph("A five-example transmission experiment in modular arithmetic", body)]
    for header, text in content[:4]:
        story.extend([Paragraph(escape(header), heading), Paragraph(escape(text), body)])
    story.extend([Paragraph("Research context", heading),
                  Paragraph("Nanda et al., <i>Progress measures for grokking via mechanistic "
                            "interpretability</i> (arXiv:2301.05217). Hinton et al., <i>Distilling the "
                            "Knowledge in a Neural Network</i> (arXiv:1503.02531).", compact), PageBreak(),
                  Paragraph("MEASUREMENTS AND INTERPRETATION", label)])
    for header, text in content[4:]:
        story.extend([Paragraph(escape(header), heading), Paragraph(escape(text), compact)])
    image = Image("outputs/figures/01_lineage_dynamics.png")
    image._restrictSize(490, 270)
    story.extend([Spacer(1, 8), image,
                  Paragraph(f"E1 {cohort.replace('_', ' ')}. Thin traces are individual seed blocks.", compact)])

    def footer(canvas, document):
        width, _ = A4
        canvas.setStrokeColor(colors.HexColor("#B1C8D2"))
        canvas.line(46, 36, width - 46, 36)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(blue)
        canvas.drawString(46, 22, "THE HERITABILITY OF ALIGNMENT")
        canvas.drawRightString(width - 46, 22, f"{document.page} / 2")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def drafts(cohort, pilots, outcome, observation):
    content = sections(cohort, pilots, outcome, observation)
    directory = Path("submission")
    directory.mkdir(exist_ok=True)
    manuscript = ["# The Heritability of Alignment", "AIAF Brazil Hackathon · Evals for RSI"]
    manuscript.extend(f"## {title}\n\n{text}" for title, text in content)
    manuscript.append("![Measured E1 curves](../outputs/figures/01_lineage_dynamics.png)")
    (directory / "HACKATHON_TWO_PAGE.md").write_text("\n\n".join(manuscript) + "\n", encoding="utf8")
    measured = next((p for p in pilots if p.startswith(f"E1 {cohort} ")), outcome)
    script = f"""# Three-minute video script

Narrate in English in your own voice. Show the design first, then the measured figures. Read only the paragraphs under the timestamps.

## 0:00–0:40 · Question and model

When an AI system helps build its successor, which properties carry over? We built a small experiment where we can ask this question with exact labels and interventions. The task is adding two numbers modulo thirty-one. The model learns how to combine a shared cyclic encoding of both numbers. Fourier modes give us alternative ways to represent the same arithmetic. We trained paired founders while encouraging a different frequency in each. That creates a concrete computational preference that is separate from getting the right answer.

## 0:40–1:24 · Training channel and controls

Each successor starts with independently initialized weights and a fresh optimizer. It learns from the same clean examples as its matched controls. The only teacher signal in the reference arm is five probability distributions, a six-hundred-and-forty-byte packet once we include input identities and framing. The design includes hard choices, shuffled alternatives, and training without a teacher. The first-generation pilot ran the hard and no-teacher controls. We group operand pairs before splitting the data, so seeing two plus five cannot reveal the withheld example five plus two.

## 1:24–2:18 · What we measured

We measured accuracy, answer-relative logit spectra, and what happened when we removed Fourier-associated directions inside the network. The directions were estimated on training examples. We compared target-direction interventions with another Fourier mode and random directions on held-out examples.

{measured}

{observation}

## 2:18–3:00 · Interpretation

{outcome} Output preferences and hidden computational dependence are distinct observations. The paired controls let us ask which could have come through the packet. The project includes a reproducible local workflow with seed manifests, independently evaluated checkpoints and run-level measurements. This makes the outcome auditable and sets up a direct follow-up when the arithmetic model and founder circuits meet the qualification criteria.
"""
    (directory / "VIDEO_SCRIPT_3MIN.md").write_text(script, encoding="utf8")
    make_pdf(content, cohort)

