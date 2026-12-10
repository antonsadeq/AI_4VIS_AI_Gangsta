# GenAI reflection — Phase I

**Team AI Gangsta · Anton Sadeq.
Generally, AI helped in polishing most of the writings in this submission (codes/explainations). Below a detailed overview of the GenAI reflection and the general usage of AI in this submission. 

## What was done by whom

| Component | Done by | How it was validated |
|---|---|---|
| Model, training pipeline, dataset preparation | **me, before the course already** | — |
| Choice of model, scope (one model, black box, test split only), the six questions and expectations | **me** | — |
| Inference and evaluation scripts (`scripts/`), ONNX export | **AI wrote, I verified and tested** | scripts had to reproduce the archived test score (mIoU 0.886) exactly; they match within 2e-5 |
| Pre-computed predictions, perturbation runs (`predictions/`) | **AI helped in writing the scripts, I validated, ran and followed the process** | spot-checked panels against the raw images |
| Analyses and figures in the notebook | **AI proposed the chart form and implemented; I chose and redirected** | every figure was recommened by the AI, choosen by me; every claim in a title had to match a number printed by the code |
| Interpretation of the findings | **AI proposed, I accepted or rejected** | one AI interpretation (unannotated seedlings) was tested and retracted, see below |
| Text of the notebook, README and these two files | **AI drafted, I edited** | read in full; numbers come from code, not from the text |
| Slides (`presentation/`) | **AI built the deck from the notebook figures to my layout; I set the content and checked every page** | see section 5 |
| Video, presentation | **me**| — |

No AI-generated labels, judgements or attributes enter any result. AI was used to *build and run*
code and to *draft* text, never as a source of data.

## What needed my validation, and why

- **Scores.** AI-written code can be subtly wrong (preprocessing, padding, class order). Rule: nothing
  was analysed until the scripts reproduced the known test score.
- **Data copy.** A look-alike copy of the dataset had crop and weed colours swapped. AI caught it with a
  fingerprint check I asked for; I confirmed on the raw annotations.
- **Figure claims.** Titles were written before the data was inspected twice; both were corrected after
  I asked AI to print the numbers behind each title.
- **Interpretations.** AI generalised "the weed error is partly unannotated seedlings" from one image.
  Tested on the whole test split in the revision: 96 % of the false-plant pixels are boundary dilation.
  The claim is retracted in the notebook (Figure 7).
- **Scope.** AI repeatedly proposed widening (other encoders, six-band model, training-trajectory
  re-run). Rejected: one model studied deeply is the assignment.
- **Priorities.** AI treats every pattern as equally interesting. That small crops called weed matter
  more than a halo of boundary pixels had to come from me, because it comes from the spraying use case.

## Phase II:
Everything was human oriented in this phase, and the whole work was done by me in this phase, that's why it's actually limited, because I had to do everything alone. 

the usage of GenAI in this phase was limited to writing the script I used in this study, then I validate, and changed parts of htese codes to fit my use case, then created the notebook, and the writings there are mostly also done by myself. 

the plans and the whole work in this phase was done by me. 

the readme file was modified by Claude code. 