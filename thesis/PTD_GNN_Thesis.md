# Title Page


AN ADAPTIVE FRAMEWORK FOR IMPROVING
TIMING AND ROUTING IN ASIC PHYSICAL DESIGN

PTD-GNN-OpenROAD

FINAL YEAR PROJECT THESIS DRAFT

Submitted by:
Shamuvel V
Akilan S
Naveenkumar S
Shanmugapriyan N

Under the guidance of:
Dr. AnandKumar

Department of Electronics Engineering
(VLSI Design and Technology)

J.N.N Institute of Engineering

Academic Year 2026-2027


# Acknowledgement


We express our sincere gratitude to our project
guide Dr. AnandKumar for guidance and support
throughout this project.

We thank the Department of Electronics Engineering
and J.N.N Institute of Engineering for supporting
our academic project.


# Abstract


This project investigates timing and routing
optimization in ASIC physical design using
OpenROAD and Bayesian optimization.

A preliminary graph neural network model is
evaluated separately from the optimization flow.

The measured ALU32 results demonstrate a maximum
worst setup slack improvement of 6.52%.

A separate balanced configuration reduces detailed
wirelength by 3.73% and global wirelength by 4.53%,
with 0.14% standard-cell area overhead.

The selected ALU32 configurations maintain zero
setup, hold and DRC violations.

Full integrated GNN-guided optimization remains
unverified.


# Chapter 1 - Introduction


ASIC physical design involves transforming a
logical circuit into a physical layout.

Placement, timing optimization and routing
influence circuit performance and manufacturability.

This project explores an open-source approach
for selecting physical design parameters through
measurement-driven Bayesian optimization.


# Chapter 2 - Literature Survey

# PTD-GNN-OpenROAD: Base Paper Comparison

## Base Paper 1
GNN-based placement optimization guidance
by physical and timing prediction.

Research focus:
- Physical and timing prediction
- GNN-assisted placement optimization
- Gate sizing and buffering guidance

## Base Paper 2
Methodology of resolving design rule checking
violations coupled with fully compatible prediction model.

Research focus:
- DRC prediction
- Pin accessibility
- Routing congestion

## Our Project: PTD-GNN-OpenROAD

- Open-source OpenROAD and OpenSTA integration.
- SKY130HD technology.
- Preliminary GNN prediction model.
- Measurement-driven Bayesian optimization.
- Timing and routing parameter optimization.
- Experimental evaluation on ALU32 and GCD.

## Measured Improvements Against ORFS Baseline

| Metric | Improvement |
|---|---:|
| Maximum worst setup slack gain | 6.52% |
| Balanced detailed wirelength reduction | 3.73% |
| Balanced global wirelength reduction | 4.53% |
| Balanced area overhead | 0.14% |
| Selected ALU32 DRC violations | 0 |

## Contribution

The measured contribution is an open-source
Bayesian optimization extension for timing
and routing parameter selection.

The timing-priority and balanced results represent
separate configurations selected from existing trials.

## Limitations

The full integrated GNN-guided BO framework
has not been experimentally validated.

The published base papers and our implementation
do not share identical experimental conditions.

Therefore, direct numerical superiority over
the base papers cannot be established.

GCD timing closure remains incomplete.


# Chapter 3 - Problem Statement


Physical design parameters influence timing,
wirelength, congestion and standard-cell area.

Manual parameter selection can require repeated
physical design executions.

The project investigates whether Bayesian
optimization can identify configurations that
improve timing and routing relative to an
existing OpenROAD baseline.


# Chapter 4 - Objectives


1. Establish a reproducible OpenROAD baseline.
2. Investigate GNN-based physical design prediction.
3. Optimize timing and routing parameters.
4. Measure slack, wirelength, area and DRC.
5. Compare optimized configurations with baseline.
6. Document limitations and reproducible results.


# Chapter 5 - System Requirements


Software:
- Ubuntu / WSL2
- OpenROAD
- OpenSTA
- OpenROAD Flow Scripts
- Python
- PyTorch and PyTorch Geometric
- Bayesian optimization libraries
- Matplotlib

Technology:
- SKY130HD

Experimental circuits:
- ALU32
- GCD


# Chapter 6 - Methodology


The implemented workflow establishes baseline
physical design measurements and evaluates
candidate timing and routing configurations.

Bayesian optimization uses measured outcomes
to guide parameter selection.

The preliminary GNN pilot investigates sizing
and buffering prediction using physical features.

The GNN pilot and measured BO experiments are
separate evaluations. Their full integration
has not been validated.


# Chapter 7 - Experimental Results

# PTD-GNN-OpenROAD: Final Experimental Summary

## Measured ALU32 Results

| Metric | Baseline | Timing Priority | Balanced |
|---|---:|---:|---:|
| Worst setup slack (ns) | 2.80409 | 2.98686 | 2.86887 |
| Detailed wirelength (um) | 45359 | 44158 | 43669 |
| Global wirelength (um) | 66447 | 64163 | 63438 |
| Standard cell area (um2) | 10217.3 | 10298.6 | 10231.1 |
| DRC violations | 0 | 0 | 0 |

## Key Achievements

- Maximum setup slack gain: 6.52%.
- Balanced detailed wirelength reduction: 3.73%.
- Balanced global wirelength reduction: 4.53%.
- Balanced area overhead: 0.14%.
- Zero DRC violations in selected ALU32 configurations.
- 21 successful BO trials across ALU32 and GCD.

## Experimental Scope

The timing-priority configuration is routing trial 10.
The balanced configuration is timing trial 5.
Both are post-hoc selections from existing BO trials.

## Limitations

The BO results are independent of the GNN pilot.
GCD timing closure remains incomplete.
Full GNN-guided BO validation is incomplete.
Direct superiority over published base papers
has not been established.


# Chapter 8 - GNN Evaluation


The preliminary GNN pilot produced the following
macro-F1 scores on seen GCD data:

Target drive rank: 0.5620
Resize action: 0.3886
Positive buffer stage: 0.5161

Unseen ALU32 target drive rank: 0.1826.

Other unavailable metrics are marked N/A.
These results are preliminary and do not
establish full model generalization.


# Chapter 9 - Testing and Validation


Twenty-one successful Bayesian optimization
trials were recorded across ALU32 and GCD.

The selected ALU32 configurations maintain
zero setup, hold and DRC violations.

GCD setup violations decreased from 69 to 62,
but timing closure remains incomplete.

The AES experiment was stopped and is excluded
from successful experimental results.


# Chapter 10 - Limitations


The full GNN-guided BO framework has not
been experimentally validated.

The timing-priority and balanced configurations
are separate post-hoc selections.

Direct superiority over the published base
papers cannot be established because the
experimental conditions differ.

Unavailable metrics are not fabricated.


# Chapter 11 - Conclusion and Future Scope


The measured results demonstrate that Bayesian
optimization can improve selected timing and
routing outcomes relative to the ALU32 baseline.

Maximum worst setup slack gain: 6.52%.
Balanced detailed wirelength reduction: 3.73%.
Balanced global wirelength reduction: 4.53%.
Balanced area overhead: 0.14%.

Future research may investigate full GNN-guided
optimization, generalization and timing closure.


# References - Manuscript Source

{10}
\bibitem{cao2025ptagnn}
P.~Cao, Z.~Li, and W.~Ding, ``A GNN-based placement optimization guidance framework by physical and timing prediction,'' \emph{Electronics}, vol.~14, no.~2, p.~329, Jan. 2025.
\bibitem{kim2024drc}
S.~Kim, H.~Park, K.~Baek, K.~Choi, and T.~Kim, ``Methodology of resolving design rule checking violations coupled with fully compatible prediction model,'' in \emph{Proc. ISPD}, Taipei, Taiwan, Mar. 2024, pp.~103--111.
\bibitem{zhang2018gce}
Z.~Zhang and M.~Sabuncu, ``Generalized cross entropy loss for training deep neural networks with noisy labels,'' in \emph{Adv. Neural Inf. Process. Syst.}, vol.~31, 2018.
\bibitem{liao2023dreamplace4}
P.~Liao, D.~Guo, Z.~Guo, S.~Liu, Y.~Lin, and B.~Yu, ``DREAMPlace 4.0: Timing-driven placement with momentum-based net weighting and Lagrangian-based refinement,'' \emph{IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst.}, vol.~42, no.~10, pp.~3374--3387, 2023.
\bibitem{nath2022transsizer}
S.~Nath, G.~Pradipta, C.~Hu, T.~Yang, B.~Khailany, and H.~Ren, ``TransSizer: A novel transformer-based fast gate sizer,'' in \emph{Proc. ICCAD}, San Diego, CA, USA, Oct.--Nov. 2022.
\bibitem{liang2023bufformer}
R.~Liang, S.~Nath, A.~Rajaram, J.~Hu, and H.~Ren, ``BufFormer: A generative ML framework for scalable buffering,'' in \emph{Proc. ASP-DAC}, Tokyo, Japan, Jan. 2023.
\bibitem{xie2018routenet}
Z.~Xie, Y.-H. Huang, G.-Q. Fang, H.~Ren, S.-Y. Fang, Y.~Chen, and J.~Hu, ``RouteNet: Routability prediction for mixed-size designs using convolutional neural network,'' in \emph{Proc. ICCAD}, 2018.
\bibitem{velickovic2018gat}
P.~Veli\v{c}kovi\'c, G.~Cucurull, A.~Casanova, A.~Romero, P.~Li\`o, and Y.~Bengio, ``Graph attention networks,'' \emph{arXiv preprint arXiv:1710.10903}, 2018.
\bibitem{openroad_verify}
T.~Ajayi et al., ``Toward an open-source digital flow: First learnings from the OpenROAD project,'' in \emph{Proc. DAC}, 2019, Art. no. 76, doi: 10.1145/3316781.3326334.
\bibitem{brody2022gatv2_verify}
S.~Brody, U.~Alon, and E.~Yahav, ``How attentive are graph attention networks?'' in \emph{Proc. ICLR}, 2022.
\bibitem{knowles2006parego_verify}
J.~Knowles, ``ParEGO: A hybrid algorithm with on-line landscape approximation for expensive multiobjective optimization problems,'' \emph{IEEE Trans. Evol. Comput.}, vol.~10, no.~1, pp.~50--66, Feb. 2006, doi: 10.1109/TEVC.2005.851274.
