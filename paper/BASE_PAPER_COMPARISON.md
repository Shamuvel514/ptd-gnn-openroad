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
