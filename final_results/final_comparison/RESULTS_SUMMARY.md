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
