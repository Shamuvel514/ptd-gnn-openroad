# Proposed Methodology

## Stage 1 - Baseline

Execute the standard ORFS flow using the original
clock constraints and record physical-design metrics.

## Stage 2 - Timing Bayesian Optimization

Use a Gaussian process with a Matern 5/2 kernel
and expected improvement acquisition to search:

- Core utilization
- Placement density
- Setup slack margin

Select a feasible configuration based on measured
setup slack, timing violations, DRC and area.

## Stage 3 - Routing Bayesian Optimization

Retain the selected timing configuration and search
the available routing adjustment parameter.

Accept configurations subject to baseline timing,
area and DRC constraints and the specified timing
tolerance relative to the timing-stage result.

Select a feasible configuration with improved
detailed routed wirelength.

## Stage 4 - Evaluation

Compare the fresh baseline, selected timing
configuration and selected routing configuration.

Report measured results, including missing metrics
and observed trade-offs.

The current BO experiment is separate from the
GNN sizing and buffering pilot.
