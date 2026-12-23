# Research Abstract

This work presents a two-stage Bayesian optimization
framework for timing and routing improvement in ASIC
physical design using OpenROAD Flow Scripts and the
SKY130HD technology platform.

The first optimization stage searches placement and
timing parameters to improve worst setup slack.
The second stage explores routing configuration while
maintaining the specified timing and area constraints.

The framework was evaluated using the ALU32 design
through eleven measured OpenROAD experiments,
including one baseline, six timing optimization trials,
and four routing optimization trials.

The selected configuration improved worst setup slack
from 2.80409 ns to
2.95840 ns, corresponding
to a gain of 0.15431 ns (5.50%).

Detailed routed wirelength decreased by 2.65%,
while global routing wirelength decreased by
4.41%. Standard-cell area increased by
0.80%.

The selected design maintained zero reported setup,
hold and detailed-routing DRC violations.

A separate physical-feature GNN pilot evaluates
gate sizing and buffer insertion predictions.
Full GNN-guided physical optimization and independent
multi-design validation remain future work.
