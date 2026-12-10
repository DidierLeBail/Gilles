# Description
We consider a finite population of agents exploiting a common finite shared resource of water.
Water replenishes at a fixed linear rate.
The agent goal is to draw as much water as possible, while ensuring that each agent survives.
An agent dies as soon as the amount of water pulled is less than some survival threshold.

At each time step, agents draw their water simultaneously.
To determine the amount they should pull, they have access to their
own survival threshold, the current water level and the distribution
generating the survival thresholds.

The decision is taken by a neural network, each agent having a separate network.
This allows heterogeneity to eventually emerge in the population.
The update of the neural networks follows evolutionary dynamics, to mimic
what would happen in a population of human farmers across centuries.

If the generation has died prematurely, the most greedy agent is removed from the population.
Otherwise, the less successful agent is removed.


# Install
pass
