"""TODO
----
- install jax (no need for flax since no gradient descent)
- implement agent.model as a neural network
- manage the keys for rng properly
- replace threshold_gen with a jax.Array, so that it can be passed
as input to Agent.model; note that first check the asymptotic
distribution of the maximum so that the distribution can be reduced
to a handful of relevant parameters
"""

from typing import List
import jax.random as jrd
import jax.numpy as jnp
from jax import Array

class Aquifer:
    """A water pool.
    
    Parameters
    ----------
    K : float
        Aquifer carrying capacity
    r : float
        Natural replenishment linear rate
    
    Attributes
    ----------
    w : float
        current water level
    """

    def __init__(self, K: float, r: float):
        self.K = K
        self.r = r
        self.w = K

    def evolve(self, q: float):
        """Updates the water level for one time step.

        Parameters
        ----------
        q : float
            total amount of extracted water
        """
        self.w = min( self.K, max(0, self.w + self.r - q) )

class Agent:
    """An agent returns the excess amount of water to draw.
    It takes as input the minimal amount to draw, the current water level
    and the distribution of minimal amounts in the population.

    Parameters
    ----------
    model : flax.Module
        the neural network used to take the agent's decision
    threshold_gen : Callable
        a map from [0, 1] to the set of possible values for the
        survival threshold
    
    Attributes
    ----------
    m : float
        the current survival threshold
    """

    def __init__(self, key: int, model, threshold_gen):
        self.key = key
        self.model = model
        self.threshold_gen = threshold_gen
        self.m: float = 0

    def new_threshold(self):
        """Updates the survival threshold."""
        self.m = self.threshold_gen(
            jrd.uniform(
                key=self.key,
                shape=(1,),
                minval=0,
                maxval=1
            )
        )

    def decision(self, w : float):
        """Returns the amount of water the agent wants to draw.
        """
        return self.m + self.model(w, self.m, self.threshold_gen)

class Population:
    """A population of agents.
    
    These agents draw water simultaneously from a shared pool.

    Parameters
    ----------
    key : int
        for rng
    N : int
        the number of agents
    T : int
        the number of time steps in an evolutionary step
        (maximum duration of a generation)
    pool : Aquifer
        the shared water pool
    """

    def __init__(self,
        key: int,
        N: int,
        T: int,
        pool: Aquifer,
        agents: List[Agent]
    ):
        self.key = key
        self.N = N
        self.T = T
        self.pool = pool
        self.agents = agents

    def evolve(self):
        """Performs one evolutionary step on the population.
        """
        # agents and pool dynamics
        for _ in range(self.T):
            self.forward()

        # evolutionary dynamics:
        # - if at least one agent has died, remove the most greedy agent
        # at the time of the death
        # - if no agent died, remove the least successful agent (
        # so the least greedy)
        if self.stopGen:
            pass
        else:
            pass

    def forward(self):
        """Simulates one time step of the current generation of agents.

        A time step consists, for each agent, in deciding which amount to draw,
        then to draw it and then to check whether an agent has died.
        """
        total_q = 0
        for agent in self.agents:
            # generate the minimal amount the agent
            # has to draw in order to survive
            agent.new_threshold()

            # let the agent take their decision (eventually store it)
            q = agent.decision()

            total_q += q
        
        # update the water level
        self.pool.evolve(total_q)

        # the current generation stops here if the water level has dropped
        # to zero
        if self.pool == 0:
            self.stopGen = True
