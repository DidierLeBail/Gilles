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

from typing import Callable, Dict, List
from dataclasses import dataclass, field
import jax.random as jrd
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree
import flax.nnx as nnx
import matplotlib.pyplot as plt

class Model(nnx.Module):
    """Simple neural network for agents decision-making.
    
    It returns a number between 0 and 1, interpreted as the percentage
    of the current water level that will be extracted as excess water by the agent.
    Said otherwise, the total amount of water extracted is:
    
    m + w * self(w, m, self.rho)
    
    where $m$ is the survival threshold of the agent,
    $w$ the water level and $rho$ the distribution generating $m$.
    $rho$ is passed to `self` as a couple `(mu, sigma)`.

    Parameters
    ----------
    rngs : flax.nnx.Rngs
        the rng stream used for initializing the module parameters
    rho : jax.Array
        the vector representation of the distribution generating
        the survival thresholds (e.g. min and max val for a uniform distribution,
        or mean and std for a Gaussian distribution);
        rho_frac contains: (m_min / K, m_max / K, r / K)

    Attributes
    ----------
    _input : Array
        the variable holding the full input sent to the neural network;
        it is the concatenation of w (water level), m (survival threshold)
        and rho (survival threshold distribution)
    """

    def __init__(self, rng: nnx.Rngs, rho_frac: Array):
        super().__init__()
        self._input = jnp.zeros(
            shape=(rho_frac.shape[0] + 2)
        )
        self._input = self._input.at[2:].set(rho_frac)
        self.linear1 = nnx.Linear(self._input.shape[0], 40, rngs=rng)
        self.linear2 = nnx.Linear(40, 1, rngs=rng)

    @nnx.jit
    def __call__(self, w_frac: float, m_frac: float) -> float:
        # load the input
        self._input = self._input.at[0].set(w_frac)
        self._input = self._input.at[1].set(m_frac)

        x = self.linear1(self._input)
        x = self.linear2(nnx.relu(x))
        x = jnp.exp(-jnp.abs(x))
        return x[0]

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

    def replenish(self):
        self.w = self.K

class Agent:
    """An agent returns the excess amount of water to draw.
    It takes as input the minimal amount to draw, the current water level
    and the distribution of minimal amounts in the population.

    Parameters
    ----------
    rng : flax.nnx.Rngs
        the rng stream handling the stochastic aspect of self besides the model
    key : int
        the integer used to identify self uniquely within a population
        across generations
    model : flax.nnx.Module
        the neural network used to take the agent's decision
    threshold_gen : Callable
        a map from [0, 1] to the set of possible values for the
        survival threshold
    
    Attributes
    ----------
    m : float
        the current survival threshold
    """

    def __init__(self,
            rng: nnx.Rngs,
            key: int,
            model: Model,
            threshold_gen: Callable
        ):
        self.rng = rng
        self.key = key
        self.model = model
        self.threshold_gen = threshold_gen
        self.m = 0.

    def new_threshold(self):
        """Updates the survival threshold."""
        self.m = self.threshold_gen(
            jrd.uniform(
                key=self.rng.default(),
                shape=(1,),
                minval=0,
                maxval=1
            )
        )[0]

    def decision(self, w : float, K: float):
        """Returns the amount of water the agent wants to draw.
        """
        return self.m + K * self.model(w / K, self.m / w)

    def mutate(self, mut_std: float):
        """Modifies the parameters of the agent.

        Here only the model weights are updated.

        Parameters
        ----------
        mut_std : float
            per-parameter mutation amplitude
        """
        params = nnx.state(self.model, nnx.Param)

        # Flatten all parameters into a single 1D vector
        flat_params, unflatten_fn = ravel_pytree(params)

        # Sample and add the 1D Gaussian vector
        noise = mut_std * jrd.normal(
            self.rng.default(),
            flat_params.shape,
            dtype=flat_params.dtype
        )
        noisy_params = unflatten_fn(flat_params + noise)

        nnx.update(self.model, noisy_params)

@dataclass
class StatsPopulation:
    """Statistics collected during the simulation of the population
    dynamics.
    """

    _has_died: bool = False
    water_level: List[float] = field(default_factory=list)
    water_extracted: List[Dict[int, float]] = field(default_factory=list)
    lifetime: List[int] = field(default_factory=list)

class Population:
    """A population of agents.
    
    These agents draw water simultaneously from a shared pool.

    How to define the fitness of an agent?
    If we consider the total water excess extracted (accumulated over
    time in the same generation), this would invite agents to completely
    deplete the water pool.
    If we consider the total water excess extracted, multiplied by
    -1 if the water pool has been depleted:
    if the pool has not been depleted, this favors the agents
    which have drawn the most water without killing the population.
    If the pool has been depleted, this favors the agents which did not
    draw much out of the pool.
    But if the pool has been depleted, this is likely that at least one
    agent has been greedy and this one will be eliminated.

    Parameters
    ----------
    rng : flax.nnx.Rngs
        rng stream for the pool and evolutionary dynamics
    N : int
        the number of agents
    T : int
        the number of time steps in an evolutionary step
        (maximum duration of a generation)
    pool : Aquifer
        the shared water pool
    agents : Dict[int, Agent]
        the current generation of agents;
        this dictionary is updated across generations
    mut_std : float
        per-parameter mutation amplitude
    
    Attributes
    ----------
    _lastKey : int
        the maximum value used to identify an agent in the past generations;
        useful when inserting a new agent into the population
    _fitnesses : Dict[int, float]
        maps an agent of the current generation (through its key)
        to its fitness
    """

    def __init__(self,
        rng: nnx.Rngs,
        N: int,
        T: int,
        pool: Aquifer,
        agents: Dict[int, Agent],
        mut_std: float
    ):
        self.rng = rng
        self.N = N
        self.T = T
        self.pool = pool
        self.agents = agents
        self.mut_std = mut_std

        self.nextGeneration = self._nextGenerationBottom2

        self._lastKey = max(self.agents)
        self._fitnesses = {}

    def _nextKey(self):
        self._lastKey += 1
        return self._lastKey

    def _nextGenerationBottom(self):
        """Removes the agent of least fitness.
        
        - take the least successful agent at random among
          the agents of lowest fitness (they may be several agents)
        - replace it with an agent chosen at random
        - mutate the new agent
        """
        agentToReplace = self.agents[min(
            self._fitnesses, key=lambda el: self._fitnesses[el]
        )]

        refAgent = self.agents[jrd.choice(
            key=self.rng.default(),
            a=jnp.array([key for key in self.agents if key != agentToReplace.key]),
            shape=(1,)
        ).item()]

        newAgent = Agent(
            rng=agentToReplace.rng,
            key=self._nextKey(),
            model=nnx.clone(refAgent.model, arrays=True),
            threshold_gen=refAgent.threshold_gen
        )
        del self.agents[agentToReplace.key]
        self.agents[newAgent.key] = newAgent

        # mutate all agents
        # self.agents[newAgent.key].mutate(self.mut_std)
        for key in self.agents:
            self.agents[key].mutate(self.mut_std)

    def _nextGenerationBottom2(self):
        """Mutates the agent of least fitness.
        """
        agentToMutateKey = min(
            self._fitnesses, key=lambda el: self._fitnesses[el]
        )
        self.agents[agentToMutateKey].mutate(self.mut_std)

    def _nextGenerationTop(self):
        """Keeps the agents of highest fitness."""

    def evolve(self, stats: StatsPopulation):
        """Performs one evolutionary step on the population.
        """
        stats._has_died = False
        self._fitnesses = {key: 0 for key in self.agents}
        self.pool.replenish()
        stats.water_level.append(pool.w)

        # agents and pool dynamics
        for t in range(self.T):
            stats = self.forward(stats)
            if stats._has_died:
                for i, val in self._fitnesses.items():
                    self._fitnesses[i] = -val
                break
        stats.lifetime.append(t)

        # evolutionary dynamics
        self.nextGeneration()
        
        return stats

    def forward(self, stats: StatsPopulation):
        """Simulates one time step of the current generation of agents.

        A time step consists, for each agent, in deciding which amount to draw,
        then drawing it and then checking whether an agent has died.
        """
        total_q = 0
        water_extracted = {}
        for i, agent in self.agents.items():
            # generate the minimal amount the agent
            # has to draw in order to survive
            agent.new_threshold()

            # let the agent take their decision
            q = agent.decision(self.pool.w, self.pool.K)

            # update the fitness
            self._fitnesses[i] += q - agent.m

            # collect stats
            water_extracted[i] = q

            total_q += q
        
        # update the water level
        self.pool.evolve(total_q)

        # the current generation stops here if the water level has dropped
        # to zero
        if self.pool.w == 0:
            stats._has_died = True

        stats.water_level.append(pool.w)
        stats.water_extracted.append(water_extracted)
        return stats

if __name__ == "__main__":
    N = 3
    T = 5
    mut_std = 0.1
    K = 20
    r = 10

    # initialize all rng streams, starting from seed 0 (arbitrary):
    # we want one rng stream per agent and one rng stream for the world
    # (evolutionary dynamics and pool)
    seed = 2
    rng_keys = jrd.randint(
        key=jrd.key(seed=seed),
        shape=(N + 1,),
        dtype=jnp.int32,
        minval=0,
        maxval=2e32
    )
    rngs = [nnx.Rngs(int(key)) for key in rng_keys]
    
    pool = Aquifer(
        K=K,
        r=r
    )

    # the distribution rho(m) that generates the survival thresholds
    # this threshold is drawn from the uniform distribution
    # m_min = r / (2 * N)
    # m_max = r / (2 * N)
    m_min = 0
    m_max = 0

    def threshold_gen(x: float):
        return x * (m_max - m_min) + m_min

    # create the agents
    agents = {}
    for i in range(N):
        model = Model(
            rng=rngs[i],
            rho_frac=jnp.array((m_min / K, m_max / K, r / K), dtype=jnp.float32)
        )
        agents[i] = Agent(
            rng=rngs[i],
            key=i,
            model=model,
            threshold_gen=threshold_gen
        )

    pop = Population(
        rng=rngs[-1],
        N=N,
        T=T,
        pool=pool,
        agents=agents,
        mut_std=mut_std
    )

    # nb of evolutionary steps
    n_epochs = 3000

    stats = StatsPopulation()
    for epoch in range(n_epochs):
        stats = pop.evolve(stats)

    # visualize the collected stats:
    # - water level over time for each generation
    # - agent lifetime over generation
    # - water extracted over time by the whole population

    fig, ax = plt.subplots(1, 1)
    ax.set_xlabel("time")
    ax.set_ylabel("water level")
    ax.plot(stats.water_level, '.')

    fig, ax = plt.subplots(1, 1)
    ax.set_xlabel("generation")
    ax.set_ylabel("lifetime")
    ax.plot(stats.lifetime, '.')

    fig, ax = plt.subplots(1, 1)
    ax.set_xlabel("time")
    ax.set_ylabel("total water extracted")
    data = [sum(dic.values()) for dic in stats.water_extracted]
    ax.plot(data, '.')
    
    plt.show()
