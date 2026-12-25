# Glossary

Plain-English definitions of technical and game-specific terms used across the Umamusime documentation (`docs/rules.md` and the bot tuning guides).

## Game and Umamusime terms

- **Career:** A single 78-turn playthrough (72 half-months across 3 years, followed by 6 URA Finale turns). It ends either when turn 78 completes or earlier if a scheduled career race is failed.
- **Chance node:** A step in the game where randomness—not the player—chooses the outcome. Each training turn has six chance nodes for support-card placements and, when training has a non-zero fail risk, one chance node for fail/success.
- **Decision turn (decision state):** A turn where the player chooses between resting or training one of the five stats, after that turn's support-card placements have been rolled. Scheduled race turns are not decision turns.
- **Friendship / Rainbow (rainbowed):** Each support card has a friendship gauge from 0 to 100 that rises on successful trainings with that card. At 80 or higher, the card is **rainbowed**, unlocking its friendship bonus multiplier when it appears on its own specialty facility (and extra energy recovery on wit training).
- **OpenSpiel (`pyspiel`):** The game and reinforcement-learning framework Umamusime is built on, providing the game state interface as well as the built-in `DQN` and `MCTSBot` implementations.
- **Race gate / soft fail:** A minimum speed and stamina requirement checked on a scheduled career race turn. Falling short on either stat is a **soft fail**, ending the career immediately.
- **Specialty priority:** A support-card stat that increases the probability of that card showing up at the training facility matching its main stat.
- **Summer camp:** Turns in Early July through Late August of Years 2 and 3 where every training facility temporarily behaves as level 5.
- **Terminal state:** The end of a career—either completing all 78 turns or stopping early on a failed race—where no more moves can be made.
- **UmaGrowth:** Per-stat percentage growth bonuses belonging to the trainee (for example, Mihono Bourbon's +20% stamina and +10% power growth) that multiply training stat gains.

## Tree search and MCTS

- **Backup (backing up):** Propagating the score from a leaf evaluation back up the search tree to the root, updating visit counts and average scores for every move along the path.
- **Backward induction:** Solving a game with a fixed number of turns from the end: value the last turn first, then use those values for the turn before, back to the start.
- **Branching factor:** The number of possible next outcomes from a state. Between consecutive training decisions in Umamusime, six cards with six possible placements produce a branching factor of `6^6 = 46,656`.
- **DP (dynamic programming):** Working out the value of a position from the values of the positions it can lead to. Here **exact** DP means every card layout is counted by its probability, instead of sampling a few.
- **Expansion / leaf node:** Adding a newly visited state as a node (a **leaf**) at the edge of the search tree so it can be evaluated.
- **Exploration vs. exploitation:** The core search tradeoff between trying less-tested moves to see if they are better (**exploration**) and re-checking moves that already look strong (**exploitation**).
- **Horizon (rollout horizon):** How many turns ahead a rollout plays before stopping to score the position. A full-career horizon plays all the way to a terminal state.
- **MCTS (Monte Carlo Tree Search):** A planning algorithm that picks a move by running many simulated futures from the current state, expanding promising branches into a tree, and selecting the move that performs best on average.
- **Policy (rollout policy):** A rule for picking moves. A **uniform random** rollout policy picks among all legal moves with equal probability.
- **Prior (prior probability):** An initial guess—here computed from a DQN's Q-values via softmax—about which moves look most promising before the search has visited them.
- **Progressive widening:** A tree-search technique for high-branching-factor games that limits how many random outcomes a node opens up initially and gradually adds more as visits grow.
- **Proven child / proven outcome:** A child node in OpenSpiel's MCTS tree whose exact final game score is known with certainty (such as a zero-fail move on the last turn or right before a career-ending race).
- **PUCT (Predictor + Upper Confidence bounds for Trees):** A variant of UCT (used in AlphaZero) that scales the exploration bonus by a neural network's prior probability, steering early visits toward moves the network prefers.
- **Rollout (playout):** A fast simulated completion of the game from a leaf node—typically using random moves—to estimate how valuable that position is.
- **Root (root node):** The starting node of a search tree, representing the current decision turn in the real game.
- **Sampled futures (determinization):** Sampling one concrete set of future random outcomes (here, support-card placements for all remaining turns) and searching as if they were fixed, allowing the tree to plan multiple decisions deep rather than splintering over chance nodes.
- **Simulation:** One full iteration of the MCTS loop: walk down the tree, expand a leaf, evaluate it (via rollouts or a neural network), and back up the score.
- **UCT (Upper Confidence bounds for Trees) and `uct_c`:** The selection formula standard MCTS uses to balance exploitation and exploration. The constant `uct_c` controls how aggressively the search explores under-visited moves relative to the score scale.

## Reinforcement learning and neural networks

- **Adam:** A standard gradient-based optimizer that adapts the update step size automatically for each neural network weight during training.
- **Agent step:** A single decision call to the DQN agent during training, including each episode's final terminal step.
- **AlphaZero:** A reinforcement-learning approach that combines PUCT tree search with neural networks trained by self-play, using the stronger search policy to generate better training data round after round.
- **Batch size (`batch_size`):** The number of training examples averaged together for one weight update.
- **Bootstrapping (`n`-step targets):** Training a value network to match the actual points gained over the next `n` decisions plus its own (frozen) prediction at that future state, trading a small amount of bias for lower variance than waiting for the final career score.
- **Checkpoint:** A saved file (such as `dqn_checkpoint.pt`, `mcts_selfplay_checkpoint.pt`, or `exact_dp_checkpoint.pt`) containing trained neural network weights so the bot can play without retraining.
- **Discount factor (`gamma`):** A multiplier between 0 and 1 that weights future rewards relative to immediate ones. A discount of `1.0` treats points earned late in a career as equally valuable to points earned early.
- **DQN (Deep Q-Network):** A reinforcement-learning algorithm that trains a neural network to predict Q-values—the expected remaining score for each legal move—through trial-and-error gameplay.
- **Ensembling:** Combining predictions from several independently trained models to reduce variance and improve accuracy.
- **Epoch:** One complete pass through the training dataset during supervised fitting.
- **Epsilon-greedy exploration (schedule and floor):** Picking a random legal move with probability epsilon (to explore) and the best predicted move otherwise. An **epsilon schedule** gradually reduces epsilon over training down to a minimum **floor**.
- **Feature / observation:** The numerical summary of the current game state passed into a neural network as input (115 normalized numbers in Umamusime).
- **Frozen network:** A neural network whose weights are held fixed and used only for inference, never modified during search or another network's training.
- **Gradient clipping:** Capping the magnitude of weight updates during backpropagation so large occasional errors do not destabilize training.
- **Greedy policy:** Always choosing the single highest-scoring move according to the model, with no random exploration.
- **Held-out set (validation set):** Careers or states excluded from gradient updates and used only to evaluate generalization or choose the best training epoch or snapshot.
- **Huber loss (Smooth L1) / MSE (Mean Squared Error):** Loss functions that measure prediction error during training. MSE squares each error (penalizing large mistakes heavily); Huber / Smooth L1 behaves like MSE for small errors and linearly for large ones so outliers don't dominate.
- **Hyperparameter:** A configuration setting chosen before training or search begins (like learning rate, `uct_c`, or replay buffer size), as opposed to network weights learned from data.
- **Learning rate (`lr`):** The step size used by the optimizer when adjusting neural network weights on each update.
- **MLP (Multilayer Perceptron) and ReLU:** A basic feedforward neural network built from stacked dense layers (here two hidden layers of 64 units), with **ReLU** (Rectified Linear Unit, `max(0, x)`) adding non-linearity between layers.
- **Monte Carlo target:** Training a value estimate directly against the actual remaining score observed at the end of a completed career, without bootstrapping.
- **One-cycle learning-rate schedule (`OneCycleLR`):** A training schedule that ramps the learning rate quickly up to a peak and then smoothly decays it back down over the remaining steps, speeding up convergence.
- **One-hot encoding:** Representing a categorical value (such as which of 6 slots a support card landed on) as a list of zeros with a single `1` in the active position.
- **Policy collapse:** A training failure mode where a neural network's greedy play suddenly degrades late in training, leading to frequent early race failures.
- **Policy head:** A neural-network output trained specifically to predict move probabilities (for instance, matching MCTS visit distributions), separate from predicting state value.
- **Q-value (`Q(s, a)`):** A network's estimate of the total remaining score earned from state `s` after taking action `a` and playing well afterward.
- **Replay buffer:** A rolling memory of recent game transitions collected during DQN training, from which random batches are sampled to stabilize updates.
- **Self-play:** A training loop in which a bot plays careers using its current model, records the resulting games, fits an improved model to them, and repeats.
- **Snapshot selection:** Periodically testing the greedy policy on held-out careers during training and restoring the highest-scoring weights at the end to protect against late-training collapse.
- **Softmax and temperature:** A function that converts raw action scores (such as Q-values) into probabilities summing to 1. **Temperature** controls sharpness: low temperature puts almost all weight on the top move; high temperature spreads probability more evenly.
- **State-value network (`V(s)`):** A neural network that outputs a single number estimating the remaining career score from state `s` overall, rather than one score per action.
- **Target network:** A slower-updating copy of the Q-network used to produce stable learning targets during DQN updates, synced periodically from the live network.
- **Vanilla DQN (and variants):** "Vanilla" refers to the standard, unmodified DQN algorithm. Common extensions mentioned as unexplored include **Double DQN** (reducing Q-value overestimation), **Dueling heads** (separating state value from action advantage), **Prioritized Experience Replay** (replaying high-error transitions more often), and **distributional RL** (predicting a distribution over scores rather than a single mean).

## Evaluation and engineering

- **`float16` / `float32` / `float64`:** Half-precision (16-bit), single-precision (32-bit), and double-precision (64-bit) floating-point numbers. Half precision shrinks saved checkpoints with tiny rounding impact; slight rounding differences between `float32` and `float64` can occasionally tip very close tie-breaks during tree search.
- **Paired seeds (and `split_rngs`):** Evaluating two bots on the exact same career seeds—while separating career randomness from bot/search randomness via `split_rngs`—so both bots face identical card placements and fail rolls, sharply reducing noise in comparisons.
- **RNG (Random Number Generator) and seed:** A deterministic algorithm that generates pseudo-random numbers from an initial integer (**seed**), allowing careers and training runs to be reproduced.
- **Screening vs. confirmation seeds:** A two-stage evaluation discipline where candidate settings are first filtered on one set of seeds (**screening**) and then re-tested on fresh, unseen seeds (**confirmation**) so lucky noise isn't mistaken for a real gain.
- **Standard error / within noise:** A measure of statistical uncertainty in an average across random careers or seeds. Two configurations are **within noise** when the difference between them is too small relative to random variation to tell them apart reliably.
- **Sweep:** Systematically testing several values of one or more hyperparameters to compare their performance.
