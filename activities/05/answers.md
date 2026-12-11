# Ask, Verify, Teach: Deep RL

Pair number: ___ · Partner 1: Joshua Louise R. Villanueva, 2023-0171, ChatGPT · Partner 2: Rogelio Angelo C. Bollozos, 2023-1341, Claude


## Warm-up (each partner, before comparing)

**Partner 1**

- **W1.** Reinforcement Learning Agents recieve a reward or punishment based on their predictions and then learn by maximizing the reward and minimizing the punishment
- **W2.** 0.836
- **W3.** Assuming myself to be that of an agent in a reinforcement learning environment, I am to seek a path wherein I would minimize the risk of punishment (slipping) while maximizing the reward. Especially since the grid is merely 3x3, taking the "longer" route would not incur much delays.

**Partner 2**

- **W1.** A reinforcement learning agent receives feedback from its environment after taking actions. This feedback comes in the form of rewards, helping it learn which actions produce better results.

- **W2.** γ ≈ 0.836

- **W3.** I would choose the longer middle path because it avoids the cliff. Taking extra steps is preferable to risking a large penalty from slipping.

## Station A (Partner 1)

### Explore

- **A1.** Slide 5: press *Keep learning* (speed *fast*). At which episode did the robot **first** reach the trophy? After how many episodes did it reach the trophy in **10 of the last 10**? How many steps does its final route take?

_The robot first reached the trophy at the 10th episode. Then, with an optimal route now forming with the right decisions as rewarded, the exploration rate gradually decreased which allowed the robot to reach a stabilizing point at episode 18—eventually reaching **10 of the last 10** at episode 30. Considering this to be the final set route, this took a total of 16 steps._

- **A2.** Slide 6: step through the whole loop until the episode ends. Copy the trajectory (S₀, A₀, R₁, S₁, …) and the total reward.

Episode 1: fell into a dead end after 11 steps (return -14.6)
Reached the trophy in 0 of the last 1 episodes · exploration ε = 0.47

Episode 30: reached the trophy in 16 steps (return 8.5)
Reached the trophy in 10 of the last 10 episodes · exploration ε = 0.06

_For the sake of this question, I have considered Episode 30 for analysis. A picture for said picture has been attached to this answer. Moreover, the following coordinates as used in the table are given under the assumption that the entire grid will be mapped starting at (0,0) from the top-left corner of the grid, increasing x-wise to the right, and y-wise to the bottom._

| Step | Current state | Action | Next state |
|---:|---|---|---|
| 1 | S₀ = (3, 1) | A₀ = Up | S₁ = (2, 1) |
| 2 | S₁ = (2, 1) | A₁ = Up | S₂ = (1, 1) |
| 3 | S₂ = (1, 1) | A₂ = Right | S₃ = (1, 2) |
| 4 | S₃ = (1, 2) | A₃ = Right | S₄ = (1, 3) |
| 5 | S₄ = (1, 3) | A₄ = Down | S₅ = (2, 3) |
| 6 | S₅ = (2, 3) | A₅ = Down | S₆ = (3, 3) |
| 7 | S₆ = (3, 3) | A₆ = Right | S₇ = (3, 4) |
| 8 | S₇ = (3, 4) | A₇ = Right | S₈ = (3, 5) |
| 9 | S₈ = (3, 5) | A₈ = Up | S₉ = (2, 5) |
| 10 | S₉ = (2, 5) | A₉ = Up | S₁₀ = (1, 5) |
| 11 | S₁₀ = (1, 5) | A₁₀ = Right | S₁₁ = (1, 6) |
| 12 | S₁₁ = (1, 6) | A₁₁ = Right | S₁₂ = (1, 7) |
| 13 | S₁₂ = (1, 7) | A₁₂ = Down | S₁₃ = (2, 7) |
| 14 | S₁₃ = (2, 7) | A₁₃ = Down | S₁₄ = (3, 7) |
| 15 | S₁₄ = (3, 7) | A₁₄ = Right | S₁₅ = (3, 8) |
| 16 | S₁₅ = (3, 8) | A₁₅ = Right toward trophy | S₁₆ = Trophy (terminal) |

![Episode 30 robot trajectory](Episode30Run.png)


- **A3.** Slide 8: find the γ where the agent switches from *Feast later* to *Snack now*. Record G(snack) and G(feast) at γ = 0.8 and γ = 0.9.

γ = 0.8
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.134 = 1.34
The agent prefers Snack now → short-sighted

γ = 0.83
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.187 = 1.87
The agent prefers Snack now → short-sighted

γ = 0.84
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.208 = 2.08
The agent prefers Feast later → far-sighted

γ = 0.9
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.387 = 3.87
The agent prefers Feast later → far-sighted

### Verify

- ✅ **A (slide 7).** The AI's explanation on the Markov state is supported by slide 7's highlighted quote “The future state of a system depends only on the current state and action, not on the entire history of past states and actions"—which is exemplified by the given situation regarding the tile and the door. The former example represents the Markov state as there is no need for any history to be considered for the next action to be taken, whilst the latter represents a non-Markov state as it requires an external condition beyond the simple current tile state and the probable directions. The discount factor, γ, hass also been explained correctly as a determinant for how the return is evaluated by the agent. With a high value such as 0.9, delayed rewards appear more delectable (far-sighted) whilst lower values would introduce a huge rate of decay to delayed rewards and thus making closer rewards more delectable (short-sighted). For the given example, this can be calculated by $10 X 0.9 = $9; $10 X 0.5 = $5.

- ✅ **A (slide 6).** Based on the formula shown in slide 7, the reward is calculated by multiplying the Return at that step with the discount factor, γ, raised to the k-1 wherein k is the step number. Solving for G₀ with γ = 0.9 yields the solution as provided by the AI. Performing the calculation on the calculator yielded the exact result.

- ✅ **A (trophy routes).** As observed in the demonstration in slide 5, the agent reached the trophy in 16 steps in Episode 30 while the exploration rate was still ε = 0.06. This leaves room for the agent to try other moves, so if a shorter route is available, it can still be discovered on the same grid. The recorded run establishes the 16-step route. To verify why a shorter route would be preferred, I used the return formula in slide 7. If the same +10 trophy reward were reached on step 15 instead of step 16, with γ = 0.9 and zero rewards along the way, its contribution would be 10 × 0.9¹⁴ compared with 10 × 0.9¹⁵. The former is greater. A fixed penalty per step would likewise favor the shorter route, since it would incur one fewer penalty.

### Summary (3 bullets)

- The agent picks an action based on its state. The environment gives it a reward and a new state.
- Under the Markov property, the current state and action are enough to describe the possible next states.
- A higher γ gives delayed rewards more weight. On slide 8, raise γ from 0.80 to 0.90 to see the feast go from 1.34 to 3.87.

**Quiz question for Partner 2.** At γ = 0.80, does the agent pick Snack now or Feast later?

## Station B (Partner 2)

### Explore

- **B1.** With the deterministic policy, Right was selected in all 100 samples (100 Right, 0 Up). With the stochastic policy (Right = 0.7, Up = 0.3), the recorded combined result was 136 Right and 64 Up out of 200 samples. The separate counts for each 100-sample trial were not recorded.

- **B2.** At π(Right|s₅) = 0.5, the arrows show equal probabilities for Right and Up. At π(Right|s₅) = 1.0, the agent always chooses Right, so the Up action has zero probability.

- **B3.** The cell beside the trophy has a value of −1, while the starting cell has a value of −7. A value of −8 represents an expected return of −8, equivalent to approximately eight steps when each step costs −1.

**Value function:** Estimates the expected return from being in a particular state.

**Q-function:** Estimates the expected return from taking a particular action in a state and then following a policy.

**Model:** Represents how the environment changes and what rewards it provides.

### Verify

- ✅ The deterministic policy consistently selects its designated action.
- ✅ The stochastic policy's observed 136 Right and 64 Up results are reasonably close to its intended 70% and 30% probabilities.
- ✅ The expected number of Right actions in 100 samples is 70, but random sampling does not guarantee exactly 70.
- ✅ The value and Q-function explanations distinguish evaluating a state from evaluating a particular action in that state.
- ✅ The model-free explanation agrees with the slide's description of learning through interaction and feedback.

### Summary (3 bullets)

- A value function evaluates a state, while a Q-function evaluates an action taken in a particular state.
- A deterministic policy always selects its designated action, while a stochastic policy assigns probabilities to possible actions.
- Model-free learning relies on experience, while model-based learning uses an environment model to predict outcomes.

**Quiz question for Partner 1.** What is the main difference between a value function and a Q-function?

## Station C (Partner 1)

### Explore

- **C1.** Slide 16: put the agent on **s₈** and try **Right** 100 times. How many went as intended? Then put it on **s₃** and try **Right** 100 times. What is the average reward, and why is it negative?

From s₈, action Right: 90% → s₉ (r = 10) · 5.0% → s₅ (r = 0) · 5.0% → s₇ (r = 0)
100 tries: 90 went as intended, 10 slipped · average reward 9.00

From s₃, action Right: 90% → wall, stay in s₃ (r = -1) · 5.0% → s₆ (r = 0) · 5.0% → s₂ (r = 0) 
100 tries: 85 went as intended, 15 slipped · average reward -0.85

Since s₃ is an edge tile situated in the top-right-most corner, moving to the right would make the robot bump into a wall which is a cause for demerits or punishment. With the probablity set at 90%, this would incur a great portion of the tries to stay in place thus causing a notably greatly negative average reward.

- **C2.** Slide 18: step to the end. Record the four action values for s₈ (Right, Up, Left, Down).

| Action | Weighted outcome terms | Value |
|:---|:---|---:|
| → Right | 0.9 × (10 + 0.9 × 0) → s₉<br>0.05 × (0 + 0.9 × 0) → s₅<br>0.05 × (0 + 0.9 × 0) → s₇ | 9.00 |
| ↑ Up | 0.9 × (0 + 0.9 × 0) → s₅<br>0.05 × (0 + 0.9 × 0) → s₇<br>0.05 × (10 + 0.9 × 0) → s₉ | 0.50 |
| ← Left | 0.9 × (0 + 0.9 × 0) → s₇<br>0.05 × (0 + 0.9 × 0) → s₅<br>0.05 × (10 + 0.9 × 0) → s₉ | 0.50 |
| ↓ Down | 0.9 × (−1 + 0.9 × 0) → wall<br>0.033 × (0 + 0.9 × 0) → s₅<br>0.033 × (0 + 0.9 × 0) → s₇<br>0.033 × (10 + 0.9 × 0) → s₉ | −0.57 |


- **C3.** Slide 19: *Run to convergence* with γ = 0.9, slip 10%. Record V(s₁), V(s₅), V(s₈). Then tick **s₆ is a cliff**, run again, and record V(s₃) and the arrow in s₃.

**Run to convergence**

| State value | After 17 sweeps |
|:---|---:|
| V(s₁) | 6.96 |
| V(s₅) | 8.68 |
| V(s₈) | 9.78 |

**s₆ is a cliff**

| State | Value | Arrow |
|:---|---:|:---|
| s₃ | 4.67 | ← Left |

### Verify

- ✅ **Bellman action values.** In consideration of the current state values set at 0, each term is equal to the outcome probability multiplied by its immediate reward. As has been observed in the demonstration in slide 16, s₈ is situated in the middle row of the bottom edge of the 3x3 grid environment. For the actions Up and Left, there is a 90% chance of the agent moving as intended, however the value is at zero and thus incur no rewards. With the 10% chance of spilling distributed amongst the other adjacent possible actions—with an emphasis on possible: 5% to each (only two possible moves would be available at this state and action). Moving to the right shares the same probability of success and follows the same convention as Up adn Left but with the additional fact of having a reward at the intended action, thus yielding a high value for average reward. Moving down, however, forces the agent against the wall which incurs a punishment. With 90% probability of the agent moving as intended, this means a great avergae punishment value will be assumulated (negative). As the other three paths are possible, the remaining 10% is split amongst the three. All these observations have been properly represented in the calculations made by the AI. In-slide calculations are organized below in a table._

- ✅ **Value iteration with a cliff.** Since a punishment has been introduced to s₆, which is the next Down tile of s₃, the agent would seek to avoid it as much as possible as minimizing punishment is one of its learning strategies. As has been observed in the demonstration in slide 16, moving Down from s₃ would have a 90% chance of moving as intended and being penalized whereas moving Left would only have a 10% chance of slipping down to s₆. This behavior has been further exemplified in the demonstration in slide 19 where the agent has given greater values to the path around s₆.

- ✅ **C (cliff at s₆).** As shown in slide 19 after enabling the cliff, the arrow on s₃ points Left. Since s₃ is situated in the top-right corner, the only neighboring squares within the grid are s₂ to its left and s₆ directly below it. Applying the slip rule from slide 16, the agent moves to s₂ as intended 90% of the time, whilst the remaining 10% goes entirely to s₆. Thus, the agent can still fall into the cliff on that move, which gives a reward of −10 and ends the episode.

### Summary (3 bullets)

- With 10% slip, the intended outcome has a 90% chance. The other 10% is split among the remaining neighbors.
- Value iteration compares the expected returns of the actions at each state and updates the state with the highest one.
- Turn on the cliff in slide 19 and inspect s₃. Left slips into the cliff 10% of the time, compared with 90% for Down.

**Quiz question for Partner 2.** Why might the agent take a longer route with the cliff on?

## Station D (Partner 2)

### Explore

- **D1.** The greedy policy chooses the action with the highest Q-value in each state:
  - s₁: Left, because 0.5 is higher than 0.2.
  - s₂: Right, because 0.8 is higher than −0.1.
  - s₃: Either Left or Right because both have a value of 0.
  - s₄: Left, because 1.0 is higher than −0.5.

- **D2.** A 100 × 100 grid has 10,000 states. Since each state has 4 possible actions, we need 40,000 Q-values in total.

  For an 84 × 84 image, there are 7,056 pixels. Each pixel has 256 possible values, so the total number of possible images is:

  256^7056 ≈ 10^16992.54

  That is approximately **10^16993 possible images**.

- **D3.** The Actor (Policy Network) gives scores for the available actions, which are converted into probabilities using softmax. The Critic (Value Network) gives one value, V(s) ≈ 7.3, to estimate the expected future reward from the current state. After receiving a reward, the critic updates its estimate using Temporal Difference, while the actor improves its policy using Policy Gradient and the critic's feedback.

- **D4.** The three algorithms under Actor-Critic are PPO, DDPG, and SAC.
  - **PPO:** Uses a clipped objective to prevent policy updates from changing too much, making learning more stable.
  - **DDPG:** Uses experience replay and target networks to help with continuous control tasks, like controlling a robotic arm.
  - **SAC:** Uses both reward and policy entropy to encourage exploration and make learning more stable.

### Verify

- **Prompt 1, Question 1 — ✅ Correct.** Slide 26 explains that DQN works with a fixed set of discrete actions because it outputs a Q-value for each action.
- **Prompt 1, Question 2 — ✅ Correct.** Slide 26 discusses experience replay and target networks as ways to make DQN training more stable.
- **Prompt 1, Question 3 — ✅ Correct.** Slide 26 explains that REINFORCE has high variance because it uses episode returns when updating the policy.
- **Prompt 2 — ✅ Correct.** The calculation uses 7,056 pixels, with 256 possible values per pixel. The result is approximately 10^16993.
- **Own prompt — ✅ Correct.** Slide 27 identifies DDPG as an algorithm for continuous control tasks, including robotic arm movements.

### Summary (3 bullets)

- Deep Reinforcement Learning uses neural networks because keeping values for every possible state and action can become too difficult.
- Different algorithms work better for different situations. DQN is for discrete actions, while other methods can handle continuous actions.
- Actor-Critic combines an actor that chooses actions and a critic that evaluates them. Examples include PPO, DDPG, and SAC.

**Quiz question for Partner 1.** Which Actor-Critic algorithm uses reward and policy entropy to encourage exploration and improve stability?

## Teach-backs

### Station A

**Listener check (Slide 8).** The feast goes from 1.34 to 3.87 while the snack stays at 2.00. ✅ Listener initials: _RACB_

**Quiz answer.** Snack now. 2.00 is higher than 1.34. ✅

### Station B

**Demo (Slide 11).** Set Right to 0.50, then to 1.00, and compare the arrows.

**Listener check (Slide 11).** Right and Up are equally likely at 0.50. At 1.00, the agent goes Right every time. ✅ Listener initials: _JLRV_

**Quiz answer.** A value function estimates the expected return from a state, while a Q-function estimates the expected return from taking a particular action in that state. ✅

### Station C

**Listener check (Slide 19).** Entering s₆ with the cliff on gives −10 and ends the episode. ✅ Listener initials: _RACB_

**Quiz answer.** A slip into the cliff gives −10 and ends the episode, so going around can give a better expected return. ✅

### Station D

**Demo (Slide 22).** Click **Show the greedy action per state** and check the tie in s₃.

**Listener check (Slide 22).** Left and Right both have a Q-value of 0 in s₃, so either one works for the greedy policy. ✅ Listener initials: _JLRV_

**Quiz answer.** SAC (Soft Actor-Critic). ✅

## Catch the AI

**Prompt.** consider that there is a door in the maze that only opens if the robot flipped a switch earlier. If the robot knows what tile it’s on, does that still count as a Markov state?

**AI reply.** Yes. The robot knows its current tile and the move it wants to make, so the current tile is enough to make the state Markov.

**Why it’s wrong.** Slide 7 says the current state and action should be enough to describe what happens next. From the same tile, the robot can go through the door if the switch is on or get blocked if it’s off. The state needs to include whether the switch is on.

## Exit ticket (each partner alone, no AI)

**Partner 1**

- **E1.** Action, Environment, Rewards, Feedback Loop. Rewards is what prompts the agent to learn.
- **E2.** At γ = 0.9, the agent have become far-sighted and would very much prefer to feast later. The +10 three steps from now would be of more worth than than of the +8 now.
- **E3.** The agent avoided walking past the cliff as this would incur great punishment upon it which is a metric that they ough to minimize as part of their learning process.
- **E4.** This is because the complexity of learning grows exponentially with the number of possible states or actions. Thus, in considering playing the Atari game from pixels, we would incur great complexities to the learning of the agent, especially considering the myriad of states and actions that may arise in one simple action in this game. Since, the breaking tiles, the platform and the ball consist of more than a single pixel, it is more understandable to make use of larger

**Partner 2**

- **E1.** The agent observes a state, takes an action, and gets a reward and a new state from the environment. The reward is the feedback that tells it how well it did.
- **E2.** The +10 is worth less after discounting. With γ = 0.9, it comes out to 10 × 0.9³ = 7.29, so taking +8 now gives a higher return.
- **E3.** The agent takes the longer path because a slip near the cliff can end the episode and give a big penalty.
- **E4.** An Atari screen can have too many different pixel combinations to store a Q-value for every screen and action. A neural network can take the screen as input and estimate the Q-values for the available actions.

## Quiz answers

- **A.** Snack now. 2.00 is higher than 1.34.
- **B.** A value function estimates the expected return from a state, while a Q-function estimates the expected return from taking a particular action in that state.
- **C.** A slip into the cliff gives −10 and ends the episode, so going around can give a better expected return.
- **D.** SAC (Soft Actor-Critic).
