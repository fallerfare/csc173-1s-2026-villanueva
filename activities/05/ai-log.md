# Activity 5 AI logs

Verification marks: ✅ verified · ❌ wrong · ❓ couldn’t check.

## Partner 1

<!-- Copy this entry for each prompt. -->

### Entry 1

**Station:** A (slide 7)

**Prompt:**

~~~text
I am a computer science student. Here is a slide from my lecture:

## Markov Decision Process (MDP)

An MDP is the mathematical framework for RL. It formalizes the interaction between an agent and its environment.



It assumes the **Markov Property**:



“The future state of a system depends only on the current state and action, not on the entire history of past states and actions.”



The ultimate goal of an agent is to maximize the total future reward, the Return **Gt**

*Gt* = *Rt*+1 + *γRt*+2 + *γ*2*Rt*+3 + ⋯ = ∞Σ*k*=0 *γkRt*+*k*+1

Where,

- **Discount Factor (γ) ∈ [0,1]**. When close to 1, future rewards matter more making agent “far-sighted” focusing on long-term reward. When close to 0, focus is on immediate reward making agent “short-sighted”.

Explain the Markov property with one example where it holds and one where it does not. Then explain the discount factor γ using one everyday analogy. Keep it under 200 words.
~~~

**Approach summary:**

Compare a fixed grid with one whose doors depend on past actions. Use an allowance to illustrate how γ weights delayed rewards.

**Answer (1–2 lines):**

A maze tile is a Markov state if the next tile depends only on the current tile and chosen direction, while a door controlled by an earlier switch press also requires tracking the switch state. With γ = 0.9, next week’s $10 allowance counts as $9 today, and a smaller γ gives delayed rewards less weight.

**Verification mark:** __✅__

✅ / ❌ / ❓

**Explanation (slide, calculation, or demo):**

_The AI's explanation on the Markov state is supported by slide 7's highlighted quote “The future state of a system depends only on the current state and action, not on the entire history of past states and actions"—which is exemplified by the given situation regarding the tile and the door. The former example represents the Markov state as there is no need for any history to be considered for the next action to be taken, whilst the latter represents a non-Markov state as it requires an external condition beyond the simple current tile state and the probable directions. The discount factor, γ, hass also been explained correctly as a determinant for how the return is evaluated by the agent. With a high value such as 0.9, delayed rewards appear more delectable (far-sighted) whilst lower values would introduce a huge rate of decay to delayed rewards and thus making closer rewards more delectable (short-sighted). For the given example, this can be calculated by $10 X 0.9 = $9; $10 X 0.5 = $5._

### Entry 2

**Station:** A (slide 6)

**Prompt:**

~~~text
On my slide 6 the rewards in one episode were R₁ = 0, R₂ = +1, R₃ = +5, R₄ = 0, R₅ = +10. Compute the return G₀ with γ = 0.9 using Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + ⋯. Show every term.
~~~

**Approach summary:**

Multiply each reward Rₖ by γ raised to k − 1, then add the five terms.

**Answer (1–2 lines):**

G₀ = 0 + 0.9(1) + 0.9²(5) + 0.9³(0) + 0.9⁴(10) = **11.511**.

**Verification mark:** __✅__

**Explanation (slide, calculation, or demo):**

_Based on the formula shown in slide 7, the reward is calculated by multiplying the Return at that step with the discount factor, γ, raised to the k-1 wherein k is the step number. Solving for G₀ with γ = 0.9 yields the solution as provided by the AI. Performing the calculation on the calculator yielded the exact result._

### Entry 3

**Station:** A (trophy routes)

**Prompt:**

~~~text
Consider that there are two separate paths of different lengths that allows the agent to reach the trophy reward. Eventually, the agent was able to establish one path, which is the longer one. Naturally however, we would very much prefer the agent choose the shorter path. Will the agent eventually discover it as it is without any changes to the environment? What changes or conditions can we introduce to the whole system to make the agent choose the shorter path?
~~~

**Approach summary:**

Distinguish discovering the shortcut through exploration from preferring it based on expected return.

**Answer (1–2 lines):**

Continued exploration can uncover the shorter path on the same grid, but discovery is not guaranteed. With comparable risks and rewards, discounting future rewards or adding a small per-step penalty favors reaching the trophy sooner.

**Verification mark:** __✅__

**Explanation (slide, calculation, or demo):**

_As observed in the demonstration in slide 5, the agent reached the trophy in 16 steps in Episode 30 while the exploration rate was still ε = 0.06. This leaves room for the agent to try other moves, so if a shorter route is available, it can still be discovered on the same grid. The recorded run establishes the 16-step route. To verify why a shorter route would be preferred, I used the return formula in slide 7. If the same +10 trophy reward were reached on step 15 instead of step 16, with γ = 0.9 and zero rewards along the way, its contribution would be 10 × 0.9¹⁴ compared with 10 × 0.9¹⁵. The former is greater. A fixed penalty per step would likewise favor the shorter route, since it would incur one fewer penalty._

### Entry 4

**Station:** Bellman action values

**Prompt:**

~~~text
Grid World: 3×3 grid, states s₁ to s₉ in rows (s₁ s₂ s₃ / s₄ s₅ s₆ / s₇ s₈ s₉). s₉ is the goal: entering it gives +10 and the episode ends. Moving off the grid gives −1 and the agent stays. Other moves give 0. Each action goes as intended with probability 0.9; the other 0.1 is shared equally among the other neighbouring squares. γ = 0.9, and all V values are currently 0. Compute Q(s₈, a) for a = Right, Up, Left and Down. Show every term.
~~~

**Approach summary:**

Sum the probability-weighted reward and discounted next-state value for each outcome. A valid intended move leaves two other neighboring squares for slip. Down hits a wall, leaving all three neighboring squares for slip.

**Answer (1–2 lines):**

With all discounted next-state values zero, Right = 0.9(10) + 0.05(0) + 0.05(0) = **9**, and Up = Left = 0.9(0) + 0.05(0) + 0.05(10) = **0.5**. Down = 0.9(−1) + (0.1/3)(0 + 0 + 10) ≈ **−0.57**.

**Verification mark:** __✅__

**Explanation (slide, calculation, or demo):**

_In consideration of the current state values set at 0, each term is equal to the outcome probability multiplied by its immediate reward. As has been observed in the demonstration in slide 16, s₈ is situated in the middle row of the bottom edge of the 3x3 grid environment. For the actions Up and Left, there is a 90% chance of the agent moving as intended, however the value is at zero and thus incur no rewards. With the 10% chance of spilling distributed amongst the other adjacent possible actions—with an emphasis on possible: 5% to each (only two possible moves would be available at this state and action). Moving to the right shares the same probability of success and follows the same convention as Up adn Left but with the additional fact of having a reward at the intended action, thus yielding a high value for average reward. Moving down, however, forces the agent against the wall which incurs a punishment. With 90% probability of the agent moving as intended, this means a great avergae punishment value will be assumulated (negative). As the other three paths are possible, the remaining 10% is split amongst the three. All these observations have been properly represented in the calculations made by the AI. In-slide calculations are organized below in a table._


| Action | Calculation | Q(s₈, a) |
|:---|:---|---:|
| → Right | 0.9 × 10 (s₉) + 0.05 × 0 (s₅) + 0.05 × 0 (s₇) | 9.00 |
| ↑ Up | 0.9 × 0 (s₅) + 0.05 × 0 (s₇) + 0.05 × 10 (s₉) | 0.50 |
| ← Left | 0.9 × 0 (s₇) + 0.05 × 0 (s₅) + 0.05 × 10 (s₉) | 0.50 |
| ↓ Down | 0.9 × (−1) (wall) + (0.1/3) × 0 (s₅) + (0.1/3) × 0 (s₇) + (0.1/3) × 10 (s₉) | ≈ −0.57 |

### Entry 5

**Station:** Value iteration with a cliff

**Prompt:**

~~~text
In the same Grid World, s₆ becomes a cliff: entering it gives −10 and the episode ends. Explain why the best action in s₃ changes from Down to Left.
~~~

**Approach summary:**

Compare the intended outcomes and the chance of slipping into s₆ from s₃.

**Answer (1–2 lines):**

Down used to lead toward the goal through s₆. Once s₆ becomes a cliff, Down hits it 90% of the time and Left hits it only 10% of the time.

**Verification mark:** _✅_

**Explanation (slide, calculation, or demo):**

_Since a punishment has been introduced to s₆, which is the next Down tile of s₃, the agent would seek to avoid it as much as possible as minimizing punishment is one of its learning strategies. As has been observed in the demonstration in slide 16, moving Down from s₃ would have a 90% chance of moving as intended and being penalized whereas moving Left would only have a 10% chance of slipping down to s₆. This behavior has been further exemplified in the demonstration in slide 19 where the agent has given greater values to the path around s₆._

### Entry 6

**Station:** C (cliff at s₆)

**Prompt:**

~~~text
If the best action from \(s_3\) is Left after \(s_6\) becomes a cliff, can the robot still fall into the cliff on that move? What is the probability?
~~~

**Approach summary:**

List the neighboring squares of s₃ and apply the slip rule for the intended Left move.

**Answer (1–2 lines):**

Yes. Left goes to s₂ with probability 0.9. The remaining **10%** goes to s₆, the only other neighboring square, giving −10 and ending the episode.

**Verification mark:** __✅__

**Explanation (slide, calculation, or demo):**

_As shown in slide 19 after enabling the cliff, the arrow on s₃ points Left. Since s₃ is situated in the top-right corner, the only neighboring squares within the grid are s₂ to its left and s₆ directly below it. Applying the slip rule from slide 16, the agent moves to s₂ as intended 90% of the time, whilst the remaining 10% goes entirely to s₆. Thus, the agent can still fall into the cliff on that move, which gives a reward of −10 and ends the episode._

## Partner 2

<!-- Copy this entry for each prompt. -->

### Entry 1

**Station:**

**Prompt:**

**Approach summary:**

**Answer (1–2 lines):**

**Verification mark:** _____

**Explanation (slide, calculation, or demo):**

____________________________________________________________

____________________________________________________________
