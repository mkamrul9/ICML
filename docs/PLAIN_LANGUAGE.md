# What we are trying to do

Our goal is to reconstruct what is happening inside a physical object from a small number of measurements, when different regions keep their own measurements and have limited resources to cooperate.

Imagine a plate made of two joined materials. A few thermometers measure temperatures on each side. We know how readily each material conducts heat, but we do not know exactly where heat is being generated. We want a temperature map between the thermometers and an estimate of the heat sources. This could help an engineer investigate unexpected heating in a component. It is an illustration of the intended use: we have not tested a real component or demonstrated fault detection.

## Why is this difficult?

Several heat-source patterns can produce similar thermometer readings. Measurement noise makes them harder to distinguish. Physics helps restrict the possibilities, but cannot make every hidden source identifiable. We add a preference for smaller source coefficients to stabilize the estimate. An accurate temperature map does not automatically imply an accurate source map.

If each side makes its estimate independently, the pictures can disagree where the materials meet. The two sides must agree on the temperature there, and the heat leaving one side must enter the other. Otherwise their combined picture has an artificial heat source or sink at the join.

Each improvement has a cost. A site can spend more time calculating from what it already knows, or calculate and send another piece of information needed to coordinate with the other side. Our research asks whether a useful rule can choose the better next action within a fixed allowance for calculation and messages.

## What our program actually does

1. Generate a synthetic plate, heat sources and thermometer readings using a physical equation. Add controlled measurement noise so we know the underlying answer for evaluation.
2. Split the plate into two regions. Each modeled site uses its own sensor readings to fit its source estimate.
3. Build a small collection of possible source patterns using an iterative linear solver. More calculation or more boundary-response directions can change that collection.
4. Exchange numerical summaries and jointly adjust the two source estimates and the temperature at the join. Enforce heat balance across the full join.
5. Let a heuristic decide the next calculation or message, charge its setup and decision costs, and compare the answer with simpler fixed choices given the same allowances.

The pooled reference combines all sensor readings in one inverse fit. It tells us what our distributed numerical method should reproduce when its approximation restrictions are removed. The physical reference is the synthetic truth on a finer mesh. Matching pooled checks the distributed solver; matching physical truth checks reconstruction. Those are different questions.

## What we have achieved

We have reproducible CPU experiments, fixed baselines, cost records and correctness checks. The complete source-space joint solve matches pooled to about $3\times10^{-13}$ relative field error on the checked hard case. Reduced joint fits enforce heat balance to numerical precision. Updating sources and the join together often improves on adjusting only the join while freezing the sources.

We have not achieved our main performance goal. At a representative allowance, the current adaptive joint method has about 4.72% field error compared with pooled; a strong fixed method reaches about 0.035% while using fewer bytes. Across the feasible comparisons, the adaptive joint method never beats the strongest earlier fully balanced fixed control. We need to understand and improve this before claiming that adaptation helps. The [retained-direction variant](JOINT_RETAINED_DIRECTIONS.md) now keeps earlier possible source patterns when local calculations advance. This makes the fitted objective improve steadily, but sending larger summaries consumes the allowance sooner and usually worsens the final estimate at the tested budgets. Keeping useful patterns and deciding when to communicate them are separate problems. The [factor-row cache](JOINT_FACTOR_ROWS.md) now avoids resending unchanged summaries. On the same update schedule it gives the same answer; the saved allowance lets us do more work. This improves twelve of 21 tested comparisons, ties seven and worsens two. Strong direct fixed methods still lead, so the decision rule needs further validation.

We have now tested twenty new physical cases after choosing settings on eight separate validation cases. At the primary allowance, the adaptive method averages 16.21% temperature-field error, while a fixed solver averages 1.94% and wins all twenty cases. This [independent test](INDEPENDENT_CASES.md) shows that the current decision rule does not improve on a strong fixed solve. The software and conservation checks work; the hoped-for accuracy advantage has not been achieved. Source estimates remain substantially less accurate than temperature estimates.

## Is this new and unique?

The main building blocks already exist: regional inverse estimation, informative boundary spaces, conservation constraints and adaptive stopping. The [full-text review](JOINT_METHOD_REVIEW.md) identifies their equations and the differences from our implementation. We cannot honestly call the current combination a proven novel method.

The possible contribution is a better rule for choosing the next calculation or message from information that the sites can afford to obtain. We need to show both why it works and when it improves the final estimate after charging all costs. The action diagnostic checked the rule directly and found premature stopping. The revised guard now uses affordable final expansions and improves 12 of 21 development comparisons, but still trails strong fixed methods. Some individual expansions worsen physical accuracy despite fitting observations better. See [the stopping experiment](JOINT_TERMINAL_EXPANSION.md). If the available actions themselves are ineffective, changing only the rule will be insufficient.

## What data and hardware are involved?

The [new gate version](COARSE_BUDGET_GATE.md) now includes the simpler source model as a real option. It uses that model when the smaller work allowance cannot afford the full direct solve. At those allowances, validation temperature-field error falls from 23–30% to 2.62%; the full source model stays available at larger allowances. A fixed solver using the same simpler model gives the same answer, with sixteen fewer routing bytes. This is useful solver/model selection, while recovery of fine source details and a benefit from adaptation remain unproven.

The [latest diagnosis](LOW_WORK_DIAGNOSIS.md) explains the remaining large error: at the smallest work allowance, the solver barely calculates a few possible source patterns, and those patterns cannot describe a good answer. Removing sensor noise does not fix that. A test using a simpler, explicit source model lets us calculate accurately and describe the boundary with more patterns; validation temperature-field error becomes 2.62% within the modeled low-work allowance. It deliberately leaves out some fine source details, so it is an approximation. The next step is to add that model as a clearly labeled solver option and test it against broader sources. It is not yet part of the installed gate.

The [low-work fallback](BALANCED_BUDGET_GATE.md) now also uses the previously chosen balanced PCG or joint solver when the direct calculation is too expensive. It restores the same budget coverage and answers as the strong fixed baselines, paying sixteen extra setup bytes. For one representative low-work allowance, validation error falls from 38.40% to 23.23%. That is an improvement in the route we choose, but the remaining error is still large. We have not made adaptation better than the fixed solvers or proved that each individual case improves.

We have now diagnosed the failure using only development and validation cases. Think of the possible heat-source patterns as ingredients: the adaptive solver kept only nine combinations per region, and those combinations cannot describe an accurate temperature field in these cases. Even giving it the entire correct answer to find the best combination leaves about 13.78% validation error, close to its actual 15.14%. The fixed solver uses an accurate local calculation and a broader interface response, reaching 2.39% at lower modeled cost. Removing sensor noise barely changes the adaptive result. The [budget gate](BUDGET_GATE.md) now lets the program choose that affordable full-source calculation before spending its budget on the narrow adaptive path. It reaches the same 2.39% validation error, with sixteen extra setup bytes. That fixes the main regression at this budget by using the existing good solver. It does not improve on that solver, and the smallest-work cases still need attention. See the [diagnosis](ADAPTIVE_GAP_DIAGNOSIS.md).

All current measurements are generated by the simulator; we have used no downloaded dataset and trained no neural network. I can run these experiments locally in this workspace, and have done so. Kaggle is optional. Larger future neural experiments may need a GPU, provided locally, through Kaggle or through another service. Hardware does not determine novelty.

Keeping raw readings local in this simulated protocol is an access restriction, not a mathematical privacy guarantee: summaries can still reveal information. We have not run a real network of sites or measured operational communication latency. Current costs are encoded bytes and a declared local arithmetic model; coordinator work and common physical-map preparation are excluded.

Success would mean a physically consistent reconstruction that is more accurate than strong, fairly tuned alternatives under the same realistic total cost, demonstrated on independent physical tasks. The [paper scope](PAPER_SCOPE.md) states how to assess this. A new title, more papers in a table, or a correct solver alone cannot ensure ICML acceptance.
