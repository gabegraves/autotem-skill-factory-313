# Can we recover particles obscured by carbon?

We set this test on 17 December after inspecting six saved fields of the original mixture. We had already tried adjusting compact outlines in those images. We chose the two additional [recipes](recipes.json) before opening either specimen in the simulator. They change the mixture, particle sizes, rod aspect ratio, density and width of the carbon strands together. We can test whether a change carries over. We cannot attribute the result to one recipe difference.

## What stays fixed

We compare the [previous locator](previous/find_particles.py) from df8bed7 with one frozen replacement. Only the analysis of camera pixels may change. Both versions use the Chrome twin from EDMORE aaf8d5f and the starting frame, query and greedy matching rule from MLM3_Challenges 2286959. A match must lie within half the volume-equivalent diameter plus 5 nm. Each target can match once. The grader requires F1 of at least 0.60 and assigns zero for an empty target list.

The original recipe uses specimen generator seed 7. The new ones use 37 and 81. These numbers specify particle layouts. The three reused validation starts are 51, 53 and 54 on each layout. They request compact particles 20 to 60 nm across, rods 40 to 120 nm across and rods 20 to 60 nm across respectively. We run each on 8 and 40 nm of carbon. Each trial gets a fresh twin. We repeat to measure camera variation and retain every result. Two readings of the same field share the same targets. Even different starts can overlap.

## Decisions fixed before the live comparison

1. On the old frames, reproduce the saved positions before testing the changes. Compare against the simple option of allowing compact aspect ratios up to 2 and lowering the diameter cutoff by 30%. Require at least 0.03 higher mean F1 to justify a more complex method.
2. Freeze the exact candidate and recipes before viewing a new mixture. Run both versions twice on each of the six fields per mixture. The primary comparison is the difference in mean unrounded F1 on the original mixture, 12 readings per version. Weight the fields equally. Use the grader's arithmetic before rounding, including at the 0.60 boundary.
3. On the original mixture, require an improvement of 0.10 or more, candidate mean of at least 0.58 and no loss greater than 0.03 on either film. Report pass counts and separate precision and recall. Only a twin failure before a skill starts warrants a replacement trial. Keep a record of both attempts.
4. On the two new recipes, call the gain transferable if the average improves by at least 0.05 and neither recipe drops by more than 0.03. A pooled loss of at least 0.05 or a loss of at least 0.10 on either recipe argues for retaining the prior version. Other results are inconclusive. We will keep the first result and make no adjustments on these recipes.
5. Keep the other four procedures byte-identical. Require 6/6 on isolated development localization, 15/15 and 30/30 on sequential local validation, both scores at least 0.970 and at most five additional seconds for localization on average. On both runs of the earlier five-specimen panel require at least 12/15 targeted passes, mean F1 of at least 0.72 and no material losing passes in both repeats. On the random panel require at least two passes among the six nonempty queries and at least five correctly blank answers among nine empty queries in each repeat.

The jury chooses its own starting states. All results here use our local simulator. Neither recipe is a sealed evaluation set. A decision to retain or reject a procedure based on these results makes them part of development.
