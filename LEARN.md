# Learn

One skill per round, in five plain sentences.

## Round 1: finding barks in a recording

1. A recording is loudness going up and down over time.
2. A bark starts when the sound jumps well above the quiet background, and ends when it drops back.
3. The gap is the quiet time from the end of one bark to the start of the next.
4. A clip needs two barks to give one gap, and three barks to show any rhythm.
5. If an editor cuts out long silences in one situation more than another, the cutting itself becomes a clue, and a model can cheat with it.

**Check yourself:** 61% of the "alone" clips hold one bark. Why is "number of barks in the clip" a dangerous thing to give the model?

## Round 2: holding out whole dogs

1. Every dog has its own way of barking, so a model can learn the dog instead of the situation.
2. To stop that, we train on nine dogs and test on the tenth, then repeat so each dog gets a turn.
3. The situations are uneven, so we score each situation separately and average the scores, which is called balanced accuracy.
4. With three situations, pure guessing scores about 0.33, so only a score clearly above that means anything.
5. To see what luck looks like, we shuffle the situation labels thousands of times and check how often a shuffled test does as well as the real one.

**Check yourself:** a model is 90% right on dogs it trained on and 33% right on new dogs. What did it learn?

## Round 3: surprisal

1. Surprisal is a number for how unexpected the next thing is, given what came before.
2. A model hears many bark gaps from other dogs and learns what usually follows a short gap or a long gap.
3. When the next gap is one it expected, surprisal is low, and when it is not, surprisal is high.
4. The average gap ignores order, but surprisal can use it, like hearing a drum pattern and not only its speed.
5. To prove that order matters, we shuffle the gaps and run it again: if the score stays the same, order was not helping.

**Check yourself:** the gaps short, long, short, long and the gaps long, long, short, short have the same average. Which test tells them apart?

## Round 4: testing on someone else's data

1. A result can be true for one dataset and false in the world.
2. The people who made a dataset leave marks on it, such as how they cut the clips, and a model can learn those marks instead of the dogs.
3. One check is to remove the mark: here, cut every clip by the same rule and see if the score survives.
4. A harder check is to train on one dataset and test on another, made by other people with other dogs.
5. If the score falls to a coin flip on the new data, the honest claim is "it worked here", not "it works".

**Check yourself:** a model scores 0.70 on our dogs and 0.50 on new dogs. What would you write in the paper?
