- **An ODE run of a model with a table function of thousands of points runs again.**
  The engine that became the default in this release wrote a table into its copy of
  the model as one `if()` for each point, each inside the one before. A table of
  5,000 points was refused ("ExprTk compilation failed"), and one of 1,000 took 12 s
  to make a `Simulator` of. The table is now searched by splitting it in two again and
  again, so 5,000 points nest 13 deep. Making the first `Simulator` of a model takes
  about 2 s for a table of 1,000 points and 7 s for one of 5,000, and one of a clone
  of it less than 0.1 s. The previous engine (`switches="live"`) takes less than
  0.1 s for either, and is the one to use where that first wait matters.
